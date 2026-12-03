/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <climits>

#include "kernels.cuh"
#include "kernels_le_tma.hpp"
#include "multimem_ptx.cuh"
#if __CUDA_ARCH__ >= 900
// Compile-time compute capability checks fail without this
#include <cuda_awbarrier_primitives.h>  // __mbarrier_*
#endif

// NVLink utilization scheduling support check (CUDA 13.0+)
#if CUDART_VERSION >= 13000
    #define NVLINK_UTIL_SCHEDULING_SUPPORTED 1
#else
    #define NVLINK_UTIL_SCHEDULING_SUPPORTED 0
#endif

#if NVLINK_UTIL_SCHEDULING_SUPPORTED
// Helper function to launch kernels with NVLink util scheduling attributes
template<typename KernelFunc, typename... Args>
static cudaError_t launchKernelWithNvlinkScheduling(
    dim3 gridDim,
    dim3 blockDim,
    CUstream stream,
    KernelFunc kernel,
    Args... args) {
    cudaLaunchAttribute cudaAttr;
    cudaAttr.id = cudaLaunchAttributeNvlinkUtilCentricScheduling;
    cudaAttr.val.nvlinkUtilCentricScheduling = 1;

    cudaLaunchConfig_t config = {0};
    config.gridDim = gridDim;
    config.blockDim = blockDim;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = &cudaAttr;
    config.numAttrs = 1;

    return cudaLaunchKernelEx(&config, kernel, args...);
}
#endif

__global__ void simpleCopyKernel(uint4 *dst, uint4 *src) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t offset = idx * sizeof(uint4);
    uint4* dst_uint4 = reinterpret_cast<uint4*>((char*)dst + offset);
    uint4* src_uint4 = reinterpret_cast<uint4*>((char*)src + offset);
    __stcg(dst_uint4, __ldcg(src_uint4));
}

// Unroll depth of stridingReadOnlyKernel, which sizes its grid from this.
constexpr size_t kSmReadIlp = 12;

// Loads a thread keeps in flight.
constexpr size_t kSmCopyIlp = 8;

// Sizes the grid from the buffer rather than from the SM count. ilp is the calling
// kernel's unroll depth. concurrentCopies is how many copies share the device, which
// split the grid between them so the first one does not drain the machine and leave
// the rest to serialize behind it.
static SmGeometry smPlan(size_t copySize, int numSm, unsigned int threadsPerBlock, size_t ilp,
                         unsigned int concurrentCopies) {
    size_t sizeInElement = copySize / sizeof(uint4);
    size_t threadsWanted = sizeInElement / (ilp * std::max(concurrentCopies, 1u));
    size_t blocks = std::max<size_t>(threadsWanted / threadsPerBlock, static_cast<size_t>(numSm));
    // Never give a thread less than one pipeline's worth of work, or the grid
    // would be all tail and the copy could truncate to nothing.
    size_t maxBlocks = sizeInElement / (ilp * threadsPerBlock);
    blocks = std::min(blocks, std::max<size_t>(maxBlocks, 1));

    size_t chunk = (sizeInElement / (blocks * threadsPerBlock) / ilp) * ilp;
    if (chunk == 0) chunk = ilp;

    SmGeometry geometry;
    geometry.numBlocks = static_cast<unsigned int>(blocks);
    geometry.threadsPerBlock = threadsPerBlock;
    geometry.chunkSizeInElement = chunk;
    geometry.adjustedSize = (size_t)geometry.numBlocks * threadsPerBlock * chunk * sizeof(uint4);
    return geometry;
}

SmGeometry smCopyPlan(size_t copySize, int numSm, unsigned int threadsPerBlock,
                      unsigned int concurrentCopies) {
    return smPlan(copySize, numSm, threadsPerBlock, kSmCopyIlp, concurrentCopies);
}

SmGeometry smReadPlan(size_t copySize, int numSm, unsigned int threadsPerBlock) {
    return smPlan(copySize, numSm, threadsPerBlock, kSmReadIlp, 1);
}

// The run one block copies, starting at the block's offset and striding by the
// block so a thread's successive loads stay close together.
__device__ __forceinline__ void copyBlockRun(unsigned long long loopCount, uint4* dst, uint4* src, size_t chunkSizeInElement, unsigned int chunkIndex) {
    const unsigned int stride = blockDim.x;
    unsigned long long from = (unsigned long long)chunkIndex * blockDim.x * chunkSizeInElement + threadIdx.x;
    unsigned long long bigChunkSizeInElement = chunkSizeInElement / kSmCopyIlp;
    dst += from;
    src += from;
    uint4* dstBigEnd = dst + (bigChunkSizeInElement * kSmCopyIlp) * stride;
    uint4* dstEnd = dst + chunkSizeInElement * stride;

    for (unsigned int long long i = 0; i < loopCount; i++) {
        uint4* cdst = dst;
        uint4* csrc = src;

        while (cdst < dstBigEnd) {
            uint4 pipe[kSmCopyIlp];
#pragma unroll
            for (int k = 0; k < kSmCopyIlp; k++) {
                pipe[k] = __ldcg(csrc);
                csrc += stride;
            }
#pragma unroll
            for (int k = 0; k < kSmCopyIlp; k++) {
                __stcg(cdst, pipe[k]);
                cdst += stride;
            }
        }

        while (cdst < dstEnd) {
            *cdst = *csrc; cdst += stride; csrc += stride;
        }
    }
}

__global__ void stridingMemcpyKernel(unsigned long long loopCount, uint4* dst, uint4* src, size_t chunkSizeInElement) {
    copyBlockRun(loopCount, dst, src, chunkSizeInElement, blockIdx.x);
}

// Blocks go round-robin across the pairs: blocks 0..numPairs-1 copy chunk 0 for
// every pair, the next numPairs blocks copy chunk 1, and so on.
__global__ void fusedMemcpyKernel(FusedCopyPtrs ptrs, unsigned long long loopCount,
                                  size_t chunkSizeInElement, unsigned int numPairs) {
    const unsigned int pairIndex = blockIdx.x % numPairs;
    const unsigned int chunkIndex = blockIdx.x / numPairs;
    copyBlockRun(loopCount, ptrs.dst[pairIndex], ptrs.src[pairIndex],
                 chunkSizeInElement, chunkIndex);
}

// Read-only kernel - only reads from source buffer, stores sample for deterministic verification
__global__ void stridingReadOnlyKernel(unsigned int totalThreadCount, unsigned long long loopCount, uint4* src, size_t chunkSizeInElement, uint4* verifyOut) {
    // Each block reads one contiguous run, so a thread's successive loads stay
    // close together.
    unsigned long long from = (unsigned long long)blockIdx.x * blockDim.x * chunkSizeInElement
                            + threadIdx.x;
    unsigned long long bigChunkSizeInElement = chunkSizeInElement / kSmReadIlp;
    uint4* baseSrc = src;
    src += from;
    uint4* srcBigEnd = src + (bigChunkSizeInElement * kSmReadIlp) * blockDim.x;
    uint4* srcEnd = src + chunkSizeInElement * blockDim.x;

    unsigned int accumulator = 0;

    for (unsigned long long i = 0; i < loopCount; i++) {
        uint4* csrc = src;

        // The pipeline below is the unrolling we want; more costs enough
        // registers to halve occupancy.
#pragma unroll 1
        while (csrc < srcBigEnd) {
            // Evict-first: nothing reads these lines again.
            uint4 pipe_0 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_1 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_2 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_3 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_4 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_5 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_6 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_7 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_8 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_9 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_10 = __ldcs(csrc); csrc += blockDim.x;
            uint4 pipe_11 = __ldcs(csrc); csrc += blockDim.x;

            // Accumulate values to prevent compiler from optimizing away reads
            accumulator += pipe_0.x + pipe_1.x + pipe_2.x + pipe_3.x;
            accumulator += pipe_4.x + pipe_5.x + pipe_6.x + pipe_7.x;
            accumulator += pipe_8.x + pipe_9.x + pipe_10.x + pipe_11.x;
        }

        while (csrc < srcEnd) {
            uint4 val = *csrc;
            csrc += blockDim.x;
            accumulator += val.x;
        }
    }

    // Only first thread stores deterministic samples for verification
    // Store first, middle, and last elements to verify pattern
    if (verifyOut && threadIdx.x == 0 && blockIdx.x == 0) {
        size_t totalElements = chunkSizeInElement * totalThreadCount;
        size_t midIdx = totalElements / 2;
        size_t lastIdx = totalElements > 0 ? totalElements - 1 : 0;

        verifyOut[0] = baseSrc[0];  // First element
        verifyOut[1] = baseSrc[midIdx];  // Middle element
        verifyOut[2] = baseSrc[lastIdx];  // Last element
        verifyOut[3] = make_uint4(accumulator, 0, 0, 0);  // Prevent optimization
    }
}

// Write-only kernel - only writes to destination buffer, no reads
__global__ void stridingWriteOnlyKernel(unsigned long long passIndex, uint4* __restrict__ dst, size_t chunkSizeInElement) {
    // Each block writes one contiguous run, so a thread's successive stores stay
    // close together.
    unsigned long long from = (unsigned long long)blockIdx.x * blockDim.x * chunkSizeInElement
                            + threadIdx.x;
    unsigned long long bigChunkSizeInElement = chunkSizeInElement / 12;
    dst += from;
    uint4* dstBigEnd = dst + (bigChunkSizeInElement * 12) * blockDim.x;
    uint4* dstEnd = dst + chunkSizeInElement * blockDim.x;

    uint4* cdst = dst;
    // Include the pass in the pattern to verify all passes completed
    uint4 pattern = make_uint4(threadIdx.x, blockIdx.x, passIndex, 0xCAFEBABE);

    while (cdst < dstBigEnd) {
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
        __stcg(cdst, pattern); cdst += blockDim.x;
    }

    while (cdst < dstEnd) {
        __stcg(cdst, pattern);
        cdst += blockDim.x;
    }
}

// Verification kernel for write-only test - checks pattern in parallel
__global__ void verifyWritePattern(uint4* dst, size_t numElements, unsigned int numThreadPerBlock,
                                    unsigned int expectedIteration, unsigned int* errorCount,
                                    size_t chunkSizeInElement) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = blockDim.x * gridDim.x;

    // Each block owns a contiguous run of numThreadPerBlock * chunkSizeInElement
    // elements, and within that run a thread's stores are numThreadPerBlock apart.
    unsigned long long runInElement = (unsigned long long)numThreadPerBlock * chunkSizeInElement;

    for (unsigned long long i = idx; i < numElements; i += stride) {
        uint4 val = dst[i];

        unsigned int expectedBlockIdx = (unsigned int)(i / runInElement);
        unsigned int expectedThreadIdx = (unsigned int)((i % runInElement) % numThreadPerBlock);

        if (val.x != expectedThreadIdx ||
            val.y != expectedBlockIdx ||
            val.z != expectedIteration ||
            val.w != 0xCAFEBABE) {
            atomicAdd(errorCount, 1);
            // Only report first few errors to avoid noisy output
            if (atomicAdd(errorCount, 0) <= 5) {
                printf("ERROR at element %llu: Expected (%u,%u,%u,0xCAFEBABE) Got (%u,%u,%u,0x%08X)\n",
                       i, expectedThreadIdx, expectedBlockIdx, expectedIteration,
                       val.x, val.y, val.z, val.w);
            }
        }
    }
}

// This kernel performs a split warp copy, alternating copy directions across warps.
__global__ void splitWarpCopyKernel(unsigned long long loopCount, uint4 *dst, uint4 *src) {
    for (unsigned long long i = 0; i < loopCount; i++) {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int globalWarpId = idx / warpSize;
        unsigned int warpLaneId = idx % warpSize;
        uint4* dst_uint4;
        uint4* src_uint4;

        // alternate copy directions across warps
        if (globalWarpId & 0x1) {
            // odd warp
            dst_uint4 = dst + (globalWarpId * warpSize + warpLaneId);
            src_uint4 = src + (globalWarpId * warpSize + warpLaneId);
        } else {
            // even warp
            dst_uint4 = src + (globalWarpId * warpSize + warpLaneId);
            src_uint4 = dst + (globalWarpId * warpSize + warpLaneId);
        }

        __stcg(dst_uint4, __ldcg(src_uint4));
    }
}

__global__ void ptrChasingKernelSM(void *data, size_t size, unsigned int accesses, unsigned int targetBlock) {
    struct LatencyNode *p = static_cast<struct LatencyNode*>(data);
    if (blockIdx.x != targetBlock) return;
    for (auto i = 0; i < accesses; ++i) {
        p = p->next;
    }

    // avoid compiler optimization
    if (p == nullptr) {
        __trap();
    }
}


#if __CUDA_ARCH__ >= 900
/** Store 4 consecutive u32s to multicast VA as a single 16-byte multimem.st. */
static __device__ __forceinline__
void mc_st_128(unsigned int *dst, const unsigned int *src) {
    multimem_st_128(dst, src[0], src[1], src[2], src[3]);
}
#endif

static __device__ __noinline__
void mc_ld_u32(unsigned int *dst, const unsigned int *src) {
#if __CUDA_ARCH__ >= 900
     asm volatile ("multimem.ld_reduce.and.b32 %0, [%1];" : "=r"((*dst)) : "l" (src));
#endif
}

// Writes from regular memory to multicast memory in 16-byte units. sizeBytes must be a multiple of 16.
__global__ void multicastCopyKernel(unsigned long long loopCount, unsigned int* __restrict__ dst, unsigned int* __restrict__ src, size_t sizeBytes) {
    const size_t totalThreadCount = blockDim.x * gridDim.x;
    const size_t offset = blockDim.x * blockIdx.x + threadIdx.x;  // thread index in 16-byte units
    const size_t nElems128 = sizeBytes / 16u;

    for (unsigned long long i = 0; i < loopCount; i++) {
        unsigned int* cur_dst_ptr = dst + offset * 4u;
        unsigned int* cur_src_ptr = src + offset * 4u;
        unsigned int* const enddst128 = dst + nElems128 * 4u;
#if __CUDA_ARCH__ >= 900
        #pragma unroll 12
        while (cur_dst_ptr < enddst128) {
            mc_st_128(cur_dst_ptr, cur_src_ptr);
            cur_dst_ptr += totalThreadCount * 4;
            cur_src_ptr += totalThreadCount * 4;
        }
#endif
    }
}

// Forward declaration for TMA pointer chasing kernel (defined later after TMA helper functions)
__global__ void ptrChasingKernelTMA(void *data, size_t size, unsigned int accesses, unsigned int targetBlock);

// Kernel launcher functions for pointer chasing
void launchPtrChasingKernelSM(CUstream stream, void* data, size_t size,
                               unsigned int accesses, unsigned int targetBlock, unsigned int smCount) {
    ptrChasingKernelSM <<<smCount, 1, 0, stream>>> (data, size, accesses, targetBlock);
}

void launchPtrChasingKernelTMA(CUstream stream, void* data, size_t size,
                                unsigned int accesses, unsigned int targetBlock, unsigned int smCount) {
    ptrChasingKernelTMA <<<smCount, 1, 0, stream>>> (data, size, accesses, targetBlock);
}

double latencyPtrChaseKernel(const int srcId, void* data, size_t size, unsigned long long latencyMemAccessCnt,
                              unsigned smCount, PtrChasingKernel kernel) {
    CUstream stream;
    double latencySum = 0.0f, finalLatencyPerAccessNs = 0.0;
    CUcontext srcCtx;
    cudaEvent_t start, end;
    float latencyMs = 0;

    CU_ASSERT(cuDevicePrimaryCtxRetain(&srcCtx, srcId));
    CU_ASSERT(cuCtxSetCurrent(srcCtx));

    CUDA_ASSERT(cudaEventCreate(&start));
    CUDA_ASSERT(cudaEventCreate(&end));

    CU_ASSERT(cuStreamCreate(&stream, CU_STREAM_DEFAULT));

    for (int targetBlock = 0; targetBlock < smCount; ++targetBlock) {
        CUDA_ASSERT(cudaEventRecord(start, stream));
        kernel(stream, data, size, latencyMemAccessCnt / smCount, targetBlock, smCount);
        CUDA_ASSERT(cudaEventRecord(end, stream));
        CUDA_ASSERT(cudaGetLastError());
        CU_ASSERT(cuStreamSynchronize(stream));
        cudaEventElapsedTime(&latencyMs, start, end);
        latencySum += (latencyMs / 1000);
    }
    finalLatencyPerAccessNs = (latencySum * 1.0E9) / (latencyMemAccessCnt);

    CUDA_ASSERT(cudaEventDestroy(start));
    CUDA_ASSERT(cudaEventDestroy(end));

    return finalLatencyPerAccessNs;
}

int smCountForStream(CUstream stream) {
#ifdef NVBW_HAVE_UGPU_MEMORY_NODE_SPLIT
    CUdevResource resource = {};
    if (cuStreamGetDevResource(stream, &resource, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
        resource.sm.smCount > 0) {
        return static_cast<int>(resource.sm.smCount);
    }
#endif
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CU_ASSERT(cuStreamGetCtx(stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));
    int numSm = 0;
    CU_ASSERT(cuDeviceGetAttribute(&numSm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    return numSm;
}

template <typename KernelT, typename... ArgsT>
static void launchCopyPasses(const MemcpyDescriptor &desc, dim3 grid, dim3 block,
                             KernelT kernel, ArgsT... args) {
    bool useNvlinkUtilScheduling = NVLINK_UTIL_SCHEDULING_SUPPORTED && desc.useNvlinkUtilScheduling;

    if (useNvlinkUtilScheduling) {
#if NVLINK_UTIL_SCHEDULING_SUPPORTED
        for (unsigned long long i = 0; i < desc.loopCount; ++i) {
            CUDA_ASSERT(launchKernelWithNvlinkScheduling(grid, block, desc.stream, kernel, args...));
        }
#endif
    } else {
        for (unsigned long long i = 0; i < desc.loopCount; ++i) {
            kernel<<<grid, block, 0, desc.stream>>> (args...);
        }
    }
}

size_t copyKernel(MemcpyDescriptor &desc) {
    // If the user provided buffer size is samller than default buffer size,
    // we use the simple copy kernel for our bandwidth test.
    // This is done so that no trucation of the buffer size occurs.
    // Please note that to achieve peak bandwidth, it is suggested to use the
    // default buffer size, which in turn triggers the use of the optimized
    // kernel.
    if (desc.copySize < (smallBufferThreshold * _MiB)) {
        // copy size is rounded down to 16 bytes
        unsigned int numUint4 = desc.copySize / sizeof(uint4);
        // we allow max 1024 threads per block, and then scale out the copy across multiple blocks
        dim3 block(std::min(numUint4, static_cast<unsigned int>(1024)));
        dim3 grid(numUint4/block.x);

        launchCopyPasses(desc, grid, block, simpleCopyKernel,
                         (uint4 *)desc.dst, (uint4 *)desc.src);
        return numUint4 * sizeof(uint4);
    }

    // adjustedSize counts numBlocks * threadsPerBlock * chunkSizeInElement elements,
    // so the launch has to use all three from the same plan.
    ASSERT(desc.geometry.numBlocks > 0);
    unsigned int numBlocks = desc.geometry.numBlocks;
    size_t chunkSizeInElement = desc.geometry.chunkSizeInElement;
    size_t sizeInElement = desc.geometry.adjustedSize / sizeof(uint4);

    dim3 gridDim(numBlocks, 1, 1);
    dim3 blockDim(desc.geometry.threadsPerBlock, 1, 1);

    launchCopyPasses(desc, gridDim, blockDim, stridingMemcpyKernel,
                     1ull, (uint4 *)desc.dst, (uint4 *)desc.src, chunkSizeInElement);

    return sizeInElement * sizeof(uint4);
}

size_t copyKernelFused(MemcpyDescriptor &desc, const std::vector<CUdeviceptr> &dsts,
                       const std::vector<CUdeviceptr> &srcs) {
    ASSERT(dsts.size() == srcs.size());
    ASSERT(!dsts.empty() && dsts.size() <= kMaxFusedPairs);
    ASSERT(desc.geometry.numBlocks > 0);

    const unsigned int numPairs = static_cast<unsigned int>(dsts.size());
    FusedCopyPtrs ptrs{};
    for (unsigned int i = 0; i < numPairs; i++) {
        ptrs.dst[i] = reinterpret_cast<uint4 *>(dsts[i]);
        ptrs.src[i] = reinterpret_cast<uint4 *>(srcs[i]);
    }

    size_t chunkSizeInElement = desc.geometry.chunkSizeInElement;
    dim3 gridDim(desc.geometry.numBlocks * numPairs, 1, 1);
    dim3 blockDim(desc.geometry.threadsPerBlock, 1, 1);

    launchCopyPasses(desc, gridDim, blockDim, fusedMemcpyKernel,
                     ptrs, 1ull, chunkSizeInElement, numPairs);

    return desc.geometry.adjustedSize;
}

size_t readOnlyKernel(MemcpyDescriptor &desc, CUdeviceptr* d_crc_out) {
    // adjustedSize counts numBlocks * threadsPerBlock * chunkSizeInElement elements,
    // so the launch has to use all three from the same plan.
    ASSERT(desc.geometry.numBlocks > 0);
    unsigned int blocks = desc.geometry.numBlocks;
    size_t chunkSizeInElement = desc.geometry.chunkSizeInElement;
    unsigned int totalThreadCount = blocks * desc.geometry.threadsPerBlock;
    size_t sizeInElement = desc.geometry.adjustedSize / sizeof(uint4);

    dim3 gridDim(blocks, 1, 1);
    dim3 blockDim(desc.geometry.threadsPerBlock, 1, 1);

    // Allocate verification buffer only if caller wants it
    // We need 4 uint4 elements: [0]=first sample, [1]=middle sample, [2]=last sample, [3]=accumulator
    uint4* d_verify = nullptr;
    if (d_crc_out) {
        const size_t numElements = 4;
        CU_ASSERT(cuMemAlloc((CUdeviceptr*)&d_verify, sizeof(uint4) * numElements));
        // Zero-initialize: 4 uint4s = 4 elements × 4 words/element = 16 words
        CU_ASSERT(cuMemsetD32((CUdeviceptr)d_verify, 0, numElements * 4));
    }

    // One pass per launch. A buffer-derived grid leaves each thread roughly one
    // pipeline of work, so looping inside the kernel would re-read that thread's
    // own few hundred bytes out of cache on every pass instead of from DRAM.
    for (unsigned long long i = 0; i < desc.loopCount; ++i) {
        stridingReadOnlyKernel<<<gridDim, blockDim, 0, desc.stream>>> (totalThreadCount, 1ull, (uint4 *)desc.src, chunkSizeInElement, d_verify);
    }

    // Return the verification buffer pointer for later checking in memcmpPattern
    if (d_crc_out) {
        *d_crc_out = (CUdeviceptr)d_verify;
    }

    return sizeInElement * sizeof(uint4);
}

// Bytes each thread writes, which is what the grid is sized from.
static constexpr size_t kWriteBytesPerThread = 512;

// Smallest amount of work per thread.
static constexpr size_t kWriteMinBytesPerThread = 128;

// Largest power of two not greater than x, and 0 when x is 0.
static size_t floorPow2(size_t x) {
    size_t p = 0;
    for (size_t b = 1; b != 0 && b <= x; b *= 2) p = b;
    return p;
}

unsigned int writeOnlyBlockCount(size_t copySize, int numSm, unsigned int threadsPerBlock,
                                 unsigned int blocksPerSm) {
    // Power of two so truncating copySize cannot change the count.
    size_t scaled = copySize / (kWriteBytesPerThread * threadsPerBlock * numSm);
    size_t blocks = static_cast<size_t>(numSm) * std::max<size_t>(floorPow2(scaled), blocksPerSm);
    // A buffer that cannot give every thread kWriteMinBytesPerThread gets a
    // narrower grid, which also keeps a tiny copy from truncating to nothing.
    size_t maxBlocks = copySize / (kWriteMinBytesPerThread * threadsPerBlock);
    blocks = std::min(blocks, maxBlocks);
    return static_cast<unsigned int>(std::max<size_t>(blocks, 1));
}

size_t writeOnlyKernel(MemcpyDescriptor &desc) {
    int numSm = smCountForStream(desc.stream);
    unsigned int numBlocks = writeOnlyBlockCount(desc.copySize, numSm, desc.threadsPerBlock,
                                                 desc.blocksPerSm);
    unsigned int totalThreadCount = numBlocks * desc.threadsPerBlock;

    // adjust size to elements (size is multiple of MB, so no truncation here)
    size_t sizeInElement = desc.copySize / sizeof(uint4);
    // this truncates the copy
    sizeInElement = totalThreadCount * (sizeInElement / totalThreadCount);

    size_t chunkSizeInElement = sizeInElement / totalThreadCount;

    dim3 gridDim(numBlocks, 1, 1);
    dim3 blockDim(desc.threadsPerBlock, 1, 1);
    // One pass per launch, so the addresses rewritten between two writes to the
    // same line span the whole buffer and the stores reach DRAM.
    for (unsigned long long pass = 0; pass < desc.loopCount; pass++) {
        stridingWriteOnlyKernel<<<gridDim, blockDim, 0, desc.stream>>> (pass, (uint4 *)desc.dst, chunkSizeInElement);
    }

    return sizeInElement * sizeof(uint4);
}

// Wrapper function to launch verification kernel from C++ code
CUresult verifyWriteOnlyKernel(CUstream stream, CUdeviceptr dstBuffer, size_t numElements,
                                unsigned int numThreadPerBlock, unsigned int blocksPerSm,
                                unsigned int expectedIteration, CUdeviceptr d_errorCount) {
    // Must match writeOnlyKernel's stream-local SM count and grid so pattern
    // checks agree on which thread wrote each element.
    int numSm = smCountForStream(stream);
    unsigned int totalThreadCount = writeOnlyBlockCount(numElements * sizeof(uint4), numSm,
                                                        numThreadPerBlock, blocksPerSm) *
                                    numThreadPerBlock;

    dim3 gridDim(numSm * 4, 1, 1);  // Use more blocks for better coverage
    dim3 blockDim(numThreadPerBlock, 1, 1);

    verifyWritePattern<<<gridDim, blockDim, 0, stream>>>(
        (uint4*)dstBuffer,
        numElements,
        numThreadPerBlock,
        expectedIteration,
        (unsigned int*)d_errorCount,
        numElements / totalThreadCount);

    CUDA_ASSERT(cudaGetLastError());
    return CUDA_SUCCESS;
}

size_t copyKernelSplitWarp(MemcpyDescriptor &desc) {
    CUdevice dev;
    CUcontext ctx;

    CU_ASSERT(cuStreamGetCtx(desc.stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));

    int numSm;
    CU_ASSERT(cuDeviceGetAttribute(&numSm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));

    // copy size is rounded down to 16 bytes
    unsigned int numUint4 = desc.copySize / sizeof(uint4);

    // we allow max 1024 threads per block, and then scale out the copy across multiple blocks
    dim3 block(std::min(numUint4, static_cast<unsigned int>(1024)));
    dim3 grid(numUint4/block.x);

    // Use Runtime API with NVLink util scheduling if supported, otherwise standard runtime API
    bool useNvlinkUtilScheduling = NVLINK_UTIL_SCHEDULING_SUPPORTED && desc.useNvlinkUtilScheduling;

    if (useNvlinkUtilScheduling) {
#if NVLINK_UTIL_SCHEDULING_SUPPORTED
        CUDA_ASSERT(launchKernelWithNvlinkScheduling(grid, block, desc.stream, splitWarpCopyKernel, desc.loopCount, (uint4 *)desc.dst, (uint4 *)desc.src));
#endif
    } else {
        // Use standard runtime API launch
        splitWarpCopyKernel <<<grid, block, 0, desc.stream>>> (desc.loopCount, (uint4 *)desc.dst, (uint4 *)desc.src);
    }

    return numUint4 * sizeof(uint4);
}

// Optimal launch config for multicast (matches multicastReadBulkKernel for comparability).
static const int MULTICAST_THREADS    = 128;
static const int MULTICAST_BLK_PER_SM = 4;

size_t multicastCopy(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount) {
    CUdevice dev;
    CUcontext ctx;

    CU_ASSERT(cuStreamGetCtx(stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));

    int numSm;
    CU_ASSERT(cuDeviceGetAttribute(&numSm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    dim3 gridDim(numSm * MULTICAST_BLK_PER_SM, 1, 1);
    dim3 blockDim(MULTICAST_THREADS, 1, 1);
    multicastCopyKernel<<<gridDim, blockDim, 0, stream>>> (loopCount, (unsigned *)dstBuffer, (unsigned *)srcBuffer, size);
    return size;
}


__global__ void spinKernelDevice(volatile int *latch, const unsigned long long timeoutClocks) {
    register unsigned long long endTime = clock64() + timeoutClocks;
    while (!*latch) {
        if (timeoutClocks != ~0ULL && clock64() > endTime) {
            break;
        }
    }
}

CUresult spinKernel(volatile int *latch, CUstream stream, unsigned long long timeoutMs) {
    int clocksPerMs = 0;
    CUcontext ctx;
    CUdevice dev;

    CU_ASSERT(cuStreamGetCtx(stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));

    CU_ASSERT(cuDeviceGetAttribute(&clocksPerMs, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev));

    unsigned long long timeoutClocks = clocksPerMs * timeoutMs;

    spinKernelDevice<<<1, 1, 0, stream>>>(latch, timeoutClocks);

    return CUDA_SUCCESS;
}

__global__ void spinKernelDeviceMultistage(volatile int *latch1, volatile int *latch2, const unsigned long long timeoutClocks) {
    if (latch1) {
        register unsigned long long endTime = clock64() + timeoutClocks;
        while (!*latch1) {
            if (timeoutClocks != ~0ULL && clock64() > endTime) {
                return;
            }
        }

        *latch2 = 1;
    }

    register unsigned long long endTime = clock64() + timeoutClocks;
    while (!*latch2) {
        if (timeoutClocks != ~0ULL && clock64() > endTime) {
            break;
        }
    }
}

// Implement a 2-stage spin kernel for multi-node synchronization.
// One of the host nodes releases the first latch. Subsequently,
// the second latch is released, that is polled by all other devices
// latch1 argument is optional. If defined, kernel will spin on it until released, and then will release latch2.
// latch2 argument is mandatory. Kernel will spin on it until released.
// timeoutMs argument applies to each stage separately.
// However, since each kernel will spin on only one stage, total runtime is still limited by timeoutMs
CUresult spinKernelMultistage(volatile int *latch1, volatile int *latch2, CUstream stream, unsigned long long timeoutMs) {
    int clocksPerMs = 0;
    CUcontext ctx;
    CUdevice dev;

    ASSERT(latch2 != nullptr);

    CU_ASSERT(cuStreamGetCtx(stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));

    CU_ASSERT(cuDeviceGetAttribute(&clocksPerMs, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev));

    unsigned long long timeoutClocks = clocksPerMs * timeoutMs;

    spinKernelDeviceMultistage<<<1, 1, 0, stream>>>(latch1, latch2, timeoutClocks);

    return CUDA_SUCCESS;
}

__global__ void memsetKernelDevice(CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int* buf = reinterpret_cast<unsigned int*>(buffer);
    unsigned int* pat = reinterpret_cast<unsigned int*>(pattern);

    if (idx < num_elements) {
        buf[idx] = pat[idx % num_pattern_elements];
    }
}

// This kernel clears memory locations in the buffer based on warp parity.
// If clearOddWarpIndexed is true, it clears buffer locations indexed by odd warps.
// Otherwise, it clears buffer locations indexed by even warps.
__global__ void memclearKernelByWarpParityDevice(CUdeviceptr buffer, bool clearOddWarpIndexed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint4* buf = reinterpret_cast<uint4*>(buffer);
    unsigned int globalWarpId = idx / warpSize;
    unsigned int thread_idx_in_warp = idx % warpSize;

    if (clearOddWarpIndexed) {
        // clear memory locations in buffer indexed by odd warps
        if (globalWarpId & 0x1) {
            buf[globalWarpId * warpSize + thread_idx_in_warp] = make_uint4(0x0, 0x0, 0x0, 0x0);
        }
    } else {
        // clear memory locations in buffer indexed by even warps
        if (!(globalWarpId & 0x1)) {
            buf[globalWarpId * warpSize + thread_idx_in_warp] = make_uint4(0x0, 0x0, 0x0, 0x0);
        }
    }
}

__global__ void memcmpKernelDevice(CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int* buf = reinterpret_cast<unsigned int*>(buffer);
    unsigned int* pat = reinterpret_cast<unsigned int*>(pattern);

    if (idx < num_elements) {
        if (buf[idx] != pat[idx % num_pattern_elements]) {
            if (atomicCAS((int*)errorFlag, 0, 1) == 0) {
                // have the first thread that detects a mismatch print the error message
                printf(" Invalid value when checking the pattern at %p\n", (void*)((char*)buffer));
                printf(" Current offset : %lu \n", idx);
                return;
            }
        }
    }
}

__global__ void multicastMemcmpKernelDevice(CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int* buf = reinterpret_cast<unsigned int*>(buffer);
    unsigned int* pat = reinterpret_cast<unsigned int*>(pattern);

    if (idx < num_elements) {
        unsigned buf_val;
        mc_ld_u32(&buf_val, &buf[idx]);
        if (buf_val != pat[idx % num_pattern_elements]) {
            if (atomicCAS((int*)errorFlag, 0, 1) == 0) {
                // have the first thread that detects a mismatch print the error message
                printf(" Invalid value when checking the pattern at %p\n", (void*)((char*)buffer));
                printf(" Current offset : %lu \n", idx);
                return;
            }
        }
    }
}

CUresult memsetKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements) {
    unsigned threadsPerBlock = 1024;
    unsigned long long blocks = (num_elements + threadsPerBlock - 1) / threadsPerBlock;

    memsetKernelDevice<<<blocks, threadsPerBlock, 0, stream>>>(buffer, pattern, num_elements, num_pattern_elements);
    CUDA_ASSERT(cudaGetLastError());
    return CUDA_SUCCESS;
}

CUresult memclearKernelByWarpParity(CUstream stream, CUdeviceptr buffer, size_t size, bool clearOddWarpIndexed) {
    CUdevice dev;
    CUcontext ctx;

    CU_ASSERT(cuStreamGetCtx(stream, &ctx));
    CU_ASSERT(cuCtxGetDevice(&dev));

    int numSm;
    CU_ASSERT(cuDeviceGetAttribute(&numSm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    // copy size is rounded down to 16 bytes
    unsigned int numUint4 = size / sizeof(uint4);

    // we allow max 1024 threads per block, and then scale out the copy across multiple blocks
    dim3 block(std::min(numUint4, static_cast<unsigned int>(1024)));

    dim3 grid(numUint4/block.x);
    memclearKernelByWarpParityDevice <<<grid, block, 0 , stream>>> (buffer, clearOddWarpIndexed);
    CUDA_ASSERT(cudaGetLastError());
    return CUDA_SUCCESS;
}

CUresult memcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag) {
    unsigned threadsPerBlock = 1024;
    unsigned long long blocks = (num_elements + threadsPerBlock - 1) / threadsPerBlock;

    memcmpKernelDevice<<<blocks, threadsPerBlock, 0, stream>>>(buffer, pattern, num_elements, num_pattern_elements, errorFlag);
    CUDA_ASSERT(cudaGetLastError());
    return CUDA_SUCCESS;
}

CUresult multicastMemcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag) {
    unsigned threadsPerBlock = 1024;
    unsigned long long blocks = (num_elements + threadsPerBlock - 1) / threadsPerBlock;

    multicastMemcmpKernelDevice<<<blocks, threadsPerBlock, 0, stream>>>(buffer, pattern, num_elements, num_pattern_elements, errorFlag);
    CUDA_ASSERT(cudaGetLastError());
    return CUDA_SUCCESS;
}

#if __CUDA_ARCH__ >= 900
inline __device__ __mbarrier_token_t barrier_arrive1_tx(
__mbarrier_t *barrier, uint32_t expected_tx_count
) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive
    __mbarrier_token_t token;

    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(token)
                 : "r"(static_cast<unsigned int>(__cvta_generic_to_shared(barrier))), "r"(expected_tx_count)
                 : "memory");
    return token;
}

inline __device__ bool barrier_try_wait_token(__mbarrier_t *barrier, __mbarrier_token_t token) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
    //
    // This function returns a bool, so that software can retry.
    //
    //  The HW only provides best-effort waiting support. The wait time is limited
    //  by the HW capability, after which a fail occurs, in which case the SW is
    //  responsible for retrying.
    int __ready;
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "mbarrier.try_wait.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.b32 %0, 1, 0, p;\n\t"
                 "}"
                 : "=r"(__ready)
                 : "r"(static_cast<unsigned int>(__cvta_generic_to_shared(barrier))),
                 "l"(token)
                 : "memory");
    return __ready;
}

inline __device__ void cp_async_bulk_global_to_shared(void *dest, void * src, __mbarrier_t *barrier, int size) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(dest));
    uint64_t gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(src));
    uint32_t smem_barrier_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));

    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :
        : "r"(smem_ptr),
          "l"(gmem_ptr),
          "r"(size),
          "r"(smem_barrier_ptr)
        : "memory");
}

inline __device__ void cp_async_bulk_shared_to_global(void *dest, void * src, int size) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk
    uint64_t dest_gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(dest));
    uint32_t src_smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(src));

    asm volatile(
    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
    :
    : "l"(dest_gmem_ptr),
      "r"(src_smem_ptr),
      "r"(size)
    : "memory");
}

inline __device__ uint64_t l2_evict_last_policy() {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-createpolicy
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

inline __device__ void cp_async_bulk_global_to_shared_hinted(void *dest, void * src, __mbarrier_t *barrier, int size, uint64_t policy) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk
    uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(dest));
    uint64_t gmem_ptr = static_cast<uint64_t>(__cvta_generic_to_global(src));
    uint32_t smem_barrier_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));

    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1], %2, [%3], %4;\n"
        :
        : "r"(smem_ptr),
          "l"(gmem_ptr),
          "r"(size),
          "r"(smem_barrier_ptr),
          "l"(policy)
        : "memory");
}

inline __device__ void cp_async_bulk_commit_group() {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-commit-group
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

inline __device__ void cp_async_bulk_wait_all_read() {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group

    // The optional .read modifier indicates that the waiting has to be done until
    // all the bulk async operations in the specified bulk async-group have
    // completed reading from their source locations.
    asm volatile("cp.async.bulk.wait_group.read 0; \n" ::: "memory");
}
#endif  // __CUDA_ARCH__ >= 900

#if __CUDA_ARCH__ >= 900
template <int chunk_size_bytes>
struct SMEMPIPE {
    alignas(16) char buf[chunk_size_bytes];
    __mbarrier_t bar;
};
#endif

static constexpr int WARP_SIZE = 32;

// TMA_COPY_WARPS * TMA_COPY_CHUNK is the bytes a block keeps in flight, tuned to 64 KiB.
static constexpr int TMA_COPY_WARPS      = 8;
static constexpr int TMA_COPY_THREADS    = TMA_COPY_WARPS * WARP_SIZE;
// Bytes a warp moves per chunk.
static constexpr size_t TMA_COPY_CHUNK   = 8192;

// Chunks each warp copies per pass, which with the chunk size sets the grid.
static constexpr size_t TMA_CHUNKS_PER_WARP = 1;

static constexpr int TMA_READ_MIN_BLOCKS_PER_SM = 2;

// TMA_READ_MAX_WARPS bounds the mbarrier array, so it must cover TMA_READ_WARPS.
static constexpr int TMA_READ_MAX_WARPS = 16;
static constexpr int TMA_READ_WARPS = 4;
// Bytes a warp reads per chunk.
static constexpr size_t TMA_READ_CHUNK = 28672;

// cp.async.bulk needs 128-byte alignment of its shared memory operand for the best performance.
static constexpr size_t TMA_SMEM_ALIGN   = 128;

#if __CUDA_ARCH__ >= 900
template <int chunk_size_bytes, int warps>
struct SMEMPIPE2D {
    alignas(16) char buf[warps][chunk_size_bytes];
};
#endif

__global__ void tma_memcpy_kernel(char* dest, char *src, size_t num_bytes, size_t chunkSize,
                                  bool hintSourceEvictLast) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ char smem_bytes[];

    __shared__ __mbarrier_t load_bar[TMA_COPY_WARPS];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    char* smem_aligned = (char*)(((size_t)smem_bytes + TMA_SMEM_ALIGN - 1) & ~(TMA_SMEM_ALIGN - 1));
    char* warp_buf = smem_aligned + warp * chunkSize;

    if (lane == 0) {
        __mbarrier_init(&load_bar[warp], 1);
    }

    // Marking the source reads evict_last leaves the destination's dirty lines
    // first in line for writeback, so they reach DRAM while the copy runs.
    const uint64_t srcPolicy = l2_evict_last_policy();
    size_t warp_offset = (size_t)(blockIdx.x * TMA_COPY_WARPS + warp) * chunkSize;
    size_t grid_stride = (size_t)gridDim.x * TMA_COPY_WARPS * chunkSize;

    #pragma unroll 4
    for (size_t offset = warp_offset; offset < num_bytes; offset += grid_stride) {
        size_t chunk = min(chunkSize, num_bytes - offset);
        if (lane == 0) {
            if (hintSourceEvictLast) {
                cp_async_bulk_global_to_shared_hinted(warp_buf, src + offset, &load_bar[warp], (int)chunk, srcPolicy);
            } else {
                cp_async_bulk_global_to_shared(warp_buf, src + offset, &load_bar[warp], (int)chunk);
            }
            __mbarrier_token_t token = barrier_arrive1_tx(&load_bar[warp], (uint32_t)chunk);
            while (!barrier_try_wait_token(&load_bar[warp], token)) {}
            cp_async_bulk_shared_to_global(dest + offset, warp_buf, (int)chunk);
            cp_async_bulk_commit_group();
            cp_async_bulk_wait_all_read();
        }
    }
#endif
}

// Read-only TMA kernel - lands the source in shared memory and never writes it back,
// so it measures stridingReadOnlyKernel's reads without the register return traffic.
__global__ void tma_read_only_kernel(char* src, size_t num_bytes, unsigned long long passes,
                                     size_t chunkSize, int warpsPerBlock, uint4* verifyOut) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ char smem_bytes[];

    __shared__ __mbarrier_t load_bar[TMA_READ_MAX_WARPS];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    char* smem_aligned = (char*)(((size_t)smem_bytes + TMA_SMEM_ALIGN - 1) & ~(TMA_SMEM_ALIGN - 1));
    char* warp_buf = smem_aligned + warp * chunkSize;

    if (lane == 0) {
        __mbarrier_init(&load_bar[warp], 1);
    }

    // One chunk per warp, indexed across all passes, so the addresses in flight
    // stay in a narrow window. Passes re-read the same buffer and need no ordering.
    const size_t numChunks = (num_bytes + chunkSize - 1) / chunkSize;
    const size_t idx = (size_t)blockIdx.x * warpsPerBlock + warp;

    unsigned int accumulator = 0;

    if (idx < numChunks * passes) {
        const size_t offset = (idx % numChunks) * chunkSize;
        const size_t chunk = min(chunkSize, num_bytes - offset);
        if (lane == 0) {
            cp_async_bulk_global_to_shared(warp_buf, src + offset, &load_bar[warp], (int)chunk);
            __mbarrier_token_t token = barrier_arrive1_tx(&load_bar[warp], (uint32_t)chunk);
            while (!barrier_try_wait_token(&load_bar[warp], token)) {}
            // Read one element back, or the copy gets optimized away.
            accumulator += reinterpret_cast<uint4*>(warp_buf)->x;
        }
    }

    // Only first thread stores deterministic samples for verification
    if (verifyOut && threadIdx.x == 0 && blockIdx.x == 0) {
        const uint4* baseSrc = reinterpret_cast<const uint4*>(src);
        size_t totalElements = num_bytes / sizeof(uint4);
        size_t midIdx = totalElements / 2;
        size_t lastIdx = totalElements > 0 ? totalElements - 1 : 0;

        verifyOut[0] = baseSrc[0];  // First element
        verifyOut[1] = baseSrc[midIdx];  // Middle element
        verifyOut[2] = baseSrc[lastIdx];  // Last element
        verifyOut[3] = make_uint4(accumulator, 0, 0, 0);  // Prevent optimization
    }
#endif
}

__global__ void ptrChasingKernelTMA(void *data, size_t size, unsigned int accesses, unsigned int targetBlock) {
#if __CUDA_ARCH__ >= 900
    if (blockIdx.x != targetBlock) return;

    __shared__ SMEMPIPE<sizeof(struct TMALatencyNode)> smem;
    __mbarrier_init(&smem.bar, 1);

    struct TMALatencyNode* smem_aligned = reinterpret_cast<struct TMALatencyNode*>(&smem.buf[0]);

    struct TMALatencyNode *p = static_cast<struct TMALatencyNode*>(data);
    for (auto i = 0; i < accesses; ++i) {
        cp_async_bulk_global_to_shared(&smem_aligned->next, p, &smem.bar, sizeof(struct TMALatencyNode));
        __mbarrier_token_t token = barrier_arrive1_tx(&smem.bar, sizeof(struct TMALatencyNode));
        while (!barrier_try_wait_token(&smem.bar, token)) {}

        // Get the next pointer from shared memory
        p = smem_aligned->next;
    }

    // avoid compiler optimization
    if (p == nullptr) {
        __trap();
    }
#endif
}

size_t copyKernelTMA(MemcpyDescriptor &desc) {
    // TMA works with 16-byte-sized chunks and 16-byte aligned addresses, check for this
    if (desc.copySize % 16 != 0 || (size_t) desc.src % 16 != 0 || (size_t) desc.dst % 16 != 0) {
        std::cerr << "ERROR: TMA copy requires 16-byte alignment. copySize=" << desc.copySize
                  << " src=" << desc.src << " dst=" << desc.dst << std::endl;
        return 0;
    }

    // cudaFuncGetAttributes would report the 48 KB non-opt-in ceiling here.
    CUdevice cuDev = 0;
    CU_ASSERT(cuCtxGetDevice(&cuDev));
    int maxOptinSmem = 0;
    CU_ASSERT(cuDeviceGetAttribute(&maxOptinSmem,
                                   CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cuDev));

    // Fit the per-warp chunk into this kernel's shared memory ceiling. The chunk
    // doubles as the per-warp stride, so rounding it to TMA_SMEM_ALIGN is what keeps
    // warps above the first aligned, and holding back one TMA_SMEM_ALIGN covers the
    // bytes the kernel skips when it aligns the base of the window up.
    size_t effectiveChunk = min((size_t)TMA_COPY_CHUNK,
                                (((size_t)maxOptinSmem - TMA_SMEM_ALIGN) / TMA_COPY_WARPS) & ~(TMA_SMEM_ALIGN - 1));
    size_t effectiveSmem = TMA_COPY_WARPS * effectiveChunk + TMA_SMEM_ALIGN;

    CUDA_ASSERT(cudaFuncSetAttribute(tma_memcpy_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)effectiveSmem));

    // Size the grid from the buffer so every warp gets TMA_CHUNKS_PER_WARP
    // chunks.
    size_t numChunks = (desc.copySize + effectiveChunk - 1) / effectiveChunk;
    size_t chunksPerBlock = (size_t)TMA_COPY_WARPS * TMA_CHUNKS_PER_WARP;
    int numBlocks = (int)((numChunks + chunksPerBlock - 1) / chunksPerBlock);
    if (numBlocks < 1) numBlocks = 1;
    // Source and destination contend for L2 only when they share a device.
    bool hintSourceEvictLast = desc.srcSharesDeviceWithDst;
    // One pass per launch, as the SM copy path does.
    for (unsigned long long i = 0; i < desc.loopCount; ++i) {
        tma_memcpy_kernel<<<numBlocks, TMA_COPY_THREADS, effectiveSmem, desc.stream>>>(
            (char*)desc.dst, (char*)desc.src, desc.copySize, effectiveChunk,
            hintSourceEvictLast);
    }

    return desc.copySize;
}

size_t readOnlyKernelTMA(MemcpyDescriptor &desc, CUdeviceptr* d_crc_out) {
    // TMA works with 16-byte-sized chunks and 16-byte aligned addresses, check for this
    if (desc.copySize % 16 != 0 || (size_t) desc.src % 16 != 0) {
        std::cerr << "ERROR: TMA read requires 16-byte alignment. copySize=" << desc.copySize
                  << " src=" << desc.src << std::endl;
        return 0;
    }

    // cudaFuncGetAttributes reports the 48 KB non-opt-in ceiling until the attribute
    // is raised, so size the chunk from the device's opt-in maximum instead.
    CUdevice cuDev = 0;
    CU_ASSERT(cuCtxGetDevice(&cuDev));
    int maxOptinSmem = 0;
    CU_ASSERT(cuDeviceGetAttribute(&maxOptinSmem,
                                   CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cuDev));

    // The query below is capped by the current opt-in, so opt in to everything the
    // device allows. The static mbarrier array comes out of the same budget.
    cudaFuncAttributes readAttrs{};
    CUDA_ASSERT(cudaFuncGetAttributes(&readAttrs, tma_read_only_kernel));
    CUDA_ASSERT(cudaFuncSetAttribute(tma_read_only_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     maxOptinSmem - (int)readAttrs.sharedSizeBytes));

    // The SM is charged static shared memory and a per-CTA reservation on top of
    // the dynamic request, so ask the occupancy API what is left.
    size_t smemBudget = 0;
    CUDA_ASSERT(cudaOccupancyAvailableDynamicSMemPerBlock(&smemBudget, tma_read_only_kernel,
                                                          TMA_READ_MIN_BLOCKS_PER_SM,
                                                          TMA_READ_WARPS * WARP_SIZE));
    size_t effectiveChunk = min(TMA_READ_CHUNK,
                                ((smemBudget - TMA_SMEM_ALIGN) / TMA_READ_WARPS) & ~(TMA_SMEM_ALIGN - 1));
    size_t effectiveSmem = TMA_READ_WARPS * effectiveChunk + TMA_SMEM_ALIGN;

    CUDA_ASSERT(cudaFuncSetAttribute(tma_read_only_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)effectiveSmem));

    size_t numChunks = max((desc.copySize + effectiveChunk - 1) / effectiveChunk, (size_t)1);

    // The grid covers every chunk of every pass, so a large --loopCount can push it
    // past gridDim.x's 2^31-1. Launch the passes in batches that fit; every chunk
    // still needs a warp.
    size_t passesPerLaunch = min((size_t)desc.loopCount,
                                 max((size_t)INT_MAX * TMA_READ_WARPS / numChunks, (size_t)1));

    // 4 uint4 elements: [0]=first sample, [1]=middle sample, [2]=last sample, [3]=accumulator
    uint4* d_verify = nullptr;
    if (d_crc_out) {
        const size_t numElements = 4;
        CU_ASSERT(cuMemAlloc((CUdeviceptr*)&d_verify, sizeof(uint4) * numElements));
        CU_ASSERT(cuMemsetD32((CUdeviceptr)d_verify, 0, numElements * 4));
    }

    for (unsigned long long done = 0; done < desc.loopCount; done += passesPerLaunch) {
        unsigned long long passes = min((unsigned long long)passesPerLaunch, desc.loopCount - done);
        size_t blocks = (numChunks * passes + TMA_READ_WARPS - 1) / TMA_READ_WARPS;
        tma_read_only_kernel<<<(int)blocks, TMA_READ_WARPS * WARP_SIZE, effectiveSmem, desc.stream>>>(
            (char*)desc.src, desc.copySize, passes, effectiveChunk, TMA_READ_WARPS, d_verify);
    }

    if (d_crc_out) {
        *d_crc_out = (CUdeviceptr)d_verify;
    }

    return desc.copySize;
}

void preloadKernels(int deviceCount) {
    cudaFuncAttributes unused;
#ifdef MULTINODE
    // In multinode mode, only test the local GPU assigned to the process.
    const int startDevice = localDevice;
    const int endDevice = localDevice + 1;
#else
    // In single-node mode, preload kernels on all GPUs
    const int startDevice = 0;
    const int endDevice = deviceCount;
#endif
    for (int iDev = startDevice; iDev < endDevice; iDev++) {
        cudaSetDevice(iDev);

        // A module loads into the current context only, and the tests launch in the
        // device primary context, which is not always what cudaSetDevice leaves current.
        CUcontext prevCtx = nullptr, primaryCtx = nullptr;
        CU_ASSERT(cuCtxGetCurrent(&prevCtx));
        CU_ASSERT(cuDevicePrimaryCtxRetain(&primaryCtx, iDev));
        CU_ASSERT(cuCtxSetCurrent(primaryCtx));

        cudaFuncGetAttributes(&unused, &stridingMemcpyKernel);
        cudaFuncGetAttributes(&unused, &fusedMemcpyKernel);
        cudaFuncGetAttributes(&unused, &spinKernelDevice);
        cudaFuncGetAttributes(&unused, &spinKernelDeviceMultistage);
        cudaFuncGetAttributes(&unused, &simpleCopyKernel);
        cudaFuncGetAttributes(&unused, &splitWarpCopyKernel);
        cudaFuncGetAttributes(&unused, &ptrChasingKernelSM);
        cudaFuncGetAttributes(&unused, &ptrChasingKernelTMA);
        cudaFuncGetAttributes(&unused, &multicastCopyKernel);
        cudaFuncGetAttributes(&unused, &memsetKernelDevice);
        cudaFuncGetAttributes(&unused, &memcmpKernelDevice);
        cudaFuncGetAttributes(&unused, &multicastMemcmpKernelDevice);
        cudaFuncGetAttributes(&unused, &tma_memcpy_kernel);
        cudaFuncGetAttributes(&unused, &tma_read_only_kernel);
        cudaFuncGetAttributes(&unused, &stridingReadOnlyKernel);
        cudaFuncGetAttributes(&unused, &stridingWriteOnlyKernel);
        cudaFuncGetAttributes(&unused, &verifyWritePattern);
        cudaFuncGetAttributes(&unused, &memclearKernelByWarpParityDevice);
        preloadLeKernels();

        CU_ASSERT(cuCtxSetCurrent(prevCtx));
        CU_ASSERT(cuDevicePrimaryCtxRelease(iDev));
    }
}



