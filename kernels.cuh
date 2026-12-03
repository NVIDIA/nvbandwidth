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

#ifndef KERNELS_CUH_
#define KERNELS_CUH_

#include <cuda.h>
#include <vector_types.h>
#include "common.h"
#include "inline_common.h"

const unsigned long long DEFAULT_SPIN_KERNEL_TIMEOUT_MS = 10000ULL;   // 10 seconds

// SM count available to work launched on `stream`. For green-context streams this
// is the provisioned SM partition; for ordinary streams it is the full device.
int smCountForStream(CUstream stream);

// Grid the SM read or copy kernel launches, and the copy size it covers. The
// launcher takes this from the descriptor, so it is derived once per copy.
SmGeometry smReadPlan(size_t copySize, int numSm, unsigned int threadsPerBlock);
SmGeometry smCopyPlan(size_t copySize, int numSm, unsigned int threadsPerBlock,
                      unsigned int concurrentCopies);

// A copy set larger than this falls back to one launch per pair. FusedCopyPtrs
// travels as a kernel parameter, so 128 pairs costs 2 KiB on every launch.
constexpr unsigned int kMaxFusedPairs = 128;

struct FusedCopyPtrs {
    uint4 *dst[kMaxFusedPairs];
    uint4 *src[kMaxFusedPairs];
};

size_t copyKernel(MemcpyDescriptor &desc);
// Copies every src/dst pair from one grid, so no pair waits for another to
// release the SMs.
size_t copyKernelFused(MemcpyDescriptor &desc, const std::vector<CUdeviceptr> &dsts,
                       const std::vector<CUdeviceptr> &srcs);
size_t copyKernelSplitWarp(MemcpyDescriptor &desc);
size_t copyKernelTMA(MemcpyDescriptor &desc);
size_t readOnlyKernel(MemcpyDescriptor &desc, CUdeviceptr* d_crc_out = nullptr);
size_t readOnlyKernelTMA(MemcpyDescriptor &desc, CUdeviceptr* d_crc_out = nullptr);
size_t writeOnlyKernel(MemcpyDescriptor &desc);
// Block count for the write-only kernel. The launcher, the copy-size adjustment
// and the pattern verifier must all derive the same thread grid, so they share
// this. Idempotent in copySize: re-deriving from an already-truncated size
// yields the same count.
unsigned int writeOnlyBlockCount(size_t copySize, int numSm, unsigned int threadsPerBlock,
                                 unsigned int blocksPerSm);
CUresult verifyWriteOnlyKernel(CUstream stream, CUdeviceptr dstBuffer, size_t numElements,
                                unsigned int numThreadPerBlock, unsigned int blocksPerSm,
                                unsigned int expectedIteration, CUdeviceptr d_errorCount);

size_t multicastCopy(CUdeviceptr dstBuffer, CUdeviceptr srcBuffer, size_t size, CUstream stream, unsigned long long loopCount);
CUresult spinKernel(volatile int *latch, CUstream stream, unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
CUresult spinKernelMultistage(volatile int *latch1, volatile int *latch2, CUstream stream, unsigned long long timeoutMs = DEFAULT_SPIN_KERNEL_TIMEOUT_MS);
void preloadKernels(int deviceCount);

// Kernel function type for pointer chasing
using PtrChasingKernel = void (*)(CUstream stream, void* data, size_t size,
                                           unsigned int accesses, unsigned int targetBlock, unsigned int smCount);

void launchPtrChasingKernelSM(CUstream stream, void* data, size_t size,
                               unsigned int accesses, unsigned int targetBlock, unsigned int smCount);
void launchPtrChasingKernelTMA(CUstream stream, void* data, size_t size,
                                unsigned int accesses, unsigned int targetBlock, unsigned int smCount);

double latencyPtrChaseKernel(const int srcId, void* data, size_t size, unsigned long long latencyMemAccessCnt,
                              unsigned smCount, PtrChasingKernel kernel);
CUresult memsetKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements);
CUresult memcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag);
CUresult multicastMemcmpKernel(CUstream stream, CUdeviceptr buffer, CUdeviceptr pattern, unsigned long long num_elements, unsigned int num_pattern_elements, CUdeviceptr errorFlag);

CUresult memclearKernelByWarpParity(CUstream stream, CUdeviceptr buffer, size_t size, bool clearOddWarpIndexed);
#endif  // KERNELS_CUH_
