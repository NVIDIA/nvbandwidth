## Changelog

### nvbandwidth 1.0.0
New Features:
 * The Copy Engine can copy to and from Compute Fabric Transport endpoints,
   which only the TMA initiator could reach before. Copies are dispatched
   through cuFabricCpyBatchAsync on CUDA 13.5 and later, with one endpoint
   operand per copy, and waive on older toolkits.
 * New tests host_to_device_memcpy_tma and device_to_host_memcpy_tma.
 * New test device_local_read_tma.

Improvements:
 * Improved accuracy of the device-local tests, which now report device
   memory bandwidth rather than partly measuring L2 reuse.
 * Device-local grids are sized from the buffer, each launch runs one copy
   pass, each block covers a contiguous span, and the TMA copy tile and SM
   copy block were retuned.
 * The one-to-all SM copies are issued from a single fused grid, divided
   among the copies that share a device.
 * Total suite execution time is reported in text and JSON output.
 * README documents the TMA transfer variants and the --force-le-variant and
   --force-raw-pointer options.

Bug Fixes:
 * The TMA copy hints evict_last on its source reads only when the copy stays
   on one device, since a peer read has no local dirty lines to make room for.
 * Stub the Compute Fabric Transport kernels missing from pre-Blackwell
   cubins, and preload them in every build.
 * The read-only warmup no longer leaks its verification buffer.

### nvbandwidth 0.8
Bug Fixes:
 * Device Latency Test Accuracy:
   * Fixed an issue where the device_to_device_latency test was incorrectly
     reporting host-device latency instead of device-to-device latency.
   * Host-device latency reports now correctly reflect C2C or PCIe latency
   depending on the system, while device-to-device latency reports focus on
	NVLINK or equivalent inter-device connections.
 * Adjust buffer size threshold use to select which copy kernel is used, for
	more accurate measurements.
 * Add host name to json output
 * Updated README
