# HIP CU Masking Overlap Example

This example demonstrates how to use HIP's Compute Unit (CU) masking API to enable concurrent kernel execution with guaranteed hardware isolation.

## Overview

The example shows:
1. **Query device properties** - Get total CU count from the GPU
2. **Create CU masks** - Split CUs into two non-overlapping sets
3. **Configure streams** - Apply different CU masks to different HIP streams
4. **Launch concurrent kernels** - Run kernels simultaneously on separate CUs
5. **Measure overlap** - Compare sequential vs. concurrent execution times

## Key Concepts

### Compute Unit (CU) Masking

CU masking allows you to partition GPU compute units between different workloads:
- **Isolation**: Kernels on different masks don't compete for the same CUs
- **Overlap**: Enables true concurrent execution of multiple kernels
- **Control**: Fine-grained resource allocation for multi-stream applications

### API Used

```cpp
// Create stream with CU mask
hipError_t hipExtStreamCreateWithCUMask(hipStream_t* stream, uint32_t cuMaskSize, const uint32_t* cuMask);

// Get CU mask from stream (optional)
hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t cuMaskSize, uint32_t* cuMask);
```

The mask is a bit array where each bit represents one CU:
- Bit = 1: CU is enabled for this stream
- Bit = 0: CU is disabled for this stream

## Building

### Option 1: Using Makefile (Simple)

```bash
make -f Makefile_cu_masking
./cu_masking_overlap
```

### Option 2: Using CMake (Recommended)

```bash
./build_cu_masking.sh
./build_cu_masking/cu_masking_overlap
```

### Option 3: Direct Compilation

```bash
hipcc -std=c++17 -O3 cu_masking_overlap.hip -o cu_masking_overlap
./cu_masking_overlap
```

## Expected Output

The example performs two tests:

1. **Sequential Execution**: Runs two kernels one after another on a single stream
2. **Concurrent Execution**: Runs two kernels simultaneously using CU masking

Example output:
```
=== HIP CU Masking Overlap Example ===

Device: AMD Instinct MI300X
Compute Units: 304

Stream 1 CU Mask (Total CUs: 304): 00..0011111111_11111111_11111111_11111111 (Enabled CUs: 152)
Stream 2 CU Mask (Total CUs: 304): 11111111_11111111_11111111_11111111..00000 (Enabled CUs: 152)

=== Test 1: Sequential Execution (Baseline) ===
  Kernel 1 time: 145.2 ms
  Kernel 2 time: 147.8 ms
  Total time: 293.0 ms

=== Test 2: Concurrent Execution with CU Masking ===
  Kernel 1 time: 147.5 ms
  Kernel 2 time: 149.1 ms
  Total time: 150.3 ms

=== Overlap Analysis ===
  Sequential total time: 293.0 ms
  Parallel total time: 150.3 ms
  Time saved: 142.7 ms
  Speedup: 1.95x
  Overlap amount: 146.3 ms
  Overlap percentage: 49.9%

  ✓ SUCCESS: Significant overlap achieved!
```

## Interpreting Results

### Good Overlap Indicators:
- **Speedup close to 2x**: Near-perfect overlap when both kernels use half the CUs
- **Total time ≈ max(kernel1, kernel2)**: Indicates concurrent execution
- **Overlap percentage > 40%**: Significant portion of kernels overlapped

### Limited Overlap:
- **Speedup < 1.2x**: Kernels too short or system limitations
- Consider increasing `kernel_iterations` for longer-running kernels
- Check for memory bandwidth bottlenecks

## Use Cases

CU masking is useful for:
- **Compute-Communication Overlap**: Run computation on some CUs while others handle communication
- **Multi-Priority Workloads**: Dedicate CUs to high-priority tasks
- **Resource Isolation**: Prevent interference between different application components
- **Workgroup Specialization**: Assign specific CU sets to different kernel types

## Requirements

- **ROCm**: 5.0 or later (tested with ROCm 6.0+)
- **Hardware**: AMD GPU with multiple CUs (MI200/MI300 series recommended)
- **Compiler**: hipcc from ROCm toolkit

## Advanced Usage

To experiment with different CU partitions, modify the mask creation functions:

```cpp
// Example: 3/4 vs 1/4 split instead of 1/2 vs 1/2
void create_75percent_mask(uint32_t* mask, int num_words, int total_cus) {
  int three_quarters = (total_cus * 3) / 4;
  for (int cu = 0; cu < three_quarters; cu++) {
    int word_idx = cu / 32;
    int bit_idx = cu % 32;
    mask[word_idx] |= (1u << bit_idx);
  }
}
```

## Troubleshooting

**Issue**: No overlap detected (speedup ≈ 1.0x)
- **Solution**: Increase `kernel_iterations` to make kernels longer
- Check that GPU has sufficient CUs (needs at least 4-8 CUs)

**Issue**: Compilation errors with `hipExtStreamSetCUMask`
- **Solution**: Ensure ROCm version supports CU masking (5.0+)
- Include `<hip/hip_ext.h>` header

**Issue**: Performance degradation compared to sequential
- **Solution**: Each stream only gets half the CUs, so individual kernels may be slower
- This is expected; the benefit is in total throughput when running both

## Related Examples

- `main.hip` - Basic HIP kernel example
- `gpu_mpi.cpp` - Multi-GPU MPI communication
- `shmem/` - Shared memory examples

## References

- [HIP API Documentation](https://rocmdocs.amd.com/projects/HIP/en/latest/)
- [ROCm Developer Documentation](https://rocmdocs.amd.com/)
- AMD GPU Architecture Guides

## License

MIT License - See file header for full license text.
