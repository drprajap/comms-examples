# Quick Start: CU Masking Example

## Build and Run

### Fastest way (using Makefile):
```bash
cd /dev/data/diprajap/workspace/comms-examples
make -f Makefile_cu_masking
./cu_masking_overlap
```

### Alternative (using CMake):
```bash
cd /dev/data/diprajap/workspace/comms-examples
./build_cu_masking.sh
./build_cu_masking/cu_masking_overlap
```

### Direct compilation:
```bash
hipcc -std=c++17 -O3 cu_masking_overlap.hip -o cu_masking_overlap
./cu_masking_overlap
```

## What This Example Does

1. **Splits GPU CUs in half** - Creates two non-overlapping CU masks
2. **Creates two streams** - Each stream gets its own set of CUs
3. **Runs sequential test** - Baseline measurement (kernels run one after another)
4. **Runs concurrent test** - Both kernels run simultaneously on different CUs
5. **Compares performance** - Shows speedup from overlapping execution

## Expected Behavior

You should see approximately **2x speedup** when kernels overlap, demonstrating that they run concurrently on separate CUs.

## Files Created

- `cu_masking_overlap.hip` - Main example code
- `Makefile_cu_masking` - Simple build with Make
- `CMakeLists_cu_masking.txt` - CMake build configuration
- `build_cu_masking.sh` - CMake build script
- `README_cu_masking.md` - Detailed documentation
- `QUICKSTART_cu_masking.md` - This file

## Key Code Snippet

```cpp
// Create stream with specific CU mask
hipStream_t stream;
uint32_t cu_mask[10];  // Size depends on CU count
hipExtStreamCreateWithCUMask(&stream, num_words, cu_mask);

// Launch kernel on masked stream
kernel<<<blocks, threads, 0, stream>>>(...);
```

## Requirements

- AMD GPU (MI200/MI300 series recommended)
- ROCm 5.0+ (tested with 6.0+)
- Multiple CUs available (at least 4-8)

## Troubleshooting

If you see minimal overlap:
- Increase `kernel_iterations` in the code (currently 10000)
- Verify your GPU has sufficient CUs: `rocminfo | grep "Compute Unit"`

See `README_cu_masking.md` for detailed documentation.
