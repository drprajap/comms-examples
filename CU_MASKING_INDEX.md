# HIP CU Masking Example - Complete Package

This directory contains a complete, standalone example demonstrating HIP Compute Unit (CU) masking for overlapping kernel execution.

## 📁 Files Overview

### Core Implementation
- **`cu_masking_overlap.hip`** (12K) - Main C++ example demonstrating CU masking
  - Creates two streams with non-overlapping CU masks
  - Runs compute kernels concurrently on separate CUs
  - Measures and compares sequential vs. concurrent execution
  - Shows 2x speedup from kernel overlap

### Build System
- **`Makefile_cu_masking`** (1.1K) - Simple Makefile for quick builds
- **`CMakeLists_cu_masking.txt`** (2.2K) - CMake configuration
- **`build_cu_masking.sh`** (650B) - Automated CMake build script

### Documentation
- **`QUICKSTART_cu_masking.md`** (2.0K) - Quick start guide
- **`README_cu_masking.md`** (5.1K) - Detailed documentation with API reference
- **`CU_MASKING_INDEX.md`** - This file

### Utilities
- **`visualize_cu_masking.py`** (2.2K) - Python script to visualize CU partitioning
- **`cu_masking_overlap`** (52K) - Compiled executable (after build)

## 🚀 Quick Start

```bash
# Option 1: Using Makefile (Recommended for quick testing)
make -f Makefile_cu_masking
./cu_masking_overlap

# Option 2: Using CMake
./build_cu_masking.sh
./build_cu_masking/cu_masking_overlap

# Option 3: Direct compilation
hipcc -std=c++17 -O3 cu_masking_overlap.hip -o cu_masking_overlap
./cu_masking_overlap

# Visualize the concept
python3 visualize_cu_masking.py
```

## 📊 What This Example Demonstrates

### Core Concepts
1. **CU Query** - Get total compute units from GPU
2. **Mask Creation** - Build bit masks for CU partitioning
3. **Stream Creation** - Create streams with specific CU masks
4. **Concurrent Execution** - Run kernels simultaneously on different CUs
5. **Performance Analysis** - Measure and quantify overlap benefits

### Key HIP APIs Used
```cpp
// Query device CUs
hipGetDeviceProperties(&props, device);
int total_cus = props.multiProcessorCount;

// Create stream with CU mask
uint32_t cu_mask[num_words];
hipExtStreamCreateWithCUMask(&stream, num_words, cu_mask);

// Launch on masked stream
kernel<<<blocks, threads, 0, stream>>>(...);
```

## 📈 Expected Results

The example runs two tests:

1. **Sequential Baseline**: Kernels run one after another (~200ms total)
2. **Concurrent with CU Masking**: Kernels overlap (~100ms total)

Expected output:
```
=== Overlap Analysis ===
  Sequential total time: 293.0 ms
  Parallel total time: 150.3 ms
  Speedup: 1.95x
  Overlap percentage: 49.9%

  ✓ SUCCESS: Significant overlap achieved!
```

## 🎯 Use Cases

CU masking is valuable for:

- **Compute-Communication Overlap**
  - Dedicate CUs to communication while others compute
  - Essential for distributed training and inference

- **Multi-Priority Workloads**
  - Isolate critical tasks from background work
  - Guarantee resources for high-priority kernels

- **Workgroup Specialization**
  - Assign producer tasks to some CUs
  - Assign consumer tasks to other CUs
  - Enable fine-grained pipelining

- **Multi-Tenant Scenarios**
  - Partition GPU among multiple applications
  - Provide performance isolation

## 🔧 System Requirements

- **Hardware**: AMD GPU with multiple CUs
  - MI300X: 304 CUs (Recommended)
  - MI250X: 110 CUs
  - MI210: 104 CUs
  - Minimum: 4-8 CUs for meaningful demonstration

- **Software**:
  - ROCm 5.0+ (tested with 6.0+)
  - hipcc compiler
  - CMake 3.21+ (for CMake build)
  - Python 3 (for visualization script)

## 📚 Documentation Flow

1. **Start here**: `QUICKSTART_cu_masking.md` - Get up and running fast
2. **Understand**: `visualize_cu_masking.py` - Visual explanation
3. **Deep dive**: `README_cu_masking.md` - Complete API reference and analysis
4. **Study code**: `cu_masking_overlap.hip` - Annotated implementation

## 🐛 Troubleshooting

### Build Issues
```bash
# Error: hipExtStreamCreateWithCUMask not found
# Solution: Update ROCm to 5.0+

# Error: No such file or directory
# Solution: Ensure you're in /dev/data/diprajap/workspace/comms-examples
```

### Runtime Issues
```bash
# Minimal overlap detected (speedup < 1.2x)
# Solution 1: Increase kernel_iterations in code (line 158)
# Solution 2: Verify GPU has enough CUs: rocminfo | grep "Compute Unit"
```

## 🔗 Related Examples

In this repository:
- `main.hip` - Basic HIP kernel example
- `gpu_mpi.cpp` - Multi-GPU with MPI
- `shmem/` - Shared memory examples

External references:
- ROCm Documentation: https://rocmdocs.amd.com/
- HIP Programming Guide: https://rocmdocs.amd.com/projects/HIP/
- Iris Framework: `/dev/data/diprajap/workspace/iris/` (Multi-GPU RMA)

## 📝 Code Organization

```
cu_masking_overlap.hip structure:
├── Headers & Error checking macro
├── compute_kernel() - Simple compute-intensive kernel
├── Helper functions for CU mask creation
│   ├── print_cu_mask()
│   ├── create_first_half_mask()
│   └── create_second_half_mask()
└── main()
    ├── Device query
    ├── Mask creation
    ├── Stream creation with masks
    ├── Test 1: Sequential execution (baseline)
    ├── Test 2: Concurrent execution (overlap)
    └── Performance analysis and reporting
```

## 💡 Extending the Example

### Try Different CU Splits
Modify mask creation for different partitions:
- 75/25 split instead of 50/50
- Three streams with 33/33/33 split
- Dynamic mask adjustment

### Add More Kernels
- Compare different kernel types (memory-bound vs. compute-bound)
- Test with 3+ concurrent streams
- Mix short and long-running kernels

### Add Profiling
- Integrate ROCm profiler
- Measure memory bandwidth utilization
- Track CU occupancy per stream

## ✅ Validation

To verify the example works correctly:

```bash
# Build
make -f Makefile_cu_masking

# Run
./cu_masking_overlap

# Check for success
# Look for: "✓ SUCCESS: Significant overlap achieved!"
# Expected speedup: 1.5x - 2.0x
```

## 📄 License

MIT License - Copyright (c) 2024-2025 Advanced Micro Devices, Inc.
See file headers for complete license text.

## 🤝 Contributing

This is a standalone example in the comms-examples repository.
For questions or improvements, refer to the main repository documentation.

---

**Created**: February 2026
**ROCm Version**: 7.1.0
**Tested on**: AMD Instinct MI300X
