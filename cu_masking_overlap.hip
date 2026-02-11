// MIT License
//
// Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// This example demonstrates HIP CU (Compute Unit) masking to enable kernel overlap
// Key concepts:
// 1. Query device for total CU count
// 2. Create two streams with non-overlapping CU masks
// 3. Launch kernels concurrently on different CUs
// 4. Measure and demonstrate overlap using events

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#define HIP_CHECK(error)                                                   \
  do {                                                                     \
    hipError_t err = error;                                                \
    if (err != hipSuccess) {                                               \
      std::cerr << "HIP Error: " << hipGetErrorString(err) << " at "       \
                << __FILE__ << ":" << __LINE__ << std::endl;               \
      throw std::runtime_error(hipGetErrorString(err));                    \
    }                                                                      \
  } while (0)

// Simple compute-intensive kernel to demonstrate CU masking
__global__ void compute_kernel(float* data, int N, int iterations) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < N) {
    float value = data[idx];

    // Compute-intensive loop to make kernel run longer
    for (int i = 0; i < iterations; i++) {
      value = value * 1.01f + 0.5f;
      value = sqrtf(value);
    }

    data[idx] = value;
  }
}

// Helper function to print CU mask in binary format
void print_cu_mask(const uint32_t* mask, int num_words, int total_cus) {
  std::cout << "CU Mask (Total CUs: " << total_cus << "): ";

  for (int word = num_words - 1; word >= 0; word--) {
    std::bitset<32> bits(mask[word]);
    std::cout << bits;
    if (word > 0) std::cout << "_";
  }

  // Count enabled CUs
  int enabled_cus = 0;
  for (int i = 0; i < num_words; i++) {
    enabled_cus += __builtin_popcount(mask[i]);
  }
  std::cout << " (Enabled CUs: " << enabled_cus << ")" << std::endl;
}

// Create CU mask for first half of CUs
void create_first_half_mask(uint32_t* mask, int num_words, int total_cus) {
  memset(mask, 0, num_words * sizeof(uint32_t));

  int half_cus = total_cus / 2;

  for (int cu = 0; cu < half_cus; cu++) {
    int word_idx = cu / 32;
    int bit_idx = cu % 32;
    mask[word_idx] |= (1u << bit_idx);
  }
}

// Create CU mask for second half of CUs
void create_second_half_mask(uint32_t* mask, int num_words, int total_cus) {
  memset(mask, 0, num_words * sizeof(uint32_t));

  int half_cus = total_cus / 2;

  for (int cu = half_cus; cu < total_cus; cu++) {
    int word_idx = cu / 32;
    int bit_idx = cu % 32;
    mask[word_idx] |= (1u << bit_idx);
  }
}

int main(int argc, char* argv[]) {
  try {
    std::cout << "=== HIP CU Masking Overlap Example ===" << std::endl << std::endl;

    // Get device properties
    int device = 0;
    HIP_CHECK(hipSetDevice(device));

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    std::cout << "Device: " << props.name << std::endl;
    std::cout << "Compute Units: " << props.multiProcessorCount << std::endl;
    std::cout << std::endl;

    int total_cus = props.multiProcessorCount;

    // Calculate number of 32-bit words needed for CU mask
    int num_words = (total_cus + 31) / 32;

    // Allocate CU masks
    std::vector<uint32_t> mask1(num_words);
    std::vector<uint32_t> mask2(num_words);

    // Create non-overlapping masks (split CUs in half)
    create_first_half_mask(mask1.data(), num_words, total_cus);
    create_second_half_mask(mask2.data(), num_words, total_cus);

    std::cout << "Stream 1 ";
    print_cu_mask(mask1.data(), num_words, total_cus);

    std::cout << "Stream 2 ";
    print_cu_mask(mask2.data(), num_words, total_cus);
    std::cout << std::endl;

    // Create two streams with different CU masks
    hipStream_t stream1, stream2;
    std::cout << "Creating streams with CU masks..." << std::endl;
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream1, num_words, mask1.data()));
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream2, num_words, mask2.data()));
    std::cout << std::endl;

    // Prepare data
    int N = 1024 * 1024;  // 1M elements
    size_t size_bytes = N * sizeof(float);
    int kernel_iterations = 10000;  // Make kernels run longer

    float *d_data1, *d_data2;
    HIP_CHECK(hipMalloc(&d_data1, size_bytes));
    HIP_CHECK(hipMalloc(&d_data2, size_bytes));

    // Initialize data
    std::vector<float> h_data(N, 1.0f);
    HIP_CHECK(hipMemcpy(d_data1, h_data.data(), size_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_data2, h_data.data(), size_bytes, hipMemcpyHostToDevice));

    // Configure kernel launch parameters
    int threads_per_block = 256;
    int blocks = (N + threads_per_block - 1) / threads_per_block;

    std::cout << "Kernel configuration:" << std::endl;
    std::cout << "  Elements: " << N << std::endl;
    std::cout << "  Threads per block: " << threads_per_block << std::endl;
    std::cout << "  Blocks: " << blocks << std::endl;
    std::cout << "  Compute iterations per element: " << kernel_iterations << std::endl;
    std::cout << std::endl;

    // Create events for timing
    hipEvent_t start1, stop1, start2, stop2;
    hipEvent_t global_start, global_stop;

    HIP_CHECK(hipEventCreate(&start1));
    HIP_CHECK(hipEventCreate(&stop1));
    HIP_CHECK(hipEventCreate(&start2));
    HIP_CHECK(hipEventCreate(&stop2));
    HIP_CHECK(hipEventCreate(&global_start));
    HIP_CHECK(hipEventCreate(&global_stop));

    // =========================================================================
    // Test 1: Sequential execution (baseline - no overlap)
    // =========================================================================
    std::cout << "=== Test 1: Sequential Execution (Baseline) ===" << std::endl;

    HIP_CHECK(hipEventRecord(global_start, stream1));

    HIP_CHECK(hipEventRecord(start1, stream1));
    compute_kernel<<<blocks, threads_per_block, 0, stream1>>>(d_data1, N, kernel_iterations);
    HIP_CHECK(hipEventRecord(stop1, stream1));

    HIP_CHECK(hipStreamSynchronize(stream1));

    HIP_CHECK(hipEventRecord(start2, stream1));
    compute_kernel<<<blocks, threads_per_block, 0, stream1>>>(d_data2, N, kernel_iterations);
    HIP_CHECK(hipEventRecord(stop2, stream1));

    HIP_CHECK(hipEventRecord(global_stop, stream1));
    HIP_CHECK(hipStreamSynchronize(stream1));

    float time_kernel1_seq, time_kernel2_seq, time_total_seq;
    HIP_CHECK(hipEventElapsedTime(&time_kernel1_seq, start1, stop1));
    HIP_CHECK(hipEventElapsedTime(&time_kernel2_seq, start2, stop2));
    HIP_CHECK(hipEventElapsedTime(&time_total_seq, global_start, global_stop));

    std::cout << "  Kernel 1 time: " << time_kernel1_seq << " ms" << std::endl;
    std::cout << "  Kernel 2 time: " << time_kernel2_seq << " ms" << std::endl;
    std::cout << "  Total time: " << time_total_seq << " ms" << std::endl;
    std::cout << "  Sum of kernel times: " << (time_kernel1_seq + time_kernel2_seq) << " ms" << std::endl;
    std::cout << std::endl;

    // =========================================================================
    // Test 2: Concurrent execution with CU masking (overlapped)
    // =========================================================================
    std::cout << "=== Test 2: Concurrent Execution with CU Masking ===" << std::endl;

    HIP_CHECK(hipEventRecord(global_start, 0));

    // Launch on stream 1 (first half of CUs)
    HIP_CHECK(hipEventRecord(start1, stream1));
    compute_kernel<<<blocks, threads_per_block, 0, stream1>>>(d_data1, N, kernel_iterations);
    HIP_CHECK(hipEventRecord(stop1, stream1));

    // Launch on stream 2 (second half of CUs) - should run concurrently
    HIP_CHECK(hipEventRecord(start2, stream2));
    compute_kernel<<<blocks, threads_per_block, 0, stream2>>>(d_data2, N, kernel_iterations);
    HIP_CHECK(hipEventRecord(stop2, stream2));

    HIP_CHECK(hipEventRecord(global_stop, 0));

    // Wait for both streams to complete
    HIP_CHECK(hipStreamSynchronize(stream1));
    HIP_CHECK(hipStreamSynchronize(stream2));
    HIP_CHECK(hipDeviceSynchronize());

    float time_kernel1_par, time_kernel2_par, time_total_par;
    HIP_CHECK(hipEventElapsedTime(&time_kernel1_par, start1, stop1));
    HIP_CHECK(hipEventElapsedTime(&time_kernel2_par, start2, stop2));
    HIP_CHECK(hipEventElapsedTime(&time_total_par, global_start, global_stop));

    std::cout << "  Kernel 1 time: " << time_kernel1_par << " ms" << std::endl;
    std::cout << "  Kernel 2 time: " << time_kernel2_par << " ms" << std::endl;
    std::cout << "  Total time: " << time_total_par << " ms" << std::endl;
    std::cout << "  Sum of kernel times: " << (time_kernel1_par + time_kernel2_par) << " ms" << std::endl;
    std::cout << std::endl;

    // =========================================================================
    // Analysis
    // =========================================================================
    std::cout << "=== Overlap Analysis ===" << std::endl;

    float sequential_sum = time_kernel1_seq + time_kernel2_seq;
    float overlap_amount = (time_kernel1_par + time_kernel2_par) - time_total_par;
    float overlap_percentage = (overlap_amount / sequential_sum) * 100.0f;
    float speedup = time_total_seq / time_total_par;

    std::cout << "  Sequential total time: " << time_total_seq << " ms" << std::endl;
    std::cout << "  Parallel total time: " << time_total_par << " ms" << std::endl;
    std::cout << "  Time saved: " << (time_total_seq - time_total_par) << " ms" << std::endl;
    std::cout << "  Speedup: " << speedup << "x" << std::endl;
    std::cout << "  Overlap amount: " << overlap_amount << " ms" << std::endl;
    std::cout << "  Overlap percentage: " << overlap_percentage << "%" << std::endl;

    if (speedup > 1.2f) {
      std::cout << "\n  ✓ SUCCESS: Significant overlap achieved!" << std::endl;
    } else if (speedup > 1.05f) {
      std::cout << "\n  ⚠ PARTIAL: Some overlap detected, but limited" << std::endl;
      std::cout << "    Consider increasing kernel_iterations for longer-running kernels" << std::endl;
    } else {
      std::cout << "\n  ✗ WARNING: Minimal overlap detected" << std::endl;
      std::cout << "    Kernels may be too short or CU masking not effective" << std::endl;
    }
    std::cout << std::endl;

    // Cleanup
    HIP_CHECK(hipEventDestroy(start1));
    HIP_CHECK(hipEventDestroy(stop1));
    HIP_CHECK(hipEventDestroy(start2));
    HIP_CHECK(hipEventDestroy(stop2));
    HIP_CHECK(hipEventDestroy(global_start));
    HIP_CHECK(hipEventDestroy(global_stop));

    HIP_CHECK(hipFree(d_data1));
    HIP_CHECK(hipFree(d_data2));

    HIP_CHECK(hipStreamDestroy(stream1));
    HIP_CHECK(hipStreamDestroy(stream2));

    std::cout << "Example completed successfully!" << std::endl;

  } catch (const std::exception& e) {
    std::cerr << "Exception: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
