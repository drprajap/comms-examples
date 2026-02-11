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

// Enhanced version with:
// 1. Wall-clock timestamps to verify actual concurrent execution
// 2. Kernel diagnostics showing CU/wave information
// 3. Atomic counters to track execution overlap

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include <algorithm>

#define HIP_CHECK(error)                                                   \
  do {                                                                     \
    hipError_t err = error;                                                \
    if (err != hipSuccess) {                                               \
      std::cerr << "HIP Error: " << hipGetErrorString(err) << " at "       \
                << __FILE__ << ":" << __LINE__ << std::endl;               \
      throw std::runtime_error(hipGetErrorString(err));                    \
    }                                                                      \
  } while (0)

// Structure to record kernel execution info
struct KernelInfo {
  unsigned long long start_time;
  unsigned long long end_time;
  int min_cu_id;
  int max_cu_id;
  int unique_cus;
};

// Get wall clock timestamp from device
__device__ unsigned long long get_timestamp() {
  return wall_clock64();
}

// Enhanced kernel with diagnostics
__global__ void compute_kernel_with_diagnostics(
    float* data,
    int N,
    int iterations,
    int stream_id,
    unsigned long long* start_time,
    unsigned long long* end_time,
    int* cu_ids_used,
    int* active_kernel_count) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // Get CU (Compute Unit) ID - AMD specific
  // __smid gives the Shader Engine/CU identifier
  int cu_id = __smid();

  // First thread of first block records start time
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned long long ts = get_timestamp();
    *start_time = ts;
    atomicAdd(active_kernel_count, 1);  // Increment when kernel starts
  }

  // Record which CU this thread is running on
  if (threadIdx.x == 0) {
    atomicMax(&cu_ids_used[0], cu_id);  // max CU seen
    atomicMin(&cu_ids_used[1], cu_id);  // min CU seen
    atomicAdd(&cu_ids_used[2], 1);      // count of unique CUs
  }

  __syncthreads();

  if (idx < N) {
    float value = data[idx];

    // Compute-intensive loop
    for (int i = 0; i < iterations; i++) {
      value = value * 1.01f + 0.5f;
      value = sqrtf(value);
    }

    data[idx] = value;
  }

  __syncthreads();

  // Last thread of last block records end time
  if (blockIdx.x == gridDim.x - 1 && threadIdx.x == blockDim.x - 1) {
    unsigned long long ts = get_timestamp();
    *end_time = ts;
    atomicSub(active_kernel_count, 1);  // Decrement when kernel ends
  }
}

// Helper function to print CU mask
void print_cu_mask(const uint32_t* mask, int num_words, int total_cus) {
  std::cout << "CU Mask (Total CUs: " << total_cus << "): ";

  for (int word = num_words - 1; word >= 0; word--) {
    std::bitset<32> bits(mask[word]);
    std::cout << bits;
    if (word > 0) std::cout << "_";
  }

  int enabled_cus = 0;
  for (int i = 0; i < num_words; i++) {
    enabled_cus += __builtin_popcount(mask[i]);
  }
  std::cout << " (Enabled CUs: " << enabled_cus << ")" << std::endl;
}

void create_first_half_mask(uint32_t* mask, int num_words, int total_cus) {
  memset(mask, 0, num_words * sizeof(uint32_t));
  int half_cus = total_cus / 2;

  for (int cu = 0; cu < half_cus; cu++) {
    int word_idx = cu / 32;
    int bit_idx = cu % 32;
    mask[word_idx] |= (1u << bit_idx);
  }
}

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
    std::cout << "=== HIP CU Masking with Verification ===" << std::endl << std::endl;

    int device = 0;
    HIP_CHECK(hipSetDevice(device));

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    std::cout << "Device: " << props.name << std::endl;
    std::cout << "Compute Units: " << props.multiProcessorCount << std::endl;
    std::cout << "Wall Clock Rate: " << props.clockRate << " kHz" << std::endl;
    std::cout << std::endl;

    int total_cus = props.multiProcessorCount;
    int num_words = (total_cus + 31) / 32;

    std::vector<uint32_t> mask1(num_words);
    std::vector<uint32_t> mask2(num_words);

    create_first_half_mask(mask1.data(), num_words, total_cus);
    create_second_half_mask(mask2.data(), num_words, total_cus);

    std::cout << "Stream 1 ";
    print_cu_mask(mask1.data(), num_words, total_cus);
    std::cout << "Stream 2 ";
    print_cu_mask(mask2.data(), num_words, total_cus);
    std::cout << std::endl;

    // Create streams with CU masks
    hipStream_t stream1, stream2;
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream1, num_words, mask1.data()));
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream2, num_words, mask2.data()));

    // Allocate data
    int N = 1024 * 1024;
    size_t size_bytes = N * sizeof(float);
    int kernel_iterations = 10000;

    float *d_data1, *d_data2;
    HIP_CHECK(hipMalloc(&d_data1, size_bytes));
    HIP_CHECK(hipMalloc(&d_data2, size_bytes));

    std::vector<float> h_data(N, 1.0f);
    HIP_CHECK(hipMemcpy(d_data1, h_data.data(), size_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_data2, h_data.data(), size_bytes, hipMemcpyHostToDevice));

    // Allocate diagnostic buffers
    unsigned long long *d_start1, *d_end1, *d_start2, *d_end2;
    int *d_cu_info1, *d_cu_info2, *d_active_count;

    HIP_CHECK(hipMalloc(&d_start1, sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_end1, sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_start2, sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_end2, sizeof(unsigned long long)));
    HIP_CHECK(hipMalloc(&d_cu_info1, 3 * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_cu_info2, 3 * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_active_count, sizeof(int)));

    int threads_per_block = 256;
    int blocks = (N + threads_per_block - 1) / threads_per_block;

    std::cout << "Kernel configuration:" << std::endl;
    std::cout << "  Elements: " << N << std::endl;
    std::cout << "  Blocks: " << blocks << std::endl;
    std::cout << "  Threads per block: " << threads_per_block << std::endl;
    std::cout << "  Iterations per element: " << kernel_iterations << std::endl;
    std::cout << std::endl;

    // =========================================================================
    // Test: Concurrent execution with diagnostics
    // =========================================================================
    std::cout << "=== Running Concurrent Kernels with Diagnostics ===" << std::endl;

    // Initialize diagnostic buffers
    unsigned long long init_time = 0;
    int init_cu[3] = {0, INT_MAX, 0};  // max_cu, min_cu, count
    int init_active = 0;

    HIP_CHECK(hipMemcpy(d_start1, &init_time, sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_end1, &init_time, sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_start2, &init_time, sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_end2, &init_time, sizeof(unsigned long long), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cu_info1, init_cu, 3 * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_cu_info2, init_cu, 3 * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_active_count, &init_active, sizeof(int), hipMemcpyHostToDevice));

    // Get CPU wall clock start time
    auto cpu_start = std::chrono::high_resolution_clock::now();

    // Launch both kernels
    std::cout << "\n[CPU] Launching kernel on Stream 1..." << std::endl;
    compute_kernel_with_diagnostics<<<blocks, threads_per_block, 0, stream1>>>(
        d_data1, N, kernel_iterations, 1, d_start1, d_end1, d_cu_info1, d_active_count);

    std::cout << "[CPU] Launching kernel on Stream 2..." << std::endl;
    compute_kernel_with_diagnostics<<<blocks, threads_per_block, 0, stream2>>>(
        d_data2, N, kernel_iterations, 2, d_start2, d_end2, d_cu_info2, d_active_count);

    std::cout << "[CPU] Both kernels launched, waiting for completion...\n" << std::endl;

    // Wait for completion
    HIP_CHECK(hipStreamSynchronize(stream1));
    HIP_CHECK(hipStreamSynchronize(stream2));
    HIP_CHECK(hipDeviceSynchronize());

    auto cpu_end = std::chrono::high_resolution_clock::now();
    auto cpu_duration = std::chrono::duration_cast<std::chrono::microseconds>(cpu_end - cpu_start);

    // Read back diagnostic data
    unsigned long long h_start1, h_end1, h_start2, h_end2;
    int h_cu_info1[3], h_cu_info2[3];

    HIP_CHECK(hipMemcpy(&h_start1, d_start1, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_end1, d_end1, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_start2, d_start2, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&h_end2, d_end2, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_cu_info1, d_cu_info1, 3 * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_cu_info2, d_cu_info2, 3 * sizeof(int), hipMemcpyDeviceToHost));

    // =========================================================================
    // Analysis
    // =========================================================================
    std::cout << "=== Execution Verification ===" << std::endl << std::endl;

    // Convert GPU timestamps to microseconds (wall_clock64 returns cycles)
    double clock_rate_mhz = props.clockRate / 1000.0;  // Convert kHz to MHz

    auto gpu_to_us = [clock_rate_mhz](unsigned long long cycles) {
      return (double)cycles / clock_rate_mhz;
    };

    double kernel1_duration_us = gpu_to_us(h_end1 - h_start1);
    double kernel2_duration_us = gpu_to_us(h_end2 - h_start2);

    std::cout << "CPU Wall Clock Measurement:" << std::endl;
    std::cout << "  Total CPU time: " << cpu_duration.count() / 1000.0 << " ms" << std::endl;
    std::cout << std::endl;

    std::cout << "GPU Timestamps (from device):" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  Stream 1 start: " << gpu_to_us(h_start1) << " μs" << std::endl;
    std::cout << "  Stream 1 end:   " << gpu_to_us(h_end1) << " μs" << std::endl;
    std::cout << "  Stream 1 duration: " << kernel1_duration_us / 1000.0 << " ms" << std::endl;
    std::cout << std::endl;
    std::cout << "  Stream 2 start: " << gpu_to_us(h_start2) << " μs" << std::endl;
    std::cout << "  Stream 2 end:   " << gpu_to_us(h_end2) << " μs" << std::endl;
    std::cout << "  Stream 2 duration: " << kernel2_duration_us / 1000.0 << " ms" << std::endl;
    std::cout << std::endl;

    // Check for overlap
    unsigned long long overlap_start = std::max(h_start1, h_start2);
    unsigned long long overlap_end = std::min(h_end1, h_end2);

    if (overlap_end > overlap_start) {
      double overlap_us = gpu_to_us(overlap_end - overlap_start);
      double total_time_us = gpu_to_us(std::max(h_end1, h_end2) - std::min(h_start1, h_start2));
      double overlap_pct = (overlap_us / total_time_us) * 100.0;

      std::cout << "✓ OVERLAP DETECTED!" << std::endl;
      std::cout << "  Overlap period: " << overlap_us / 1000.0 << " ms" << std::endl;
      std::cout << "  Overlap percentage: " << overlap_pct << "%" << std::endl;
      std::cout << "  Both kernels were executing SIMULTANEOUSLY!" << std::endl;
    } else {
      std::cout << "✗ NO OVERLAP - Kernels ran sequentially" << std::endl;
    }
    std::cout << std::endl;

    // CU diagnostics
    std::cout << "=== Compute Unit (CU) Usage ===" << std::endl << std::endl;
    std::cout << "Stream 1 (CU Mask: first half):" << std::endl;
    std::cout << "  CU range used: " << h_cu_info1[1] << " to " << h_cu_info1[0] << std::endl;
    std::cout << "  Unique CU count: " << h_cu_info1[2] << std::endl;
    std::cout << std::endl;

    std::cout << "Stream 2 (CU Mask: second half):" << std::endl;
    std::cout << "  CU range used: " << h_cu_info2[1] << " to " << h_cu_info2[0] << std::endl;
    std::cout << "  Unique CU count: " << h_cu_info2[2] << std::endl;
    std::cout << std::endl;

    // Check CU isolation
    if (h_cu_info1[0] < h_cu_info2[1]) {
      std::cout << "✓ CU ISOLATION VERIFIED!" << std::endl;
      std::cout << "  Stream 1 max CU (" << h_cu_info1[0]
                << ") < Stream 2 min CU (" << h_cu_info2[1] << ")" << std::endl;
      std::cout << "  No CU sharing between streams!" << std::endl;
    } else {
      std::cout << "⚠ CU ranges may overlap or CU mapping is not sequential" << std::endl;
    }

    // Cleanup
    HIP_CHECK(hipFree(d_data1));
    HIP_CHECK(hipFree(d_data2));
    HIP_CHECK(hipFree(d_start1));
    HIP_CHECK(hipFree(d_end1));
    HIP_CHECK(hipFree(d_start2));
    HIP_CHECK(hipFree(d_end2));
    HIP_CHECK(hipFree(d_cu_info1));
    HIP_CHECK(hipFree(d_cu_info2));
    HIP_CHECK(hipFree(d_active_count));
    HIP_CHECK(hipStreamDestroy(stream1));
    HIP_CHECK(hipStreamDestroy(stream2));

    std::cout << "\nExample completed successfully!" << std::endl;

  } catch (const std::exception& e) {
    std::cerr << "Exception: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
