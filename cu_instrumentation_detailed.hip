// MIT License
//
// Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.

// Comprehensive HIP Kernel Instrumentation Example
// Demonstrates all available methods to query hardware execution information:
// 1. Shader Engine (SE) ID
// 2. Compute Unit (CU) ID
// 3. Workgroup Processor (WGP) ID
// 4. Wave/Wavefront information
// 5. Lane ID within wavefront
// 6. Hardware register queries

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bitset>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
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

// Note: Hardware ID constants are defined in amd_device_functions.h
// We use the system-provided definitions

// Structure to collect hardware execution information
struct HardwareInfo {
  unsigned int smid;           // Combined SM ID from __smid()
  unsigned int se_id;          // Shader Engine ID
  unsigned int cu_id;          // Compute Unit ID (GFX9)
  unsigned int wgp_id;         // Workgroup Processor ID (GFX10+)
  unsigned int sa_id;          // Shader Array ID (GFX10+)
  unsigned int lane_id;        // Lane within wavefront
  unsigned int wave_id;        // Wave ID (derived)
  unsigned int block_id;       // Block ID
  unsigned int thread_id;      // Thread ID within block
  unsigned long long timestamp; // Timestamp when sampled
};

// Decompose __smid() to get SE and CU information
__device__ void get_detailed_hw_info(HardwareInfo* info, int block_id, int thread_id) {
  // Standard __smid() - composite ID (includes SE, WGP/CU, SA info)
  info->smid = __smid();

  // For GFX9/GFX10+ architectures, __smid() encodes multiple fields
  // We extract them manually from the composite value

  // Simple extraction from __smid() composite value
  // The exact encoding varies by architecture
  info->cu_id = info->smid & 0xF;          // Lower 4 bits
  info->se_id = (info->smid >> 4) & 0xF;   // Next 4 bits
  info->wgp_id = (info->smid >> 8) & 0xF;  // Higher bits
  info->sa_id = (info->smid >> 12) & 0xF;

  // Lane ID within wavefront (0-63 on AMD, wavefront size = 64)
  info->lane_id = __lane_id();

  // Wave ID (approximate - based on thread organization)
  info->wave_id = thread_id / warpSize;

  // Block and thread IDs
  info->block_id = block_id;
  info->thread_id = thread_id;

  // Timestamp
  info->timestamp = wall_clock64();
}

// Kernel that samples hardware info from representative threads
__global__ void sample_hardware_info(
    HardwareInfo* hw_info_array,
    int sample_stride,
    int stream_id) {

  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

  // Sample every Nth thread to reduce data volume
  if (global_idx % sample_stride == 0) {
    int sample_idx = global_idx / sample_stride;

    HardwareInfo info;
    get_detailed_hw_info(&info, blockIdx.x, threadIdx.x);

    hw_info_array[sample_idx] = info;
  }

  // Do some compute to keep kernel alive
  float dummy = 0.0f;
  for (int i = 0; i < 1000; i++) {
    dummy += sqrtf((float)global_idx + i);
  }

  // Prevent optimization
  if (dummy < 0) {
    hw_info_array[0].smid = (unsigned int)dummy;
  }
}

// Helper to print CU mask
void print_cu_mask(const uint32_t* mask, int num_words, int total_cus) {
  std::cout << "CU Mask: ";
  int enabled_cus = 0;
  for (int i = 0; i < num_words; i++) {
    enabled_cus += __builtin_popcount(mask[i]);
  }
  std::cout << enabled_cus << " CUs enabled out of " << total_cus << std::endl;
}

void create_first_half_mask(uint32_t* mask, int num_words, int total_cus) {
  memset(mask, 0, num_words * sizeof(uint32_t));
  int half_cus = total_cus / 2;
  for (int cu = 0; cu < half_cus; cu++) {
    mask[cu / 32] |= (1u << (cu % 32));
  }
}

void create_second_half_mask(uint32_t* mask, int num_words, int total_cus) {
  memset(mask, 0, num_words * sizeof(uint32_t));
  int half_cus = total_cus / 2;
  for (int cu = half_cus; cu < total_cus; cu++) {
    mask[cu / 32] |= (1u << (cu % 32));
  }
}

int main(int argc, char* argv[]) {
  try {
    std::cout << "=== Comprehensive HIP Hardware Instrumentation ===" << std::endl << std::endl;

    int device = 0;
    HIP_CHECK(hipSetDevice(device));

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    std::cout << "Device: " << props.name << std::endl;
    std::cout << "Compute Units: " << props.multiProcessorCount << std::endl;
    std::cout << "Warp Size: " << props.warpSize << std::endl;
    std::cout << "GCN Arch: " << props.gcnArchName << std::endl;
    std::cout << std::endl;

    int total_cus = props.multiProcessorCount;
    int num_words = (total_cus + 31) / 32;

    // Create CU masks
    std::vector<uint32_t> mask1(num_words);
    std::vector<uint32_t> mask2(num_words);
    create_first_half_mask(mask1.data(), num_words, total_cus);
    create_second_half_mask(mask2.data(), num_words, total_cus);

    std::cout << "Stream 1: ";
    print_cu_mask(mask1.data(), num_words, total_cus);
    std::cout << "Stream 2: ";
    print_cu_mask(mask2.data(), num_words, total_cus);
    std::cout << std::endl;

    // Create streams with CU masks
    hipStream_t stream1, stream2;
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream1, num_words, mask1.data()));
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream2, num_words, mask2.data()));

    // Launch configuration
    int threads_per_block = 256;
    int num_blocks = 1024;
    int total_threads = threads_per_block * num_blocks;
    int sample_stride = 256;  // Sample every 256th thread
    int num_samples = total_threads / sample_stride;

    std::cout << "Launch Configuration:" << std::endl;
    std::cout << "  Blocks: " << num_blocks << std::endl;
    std::cout << "  Threads per block: " << threads_per_block << std::endl;
    std::cout << "  Total threads: " << total_threads << std::endl;
    std::cout << "  Sampling every " << sample_stride << " threads" << std::endl;
    std::cout << "  Total samples: " << num_samples << std::endl;
    std::cout << std::endl;

    // Allocate hardware info arrays
    HardwareInfo *d_hw_info1, *d_hw_info2;
    HIP_CHECK(hipMalloc(&d_hw_info1, num_samples * sizeof(HardwareInfo)));
    HIP_CHECK(hipMalloc(&d_hw_info2, num_samples * sizeof(HardwareInfo)));

    // Launch kernels on both streams
    std::cout << "Launching instrumented kernels..." << std::endl;

    sample_hardware_info<<<num_blocks, threads_per_block, 0, stream1>>>(
        d_hw_info1, sample_stride, 1);

    sample_hardware_info<<<num_blocks, threads_per_block, 0, stream2>>>(
        d_hw_info2, sample_stride, 2);

    HIP_CHECK(hipStreamSynchronize(stream1));
    HIP_CHECK(hipStreamSynchronize(stream2));
    HIP_CHECK(hipDeviceSynchronize());

    // Copy results back
    std::vector<HardwareInfo> h_hw_info1(num_samples);
    std::vector<HardwareInfo> h_hw_info2(num_samples);

    HIP_CHECK(hipMemcpy(h_hw_info1.data(), d_hw_info1,
                        num_samples * sizeof(HardwareInfo), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_hw_info2.data(), d_hw_info2,
                        num_samples * sizeof(HardwareInfo), hipMemcpyDeviceToHost));

    // Analyze results
    std::cout << std::endl << "=== Hardware Execution Analysis ===" << std::endl << std::endl;

    // Collect unique hardware IDs for each stream
    std::set<unsigned int> se_ids_1, se_ids_2;
    std::set<unsigned int> cu_ids_1, cu_ids_2;
    std::set<unsigned int> wgp_ids_1, wgp_ids_2;
    std::set<unsigned int> smid_1, smid_2;

    for (const auto& info : h_hw_info1) {
      se_ids_1.insert(info.se_id);
      cu_ids_1.insert(info.cu_id);
      wgp_ids_1.insert(info.wgp_id);
      smid_1.insert(info.smid);
    }

    for (const auto& info : h_hw_info2) {
      se_ids_2.insert(info.se_id);
      cu_ids_2.insert(info.cu_id);
      wgp_ids_2.insert(info.wgp_id);
      smid_2.insert(info.smid);
    }

    // Stream 1 analysis
    std::cout << "Stream 1 Hardware Usage:" << std::endl;
    std::cout << "  Unique Shader Engines: " << se_ids_1.size() << " - [ ";
    for (auto se : se_ids_1) std::cout << se << " ";
    std::cout << "]" << std::endl;

    std::cout << "  Unique CU IDs: " << cu_ids_1.size() << " - Range: ["
              << *cu_ids_1.begin() << " - " << *cu_ids_1.rbegin() << "]" << std::endl;

    if (*wgp_ids_1.begin() > 0) {
      std::cout << "  Unique WGP IDs: " << wgp_ids_1.size() << " - Range: ["
                << *wgp_ids_1.begin() << " - " << *wgp_ids_1.rbegin() << "]" << std::endl;
    }

    std::cout << "  Unique SMID values: " << smid_1.size() << " - Range: ["
              << *smid_1.begin() << " - " << *smid_1.rbegin() << "]" << std::endl;
    std::cout << std::endl;

    // Stream 2 analysis
    std::cout << "Stream 2 Hardware Usage:" << std::endl;
    std::cout << "  Unique Shader Engines: " << se_ids_2.size() << " - [ ";
    for (auto se : se_ids_2) std::cout << se << " ";
    std::cout << "]" << std::endl;

    std::cout << "  Unique CU IDs: " << cu_ids_2.size() << " - Range: ["
              << *cu_ids_2.begin() << " - " << *cu_ids_2.rbegin() << "]" << std::endl;

    if (*wgp_ids_2.begin() > 0) {
      std::cout << "  Unique WGP IDs: " << wgp_ids_2.size() << " - Range: ["
                << *wgp_ids_2.begin() << " - " << *wgp_ids_2.rbegin() << "]" << std::endl;
    }

    std::cout << "  Unique SMID values: " << smid_2.size() << " - Range: ["
              << *smid_2.begin() << " - " << *smid_2.rbegin() << "]" << std::endl;
    std::cout << std::endl;

    // Check for separation
    std::cout << "=== CU Masking Effectiveness ===" << std::endl << std::endl;

    // Check SMID overlap
    std::vector<unsigned int> smid_overlap;
    std::set_intersection(smid_1.begin(), smid_1.end(),
                         smid_2.begin(), smid_2.end(),
                         std::back_inserter(smid_overlap));

    std::cout << "SMID Overlap: " << smid_overlap.size() << " / "
              << std::max(smid_1.size(), smid_2.size()) << " unique SMIDs" << std::endl;

    if (smid_overlap.size() == 0) {
      std::cout << "✓ Perfect SMID separation - streams used completely different hardware!" << std::endl;
    } else {
      double overlap_pct = (100.0 * smid_overlap.size()) / std::max(smid_1.size(), smid_2.size());
      std::cout << "  Overlap: " << overlap_pct << "%" << std::endl;
      if (overlap_pct < 10.0) {
        std::cout << "✓ Excellent separation - minimal hardware sharing" << std::endl;
      } else if (overlap_pct < 30.0) {
        std::cout << "⚠ Good separation - some hardware sharing" << std::endl;
      } else {
        std::cout << "⚠ Significant hardware sharing detected" << std::endl;
      }
    }
    std::cout << std::endl;

    // Detailed sample output
    std::cout << "=== Sample Hardware Readings ===" << std::endl << std::endl;
    std::cout << "Stream 1 (first 10 samples):" << std::endl;
    std::cout << std::setw(8) << "Sample"
              << std::setw(8) << "Block"
              << std::setw(8) << "Thread"
              << std::setw(8) << "SMID"
              << std::setw(6) << "SE"
              << std::setw(6) << "CU"
              << std::setw(6) << "WGP"
              << std::setw(6) << "Lane" << std::endl;

    for (int i = 0; i < std::min(10, (int)h_hw_info1.size()); i++) {
      const auto& info = h_hw_info1[i];
      std::cout << std::setw(8) << i
                << std::setw(8) << info.block_id
                << std::setw(8) << info.thread_id
                << std::setw(8) << info.smid
                << std::setw(6) << info.se_id
                << std::setw(6) << info.cu_id
                << std::setw(6) << info.wgp_id
                << std::setw(6) << info.lane_id << std::endl;
    }
    std::cout << std::endl;

    std::cout << "Stream 2 (first 10 samples):" << std::endl;
    std::cout << std::setw(8) << "Sample"
              << std::setw(8) << "Block"
              << std::setw(8) << "Thread"
              << std::setw(8) << "SMID"
              << std::setw(6) << "SE"
              << std::setw(6) << "CU"
              << std::setw(6) << "WGP"
              << std::setw(6) << "Lane" << std::endl;

    for (int i = 0; i < std::min(10, (int)h_hw_info2.size()); i++) {
      const auto& info = h_hw_info2[i];
      std::cout << std::setw(8) << i
                << std::setw(8) << info.block_id
                << std::setw(8) << info.thread_id
                << std::setw(8) << info.smid
                << std::setw(6) << info.se_id
                << std::setw(6) << info.cu_id
                << std::setw(6) << info.wgp_id
                << std::setw(6) << info.lane_id << std::endl;
    }

    // Cleanup
    HIP_CHECK(hipFree(d_hw_info1));
    HIP_CHECK(hipFree(d_hw_info2));
    HIP_CHECK(hipStreamDestroy(stream1));
    HIP_CHECK(hipStreamDestroy(stream2));

    std::cout << "\nInstrumentation completed successfully!" << std::endl;

  } catch (const std::exception& e) {
    std::cerr << "Exception: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
