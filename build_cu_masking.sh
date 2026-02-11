#!/bin/bash

# MIT License
#
# Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.

set -e

echo "Building CU Masking Overlap Example..."

# Create build directory
BUILD_DIR="build_cu_masking"
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# Configure with CMake
cmake -DCMAKE_BUILD_TYPE=Release \
      -DGPU_RUNTIME=HIP \
      -DROCM_ROOT=/opt/rocm \
      -S .. \
      -B . \
      -f ../CMakeLists_cu_masking.txt

# Build
cmake --build . --config Release

echo ""
echo "Build complete!"
echo "Executable: ${BUILD_DIR}/cu_masking_overlap"
echo ""
echo "To run the example:"
echo "  cd ${BUILD_DIR} && ./cu_masking_overlap"
echo ""
