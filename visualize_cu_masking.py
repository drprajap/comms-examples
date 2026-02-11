#!/usr/bin/env python3
"""
Simple visualization script for CU masking concept.
Shows how CUs are partitioned between streams.
"""

import sys


def visualize_cu_masks(total_cus=304):
    """Visualize how CUs are split between two streams."""

    half_cus = total_cus // 2

    print("=" * 80)
    print(f"CU Masking Visualization (Total CUs: {total_cus})")
    print("=" * 80)
    print()

    print("Stream 1 CU Mask (First Half):")
    print("  CUs 0 to {}:".format(half_cus - 1))
    print("  " + "█" * half_cus + "░" * (total_cus - half_cus))
    print(f"  Enabled: {half_cus} CUs")
    print()

    print("Stream 2 CU Mask (Second Half):")
    print("  CUs {} to {}:".format(half_cus, total_cus - 1))
    print("  " + "░" * half_cus + "█" * (total_cus - half_cus))
    print(f"  Enabled: {total_cus - half_cus} CUs")
    print()

    print("=" * 80)
    print("Execution Pattern:")
    print("=" * 80)
    print()

    print("SEQUENTIAL (No CU Masking):")
    print("  Time 0-100ms:  ", "█" * 50 + " " * 50, " <- Kernel 1 uses all CUs")
    print("  Time 100-200ms:", " " * 50 + "█" * 50, " <- Kernel 2 uses all CUs")
    print("  Total Time: ~200ms")
    print()

    print("CONCURRENT (With CU Masking):")
    print("  Stream 1 (CUs 0-{}):  ".format(half_cus - 1),
          "█" * 50 + " " * 50, " <- Kernel 1")
    print("  Stream 2 (CUs {}-{}):".format(half_cus, total_cus - 1),
          "█" * 50 + " " * 50, " <- Kernel 2 (OVERLAP!)")
    print("  Total Time: ~100ms (2x speedup!)")
    print()

    print("=" * 80)
    print("Key Benefits:")
    print("=" * 80)
    print("  ✓ Kernels run truly concurrently on separate CUs")
    print("  ✓ No resource contention between kernels")
    print("  ✓ Predictable performance and isolation")
    print("  ✓ Better GPU utilization for multi-task workloads")
    print()


if __name__ == "__main__":
    total_cus = 304  # Default for MI300X

    if len(sys.argv) > 1:
        try:
            total_cus = int(sys.argv[1])
        except ValueError:
            print(f"Usage: {sys.argv[0]} [total_cus]")
            print(f"Example: {sys.argv[0]} 110  # For MI210")
            sys.exit(1)

    visualize_cu_masks(total_cus)
