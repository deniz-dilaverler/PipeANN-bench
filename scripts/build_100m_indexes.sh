#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

threads=$(nproc)
mkdir -p /mnt/pipeann/{sift,spacev,deep}/100M/R96

# SIFT100M: uint8
prefix=/mnt/pipeann/sift/100M/R96/index
build/tests/build_disk_index uint8 /sift/bigann_100M.bin "$prefix" 96 128 32 160 "$threads" l2 pq
build/tests/utils/gen_random_slice uint8 /sift/bigann_100M.bin "${prefix}_SAMPLE_RATE_0.01" 0.01
build/tests/build_memory_index uint8 "${prefix}_SAMPLE_RATE_0.01_data.bin" "${prefix}_SAMPLE_RATE_0.01_ids.bin" "${prefix}_mem.index" 32 64 1.2 "$threads" l2

# SPACEV100M: int8
prefix=/mnt/pipeann/spacev/100M/R96/index
build/tests/build_disk_index int8 /clem-datasets/spacev/base.100M.i8bin "$prefix" 96 128 32 160 "$threads" l2 pq
build/tests/utils/gen_random_slice int8 /clem-datasets/spacev/base.100M.i8bin "${prefix}_SAMPLE_RATE_0.01" 0.01
build/tests/build_memory_index int8 "${prefix}_SAMPLE_RATE_0.01_data.bin" "${prefix}_SAMPLE_RATE_0.01_ids.bin" "${prefix}_mem.index" 32 64 1.2 "$threads" l2

# DEEP100M: float
prefix=/mnt/pipeann/deep/100M/R96/index
build/tests/build_disk_index float /deep/base.100M.fbin "$prefix" 96 128 32 160 "$threads" l2 pq
build/tests/utils/gen_random_slice float /deep/base.100M.fbin "${prefix}_SAMPLE_RATE_0.01" 0.01
build/tests/build_memory_index float "${prefix}_SAMPLE_RATE_0.01_data.bin" "${prefix}_SAMPLE_RATE_0.01_ids.bin" "${prefix}_mem.index" 32 64 1.2 "$threads" l2
