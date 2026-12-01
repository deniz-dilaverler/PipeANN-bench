#!/usr/bin/env bash
set -euo pipefail

# SIFT100M PipeANN throughput configuration from tests-pipeann/fig12.sh and eval_f.sh.
search_binary=build/tests/search_disk_index
data_type=uint8
index_prefix=/mnt/nvme2/indices/bigann/100m
query=/mnt/nvme/data/bigann/bigann_query.bbin
ground_truth=/mnt/nvme/data/bigann/100M_gt.bin
thread_values=(1 4 8 16 32 52)
beam_width=32
top_k=10
metric=l2
quantization=pq
search_mode=2
mem_l=10
search_l_values=(10 15 20 25 30 35 40 50 60 80 120 200 400)

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

for threads in "${thread_values[@]}"; do
    printf '\nSIFT100M with %s threads\n' "$threads"
    "$search_binary" "$data_type" "$index_prefix" "$threads" "$beam_width" \
        "$query" "$ground_truth" "$top_k" "$metric" "$quantization" "$search_mode" \
        "$mem_l" "${search_l_values[@]}"
done
