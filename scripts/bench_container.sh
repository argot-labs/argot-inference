#!/usr/bin/env bash
# Verify and benchmark the image inside a 2 CPU / 4 GB limit.
#
#   scripts/bench_container.sh [image] [model directory]
set -euo pipefail

image=${1:-argot-inference}
model=$(cd "${2:-model}" && pwd)
limit=(--rm --cpus=2 --memory=4g --memory-swap=4g --read-only --network=none -v "$model:/model:ro")

echo "date: $(date -u +%F)"
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "image arch: $(docker image inspect -f '{{.Architecture}}' "$image")"
# the CPU model decides int8 speed (VNNI, dotprod, i8mm), so record it with every result
docker run "${limit[@]}" --entrypoint sh "$image" -c \
  'grep -m1 -E "model name|CPU part" /proc/cpuinfo; echo "cpus sharing the first core: $(cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list)"; grep -m1 -E "^(flags|Features)" /proc/cpuinfo | tr " " "\n" | grep -E "^(avx2|avx512f|avx512_vnni|avx_vnni|amx_int8|asimddp|i8mm)$" | tr "\n" " "; echo'

echo "--- accuracy against the fp32 reference"
docker run "${limit[@]}" "$image" verify --threads 2 --fixtures /usr/share/argot-inference/golden.json 2>&1

for setting in "2 1" "1 2"; do
  read -r threads sessions <<<"$setting"
  echo "--- threads=$threads sessions=$sessions"
  docker run "${limit[@]}" "$image" bench --threads "$threads" --sessions "$sessions" 2>&1
done
