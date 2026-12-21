#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
if [[ ${1:-} == --help ]]; then echo 'build.sh NEW_DIRECTORY (CUDA_ARCH defaults to sm_86)'; exit; fi
mkdir -p "$(dirname "$1")"
mkdir "$1"
nvcc -O3 -DNDEBUG -std=c++20 -arch="${CUDA_ARCH:-sm_86}" -lineinfo \
    -I"$root/include" -I"$root/flash_attention" "$here/ordinary.cu" \
    "$root"/flash_attention/flash_attention_{decode,splitkv,cached}.cu -o "$1/ordinary"
