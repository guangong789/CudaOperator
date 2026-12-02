#!/bin/bash
set -eu

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
module="$1"
build_dir="${2:-$repo_dir/build}"

exec cmake --build "$build_dir" --target "check_$module" --parallel
