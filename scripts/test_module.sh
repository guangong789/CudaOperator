#!/bin/bash
set -eu

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
module="${1:-}"
case "$module" in
    flash_attention|reduce|sgemm|softmax) shift ;;
    *) printf 'Unknown test module: %s\n' "$module" >&2; exit 2 ;;
esac

usage() {
    printf 'Usage: %s/test_%s.sh [--version VERSION] [build_dir]\n' "$module" "$module"
}

version=""
build_dir=""
while (( $# )); do
    case "$1" in
        --version)
            if [[ -n "$version" || ! "${2:-}" =~ ^(v[0-9]+|cub)$ ]]; then
                usage >&2
                exit 2
            fi
            version="$2"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        -*) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
        *)
            if [[ -n "$build_dir" ]]; then
                usage >&2
                exit 2
            fi
            build_dir="$1"
            shift
            ;;
    esac
done

exec cmake --build "${build_dir:-$repo_dir/build}" --target "check_${module}${version:+_$version}" \
    --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
