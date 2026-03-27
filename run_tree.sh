#!/bin/bash
# Helper script for tree attention development
# Usage:
#   ./run_tree.sh build              - build with backward support
#   ./run_tree.sh build-errors       - build and show only errors
#   ./run_tree.sh test [args]        - run tests
#   ./run_tree.sh test-fwd           - run forward tests only
#   ./run_tree.sh test-bwd           - run backward tests only
#   ./run_tree.sh test-all           - run all tests
#   ./run_tree.sh bench [args]       - run benchmark (legacy topologies)
#   ./run_tree.sh bench-grid [args]  - run grid benchmark (parameterized)
#   ./run_tree.sh gpu                - show GPU status
#   ./run_tree.sh build-test         - build + run all tests
#   ./run_tree.sh build-test-fwd     - build + run forward tests
#   ./run_tree.sh build-test-bwd     - build + run backward tests

set -e
cd /mnt/yhuai/flash-attention

BUILD_ENV="\
FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
FLASH_ATTENTION_DISABLE_FP16=TRUE \
FLASH_ATTENTION_DISABLE_FP8=TRUE \
FLASH_ATTENTION_DISABLE_VARLEN=FALSE \
FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
FLASH_ATTENTION_DISABLE_SM80=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE"

do_build() {
    echo "=== Building with backward support ==="
    cd /mnt/yhuai/flash-attention/hopper
    env $BUILD_ENV python3 setup.py build_ext --inplace
    echo "=== Build succeeded ==="
}

do_build_errors() {
    echo "=== Building (showing errors only) ==="
    cd /mnt/yhuai/flash-attention/hopper
    env $BUILD_ENV python3 setup.py build_ext --inplace 2>&1 | grep -E "error:|Error|FAILED" || echo "=== Build succeeded ==="
}

do_test() {
    cd /mnt/yhuai/flash-attention/hopper
    python3 -m pytest test_flash_attn_tree.py -x -v -s "$@"
}

case "${1:-help}" in
  build)
    do_build
    ;;
  build-errors)
    do_build_errors
    ;;
  test)
    shift
    do_test "$@"
    ;;
  test-fwd)
    do_test -k "dtype1 or forward"
    ;;
  test-bwd)
    do_test -k "backward"
    ;;
  test-all)
    do_test -k "dtype1 or backward"
    ;;
  bench)
    shift
    cd hopper
    python3 benchmark_tree.py "$@"
    ;;
  bench-grid)
    shift
    cd hopper
    python3 benchmark_tree.py --grid "$@"
    ;;
  gpu)
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
    ;;
  build-test)
    do_build
    do_test -k "dtype1 or backward"
    ;;
  build-test-fwd)
    do_build
    do_test -k "dtype1 or forward"
    ;;
  build-test-bwd)
    do_build
    do_test -k "backward"
    ;;
  *)
    echo "Usage: $0 {build|build-errors|test|test-fwd|test-bwd|test-all|bench|bench-grid|gpu|build-test|build-test-fwd|build-test-bwd} [args...]"
    ;;
esac
