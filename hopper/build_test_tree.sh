#!/usr/bin/env bash
# Build FA3 tree attention (minimal config) and run forward correctness tests.
# Usage:
#   ./build_test_tree.sh                   # build + test bf16 all
#   ./build_test_tree.sh --test-only       # skip build, run tests only
#   ./build_test_tree.sh --build-only      # build only, skip tests
#   ./build_test_tree.sh -k "128-single"   # pass extra pytest filter
#
# Env overrides:
#   CUDA_VISIBLE_DEVICES=1 ./build_test_tree.sh
#   EXTRA_BUILD_FLAGS="FLASH_ATTENTION_DISABLE_HDIM64=TRUE" ./build_test_tree.sh

set -euo pipefail
cd "$(dirname "$0")"

# --- Parse args ---
DO_BUILD=1
DO_TEST=1
PYTEST_EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --test-only)  DO_BUILD=0; shift ;;
        --build-only) DO_TEST=0; shift ;;
        -k)           PYTEST_EXTRA_ARGS+=("-k" "$2"); shift 2 ;;
        *)            PYTEST_EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# --- Build ---
if [[ $DO_BUILD -eq 1 ]]; then
    echo "=== Building FA3 tree attention (minimal forward, bf16, hdim64+128) ==="
    echo "    Started at $(date)"

    FLASH_ATTENTION_DISABLE_BACKWARD=TRUE \
    FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
    FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
    FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
    FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
    FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
    FLASH_ATTENTION_DISABLE_FP16=TRUE \
    FLASH_ATTENTION_DISABLE_FP8=TRUE \
    FLASH_ATTENTION_DISABLE_VARLEN=TRUE \
    FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
    FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
    FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
    FLASH_ATTENTION_DISABLE_SM80=TRUE \
    FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE \
    FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE \
    ${EXTRA_BUILD_FLAGS:-} \
    python3 setup.py build_ext --inplace 2>&1 | tail -20

    # Verify .so exists
    if [[ ! -f flash_attn_3/_C.abi3.so ]]; then
        echo "ERROR: flash_attn_3/_C.abi3.so not found after build!"
        exit 1
    fi
    echo "=== Build succeeded at $(date) ==="
fi

# --- Test ---
if [[ $DO_TEST -eq 1 ]]; then
    echo ""
    echo "=== Running tree attention forward tests (bf16 only) ==="

    # -k "dtype1" selects bf16 only (fp16 disabled in build)
    # Default: run all bf16 tests. User can narrow with -k arg.
    DEFAULT_FILTER="dtype1"
    if [[ ${#PYTEST_EXTRA_ARGS[@]} -eq 0 ]]; then
        PYTEST_EXTRA_ARGS=("-k" "$DEFAULT_FILTER")
    fi

    python3 -m pytest test_flash_attn_tree.py -x -v -s "${PYTEST_EXTRA_ARGS[@]}" 2>&1

    echo ""
    echo "=== Tests completed at $(date) ==="
fi
