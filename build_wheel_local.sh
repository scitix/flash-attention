#!/bin/bash
# Build FA3 wheel LOCALLY on the GPU-less workstation (nvcc 12.9 is installed
# but there is no H100 to run against). Produces a .whl with the same build
# flags as the slime-trainer production `wheels/tree-bwd-fix/` wheel — i.e.
# PAGEDKV enabled (required for the tree-attention gather path), FP16 and
# all irrelevant head dims disabled.
#
# This is the right path whenever only Python-layer changes ride on top of
# the same C kernel ABI (as with the 2026-04-18 precompute refactor): the
# wheel carries the refactored flash_attn_interface.py into slime-trainer's
# BENCHMARK_FA3_WHEEL injection path, which otherwise re-installs the old
# Python file from the pod's pre-built wheel.
#
# Usage:
#   ./build_wheel_local.sh [TAG]
# where TAG goes into the output directory name
# (default: refactor-precompute-<YYYYMMDD>).
#
# Output:
#   hopper/dist/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl
#   /mnt/hisys-data/yhuai/slime-trainer/wheels/<TAG>/
#     flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl

set -euo pipefail

TAG="${1:-refactor-precompute-$(date +%Y%m%d)}"
export PATH=/usr/local/cuda-12.9/bin:${PATH}

# Workstation has 128 cores. Without MAX_JOBS, setuptools+ninja default to ~2
# parallel nvcc invocations, which leaves the box at load avg ~1.6 and stretches
# a from-scratch build past an hour. 16 nvcc in flight × ~2 threads each keeps
# RAM in check (each nvcc template-heavy .cu peaks ~6 GB) and saturates build.
export MAX_JOBS="${MAX_JOBS:-16}"

cd "$(dirname "$0")/hopper"

# build_ext --inplace copies the linked .so to ./flash_attn_3/_C.abi3.so but
# does NOT auto-create the target directory. Without this mkdir, the final
# copy step errors with "No such file or directory" after a 10-15 min build.
mkdir -p flash_attn_3

# Flags mirror _build_wheel_in_pod.sh (which made wheels/tree-bwd-fix/). The
# only difference vs build_local.sh is that PAGEDKV is *not* disabled — the
# tree gather forward needs it.
export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
# PAGEDKV NOT disabled — needed for tree gather
export FLASH_ATTENTION_DISABLE_APPENDKV=TRUE
export FLASH_ATTENTION_DISABLE_LOCAL=TRUE
export FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_FP16=TRUE
export FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_VARLEN=FALSE
export FLASH_ATTENTION_DISABLE_HDIM96=TRUE
export FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export FLASH_ATTENTION_DISABLE_HDIM256=TRUE
export FLASH_ATTENTION_DISABLE_SM80=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE

echo "[build-wheel-local] start at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[build-wheel-local] TAG=$TAG"
echo "[build-wheel-local] === bdist_wheel ==="
T0=$(date +%s)
# Keep stdout compact; the full log is very long (.cu compiles per hdim).
python3 setup.py bdist_wheel 2>&1 | tail -50
T1=$(date +%s)
echo "[build-wheel-local] build elapsed: $((T1 - T0))s"

echo "[build-wheel-local] === Wheel file ==="
ls -la dist/*.whl
WHL=$(ls -t dist/*.whl | head -1)
echo "[build-wheel-local] wheel: $WHL"
echo "[build-wheel-local] md5: $(md5sum "$WHL")"

# Confirm the Python file bundled in the wheel is the refactored one by
# grepping for the refactor's signature helper name. If this fails the build
# picked up a stale flash_attn_interface.py from somewhere else.
python3 - "$WHL" <<'PY'
import sys, zipfile, io
whl = sys.argv[1]
found_helper = False
found_baseline_sentinel = False
with zipfile.ZipFile(whl) as zf:
    for name in zf.namelist():
        if name.endswith("flash_attn_interface.py"):
            body = zf.read(name).decode("utf-8", errors="replace")
            if "_build_fwd_page_table" in body:
                found_helper = True
            if "scatter_reduce_" in body and "compute_node_attn_ranges" in body:
                found_baseline_sentinel = True
            print(f"[build-wheel-local] verify: {name}  "
                  f"has _build_fwd_page_table={found_helper}  "
                  f"scatter_reduce+compute_node_attn_ranges={found_baseline_sentinel}")
            break
if not (found_helper and found_baseline_sentinel):
    print("[build-wheel-local] FATAL: refactor signatures not found in wheel's flash_attn_interface.py", file=sys.stderr)
    sys.exit(3)
PY

DEST_DIR=/mnt/hisys-data/yhuai/slime-trainer/wheels/$TAG
mkdir -p "$DEST_DIR"
cp "$WHL" "$DEST_DIR/"
echo "[build-wheel-local] copied to: $DEST_DIR/$(basename "$WHL")"
echo "[build-wheel-local] done at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
