#!/bin/bash
# Runs INSIDE the cluster pod as the EXP_RUN_CMD body for the
# precompute-refactor validation flow: pytest correctness pass +
# microbench performance pass.
#
# Same pattern as _pytest_runner_in_pod.sh. Takes an optional pytest -k
# expression (default: the broad correctness set); the microbench always runs.

set -e

K_EXPR="${1:-test_tree or test_flash_attn_tree}"
# Default wheel: the iter-3 refactor-precompute build, which carries BOTH
# the refactored flash_attn_interface.py AND the .so whose flash_api_stable
# commented-out `!paged_KV` assertion (commit 160654b) lets tree use
# varlen+paged-KV. Override with WHEEL=... env to test a different wheel.
WHEEL="${WHEEL:-/mnt/hisys-data/yhuai/slime-trainer/wheels/refactor-precompute-20260418/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl}"

echo "[refactor-runner] start at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[refactor-runner] WHEEL: $WHEEL"
echo "[refactor-runner] hostname: $(hostname)"
echo "[refactor-runner] which python3: $(which python3)"
echo "[refactor-runner] K_EXPR: $K_EXPR"

python3 - <<'PY'
import sys
print(f"[refactor-runner] python={sys.version.split()[0]}")
import torch
print(f"[refactor-runner] torch={torch.__version__} cuda={torch.cuda.is_available()} ndev={torch.cuda.device_count()}")
try:
    import flash_attn_3
    print(f"[refactor-runner] flash_attn_3={flash_attn_3.__file__}")
except Exception as e:
    print(f"[refactor-runner] flash_attn_3 IMPORT FAILED: {e}")
try:
    import flash_attn_interface as fai
    print(f"[refactor-runner] flash_attn_interface={fai.__file__}")
except Exception as e:
    print(f"[refactor-runner] flash_attn_interface IMPORT FAILED: {e}")
PY

cd /mnt/hisys-data/yhuai/flash-attention

# Install the fresh wheel over whatever stale .so is in the pod image.
# Context: earlier iteration runs relied on a local hopper/flash_attn_3/_C.abi3.so
# overriding the image's dist-packages copy via PYTHONPATH. That local .so was
# removed during the wheel-build cleanup, so pytest now falls through to the
# image .so, which is an older build where the flash_api_stable assertion
# "If cu_seqlens_k is passed in, then page table is not supported" is still
# live. That assertion was commented out in repo commit 160654b for tree
# attention; our refactor-precompute-20260418 wheel carries the fixed .so.
echo ""
echo "[refactor-runner] pip install --force-reinstall $WHEEL"
if [ -f "$WHEEL" ]; then
    python3 -m pip install --force-reinstall --no-deps "$WHEEL" 2>&1 | tail -5
else
    echo "[refactor-runner] WARN: wheel not found at $WHEEL — relying on image .so"
fi

# Use the local hopper/.py for the *refactored helpers*; the wheel just installed
# carries the same .py but via PYTHONPATH we can iterate on it without rebuilding.
export PYTHONPATH=/mnt/hisys-data/yhuai/flash-attention/hopper:${PYTHONPATH:-}
python3 -c "
import flash_attn_interface, flash_attn_3, hashlib, os
fi = getattr(flash_attn_interface, '__file__', None) or '(no __file__)'
# flash_attn_3 is a namespace package so __file__ may be None; use __path__.
pkg_dirs = list(getattr(flash_attn_3, '__path__', []))
so_md5 = 'NOT_FOUND'
so_path = None
for d in pkg_dirs:
    cand = os.path.join(d, '_C.abi3.so')
    if os.path.exists(cand):
        so_path = cand
        with open(cand, 'rb') as f:
            so_md5 = hashlib.md5(f.read()).hexdigest()
        break
print(f'[refactor-runner] resolved flash_attn_interface={fi}')
print(f'[refactor-runner] flash_attn_3 pkg_dirs={pkg_dirs}')
print(f'[refactor-runner] resolved flash_attn_3._C.abi3.so path={so_path}')
print(f'[refactor-runner] resolved flash_attn_3._C.abi3.so md5={so_md5}')
"

echo ""
echo "================================================================"
echo "[refactor-runner] PASS 1: pytest correctness for refactored helpers"
echo "================================================================"
set +e
python3 -m pytest hopper/test_flash_attn_tree.py -k "$K_EXPR" -v -rA --tb=short 2>&1
PYTEST_EXIT=$?
set -e
echo ""
echo "[refactor-runner] pytest exit code: $PYTEST_EXIT"

echo ""
echo "================================================================"
echo "[refactor-runner] PASS 2: microbench precompute_tree_metadata wall time"
echo "================================================================"
set +e
python3 hopper/tools/bench_precompute.py 2>&1
BENCH_EXIT=$?
set -e
echo ""
echo "[refactor-runner] microbench exit code: $BENCH_EXIT"

echo ""
echo "[refactor-runner] done at $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Report pytest exit so the cluster flags correctness failures; bench only
# informational.
exit $PYTEST_EXIT
