#!/bin/bash
# Runs INSIDE the cluster pod as the EXP_RUN_CMD body for
# submit_pytest_to_cluster.sh. Kept as a separate file so submit.py /
# ai4s template / pod runner_script don't have to round-trip a multi-line
# bash -c string with $()/quotes through 4 layers of escaping.
#
# Single positional arg: the pytest -k expression.

set -e

K_EXPR="${1:-single_node_gqa}"
BUILD_FROM_SOURCE="${BUILD_FROM_SOURCE:-0}"

echo "[pytest-runner] start at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[pytest-runner] hostname: $(hostname)"
echo "[pytest-runner] which python3: $(which python3)"
echo "[pytest-runner] K_EXPR: $K_EXPR"
echo "[pytest-runner] BUILD_FROM_SOURCE: $BUILD_FROM_SOURCE"

python3 - <<'PY'
import sys
print(f"[pytest-runner] python={sys.version.split()[0]}")
try:
    import torch
    print(f"[pytest-runner] torch={torch.__version__} cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}")
except Exception as e:
    print(f"[pytest-runner] torch IMPORT FAILED: {e}")
try:
    import flash_attn_interface
    print(f"[pytest-runner] flash_attn_interface={flash_attn_interface.__file__}")
except Exception as e:
    print(f"[pytest-runner] flash_attn_interface IMPORT FAILED: {e}")
PY

if [ "$BUILD_FROM_SOURCE" = "1" ]; then
    echo "[pytest-runner] === BUILD FROM SOURCE ==="
    # Uninstall any pre-installed FA3 wheel so the freshly-built local
    # extension is what gets imported (we'll prepend hopper/ to PYTHONPATH
    # below to be doubly sure).
    python3 -m pip uninstall -y flash_attn_3 2>&1 || true
    cd /mnt/hisys-data/yhuai/flash-attention/hopper
    # build_ext --inplace needs flash_attn_3/ to exist; setuptools won't
    # create it automatically (it's an output namespace, not a source dir).
    # Without this the build wastes 5-15min compiling .o files and then dies
    # at the final copy step.
    mkdir -p flash_attn_3
    # Same flag set as ./run_tree.sh build — keep compile time bounded by
    # disabling features unrelated to the tree-attention reproducer.
    export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
    # Tree attention needs paged KV (page_size=1) — keep PAGEDKV enabled.
    export FLASH_ATTENTION_DISABLE_PAGEDKV=FALSE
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
    BUILD_T0=$(date +%s)
    python3 setup.py build_ext --inplace 2>&1
    BUILD_T1=$(date +%s)
    echo "[pytest-runner] build elapsed: $((BUILD_T1 - BUILD_T0))s"
    cd /mnt/hisys-data/yhuai/flash-attention
else
    cd /mnt/hisys-data/yhuai/flash-attention
fi

# Diagnostic: dump md5/size of the two candidate flash_attn_interface.py
# files (dist-packages from the pod image vs local hopper/) and the two
# candidate _C.abi3.so files (dist-packages installed from the wheel vs
# the locally-built one). This is to understand whether the bug-report
# regression lives in the .py or in the .so.
echo "[pytest-runner] === diagnostic md5 dump ==="
for f in \
    /usr/local/lib/python3.12/dist-packages/flash_attn_interface.py \
    /mnt/hisys-data/yhuai/flash-attention/hopper/flash_attn_interface.py \
    /usr/local/lib/python3.12/dist-packages/flash_attn_3/_C.abi3.so \
    /mnt/hisys-data/yhuai/flash-attention/hopper/flash_attn_3/_C.abi3.so ; do
    if [ -f "$f" ]; then
        echo "  $(md5sum "$f" 2>/dev/null) size=$(stat -c%s "$f" 2>/dev/null) mtime=$(stat -c%y "$f" 2>/dev/null)"
    else
        echo "  MISSING $f"
    fi
done
echo "[pytest-runner] === end diagnostic ==="

# PYTEST_VARIANT controls which (.py, .so) pair pytest sees:
#   localpy_localso (default) — local hopper/.py + local hopper/_C.abi3.so via PYTHONPATH
#   distpy_distso             — dist-packages .py + dist-packages .so (no PYTHONPATH)
#   localpy_distso            — local hopper/.py + dist-packages .so (drop hopper from PYTHONPATH partially)
#   distpy_localso            — dist-packages .py + local hopper/_C.abi3.so (overwrite the dist-packages .so)
PYTEST_VARIANT="${PYTEST_VARIANT:-localpy_localso}"
echo "[pytest-runner] PYTEST_VARIANT=$PYTEST_VARIANT"

case "$PYTEST_VARIANT" in
    localpy_localso)
        export PYTHONPATH=/mnt/hisys-data/yhuai/flash-attention/hopper:${PYTHONPATH:-}
        ;;
    distpy_distso)
        # Don't touch PYTHONPATH so the dist-packages versions are used.
        true
        ;;
    localpy_distso)
        # Want local .py but dist-packages .so. Trick: copy local .py to a
        # temp dir without flash_attn_3/, prepend that dir to PYTHONPATH.
        T=/tmp/localpy_only && mkdir -p "$T"
        cp /mnt/hisys-data/yhuai/flash-attention/hopper/flash_attn_interface.py "$T/"
        export PYTHONPATH="$T:${PYTHONPATH:-}"
        ;;
    distpy_localso)
        # Want dist-packages .py but local .so. Overwrite the installed .so
        # with the local one (in-place; reverted at end if needed).
        cp /mnt/hisys-data/yhuai/flash-attention/hopper/flash_attn_3/_C.abi3.so \
           /usr/local/lib/python3.12/dist-packages/flash_attn_3/_C.abi3.so
        ;;
    *)
        echo "[pytest-runner] unknown PYTEST_VARIANT: $PYTEST_VARIANT" >&2
        exit 2
        ;;
esac

python3 -c "import flash_attn_interface; print('[pytest-runner] resolved flash_attn_interface=' + flash_attn_interface.__file__)"

echo "[pytest-runner] cwd: $(pwd)"
echo "[pytest-runner] launching pytest..."

set +e
python3 -m pytest hopper/test_flash_attn_tree.py -k "$K_EXPR" -v -rA --tb=short 2>&1
PYTEST_EXIT=$?
set -e

echo "[pytest-runner] pytest exit code: $PYTEST_EXIT"
echo "[pytest-runner] done at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $PYTEST_EXIT
