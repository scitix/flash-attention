#!/bin/bash
# Build FA3 locally on the dev workstation (no GPU needed for build).
#
# Same DISABLE_* flags as run_tree.sh / _pytest_runner_in_pod.sh, so the
# resulting .so is binary-identical to what the pod build would produce.
# Output: hopper/flash_attn_3/_C.abi3.so (build_ext --inplace).
#
# Why local build:
#   - Local nvcc 12.9 + torch 2.9.1+cu129 versions match the cluster pod
#     image exactly, so the artifact is runnable on the pod's H100s.
#   - Local build is much faster than the cluster build cycle
#     (5-10 min vs 10-20 min round-trip including scheduling).
#
# Iteration loop for kernel experiments:
#   1. Edit hopper/*.h or hopper/*.cpp
#   2. ./build_local.sh
#   3. ./submit_pytest_to_cluster.sh   (no BUILD_FROM_SOURCE — uses the
#      .so left in hopper/flash_attn_3/ via PYTHONPATH)
#
# IMPORTANT: do NOT run this while a pod has BUILD_FROM_SOURCE=1 in flight,
# they share the same NFS hopper/build/ directory and will clobber each other.

set -euo pipefail

export PATH=/usr/local/cuda-12.9/bin:${PATH}

cd "$(dirname "$0")/hopper"

# build_ext --inplace copies the linked .so to ./flash_attn_3/_C.abi3.so but
# does NOT auto-create the target directory. Without this mkdir, the final
# copy step errors with "No such file or directory" after a 5-15 min build.
# (This bites because flash_attn_3/ is a namespace output, not a source dir.)
mkdir -p flash_attn_3

export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
export FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE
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

T0=$(date +%s)
python3 setup.py build_ext --inplace
T1=$(date +%s)
echo "[build_local] elapsed: $((T1 - T0))s"

ls -la flash_attn_3/_C*.so 2>&1 || echo "[build_local] WARN: no .so produced at expected path"
