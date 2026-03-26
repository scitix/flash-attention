#!/bin/bash
set -e

echo "=== Force rebuild ==="
cd /mnt/yhuai/flash-attention/hopper
touch mainloop_fwd_sm90_tma_gmma_ws.hpp

echo "=== Building with PV GEMM skip ==="
FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
FLASH_ATTENTION_DISABLE_FP16=TRUE \
FLASH_ATTENTION_DISABLE_FP8=TRUE \
FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
FLASH_ATTENTION_DISABLE_HDIM192=TRUE \
FLASH_ATTENTION_DISABLE_HDIM256=TRUE \
FLASH_ATTENTION_DISABLE_SM80=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE \
FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE \
python3 setup.py build_ext --inplace 2>&1 | tail -5

echo ""
echo "=== Running bf16 forward tests ==="
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "dtype1 and output" 2>&1 | tail -40

echo ""
echo "=== Running bf16 backward tests ==="
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "backward" 2>&1 | tail -30

echo ""
echo "=== Running varlen equivalence tests ==="
python3 -m pytest test_flash_attn_tree.py -x -v -s -k "varlen" 2>&1 | tail -30

echo ""
echo "=== Running forward benchmark ==="
python3 benchmark_tree.py --seqlens 512 1024 2048 4096 --nheads 16 --nheads-kv 16 --headdim 128 2>&1
