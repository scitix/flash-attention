#!/bin/bash
set -e
cd /mnt/yhuai/flash-attention

echo "=== Building ==="
cd hopper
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
FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE \
python3 setup.py build_ext --inplace 2>&1 | tail -20

echo ""
echo "=== Running forward tests ==="
cd /mnt/yhuai/flash-attention
CUDA_VISIBLE_DEVICES=0 python3 -m pytest hopper/test_flash_attn_tree.py -k "forward" -x -v 2>&1

echo ""
echo "=== Running backward tests ==="
CUDA_VISIBLE_DEVICES=0 python3 -m pytest hopper/test_flash_attn_tree.py -k "backward" -x -v 2>&1

echo ""
echo "=== Running varlen equivalence tests ==="
CUDA_VISIBLE_DEVICES=0 python3 -m pytest hopper/test_flash_attn_tree.py -k "varlen" -x -v 2>&1

echo "=== All done ==="
