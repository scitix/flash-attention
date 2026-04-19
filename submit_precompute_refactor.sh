#!/bin/bash
# Submit the precompute-refactor validation (pytest correctness + microbench
# perf) to the AI4S rl-415 H100 cluster. Reuses the same slime-trainer pod
# template + EXP_RUN_CMD_OVERRIDE escape hatch that submit_pytest_to_cluster.sh
# uses, but swaps the pod body for _precompute_refactor_in_pod.sh.
#
# Default K_EXPR covers the tree correctness suite. Override with:
#   ./submit_precompute_refactor.sh "single_node_gqa"
#
# Output lands in the slime-trainer runs dir: master-0.log will contain both
# the pytest output and the microbench table.

set -euo pipefail

K_EXPR="${1:-test_tree or test_flash_attn_tree}"

SLIME_ROOT="/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention"
SLIME_VENV_PYTHON="/mnt/hisys-data/yqzhao/slime-trainer/.venv/bin/python"
PYTEST_CONFIG_YAML="configs/experiments/infra/tree-attention-benchmark/fa3-pytest-single-node-gqa.yaml"

BUILD_FROM_SOURCE_VAL="${BUILD_FROM_SOURCE:-0}"
K_EXPR_QUOTED="'${K_EXPR//\'/\'\\\'\'}'"
export EXP_RUN_CMD_OVERRIDE="env BUILD_FROM_SOURCE=${BUILD_FROM_SOURCE_VAL} bash /mnt/hisys-data/yhuai/flash-attention/_precompute_refactor_in_pod.sh ${K_EXPR_QUOTED}"

echo "=== submit_precompute_refactor.sh ==="
echo "K_EXPR              : $K_EXPR"
echo "PYTEST_CONFIG_YAML  : $PYTEST_CONFIG_YAML"
echo "BUILD_FROM_SOURCE   : $BUILD_FROM_SOURCE_VAL"
echo "EXP_RUN_CMD_OVERRIDE: $EXP_RUN_CMD_OVERRIDE"
echo "======================================"

cd "$SLIME_ROOT/slime_trainer"
PYTHONPATH="$SLIME_ROOT" "$SLIME_VENV_PYTHON" submit.py "$PYTEST_CONFIG_YAML"
