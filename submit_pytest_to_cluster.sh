#!/bin/bash
# Submit a pytest run to the AI4S rl-415 H100 cluster.
#
# Reuses the slime-trainer pod template (image / mounts / FA3 wheel install
# hook / resource pool) by going through `submit.py`, but overrides the
# generated EXP_RUN_CMD via the EXP_RUN_CMD_OVERRIDE escape hatch in
# slime-trainer/submit.py:953 so the master pod runs pytest directly
# instead of the Megatron train.py ray-job.
#
# Default test selector reproduces BUG_REPORT_GQA_SINGLE_NODE.md (the
# new `single_node_gqa` parametrizations in hopper/test_flash_attn_tree.py).
# Override with the first positional arg, e.g.:
#   ./submit_pytest_to_cluster.sh "test_flash_attn_tree_output and bf16"
#
# Output: master-0.log under
#   /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/
#     slime_trainer/experiments/_logs/runs/<RUN_ID>/master-0.log
# is tee'd from the pod stdout, so the pytest output ends up there.

set -euo pipefail

K_EXPR="${1:-single_node_gqa}"

SLIME_ROOT="/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention"
SLIME_VENV_PYTHON="/mnt/hisys-data/yqzhao/slime-trainer/.venv/bin/python"
PYTEST_CONFIG_YAML="configs/experiments/infra/tree-attention-benchmark/fa3-pytest-single-node-gqa.yaml"

# The command the master pod will execute. We delegate to a separate
# shell script (_pytest_runner_in_pod.sh) so that the multi-layer escape
# pipeline (submit.py env → ai4s template → pod runner_script → eval)
# only has to carry a single argv-style command line, no nested $() / quotes.
#
# The runner script does the python/torch/flash_attn sanity check + pytest
# invocation. We deliberately do NOT use `ray job submit` — pytest doesn't
# need ray; the master pod runs the command directly after starting the
# (degenerate, single-node) ray head.
# BUILD_FROM_SOURCE=1 ./submit_pytest_to_cluster.sh ... → rebuild FA3 from
# the local source tree inside the pod before running pytest. Pass through
# as part of the env-prefixed command.
BUILD_FROM_SOURCE_VAL="${BUILD_FROM_SOURCE:-0}"
PYTEST_VARIANT_VAL="${PYTEST_VARIANT:-localpy_localso}"
# K_EXPR may contain spaces (e.g. "foo or bar"); wrap in single quotes so the
# pod shell keeps it as one argv entry when eval'ing EXP_RUN_CMD_OVERRIDE.
K_EXPR_QUOTED="'${K_EXPR//\'/\'\\\'\'}'"
export EXP_RUN_CMD_OVERRIDE="env BUILD_FROM_SOURCE=${BUILD_FROM_SOURCE_VAL} PYTEST_VARIANT=${PYTEST_VARIANT_VAL} bash /mnt/hisys-data/yhuai/flash-attention/_pytest_runner_in_pod.sh ${K_EXPR_QUOTED}"

echo "=== submit_pytest_to_cluster.sh ==="
echo "K_EXPR              : $K_EXPR"
echo "PYTEST_CONFIG_YAML  : $PYTEST_CONFIG_YAML"
echo "EXP_RUN_CMD_OVERRIDE: $EXP_RUN_CMD_OVERRIDE"
echo "==================================="

cd "$SLIME_ROOT/slime_trainer"
PYTHONPATH="$SLIME_ROOT" "$SLIME_VENV_PYTHON" submit.py "$PYTEST_CONFIG_YAML"
