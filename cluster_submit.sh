#!/bin/bash
# One-shot cluster submission wrapper. Takes a runner script + tag, sets the
# EXP_RUN_CMD_OVERRIDE escape hatch, and submits via slime-trainer's submit.py.
#
# Usage:
#   ./cluster_submit.sh <runner_script> <tag> [submit_yaml]
#
# Default submit_yaml is the no-op pytest config we already use for ad-hoc
# kernel-side experiments. The runner script is invoked inside the pod with
# the tag as its single positional arg.
set -e

RUNNER_SCRIPT="${1:?usage: $0 <runner_script> <tag> [submit_yaml]}"
TAG="${2:?usage: $0 <runner_script> <tag> [submit_yaml]}"
SUBMIT_YAML="${3:-configs/experiments/infra/tree-attention-benchmark/fa3-pytest-single-node-gqa.yaml}"

SLIME_ROOT="/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention"
SLIME_PY="/mnt/hisys-data/yqzhao/slime-trainer/.venv/bin/python"

export EXP_RUN_CMD_OVERRIDE="bash ${RUNNER_SCRIPT} ${TAG}"

cd "${SLIME_ROOT}/slime_trainer"
PYTHONPATH="${SLIME_ROOT}" "${SLIME_PY}" submit.py "${SUBMIT_YAML}" 2>&1 | grep "Run directory"
