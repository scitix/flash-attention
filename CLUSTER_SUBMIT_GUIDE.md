# How to Validate FA3 Tree Kernel Fixes on the Real Model (slime-trainer pipeline)

This document explains how to validate a candidate `flash_attn_tree_func`
fix end-to-end against the slime-trainer Qwen3-30B-A3B tree-attention
benchmark on the AI4S `rl-415` cluster (`ap-southeast-aries` region).
It covers the cluster submission path and the log markers to grep for
to confirm the bug from `BUG_REPORT_GQA_SINGLE_NODE.md` is gone.

This is the same path the slime-trainer team used to drive the 14-run
diagnosis of Bug 5. ~5 minutes per cluster run, 1 node × 8 H100 each.

---

## Two paths, depending on whether you have a local GPU

### If you have a local Hopper / H100

Run the new GQA pytest reproducer first — it's faster, deterministic,
and exercises the exact failing kernel path with no dependencies on
Megatron / Ray / SGLang:

```bash
cd /mnt/hisys-data/yhuai/flash-attention
./run_tree.sh build
./run_tree.sh test -k "single_node_gqa"
```

Both `test_flash_attn_tree_single_node_gqa` and
`test_flash_attn_tree_single_node_gqa_matches_varlen` must pass for
every parametrized combination. If they do, optionally also do a cluster
validation (Step 1+ below) to confirm the fix carries over to the real
model with multi-node tree metadata under TP=4 sharding.

### If you do NOT have a local GPU (this is the slime-trainer side)

The slime-trainer dev workstation is GPU-less, so the only validation
path available is **cluster submission**. The new pytest tests in this
repo are still the canonical reproducer, but they will be exercised
indirectly: the slime-trainer benchmark itself runs the failing kernel
path (single-node tree + GQA shapes) inside the model forward pass, and
ships a 3-way comparison diagnostic that compares `flash_attn_tree_func`
against `flash_attn_varlen_func` and a torch fp32 reference on the same
Q/K/V — exactly what the pytest tests do, but on a cluster H100.

Skip directly to **Step 1** below for that path.

---

## Step 1 — Toggle off the slime-trainer caller workaround

The slime-trainer side currently masks the bug by manually replicating
K/V to MHA shapes before calling `flash_attn_tree_func`. To validate that
the kernel fix removes the need for that workaround, edit:

```
/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/
  slime_trainer/monkey_patch/tree_training_patch/module_megatron.py
```

In `TreeAttention._forward_fa3`, remove the `repeat_interleave` block:

```python
# DELETE these lines for the validation run:
H = q.shape[2]
H_kv = k_orig.shape[2]
if H != H_kv:
    repeat = H // H_kv
    k = k_orig.repeat_interleave(repeat, dim=2).contiguous()
    v = v_orig.repeat_interleave(repeat, dim=2).contiguous()
else:
    k = k_orig
    v = v_orig

# REPLACE with:
k = k_orig
v = v_orig
```

The 3-way diagnostic in the same function (logged once on the first
TreeAttention call of layer 1) will confirm whether the kernel now matches
the torch reference.

---

## Step 2 — Submit the benchmark to the cluster

The slime-trainer side has a thin submission wrapper that bundles model,
dataset, parallelism, and the tree benchmark hooks into one YAML.

```bash
cd /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/slime_trainer
PYTHONPATH=/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention \
  /mnt/hisys-data/yqzhao/slime-trainer/.venv/bin/python \
  submit.py configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb.yaml
```

The submission prints a `Run directory:` line near the end. The full id
looks like `20260408T000255_fa3-tree-tlb`. Note it down — that's how every
log file is keyed.

The pod will run for ~5 minutes (1 warmup + 5 measured rollout-replay
steps on a 232-sample mock rollout). It deliberately does not call SGLang
or sandbox at all; the only thing it exercises is the model forward and
gradient compute path with tree-mask attention.

---

## Step 3 — Watch the run with the included monitor script

A 60-second polling monitor lives at `/tmp/monitor_fa3_tree.sh` (created
during the slime-trainer Bug 5 diagnosis). Usage:

```bash
bash /tmp/monitor_fa3_tree.sh <RUN_ID>
```

It writes to `/tmp/<RUN_ID>-monitor.log`, polls every 60s, and exits as
soon as the run reaches a terminal status. Because most diagnostic
patterns are already in its grep list, you usually just need to watch
the monitor log itself.

If `/tmp/monitor_fa3_tree.sh` doesn't exist on your shell, the inlined
contents are at the bottom of this document.

---

## Step 4 — Read the master log

The pod streams stdout/stderr back to a per-run directory under the
slime-trainer worktree:

```
/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/
  slime_trainer/experiments/_logs/runs/<RUN_ID>/master-0.log
```

For tree benchmark validation, the relevant grep markers are:

| Marker                                   | What it means                                                |
|------------------------------------------|--------------------------------------------------------------|
| `[3-WAY real model Q/K/V]`               | One-shot 3-way comparison from inside layer 1, on the actual real model Q/K/V before any K/V replication. Look for `MAX_DIFF tree-vs-varlen` and `MAX_DIFF tree-vs-ref`. |
| `[3-WAY random S=12288 MHA H=H_kv=8]`    | Same diagnostic on random MHA Q/K/V — the "known good" baseline. Should always show `MAX_DIFF tree-vs-varlen=0.000000e+00`. |
| `[loss_inputs mode=tree]` `logits.mean=` | Per-microbatch logits mean. For a fixed kernel, expect ≈ 5–8. The broken kernel produces ≈ 3.6 (visibly flatter softmax). |
| `[log_probs_out mode=tree] global: ... mean=` | Per-microbatch teacher-forced log_prob mean. For a fixed kernel, expect ≈ −0.6 to −1.5. The broken kernel produces ≈ −9.78. |
| `[ray-job] final_status=`                | `SUCCEEDED` if all 6 rollout-replay steps completed. `FAILED` typically with `Unexpected result nan ... grad norm for bucket #0` for the broken kernel. |

A successful kernel fix validation on the real model looks like this:

```bash
grep -E "3-WAY real model|MAX_DIFF|log_probs_out mode=tree.*mean=|final_status" \
  /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/slime_trainer/experiments/_logs/runs/<RUN_ID>/master-0.log
```

You want:

```
[3-WAY real model Q/K/V] ... MAX_DIFF tree-vs-varlen=<small>  MAX_DIFF tree-vs-ref=<small>
[log_probs_out mode=tree] ... mean=-6.xxxxe-01     ← around -0.6
[ray-job] final_status=SUCCEEDED
```

Currently broken (with the caller-side workaround disabled) looks like:

```
[3-WAY real model Q/K/V] ... MAX_DIFF tree-vs-varlen=5.080795e-02 ❌
                            MAX_DIFF tree-vs-ref=5.072407e-02 ❌
                            MAX_DIFF varlen-vs-ref=1.736060e-04
[log_probs_out mode=tree] ... mean=-9.778xxxe+00 ❌
RuntimeError: ... found NaN in local grad norm for bucket #0 ...
[ray-job] final_status=FAILED
```

---

## Stopping a stuck run

If a run hangs or you decide to abort early:

```bash
cd /mnt/hisys-data/yhuai/slime-trainer
PYTHONPATH=$PWD .venv/bin/python slime_trainer/scripts/exp_ctl.py \
  list --status all --platform ap-southeast
PYTHONPATH=$PWD .venv/bin/python slime_trainer/scripts/exp_ctl.py \
  stop fa3-tree-tlb -y
```

This is preferred over `siflow_stop`, which is all-or-nothing and would
also kill any unrelated experiments.

---

## What the benchmark uses on the slime-trainer side (read-only summary)

The benchmark config under
`slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb.yaml`
is rigged so that:

- `model: qwen3-30B-A3B` → 32 attention heads, 4 query groups (GQA 8:1),
  `kv-channels=128`, `qk-layernorm`
- `parallelism: tp=4 pp=1 cp=1 ep=8` → per-rank `H=8, H_kv=1` (per-rank
  MQA), 1 node × 8 H100, no offload
- `--enable-tree-training --max-tokens-per-tree 12288` → tree packing
  with up to 12288 tokens per micro-batch
- `--benchmark-data-path /mnt/hisys-data/yhli/slime-trainer/.../0.pt` →
  pre-recorded mock rollout (232 samples, 64 prompt groups, prefix
  ~1280 tokens, total length 1456-8801)
- `--debug-train-only --no-offload-train` → skip update_weights and
  CPU offload, focus the run on attention forward + grad compute

Each step of the rollout-replay loop runs the model in `forward_only`
mode for log_prob computation, then a fake training step to exercise
backward. The 3-way diagnostic in `TreeAttention._forward_fa3` fires
exactly once on the first layer of the first micro-batch.

---

## If you don't have a kernel fix ready and just want to reproduce on the cluster

```bash
cd /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention
# (revert the K/V replication workaround in TreeAttention._forward_fa3 first)
cd slime_trainer
PYTHONPATH=/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention \
  /mnt/hisys-data/yqzhao/slime-trainer/.venv/bin/python \
  submit.py configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb.yaml
bash /tmp/monitor_fa3_tree.sh <run_id_from_above>
```

---

## Inline copy of `monitor_fa3_tree.sh`

In case the file is missing on your shell (it lives in `/tmp/` and `/tmp/`
is not shared across pods):

```bash
#!/bin/bash
RUN_ID="${1:?usage: $0 RUN_ID}"
RUN_DIR="/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention/slime_trainer/experiments/_logs/runs/$RUN_ID"
LOG="$RUN_DIR/master-0.log"
MON_LOG="/tmp/${RUN_ID}-monitor.log"

echo "[monitor-start] $(date) run=$RUN_ID" > "$MON_LOG"

GREP_PATTERNS="3-WAY|MAX_DIFF|loss_inputs mode=tree.*logits|log_probs_out mode=tree|TREE PATH executed|perf [0-9]:|final_status|RuntimeError|NaN|OutOfMemoryError"

for i in $(seq 1 90); do
  TS=$(date +%H:%M:%S)
  STATUS="?"
  if [ ! -d "$RUN_DIR" ]; then STATUS="QUEUEING"; fi
  if [ -f "$RUN_DIR/.started" ]; then STATUS="RUNNING"; fi
  if [ -f "$RUN_DIR/.completed" ]; then STATUS="COMPLETED"; fi
  if [ -f "$RUN_DIR/.failed" ]; then STATUS="FAILED"; fi
  if [ -f "$LOG" ]; then
    LOG_TAIL=$(grep -E "$GREP_PATTERNS" "$LOG" 2>/dev/null | tail -5 | tr '\n' '|')
  else
    LOG_TAIL="(no log)"
  fi
  echo "[poll $i $TS] status=$STATUS | $LOG_TAIL" >> "$MON_LOG"
  if [ "$STATUS" = "COMPLETED" ] || [ "$STATUS" = "FAILED" ]; then
    echo "[monitor-end $TS] terminal=$STATUS" >> "$MON_LOG"
    break
  fi
  sleep 60
done
```

---

## Summary acceptance bar for the kernel fix

A candidate fix is "done" when the cluster validation passes:

- With the slime-trainer caller-side `repeat_interleave` workaround
  removed and a fresh cluster run, the `master-0.log` shows:
  - `MAX_DIFF tree-vs-varlen ≤ 5e-3` for the `[3-WAY real model Q/K/V]` line
  - `[log_probs_out mode=tree]` `mean ≈ -0.6`
  - `[ray-job] final_status=SUCCEEDED`

If you also have a local Hopper, additionally run
`./run_tree.sh test -k "single_node_gqa"` and confirm every parametrized
combination passes — that test is the unit-level version of the same
correctness check and is much faster to iterate against than cluster runs.

The slime-trainer dev workstation is GPU-less, so from that side the
**cluster run is the only validation path** and is the bar that has to
go green before the fix is shippable.

When both check, ping the slime-trainer team and they'll run the full
5-config tree-attention benchmark (A/B/C/D/E) for the perf comparison.
