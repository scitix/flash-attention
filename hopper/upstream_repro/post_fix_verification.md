# Post-fix verification runbook

Follow these steps **after** upstream lands a fix to the FA3 tree
attention kernel and ships a new wheel.

The acceptance bar is `all 232 samples from the Qwen3-1.7B rollout dump
match varlen to cos_sim >= 0.99999 and max_abs <= 1e-4`, ideally with
the majority bitwise equal.

## 1. Install the new wheel

```bash
pip install --force-reinstall /path/to/new/flash_attn_3-3.0.0-*.whl

# Confirm install
python3 -c "import flash_attn_interface, hashlib, os; \
  f = flash_attn_interface.__file__; \
  print(f, os.path.getsize(f))"
```

## 2. Quick sanity: standalone abmin repro

The minimal repro in ``upstream_repro/`` should flip from failing to
passing without any change to its inputs.

```bash
cd bug_repro_fa3_tree/upstream_repro
python3 reproduce.py --rerun-kernels
```

Expected output on a fixed wheel: the `[3]` output comparison at the
end of the run should now show `max_abs == 0` for the `B_unique`
segment (previously `3.906e-03`). The assertion in the script will
fail with "Tree and varlen outputs should differ — if this assertion
fires, the bug may already have been fixed in the installed FA3
version." — which is **good news**.

(If you need the assertion to not fire after the fix, update the
script to expect bitwise equality instead.)

## 3. Full 232-sample forward verification

From the tree-attention worktree, with `BENCHMARK_DISABLE_DYNAMIC_BATCH=1`
exported so varlen and tree both run in the same static-mb=1 shape:

```bash
cd /mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention

BENCHMARK_DISABLE_DYNAMIC_BATCH=1 PYTHONPATH=$PWD python3 slime_trainer/submit.py \
  slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb-1p7b-full.yaml

BENCHMARK_DISABLE_DYNAMIC_BATCH=1 PYTHONPATH=$PWD python3 slime_trainer/submit.py \
  slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-varlen-tree-lb-1p7b-full.yaml
```

Each run is ~3-5 minutes on a 1-node × 4-GPU slot. Outputs land in:

```
benchmark_results/fa3_tree_tree_lb_1p7b_full/log_probs_fa3_tree_rank*.pt
benchmark_results/fa3_varlen_tree_lb_1p7b_full/log_probs_fa3_varlen_rank*.pt
```

## 4. Per-sample diff with strict thresholds

```bash
python3 slime_trainer/scripts/tree_attention_compare_log_probs.py \
  --tree-dir   /mnt/hisys-data/yhuai/slime-trainer/benchmark_results/fa3_tree_tree_lb_1p7b_full \
  --varlen-dir /mnt/hisys-data/yhuai/slime-trainer/benchmark_results/fa3_varlen_tree_lb_1p7b_full \
  --top-worst 30 \
  --expected-cos 0.99999 \
  --expected-max-abs 1e-4 \
  --json-out /tmp/full232_post_fix.json
```

The script exits non-zero if any sample fails. Expected output on a
fixed wheel:

```
 paired samples       : 232 * n_ranks
 min cos_sim          : >= 0.99999
 max |log_prob diff|  : <= 1e-4
 cos_sim distribution:
   bitwise          : should be the vast majority
   cos >= 0.99999   : rest
   cos <  0.99999   : 0
 PASS: all samples satisfy expected thresholds.
```

## 5. (Optional) Compare against the pre-fix baseline

If you saved a baseline JSON from the current (pre-fix) run, you can
diff it against the post-fix JSON to see exactly which samples moved:

```bash
python3 - <<'PY'
import json
pre = json.load(open("/tmp/full232_pre_fix_baseline.json"))
post = json.load(open("/tmp/full232_post_fix.json"))
pre_map  = {(s["rank"], s["flat_idx"]): s for s in pre["samples"]}
post_map = {(s["rank"], s["flat_idx"]): s for s in post["samples"]}
n_fixed = 0
for k, pre_s in pre_map.items():
    post_s = post_map.get(k)
    if post_s is None:
        continue
    if pre_s["cos_sim"] < 0.99999 and post_s["cos_sim"] >= 0.99999:
        n_fixed += 1
print(f"samples improved from cos<0.99999 to cos>=0.99999: {n_fixed}")
print(f"expected: ~168 (second+-leaf samples affected by the kernel bug)")
PY
```

Expected: roughly 168 samples move from "cos ≈ 0.9994" to
"cos >= 0.99999".

## 6. (Optional) Correlate with leaf-position labels

The per-sample labels (pre-computed with
`tree_attention_label_leaves.py`) predict which samples had the bug.
All labeled `later_leaf` samples should be in the "improved" set:

```bash
python3 - <<'PY'
import json
labels = json.load(open("/tmp/full232_labels.json"))
post = json.load(open("/tmp/full232_post_fix.json"))
# Map post samples back to (tl, rl); group_size determines trie layout.
by_tl_rl = {}
for s in post["samples"]:
    by_tl_rl.setdefault((s["tl"], s["rl"]), []).append(s)

n_later = 0
n_later_passing = 0
for lbl in labels["samples"]:
    if lbl["leaf_position_in_trie"] == 0:
        continue
    n_later += 1
    key = (lbl["tl"], lbl["rl"])
    matches = by_tl_rl.get(key, [])
    if matches and all(m["cos_sim"] >= 0.99999 for m in matches):
        n_later_passing += 1
print(f"later-leaf samples: {n_later}")
print(f"later-leaf samples that pass after fix: {n_later_passing}")
PY
```

## Acceptance decision

The forward path is considered verified if:

1. `reproduce.py --rerun-kernels` no longer shows a second-leaf
   discrepancy (or shows `max_abs == 0`).
2. `tree_attention_compare_log_probs.py` on the full 232-sample run
   exits with PASS under `--expected-cos 0.99999 --expected-max-abs 1e-4`.
3. Optional sanity: the per-rank log_probs file sizes are identical
   between tree and varlen (they should — same number of entries, same
   per-entry size).

If all three hold, the slime tree training forward path is equivalent
to the varlen path on the full 232-sample Qwen3-1.7B rollout mix, and
the upstream fix is confirmed for forward.

## Backward-pass follow-up

The tree kernel's backward path (`flash_attn_tree_bwd_func`) has not
yet been verified against the varlen backward. A future runbook should
add:

1. A hook to dump `grad_q / grad_k / grad_v` in
   `_FA3TreeAttnFunc.backward` (symmetric to the forward hook that
   already exists in `module_megatron._maybe_dump_qkv`).
2. A varlen counterpart hook in the Megatron attention backward path.
3. Per-sample gradient cos_sim / max_abs comparison, same structure
   as `tree_attention_compare_log_probs.py` but over gradient tensors.
