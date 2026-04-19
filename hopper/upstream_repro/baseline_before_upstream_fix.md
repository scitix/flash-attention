# Full-232 pre-fix baseline (sort + RoPE fix applied, FA3 kernel bug still present)

**Captured**: 2026-04-09
**Branch**: `feat/tree-attention` (worktree at
`.claude/worktrees/tree-attention`)
**Wheel**: `flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl`
md5 `2d224927a034c177ce88499711f962b2`

This report snapshots the per-sample log_probs distribution **right
before** the FA3 tree kernel fix lands. After upstream ships the fix,
rerun the same experiment and compare against this baseline — the
expectation is that every sample moves to `cos_sim >= 0.99999` and
`max_abs <= 1e-4`.

## Runs

| | run_id | UUID | dump dir |
|---|---|---|---|
| tree | `20260409T084603_fa3-tree-17b-f` | `7db7a1da-0d58-4d12-899c-caf92601d324` | `benchmark_results/fa3_tree_tree_lb_1p7b_full/` |
| varlen | `20260409T084611_fa3-vl-17b-f` | `178fa6ea-5b9e-4ca9-9fd7-bb00c240aa17` | `benchmark_results/fa3_varlen_tree_lb_1p7b_full/` |

Config pair:
- `slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb-1p7b-full.yaml`
- `slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-varlen-tree-lb-1p7b-full.yaml`

Both point at
`/mnt/hisys-data/yhli/slime-trainer/.../merged_train_data/0.pt`
(232 samples, 64 prompt groups: 1 singleton + 63 multi-leaf, group
sizes in `[2..10]`).

## Comparison (raw)

```
python3 slime_trainer/scripts/tree_attention_compare_log_probs.py \
  --tree-dir   benchmark_results/fa3_tree_tree_lb_1p7b_full \
  --varlen-dir benchmark_results/fa3_varlen_tree_lb_1p7b_full \
  --top-worst 15 \
  --json-out /tmp/full232_pre_fix_baseline.json
```

```
 paired samples       : 220
 total response tokens: 195 350
 tokens diff > 1e-3   : 51 222  (26.22%)
 min cos_sim          : 0.9993047714
 max |log_prob diff|  : 8.791027e-01

 cos_sim distribution:
   bitwise          (max_abs == 0.0) : 1
   cos >= 0.99999                    : 69   (includes the 1 bitwise)
   cos >= 0.9999  (and < 0.99999)    : 40
   cos >= 0.999   (and < 0.9999)     : 111
   cos >= 0.99    (and < 0.999)      : 0
   cos >= 0.9     (and < 0.99)       : 0
   cos <  0.9                        : 0
```

220 out of 232 samples were paired; the 12 missing samples were
dropped by slime's tree-LB dp-sync truncation (`_split_forests_to_target`
pads ranks to a common tree count, so a few samples fall off the end
when the partition count isn't exactly divisible).

Worst 10 cases (all in the `[0.999, 0.9999)` bucket):

```
      tl     rl group pos      cos_sim     max_abs    mean_abs      >1e-3
    3325   1007     3   1   0.99930477   5.863e-01   3.562e-02   530/1007
    4291   2073     2   1   0.99934071   6.434e-01   3.395e-02  1064/2073
    3398   2337     4   0   0.99936014   5.976e-01   2.689e-02  1082/2337
    2305   1253     3   0   0.99939275   3.822e-01   3.548e-02   675/1253
    3789    476     4   3   0.99940068   3.107e-01   2.054e-02   163/476
    5782   4753     2   0   0.99940431   5.398e-01   2.668e-02  2191/4753
    4879   3850     4   0   0.99940592   4.596e-01   2.553e-02  1720/3850
    6819   1130     2   1   0.99941438   4.084e-01   3.291e-02   559/1130
    2999   1501     7   1   0.99942178   3.837e-01   3.084e-02   772/1501
    2438   1379     3   0   0.99943030   5.638e-01   2.586e-02   582/1379
```

(`group` = size of the prompt group this sample belongs to;
`pos` = statically-predicted leaf index, see caveat below.)

## Interpretation

- **No catastrophic outliers** — every paired sample is in `cos > 0.999`.
  This is the first direct confirmation that the two slime-side fixes
  (tree-node sort by `start_idx`, tree-aware RoPE gather in
  `RotaryEmbedding.forward`) successfully eliminate the catastrophic
  `cos < 0.9` and `cos < 0.99` residuals seen in the pre-fix dump
  (e.g., baba `B cos=0.906`, max=15.18).
- **Residual magnitude is consistent across the dataset** (`cos` in
  `[0.9993, 1.0]`, `max_abs <= 0.88`) and matches the signature of the
  FA3 tree kernel second-leaf boundary bug as observed in the abmin
  dumps (layer-1 `max_abs = 3.906e-3`, amplified ~150× through 28
  layers to the end-to-end log_prob residual).
- **Label prediction limitation**: the
  `tree_attention_label_leaves.py` script sorts each prompt group by
  row index in the raw rollout dump and calls the first row
  "leaf 0". At runtime, however, slime's load balancer (`group_balanced_partition`
  followed by `build_packed_tree_batch_miles`) determines which
  sequence is inserted first into each trie, which does not
  necessarily match row order. As a result, the baseline analyzer
  reports ~62 "first_leaf with residual" — these are not new slime
  bugs, they are later-leaf samples mislabeled as first-leaf by the
  static prediction. The **raw cos distribution is the authoritative
  signal**; the label analysis is a convenience that needs a runtime
  leaf-index dump to be fully trustworthy.

## Acceptance bar for the post-fix rerun

When upstream fixes the kernel and we rerun:

| metric | current baseline | acceptance |
|---|---|---|
| `min cos_sim` | `0.9993` | `>= 0.99999` |
| `max |log_prob diff|` | `8.79e-1` | `<= 1e-4` |
| `n samples cos >= 0.99999` | 69/220 | **220/220** |
| `n samples bitwise (max=0)` | 1/220 | **~220/220** or very close |
| catastrophic (`cos < 0.99`) | 0 | 0 |

The one bitwise sample is the singleton prompt group (size 1,
no siblings, no tree structure), which stays untouched by the
kernel bug and remains bitwise equal to varlen.

## Commands used

```bash
# 1. Run both benchmarks
cd .claude/worktrees/tree-attention
BENCHMARK_DISABLE_DYNAMIC_BATCH=1 PYTHONPATH=$PWD python3 slime_trainer/submit.py \
  slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-tree-tree-lb-1p7b-full.yaml
BENCHMARK_DISABLE_DYNAMIC_BATCH=1 PYTHONPATH=$PWD python3 slime_trainer/submit.py \
  slime_trainer/configs/experiments/infra/tree-attention-benchmark/fa3-varlen-tree-lb-1p7b-full.yaml

# 2. Per-sample compare
python3 slime_trainer/scripts/tree_attention_compare_log_probs.py \
  --tree-dir   /mnt/hisys-data/yhuai/slime-trainer/benchmark_results/fa3_tree_tree_lb_1p7b_full \
  --varlen-dir /mnt/hisys-data/yhuai/slime-trainer/benchmark_results/fa3_varlen_tree_lb_1p7b_full \
  --top-worst 15 \
  --json-out /tmp/full232_pre_fix_baseline.json

# 3. Label-overlay (convenience only — see caveat)
python3 slime_trainer/scripts/tree_attention_label_leaves.py \
  --rollout /mnt/hisys-data/yhli/slime-trainer/slime_trainer/experiments/_logs/runs/20260331T121953_t30a3-rn8-data/merged_train_data/0.pt \
  --out /tmp/full232_labels.json
python3 slime_trainer/scripts/tree_attention_analyze_baseline.py \
  --compare-json /tmp/full232_pre_fix_baseline.json \
  --labels-json  /tmp/full232_labels.json
```

Retain `/tmp/full232_pre_fix_baseline.json` somewhere durable if you
want a numeric reference for the post-fix comparison. The JSON is
~200 KB and contains per-sample `cos_sim / max_abs / mean_abs` for
every paired sample.
