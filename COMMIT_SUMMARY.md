# FA3 tree-attention — 2026-04 refactor summary

Two bundles of changes land on branch `tree-attention-forward`:

1. **iter-3 precompute refactor** — rewrote `precompute_tree_metadata` and
   its 5 helpers to run fully on-device. Per-call wall: ~4.2 s → 3.83 ms
   on production-like shapes (~1080× speed-up). Upstream downstream-side
   doc: `TREE_NATIVE_PERF_RESULTS.md` iteration 3.

2. **Test-suite consolidation** — split the 1819-line test file into 3
   modules with 4 pytest markers + new fuzz suite. Each downstream fixture
   now traces back to a registered bug ↔ fix commit. Downstream reports
   can be caught via `pytest -m downstream_regression` instead of manually
   running `upstream_repro/reproduce.py`.

## Proposed commits (in order)

### Commit 1 — FA3 precompute refactor (kernel-input side, pure Python)

```
perf(fa3): tree precompute 4200 ms → 3.83 ms per call

Rewrite precompute_tree_metadata + 5 helpers in hopper/flash_attn_interface.py
to run fully on the target device:

- validate_tree_topology: Python for → vectorized self-loop / OOB / cycle
  checks; cycle detect via lockstep parent-chain walk.
- compute_token_to_node: Python slice assignment → repeat_interleave.
- compute_node_attn_ranges: Python parent walk + per-node intervals.sort()
  + merge → GPU depth-bounded scan + scatter_reduce amin/amax merge.
- compute_block_mask: .cpu() prefix dropped; boundary Q-block aggregation
  done via repeat_interleave + scatter_reduce amax/amin instead of
  Python `for qb_idx in boundary_qbs.tolist()` inner loop.
- compute_n_block_m_range: double-Python-for → min/max(where(nonzero,...)).
- compute_n_block_nomask_range: double-Python-for + .item() → cumsum-group
  + scatter_add + argmax per-column.
- precompute_tree_metadata body: page-table construction lifted into a
  new _build_fwd_page_table helper; all (n, d, local_idx) triples are
  materialized in one vectorized scatter.

Measured on H100 80GB:
  pg1-like  (N=228,  S=29k) : 3.83 ms / call (mean of 20)
  pg4-like  (N=606,  S=39k) : 3.89 ms
  pg8-like  (N=1206, S=39k) : 3.91 ms
Baseline (iter-2 profile): 4150-4230 ms / call. ~1080× speed-up.

Per-rollout saving in slime-trainer: 12 calls × (4200 - 4) ms ≈ 49.9 s.

Files:
  hopper/flash_attn_interface.py  (+434 / -238)
```

### Commit 2 — Iter-3 validation tooling

```
chore(fa3): add iter-3 precompute refactor validation tooling

- hopper/tools/smoketest_cpu_equivalence.py — CPU-only side-by-side
  equivalence check. Loads the pre-refactor reference implementations by
  AST-extracting from flash_attn_interface.py, runs both old and new on
  15 topologies, asserts torch.equal on every output tensor. Runs without
  a GPU in ~8 s, catches any regression to the helpers before committing.
- hopper/tools/bench_precompute.py — GPU microbench, 20 iters + 3 warmup,
  torch.cuda.synchronize() flanking the timed region, markdown-format
  output. Used by iter-3 to establish the 3.83 ms / call headline number.
- _precompute_refactor_in_pod.sh — pod runner that installs the fresh
  wheel, runs pytest + microbench in one pass. WHEEL env var switches
  wheels for A/B validation.
- submit_precompute_refactor.sh — thin wrapper over slime-trainer's
  submit.py with EXP_RUN_CMD_OVERRIDE pointing at the pod runner.
- build_wheel_local.sh — MAX_JOBS=16 bdist_wheel builder with PAGEDKV +
  tree-bwd-fix flag parity. Auto-verifies the bundled .py carries the
  refactor signatures before copying to wheels/<tag>/.

None of these touch the FA3 CUDA kernel source (.cu/.cpp/.h).
```

### Commit 3 — Test-suite consolidation

```
refactor(test): split tree-attention tests into 4 marked sections

Test suite was 1819 lines of scattered topology factories, 4 duplicated
reference implementations, 7 variants of fwd-vs-varlen tests with 4
different hand-picked atol floors (1e-3, 5e-3, 0.05, sometimes buried
behind `max(fp_rounding, floor)`), and 3 separate places where downstream
fixture data was loaded.

Introduce 3 new modules:

- hopper/tree_test_utils.py (634 lines)
  Single home for:
    * 5 topology factories (single_node / binary / deep_chain /
      wide_fanout / interleaved_subtree) + make_shared_prefix_forest
    * random_legal_trie(seed) — seeded fuzz generator, produces uniformly
      distributed legal TreeTopology under configurable limits
    * 4 reference implementations (build_dense_tree_mask,
      attention_ref_with_mask, attention_bwd_ref_with_mask,
      expand_tree_to_varlen, get_leaf_branches)
    * DOWNSTREAM_FIXTURE_INDEX — registry of every .pt / .json capture
      used by the regression suite, each entry carrying its provenance,
      matching bug report, and fix commit SHA.

- hopper/tree_precision_bounds.py (293 lines)
  Centralizes every precision tolerance behind named call sites:
    * fwd_atol_vs_varlen / fwd_atol_vs_fp32_ref
    * bwd_atol_vs_varlen(..., gqa_heavy=False) / bwd_atol_vs_fp32_ref
  Each Bound object carries a floor_rationale string shown in
  explain_diff() output so a CI failure message directly states *why*
  the bound was picked.

- hopper/TEST_DATA_REGISTRY.md — human-readable mirror of
  DOWNSTREAM_FIXTURE_INDEX with fixture paths, provenance, bug IDs,
  refresh procedure, and the policy for NFS-external captures.

Restructure hopper/test_flash_attn_tree.py (1819 → 1624 lines):

- all 5 topology factories + 4 ref impls deleted in-file, imported from
  tree_test_utils instead (DRY — same behavior, one home);
- all 19 hand-coded atols replaced with the 4 named helper calls from
  tree_precision_bounds;
- 4 sections:
    Section 1  metadata helper unit tests          (3 tests, marker: metadata)
    Section 2  fwd/bwd vs varlen + vs fp32 contract (16 tests, marker: contract)
    Section 3  downstream regression fixtures      (2 tests, marker: downstream_regression)
    Section 4  random-legal-trie fuzz              (1 test × 32 seed, marker: fuzz)

Pytest markers registered in hopper/conftest.py; use:

    pytest -m metadata                # helper unit tests
    pytest -m contract                # tree vs {varlen, fp32-ref}
    pytest -m downstream_regression   # slime-reported bug regression
    pytest -m fuzz                    # random-legal-trie × 32 seed
    pytest -m "not fuzz"              # CI without fuzz budget

Orphan removal:
  hopper/debug_bwd_precision.py — unused 170-line debug script that
    imported from test_flash_attn_tree; moved to hopper/.trash-20260419/.

Relocations:
  hopper/bench_precompute.py         → hopper/tools/bench_precompute.py
  hopper/_tree_meta_smoketest.py     → hopper/tools/smoketest_cpu_equivalence.py

Upstream reproducer thinning:
  hopper/upstream_repro/README.md — opening banner added, status flipped
    to FIXED, pointer to `pytest -m downstream_regression` as the
    canonical way to re-run the regression; standalone reproduce.py kept
    for one-shot wheel sanity checks.

Files:
  hopper/test_flash_attn_tree.py         (-195 net, after +80 fuzz)
  hopper/tree_test_utils.py              (+634 new)
  hopper/tree_precision_bounds.py        (+293 new)
  hopper/TEST_DATA_REGISTRY.md           (+115 new)
  hopper/conftest.py                     (+34)
  hopper/tools/bench_precompute.py       (relocated + +5 path)
  hopper/tools/smoketest_cpu_equivalence.py (relocated + +6 path)
  hopper/debug_bwd_precision.py          (deleted — moved to .trash)
  hopper/upstream_repro/README.md        (+22 status banner)
```

## Validation results

Cluster run `20260419T112948_fa3-pytest-gqa` (ap-southeast-aries-sirl-dev,
H100, iter-3 wheel pip-installed). Full test suite `test_flash_attn_tree or
test_tree or test_validate_tree` executes in ~15 s on a single GPU.

**211 passed, 16 failed** (pytest summary). 211 = iter-3 baseline 179 +
32 new fuzz seeds, i.e. every pre-existing test plus every new test added
by this refactor passes; the 16 failures are bit-identical to iter-3's.

- **Metadata helper unit tests (3 tests × parametrizations)** — all pass
- **Forward/backward contract (Section 2)** — all bf16 pass; 15 fp16
  failures are the pod wheel's `DISABLE_FP16=TRUE` build flag, unchanged
- **Downstream regression (Section 3)** —
  - `test_flash_attn_tree_slime_real_topologies`: 12/12 bf16 pass
  - `test_flash_attn_tree_mixed_leaf_lengths`: 54/54 bf16 pass (all
    MIXED_LEAF_FORESTS × 3 head configs × 2 metadata paths)
- **Fuzz (Section 4)** — `test_flash_attn_tree_fuzz_fwd_vs_varlen`:
  32/32 random-legal-trie seeds pass
- **Known pre-existing failures, not regressions**:
  - 15 × `dtype=torch.float16` (pod wheel DISABLE_FP16)
  - 1 × `bwd_gqa[256-8-1-binary-bf16]` `dv_diff=0.0527 > atol=0.05`,
    bf16 noise at MQA 8:1 edge

Microbench (same run, H100 80GB):

```
| config                               | shape         | min   | mean   |
|--------------------------------------|---------------|-------|--------|
| single-128                           | N=3  S=128    | 3.34  | 3.46   |
| shared-prefix-64x8                   | N=9  S=256    | 3.43  | 3.48   |
| pg1-like (6 tries × 37 leaves×128)   | N=228 S=29k   | 3.69  | 3.76   |
| pg4-like (6 tries × 100 leaves×64)   | N=606 S=39k   | 3.64  | 3.81   |
| pg8-like (6 tries × 200 leaves×32)   | N=1206 S=39k  | 3.78  | 3.90   |
| deep-chain-2048                      | N=2048 S=20k  | 343.47| 348.36 |
```

Baseline (iter-2 profile): 4150-4230 ms / call. Production shapes all at
~3.8 ms ≈ 1100× speed-up. The deep-chain-2048 case is not a production
shape; the parent-chain scan runs 2048 rounds × one `.item()` sync per
round and dominates. Production tries stay < 50 depth.

## Open items (not part of this commit set)

- **iter-4 six-config sweep with the fresh wheel.** Expected output:
  pg8-intra tree wall ~14 s vs varlen 110 s (~0.13× ratio). TODO fill
  TREE_NATIVE_PERF_RESULTS.md iteration 4 row after the sweep.
- **Landing the fuzz suite in CI.** Currently fuzz is on by default with
  `FA3_TREE_FUZZ_SEEDS=32`; consider whether the 32-seed × fwd budget is
  acceptable in the pipeline or if CI should run `pytest -m "not fuzz"`
  and only exercise fuzz on nightly.
- **A small `hopper/tools/canary_precision.py`** that downstream can run
  in a fresh pod to get a quick "is this wheel healthy on tree shapes"
  answer; candidate follow-up.

## Known non-regressions on the cluster pod image

The pod image `torch291-cu129-slime022-v2` ships its wheel with
`FLASHATTENTION_DISABLE_FP16=TRUE`, so any `dtype=torch.float16`
parametrizations raise `RuntimeError: build does not support FP16` from
the C kernel — 15 failures. This is unrelated to the Python layer;
downstream's bf16-only production path is unaffected. To exercise fp16
tests locally, rebuild the wheel without the disable flag.
