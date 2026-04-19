# FA3 Tree-Attention Test Fixtures — Registry

This document is the single source of truth for **what every `.pt` / `.json`
fixture in the FA3 tree-attention test suite is, where it came from, which
bug it guards against, and which commit fixed that bug**. Tests reference
fixtures by the `key` in the third column via `tree_test_utils.DOWNSTREAM_FIXTURE_INDEX`;
do not hard-code paths in new tests.

## Why a registry

Tree-attention kernel bugs tend to re-surface in new guises (GQA single-node,
mixed-leaf-lengths second-leaf, 3-sid interleaved bwd dq amplification — all
of which were reported by slime-trainer during 2026-04). For each of those
we captured enough state from the failing run to reproduce the bug locally.
Without a registry, those captures drifted into assorted `.pt` files in
various directories with no provenance, and a future engineer seeing a
fixture has no way to tell whether it is still live or safe to prune.

Every entry here maps 1:1 to a `DownstreamFixture` in
`tree_test_utils.py`. Adding a new regression: (1) commit the `.pt` to
`hopper/test_data/` (or record an NFS path for large captures),
(2) register in `DOWNSTREAM_FIXTURE_INDEX`, (3) add a row to this table.

## In-repo fixtures (small, always loadable)

| Key | Path | Kind | Provenance | Bug → Fix |
|---|---|---|---|---|
| `slime_mixed_leaf_topologies` | `hopper/test_data_mixed_leaf_lens.pt` | topology | Extracted offline from slime's `ab_min.pt`, `abab_x32.pt`, `baba_x32.pt`. Contains the `(cu_node_lens, node_parent)` tensors that the slime trie builder + DP=2 load balancer emits. 5 KB. | `BUG_REPORT_MIXED_LEAF_LENGTHS.md` → `160625cd` |
| `qwen3_1p7b_layer1_abmin_tree` | `hopper/upstream_repro/dumps/tree_fa3_abmin_layer1.pt` | fwd_io | Captured via Megatron diagnostic hook at `_FA3TreeAttnFunc.forward` layer 1 during a slime Qwen3-1.7B bf16 rollout. `cu_node_lens=[0,727,3548,12288]`, `node_parent=[-1,0,0]`. Full q/k/v + expected out. | `upstream_repro/README.md` → `160625cd` |
| `qwen3_1p7b_layer1_varlen_bb` | `hopper/upstream_repro/dumps/varlen_bb_layer1.pt` | fwd_io | Paired baseline: B leaf as a single varlen sequence with dp-sync pad. Tree+B should match varlen+B on the B positions exactly. | `upstream_repro/README.md` → `160625cd` |
| `qwen3_1p7b_layer1_varlen_ab_packed` | `hopper/upstream_repro/dumps/varlen_ab_packed_layer1.pt` | fwd_io | Paired baseline: A+B packed into the same varlen call (dynamic batching). Full 232-sample acceptance criterion in `upstream_repro/post_fix_verification.md`. | `upstream_repro/README.md` → `160625cd` |

## External fixtures (NFS only, large captures)

Stored outside the repo at
`/mnt/hisys-data/yhuai/slime-trainer/bug_repro_fa3_tree/` and accessed
only from the cluster pod or slime-trainer dev workstation. Tests that
use these are guarded with `@pytest.mark.downstream_regression` and
`pytest.skip()` cleanly when the path is not mounted.

| Key | Path | Kind | Provenance | Bug → Fix |
|---|---|---|---|---|
| `slime_pathological_mb_trie19` | `.../pathological_mb_trie19.pt` | topology | slime-trainer micro-batch 19, extracted 2026-04-17 during the tree-bwd dq amplification investigation. The trie that drove the backward dq kernel to Inf. 70 KB. | `FA3_TREE_BWD_KERNEL_BUG_REPORT.md` → `7aa79dd` |

### Not currently wired into pytest

The NFS path above also holds larger "bucket dump" and "HUGE" captures
that were used during live debugging but are too big to commit or to
load in a CI test budget:

- `bucket_inf_rank{0,1}_pid*_bucket0.pt` — 1.4 GB each, 10+ files. Full
  training-bucket dumps from ranks that observed Inf in grad norm
  during the fix-validation runs. Kept as evidence, not pytest inputs.
- `fa3_bwd_HUGE_rank{0,1}_pid*_call*.pt` — 150-230 MB each, 20+ files.
  Targeted dumps of the exact backward-kernel invocation that produced
  abnormally large `dq` values before the `7aa79dd` fix. Useful for
  hand-inspection, not CI.
- `replicate_{ab_min,abab,baba,bb,worst}_sample.py` — tiny standalone
  Python reproducers written during the April 8-10 second-leaf-output
  investigation. Superseded by `hopper/upstream_repro/reproduce.py`.
- `_stale_safe_to_delete/` — holding area for fixtures already superseded
  by fixtures in this registry. Safe to `rm -rf` at any time.

If a future regression needs one of these captures promoted into the
test suite, the procedure is:

1. Copy the fixture into `hopper/test_data/` (rename to the registry key).
2. Add a `DownstreamFixture` entry to `tree_test_utils.DOWNSTREAM_FIXTURE_INDEX`.
3. Add a row to this document.
4. Write the loader test under `test_flash_attn_tree.py` Section 3, with
   `@pytest.mark.downstream_regression`.

## Deprecated / superseded in-repo paths

- None currently. Historical `upstream_repro/dumps/full232_pre_fix_baseline.json`
  is kept alongside the `.pt` dumps because it documents the full 232-sample
  acceptance criterion and is referenced by `upstream_repro/reproduce.py`.

## How to refresh a fixture

Fixtures should only be refreshed when the kernel's output contract
materially changes (e.g. a deliberate numerics fix that is expected to
change bitwise output). To refresh:

1. Run the slime-trainer rollout with the diagnostic hook under
   `submodules/slime/slime/backends/megatron_utils/tree/` that captured
   the fixture originally (see bug report).
2. Verify the new fixture is byte-different from the current one
   (`md5sum` in `git diff` on the new file).
3. Update the `DownstreamFixture.fix_commit` to the new fix SHA.
4. Update the provenance string to mention which run / hook produced it.
5. Commit the new fixture + registry + README rows in one atomic commit.

## Markers reference

Tests that use these fixtures are decorated:

- `@pytest.mark.downstream_regression` — runs via `pytest -m downstream_regression`.

See `conftest.py` for the full marker taxonomy (metadata / contract /
downstream_regression / fuzz).
