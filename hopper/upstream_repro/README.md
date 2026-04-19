# FA3 Tree Attention Kernel — Second-Leaf Output Discrepancy

**Status (2026-04-19)**: FIXED in `160625cd` ("fix: tree attention forward
precision — varlen+paged KV gather for bitwise match"). This directory is
kept as historical reference + a standalone sanity reproducer for new
wheel builds (see `reproduce.py`).

**Canonical regression test**: the captured tensors in `dumps/` are now
registered in `hopper/tree_test_utils.py::DOWNSTREAM_FIXTURE_INDEX` and
exercised by `hopper/test_flash_attn_tree.py` Section 3 under the
`downstream_regression` pytest marker. For CI / iteration-loop validation
prefer:

```bash
pytest hopper/test_flash_attn_tree.py -m downstream_regression -v
```

The standalone `reproduce.py` is still useful for one-shot wheel sanity
checks that don't need pytest infrastructure — see
`post_fix_verification.md`.

---

**Historical severity (pre-fix)**: ~0.3% cos-sim deficit in end-to-end
log_probs, localized to the second leaf of multi-leaf trees that share a
prefix.
**Historical scope**: forward path only (backward not yet verified).

## TL;DR

Given **bitwise-identical `q`, `k`, `v` inputs** for a particular set of
token positions, `flash_attn_tree_func` produces a *different* attention
output from `flash_attn_varlen_func`:

- Identical inputs, shared-prefix positions: output is **bitwise equal**.
- Identical inputs, second-leaf positions: output differs by up to
  `3.906e-03` at layer 1 (bf16), amplifying through 28 transformer layers
  to an end-to-end log_prob `max_abs_diff ≈ 0.588` and
  `cos_sim ≈ 0.9994`.

The output discrepancy is localized to the "second leaf" in the
compressed trie: the leaf whose FA3 `node_ranges` contains a **disjoint**
interval (shared prefix + self, skipping the first leaf). Every block
that straddles the end of the first leaf and the start of the second leaf
in the packed tensor has `block_mask[second_leaf_rows, boundary_col] = 1`
(partial block marker). Our hypothesis is that the fine-grained per-token
sub-mask for that partial block, as executed inside the CUDA kernel,
does not cleanly exclude the first leaf's trailing tokens from the
second leaf's attention softmax.

## Environment

- **FA3 wheel**: `flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl`
  md5 `2d224927a034c177ce88499711f962b2`, rebuilt 2026-04-08 from
  `hopper/` with `PackGQA=True` (i.e. without the older
  `FLASH_ATTENTION_DISABLE_PACKGQA=TRUE` workaround).
- **GPU**: Hopper SM90 (`TORCH_CUDA_ARCH_LIST=9.0`).
- **Model**: Qwen3-1.7B dense bf16, 28 layers, 16 Q heads / 8 KV heads
  (GQA 2:1), `head_dim=128`, `rotary_base=1e6`, causal. Layer captured is
  `layer_number=1` (the first transformer block).
- **Kernel tile sizes for this head_dim / causal config**:
  `get_tile_size_fwd_sm90(head_dim=128, is_causal=True) -> (128, 128)`,
  so forward `block_mask` is `(96, 96)` for our 12288-token packed tensor.

## Forest topology (abmin)

```
cu_node_lens = [0, 727, 3548, 12288]
node_parent  = [-1, 0, 0]           # two leaves share the root
num_nodes    = 3
max_depth    = 2

node_ranges[0] = [[0, 727]]                        # shared prefix (root)
node_ranges[1] = [[0, 3548]]                       # first leaf:  [shared]+[self], contiguous
node_ranges[2] = [[0, 727], [3548, 12288]]         # second leaf: [shared]+[self], DISJOINT

block_mask shape = (96, 96) uint8 with values in {0, 1, 2, 3}
block_mask[second_leaf_rows, col=27] == 1          # partial block, k-block 27 straddles the leaf boundary
```

The `value == 1` entries occur at exactly the k-block where the two leaves
meet: `k_block = floor(cu_node_lens[2] / 128) = 27`, which covers token
positions `[3456, 3584)` = `[last 92 tokens of leaf 1, first 36 tokens of
leaf 2]`. For every q-block in `leaf 2` (rows 28..95), the entry
`block_mask[q_row, 27]` is `1`, asking the kernel to do fine-grained
per-token masking for that boundary block.

## Files

```
upstream_repro/
  README.md                         # this file
  reproduce.py                      # standalone repro script (torch + flash_attn_interface)
  dumps/
    tree_fa3_abmin_layer1.pt        # flash_attn_tree_func input + output (72 MB)
    varlen_bb_layer1.pt             # flash_attn_varlen_func baseline, B alone (46 MB)
    varlen_ab_packed_layer1.pt      # flash_attn_varlen_func baseline, A+B in same thd call (67 MB)
```

Each dump is a torch-serialized dict containing:

- `q, k, v` in the exact dtype, shape, and layout passed to the kernel
- `out`: the observed kernel output tensor
- `cu_node_lens` / `node_parent` / `metadata` for tree; `cu_seqlens_q` /
  `cu_seqlens_kv` / `max_seqlen_q` / `max_seqlen_kv` / `qkv_format` for
  varlen
- `softmax_scale`, `head_dim`, `num_q_heads`, `num_kv_heads`

The `metadata` dict inside `tree_fa3_abmin_layer1.pt` contains everything
`precompute_tree_metadata()` returned: `node_ranges`, `node_num_ranges`,
`token_to_node`, `block_mask`, `q_block_n_range`, `block_mask_bwd`,
`n_block_m_range`, `max_depth`, `num_nodes`.

## Running the repro

### Offline (no GPU, no kernel re-run)

```bash
python3 reproduce.py
```

This loads the three dumps and verifies four claims purely from the
cached tensors:

1. **varlen is micro-batch invariant**: `varlen_bb` seq 0 and
   `varlen_ab_packed` seq 1 both contain the same 7719-token B sample,
   and their `q`/`k`/`v`/`out` are bitwise identical. So
   `flash_attn_varlen_func` produces the same output for B regardless of
   whether A is also in the thd call.
2. **tree and varlen see identical inputs for B**: after slicing out B's
   visible positions from the tree dump
   (`concat(tree.q[0:727], tree.q[3548:10540])`), the resulting
   `[7719, H, D]` tensor is bitwise equal to `varlen_bb.q[0:7719]`.
   Same for `k` and `v`. This rules out any pre-kernel discrepancy in
   how slime packs / RoPE-rotates B's tokens for the two paths.
3. **tree and varlen outputs differ on B**: the same slicing applied to
   `tree.out` vs `varlen_bb.out[0:7719]` gives
   `max_abs_diff = 3.906e-3`, `mean_abs_diff ≈ 3e-7`.
4. **The discrepancy is localized to the second leaf**: the shared
   prefix portion (first 727 tokens of each slice) is bitwise equal;
   only the `B_unique [727:7719)` portion (which corresponds to the
   *second leaf* in the tree) differs.

Expected output:

```
[1] varlen B is mb-invariant (bb_varlen.seq0 vs packed.seq1)
  q  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00
  k  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00
  v  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00
  out: bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00

[2] tree and varlen kernel SEE identical q/k/v for B
  q  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00
  k  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00
  v  : bitwise_equal=True  max_abs=0.000e+00  mean_abs=0.000e+00

[3] tree and varlen kernel OUTPUTS differ for the same q/k/v
  out: bitwise_equal=False  max_abs=3.906e-03  mean_abs=2.995e-07

[3a] Per-region output comparison (shared prefix vs B_unique)
  shared   [0:727)    max_abs=0.000e+00
  B_unique [727:7719) max_abs=3.906e-03

[PASS] Reproduction confirmed ...
```

### Live re-run with both kernels (requires GPU + FA3 wheel)

```bash
python3 reproduce.py --rerun-kernels
```

This loads the dumped inputs and calls `flash_attn_tree_func` and
`flash_attn_varlen_func` fresh, so you can see the output discrepancy
on newly computed tensors (not just cached ones). The expected result
is the same `3.906e-03` second-leaf discrepancy; the shared-prefix
output is bitwise equal.

## Why we believe it is a kernel-side issue

Before arriving at this repro, we found and fixed two slime-side bugs
that had been masking the real picture:

1. **Trie node packing order** — `_compress_trie` used DFS-by-token
   order for `trie.nodes`, but the downstream `cu_node_lens` accumulator
   implicitly assumed that enumeration order matches the physical
   `start_idx` order. With two leaves inserted in different trie orders
   (abmin: `[A, B]`, baba: `[B, A]`), those two orders diverged and the
   flat packed tensor's node content no longer matched
   `cu_node_lens`. Fix: sort `trie.nodes` by `start_idx` at the end of
   `_compress_trie`.
2. **Tree-aware RoPE positions** — Megatron's `RotaryEmbedding.forward`
   takes `max_seq_len` and returns `freqs[0..max_seq_len)`, and the
   downstream `_apply_rotary_pos_emb_bshd(t, freqs)` indexes `freqs[i]`
   by the physical row in the packed tensor. For a tree-packed input,
   physical row `i` in the second leaf does **not** correspond to the
   intended per-token pos_id (`tree_position_ids[i]`), so RoPE was
   applied at the wrong angle for every second-leaf token. Fix:
   wrap `RotaryEmbedding.forward` to gather
   `freqs[tree_position_ids]` when running through the tree path.

After both fixes, the **pre-kernel** inputs (`q`, `k`, `v`) are bitwise
equal between the tree path and the varlen path for every token of B, as
verified by claim (2) above. The remaining output discrepancy is a pure
kernel-level effect.

## Hypothesis

The block_mask `value == 1` path in `hopper/tree_mask.h` (or its sibling
in `hopper/flash_fwd_kernel_sm90_tree.h`) does not fully suppress the
contribution of the *other* node's tokens inside a mixed-node boundary
block when the query belongs to a leaf whose `node_ranges` contains a
disjoint interval.

A sanity check on the failure mode: the per-decile mean_abs_diff of the
final log_probs for B has monotonically-decreasing magnitude as token
distance from the boundary block grows:

```
decile 0 (closest to the boundary block):  mean_diff=0.104  max=2.76
decile 1:                                   mean_diff=0.081  max=0.91
...
decile 9 (farthest from the boundary):      mean_diff=0.027  max=1.28
```

which is consistent with "attention softmax at tokens close to the
boundary block includes a small spurious contribution from the first
leaf's trailing tokens that should have been masked out by the
fine-grained partial-block mask".

## Contact

Generated from slime-trainer ``feat/tree-attention`` branch, worktree
path ``/mnt/hisys-data/yhuai/slime-trainer/.claude/worktrees/tree-attention``.
The repro was produced on 2026-04-09. Feel free to ping the slime-trainer
`feat/tree-attention` lane if you need additional dumps (different
topologies, different layers, or the backward-pass counterpart).
