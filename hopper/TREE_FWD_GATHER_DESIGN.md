# Tree Attention Forward: Gather-Based Precision Fix — Design & Alternatives

**Date**: 2026-04-10 (updated with implementation results)
**Status**: Correctness fix verified (bitwise match). Multiple performance approaches benchmarked. Awaiting slime team evaluation of whether the 1-ULP precision issue needs fixing.

---

## Problem Statement

`flash_attn_tree_func` produces bf16 output that differs from `flash_attn_varlen_func` by up to 1 ULP (3.9e-3) for leaf nodes whose visible K positions are **non-contiguous** in the forest layout (i.e., the leaf has a "hole" — sibling nodes' tokens sitting between its ancestor prefix and its own tokens).

This is **not a masking bug** — leaf 1's K/V data has zero influence on leaf 2's output (verified by replacing leaf 1's K/V with 100x noise; leaf 2 output unchanged bitwise). The masking logic in `tree_mask.h` is correct.

### Root Cause

The error is **fp32 online softmax rescale accumulation under different K-block partitions** between tree and varlen.

FlashAttention uses online softmax: at each K-block, it updates `row_max`, `row_sum`, and rescales the output accumulator `O *= exp(m_old - m_new)`. Tree and varlen process the **same set of visible K positions** but partition them into K-blocks differently:

```
varlen layout for leaf2 query: [prefix(727) | leaf2(8740)] = 9467 tokens contiguous
  K-block 5 = [640, 768): 87 prefix-tail + 41 leaf2-head  ← 128 real scores

tree forest layout:            [prefix(727) | leaf1(2821) | leaf2(8740)] = 12288 tokens
  K-block 5 = [640, 768): 87 prefix-tail + 41 leaf1-head  ← 41 masked to -inf
  K-block 27 = [3456, 3584): 92 leaf1-tail + 36 leaf2-head ← only 36 contribute
```

The error propagates through three compounding mechanisms:

1. **row_max trajectory diverges** (dominant): varlen's K-block 5 sees 41 leaf2 scores that may raise `m_new` above tree's `m_new` (which only sees 87 prefix scores). Different `m_new` → different rescale factor `exp(m_old - m_new)` → **multiplicative fp32 error** on O.

2. **row_sum trajectory diverges**: tree's K-block 5 accumulates 87 exp values; varlen accumulates 128. The 41 leaf2 contributions are "deferred" to K-block 27 in tree. Same final sum in exact arithmetic, but different fp32 rounding path.

3. **PV accumulation order differs**: leaf2's first tokens contribute to O at different points in the online softmax sequence, changing which fp32 intermediate values get rounded.

In exact arithmetic, all three converge to the same result. In fp32, each step's rounding (≤0.5 ULP per operation) accumulates differently across ~74 K-block iterations, producing ~6e-6 total fp32 divergence. This is far below bf16 ULP (7.8e-3), but a small fraction of elements land exactly on the bf16 quantization boundary → 1 ULP = 3.9e-3 bf16 diff.

Over 28 transformer layers in Qwen3-1.7B, this amplifies to log_prob max_diff ≈ 0.6.

### Fix Principle

Make tree's K-block **contents** identical to varlen's, not just boundary-aligned. This requires **gathering** K/V from non-contiguous forest positions into the same logical K-block layout that varlen would see, so the online softmax's `row_max`, `row_sum`, and `O` follow the exact same fp32 computation path.

---

## Implemented Approaches & Benchmark Results

All approaches verified on abmin dump (H=8, H_kv=4, D=128, prefix=727, leaf1=2821, leaf2=8740).
Benchmark: H=16, H_kv=16, D=128, 8 branches, H100. "Ratio" = varlen_time / tree_time (>1 = tree faster).

### Approach 1: Python Gather + Varlen (No Kernel Changes)

Per-node gather K/V via `torch.cat` → call `flash_attn_varlen_func(causal=True)`.

| S_varlen | Comp | Tree(ms) | Varlen(ms) | Ratio |
|----------|------|----------|------------|-------|
| 65k | 50% | 2.99 | 2.16 | 0.72x |
| 65k | 80% | 0.88 | 0.39 | 0.44x |
| 131k | 50% | 10.30 | 9.02 | 0.88x |

- ✅ Bitwise correct
- ❌ Prefix K/V replicated per leaf (+12% for 2 leaves, +15.6x for 32 leaves)
- Perf: 0.44-0.88x vs varlen (dominated by prefix replication + cp.async)

### Approach 2: Paged KV cp.async (page_size=1)

Use existing `_flash_attn_forward` with varlen + paged KV (page_size=1). Each visible K position is a "page"; page_table maps logical position → forest row.

**Kernel changes required**:
- `flash_api_stable.cpp`: remove varlen+paged restriction, set k/v_batch_stride for paged
- `flash_fwd_launch_template.h`: fix stride_K/V 4th dim for paged+varlen
- `seqlen.h`: offset_k=0 when paged (avoid TMA tensor shift)
- `flash_fwd_kernel_sm90.h`: pass paged_kv flag to SeqlenInfo
- **Build**: must enable PAGEDKV (don't set `FLASH_ATTENTION_DISABLE_PAGEDKV`)

Performance same as Approach 1 (both use cp.async), but **zero prefix replication** — K/V accessed directly from forest tensor via page_table indirection.

| S_varlen | Comp | Tree(ms) | Varlen(ms) | Ratio |
|----------|------|----------|------------|-------|
| 65k | 50% | 2.99 | 2.16 | 0.72x |
| 65k | 80% | 0.88 | 0.39 | 0.44x |
| 131k | 50% | 10.30 | 9.02 | 0.88x |

- ✅ Bitwise correct
- ✅ Zero prefix replication (page_table only, ~40KB)
- Perf: 0.44-0.88x vs varlen (cp.async ~3-4x slower than TMA per K-block)

### Approach 3: Paged KV TMA (page_size=128) + Python Scratch Assembly

Use page_size=kBlockN (128) for TMA fast path. Non-aligned K-blocks need "scratch pages" (pre-assembled from two forest regions) appended to K/V tensor.

**Problem**: with non-aligned prefix (727 % 128 ≠ 0), ~70% of leaf2's K-blocks are non-aligned → ~70 scratch pages per call. Python-loop assembly (`scratch_k[off:off+rl] = k_flat[rs:rs+rl]`) is very slow.

| S_varlen | Comp | Tree(ms) | Varlen(ms) | Ratio |
|----------|------|----------|------------|-------|
| 65k | 50% | 10.78 | 2.08 | 0.19x |
| 65k | 80% | 4.46 | 0.38 | 0.08x |
| 131k | 50% | 24.42 | 8.19 | 0.34x |

- ✅ Bitwise correct
- ✅ Zero prefix replication
- ❌ 0.08-0.34x — **Python scratch assembly overhead dominates**

### Approach 4: TMA + GPU index_select Scratch

Replace Python scratch loop with `torch.index_select` (1 GPU kernel launch for all scratch pages) + `torch.cat` for assembly.

| S_varlen | Comp | Tree(ms) | Varlen(ms) | Ratio |
|----------|------|----------|------------|-------|
| 65k | 50% | 5.68 | 2.10 | 0.37x |
| 65k | 80% | 2.22 | 0.38 | 0.17x |
| 131k | 50% | 14.00 | 8.27 | 0.59x |

- ✅ Bitwise correct
- ~2x faster than Python scratch, but `torch.cat` allocates new tensor each call
- 0.17-0.59x — still slower than cp.async approach

### Approach 5: TMA + Prealloc Buffer + GPU Scatter

Pre-allocate k/v buffer in `precompute_tree_metadata()` (once per tree topology). Per-layer: `buffer[:forest].copy_(k_flat)` + `buffer[scratch].copy_(k_flat.index_select(gather_idx))`.

| S_varlen | Comp | Tree(ms) | Varlen(ms) | Ratio |
|----------|------|----------|------------|-------|
| 65k | 50% | 5.18 | 2.10 | 0.40x |
| 65k | 80% | 1.95 | 0.38 | 0.19x |
| 131k | 50% | 13.75 | 8.26 | 0.60x |

- ✅ Bitwise correct
- ✅ Buffer reused across layers (no per-call allocation)
- 0.19-0.60x — marginal improvement. **Bottleneck: forest pages full copy** (~12MB memcpy per call into the contiguous TMA buffer)

---

## Summary & Analysis

| Approach | Correctness | 65k/50% | 131k/50% | Prefix Repl. | Bottleneck |
|----------|-------------|---------|----------|-------------|------------|
| Old tree kernel | 1 ULP diff | 1.11x | 1.12x | None | — |
| **1. Python gather** | ✅ bitwise | 0.72x | 0.88x | Yes (Kx) | prefix copy + cp.async |
| **2. cp.async paged** | ✅ bitwise | 0.72x | 0.88x | **None** | cp.async bandwidth |
| 3. TMA + Python scratch | ✅ bitwise | 0.19x | 0.34x | None | Python loop |
| 4. TMA + index_select | ✅ bitwise | 0.37x | 0.59x | None | torch.cat allocation |
| 5. TMA + prealloc | ✅ bitwise | 0.40x | 0.60x | None | forest copy to TMA buffer |

**Key finding**: TMA approaches (3-5) are ALL slower than cp.async (2) despite TMA having ~4x higher per-block load bandwidth. The reason: TMA requires a single contiguous tensor as its descriptor source, forcing a **full forest copy** into the extended buffer every call. This O(S) memcpy (~12MB) nullifies TMA's bandwidth advantage. cp.async reads directly from the original forest K tensor via page_table — no copy at all.

**Best approach for each scenario**:
- **Zero prefix replication needed**: Approach 2 (cp.async paged, page_size=1)
- **Simplest implementation**: Approach 1 (Python gather, no kernel changes)
- **If slime decides 1-ULP is acceptable**: no change needed, keep old tree kernel (1.11x faster than varlen)

---

## Kernel Bug Fixes (Required for Approaches 2-5)

These fixes enable varlen + paged KV combination, previously disallowed in FA3:

| File | Fix | Issue |
|------|-----|-------|
| `flash_api_stable.cpp` | Remove `!paged_KV` check at line 823; set `k/v_batch_stride` in paged section | varlen+paged was explicitly blocked; batch_stride not set for paged when varlen active |
| `flash_fwd_launch_template.h` | stride_K/V 4th dim: `(!is_varlen_k \|\| page_table) ? batch_stride : 0` | Page stride was 0 for varlen+paged → all pages read from same address |
| `seqlen.h` | `offset_k = paged_kv ? leftpad_k : cu_seqlens_k[bidb] + leftpad_k` | TMA tensor shifted by cu_seqlens_k offset, but paged KV uses page_table for addressing → double-offset |
| `flash_fwd_kernel_sm90.h` | Pass `paged_kv` flag to SeqlenInfoQKNewK constructor | Required to propagate the flag to seqlen.h |

These are **general correctness fixes** for any varlen + paged KV usage, not tree-specific.

---

## Future Optimization Directions

### Eliminate forest copy for TMA path

The TMA approach's bottleneck is copying forest pages into the contiguous buffer. Possible solutions:

1. **CUDA scatter kernel**: custom kernel that writes ONLY scratch pages into a pre-allocated buffer, forest pages stay in original tensor. Requires TMA descriptor to cover both original + scratch memory — not possible with a single descriptor.

2. **Dual-descriptor approach**: two TMA descriptors (forest + scratch), kernel selects per K-block. Requires kernel-side changes to the TMA copy call.

3. **In-place forest layout**: restructure the forest so node boundaries align to kBlockN. Eliminates scratch pages entirely. Requires upstream (slime) cooperation.

### Backward pass

Same fp32 non-associativity issue exists in backward (dQ, dK, dV). Forward fix alone likely sufficient for training stability. See `TREE_ATTENTION_PRECISION_FIX.md` for backward analysis.

---

## Key Metadata Functions

- `compute_node_attn_ranges()`: per-node merged visible intervals
- `compute_logical_kblock_runs()`: per-node logical K-block → forest run list
- `precompute_tree_metadata()`: pre-computes page_table, cu_seqlens, gather_idx, buffer allocation for forward paged gather path (reusable across attention layers)
