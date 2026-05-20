/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 * Tree mask extension for shared prefix (tree) attention.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "utils.h"

namespace flash {

using namespace cute;

// Per-thread register cache of the visible intervals for one node.
template <int kMaxDepth>
struct NodeRanges {
    int num_ranges;
    int2 ranges[kMaxDepth];  // (start, end) pairs
};

template <int kBlockM, int kBlockN, bool PackGQA, typename TiledMma, bool SwapAB_ = false, int kMaxDepth_ = 8>
struct TreeMask {

    static constexpr bool SwapAB = SwapAB_;
    static constexpr int kMaxDepth = kMaxDepth_;

    int const thread_idx;
    int const seqlen;  // flattened sequence length

    // Device pointers (from Flash_fwd_params)
    int const * __restrict__ node_ranges_ptr;      // [N, max_depth, 2]
    int const * __restrict__ node_num_ranges_ptr;   // [N]
    int const * __restrict__ token_to_node_ptr;     // [S]
    uint8_t const * __restrict__ block_mask_ptr;    // [num_q_blocks, num_k_blocks] (packed space if PackGQA)
    int const max_depth;
    int const num_k_blocks;
    cutlass::FastDivmod const qhead_per_khead_divmod;

    // Register-cached ranges for the current node
    NodeRanges<kMaxDepth> cached_ranges;
    int cached_node_id;

    CUTLASS_DEVICE
    TreeMask(int thread_idx, int seqlen,
             int const* node_ranges, int const* node_num_ranges,
             int const* token_to_node, uint8_t const* block_mask,
             int max_depth, int num_k_blocks,
             cutlass::FastDivmod const& qhead_per_khead_divmod)
        : thread_idx(thread_idx)
        , seqlen(seqlen)
        , node_ranges_ptr(node_ranges)
        , node_num_ranges_ptr(node_num_ranges)
        , token_to_node_ptr(token_to_node)
        , block_mask_ptr(block_mask)
        , max_depth(max_depth)
        , num_k_blocks(num_k_blocks)
        , qhead_per_khead_divmod(qhead_per_khead_divmod)
        , cached_node_id(-1)
    {}

    // Convert a packed row index to sequence position.
    // With PackGQA, packed index = qhead_idx * seqlen + seq_pos, so
    // seq_pos = packed_idx / qhead_per_khead (integer division).
    CUTLASS_DEVICE
    int to_seq_pos(int packed_idx) const {
        if constexpr (!PackGQA) { return packed_idx; }
        else { return qhead_per_khead_divmod.divide(packed_idx); }
    }

    // Load visible intervals for the given node into register cache.
    CUTLASS_DEVICE
    void load_node_ranges(int node_id) {
        if (node_id == cached_node_id) return;  // already cached
        cached_node_id = node_id;
        cached_ranges.num_ranges = node_num_ranges_ptr[node_id];
        // node_ranges layout: [N, max_depth, 2], row-major
        int const base = node_id * max_depth * 2;
        for (int r = 0; r < cached_ranges.num_ranges && r < kMaxDepth; ++r) {
            cached_ranges.ranges[r].x = node_ranges_ptr[base + r * 2];
            cached_ranges.ranges[r].y = node_ranges_ptr[base + r * 2 + 1];
        }
    }

    // Check if k_pos falls within any of the cached visible intervals.
    // Ranges are sorted by start position, enabling early exit.
    // Unroll first 4 iterations (covers depth ≤ 4, typical for most trees),
    // then fall back to a regular loop for deeper trees.
    CUTLASS_DEVICE
    bool is_visible(int k_pos) const {
        for (int r = 0; r < cached_ranges.num_ranges && r < kMaxDepth; ++r) {
            if (k_pos < cached_ranges.ranges[r].x) return false;  // sorted: no later range can match
            if (k_pos < cached_ranges.ranges[r].y) return true;   // k_pos >= start && k_pos < end
        }
        return false;
    }

    // Read block-level mask value: 0=skip, 1=element mask, 2=fully visible, 3=causal-only.
    CUTLASS_DEVICE
    uint8_t get_block_mask_value(int m_block, int n_block) const {
        return block_mask_ptr[m_block * num_k_blocks + n_block];
    }

    // Causal-only mask: all K tokens are in visible ranges, only need col > row check.
    // Much cheaper than full tree mask — no is_visible() or node range loading.
    template <typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply_causal_only(Tensor<Engine, Layout> &tSrS,
                           int const m_block, int const n_block) {
        static_assert(Layout::rank == 3, "Only support 3D Tensor");
        static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

        Tensor cS = cute::make_identity_tensor(
            Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(
            tSrS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(
            tScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(
            t0ScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(t0ScS.layout()));

        int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));

        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int const row_packed = get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM;
            int const row_global = to_seq_pos(row_packed);
            if (row_global >= seqlen) {
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
                continue;
            }
            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                int const col_global = int(get<Col>(t0ScS_rowcol(_0{}, n)))
                                       + thread_col_offset
                                       + n_block * kBlockN;
                if (col_global >= seqlen || col_global > row_global) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
            }
        }
    }

    // Element-level masking, signature aligned with Mask::apply for drop-in use.
    // SwapAB support: when SwapAB=true (backward SdP_swapAB), the accumulator layout
    // is transposed. We use Row/Col indices to correctly map to Q (M) and K (N) positions.
    template <bool Seqlenk_mask=false, typename Engine, typename Layout>
    CUTLASS_DEVICE
    void apply(Tensor<Engine, Layout> &tSrS,
               int const m_block, int const n_block) {
        static_assert(Layout::rank == 3, "Only support 3D Tensor");

        static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;

        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

        Tensor cS = cute::make_identity_tensor(
            Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(
            tSrS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(
            tScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(
            t0ScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(t0ScS.layout()));

        int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));

        // Same-node fast path: if all Q tokens in this block belong to the
        // same node, pre-load ranges once and skip per-row token_to_node lookup.
        int const first_row = to_seq_pos(m_block * kBlockM);
        int const last_row = min(to_seq_pos((m_block + 1) * kBlockM - 1), seqlen - 1);
        bool same_node_block = false;
        if (first_row < seqlen) {
            int const first_node = token_to_node_ptr[first_row];
            int const last_node = token_to_node_ptr[last_row];
            same_node_block = (first_node == last_node);
            if (same_node_block) {
                load_node_ranges(first_node);
            }
        }

        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            // Row always maps to Q position (m_block)
            int const row_packed = get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM;
            int const row_global = to_seq_pos(row_packed);

            // Out-of-bounds row: mask entire row
            if (row_global >= seqlen) {
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
                continue;
            }

            // Load visible ranges for this row's node (skipped if same_node_block)
            if (!same_node_block) {
                int const node_id = token_to_node_ptr[row_global];
                load_node_ranges(node_id);
            }

            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                // Col always maps to K position (n_block)
                int const col_global = int(get<Col>(t0ScS_rowcol(_0{}, n)))
                                       + thread_col_offset
                                       + n_block * kBlockN;

                // Causality + tree-structure visibility
                if (col_global >= seqlen || col_global > row_global || !is_visible(col_global)) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
            }
        }
    }
};

// Backward tree mask: stateless, __noinline__ apply to avoid polluting caller registers.
// Backward has 5 GEMMs — any tree state in registers causes catastrophic spill.
// By making apply() __noinline__, tree mask variables live on a separate call frame,
// keeping the hot path (92-98% no-mask iterations) at minimal register pressure.
template <int kBlockM, int kBlockN, typename TiledMma, bool SwapAB_>
struct TreeMaskBwdApply {
    static constexpr bool SwapAB = SwapAB_;

    // __noinline__ version: tree variables live on separate call frame,
    // reducing register pressure in the caller's hot path.
    template <typename Engine, typename Layout>
    static __device__ __noinline__
    void apply(Tensor<Engine, Layout> &tSrS,
               int const thread_idx, int const seqlen,
               int const * __restrict__ node_ranges_ptr,
               int const * __restrict__ node_num_ranges_ptr,
               int const * __restrict__ token_to_node_ptr,
               int const max_depth,
               int const m_block, int const n_block, uint8_t bm) {
        apply_impl(tSrS, thread_idx, seqlen, node_ranges_ptr, node_num_ranges_ptr,
                   token_to_node_ptr, max_depth, m_block, n_block, bm);
    }

    // Inline version: avoids function call overhead for short sequences.
    template <typename Engine, typename Layout>
    static __device__ __forceinline__
    void apply_inline(Tensor<Engine, Layout> &tSrS,
                      int const thread_idx, int const seqlen,
                      int const * __restrict__ node_ranges_ptr,
                      int const * __restrict__ node_num_ranges_ptr,
                      int const * __restrict__ token_to_node_ptr,
                      int const max_depth,
                      int const m_block, int const n_block, uint8_t bm) {
        apply_impl(tSrS, thread_idx, seqlen, node_ranges_ptr, node_num_ranges_ptr,
                   token_to_node_ptr, max_depth, m_block, n_block, bm);
    }

private:
    template <typename Engine, typename Layout>
    static __device__
    void apply_impl(Tensor<Engine, Layout> &tSrS,
                    int const thread_idx, int const seqlen,
                    int const * __restrict__ node_ranges_ptr,
                    int const * __restrict__ node_num_ranges_ptr,
                    int const * __restrict__ token_to_node_ptr,
                    int const max_depth,
                    int const m_block, int const n_block, uint8_t bm) {
        static constexpr int Row = !SwapAB ? 0 : 1, Col = !SwapAB ? 1 : 0;
        bool const causal_only = (bm == 3);

        auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
        auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

        Tensor cS = cute::make_identity_tensor(
            Shape<Int<!SwapAB ? kBlockM : kBlockN>, Int<!SwapAB ? kBlockN : kBlockM>>{});
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tSrS_rowcol = make_tensor(
            tSrS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tSrS.layout()));
        Tensor tScS_rowcol = make_tensor(
            tScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(tScS.layout()));
        Tensor t0ScS = thread0_mma.partition_C(cS);
        Tensor t0ScS_rowcol = make_tensor(
            t0ScS.data(),
            flash::convert_layout_acc_rowcol<SwapAB>(t0ScS.layout()));

        int const thread_col_offset = get<Col>(tScS_rowcol(_0{}, _0{}));

        // Same-node fast path
        int const first_row = m_block * kBlockM;
        int const last_row = min((m_block + 1) * kBlockM - 1, seqlen - 1);
        int first_node = -1;
        bool same_node = false;
        if (!causal_only && first_row < seqlen) {
            first_node = token_to_node_ptr[first_row];
            same_node = (first_node == token_to_node_ptr[last_row]);
        }

        #pragma unroll
        for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
            int const row_packed = get<Row>(tScS_rowcol(m, _0{})) + m_block * kBlockM;
            int const row_global = row_packed;
            if (row_global >= seqlen) {
                #pragma unroll
                for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
                continue;
            }
            int const node_id = causal_only ? -1 : (same_node ? first_node : token_to_node_ptr[row_global]);
            #pragma unroll
            for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
                int const col_global = int(get<Col>(t0ScS_rowcol(_0{}, n)))
                                       + thread_col_offset
                                       + n_block * kBlockN;
                bool masked = col_global >= seqlen || col_global > row_global;
                if (!masked && !causal_only) {
                    int const num_ranges = node_num_ranges_ptr[node_id];
                    int const base = node_id * max_depth * 2;
                    bool visible = false;
                    for (int r = 0; r < num_ranges; ++r) {
                        if (col_global < node_ranges_ptr[base + r * 2]) break;
                        if (col_global < node_ranges_ptr[base + r * 2 + 1]) { visible = true; break; }
                    }
                    masked = !visible;
                }
                if (masked) {
                    tSrS_rowcol(m, n) = -INFINITY;
                }
            }
        }
    }
};

} // namespace flash
