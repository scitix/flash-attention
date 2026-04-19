"""CPU-only smoke test for the refactored tree-metadata helpers.

Re-implements the old reference semantics inline (pure Python) and checks that
the new vectorized versions produce the same outputs across a handful of
topologies. Runs in < 1s without a GPU, so we can iterate on correctness here
before submitting to the cluster for actual precision/perf validation.
"""
import sys
import os
import types
import ast
import torch

# CPU-only environment: parse flash_attn_interface.py and execute only the
# helper function definitions we care about. This sidesteps the module's
# top-level torch.library.custom_op("...", device_types="cuda") calls which
# fail on a machine without CUDA.
# flash_attn_interface.py lives one directory up (at hopper/) since this
# file was relocated from hopper/_tree_meta_smoketest.py to hopper/tools/.
_SRC_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "flash_attn_interface.py",
)
with open(_SRC_PATH) as _f:
    _TREE = ast.parse(_f.read())

_KEEP = {
    "validate_tree_topology",
    "compute_node_attn_ranges",
    "compute_token_to_node",
    "compute_logical_kblock_runs",
    "compute_block_mask",
    "compute_n_block_m_range",
    "compute_n_block_nomask_range",
    "_build_fwd_page_table",
    "get_tile_size_fwd_sm90",
    "get_tile_size_bwd_sm90",
    "precompute_tree_metadata",
    "flash_attn_tree_func",       # needed? no — excluded; has C ext deps
}

_ns = {
    "torch": torch,
    "math": __import__("math"),
    "os": os,
    "Optional": __import__("typing").Optional,
    "Union": __import__("typing").Union,
    "List": __import__("typing").List,
    "Tuple": __import__("typing").Tuple,
}

for _node in _TREE.body:
    if isinstance(_node, ast.FunctionDef) and _node.name in _KEEP:
        # strip decorators (e.g. @torch.library.custom_op) — none on these helpers
        _node.decorator_list = []
        _mod = ast.Module(body=[_node], type_ignores=[])
        exec(compile(_mod, _SRC_PATH, "exec"), _ns)

_m = types.SimpleNamespace(**{k: _ns[k] for k in _KEEP if k in _ns})

# Bind new versions.
validate_tree_topology = _m.validate_tree_topology
compute_node_attn_ranges = _m.compute_node_attn_ranges
compute_token_to_node = _m.compute_token_to_node
compute_block_mask = _m.compute_block_mask
compute_n_block_m_range = _m.compute_n_block_m_range
compute_n_block_nomask_range = _m.compute_n_block_nomask_range
_build_fwd_page_table = _m._build_fwd_page_table
get_tile_size_fwd_sm90 = _m.get_tile_size_fwd_sm90
get_tile_size_bwd_sm90 = _m.get_tile_size_bwd_sm90


# ======= Reference implementations (copied from the pre-refactor source) =======

def ref_compute_node_attn_ranges(cu_node_lens, node_parent):
    N = len(node_parent)
    cu = cu_node_lens.cpu().tolist()
    par = node_parent.cpu().tolist()
    max_depth = 0
    ancestors_list = []
    for n in range(N):
        intervals = []
        cur = n
        while cur != -1:
            s, e = cu[cur], cu[cur + 1]
            intervals.append((s, e))
            cur = par[cur]
        intervals.sort()
        merged = [intervals[0]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        ancestors_list.append(merged)
        max_depth = max(max_depth, len(merged))
    node_ranges = torch.zeros(N, max_depth, 2, dtype=torch.int32)
    node_num_ranges = torch.zeros(N, dtype=torch.int32)
    for n, merged in enumerate(ancestors_list):
        node_num_ranges[n] = len(merged)
        for r, (s, e) in enumerate(merged):
            node_ranges[n, r, 0] = s
            node_ranges[n, r, 1] = e
    return node_ranges, node_num_ranges, max_depth


def ref_compute_token_to_node(cu_node_lens):
    cu = cu_node_lens.cpu().tolist()
    N = len(cu) - 1
    S = cu[-1]
    t2n = torch.empty(S, dtype=torch.int32)
    for n in range(N):
        t2n[cu[n]:cu[n + 1]] = n
    return t2n


def ref_compute_block_mask(cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node,
                           kBlockM=128, kBlockN=128):
    S = int(cu_node_lens[-1].item())
    num_q_blocks = (S + kBlockM - 1) // kBlockM
    num_k_blocks = (S + kBlockN - 1) // kBlockN
    N = len(node_num_ranges)
    block_mask = torch.zeros(num_q_blocks, num_k_blocks, dtype=torch.uint8)
    # Per-node sees_any / sees_full per K-block
    kb_sizes = []
    for kb in range(num_k_blocks):
        kb_s, kb_e = kb * kBlockN, min((kb + 1) * kBlockN, S)
        kb_sizes.append(kb_e - kb_s)
    node_sees_any = torch.zeros(N, num_k_blocks, dtype=torch.bool)
    node_sees_full = torch.zeros(N, num_k_blocks, dtype=torch.bool)
    for n in range(N):
        for kb in range(num_k_blocks):
            kb_s, kb_e = kb * kBlockN, min((kb + 1) * kBlockN, S)
            vis = 0
            for r in range(int(node_num_ranges[n].item())):
                rs, re = int(node_ranges[n, r, 0].item()), int(node_ranges[n, r, 1].item())
                overlap = max(0, min(re, kb_e) - max(rs, kb_s))
                vis += overlap
            node_sees_any[n, kb] = vis > 0
            node_sees_full[n, kb] = vis == kb_sizes[kb]

    q_block_n_range = torch.zeros(num_q_blocks, 2, dtype=torch.int32)
    for qb in range(num_q_blocks):
        qb_s = qb * kBlockM
        qb_e_inclusive = min(qb_s + kBlockM - 1, S - 1)
        first_nid = int(token_to_node[qb_s].item())
        last_nid = int(token_to_node[qb_e_inclusive].item())
        any_vis = node_sees_any[first_nid].clone()
        all_full = node_sees_full[first_nid].clone()
        for nid in range(first_nid + 1, last_nid + 1):
            any_vis |= node_sees_any[nid]
            all_full &= node_sees_full[nid]
        for kb in range(num_k_blocks):
            kb_s, kb_e = kb * kBlockN, min((kb + 1) * kBlockN, S)
            causal_invis = kb_s >= min(qb_s + kBlockM, S)
            causal_clear = kb_e <= qb_s + 1
            if not any_vis[kb] or causal_invis:
                continue
            if all_full[kb] and causal_clear:
                block_mask[qb, kb] = 2
            elif all_full[kb]:
                block_mask[qb, kb] = 3
            else:
                block_mask[qb, kb] = 1
        nonzero = [kb for kb in range(num_k_blocks) if block_mask[qb, kb] > 0]
        if nonzero:
            q_block_n_range[qb, 0] = nonzero[0]
            q_block_n_range[qb, 1] = nonzero[-1] + 1
    return block_mask, q_block_n_range


def ref_compute_n_block_m_range(block_mask, Q, K):
    out = torch.zeros(K, 2, dtype=torch.int32)
    for kb in range(K):
        m_min, m_max = Q, 0
        for qb in range(Q):
            if block_mask[qb, kb] > 0:
                m_min = min(m_min, qb)
                m_max = max(m_max, qb + 1)
        if m_min >= m_max:
            m_min, m_max = 0, 0
        out[kb, 0] = m_min
        out[kb, 1] = m_max
    return out


def ref_build_fwd_page_table(cu_node_lens, node_ranges, node_num_ranges):
    """Plain-Python reference for _build_fwd_page_table.

    Each row page_table_fwd[n] holds the concatenation of
    list(range(s, e)) for every (s, e) in node_ranges[n][:nnr[n]],
    padded to max_visible_k with zeros. Nodes with q_len == 0 get
    an all-zero row.
    """
    cu = cu_node_lens.cpu().tolist()
    N = len(cu) - 1
    device = cu_node_lens.device
    if N == 0:
        empty1 = torch.zeros(1, dtype=torch.int32, device=device)
        return (torch.zeros(0, 0, dtype=torch.int32, device=device), empty1, empty1, 0, 0)

    q_lens = [cu[n + 1] - cu[n] for n in range(N)]
    per_node_rows = []
    for n in range(N):
        if q_lens[n] == 0:
            per_node_rows.append([])
            continue
        row = []
        for r in range(int(node_num_ranges[n].item())):
            s = int(node_ranges[n, r, 0].item())
            e = int(node_ranges[n, r, 1].item())
            row.extend(range(s, e))
        per_node_rows.append(row)

    per_node_visible = [len(r) for r in per_node_rows]
    max_visible_k = max(per_node_visible) if per_node_visible else 0
    page_table = torch.zeros(N, max_visible_k, dtype=torch.int32, device=device)
    for n, row in enumerate(per_node_rows):
        if row:
            page_table[n, : len(row)] = torch.tensor(row, dtype=torch.int32, device=device)

    cu_q = [0]
    for L in q_lens:
        cu_q.append(cu_q[-1] + L)
    cu_k = [0]
    for L in per_node_visible:
        cu_k.append(cu_k[-1] + L)

    return (
        page_table,
        torch.tensor(cu_q, dtype=torch.int32, device=device),
        torch.tensor(cu_k, dtype=torch.int32, device=device),
        max(q_lens) if q_lens else 0,
        max_visible_k,
    )


def ref_compute_n_block_nomask_range(block_mask, n_block_m_range, K):
    out = torch.empty_like(n_block_m_range)
    for n in range(K):
        m_min = int(n_block_m_range[n, 0].item())
        m_max = int(n_block_m_range[n, 1].item())
        best_start, best_len = m_max, 0
        run_start = -1
        for m in range(m_min, m_max + 1):
            is_two = m < m_max and int(block_mask[m, n].item()) == 2
            if is_two:
                if run_start < 0:
                    run_start = m
            else:
                if run_start >= 0:
                    L = m - run_start
                    if L > best_len:
                        best_len = L
                        best_start = run_start
                    run_start = -1
        out[n, 0] = best_start
        out[n, 1] = best_start + best_len
    return out


# ======= Topology builders =======

def make_single_node(S):
    return (torch.tensor([0, S], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32))

def make_binary(S):
    r = S // 2
    c1 = (S - r) // 2
    c2 = S - r - c1
    return (torch.tensor([0, r, r + c1, r + c1 + c2], dtype=torch.int32),
            torch.tensor([-1, 0, 0], dtype=torch.int32))

def make_deep_chain(S, depth=4):
    base = S // depth
    lens = [base] * depth
    lens[-1] += S - base * depth
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    return (torch.tensor(cu, dtype=torch.int32),
            torch.tensor([-1] + list(range(depth - 1)), dtype=torch.int32))

def make_wide_fanout(S, fan=4):
    r = max(S // (fan + 1), 1)
    rem = S - r
    base = rem // fan
    lens = [r]
    for i in range(fan):
        l = base if i < fan - 1 else rem - base * (fan - 1)
        lens.append(l)
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    return (torch.tensor(cu, dtype=torch.int32),
            torch.tensor([-1] + [0] * fan, dtype=torch.int32))

def make_interleaved(S):
    root = max(S // 8, 1)
    ap = max(S // 6, 1)
    al1 = max(S // 5, 1)
    bp = max(S // 8, 1)
    bl = max(S // 6, 1)
    total = root + ap + al1 + bp + bl
    al2 = max(S - total, 1)
    lens = [root, ap, al1, bp, bl, al2]
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    return (torch.tensor(cu, dtype=torch.int32),
            torch.tensor([-1, 0, 1, 0, 3, 1], dtype=torch.int32))

def make_shared_prefix(prefix, leaf_lens):
    cu = [0, prefix]
    par = [-1]
    for L in leaf_lens:
        cu.append(cu[-1] + L)
        par.append(0)
    return (torch.tensor(cu, dtype=torch.int32), torch.tensor(par, dtype=torch.int32))


TOPOS = {
    "single_128": make_single_node(128),
    "single_256": make_single_node(256),
    "single_1536": make_single_node(1536),
    "binary_256": make_binary(256),  # matches bwd_gqa flaky case
    "binary_512": make_binary(512),
    "binary_1024": make_binary(1024),
    "binary_1536": make_binary(1536),
    "chain_d4_512": make_deep_chain(512, 4),
    "chain_d6_1536": make_deep_chain(1536, 6),
    "fan4_512": make_wide_fanout(512, 4),
    "fan8_2048": make_wide_fanout(2048, 8),
    "interleaved_512": make_interleaved(512),
    "interleaved_1536": make_interleaved(1536),
    "shared_prefix_64x(32,48,40,56)": make_shared_prefix(64, [32, 48, 40, 56]),
    "shared_prefix_128x16leaves": make_shared_prefix(128, [24] * 16),
}


def assert_tensors_equal(name, a, b):
    if a.shape != b.shape:
        raise AssertionError(f"{name}: shape mismatch {a.shape} vs {b.shape}")
    if a.dtype != b.dtype:
        raise AssertionError(f"{name}: dtype mismatch {a.dtype} vs {b.dtype}")
    if not torch.equal(a, b):
        diff = (a != b).nonzero(as_tuple=False)
        head = diff[:5].tolist() if diff.numel() > 0 else []
        raise AssertionError(f"{name}: value mismatch, first few diff idx={head}")


def run_all():
    pairs_tested = 0
    for name, (cu, par) in TOPOS.items():
        # validate_tree_topology must not raise.
        validate_tree_topology(cu, par)

        # ---- node_ranges / token_to_node ----
        nr_ref, nnr_ref, md_ref = ref_compute_node_attn_ranges(cu, par)
        nr, nnr, md = compute_node_attn_ranges(cu, par)

        # Max depth can differ if the new version picks a different D axis length
        # because one version has *merged* fewer intervals. But the *number of
        # valid intervals per node* (nnr) must match, and the per-node merged
        # interval set must match as sets after trimming to nnr[n].
        if not torch.equal(nnr_ref, nnr):
            raise AssertionError(f"{name}: nnr mismatch\n  ref={nnr_ref.tolist()}\n  new={nnr.tolist()}")

        N = nr.shape[0]
        for n in range(N):
            k = int(nnr[n].item())
            got = [(int(nr[n, r, 0].item()), int(nr[n, r, 1].item())) for r in range(k)]
            want = [(int(nr_ref[n, r, 0].item()), int(nr_ref[n, r, 1].item())) for r in range(k)]
            got_sorted = sorted(got)
            want_sorted = sorted(want)
            if got_sorted != want_sorted:
                raise AssertionError(
                    f"{name} node {n}: merged intervals mismatch\n"
                    f"  new={got}\n  ref={want}"
                )

        t2n_ref = ref_compute_token_to_node(cu)
        t2n = compute_token_to_node(cu)
        assert_tensors_equal(f"{name} token_to_node", t2n, t2n_ref)

        # ---- fwd page_table ----
        pt_ref, cuq_ref, cuk_ref, mq_ref, mk_ref = ref_build_fwd_page_table(cu, nr_ref, nnr_ref)
        pt, cuq, cuk, mq, mk = _build_fwd_page_table(cu, nr, nnr, device=cu.device)
        assert_tensors_equal(f"{name} fwd_page_table", pt, pt_ref)
        assert_tensors_equal(f"{name} fwd_cu_seqlens_q", cuq, cuq_ref)
        assert_tensors_equal(f"{name} fwd_cu_seqlens_k", cuk, cuk_ref)
        if mq != mq_ref:
            raise AssertionError(f"{name} fwd_max_seqlen_q: {mq} != {mq_ref}")
        if mk != mk_ref:
            raise AssertionError(f"{name} fwd_max_seqlen_k: {mk} != {mk_ref}")

        # ---- block_mask / q_block_n_range ---- at both fwd and bwd tile sizes
        for tag, (kBM, kBN) in [("fwd128", (128, 128)), ("bwd64x128", (64, 128))]:
            bm_ref, qbnr_ref = ref_compute_block_mask(cu, par, nr_ref, nnr_ref, t2n_ref, kBM, kBN)
            bm, qbnr = compute_block_mask(cu, par, nr, nnr, t2n, kBM, kBN)
            assert_tensors_equal(f"{name} {tag} block_mask", bm, bm_ref)
            assert_tensors_equal(f"{name} {tag} q_block_n_range", qbnr, qbnr_ref)

            # ---- n_block_m_range / nomask_range ----
            Q = bm.shape[0]
            K = bm.shape[1]
            mr_ref = ref_compute_n_block_m_range(bm_ref, Q, K)
            mr = compute_n_block_m_range(bm, Q, K)
            assert_tensors_equal(f"{name} {tag} n_block_m_range", mr, mr_ref)

            nmr_ref = ref_compute_n_block_nomask_range(bm_ref, mr_ref, K)
            nmr = compute_n_block_nomask_range(bm, mr, K)

            # The "longest bm==2 run" can be non-unique if multiple runs share the
            # max length. Both implementations must return a valid run of the
            # correct length, fully inside [m_min, m_max), and containing only
            # bm==2.
            assert nmr.shape == nmr_ref.shape
            for k in range(K):
                s_new, e_new = int(nmr[k, 0].item()), int(nmr[k, 1].item())
                s_ref, e_ref = int(nmr_ref[k, 0].item()), int(nmr_ref[k, 1].item())
                len_new = e_new - s_new
                len_ref = e_ref - s_ref
                if len_new != len_ref:
                    raise AssertionError(
                        f"{name} {tag} nomask[k={k}]: length mismatch {len_new} vs {len_ref}"
                    )
                if len_new > 0:
                    seg = bm[s_new:e_new, k]
                    if bool((seg != 2).any().item()):
                        raise AssertionError(
                            f"{name} {tag} nomask[k={k}]: new range contains non-2"
                        )

        pairs_tested += 1

    # A tiny bench (CPU) to get a feel for scaling. Production scale is the
    # cluster microbench; this just confirms we don't have an O(N^2) surprise.
    import time
    cu, par = make_shared_prefix(256, [64] * 256)
    t0 = time.perf_counter()
    for _ in range(10):
        nr, nnr, _ = compute_node_attn_ranges(cu, par)
        t2n = compute_token_to_node(cu)
        bm, _ = compute_block_mask(cu, par, nr, nnr, t2n, 64, 128)
        _ = compute_n_block_m_range(bm, bm.shape[0], bm.shape[1])
        _ = compute_n_block_nomask_range(bm, compute_n_block_m_range(bm, bm.shape[0], bm.shape[1]), bm.shape[1])
    dt = (time.perf_counter() - t0) / 10.0
    print(f"[smoketest] {pairs_tested} topologies OK. CPU cold-bench avg {dt*1000:.1f} ms/iter (shared_prefix 256×64).")


if __name__ == "__main__":
    run_all()
    print("OK")
