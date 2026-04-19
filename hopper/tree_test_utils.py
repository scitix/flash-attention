"""Shared utilities for FA3 tree-attention tests.

Split out of ``test_flash_attn_tree.py`` so the reference implementations,
topology factories, fuzz generator, and downstream-fixture registry can
all be imported from both the pytest suite and standalone reproducers
(e.g. ``upstream_repro/reproduce.py``) without forcing those callers to
`from test_flash_attn_tree import ...`, which turned the test module into
an implicit library.

Layout
------

1. **Topology builders** — hand-crafted shapes: single_node, binary,
   deep_chain, wide_fanout, interleaved_subtree, shared_prefix_forest.
   Each returns ``(cu_node_lens, node_parent)`` ready for
   ``flash_attn_tree_func``.

2. **Random legal-trie generator** (:func:`random_legal_trie`) — seeded
   fuzz generator producing uniformly-distributed legal ``TreeTopology``
   across a reasonable subset of the specification. Used by Section 4
   "fuzz" tests to explore beyond the hand-crafted shapes.

3. **Dense-mask builder** (:func:`build_dense_tree_mask`) — the authoritative
   semantic definition of the tree attention mask: ``mask[i, j] = True``
   iff ``node(j)`` is an ancestor-or-self of ``node(i)`` and ``j <= i``.

4. **Reference implementations** — fp32 torch SDPA reference for forward
   (:func:`attention_ref_with_mask`), backward autograd reference
   (:func:`attention_bwd_ref_with_mask`), and varlen packing adapter
   (:func:`expand_tree_to_varlen`, :func:`get_leaf_branches`).

5. **Downstream fixture registry** (:data:`DOWNSTREAM_FIXTURE_INDEX`) —
   lookup table of .pt / .json capture files from real slime-trainer
   runs, with provenance, matching bug report, and fix commit. Used by
   Section 3 regression tests and by ``upstream_repro/reproduce.py``.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


__all__ = [
    # topology factories
    "make_single_node", "make_binary_tree", "make_deep_chain",
    "make_wide_fanout", "make_interleaved_subtree", "make_shared_prefix_forest",
    "TOPOLOGY_FACTORIES",
    # fuzz
    "random_legal_trie",
    # dense mask + references
    "build_dense_tree_mask",
    "attention_ref_with_mask",
    "attention_bwd_ref_with_mask",
    "get_leaf_branches",
    "expand_tree_to_varlen",
    # downstream fixtures
    "DOWNSTREAM_FIXTURE_INDEX",
    "DownstreamFixture",
    "resolve_fixture_path",
]


# =============================================================================
# 1. Topology builders — hand-crafted shapes
# =============================================================================

def make_single_node(S: int):
    """Degenerate case: one node holding all S tokens (equivalent to causal)."""
    cu_node_lens = torch.tensor([0, S], dtype=torch.int32)
    node_parent = torch.tensor([-1], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_binary_tree(S: int):
    """Root holds S//2 tokens, two children split the rest equally.

    Tree layout::

        0 (root, S//2 tokens)
       / \\
      1   2  (each (S - S//2)//2 tokens)
    """
    root_len = S // 2
    remaining = S - root_len
    child1_len = remaining // 2
    child2_len = remaining - child1_len
    cu_node_lens = torch.tensor(
        [0, root_len, root_len + child1_len, root_len + child1_len + child2_len],
        dtype=torch.int32,
    )
    node_parent = torch.tensor([-1, 0, 0], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_deep_chain(S: int, depth: int = 4):
    """Linear chain of ``depth`` nodes, tokens split roughly equally.

    ``Node 0 -> Node 1 -> ... -> Node (depth-1)``
    """
    base = S // depth
    lengths = [base] * depth
    lengths[-1] += S - base * depth  # put remainder on the last node
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1] + list(range(depth - 1)), dtype=torch.int32)
    return cu_node_lens, node_parent


def make_wide_fanout(S: int, fan: int = 4):
    """Root with ``fan`` children.

    Root gets ``S // (fan+1)`` tokens, each child gets a roughly equal
    share of the rest.
    """
    root_len = max(S // (fan + 1), 1)
    remaining = S - root_len
    base = remaining // fan
    lengths = [root_len]
    for i in range(fan):
        l = base if i < fan - 1 else remaining - base * (fan - 1)
        lengths.append(l)
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1] + [0] * fan, dtype=torch.int32)
    return cu_node_lens, node_parent


def make_interleaved_subtree(S: int):
    """Pathological topology where a sibling subtree is packed *between* two
    leaves of another subtree, triggering non-contiguous bm==2 patterns in
    the backward block_mask.

    Tree structure (``parents = [-1, 0, 1, 0, 3, 1]``)::

        0 (root)
        ├── 1 (A-prefix)
        │   ├── 2 (A-leaf1)         packed at idx 2
        │   └── 5 (A-leaf2)         packed at idx 5, AFTER nodes 3 and 4
        └── 3 (B-prefix)            packed at idx 3 BETWEEN A's leaves
            └── 4 (B-leaf)          packed at idx 4

    This mirrors the slime-trainer 3-sid pathological packing where a
    sibling sid's subtree is sandwiched between two sibling subtrees of
    the first sid; see FA3_TREE_BWD_KERNEL_BUG_REPORT.md (2026-04-17).
    """
    root_len = max(S // 8, 1)
    a_prefix_len = max(S // 6, 1)
    a_leaf1_len = max(S // 5, 1)
    b_prefix_len = max(S // 8, 1)
    b_leaf_len = max(S // 6, 1)
    total_so_far = (
        root_len + a_prefix_len + a_leaf1_len + b_prefix_len + b_leaf_len
    )
    a_leaf2_len = max(S - total_so_far, 1)
    lens = [
        root_len, a_prefix_len, a_leaf1_len,
        b_prefix_len, b_leaf_len, a_leaf2_len,
    ]
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor([-1, 0, 1, 0, 3, 1], dtype=torch.int32)
    return cu_node_lens, node_parent


def make_shared_prefix_forest(prefix_len: int, leaf_lens: List[int]):
    """Slime-trainer style shared-prefix trie: single root + K leaves as
    direct children.

    Layout in the flattened sequence (DFS preorder)::

        [ root_prefix | leaf_0 | leaf_1 | ... | leaf_{K-1} ]

    Each leaf only sees the shared root + itself; sibling leaves cannot
    see each other. For leaf i with i >= 1 the visible K positions have
    HOLES (skipping leaf_0 .. leaf_{i-1}). This heterogeneous-forest
    structure is what BUG_REPORT_MIXED_LEAF_LENGTHS.md showed was the
    trigger for the second-leaf bug.
    """
    cu = [0, prefix_len]
    par = [-1]  # root
    for L in leaf_lens:
        cu.append(cu[-1] + L)
        par.append(0)
    cu_node_lens = torch.tensor(cu, dtype=torch.int32)
    node_parent = torch.tensor(par, dtype=torch.int32)
    return cu_node_lens, node_parent


TOPOLOGY_FACTORIES = {
    "single_node": make_single_node,
    "binary": make_binary_tree,
    "deep_chain": make_deep_chain,
    "wide_fanout": make_wide_fanout,
    "interleaved_subtree": make_interleaved_subtree,
}


# =============================================================================
# 2. Random legal-trie generator — for fuzz testing
# =============================================================================

def random_legal_trie(
    seed: int,
    *,
    max_nodes: int = 64,
    max_node_len: int = 64,
    min_node_len: int = 1,
    allow_empty_nodes: bool = True,
    allow_multiple_roots: bool = True,
    max_depth: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a random *legal* TreeTopology for fuzz precision tests.

    "Legal" matches :func:`flash_attn_interface.validate_tree_topology`:

    - ``cu_node_lens`` monotone non-decreasing, ``cu[0] == 0``
    - ``node_parent ∈ {-1} ∪ [0, N)`` with no self-loops or cycles
    - parent IDs strictly less than their children's IDs (guarantees no
      cycles by construction)

    The generator samples:

    - ``N`` nodes uniformly from ``[1, max_nodes]``
    - per-node token lengths uniformly from ``[min_node_len, max_node_len]``
      (or ``[0, max_node_len]`` if ``allow_empty_nodes``)
    - per-node parent uniformly from ``{-1} ∪ [0, i)`` for node i >= 1;
      with ``allow_multiple_roots=False`` only node 0 gets -1, everyone
      else picks a real parent
    - optionally caps the parent chain depth at ``max_depth`` to keep
      ``compute_node_attn_ranges`` from allocating huge intermediate
      tensors during fuzz

    Args:
        seed: RNG seed.
        max_nodes: upper bound on N.
        max_node_len: upper bound on per-node token length.
        min_node_len: lower bound on per-node token length (if
            ``allow_empty_nodes`` is False). Set to 0 to allow empties.
        allow_empty_nodes: if True, node lengths may be 0 (tests kernel's
            handling of degenerate empty-Q nodes).
        allow_multiple_roots: if True, any node may have parent -1.
            Forest packings are legal inputs; real slime-trainer packings
            do produce multi-root forests.
        max_depth: if given, reject samples with tree depth greater than
            this. Useful for fuzz tests that want to stay away from the
            deep-chain extreme.

    Returns:
        ``(cu_node_lens, node_parent)`` int32 tensors on CPU.
    """
    rng = random.Random(seed)
    for _ in range(64):  # rejection-sample until max_depth satisfied
        N = rng.randint(1, max_nodes)
        lo = 0 if allow_empty_nodes else min_node_len
        node_lens = [rng.randint(lo, max_node_len) for _ in range(N)]

        par: List[int] = []
        for i in range(N):
            if i == 0:
                par.append(-1)
                continue
            if allow_multiple_roots and rng.random() < 0.1:
                par.append(-1)
            else:
                par.append(rng.randint(0, i - 1))

        # Depth check
        if max_depth is not None:
            depths = [0] * N
            for i in range(N):
                if par[i] == -1:
                    depths[i] = 1
                else:
                    depths[i] = depths[par[i]] + 1
            if max(depths) > max_depth:
                continue

        cu = [0]
        for l in node_lens:
            cu.append(cu[-1] + l)
        return (
            torch.tensor(cu, dtype=torch.int32),
            torch.tensor(par, dtype=torch.int32),
        )

    raise RuntimeError(
        f"random_legal_trie: could not satisfy max_depth={max_depth} in 64 attempts"
    )


# =============================================================================
# 3. Dense-mask builder (authoritative semantic definition)
# =============================================================================

def build_dense_tree_mask(cu_node_lens, node_parent):
    """Build a dense ``[S, S]`` bool mask from TreeTopology.

    ``mask[i, j] = True`` means token ``i`` can attend to token ``j``.
    Rule: token ``i`` can attend to token ``j`` iff:

        1. ``j <= i``  (causal)
        2. ``node(j)`` is an ancestor-or-self of ``node(i)``
    """
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    S = cu[-1]
    N = len(par)

    ancestor_sets = []
    for n in range(N):
        ancestors = set()
        cur = n
        while cur != -1:
            ancestors.add(cur)
            cur = par[cur]
        ancestor_sets.append(ancestors)

    mask = torch.zeros(S, S, dtype=torch.bool)
    for node_i in range(N):
        row_start, row_end = cu[node_i], cu[node_i + 1]
        if row_start >= row_end:
            continue
        for anc in ancestor_sets[node_i]:
            col_start, col_end = cu[anc], cu[anc + 1]
            mask[row_start:row_end, col_start:col_end] = True

    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))
    return mask & causal


# =============================================================================
# 4. Reference implementations (fp32 torch SDPA)
# =============================================================================

def attention_ref_with_mask(q, k, v, mask, softmax_scale):
    """fp32 attention forward using a dense mask.

    Args:
        q: ``[1, S, H, D]``
        k: ``[1, S, H_kv, D]``
        v: ``[1, S, H_kv, D_v]``
        mask: ``[S, S]`` bool (True = attend)
        softmax_scale: float

    Returns:
        out: ``[1, S, H, D_v]``
        lse: ``[1, H, S]``
    """
    H = q.shape[2]
    H_kv = k.shape[2]

    repeat_factor = H // H_kv
    if repeat_factor > 1:
        k = k.repeat_interleave(repeat_factor, dim=2)
        v = v.repeat_interleave(repeat_factor, dim=2)

    q_f = q.float().squeeze(0).permute(1, 0, 2)   # [H, S, D]
    k_f = k.float().squeeze(0).permute(1, 0, 2)
    v_f = v.float().squeeze(0).permute(1, 0, 2)

    scores = torch.bmm(q_f, k_f.transpose(1, 2)) * softmax_scale  # [H, S, S]
    mask_expanded = mask.to(q.device).unsqueeze(0).expand(H, -1, -1)
    scores = scores.masked_fill(~mask_expanded, float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)  # [H, S]
    attn = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    out = torch.bmm(attn, v_f)  # [H, S, D_v]

    out = out.permute(1, 0, 2).unsqueeze(0)  # [1, S, H, D_v]
    lse = lse.unsqueeze(0)  # [1, H, S]
    return out, lse


def attention_bwd_ref_with_mask(q, k, v, mask, softmax_scale):
    """fp32 attention backward via torch autograd using a dense mask.

    Same inputs as :func:`attention_ref_with_mask`. Returns a random
    ``dout`` for reproducibility alongside ``dq, dk, dv`` gradients
    contracted back to the original ``H_kv`` dimension (for GQA/MQA).
    """
    S = q.shape[1]
    H = q.shape[2]
    H_kv = k.shape[2]

    repeat_factor = H // H_kv
    if repeat_factor > 1:
        k_exp = k.repeat_interleave(repeat_factor, dim=2)
        v_exp = v.repeat_interleave(repeat_factor, dim=2)
    else:
        k_exp, v_exp = k, v

    q_f = q.float().squeeze(0).permute(1, 0, 2).requires_grad_(True)
    k_f = k_exp.float().squeeze(0).permute(1, 0, 2).requires_grad_(True)
    v_f = v_exp.float().squeeze(0).permute(1, 0, 2).requires_grad_(True)

    scores = torch.bmm(q_f, k_f.transpose(1, 2)) * softmax_scale
    mask_expanded = mask.to(q.device).unsqueeze(0).expand(H, -1, -1)
    scores = scores.masked_fill(~mask_expanded, float("-inf"))

    attn = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    out_f = torch.bmm(attn, v_f)  # [H, S, D_v]

    dout = torch.randn_like(out_f)
    out_f.backward(dout)

    dq_ref = q_f.grad.permute(1, 0, 2).unsqueeze(0)        # [1, S, H, D]
    dk_ref_exp = k_f.grad.permute(1, 0, 2).unsqueeze(0)    # [1, S, H, D]
    dv_ref_exp = v_f.grad.permute(1, 0, 2).unsqueeze(0)    # [1, S, H, D_v]

    # Contract GQA: sum expanded heads back to kv heads
    if repeat_factor > 1:
        dk_ref = dk_ref_exp.view(1, S, H_kv, repeat_factor, -1).sum(dim=3)
        dv_ref = dv_ref_exp.view(1, S, H_kv, repeat_factor, -1).sum(dim=3)
    else:
        dk_ref = dk_ref_exp
        dv_ref = dv_ref_exp

    out_result = out_f.permute(1, 0, 2).unsqueeze(0)      # [1, S, H, D_v]
    dout_result = dout.permute(1, 0, 2).unsqueeze(0)      # [1, S, H, D_v]
    return out_result, dout_result, dq_ref, dk_ref, dv_ref


def get_leaf_branches(cu_node_lens, node_parent):
    """Return root-to-leaf paths: ``list of (leaf_id, [global_token_indices])``.

    Indices are in root-to-leaf order; a leaf's branch includes every
    ancestor's tokens.
    """
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    N = len(par)

    children = [[] for _ in range(N)]
    for i in range(N):
        if par[i] >= 0:
            children[par[i]].append(i)

    leaves = [i for i in range(N) if not children[i]]

    branches = []
    for leaf in leaves:
        path = []
        cur = leaf
        while cur != -1:
            path.append(cur)
            cur = par[cur]
        path.reverse()

        indices = []
        for node in path:
            indices.extend(range(cu[node], cu[node + 1]))
        branches.append((leaf, indices))

    return branches


def expand_tree_to_varlen(q, k, v, cu_node_lens, node_parent):
    """Expand a tree into varlen packed format: one causal sequence per leaf.

    Prefix tokens are duplicated for each branch that includes them.

    Returns:
        q_packed, k_packed, v_packed: ``[total_tokens, H, D]`` /
            ``[total_tokens, H_kv, D]``
        cu_seqlens: ``[num_branches + 1]`` int32 on ``q.device``
        max_seqlen: int
        branches: from :func:`get_leaf_branches`
    """
    branches = get_leaf_branches(cu_node_lens, node_parent)

    q_2d = q.squeeze(0)
    k_2d = k.squeeze(0)
    v_2d = v.squeeze(0)

    q_parts, k_parts, v_parts = [], [], []
    cu = [0]

    for _leaf, indices in branches:
        idx = torch.tensor(indices, dtype=torch.long, device=q.device)
        q_parts.append(q_2d[idx])
        k_parts.append(k_2d[idx])
        v_parts.append(v_2d[idx])
        cu.append(cu[-1] + len(indices))

    q_packed = torch.cat(q_parts, dim=0)
    k_packed = torch.cat(k_parts, dim=0)
    v_packed = torch.cat(v_parts, dim=0)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=q.device)
    max_seqlen = max(len(idx) for _, idx in branches)
    return q_packed, k_packed, v_packed, cu_seqlens, max_seqlen, branches


# =============================================================================
# 5. Downstream fixture registry
# =============================================================================
#
# Real captures from slime-trainer rollouts that reproduce specific
# historical bugs. Each entry is a :class:`DownstreamFixture` with enough
# context (provenance, original bug, matching fix commit) to tell a
# future reader *why* we still hold this fixture and *what* it guards
# against. New regressions should add a new fixture here rather than
# inlining another ad-hoc ``.pt`` path into test bodies.
#
# Paths are resolved via :func:`resolve_fixture_path` which understands
# both repo-relative paths (for small fixtures baked into the repo) and
# absolute paths (for large captures kept on NFS outside the repo).

_HOPPER_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class DownstreamFixture:
    """One downstream-reported trie / tensor capture used as a regression
    test input.

    Attributes:
        key: stable ID for pytest parametrization and cross-references.
        path: file path. If relative, resolved against ``hopper/``; if
            absolute (e.g. NFS path outside repo), used as-is.
        kind: coarse category — "topology" (tiny ``.pt`` with
            ``(cu_node_lens, node_parent)``), "fwd_io" (full q/k/v
            capture), "bwd_io" (full bwd capture), or "bucket_dump"
            (raw training bucket dump used for Inf-grad-norm repro).
        provenance: one-line human description of where the capture came
            from (slime run id / rank / call-site).
        matching_bug_report: path to the bug report Markdown in this repo
            or the slime repo that this fixture was dumped to reproduce.
        fix_commit: short SHA of the commit that fixed the original bug,
            so a reader can `git show` to understand the failure mode.
            None if the fixture is for a currently-open investigation.
        external: True if the fixture is kept outside the repo (NFS);
            tests using such fixtures should skip cleanly when the path
            is not accessible.
    """
    key: str
    path: str
    kind: str
    provenance: str
    matching_bug_report: Optional[str] = None
    fix_commit: Optional[str] = None
    external: bool = False


DOWNSTREAM_FIXTURE_INDEX: List[DownstreamFixture] = [
    DownstreamFixture(
        key="slime_mixed_leaf_topologies",
        path="test_data_mixed_leaf_lens.pt",
        kind="topology",
        provenance=(
            "Extracted by hopper/extract_tree.py (offline) from slime's "
            "ab_min.pt, abab_x32.pt, baba_x32.pt — the literal "
            "(cu_node_lens, node_parent) the slime trie builder + DP=2 "
            "load balancer emits for those three samples."
        ),
        matching_bug_report="BUG_REPORT_MIXED_LEAF_LENGTHS.md",
        fix_commit="160625cd",  # "fix: tree attention forward precision — varlen+paged KV gather for bitwise match"
    ),
    DownstreamFixture(
        key="qwen3_1p7b_layer1_abmin_tree",
        path="upstream_repro/dumps/tree_fa3_abmin_layer1.pt",
        kind="fwd_io",
        provenance=(
            "Captured from slime Qwen3-1.7B bf16 rollout via diagnostic "
            "hook in Megatron's _FA3TreeAttnFunc.forward at "
            "layer_number=1 on the ab_min trie. Packed tensor is "
            "[1, 12288, H, D] with cu_node_lens=[0,727,3548,12288], "
            "node_parent=[-1,0,0]."
        ),
        matching_bug_report="upstream_repro/README.md",
        fix_commit="160625cd",
    ),
    DownstreamFixture(
        key="qwen3_1p7b_layer1_varlen_bb",
        path="upstream_repro/dumps/varlen_bb_layer1.pt",
        kind="fwd_io",
        provenance=(
            "Paired baseline for qwen3_1p7b_layer1_abmin_tree: the B "
            "leaf expanded as a single varlen sequence with dp-sync pad. "
            "Tree+B should match varlen+B on the B positions exactly."
        ),
        matching_bug_report="upstream_repro/README.md",
        fix_commit="160625cd",
    ),
    DownstreamFixture(
        key="qwen3_1p7b_layer1_varlen_ab_packed",
        path="upstream_repro/dumps/varlen_ab_packed_layer1.pt",
        kind="fwd_io",
        provenance=(
            "Paired baseline for qwen3_1p7b_layer1_abmin_tree: A+B "
            "packed into the same varlen call (dynamic batching). "
            "Full 232-sample acceptance criterion in upstream_repro/"
            "post_fix_verification.md."
        ),
        matching_bug_report="upstream_repro/README.md",
        fix_commit="160625cd",
    ),
    DownstreamFixture(
        key="slime_pathological_mb_trie19",
        path="/mnt/hisys-data/yhuai/slime-trainer/bug_repro_fa3_tree/pathological_mb_trie19.pt",
        kind="topology",
        provenance=(
            "slime-trainer micro-batch 19, extracted 2026-04-17 during "
            "the tree-bwd dq amplification investigation. The trie that "
            "previously drove the backward dq kernel to Inf."
        ),
        matching_bug_report="FA3_TREE_BWD_KERNEL_BUG_REPORT.md",
        fix_commit="7aa79dd",  # "fix: tree bwd dq amplification — strictly contiguous bm==2 range"
        external=True,
    ),
]


def resolve_fixture_path(fixture: DownstreamFixture) -> str:
    """Resolve a :class:`DownstreamFixture` to an absolute path.

    Repo-relative paths are resolved against the ``hopper/`` directory;
    absolute paths pass through. Does **not** check existence — callers
    should ``os.path.exists`` and skip the test cleanly if the fixture
    is missing (especially for ``external=True`` fixtures on NFS).
    """
    p = fixture.path
    if os.path.isabs(p):
        return p
    return os.path.join(_HOPPER_DIR, p)
