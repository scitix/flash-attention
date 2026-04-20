#!/bin/bash
# Performance benchmark: paged-gather tree fwd vs varlen baseline.
# Matches the docs/tree_attention_perf.md setup:
#   B=1, H=16, H_kv=16, D=128, bf16, 8 branches
# Tests S_varlen in {65536, 131072}, compression in {0.5, 0.65, 0.8}
set -e
TAG="${1:-bench_paged_gather}"
echo "[bench] start at $(date -u +%Y-%m-%dT%H:%M:%SZ) tag=$TAG"

echo "[bench] === BUILD (PAGEDKV ENABLED) ==="
python3 -m pip uninstall -y flash_attn_3 2>&1 || true
cd /mnt/hisys-data/yhuai/flash-attention/hopper
mkdir -p flash_attn_3
export FLASH_ATTENTION_DISABLE_SPLIT=TRUE
export FLASH_ATTENTION_DISABLE_APPENDKV=TRUE
export FLASH_ATTENTION_DISABLE_LOCAL=TRUE
export FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE
export FLASH_ATTENTION_DISABLE_FP16=TRUE
export FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_VARLEN=FALSE
export FLASH_ATTENTION_DISABLE_HDIM96=TRUE
export FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export FLASH_ATTENTION_DISABLE_HDIM256=TRUE
export FLASH_ATTENTION_DISABLE_SM80=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF64=TRUE
export FLASH_ATTENTION_DISABLE_HDIMDIFF192=TRUE
T0=$(date +%s)
python3 setup.py build_ext --inplace 2>&1 | tail -5
T1=$(date +%s)
echo "[bench] build elapsed: $((T1 - T0))s"

export PYTHONPATH=/mnt/hisys-data/yhuai/flash-attention/hopper:${PYTHONPATH:-}
unset TORCH_LOGS 2>/dev/null || true

python3 << 'PYEOF'
import sys, importlib.util
_spec = importlib.util.spec_from_file_location("profile", "/usr/lib/python3.12/profile.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
sys.modules["profile"] = _mod

import math, time, torch
import flash_attn_interface as fai

device = "cuda"
dtype = torch.bfloat16
WARMUP = 10
ITERS = 30
H = 16
H_kv = 16  # MHA to match docs
D = 128
branches = 8

def make_wide_fanout(S, fan):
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
    return torch.tensor(cu, dtype=torch.int32), torch.tensor([-1] + [0]*fan, dtype=torch.int32)

def time_fn(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000  # ms

def build_varlen_expanded(q, k, v, cu_node_lens, node_parent, ss):
    """Build varlen baseline: each branch gets prefix duplicated."""
    cu = cu_node_lens.tolist()
    par = node_parent.tolist()
    N = len(par)
    prefix_len = cu[1] - cu[0]  # root node
    q_segs, k_segs, v_segs = [], [], []
    cu_q_list, cu_k_list = [0], [0]
    for n in range(N):
        node_len = cu[n+1] - cu[n]
        q_segs.append(q[0, cu[n]:cu[n+1]])
        if par[n] == -1:
            # root: K = self only
            k_segs.append(k[0, cu[n]:cu[n+1]])
            v_segs.append(v[0, cu[n]:cu[n+1]])
            cu_q_list.append(cu_q_list[-1] + node_len)
            cu_k_list.append(cu_k_list[-1] + node_len)
        else:
            # leaf: K = prefix + self
            k_segs.append(torch.cat([k[0, :prefix_len], k[0, cu[n]:cu[n+1]]], dim=0))
            v_segs.append(torch.cat([v[0, :prefix_len], v[0, cu[n]:cu[n+1]]], dim=0))
            cu_q_list.append(cu_q_list[-1] + node_len)
            cu_k_list.append(cu_k_list[-1] + prefix_len + node_len)

    q_p = torch.cat(q_segs, dim=0).contiguous()
    k_p = torch.cat(k_segs, dim=0).contiguous()
    v_p = torch.cat(v_segs, dim=0).contiguous()
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=q.device)
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=q.device)
    max_q = max(cu_q_list[i+1]-cu_q_list[i] for i in range(N))
    max_k = max(cu_k_list[i+1]-cu_k_list[i] for i in range(N))
    return q_p, k_p, v_p, cu_q, cu_k, max_q, max_k

print("=" * 80)
print(f"Tree Attention FWD Benchmark: H={H}, H_kv={H_kv}, D={D}, branches={branches}")
print(f"Warmup={WARMUP}, Iters={ITERS}")
print("=" * 80)
print(f"{'S_varlen':>10} {'Comp':>6} {'S_tree':>8} {'Tree(ms)':>10} {'Varlen(ms)':>12} {'Ratio':>8}")
print("-" * 60)

for S_varlen in [65536, 131072]:
    for comp in [0.5, 0.65, 0.8]:
        S_tree = int(S_varlen * (1 - comp)) + 1
        cu, par = make_wide_fanout(S_tree, branches)
        S_actual = cu[-1].item()
        ss = 1.0 / math.sqrt(D)

        q = torch.randn(1, S_actual, H, D, device=device, dtype=dtype)
        k = torch.randn(1, S_actual, H_kv, D, device=device, dtype=dtype)
        v = torch.randn(1, S_actual, H_kv, D, device=device, dtype=dtype)
        cu_d = cu.to(device)
        par_d = par.to(device)

        # Tree fwd (paged gather path)
        tree_ms = time_fn(lambda: fai.flash_attn_tree_func(q, k, v, cu_d, par_d, softmax_scale=ss))

        # Varlen baseline (expanded prefix)
        q_p, k_p, v_p, cu_q, cu_k, max_q, max_k = build_varlen_expanded(q, k, v, cu, par, ss)
        varlen_ms = time_fn(lambda: fai.flash_attn_varlen_func(
            q_p, k_p, v_p, cu_q, cu_k, max_q, max_k, softmax_scale=ss, causal=True
        ))

        ratio = varlen_ms / tree_ms if tree_ms > 0 else 0
        print(f"{S_varlen:>10} {comp:>6.0%} {S_actual:>8} {tree_ms:>10.2f} {varlen_ms:>12.2f} {ratio:>7.2f}x")

        del q, k, v, q_p, k_p, v_p
        torch.cuda.empty_cache()

print("\nRatio > 1.0 = tree faster than varlen baseline")
PYEOF
RC=$?
echo "[bench] exit code: $RC tag=$TAG"
exit $RC
