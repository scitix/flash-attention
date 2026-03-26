"""Debug V TMA skip: check block_mask pattern for 2048-binary."""
import torch
import math
import sys
sys.path.insert(0, '.')
from flash_attn_interface import (
    compute_block_mask, compute_node_attn_ranges, compute_token_to_node,
    get_tile_size_fwd_sm90, flash_attn_tree_func
)
from test_flash_attn_tree import TOPOLOGY_FACTORIES, build_dense_tree_mask, attention_ref_with_mask

device = "cuda"
torch.manual_seed(42)

seqlen = 2048
topology = "binary"
dtype = torch.bfloat16
nheads = 4
nheads_kv = 2
d = 128

factory = TOPOLOGY_FACTORIES[topology]
cu_node_lens, node_parent = factory(seqlen)
actual_S = cu_node_lens[-1].item()

# Get tile sizes
kBlockM, kBlockN = get_tile_size_fwd_sm90(d, is_causal=False)
print(f"kBlockM={kBlockM}, kBlockN={kBlockN}, S={actual_S}")
num_m_blocks = (actual_S + kBlockM - 1) // kBlockM
num_k_blocks = (actual_S + kBlockN - 1) // kBlockN
print(f"num_m_blocks={num_m_blocks}, num_k_blocks={num_k_blocks}")

# Compute block mask
node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
token_to_node = compute_token_to_node(cu_node_lens)
node_ranges, node_num_ranges, max_depth = compute_node_attn_ranges(cu_node_lens, node_parent)
block_mask, q_block_n_range = compute_block_mask(
    cu_node_lens, node_parent, node_ranges, node_num_ranges, token_to_node, kBlockM, kBlockN
)

print(f"\nBlock mask ({num_m_blocks} x {num_k_blocks}):")
print("  0=skip, 1=elem_mask, 2=full")
for m in range(num_m_blocks):
    row = [str(block_mask[m, n].item()) for n in range(num_k_blocks)]
    n_range = q_block_n_range[m]
    print(f"  m={m:2d}: [{' '.join(row)}]  n_range=[{n_range[0].item()},{n_range[1].item()})")

# Now test with and without V TMA skip (just forward)
q = torch.randn(1, actual_S, nheads, d, device=device, dtype=dtype)
k = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
v = torch.randn(1, actual_S, nheads_kv, d, device=device, dtype=dtype)
softmax_scale = 1.0 / math.sqrt(d)

out_fa, lse_fa = flash_attn_tree_func(q, k, v, cu_node_lens, node_parent, softmax_scale=softmax_scale)
mask = build_dense_tree_mask(cu_node_lens, node_parent)
out_ref, lse_ref = attention_ref_with_mask(q, k, v, mask, softmax_scale)
out_ref = out_ref.to(dtype)

diff = (out_fa - out_ref).abs()
max_diff = diff.max().item()
print(f"\nMax diff: {max_diff:.6f}")

# Find where the largest diffs are
if max_diff > 0.02:
    flat_idx = diff.view(-1).argmax().item()
    total_per_head = actual_S * d
    head_idx = flat_idx // total_per_head
    remainder = flat_idx % total_per_head
    seq_idx = remainder // d
    dim_idx = remainder % d
    m_block = seq_idx // kBlockM
    print(f"Largest diff at seq_idx={seq_idx} (m_block={m_block}), head={head_idx}, dim={dim_idx}")
    print(f"  FA output: {out_fa[0, seq_idx, head_idx, dim_idx].item():.6f}")
    print(f"  Ref output: {out_ref[0, seq_idx, head_idx, dim_idx].item():.6f}")

    # Check per-m_block max diff
    print("\nPer m-block max diff:")
    for m in range(num_m_blocks):
        start = m * kBlockM
        end = min((m + 1) * kBlockM, actual_S)
        block_diff = diff[0, start:end, :, :].max().item()
        bm_values = [block_mask[m, n].item() for n in range(num_k_blocks)]
        skip_count = bm_values.count(0)
        elem_count = bm_values.count(1)
        full_count = bm_values.count(2)
        print(f"  m={m:2d} (rows {start:4d}-{end:4d}): max_diff={block_diff:.6f}  skip={skip_count} elem={elem_count} full={full_count}")
