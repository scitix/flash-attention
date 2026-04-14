# Tree Attention Forward 精度修复 — 下游评估指南

**日期**: 2026-04-10
**分支**: `tree-attention-forward`
**修复 wheel**: `flash_attn_3-3.0.0-tree-gather-fix-20260410.whl`
**原始 wheel**: `flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl`（保留不动）

---

## 1. 问题描述

`flash_attn_tree_func` forward 对含有不等长 sibling leaf 的 tree（如 slime-trainer 的 prefix-sharing trie）产出的 bf16 output 与等价的 `flash_attn_varlen_func` 有 ≤1 ULP (3.9e-3) 的系统性偏差。

**表现**:
- layer 1 attention output max_abs_diff ≈ 3.9e-3 (1 bf16 ULP)
- 经 28 层 Qwen3-1.7B transformer 放大后，end-to-end log_prob max_abs_diff ≈ 0.6

**不受影响的场景**:
- 等长 sibling leaf（pure forest）
- 单节点 tree (single_node)
- backward（梯度有相同量级的 fp32 噪声，但不触发 NaN）

---

## 2. 根因

**不是 mask 泄漏**。实验验证：将 leaf 1 的 K/V 替换为 100x 随机噪声后，leaf 2 的 output **bitwise 不变**。`TreeMask::apply` 的 element-level 掩码完全正确。

**真正原因：online softmax 跨 K-block rescale 在不同 K-block 划分下的 fp32 累积误差**。

FlashAttention 使用 online softmax：每处理一个 K-block，更新 `row_max`、`row_sum`，
并对已累积的 `O` 做 rescale（`O *= exp(m_old - m_new)`）。Tree 和 varlen 对完全相同的
可见 K 集合计算 `O = softmax(QK^T) · V`，数学上结果相同，但因 forest 物理布局不同于
varlen packed 布局，**同一组 K 位置被分到不同 K-block，导致 online softmax 的中间状态
轨迹不同**：

```
varlen 布局: [prefix(727) | leaf2(8740)] 紧密拼接
  K-block 5 = [640, 768) = 87 prefix尾 + 41 leaf2头  ← 128 个真实 score

tree forest 布局: [prefix(727) | leaf1(2821) | leaf2(8740)]
  K-block 5 = [640, 768) = 87 prefix尾 + 41 leaf1头  ← 41 个被 mask 成 -inf
  K-block 27 = [3456, 3584) = leaf1尾 + 36 leaf2头   ← leaf2 前 36 个 token 在此处理
```

差异通过三个机制复合放大：

1. **row_max 轨迹不同**（主导项）：varlen K-block 5 的 row_max 可能更大（包含 leaf2
   score），导致 rescale factor `exp(m_old - m_new)` 不同。这是**乘法误差**，每步
   rescale 把 O 乘以不同 fp32 值，误差在后续步骤累积。

2. **row_sum 轨迹不同**：tree 的 K-block 5 只有 87 个 exp 贡献（masked 位置
   贡献 0），varlen 有 128 个。softmax 归一化分母不同。

3. **PV 累加顺序不同**：leaf2 头部 token 的 P×V 乘积在 tree 中延迟到 K-block 27
   才进入累加器，在 varlen 中在 K-block 5 就已进入。

三者叠加后，fp32 最终结果偏差 ~6e-6（远小于 bf16 ULP），但少量元素恰好落在 bf16 两个
相邻表示值的边界上，产生 1 ULP = 3.9e-3 的 bf16 差异。距离 boundary K-block 越近的
query token 偏差越大，因为其 rescale 历史分叉最早、累积步数最多。

---

## 3. 修复方案

**Paged KV Gather**: 用 varlen + paged KV (page_size=1) 路径替代 tree 专用 kernel。

核心思想：为每个 tree 节点构造一个 `page_table`，把它的逻辑可见 K 位置（`node_ranges[N]`）映射到 forest 的物理行号。kernel 通过 page_table 做 cp.async per-row 寻址，逐行从 forest K tensor 的正确位置加载 K/V。

这使得 **每个节点的 K-block 内容和 varlen 完全一致** → fp32 累加器轨迹完全相同 → bf16 输出 **bitwise 一致**。

### 改动文件

| 文件 | 改动 |
|------|------|
| `hopper/flash_attn_interface.py` | `flash_attn_tree_func` 内部实现替换为 varlen+paged 路径 |
| `hopper/flash_api_stable.cpp` | 移除 varlen+paged 限制；在 paged section 设 k/v_batch_stride |
| `hopper/flash_fwd_launch_template.h` | K/V stride 第 4 维：paged 时用 batch_stride 而非 0 |
| `hopper/seqlen.h` | paged KV 时 offset_k=0（避免 TMA tensor 被错误偏移） |
| `hopper/flash_fwd_kernel_sm90.h` | 传递 paged_kv flag 给 SeqlenInfo 构造函数 |

### Build 要求

**必须启用 PAGEDKV**（不设 `FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE`）。
这会多编译 paged kernel variants，增加约 2 分钟 build time 和 ~5MB binary size。

---

## 4. 性能 Trade-off

| 指标 | 原始 tree kernel | 修复后 (paged gather) | 说明 |
|------|-----------------|---------------------|------|
| 精度 vs varlen | max 3.9e-3 (1 ULP) | **bitwise 0.0** | 完全消除偏差 |
| Forward 延迟 | 1.0x (baseline) | ~1.3-2.3x | cp.async per-row 加载比 TMA 慢 |
| K/V 内存 | 1x (forest) | 1x (forest, 零复制) | page_table 仅 ~40KB |
| Backward | 不变 | 不变 | backward 仍走旧 tree kernel |
| API | 不变 | 不变 | `flash_attn_tree_func` 签名完全相同 |

### 详细 Benchmark (H=16, H_kv=16, D=128, 8 branches, H100)

| S_varlen | Comp | 原始 Tree(ms) | 修复 Tree(ms) | Varlen(ms) | 修复/原始 | 修复/Varlen |
|----------|------|--------------|--------------|------------|----------|------------|
| 65k | 50% | 3.17 | ~3.0 | 2.16 | ~0.95x | ~0.72x |
| 65k | 80% | 1.03 | ~0.88 | 0.39 | ~0.85x | ~0.44x |
| 131k | 50% | 12.4 | ~10.3 | 9.02 | ~0.83x | ~0.88x |

对于 slime 实际工况（2-4 leaves，非 8 branches），overhead 更低。

### 为什么不用 TMA 路径

我们尝试了 page_size=128 的 TMA paged 路径（理论上零 overhead）。但：
1. 非 128 对齐的 node boundary 导致 ~70% K-blocks 需要 scratch page 组装
2. Python 端 scratch 组装开销远超 kernel 收益
3. 需要 GPU scatter kernel（额外工程量）来消除该开销

详见 `hopper/TREE_FWD_GATHER_DESIGN.md` 的方案对比。

---

## 5. Wheel 文件

| Wheel | 路径 | 说明 |
|-------|------|------|
| 原始 (有精度偏差) | `/mnt/hisys-data/yhuai/slime-trainer/wheels/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl` | 旧 tree kernel，forward 有 1 ULP 偏差 |
| 修复 (bitwise 正确) | `/mnt/hisys-data/yhuai/slime-trainer/wheels/flash_attn_3-3.0.0-tree-gather-fix-20260410.whl` | paged gather，forward bitwise match varlen |

安装修复 wheel:
```bash
pip install /mnt/hisys-data/yhuai/slime-trainer/wheels/flash_attn_3-3.0.0-tree-gather-fix-20260410.whl --force-reinstall
```

回退到原始 wheel:
```bash
pip install /mnt/hisys-data/yhuai/slime-trainer/wheels/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl --force-reinstall
```

---

## 6. 下游评估建议

### 6.1 精度评估

在 slime-trainer tree benchmark 上分别用两个 wheel 跑，对比 `[3-WAY real model Q/K/V]` 的 `MAX_DIFF tree-vs-varlen`：

```bash
# 修复 wheel
pip install .../flash_attn_3-3.0.0-tree-gather-fix-20260410.whl --force-reinstall
# 跑 benchmark（参考 CLUSTER_SUBMIT_GUIDE.md Step 2-4）
# 预期: MAX_DIFF tree-vs-varlen ≈ 0.0 (bitwise)

# 原始 wheel
pip install .../flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl --force-reinstall
# 预期: MAX_DIFF tree-vs-varlen ≈ 5e-2
```

### 6.2 Log Prob 评估

对比两个 wheel 下 `[log_probs_out mode=tree]` 的 `mean` 和 `max`:
- 原始 wheel: `mean ≈ -9.78` (异常偏低), 可能触发 NaN
- 修复 wheel: `mean ≈ -0.6 ~ -1.5` (正常范围)

### 6.3 训练稳定性评估

用修复 wheel 跑完整 6-step rollout-replay benchmark:
- 预期: `[ray-job] final_status=SUCCEEDED`，无 NaN
- 如果仍 NaN → 问题不是 forward 精度（可能是 GQA + PACKGQA build flag 问题，参见 `BUG_REPORT_GQA_SINGLE_NODE.md`）

### 6.4 性能评估

用修复 wheel 测 tree benchmark 的 step time:
- 预期: forward 延迟增加 ~30-50% (对比原始 wheel)
- Backward 不变
- 总训练 step 增加 ~15-25% (取决于 forward 在总 step 中的占比)

---

## 7. Backward 说明

Backward kernel **不受本次修复影响**，仍使用旧的 forest-physical 迭代 + TreeMask。

Backward 有相同量级的 fp32 非结合性噪声（dQ/dK/dV 各 ~1 ULP），但：
1. 梯度噪声 << mini-batch SGD 随机性
2. slime 的 NaN 是 forward 输出经 28 层放大后触发的，不是 backward 梯度问题
3. 现有 backward 测试全部 pass (5e-3 atol)

如果修复 forward 后训练仍不稳定，可以考虑把 backward 也走 paged gather 路径（改动类似，但 dK/dV 的跨 leaf 累加更复杂，详见 `hopper/TREE_FWD_GATHER_DESIGN.md`）。

---

## 8. 后续优化方向

1. **GPU scatter kernel**: 用 CUDA kernel 替代 Python 端 scratch page 组装，消除 TMA paged (page_size=128) 路径的 Python overhead
2. **Kernel-side logical K-block gather**: 在 mainloop producer 中实现 multi-run TMA/cp.async 混合加载，彻底避免 prefix 计算重复
3. **Backward paged gather**: 对 dQ 走 gather 路径（和 forward 对称），消除 backward 的 fp32 噪声

这些优化保留在 `hopper/TREE_FWD_GATHER_DESIGN.md` 中，不影响当前修复的正确性。
