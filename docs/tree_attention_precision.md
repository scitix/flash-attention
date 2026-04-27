# Tree Attention 精度问题与修复

相关文档：[设计](tree_attention_design.md) ｜ [性能与优化](tree_attention_perf.md)

本文档汇总 tree attention 实现过程中遇到的所有重要精度 bug、它们的根因、修复方案，
以及对应的回归测试 fixture。每个 bug 都对应代码仓库里一个具体的 commit。

---

## 1. Forward 第二叶子 1-ULP 偏差（gather 修复）

> Fix commit: `160625cd` "fix: tree attention forward precision — varlen+paged KV gather for bitwise match"
> 回归测试：`pytest hopper/test_flash_attn_tree.py -m downstream_regression`
> 关键 fixture：`qwen3_1p7b_layer1_abmin_tree`（来自 slime-trainer Qwen3-1.7B 真实 dump）

### 症状

`flash_attn_tree_func` 的 bf16 输出和等价的 `flash_attn_varlen_func` 在含**不等长
sibling leaf** 的 tree（如 slime-trainer 前缀共享 trie）上，对**第二个叶子**有
≤ 1 bf16 ULP 的系统性偏差：

- Layer 1 attention output `max_abs_diff ≈ 3.906e-3`（即 1 个 bf16 ULP）
- 经 28 层 Qwen3-1.7B 放大后，end-to-end log_prob `max_abs_diff ≈ 0.6`，`cos_sim ≈ 0.9994`
- 共享前缀（root 节点）位置 bitwise 相等
- 第一个叶子位置 bitwise 相等
- 仅第二个（及后续）叶子位置出错——这些叶子的 `node_ranges` 含**非连续**区间
  （`[0, prefix] + [leaf_start, leaf_end]`，中间被 sibling leaf 的 token 占用）

不受影响的场景：等长 sibling leaf（pure forest）、单节点 tree、backward。

### 典型拓扑

slime-trainer 的 abmin 拓扑（Qwen3-1.7B 真实样本，已固化为 fixture）：

```
cu_node_lens = [0, 727, 3548, 12288]
node_parent  = [-1, 0, 0]               # 两叶子共享 root

node_ranges[0] = [[0, 727]]                       # 共享前缀
node_ranges[1] = [[0, 3548]]                      # 第一叶子：[shared] + [self]，连续
node_ranges[2] = [[0, 727], [3548, 12288]]        # 第二叶子：[shared] + [self]，DISJOINT
```

K-block 27 = `[3456, 3584)` 跨越 leaf-1 / leaf-2 边界。对 leaf-2 的所有 q-block，
`block_mask[q_row, 27] == 1`（partial block），需要 element-level mask。这正是出问题的 block。

### 根因：fp32 online softmax 在不同 K-block 划分下的累积误差

**这不是 mask 漏写**——验证：把 leaf 1 的 K/V 替换为 100x 噪声后，leaf 2 的输出
**bitwise 不变**。`tree_mask.h::apply()` 的 element-level mask 完全正确。

真正原因：FlashAttention 的 online softmax 在每个 K-block 更新 `row_max` / `row_sum`
并 rescale 输出累加器 `O *= exp(m_old - m_new)`。Tree 和 varlen 处理**同一组**可见
K 位置，但**划分到 K-block 的方式不同**：

```
varlen layout for leaf2:    [prefix(727) | leaf2(8740)] 共 9467 tokens 连续
  K-block 5 = [640, 768)   = 87 prefix-tail + 41 leaf2-head    ← 128 个真实 score

tree forest layout:         [prefix(727) | leaf1(2821) | leaf2(8740)] 共 12288 tokens
  K-block 5  = [640, 768)  = 87 prefix-tail + 41 leaf1-head    ← 41 个被 mask 为 -inf
  K-block 27 = [3456, 3584) = 92 leaf1-tail + 36 leaf2-head    ← 仅 36 个贡献
```

误差通过三种机制叠加：

1. **`row_max` 轨迹分歧**（主导）：varlen 的 K-block 5 看到 41 个 leaf2 score，可能
   把 `m_new` 抬高到 tree（只看到 87 个 prefix score）以上。不同 `m_new` →
   不同 rescale 因子 → O 上的**乘性 fp32 误差**。
2. **`row_sum` 轨迹分歧**：tree 的 K-block 5 累加 87 个 exp 值，varlen 累加 128 个。
   leaf-2 的 41 个贡献在 tree 中"延迟"到了 K-block 27。精确算术下最终一致，但 fp32
   舍入路径不同。
3. **PV 累加顺序差异**：leaf-2 的首批 token 在 online softmax 序列中的不同时刻贡献到 O。

精确算术下三者收敛；fp32 下每步 ≤0.5 ULP 的舍入在 ~74 次 K-block 迭代中累积出
~6e-6 的 fp32 偏差。这远低于 bf16 ULP（7.8e-3），但小部分元素恰好落在 bf16 量化边界
上 → 1 ULP = 3.906e-3 的 bf16 差。28 层放大后到达 0.6 的 log_prob 差。

### 修复原则

让 tree 的 K-block **内容**与 varlen 完全一致（不只是边界对齐）。需要从
forest 的非连续位置 **gather** K/V 进 varlen 看到的同一份逻辑 K-block 布局，
让 online softmax 的 `row_max` / `row_sum` / O 走完全相同的 fp32 计算路径。

### 已实现/已评估的方案

所有方案在 abmin dump（H=8, H_kv=4, D=128, prefix=727, leaf1=2821, leaf2=8740）上验证。
Benchmark：H=16, H_kv=16, D=128, 8 branches, H100。Ratio = `varlen_time / tree_time`（>1 表示 tree 更快）。

| 方案 | 正确性 | 65k/50% | 131k/50% | Prefix 复制 | 瓶颈 |
|------|-------|---------|----------|------------|------|
| 老 tree kernel | 1-ULP 差 | 1.11x | 1.12x | 无 | — |
| 1. Python gather + varlen | ✅ bitwise | 0.72x | 0.88x | 有（Kx）| prefix 复制 + cp.async |
| **2. cp.async paged (page_size=1)** | ✅ bitwise | 0.72x | 0.88x | **无** | cp.async 带宽 |
| 3. TMA + Python scratch | ✅ bitwise | 0.19x | 0.34x | 无 | Python 循环 |
| 4. TMA + `index_select` | ✅ bitwise | 0.37x | 0.59x | 无 | `torch.cat` 分配 |
| 5. TMA + prealloc buffer | ✅ bitwise | 0.40x | 0.60x | 无 | forest copy 到 TMA buffer |

**已落地的方案 = 2（cp.async paged，page_size=1）**：每个可见 K 位置作为一"页"，
page_table 把逻辑位置映射到 forest row。bitwise 正确、零 prefix 复制。

**关键发现**：所有 TMA 方案（3–5）都比 cp.async 慢，尽管 TMA 单 block 带宽是
cp.async 的 ~4x。原因：TMA 需要单一连续张量作 descriptor source，被迫每次把整个
forest 复制到扩展 buffer（~12 MB）。这次 O(S) memcpy 抵消了 TMA 的带宽优势。
cp.async 通过 page_table 直接读原始 forest K 张量，零拷贝。

### 必需的 kernel 修复（让 varlen + paged KV 组合可用）

之前 FA3 显式禁止 varlen + paged 组合，下面这些是**通用**的 varlen+paged 修复，并非 tree 专属：

| 文件 | 修改 | 原 issue |
|------|------|---------|
| `flash_api_stable.cpp` | 移除 `!paged_KV` 断言；paged 段内设置 `k/v_batch_stride` | varlen+paged 被显式拦；paged 时 batch_stride 没设 |
| `flash_fwd_launch_template.h` | `stride_K/V` 第 4 维：`(!is_varlen_k \|\| page_table) ? batch_stride : 0` | varlen+paged 时 page stride 为 0，导致所有 page 读同一地址 |
| `seqlen.h` | `offset_k = paged_kv ? leftpad_k : cu_seqlens_k[bidb] + leftpad_k` | TMA 张量已被 `cu_seqlens_k` 偏移，paged 又用 page_table 寻址 → 双偏移 |
| `flash_fwd_kernel_sm90.h` | 把 `paged_kv` 标志透传给 `SeqlenInfoQKNewK` | 让 `seqlen.h` 拿到该标志 |

### 后续可探索的优化方向

1. **CUDA scatter kernel**：自定义 kernel 只把 scratch 页写入预分配 buffer，forest 页
   留在原张量。需要 TMA descriptor 同时覆盖原始 + scratch 内存——单 descriptor 不可行。
2. **双 descriptor**：两个 TMA descriptor（forest + scratch），kernel 按 K-block 选择。
   需 kernel 侧改 TMA copy 调用。
3. **In-place forest layout**：让 forest 的 node 边界对齐 kBlockN，彻底消除 scratch 页。
   需上游（slime-trainer）配合。

---

## 2. Backward dQ 放大（contiguous bm==2 区间修复）

> Fix commit: `7aa79dd` "fix: tree bwd dq amplification — strictly contiguous bm==2 range"
> 回归 fixture：`slime_pathological_mb_trie19`（slime-trainer micro-batch 19，70 KB，NFS 上）

### 症状

某些 trie 拓扑（slime-trainer 训练实测）触发 `dq` 异常巨大值（最终在 grad-norm 中
出现 Inf）。问题只在某些 micro-batch 出现，与 trie 形状强相关（mb19 是 trigger）。

### 根因

backward 的三阶段循环依赖一个预计算的 "**全 bm==2** 的 m_block 连续区间"——Phase 2
中 `current_bm=2` 假设保证 `tree_mask_fn` 恒为 no-op。原实现的区间计算允许内部夹
单个非 bm==2 的 block，假设那个 block 走 lambda 兜底；但 `store_dq` 的三阶段
`bm==2 bulk` 依赖严格连续性，会跳过 `block_mask` 全局读，于是夹在中间的
非 bm==2 block 的 dq 没被正确 mask，导致放大。

### 修复

`compute_n_block_m_range` 改为生成**严格连续**的 bm==2 区间——只把"从首个 bm==2 开始
直到下一个非 bm==2"的连续段计入。任何内部断点立即终止区间，让 Phase 2 只覆盖
真正全 no-op 的部分。

---

## 3. PackGQA + GQA tree 越界

> Fix commit: `9bfb58c` "fix: add PackGQA build guard for tree attention with GQA/MQA"

### 症状

GQA / MQA 配置下，PackGQA 把多个 Q head 打包到同一行，但 `block_mask` /
`q_block_n_range` 还按未 pack 的 sequence 维度生成 → kernel 越界读。

### 修复

- Python 侧：检测 GQA 时把 `block_mask` 和 `q_block_n_range` 沿 m 维 `repeat_interleave`
  到 packed 空间。
- Kernel 侧：`to_seq_pos()` 把 packed row 转回 sequence position，再去查 tree mask。
- Build 侧：GQA 路径必须启用 `PACKGQA`（不能 `FLASH_ATTENTION_DISABLE_PACKGQA=TRUE`）。

---

## 4. S ≥ 512 kernel 挂起 + ClusterM=2 死锁

> Fix commit: 由 `a0c2fb6` 一起带入

`S ≥ 512` 的 tree fwd 会挂在 cross-CTA barrier。根因：cluster 内两个 CTA 的
`block_mask` 值通常不同（不同 q_block 看到不同的可见性），导致一个 CTA 走
fast-path、另一个走 mask-path，cross-CTA barrier 互等死锁。

修复：tree 路径强制 `ClusterM=1` + `SingleTileScheduler`。非 tree 路径不受影响。

---

## 5. wide_fanout 精度异常（fully-visible 判定）

> Fix commit: 早期已合入

宽出度 forest 下，原来的 `block_mask=2` (fully-visible) 判定用了"任一节点可见"逻辑。
当 q-block 跨 node 边界时，每个节点的可见集可能不同，单节点可见不代表全部 q 都可见
该 K-block，会漏 mask。

修复：fully-visible 的判定改为**所有节点可见集的交集**——只有所有 q 节点都把整个
K-block 标可见，才能跳过 element-level mask。

---

## 上游消费者侧的两个常见陷阱

slime-trainer 排查上面 §1 的 1-ULP bug 时先发现并修复了两个**消费者侧**的 bug，
它们曾掩盖真正的 kernel 问题。新接入 tree attention 的下游需要警惕：

### Trie 节点打包顺序

`_compress_trie` 按 DFS-by-token 顺序生成 `trie.nodes`，但下游 `cu_node_lens`
累加器隐式假设遍历顺序匹配物理 `start_idx` 顺序。两个叶子按不同 trie 顺序插入
（abmin: `[A, B]`，baba: `[B, A]`），两个顺序就发散，flat packed tensor 的 node
内容不再匹配 `cu_node_lens`。**修复**：在 `_compress_trie` 末尾按 `start_idx` 排序
`trie.nodes`。

### Tree-aware RoPE position id

Megatron 的 `RotaryEmbedding.forward(max_seq_len)` 返回 `freqs[0..max_seq_len)`，
下游 `_apply_rotary_pos_emb_bshd(t, freqs)` 用物理行号 `i` 索引 `freqs[i]`。
对 tree-packed 输入，第二叶子里物理行 `i` 不对应预期的 `tree_position_ids[i]`，
RoPE 就在错误角度上施加。**修复**：包装 `RotaryEmbedding.forward`，tree 路径下
gather `freqs[tree_position_ids]`。

只有先修这两个上游消费者 bug，pre-kernel 输入（q, k, v）才会在 tree 与 varlen 之间
bitwise 一致，剩余的输出差异才能被识别为纯 kernel 侧问题。

---

## Downstream Fixture 注册表

所有 downstream regression fixture 在 `hopper/tree_test_utils.py::DOWNSTREAM_FIXTURE_INDEX`
里登记，1:1 对应一条 `DownstreamFixture` 记录，**source of truth 是代码而非本文档**。

### 仓内 fixture（小，无条件加载）

| Key | Path | 关联 bug → fix |
|-----|------|----------------|
| `slime_mixed_leaf_topologies` | `hopper/test_data_mixed_leaf_lens.pt` | abmin/abab/baba 拓扑 → §1（`160625cd`）|
| `qwen3_1p7b_layer1_abmin_tree` | `hopper/upstream_repro/dumps/tree_fa3_abmin_layer1.pt` | §1 主 fixture（`160625cd`）|
| `qwen3_1p7b_layer1_varlen_bb` | `hopper/upstream_repro/dumps/varlen_bb_layer1.pt` | §1 paired baseline（B 单独 varlen）|
| `qwen3_1p7b_layer1_varlen_ab_packed` | `hopper/upstream_repro/dumps/varlen_ab_packed_layer1.pt` | §1 paired baseline（A+B packed varlen）|

`hopper/upstream_repro/dumps/` 已 gitignore，文件不在仓内，缺失时测试 `pytest.skip`。
首次 setup 时从下游侧（slime-trainer 的诊断 hook）拷贝过来即可。

### 外部 fixture（NFS only）

`/mnt/hisys-data/yhuai/slime-trainer/bug_repro_fa3_tree/` 下还有更大的捕获，
当前仅 `slime_pathological_mb_trie19.pt` 接入测试（§2 fixture）。

### 新增 regression 流程

1. `.pt` 提交到 `hopper/test_data/`（或在 NFS 上记录路径）
2. 在 `DOWNSTREAM_FIXTURE_INDEX` 加 `DownstreamFixture` 记录（含 `provenance` 和 `fix_commit`）
3. 在本文档加一行
4. 在 `test_flash_attn_tree.py` 写 loader 测试，加 `@pytest.mark.downstream_regression`

### Fixture 何时刷新

仅当 kernel 输出契约**故意**改变时（例如新的精度修复预期改变 bitwise 输出）。流程：
重跑下游捕获 hook → `md5sum` 确认与旧 fixture 不同 → 更新 `fix_commit` 与 provenance →
新 fixture + registry + 文档同一个 atomic commit。
