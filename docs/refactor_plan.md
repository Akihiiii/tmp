# StructComp 改造计划（v1）

目标：把当前"四合一"实现收敛成可判定、可发表的版本，核心 claim = **聚类稳定性作为训练-free 的分配可靠性校准**，跨层路由降为支撑机制；同时解决多启动 GMM 的 index-time 效率硬伤。

改造分 P0/P1/P2 三级，按"判死实验"优先级排序。每项给出：文件、函数、改动、验收。

---

## 判死逻辑（先读，改造围绕它）

- **实验 A**（baseline）：final-only 路由 + 单次 GMM + pmax 聚合
- **实验 C**（核心 claim）：cross-layer 路由 + 多启动 + 稳定性置信度（p̃ = p·s）
- **判死 1**：C 相对 A 的 NDCG@5 提升必须 > 1~2（ViDoRe V2 上）。达不到 → 稳定性故事不成立，转纯跨层合并路线（V2）。
- **判死 2**：索引耗时。T=5 若超过 T=1 的 3× 且 NDCG 无增益 → 必须降 T / 上 warm-start。**耗时必须被测量并被写进证据**（IR venue 卖点）。

---

## P0 — 决定性试点（先做，改完就能跑 A/B/C/D）

### 0.1 Retriever 加耗时与存储统计 — `hica/retrievers/cross_layer_retriever.py`

改动：`forward_passages()`（现 339-420 行）
- 用 `time.perf_counter()` 包住：(a) 模型 forward（特征提取）、(b) `pooler.pool_embeddings`（压缩）
- 累计 `total_compress_time_s`、`num_pages`、`num_tokens`
- 计算 `compress_time_per_page_ms`、`compressed_storage_bytes = K × dim × dtype_bytes`
- 写入 `last_compression_summary` 与 stats，供脚本落 JSON
- 新增私有方法 `_format_compression_timing(...)`（可选，简单即可）

验收：`retriever.get_last_compression_summary()` 返回含 `compress_time_per_page_ms`、`compressed_storage_bytes`。

### 0.2 顶层消融开关 — `colpali_engine/compression/token_pooling/cross_layer_token_pooling.py`

改动：`CrossLayerTokenPooler.__init__()`（现 48-109 行）加两个参数：
```python
routing_features: str = "cross_layer",   # "final_only" | "cross_layer"
confidence_mode: str = "full",           # "pmax" | "p" | "p_s" | "full"
```
- `routing_features="final_only"` → 在 `_pool_single_page` 里把 `middle_layer=None` 且 `use_position=False`（现有代码已支持 None 路径，只需透传）
- `confidence_mode` 映射到 (α, β, γ)：
  - `pmax` → (1, 0, 0)
  - `p` → (1, 1, 0)   （p·s）
  - `p_s` → 保留，与上面区分：`p` 只乘 stability
  - `full` → (1, 1, 1)
  - 注意命名别混淆：论文里 C = stability 版 = `p` 模式（α=1,β=1,γ=0）

验收：同一 pooler 实例切 `routing_features` / `confidence_mode` 能产出不同结果，且 `final_only+pmax` 退化为单层 GMM+pmax。

### 0.3 试点脚本加四组对比 + 耗时落盘 — `scripts/eval/run_cross_layer.py`

改动：
- 新增 CLI 参数：`--routing-features`、`--confidence-mode`（透传 0.2）
- 新增 `--ablation-sweep` 开关：一次顺序跑四组并打印对比表
  ```text
  A  final_only + single GMM + pmax     (num_starts=1, routing=final_only, mode=pmax)
  B  cross_layer + single GMM + pmax    (num_starts=1, routing=cross_layer, mode=pmax)
  C  cross_layer + multi-start + p·s    (num_starts=5, routing=cross_layer, mode=p)
  D  cross_layer + multi-start + full   (num_starts=5, routing=cross_layer, mode=full)
  ```
- JSON payload 里追加每个 config 的 `compress_time_per_page_ms`、`compressed_storage_bytes`（来自 0.1）
- 新增 `--num-starts` 已存在，确认能传 `1`

验收：`python scripts/eval/run_cross_layer.py --ablation-sweep --dataset-names <2-3个> ...` 一次输出 4 行 NDCG@5 + 每页耗时列。

### 0.4 Warm-start 多启动（可选加速，先测再决定） — `colpali_engine/compression/token_pooling/multi_start_gmm.py`

⚠️ 语义警告：warm-start 使后续 run 不再独立初始化，稳定性信号从"对初始化鲁棒"退化为"对 EM 局部收敛鲁棒"。**论文正稿必须用独立 run 版本**；warm-start 只作为生产加速 / 效率消融。

改动：`MultiStartGMMClusterer.__init__` 加 `warm_start: bool = False`
- `False`（默认，论文语义）：现状不动
- `True`：run 0 正常 k-means 初始化；run t>0 用前一 run 的 `means_/weights_/covariances_` 经 `means_init` + sklearn `warm_start=True` 续跑

验收：新增单测——`warm_start=True` 时结果与 `False` 时同 run 数结果一致（少迭代但同收敛域）；`num_starts=1` 时两者完全一致。

### 0.5 并行压缩 — `cross_layer_token_pooling.py`

改动：`_pool_embeddings_impl()`（现 111-143 行）对齐 baseline `GMMCosineSoftTokenPooler`（gmm_cosine_soft_token_pooling.py:96-100）：`num_workers>1` 时用 `ThreadPoolExecutor`。GMM 是 numpy CPU 计算，线程并行有效。

验收：`num_workers=4` 与 `num_workers=1` 输出一致（逐页结果相等），耗时下降。

---

## P1 — 机制正确性与消融

### 1.1 位置编码归一化，修正 λ_p 语义 — `colpali_engine/compression/token_pooling/cross_layer_routing.py`

问题：`build_routing_features` 拼接后整体 L2 归一化是**均匀缩放**，块间范数比 = `λx : λs : λp·‖pos_enc‖`。`pos_enc`（正弦编码）范数未知 → λ_p 实际权重不可解释。

改动：`_sinusoidal_encode` 返回前 `F.normalize(encoding, dim=-1)`，使块间权重精确 = (λx, λs, λp)。

验收：现有测试 `test_cross_layer_modules.py` 中"routing features normalized"断言仍通过；新增单测断言三块贡献的范数比 = λ 比。

### 1.2 中间层投影消融 — `cross_layer_retriever.py`

问题：中间层用 `embedding_proj_layer`（最终层投影器）映射，是否合理未知。

改动：`forward_passages` 加 `middle_projection: str = "shared"`（`shared` 现状 | `none` 中间层直接 L2 归一化不投影）。注意中间层 hidden 维度可能 ≠ 320，`none` 需要与最终层维度对齐（报错或降维），先实现 `shared` 即可，`none` 标注 TODO。

验收：`shared` 与现状输出一致（回归）。

### 1.3 路由空间降维选项（高维 GMM 病态防护，P2 备用） — `cross_layer_routing.py` + pooler

说明：路由空间 ~704 维、K=128、每页样本 ~1280，diag-cov GMM 统计上欠定。若 0.x 试点暴露 GMM 不收敛/空簇率高，再启用：
- `CrossLayerTokenPooler` 加 `routing_projection: Optional[int] = None`（如 128）
- sklearn `PCA` 拟合在归一化路由特征 → GMM 在低维空间拟合 → 中心 `inverse_transform` 回原空间做 cosine-soft 分配

验收：`routing_projection=128` 与 `None` 结果可比，空簇率下降或耗时下降。**此项暂缓，先看 P0 数据。**

---

## P2 — 诊断证据（支撑核心 claim 的关键图）

### 2.1 稳定性 × 命中 token 相关性 — 新文件 `scripts/analysis/stability_hit_analysis.py`

目的：证明"稳定性是 token 检索证据可靠性的代理"。
- 加载 DocVQA/InfoVQA 类数据（`vidorev1` 或 `visrag_ret_test`）
- 对每条 query 用**未压缩** token 算 query-page MaxSim，取每个 query token 的 argmax 命中视觉 token = hit set
- 对每页跑 multi-start GMM，收集每 token 的 `s_i`（在 `_pool_single_page` 返回 stats 时保留 `stability` 数组，现已具备）
- 输出：hit vs non-hit 的稳定性分布（均值、t 检验、直方图/箱线图）；按稳定性分桶的 hit 率曲线

改动配套：`cross_layer_token_pooling.py` 的 stats 需暴露 per-token `stability`（现已存 `clustering_result.stability`，加进 stats 即可）。

验收：能产出 hit/non-hit 稳定性对比图 + 数字；若 hit 组稳定性显著更高，核心 claim 有了直接证据。

### 2.2 索引/查询端到端延迟（可选 stretch）— 复用小脚本

目的：WSDM/SIGIR 部署叙事。
- 用同一 retriever 对固定语料测：索引构建总时长、存储 bytes、查询延迟/query，对比无压缩 ColQwen3。
- 可作为 `scripts/eval/run_cross_layer.py` 加 `--benchmark-only` 开关。

---

## 文件改动清单

| 文件 | 改动 | 优先级 |
|---|---|---|
| `hica/retrievers/cross_layer_retriever.py` | 耗时/存储统计、`middle_projection` | P0 |
| `colpali_engine/compression/token_pooling/cross_layer_token_pooling.py` | `routing_features`/`confidence_mode` 开关、并行、stats 暴露 stability | P0/P2 |
| `colpali_engine/compression/token_pooling/multi_start_gmm.py` | `warm_start` 选项 | P0 |
| `colpali_engine/compression/token_pooling/cross_layer_routing.py` | 位置编码归一化、（可选）降维 | P1 |
| `scripts/eval/run_cross_layer.py` | `--routing-features`/`--confidence-mode`/`--ablation-sweep`、耗时落盘 | P0 |
| `scripts/analysis/stability_hit_analysis.py` | 新文件，稳定性×命中诊断 | P2 |
| `test_cross_layer_modules.py` 等 | 新增单测（见各项验收） | P0/P1 |

## 验收总纲

1. 现有 4 个测试脚本全部通过（test_cross_layer_modules / test_model_multilayer / test_multilayer_via_retriever / test_retriever_basic）
2. `--ablation-sweep` 在 2-3 个 ViDoRe V2 子集一次产出 A/B/C/D 的 NDCG@5 + 每页压缩耗时
3. JSON 结果含 `compress_time_per_page_ms`、`compressed_storage_bytes`
4. 判死 1/2 有明确数字可判

## 建议执行顺序

1. P0.1 → P0.3（先有耗时与四组对比能力）
2. 立刻跑 A/B/C/D（2-3 数据集，K=128）→ 判死 1
3. 看耗时 → 判死 2（必要时 P0.4 warm-start / 降 T）
4. P0.5 并行、P1.1 位置归一化（低风险顺手改）
5. 若方向成立 → P2.1 稳定性×命中诊断
