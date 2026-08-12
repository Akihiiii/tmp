# Training-Free Cross-Layer Compression 实现方案评估

## 一、方案概述

### 核心思想
将 HiCA 的 Hit-Guided LoRA 训练替换为无需训练的跨层结构路由：
1. **Cross-Layer Routing**: 用冻结模型的中间层结构信息替代 LoRA 学习
2. **Multi-start Stability**: 用多次聚类一致性替代训练得到的置信度校准

### 与 HiCA 的对比

| 组件 | HiCA | Training-Free 方案 |
|------|------|-------------------|
| 聚类特征 | 最终层 + LoRA 微调 | 中间层结构 + 最终层语义 |
| 置信度来源 | Hit-Guided 训练 | 多次聚类一致性 |
| 参数更新 | 需要 LoRA 训练 | 完全冻结，无需训练 |
| 兼容性 | 修改检索空间 | 保持原始 MaxSim |

---

## 二、代码架构分析

### 2.1 当前实现结构

```
数据流：
Image -> ColQwen3.forward() -> last_hidden_state -> custom_text_proj -> L2 norm
    -> GMMCosineSoftTokenPooler.pool_embeddings() -> GMM fit -> soft assignment
    -> pmax weighted aggregation -> compressed tokens
```

### 2.2 关键代码位置

| 组件 | 文件路径 | 需要修改 |
|------|---------|---------|
| **模型 Forward** | `colpali_engine/models/qwen3/colqwen3/modeling_colqwen3.py:75-93` | ✅ 需要修改 |
| **特征提取** | `hica/retrievers/colqwen_gmm_retriever.py:127-141` | ✅ 需要修改 |
| **GMM 聚类** | `colpali_engine/compression/token_pooling/gmm_cosine_soft_token_pooling.py` | ✅ 需要扩展 |
| **文档检索** | `hica/retrievers/colqwen_gmm_retriever.py:266-305` | ✅ 需要修改 |

### 2.3 当前实现的限制

**ColQwen3.forward() 的问题**：
```python
# 当前代码（第75-80行）
kwargs.pop("output_hidden_states", None)  # 丢弃参数
last_hidden_states = (
    super()
    .forward(*args, **kwargs, output_hidden_states=True, return_dict=True)
    .last_hidden_state  # 只提取最后一层
)
```

虽然内部设置了 `output_hidden_states=True`，但**只使用了 `last_hidden_state`**，中间层的 hidden states 完全被丢弃。

---

## 三、实现方案设计

### 3.1 整体架构

```
Training-Free Cross-Layer Compression Pipeline:

┌─────────────────────────────────────────────────────────────┐
│ Step 1: Multi-Layer Feature Extraction (Modified Model)     │
│                                                             │
│  Image -> ColQwen3.forward() -> {hidden_states[ℓ...L]}    │
│                                    ↓                         │
│                         {S = hidden_states[ℓ],              │
│                          X = hidden_states[L]}              │
│                                    ↓                         │
│                    Apply custom_text_proj to each           │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 2: Hybrid Routing Space Construction                   │
│                                                             │
│  For each token i:                                          │
│    r_i = [λ_x * x̂_i; λ_s * ŝ_i; λ_p * φ(u_i, v_i)]       │
│                                                             │
│  其中：                                                      │
│  - x̂_i: 最终层检索特征（归一化）                           │
│  - ŝ_i: 中间层结构特征（归一化）                           │
│  - φ(u_i, v_i): 2D 位置编码                                 │
│  - λ_x, λ_s, λ_p: 固定超参数                                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 3: Multi-start GMM Clustering                          │
│                                                             │
│  For t = 1 to T:                                            │
│    C^(t) = GMM({r_i}, K) with random init t                │
│    A^(t) = soft_assignment(r_i, C^(t), τ)                  │
│    h^(t) = argmax(A^(t))                                    │
│                                                             │
│  Align clusters via Hungarian matching                      │
│  Compute stability: s_i = (1/T) Σ 𝟙[h_i^(t) = h̄_i]        │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 4: Self-Consistent Confidence                          │
│                                                             │
│  p̃_i = p_i^α · s_i^β · m_i^γ                               │
│                                                             │
│  其中：                                                      │
│  - p_i = max_k a_ik (assignment confidence)                │
│  - s_i = clustering stability                              │
│  - m_i = a_i,(1) - a_i,(2) (routing margin)                │
│  - α, β, γ: 固定超参数                                      │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 5: Retrieval-Space Aggregation                         │
│                                                             │
│  在检索空间聚合最终层特征：                                  │
│                                                             │
│  z_k = L2Norm( Σ_{i:h_i=k} p̃_i · x_i / Σ p̃_i )          │
│                                                             │
│  注意：聚合的是最终层的 x_i，而不是路由空间的 r_i            │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 需要实现的核心模块

#### 模块 1: MultiLayerColQwen3 (模型修改)

**文件**: `colpali_engine/models/qwen3/colqwen3/modeling_colqwen3.py`

**修改内容**:
```python
def forward(self, *args, output_layers: List[int] = None, **kwargs):
    """
    Args:
        output_layers: 指定要输出的层索引列表
                      None 表示只输出最后一层（保持向后兼容）
                      [-1, 15] 表示输出最后一层和第15层
    """
    if output_layers is None:
        # 保持原有行为，只输出最后一层
        return self._forward_single_layer(*args, **kwargs)

    # 多层输出模式
    outputs = super().forward(
        *args,
        **kwargs,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True
    )

    hidden_states = outputs.hidden_states  # Tuple of (batch, seq, hidden)

    # 提取指定层
    selected_hidden_states = [hidden_states[i] for i in output_layers]

    # 对每层应用 projection
    projected = [self.custom_text_proj(h) for h in selected_hidden_states]

    # L2 归一化
    normalized = [p / p.norm(dim=-1, keepdim=True) for p in projected]

    # 应用 attention mask
    mask = kwargs["attention_mask"].unsqueeze(-1)
    masked = [n * mask for n in normalized]

    return MultiLayerOutput(
        embeddings=masked,  # List[Tensor]
        layer_indices=output_layers,
    )
```

**数据结构**:
```python
@dataclass
class MultiLayerOutput:
    embeddings: List[torch.Tensor]  # 每层一个 (batch, seq, dim)
    layer_indices: List[int]  # 层索引
```

**修改难度**: ⭐⭐ (中等)
- 需要修改 forward 方法签名
- 需要保持向后兼容（默认行为不变）
- 需要处理多层 projection

---

#### 模块 2: CrossLayerRoutingSpace (路由空间构建)

**文件**: `colpali_engine/compression/token_pooling/cross_layer_routing.py` (新建)

**功能**:
```python
class CrossLayerRoutingSpace:
    """
    构建混合路由空间 r_i = [λ_x * x̂_i; λ_s * ŝ_i; λ_p * φ(u_i, v_i)]
    """

    def __init__(
        self,
        lambda_x: float = 1.0,      # 最终层语义权重
        lambda_s: float = 1.0,      # 中间层结构权重
        lambda_p: float = 0.5,      # 位置编码权重
        position_encoding: str = "sinusoidal",  # 位置编码类型
    ):
        self.lambda_x = lambda_x
        self.lambda_s = lambda_s
        self.lambda_p = lambda_p
        self.position_encoding = position_encoding

    def build_routing_features(
        self,
        final_layer_features: torch.Tensor,    # (N, dim_x)
        middle_layer_features: torch.Tensor,   # (N, dim_s)
        spatial_positions: torch.Tensor,       # (N, 2) - (u, v) coordinates
    ) -> torch.Tensor:
        """
        构建 r_i = [λ_x * x̂_i; λ_s * ŝ_i; λ_p * φ(u_i, v_i)]

        Returns:
            r: (N, dim_x + dim_s + dim_p)
        """
        # 归一化
        x_hat = F.normalize(final_layer_features, dim=-1)
        s_hat = F.normalize(middle_layer_features, dim=-1)

        # 位置编码
        pos_enc = self._encode_positions(spatial_positions)  # (N, dim_p)

        # 加权拼接
        r = torch.cat([
            self.lambda_x * x_hat,
            self.lambda_s * s_hat,
            self.lambda_p * pos_enc,
        ], dim=-1)

        return F.normalize(r, dim=-1)

    def _encode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """
        位置编码：sinusoidal 或 learned

        Args:
            positions: (N, 2) - (u, v) 归一化坐标
        """
        if self.position_encoding == "sinusoidal":
            return self._sinusoidal_encode(positions)
        else:
            raise NotImplementedError
```

**关键问题**:
1. **维度不匹配**: 中间层和最终层可能有不同的 hidden_size
   - 解决方案 1: 各自 projection 到相同维度
   - 解决方案 2: 使用原始维度，PCA 降维
   - 推荐: **方案1** - 对每层单独 projection

2. **位置信息获取**:
   - Qwen3-VL 的 token 位置信息在 `image_grid_thw` 中
   - 需要从 processor 或模型中提取
   - 可能需要修改 processor 返回位置坐标

**修改难度**: ⭐⭐⭐ (中等偏高)
- 需要处理维度对齐
- 需要提取空间位置信息
- 需要选择合适的 λ 参数

---

#### 模块 3: MultiStartGMMClusterer (多次聚类)

**文件**: `colpali_engine/compression/token_pooling/multi_start_gmm.py` (新建)

**功能**:
```python
class MultiStartGMMClusterer:
    """
    多次 GMM 聚类 + 匈牙利匹配 + 稳定性计算
    """

    def __init__(
        self,
        num_starts: int = 5,        # 运行次数 T
        seed_range: Tuple[int, int] = (0, 1000),  # 随机种子范围
    ):
        self.num_starts = num_starts
        self.seed_range = seed_range

    def cluster(
        self,
        features: torch.Tensor,  # (N, D) - 路由空间特征 r_i
        n_clusters: int,
        **gmm_kwargs,
    ) -> MultiStartClusteringResult:
        """
        运行 T 次 GMM，计算路由稳定性

        Returns:
            assignments: List[torch.Tensor] - 每次的硬分配 h^(t)
            soft_probs: List[torch.Tensor] - 每次的软分配 A^(t)
            stability: torch.Tensor - 每个token的稳定性 s_i
            aligned_assignments: torch.Tensor - 对齐后的最终分配
        """
        assignments = []
        soft_probs = []

        # 多次运行 GMM
        for t in range(self.num_starts):
            seed = self.seed_range[0] + t
            hard, soft = self._run_gmm(features, n_clusters, seed, **gmm_kwargs)
            assignments.append(hard)
            soft_probs.append(soft)

        # 匈牙利匹配对齐簇标签
        aligned_assignments = self._align_clusters(assignments)

        # 计算稳定性
        stability = self._compute_stability(aligned_assignments)

        return MultiStartClusteringResult(
            assignments=assignments,
            soft_probs=soft_probs,
            stability=stability,
            final_assignment=aligned_assignments,
        )

    def _align_clusters(
        self,
        assignments: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        使用匈牙利算法对齐不同运行的簇标签

        策略：
        1. 以第一次运行为参考
        2. 对后续每次运行，找到与参考最佳匹配的排列
        3. 应用排列重新标记簇
        """
        from scipy.optimize import linear_sum_assignment

        reference = assignments[0]
        K = reference.max().item() + 1

        aligned = [reference]
        for assign in assignments[1:]:
            # 构建混淆矩阵
            conf_matrix = self._build_confusion_matrix(reference, assign, K)

            # 匈牙利匹配
            row_ind, col_ind = linear_sum_assignment(-conf_matrix)

            # 构建映射
            mapping = {old: new for new, old in zip(row_ind, col_ind)}

            # 应用映射
            aligned_assign = torch.tensor([mapping[c.item()] for c in assign])
            aligned.append(aligned_assign)

        # 返回多数投票结果
        stacked = torch.stack(aligned, dim=0)  # (T, N)
        final = torch.mode(stacked, dim=0).values
        return final

    def _compute_stability(
        self,
        aligned_assignments: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        计算 s_i = (1/T) Σ 𝟙[h_i^(t) = h̄_i]
        """
        stacked = torch.stack(aligned_assignments, dim=0)  # (T, N)
        mode_assignment = torch.mode(stacked, dim=0).values  # (N,)

        stability = (stacked == mode_assignment.unsqueeze(0)).float().mean(dim=0)
        return stability
```

**数据结构**:
```python
@dataclass
class MultiStartClusteringResult:
    assignments: List[torch.Tensor]      # 每次运行的硬分配
    soft_probs: List[torch.Tensor]       # 每次运行的软分配
    stability: torch.Tensor              # (N,) - 每个token的稳定性
    final_assignment: torch.Tensor       # (N,) - 最终分配
```

**修改难度**: ⭐⭐ (中等)
- 匈牙利匹配可使用 scipy
- 需要处理多运行的内存开销
- 需要选择合适的 T 值

---

#### 模块 4: SelfConsistentConfidence (置信度计算)

**文件**: `colpali_engine/compression/token_pooling/confidence.py` (新建)

**功能**:
```python
def compute_self_consistent_confidence(
    soft_probs: List[torch.Tensor],  # 每次运行的软分配 A^(t)
    stability: torch.Tensor,          # 路由稳定性 s_i
    alpha: float = 1.0,               # p_i 的指数
    beta: float = 1.0,                # s_i 的指数
    gamma: float = 1.0,               # margin 的指数
) -> torch.Tensor:
    """
    计算 p̃_i = p_i^α · s_i^β · m_i^γ

    其中：
    - p_i = max_k a_ik (assignment confidence)
    - s_i = clustering stability
    - m_i = a_i,(1) - a_i,(2) (routing margin)
    """
    # 平均软分配
    avg_probs = torch.stack(soft_probs, dim=0).mean(dim=0)  # (N, K)

    # p_i = assignment confidence
    p_i = avg_probs.max(dim=-1).values

    # m_i = routing margin
    top2 = avg_probs.topk(2, dim=-1).values
    m_i = top2[:, 0] - top2[:, 1]

    # 综合置信度
    confidence = (p_i ** alpha) * (stability ** beta) * (m_i ** gamma)

    return confidence
```

**修改难度**: ⭐ (简单)
- 纯计算逻辑
- 无复杂依赖

---

#### 模块 5: CrossLayerTokenPooler (整合压缩器)

**文件**: `colpali_engine/compression/token_pooling/cross_layer_token_pooling.py` (新建)

**功能**:
```python
class CrossLayerTokenPooler(BaseTokenPooler):
    """
    Training-free cross-layer token compression
    """

    def __init__(
        self,
        # Routing space 配置
        lambda_x: float = 1.0,
        lambda_s: float = 1.0,
        lambda_p: float = 0.5,
        position_encoding: str = "sinusoidal",

        # Multi-start GMM 配置
        num_starts: int = 5,

        # Confidence 配置
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,

        # GMM 配置
        soft_temperature: float = 0.2,
        **gmm_kwargs,
    ):
        self.routing_space = CrossLayerRoutingSpace(lambda_x, lambda_s, lambda_p, position_encoding)
        self.clusterer = MultiStartGMMClusterer(num_starts)
        self.confidence_alpha = alpha
        self.confidence_beta = beta
        self.confidence_gamma = gamma
        self.soft_temperature = soft_temperature
        self.gmm_kwargs = gmm_kwargs

    def _pool_embeddings_impl(
        self,
        embeddings: List[Dict[str, torch.Tensor]],  # 修改接口：每页包含多层特征
        n_components: int = 128,
        num_workers: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], List[ClusterMap], List[StatsDict]]:
        """
        embeddings: List of dicts, each dict:
            {
                'final_layer': Tensor (N, dim_x),
                'middle_layer': Tensor (N, dim_s),
                'positions': Tensor (N, 2),
            }
        """
        results = []
        for page_features in embeddings:
            result = self._pool_single_page(page_features, n_components)
            results.append(result)

        pooled = [r[0] for r in results]
        cluster_maps = [r[1] for r in results]
        stats = [r[2] for r in results]

        return pooled, cluster_maps, stats

    def _pool_single_page(
        self,
        features: Dict[str, torch.Tensor],
        n_clusters: int,
    ) -> Tuple[torch.Tensor, ClusterMap, StatsDict]:
        # Step 1: 构建路由空间
        r = self.routing_space.build_routing_features(
            final_layer_features=features['final_layer'],
            middle_layer_features=features['middle_layer'],
            spatial_positions=features['positions'],
        )

        # Step 2: 多次聚类
        clustering_result = self.clusterer.cluster(r, n_clusters, **self.gmm_kwargs)

        # Step 3: 计算置信度
        confidence = compute_self_consistent_confidence(
            soft_probs=clustering_result.soft_probs,
            stability=clustering_result.stability,
            alpha=self.confidence_alpha,
            beta=self.confidence_beta,
            gamma=self.confidence_gamma,
        )

        # Step 4: 在检索空间聚合
        final_features = features['final_layer']
        hard_assign = clustering_result.final_assignment

        pooled = self._aggregate_with_confidence(
            features=final_features,
            assignment=hard_assign,
            confidence=confidence,
            n_clusters=n_clusters,
        )

        # 构建统计信息
        stats = self._build_stats(clustering_result, confidence)

        return pooled, cluster_map, stats

    def _aggregate_with_confidence(
        self,
        features: torch.Tensor,        # (N, dim)
        assignment: torch.Tensor,      # (N,)
        confidence: torch.Tensor,      # (N,)
        n_clusters: int,
    ) -> torch.Tensor:
        """
        z_k = L2Norm( Σ_{i:h_i=k} p̃_i · x_i / Σ p̃_i )
        """
        K = n_clusters

        # One-hot 硬分配
        one_hot = F.one_hot(assignment, num_classes=K).to(features.dtype)

        # 加权
        weighted = one_hot * confidence.unsqueeze(-1)

        # 加权求和
        denom = weighted.sum(dim=0)
        pooled = torch.matmul(weighted.transpose(0, 1), features)

        # 归一化
        non_empty = denom > 0
        pooled[non_empty] = pooled[non_empty] / denom[non_empty].unsqueeze(-1)

        # 空簇处理
        empty = ~non_empty
        if empty.any():
            # 使用最高置信度的 token 填充
            fallback = confidence.argmax()
            pooled[empty] = features[fallback]

        return F.normalize(pooled, dim=-1)
```

**修改难度**: ⭐⭐⭐ (中等偏高)
- 需要整合多个模块
- 需要修改 BaseTokenPooler 接口（或创建新接口）
- 需要处理边缘情况

---

### 3.3 Retriever 集成

**文件**: `hica/retrievers/colqwen_gmm_retriever.py` 或新建 `cross_layer_retriever.py`

**修改内容**:

```python
class CrossLayerRetriever:
    """
    使用 Cross-Layer Compression 的检索器
    """

    def __init__(
        self,
        model_name_or_path: str,
        middle_layer_index: int = 15,  # 使用哪一层作为结构层
        **kwargs,
    ):
        self.model = MultiLayerColQwen3.from_pretrained(model_name_or_path)
        self.pooler = CrossLayerTokenPooler(**kwargs)
        self.middle_layer_index = middle_layer_index

    def forward_passages(self, passages: List[Image.Image], batch_size: int, **kwargs):
        """提取多层特征 + 跨层压缩"""
        for batch_doc in dataloader:
            # 1. 提取多层特征
            model_inputs = self._prepare_model_inputs(batch_doc)
            multi_layer_output = self.model(
                **model_inputs,
                output_layers=[-1, self.middle_layer_index],
            )

            # 2. 提取每页的 token 特征
            page_features_list = self._extract_multi_layer_tokens(
                batch_doc,
                multi_layer_output,
            )

            # 3. 跨层压缩
            pooled_output = self.pooler.pool_embeddings(
                page_features_list,
                n_components=self.compressed_tokens,
            )

            passage_embeddings.extend(pooled_output.pooled_embeddings)

    def _extract_multi_layer_tokens(self, batch_inputs, multi_layer_output):
        """
        提取每页的多层特征 + 位置信息

        Returns:
            List[Dict]: 每页一个 dict，包含：
                - 'final_layer': Tensor (N, dim)
                - 'middle_layer': Tensor (N, dim)
                - 'positions': Tensor (N, 2)
        """
        # 需要从 processor 或模型中提取位置信息
        # Qwen3-VL 的位置信息在 image_grid_thw 中
        ...
```

**关键挑战**:
1. **位置信息提取**:
   - Qwen3-VL 使用动态分辨率，每个页面的 patch 数量不同
   - 需要从 `image_grid_thw` 推算每个 token 的 2D 坐标
   - 可能需要修改 processor

2. **内存管理**:
   - 多层特征 + 多次 GMM 会增加内存开销
   - 需要合理的批处理策略

---

## 四、实现优先级与路线图

### Phase 1: 基础验证 (最小可行版本)

**目标**: 验证 Cross-Layer Routing 是否有效

**实现**:
1. ✅ 修改 `ColQwen3.forward()` 支持多层输出
2. ✅ 实现 `CrossLayerRoutingSpace` (简化版，固定 λ 参数)
3. ✅ 修改 retriever 提取中间层特征
4. ✅ 使用现有 `GMMCosineSoftTokenPooler` 在路由空间聚类
5. ✅ 评估：对比 Final-only vs Cross-layer

**验证实验**:
```bash
# 实验 1: Final-only GMM (baseline)
python scripts/eval/run_vidore2.py \
  --model-name-or-path /path/to/base_colqwen3 \
  --routing-features final_only \
  --compressed-tokens 128

# 实验 2: Middle-only GMM
python scripts/eval/run_vidore2.py \
  --model-name-or-path /path/to/base_colqwen3 \
  --routing-features middle_only \
  --middle-layer-index 15 \
  --compressed-tokens 128

# 实验 3: Cross-layer GMM
python scripts/eval/run_vidore2.py \
  --model-name-or-path /path/to/base_colqwen3 \
  --routing-features cross_layer \
  --middle-layer-index 15 \
  --lambda-x 1.0 --lambda-s 1.0 \
  --compressed-tokens 128
```

**预期成果**:
- 如果 Cross-layer 稳定优于 Final-only，方向成立
- 如果 Middle-only 接近或优于 Final-only，说明结构信息重要

---

### Phase 2: Multi-Start Stability

**目标**: 验证多次聚类一致性是否能替代训练置信度

**实现**:
1. ✅ 实现 `MultiStartGMMClusterer`
2. ✅ 实现匈牙利匹配对齐
3. ✅ 实现稳定性计算
4. ✅ 实现综合置信度 `p̃_i = p_i^α · s_i^β · m_i^γ`
5. ✅ 在检索空间聚合

**验证实验**:
```bash
# 对比不同的置信度策略
for confidence_mode in "p_only" "p_plus_stability" "p_plus_margin" "full"; do
  python scripts/eval/run_vidore2.py \
    --confidence-mode $confidence_mode \
    --num-starts 5 \
    --compressed-tokens 128
done
```

**预期成果**:
- 验证多启动 GMM 是否能提供有意义的置信度
- 找到最优的 α, β, γ 参数

---

### Phase 3: 完整集成 + 系统评估

**目标**: 整合所有模块，系统评估

**实现**:
1. ✅ 实现完整的 `CrossLayerTokenPooler`
2. ✅ 添加位置编码选项
3. ✅ 优化内存和速度
4. ✅ 在多个数据集评估 (ViDoRe V1/V2/V3)
5. ✅ 与 HiCA (训练版本) 对比

**评估矩阵**:
| 方法 | 训练? | ViDoRe V1 | ViDoRe V2 | ViDoRe V3 | 平均 |
|------|-------|-----------|-----------|-----------|------|
| Base ColQwen3 (无压缩) | ❌ | ? | ? | ? | ? |
| Final-only GMM | ❌ | ? | ? | ? | ? |
| HiCA (LoRA 训练) | ✅ | ? | ? | ? | ? |
| Cross-Layer (Ours) | ❌ | ? | ? | ? | ? |

---

## 五、关键技术挑战与解决方案

### 挑战 1: 位置信息提取

**问题**: Qwen3-VL 使用动态分辨率，每个页面的 patch grid 不同

**解决方案**:
```python
def extract_token_positions(image_grid_thw: torch.Tensor) -> torch.Tensor:
    """
    从 image_grid_thw 提取每个 token 的 2D 坐标

    Args:
        image_grid_thw: (batch, 3) - [t, h, w] for each image
                       t: temporal (1 for images)
                       h: height in patches
                       w: width in patches

    Returns:
        positions: List[Tensor] - 每个页面 (N, 2) 归一化坐标
    """
    positions = []
    for thw in image_grid_thw:
        h, w = thw[1].item(), thw[2].item()
        N = h * w

        # 生成网格坐标
        u = torch.arange(h).unsqueeze(1).expand(h, w) / h
        v = torch.arange(w).unsqueeze(0).expand(h, w) / w

        pos = torch.stack([u.flatten(), v.flatten()], dim=1)
        positions.append(pos)

    return positions
```

---

### 挑战 2: 中间层选择

**问题**: 哪一层最适合提取结构信息？

**解决方案**: 实验对比不同层
- 早期层 (low-level features): 层 5, 10
- 中间层 (mid-level features): 层 15, 20
- 后期层 (semantic features): 层 25

建议先从 **层 15** 开始（Qwen3-VL-4B 总共约 28 层）

---

### 挑战 3: 维度对齐

**问题**: 中间层和最终层的维度可能不同

**解决方案**:
- **方案 A**: 对每层单独 projection 到相同维度
  ```python
  self.final_proj = nn.Linear(hidden_size, 320)
  self.middle_proj = nn.Linear(hidden_size, 320)
  ```
  问题：需要加载额外的 projection 权重

- **方案 B**: 使用共享 projection
  ```python
  # 假设两层 hidden_size 相同
  self.shared_proj = nn.Linear(hidden_size, 320)
  ```
  问题：假设可能不成立

- **方案 C** (推荐): 使用模型的现有 projection
  ```python
  # ColQwen3 已经有 custom_text_proj
  # 对每层的 hidden state 应用相同的 projection
  projected = [self.custom_text_proj(h) for h in hidden_states]
  ```
  优点：无需额外参数，利用现有权重

---

### 挑战 4: 计算开销

**问题**: 多层特征 + 多次 GMM 增加计算成本

**解决方案**:
1. **减少 GMM 运行次数**: T=3 可能足够
2. **并行化**: 多页面的 GMM 并行 (已有 ThreadPoolExecutor)
3. **缓存中间层特征**: 如果使用相同的中间层，可以缓存
4. **可选位置编码**: 如果位置编码增益不大，可以省略

---

## 六、代码修改清单

### 需要修改的文件

| 文件 | 修改类型 | 优先级 | 工作量 |
|------|---------|--------|--------|
| `modeling_colqwen3.py` | 修改 forward | 高 | 2h |
| `colqwen_gmm_retriever.py` | 修改特征提取 | 高 | 3h |
| `cross_layer_routing.py` | 新建 | 高 | 4h |
| `multi_start_gmm.py` | 新建 | 中 | 3h |
| `confidence.py` | 新建 | 中 | 1h |
| `cross_layer_token_pooling.py` | 新建 | 高 | 5h |
| `cross_layer_retriever.py` | 新建 | 中 | 4h |

### 需要新增的测试

- [ ] 多层输出测试
- [ ] 路由空间构建测试
- [ ] 匈牙利匹配测试
- [ ] 稳定性计算测试
- [ ] 端到端检索测试

---

## 七、风险与替代方案

### 风险 1: Cross-Layer Routing 增益不明显

**缓解策略**:
- 先用小规模数据验证（Phase 1）
- 如果增益 < 2%，考虑：
  - 增加位置编码权重
  - 尝试不同的中间层
  - 使用更复杂的路由特征（如注意力图）

### 风险 2: Multi-Start GMM 计算成本高

**缓解策略**:
- 使用 T=3 而不是 T=5
- 只对低置信度 token 多次聚类
- 使用 KMeans 代替 GMM（更快）

### 风险 3: 与原始 MaxSim 兼容性问题

**缓解策略**:
- 确保聚合始终在最终层检索空间进行
- 保持输出格式与 HiCA 一致
- 编写兼容性测试

---

## 八、总结与建议

### ✅ 可行性评估

| 方面 | 评估 | 备注 |
|------|------|------|
| **技术可行性** | ⭐⭐⭐⭐ | 架构清晰，模块化程度高 |
| **代码基础** | ⭐⭐⭐⭐ | 现有代码结构支持扩展 |
| **计算开销** | ⭐⭐⭐ | 多层 + 多次GMM，但可控 |
| **实验验证** | ⭐⭐⭐⭐⭐ | 有明确的验证路径 |
| **创新价值** | ⭐⭐⭐⭐⭐ | 完全训练-free，独立贡献 |

### 🎯 实施建议

**推荐路线**: 分阶段实施，快速验证核心假设

1. **Week 1-2**: Phase 1 基础验证
   - 实现多层输出
   - 实现简化版 Cross-Layer Routing
   - 快速验证 Final-only vs Cross-layer

2. **Week 3-4**: Phase 2 Multi-Start Stability
   - 如果 Phase 1 结果正向，继续
   - 实现多次聚类和稳定性计算
   - 验证置信度策略

3. **Week 5-6**: Phase 3 完整系统
   - 整合所有模块
   - 系统评估
   - 与 HiCA 对比

### 📊 成功标准

- **Phase 1**: Cross-layer 稳定优于 Final-only (提升 > 2%)
- **Phase 2**: 综合置信度优于单纯 pmax (提升 > 1%)
- **Phase 3**: 接近或达到 HiCA 性能，但无需训练

---

## 九、命名建议

基于实现特点，建议命名：

**StructComp** (推荐)
- **Struct**ure-aware + **Comp**ression
- 简洁，突出结构感知特点
- 与项目目录名 `StructComp` 一致

**论文标题**:
> StructComp: Training-Free Cross-Layer Compression for Visual Late-Interaction Retrieval

**替代名称**:
- **CLARITY**: Cross-Layer Assignment for TraIning-free Token compression
- **FreeCluster**: Training-Free Structure-Aware Multi-Vector Compression
