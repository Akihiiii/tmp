# 文献扫描：多向量视觉检索压缩（firecrawl 实据，2026-08-13）

> 用 firecrawl 搜索验证候选机制新颖性边界。原始抓取文件在 `.firecrawl/`。结论：**coverage 故事已被 MarginMerge 独立背书但全是训练方法；"全 train-free + coverage + 真压缩" 的空位真实存在**。

## 直接竞争矩阵（ColPali/ColQwen 多向量压缩）

| 工作 | 出处 | 是否训练 | 机制核心 | 是否真压缩（只存 K 向量）|
|------|------|---------|---------|--------------------------|
| H-Pool | [2409.14683](https://arxiv.org/html/2409.14683v1) | ❌ train-free | 非参数层次池化 | ✅（小集 4/4 被基线A 击败）|
| AGC | [2602.21202](https://arxiv.org/html/2602.21202v1) | ✅ 训练 | attention-guided clustering（learnable universal query tokens 选质心 + 加权聚合）| ✅ |
| **MarginMerge** | [2608.02969](https://arxiv.org/html/2608.02969v1)（2026-08-04）| ✅ 训练 | coverage-aware anchors + 训练小网络合成代表 + ranking-margin distillation | ✅ 97-99% nDCG@5 保持 |
| Visual RAG Toolkit | [2602.12510](https://arxiv.org/html/2602.12510v1) | ❌ train-free | 空间池化 + 两阶段检索（**保留全向量重排**）| ❌ 非真压缩 |
| NeurIPS24 DSM | [98254](https://neurips.cc/virtual/2024/98254) | ❌ train-free | ViT 推理 delayed spatial merging | 无关（非检索）|
| SeqResize/MemTok | 2602.21202 内 | ✅ 训练 | 序列缩放 / memory tokens | ✅ |

## 关键结论

### 1. coverage 故事已被独立背书，但全是训练方法
MarginMerge 核心洞见 = **"compression is a set-coverage problem"**（保留互补的 query-relevant 区域，而非独立 saliency 排序）。这与我们的 position_spread（空间覆盖初始化）同属一个故事族。
- 它依赖：训练查询构建 prototype bank + 训练共享网络 gθ 合成代表 + ranking-margin distillation
- **差异化机会**：我们 = 全 train-free 的 coverage（零训练查询、零训练网络、纯空间/几何先验）

### 2. 我们的 niche 真实存在
"**真压缩（只存 K 向量，MaxSim 直接检索，无全向量重排）+ 全 train-free**" 组合里：
- H-Pool：train-free 但小集 4/4 被基线 A 击败（econ +6.92 / bio +1.81 / InfoVQA +0.23 / MP-DocVQA +0.22）
- MarginMerge：coverage 但训练
- Visual RAG：train-free 但靠全向量重排兜底
- **没有任何工作 = 全 train-free + coverage/layout 感知 + 真压缩**

### 3. 实证对照分析点
MarginMerge 声称"dense rendered pages（报告页）更易压缩"；我们实测 **esg/esg-hr 压缩损失最大（12.3/6.9）**。可调和（报告冗余高但 query 精确到表格 cell，10:1 仍伤）——可作论文分析节。

## 候选机制与实据碰撞

| 候选 | 碰撞 | 判定 |
|------|------|------|
| C1 布局感知预算分配 | MarginMerge coverage anchors（训练）/ Visual RAG empty-region cropping（train-free 非预算分配）| ⚠️ 仍需差异化：全 train-free + 区级预算分配 |
| C2 保留极值稀疏代表 | MarginMerge 是 learned **synthesis**；我们是 **selection**（保留真实 mean+extreme token）| ✅ 空位 |
| C3 stability-gated 多启动 | 无直接近邻 | ✅ 开放，故事弱 |
| C4 集合级模板消除 | 无直接近邻 | ✅ 开放，野心大 |

## 紧迫性
MarginMerge 一周前发布（2026-08-04）→ coverage 方向已有人在做。论文需在 related work 明确区分"我们 train-free / 他们训练"，并尽快产出证据。

## 下一步
- 实现 C2（mean+extreme 稀疏代表）4 小集验证 —— 正在做
- related work 底稿：本文件即可作初稿
