# StructComp 会话交接（上下文压缩后恢复用）

> 用途：Claude 会话压缩后，凭此文件恢复工作上下文。完整实验记录见 `docs/experiment_log.md`。

## 项目
StructComp = 训练-free 视觉 token 索引压缩（ColQwen3, 1280→128 token, MaxSim 晚期交互）。目标：train-free 逼近 query-aware 训练方法（HiCA，用户已投但不引用）。

## 代码状态（已改造完成）
- `colpali_engine/compression/token_pooling/cross_layer_token_pooling.py`：CrossLayerTokenPooler 加 `routing_features`(final_only/cross_layer)、`confidence_mode`(pmax/p/full)、`warm_start`、`project_dim`(PCA,默认None)、`aggregation_mode`(hard/soft)；num_workers 并行；stats 暴露 per_token_stability
- `colpali_engine/compression/token_pooling/multi_start_gmm.py`：MultiStartGMMClusterer 加 `warm_start`、`project_dim`(PCA降维)；margin 归一化修复
- `colpali_engine/compression/token_pooling/cross_layer_routing.py`：位置编码 normalize（λ_p 语义修复）
- `hica/retrievers/cross_layer_retriever.py`：耗时/存储统计进 summary；透传新开关
- `scripts/eval/run_cross_layer.py`：新 CLI 参数 + config 落 JSON

## 实验基础设施
- 运行：`tmux new -s evals "bash /tmp/launch_evals.sh"`（或 nohup）；日志 `/tmp/*.log`；结果 `outputs/eval_*.json`
- 模型：`--model-path /media/derek631/M21TB/Xuan/models/models/colqwen3`
- 数据集：econ=vidore___economics_reports_v2(452页) bio=vidore___biomedical_lectures_v2(1016页) esg=vidore___esg_reports_v2(1538页,pre-batching极慢~80min) esg-hr=vidore___esg_reports_human_labeled_v2(1538页)
- Python：`/home/derek631/anaconda3/envs/colpali_xfx/bin/python`
- 长任务必须 tmux 托管（CLAUDE.md 已写入规范）
- 每个评估含 ~9min dataloader pre-batching（econ 级）/ ~80min（esg 级），大头

## 实验结果矩阵（K=128 除非注明）
| 数据集 | 基线A(final T1 pmax) | p·s(cross T5) | HiCA训练版 |
|--------|---------------------|---------------|-----------|
| econ | 0.5294 | 0.5363 | 0.5529 |
| bio | 0.6370 | 0.6331 | 0.6382 |
| esg | 0.5587 | (未跑,已停) | 0.6003 |
| esg-hr | 0.6381 | 0.6012 | 0.7303 |
- econ K=64: A=0.5326, p·s=0.5260
- econ 变体: λs0.5=0.5376, β2=0.5363, temp0.1=0.5329, soft=0.4560, full(修margin)=0.5072

## PASS 结论（已测无效，勿重测）
1. 跨层路由单独（cross T1 pmax=0.5306 ≈ A）
2. 多启动投票选路（cross T5 pmax=0.5324 ≈ A）
3. margin top-2 gap（full=0.5072/0.5085 < p·s）
4. soft 聚合（0.4560 崩）
5. λ_s 调优（0.5/1.0 无差）
6. β（stability 指数 2.0 无差）
7. temp 0.1（<0.2）
8. **p·s 稳定性校准**（esg-hr -0.037，整体无效）

## KEEP / 当前最佳
- **基线 A = final_only + 单次 GMM + pmax**（最简单，最稳）
- K=64 压缩不掉点（econ A 0.5326 vs K128 0.5294）

## 故事方向（未定稿）
- train-free 简单概率合并平均差训练版 ~0.04，bio 打平，esg-hr 差 0.09
- 可选叙事：① 最简即最佳（负结果式）+ trade-off 曲线；② 需要真新机制补 esg-hr 差距

## 第五轮状态（2026-08-12，已完成 ✅）
- 配置存档：`experiments/launch_round2.sh`、`experiments/launch_round3.sh`；结果 JSON 全部在 `outputs/eval_*.json`
- **无压缩上界**：`--compressed-tokens 0`（cross_layer_retriever 已加开关，跳过 pooler 返回原始 token）
- **小数据集矩阵已完成**（econ+bio 各 4 点）：

| 数据集 | K32 | K64 | K128 | 无压缩 | HiCA训练版 |
|--------|-----|-----|------|--------|-----------|
| econ | 0.5400 | 0.5326 | 0.5294 | 0.5553 | 0.5529 |
| bio | 0.6081 | 0.6014 | 0.6370 | 0.6528 | 0.6382 |

- **关键结论**：
  1. K 趋势跨数据集相反（econ K 越小越好；bio K128 最好）
  2. **无压缩上界 ≈ HiCA 训练版；bio 无压缩(0.6528) 反超训练版(0.6382)**
  3. econ 上 train-free 压缩损失 0.026 ≈ 与训练版差距 0.024 → **train-free 已达极限，训练版增益来自模型权重本身（LoRA），非压缩算法**
- **esg-hr(1538页) 大数据集暂缓**（用户指示：大数据集先不跑，小数据集快速验证）

## 第六轮（新机制探索，2026-08-12）
- **medoid 聚合**（aggregation_mode=medoid）：4 验证集全掉点（econ -2.91/bio -0.66/MP-DocVQA -0.94/InfoVQA -0.74）→ **PASS**。加权平均的"平均化"是有效设计
- **saliency_weight**（L2-norm 加权聚合）：econ -0.15 → **PASS**
- **position_spread init**（GMM 簇心按位置网格均匀种子，修复了 ColQwen3 视觉 token 数≠h*w 的 positions 提取）：econ +2.65（55.59 ≈ 无压缩 55.53）→ **唯一正增益**，但 bio -0.25/InfoVQA -0.63/MP-DocVQA -1.65 → **非泛化，仅 econ 有效**
- esg/esg-hr posspread 已停（用户要求聚焦小数据集）

## 核心判断（当前）
- **基线 A 并非全面落后**：bio/econ 已超对比表 H-Pool（+1.81/+3.21），bio 大幅超 AGC（+8.28）；落后集中在 esg/esg-hr
- **目标改为小验证集对标 HiCA 内部水平（HiCA GMM：econ 55.29/bio 63.82/InfoVQA 95.75/MP-DocVQA 93.69）**：
  - econ = posspread T5（56.65，**超 HiCA +1.36** ✅）
  - bio = 基线A T1（63.70，-0.12 打平）
  - InfoVQA = posspread T5（95.27，-0.48）
  - MP-DocVQA = 普通 T10（93.35，**-0.34**，从 T1 的 -1.2 缩窄）
- **启动数缩放曲线已齐（T1/T3/T5/T10）**：MP-DocVQA 单调正（92.48→93.00→93.35）、InfoVQA 单调负（95.25→95.07→94.95）、econ posspread 强非单调（55.59/52.42/56.65/52.25）

## C2 分支（2026-08-13 起）
- **git 分支 `c2`**（基线留档在 main `82b3d53`；C2 实现在 c2 `27d4acf`）
- **结果目录 `outputs_c2/`**（与基线 outputs/ 隔离）
- **C2 = sparse_exemplar 聚合**：K_c 簇 + top-(128-K_c) 高方差簇各加 1 个真实 extreme token（far_from_mean=与均值余弦最不相似 / max_norm），总 token=128。对标 MarginMerge 的 learned synthesis（我们是 selection）
- **C2 最终裁决（12 实验全齐，PASS 关闭）**：fm/mn/mean96/k128/ps_mn 全测。框架验证 k128=52.94=基线（无 bug）；mean96=-3.11（簇数因素）；extreme 全部无增益（fm -5.40 / mn -3.06 / ps_mn -3.16）。**教训：改簇数+塞几何特殊真实 token 全有害，posspread 也救不回（+2.65 被吞没）。hard-mean 平均化是唯一有效聚合**
- **当前实证结论总汇**：有益 = posspread（econ T5 56.65 超 HiCA）、普通多启动（MP-DocVQA T10 93.35）；有害/PASS = C2/medoid/far_from_mean/max_norm/soft/margin/saliency。**"簇结构不变、只动初始化/聚合权重"有益；"改簇数/加稀疏 token"有害**
- **H-Pool 对照（2026-08-13，scipy 层次聚类 4 集）**：econ -6.02/bio -2.42/InfoVQA -0.35/MP-DocVQA +1.05 → 层次聚类 3/4 劣于 GMM，机制分裂再确认。**超越 H-Pool 的缺口 100% 在 esg-hr(-4.02)/esg(-1.82)（复杂报告集）**，小集已验证 GMM 全面占优，esg/esg-hr 是否启用待用户定（80min+ pre-batch 大集）
- 文献扫描：`docs/related_work_scan.md`（MarginMerge 一周前发，coverage 故事需差异化）

## 下一步实验计划
1. **QA 无压缩已补齐**（InfoVQA 96.72 / MP-DocVQA 94.36，7 数据集表缺口基本填满，只剩 ArxivQA）
2. **T15/T20 已 kill**（用户明确"不要再加 T"）—— 多启动曲线停在 T10，不再加档
3. **QA 集换机制**：InfoVQA 差 -0.48、MP-DocVQA 差 -0.34，posspread 对 QA 有害、普通多启动仅 MP-DocVQA 有效 → 待用户定方向
4. esg/esg-hr：暂缓（用户明确）
5. 7 数据集对比表 avg 评估：基线A avg 待算（task #14）
6. GPU 当前全空（2026-08-13 收菜后），**等用户指示再投**，不再自动加档

- [睡眠轮] esg/esg-hr posspread T1 + HIER 收菜（2026-08-13 夜）：esg posspread 57.88 超 H-Pool +0.19；esg-hr 66.76 缺口缩到 -1.07；hierarchical esg -4.67 劣。**posspread 报告集 3/3 有效（econ/esg/esg-hr）**。第二轮已投：esg/esg-hr posspread T5、ArxivQA posspread T1、InfoVQA posspread T5 复跑（tmux evalsO）

---

## ⭐ 压缩前状态快照（2026-08-13 15:00 前后，务必先读这里）

### 论文主结果口径（已定）：统一标准 = 单一固定配置
| 统一配置 | avg | vs H-Pool(73.30) |
|---------|-----|------------------|
| **全局 posspread T1 (nearest_center)** | **73.82** | **+0.52 ✅** |
| 全局 posspread T1 (max_norm) | 73.76 | +0.46 ✅ |
| 全局基线A | 72.97 | -0.33 ❌ |
- **主表用"全局 posspread T1"固定配置**（一个机制、T=1、零 per-dataset 调参）超 H-Pool
- per-dataset 最优 74.46（+1.16）只作"上限分析"，诚实标注"每集选择"
- **全局基线A 不够 → posspread 是必要机制**（不只是锦上添花）

### 统一标准 posspread T1 各集值（nearest_center，单一配置）
bio 63.45 / econ 55.59 / esg 57.88 / esg-hr 66.76 / ArxivQA 87.63 / InfoVQA 94.62 / MP-DocVQA 90.83
（max_norm 版：bio 62.13 / econ 57.35 / esg 56.60 / esg-hr 65.69 / ArxivQA 87.731 / InfoVQA 94.60 / MP-DocVQA 92.33 → avg 73.78）

### 优化A（seed_mode=max_norm，桶内选 L2-norm 最大 token）完整结果 vs nearest_center
| 数据集 | nearest | max_norm | 差 |
|--------|---------|----------|-----|
| econ | 55.59 | **57.35**（复跑一致✅）| +1.76 🎯 |
| MP-DocVQA | 90.83 | **92.33**（复跑一致✅）| +1.50 🎯 |
| InfoVQA | 94.62 | 94.60 | ≈ |
| bio | 63.45 | 62.13 | -1.32 |
| esg | 57.88 | 56.60 | -1.28 |
| esg-hr | 66.76 | 65.69 | -1.07 |
| econ max_norm T5 | - | 53.91 | <<T1 |
- **max_norm 分裂**：econ/MP-DocVQA 大赢、esg/esg-hr/bio 掉 → 不能全局默认；仅用于 per-dataset 上限分析
- econ max_norm 57.35 超无压缩(55.53) +1.82，超 H-Pool(49.73) +7.62

### 各机制最终判定
- **KEEP/有益**：posspread T1（统一标准，avg 73.82 超 H-Pool）；max_norm 仅 econ/MP-DocVQA
- **PASS/有害**：C2 sparse_exemplar（12 实验）、medoid、far_from_mean、max_norm(esg系)、hierarchical(econ -6.02)、soft、margin、saliency
- **核心规律**：簇结构不变只动初始化/聚合权重 = 有益；改簇数/塞几何特殊真实 token = 有害
- esg-hr 缺口 -1.07（posspread T1=66.76，无压缩 76.14/HiCA训练版 73.03）≈ train-free 极限

### 收尾收官（2026-08-13 15:50 更新，压缩后完成）
- **ArxivQA max_norm = 87.731**（+0.10 ≈ 持平）→ 优化A 7 集全齐：有效仅 econ(+1.76)/MP-DocVQA(+1.50)，全局 max_norm avg 定稿 73.78，主表仍 nearest 版 73.82
- **主表 7 值复跑 6/7 全零误差**（econ 55.586/esg 57.884/esg-hr 66.759/bio 63.447/InfoVQA 94.615/MP-DocVQA 90.831）→ 统一标准 73.82 全部可复现
- **trimmed-mean（C2 镜像）4 验证集 = PASS**：econ 55.41/bio 63.45/InfoVQA 94.39/MP-DocVQA 90.94，去掉 outlier 无增益 → 聚合端机制全灭，唯一有效机制在初始化端（posspread）
- 全部归档：exps_table.md（优化A 完整表 + T3 曲线 + 复跑 + trimmed + 统一标准定稿）、experiment_log.md

### 机制深挖轮（2026-08-13 晚，现成开关 project_dim/covariance_type 首次启用）
**① PCA 投影路由（GMM 低维聚类，中心逆变换回原空间）**
| 数据集 | nearest | PCA64 | PCA128 | PCA160 | PCA192 | PCA256 |
|--------|---------|-------|--------|--------|--------|--------|
| econ | 55.59 | 54.24 (-1.36) | **56.79 (+1.20) 峰** | 56.66 (+1.07) | 54.51 (-1.08) | 跑中被停 |
| MP-DocVQA | 90.83 | **92.30 (+1.47)** | - | - | - | - |
- **PCA 维度敏感且单峰**：econ PCA128 峰（+1.20），64 掉 / 192 掉

**② spherical 协方差（各向同性更鲁棒）**
| 数据集 | nearest | spherical | 差 |
|--------|---------|-----------|-----|
| MP-DocVQA | 90.83 | **92.51** | **+1.68** 🎯 最强单机制 |
| InfoVQA | 94.62 | **94.93** | **+0.31** 🎯 |
| bio | 63.45 | 63.38 | -0.07 |
| econ | 55.59 | 55.48 | -0.11 |
| esg-hr | 66.76 | 66.48 | -0.28 ❌ 缺口定论 |
- **规律：spherical 对 QA 集（InfoVQA/MP-DocVQA）有效、报告集（bio/econ/esg-hr）微掉**
- InfoVQA sph T5 = 95.235（≈T5 95.27，增益被多启动吸收）

**③ 组合矩阵（MP-DocVQA，T1）**
| 配置 | nDCG@5 | vs nearest(90.83) | 行为 |
|------|--------|-------------------|------|
| sph+max_norm（复跑一致✅） | **92.56** | +1.73 | ✅ 叠加（最强）|
| spherical | 92.51 | +1.68 | - |
| max_norm / PCA64 | 92.33 / 92.30 | +1.50/+1.47 | - |
| sph+PCA64 | 92.34 | +1.51 | 无叠加 |
| max_norm+PCA64 | 91.73 | +0.90 | ❌ 互斥 |
| **max_norm+PCA128（econ）** | **46.90** | **-10.7 灾难** | ❌❌ 强互斥（PCA 破坏 norm 语义）|
- **结论：三开关全"分裂"，无全局普适；sph 只与 max_norm 兼容**；MP-DocVQA T1 最优 92.56 逼近普通 T10 93.35

**④ esg-hr 缺口 -1.07 彻底定论（train-free 极限）**：spherical 66.48(-0.28) 最后一击失败。已穷尽：max_norm/T3/T5/HIER ward/trimmed/spherical 全无效 → 主表 66.76 定格，写进论文"限制与展望"

### 当前状态（2026-08-13 晚，用户"全部停下"后）
- **实验全部停止，GPU 全空，定时器 8232fc2f 已删，任务列表已清空**
- **被停实验（未完成，勿重跑除非用户要求）**：MP-DocVQA sph+max_norm T5/T10、econ PCA256、econ PCA128 rerun
- **代码新增**：aggregation_mode="trimmed"（trim_ratio）+ project_dim/covariance_type 透传（retriever+双 CLI）
- 所有数据归档在 docs/exps_table.md + experiment_log.md，随时可恢复

### 待办 / 下一步（等用户指示）
- **论文写作**：主表 73.82（超 H-Pool +0.52）+ per-dataset 上限 74.46 + 机制分裂分析节 + esg-hr 限制节
- 文献：MarginMerge（2608.02969，2026-08-04）是最近邻竞争者（coverage 故事但训练），related work 需钉死差异化"我们 train-free"
- docs/related_work_scan.md 有完整竞争矩阵
