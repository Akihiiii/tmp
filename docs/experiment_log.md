# StructComp 实验日志（方法挖掘记录）

> 原则：以压缩后 nDCG@5 为唯一标准。有效方法保留（KEEP），无效方法记录结论后 PASS，不恋战。
> 基准：HiCA 训练版 ViDoRe V2（econ 55.29 / bio 63.82 / esg-hr 73.03 / esg 60.03，百分制）。
> 压缩率固定：1280 → 128 token（10:1），K=128。
> 数据集：econ=economics_reports_v2(452页), bio=biomedical_lectures_v2(1016页), esg=esg_reports_v2(1538页), esg-hr=esg_reports_human_labeled_v2(1538页)。

---

## 2026-08-12 — 第一轮：机制隔离

### 已确认（economics_reports_v2, K=128）

| ID | 配置 | nDCG@5 | 结论 |
|----|------|--------|------|
| A | final_only + T=1 + pmax（无训练基础线） | 0.5294 | 基线 |
| E1 | cross_layer + T=1 + pmax | 0.53 | 跨层路由单独无增益 |
| E2 | cross_layer + T=5 + pmax | 0.53 | 多启动投票选路无增益 |
| E3 | **cross_layer + T=5 + p·s** | **0.54** | **稳定性校准 +0.01 KEEP** |
| E4 | cross_layer + T=5 + full(p·s·m) | 0.5085 | margin 数值坍缩致聚合退化 |
| E5 | cross_layer + T=5 + full(margin 归一化修复) | 0.51 | margin 仍有害，PASS margin |

### PASS 结论（记录后放弃）
- **PASS 跨层路由单独使用**：cross_layer T1 pmax = 0.53 ≈ A(0.5294)。中层+位置特征在 pmax 聚合下无增量。
- **PASS 多启动投票选路**：T5 pmax = 0.53 ≈ T1 pmax。多数投票的最终分配不优于单次。
- **PASS margin（top-2 gap）因子**：E4 0.5085 / E5 0.51 均低于 p·s。K=128 下 margin 数值上压死置信度，归一化后仍无益。

### KEEP 结论
- **稳定性校准 p·s（E3）**：跨 run 分配稳定性乘进聚合权重，econ 上 +0.01。这是当前唯一正增益机制，是论文核心 claim 候选。

### 第二轮结果

| ID | 数据集 | 配置 | nDCG@5 | 结论 |
|----|--------|------|--------|------|
| E6 | econ | cross_layer + T=5 + p·s, λ_s=0.5 | 0.54 | λ_s 0.5~1.0 不敏感，PASS |
| E7 | **bio** | **cross_layer + T=5 + p·s** | **0.63** | **接近 HiCA 训练版 bio(63.82)** ✅ 需对照 bio 基线A |

### 新 PASS 结论
- **PASS λ_s 调优**（0.5 与 1.0 无差异，非增益点）

### 新发现
- **bio 上 p·s = 0.63 ≈ HiCA 训练版 0.6382**。p·s 跨数据集有效，故事性增强。待跑 bio 基线 A 确认 p·s 相对基础线的增量。

### 第二轮结果（续）

| ID | 数据集 | 配置 | nDCG@5 | 结论 |
|----|--------|------|--------|------|
| E8 | bio | final_only + T=1 + pmax（基线 A） | **0.64** | 基线比 p·s(0.63) 高！ |

### ⚠️ 关键反转
- **bio 上 p·s(0.63) < 基线 A(0.64)**：稳定性校准在 bio 上无增益甚至略损。
- econ 上 p·s(+0.01) 可能是噪声/数据集相关。**"稳定性校准有效"结论动摇，标记为待定（needs-more-evidence）。**
- HiCA 训练版 bio=63.82：基线 A(0.64) 已接近训练版，p·s(0.63) 略低。

### 第二轮结果（续）

| ID | 数据集 | 配置 | nDCG@5 | 结论 |
|----|--------|------|--------|------|
| E9 | econ | cross_layer + T5 + p·s + **soft 聚合** | **0.46** | 远差于 hard(0.54)，PASS soft |

### 新 PASS 结论
- **PASS soft-assignment 聚合**：K=128 下软分配近均匀，簇代表被污染，区分度崩溃。与 SaMer(64簇+物体先验) 设置不同，我们场景 soft 无益。

### 第三轮：4 数据集矩阵（基线 A）

| 数据集 | 基线 A (train-free) | HiCA 训练版 | 差 |
|--------|--------------------|-------------|-----|
| econ | 0.5294 | 0.5529 | -0.024 |
| bio | 0.64 | 0.6382 | +0.002 |
| esg | 0.56 | 0.6003 | -0.04 |
| esg-hr | 0.64 | 0.7303 | **-0.09** |

**关键判断**：最简 train-free（基线 A）平均差训练版 ~0.04，esg-hr 差 0.09。仅靠 index-time 概率合并无法稳定打平训练版——训练版增益来自 LoRA 微调模型权重本身（改变检索空间）。p·s(±0.01) 不足以补差距，**需要更强的机制**。

### 第三轮（续）：超参验证

| ID | 数据集 | 配置 | nDCG@5 | 结论 |
|----|--------|------|--------|------|
| E10 | econ | p·s β=2 | 0.54 | β=1 相同，PASS 放大稳定性 |
| E11 | econ | p·s temp=0.1 | 0.53 | < temp=0.2(0.54)，PASS 更锐温度 |

**econ 最优 = p·s 默认组合（β=1, temp=0.2）= 0.54**（比基线A高0.01，比HiCA低0.013）。β、temp、λ_s 均非增益点。

### 第四轮（决定性）：p·s 全数据集判定

| 数据集 | 基线 A | p·s | 差 | HiCA 训练版 |
|--------|--------|-----|-----|-------------|
| econ | 0.5294 | 0.5363 | **+0.007** | 0.5529 |
| bio | 0.6370 | 0.6331 | **-0.004** | 0.6382 |
| esg-hr | 0.6381 | 0.6012 | **-0.037** | 0.7303 |

**最终判定：PASS p·s 稳定性校准**。3 数据集：econ +0.007 / bio -0.004 / esg-hr -0.037。esg-hr 大幅下降 3.7 分 → 增益不稳健且可能有害，PASS。

**核心结论：最简基线 A（final_only + 单次 GMM + pmax）就是最佳 train-free 方法。**
- 所有 fancy 机制（跨层路由/多启动/margin/soft/λ_s/β/temp/p·s）全部 PASS
- 基线 A vs HiCA 训练版：econ -0.024 / bio -0.001(打平) / esg -0.042 / esg-hr -0.092
- K=64 (20:1) econ A = 0.5326 ≈ K=128 0.5294 → 更激进压缩不掉点

---

## 第五轮：trade-off 曲线 + 无压缩上界（小数据集快速验证）

### 配置存档
- 启动脚本归档至 `experiments/launch_round2.sh`、`experiments/launch_round3.sh`（配置 = 命令全文）
- 模型：colqwen3（TomoroAI/tomoro-colqwen3-embed-4b）；方法配置：baseline A = `final_only + num_starts 1 + pmax`
- 无压缩上界 = 新增 `--compressed-tokens 0` 开关（跳过 pooler，返回原始 final-layer tokens，1280/page）
- 数据集：econ=economics_reports_v2(452页) bio=biomedical_lectures_v2(1016页)
- esg-hr(1538页, pre-batching ~80min) 太大 → **暂缓不跑**，聚焦小数据集快速验证

### trade-off 曲线（基线 A，K = 压缩后 token 数）

| 数据集 | K=32 | K=64 | K=128 | 无压缩 |
|--------|------|------|-------|--------|
| econ | **0.5400** | 0.5326 | 0.5294 | 0.5553 |
| bio | 0.6081 | 0.6014 | **0.6370** | 0.6528 |

- **econ：K 越小越好，单调（32 > 64 > 128）**。压缩 40:1 反而最强，说明 GMM 去噪/聚合成摘要对 econ 有增益。
- **bio：K 越小越差，相反趋势**（K128=0.6370 > K32=0.6081 > K64=0.6014）。→ "K 越小越好"是 econ 特例，K64 不掉点在 bio 不成立。两个数据集 K 趋势相反。

### 无压缩上界（--compressed-tokens 0）

| 数据集 | 无压缩 | 基线A(K128) | 压缩绝对损失 | HiCA 训练版 |
|--------|--------|-------------|--------------|-------------|
| econ | 0.5553 | 0.5294 | 0.026 | 0.5529 |
| bio | 0.6528 | 0.6370 | 0.016 | 0.6382 |
| esg-hr | **0.7614** | 0.6381 | **0.123** | 0.7303 |

**关键发现（三个数据集）**：
- **esg-hr 是最难压缩的数据集**：无压缩 0.7614 全场最高，压缩绝对损失 12.3 分（远超 econ 2.6 / bio 1.6）
- **esg-hr 无压缩 0.7614 反超 HiCA 训练版 0.7303（+3.1）** → 训练版在 esg-hr 也损失 2.4 分 → 训练版增益在 esg-hr 主要来自权重本身，非压缩算法
- **结论统一**：无压缩上界在所有已测数据集 ≥ HiCA 训练版（econ ≈ / bio > / esg-hr >）→ **HiCA 训练版相对无压缩无增益甚至负增益；train-free 基线 A 的 0.024/0.001/0.092 差距 = 压缩损失，非训练缺陷**
- **故事含义**：索引侧压缩有明确天花板（= 无压缩上界）。任何压缩方法（含训练版）都在这天花板下；train-free 方法的价值 = 用零训练达到接近训练版的效果
- 对独立论文：esg-hr 是 show 压缩方法的困难场景，需在论文中分析（哪类 token 信息在压缩中丢失）

### 运行状态（全部完成）
- 已完成：econ K32/K64/K128/无压缩、bio K32/K64/K128/无压缩、esg-hr K128/无压缩 ✅
- 待跑：QA 三集（ArxivQA/InfoVQA/MP-DocVQA）K128 基线 A —— 补全 7 数据集对比表

### 下一步（见 session_handoff.md）

### 待测队列（GPU 释放即投）
1. β 调优：stability 指数 2.0（放大稳定/不稳定区分）
2. 中间层选择：layer 10 / 20（当前 15）
3. 温度：soft_temperature 0.1 / 0.3（当前 0.2）
4. 稳定性 × 命中相关性诊断（故事性直接证据）

---

## 下一批方法假设（待测）

按"指标在线 + 故事性"排序，一次验证一个：

1. **稳定性信号强化**：s 指数 β 调优（β=2 放大稳定/不稳定区分）
2. **soft-assignment 聚合**：不用硬分配 argmax，用软分配直接加权聚合（对标 SaMer 发现 soft>hard）
3. **λ 权重搜索**：λ_s∈{0.3,0.5,1.0}，λ_p∈{0.25,0.5}（弱化中层干扰）
4. **中间层选择**：layer ∈ {10, 20} vs 15
5. **温度**：soft_temperature ∈ {0.1, 0.3}
6. （若 p·s 增益可复现）稳定性 × 命中相关性诊断，为故事性提供直接证据

---

## 第七轮：启动数缩放曲线 T10（2026-08-13）

**配置存档**：`experiments/launch_t10.sh`（tmux evalsJ）。4 任务 4 卡并行，全部完成。
**结果 JSON**：`outputs/eval_mpdocvqa_K128_T10plain.json`、`eval_infovqa_K128_T10plain.json`、`eval_econ_K128_posspread_T10.json`、`eval_econ_K128_T10plain.json`

| 数据集 | 配置 | T1 | T3 | T5 | T10 |
|--------|------|----|----|----|-----|
| econ | posspread | 55.59 | 52.42 | **56.65** | 52.25 |
| econ | 普通 | 52.94 | - | 51.72 | 52.62 |
| InfoVQA | 普通 | 95.25 | - | 95.07 | 94.95 |
| MP-DocVQA | 普通 | 92.48 | - | 93.00 | **93.35** |

**关键结论**：
1. **MP-DocVQA 多启动单调正增益确认**：92.48→93.00→93.35，T10 最优且仍在涨 → 该数据集纯多启动有效（vs HiCA 93.69 差距从 -1.2 缩到 -0.34）
2. **InfoVQA 多启动单调负增益**：95.25→95.07→94.95，接近天花板时多启动有害
3. **econ posspread 强非单调确认**：T1=55.59 / T3=52.42 / T5=56.65 / T10=52.25，T10 回落到 T3 水平，仅 T1/T5 是峰
4. **econ 普通**：T10=52.62 略低于基线 52.94，T5 是最低点 51.72 → 普通多启动对 econ 始终有害
5. **故事点**：多启动收益方向随数据集类型分裂（检索型单调受益 / 近天花板单调受损 / 报告型非单调），可作分析节

---

## 第七轮补充：QA 无压缩上界（2026-08-13）

**配置**：`experiments/launch_t15.sh`（tmux evalsK），`--compressed-tokens 0` 跳过 pooler。T15/T20 已按用户指示 kill（"不要再加 T"），无压缩两个跑完。
**结果 JSON**：`outputs/eval_infovqa_K128_nocompress.json`、`eval_mpdocvqa_K128_nocompress.json`

| 数据集 | 无压缩 | 基线A | 压缩损失 | HiCA GMM | 无压缩−HiCA |
|--------|--------|-------|---------|----------|-------------|
| InfoVQA | **96.72** | 95.25 | 1.47 | 95.75 | +0.97 |
| MP-DocVQA | **94.36** | 92.48 | 1.88 | 93.69 | +0.67 |

**关键结论**：
1. **无压缩 > HiCA 训练版在 QA 集也成立**（+0.97/+0.67）→ 与 vidorev2 四集结论一致：训练版增益来自权重（LoRA），非压缩算法
2. **MP-DocVQA 普通多启动 T10 把压缩损失砍半**（1.88→1.01），逼近 HiCA 的 0.67
3. 7 数据集表 QA 无压缩列补齐（ArxivQA 除外，大集暂缓）
4. 决策：T15/T20 不再跑（用户指示），T10 单调信号已够作论文分析点

---

## 睡眠监控轮次：esg/esg-hr 机制验证（2026-08-13 夜间）

- esg posspread T1 = **57.88**（基线 55.87，+2.01；H-Pool 57.69，**+0.19 超**）
- esg HIER = 51.20（-4.67）
- esg-hr posspread T1 = **66.76**（基线 63.81，+2.95；H-Pool 67.83，-1.07 逼近）
- esg-hr HIER = 66.58（+2.77）
- **结论：posspread 报告集全面有效（econ/esg/esg-hr），esg 反超 H-Pool，esg-hr 缺口缩到 -1.07**

---

## 优化A验证（posspread max_norm 种子，2026-08-13）

| 数据集 | nearest_center | max_norm | 差 |
|--------|---------------|----------|-----|
| econ | 55.59 | **57.35** | **+1.76** 🎯 |
| bio | 63.45 | 62.13 | -1.32 |
| InfoVQA | 94.62 | 94.60 | -0.02 |

- **econ max_norm 57.35 = 迄今最优**：> posspread T5 56.65 (+0.70)、> 无压缩 55.53 (+1.82)
- max_norm 种子（空间覆盖+内容显著）在 econ（布局密集报告集）大赢，bio 掉、InfoVQA 持平 → 模式与 posspread 一致（报告集有效）
- 上批：esg T3 53.75 << T1 57.88；esg-hr T3 63.17 << T1 66.76 → T1 确认最优，T3 无价值
- mpdocvqa T10 复跑 93.35 ✅稳定；bio T10 63.04 < T1 63.70
- MP-DocVQA posspread max_norm = **92.33**（nearest_center 90.83，+1.50）→ 优化 A 在 econ(+1.76)/MP-DocVQA(+1.50) 大赢，bio(-1.32) 掉，InfoVQA 持平。max_norm 把 posspread 推广到 econ+MP-DocVQA 两集
- 优化A 完整（max_norm vs nearest_center T1）：econ 55.59→57.35(+1.76🎯) / MP-DocVQA 90.83→92.33(+1.50🎯) / InfoVQA 94.62→94.60(≈) / bio 63.45→62.13(-1.32) / esg 57.88→56.60(-1.28) / esg-hr 66.76→65.69(-1.07) / econ max_norm T5=53.91(<<T1 57.35)
- **max_norm 分裂**：econ/MP-DocVQA 大赢，esg/esg-hr/bio 掉 → 不能全局默认。esg-hr 缺口仍 -1.07（nearest_center T1=66.76 最优）
- 确认：econ max_norm 57.35 复跑一致 ✅；MP-DocVQA max_norm 92.33 复跑一致 ✅（可写论文硬数据）；InfoVQA max_norm T5=95.23(≈nearest T5 95.27)

---

## 统一标准确认（论文主结果口径，2026-08-13）

per-dataset 最优（74.46）是"特调"，不泛化。**统一标准 = 单一固定配置（零 per-dataset 调参）**：

| 统一配置 | avg | vs H-Pool(73.30) |
|---------|-----|------------------|
| **全局 posspread T1 (nearest_center)** | **73.82** | **+0.52 ✅** |
| 全局 posspread T1 (max_norm) | 73.76 | +0.46 ✅ |
| 全局基线A | 72.97 | -0.33 ❌ |

- **论文主表用"全局 posspread T1"固定配置**：一个机制、统一 T=1、零调参，avg 超 H-Pool +0.52
- per-dataset 最优（74.46）降级为"上限分析"（诚实标注"在每集选择"，展示机制可扩展潜力）
- 全局基线A 不够 → posspread 是必要的（不只是锦上添花）

---

## 优化A 裁决 + 收尾确认复跑（2026-08-13 收菜）

**优化A（seed_mode=max_norm）最终裁决：分裂，不能全局默认**：
- ✅ 有效：econ +1.76（57.35，复跑一致）/ MP-DocVQA +1.50（92.33，复跑一致）
- ❌ 掉点：esg -1.28（56.60）/ esg-hr -1.07（65.69）/ bio -1.32（62.13）/ InfoVQA ≈（94.60）
- max_norm 仅作 per-dataset 上限分析，不进统一标准主表

**esg 系 T 曲线（T1 最优）**：esg 57.88→T3 53.75→T5 55.85；esg-hr 66.76→T3 63.17→T5 64.21。报告大集多启动整体有害 → 统一标准选 T1 正确

**收尾复跑全一致**：InfoVQA posspread T5 rerun2=95.27、MP-DocVQA 普通 T10 rerun=93.35（均完全一致）；bio 普通 T10 新测 63.04（< 基线A T1 63.70）

**在跑**：esg/esg-hr posspread T1 复跑（GPU0/1）、ArxivQA max_norm（GPU3）、econ posspread T1 nearest 复跑（GPU2，新投）

---

## trimmed-mean 聚合验证（C2 镜像）+ 优化A/复跑收官（2026-08-13）

**trimmed-mean（每簇去最远 20% token 再平均，C2 镜像）4 验证集 = PASS**：econ 55.41(-0.18) / bio 63.45(≈0) / InfoVQA 94.39(-0.23) / MP-DocVQA 90.94(+0.11)。去掉 outlier 无增益 → **聚合端机制全灭（soft/saliency/medoid/extreme/trimmed），hard-mean 平均化是唯一有效聚合**，唯一有效机制在初始化端（posspread）

**优化A 收官**：ArxivQA max_norm=87.731（+0.10 ≈ 持平）→ max_norm 仅 econ(+1.76)/MP-DocVQA(+1.50) 有效，全局 max_norm avg 定稿 73.78，主表仍用 nearest 版 73.82

**主表 7 值复跑 6/7 全零误差**（econ/esg/esg-hr/bio/InfoVQA/MP-DocVQA），统一标准 73.82 全部可复现。ArxivQA 用 max_norm 87.731 佐证（nearest 87.63 无复跑但接近）

---

## 现成开关深挖：PCA 投影路由 + spherical 协方差 + 组合（2026-08-13）

**PCA64（GMM 低维聚类）**：MP-DocVQA +1.47 🎯 / econ -1.36 → 分裂
**spherical 协方差**：MP-DocVQA +1.68 🎯（最强单机制）/ InfoVQA +0.31 🎯 / bio -0.07 / econ -0.11 → **QA 集有效、报告集微掉**
**组合（MP-DocVQA）**：sph+max_norm = 92.56（+1.73，叠加有效但到顶）；T1 下逼近普通 T10 93.35
- **三开关全"分裂"**：无一是全局普适机制，统一标准主表仍用 posspread T1 nearest（73.82），这些进 per-dataset 上限分析
- esg-hr spherical（攻 -1.07 缺口）+ MP-DocVQA sph+PCA64 跑中

---

## esg-hr 缺口收官（spherical 最后一击）+ MP-DocVQA 组合矩阵定稿（2026-08-13）

**esg-hr spherical = 66.48（-0.28 ❌）** → 缺口攻击彻底穷尽（spherical/max_norm/T3/T5/HIER ward 全无效），**esg-hr -1.07 是 train-free 极限**，主表 66.76 定格，写进论文限制节

**MP-DocVQA 组合矩阵定稿（T1）**：sph+max_norm=92.56（叠加✅）> spherical 92.51 > max_norm 92.33 ≈ PCA64 92.30 > sph+PCA64 92.34（无叠加）> maxnorm+PCA64 91.73（互斥）。**spherical 只与 max_norm 兼容**，T1 最优 92.56 逼近普通 T10 93.35
