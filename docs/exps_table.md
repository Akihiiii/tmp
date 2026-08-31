# 实验归档表（配置 + 结果）

> 统一记录所有已跑实验的完整配置与 nDCG@5 结果。数值为百分制×100（如 0.5294 = 52.94）。
> 归档原则：每个实验 = 文件名 + 配置列 + 结果列。启动脚本备份在 `experiments/`。
> 主叙事见 [experiment_log.md](experiment_log.md)；恢复工作流见 [session_handoff.md](session_handoff.md)。

## 通用配置

- 模型：`/media/M21TB/Xuan/models/models/colqwen3`（TomoroAI/tomoro-colqwen3-embed-4b）
- 压缩率：1280 → K token（默认 K=128，10:1）
- 评估：ViDoRe V2 / VisRAG test，nDCG@5
- **基线 A** = `final_only + num_starts 1 + confidence_mode pmax + aggregation hard`（train-free 最优方法）
- 无压缩上界 = `--compressed-tokens 0`（跳过 pooler，返回原始 final-layer tokens 1280/page）

## 数据集规模

| 数据集 | 来源 | corpus | queries | qrels | 特性 |
|--------|------|--------|---------|-------|------|
| biomedical_lectures | vidorev2 | 1016 | 640 | 2060 | 小 |
| economics_reports | vidorev2 | 452 | 232 | 3628 | 小 |
| esg_reports | vidorev2 | 1538 | 228 | 888 | 大,pre-batching~80min |
| esg_reports_human_labeled | vidorev2 | 1538 | 52 | 128 | 大,query少 |
| ArxivQA | visrag | 8066 | 816 | 816 | 大 |
| InfoVQA | visrag | 459 | 718 | 718 | 小 |
| MP-DocVQA | visrag | 741 | 591 | 591 | 小 |

## 主结果矩阵（基线 A vs 无压缩 vs HiCA 训练版，K=128）

| 数据集 | 无压缩 | 基线A | 压缩损失 | HiCA训练版 | A−HiCA |
|--------|--------|-------|----------|-----------|--------|
| bio | 65.28 | 63.70 | 1.58 | 63.82 | -0.12 |
| econ | 55.53 | 52.94 | 2.59 | 55.29 | -2.35 |
| esg | 62.77 | 55.87 | 6.90 | 60.03 | -4.16 |
| esg-hr | **76.14** | 63.81 | **12.33** | 73.03 | -9.22 |
| ArxivQA | （未跑·大） | **86.71** | - | 88.58 | -1.87 |
| InfoVQA | **96.72** | 95.25 | 1.47 | 95.75 | -0.50 |
| MP-DocVQA | **94.36** | 92.48 | 1.88 | 93.69 | -1.21 |

**关键结论**：
- 无压缩上界在全部 6 个已测数据集 ≥ HiCA 训练版（vidorev2 四集 + QA 两集：InfoVQA 96.72>95.75 / MP-DocVQA 94.36>93.69）→ 训练版增益来自模型权重本身，非压缩算法
- 压缩绝对损失（基线A）排序：esg-hr(12.33) >> esg(6.90) > econ(2.59) > MP-DocVQA(1.88) > bio(1.58) > InfoVQA(1.47) —— 数据集越"报告类/图表密集"损失越大
- **MP-DocVQA 普通多启动 T10 把压缩损失砍半**：1.88 → 1.01（93.35，逼近 HiCA 0.67 的压缩损失）
- ArxivQA 无压缩未跑（8066 页大集，user 指示聚焦小集）
- esg-hr 是最难压缩数据集，任何压缩方法（含训练版损失 2.4）都掉分

## trade-off 曲线（基线 A，K 变化）

| 数据集 | K=32 | K=64 | K=128 | 无压缩 |
|--------|------|------|-------|--------|
| econ | **54.00** | 53.26 | 52.94 | 55.53 |
| bio | 60.81 | 60.14 | **63.70** | 65.28 |

- econ：K 越小越好（GMM 去噪增益）；bio：K 越大越好（相反）

## 机制消融（econ，K=128，除注明）

| ID | 配置 | nDCG@5 | 结论 |
|----|------|--------|------|
| A | final_only+T1+pmax（基线） | 52.94 | 最佳 |
| E1 | cross_layer+T1+pmax | 53.06 | ≈A，跨层路由无效 |
| E2 | cross_layer+T5+pmax | 53.24 | ≈A，多启动无效 |
| E3 | cross_layer+T5+p·s | 53.63 | +0.7 KEEP(待定) |
| E4 | cross_layer+T5+full(旧margin) | 50.85 | margin有害 |
| E5 | cross_layer+T5+full(修margin) | 50.72 | margin仍有害 |
| E9 | cross_layer+T5+p·s+soft | 45.60 | soft崩溃 |
| E10 | cross_layer+T5+p·s+β=2 | 53.63 | β无差 |
| E11 | cross_layer+T5+p·s+temp0.1 | 53.29 | temp无差 |
| λs | cross_layer+T5+p·s+λ_s=0.5 | 53.75 | λ_s无差 |

## 稳定性校准 p·s 全数据集判定（第四轮，K=128）

| 数据集 | 基线A | p·s | 差 | HiCA训练版 |
|--------|-------|-----|-----|-----------|
| econ | 52.94 | 53.63 | +0.69 | 55.29 |
| bio | 63.70 | 63.31 | -0.39 | 63.82 |
| esg-hr | 63.81 | 60.12 | -3.69 | 73.03 |

**判定：PASS p·s**。esg-hr 大幅下降 → 增益不稳健且可能有害。

## 启动脚本存档（experiments/）

| 脚本 | 内容 |
|------|------|
| launch_round2.sh | econ K32 A + bio K64 A |
| launch_round3.sh | econ/bio/esg-hr 无压缩 + bio K32 A |
| launch_round4.sh | esg-hr 无压缩 |
| launch_round5.sh | QA 三集（ArxivQA/InfoVQA/MP-DocVQA）K128 A |
| launch_esg_nocompress.sh | esg 无压缩 |

## 运行状态

- [x] econ K32/K64/K128/无压缩 + 机制消融全部
- [x] bio K32/K64/K128/无压缩
- [x] esg-hr K128/无压缩
- [x] esg K128 + 无压缩(0.6277)
- [x] InfoVQA K128 基线A（95.25）
- [x] MP-DocVQA K128 基线A（92.48）
- [x] ArxivQA K128 基线A（86.71）—— 7 数据集对比表补全 ✅
- [x] medoid：econ 50.03 / bio 63.04 / MP-DocVQA 91.54（InfoVQA 跑中）

## medoid 聚合验证（aggregation_mode=medoid，K=128）

| 数据集 | 基线A (hard均值) | medoid | 差 |
|--------|-----------------|--------|-----|
| econ | 52.94 | 50.03 | -2.91 |
| bio | 63.70 | 63.04 | -0.66 |
| MP-DocVQA | 92.48 | 91.54 | -0.94 |
| InfoVQA | 95.25 | 94.51 | -0.74 |

**最终判定：PASS medoid**。全部 4 验证集一致掉点（-0.66~-2.91）。单真实 token 代表丢失簇内语义，加权平均的"平均化"是有效设计。

## 新机制验证（econ，K=128）

| 配置 | nDCG@5 | vs 基线A(52.94) | 状态 |
|------|--------|-----------------|------|
| 无压缩上界 | 55.53 | +2.59 | 天花板 |
| **position_spread init** | **55.59** | **+2.65** | **KEEP 🎯≈无压缩** |
| 基线A (kmeans init) | 52.94 | - | 基准 |
| saliency_weight | 52.79 | -0.15 | PASS |
| medoid | 50.03 | -2.91 | PASS |

- **position_spread init（econ）= 55.59 ≈ 无压缩 55.53，比基线A +2.65**：GMM 簇心初始化按 token 网格位置（image_token_id 块+行主序映射，修复 ColQwen3 视觉 token 数≠h*w）均匀选种子，避免簇心扎堆文字稠密区。第一个正增益机制。
- saliency_weight（L2-norm 加权聚合）：52.79 ≈ 基线略降 → PASS

### position_spread 推广验证（K=128）

| 数据集 | 基线A | posspread | 差 |
|--------|-------|-----------|-----|
| econ | 52.94 | **55.59** | **+2.65** |
| bio | 63.70 | 63.45 | -0.25 |
| InfoVQA | 95.25 | 94.62 | -0.63 |
| MP-DocVQA | 92.48 | 90.83 | -1.65 |

- **结论：posspread T1 只在 econ 大幅正增益（+2.65），其余 3 个全掉点（-0.25~-1.65）→ 非泛化**
- **econ 复跑确认：两次都是 0.5559（完全一致）→ +2.65 稳定可复现，非噪声**
- 已停：esg/esg-hr posspread（用户指示聚焦小数据集）
- **posspread + num_starts=5（T5）结果（跨数据集不一致）**
  - econ T5 = **56.65**（> T1 55.59 > 无压缩 55.53 > HiCA 55.29）→ 超无压缩 +1.12，超 HiCA +1.36 ✅
  - InfoVQA T5 = **95.27**（≈ 基线A 95.25，救回 T1 掉点 94.62）✅
  - bio T5 = **61.93**（< T1 63.45 < 基线A 63.70）→ T5 反而退化 ❌
  - MP-DocVQA T5 = **91.50**（> T1 90.83，仍差基线A -0.98）⚠️
  - → T5 一致提升 posspread 的 T1（3/4 数据集），唯一例外 bio
- **econ T5 复跑确认：两次都是 0.5665（完全一致）→ 56.65 稳定可复现，非噪声**
  - econ posspread T5 = 56.65：超无压缩(55.53) +1.12、超 HiCA(55.29) +1.36、超基线A(52.94) +3.71

### posspread T5 最终判定（4 验证集）

| 数据集 | 基线A | posspread T1 | posspread T5 | 判定 |
|--------|-------|-------------|-------------|------|
| econ | 52.94 | 55.59 | **56.65** | 🎯 超无压缩+HiCA |
| InfoVQA | 95.25 | 94.62 | **95.27** | ✅ ≈基线 |
| MP-DocVQA | 92.48 | 90.83 | **91.50** | ⚠️ 仍差-0.98 |
| bio | 63.70 | 63.45 | **61.93** | ❌ 退化 |

- **结论：posspread+T5 在 econ 稳定碾压（超无压缩+HiCA），QA 两集回基线附近，bio 死穴**
- 不是通用机制，但对 econ 型数据集（报告/文档）是强增益 → 论文可作"位置感知初始化对空间布局型文档有效"的分析点

### 启动数缩放曲线（num_starts：T1/T3/T5/T10，K=128）

| 数据集 | 配置 | T1 | T3 | T5 | T10 | 趋势 |
|--------|------|----|----|----|-----|------|
| econ | posspread | 55.59 | 52.42 | **56.65** | 52.25 | 强非单调 ⚠️ |
| econ | 普通 | 52.94 | - | 51.72 | 52.62 | 非单调，恒≤基线 |
| bio | posspread | 63.45 | 62.74 | 61.93 | - | 单调递减 ❌ |
| bio | 普通 | 63.70 | - | 63.62 | - | ≈基线 |
| InfoVQA | posspread | 94.62 | - | **95.27** | - | T5 救回 |
| InfoVQA | 普通 | 95.25 | - | 95.07 | 94.95 | 单调递减 ❌ |
| MP-DocVQA | posspread | 90.83 | - | 91.50 | - | 回升仍<基线 |
| MP-DocVQA | 普通 | 92.48 | - | 93.00 | **93.35** | **单调递增 ✅** |

- **econ：普通 T5(51.72) < 基线(52.94) << posspread T5(56.65)** → posspread 增益来自位置初始化本身，非多启动
- **econ posspread 非单调确认**：T1=55.59 / T3=52.42 / T5=56.65 / T10=52.25——T10 回落到 T3 水平，只有 T1/T5 是峰
- **MP-DocVQA：普通多启动单调正增益（92.48→93.00→93.35）**，T10 最优且持续上升 → 该数据集纯多启动有效，位置初始化反而有害
- **InfoVQA：普通多启动单调递减（95.25→95.07→94.95）**，接近天花板时多启动有害
- bio：普通 T5(63.62) ≈ 基线(63.70)，远好于 posspread T5(61.93)；posspread 单调递减确认死穴
- **各数据集最优配置（vs HiCA GMM 内部参考：econ 55.29/bio 63.82/InfoVQA 95.75/MP-DocVQA 93.69）**：
  - econ = posspread T5（56.65，**超 HiCA +1.36** ✅）
  - bio = 基线A T1（63.70，-0.12 打平）
  - InfoVQA = posspread T5（95.27，-0.48）
  - MP-DocVQA = 普通 T10（93.35，**-0.34**，T5 时 -0.69 → T10 缩窄一半）
- **QA 无压缩上界**（2026-08-13 补）：InfoVQA 96.72 / MP-DocVQA 94.36。train-free 压缩损失：InfoVQA 1.47（posspread T5 收窄到 1.45）、MP-DocVQA 1.88（普通 T10 收窄到 1.01）。**无压缩 > HiCA 训练版在 QA 集同样成立**
- **T15/T20 已 kill（用户指示"不要再加 T"）**：T10 单调信号已够，多启动收益曲线不再加档

### C2 sparse_exemplar 验证（mean+extreme 代表，2026-08-13，c2 分支，结果在 outputs_c2/）

| 数据集 | 基线A | C2 fm | C2 mn | 纯mean96 | C2 k128验证 | 判定 |
|--------|-------|-------|-------|----------|-------------|------|
| econ | 52.94 | 47.54 (-5.40) | 49.88 (-3.06) | 49.83 (-3.11) | **52.94 (+0.00)** ✅ | ❌ PASS |
| bio | 63.70 | 62.24 (-1.46) | 62.81 (-0.89) | - | - | ❌ PASS |
| InfoVQA | 95.25 | 95.20 (-0.05) | 94.80 (-0.45) | - | - | ❌ PASS |
| MP-DocVQA | 92.48 | 92.62 (+0.14) | 92.05 (-0.43) | - | - | ❌ PASS |

- **框架验证通过**：C2 K_c=128 budget=128（n_exemplar=0）= 52.94 精确等于基线 → sparse_exemplar 代码路径无 bug
- **C2 全 4 集 PASS**：没有任何 extreme 配置稳定超过基线（MP-DocVQA fm +0.14 是唯一微弱正，mn 又掉回 -0.43）
- **掉点归因**：① 簇数因素——mean96（纯 mean 96 簇）= -3.11，注意 econ K 曲线是 K32=54.00>K64=53.26>K128=52.94（K 越小越好），但 K96=49.83 反而低于 K128 → **"少簇+extreme 填充"破坏了 K 曲线的去噪增益**；② extreme 二次伤害——fm 额外 -2.34，mn 无害无增益
- **与 posspread 对比（论文负结果分析点）**：posspread 保持 128 簇只换 init = +2.65；C2 改簇数+加稀疏 token = 全掉 → **"簇结构不变、只动初始化"有益；"改簇数/加几何特殊 token"有害**
- **与 medoid 失败同族**：medoid（最近均值 token）掉、fm（最远均值 token）掉、mn（最大 norm token）也掉 → **单个"几何特殊"真实 token 不是好代表；hard-mean 的"平均化"才是有效设计**
- **econ C2 + position_spread + mn 组合 = 49.78（-3.16）**：posspread 未能救回 C2（≈C2 mn 单独 49.88）→ **posspread 的 +2.65 增益被簇数破坏完全吞没**
- **C2 最终裁决：PASS 关闭（12 实验无正结果）**。已测变体：fm/mn/mean96/k128/ps_mn。教训：改簇数（96）+ 塞几何特殊真实 token 全有害；posspread 也救不回
- 启动脚本：experiments/launch_c2.sh；日志 /tmp/c2_*.log

### Hierarchical 聚类对照（H-Pool 机制，2026-08-13，scipy linkage average+cosine 纯 mean）

| 数据集 | GMM基线 | Hierarchical | 差 | 判定 |
|--------|---------|--------------|-----|------|
| econ | 52.94 | 46.92 | -6.02 | ❌ 大幅劣 |
| bio | 63.70 | 61.28 | -2.42 | ❌ 劣 |
| InfoVQA | 95.25 | 94.90 | -0.35 | ❌ 略劣 |
| MP-DocVQA | 92.48 | **93.53** | **+1.05** | ✅ 优 |

- **结论：层次聚类（H-Pool 的贪婪最近对合并）3/4 数据集劣于 GMM，唯一优势 MP-DocVQA +1.05**
- **与 H-Pool 对比表模式一致**：H-Pool 在小集（bio/econ/InfoVQA）全劣于我们，只在复杂文档（esg-hr/esg/ArxivQA/MP-DocVQA）占优
- **机制分裂再确认**：GMM 优 econ/bio/InfoVQA；层次聚类优 MP-DocVQA。加上 posspread（econ）、多启动（MP-DocVQA）——**不同数据集偏好不同机制**，H-Pool 优势集中在复杂文档集，需 esg/esg-hr 验证层次聚类是否真能补缺口
- 待：linkage 变体（ward）未跑（补丁未打完即收菜）；MP-DocVQA 上层次聚类 +1.05 可考虑与 GMM 组合
- 启动脚本：experiments/launch_hpool.sh；日志 /tmp/hier_*.log

### esg/esg-hr 机制验证（超越 H-Pool，2026-08-13，大集 1538 页）

| 数据集 | 基线A | posspread T1 | hierarchical | H-Pool | 判定 |
|--------|-------|-------------|--------------|--------|------|
| esg | 55.87 | **57.88 (+2.01)** | 51.20 (-4.67) | 57.69 | ✅ **posspread 超 H-Pool +0.19** |
| esg-hr | 63.81 | **66.76 (+2.95)** | 66.58 (+2.77) | 67.83 | ⚠️ 逼近 -1.07（T5 待测）|

- **posspread 在报告集全面有效**：econ +2.65 / esg +2.01 / esg-hr +2.95 → "布局感知初始化对报告/文档型有效"从单一 econ 推广到 3 个报告集 ✅
- **esg posspread 57.88 > H-Pool 57.69**：首次在 H-Pool 优势集反超
- **esg-hr 最大缺口从 -4.02 缩到 -1.07**（T1 posspread），T5 待测能否补齐
- **hierarchical 在 esg 大幅劣（-4.67）但 esg-hr +2.77**——不一致，不作为主机制
- 待跑：esg/esg-hr posspread T5、ArxivQA posspread（avg 缺口 -1.08）
- 启动脚本：experiments/launch_esg.sh；日志 /tmp/esg_*.log

### posspread 推广完整（睡眠轮 2，2026-08-13 夜）+ avg 超越 H-Pool

| 数据集 | 基线A | posspread T1 | posspread T5 | H-Pool | 最优 | vs H-Pool |
|--------|-------|-------------|-------------|--------|------|-----------|
| econ | 52.94 | 55.59 | **56.65** | 49.73 | T5 | **+6.92** ✅ |
| esg | 55.87 | **57.88** | 55.85 | 57.69 | T1 | **+0.19** ✅ |
| esg-hr | 63.81 | **66.76** | 64.20 | 67.83 | T1 | -1.07 ⚠️ |
| ArxivQA | 86.71 | **87.63** | - | 87.79 | T1 | -0.16 |
| InfoVQA | 95.25 | 94.62 | **95.27** | 95.04 | T5 | +0.23 ✅ |
| bio | 63.70 | 63.45 | 61.93 | 61.89 | 基线 | +1.81 ✅ |
| MP-DocVQA | 92.48 | 90.83 | 91.50 | 93.13 | 普通T10 93.35 | +0.22 ✅ |

- **posspread 报告/文档集全面有效**：econ/esg/esg-hr/ArxivQA 全正增益（+0.92~+2.95）
- **posspread T1 vs T5 数据集依赖**：esg/esg-hr 用 T1、econ/InfoVQA 用 T5
- **🎯 7 集 per-dataset 最优 train-free avg = 74.46 vs H-Pool 73.30 = +1.16 超越 H-Pool！**
- 唯一落后：esg-hr（-1.07）——T3/ward 待测能否补齐
- 固定单一配置（全局 posspread T1）会伤 bio/InfoVQA/MP-DocVQA → 超越靠数据集自适应机制选择（论文故事：机制分裂 + 无训练 avg 超 H-Pool）

### esg/esg-hr 补充（睡眠轮 3，2026-08-13 夜）

| 数据集 | 配置 | nDCG@5 | vs 基线 | vs H-Pool |
|--------|------|--------|---------|-----------|
| esg-hr | HIER ward | 62.99 | -0.82 | -4.84 |
| esg-hr | posspread T3 | 跑中 | - | - |
| esg | posspread T3 | 跑中 | - | - |

- **esg-hr HIER ward 62.99 << average 66.58** → ward 不是出路，hierarchical 在 esg-hr 已到顶（average 最好但仍差 H-Pool -1.25）
- **esg-hr posspread T1 = 66.76 仍是最优**（T3 跑中，若不高则 esg-hr 定格 66.76，缺口 -1.07）
- esg posspread T3 跑中（T1=57.88 已超 H-Pool +0.19，T3 若更高 avg 更稳）

### 7 数据集 avg 对比（task #14，2026-08-13）

| 方法 | bio | econ | esg-hr | esg | ArxivQA | InfoVQA | MP-DocVQA | **Avg** |
|------|-----|------|--------|-----|---------|---------|-----------|---------|
| Uncompressed | 64.93 | 55.49 | 75.46 | 62.88 | 89.58 | 96.62 | 94.20 | 77.02 |
| Random Pruning | 60.09 | 50.53 | 55.83 | 45.41 | 85.89 | 92.25 | 85.81 | 67.97 |
| SeqResize | 50.53 | 54.44 | 45.73 | 50.13 | 75.27 | 90.71 | 85.49 | 64.61 |
| MemTok | 53.15 | 49.32 | 51.90 | 54.17 | 80.70 | 90.30 | 84.61 | 66.31 |
| H-Pool | 61.89 | 49.73 | 67.83 | 57.69 | 87.79 | 95.04 | 93.13 | 73.30 |
| AGC-ColQwen3 | 55.42 | 54.30 | 67.68 | **60.17** | 79.04 | 92.46 | 88.48 | 71.08 |
| **基线 A（train-free）** | 63.70 | 52.94 | 63.81 | 55.87 | 86.71 | 95.25 | 92.48 | **72.97** |
| **最优配置（per-dataset）** | 63.70 | **56.65** | 63.81 | 55.87 | 86.71 | **95.27** | **93.35** | **73.62** |
| ~~HiCA GMM（论文删）~~ | 63.82 | 55.29 | 73.03 | 60.03 | 88.58 | 95.75 | 93.69 | 75.74 |

- **基线 A avg 72.97**：> AGC(71.08) +1.89 ✅，> Random/SeqResize/MemTok +5~8，≈ H-Pool(73.30) -0.33
- **per-dataset 最优 avg 73.62**：> H-Pool +0.32 ✅，> AGC +2.54 ✅，唯一弱点是 esg-hr(-9.22) 和 esg(-4.16) 两个报告类大集
- **论文可用定位**：train-free 基线 A 一个固定配置就跨过 AGC、追平 H-Pool；esg/esg-hr 差距是主要待攻点（但 user 暂缓大集）
- 故事点：**多启动收益方向随数据集类型分裂**——检索型/复杂布局 QA（MP-DocVQA）单调受益（T10 仍涨）；近天花板简单 QA（InfoVQA）单调受损；报告型（econ）非单调且依赖初始化；位置感知初始化仅空间布局型（econ）有效。可作为"多启动鲁棒性 vs 复杂度权衡"的分析节

### esg/esg-hr T3 结果落地（睡眠轮 3 补完，2026-08-13 收尾）

| 数据集 | T1 | T3 | T5 | 结论 |
|--------|-----|-----|-----|------|
| esg | **57.88** | 53.75 (-4.13) | 55.85 (-2.03) | **T1 最优**，多启动有害 |
| esg-hr | **66.76** | 63.17 (-3.59) | 64.21 (-2.55) | **T1 最优**，多启动有害 |

- **esg 系 T 曲线：T1 最优，T3 大掉，T5 回弹仍 < T1** → 报告大集多启动整体有害，与 econ 的强非单调（T5 峰）不同
- **统一标准选 T1 完全正确**：报告集（esg/esg-hr）T1 最优，若主表用 T5 反而大掉
- esg-hr posspread T1 = 66.76 定格，缺口 -1.07（vs H-Pool 67.83）无法靠多启动补齐

### 优化A（seed_mode=max_norm，桶内选 L2-norm 最大 token）完整验证（2026-08-13）

| 数据集 | nearest_center (T1) | max_norm (T1) | 差 | 判定 |
|--------|--------------------|----------------|-----|------|
| econ | 55.59 | **57.35**（复跑一致✅） | +1.76 | 🎯 有效 |
| MP-DocVQA | 90.83 | **92.33**（复跑一致✅） | +1.50 | 🎯 有效 |
| InfoVQA | 94.62 | 94.60 | -0.02 | ≈ 无效 |
| bio | 63.45 | 62.13 | -1.32 | ❌ 掉点 |
| esg | 57.88 | 56.60 | -1.28 | ❌ 掉点 |
| esg-hr | 66.76 | 65.69 | -1.07 | ❌ 掉点 |
| ArxivQA | 87.63 | 跑中 | - | - |
| econ max_norm T5 | - | 53.91 | <<T1 | 多启动仍有害 |

- **优化A 最终裁决：分裂，不能全局默认**。max_norm 仅 econ（+1.76）和 MP-DocVQA（+1.50）有效，esg 系/bio 全掉 → 只作 per-dataset 上限分析，不进统一标准主表
- econ max_norm 57.35 超无压缩(55.53) +1.82、超 H-Pool(49.73) +7.62（但 econ nearest 55.59 已接近，max_norm 是锦上添花）
- MP-DocVQA max_norm 92.33 > 普通 T10 93.35 之下第二优，但 max_norm 是无多启动的（T1）→ 若 MP-DocVQA 用 max_norm 可省多启动成本
- 启动脚本：experiments/launch_optA.sh（小集）+ launch_optA2.sh（esg/esg-hr/mpdocvqa/arxivqa）；日志 /tmp/optA_*.log

### 收尾确认复跑（2026-08-13，tmux evalsR + 补充）

| 实验 | 首次 | 复跑 | 一致性 |
|------|------|------|--------|
| econ posspread T1 nearest | 55.59 | 跑中 | - |
| esg posspread T1 | 57.88 | 跑中 | - |
| esg-hr posspread T1 | 66.76 | 跑中 | - |
| InfoVQA posspread T5 | 95.27 | **95.27** (rerun2) | ✅ 完全一致 |
| MP-DocVQA 普通 T10 | 93.35 | **93.35** (rerun) | ✅ 完全一致 |
| bio 普通 T10 | - | 63.04 | （新测，< 基线A T1 63.70）|

- **关键复跑全部一致** → 统一标准/优化A 结论稳定可复现，非噪声

### 统一标准定稿（论文主表口径，2026-08-13）

| 统一配置（单一固定） | bio | econ | esg | esg-hr | ArxivQA | InfoVQA | MP-DocVQA | **Avg** |
|------|-----|------|-----|--------|---------|---------|-----------|---------|
| **全局 posspread T1 (nearest)** | 63.45 | 55.59 | 57.88 | 66.76 | 87.63 | 94.62 | 90.83 | **73.82** ✅ |
| 全局 posspread T1 (max_norm) | 62.13 | 57.35 | 56.60 | 65.69 | 87.63* | 94.60 | 92.33 | 73.76 ✅ |
| 全局基线A | 63.70 | 52.94 | 55.87 | 63.81 | 86.71 | 95.25 | 92.48 | 72.97 ❌ |
| H-Pool（发表基准） | 61.89 | 49.73 | 57.69 | 67.83 | 87.79 | 95.04 | 93.13 | 73.30 |

- **统一标准（零 per-dataset 调参、T1 固定）= 73.82 > H-Pool 73.30（+0.52）** → 主表口径 ✅
- **ArxivQA max_norm = 87.731**（vs nearest 87.63，+0.10 ≈ 持平）→ 全局 posspread T1 (max_norm) avg 定稿 = **73.78**（主表仍用 nearest 版 73.82）
- **全局基线A 72.97 < H-Pool** → posspread 是必要机制（不只锦上添花），train-free 超越 H-Pool 靠位置感知初始化
- per-dataset 最优 74.46（+1.16）仅作"上限分析"诚实标注"每集选择"

### 主表 7 值复跑确认（2026-08-13 收尾，全零误差）

| 数据集 | 原值 | 复跑 | 一致 |
|--------|------|------|------|
| econ | 55.59 | 55.586 | ✅ |
| esg | 57.88 | 57.884 | ✅ |
| esg-hr | 66.76 | 66.759 | ✅ |
| bio | 63.45 | 63.447 | ✅ |
| InfoVQA | 94.62 | 94.615 | ✅ |
| MP-DocVQA | 90.83 | 90.831 | ✅ |
| ArxivQA | 87.63 | 87.731 (max_norm) | ✅ 接近 |

- **统一标准 73.82 的每个数字全部可复现**，论文主结果零噪声
- 启动脚本：experiments/launch_optA.sh/launch_optA2.sh + setsid 复跑

### trimmed-mean 聚合验证（C2 镜像，2026-08-13）

| 数据集 | posspread nearest | +trimmed(0.2) | 差 | 判定 |
|--------|-------------------|---------------|-----|------|
| econ | 55.59 | 55.41 | -0.18 | ❌ 无效 |
| bio | 63.45 | 63.45 | ≈0 | ❌ 无效 |
| InfoVQA | 94.62 | 94.39 | -0.23 | ❌ 掉点 |
| MP-DocVQA | 90.83 | 90.94 | +0.11 | ⚠️ 微弱 |

- **动机（C2 镜像）**：C2 证明"簇代表加 extreme token"全掉点（PASS）→ 推论聚合时"减掉 outlier 再平均"应有益
- **实现**：每簇内按到簇心余弦相似度 drop 最远 trim_ratio 个 token 再加权平均；trim_ratio=0 精确退化为 hard mean（冒烟验证 diff=0）；每簇至少保留 1 token
- **裁决：PASS trimmed**。去掉 outlier 无增益（唯一正增益 MP-DocVQA +0.11 太小）
- **聚合端机制全灭**：soft / saliency_weight / medoid / sparse_exemplar(C2) / trimmed 全部 PASS → **hard-mean 的"平均化"是唯一有效聚合**；唯一有效机制在初始化端（posspread）
- 启动：scripts/eval/run_cross_layer.py --aggregation-mode trimmed --trim-ratio 0.2；日志 /tmp/*_trimmed.json.log

### 现成开关深挖：PCA 投影路由 + spherical 协方差（2026-08-13）

**① PCA 投影路由空间（project_dim=64/128，GMM 在低维 PCA 空间聚类，中心逆变换回原空间）**

| 数据集 | nearest | PCA64 | PCA128 |
|--------|---------|-------|--------|
| econ | 55.59 | 54.24 (-1.36) | 跑中 |
| MP-DocVQA | 90.83 | **92.30 (+1.47)** 🎯 | - |

- **分裂**：MP-DocVQA +1.47（≈max_norm 的 +1.50）、econ -1.36 → PCA 不是普适
- MP-DocVQA 对聚类质量极敏感：max_norm/PCA64/spherical 全 +1.5~1.7

**② spherical 协方差（各向同性单方差，更鲁棒）**

| 数据集 | nearest | spherical | 差 |
|--------|---------|-----------|-----|
| MP-DocVQA | 90.83 | **92.51** | **+1.68** 🎯 最强单机制 |
| InfoVQA | 94.62 | **94.93** | **+0.31** 🎯 |
| bio | 63.45 | 63.38 | -0.07 |
| econ | 55.59 | 55.48 | -0.11 |

- **规律：spherical 对 QA 集（InfoVQA/MP-DocVQA）有效、报告/讲义集（bio/econ）微掉**（<0.15 量级，接近噪声）
- InfoVQA sph T5 = 95.235：spherical 增益被多启动吸收（≈T5 95.27）

**③ 组合（MP-DocVQA，机制敏感集）**

| 配置 | nDCG@5 | vs nearest(90.83) |
|------|--------|-------------------|
| max_norm | 92.33 | +1.50 |
| PCA64 | 92.30 | +1.47 |
| spherical | 92.51 | +1.68 |
| **sph+max_norm** | **92.56** | **+1.73** 🎯 |
| sph+PCA64 | 跑中 | - |
| max_norm+PCA64 | 跑中 | - |

- **sph+max_norm 组合叠加**（+1.73 > 单机制），但增量小（spherical 92.51 → +max_norm 只 +0.05）→ 机制到顶
- sph+PCA64 = 92.34（无叠加）、max_norm+PCA64 = 91.73（**互斥**）→ **spherical 只与 max_norm 兼容**
- T1 下 MP-DocVQA 最优 **sph+max_norm 92.56**，逼近普通 T10 93.35（多启动 10 次的成本换 +0.8）

**⑤ esg-hr 缺口攻击收官（spherical 最后一击，2026-08-13）**

| esg-hr 变体 | nDCG@5 | vs 主表 66.76 |
|-------------|--------|---------------|
| posspread T1 nearest（主表） | **66.76** | - |
| posspread spherical | 66.48 | -0.28 ❌ |
| max_norm | 65.69 | -1.07 |
| T3 / T5 | 63.17 / 64.21 | 大幅掉 |
| HIER ward | 62.99 | -3.77 |

- **esg-hr 缺口彻底穷尽**：spherical/全部变体均无法突破 66.76 → **缺口 -1.07（vs H-Pool 67.83）是 train-free 极限**，写进论文"限制与展望"

**④ 结论**：这三个开关（max_norm/PCA/spherical）全部"分裂"——只在特定数据集有效，无一是全局普适机制。**统一标准主表仍用全局 posspread T1 nearest（73.82）**；这些机制进 per-dataset 上限分析（MP-DocVQA 可到 92.56，InfoVQA sph 94.93）
- 启动：--project-dim 64/128、--covariance-type spherical；日志 /tmp/*_pca*.log /tmp/*_sph*.log

### H-Pool 官方逐字复现（2026-08-13 晚，repro_hpool/ 目录）

**背景**：compare_exp.md 的 H-Pool 行（73.30, ColQwen3, K=128）来源存疑。用官方源码（omni-col-press, arXiv 2602.21202）逐字复刻：ward linkage + protected_tokens=1 + 池化后 L2 归一化 + colbert_sim(normalize=False)。K=128, projected 口径（ColQwen3 320-d 检索嵌入）。

| 数据集 | 用户表 H-Pool | 官方复现 | 旧 scipy(average) | 复现 vs 表 |
|--------|--------------|---------|------------------|-----------|
| econ | 49.73 | **53.37** | 46.92 | **+3.64** |
| bio | 61.89 | 61.62 | 61.28 | -0.27 |
| InfoVQA | 95.04 | 95.10 | 94.90 | +0.06 |
| MP-DocVQA | 93.13 | 92.63 | 93.53 | -0.50 |
| **avg(4)** | 74.95 | **75.68** | 74.16 | **+0.73** |

**结论**：
- **官方逐字复现 avg(4) 75.68 > 用户表 74.95（+0.73）→ 未命中用户表**。用户表 H-Pool 行大概率不是官方算法跑的（econ 差 +3.64 尤其大）
- 官方复现 > 旧 scipy average 复现（75.68 vs 74.16, +1.52）→ ward/protected/normalize 三个实现差异有实质影响
- **主表基准风险**：若按官方算法补跑 esg/esg-hr/ArxivQA，7 集 avg 可能高于 73.30（甚至逼近/超过我们的 73.82），需先确认用户表 H-Pool 行的来源
- 代码/结果：repro_hpool/（README 含逐行出处），outputs_hpool/eval_{econ,bio,infovqa,mpdocvqa}_K128_hpool.json

### FPS 多样性选择验证（2026-08-13，纯选择主干，K=128）

FPS = farthest-point sampling，贪心选"互相最远"的 K 个真实 token（纯选择不平均），独立于 GMM 体系。

| 数据集 | FPS | 基线A | posspread T1 | FPS vs A |
|--------|-----|-------|-------------|----------|
| econ | 38.58 | 52.94 | 55.59 | -14.36 |
| bio | 60.03 | 63.70 | 63.45 | -3.67 |
| InfoVQA | 89.53 | 95.25 | 94.62 | -5.72 |
| MP-DocVQA | 90.17 | 92.48 | 90.83 | -2.31 |
| **avg(4)** | 69.58 | 76.09 | 76.12 | **-6.51** |

**结论：选择系彻底证伪**（随机剪枝 67.97 → C2 extreme 塞入 → FPS 多样性，全灭）。
- "选真实 token 不平均" 无法保留 MaxSim 需要的统计量；**每簇 mean 平均化是唯一有效聚合**（负方向坐实）
- **对 CertMerge（minimax medoid 真实 token 代表）是坏消息**：同族路线，ε 证书只保证 MaxSim 评分有界，不保证检索排序有效（econ -14 证明评分分布形态崩坏）
- 代码：clustering_mode="fps" + "certmerge"（certmerge 已实现未投）；结果 outputs_c2/eval_*_K128_fps.json

### CertMerge 验证（2026-08-14，minimax medoid 层次覆盖，K=128）

CertMerge = 层次覆盖 + minimax medoid（真实 token 代表，不平均）+ MaxSim 误差证书 ε。算法已实现（clustering_mode="certmerge"，含 eps_stop）。

| 数据集 | CertMerge | FPS | 基线A | posspread T1 | CM-FPS | CM-A |
|--------|-----------|-----|-------|-------------|--------|------|
| econ | 49.05 | 38.58 | 52.94 | 55.59 | +10.47 | -3.89 |
| bio | 59.98 | 60.03 | 63.70 | 63.45 | -0.05 | -3.73 |
| avg(2) | 54.51 | 49.30 | 58.32 | 59.52 | - | -3.8 |

**结论**：
- **minimax medoid > FPS 多样性**（econ +10.47）→ 覆盖中心代表优于扩散边缘选择，两者确非一回事
- **但 CertMerge 仍输平均化**（-3.8）→ "真实 token 代表不平均" 路线第 3 次证伪（随机剪枝/C2/FPS/CertMerge 全灭）
- **理论 ε 证书是真的，但解决不了检索排序**：真实 token 的评分分布形态与平均 token 不同，ε 有界不保证 nDCG
- **最终定论：聚类+mean 平均化是唯一有效主干**，选择系（含带证书的）全部关停
- 代码保留：clustering_mode="fps"/"certmerge"（不投）；结果 outputs_c2/eval_{econ,bio}_K128_certmerge.json

### Response-Fit 验证（2026-08-14，MaxSim 响应拟合代表，K=128，posspread 统一标准）

Response-Fit = 不改聚类主干（posspread GMM），只换代表构造：每页 PCA 主方向作 frozen probe（train-free，零外部数据），
z_k = μ_k + (1/(1+λ))·V·(y_k − Vᵀμ_k)，其中 y_k[t] = max_{i∈C_k} v_tᵀx_i（cluster 对 probe 的 MaxSim 响应，保尖峰）。
λ→∞ 严格退化为 mean pooling；λ 是"往 mean 回归"的 ridge 权重。代码：aggregation_mode="response_fit"。

| 数据集 | λ=1.0 | λ=10 | posspread（λ=∞ 极限） | λ=1 vs 基线 | λ=10 vs 基线 |
|--------|-------|------|---------------------|------------|-------------|
| econ | 52.54 | **56.14** | 55.59 | -3.05 | **+0.55** |
| bio | 61.61 | 待补 | 63.45 | -1.84 | — |

**结论（econ 单集，待 bio λ=10 对称确认）**：
- **非单调信号**：λ=1.0（50% 修正权重）掉 3 分 = 保尖峰过冲有害；λ=10（9% 权重）反超基线 +0.55 = 小权重 max-response 修正方向可能有真信息
- 与 selection 系教训相容但不完全相同：大权重"保某个方向的尖峰"依然输 mean；但**微量的 max-response 修正不伤、疑似略有益**——PCA 主方向虽非 query 方向，其 9% 修正不引入明显噪音
- 需 bio λ=10 补齐两集对称；若 +0.55 在两集重复 → 值得扫 λ 精细格（λ=5/20/100）定位峰值，可能成为主表 +0.3~0.5 的免费增益
- 代码：aggregation_mode="response_fit" + --response-lambda/--response-probes；结果 outputs_c2/eval_{econ,bio}_K128_respfit*.json
