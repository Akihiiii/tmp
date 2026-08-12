# HiCA-ColPali 项目配置

## 项目概述

HiCA-ColPali 是一个查询感知的训练方法，用于固定预算的视觉token压缩，基于ColQwen多向量文档检索架构。

## 关键路径配置

### 1. 项目根目录
```
PROJECT_ROOT=/media/M21TB/Xuan/StructComp
```

### 2. 基础模型路径

#### ColQwen3 模型（推荐使用）
```
MODEL_PATH=/media/M21TB/Xuan/models/models/colqwen3
```

**模型信息：**
- 模型名称：TomoroAI/tomoro-colqwen3-embed-4b
- 架构：ColQwen3
- 基座：Qwen/Qwen3-VL-4B-Instruct
- 嵌入维度：320
- 最大视觉token：1280
- 模型大小：~8.3GB (4B参数)
- 支持任务：文档检索、视频检索、多语言检索

#### ColQwen2.5 模型（备选）
如需使用 ColQwen2.5，请下载对应模型并更新配置文件。

### 3. 训练数据集路径

#### 主训练集（推荐）
```
DATA_ROOT=/media/derek631/SSD2TB/datasets/vidore/colpali_train_set_qas_balanced_20p_20260513
```

**数据集信息：**
- 样本数：118,195 训练样本
- 格式：Parquet (20个分片)
- 大小：42GB
- 语言：英文
- 包含列：image, query, answer, source 等
- 数据源：DocVQA, InfoVQA, TATDQA, arXivQA, 合成数据

#### 备选训练集
```
DATA_ROOT=/media/derek631/SSD2TB/datasets/vidore/colpali_train_set
```
- 样本数：更多样本
- 格式：Parquet (89个分片)
- 更大的数据集

### 4. 评估数据集路径

#### ViDoRe V1 评估集
```
/media/derek631/SSD2TB/datasets/vidorev1
```

#### ViDoRe V2 评估集
```
/media/derek631/SSD2TB/datasets/vidorev2
```
包含：economics_reports, esg_reports, biomedical_lectures 等

#### ViDoRe V3 评估集（最新）
```
/media/derek631/SSD2TB/datasets/vidorev3
```
包含：computer_science, energy, finance_en, finance_fr, hr, industrial, pharmaceuticals, physics

#### VisRAG 测试集
```
/media/derek631/SSD2TB/datasets/visrag_ret_test
```
包含：InfoVQA, ChartQA, SlideVQA, MP-DocVQA, ArxivQA, PlotQA

## 配置文件示例

### hica_colqwen3_gmm.yaml 配置

```yaml
variables:
  project_root: /media/M21TB/Xuan/StructComp
  run_name: hica_colqwen3_gmm_balanced20
  dataset_root: /media/derek631/SSD2TB/datasets/vidore/colpali_train_set_qas_balanced_20p_20260513
  model_path: /media/M21TB/Xuan/models/models/colqwen3
  python_bin: /usr/bin/python3  # 根据实际环境调整

train_defaults:
  model_path: "{model_path}"
  train_dataset_path: "{dataset_root}"
  # 其他训练参数见配置文件
```

## 快速开始

### 1. 安装依赖
```bash
pip install -e .[eval,dev]
```

### 2. 修改配置文件
编辑 `configs/hica_colqwen3_gmm.yaml`，设置上述路径变量。

### 3. 开始训练
```bash
python scripts/train/run_yaml_pipeline.py --config configs/hica_colqwen3_gmm.yaml
```

### 4. 评估模型
```bash
python scripts/eval/run_vidore2.py \
  --model-name-or-path /path/to/model_or_lora_adapter \
  --suite v2 \
  --compressed-tokens 128 \
  --max-visual-tokens 1280 \
  --gmm-cosine-soft-temperature 0.2 \
  --gmm-cosine-soft-weight-mode pmax
```

## Conda 环境

### 推荐环境
```
conda activate colpali_xfx
```

### 环境信息
- **环境名称**: `colpali_xfx`
- **Python 版本**: 3.12.12
- **PyTorch 版本**: 2.2.0+cu118
- **CUDA 版本**: 11.8
- **Transformers**: 4.57.6
- **PEFT**: 0.17.1
- **Datasets**: 4.5.0

### Python 路径
```bash
# 在配置文件中设置
python_bin: /home/derek631/anaconda3/envs/colpali_xfx/bin/python
```

或使用环境变量：
```bash
export PYTHON_BIN=/home/derek631/anaconda3/envs/colpali_xfx/bin/python
```

### 激活环境
```bash
conda activate colpali_xfx
```

## 环境要求

- ✅ Python 3.12.12 (>= 3.10)
- ✅ PyTorch 2.2.0 (>= 2.2.0)
- ✅ Transformers 4.57.6 (>= 4.57.0, < 4.58.0)
- ✅ PEFT 0.17.1 (>= 0.14.0, < 0.18.0)
- ✅ CUDA 11.8 支持
- 充足的磁盘空间（模型 + 数据集约 50GB+）
- Conda 环境：**colpali_xfx** ✅

## 注意事项

1. **模型路径**：本地模型路径已验证，可直接使用
2. **数据集格式**：训练数据集包含所需的 `image` 和 `query` 列
3. **GPU内存**：建议使用多GPU（配置默认4卡），每卡需要足够显存
4. **训练配置**：默认使用 LoRA 微调，减少显存占用

## 长任务运行规范（重要）

本机通过远程 SSH 连接使用，**断网会导致当前终端会话与挂在其上的后台任务一起丢失**。因此：

1. **所有长任务（训练、ViDoRe 评估、批量实验等）必须用 tmux 托管**，不得直接挂在前台或依赖单个 SSH 会话存活。
2. 标准用法：
   ```bash
   # 新建会话跑任务（进程由 tmux 守护，SSH 断连不影响）
   tmux new -s evals "你的长命令"
   # 或在已有会话内执行
   tmux new -s evals
   # 然后里面运行长命令
   ```
3. 断网重连后恢复查看：
   ```bash
   tmux attach -t evals          # 看实时输出
   tail -f /tmp/xxx.log          # 或读重定向的日志文件
   ```
4. **长任务输出一律重定向到日志文件**（如 `> /tmp/xxx.log 2>&1 &`），便于断连后检查与排查。
5. 多 GPU 并行实验用一个启动脚本统一投到 tmux（参考 `/tmp/launch_evals.sh` 的模式：按 `CUDA_VISIBLE_DEVICES` 分配 0-3 卡，各自后台 + 日志文件）。
6. 强烈建议把 Claude Code 会话本身也放进 tmux（`ssh 连接 → tmux attach -t claude || tmux new -s claude → claude`），断网重连后对话与任务上下文不丢。

## 相关文档

- [METHOD.md](METHOD.md) - 方法详解
- [docs/reproduction.md](docs/reproduction.md) - 复现指南
- [docs/config_reference.md](docs/config_reference.md) - 配置参考
