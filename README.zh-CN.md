# SEMF-Net 复现

一个可复现的 SEMF-Net 高光谱/多光谱图像融合实现，包含近似的模拟数据生成
流程以及训练/评估脚本。

## 概述

网络将低分辨率高光谱图像（LR-HSI）与高分辨率多光谱图像（HR-MSI）融合，
重建高分辨率高光谱立方体。仓库包含：

| 路径 | 作用 |
|---|---|
| `method.py` | 训练脚本使用的 SEMF-Net 模型 |
| `Models.py` | SEME、PTNFormer、DSA、SEE、DAIF 等模块 |
| `model/transformer.py` | transformer 组件 |
| `prepare_simulated_data.py` | 生成 HR-HSI / LR-HSI / HR-MSI 三元组 |
| `simulated_dataset.py` | HDF5 数据集读取 |
| `train_paper.py` | 论文风格的训练入口 |
| `reproduction_preflight.py` | 只读的数据与前向检查 |
| `final_compare.py` | 与 bicubic、PCA 基线对比 |
| `final_benchmark.py` | 固定协议的基准与消融 |
| `data_simulation_notes.md` | 数据布局与近似说明 |
| `TRAINING_GUIDE.md` | 参数、续训、AMP 与验证细节 |

生成的光谱响应函数是近似的：论文没有公开 Nikon D700、WorldView-2 和
IKONOS-2 的响应矩阵。因此本仓库的结果只能作为近似复现报告，不能当作论文
原始数值。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据布局

按 `data_simulation_notes.md` 的说明把原始文件放到 `raw_data/organized/`，
然后生成模拟数据：

```bash
python prepare_simulated_data.py
```

生成的数据写入 `simulated_v1/`，不纳入版本控制。

## 快速开始

先检查数据和前向过程：

```bash
python reproduction_preflight.py
python train_paper.py --dataset harvard --out runs/harvard_smoke --check-only
```

小预算训练：

```bash
python train_paper.py --dataset harvard --out runs/harvard_smoke \
  --epochs 2 --samples 32 --batch-size 2 --device cuda
```

论文规模配置：

```bash
python train_paper.py --dataset harvard --out runs/harvard_s1 \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda --amp
```

其他场景使用 `--dataset houston` 或 `--dataset paviau`。每个 run 会写入
`config.json`、`split.json`、`epochs.csv`、`last.pt` 和 `best.pt`。

从最后一个完整 epoch 续训：

```bash
python train_paper.py --dataset harvard --out runs/harvard_s1 \
  --resume runs/harvard_s1/last.pt \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

## 评估

`final_compare.py` 在固定的 Houston 场景上评估模型和插值基线；
`final_benchmark.py` 运行固定协议对比和轻量 CNN 消融。两个脚本都要求本地
已有数据和 checkpoint，具体文件与指标定义见 `TRAINING_GUIDE.md`。

旧的 `evaluate_houston_synthetic.py` 使用早期的数据和 checkpoint 协议，
与新 run 不兼容。

## 状态

仓库包含完整实现、数据生成和训练/评估入口。它不包含论文原始数据集、完整
训练日志，也不声称复现论文指标。仓库中的 Houston 文件不是论文完整的 HIF
场景，PaviaU 在可用文件中有 102 个波段，WV3 的网络路径尚未实现。

## 许可证

MIT，见 [LICENSE](LICENSE)。
