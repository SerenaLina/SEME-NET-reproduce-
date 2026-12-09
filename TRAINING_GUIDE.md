# SEMF-Net 训练指南

入口是 `train_paper.py`。支持已有 `simulated_v1` 数据的 Harvard、Houston 和
PaviaU；WV3 需要额外的 4 倍网络和完整的 9000 对训练集，当前没有实现。
近似 SRF、102 波段 PaviaU、裁剪 Houston 等偏差见 `data_simulation_notes.md`。

## 1. 环境

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

依赖见 `requirements.txt`。

## 2. 无训练检查

```bash
python train_paper.py --dataset houston --out runs/houston_s1 --check-only
python train_paper.py --dataset harvard --out runs/harvard_s1 --check-only
python train_paper.py --dataset paviau --out runs/paviau_s1 --check-only
```

该模式只检查文件、生成划分、读取并退化一个样本，不创建模型或优化器，也不写
权重。期望 LR 尺寸为 C×3×3，MSI 尺寸为 3×96×96，参考为 C×96×96。

## 3. 小预算训练

```bash
python -u train_paper.py --dataset houston --out runs/houston_smoke \
  --epochs 2 --samples 32 --batch-size 2 --device cuda
```

这是实际训练。确认 loss 有限、生成 `best.pt` 和 `last.pt` 后，再启动正式
实验。smoke 结果仅用于检查流程，不能当作论文成绩。建议先观察 `epochs.csv`
中的训练秒数和峰值显存，再选择 batch。脚本默认 FP32；可以加 `--amp` 降低
显存占用，但它改变数值精度，配置会记录该选项。

## 4. 接近论文预算的训练

以下命令从随机初始化训练全网络，不冻结、不加载 Houston 权重：

```bash
python -u train_paper.py --dataset harvard --out runs/harvard_s1 \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
python -u train_paper.py --dataset houston --out runs/houston_s1 \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
python -u train_paper.py --dataset paviau --out runs/paviau_s1 \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

逐条运行，不要在同一张 GPU 上同时跑多个数据集。默认 patch 96、L1 损失、
Adam lr 1e-4、betas (0.9, 0.999)、eps 1e-8。800 样本按 epoch 重采样，
batch 32 时每 epoch 25 步，共 75000 步/数据集。训练前做随机旋转翻转，再做
Gaussian 5×5 / sigma 2、scipy zoom(order 1) 32 倍下采样。每个 patch 全有效，
因此普通 L1 不包含掩膜无效像素。

显存不足时换新输出目录并降低 batch，例如 `--batch-size 4 --amp`。这会改变
更新次数和与 batch 相关的行为，不等效于论文的 batch 32；脚本没有用梯度累积
伪装成相同设置。原 SEE 模块使用 CPU/OpenCV 边缘提取，AMP 不会消除这部分
瓶颈。

## 5. 训练/验证/测试隔离

脚本只读取 `simulated_v1` 下的 `train` 目录。Harvard 从既有 35 幅训练图像中
按文件名固定留最后 4 幅验证，31 幅训练；论文使用 35 幅全部训练。Houston 和
PaviaU 在已有训练区域长边末尾保留一个 patch 宽的验证条带，与训练区相隔 32
像素。每 32 像素网格枚举全有效 patch；同一 split 内允许重叠，两个 split 不
重叠。验证最多 64 个固定 patch（采样种子 2026），可用 `--val-patches` 修改。
`test` 目录不参与优化或选模。

## 6. 输出与续训

每个 run 保存：

- `config.json`：全部启动参数。
- `split.json`：精确文件 / patch 坐标、通道、数据 manifest 哈希。
- `epochs.csv`：epoch、train_l1、val_l1、train_seconds、peak_cuda_MiB。
- `last.pt`：最后完成 epoch 的 model / optimizer / scaler / RNG 状态。
- `best.pt`：验证 L1 最小的 checkpoint。

```bash
python -u train_paper.py --dataset houston --out runs/houston_s1 \
  --resume runs/houston_s1/last.pt \
  --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

`epochs` 是总目标，不是追加量。保持原 seed、patch、batch、samples、lr、AMP
和划分一致。中断后从最后一个完整 epoch 恢复；未完成的 epoch 会重新运行。
建议在原目录续训以保留日志。数据 manifest 哈希不能代替每个 HDF5 的内容
哈希，续训前不要修改数据文件。best 按未经裁剪输出的 L1 选择；测试评价的
裁剪/掩膜规则需要另行固定。

## 7. 三随机种子

把正式命令的 seed 分别改为 1、2、3，并换到 s1/s2/s3 输出目录。划分保持
不变，只有初始化、训练采样和 dropout 的随机性改变。脚本关闭 cuDNN
benchmark 并设置 deterministic，但不保证跨 GPU 或库版本逐位一致。

## 8. 加载权重

训练产物是状态字典，不能直接 `torch.load` 成完整模型：

```python
import torch
from method import MyModule

ck = torch.load("runs/houston_s1/best.pt", map_location="cpu", weights_only=True)
channels = ck["protocol"]["channels"]
model = MyModule(channels, 3, ck["protocol"]["patch"])
model.load_state_dict(ck["model"])
model.eval()
```

## 9. 评估

训练结束后保留整个 run 目录，再在独立 test 数据上收集 PSNR / SSIM / SAM
等指标和同步计时。`final_compare.py` 和 `final_benchmark.py` 使用固定协议；
旧的 `evaluate_houston_synthetic.py` 读取旧数据协议和旧 checkpoint 路径，
不适用于新 run。
