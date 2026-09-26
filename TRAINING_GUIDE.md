# SEMF-Net 手动启动指南

入口：`D:\SEMF-Net\train_paper.py`。支持已有 simulated_v1 的 Harvard、Houston、PaviaU；不支持缺失4倍网络与完整训练集的WV3。本轮仅进行了check-only，没有启动训练。既有数据的近似SRF、102波段PaviaU、裁剪Houston等偏差见data_simulation_notes.md。

## 1. 打开PowerShell，设置环境

```powershell
Set-Location D:\SEMF-Net
$py = 'D:\Optical-SAR\.venv\Scripts\python.exe'
& $py -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## 2. 无训练检查

```powershell
& $py train_paper.py --dataset houston --out runs/houston_s1 --check-only
& $py train_paper.py --dataset harvard --out runs/harvard_s1 --check-only
& $py train_paper.py --dataset paviau --out runs/paviau_s1 --check-only
```

该模式只检查文件、生成划分、读取和退化一个样本，不创建模型/优化器、不写权重。期望LR尺寸C×3×3，MSI尺寸3×96×96，参考C×96×96。

## 3. 先手动启动小预算训练

```powershell
& $py -u train_paper.py --dataset houston --out runs/houston_smoke --epochs 2 --samples 32 --batch-size 2 --device cuda
```

这是实际训练。确认loss有限、生成best.pt与last.pt后，再启动正式实验。smoke结果仅用于检查，不能视为论文成绩。推荐先观察epochs.csv中的训练秒数和峰值显存，再选择batch。脚本默认FP32；可添加`--amp`降低CUDA训练开销，但它改变数值精度，日志配置会保留该选项。

## 4. 接近论文预算的独立训练

以下命令从随机初始化训练全网络，不冻结、不加载Houston权重迁移：

```powershell
& $py -u train_paper.py --dataset harvard --out runs/harvard_s1 --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
& $py -u train_paper.py --dataset houston --out runs/houston_s1 --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
& $py -u train_paper.py --dataset paviau --out runs/paviau_s1 --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

逐条运行，不建议同时占用一张GPU。默认patch96、L1、Adam lr1e-4、betas(0.9,0.999)、eps1e-8。800样本按epoch重采样，32为batch时每epoch25步，共75000步/数据集。训练前随机旋转翻转，再Gaussian5×5/sigma2、scipy zoom(order1)下采样32倍。每个patch全有效，因此普通L1不包含掩膜无效像素。

显存不足则换新输出目录并降低batch，例如`--batch-size 4 --amp`。这会改变更新次数与batch相关行为，不等效于论文batch32；没有把梯度累积伪装成完全相同设置。原SEE模块使用CPU/OpenCV边缘提取，AMP不会消除这部分瓶颈。

## 5. 训练/验证/测试隔离

脚本仅读取simulated_v1下train目录。Harvard从既有35训练图像中按文件名固定留最后4幅验证，31幅训练；与论文35幅全训练不同，是显式验证策略。Houston/PaviaU在已有训练区域长边末尾保留一个patch宽的验证条带，与训练相隔32像素。每32像素网格枚举全有效patch；同一split内部允许重叠，两split不重叠。验证最多64个固定patch（采样种子2026），`--val-patches`可修改。test目录不会参与优化或选模。

## 6. 输出与续训

每个run保存：

- config.json：所有启动参数。
- split.json：精确文件/patch坐标、通道、数据manifest哈希。
- epochs.csv：epoch、train_l1、val_l1、train_seconds、peak_cuda_MiB。
- last.pt：最后完成epoch的model/optimizer/scaler/RNG状态。
- best.pt：验证L1最小的checkpoint。

```powershell
& $py -u train_paper.py --dataset houston --out runs/houston_s1 --resume runs/houston_s1/last.pt --epochs 3000 --samples 800 --batch-size 32 --seed 1 --device cuda
```

epochs是总目标，不是追加量。保持原seed、patch、batch、samples、lr、AMP与划分一致。中断后从最后完整epoch恢复；未完成epoch重新运行。建议原目录续训以保留日志。数据manifest哈希不代替每个HDF5内容哈希，续训前不要修改数据文件。验证best按未经裁剪输出L1选择；测试评价的裁剪/掩膜规则需另行固定。

## 7. 三随机种子

将正式命令seed分别改为1、2、3，同时换到s1/s2/s3输出目录。划分固定不变，仅初始化、训练采样与dropout随机性改变。脚本关闭cuDNN benchmark并设置deterministic，但不保证跨GPU/库版本逐位一致。

## 8. 权重加载与完成后交付

新文件是训练状态字典，不能用旧脚本把torch.load结果当作完整模型：

```python
import torch
from method import MyModule
ck = torch.load('runs/houston_s1/best.pt', map_location='cpu', weights_only=True)
c = ck['protocol']['channels']
model = MyModule(c, 3, ck['protocol']['patch'])
model.load_state_dict(ck['model'])
model.eval()
```

训练结束保留整个run目录；随后才在独立test数据上收集PSNR/SSIM/SAM等及同步计时。不要直接使用旧evaluate_houston_synthetic.py：它读取旧数据协议和旧checkpoint路径。当前指南不声称旧评估入口已支持新run。
