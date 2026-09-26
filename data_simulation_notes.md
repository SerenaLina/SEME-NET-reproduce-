# 三个模拟数据集的生成说明

运行 `D:\Optical-SAR\.venv\Scripts\python.exe prepare_simulated_data.py`，结果写入 `data/simulated_v1`，不覆盖原始数据。固定种子 2026，manifest.json 保存全部文件、尺寸、归一化系数及 Houston 波段索引。

每个 HDF5 包含 hsi（参考 HR-HSI）、rgb（合成 HR-MSI）、lr（LR-HSI）、mask（有效像素）及 response（实际使用的 C×3 矩阵）。数组采用 HWC，float32；mask 为布尔值。SimulatedDataset 返回 CHW 张量，顺序为 lr、rgb、hsi、mask。测试指标须使用 mask，训练不得将无效掩膜像素作为监督目标。

空间退化遵循作者 dataProcess.py 的实际顺序：逐波段 OpenCV 5×5 GaussianBlur，sigma=2，再用 scipy.ndimage.zoom(order=1) 下采样32倍。这里没有把低分辨率数据放大后当作高分辨率真值。

HR-MSI = HR-HSI @ response。当前响应是归一化波段坐标上的三个高斯函数，中心按 R/G/B 排列为 0.75/0.5/0.25、宽度0.12，各列和为1。这是明确可复现的宽波段近似，不是 Nikon D700、WorldView-2、IKONOS-2 的实测响应，也不声称对应其实际波长。未来可用真实的 C×3 响应矩阵替换。Harvard calib.txt 只有31个标定系数，不能推导唯一的三通道RGB响应，故没有擅自扩展或重复校准 ref。

Harvard：中心裁剪1024×1024，按固定种子分35幅训练/15幅测试，保留lbl有效掩膜。PaviaU：保留实际102波段，左上256×256测试，行288:608、列0:320训练，留32像素间隔。Houston：按MATLAB v7.3反序存储还原为210×954×48，保留46个记录的索引；192×576训练，间隔32列后192×320测试。Houston不是论文1202×4172完整场景，不能生成论文的14个独立512×512区域。PaviaU缺失的第103波段没有凭空补造。

模型上采样负责把LR输入恢复到HR输入的空间网格，不能弥补原始场景覆盖不足。新Harvard需31通道模型，PaviaU需102通道模型；Houston文件仅在张量维度上兼容已有46通道权重，其通道语义与模拟响应仍可能存在域差异。旧推理脚本使用的轴顺序和近似响应不同，不可将其checkpoint评估数值直接混入本协议。

本次完成数据构造，未重新训练模型。这是论文模拟思路的可复现近似实现，不是作者未公开预处理的唯一还原。
