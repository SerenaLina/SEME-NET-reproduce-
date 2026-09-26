import torch.utils.data as tud
import argparse
from Utils import *
from dataProcess import houston_dataset
import matplotlib as mpl
mpl.use('Agg')
import numpy as np


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="PyTorch Code for HSI Fusion")
parser.add_argument('--data_path', default='./data/houston/', type=str, help='path of the testing data')
parser.add_argument("--sizeI", default=512, type=int, help='the size of trainset')
parser.add_argument("--testset_num", default=7, type=int, help='total number of testset')
parser.add_argument("--batch_size", default=1, type=int, help='Batch size')
parser.add_argument("--sf", default=32, type=int, help='Scaling factor')
parser.add_argument("--seed", default=1, type=int, help='Random seed')
parser.add_argument("--kernel_type", default='gaussian_blur', type=str, help='Kernel type')
opt = parser.parse_args()
print(opt)

# key = 'Test.txt'
file_path = r'.\data\houston\test\Test.txt'
file_list = loadpath(file_path, shuffle=False)

HR_HSI, HR_MSI = prepare_houston_test(file_num=7)
dataset = houston_dataset(opt, HR_HSI, HR_MSI, istrain=False)

loader_train = tud.DataLoader(dataset, batch_size=opt.batch_size)

model = torch.load(r".\Checkpoint\r32\houston\model_best.pth", weights_only=False, map_location='cpu')
model = model.eval()
model = model.cuda() if torch.cuda.is_available() else model


psnr_total = 0
sam_total = 0
ergas_total = 0
ssim_total = 0
k = 0

for j, (LR, RGB, HR) in enumerate(loader_train):
    print(LR.shape, RGB.shape, HR.shape)
    with torch.no_grad():
        device = next(model.parameters()).device
        out = model(LR.to(device),RGB.to(device))
        result = out

    k = k + 1

    result = result.cpu().numpy()
    sio.savemat(r'.\result/{}.mat'.format(file_list[j]),
                {'out': np.squeeze(result, 0).transpose(1, 2, 0)})

print(k)
