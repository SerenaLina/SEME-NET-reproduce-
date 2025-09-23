
from dataProcess import  houston_dataset
import torch.utils.data as tud
from torch import optim
import time
import datetime
import argparse
from torch.autograd import Variable
from Utils import *
from method import MyModule
from torch.optim.lr_scheduler import MultiStepLR


# os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


if __name__=="__main__":

    ## Model Config
    parser = argparse.ArgumentParser(description="PyTorch Code for HSI Fusion")
    parser.add_argument('--dataset', default='houston', type=str,
                        help='paviaU， harvard， WV3, houston')
    parser.add_argument("--sizeI", default=96, type=int, help='The image size of the training patches')
    parser.add_argument("--batch_size", default=32, type=int, help='Batch size')
    parser.add_argument("--trainset_num", default=800, type=int, help='The number of training samples of each epoch')#harvard-800/paviau-800/houston-800
    parser.add_argument("--sf", default=32, type=int, help='Scaling factor')
    parser.add_argument("--seed", default=1, type=int, help='Random seed')
    parser.add_argument("--kernel_type", default='gaussian_blur', type=str, help='Kernel type')
    opt = parser.parse_args()

    print("Random Seed: ", opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed(opt.seed)
    print(opt)

    if opt.dataset == 'harvard':
        hsi_bandnum = 31
        rgb_bandnum = 3
    if opt.dataset == 'paviaU':
        hsi_bandnum = 103
        rgb_bandnum = 3
    if opt.dataset == 'houston':
        hsi_bandnum = 46
        rgb_bandnum = 3

    ## New model
    print("===> New Model")
    model = MyModule(hsi_channels = hsi_bandnum, rgb_channels = rgb_bandnum, img_size=opt.sizeI)

    # 计算参数量
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数量: {total_trainable_params/ 1e6}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"所有参数量: {total_params/ 1e6}")
    ## set the number of parallel GPUs
    print("===> Setting GPU")
    model = dataparallel(model, 1)

    ## Initialize weight
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.xavier_uniform_(layer.weight)
        if isinstance(layer, nn.ConvTranspose2d):
            nn.init.xavier_uniform_(layer.weight)

    ## Load training data
    # ---------------------------------------------houston-----------------------------------------
    HR_HSI, HR_MSI = prepare_houston_data(file_num=7)
    dataset = houston_dataset(opt, HR_HSI, HR_MSI)

    ## Load trained model
    initial_epoch = findLastCheckpoint(save_dir=r".\Checkpoint\r32")
    if initial_epoch > 0:
        print('resuming by loading epoch %04d' % initial_epoch)
        model = torch.load(os.path.join(r".\Checkpoint\r32", 'model_%04d.pth' % initial_epoch))

    ## Loss function
    criterion = nn.L1Loss()

    ## optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.999), eps=1e-8)

    min_loss = float('inf')
    ## pipline of training
    for epoch in range(initial_epoch, 3000):
        model.train()
        loader_train = tud.DataLoader(dataset, num_workers=1, batch_size=opt.batch_size, shuffle=True)
        epoch_loss = 0
        start_time = time.time()
        for i, (LR, RGB, HR) in enumerate(loader_train):
            LR, RGB, HR = Variable(LR), Variable(RGB), Variable(HR)
            out = model(LR.cuda(),RGB.cuda())
            loss = criterion(out, HR.cuda())
            epoch_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i % 20 == 0:
                for param_group in optimizer.param_groups:
                    current_lr = param_group['lr']
                print('%4d %4d/%4d lr=%.5f loss = %.10f time = %s' % (
                    epoch + 1, i, len(dataset)// opt.batch_size, current_lr, epoch_loss / ((i+1) * opt.batch_size), datetime.datetime.now()))

        elapsed_time = time.time() - start_time
        print('epcoh=%4d , loss = %.10f , time = %4.2f s' % (epoch + 1, epoch_loss / len(dataset), elapsed_time))

        if epoch_loss < min_loss:
            min_loss = epoch_loss
            print('===========>  epcoh=%4d, 保存当前模型' % (epoch + 1))
            torch.save(model, r".\Checkpoint\r32\model_best.pth")





