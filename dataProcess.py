import torch
import torch.utils.data as tud
from Utils import *
from scipy.ndimage import zoom
import cv2

try:
    from torch import irfft
    from torch import rfft
except ImportError:
    from torch.fft import irfft2
    from torch.fft import rfft2
    def rfft(x, d):
        t = rfft2(x, dim = (-d))
        return torch.stack((t.real, t.imag), -1)
    def irfft(x, d, signal_sizes):
        return irfft2(torch.complex(x[:,:,0], x[:,:,1]), s = signal_sizes, dim = (-d))

class houston_dataset(tud.Dataset):
    def __init__(self, opt, HR_HSI, HR_MSI, istrain = True):
        super(houston_dataset, self).__init__()
        # self.path = opt.data_path
        self.istrain  =  istrain
        self.factor = opt.sf  #下采样倍数
        if istrain:
            self.num = opt.trainset_num
            self.file_num = 7
            self.sizeI = opt.sizeI
        else:
            self.num = opt.testset_num
            self.file_num = 7
            self.sizeI = opt.sizeI
        self.HR_HSI, self.HR_MSI = HR_HSI, HR_MSI

    def __getitem__(self, index):
        if self.istrain == True:
            index1   = random.randint(0, self.file_num-1)
        else:
            index1 = index

        HR_HSI = self.HR_HSI[:,:,:,index1]
        HR_MSI = self.HR_MSI[:,:,:,index1]

        px      = random.randint(0, 512-self.sizeI)
        py      = random.randint(0, 512-self.sizeI)
        hr_hsi  = HR_HSI[px:px + self.sizeI:1, py:py + self.sizeI:1, :]
        hr_msi  = HR_MSI[px:px + self.sizeI:1, py:py + self.sizeI:1, :]

        if self.istrain == True:
            rotTimes = random.randint(0, 3)
            vFlip    = random.randint(0, 1)
            hFlip    = random.randint(0, 1)

            # Random rotation
            for j in range(rotTimes):
                hr_hsi  =  np.rot90(hr_hsi)
                hr_msi  =  np.rot90(hr_msi)

            # Random vertical Flip
            for j in range(vFlip):
                hr_hsi = hr_hsi[:, ::-1, :].copy()
                hr_msi = hr_msi[:, ::-1, :].copy()

            # Random horizontal Flip
            for j in range(hFlip):
                hr_hsi = hr_hsi[::-1, :, :].copy()
                hr_msi = hr_msi[::-1, :, :].copy()
        lr_hsi = gaussian_blur_and_downsample_hsi(hr_hsi, factor=32)

        hr_hsi = torch.FloatTensor(hr_hsi.copy()).permute(2,0,1).unsqueeze(0)
        hr_msi = torch.FloatTensor(hr_msi.copy()).permute(2,0,1).unsqueeze(0)
        lr_hsi = torch.FloatTensor(lr_hsi.copy()).permute(2, 0, 1).unsqueeze(0)

        lr_hsi = torch.FloatTensor(lr_hsi)

        hr_hsi = hr_hsi.squeeze(0)
        hr_msi = hr_msi.squeeze(0)
        lr_hsi = lr_hsi.squeeze(0)

        return lr_hsi, hr_msi, hr_hsi

    def __len__(self):
        return self.num



def gaussian_blur_and_downsample_hsi(hsi_data,factor):

    height, width, bands = hsi_data.shape
    blurred_bands = []
    for band in range(bands):
        single_band = hsi_data[:, :, band]
        blurred_band = cv2.GaussianBlur(single_band, (5, 5), 2)
        blurred_bands.append(blurred_band)
    blurred_hsi = np.stack(blurred_bands, axis=2)
    downsampled_hsi = zoom(blurred_hsi, (1 / factor, 1 / factor, 1), order=1)

    return downsampled_hsi


