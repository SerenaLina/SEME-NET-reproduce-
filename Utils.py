import numpy as np
import scipy.io as sio
import os
import glob
import torch
import torch.nn as nn
import skimage.measure as measure
import torch.nn.functional as F
import cv2
import random
import re
import math
import h5py



def dataparallel(model, ngpus, gpu0=0):
    if ngpus==0:
        assert False, "only support gpu mode"
    gpu_list = list(range(gpu0, gpu0+ngpus))
    assert torch.cuda.device_count() >= gpu0 + ngpus
    if ngpus > 1:
        if not isinstance(model, torch.nn.DataParallel):
            model = torch.nn.DataParallel(model, gpu_list).cuda()
        else:

            model = model.cuda()
    elif ngpus == 1:
        model = model.cuda()
    return model

def findLastCheckpoint(save_dir):
    file_list = glob.glob(os.path.join(save_dir, 'model_*.pth'))
    if file_list:
        epochs_exist = []
        for file_ in file_list:
            result = re.findall(".*model_(.*).pth.*", file_)
            epochs_exist.append(int(result[0]))
        initial_epoch = max(epochs_exist)
    else:
        initial_epoch = 0
    return initial_epoch



def loadpath(pathlistfile,shuffle=True):
    fp = open(pathlistfile)
    pathlist = fp.read().splitlines()
    fp.close()
    if shuffle==True:
        random.shuffle(pathlist)
    return pathlist


def prepare_houston_data(file_num):
    HR_HSI = np.zeros((((512,512,46,file_num))))
    HR_MSI = np.zeros((((512,512,3,file_num))))
    for root, dirs, files in os.walk(r'.\data\houston\train\gt/'):
        for j in range(file_num):
            i = j
            data = sio.loadmat(r'.\data\houston\train\gt/' + files[i])
            HR_HSI[:, :, :, i] = data['hsi'][0:512,0:512,:]
            data = sio.loadmat(r'.\data\houston\train\ms/' + files[i])
            HR_MSI[:,:,:,i] = data['rgb'][0:512,0:512,:]
    return HR_HSI, HR_MSI

def prepare_houston_test(file_num):
    HR_HSI = np.zeros((((512,512,46,file_num))))
    HR_MSI = np.zeros((((512,512,3,file_num))))
    for root, dirs, files in os.walk(r'.\data\houston\test/gt/'):
        for j in range(file_num):
            i = j
            data = sio.loadmat(r'.\data\houston\test/gt/' + files[i])
            HR_HSI[:, :, :, i] = data['hsi'][0:512,0:512,:]
            data = sio.loadmat(r'.\data\houston\test/ms/' + files[i])
            HR_MSI[:,:,:,i] = data['rgb'][0:512,0:512,:]

    return HR_HSI, HR_MSI