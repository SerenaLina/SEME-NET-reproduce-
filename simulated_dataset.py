"""Load the prepared triples without degrading an already degraded LR-HSI."""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class SimulatedDataset(Dataset):
    def __init__(self, root, dataset, split):
        self.files=sorted((Path(root)/dataset/split).glob('*.h5'))
        if not self.files: raise FileNotFoundError((root,dataset,split))
    def __len__(self): return len(self.files)
    def __getitem__(self,index):
        with h5py.File(self.files[index]) as f:
            values=[torch.from_numpy(np.ascontiguousarray(f[k][:].transpose(2,0,1)))
                    for k in ('lr','rgb','hsi')]
            mask=torch.from_numpy(f['mask'][:])
        return (*values,mask)
