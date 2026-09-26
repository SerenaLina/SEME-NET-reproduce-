"""Approximate SEMF-Net reproduction using the available Harvard database.

The paper's network upsamples by 32x, so this loader samples 2x2 LR patches
and 64x64 HR targets by default.  MSI is synthesized from three broad spectral
groups; this is an engineering reproduction, not the unpublished sensor matrix.
"""
from pathlib import Path
import argparse, random
import numpy as np
from scipy.io import loadmat
import cv2, torch
from torch.utils.data import Dataset, DataLoader
from method import MyModule

ROOT=Path(__file__).resolve().parent
class HarvardApprox(Dataset):
    def __init__(self, files, patch=64, n=800, scale=32):
        self.files=files; self.patch=patch; self.n=n; self.scale=scale
    def __len__(self): return self.n
    def __getitem__(self, i):
        d=loadmat(random.choice(self.files)); x=d['ref'].astype('float32');
        x=(x-x.min())/(x.max()-x.min()+1e-8)
        h,w,_=x.shape; p=self.patch; y=random.randrange(0,h-p+1); z=random.randrange(0,w-p+1)
        hr=x[y:y+p,z:z+p]
        # broad RGB response over the 31 bands (420..720nm)
        rgb=np.stack([hr[:,:,0:10].mean(2),hr[:,:,10:21].mean(2),hr[:,:,21:31].mean(2)],2)
        lr=np.stack([cv2.resize(cv2.GaussianBlur(hr[:,:,b],(5,5),2),(p//self.scale,p//self.scale),interpolation=cv2.INTER_LINEAR) for b in range(31)],2)
        return torch.from_numpy(lr.transpose(2,0,1)), torch.from_numpy(rgb.transpose(2,0,1)), torch.from_numpy(hr.transpose(2,0,1))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=1); ap.add_argument('--samples',type=int,default=32); ap.add_argument('--batch-size',type=int,default=1); ap.add_argument('--patch',type=int,default=64); ap.add_argument('--out',default='Checkpoint/approx_harvard.pth'); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); args=ap.parse_args()
    files=sorted((ROOT/'raw_data'/'organized'/'Harvard'/'CZ_hsdb').glob('*.mat'))
    if not files: raise FileNotFoundError('Harvard .mat files not found')
    ds=HarvardApprox(files,args.patch,args.samples); dl=DataLoader(ds,batch_size=args.batch_size,shuffle=True)
    dev=torch.device(args.device); model=MyModule(31,3,args.patch).to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-4); lossfn=torch.nn.L1Loss()
    model.train()
    for ep in range(args.epochs):
        total=0
        for lr,rgb,hr in dl:
            lr,rgb,hr=lr.to(dev),rgb.to(dev),hr.to(dev); pred=model(lr,rgb); loss=lossfn(pred,hr); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()
        print(f'epoch {ep+1}/{args.epochs} loss={total/len(dl):.6f}')
    Path(args.out).parent.mkdir(parents=True,exist_ok=True); torch.save({'state_dict':model.state_dict(),'channels':31,'scale':32},args.out); print('saved',args.out)

if __name__=='__main__': main()
