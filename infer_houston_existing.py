"""Inference with the supplied Houston 46-channel checkpoint, no training."""
from pathlib import Path
import argparse, time
import numpy as np
from scipy.io import loadmat, savemat
import h5py
import cv2, torch
from method import MyModule

ROOT=Path(__file__).resolve().parent

def make_inputs(path, scale=32, max_h=928, max_w=192):
    try: d=loadmat(path); x=d['ori_data'].astype('float32')
    except NotImplementedError:
        with h5py.File(path,'r') as f: x=np.array(f['ori_data']).astype('float32')
    # source is bands x height x width
    if x.ndim != 3: raise ValueError(f'expected 3-D ori_data, got {x.shape}')
    x=np.transpose(x,(1,2,0))
    # remove two end bands to match the released Houston checkpoint
    idx=np.linspace(0,x.shape[2]-1,46).round().astype(int)
    x=x[:,:,idx]
    x=(x-x.min())/(x.max()-x.min()+1e-8)
    h=(min(x.shape[0],max_h)//scale)*scale; w=(min(x.shape[1],max_w)//scale)*scale
    x=x[:h,:w]
    rgb=np.stack([x[:,:,:15].mean(2),x[:,:,15:31].mean(2),x[:,:,31:].mean(2)],2)
    lr=np.stack([cv2.resize(cv2.GaussianBlur(x[:,:,b],(5,5),2),(w//scale,h//scale),interpolation=cv2.INTER_LINEAR) for b in range(46)],2)
    return torch.from_numpy(lr.transpose(2,0,1)).unsqueeze(0), torch.from_numpy(rgb.transpose(2,0,1)).unsqueeze(0), (h,w)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='raw_data/organized/Houston/Houston18.mat'); ap.add_argument('--checkpoint',default='Checkpoint/r32/houston/model_best.pth'); ap.add_argument('--output',default='result/houston_existing_inference.mat'); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); args=ap.parse_args()
    dev=torch.device(args.device); lr,rgb,shape=make_inputs(args.input)
    model=torch.load(args.checkpoint,map_location=dev,weights_only=False).to(dev).eval()
    with torch.no_grad():
        t=time.perf_counter(); out=model(lr.to(dev),rgb.to(dev)); elapsed=time.perf_counter()-t
    arr=out.cpu().numpy()[0].transpose(1,2,0)
    p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); savemat(p,{'out':arr,'shape':np.array(shape),'elapsed_seconds':elapsed})
    print(f'input LR={tuple(lr.shape)} HR-MSI={tuple(rgb.shape)} output={arr.shape} device={dev} time={elapsed:.3f}s saved={p}')

if __name__=='__main__': main()
