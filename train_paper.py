"""Train SEMF-Net on simulated_v1. --check-only never constructs/trains a model."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cv2
import h5py
import numpy as np
from scipy.ndimage import zoom
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from method import MyModule

ROOT = Path(__file__).resolve().parent


def candidates(root, dataset, patch):
    files = sorted((root / dataset / 'train').glob('*.h5'))
    if not files:
        raise FileNotFoundError(root / dataset / 'train')
    train, valid = [], []
    channels = None
    for i, path in enumerate(files):
        with h5py.File(path) as f:
            mask = f['mask'][:].astype(bool)
            h, w, c = f['hsi'].shape
            if channels is not None and c != channels:
                raise ValueError('Inconsistent channels')
            channels = c
        if dataset == 'harvard':
            regions = [('val' if i >= len(files)-4 else 'train', 0, h, 0, w)]
        else:
            # Hold out a spatial strip within TRAIN data; 32 pixels guard.
            if w >= h:
                boundary = w-patch-32
                regions = [('train',0,h,0,boundary), ('val',0,h,boundary+32,w)]
            else:
                boundary = h-patch-32
                regions = [('train',0,boundary,0,w), ('val',boundary+32,h,0,w)]
        for split, y0, y1, x0, x1 in regions:
            target = train if split == 'train' else valid
            for y in range(y0,y1-patch+1,32):
                for x in range(x0,x1-patch+1,32):
                    if mask[y:y+patch,x:x+patch].all():
                        target.append([str(path.relative_to(root)),y,x])
    if not train or not valid:
        raise ValueError('No valid training/validation patches; reduce patch size.')
    return train, valid, channels


class Patches(Dataset):
    def __init__(self, root, coords, patch, count, seed, augment):
        self.root, self.coords, self.patch = root, coords, patch
        self.count, self.seed, self.augment, self.epoch = count, seed, augment, 0

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,index]))
        rec = self.coords[int(rng.integers(len(self.coords)))] if self.augment else self.coords[index]
        name,y,x = rec
        p = self.patch
        with h5py.File(self.root/name) as f:
            hr = f['hsi'][y:y+p,x:x+p].astype('float32')
            rgb = f['rgb'][y:y+p,x:x+p].astype('float32')
        if self.augment:
            k = int(rng.integers(4))
            hr, rgb = np.rot90(hr,k), np.rot90(rgb,k)
            for axis in (0,1):
                if rng.integers(2):
                    hr, rgb = np.flip(hr,axis), np.flip(rgb,axis)
        blur = np.stack([cv2.GaussianBlur(hr[:,:,b],(5,5),2) for b in range(hr.shape[2])],2)
        lr = zoom(blur,(1/32,1/32,1),order=1)
        return tuple(torch.from_numpy(np.ascontiguousarray(v.transpose(2,0,1))) for v in (lr,rgb,hr))


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=['harvard','houston','paviau'])
    parser.add_argument('--root',type=Path,default=ROOT/'data/simulated_v1')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=3000)
    parser.add_argument('--samples',type=int,default=800)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--patch',type=int,default=96)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--val-patches',type=int,default=64,help='Fixed validation subset limit')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--amp',action='store_true',help='Optional CUDA float16 autocast and gradient scaling')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    if args.patch < 32 or args.patch % 32 or min(args.epochs,args.samples,args.batch_size)<1:
        parser.error('patch must be a positive multiple of 32; budgets must be positive')
    root = args.root.resolve()
    train, valid, c = candidates(root,args.dataset,args.patch)
    if args.val_patches < 1: parser.error('--val-patches must be positive')
    if len(valid)>args.val_patches:
        ids=np.random.default_rng(2026).choice(len(valid),args.val_patches,replace=False)
        valid=[valid[i] for i in sorted(ids)]
    ds = Patches(root,train,args.patch,args.samples,args.seed,True)
    vd = Patches(root,valid,args.patch,len(valid),args.seed,False)
    sample = ds[0]
    assert sample[0].shape == (c,args.patch//32,args.patch//32)
    assert all(torch.isfinite(v).all() for v in sample)
    protocol = dict(dataset=args.dataset,channels=c,patch=args.patch,seed=args.seed,
                    train=train,validation=valid,validation_rule='all-valid patches; disjoint source files or 32px spatial guard',
                    manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())
    print(f'channels={c}, train candidates={len(train)}, validation patches={len(valid)}, shapes={[tuple(v.shape) for v in sample]}',flush=True)
    if args.check_only:
        print('CHECK ONLY: no model, optimizer, training or checkpoint writes')
        return
    device = torch.device(args.device)
    if args.amp and device.type!='cuda':
        parser.error('--amp needs CUDA')
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume or a new output directory')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model = MyModule(c,3,args.patch).to(device)
    for layer in model.modules():
        if isinstance(layer,(nn.Conv2d,nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(layer.weight)
    opt = torch.optim.Adam(model.parameters(),lr=args.lr,betas=(.9,.999),eps=1e-8)
    scaler = torch.amp.GradScaler('cuda',enabled=args.amp)
    start, best = 0, float('inf')
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if args.resume:
        ck = torch.load(args.resume,map_location='cpu',weights_only=True)
        if ck['protocol'] != protocol:
            raise ValueError('Resume protocol/data split mismatch')
        for k in ('samples','batch_size','lr','amp'):
            if ck['config'][k] != config[k]: raise ValueError(f'Resume setting mismatch: {k}')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        start, best = ck['epoch'], ck['best_val']
        torch.set_rng_state(ck['rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
    (args.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (args.out/'split.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    vl = DataLoader(vd,batch_size=1,num_workers=args.workers)
    for epoch in range(start,args.epochs):
        ds.epoch=epoch
        dl=DataLoader(ds,batch_size=args.batch_size,num_workers=args.workers,shuffle=False)
        model.train(); total=0.; n=0; sync(device); tick=time.perf_counter()
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        for lr,rgb,hr in dl:
            lr,rgb,hr=(v.to(device) for v in (lr,rgb,hr))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=args.amp):
                pred=model(lr,rgb); loss=(pred.float()-hr).abs().mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss; no checkpoint overwritten')
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total+=loss.item()*len(hr); n+=len(hr)
        sync(device); seconds=time.perf_counter()-tick
        peak=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0
        model.eval(); val=0.
        with torch.inference_mode():
            for lr,rgb,hr in vl:
                pred=model(lr.to(device),rgb.to(device))
                err=(pred-hr.to(device)).abs().mean()
                if not torch.isfinite(err): raise FloatingPointError('Nonfinite validation')
                val+=err.item()
        val/=len(vl); improved=val<best; best=min(best,val)
        ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best_val=best,
                config=config,protocol=protocol,rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        for name in (['last.pt','best.pt'] if improved else ['last.pt']):
            temp=args.out/(name+'.tmp'); torch.save(ck,temp); os.replace(temp,args.out/name)
        log=args.out/'epochs.csv'; new=not log.exists()
        with log.open('a',newline='',encoding='utf8') as f:
            writer=csv.writer(f)
            if new: writer.writerow(['epoch','train_l1','val_l1','train_seconds','peak_cuda_MiB'])
            writer.writerow([epoch+1,total/n,val,seconds,peak])
        print(f'epoch={epoch+1} train={total/n:.6f} val={val:.6f} train_s={seconds:.2f} peak_MiB={peak:.1f}',flush=True)


if __name__=='__main__':
    main()
