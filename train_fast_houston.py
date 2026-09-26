"""Low-cost domain adaptation of the supplied Houston checkpoint."""
from pathlib import Path
import argparse, time
import numpy as np, torch, cv2, h5py
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader
from method import MyModule
from evaluate_houston_synthetic import metrics

ROOT=Path(__file__).resolve().parent
class HoustonSynth(Dataset):
 def __init__(self,path,n=64,patch=64):
  try: x=loadmat(path)['ori_data']
  except NotImplementedError:
   with h5py.File(path,'r') as f: x=np.array(f['ori_data'])
  x=x.astype('float32').transpose(1,2,0); idx=np.linspace(0,x.shape[2]-1,46).round().astype(int); x=x[:,:,idx]; x=(x-x.min())/(x.max()-x.min()+1e-8); self.x=x; self.n=n; self.p=patch
 def __len__(self): return self.n
 def __getitem__(self,i):
  h,w,_=self.x.shape; p=self.p; y=np.random.randint(0,h-p+1); z=np.random.randint(0,w-p+1); hr=self.x[y:y+p,z:z+p]; rgb=np.stack([hr[:,:,:15].mean(2),hr[:,:,15:31].mean(2),hr[:,:,31:].mean(2)],2); lr=np.stack([cv2.resize(cv2.GaussianBlur(hr[:,:,b],(5,5),2),(p//32,p//32),interpolation=cv2.INTER_LINEAR) for b in range(46)],2); return torch.from_numpy(lr.transpose(2,0,1)),torch.from_numpy(rgb.transpose(2,0,1)),torch.from_numpy(hr.transpose(2,0,1))
def main():
 p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=10); p.add_argument('--samples',type=int,default=64); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--patch',type=int,default=64); p.add_argument('--lr',type=float,default=1e-5); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--checkpoint',default='Checkpoint/r32/houston/model_best.pth'); p.add_argument('--out',default='Checkpoint/houston_fast_tuned.pth'); p.add_argument('--unfreeze-all',action='store_true'); a=p.parse_args()
 dev=torch.device(a.device); ds=HoustonSynth(ROOT/'raw_data/organized/Houston/Houston18.mat',a.samples,a.patch); dl=DataLoader(ds,batch_size=a.batch_size,shuffle=True); m=torch.load(ROOT/a.checkpoint,map_location=dev,weights_only=False).to(dev)
 if not a.unfreeze_all:
  for n,q in m.named_parameters(): q.requires_grad=any(k in n for k in ['densfuse','out_conv'])
 opt=torch.optim.Adam((q for q in m.parameters() if q.requires_grad),lr=a.lr); scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda'); lossfn=torch.nn.L1Loss(); m.train()
 for e in range(a.epochs):
  total=0; t=time.perf_counter()
  for lr,rgb,hr in dl:
   lr,rgb,hr=lr.to(dev),rgb.to(dev),hr.to(dev); opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=dev.type=='cuda'): loss=lossfn(m(lr,rgb),hr)
   scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); total+=loss.item()
  print(f'epoch {e+1}/{a.epochs} loss={total/len(dl):.6f} time={time.perf_counter()-t:.2f}s')
 Path(a.out).parent.mkdir(exist_ok=True,parents=True); torch.save(m,a.out); print('saved',a.out)
if __name__=='__main__': main()
