"""Fixed-protocol benchmark for SEMF-Net and lightweight baselines.
Runs fixed patch evaluation, three-seed LiteCNN training, and inference ablations.
"""
from pathlib import Path
import json,time,random,copy
import numpy as np, torch, cv2, h5py
from scipy.io import loadmat
from torch.utils.data import Dataset,DataLoader
from baselines import LiteFusionCNN,bicubic,pca_injection
from method import MyModule
from evaluate_houston_synthetic import metrics
import torch.nn as nn
ROOT=Path(__file__).resolve().parent
def cube():
 p=ROOT/'raw_data/organized/Houston/Houston18.mat'
 try:x=loadmat(p)['ori_data']
 except NotImplementedError:
  with h5py.File(p) as f:x=np.array(f['ori_data'])
 x=x.astype('float32').transpose(1,2,0); idx=np.linspace(0,x.shape[2]-1,46).round().astype(int); x=x[:,:,idx]; x=(x-x.min())/(x.max()-x.min()+1e-8); return x[:928,:192]
def pair(x,y,z):
 hr=x[y:y+64,z:z+64]; rgb=np.stack([hr[:,:,:15].mean(2),hr[:,:,15:31].mean(2),hr[:,:,31:].mean(2)],2); lr=np.stack([cv2.resize(cv2.GaussianBlur(hr[:,:,b],(5,5),2),(2,2),interpolation=cv2.INTER_LINEAR) for b in range(46)],2); return lr,rgb,hr
def patches(x,train=True):
 coords=[(0,0),(0,64),(64,0),(64,64),(128,0),(128,64),(192,0),(192,64)] if train else [(256,0),(256,64),(320,0),(320,64)]
 return [pair(x,y,z) for y,z in coords]
class P(Dataset):
 def __init__(self,a):self.a=a
 def __len__(self):return len(self.a)
 def __getitem__(self,i):return tuple(torch.from_numpy(q.transpose(2,0,1)) for q in self.a[i])
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def score(m,items,dev):
 m.eval(); vals=[]; total=0
 with torch.no_grad():
  for lr,rgb,hr in items:
   a,b=lr.unsqueeze(0).to(dev),rgb.unsqueeze(0).to(dev)
   if dev.type=='cuda': torch.cuda.synchronize()
   t=time.perf_counter(); out=m(a,b)
   if dev.type=='cuda': torch.cuda.synchronize()
   total+=time.perf_counter()-t; vals.append(metrics(hr.numpy().transpose(1,2,0),out.cpu().numpy()[0].transpose(1,2,0)))
 keys=vals[0]; return {k:float(np.mean([v[k] for v in vals])) for k in keys}|{'seconds_per_patch':total/len(vals)}
class ZeroEdge(nn.Module):
 def __init__(self,c):super().__init__();self.c=c
 def forward(self,x):return torch.zeros(x.shape[0],self.c,x.shape[2],x.shape[3],device=x.device,dtype=x.dtype)
class SimpleFuse(nn.Module):
 def forward(self,f,spa,spe):return f
def ablate(m,name):
 m=copy.deepcopy(m)
 if name=='w/o SEME':m.speEdge=nn.Identity()
 if name=='w/o SEE':
  for n in ['egde1','egde2','egde3','egde4']: setattr(m,n,ZeroEdge(3))
 if name=='w/o Ptnformer':
  for n in ['vit1','vit2','vit3','vit4']: setattr(m,n,nn.Identity())
 if name=='w/o DAIF':
  for n in ['densfuse1','densfuse2','densfuse3','densfuse4']: setattr(m,n,SimpleFuse())
 return m
def main():
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); x=cube(); tr=patches(x,True); te=patches(x,False); results={'protocol':'fixed synthetic Houston patches; same train/test patches for all methods','seeds':[1,2,3],'train_patches':len(tr),'test_patches':len(te),'device':str(dev),'methods':{}}
 # deterministic non-trained baselines
 for n,fn in [('Bicubic',bicubic),('PCA-injection',pca_injection)]:
  class W(nn.Module):
   def forward(self,a,b,fn=fn):return fn(a,b)
  results['methods'][n]=score(W().to(dev),[(a,b,c) for a,b,c in map(lambda q:tuple(torch.from_numpy(v.transpose(2,0,1)) for v in q),te)],dev)
 # author's unadapted checkpoint
 original=torch.load(ROOT/'Checkpoint/r32/houston/model_best.pth',map_location=dev,weights_only=False).to(dev).eval()
 results['methods']['SEMF-Net original']=score(original,[tuple(torch.from_numpy(v.transpose(2,0,1)) for v in q) for q in te],dev)
 results['methods']['SEMF-Net original']['parameters']=sum(q.numel() for q in original.parameters())
 # three seed CNN runs with exactly the same train patches and budget
 cnn=[]
 for s in [1,2,3]:
  seed(s); m=LiteFusionCNN(46,3).to(dev); dl=DataLoader(P(tr),batch_size=2,shuffle=True); opt=torch.optim.Adam(m.parameters(),1e-3); t=time.perf_counter();
  for _ in range(5):
   for a,b,c in dl:
    a,b,c=a.to(dev),b.to(dev),c.to(dev); loss=torch.nn.functional.l1_loss(m(a,b),c); opt.zero_grad();loss.backward();opt.step()
  z=score(m,[tuple(v for v in q) for q in [(torch.from_numpy(a.transpose(2,0,1)),torch.from_numpy(b.transpose(2,0,1)),torch.from_numpy(c.transpose(2,0,1))) for a,b,c in te]],dev); z.update({'train_seconds':time.perf_counter()-t,'parameters':sum(q.numel() for q in m.parameters())});cnn.append(z)
 results['methods']['LiteCNN']={k:float(np.mean([z[k] for z in cnn])) for k in cnn[0] if isinstance(cnn[0][k],(int,float))}; results['methods']['LiteCNN']['runs']=cnn
 base=torch.load(ROOT/'Checkpoint/houston_fast_full_tuned.pth',map_location=dev,weights_only=False).to(dev).eval(); results['methods']['SEMF-Net fast-tuned']=score(base,[tuple(torch.from_numpy(v.transpose(2,0,1)) for v in q) for q in te],dev); results['methods']['SEMF-Net fast-tuned']['parameters']=sum(q.numel() for q in base.parameters())
 for n in ['w/o SEME','w/o SEE','w/o Ptnformer','w/o DAIF']:
  results['methods'][n]=score(ablate(base,n),[tuple(torch.from_numpy(v.transpose(2,0,1)) for v in q) for q in te],dev)
 out=ROOT/'result/final_benchmark.json'; out.write_text(json.dumps(results,indent=2),encoding='utf8');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
