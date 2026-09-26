import json,time
from pathlib import Path
import numpy as np, torch, cv2
from scipy.io import loadmat
from baselines import bicubic,pca_injection
from evaluate_houston_synthetic import load_cube,metrics
ROOT=Path(__file__).resolve().parent
def main():
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ref=load_cube(ROOT/'raw_data/organized/Houston/Houston18.mat'); h,w,c=ref.shape; rgb=np.stack([ref[:,:,:15].mean(2),ref[:,:,15:31].mean(2),ref[:,:,31:].mean(2)],2); lr=np.stack([cv2.resize(cv2.GaussianBlur(ref[:,:,b],(5,5),2),(w//32,h//32),interpolation=cv2.INTER_LINEAR) for b in range(c)],2); lt=torch.from_numpy(lr.transpose(2,0,1)).unsqueeze(0).to(dev); rt=torch.from_numpy(rgb.transpose(2,0,1)).unsqueeze(0).to(dev); out={}
 for n,fn in [('Bicubic',bicubic),('PCA-injection',pca_injection)]:
  with torch.no_grad(): t=time.perf_counter(); y=fn(lt,rt); sec=time.perf_counter()-t
  out[n]={**metrics(ref,y.cpu().numpy()[0].transpose(1,2,0)),'seconds':sec,'parameters':0}
 for n,ck in [('SEMF-Net original','Checkpoint/r32/houston/model_best.pth'),('SEMF-Net fast-tuned','Checkpoint/houston_fast_full_tuned.pth')]:
  m=torch.load(ROOT/ck,map_location=dev,weights_only=False).to(dev).eval(); params=sum(x.numel() for x in m.parameters())
  with torch.no_grad(): t=time.perf_counter(); y=m(lt,rt); sec=time.perf_counter()-t
  out[n]={**metrics(ref,y.cpu().numpy()[0].transpose(1,2,0)),'seconds':sec,'parameters':params}
 p=ROOT/'result/final_comparison.json'; p.write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
