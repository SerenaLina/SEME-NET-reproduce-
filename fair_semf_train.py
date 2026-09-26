from pathlib import Path
import json,random,time
import numpy as np,torch
from torch.utils.data import DataLoader
from final_benchmark import cube,patches,P,score,seed
ROOT=Path(__file__).resolve().parent
def main():
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); tr=P(patches(cube(),True)); te=[tuple(torch.from_numpy(v.transpose(2,0,1)) for v in q) for q in patches(cube(),False)]; allr=[]
 for s in [1,2,3]:
  seed(s); m=torch.load(ROOT/'Checkpoint/r32/houston/model_best.pth',map_location=dev,weights_only=False).to(dev); 
  for n,p in m.named_parameters(): p.requires_grad=any(k in n for k in ['densfuse','out_conv'])
  opt=torch.optim.Adam((p for p in m.parameters() if p.requires_grad),1e-5); dl=DataLoader(tr,batch_size=2,shuffle=True); t=time.perf_counter(); m.train()
  for _ in range(5):
   for a,b,c in dl:
    a,b,c=a.to(dev),b.to(dev),c.to(dev); loss=torch.nn.functional.l1_loss(m(a,b),c); opt.zero_grad(set_to_none=True); loss.backward();opt.step()
  z=score(m,te,dev); z.update({'seed':s,'train_seconds':time.perf_counter()-t,'parameters':sum(p.numel() for p in m.parameters())});allr.append(z); torch.save(m,ROOT/f'Checkpoint/fair_semf_seed{s}.pth')
 print(json.dumps(allr,indent=2)); (ROOT/'result/fair_semf_runs.json').write_text(json.dumps(allr,indent=2),encoding='utf8')
if __name__=='__main__':main()
