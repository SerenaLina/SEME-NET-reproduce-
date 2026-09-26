from pathlib import Path
import argparse, torch
from torch.utils.data import DataLoader
from approx_reproduce import HarvardApprox
from baselines import LiteFusionCNN

ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=20); p.add_argument('--samples',type=int,default=800); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--patch',type=int,default=64); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--out',default='Checkpoint/lite_cnn.pth'); a=p.parse_args()
 files=sorted((ROOT/'raw_data/organized/Harvard/CZ_hsdb').glob('*.mat')); ds=HarvardApprox(files,a.patch,a.samples); dl=DataLoader(ds,batch_size=a.batch_size,shuffle=True)
 dev=torch.device(a.device); m=LiteFusionCNN(31,3).to(dev); opt=torch.optim.Adam(m.parameters(),1e-4); lossfn=torch.nn.L1Loss()
 for e in range(a.epochs):
  total=0
  for lr,rgb,hr in dl:
   lr,rgb,hr=lr.to(dev),rgb.to(dev),hr.to(dev); loss=lossfn(m(lr,rgb),hr); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()
  print(f'epoch {e+1}/{a.epochs} loss={total/len(dl):.6f}')
 Path(a.out).parent.mkdir(exist_ok=True,parents=True); torch.save(m.state_dict(),a.out); print('saved',a.out)
if __name__=='__main__': main()
