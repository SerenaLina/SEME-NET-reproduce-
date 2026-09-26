"""Evaluate the supplied checkpoint on a synthetic self-consistency Houston setup."""
from pathlib import Path
import argparse, time, json
import numpy as np, torch, cv2, h5py
from scipy.io import loadmat, savemat
from skimage.metrics import structural_similarity

from method import MyModule

ROOT=Path(__file__).resolve().parent
def load_cube(p):
    try: x=loadmat(p)['ori_data']
    except NotImplementedError:
        with h5py.File(p,'r') as f: x=np.array(f['ori_data'])
    x=np.asarray(x,dtype='float32').transpose(1,2,0)
    idx=np.linspace(0,x.shape[2]-1,46).round().astype(int); x=x[:,:,idx]
    x=(x-x.min())/(x.max()-x.min()+1e-8)
    h=(min(x.shape[0],928)//32)*32; w=(min(x.shape[1],192)//32)*32
    return x[:h,:w]
def metrics(ref,pred):
    pred=np.clip(pred,0,1); ref=np.clip(ref,0,1); d=pred-ref
    rmse=float(np.sqrt(np.mean(d*d))); psnr=float(10*np.log10(1/(np.mean(d*d)+1e-12)))
    sam=float(np.mean(np.arccos(np.clip(np.sum(ref*pred,2)/(np.linalg.norm(ref,axis=2)*np.linalg.norm(pred,axis=2)+1e-8),-1,1))))*180/np.pi
    band_rmse=np.sqrt(np.mean(d*d,axis=(0,1)))
    ergas=float(100/32*np.sqrt(np.mean((band_rmse/(np.mean(ref,axis=(0,1))+1e-8))**2)))
    cc=float(np.mean([np.corrcoef(ref[:,:,b].ravel(),pred[:,:,b].ravel())[0,1] for b in range(ref.shape[2])]))
    ss=float(np.mean([structural_similarity(ref[:,:,b],pred[:,:,b],data_range=1) for b in range(ref.shape[2])]))
    # UIQI, averaged over bands (global form)
    ui=[]
    for b in range(ref.shape[2]):
        a=ref[:,:,b].ravel(); q=pred[:,:,b].ravel(); ma=a.mean(); mq=q.mean(); va=a.var(); vq=q.var(); cov=np.mean((a-ma)*(q-mq)); ui.append(4*cov*ma*mq/((va+vq)*(ma*ma+mq*mq)+1e-12))
    return dict(PSNR_dB=psnr,SSIM=ss,SAM_deg=sam,RMSE=rmse,ERGAS=ergas,CC=cc,UIQI=float(np.mean(ui)))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--output',default='result/houston_synthetic_metrics.json'); args=ap.parse_args()
    ref=load_cube(ROOT/'raw_data/organized/Houston/Houston18.mat'); h,w,_=ref.shape
    rgb=np.stack([ref[:,:,:15].mean(2),ref[:,:,15:31].mean(2),ref[:,:,31:].mean(2)],2)
    lr=np.stack([cv2.resize(cv2.GaussianBlur(ref[:,:,b],(5,5),2),(w//32,h//32),interpolation=cv2.INTER_LINEAR) for b in range(46)],2)
    dev=torch.device(args.device); model=torch.load(ROOT/'Checkpoint/houston_fast_full_tuned.pth',map_location=dev,weights_only=False).to(dev).eval()
    with torch.no_grad():
        t=time.perf_counter(); out=model(torch.from_numpy(lr.transpose(2,0,1)).unsqueeze(0).to(dev),torch.from_numpy(rgb.transpose(2,0,1)).unsqueeze(0).to(dev)); elapsed=time.perf_counter()-t
    pred=out.cpu().numpy()[0].transpose(1,2,0); m=metrics(ref,pred); m.update({'device':str(dev),'inference_seconds':elapsed,'reference_shape':list(ref.shape),'protocol':'synthetic self-consistency; not paper test protocol'})
    p=ROOT/args.output; p.parent.mkdir(exist_ok=True,parents=True); p.write_text(json.dumps(m,indent=2),encoding='utf-8'); savemat(ROOT/'result/houston_synthetic_eval.mat',{'reference':ref,'prediction':pred,'lr':lr,'rgb':rgb}); print(json.dumps(m,indent=2))
if __name__=='__main__': main()
