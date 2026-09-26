"""Build paired HIF data; approximate responses are NOT measured sensor SRFs."""
from pathlib import Path
import json
import numpy as np
import h5py, cv2
from scipy.io import loadmat
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data/simulated_v1'

def response(c):
    # Normalized band coordinates: avoids inventing unavailable wavelength metadata.
    t = np.linspace(0, 1, c)
    r = np.exp(-0.5*((t[:, None]-np.array([.75,.5,.25]))/.12)**2)
    return (r/r.sum(0)).astype('float32')

def save(dataset, split, name, x, mask=None):
    h,w,c = x.shape
    h,w = h//32*32,w//32*32
    x = np.asarray(x[:h,:w],dtype='float32')
    if mask is None: mask = np.ones((h,w),bool)
    mask = mask[:h,:w].astype(bool)
    assert np.isfinite(x).all() and mask.any()
    # Fixed scale for each sample; preserve spectral ratios, no per-band normalization.
    scale = float(np.max(x[mask]))
    x = np.maximum(x,0)/max(scale,1e-8)
    r = response(c)
    rgb = x @ r
    blur = np.stack([cv2.GaussianBlur(x[:,:,i],(5,5),2) for i in range(c)],2)
    lr = zoom(blur,(1/32,1/32,1),order=1).astype('float32')
    p = OUT/dataset/split/(name+'.h5'); p.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(p,'w') as f:
        for k,a in dict(hsi=x,rgb=rgb,lr=lr,mask=mask,response=r).items():
            f.create_dataset(k,data=a,compression='lzf')
        f.attrs['normalization_scale']=scale
        f.attrs['response_kind']='approximate Gaussian normalized-band RGB; not sensor-calibrated'
        f.attrs['layout']='HWC'; f.attrs['scale_factor']=32
    with h5py.File(p) as f:
        assert f['lr'].shape == (h//32,w//32,c)
        assert f['rgb'].shape == (h,w,3)
        assert np.isfinite(f['lr'][:]).all()
    return dict(file=str(p.relative_to(OUT)),shape=[h,w,c],scale=scale)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    entries=[]
    files=sorted((ROOT/'raw_data/organized/Harvard/CZ_hsdb').glob('*.mat'))
    order=np.random.default_rng(2026).permutation(len(files))
    train=set(order[:35].tolist())
    for i,p in enumerate(files):
        d=loadmat(p); x=d['ref']; mask=d['lbl']>0
        # Center crop consistent with paper size, retain mask rather than changing geometry.
        y,z=(x.shape[0]-1024)//2,(x.shape[1]-1024)//2
        entries.append(save('harvard','train' if i in train else 'test',p.stem,
                            x[y:y+1024,z:z+1024],mask[y:y+1024,z:z+1024]))
        print('Harvard',i+1,len(files),flush=True)
    x=loadmat(ROOT/'raw_data/organized/PaviaU/paviaU.mat')['ori_data']
    # 256x256 upper-left test ROI; train only below row 288, with a 32px guard.
    entries.append(save('paviau','test','roi',x[:256,:256]))
    entries.append(save('paviau','train','region',x[288:608,:320]))
    with h5py.File(ROOT/'raw_data/organized/Houston/Houston18.mat') as f:
        # MATLAB v7.3 stores axes reversed: logical shape is 210 x 954 x 48.
        x=np.array(f['ori_data']).transpose(2,1,0)
    indices=np.linspace(0,47,46).round().astype(int)
    x=x[:,:,indices]
    entries.append(save('houston','train','region',x[:192,:576]))
    entries.append(save('houston','test','region',x[:192,608:928]))
    manifest=dict(seed=2026,entries=entries,houston_indices_zero_based=indices.tolist(),
      caveats=['No measured sensor SRFs available: Gaussian band-coordinate approximation.',
       'Harvard calib.txt has 31 values, not a 31x3 RGB response; not used as Nikon SRF.',
       'PaviaU keeps actual 102 bands; Houston is only a cropped scene, not paper full scene.',
       'HR-HSI generates both observations. No upsampling used to invent reference detail.',
       'Harvard center crop and random 35/15 split are our recorded choices.',
       'Per-sample scale is synthetic benchmark normalization, not blind deployment calibration.'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('DONE',len(entries),flush=True)

if __name__=='__main__': main()
