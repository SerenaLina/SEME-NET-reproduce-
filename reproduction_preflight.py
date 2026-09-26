"""Read-only data checks and forward-only readiness checks; never trains."""
from pathlib import Path
import json, hashlib, platform
import h5py, numpy as np, torch
from scipy.ndimage import zoom
import cv2
from method import MyModule

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'result/paper_preflight'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(1)
    report={'training_started':False,'python':platform.python_version(),
            'torch':torch.__version__,'cuda':torch.version.cuda,'datasets':{}}
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    report['device']=torch.cuda.get_device_name(0) if dev.type=='cuda' else 'cpu'
    for ds,c in [('harvard',31),('houston',46),('paviau',102)]:
        files=sorted((ROOT/'data/simulated_v1'/ds).rglob('*.h5'))
        records=[]
        for p in files:
            with h5py.File(p) as f:
                shape=f['hsi'].shape
                assert shape[2]==c
                assert f['rgb'].shape==(*shape[:2],3)
                assert f['lr'].shape==(shape[0]//32,shape[1]//32,c)
                assert np.allclose(f['response'][:].sum(0),1)
                finite=True
                for key in ('hsi','rgb','lr'):
                    for y in range(0,f[key].shape[0],128):
                        finite=finite and bool(np.isfinite(f[key][y:y+128]).all())
                assert finite
                mask=f['mask'][:]
                records.append({'path':str(p.relative_to(ROOT)),'shape':list(shape),
                                'valid_fraction':float(mask.mean()),'finite':finite})
            print('checked',ds,p.name,flush=True)
        # Reproduce authors' crop-then-degrade training input, rather than cutting
        # a precomputed full-image LR that has different sampling positions.
        p=next((ROOT/'data/simulated_v1'/ds/'train').glob('*.h5'))
        with h5py.File(p) as f:
            mask=f['mask'][:]; coords=[]
            for y in range(0,mask.shape[0]-95,32):
                for x in range(0,mask.shape[1]-95,32):
                    if mask[y:y+96,x:x+96].all(): coords.append((y,x))
            assert coords, 'No fully valid 96x96 patch'
            y,x=coords[0]
            hr=f['hsi'][y:y+96,x:x+96]; rgb=f['rgb'][y:y+96,x:x+96]
        lr=zoom(np.stack([cv2.GaussianBlur(hr[:,:,b],(5,5),2) for b in range(c)],2),
                (1/32,1/32,1),order=1)
        a=torch.from_numpy(lr.transpose(2,0,1).copy())[None].to(dev)
        b=torch.from_numpy(rgb.transpose(2,0,1).copy())[None].to(dev)
        model=MyModule(c,3,96).to(dev).eval()
        with torch.inference_mode(): pred=model(a,b)
        assert pred.shape==(1,c,96,96) and torch.isfinite(pred).all()
        report['datasets'][ds]={'files':records,'forward_shape':list(pred.shape),
            'forward_only':True,'parameters':sum(q.numel() for q in model.parameters()),
            'example_patch':{'file':str(p.relative_to(ROOT)),'yx':coords[0]},
            'checkpoint_status':'author 46-channel available, protocol mismatch' if ds=='houston' else 'no trained author weights'}
        del model,a,b,pred
    report['wv3']={}
    for name in ('valid_wv3.h5','test_wv3_OrigScale_multiExm1.h5'):
        with h5py.File(ROOT/'raw_data'/name) as f:
            report['wv3'][name]={k:list(v.shape) for k,v in f.items()}
    report['manifest_sha256']=hashlib.sha256((ROOT/'data/simulated_v1/manifest.json').read_bytes()).hexdigest()
    (OUT/'checks.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    config={'status':'STOP_BEFORE_TRAINING','seeds':[1,2,3],
      'paper':{'epochs':3000,'batch_size':32,'optimizer':'Adam','lr':1e-4,'loss':'L1','stages':4,'K':.5,'k':5},
      'author_code':{'patch':96,'samples_per_epoch':800,'scale':32,'betas':[.9,.999],'eps':1e-8,
        'augmentation':'random rot90, horizontal/vertical flips','degradation':'crop/augment then Gaussian 5x5 sigma2 and scipy zoom order1'},
      'training_steps_per_dataset':75000,
      'channels':{'harvard':31,'houston':46,'paviau':102},
      'wv3':{'input':'ms 8ch and pan 1ch','scale':4,'lms':'upsampled ms, not independent HR observation',
              'missing':'9000-pair train set; valid 1080 pairs only; native scale4 model adapter not supplied'},
      'evaluation':'use whole test scenes with stored LR; average scene metrics; report mask rule and clipping; no test-based tuning',
      'implementation':'preserve author network; do not silently replace partition module with guessed paper formula'}
    (OUT/'experiment_config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    print('STOP_BEFORE_TRAINING',flush=True)

if __name__=='__main__': main()
