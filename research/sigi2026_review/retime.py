"""Re-time the 15 embeddings (7 repeats after one warm-up) and the AWSRE
overhead (feature extraction + prediction of all 15 strategies) on test
contexts. Usage: python retime.py HOST_DIR CONTEXTS_PKL MODEL_JOBLIB
(HOST_DIR holds the original host files named as in split_manifest.csv)."""
import sys, time, numpy as np, pandas as pd, joblib, cv2
from PIL import Image
REPO=str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path.insert(0,REPO)
from watermarking.registry import create_watermarker
from core.feature_extraction import extract_host_features, extract_watermark_features
C=pd.read_pickle(sys.argv[2])
m,feats=joblib.load(sys.argv[3])
REP=7; rows=[]; over=[]
for f in sorted(__import__('os').listdir(sys.argv[1])):
    rgb=np.asarray(Image.open(sys.argv[1]+'/'+f).convert('RGB'),dtype=np.uint8)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    ctxs=C[C.image_name==f]
    for _,c in ctxs.iterrows():
        wmname=c.watermark_name.replace('logo.jpg','13_logo.png')
        wm=np.asarray(Image.open(f'{REPO}/assets/watermark_bank/{wmname}').convert('L').resize((32,32),Image.NEAREST))
        wm=(wm>127).astype(np.uint8)
        # overhead: features + prediction + selection
        ov=[]
        for r in range(REP):
            t0=time.perf_counter()
            hf=extract_host_features(rgb); wf=extract_watermark_features(wm)
            t1=time.perf_counter()
            X=pd.DataFrame([c[feats[:-4]].to_dict()|{'alpha':a,'m_DCT':float(mm=='DCT'),'m_DCT-SVD':float(mm=='DCT-SVD'),'m_DWT':float(mm=='DWT')} for mm in ['DCT','DCT-SVD','DWT'] for a in [10,15,20,25,30]])[feats]
            P=m.predict(X)
            t2=time.perf_counter()
            ov.append((t1-t0,t2-t1))
        over.append(dict(ctx_id=c.ctx_id,feat=np.median([o[0] for o in ov]),infer=np.median([o[1] for o in ov])))
        for mm in ['DCT','DCT-SVD','DWT']:
            for a in [10,15,20,25,30]:
                w=create_watermarker(mm,alpha=float(a)); w.embed(gray,wm)  # warm-up
                for r in range(REP):
                    t0=time.perf_counter(); res=w.embed(gray,wm)
                    rows.append(dict(ctx_id=c.ctx_id,method=mm,alpha=a,rep=r,t=float(getattr(res,'runtime',time.perf_counter()-t0)),twall=time.perf_counter()-t0))
    print(f,flush=True)
pd.DataFrame(rows).to_csv('results/retiming_20_contexts.csv',index=False); pd.DataFrame(over).to_csv('results/overhead_20_contexts.csv',index=False)
