"""HPatches Table 1 with normalized linear DLT on the 3px GT correspondences."""
from pathlib import Path
import json
import numpy as np
import torch
import evaluate as ev

def normalize(p):
    center=p.mean(axis=0)
    scale=np.sqrt(2)/np.linalg.norm(p-center,axis=1).mean()
    T=np.array([[scale,0,-scale*center[0]],[0,scale,-scale*center[1]],[0,0,1]])
    return ev.warp(p,T),T

def dlt(p,q):
    p,P=normalize(p); q,Q=normalize(q)
    x=np.c_[p,np.ones(len(p))]
    z=np.zeros_like(x)
    A=np.concatenate([np.c_[x,z,-q[:,0,None]*x],np.c_[z,x,-q[:,1,None]*x]])
    _,_,V=np.linalg.svd(A,full_matrices=len(p)==4)
    return np.linalg.inv(Q)@V[-1].reshape(3,3)@P

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    det=ev.RaCo(max_num_keypoints=1024,ranker=False,covariance_estimator=False).eval().cuda()
    root=Path('data/hpatches-sequences-release')
    out=Path('results/hpatches_linear'); out.mkdir(exist_ok=True)
    rows=[]
    def extract(path):
        im,T=ev.resize_short(ev.read(path))
        return ev.features(det,im,'cuda')['keypoints'],im.shape,T
    for scene in sorted(root.iterdir()):
        if scene.name in ev.IGNORED or not (scene/'1.ppm').exists(): continue
        p,s,P=extract(scene/'1.ppm')
        h,w=s[:2]; corners=np.array([[0,0],[w,0],[w,h],[0,h]])
        for i in range(2,7):
            q,t,Q=extract(scene/f'{i}.ppm')
            gt=Q@np.loadtxt(scene/f'H_1_{i}')@np.linalg.inv(P)
            _,a,b,_=ev.geometry(p,q,gt,s,t)
            err=float('inf')
            if len(a)>=4:
                value=np.linalg.norm(ev.warp(corners,dlt(p[a],q[b]))-ev.warp(corners,gt),axis=1).mean()
                if np.isfinite(value): err=float(value)
            rows.append(dict(scene=scene.name,target=i,error=err))
        ev.save_csv(out/'pairs.csv',rows)
    assert len(rows)==540
    x=np.r_[0,np.sort([r['error'] for r in rows])]; y=np.arange(len(x))/len(rows)
    auc=[float(np.trapezoid(np.r_[y[x<t],y[np.searchsorted(x,t)-1]],np.r_[x[x<t],t])/t*100) for t in (1,3)]
    (out/'summary.json').write_text(json.dumps(dict(auc=auc,pairs=len(rows)),indent=2))
if __name__=='__main__': run()
