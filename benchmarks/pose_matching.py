"""README relative-pose benchmarks. Resume only using the same configuration."""
import argparse
import csv
import json
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import torch
from matching import ALIKED, LightGlue, poselib, ev


def pairs(root, dataset):
    if dataset == 'scannet1500':
        for line in (root/'pairs_calibrated.txt').read_text().splitlines():
            a,b,*fields=line.split()
            k0,k1=np.asarray(fields[:18],float).reshape(2,3,3)
            rt=np.asarray(fields[18:],float)
            if len(rt)==16:
                rt=rt.reshape(4,4)[:3]
            else:
                rt=np.column_stack((rt[:9].reshape(3,3),rt[9:]))
            yield root/a,root/b,k0,k1,rt
    else:
        views={}
        for line in (root/'views.txt').read_text().splitlines():
            name,*fields=line.split()
            pose=np.eye(4)
            pose[:3,:3]=np.asarray(fields[:9],float).reshape(3,3)
            pose[:3,3]=np.asarray(fields[9:12],float)
            intr=list(map(float,fields[15:]))
            if fields[12]=='SIMPLE_PINHOLE': f,cx,cy=intr; fx=fy=f
            elif fields[12]=='PINHOLE': fx,fy,cx,cy=intr
            else: raise ValueError(fields[12])
            views[name]=(pose,np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]))
        for line in (root/'pairs.txt').read_text().splitlines():
            a,b=line.split()
            t0,k0=views[a]; t1,k1=views[b]
            yield root/'images'/a,root/'images'/b,k0,k1,(t1@np.linalg.inv(t0))[:3]


def camera(K,shape):
    h,w=shape
    return dict(model='PINHOLE',width=w,height=h,params=[K[0,0],K[1,1],K[0,2],K[1,2]])


def error(R,t,gt):
    cos_r=(np.trace(R@gt[:,:3].T)-1)/2
    t=t.flatten(); g=gt[:,3]
    cos_t=abs(t@g)/(np.linalg.norm(t)*np.linalg.norm(g))
    return float(np.degrees(np.arccos(np.clip(min(cos_r,cos_t),-1,1))))


@torch.inference_mode()
def run(dataset):
    root=Path('data')/dataset
    jobs=list(pairs(root,dataset))
    assert len(jobs)==1500
    dest=Path('results')/dataset
    dest.mkdir(exist_ok=True)
    output=dest/'pairs.csv'
    rows=list(csv.DictReader(output.open())) if output.exists() else []
    det=ev.RaCo(max_num_keypoints=2048,ranker=False,covariance_estimator=False).eval().cuda()
    desc=ALIKED().eval().cuda()
    match=LightGlue(features='raco-aliked',depth_confidence=-1,width_confidence=-1).eval().cuda()
    @lru_cache(maxsize=16)
    def extract(path):
        im=ev.read(path); h,w=im.shape[:2]
        scale=1600/max(h,w) if dataset=='megadepth1500' else 1
        nh,nw=round(h*scale),round(w*scale)
        x=ev.tensor(cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA),'cuda')
        pred=det.extract(x)
        pred['descriptors']=desc.describe(pred['keypoints'],x,resize=None)
        return pred,np.diag([nw/w,nh/h,1]),(nh,nw)
    for index,(a,b,K0,K1,gt) in enumerate(jobs):
        if index<len(rows): continue
        u,S0,s0=extract(a); v,S1,s1=extract(b)
        K0=S0@K0; K1=S1@K1
        pred=match({'image0':u,'image1':v})
        ids=pred['matches0'][0]; valid=ids>=0
        p=u['keypoints'][0,valid].cpu().numpy(); q=v['keypoints'][0,ids[valid]].cpu().numpy()
        row=dict(index=index,image0=str(a.relative_to(root)),image1=str(b.relative_to(root)),matches=len(p),opencv=float('inf'),poselib=float('inf'))
        if len(p)>=5:
            th=0.5 if dataset=='megadepth1500' else 1.0
            est,info=poselib.estimate_relative_pose(p,q,camera(K0,s0),camera(K1,s1),{'max_epipolar_error':th,'seed':0})
            if info['num_inliers']>=5: row['poselib']=error(est.R,est.t,gt)
            pn=cv2.undistortPoints(p[:,None],K0,None); qn=cv2.undistortPoints(q[:,None],K1,None)
            E,mask=cv2.findEssentialMat(pn,qn,np.eye(3),cv2.RANSAC,0.99999,th/np.mean([K0[0,0],K0[1,1],K1[0,0],K1[1,1]]))
            if E is not None:
                best=0
                for M in np.vsplit(E,len(E)//3):
                    n,R,t,_,_=cv2.recoverPose(M,pn,qn,np.eye(3),distanceThresh=1e9,mask=mask.copy())
                    if n>best: best=n; row['opencv']=error(R,t,gt)
        with output.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row)
            if index==0: writer.writeheader()
            writer.writerow(row)
        rows.append(row)
        if index%50==0: print(index,flush=True)
    summary={}
    for method in ['opencv','poselib']:
        x=np.r_[0,np.sort([float(r[method]) for r in rows])]; y=np.arange(len(x))/len(rows)
        summary[method]=[float(np.trapezoid(np.r_[y[x<t],y[np.searchsorted(x,t)-1]],np.r_[x[x<t],t])/t*100) for t in (5,10,20)]
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['megadepth1500','scannet1500'])
    torch.set_num_threads(4)
    run(parser.parse_args().dataset)
