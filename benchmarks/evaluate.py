"""Paper-informed RaCo evaluation. Run from the repository root; see results/REPORT.md."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raco import RaCo

IGNORED = {'i_contruction', 'i_crownnight', 'i_dc', 'i_pencils',
           'i_whitebuilding', 'v_artisans', 'v_astronautis', 'v_talent'}


def read(path):
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f'Cannot read {path}')
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def tensor(im, device):
    return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).to(device)


def features(model, im, device):
    out = model.extract(tensor(im, device))
    result = {k: v[0].cpu().numpy() for k, v in out.items()}
    # Use the model's published pixel coordinates directly. Its internal +0.5
    # correction is part of the trained detector and must not be removed.
    return result


def warp(points, H):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]


def inside(p, shape):
    h, w = shape[:2]
    return (p[:, 0] >= 0) & (p[:, 0] <= w-1) & (p[:, 1] >= 0) & (p[:, 1] <= h-1)


def geometry(p, q, H, shape0, shape1):
    """Mutual geometric nearest neighbors, with independent directional errors."""
    pq, qp = warp(p, H), warp(q, np.linalg.inv(H))
    v0, v1 = inside(pq, shape1), inside(qp, shape0)
    d01 = np.linalg.norm(pq[:, None] - q[None], axis=-1)
    d10 = np.linalg.norm(p[:, None] - qp[None], axis=-1)
    j = d01.argmin(1)
    i = np.arange(len(p))
    keep = (d10.argmin(0)[j] == i) & v0 & v1[j]
    i, j = i[keep], j[keep]
    e0, e1 = d10[i, j], d01[i, j]
    reps = []
    for th in (1, 2, 3):
        ok = (e0 <= th) & (e1 <= th)
        reps.append(float(0.5 * (ok.sum()/max(v0.sum(), 1) + ok.sum()/max(v1.sum(), 1))))
    ok = (e0 <= 3) & (e1 <= 3)
    return reps, i[ok], j[ok], float(np.mean((e0[ok]+e1[ok])/2)) if ok.any() else None


def save_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def resize_short(im, size=640):
    h, w = im.shape[:2]
    nh, nw = int(h*size/min(h,w)), int(w*size/min(h,w))
    sx, sy = nw/w, nh/h
    T = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    return cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA), T


def rotation(model, seqs, device, dest):
    rng = np.random.default_rng(2026)
    rows = []
    # Explicit reproducible interpretation: first reference image of first 20 sorted scenes.
    for seq in seqs[:20]:
        im = read(seq/'1.ppm')
        h, w = im.shape[:2]
        side = min(h, w)/np.sqrt(2)
        scale = 512/side
        center = ((w-1)/2, (h-1)/2)
        A = cv2.getRotationMatrix2D(center, 0, scale)
        A[:, 2] += np.array([255.5, 255.5]) - np.array(center)
        A = np.vstack([A, [0, 0, 1]])
        base = cv2.warpPerspective(im, A, (512,512), flags=cv2.INTER_LINEAR)
        for angle in range(0, 361, 10):
            B = cv2.getRotationMatrix2D(center, angle, scale)
            B[:, 2] += np.array([255.5,255.5]) - np.array(center)
            B = np.vstack([B, [0,0,1]])
            target = cv2.warpPerspective(im, B, (512,512), flags=cv2.INTER_LINEAR)
            noisy0 = np.clip(base + rng.normal(0,10/255,base.shape).astype(np.float32),0,1)
            noisy1 = np.clip(target + rng.normal(0,10/255,target.shape).astype(np.float32),0,1)
            p, q = features(model,noisy0,device), features(model,noisy1,device)
            rep, _, _, _ = geometry(p['keypoints'],q['keypoints'],B@np.linalg.inv(A),base.shape,target.shape)
            rows.append(dict(scene=seq.name, angle=angle, rep1=rep[0],rep2=rep[1],rep3=rep[2]))
        print('Rotation:', seq.name, flush=True)
        save_csv(dest/'rotation.csv',rows)
    angles = np.arange(0,361,10)
    summary = {f'auc_{t}px_percent': float(np.trapezoid([np.mean([r[f'rep{t}'] for r in rows if r['angle']==a]) for a in angles],angles/360)*100) for t in (1,2,3)}
    summary['pairs'] = len(rows)
    summary['scenes'] = [s.name for s in seqs[:20]]
    return summary


def homography(model, seqs, device, dest):
    rows, ranks = [], []
    for seq in seqs:
        im0, T0 = resize_short(read(seq/'1.ppm'))
        f0 = features(model, im0, device)
        for n in range(2,7):
            im1, T1 = resize_short(read(seq/f'{n}.ppm'))
            H = T1 @ np.loadtxt(seq/f'H_1_{n}') @ np.linalg.inv(T0)
            f1 = features(model, im1, device)
            p,q = f0['keypoints'],f1['keypoints']
            rep, i,j, loc = geometry(p,q,H,im0.shape,im1.shape)
            error = float('inf')
            if len(i)>=4:
                pred,_ = cv2.findHomography(p[i],q[j],method=0)
                if pred is not None and np.isfinite(pred).all():
                    h,w=im0.shape[:2]
                    corners=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],dtype=float)
                    error=float(np.linalg.norm(warp(corners,pred)-warp(corners,H),axis=1).mean())
            cov=np.concatenate([f0['covariances'],f1['covariances']])
            rows.append(dict(scene=seq.name,target=n,matches3=len(i),rep1=rep[0],rep2=rep[1],rep3=rep[2],localization=loc,corner_error_cv2_dlt=error,covariance_min_eigenvalue=float(np.linalg.eigvalsh(cov).min()),finite=bool(all(np.isfinite(x).all() for f in [f0,f1] for x in f.values()))))
            for budget in (128,256,512,1024):
                for score in ('keypoint_scores','ranker_scores'):
                    a=np.argsort(-f0[score])[:budget]; b=np.argsort(-f1[score])[:budget]
                    r,_,_,_=geometry(p[a],q[b],H,im0.shape,im1.shape)
                    ranks.append(dict(scene=seq.name,target=n,budget=budget,score=score,rep1=r[0],rep3=r[2]))
        print('HPatches:',seq.name,flush=True)
        save_csv(dest/'hpatches.csv',rows); save_csv(dest/'ranking.csv',ranks)
    errors=np.sort([r['corner_error_cv2_dlt'] for r in rows])
    # Standard recall-curve AUC, with interpolation at the threshold.
    auc={}
    for t in (1,3,5):
        x=np.r_[0,errors]; y=np.r_[0,np.arange(1,len(errors)+1)/len(errors)]
        k=np.searchsorted(x,t,side='right')
        auc[str(t)]=float(np.trapezoid(np.r_[y[:k],np.interp(t,x,y)],np.r_[x[:k],t])/t*100)
    return dict(pairs=len(rows),mean_matches3=float(np.mean([r['matches3'] for r in rows])),repeatability_percent={str(t):float(np.mean([r[f'rep{t}'] for r in rows])*100) for t in (1,2,3)},mean_localization_px=float(np.mean([r['localization'] for r in rows if r['localization'] is not None])),opencv_dlt_auc_percent=auc,all_outputs_finite=all(r['finite'] for r in rows),minimum_covariance_eigenvalue=min(r['covariance_min_eigenvalue'] for r in rows),ranking=[dict(budget=b,score=s,rep3_percent=float(np.mean([r['rep3'] for r in ranks if r['budget']==b and r['score']==s])*100)) for b in (128,256,512,1024) for s in ('keypoint_scores','ranker_scores')])


def timing(device):
    result={}
    x=torch.rand(3,512,512,device=device)
    for name,heads in [('detector_only',False),('all_heads',True)]:
        m=RaCo(max_num_keypoints=1024,ranker=heads,covariance_estimator=heads).eval().to(device)
        for _ in range(20): m.extract(x)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(100):
            start=time.perf_counter(); m.extract(x); torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
        result[name]=dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        del m
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=Path('data/hpatches-sequences-release'))
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--mode',choices=['all','rotation','hpatches','timing'],default='all')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2026); torch.set_num_threads(4); cv2.setNumThreads(4)
    torch.backends.cudnn.benchmark=True
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device!='cuda': raise RuntimeError('CUDA required for this recorded timing protocol')
    seqs=sorted(p for p in args.dataset.iterdir() if (p/'1.ppm').exists() and p.name not in IGNORED)
    summary_path=args.output/'summary.json'
    result=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    weights=Path(torch.hub.get_dir())/'checkpoints/raco.pth'
    result['environment']=dict(python=sys.version,torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,platform=platform.platform(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=2026,keypoints=1024,precision='float32',cudnn_benchmark=True,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    if args.mode in ('all','timing'): result['timing']=timing(device)
    summary_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    m=RaCo(max_num_keypoints=1024).eval().to(device)
    with torch.inference_mode():
        if args.mode in ('all','rotation'): result['rotation']=rotation(m,seqs,device,args.output)
        summary_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
        if args.mode in ('all','hpatches'): result['hpatches']=homography(m,seqs,device,args.output)
    summary_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()

