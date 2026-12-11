"""HPatches learned matching using PR 177 settings, corner errors on short side 480."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import evaluate as ev

sys.path[:0] = ['data/LightGlue', 'data/evaldeps']
import poselib
from kornia.geometry.homography import find_homography_dlt
from lightglue import ALIKED, LightGlue

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    out = Path('results/matching')
    out.mkdir(exist_ok=True)
    detector = ev.RaCo(max_num_keypoints=1024).eval().cuda()
    descriptor = ALIKED().eval().cuda()
    matcher = LightGlue(features='raco-aliked', depth_confidence=-1, width_confidence=-1).eval().cuda()

    def extract(path):
        im, T = ev.resize_short(ev.read(path), 480)
        x = ev.tensor(im, 'cuda')
        f = detector.extract(x)
        f['descriptors'] = descriptor.describe(f['keypoints'], x, resize=None)
        return f, T, im.shape

    rows = []
    for scene in sorted(Path('data/hpatches-sequences-release').iterdir()):
        if scene.name in ev.IGNORED or not (scene/'1.ppm').exists():
            continue
        a, T, shape = extract(scene/'1.ppm')
        h,w = shape[:2]
        corners = np.array([[0,0],[w,0],[w,h],[0,h]],dtype=float)
        for i in range(2,7):
            b,U,_ = extract(scene/f'{i}.ppm')
            gt = U @ np.loadtxt(scene/f'H_1_{i}') @ np.linalg.inv(T)
            pred = matcher({'image0':a,'image1':b})
            valid = pred['matches0'][0]>=0
            p = a['keypoints'][:,valid]; q = b['keypoints'][:,pred['matches0'][0,valid]]
            row = dict(scene=scene.name,target=i,matches=int(valid.sum()))
            for name in ['dlt','poselib']:
                err=float('inf')
                if p.shape[1]>=4:
                    if name=='dlt':
                        H=find_homography_dlt(p,q,pred['matching_scores0'][:,valid])[0].cpu().numpy()
                    else:
                        H,_=poselib.estimate_homography(p[0].cpu().numpy(),q[0].cpu().numpy(),{'max_reproj_error':0.5,'seed':0})
                    value=np.linalg.norm(ev.warp(corners,H)-ev.warp(corners,gt),axis=1).mean()
                    if np.isfinite(value): err=float(value)
                row[name]=err
            rows.append(row)
        ev.save_csv(out/'pairs.csv',rows)
        print(scene.name,len(rows),flush=True)
    assert len(rows)==540
    summary={}
    for name in ('dlt','poselib'):
        x=np.r_[0,np.sort([r[name] for r in rows])]
        y=np.arange(len(x))/len(rows)
        summary[name]=[float(np.trapezoid(np.r_[y[x<t],y[np.searchsorted(x,t)-1]],np.r_[x[x<t],t])/t*100) for t in (1,3,5)]
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__': main()
