"""Zero-shot RaCo ranker on SuperPoint detections, 540 HPatches pairs."""
import json
from pathlib import Path
import torch
import numpy as np
from superpoint_rotation import SuperPoint, evaluate as ev
from raco.raco import InputPadder, _sample_at_keypoints

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    sp=SuperPoint(max_num_keypoints=1024,detection_threshold=0.0).eval().cuda()
    raco=ev.RaCo().eval().cuda()
    dest=Path('results/superpoint_ranking'); dest.mkdir(exist_ok=True)
    def extract(path):
        im,T=ev.resize_short(ev.read(path))
        x=ev.tensor(im,'cuda')[None]
        f=sp.extract(x,resize=None)
        h,w=im.shape[:2]
        pad=InputPadder(h,w,32)
        rankmap=pad.unpad(raco.ranker_head(pad.pad(raco.normalizer(x))))
        pts=f['keypoints']
        score=_sample_at_keypoints(rankmap,pts-0.5,h,w,True)
        return pts[0].cpu().numpy(), np.argsort(-f['keypoint_scores'][0].cpu().numpy()),np.argsort(-score[0].cpu().numpy()),T,im.shape
    rows=[]
    for scene in sorted(Path('data/hpatches-sequences-release').iterdir()):
        if scene.name in ev.IGNORED or not (scene/'1.ppm').exists(): continue
        p,d0,r0,T,s0=extract(scene/'1.ppm')
        for i in range(2,7):
            q,d1,r1,U,s1=extract(scene/f'{i}.ppm')
            H=U@np.loadtxt(scene/f'H_1_{i}')@np.linalg.inv(T)
            for n in [128,256,512,1024]:
                for mode,a,b in [('detector',d0,d1),('raco',r0,r1)]:
                    rep,*_=ev.geometry(p[a[:n]],q[b[:n]],H,s0,s1)
                    rows.append(dict(scene=scene.name,target=i,budget=n,mode=mode,rep3=rep[2],available0=len(p),available1=len(q)))
        ev.save_csv(dest/'ranking.csv',rows)
    assert len(rows)==540*8
    summary={str(n):{m:100*np.mean([r['rep3'] for r in rows if r['mode']==m and r['budget']==n]) for m in ['detector','raco']} for n in [128,256,512,1024]}
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__': main()
