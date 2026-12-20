"""Rotation Table 3, 200 points per view (OpenReview paper section 4.3)."""
from argparse import ArgumentParser
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from superpoint_rotation import SuperPoint, evaluate as ev

class Sift200:
    def extract(self, image):
        rgb=(image.cpu().numpy().transpose(1,2,0)*255).round().astype(np.uint8)
        pts=cv2.SIFT_create().detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
        xy=list(dict.fromkeys(p.pt for p in sorted(pts,key=lambda p:-p.response)))[:200]
        return {'keypoints':torch.tensor(xy,dtype=torch.float32)[None]}

class SP200:
    def __init__(self):
        self.model=SuperPoint(max_num_keypoints=200).eval().cuda()
    def extract(self,image):
        return self.model.extract(image,resize=None)

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('method',choices=['raco','sift','superpoint','aliked','disk'])
    method=ap.parse_args().method
    torch.set_num_threads(4); cv2.setNumThreads(4)
    if method=='raco': model=ev.RaCo(max_num_keypoints=200,ranker=False,covariance_estimator=False).eval().cuda()
    elif method=='sift': model=Sift200()
    elif method=='superpoint': model=SP200()
    else:
        from lightglue import ALIKED,DISK
        class Features:
            def __init__(self):
                self.model=(ALIKED if method=='aliked' else DISK)(max_num_keypoints=200).eval().cuda()
            def extract(self,image):
                return self.model.extract(image,resize=None)
        model=Features()
    root=Path('data/hpatches-sequences-release')
    scenes=sorted(p for p in root.iterdir() if (p/'1.ppm').exists() and p.name not in ev.IGNORED)
    dest=Path('results/rotation200')/method; dest.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        summary=ev.rotation(model,scenes,'cpu' if method=='sift' else 'cuda',dest)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
