"""SIFT rotation control, with the same crops, noise and scoring as RaCo."""
import json
from pathlib import Path
import cv2
import numpy as np
import evaluate


class Sift:
    def __init__(self):
        self.detector = cv2.SIFT_create(nfeatures=1024)

    def extract(self, image):
        import torch
        rgb = (image.cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        points = self.detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        # SIFT can assign multiple orientations to one location.
        locations = dict.fromkeys(p.pt for p in sorted(points, key=lambda p: -p.response))
        xy = np.array(list(locations)[:1024], dtype=np.float32)
        return {'keypoints': torch.from_numpy(xy[None])}


if __name__ == '__main__':
    cv2.setNumThreads(4)
    root = Path('data/hpatches-sequences-release')
    scenes = sorted(p for p in root.iterdir() if (p/'1.ppm').exists() and p.name not in evaluate.IGNORED)
    dest = Path('results/sift')
    dest.mkdir(exist_ok=True)
    result = evaluate.rotation(Sift(), scenes, 'cpu', dest)
    (dest/'summary.json').write_text(json.dumps(result, indent=2))
