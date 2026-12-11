"""SuperPoint rotation baseline on the saved RaCo protocol."""
import json
from pathlib import Path
import sys
import torch
import evaluate
sys.path[:0] = ['data/LightGlue', 'data/evaldeps']
from lightglue import SuperPoint

class Detector:
    def __init__(self):
        self.network = SuperPoint(max_num_keypoints=1024).eval().cuda()

    @torch.inference_mode()
    def extract(self, image):
        return self.network.extract(image, resize=None)

if __name__ == '__main__':
    torch.set_num_threads(4)
    root = Path('data/hpatches-sequences-release')
    scenes = sorted(p for p in root.iterdir() if (p/'1.ppm').exists() and p.name not in evaluate.IGNORED)
    dest = Path('results/superpoint')
    dest.mkdir(exist_ok=True)
    result = evaluate.rotation(Detector(), scenes, 'cuda', dest)
    (dest/'summary.json').write_text(json.dumps(result, indent=2))
