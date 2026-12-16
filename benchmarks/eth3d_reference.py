"""Export fixed-pose Terrace reconstructions and evaluate with ETH3D's reference binary."""
import argparse
import json
import math
import subprocess
from pathlib import Path

OUT = Path('results/eth3d/reference')
ROOT = Path('data/eth3d/terrace')
MODES = ('weighted', 'uniform', 'weighted_half', 'uniform_half')


def export():
    import numpy as np
    import eth3d_sample as sample
    from plyfile import PlyData, PlyElement

    d = sample.extract()
    length, models, _ = sample.optimize(d, sample.tracks(d))
    for name, (xyz, volume, _) in zip(('uniform', 'weighted'), models):
        assert np.isfinite(xyz).all() and np.all(volume > 0)
        for suffix, points in [('', xyz), ('_half', xyz[np.argsort(volume)[:len(length)//2]])]:
            vertices = np.empty(len(points), dtype=[(c, '<f4') for c in 'xyz'])
            for i, c in enumerate('xyz'):
                vertices[c] = points[:, i]
            PlyData([PlyElement.describe(vertices, 'vertex')]).write(str(ROOT/(name+suffix+'.ply')))
            print(name+suffix,len(points))


def evaluate(binary):
    OUT.mkdir(exist_ok=True, parents=True)
    summary = {}
    for name in MODES:
        args = [binary, '--reconstruction_ply_path', str(ROOT/(name+'.ply')),
                '--ground_truth_mlp_path', str(ROOT/'dslr_scan_eval/scan_alignment.mlp'),
                '--tolerances', '0.005,0.01,0.02']
        log = OUT/(name+'.txt')
        with log.open('w') as f:
            subprocess.run(args, stdout=f, check=True)
        lines = log.read_text().splitlines()
        summary[name] = {}
        for field in ['Tolerances','Completenesses','Accuracies','F1-scores']:
            values = next(line.split(':')[1] for line in lines if line.startswith(field+':'))
            summary[name][field] = list(map(float,values.split()))
        result = summary[name]
        assert result['Tolerances'] == [0.005, 0.01, 0.02]
        for field in result.values():
            assert len(field) == 3 and all(0 <= x <= 1 for x in field)
        for a,c,f in zip(result['Accuracies'],result['Completenesses'],result['F1-scores']):
            expected = 2*a*c/(a+c) if a+c else 0
            assert math.isclose(f,expected,rel_tol=2e-5,abs_tol=1e-9)
        print(name, result, flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', help='Run ETH3D on previously exported PLYs')
    args = parser.parse_args()
    if args.binary:
        evaluate(args.binary)
    else:
        export()
