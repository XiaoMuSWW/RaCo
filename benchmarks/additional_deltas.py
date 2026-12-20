"""Validate completed experiment outputs and write measured-minus-reference deltas."""
import csv
import json
from pathlib import Path

root = Path('results')
references = {
    'rotation200/raco': [71.5, 78.3, 79.5],
    'rotation200/sift': [52.3, 69.6, 71.9],
    'rotation200/superpoint': [25.3, 57.7, 67.7],
    'rotation200/aliked': [8.4, 12.8, 16.7],
    'rotation200/disk': [7.3, 13.0, 18.1],
    'matching/dlt': [40.4, 71.1, 80.5],
    'matching/poselib': [44.7, 73.4, 82.3],
    'megadepth1500/opencv': [51.9, 68.3, 80.8],
    'megadepth1500/poselib': [67.3, 79.3, 87.4],
    'scannet1500/opencv': [17.1, 33.7, 50.0],
    'scannet1500/poselib': [21.7, 39.2, 55.2],
}
rows = []
for name, reference in references.items():
    group, method = name.split('/')
    directory = root / (name if group == 'rotation200' else group)
    path = directory / 'summary.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    if group == 'rotation200':
        count = 740
        actual = [result[f'auc_{k}px_percent'] for k in [1, 2, 3]]
        raw = directory/'rotation.csv'
    else:
        count = 540 if group == 'matching' else 1500
        actual = result[method]
        raw = directory/'pairs.csv'
    with raw.open() as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == count, raw
    thresholds = (5,10,20) if group.endswith('1500') else (1,2,3) if group=='rotation200' else (1,3,5)
    for threshold, value, expected in zip(thresholds,actual,reference):
        rows.append(dict(experiment=name, pairs=count, threshold=threshold, measured_pct=value,
                         reference_pct=expected, difference_pp=value-expected))
with (root/'additional_deltas.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
