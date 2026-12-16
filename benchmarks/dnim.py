"""Stratified DNIM day/night pairs, evaluated with and without perspective jitter."""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
import evaluate as ev
from hpatches_linear import dlt

ROOT = Path("data/dnim/DNIM")
OUT = Path("results/dnim")
SEED = 20261216


def sample(stamp, rng, group):
    frames = [line.split() for line in stamp.read_text().splitlines() if line.strip()]
    days = sorted({f[1] for f in frames})
    if group == "random":
        for cross in (False, True):
            valid = []
            for i, a in enumerate(frames):
                for b in frames[i+1:]:
                    if (a[1] != b[1]) != (cross and len(days) > 1):
                        continue
                    if abs((int(a[2])-int(b[2]))*60 + int(a[3])-int(b[3])) >= 30:
                        valid.append((a, b))
            yield valid[rng.integers(len(valid))]
        return
    for cross in (False, True):
        candidates = [(a, b) for a in frames for b in frames
                      if 10 <= int(a[2]) < 15 and (int(b[2]) >= 21 or int(b[2]) < 4)
                      and (a[1] != b[1]) == (cross and len(days) > 1)]
        if cross and len(days) == 1:
            candidates = [(a, b) for a, b in candidates if a != first and b != second]
        a, b = candidates[rng.integers(len(candidates))]
        if not cross:
            first, second = a, b
        yield a, b


def measure(p, q, H, shape, corners):
    reps, i, j, loc = ev.geometry(p, q, H, shape, shape)
    error = float("inf")
    if len(i) >= 4:
        estimate = ev.warp(corners, dlt(p[i], q[j]))
        value = np.linalg.norm(estimate - ev.warp(corners, H), axis=1).mean()
        if np.isfinite(value):
            error = float(value)
    return dict(matches=len(i), rep1=100*reps[0], rep3=100*reps[2],
                loc=loc, corner_error=error)


def summary(rows):
    result = {"pairs": len(rows)}
    for k in ("matches", "rep1", "rep3", "loc"):
        result[k] = float(np.mean([r[k] for r in rows if r[k] is not None]))
    x = np.r_[0, np.sort([r["corner_error"] for r in rows])]
    y = np.arange(len(x)) / len(rows)
    for t in (1, 3):
        k = np.searchsorted(x, t)
        result[f"auc{t}"] = float(100*np.trapezoid(np.r_[y[:k], y[k-1]], np.r_[x[:k], t])/t)
    return result


@torch.inference_mode()
def run(group):
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ev.RaCo(max_num_keypoints=256, ranker=False, covariance_estimator=False).eval().to(device)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for stamp in sorted((ROOT/"time_stamp").glob("*.txt")):
        folder = ROOT/"Image"/stamp.stem
        for a, b in sample(stamp, rng, group):
            im, target = ev.read(folder/a[0]), ev.read(folder/b[0])
            assert im.shape == target.shape
            h, w = im.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = corners + rng.uniform(-0.1, 0.1, (4, 2))*[w, h]
            H = cv2.getPerspectiveTransform(corners, dst.astype(np.float32))
            p = ev.features(model, im, device)["keypoints"]
            for mode, matrix, image in [
                ("original", np.eye(3), target),
                ("warped", H, cv2.warpPerspective(target, H, (w, h)))
            ]:
                q = ev.features(model, image, device)["keypoints"]
                rows.append(dict(scene=stamp.stem, frame0=" ".join(a), frame1=" ".join(b),
                                 cross_date=int(a[1] != b[1]), mode=mode,
                                 H=json.dumps(matrix.tolist()), n0=len(p), n1=len(q),
                                 brightness0=float(im.mean()), brightness1=float(target.mean()),
                                 **measure(p, q, matrix, im.shape, corners)))
    assert len(rows) == 68 and len({r["scene"] for r in rows}) == 17
    assert len({(r["scene"], r["frame0"], r["frame1"]) for r in rows}) == 34
    ev.save_csv(OUT/f"{group}_pairs.csv", rows)
    stats = {m: summary([r for r in rows if r["mode"] == m]) for m in ("original", "warped")}
    report = json.dumps(dict(seed=SEED, **stats), indent=2, allow_nan=False)
    (OUT/f"{group}_summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    run("daynight")
    run("random")
