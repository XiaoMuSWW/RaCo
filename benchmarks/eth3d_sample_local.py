"""ETH3D Terrace sample. Run from repo root with the matching benchmark environment."""
import sys
import json
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import cv2
import torch
from scipy.spatial import cKDTree
import evaluate as ev

sys.path.insert(0, 'data/ethdeps')
import pycolmap
from plyfile import PlyData
from pose_matching import poselib, camera, error

ROOT = Path('data/eth3d/terrace')
OUT = Path('results/my_eth3d_4060')
CACHE = ROOT/'raco_near8.npz'
K = np.array([[620., 0, 512], [0, 620., 341], [0, 0, 1]])
SIZE = (1024, 682)


def rays(x):
    return np.c_[x, np.ones(len(x))] @ np.linalg.inv(K).T


@torch.inference_mode()
def extract():
    if CACHE.exists():
        data = dict(np.load(CACHE))
        data['xyz'][~np.isfinite(data['xyz'])] = np.nan
        return data
    scene = pycolmap.Reconstruction(ROOT/'dslr_calibration_jpg')
    model = ev.RaCo(max_num_keypoints=4096, ranker=False, covariance_estimator=True).eval().cuda()
    grids, views = {}, []
    for im in sorted(scene.images.values(), key=lambda i: i.name):
        cam = scene.cameras[im.camera_id]
        if im.camera_id not in grids:
            grid = np.indices(SIZE[::-1])[::-1].reshape(2,-1).T + 0.5
            uv = cam.img_from_cam(rays(grid))
            grids[im.camera_id] = (uv.reshape(*SIZE[::-1], 2)/4 - 0.5).astype('f')
        rgb = cv2.imread(str(ROOT/'images'/im.name), cv2.IMREAD_REDUCED_COLOR_4)
        rgb = cv2.remap(rgb, grids[im.camera_id], None, cv2.INTER_LINEAR)
        pred = ev.features(model, rgb[:,:,::-1].astype('f')/255, 'cuda')
        points = pred['keypoints'].astype(float)
        assert len(points) == 4096
        uv = np.floor(cam.img_from_cam(rays(points))).astype(int)
        depth = np.memmap(ROOT/'ground_truth_depth'/im.name, '<f4', 'r', shape=(cam.height,cam.width))
        valid = ((uv >= 0) & (uv < [cam.width,cam.height])).all(1)
        z = np.full(len(points),np.nan)
        z[valid] = depth[uv[valid,1],uv[valid,0]]
        # Nearest finite laser depth within 8 native pixels, without interpolation across holes.
        offsets = sorted((x*x+y*y,x,y) for x in range(-8,9) for y in range(-8,9) if x*x+y*y<=64)
        for _,x,y in offsets:
            ids = np.flatnonzero(valid & ~np.isfinite(z))
            xx,yy = uv[ids].T + np.array([[x],[y]])
            inside = (xx>=0)&(xx<cam.width)&(yy>=0)&(yy<cam.height)
            z[ids[inside]] = depth[yy[inside],xx[inside]]
        z[~np.isfinite(z)] = np.nan
        T = np.eye(4)
        T[:3] = im.cam_from_world().matrix()
        xyz = (rays(points)*z[:,None]-T[:3,3]) @ T[:3,:3]
        views.append(dict(name=im.name, T=T, p=points, cov=pred['covariances'], xyz=xyz))
    data = {k:np.stack([v[k] for v in views]) for k in views[0]}
    np.savez(CACHE,**data)
    return data


def project(d, i, j, n):
    T = d['T'][j]
    a = d['xyz'][i,:n] @ T[:3,:3].T + T[:3,3]
    uv = a[:,:2]*620/a[:,2:] + K[:2,2]
    ok = (a[:,2]>0) & (uv>=0).all(1) & (uv<SIZE).all(1)
    idx = np.flatnonzero(ok)
    dist, nn = cKDTree(d['p'][j,:n]).query(uv[ok])
    ids = np.full(n,-1)
    err = np.full(n,np.inf)
    ids[idx], err[idx] = nn, dist
    return ids,err,len(idx)


def matches(d,i,j,n):
    a,x,u = project(d,i,j,n)
    b,y,v = project(d,j,i,n)
    m = np.flatnonzero((b[a]==np.arange(n)) & (a>=0) & (x<=5) & (y[a]<=5))
    return m,a[m],np.maximum(x[m],y[a[m]]),(x[m]+y[a[m]])/2,u,v


def auc(errors,t):
    x = np.r_[0,np.sort(errors)]
    y = np.arange(len(x))/len(errors)
    k = np.searchsorted(x,t)
    return float(100*np.trapezoid(np.r_[y[:k],y[k-1]],np.r_[x[:k],t])/t)


def pose(d,pairs):
    rows = []
    cam = camera(K,SIZE[::-1])
    thresholds = np.arange(.5,3.1,.5)
    for i,j in pairs:
        a,b,r,loc,u,v = matches(d,i,j,2048)
        gt = (d['T'][j] @ np.linalg.inv(d['T'][i]))[:3]
        row = dict(left=d['name'][i],right=d['name'][j],matches=len(a),
                   rep3=50*(1/u+1/v)*(r<=3).sum(), rep5=50*(1/u+1/v)*len(a),loc=loc.mean())
        for t in thresholds:
            est,info = poselib.estimate_relative_pose(d['p'][i,a],d['p'][j,b],cam,cam,
                                                       {'max_epipolar_error':float(t),'seed':0})
            row[str(t)] = error(est.R,est.t,gt) if info['num_inliers']>=5 else np.inf
        rows.append(row)
    ev.save_csv(OUT/'poses.csv',rows)
    scores = {str(t):[auc([r[str(t)] for r in rows],v) for v in (5,10)] for t in thresholds}
    return dict(pairs=len(rows),**{k:float(np.mean([r[k] for r in rows]))
                for k in ('matches','rep3','rep5','loc')},auc=scores,best=max(scores,key=scores.get))

def covisible(d):
    scene = pycolmap.Reconstruction(ROOT/'dslr_calibration_jpg')
    tracks = {im.name:{p.point3D_id for p in im.points2D if p.has_point3D()}
              for im in scene.images.values()}
    pairs = list(itertools.combinations(range(len(d['p'])),2))
    return sorted(pairs,key=lambda ij:-len(tracks[d['name'][ij[0]]] & tracks[d['name'][ij[1]]]))

def tracks(d):
    edges = []
    for i,j in itertools.combinations(range(len(d['p'])),2):
        a,b,r,_,_,_ = matches(d,i,j,4096)
        edges.extend((dist,(i,int(x)),(j,int(y))) for x,y,dist in zip(a,b,r) if dist<=3)
    # Merge the most consistent edges first; forbid two observations from one view.
    groups = {}
    for _,a,b in sorted(edges):
        left = groups.get(a,{a[0]:a[1]})
        right = groups.get(b,{b[0]:b[1]})
        if left.keys() & right.keys():
            continue
        merged = {**left,**right}
        for item in merged.items():
            groups[item] = merged
    return [list(t.items()) for key,t in groups.items() if len(t)>=3 and key==min(t.items())]


def optimize(d, ts):
    length = np.array(list(map(len,ts)))
    idx = np.repeat(np.arange(len(ts)),length)
    i,j = np.array(list(itertools.chain.from_iterable(ts))).T
    R,t = d['T'][i,:3,:3],d['T'][i,:3,3]
    uv = d['p'][i,j]
    weights = np.linalg.inv(d['cov'][i,j].astype(float))
    def total(a):
        return np.add.reduceat(a,np.r_[0,np.cumsum(length)[:-1]],axis=0)
    # Linear ray intersection initializes both optimizations.
    ray = np.einsum('ni,nij->nj',rays(uv),R)
    ray /= np.linalg.norm(ray,axis=1,keepdims=True)
    A = np.eye(3)-ray[:,:,None]*ray[:,None,:]
    C = -np.einsum('ni,nij->nj',t,R)
    M = total(A)
    start = np.linalg.solve(M,total(A@C[:,:,None]))[:,:,0]
    def refine(W):
        X = start.copy()
        for step in range(11):
            x = np.einsum('nij,nj->ni',R,X[idx])+t
            norm = x[:,:2]/x[:,2:]
            res = uv-(620*norm+K[:2,2])
            J = (R[:,:2]-norm[:,:,None]*R[:,2:])*620/x[:,2:,None]
            JT = J.transpose(0,2,1)@W
            H = total(JT@J)
            if step<10:
                X += np.linalg.solve(H,total(JT@res[:,:,None]))[:,:,0]
        volume = np.linalg.det(H)**(-0.5)
        rms = np.sqrt(total((res**2).sum(1))/length)
        return X,volume,rms,np.minimum.reduceat(x[:,2],np.r_[0,np.cumsum(length)[:-1]])
    base = refine(np.eye(2))
    weighted = refine(weights)
    keep = (np.linalg.eigvalsh(M)[:,0]/length>1e-4)&(base[3]>0)&(base[2]<=3)
    assert (weighted[3][keep]>0).all()
    return length[keep],[[v[keep] for v in m[:3]] for m in (base,weighted)],keep


def scan_metrics(models):
    # Query the full registered scans. Each scan vertex contributes at most once per threshold.
    path = ROOT/'dslr_scan_eval'
    thresholds = np.array([.005,.01,.02])
    counts = np.zeros((len(models),3),int)
    distances = [np.full(len(X),np.inf) for X in models]
    size = 0
    for mesh in ET.parse(path/'scan_alignment.mlp').iter('MLMesh'):
        T = np.fromstring(mesh.find('MLMatrix44').text,sep=' ').reshape(4,4)
        v = PlyData.read(path/mesh.get('filename'))['vertex']
        xyz = np.column_stack([v[k] for k in 'xyz'])
        xyz = xyz[np.isfinite(xyz).all(1)]
        size += len(xyz)
        print('scan vertices',len(xyz),flush=True)
        tree = cKDTree(xyz,balanced_tree=False)
        for k,X in enumerate(models):
            local = (X-T[:3,3])@T[:3,:3]
            distances[k] = np.minimum(distances[k],tree.query(local,workers=4)[0])
            for h,th in enumerate(thresholds):
                hits = tree.query_ball_point(local,th,workers=4)
                counts[k,h] += len(set(itertools.chain.from_iterable(hits)))
        del tree,xyz,v
    metrics = []
    for k,dist in enumerate(distances):
        acc = (dist[:,None]<=thresholds).mean(0)*100
        comp = counts[k]/size*100
        metrics.append(dict(points=len(dist),median_mm=float(np.median(dist)*1000),
                            accuracy=acc.tolist(),completeness=comp.tolist(),
                            f1=(2*acc*comp/np.maximum(acc+comp,1e-15)).tolist()))
    return metrics,distances,size


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    d = extract()
    summary = dict(views=len(d['p']),depth_coverage=float(np.isfinite(d['xyz'][:,:,0]).mean()),
                   pose=pose(d,covisible(d)[:40]))
    ts = tracks(d)
    length,models,keep = optimize(d,ts)
    print('tracks',len(ts),len(length),flush=True)
    chosen = np.argsort(models[1][1])[:len(length)//2]
    X,Y = models[0][0],models[1][0]
    control = np.argsort(models[0][1])[:len(chosen)]
    metrics,dist,size = scan_metrics([X,Y,Y[chosen],X[control]])
    summary.update(scan_vertices=size,initial_tracks=len(ts),observations=int(length.sum()),
                   thresholds_mm=[5,10,20],uniform=metrics[0],weighted=metrics[1],filtered=metrics[2],uniform_filtered=metrics[3])
    for key,m in zip(('uniform','weighted'),models):
        summary[key]['rms_px'] = float(np.sqrt(np.average(m[2]**2,weights=length)))
    ids = np.flatnonzero(keep)
    selected = set(chosen)
    reference = set(control)
    ev.save_csv(OUT/'tracks.csv',[dict(track=int(ids[k]),views=int(length[k]),
                uniform_mm=1000*dist[0][k],weighted_mm=1000*dist[1][k],
                volume_proxy=models[1][1][k],retained=int(k in selected),uniform_retained=int(k in reference)) for k in range(len(length))])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['uniform_filtered'])


if __name__ == '__main__':
    main()

