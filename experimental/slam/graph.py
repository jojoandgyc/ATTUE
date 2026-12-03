"""An offline RGB-D keyframe graph with image retrieval, metric loop factors and map reload."""
import argparse
import csv
import json
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from attue.archive import read_images, registered_depth
from attue.field_view import image_at
from attue.visual_odometry import background, camera_parameters
from experimental.openvins.prepare_masks import published_observations


@dataclass
class Frame:
    cap: int
    device_us: int
    uv: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray
    signature: np.ndarray
    pose: np.ndarray


def signature(descriptors):
    # Fixed multi-index binary hash. Retrieval never sees pose or a trained future vocabulary.
    sizes = 256*np.arange(16)
    buckets = descriptors[:, ::2].astype(np.int32)+sizes
    hist = np.sqrt(np.bincount(buckets.ravel(), minlength=4096)).astype(np.float32)
    return hist / max(np.linalg.norm(hist), 1e-9)


def extract(gray, depth, mask, mapxy, camera, orb):
    if depth.dtype != np.uint16 or depth.shape != (gray.shape[0]*2, gray.shape[1]*2):
        raise ValueError("expected registered millimetre depth at original RGB dimensions")
    rect = cv2.remap(gray, *mapxy, cv2.INTER_LINEAR)
    mask = cv2.remap(mask, *mapxy, cv2.INTER_NEAREST)
    keypoints, desc = orb.detectAndCompute(rect, mask)
    if desc is None:
        return np.empty((0,2), np.float32), np.empty((0,3)), np.empty((0,32), np.uint8)
    uv = np.float32([point.pt for point in keypoints])
    xy = np.rint(2*uv).astype(int)
    pixels = np.stack([depth[np.clip(xy[:,1]+dy, 0, depth.shape[0]-1),
                             np.clip(xy[:,0]+dx, 0, depth.shape[1]-1)]
                       for dx in (-1,0,1) for dy in (-1,0,1)], axis=1)
    # Consistent neighbours reject foreground/background depth discontinuities.
    z = np.median(pixels, axis=1)*.001
    good = (pixels.min(axis=1)>=250)&(z<=6.)&(np.ptp(pixels, axis=1)<=np.maximum(50.,50*z))
    uv, z, desc = uv[good], z[good], desc[good]
    points = np.column_stack(((uv[:,0]-camera[0,2])/camera[0,0],
                              (uv[:,1]-camera[1,2])/camera[1,1], np.ones(len(z))))*z[:,None]
    return uv, points, desc


def ratio_matches(matcher, a, b):
    if len(a)<2 or len(b)<2:
        return {}
    return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2)
            if m.distance < .80*n.distance and m.distance<=70}


def both_matches(a, b):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = ratio_matches(matcher,a.descriptors,b.descriptors)
    reverse = ratio_matches(matcher,b.descriptors,a.descriptors)
    return np.array([(i,j) for i,j in forward.items() if reverse.get(j)==i],dtype=int).reshape(-1,2)


def transform(rotation, translation):
    t = np.eye(4)
    t[:3,:3], t[:3,3] = rotation,np.asarray(translation).ravel()
    return t


def pnp(xyz, uv, K):
    ok,rv,tv,ids = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=140,
                                      reprojectionError=2.5, confidence=.995,
                                      flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids)<14:
        return None
    ids = ids.ravel()
    rv,tv = cv2.solvePnPRefineLM(xyz[ids],uv[ids],K,None,rv,tv)
    t = transform(cv2.Rodrigues(rv)[0], tv)
    uv_pred = cv2.projectPoints(xyz,rv,tv,K,None)[0][:,0]
    return t, np.linalg.norm(uv-uv_pred,axis=1)


def geometry(a, b, K):
    matches = both_matches(a,b)
    if len(matches)<18:
        return None
    ia,ib=matches.T
    ab,ba=pnp(a.points[ia],b.uv[ib],K),pnp(b.points[ib],a.uv[ia],K)
    if ab is None or ba is None:
        return None
    b_from_a,fe=ab
    a_from_b,re=ba
    closure = b_from_a @ a_from_b
    if (np.linalg.norm(closure[:3,3])>.10 or
            Rotation.from_matrix(closure[:3,:3]).magnitude()>np.deg2rad(4)):
        return None
    predicted_b = a.points[ia]@b_from_a[:3,:3].T+b_from_a[:3,3]
    metric = np.linalg.norm(predicted_b-b.points[ib],axis=1)
    keep = (fe<=2.5)&(re<=2.5)&(predicted_b[:,2]>.10)&(metric<.06+.025*b.points[ib,2])
    n=int(keep.sum())
    if n<18 or n<.45*len(matches):
        return None
    spread_min=min(np.linalg.eigvalsh(np.cov(uv.T))[0] for uv in [a.uv[ia[keep]],b.uv[ib[keep]]])
    if spread_min<14.**2:
        return None
    return a_from_b, dict(matches=len(matches),inliers=n,metric_p50_m=float(np.median(metric[keep])),
                          reprojection_p50_px=float(np.median(fe[keep])),
                          reciprocal_translation_m=float(np.linalg.norm(closure[:3,3])))


def candidates(frames, query, eligible):
    return sorted(eligible,key=lambda i:float(frames[i].signature@query.signature),reverse=True)[:8]


def best_verified(frames, query, eligible, camera):
    found=[]
    for i in candidates(frames,query,eligible):
        result=geometry(frames[i],query,camera)
        if result is not None:
            t, stats=result
            found.append((i,t,stats))
    return max(found,key=lambda e:(e[2]["inliers"],-e[2]["metric_p50_m"])) if found else None


def optimise(initial, edges):
    # Each factor measures camera j in camera i. Fixing node zero removes global gauge.
    initial=np.array(initial)
    idx=np.array([(i,j) for i,j,_,_ in edges],int)
    measurements=np.array([t for _,_,t,_ in edges])
    scales=np.array([([.06]*3+[.04]*3 if mode=="odom" else [.045]*3+[.03]*3)
                     for _,_,_,mode in edges])
    def decode(x):
        poses=initial.copy()
        xi=x.reshape(-1,6)
        poses[1:,:3,3]+=xi[:,:3]
        poses[1:,:3,:3]=initial[1:,:3,:3]@Rotation.from_rotvec(xi[:,3:]).as_matrix()
        return poses
    def errors(x):
        poses=decode(x)
        a,b=poses[idx[:,0]],poses[idx[:,1]]
        it=np.swapaxes(a[:,:3,:3],1,2)
        relative_r=it @ b[:,:3,:3]
        relative_p=(it @ (b[:,:3,3]-a[:,:3,3])[:,:,None])[:,:,0]
        ang=Rotation.from_matrix(np.swapaxes(measurements[:,:3,:3],1,2)@relative_r).as_rotvec()
        return (np.column_stack((relative_p-measurements[:,:3,3],ang))/scales).ravel()
    sparsity=lil_matrix((len(edges)*6,(len(initial)-1)*6),dtype=int)
    for k,(i,j,_,_) in enumerate(edges):
        for n in (i,j):
            if n:
                sparsity[6*k:6*k+6,6*(n-1):6*n]=1
    x=np.zeros((len(initial)-1)*6)
    fit=least_squares(errors,x,jac_sparsity=sparsity.tocsr(),loss="soft_l1",f_scale=1.,
                      max_nfev=60,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    if not np.isfinite(fit.x).all() or not fit.success:
        raise ValueError("pose graph failed to converge: "+fit.message)
    return decode(fit.x),dict(iterations=fit.nfev,optimizer_status=fit.status,
                              scaled_rms_before=float(np.sqrt(np.mean(errors(x)**2))),
                              scaled_rms_after=float(np.sqrt(np.mean(errors(fit.x)**2))))


def save_map(path, frames, poses, camera, run):
    offsets=np.r_[0,np.cumsum([len(f.descriptors) for f in frames])]
    np.savez_compressed(path, schema=np.array("attue.keyframes.v1"),run=np.array(run), K=camera,
                        caps=np.array([f.cap for f in frames]),device_us=np.array([f.device_us for f in frames]),
                        poses=poses, offsets=offsets, uv=np.vstack([f.uv for f in frames]),
                        points=np.vstack([f.points for f in frames]),descriptors=np.vstack([f.descriptors for f in frames]))


def load_map(path):
    with np.load(path,allow_pickle=False) as d:
        if str(d["schema"])!="attue.keyframes.v1":
            raise ValueError("unsupported keyframe map format")
        features={k:d[k] for k in ("uv","points","descriptors")}
        offsets=d["offsets"]
        if (len(offsets)!=len(d["caps"])+1 or offsets[0]!=0 or np.any(np.diff(offsets)<0)
                or any(len(v)!=offsets[-1] for v in features.values())):
            raise ValueError("damaged keyframe map offsets")
        frames=[]
        for i,(cap,stamp,pose) in enumerate(zip(d["caps"],d["device_us"],d["poses"])):
            a,b=offsets[i:i+2]
            uv,points,desc=(features[k][a:b] for k in ("uv","points","descriptors"))
            frames.append(Frame(int(cap),int(stamp),uv,points,desc,signature(desc),pose))
        return frames,d["K"].copy(),str(d["run"])


def inputs(run, pose_dir):
    meta=json.loads((pose_dir/"metadata.json").read_text())
    manifest=json.loads((run/"vio_recording/manifest.json").read_text())
    if meta["run"]!=run.name or meta["camera_generation"]!=manifest["camera_generation"]:
        raise ValueError("trajectory and archive generations disagree")
    with (pose_dir/"camera_exposure.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    poses={}
    for row in rows:
        t=np.eye(4)
        t[:3] = np.array([float(row[f"T_world_from_color_{i}{j}"]) for i in range(3) for j in range(4)]).reshape(3,4)
        cap=int(row["capture_id"])
        if cap in poses:
            raise ValueError("duplicate keyframe pose")
        poses[cap]=(int(row["color_device_ns"]),t)
    images,_=read_images(run/"vio_recording")
    refs=registered_depth(run,images)["matches"]
    image_lookup={(im.gen,im.cap):im for im in images}
    indices=[(image_lookup[(ref["camera_generation"],ref["capture_id"])],run/ref["file"]) for ref in refs
             if ref["camera_generation"]==meta["camera_generation"] and ref["capture_id"] in poses]
    if any(poses[im.cap][0]!=im.device*1000 for im,_ in indices):
        raise ValueError("color pose exposure time differs from same-CAP image")
    frames,K = archive_features(run,manifest,indices,meta["camera_generation"])
    for f in frames:
        f.pose = poses[f.cap][1]
    return frames,K,poses


def archive_features(run,manifest,indices,generation):
    times,obs,_=published_observations(run/"events.jsonl",generation)
    shape=(int(manifest["rgbd_calibration"]["color_intrinsics"]["height"])//2,
           int(manifest["rgbd_calibration"]["color_intrinsics"]["width"])//2)
    K,dist=camera_parameters(manifest,shape)
    lut=cv2.initUndistortRectifyMap(K,dist,np.eye(3),K,shape[::-1],cv2.CV_32FC1)
    orb=cv2.ORB_create(nfeatures=1100,fastThreshold=12)
    frames=[]
    for im,path in sorted(indices,key=lambda row:row[0].device):
        valid=[o for o in obs[bisect_left(times,im.host-.2):bisect_right(times,im.host)] if o[1]<=im.host]
        mask=background(shape,([o[0] for o in valid],[o[2] for o in valid]),im.host)
        if mask is None:
            mask=np.full(shape,255,np.uint8)
        uv,pts,desc=extract(image_at(run,im.cap,im.gen),cv2.imread(str(path),cv2.IMREAD_UNCHANGED),mask,lut,K,orb)
        frames.append(Frame(im.cap,im.device,uv,pts,desc,signature(desc),None))
    return frames,K


def seconds(a,b):
    return abs(a.device_us-b.device_us)*1e-6


def pose_delta(a,b):
    rel=np.linalg.inv(a)@b
    return float(np.linalg.norm(rel[:3,3])),float(np.rad2deg(Rotation.from_matrix(rel[:3,:3]).magnitude()))


def run_graph(run,pose_dir,out):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    t0=time.perf_counter()
    raw,K,poses=inputs(run,pose_dir)
    if len(raw)<4:
        raise ValueError("need at least four initialized exact RGB-D exposures")
    # Deterministic split by acquisition order; held-out CAPs never enter graph or descriptor database.
    frames=[f for i,f in enumerate(raw) if i%5!=3]
    held=[f for i,f in enumerate(raw) if i%5==3]
    initial=np.array([f.pose for f in frames])
    edges=[(i,i+1,np.linalg.inv(initial[i])@initial[i+1],"odom") for i in range(len(frames)-1)]
    loops=[];checks=0
    allcaps=sorted(poses)
    path=np.r_[0,np.cumsum(np.linalg.norm(np.diff([poses[c][1][:3,3] for c in allcaps],axis=0),axis=1))]
    cumulative=dict(zip(allcaps,path))
    for j,query in enumerate(frames):
        eligible=[i for i in range(j) if seconds(query,frames[i])>=5 and cumulative[query.cap]-cumulative[frames[i].cap]>=1.]
        checks+=min(8,len(eligible))
        match=best_verified(frames,query,eligible,K)
        if match is None:
            continue
        i,t,stats=match
        travel=float(cumulative[query.cap]-cumulative[frames[i].cap])
        direct=float(np.linalg.norm(t[:3,3]))
        excursion=max(np.linalg.norm(poses[c][1][:3,3]-initial[i,:3,3]) for c in allcaps if frames[i].cap<=c<=query.cap)
        # Distinguish a spatial revisit with an intervening excursion from a distant view of the same wall.
        revisit=bool(direct<=1.0 and excursion>=direct+.65)
        edges.append((i,j,t,"visual"))
        loops.append(dict(reference=frames[i].cap,query=query.cap,relative_pose=t.tolist(),**stats,
                          odom_intervening_path_m=travel,verified_endpoint_distance_m=direct,
                          odom_max_excursion_m=float(excursion),revisit=revisit))
    estimate,info=optimise(initial,edges)
    original=np.array([pose_delta(x,y) for x,y in zip(initial,estimate)])
    out.mkdir(parents=True, exist_ok=True)
    save_map(out/"map.npz",frames,estimate,K,run.name)
    loaded,K2,source=load_map(out/"map.npz")
    if source!=run.name or not np.array_equal(K,K2):
        raise ValueError("reloaded atlas/calibration mismatch")
    relocs=[]
    for query in held:
        # This is a map-reload test, restricted to images >=1 s away within the same recorded run.
        match=best_verified(loaded,query,[i for i,f in enumerate(loaded) if seconds(f,query)>=1],K2)
        stats=dict(query=query.cap,status="no_match")
        if match:
            i,t,quality=match
            placed=loaded[i].pose@t
            dp,dr=pose_delta(query.pose,placed)
            stats.update(status="localized",reference=loaded[i].cap,**quality,
                         seconds_apart=seconds(loaded[i],query),pose=placed.tolist(),
                         delta_from_openvins_m=dp,delta_from_openvins_deg=dr)
        relocs.append(stats)
    summary=dict(run=run.name,pose_segment=pose_dir.name,archive_rgbd=len(raw),keyframes=len(frames),
                 odometry_edges=len(frames)-1,verified_visual_edges=len(loops),
                 revisit_count=sum(e["revisit"] for e in loops),candidate_geometries=checks,
                 features=sum(len(f.points) for f in frames),holdout_queries=len(held),
                 holdout_localized=sum(x["status"]=="localized" for x in relocs),
                 optimized_nodes_max_delta_m_deg=original.max(axis=0).tolist(),
                 no_loop_path_m=float(np.linalg.norm(np.diff(initial[:,:3,3],axis=0),axis=1).sum()),
                 optimized_path_m=float(np.linalg.norm(np.diff(estimate[:,:3,3],axis=0),axis=1).sum()),
                 optimizer=info,seconds=float(time.perf_counter()-t0),map_bytes=(out/"map.npz").stat().st_size)
    (out/"report.json").write_text(json.dumps(dict(summary=summary,visual_edges=loops,
                                                reloaded_holdouts=relocs),indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,allow_nan=False))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("pose_dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run_graph(args.run,args.pose_dir,args.output)


if __name__=="__main__":
    main()

