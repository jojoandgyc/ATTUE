"""Independent comparison of the legacy rolling grid and the evidence-map factory."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from attue.evidence_map import change_frame, factory
from attue.field_view import image_at
from attue.history_stream_replay import inputs
from attue.navigation_shadow import MapFrame, compose, frame_rows, history_provider
from attue.region_audit import LEFT_PANEL, membership, polygon, roi_mask
from attue.history_trace import sampled_obstacles
from attue.history_replay import planar_metadata, recorded_inputs, json_file
from attue import perception as pc


def count(grid,mask):
    return {name:int((grid[mask]==v).sum()) for v,name in ((-1,"unknown"),(0,"free"),(1,"occupied"))}


def compare(run,products,traj):
    metadata=json_file(traj/"metadata.json")
    first,last=metadata["first_cap"],metadata["last_cap"]
    rows,res,origin,_,unsupported=inputs(run,products/"perception/snapshots.npz",traj,first,last,last-first+1)
    logs=frame_rows(products/"perception/frames.csv")
    new=factory(run); old=history_provider(res)
    roi=roi_mask(rows[0].grid.shape,origin,res,polygon())
    detail=[];focus=None
    for row in rows:
        f=MapFrame(row.cap,row.camera_generation,row.odom_epoch,row.exposure_s,row.pose,row.grid,origin,res,
                   float(logs[row.cap]["sampled_at"]),row.color_us,row.device_us)
        before,_=compose(old(f),f)
        static,dynamic=new(f); after,_=compose((static,dynamic),f)
        retrospect=f.grid
        k=(f.camera_generation,f.pair_host_s,f.color_device_us,f.depth_device_us)
        ready=new.pairs[k]
        eligible=[e for e in new.detections if e[0]<=ready and e[1]==f.pair_host_s and e[2]==f.cap
                  and new.capture_times.get((e[2],e[1]))==f.camera_generation]
        raw=new.records[(f.camera_generation,f.pair_host_s)][0]; binding=raw["camera_binding"]
        dep=pc._read_depth(new.folder,raw); geom=pc.camera_geometry(binding,dep.shape)
        mount=new.mounts[(f.camera_generation,binding["device"]["serial"])]
        current=pc.make_grid(dep,geom,mount,eligible[-1][3] if eligible else ())
        test=current==1; past=retrospect==1
        record=dict(cap=f.cap,epoch=f.epoch,occupied=int(test.sum()),retained=int((test&(after==1)).sum()),
                    retrospective_occupied=int(past.sum()),retrospective_retained=int((past&(after==1)).sum()),
                    retrospective_only=int((past&~test).sum()),availability_only=int((~past&test).sum()),
                    current_free=int((current==0).sum()),retained_free=int(((current==0)&(after==0)).sum()),
                    current_static=int((test&(static==1)).sum()),current_dynamic=int((test&dynamic).sum()),
                    shared_static_dynamic=int((test&(static==1)&dynamic).sum()))
        record.update(new.last_evidence)
        detail.append(record)
        if f.cap!=1851:continue
        if row.exposure_s-rows[0].exposure_s<new.ttl:
            raise ValueError("insufficient real warmup")
        meta,_,rot,_=planar_metadata(run,traj)
        pairs,_,_=recorded_inputs(run,meta,rot)
        folder,records,mounts,_=pc._read_depth_index(run)
        cache=(folder,records,mounts,pc.archive_events(run),f.camera_generation,pairs)
        state=(f.cap,f.depth_host_s,f.epoch,f.pose,row.pose_source,f.grid)
        rr,cc,_,uv,boxmatch,_,_,_=sampled_obstacles(run,state,cache)
        controls={}
        for name,mask in (("same_capture_person_box",boxmatch),("left_fixture_image_sample",membership(uv,[LEFT_PANEL]))):
            coords=np.unique(np.stack((rr[mask],cc[mask]),axis=1),axis=0); j,i=coords.T
            controls[name]=dict(endpoints=int(mask.sum()),raw_occupied_cells=len(coords),
                                realtime_occupied_cells=int((current[j,i]==1).sum()),
                                retained_cells=int((after[j,i]==1).sum()),dynamic_cells=int(dynamic[j,i].sum()),
                                static_cells=int((static[j,i]==1).sum()),outside_blue=int((~roi[j,i]).sum()))
        residual=np.column_stack(np.nonzero(roi&(after==1)&(current==-1)))
        provenance={}
        times={a.exposure_s:a.cap for a in rows}
        for sample in new.history:
            if sample.time>=f.depth_host_s:continue
            xyz=change_frame(sample.points[sample.confirmed],f.pose,True)
            ids=np.floor((xyz[:,:2]-origin)/res).astype(int)
            for j,i in residual:
                keep=(ids[:,0]==i)&(ids[:,1]==j)
                if keep.any():
                    provenance.setdefault(f"{j},{i}",[]).append(dict(cap=times[sample.time],age_s=f.depth_host_s-sample.time,
                        points_local_xyz_m=xyz[keep].tolist()))
        evidence=dict(cap=1851,prior_warmup_s=f.depth_host_s-rows[0].exposure_s,
                      prior_warmup_frames=len(detail)-1,region_cells=int(roi.sum()),
                      current=count(current,roi),retrospective_current=count(retrospect,roi),
                      old=count(before,roi),new=count(after,roi),controls=controls,
                      old_occupied_become=count(after,(before==1)&roi),new_occupied_sources=provenance,
                      new_occupied_rc=residual.tolist(),outside_current_occupied=int(((~roi)&test).sum()),
                      outside_current_retained=int(((~roi)&test&(after==1)).sum()),
                      old_and_new_real_frame=True)
        focus=(f,before.copy(),after.copy(),logs[f.cap],evidence)
    if focus is None:raise ValueError("CAP1851 missing")
    provider_hash=hashlib.sha256(Path(inspect.getfile(factory)).read_bytes()).hexdigest()
    from .source_free import SourceFree
    floor_hash=hashlib.sha256(Path(inspect.getfile(SourceFree)).read_bytes()).hexdigest()
    report=dict(run=run.name,provider_sha256=provider_hash,source_free_sha256=floor_hash,epoch_dataset=[first,last],first_supported_cap=rows[0].cap,last_supported_cap=rows[-1].cap,
                unsupported=unsupported,frames=len(rows),all_frame_current_occupied=sum(d["occupied"] for d in detail),
                all_frame_retained_occupied=sum(d["retained"] for d in detail),all_frames_keep_every_current_hit=all(d["retained"]==d["occupied"] for d in detail),
                retrospective_current_occupied=sum(d["retrospective_occupied"] for d in detail),
                retrospective_retained=sum(d["retrospective_retained"] for d in detail),
                retrospective_only_count=sum(d["retrospective_only"] for d in detail),
                per_frame_current_definition="independently reconstruct from registered depth and only the same-exposure boxes emitted by depth publication; retrospective refers to stored grids that also used later detections",
                all_frames_keep_every_current_free=all(d["retained_free"]==d["current_free"] for d in detail),
                scope="single registered-depth archived middle odometry epoch; per-frame raw counts include repeat surfaces",
                focus=focus[-1],frame_checks=detail)
    return report,focus


def plot(run,report,focus,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle,Patch
    for font in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),Path("C:/Windows/Fonts/msyh.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
            break
    plt.rcParams["axes.unicode_minus"]=False
    f,before,after,log,data=focus
    fig,axes=plt.subplots(1,3,figsize=(14.7,5.4),gridspec_kw={"width_ratios":[1.1,1,1]})
    fig.subplots_adjust(left=.025,right=.97,wspace=.22,top=.82,bottom=.20)
    fig.suptitle("CAP1851　｜　旧算法与新算法在同一次深度曝光上的实际输出",fontsize=17,fontweight="bold")
    photo=image_at(run,f.cap,f.camera_generation);h,w=photo.shape
    axes[0].imshow(photo,cmap="gray",vmin=0,vmax=255)
    for b,color in ((json.loads(log["target_bbox"]),"#3fe4ca"),(LEFT_PANEL,"#E3A845")):
        x0,y0,x1,y1=b;axes[0].add_patch(Rectangle((x0*w,y0*h),(x1-x0)*w,(y1-y0)*h,fill=False,ec=color,lw=1.5))
    axes[0].set_title("实拍　｜　人物框与左侧立面抽样");axes[0].axis("off")
    poly=np.vstack((polygon(),polygon()[0]))
    pal=["#b8c2ca","#fffbed","#794533"]
    target=json.loads(log["target_xy"])
    for ax,grid,k,title in zip(axes[1:],(before,after),("old","new"),("旧输出　双次栅格投影","新输出　当前与静态证据分层")):
        ox,oy=f.origin; res=f.resolution; counter=data[k]
        ax.imshow(grid[::-1].T,origin="lower",extent=(-oy-grid.shape[0]*res,-oy,ox,ox+grid.shape[1]*res),
                  cmap=ListedColormap(pal),vmin=-1,vmax=1,interpolation="nearest")
        ax.plot(-poly[:,1],poly[:,0],color="#3166c6",lw=1.7)
        ax.plot(-target[1],target[0],"*",ms=11,color="#007963")
        ax.add_patch(Rectangle((-.31,-.15),.62,1.27,fill=False,ec="#26465b",lw=1.5))
        ax.set(xlim=(-1.65,1.65),ylim=(-.30,3),xlabel="← 车左　　横向 (m)　　车右 →",ylabel="后轴前向 (m)")
        ax.set_title(title+f"\n圈内占据 {counter['occupied']}　空地 {counter['free']}　未知 {counter['unknown']}",fontsize=11)
    fig.legend(handles=[Patch(fc=c,ec="#aaa" if i==1 else "none",label=k) for i,(c,k) in enumerate(zip(pal,["未知","观测空地","占据"]))],
               loc="lower center",bbox_to_anchor=(.52,.059),ncol=3,frameon=False)
    fig.text(.5,.02,"蓝圈按现场标注数字化。灰色表示观测不足；车身轮廓使用本次回放尺寸。",ha="center",fontsize=9)
    fig.savefig(output,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","products","trajectory"):p.add_argument(k,type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    report,focus=compare(a.run,a.products,a.trajectory)
    (a.output/"provider.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    plot(a.run,report,focus,a.output/"provider.png")
    print(json.dumps({k:v for k,v in report.items() if k not in ("frame_checks","unsupported")},indent=2))


if __name__=="__main__":
    main()
