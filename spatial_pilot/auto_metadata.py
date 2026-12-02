"""Automatic geometry/identity/route estimates. Never human-confirmed ground truth."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import math
import numpy as np
from PIL import Image
from .common import read_json
from .objects import mask_box
from .qa_geometry import mask_is_complete_candidate
from .relations import decode_rle

DYNAMIC={'person','bicycle','car'}


def fit_obb(points,trim=.02):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1:]!=(3,) or len(points)<4 or not np.isfinite(points).all():return None
    origin=np.median(points,axis=0)
    centered=points-points.mean(axis=0)
    covariance=np.einsum('ni,nj->ij',centered,centered,optimize=False)/(len(points)-1)
    _,axes=np.linalg.eigh(covariance)
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    local=np.einsum('ni,ij->nj',points-origin,axes,optimize=False)
    lo,hi=np.quantile(local,[trim,1-trim],axis=0);extent=hi-lo
    if min(extent)<=.005:return None
    return dict(center=(origin+axes@((lo+hi)/2)).tolist(),rotation=axes.tolist(),extent=extent.tolist(),
                confirmed=False,status='estimated',complete_geometry=False,
                method='robust_pca_obb_of_observed_surfaces',point_count=len(points))


def estimate_up(poses,ground_points,seed=42):
    prior=np.median(-np.asarray(poses)[:,:3,1],axis=0);prior/=np.linalg.norm(prior)
    points=np.asarray(ground_points,float);rng=np.random.default_rng(seed)
    best=None;count=0
    if points.ndim==2 and len(points)>=30:
        for _ in range(160):
            a,b,c=points[rng.choice(len(points),3,replace=False)]
            normal=np.cross(b-a,c-a);norm=np.linalg.norm(normal)
            if norm<1e-8:continue
            normal/=norm
            if normal@prior<0:normal=-normal
            if normal@prior<math.cos(math.radians(25)):continue
            inliers=np.abs(np.sum((points-a)*normal,axis=1))<.15
            if inliers.sum()>count:count=int(inliers.sum());best=normal
    fraction=count/len(points) if points.ndim==2 and len(points) else 0.
    good=best is not None and fraction>=.2
    return (best if good else prior).tolist(),dict(status='estimated',method='ground_plane_ransac_with_camera_prior' if good else 'upright_camera_prior',
        inlier_fraction=fraction,assumption='Video is approximately upright; no gravity sensor measurement.',confidence='medium' if good else 'low')


def _compatible(a,b,cfg):
    if a['category']!=b['category'] or not a.get('geometry_valid') or not b.get('geometry_valid'):return False
    overlap=set(a['observed_frames']) & set(b['observed_frames'])
    if overlap:return False  # Co-visible detections are never assumed to be one physical object.
    static=a.get('static_estimated') is True and b.get('static_estimated') is True
    if not static:
        ta,tb=a.get('observed_timestamps'),b.get('observed_timestamps')
        if not ta or not tb:return False
        gap=max(0,max(min(ta),min(tb))-min(max(ta),max(tb)))
        if gap>cfg.get('identity_max_dynamic_gap_seconds',1.):return False
    ca,cb=np.asarray(a['center_world']),np.asarray(b['center_world'])
    if np.linalg.norm(ca-cb)>cfg.get('identity_merge_distance_m',.75):return False
    color=np.abs(np.asarray(a['color_hist'])-np.asarray(b['color_hist'])).sum()/2
    return color<=cfg.get('identity_color_distance',.35)


def merge_tracks(tracks,settings):
    clusters=[];decisions=[]
    for obj in sorted(tracks,key=lambda o:(o['category'],o['first_timestamp'],o['instance_id'])):
        matches=[group for group in clusters if all(_compatible(obj,member,settings) for member in group)]
        if matches:
            group=min(matches,key=lambda g:np.linalg.norm(np.asarray(obj['center_world'])-np.asarray(g[0]['center_world'])))
            decisions.append(dict(tracklet=obj['instance_id'],merged_into=group[0]['instance_id'],method='complete_link_category_geometry_color_covisibility'))
            group.append(obj)
        else:clusters.append([obj])
    merged=[]
    for members in clusters:
        # Earliest reference remains a real observation; geometry fusion is static-only.
        obj=dict(members[0]);obj['tracklet_ids']=sorted({t for m in members for t in m['tracklet_ids']})
        obj['observed_frames']=sorted({f for m in members for f in m['observed_frames']})
        obj['observed_timestamps']=sorted({t for m in members for t in m.get('observed_timestamps',[])})
        obj['evidence_frame_ids']=sorted({f for m in members for f in m['evidence_frame_ids']})
        obj['identity_method']='automatic_complete_link_association';obj['identity_status']='estimated_instance'
        obj['identity_confidence']='medium' if len(members)>1 else 'unmerged_tracklet'
        obj['static_estimated']=all(m.get('static_estimated') is True for m in members)
        if obj['static_estimated'] and len(members)>1:
            points=np.concatenate([np.asarray(m.get('fused_points_world',m['points_world'])) for m in members if len(m['points_world'])])
            if len(points)>2048:points=points[np.linspace(0,len(points)-1,2048).astype(int)]
            obj['fused_points_world']=points.tolist();obj['center_world']=np.median(points,axis=0).tolist()
            obj['bbox3d']=fit_obb(points)
        elif not obj['static_estimated']:
            obj['bbox3d']=fit_obb(obj['points_world'])
        merged.append(obj)
    return merged,decisions


def _horizontal(v,up):
    v=np.asarray(v,float);return v-up*(v@up)


def turn_direction(facing,forward,up,margin=15):
    facing=_horizontal(facing,up);forward=_horizontal(forward,up)
    if min(np.linalg.norm(facing),np.linalg.norm(forward))<.1:return None
    facing/=np.linalg.norm(facing);forward/=np.linalg.norm(forward)
    angle=math.degrees(math.atan2(forward@np.cross(facing,up),forward@facing))
    if min(abs((angle-b+180)%360-180) for b in (-135,-45,45,135))<margin:return None
    if abs(angle)<45:return None
    return ('back' if abs(angle)>135 else 'right' if angle>0 else 'left'),angle


def make_routes(objects,poses,timestamps,world_up,settings):
    up=np.asarray(world_up,float);up/=np.linalg.norm(up);positions=np.asarray(poses)[:,:3,3]
    static=[o for o in objects if o.get('static_estimated') is True and o.get('geometry_valid')]
    near=settings.get('route_landmark_radius_m',2.5);nearby={}
    for obj in static:
        delta=positions-np.asarray(obj['center_world']);d=np.linalg.norm(delta-np.outer(np.sum(delta*up,axis=1),up),axis=1)
        if d.min()<=near:nearby[obj['instance_id']]=(int(np.argmin(d)),float(d.min()))
    routes=[]
    for start in static:
        if start['instance_id'] not in nearby:continue
        begin,sd=nearby[start['instance_id']]
        for end in static:
            if end['instance_id']==start['instance_id'] or end['instance_id'] not in nearby:continue
            finish,ed=nearby[end['instance_id']]
            if finish-begin<10:continue
            path=positions[begin:finish+1];forward=_horizontal(path[-1]-path[0],up);length=np.linalg.norm(forward)
            if not settings.get('route_min_length_m',2.)<=length<=settings.get('route_max_length_m',20.):continue
            direction=forward/length;delta=path-path[0];flat=delta-np.outer(np.sum(delta*up,axis=1),up)
            along=np.sum(flat*direction,axis=1);lateral=np.linalg.norm(flat-np.outer(along,direction),axis=1)
            if lateral.max()>settings.get('route_max_lateral_error_m',.8):continue
            if np.any(np.diff(along)<-.25):continue
            turn_types=set()
            for facing in static:
                if facing['instance_id'] in (start['instance_id'],end['instance_id']):continue
                answer=turn_direction(np.asarray(facing['center_world'])-path[0],forward,up)
                if answer is None:continue
                turn,angle=answer
                if turn in turn_types:continue
                turn_types.add(turn)
                routes.append(dict(confirmed=False,auto_generated=True,start=start['instance_id'],end=end['instance_id'],
                    start_facing=facing['instance_id'],actions=[dict(action='turn',direction=turn),dict(action='forward',target=end['instance_id'])],
                    annotation_source='camera_trajectory',method='vsi_style_turn_blank_on_observed_path',
                    evidence_frame_ids=list(range(begin,finish+1)),time_range=[float(timestamps[begin]),float(timestamps[finish])],
                    path_checks=dict(start_landmark_distance_m=sd,end_landmark_distance_m=ed,
                        max_lateral_error_m=float(lateral.max()),segment_length_m=float(length),turn_angle_degrees=float(angle)),
                    caveat='Route connects camera positions near landmarks along an observed traversal, not exact object centers or a globally verified shortest path. Initial facing is a stated hypothetical orientation.'))
                if len(turn_types)==3:break
            if len(routes)>=settings.get('max_candidates_per_task',40):return routes[:settings.get('max_candidates_per_task',40)]
    return routes


def enrich_scene(folder,scene,settings):
    """Complete all automatic metadata with explicit estimated provenance."""
    from .qa_geometry import fingerprint
    if fingerprint(folder)!=scene['input_fingerprint']:raise ValueError('Evidence changed during automatic metadata generation')
    source=read_json(folder/'objects.json')['objects'];tracks={o['object_id']:o for o in source}
    frames=read_json(folder/'frame_index.json')
    with np.load(folder/'geometry.npz',allow_pickle=False) as archive:data={k:archive[k] for k in archive.files}
    appearance_hashes={}
    @lru_cache(maxsize=24)
    def rgb(fid):
        path=folder/frames[fid]['image_path']
        if str(fid) not in appearance_hashes:appearance_hashes[str(fid)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:return np.asarray(image.convert('RGB')).copy()
    def project(fid,mask,seed,n=96,trim=True):
        depth=data['depth'][fid];y,x=np.nonzero(mask & np.isfinite(depth) & (depth>.1) & (depth<150))
        if len(x)<20:return np.empty((0,3)),None
        if trim:
            z=depth[y,x];lo,hi=np.quantile(z,[.05,.95]);keep=(z>=lo)&(z<=hi);x,y=x[keep],y[keep]
        rng=np.random.default_rng(seed);pick=rng.choice(len(x),min(n,len(x)),replace=False);x,y=x[pick],y[pick]
        pixels=np.stack([x,y,np.ones(len(x))]);camera=np.einsum('ij,jn->in',np.linalg.inv(data['intrinsics'][fid]),pixels,optimize=False)*depth[y,x]
        pose=data['camera_to_world'][fid];points=(np.einsum('ij,jn->in',pose[:3,:3],camera,optimize=False)+pose[:3,3:4]).T
        colors=rgb(fid)[y,x]/255.
        hist=np.concatenate([np.histogram(colors[:,c],bins=8,range=(0,1))[0] for c in range(3)]).astype(float)
        hist/=hist.sum()
        return points,hist
    enriched=[]
    for obj in scene['instances']:
        all_obs=[obs for tid in obj['tracklet_ids'] for obs in tracks[tid]['observations']]
        clear=[];boxes={}
        for obs in all_obs:
            mask=decode_rle(obs['mask_rle']);box=mask_box(mask,1)
            if box:boxes[str(obs['frame_id'])]=list(box)
            if mask_is_complete_candidate(mask,settings['minimum_visible_pixels'],settings['border_margin_pixels']):clear.append(obs)
        clear.sort(key=lambda o:o['timestamp'])
        subset=[clear[i] for i in np.unique(np.linspace(0,len(clear)-1,min(len(clear),5)).astype(int))]
        clouds=[];centers=[];colors=[];evidence=[]
        for obs in subset:
            seed=settings['seed']+int(hashlib.sha256((obj['instance_id']+str(obs['frame_id'])).encode()).hexdigest()[:8],16)
            points,hist=project(obs['frame_id'],decode_rle(obs['mask_rle']),seed)
            if len(points):clouds.append(points);centers.append(np.median(points,axis=0));colors.append(hist);evidence.append(obs['frame_id'])
        obj=dict(obj,observed_frames=sorted({o['frame_id'] for o in all_obs}),
                 observed_timestamps=sorted({o['timestamp'] for o in all_obs}),frame_boxes=boxes,
                 color_hist=np.mean(colors,axis=0).tolist() if colors else [1.]+[0.]*23)
        if clouds:
            anchor=np.median(centers,axis=0);scatter=float(np.median(np.linalg.norm(np.asarray(centers)-anchor,axis=1)))
            span=float(np.linalg.norm(np.ptp(np.concatenate(clouds),axis=0)))
            static=obj['category'] not in DYNAMIC and scatter<=max(.75,.15*span)
            obj.update(static_estimated=bool(static),staticness_method='category_prior_and_world_anchor_consistency',
                       staticness_scatter_m=scatter,staticness_observations=len(centers))
            # Preserve synchronous reference-frame samples for distances; fuse only static geometry.
            fused=np.concatenate(clouds) if static else np.asarray(obj['points_world'])
            obj['bbox3d']=fit_obb(fused)
            if static:
                obj['fused_points_world']=fused.tolist();obj['center_world']=np.median(fused,axis=0).tolist()
            obj['evidence_frame_ids']=sorted(set(obj['evidence_frame_ids'])|set(evidence))
        else:obj.update(static_estimated=False,bbox3d=None)
        enriched.append(obj)
    merged,decisions=merge_tracks(enriched,settings)
    # Estimate gravity direction from bottom-image depth samples and camera roll prior.
    ground=[]
    for fid in range(0,len(frames),max(1,len(frames)//10)):
        depth=data['depth'][fid];mask=np.zeros(depth.shape,bool);mask[int(.65*len(mask)):]=True
        mask &= np.isfinite(depth)&(depth>.5)&(depth<20)
        points,_=project(fid,mask,settings['seed']+fid,400,trim=False)
        if len(points):ground.extend(points.tolist())
    up,up_info=estimate_up(data['camera_to_world'],ground,settings['seed'])
    counts=Counter(o['category'] for o in merged)
    # A small candidate set for combinatorial tasks; full inventory remains available for count/minimum-distance.
    pools={c:sorted([o for o in merged if o['category']==c],key=lambda o:(not o.get('static_estimated'),-len(o['observed_frames']),o['instance_id'])) for c in sorted(counts)}
    selected=[]
    while any(pools.values()) and len(selected)<settings['max_review_instances']:
        for pool in pools.values():
            if pool and len(selected)<settings['max_review_instances']:selected.append(pool.pop(0)['instance_id'])
    scene.update(instances=merged,qa_candidate_ids=selected,world_up=up,world_up_estimation=up_info,
                 automatic_metadata=True,appearance_frame_sha256=appearance_hashes,inventory_status='estimated_from_all_eligible_tracks',
                 estimated_categories=sorted(counts),estimated_counts=dict(counts),identity_merges=decisions,
                 metadata_methods=dict(identity='complete_link_category_geometry_color_covisibility',size='observed_surface_obb_proxy',
                     staticness='category_prior_and_anchor_consistency',up=up_info['method']))
    scene['routes']=make_routes(merged,data['camera_to_world'],data['timestamps'],up,settings)
    # Internal association helpers need not bloat exported unified metadata.
    for obj in merged:
        obj.pop('frame_boxes',None);obj.pop('color_hist',None);obj.pop('fused_points_world',None)
    return scene
