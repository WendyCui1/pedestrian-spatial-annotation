"""Small review proposals and unified, evidence-backed instances for QA."""
import hashlib
from pathlib import Path
import numpy as np
from .common import read_json
from .relations import decode_rle, validate_geometry


def mask_is_complete_candidate(mask, minimum_pixels=100, margin=2):
    mask=np.asarray(mask,bool)
    if mask.ndim!=2 or min(mask.shape)<=2*margin or mask.sum()<minimum_pixels:
        return False
    return not (mask[:margin].any() or mask[-margin:].any() or mask[:,:margin].any() or mask[:,-margin:].any())


def surface_distance(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1:]!=(3,) or b.shape[1:]!=(3,) or not len(a) or not len(b):
        raise ValueError('Expected nonempty Nx3 surface points')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite surface points')
    return float(np.sqrt(((a[:,None]-b[None,:])**2).sum(axis=2)).min())


def fingerprint(folder):
    digest=hashlib.sha256()
    for name in ('geometry.json','geometry.npz','frame_index.json','objects.json'):
        digest.update(name.encode())
        with (folder/name).open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def prepare_review(folder, settings):
    objects=read_json(folder/'objects.json')
    proposals=[]
    for obj in objects['objects']:
        best=None;appeared=False
        for obs in obj['observations']:
            mask=decode_rle(obs['mask_rle'])
            appeared=appeared or mask.sum()>settings['appearance_min_pixels']
            if mask_is_complete_candidate(mask,settings['minimum_visible_pixels'],settings['border_margin_pixels']):
                if best is None or mask.sum()>best[0]:best=(int(mask.sum()),obs)
        if best and appeared:
            proposals.append((obj['category'],best[0],dict(instance_id=obj['object_id'],
                tracklet_ids=[obj['object_id']],category=obj['category'],
                reference='',proposal_description=obj.get('referring_description',obj['category']),confirmed=False,static=False,
                full_view_frame_id=best[1]['frame_id'],bbox3d=None)))
    # Round-robin across categories, largest clear mask first within each category.
    groups={c:sorted([p for p in proposals if p[0]==c],key=lambda p:(-p[1],p[2]['instance_id'])) for c in sorted({p[0] for p in proposals})}
    selected=[]
    while len(selected)<settings['max_review_instances'] and any(groups.values()):
        for group in groups.values():
            if group and len(selected)<settings['max_review_instances']:selected.append(group.pop(0)[2])
    return dict(schema_version='qa-review-1',sample_id=folder.name,input_fingerprint=fingerprint(folder),
                instructions='Border-clear masks are proposals only. Confirm full visibility, identity and unambiguous reference; merge tracklet_ids. Mark static only after checking motion. complete_categories means ALL physical instances were audited and fully visible at least once. Add omitted instances before certifying inventory. bbox3d must describe the full object, not a partial visible-point box. Routes must be manually authored.',
                world_up=None,complete_categories=[],instances=selected,routes=[])



def prepare_automatic(folder, settings):
    """Use border/area filtering directly, without asserting human confirmation."""
    tracks=read_json(folder/'objects.json')['objects']
    inventory_settings=dict(settings)
    if settings.get('auto_complete_metadata',False):
        inventory_settings['max_review_instances']=len(tracks)
    review=prepare_review(folder,inventory_settings)
    byid={obj['object_id']:obj for obj in tracks}
    candidates={};counts={};ranks={}
    labels={'person':'行人','bicycle':'自行车','car':'汽车','bench':'长椅',
            'trash bin':'垃圾桶','planter':'花盆','door':'门','lamp post':'灯柱',
            'traffic sign':'交通标志','chair':'椅子','table':'桌子','column':'柱子'}
    # Rank all visible detections of a category, not merely the selected subset.
    for track in tracks:
        for obs in track['observations']:
            mask=decode_rle(obs['mask_rle']);cols=np.flatnonzero(mask.any(axis=0))
            if len(cols):
                ranks.setdefault((obs['frame_id'],track['category']),[]).append(
                    ((float(cols[0])+float(cols[-1]))/2,track['object_id']))
    for obj in review['instances']:
        valid=[]
        for obs in byid[obj['instance_id']]['observations']:
            if mask_is_complete_candidate(decode_rle(obs['mask_rle']),settings['minimum_visible_pixels'],settings['border_margin_pixels']):
                valid.append(obs);counts[obs['frame_id']]=counts.get(obs['frame_id'],0)+1
        candidates[obj['instance_id']]=valid
    # Favor shared full-view frames so moving objects are compared synchronously.
    for obj in review['instances']:
        obs=max(candidates[obj['instance_id']],key=lambda o:(counts[o['frame_id']],-o['frame_id']))
        fid=obs['frame_id'];rank=1+[oid for _,oid in sorted(ranks[(fid,obj['category'])])].index(obj['instance_id'])
        obj.update(auto_selected=True,full_view_frame_id=fid,
                   reference=f"视频 {obs['timestamp']:.2f} 秒画面中从左数第 {rank} 个{labels.get(obj['category'],obj['category'])}")
    review.update(selection_mode='automatic',instructions='Automatic border/area filter only; full visibility and physical identity are not human verified. No complete category inventory, staticness, full 3D box or manual route is inferred.')
    return review

def assemble_scene(folder, sample, video_path, review, settings, allow_automatic=False):
    if review['sample_id']!=folder.name or review['input_fingerprint']!=fingerprint(folder):
        raise ValueError('Review belongs to different/stale annotation inputs')
    objects=read_json(folder/'objects.json');tracks={o['object_id']:o for o in objects['objects']}
    frames=read_json(folder/'frame_index.json');meta=read_json(folder/'geometry.json')
    with np.load(folder/'geometry.npz',allow_pickle=False) as archive:data={k:archive[k] for k in archive.files}
    validate_geometry(data)
    if meta['depth_convention']!='z' or meta['pose_convention']!='camera_to_world':raise ValueError('Unsupported geometry')
    if len(frames)!=len(data['depth']):raise ValueError('Frame alignment mismatch')
    for i,f in enumerate(frames):
        if f['frame_id']!=i or abs(f['timestamp']-data['timestamps'][i])>1e-6 or f['source_frame_index']!=data['source_frame_indices'][i]:
            raise ValueError('Frame timestamp mismatch')
    audited=set(review.get('complete_categories',[]))
    if any(o['category'] in audited and o.get('confirmed') is not True for o in review['instances']):
        raise ValueError('Complete category contains an unconfirmed instance')
    accepted=[];used=set();ids=set();rejections=[]
    for obj in review['instances']:
        human=obj.get('confirmed') is True
        automatic=allow_automatic and review.get('selection_mode')=='automatic' and obj.get('auto_selected') is True
        if not human and not automatic:continue
        oid=obj['instance_id']
        if oid in ids:raise ValueError('Duplicate instance_id')
        ids.add(oid)
        if not obj.get('reference','').strip():raise ValueError('Confirmed instance needs an unambiguous reference')
        track_ids=obj['tracklet_ids']
        if not track_ids or len(set(track_ids))!=len(track_ids):raise ValueError('Invalid tracklet_ids')
        observations=[]
        for tid in track_ids:
            if tid in used or tid not in tracks:raise ValueError('Tracklet reused or unknown')
            used.add(tid)
            if tracks[tid]['category']!=obj['category']:raise ValueError('Merged category mismatch')
            observations.extend(tracks[tid]['observations'])
        eligible=[];full_masks=[]
        for obs in observations:
            fid=obs['frame_id']
            if type(fid)!=int or not 0<=fid<len(frames) or abs(obs['timestamp']-data['timestamps'][fid])>1e-6:raise ValueError('Observation alignment mismatch')
            mask=decode_rle(obs['mask_rle'])
            if mask.shape!=data['depth'].shape[1:]:raise ValueError('Mask resolution mismatch')
            if mask.sum()>settings['appearance_min_pixels']:eligible.append(obs)
            if fid==obj['full_view_frame_id']:full_masks.append(mask)
        if not full_masks or not eligible:raise ValueError('Full view/appearance evidence missing')
        mask=np.logical_or.reduce(full_masks)
        if not mask_is_complete_candidate(mask,settings['minimum_visible_pixels'],settings['border_margin_pixels']):
            raise ValueError('Confirmed full view is truncated or too small')
        fid=obj['full_view_frame_id'];depth=data['depth'][fid]
        y,x=np.nonzero(mask & np.isfinite(depth) & (depth>0))
        geometry_valid=len(x)>=settings['minimum_visible_pixels']
        points=np.empty((0,3));center=None
        if not geometry_valid:
            rejections.append(dict(instance_id=oid,reason='insufficient_valid_depth_geometry_only'))
        else:
            seed=int(hashlib.sha256(oid.encode()).hexdigest()[:8],16)+settings['seed']
            take=np.random.default_rng(seed).choice(len(x),min(len(x),settings['surface_sample_points']),replace=False)
            pixels=np.stack([x[take],y[take],np.ones(len(take))])
            camera=(np.linalg.inv(data['intrinsics'][fid])@pixels)*depth[y[take],x[take]]
            pose=data['camera_to_world'][fid];points=(pose[:3,:3]@camera+pose[:3,3:4]).T
            if not np.isfinite(points).all():raise ValueError('Nonfinite projected points')
            center=np.median(points,axis=0).tolist()
        first=min(eligible,key=lambda o:o['timestamp'])
        accepted.append(dict(obj,qa_eligible=True,visibility_status='human_confirmed' if human else 'auto_filtered',points_world=points.tolist(),center_world=center,geometry_valid=geometry_valid,
                             first_timestamp=float(first['timestamp']),first_frame_id=first['frame_id'],
                             evidence_frame_ids=sorted({fid,first['frame_id']})))
    references=[o['reference'] for o in accepted]
    if len(set(references))!=len(references):raise ValueError('Ambiguous duplicate object references')
    return dict(sample_id=folder.name,dataset='Sekai-Real-Walking-HQ',video_path=video_path,
                source_group=sample.get('youtube_id',sample.get('source_url',folder.name)),
                scale_status=meta['scale_status'],length_unit=meta.get('length_unit'),
                input_fingerprint=review['input_fingerprint'],world_up=review.get('world_up'),
                complete_categories=review.get('complete_categories',[]),instances=accepted,
                routes=review.get('routes',[]),rejections=rejections)
