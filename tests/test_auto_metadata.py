import numpy as np
from spatial_pilot.auto_metadata import fit_obb, estimate_up, merge_tracks, make_routes


def track(i, center, frames, category='bench', color=None):
    p=np.array(center,float)
    return dict(instance_id=i,category=category,reference=i,confirmed=False,qa_eligible=True,
        visibility_status='auto_filtered',static_estimated=True,geometry_valid=True,
        center_world=p.tolist(),points_world=[(p+o).tolist() for o in [[-.1,0,0],[.1,0,0],[0,.1,0],[0,0,.1]]],
        observed_frames=frames,observed_timestamps=[f*.2 for f in frames],tracklet_ids=[i],frame_boxes={str(f):[0,0,.1,.1] for f in frames},
        color_hist=color or [1.,0.,0.],first_timestamp=frames[0]*.2,first_frame_id=frames[0],
        full_view_frame_id=frames[0],evidence_frame_ids=frames,identity_method='tracklet')


def test_obb_recovers_rotated_box_dimensions_without_claiming_complete_geometry():
    corners=np.array([[x,y,z] for x in [-1,1] for y in [-2,2] for z in [-3,3]],float)
    a=.4;r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    box=fit_obb(corners@r.T,trim=0)
    np.testing.assert_allclose(sorted(box['extent']),[2,4,6],atol=1e-6)
    assert box['complete_geometry'] is False and box['confirmed'] is False


def test_ground_up_is_estimated_with_camera_prior():
    poses=np.repeat(np.eye(4)[None],4,axis=0)
    points=np.array([[x,1,z] for x in range(-5,6) for z in range(1,11)],float)
    up,meta=estimate_up(poses,points,seed=2)
    np.testing.assert_allclose(up,[0,-1,0],atol=1e-6)
    assert meta['status']=='estimated'


def test_co_visible_distinct_objects_never_merge():
    a,b=track('a',[0,0,0],[0,1]),track('b',[.1,0,0],[0,1])
    b['frame_boxes']={'0':[.5,0,.6,.1],'1':[.5,0,.6,.1]}
    merged,log=merge_tracks([a,b],{})
    assert len(merged)==2


def test_matching_static_fragments_merge_and_inventory_counts_instances():
    a,b=track('a',[0,0,0],[0,1]),track('b',[.1,0,0],[10,11])
    merged,log=merge_tracks([a,b],{})
    assert len(merged)==1 and set(merged[0]['tracklet_ids'])=={'a','b'}
    assert merged[0]['observed_timestamps']==[0.,.2,2.,2.2]
    assert merged[0]['confirmed'] is False


def test_dynamic_tracklets_do_not_merge_across_long_gaps():
    a,b=track('a',[0,0,0],[0,1],'person'),track('b',[.1,0,0],[100,101],'person')
    a['static_estimated']=b['static_estimated']=False
    assert len(merge_tracks([a,b],{})[0])==2


def test_routes_are_backed_by_traversed_path_and_landmark_proximity():
    poses=np.repeat(np.eye(4)[None],31,axis=0);poses[:,2,3]=np.linspace(0,6,31)
    objects=[track('a',[1,0,0],[0]),track('b',[1,0,6],[30]),track('c',[-4,0,0],[0])]
    routes=make_routes(objects,poses,np.arange(31)*.2,[0,-1,0],{})
    assert routes
    r=routes[0]
    assert r['annotation_source']=='camera_trajectory' and r['confirmed'] is False
    assert 2<=len(r['actions'])<=5 and r['evidence_frame_ids']
    assert r['actions'][-1]['action']=='forward'
    # No landmark near the traversed path: don't invent connectivity.
    for o in objects:o['center_world'][0]+=100
    assert make_routes(objects,poses,np.arange(31)*.2,[0,-1,0],{})==[]


def test_mixed_static_cluster_cannot_be_promoted_to_static():
    a,b=track('a',[0,0,0],[0,1]),track('b',[.1,0,0],[2,3])
    b['static_estimated']=False
    merged,_=merge_tracks([a,b],{})
    assert len(merged)==1 and merged[0]['static_estimated'] is False
    assert merged[0]['points_world']==a['points_world']


def test_overlapping_boxes_do_not_prove_covisible_identity():
    a,b=track('a',[0,0,0],[0,1]),track('b',[.1,0,0],[0,1])
    assert len(merge_tracks([a,b],{})[0])==2


def test_dynamic_gap_uses_timestamps_not_assumed_fps():
    a,b=track('a',[0,0,0],[0,1],'person'),track('b',[.1,0,0],[2,3],'person')
    a['static_estimated']=b['static_estimated']=False
    a['observed_timestamps']=[0.,2.];b['observed_timestamps']=[4.,6.]
    assert len(merge_tracks([a,b],{})[0])==2
