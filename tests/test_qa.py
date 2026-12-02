import copy
import numpy as np
import pytest
from spatial_pilot.qa import numeric_options, generate_scene, balance_questions, TASKS
from spatial_pilot.qa_geometry import mask_is_complete_candidate, surface_distance
from spatial_pilot.evaluate_qa import score_predictions


def instance(i, category, xyz, time=0):
    return dict(instance_id=i, category=category, reference=i, confirmed=True,
                static=True, center_world=xyz, points_world=[xyz], first_timestamp=time,
                evidence_frame_ids=[int(time*5)], full_view_frame_id=int(time*5),
                bbox3d={'extent':[1.,2.,3.], 'confirmed':True})


def scene():
    return dict(sample_id='s1', dataset='test', video_path='v.mp4', scale_status='estimated',
                world_up=[0,1,0], complete_categories=['tree','bench','bin','door','sign','lamp'], routes=[],
                instances=[instance('a','bench',[0,0,0]),instance('b','bin',[0,0,2],2),
                           instance('c','door',[4,0,0],4),instance('d','sign',[-8,0,0],6),
                           instance('e','lamp',[0,0,-16],8),instance('f','tree',[20,0,0],10),
                           instance('g','tree',[30,0,0],12)])


def test_border_clear_is_only_candidate_and_small_masks_fail():
    m=np.zeros((20,20),bool);m[3:17,3:17]=1
    assert mask_is_complete_candidate(m, minimum_pixels=100, margin=2)
    m[0,5]=1
    assert not mask_is_complete_candidate(m, minimum_pixels=100, margin=2)
    assert not mask_is_complete_candidate(np.eye(20,dtype=bool),100,2)


def test_absolute_distance_is_minimum_pairwise_surface_distance():
    assert surface_distance([[0,0,0],[10,0,0]], [[11,0,0],[20,0,0]]) == 1.


def test_no_unconfirmed_object_can_enter_any_task():
    s=scene()
    for obj in s['instances']:obj['confirmed']=False
    assert generate_scene(s,{})[0] == []


def test_generators_cover_six_tasks_and_numeric_options_include_truth():
    rows,_=generate_scene(scene(),{})
    assert set(TASKS[:-1]) <= {q['task_type'] for q in rows}
    for q in rows:
        assert len(q['options'])==4 and set(q['options'])==set('ABCD')
        assert q['options'][q['answer_letter']]==q['ground_truth']
        assert q['evidence_frame_ids']
    assert all(q['ground_truth']==2 for q in rows if q['task_type']=='object_count')


def test_missing_inventory_bbox_and_up_disable_corresponding_tasks():
    s=scene();s['complete_categories']=[];s['world_up']=None
    for o in s['instances']:o['bbox3d']=None
    rows,reasons=generate_scene(s,{})
    assert not {'object_count','object_size','relative_direction'} & {q['task_type'] for q in rows}
    assert reasons


def test_order_rejects_close_timestamps():
    s=scene()
    for o in s['instances']:o['first_timestamp']=0
    assert not any(q['task_type']=='appearance_order' for q in generate_scene(s,{})[0])


def test_numeric_options_distinct_after_rounding_and_count_integer():
    opts=numeric_options(2,integer=True,seed=3)
    assert len(opts)==len(set(opts))==4 and 2 in opts
    assert all(isinstance(n,int) and n>0 for n in opts)
    assert numeric_options(0.001,integer=False,seed=0) is None


def test_manual_route_has_one_blank_and_uses_unique_confirmed_landmarks():
    s=scene();s['routes']=[dict(confirmed=True,start='a',end='b',start_facing='c',actions=[
        {'action':'turn','direction':'left'}, {'action':'forward','target':'b'}])]
    rows,_=generate_scene(s,{})
    route=[q for q in rows if q['task_type']=='route_planning']
    assert route and route[0]['question'].count('[请填写]')==1
    assert route[0]['ground_truth']=='左'
    s['routes'][0]['end']='f'  # tree is not unique
    assert not any(q['task_type']=='route_planning' for q in generate_scene(s,{})[0])


def test_human_route_can_be_added_to_automatically_annotated_scene():
    s=scene();s['automatic_metadata']=True
    s['routes']=[dict(confirmed=True,annotation_source='manual',start='a',end='b',start_facing='c',actions=[
        {'action':'turn','direction':'left'},{'action':'forward','target':'b'}])]
    rows,_=generate_scene(s,{})
    route=next(q for q in rows if q['task_type']=='route_planning')
    assert route['annotation_source']=='manual'
    assert route['route_time_range'] is None


def test_balancing_caps_scenes_tasks_and_spreads_answer_letters():
    s=scene();rows,_=generate_scene(s,{})
    selected,report=balance_questions(rows,per_scene_task=2,seed=7)
    from collections import Counter
    assert max(Counter((q['sample_id'],q['task_type']) for q in selected).values())<=2
    counts=Counter(q['answer_letter'] for q in selected if q['answer_type']=='MCA')
    assert max(counts.values())-min(counts.values())<=1
    assert selected==balance_questions(rows,2,7)[0]
    assert len({q['question_id'] for q in selected})==len(selected)


def test_scores_use_mca_and_explicit_na_relative_thresholds():
    qa=[dict(question_id='a',task_type='relative_direction',answer_type='MCA',answer_letter='B',ground_truth='左'),
        dict(question_id='b',task_type='absolute_distance',answer_type='NA',answer_letter='A',ground_truth=10)]
    result=score_predictions(qa,{'a':'B','b':11},[.05,.15])
    assert result['mca_accuracy']==1 and result['na_mra']==.5
    assert score_predictions(qa,{},[.05,.15])['na_mra']==0
    with pytest.raises(ValueError):score_predictions(qa,{},[])


def test_incomplete_inventory_cannot_prove_unique_reference():
    s=scene();s['complete_categories']=[]
    rows,_=generate_scene(s,{})
    assert not {'relative_distance','relative_direction','object_size','route_planning'} & {q['task_type'] for q in rows}


def test_available_tasks_have_equal_totals_after_balancing():
    rows,_=generate_scene(scene(),{})
    selected,_=balance_questions(rows,2,42)
    from collections import Counter
    assert len(set(Counter(q['task_type'] for q in selected).values()))==1


def test_candidate_ids_include_distractors():
    rows,_=generate_scene(scene(),{})
    assert len({q['question_id'] for q in rows})==len(rows)


def test_missing_geometry_keeps_count_but_blocks_distance_option():
    s=scene();s['instances'][-1].update(points_world=[],center_world=None,geometry_valid=False)
    rows,_=generate_scene(s,{})
    assert any(q['task_type']=='object_count' and q['ground_truth']==2 for q in rows)
    assert not any(q['task_type']=='relative_distance' and 'tree' in q['options'].values() for q in rows)


def test_string_static_flag_cannot_enable_cross_frame_distance():
    s=scene()
    for o in s['instances']:o['static']='false'
    assert not any(q['task_type']=='absolute_distance' for q in generate_scene(s,{})[0])


def test_route_cannot_end_with_unnecessary_turn_after_destination():
    s=scene();s['routes']=[dict(confirmed=True,start='a',end='b',start_facing='c',actions=[
        {'action':'forward','target':'b'}, {'action':'turn','direction':'left'}])]
    assert not any(q['task_type']=='route_planning' for q in generate_scene(s,{})[0])


def test_route_requires_a_starting_orientation():
    s=scene();s['routes']=[dict(confirmed=True,start='a',end='b',actions=[
        {'action':'turn','direction':'left'},{'action':'forward','target':'b'}])]
    assert not any(q['task_type']=='route_planning' for q in generate_scene(s,{})[0])


def test_auto_eligible_is_not_a_human_inventory_or_full_bbox():
    s=scene();s['complete_categories']=[];s['world_up']=None
    for obj in s['instances']:
        obj.update(confirmed=False,qa_eligible=True,visibility_status='auto_filtered',static=False,bbox3d=None)
        obj['full_view_frame_id']=100
    rows,_=generate_scene(s,{})
    assert {q['task_type'] for q in rows}=={'appearance_order','absolute_distance'}
    assert all(q['visibility_status']=='auto_filtered' for q in rows)


def test_auto_order_references_share_one_frame_to_avoid_time_hints():
    s=scene();s['complete_categories']=[];s['world_up']=None
    for obj in s['instances']:
        obj.update(confirmed=False,qa_eligible=True,visibility_status='auto_filtered',static=False,bbox3d=None)
    assert not any(q['task_type']=='appearance_order' for q in generate_scene(s,{})[0])


def test_automatic_metric_outliers_are_rejected_not_clamped():
    s=scene();s.update(automatic_metadata=True,estimated_categories=s['complete_categories'])
    s['instances'][0]['category']='bicycle';s['complete_categories']=['bicycle']
    s['estimated_categories']=['bicycle'];s['instances'][0]['bbox3d']['extent']=[.5,.5,7.35]
    s['instances'][1]['points_world']=[[100,0,0]]
    rows,reasons=generate_scene(s,{})
    assert not any(q['task_type']=='object_size' and 'a' in q['object_ids'] for q in rows)
    assert all(q['ground_truth']<=30 for q in rows if q['task_type']=='absolute_distance')
    assert reasons['object_size:outside_category_size_prior']


def test_estimated_metadata_enables_all_seven_tasks_without_manual_claims():
    s=scene();s.update(automatic_metadata=True,estimated_categories=s['complete_categories'],
                      complete_categories=[],inventory_status='estimated_from_all_eligible_tracks')
    for obj in s['instances']:
        obj.update(confirmed=False,qa_eligible=True,visibility_status='auto_filtered',static=False,static_estimated=True)
        obj['full_view_frame_id']=100
        obj['bbox3d'].update(confirmed=False,status='estimated',complete_geometry=False)
    s['routes']=[dict(confirmed=False,auto_generated=True,annotation_source='camera_trajectory',
                     method='vsi_style_turn_blank_on_observed_path',start='a',end='b',start_facing='c',
                     evidence_frame_ids=[0,1],time_range=[0.,.2],actions=[
                     {'action':'turn','direction':'right'},{'action':'forward','target':'b'}])]
    rows,_=generate_scene(s,{})
    assert set(q['task_type'] for q in rows)==set(TASKS)
    assert all(q['review_status']=='qa_unreviewed' and q['visibility_status']=='auto_filtered' for q in rows)
    assert next(q for q in rows if q['task_type']=='route_planning')['annotation_source']=='camera_trajectory'


def test_global_scene_balance_prefers_underrepresented_scenes():
    rows=[]
    for task in TASKS:
        scenes=['s0'] if task=='relative_distance' else ['s1'] if task=='object_size' else ['s0','s1','s2','s3','s4']
        for sid in scenes:
            rows.append(dict(question_id=task+sid,task_type=task,sample_id=sid,
                             options=dict(zip('ABCD',['a','b','c','d'])),ground_truth='a',answer_type='MCA'))
    selected,report=balance_questions(rows,2,42)
    from collections import Counter
    counts=Counter(q['sample_id'] for q in selected)
    assert set(counts)=={'s0','s1','s2','s3','s4'} and max(counts.values())<=2
