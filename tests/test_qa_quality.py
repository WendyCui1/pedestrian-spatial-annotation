import copy
import pytest

from spatial_pilot.qa import generate_scene
from test_qa import scene


def reviewed(s):
    return {
        'objects': {o['instance_id']: {
            'category_correct': True, 'mask_aligned': True,
            'identity_consistent': True,
            'reference_unambiguous': True, 'reference': o['reference'],
            'evidence_frame_ids': o['evidence_frame_ids'],
        } for o in s['instances']},
        'inventories': {}, 'geometry': {}, 'routes': {},
    }


def audit(q, s, review):
    from spatial_pilot.qa_quality import audit_question
    return audit_question(q, s, review, {})


def question(s, task):
    return next(q for q in generate_scene(s, {})[0] if q['task_type'] == task)


def test_unreviewed_detection_cannot_enter_training():
    s = scene()
    reasons = audit(question(s, 'absolute_distance'), s, {})
    assert 'objects:semantic_review_missing' in reasons


def test_wrong_distractor_rejects_whole_question():
    s = scene(); q = question(s, 'appearance_order'); r = reviewed(s)
    r['objects'][q['object_ids'][-1]]['category_correct'] = False
    assert 'objects:semantic_review_failed' in audit(q, s, r)


def test_category_correct_but_ambiguous_reference_cannot_pass():
    s=scene();q=question(s,'absolute_distance');r=reviewed(s)
    r['objects'][q['object_ids'][0]]['reference_unambiguous']=False
    assert 'objects:reference_not_verified' in audit(q,s,r)


def test_reviewed_absolute_distance_can_pass_without_human_claim():
    s = scene(); q = question(s, 'absolute_distance')
    assert audit(q, s, reviewed(s)) == []


def test_inventory_does_not_come_from_filtered_objects():
    s = scene(); q = question(s, 'object_count'); r = reviewed(s)
    assert 'inventory:complete_identity_review_missing' in audit(q, s, r)
    r['inventories']['tree'] = {'verified': True, 'instance_ids': ['f']}
    assert 'inventory:instance_set_mismatch' in audit(q, s, r)
    r['inventories']['tree']['instance_ids'] = ['f', 'g']
    assert audit(q, s, r) == []


def test_relative_distances_need_absolute_separation_too():
    s = scene(); q = question(s, 'relative_distance'); r = reviewed(s)
    for c in s['complete_categories']:
        r['inventories'][c] = {'verified': True, 'instance_ids': [o['instance_id'] for o in s['instances'] if o['category'] == c]}
    # These pass a relative 15% test but cannot support centimetre distinctions.
    q['option_distances'] = dict(zip(q['options'].values(), [.037, .058, .093, 1.88]))
    assert 'relative_distance:absolute_gap_too_small' in audit(q, s, r)


def test_observed_surface_box_cannot_become_full_object_truth():
    s = scene(); q = question(s, 'object_size'); r = reviewed(s)
    oid = q['object_ids'][0]
    next(o for o in s['instances'] if o['instance_id'] == oid)['bbox3d']['complete_geometry'] = False
    assert 'object_size:full_geometry_evidence_missing' in audit(q, s, r)


def test_auto_route_cannot_be_promoted_to_human_route():
    s = scene(); s['routes'] = [dict(confirmed=True, start='a', end='b', start_facing='c', actions=[
        {'action': 'turn', 'direction': 'left'}, {'action': 'forward', 'target': 'b'}])]
    q = question(s, 'route_planning'); r = reviewed(s)
    q['annotation_source'] = 'camera_trajectory'
    assert 'route_planning:human_authorship_missing' in audit(q, s, r)
    q['annotation_source'] = 'manual'
    r['routes'][q['question_id']] = {'author_kind': 'ai', 'author': 'assistant'}
    assert 'route_planning:human_authorship_missing' in audit(q, s, r)


def test_bad_numeric_options_cannot_pass_acceptance():
    s = scene(); q = question(s, 'absolute_distance'); r = reviewed(s)
    bad = copy.deepcopy(q); bad['options']['A'] = -1
    assert 'options:invalid_numeric_choices' in audit(bad, s, r)


def test_partial_task_coverage_never_marks_release_ready():
    from spatial_pilot.qa_quality import assess_release
    s = scene(); q = question(s, 'absolute_distance')
    accepted, report = assess_release([q], {'s1': s}, {'s1': reviewed(s)}, {})
    assert len(accepted) == 1
    assert report['release_ready'] is False
    assert 'object_size' in report['missing_tasks']
    assert report['accepted_total'] == 1


def test_regeneration_uses_verified_alternatives_not_only_old_selected_questions():
    from spatial_pilot.qa_quality import regenerate_candidates
    s=scene(); r=reviewed(s)
    r['objects']['a']['category_correct']=False
    rows=regenerate_candidates(s,r,{})
    distance=[q for q in rows if q['task_type']=='absolute_distance']
    assert distance
    assert all('a' not in q['object_ids'] for q in distance)
    assert not any(q['task_type'] in ('object_count','object_size','relative_distance') for q in rows)


def test_identical_object_references_cannot_pass():
    from spatial_pilot.qa_quality import regenerate_candidates
    s=scene();r=reviewed(s)
    for v in r['objects'].values():v['reference']='same indistinguishable object'
    q=next(q for q in regenerate_candidates(s,r,{}) if q['task_type']=='absolute_distance')
    assert 'objects:duplicate_references' in audit(q,s,r)


@pytest.mark.parametrize('change', [
    {'video_path':'other.mp4'}, {'source_dataset':'wrong'}, {'evidence_frame_ids':[99999]},
    {'raw_value':float('nan')}, {'options':['bad']}, {'options':{'A':[], 'B':{}, 'C':1, 'D':2}},
    {'answer_type':'MCA'},
])
def test_malformed_or_foreign_question_is_rejected_without_crashing(change):
    s=scene();q=question(s,'absolute_distance');q.update(change)
    assert audit(q,s,reviewed(s))


def test_count_question_cannot_change_its_requested_category():
    s=scene();q=question(s,'object_count');r=reviewed(s)
    r['inventories']['tree']={'verified':True,'instance_ids':['f','g']}
    q['question']='How many cars?'
    assert audit(q,s,r)


def test_size_truth_must_match_extent_not_only_raw_value():
    s=scene();q=question(s,'object_size');r=reviewed(s);o=s['instances'][0]
    o['bbox3d']['complete_geometry']=True
    r['geometry'][o['instance_id']]={'full_object_geometry':True,'scale_calibrated':True,'source_sha256':'abc'}
    r['inventories'][o['category']]={'verified':True,'instance_ids':[o['instance_id']]}
    q.update(raw_value=3.,ground_truth=6.,options={'A':6.,'B':4.,'C':9.,'D':12.},answer_letter='A')
    assert audit(q,s,r)


def test_route_record_must_match_all_authored_actions():
    s=scene();s['routes']=[dict(confirmed=True,start='a',end='b',start_facing='c',actions=[
        {'action':'turn','direction':'left'}, {'action':'forward','target':'c'},
        {'action':'turn','direction':'right'}, {'action':'forward','target':'b'}])]
    q=question(s,'route_planning');r=reviewed(s)
    for o in s['instances'][:3]:r['inventories'][o['category']]={'verified':True,'instance_ids':[o['instance_id']]}
    r['routes'][q['question_id']]={'author_kind':'human','author':'test-user','start':'a','end':'b','start_facing':'c',
        'actions':[{'action':'turn','direction':'left'},{'action':'forward','target':'b'}]}
    assert audit(q,s,r)


def test_failed_acceptance_invalidates_previous_release(tmp_path,monkeypatch):
    from spatial_pilot.qa_quality import main
    from spatial_pilot.common import write_json,read_json
    output=tmp_path/'accepted';write_json(output/'qa.json',[{'old':True}]);write_json(output/'acceptance.json',{'release_ready':True})
    monkeypatch.setattr('sys.argv',['quality','--qa-root',str(tmp_path/'missing'),
        '--input-root',str(tmp_path/'inputs'),'--reviews',str(tmp_path/'reviews'),'--output',str(output)])
    with pytest.raises(FileNotFoundError):main()
    assert read_json(output/'qa.json')==[]
    assert read_json(output/'acceptance.json')['release_ready'] is False


def test_malformed_rows_do_not_abort_batch():
    from spatial_pilot.qa_quality import assess_release
    s=scene()
    accepted,report=assess_release([None,{'question_id':'x','sample_id':'unknown'}],{'s1':s},{},{})
    assert accepted==[] and len(report['rejected'])==2


def test_human_route_text_must_match_recorded_actions():
    s=scene();s['routes']=[dict(confirmed=True,start='a',end='b',start_facing='c',actions=[
        {'action':'turn','direction':'left'},{'action':'forward','target':'b'}])]
    q=question(s,'route_planning');r=reviewed(s)
    for o in s['instances'][:3]:r['inventories'][o['category']]={'verified':True,'instance_ids':[o['instance_id']]}
    r['routes'][q['question_id']]=dict(s['routes'][0],author_kind='human',author='test-user')
    assert audit(q,s,r)==[]
    q['question'] += ' Then turn right.'
    assert audit(q,s,r)


def test_regeneration_does_not_export_unreviewed_automatic_route_candidates():
    from spatial_pilot.qa_quality import regenerate_candidates
    s=scene();s['automatic_metadata']=True
    s['routes']=[dict(auto_generated=True,confirmed=False,start='a',end='b',start_facing='c',
        time_range=[0,2],annotation_source='camera_trajectory',actions=[
            {'action':'turn','direction':'left'},{'action':'forward','target':'b'}])]
    assert not any(q['task_type']=='route_planning' for q in regenerate_candidates(s,reviewed(s),{}))
