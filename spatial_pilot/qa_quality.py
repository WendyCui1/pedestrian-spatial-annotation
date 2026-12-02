"""Fail-closed QA acceptance, separate from candidate generation and model scores."""
import argparse
import copy
from collections import Counter
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from .common import read_json, write_json
from .qa import DEFAULTS, TASKS, balance_questions, generate_scene
from .qa_geometry import surface_distance


def finite_values(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_values(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_values(v) for v in value)
    return True


def audit_question(q, scene, review, settings):
    cfg = dict(DEFAULTS, **settings)
    cfg.setdefault('distance_min_absolute_gap_m', 0.3)
    reasons = []
    required = ('question_id', 'source_dataset', 'task_type', 'video_path',
                'question', 'options', 'answer_letter', 'ground_truth')
    if not isinstance(q, dict) or any(k not in q for k in required):
        return ['schema:missing_fields']
    if not finite_values(q):
        return ['schema:nonfinite_values']
    if any(not isinstance(q[k],str) or not q[k].strip() for k in required if k not in ('options','ground_truth')):
        return ['schema:invalid_field_types']
    options = q['options']
    if not isinstance(options, dict) or set(options) != set('ABCD') or any(type(v) not in (int,float,str) for v in options.values()):
        return ['options:invalid_choices']
    if (len(set(options.values())) != 4
            or options.get(q['answer_letter']) != q['ground_truth']):
        reasons.append('options:invalid_answer_mapping')
    expected_type = 'NA' if q['task_type'] in ('object_count','object_size','absolute_distance') else 'MCA'
    if q.get('answer_type') != expected_type:
        reasons.append('schema:wrong_task_answer_type')
    expected_unit = 'count' if q['task_type']=='object_count' else 'm' if expected_type=='NA' else None
    if q.get('unit') != expected_unit:
        reasons.append('schema:wrong_unit')
    if (q.get('sample_id') != scene['sample_id'] or q['video_path'] != scene['video_path']
            or q['source_dataset'] != scene['dataset']):
        reasons.append('schema:source_mismatch')
    if q.get('answer_type') == 'NA':
        values = list(options.values()); truth = q['ground_truth']
        valid = all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values + [truth])
        if valid:
            valid = (all(cfg['numeric_lower_factor'] * truth <= v <= cfg['numeric_upper_factor'] * truth for v in values)
                     and all(abs(a-b) > cfg['numeric_min_relative_gap'] * max(a,b) for a,b in combinations(values,2)))
        if not valid:
            reasons.append('options:invalid_numeric_choices')
    elif q.get('answer_type') != 'MCA':
        reasons.append('schema:invalid_answer_type')

    byid = {o['instance_id']: dict(o, reference=review.get('objects', {}).get(o['instance_id'], {}).get('reference', o['reference']))
            for o in scene['instances']}
    ids = q.get('object_ids', [])
    if not isinstance(ids,list) or not ids or any(not isinstance(oid,str) or oid not in byid for oid in ids):
        return sorted(set(reasons + ['objects:unknown_or_missing']))
    objects = [byid[oid] for oid in ids]
    expected_frames = sorted({f for obj in objects for f in obj['evidence_frame_ids']})
    if q.get('evidence_frame_ids') != expected_frames:
        reasons.append('objects:evidence_frame_mismatch')
    refs = [' '.join(byid[oid]['reference'].casefold().split()) for oid in dict.fromkeys(ids)]
    if len(set(refs)) != len(refs):
        reasons.append('objects:duplicate_references')
    for obj in objects:
        verdict = review.get('objects', {}).get(obj['instance_id'])
        if not verdict:
            reasons.append('objects:semantic_review_missing')
        elif any(verdict.get(k) is not True for k in ('category_correct', 'mask_aligned', 'identity_consistent')):
            reasons.append('objects:semantic_review_failed')
        elif obj['full_view_frame_id'] not in verdict.get('evidence_frame_ids', []):
            reasons.append('objects:reference_frame_not_reviewed')
        if verdict and (verdict.get('reference_unambiguous') is not True or not verdict.get('reference')):
            reasons.append('objects:reference_not_verified')
    referenced = objects[:1] if q['task_type']=='relative_distance' else objects
    text = q['question'] + ' '.join(str(v) for v in options.values())
    if q['task_type'] != 'object_count' and any(o['reference'] not in text for o in referenced):
        reasons.append('objects:reference_text_mismatch')

    def inventory(category):
        record = review.get('inventories', {}).get(category, {})
        members = [o for o in scene['instances'] if o['category'] == category]
        if record.get('verified') is not True:
            reasons.append('inventory:complete_identity_review_missing')
        elif set(record.get('instance_ids', [])) != {o['instance_id'] for o in members}:
            reasons.append('inventory:instance_set_mismatch')
        elif any(any(review.get('objects', {}).get(o['instance_id'], {}).get(k) is not True
                     for k in ('category_correct', 'mask_aligned', 'identity_consistent')) for o in members):
            reasons.append('inventory:unverified_member')
        return members

    task = q['task_type']
    try:
        if task == 'object_count':
            members = inventory(objects[0]['category'])
            if (q['ground_truth'] != len(members) or len(members) <= 1
                    or set(ids) != {o['instance_id'] for o in members}):
                reasons.append('object_count:invalid_count')
            if q['question'] != f'视频中完整出现过的 {objects[0]["category"]} 有多少个？':
                reasons.append('object_count:question_metadata_mismatch')
        elif task == 'relative_distance':
            primary = objects[0]
            if len(inventory(primary['category'])) != 1:
                reasons.append('relative_distance:primary_not_unique')
            distances = {}
            for category in options.values():
                members = inventory(category)
                distances[category] = min(surface_distance(primary['points_world'], o['points_world']) for o in members)
                if not {o['instance_id'] for o in members}.issubset(ids):
                    reasons.append('relative_distance:distractor_evidence_missing')
            if q['question'] != f'以下哪类对象离 {primary["reference"]} 最近？同类有多个时取最近实例。':
                reasons.append('relative_distance:question_metadata_mismatch')
            saved = q.get('option_distances', {})
            if set(saved) != set(distances) or any(abs(saved[k]-v) > 1e-6 for k,v in distances.items()):
                reasons.append('relative_distance:metadata_mismatch')
            # Check saved and recomputed values: stale/falsified candidate fields cannot bypass gaps.
            for values in (list(distances.values()), list(saved.values())):
                if any(abs(a-b) < cfg['distance_min_absolute_gap_m'] for a,b in combinations(values,2)):
                    reasons.append('relative_distance:absolute_gap_too_small')
                if any(abs(a-b) <= cfg['distance_min_relative_gap'] * max(a,b) for a,b in combinations(values,2)):
                    reasons.append('relative_distance:relative_gap_too_small')
            if min(distances, key=distances.get) != q['ground_truth']:
                reasons.append('relative_distance:wrong_answer')
        elif task == 'relative_direction':
            if len(objects) != 3:
                raise ValueError('Direction needs three objects')
            a,b,c=objects
            if (set(options.values()) != {'前','右','后','左'} or len(set(ids)) != 3
                    or q['question'] != f'站在 {a["reference"]} 处面向 {b["reference"]}，{c["reference"]} 在哪个方向？'):
                reasons.append('relative_direction:question_metadata_mismatch')
            up = np.asarray(scene['world_up'], float); up /= np.linalg.norm(up)
            points = [np.asarray(o['center_world'], float) for o in objects]
            ds = [np.linalg.norm(a-b) for a,b in combinations(points,2)]
            if min(ds) < cfg['direction_min_distance'] or max(ds) > cfg['direction_max_distance']:
                reasons.append('relative_direction:distance_bounds')
            facing, target = points[1]-points[0], points[2]-points[0]
            facing -= up * np.dot(facing, up); target -= up * np.dot(target, up)
            if min(np.linalg.norm(facing), np.linalg.norm(target)) < cfg['direction_min_distance']:
                reasons.append('relative_direction:degenerate_projection')
            facing /= np.linalg.norm(facing)
            angle = math.degrees(math.atan2(np.dot(target, np.cross(facing, up)), np.dot(target, facing)))
            if min(abs((angle-b+180)%360-180) for b in (-135,-45,45,135)) < cfg['direction_boundary_margin_degrees']:
                reasons.append('relative_direction:angle_boundary')
            if ('前','右','后','左')[int(math.floor((angle+45)%360/90))] != q['ground_truth']:
                reasons.append('relative_direction:wrong_answer')
        elif task == 'appearance_order':
            times = {o['reference']: o['first_timestamp'] for o in objects}
            if set(options.values()) != set(times) or q['question'] != '以下哪个对象最先在视频中出现？':
                reasons.append('appearance_order:question_metadata_mismatch')
            if len(times) != 4 or any(abs(a-b) < cfg['appearance_gap_seconds'] for a,b in combinations(times.values(),2)):
                reasons.append('appearance_order:ambiguous_times')
            if q.get('first_timestamps') != times or min(times, key=times.get) != q['ground_truth']:
                reasons.append('appearance_order:wrong_answer')
            if any(o.get('first_frame_id', o['evidence_frame_ids'][0]) not in
                   review.get('objects', {}).get(o['instance_id'], {}).get('evidence_frame_ids', []) for o in objects):
                reasons.append('appearance_order:first_evidence_not_reviewed')
        elif task == 'object_size':
            obj = objects[0]; bbox = obj.get('bbox3d') or {}
            extent = np.asarray(bbox.get('extent'),float)
            if extent.shape != (3,) or not np.isfinite(extent).all() or min(extent) <= 0:
                raise ValueError('Invalid full-object extent')
            evidence = review.get('geometry', {}).get(obj['instance_id'], {})
            if (bbox.get('complete_geometry') is not True or evidence.get('full_object_geometry') is not True
                    or evidence.get('scale_calibrated') is not True or not evidence.get('source_sha256')):
                reasons.append('object_size:full_geometry_evidence_missing')
            if len(inventory(obj['category'])) != 1:
                reasons.append('object_size:object_not_unique')
            if abs(max(bbox['extent']) - q['raw_value']) > 1e-6 or round(max(bbox['extent']),2) != q['ground_truth']:
                reasons.append('object_size:wrong_answer')
            expected = (f'{obj["reference"]} 的最长尺寸约为多少米（按视频重建的三维框估计）？'
                        if scene.get('automatic_metadata') else f'{obj["reference"]} 的完整三维边界框最长边是多少米？')
            if q['question'] != expected:
                reasons.append('object_size:question_metadata_mismatch')
        elif task == 'absolute_distance':
            if len(objects) != 2:
                raise ValueError('Distance needs two objects')
            a,b=objects
            if q['question'] != f'{a["reference"]} 与 {b["reference"]} 的可见表面之间最短距离约为多少米？':
                reasons.append('absolute_distance:question_metadata_mismatch')
            value = surface_distance(objects[0]['points_world'], objects[1]['points_world'])
            if abs(value-q['raw_value']) > 1e-6 or round(value,2) != q['ground_truth']:
                reasons.append('absolute_distance:wrong_answer')
            if not cfg['absolute_distance_range_m'][0] <= value <= cfg['absolute_distance_range_m'][1]:
                reasons.append('absolute_distance:outside_range')
            if objects[0]['full_view_frame_id'] != objects[1]['full_view_frame_id']:
                if not all(o.get('static') is True or o.get('static_estimated') is True for o in objects):
                    reasons.append('absolute_distance:cross_time_dynamic_objects')
        elif task == 'route_planning':
            record = review.get('routes', {}).get(q['question_id'], {})
            if q.get('annotation_source') != 'manual' or record.get('author_kind') != 'human' or not record.get('author'):
                reasons.append('route_planning:human_authorship_missing')
            for obj in objects:
                if len(inventory(obj['category'])) != 1:
                    reasons.append('route_planning:landmark_not_unique')
            actions = record.get('actions', [])
            matching = [r for r in scene.get('routes',[]) if r.get('start')==ids[0] and r.get('end')==ids[1]
                        and r.get('start_facing')==ids[2] and r.get('confirmed') is True]
            if (not any(r['actions']==actions for r in matching)
                    or any(record.get(k) != v for k,v in zip(('start','end','start_facing'), ids[:3]))):
                reasons.append('route_planning:authored_route_mismatch')
            if set(options.values()) != {'左','右','后','无需转向'}:
                reasons.append('route_planning:invalid_options')
            if (not 2 <= len(actions) <= 5 or q['question'].count('[请填写]') != 1
                    or not any(a.get('action') == 'turn' for a in actions)
                    or any(a.get('action') not in ('turn','forward') or
                           (a['action'] == 'turn' and a.get('direction') not in ('left','right','back')) or
                           (a['action'] == 'forward' and a.get('target') not in ids) for a in actions)):
                reasons.append('route_planning:invalid_actions')
            elif actions[-1].get('action') != 'forward' or actions[-1].get('target') != ids[1]:
                reasons.append('route_planning:invalid_destination')
            else:
                turn = next(a['direction'] for a in actions if a['action'] == 'turn')
                if {'left':'左','right':'右','back':'后'}[turn] != q['ground_truth']:
                    reasons.append('route_planning:wrong_answer')
                parts=[]; blanked=False
                for action in actions:
                    if action['action']=='forward':
                        parts.append('前进直到 '+byid[action['target']]['reference'])
                    elif not blanked:
                        parts.append('转向[请填写]');blanked=True
                    else:
                        parts.append('向'+{'left':'左','right':'右','back':'后'}[action['direction']]+'转')
                start,end,facing=objects[:3]
                expected=f'从 {start["reference"]} 附近出发，初始面向 {facing["reference"]}，到 {end["reference"]} 附近：'+' → '.join(parts)+'。空缺方向是什么？'
                if q['question'] != expected:
                    reasons.append('route_planning:question_metadata_mismatch')
        else:
            reasons.append('schema:unknown_task')
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
        reasons.append('metadata:invalid_or_missing')
    return sorted(set(reasons))


def regenerate_candidates(scene, review, settings):
    candidate_scene = copy.deepcopy(scene)
    candidate_scene['qa_candidate_ids'] = [oid for oid, v in review.get('objects', {}).items()
        if all(v.get(k) is True for k in ('category_correct','mask_aligned','identity_consistent','reference_unambiguous'))]
    for obj in candidate_scene['instances']:
        reference = review.get('objects', {}).get(obj['instance_id'], {}).get('reference')
        if reference:
            obj['reference'] = reference
    inventories = [c for c,v in review.get('inventories', {}).items() if v.get('verified') is True]
    candidate_scene['complete_categories'] = inventories
    candidate_scene['estimated_categories'] = inventories
    candidate_scene['routes'] = [r for r in candidate_scene.get('routes', [])
        if r.get('confirmed') is True and r.get('annotation_source','manual') == 'manual'
        and r.get('auto_generated') is not True]
    return generate_scene(candidate_scene, settings)[0]


def assess_release(questions, scenes, reviews, settings):
    passed, rejected, seen = [], [], set()
    for index,q in enumerate(questions):
        if (not isinstance(q,dict) or not isinstance(q.get('sample_id'),str) or q['sample_id'] not in scenes
                or not isinstance(q.get('question_id'),str)):
            rejected.append(dict(row=index, reasons=['schema:malformed_row_or_unknown_scene']))
            continue
        sid = q['sample_id']
        reasons = audit_question(q, scenes[sid], reviews.get(sid, {}), settings)
        if q['question_id'] in seen:
            reasons.append('schema:duplicate_question_id')
        seen.add(q['question_id'])
        if reasons:
            rejected.append(dict(question_id=q['question_id'], sample_id=sid, task_type=q.get('task_type'), reasons=reasons))
        else:
            passed.append(dict(q, acceptance_status='passed_rules_with_estimated_geometry',
                               semantic_review_source=reviews.get(sid,{}).get('reviewer')))
    selected, balance = balance_questions(passed, settings.get('per_scene_task',2), settings.get('seed',42))
    missing = [task for task in TASKS if task not in {q['task_type'] for q in selected}]
    return selected, dict(candidate_total=len(questions), passed_before_balance=len(passed),
        accepted_total=len(selected), rejected=rejected, missing_tasks=missing,
        release_ready=bool(selected) and not missing,
        status='seven_task_rules_passed' if selected and not missing else 'incomplete_do_not_claim_seven_task_release',
        accuracy_validated=False, **{k:v for k,v in balance.items() if k != 'total'})


def invalidate_output(output):
    write_json(output/'qa.json', [])
    write_json(output/'acceptance.json', {'release_ready':False, 'status':'new_run_not_accepted'})
    (output/'qa_preview.txt').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-root', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true', help='Exit zero for a diagnostic partial export; release status remains incomplete')
    parser.add_argument('--regenerate', action='store_true', help='Generate fresh candidates using reviewed objects, not just the previous selected questions')
    args = parser.parse_args()
    if args.output.resolve() == args.qa_root.resolve():
        parser.error('Acceptance output must be separate from proposal inputs')
    invalidate_output(args.output)
    from .semantic_review import load_bound_review
    summary = read_json(args.qa_root/'summary.json')
    scene_ids = summary.get('coverage', summary.get('input_fingerprints', {}))
    scenes = {sid:read_json(args.qa_root/'unified_scenes'/f'{sid}.json') for sid in scene_ids}
    reviews, binding_errors = {}, {}
    for sid, scene in scenes.items():
        path = args.reviews/f'{sid}.json'
        if not path.exists():
            binding_errors[sid] = 'semantic_review_missing'
            continue
        try:
            reviews[sid] = load_bound_review(path, scene, args.input_root/sid)
        except (ValueError, OSError) as error:
            binding_errors[sid] = str(error)
    source = args.qa_root/'qa_proposals.json'
    questions = read_json(source if source.exists() else args.qa_root/'qa.json')
    if args.regenerate:
        questions = [q for sid,scene in scenes.items()
                     for q in regenerate_candidates(scene, reviews.get(sid,{}), summary['settings'])]
    selected, report = assess_release(questions, scenes, reviews, summary['settings'])
    report['binding_errors'] = binding_errors
    from .semantic_review import file_digest
    report['input_fingerprints'] = {sid:s['input_fingerprint'] for sid,s in scenes.items()}
    report['review_sha256'] = {sid:file_digest(args.reviews/f'{sid}.json') for sid in reviews}
    report['settings'] = dict(summary['settings'],distance_min_absolute_gap_m=summary['settings'].get('distance_min_absolute_gap_m',.3))
    write_json(args.output/'qa.json', selected)
    write_json(args.output/'qa_proposals.json', questions)
    write_json(args.output/'acceptance.json', report)
    preview = ['验收后的部分题目；是否覆盖七类请查看 acceptance.json。', '']
    for i, q in enumerate(selected, 1):
        preview.extend([f'{i}. [{q["sample_id"]} / {q["task_type"]}]', q['question']])
        preview.extend(f'{k}. {v}' for k,v in q['options'].items())
        preview.extend([f'答案：{q["answer_letter"]}；基本事实：{q["ground_truth"]}', ''])
    (args.output/'qa_preview.txt').write_text('\n'.join(preview), encoding='utf-8')
    print(f"{len(selected)} accepted QA; seven-task release_ready={report['release_ready']}")
    if not report['release_ready'] and not args.allow_partial:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
