"""Deterministic, small seven-task QA baseline; no dense relation dump."""
import argparse
from collections import Counter,defaultdict
import hashlib
from itertools import combinations,permutations
import json
import math
from pathlib import Path
import random
import numpy as np
from .common import load_config,read_json,write_json
from .qa_geometry import prepare_review,prepare_automatic,assemble_scene,surface_distance

TASKS=('object_count','relative_distance','relative_direction','appearance_order','object_size','absolute_distance','route_planning')
DEFAULTS=dict(seed=42,per_scene_task=2,max_candidates_per_task=40,max_review_instances=24,
              minimum_visible_pixels=100,border_margin_pixels=2,appearance_min_pixels=100,
              appearance_gap_seconds=1.,surface_sample_points=128,numeric_lower_factor=.5,
              numeric_upper_factor=2.,numeric_min_relative_gap=.15,distance_min_relative_gap=.15,
              direction_min_distance=.5,direction_max_distance=50.,direction_boundary_margin_degrees=15.,
              auto_complete_metadata=True,identity_merge_distance_m=.75,identity_color_distance=.35,
              identity_max_dynamic_gap_seconds=1.,route_landmark_radius_m=2.5,route_min_length_m=2.,
              route_max_length_m=20.,route_max_lateral_error_m=.8,absolute_distance_range_m=[.1,30.],
              size_prior_m={'person':[.5,3.],'bicycle':[.5,3.],'car':[1.,8.],'chair':[.2,3.],
                            'bench':[.5,6.],'trash bin':[.2,3.],'planter':[.1,6.],'table':[.3,6.],
                            'door':[.5,5.],'column':[.5,12.],'lamp post':[1.,15.],'traffic sign':[.2,8.]})


def numeric_options(value,integer=False,seed=0,lower=.5,upper=2.,gap=.15):
    if not (0<lower<1<upper and 0<gap<1):raise ValueError('Invalid numeric option settings')
    truth=int(value) if integer else round(float(value),2)
    if not math.isfinite(truth) or truth<=0:return None
    rng=random.Random(seed);values=[truth]
    for _ in range(2000):
        candidate=rng.randint(max(1,math.ceil(truth*lower)),math.floor(truth*upper)) if integer else round(rng.uniform(truth*lower,truth*upper),2)
        if candidate>0 and all(abs(candidate-v)>gap*max(abs(candidate),abs(v)) for v in values):values.append(candidate)
        if len(values)==4:return values
    return None


def generate_scene(scene,settings):
    cfg=dict(DEFAULTS,**settings);rng=random.Random(cfg['seed']);rows=[];reasons=Counter();counts=Counter()
    objs=sorted([o for o in scene['instances'] if o.get('confirmed') is True or o.get('qa_eligible') is True],key=lambda o:o['instance_id'])
    groups=defaultdict(list)
    for o in objs:groups[o['category']].append(o)
    byid={o['instance_id']:o for o in objs}
    automatic=scene.get('automatic_metadata') is True
    audited=set(scene.get('complete_categories',[])) | (set(scene.get('estimated_categories',[])) if automatic else set())
    candidate_ids=set(scene.get('qa_candidate_ids',[o['instance_id'] for o in objs]))
    candidates=[o for o in objs if o['instance_id'] in candidate_ids]
    unique=[o for o in objs if len(groups[o['category']])==1 and o['category'] in audited]
    metric=scene.get('scale_status') in ('estimated','calibrated') and scene.get('length_unit','m')=='m'
    def geometric(obj):
        points=np.asarray(obj.get('points_world',[]),float)
        center=np.asarray(obj.get('center_world'),float)
        return (obj.get('geometry_valid',True) is True and points.ndim==2 and points.shape[1:]==(3,)
                and len(points)>0 and np.isfinite(points).all() and center.shape==(3,) and np.isfinite(center).all())
    cache={};question_ids=set()
    def distance(a,b):
        key=tuple(sorted((a['instance_id'],b['instance_id'])))
        if key not in cache:cache[key]=surface_distance(a['points_world'],b['points_world'])
        return cache[key]
    def add(task,question,truth,choices,objects,numeric=False,unit=None,**extra):
        if counts[task]>=cfg['max_candidates_per_task']:return
        if not choices or len(set(choices))!=4 or truth not in choices:
            reasons[task+':invalid_options']+=1;return
        signature=json.dumps([scene['sample_id'],task,question,truth,sorted(choices,key=str),sorted({o['instance_id'] for o in objects})],ensure_ascii=False)
        qid=hashlib.sha256(signature.encode()).hexdigest()[:20]
        if qid in question_ids:return
        question_ids.add(qid)
        row=dict(question_id=qid,source_dataset=scene['dataset'],task_type=task,sample_id=scene['sample_id'],
                 video_path=scene['video_path'],question=question,options=dict(zip('ABCD',choices)),
                 answer_letter='ABCD'[choices.index(truth)],ground_truth=truth,answer_type='NA' if numeric else 'MCA',
                 unit=unit,object_ids=[o['instance_id'] for o in objects],
                 evidence_frame_ids=sorted({f for o in objects for f in o['evidence_frame_ids']}),
                 scale_status=scene['scale_status'],label_type='pseudo_label',review_status='qa_unreviewed',
                 visibility_status='auto_filtered' if any(o.get('visibility_status')=='auto_filtered' for o in objects) else 'human_confirmed',
                 source_group=scene.get('source_group',scene['sample_id']),
                 inventory_status=scene.get('inventory_status','human_reviewed'),metadata_methods=scene.get('metadata_methods',{}),**extra)
        rows.append(row);counts[task]+=1
    def number(task,question,value,objects,integer=False,unit=None,**extra):
        choices=numeric_options(value,integer,rng.randrange(2**32),cfg['numeric_lower_factor'],cfg['numeric_upper_factor'],cfg['numeric_min_relative_gap'])
        add(task,question,int(value) if integer else round(value,2),choices,objects,True,unit,raw_value=float(value),**extra)
    # Count audited inventories, or explicitly estimated inventories in automatic mode.
    for category,items in sorted(groups.items()):
        if category in audited and len(items)>1:
            number('object_count',f'视频中完整出现过的 {category} 有多少个？',len(items),items,True,'count')
    if not counts['object_count']:reasons['object_count:needs_complete_inventory_and_count_above_one']+=1
    static=[o for o in objs if (o.get('static') is True or (automatic and o.get('static_estimated') is True)) and geometric(o)]
    # Relative distance: a unique primary and four category options, each using the nearest instance.
    if metric:
        for primary in unique:
            if primary not in static:continue
            cats=[c for c in sorted(groups) if c!=primary['category'] and c in audited and all(o in static for o in groups[c])]
            for selected in combinations(cats,4):
                ds=[min(distance(primary,o) for o in groups[c]) for c in selected]
                if any(abs(a-b)<=cfg['distance_min_relative_gap']*max(a,b) for a,b in combinations(ds,2)):
                    reasons['relative_distance:ambiguous_distances']+=1;continue
                participants=[primary]+[o for c in selected for o in groups[c]]
                add('relative_distance',f'以下哪类对象离 {primary["reference"]} 最近？同类有多个时取最近实例。',
                    selected[int(np.argmin(ds))],list(selected),participants,method='minimum_sampled_surface_distance',option_distances=dict(zip(selected,ds)))
                if counts['relative_distance']>=cfg['max_candidates_per_task']:break
    up=scene.get('world_up')
    if up is not None:
        up=np.asarray(up,float)
        if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-8:raise ValueError('Invalid world_up')
        up=up/np.linalg.norm(up)
    if metric and up is not None:
        for a,b,c in permutations([o for o in (candidates if automatic else unique) if o in static],3):
            points=[np.asarray(o['center_world'],float) for o in (a,b,c)]
            ds=[float(np.linalg.norm(p-q)) for p,q in combinations(points,2)]
            if min(ds)<cfg['direction_min_distance'] or max(ds)>cfg['direction_max_distance']:continue
            f=points[1]-points[0];v=points[2]-points[0];f=f-up*(f@up);v=v-up*(v@up)
            if min(np.linalg.norm(f),np.linalg.norm(v))<cfg['direction_min_distance']:continue
            f/=np.linalg.norm(f);right=np.cross(f,up)
            angle=math.degrees(math.atan2(v@right,v@f))
            if min(abs((angle-bound+180)%360-180) for bound in (-135,-45,45,135))<cfg['direction_boundary_margin_degrees']:
                reasons['relative_direction:near_angle_boundary']+=1;continue
            truth=('前','右','后','左')[int(math.floor((angle+45)%360/90))]
            add('relative_direction',f'站在 {a["reference"]} 处面向 {b["reference"]}，{c["reference"]} 在哪个方向？',truth,['前','右','后','左'],[a,b,c],method='horizontal_projection_of_estimated_static_surface_anchors' if automatic else 'horizontal_projection_of_reviewed_static_surface_anchors')
            if counts['relative_direction']>=cfg['max_candidates_per_task']:break
    else:reasons['relative_direction:needs_metric_scale_and_reviewed_world_up']+=1
    for chosen in combinations(candidates,4):
        if any(o.get('visibility_status')=='auto_filtered' for o in chosen) and len({o['full_view_frame_id'] for o in chosen})!=1:
            reasons['appearance_order:automatic_references_need_shared_frame']+=1;continue
        times=[o['first_timestamp'] for o in chosen]
        if any(abs(a-b)<cfg['appearance_gap_seconds'] for a,b in combinations(times,2)):
            reasons['appearance_order:timestamps_too_close']+=1;continue
        options=[o['reference'] for o in chosen]
        add('appearance_order','以下哪个对象最先在视频中出现？',options[int(np.argmin(times))],options,list(chosen),method='first_mask_area_above_threshold',first_timestamps=dict(zip(options,times)))
        if counts['appearance_order']>=cfg['max_candidates_per_task']:break
    if metric:
        for obj in unique:
            bbox=obj.get('bbox3d')
            if not bbox or not (bbox.get('confirmed') is True or (automatic and bbox.get('status')=='estimated')):continue
            extent=np.asarray(bbox['extent'],float)
            if extent.shape!=(3,) or not np.isfinite(extent).all() or min(extent)<=0:raise ValueError('Invalid full bbox extent')
            bounds=cfg['size_prior_m'].get(obj['category'],[.05,30.])
            if automatic and not bounds[0]<=max(extent)<=bounds[1]:
                reasons['object_size:outside_category_size_prior']+=1;continue
            question=f'{obj["reference"]} 的最长尺寸约为多少米（按视频重建的三维框估计）？' if automatic else f'{obj["reference"]} 的完整三维边界框最长边是多少米？'
            number('object_size',question,float(max(extent)),[obj],unit='m',method='longest_observed_surface_obb_extent' if automatic else 'longest_full_3d_bbox_extent',complete_geometry=bbox.get('complete_geometry',True))
        for a,b in combinations(candidates,2):
            if not geometric(a) or not geometric(b):continue
            if a['full_view_frame_id']!=b['full_view_frame_id'] and not (a in static and b in static):continue
            d=distance(a,b)
            if automatic and not cfg['absolute_distance_range_m'][0]<=d<=cfg['absolute_distance_range_m'][1]:
                reasons['absolute_distance:outside_baseline_range']+=1;continue
            number('absolute_distance',f'{a["reference"]} 与 {b["reference"]} 的可见表面之间最短距离约为多少米？',d,[a,b],unit='m',method='minimum_uniformly_sampled_mask_point_distance')
            if counts['absolute_distance']>=cfg['max_candidates_per_task']:break
    route_landmarks=objs if automatic else unique
    for route in scene.get('routes',[]):
        if route.get('confirmed') is not True and not (automatic and route.get('auto_generated') is True):continue
        start,end=byid.get(route.get('start')),byid.get(route.get('end'));actions=route.get('actions',[])
        if start is None or end is None or start==end or start not in route_landmarks or end not in route_landmarks or not 2<=len(actions)<=5:
            reasons['route_planning:invalid_endpoints_or_length']+=1;continue
        facing=byid.get(route.get('start_facing'))
        if facing is None or facing==start or facing not in route_landmarks:
            reasons['route_planning:needs_unique_start_orientation']+=1;continue
        parts=[];participants=[start,end,facing];turns=[];last_target=None;valid=True
        for action in actions:
            if action.get('action')=='forward':
                target=byid.get(action.get('target'))
                if target is None or target not in route_landmarks:valid=False;break
                participants.append(target);last_target=target
                parts.append('前进直到 '+target['reference'])
            elif action.get('action')=='turn' and action.get('direction') in ('left','right','back'):
                direction={'left':'左','right':'右','back':'后'}[action['direction']]
                turns.append((len(parts),direction));parts.append('向'+direction+'转')
            else:valid=False;break
        if not valid or not turns or last_target!=end or actions[-1].get('action')!='forward':
            reasons['route_planning:invalid_manual_actions']+=1;continue
        index,truth=turns[0];parts[index]='转向[请填写]'
        auto_route=automatic and route.get('auto_generated') is True
        prefix=(f"沿视频 {route['time_range'][0]:.2f}–{route['time_range'][1]:.2f} 秒已走过的路径，" if auto_route else '')
        question=prefix+f'从 {start["reference"]} 附近出发，初始面向 {facing["reference"]}，到 {end["reference"]} 附近：'+' → '.join(parts)+'。空缺方向是什么？'
        add('route_planning',question,truth,['左','右','后','无需转向'],participants,
            method=route.get('method','human_route'),annotation_source=route.get('annotation_source','manual'),
            route_evidence_frame_ids=route.get('evidence_frame_ids',[]),route_time_range=route.get('time_range'),
            route_checks=route.get('path_checks'),route_caveat=route.get('caveat'))
    for task in TASKS:
        if not counts[task]:reasons[task+':no_eligible_question']+=1
    return rows,dict(reasons)


def balance_questions(rows,per_scene_task=2,seed=42):
    if type(per_scene_task)!=int or per_scene_task<1:raise ValueError('Quota must be a positive integer')
    groups=defaultdict(list)
    for row in rows:groups[(row['sample_id'],row['task_type'])].append(row)
    rng=random.Random(seed);by_task={}
    for task in TASKS:
        cells={s:sorted(v,key=lambda q:q['question_id']) for (s,t),v in groups.items() if t==task}
        if not cells:continue
        quota=min(per_scene_task,min(map(len,cells.values())))
        for pool in cells.values():rng.shuffle(pool)
        by_task[task]={s:pool[:quota] for s,pool in cells.items()}
    total_per_task=min(sum(map(len,cells.values())) for cells in by_task.values()) if by_task else 0
    selected=[];scene_totals=Counter()
    # Allocate scarce task/scene combinations first, then reduce overall scene imbalance.
    task_order=sorted(by_task,key=lambda t:(len(by_task[t]),sum(map(len,by_task[t].values())),TASKS.index(t)))
    for task in task_order:
        cells=by_task[task];local_counts=Counter();scene_order=sorted(cells);rng.shuffle(scene_order)
        priority={sid:i for i,sid in enumerate(scene_order)}
        for _ in range(total_per_task):
            sid=min((s for s,pool in cells.items() if pool),key=lambda s:(local_counts[s],scene_totals[s],priority[s]))
            selected.append(cells[sid].pop());local_counts[sid]+=1;scene_totals[sid]+=1
    selected.sort(key=lambda q:(TASKS.index(q['task_type']),q['sample_id'],q['question_id']))
    letter_index=Counter()
    for i,q in enumerate(selected):
        q=dict(q);others=[v for v in q['options'].values() if v!=q['ground_truth']];rng.shuffle(others)
        at=letter_index[q['answer_type']]%4;letter_index[q['answer_type']]+=1
        values=others[:];values.insert(at,q['ground_truth'])
        q['options']=dict(zip('ABCD',values));q['answer_letter']='ABCD'[at];selected[i]=q
    return selected,dict(total=len(selected),task_counts=dict(Counter(q['task_type'] for q in selected)),
                         per_scene_task_limit=per_scene_task,balanced_among_eligible_scenes=True,scene_counts=dict(scene_totals),
                         equal_total_per_available_task=total_per_task,
                         note='Missing tasks/scenes are reported separately; no padding or duplicated questions.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','build','auto']);parser.add_argument('--config',default='configs/pilot5.json')
    parser.add_argument('--input-root',type=Path);parser.add_argument('--qa-root',type=Path)
    args=parser.parse_args();cfg=load_config(args.config);settings=dict(DEFAULTS,**cfg.get('qa',{}))
    root=args.input_root or Path(cfg['output_root']);out=args.qa_root or root/'qa_baseline'
    manifest=read_json(cfg['manifest']);out.mkdir(parents=True,exist_ok=True)
    if args.command=='prepare':
        for sample in manifest['samples']:
            sid=sample['sample_id'];path=out/'reviews'/f'{sid}.json'
            if path.exists():print(f'Preserved human review: {path}');continue
            review=prepare_review(root/sid,settings);write_json(path,review)
            print(f'{sid}: {len(review["instances"])} full-visibility review proposals')
        return
    # Never leave an earlier success marker next to a failed new build.
    from .qa_quality import invalidate_output
    invalidate_output(out/'accepted')
    (out/'summary.json').unlink(missing_ok=True)
    (out/'qa.json').unlink(missing_ok=True)
    (out/'qa_proposals.json').unlink(missing_ok=True)
    (out/'qa_preview.txt').unlink(missing_ok=True)
    all_rows=[];coverage={};source_fingerprints={}
    for sample in manifest['samples']:
        sid=sample['sample_id']
        if args.command=='auto':
            review=prepare_automatic(root/sid,settings)
            write_json(out/'auto_selection'/f'{sid}.json',review)
        else:
            review=read_json(out/'reviews'/f'{sid}.json')
        video_path=str(Path(cfg['data_root'])/'videos'/f'{sid}.mp4')
        scene=assemble_scene(root/sid,sample,video_path,review,settings,allow_automatic=args.command=='auto')
        if args.command=='auto' and settings.get('auto_complete_metadata'):
            from .auto_metadata import enrich_scene
            scene=enrich_scene(root/sid,scene,settings)
        write_json(out/'unified_scenes'/f'{sid}.json',scene)
        rows,reasons=generate_scene(scene,settings);all_rows.extend(rows)
        source_fingerprints[sid]=scene['input_fingerprint']
        coverage[sid]=dict(eligible_instances=len(scene['instances']),human_confirmed_instances=sum(o.get('confirmed') is True for o in scene['instances']),candidate_counts=dict(Counter(q['task_type'] for q in rows)),skipped_reasons=reasons,geometry_rejections=scene['rejections'])
    chosen,summary=balance_questions(all_rows,settings['per_scene_task'],settings['seed'])
    summary.update(coverage=coverage,settings=settings,input_fingerprints=source_fingerprints,
                   all_seven_tasks_present=all(any(q['task_type']==t for q in chosen) for t in TASKS),
                   selection_mode='automatic' if args.command=='auto' else 'manual',
                   status='qa_generated_unreviewed' if chosen else ('no_eligible_questions' if args.command=='auto' else 'awaiting_instance_review'),accuracy_validated=False)
    # Candidates are not training data. Strict acceptance is a separate evidence-bound stage.
    write_json(out/'qa_proposals.json',chosen)
    write_json(out/'qa.json',[])
    summary.update(proposal_total=len(chosen), accepted_total=0, release_ready=False,
                   status='awaiting_semantic_and_task_acceptance')
    preview=['候选题预览：尚未通过验收，禁止直接作为合格训练集。','']
    for i,q in enumerate(chosen,1):
        preview.extend([f"{i}. [{q['sample_id']} / {q['task_type']}]",q['question']])
        preview.extend(f"{letter}. {value}" for letter,value in q['options'].items())
        preview.extend([f"答案：{q['answer_letter']}；基本事实：{q['ground_truth']} {q.get('unit') or ''}",
                        f"证据帧：{q['evidence_frame_ids']}；状态：{q['visibility_status']} / {q['review_status']}",""])
    (out/'qa_preview.txt').write_text('\n'.join(preview),encoding='utf-8')
    write_json(out/'summary.json',summary)
    print(f'{len(chosen)} proposals written to {out / "qa_proposals.json"}; training qa.json stays empty until acceptance')


if __name__=='__main__':main()
