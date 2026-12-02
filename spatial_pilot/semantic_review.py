"""Prepare temporal mask evidence; optionally verify it with a pinned CUDA VLM."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import read_json, write_json
from .qa_geometry import fingerprint
from .relations import decode_rle

MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
MODEL_REVISION = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'
VERDICT_FIELDS = ('category_correct', 'mask_aligned', 'identity_consistent', 'reference_unambiguous')


def scene_digest(scene):
    return hashlib.sha256(json.dumps(scene, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_verdict(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    result = json.loads(text)
    if (not isinstance(result, dict) or any(type(result.get(k)) is not bool for k in VERDICT_FIELDS)
            or not isinstance(result.get('reason'), str) or not result['reason'].strip()
            or not isinstance(result.get('reference_description'), str) or not result['reference_description'].strip()):
        raise ValueError('VLM verdict must contain strict booleans and an evidence reason')
    return {k:result[k] for k in (*VERDICT_FIELDS, 'reason', 'reference_description')}


def check_appearance_images(scene, folder):
    frames = read_json(folder/'frame_index.json')
    for key,digest in scene.get('appearance_frame_sha256', {}).items():
        fid = int(key)
        if not 0 <= fid < len(frames) or file_digest(folder/frames[fid]['image_path']) != digest:
            raise ValueError('stale appearance/identity source image')


def outline_mask(image, mask):
    """A clean amber review box, derived from the mask after display resizing."""
    mask = np.asarray(mask, dtype=bool)
    pixels = np.asarray(image.convert('RGB')).copy()
    pixels[mask] = np.rint(.85*pixels[mask] + .15*np.array([25,190,185])).astype(np.uint8)
    result = Image.fromarray(pixels)
    y,x = np.nonzero(mask)
    if len(x):
        box=(max(0,int(x.min())-3),max(0,int(y.min())-3),
             min(result.width-1,int(x.max())+3),min(result.height-1,int(y.max())+3))
        draw=ImageDraw.Draw(result)
        draw.rectangle(box,outline='#263238',width=4)
        draw.rectangle(box,outline='#ffd166',width=2)
    return result


def prepare_packet(folder, scene, cards_root, instance_ids=None, review_root=None):
    if fingerprint(folder) != scene['input_fingerprint']:
        raise ValueError('stale annotation inputs')
    check_appearance_images(scene, folder)
    review_root = review_root or cards_root.parent
    tracks = {o['object_id']:o for o in read_json(folder/'objects.json')['objects']}
    frames = read_json(folder/'frame_index.json')
    packet = dict(schema_version='semantic-review-1', sample_id=scene['sample_id'],
        input_fingerprint=scene['input_fingerprint'], scene_sha256=scene_digest(scene),
        reviewer={'kind':'unassigned'}, image_sha256={}, card_sha256={}, objects={}, inventories={}, geometry={}, routes={})
    cards_root.mkdir(parents=True, exist_ok=True)
    for obj in scene['instances']:
        if instance_ids is not None and obj['instance_id'] not in instance_ids:
            continue
        observations = [v for tid in obj['tracklet_ids'] for v in tracks[tid]['observations']]
        available = sorted({o['frame_id'] for o in observations})
        fids = sorted({available[0], available[len(available)//2], available[-1],
                       obj['full_view_frame_id'], obj['first_frame_id']})
        cards = []
        for fid in fids:
            relative = frames[fid]['image_path']; path = folder/relative
            packet['image_sha256'][relative] = file_digest(path)
            with Image.open(path) as source:
                image = source.convert('RGB')
            mask = np.logical_or.reduce([decode_rle(v['mask_rle']) for v in observations if v['frame_id'] == fid])
            if mask.shape != (image.height, image.width):
                raise ValueError('Mask/image alignment mismatch')
            outlined = outline_mask(image, mask)
            ys, xs = np.nonzero(mask)
            if not len(xs):
                raise ValueError('Empty review mask')
            box = (max(0,int(xs.min())-20), max(0,int(ys.min())-20),
                   min(image.width,int(xs.max())+21), min(image.height,int(ys.max())+21))
            crop = image.crop(box)
            factor = min(image.width/crop.width, image.height/crop.height)
            crop = crop.resize((max(1,int(crop.width*factor)), max(1,int(crop.height*factor))))
            crop_mask = Image.fromarray((mask*255).astype(np.uint8)).crop(box).resize(crop.size, resample=Image.Resampling.NEAREST)
            crop = outline_mask(crop, np.asarray(crop_mask)>0)
            card = Image.new('RGB', (image.width, image.height*2+32), '#f6f7f8')
            ImageDraw.Draw(card).text((10,10), f'{obj["instance_id"]}  /  {frames[fid]["timestamp"]:.2f}s  /  frame {fid}', fill='#53636b')
            card.paste(outlined, (0,32)); card.paste(crop, ((image.width-crop.width)//2,image.height+32))
            output = cards_root/f'{obj["instance_id"]}_{fid:06d}.jpg'
            card.save(output, quality=92)
            relative_card = str(output.relative_to(review_root))
            cards.append(relative_card); packet['card_sha256'][relative_card] = file_digest(output)
        packet['objects'][obj['instance_id']] = dict(category=obj['category'],
            category_correct=None, mask_aligned=None, identity_consistent=None, reference_unambiguous=None,
            reference_frame_id=obj['full_view_frame_id'], reference_timestamp=frames[obj['full_view_frame_id']]['timestamp'],
            evidence_frame_ids=fids, cards=cards, reason='', review_scope='sampled_temporal_frames')
    return packet


def load_bound_review(path, scene, folder):
    review = read_json(path)
    if review.get('scene_sha256') != scene_digest(scene) or review.get('sample_id') != scene['sample_id']:
        raise ValueError('stale semantic review: scene changed')
    if review.get('input_fingerprint') != fingerprint(folder):
        raise ValueError('stale semantic review: annotation inputs changed')
    check_appearance_images(scene, folder)
    frames = read_json(folder/'frame_index.json')
    hashes = review.get('image_sha256', {})
    for relative, digest in hashes.items():
        p = Path(relative)
        if p.is_absolute() or '..' in p.parts or file_digest(folder/p) != digest:
            raise ValueError('stale semantic review: evidence image changed')
    ids = {o['instance_id']:o for o in scene['instances']}
    for oid, verdict in review.get('objects', {}).items():
        if oid not in ids:
            raise ValueError('unknown review object')
        fids = verdict.get('evidence_frame_ids', [])
        if not fids or any(type(f) is not int or not 0 <= f < len(frames)
                           or frames[f]['image_path'] not in hashes for f in fids):
            raise ValueError('review frame has no hashed evidence')
        obj=ids[oid]
        if (verdict.get('category') != obj['category'] or verdict.get('reference_frame_id') != obj['full_view_frame_id']
                or verdict.get('reference_timestamp') != frames[obj['full_view_frame_id']]['timestamp']):
            raise ValueError('review object category/reference frame mismatch')
        cards = verdict.get('cards', [])
        if len(cards) != len(fids):
            raise ValueError('review cards do not match evidence frames')
        for fid,relative in zip(fids,cards):
            p=Path(relative)
            if (p.is_absolute() or '..' in p.parts or p.name != f'{oid}_{fid:06d}.jpg'
                    or file_digest(path.parent/p) != review.get('card_sha256',{}).get(relative)):
                raise ValueError('review card changed or not bound to object/frame')
    for evidence in review.get('geometry', {}).values():
        p = Path(evidence.get('source_path', ''))
        if p.is_absolute() or '..' in p.parts or not (folder/p).is_file() or file_digest(folder/p) != evidence.get('source_sha256'):
            raise ValueError('full geometry source missing or changed')
    return review


def expand_packet(packet, folder, scene, cards_root, instance_ids=None, review_root=None):
    wanted = {o['instance_id'] for o in scene['instances']} if instance_ids is None else set(instance_ids)
    missing = wanted - set(packet['objects'])
    if missing:
        additional = prepare_packet(folder,scene,cards_root,missing,review_root)
        for key in ('objects','image_sha256','card_sha256'):
            packet.setdefault(key,{}).update(additional[key])
    return packet


def model_verifier():
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('VLM inference needs CUDA; use prepare for CPU-only evidence export')
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                             min_pixels=256*28*28, max_pixels=1024*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda').eval()

    def verify(record, review_root):
        prompt = (
            f'The detector claims the object inside the amber review box is a {record["category"]}. '
            'Each image shows a full frame above and a contextual crop below; all are temporal observations of one track. '
            'Independently verify the object, ignoring the detector claim if wrong. '
            'category_correct: is the exact claimed category visibly correct in every shown frame? '
            'A light cyan tint inside the amber box marks the actual segmentation mask. '
            'mask_aligned: does that tinted mask delineate the target, without including unrelated people or structure? '
            'identity_consistent: is it the same physical object across the shown frames, without tracking drift? '
            f'The reference frame is {record["reference_frame_id"]}. Give reference_description in Chinese: '
            'a distinctive visual description at that frame, using appearance/context and image position. '
            'Do not use detector instance numbers, count, first appearance, metric size or distance answers. '
            'reference_unambiguous: can this description uniquely locate the outlined object in that full frame? '
            'Use false when uncertain, tiny, unrecognizable, or inconsistent. '
            'A railing is not a bench; luggage is not a table; a shop sign is not a traffic sign; '
            'a large decorative installation is not a bicycle. '
            'Return ONLY JSON with category_correct, mask_aligned, identity_consistent, reference_unambiguous (booleans), reference_description and reason (strings). '
            'Do not infer global counts, unseen object dimensions, or human confirmation.'
        )
        images = []
        for path in record['cards']:
            with Image.open(review_root/path) as image:
                images.append(image.convert('RGB'))
        messages = [{'role':'user', 'content':[{'type':'image'} for _ in images] + [{'type':'text', 'text':prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=384, do_sample=False)
        answer = processor.batch_decode(generated[:,inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return parse_verdict(answer), answer
    return verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare','infer'])
    p.add_argument('--qa-root', type=Path, required=True)
    p.add_argument('--input-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample', action='append', help='Optional sample IDs for staged pilots')
    p.add_argument('--only-qa', action='store_true', help='Review selected proposal objects only; never certifies an inventory')
    a = p.parse_args()
    proposal_path = a.qa_root/'qa_proposals.json'
    if not proposal_path.exists():
        proposal_path = a.qa_root/'qa.json'
    selected = read_json(proposal_path) if a.only_qa else []
    verifier = model_verifier() if a.command == 'infer' else None
    for path in sorted((a.qa_root/'unified_scenes').glob('*.json')):
        scene = read_json(path); sid = scene['sample_id']
        if a.sample and sid not in a.sample:
            continue
        output = a.output/f'{sid}.json'
        ids = {oid for q in selected if q['sample_id']==sid for oid in q['object_ids']} if a.only_qa else None
        if output.exists():
            packet = load_bound_review(output, scene, a.input_root/sid)
            packet = expand_packet(packet,a.input_root/sid,scene,a.output/'cards'/sid,ids,a.output)
            write_json(output,packet)
        else:
            packet = prepare_packet(a.input_root/sid, scene, a.output/'cards'/sid, ids,a.output)
            write_json(output, packet)
        if verifier:
            for oid, record in packet['objects'].items():
                if all(type(record.get(k)) is bool for k in VERDICT_FIELDS):
                    continue
                try:
                    verdict, raw = verifier(record,a.output)
                    record.update(verdict, raw_response=raw,
                                  reviewer={'kind':'ai','model':MODEL_ID,'revision':MODEL_REVISION})
                    record['reference'] = f'视频 {record["reference_timestamp"]:.2f} 秒画面中的{verdict["reference_description"]}'
                except (ValueError, json.JSONDecodeError) as error:
                    record.update({k:False for k in VERDICT_FIELDS})
                    record['reason'] = f'Invalid model response: {error}'
                packet['reviewer'] = {'kind':'ai','model':MODEL_ID,'revision':MODEL_REVISION}
                write_json(output, packet)
                print(f'{sid}/{oid}: {all(record[k] is True for k in VERDICT_FIELDS)}', flush=True)
        print(f'{sid}: review evidence saved to {output}', flush=True)


if __name__ == '__main__':
    main()
