import copy
import json

from PIL import Image
import pytest

from test_qa_pipeline import fixture
from spatial_pilot.common import write_json
from spatial_pilot.qa_geometry import prepare_automatic, assemble_scene


def prepared(tmp_path):
    folder = tmp_path/'s1'; settings = fixture(folder)
    (folder/'frames').mkdir()
    Image.new('RGB', (12,12), 'blue').save(folder/'frames/000000.jpg')
    selection = prepare_automatic(folder, settings)
    scene = assemble_scene(folder, {}, 'v.mp4', selection, settings, allow_automatic=True)
    return folder, scene


def test_review_evidence_binds_original_images_and_scene(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet, load_bound_review
    folder, scene = prepared(tmp_path)
    packet = prepare_packet(folder, scene, tmp_path/'cards')
    assert packet['objects']['one']['evidence_frame_ids'] == [0]
    assert packet['objects']['one']['category_correct'] is None
    assert packet['reviewer']['kind'] == 'unassigned'
    assert packet['image_sha256']['frames/000000.jpg']
    review_path = tmp_path/'review.json'; write_json(review_path, packet)
    assert load_bound_review(review_path, scene, folder)['objects']['one']['category_correct'] is None
    Image.new('RGB', (12,12), 'red').save(folder/'frames/000000.jpg')
    with pytest.raises(ValueError, match='image'):
        load_bound_review(review_path, scene, folder)


def test_changed_geometry_metadata_invalidates_semantic_decisions(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet, load_bound_review
    folder, scene = prepared(tmp_path)
    packet = prepare_packet(folder, scene, tmp_path/'cards'); path=tmp_path/'review.json'
    write_json(path, packet)
    changed=copy.deepcopy(scene); changed['instances'][0]['category']='table'
    with pytest.raises(ValueError, match='scene'):
        load_bound_review(path, changed, folder)


def test_model_strings_cannot_masquerade_as_boolean_review():
    from spatial_pilot.semantic_review import parse_verdict
    with pytest.raises(ValueError):
        parse_verdict('{"category_correct":"true","mask_aligned":true,"identity_consistent":true,"reason":"ok"}')
    verdict=parse_verdict('```json\n{"category_correct":false,"mask_aligned":true,"identity_consistent":true,"reference_unambiguous":false,"reference_description":"railing","reason":"railing is not bench"}\n```')
    assert verdict['category_correct'] is False
    assert 'confirmed' not in verdict


def test_verifier_must_supply_reference_description():
    from spatial_pilot.semantic_review import parse_verdict
    with pytest.raises(ValueError):
        parse_verdict('{"category_correct":true,"mask_aligned":true,"identity_consistent":true,"reference_unambiguous":true,"reason":"ok"}')


def test_claimed_review_frames_must_have_hashed_source_evidence(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet, load_bound_review
    folder, scene=prepared(tmp_path)
    packet=prepare_packet(folder, scene, tmp_path/'cards')
    packet['objects']['one']['evidence_frame_ids']=[0,99]
    path=tmp_path/'review.json';write_json(path,packet)
    with pytest.raises(ValueError, match='frame'):
        load_bound_review(path,scene,folder)


def test_subset_evidence_does_not_certify_complete_inventory(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet
    folder, scene=prepared(tmp_path)
    packet=prepare_packet(folder,scene,tmp_path/'cards',instance_ids=set())
    assert packet['objects'] == {}
    assert packet['inventories'] == {}


def test_replaced_vlm_card_invalidates_review(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet, load_bound_review
    from pathlib import Path
    folder,scene=prepared(tmp_path);packet=prepare_packet(folder,scene,tmp_path/'cards')
    path=tmp_path/'review.json';write_json(path,packet)
    card=Path(packet['objects']['one']['cards'][0]);card=card if card.is_absolute() else tmp_path/card
    Image.new('RGB',(12,12),'red').save(card)
    with pytest.raises(ValueError,match='card'):load_bound_review(path,scene,folder)


def test_expanding_review_scope_adds_missing_objects_and_preserves_decisions(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet, expand_packet
    folder,scene=prepared(tmp_path);packet=prepare_packet(folder,scene,tmp_path/'cards',instance_ids=set())
    expanded=expand_packet(packet,folder,scene,tmp_path/'cards')
    assert 'one' in expanded['objects']
    expanded['objects']['one']['category_correct']=False
    again=expand_packet(expanded,folder,scene,tmp_path/'cards')
    assert again['objects']['one']['category_correct'] is False


def test_identity_appearance_source_images_are_bound_too(tmp_path):
    from spatial_pilot.semantic_review import prepare_packet,load_bound_review
    folder,scene=prepared(tmp_path)
    scene['appearance_frame_sha256']={'0':'not-the-real-image-hash'}
    with pytest.raises(ValueError,match='appearance'):
        prepare_packet(folder,scene,tmp_path/'cards')
