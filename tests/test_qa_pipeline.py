import json
from pathlib import Path
import numpy as np
import pytest
from spatial_pilot.common import write_json,read_json
from spatial_pilot.objects import encode_rle
from spatial_pilot.qa import DEFAULTS,main,generate_scene
from spatial_pilot.qa_geometry import prepare_review,assemble_scene


def fixture(folder):
    folder.mkdir()
    mask=np.zeros((12,12),bool);mask[3:9,3:9]=True
    objects={'sample_id':folder.name,'objects':[dict(object_id='one',category='chair',referring_description='chair',
        observations=[dict(frame_id=0,timestamp=0.,mask_rle=encode_rle(mask))])]}
    write_json(folder/'objects.json',objects)
    write_json(folder/'geometry.json',dict(depth_convention='z',pose_convention='camera_to_world',scale_status='estimated',length_unit='m'))
    write_json(folder/'frame_index.json',[dict(frame_id=0,timestamp=0.,source_frame_index=0,image_path='frames/000000.jpg')])
    np.savez(folder/'geometry.npz',depth=np.full((1,12,12),np.nan),intrinsics=np.eye(3)[None],
             camera_to_world=np.eye(4)[None],timestamps=np.array([0.]),source_frame_indices=np.array([0]))
    settings=dict(DEFAULTS,minimum_visible_pixels=10,appearance_min_pixels=10)
    return settings


def test_missing_depth_preserves_confirmed_identity_for_nonmetric_tasks(tmp_path):
    folder=tmp_path/'s1';settings=fixture(folder)
    review=prepare_review(folder,settings)
    assert len(review['instances'])==1 and review['instances'][0]['confirmed'] is False
    assert review['instances'][0]['reference']==''
    review['instances'][0]['confirmed']=True;review['instances'][0]['reference']='white chair'
    review['complete_categories']=['chair']
    unified=assemble_scene(folder,{},'video.mp4',review,settings)
    assert len(unified['instances'])==1
    assert unified['instances'][0]['geometry_valid'] is False
    assert unified['instances'][0]['first_timestamp']==0
    assert unified['complete_categories']==['chair']


def test_input_change_invalidates_old_review(tmp_path):
    folder=tmp_path/'s1';settings=fixture(folder);review=prepare_review(folder,settings)
    (folder/'objects.json').write_text((folder/'objects.json').read_text()+' ')
    with pytest.raises(ValueError,match='stale'):assemble_scene(folder,{},'v.mp4',review,settings)


def test_complete_category_cannot_contain_unconfirmed_proposal(tmp_path):
    folder=tmp_path/'s1';settings=fixture(folder);review=prepare_review(folder,settings)
    review['complete_categories']=['chair']
    with pytest.raises(ValueError,match='unconfirmed'):assemble_scene(folder,{},'v.mp4',review,settings)


def test_failed_build_removes_previous_scoreable_qa(tmp_path,monkeypatch):
    folder=tmp_path/'s1';settings=fixture(folder)
    output=tmp_path/'qa';output.mkdir()
    write_json(output/'qa.json',[{'stale':True}]);write_json(output/'summary.json',{'success':True})
    manifest=tmp_path/'manifest.json';write_json(manifest,{'samples':[{'sample_id':'s1'}]})
    config=tmp_path/'config.json';write_json(config,dict(manifest=str(manifest),data_root=str(tmp_path),
        output_root=str(tmp_path),spatialvid_root=str(tmp_path),qa=settings))
    monkeypatch.setattr('sys.argv',['qa','build','--config',str(config),'--qa-root',str(output)])
    with pytest.raises(FileNotFoundError):main()
    assert not (output/'qa.json').exists() and not (output/'summary.json').exists()


def test_automatic_filter_generates_eligible_instances_without_human_confirmation(tmp_path):
    from spatial_pilot.qa_geometry import prepare_automatic
    folder=tmp_path/'s1';settings=fixture(folder)
    selected=prepare_automatic(folder,settings)
    assert selected['selection_mode']=='automatic'
    assert selected['instances'][0]['confirmed'] is False
    assert selected['instances'][0]['auto_selected'] is True
    assert selected['instances'][0]['reference']
    assert not selected['complete_categories'] and not selected['routes']
    scene=assemble_scene(folder,{},'v.mp4',selected,settings,allow_automatic=True)
    assert len(scene['instances'])==1 and scene['instances'][0]['qa_eligible'] is True
    assert scene['instances'][0]['visibility_status']=='auto_filtered'
    assert scene['instances'][0]['confirmed'] is False
    # The old manual mode must not silently consume automatic selections.
    assert not assemble_scene(folder,{},'v.mp4',selected,settings)['instances']


def test_exact_area_threshold_never_crosses_appearance_threshold(tmp_path):
    folder=tmp_path/'s1';fixture(folder)
    mask=np.zeros((14,14),bool);mask[2:12,2:12]=True
    objects=read_json(folder/'objects.json');objects['objects'][0]['observations'][0]['mask_rle']=encode_rle(mask)
    write_json(folder/'objects.json',objects)
    assert prepare_review(folder,DEFAULTS)['instances']==[]


def test_enrichment_preserves_untrimmed_reference_surface_points(tmp_path):
    from spatial_pilot.auto_metadata import enrich_scene
    from PIL import Image
    folder=tmp_path/'s1';settings=fixture(folder)
    with np.load(folder/'geometry.npz') as a:data={k:a[k] for k in a.files}
    data['depth']=np.linspace(1,8,144).reshape(1,12,12)
    np.savez(folder/'geometry.npz',**data)
    (folder/'frames').mkdir();Image.new('RGB',(12,12),'red').save(folder/'frames/000000.jpg')
    review=prepare_review(folder,settings);review['instances'][0].update(confirmed=True,reference='chair')
    scene=assemble_scene(folder,{},'v.mp4',review,settings)
    original=json.loads(json.dumps(scene['instances'][0]['points_world']))
    enriched=enrich_scene(folder,scene,settings)
    assert enriched['instances'][0]['points_world']==original
    assert enriched['appearance_frame_sha256']['0']


def test_auto_cli_never_exports_unreviewed_candidates_as_training_qa(tmp_path, monkeypatch):
    folder=tmp_path/'s1'; settings=fixture(folder)
    settings['auto_complete_metadata']=False
    output=tmp_path/'qa'; manifest=tmp_path/'manifest.json'
    write_json(manifest,{'samples':[{'sample_id':'s1'}]})
    config=tmp_path/'config.json'
    write_json(config,dict(manifest=str(manifest),data_root=str(tmp_path),output_root=str(tmp_path),
                          spatialvid_root=str(tmp_path),qa=settings))
    monkeypatch.setattr('sys.argv',['qa','auto','--config',str(config),'--qa-root',str(output)])
    main()
    assert (output/'qa_proposals.json').is_file()
    assert read_json(output/'qa.json') == []
    assert read_json(output/'summary.json')['release_ready'] is False
