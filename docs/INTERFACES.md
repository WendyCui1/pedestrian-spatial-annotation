# Pilot interfaces

All configuration paths are relative to repository root (config resides configs/pilot5.json). Python modules run from repo root. Public repo does not embed absolute local paths. Python 3.10 on server.

## Prepare
`python -m spatial_pilot.prepare --config configs/pilot5.json [--source-dir PATH]`
Config manifest is JSON {dataset, archive_size, samples:[...]}; rows have sample_id, videoFile, sha256, bytes, mirror_repo/revision, archive/member, source_url, start_seconds/end_seconds.
Prepared sources: `<data_root>/source/<sample_id>.mp4` original byte-identical HEVC 720p. Training copies: `<data_root>/videos/<sample_id>.mp4` H264 640x360/30fps/60s. Write `<data_root>/manifest.json` with provenance and source/video paths. No global credentials, byte-range ZIP extraction with content-range and sha validation; source-dir may contain original videoFile or existing sample_001_<videoFile>.

## Geometry
`python -m spatial_pilot.geometry --config configs/pilot5.json [--dry-run]`
For each sample produce `<output_root>/<sample_id>/geometry.npz`, `geometry.json`, `frame_index.json`, `frames/000000.jpg` etc.
NPZ arrays: `depth` float32 (N,H,W) **axial camera Z**; `intrinsics` float32 (N,3,3) in pixels of depth and frame image dimensions; `camera_to_world` float64 (N,4,4); `timestamps` float64 (N,) clip-local seconds; `source_frame_indices` int64 (N,). All arrays aligned. Export first camera as world reference (first T identity). No fabricated frames/poses; validate lengths and conventions using pinned upstream source. geometry.json: scale_status=estimated, length_unit=m (model estimate), depth_convention=z, pose_convention=camera_to_world, world_up=null unless independently established; upstream revision+parameters, validity flags. `frame_index.json` list of {frame_id:int, source_frame_index:int, timestamp:float, image_path:"frames/000000.jpg"} relative to per-sample output. Use 5fps sampled whole60s first, no silent truncation; fail visibly if upstream geometry tracking cannot handle clip.

## Objects
`python -m spatial_pilot.objects --config configs/pilot5.json` consumes exact geometry frames/index; outputs objects.json and masks as RLE or separate files. JSON: {sample_id, tracking_scope:"clip_local_tracklets", review_status:"unreviewed", objects:[{object_id, category, referring_description, identity_status, observations:[{frame_id,timestamp,mask_rle:{size:[h,w],counts:[...]}, detection_score(optional)}]}]}. RLE counts alternating zeros/ones, C order, starts zero run. GroundingDINO via Transformers + SAM2 predictor; no custom CUDA GroundingDINO extension required. Don't globally deduplicate reappearances automatically. No model downloads at import time. Separate model inference from testable association/RLE code.

## Relations (root-owned)
`python -m spatial_pilot.relations --config ...` consumes geometry + objects and produces spatial_relations.json, objects_3d.json. 3D locations represent median valid visible-surface points, NOT center/extent. Distances/speeds explicitly pseudo estimates; unstable tracks rejected; camera path length vs displacement distinct. Default world_up unknown => no invented ground-plane L/Z labels. Each relation includes time bounds, evidence frame IDs, object IDs, coordinate_frame, unit, scale_status and review_status.

## Ownership
Data task: prepare.py, remote_zip.py, tests/test_prepare.py, docs/DATA.md only. Geometry task: geometry.py, scripts/setup_h100.sh, scripts/install_spatialvid.sh, scripts/download_geometry_weights.sh, configs/upstream-lock.json, tests/test_geometry.py, docs/H100_SETUP.md only. Objects task: objects.py, tests/test_objects.py, docs/OBJECTS.md only. Root: common.py, relations.py, preflight.py, orchestration, README, pyproject, CI, schema validation, tests not owned above. Do not commit (root integrates).

## Scene schema 1.1
Scene video metadata omits duration_seconds, width and height. Processing manifests retain them for sampling and integrity checks. Mask dimensions remain required to decode RLE. Saved observations contain only masks; boxes are derived transiently for tracking and relation computation. Legacy bbox fields are accepted but ignored by relations.

## Default small QA export

Current acceptance contract supersedes the original unchecked export: qa auto/build writes qa_proposals.json and an empty qa.json. semantic_review prepare/infer writes evidence-bound object decisions (AI or explicit human provenance). qa_quality writes accepted/qa.json and acceptance.json. A partial release exits 2 by default; --allow-partial changes only the diagnostic process exit code. release_ready remains false unless all seven tasks pass. Original files, image hashes, ordered review cards and appearance/identity source images are validated. The renderer uses amber boxes with a light mask tint; it does not alter RGB video inputs.
The default orchestration runs qa auto instead of relations/validate. The legacy dense path is opt-in. See QA_BASELINE.md for tasks, quotas and metrics, and AUTO_METADATA.md for automatic estimates. prepare/build remains an optional human-confirmation path. Automatic eligibility does not set confirmed=true.

Automatic unified scenes add automatic_metadata, estimated_categories/counts, inventory_status, identity_merges, world_up_estimation, metadata_methods, appearance_frame_sha256 and qa_candidate_ids. Every eligible track enters the inventory; only combinatorial QA generation uses the 24-instance candidate cap. Instances retain reference-frame points_world for surface distances, estimated identity/staticness and bbox3d with complete_geometry=false. Routes contain auto_generated, annotation_source, actions, time_range, evidence_frame_ids and path_checks. QA rows retain source_group, evidence, label_type=pseudo_label and review_status=qa_unreviewed; route geometry evidence is in route_evidence_frame_ids. See summary.json for actual scene/task coverage and rejected candidates.
