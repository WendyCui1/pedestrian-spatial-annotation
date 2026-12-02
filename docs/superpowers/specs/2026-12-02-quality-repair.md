# Repair QA acceptance after visual audit

The user requests redoing the annotation until the previously supplied seven-task requirements are met. The existing 14 questions are not an accepted dataset: observed errors include a railing labelled bench, luggage labelled table, an indoor installation labelled bicycle, a person labelled car, and repeated shop signs labelled traffic signs.

## Approach

Raising detector scores alone is insufficient (the railing scored 0.517). Add evidence-based semantic verification and a separate fail-closed QA acceptance layer. Reuse geometry and original videos. Preserve historical results, but mark them rejected and exclude them from current training exports. Build review evidence using real masks and images, including temporal samples, and record source hashes and reviewer provenance. A GPU VLM can produce semantic decisions; its decisions are not human annotations or proof of full geometry.

## Requirements

- Unreviewed or rejected objects cannot enter accepted QA, including distractors.
- Count/uniqueness claims require explicit category inventory and identity verification, not a count of a filtered subset.
- Relative distances require both relative separation and a 0.3 m absolute gap by default; this is a baseline robustness threshold, not a claim of an official benchmark constant.
- Full-object size questions cannot accept visible-surface proxy boxes.
- Strict route questions require a human-authored route, 2–5 valid actions, unique reviewed endpoints and orientation, and one turn blank. AI proposals remain pending.
- Coverage, semantic acceptance, geometry provenance and release readiness are separate. Missing tasks cannot yield a seven-task pass.
- No speculative new training or changes to model architecture; annotation-only GPU inference is separate from training.
- Preserve automated full-visibility filtering as authorized; do not claim it proves absence of occlusion.

## Execution boundary

Local CPU work may rebuild evidence and apply explicit AI visual reviews. The user explicitly disallowed connecting to H100; provide a self-run GPU script instead and do not attempt a remote connection. Human authorship and complete metric object geometry cannot be fabricated from model predictions. Until those inputs exist, the strict seven-task release must remain incomplete. The user rejected thick red outlines and barely visible cyan contours; review images now use clear amber rectangles, a light mask tint and consistent display-pixel line width. Original RGB videos remain unchanged.
