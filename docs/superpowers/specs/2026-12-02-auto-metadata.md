# Automatic metadata completion

Complete automatic baseline without human gates, preserving pseudo-label provenance. Use ALL eligible tracks for estimated category counts and uniqueness, then cap QA candidate instances. Infer up from ground planes with an upright-camera prior; fuse per-track masked 3D samples; merge identities conservatively using category, 3D proximity, appearance and co-visibility cannot-link constraints. Estimate staticness and oriented boxes; never call observed-surface extents complete measured geometry. Keep human-confirmed flags false.

Route inspiration: VSI-Bench supplement B, CVPR2025 (https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_Thinking_in_Space_CVPR_2025_supplemental.pdf). Original uses human routes. Our adaptation uses camera-traversed segments, explicit landmark proximity and heading checks, 2–5 forward/turn actions and blank turn directions. No straight-line connection between arbitrary objects or claim of shortest/obstacle-free global paths. Output route evidence frame/time span, method and checks.

Retain <=2 questions per scene/task, equal totals across available tasks, fixed seed, model/threshold provenance. Real-data coverage must be measured after running, not filled with invented metadata. Counterfactual synthetic tests validate algorithms separately from real generated data.
