# Small QA Baseline Implementation Plan

Goal: sparse seven-task QA from existing evidence and reviewed scene metadata.
Architecture: qa_geometry extracts review proposals/unified instances; qa generates constrained tasks and options; evaluate_qa scores explicit predictions. CLI exports only bounded QA plus counts/reasons. Native implementation in existing checkout.
Spec: ../specs/2026-12-02-small-qa-baseline.md

- [x] Write failing tests for object eligibility, task prerequisites, ambiguity rejection, choices and balancing.
- [x] Implement uniform surface-point distances, reviewed instance assembly and seven task generators.
- [x] Add review-preparation/build CLI, route template, explicit evaluation, schema/provenance validation.
- [x] Switch default shell to QA mode and put dense relationships behind an explicit flag.
- [x] Run CPU suite and real five-scene preparation/build without overwriting original annotations.
- [ ] Publish and verify CI (review completed; current real-data coverage awaits human confirmation).

Review focus: incomplete/duplicate instances; unknown ground plane; multi-instance minimum distances; numeric option collisions; empty tasks must not be described as balanced complete coverage.
