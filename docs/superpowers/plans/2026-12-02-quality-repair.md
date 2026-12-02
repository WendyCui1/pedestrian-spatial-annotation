# QA Quality Repair Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for inline execution; tests must reproduce each acceptance failure before implementation.

**Goal:** Prevent bad annotations from entering training exports and rebuild an evidence-backed, honestly scoped baseline.
**Architecture:** Keep candidate generation separate from strict acceptance. Semantic decisions bind to scene/object/evidence hashes; whole-category identity checks and geometry/route provenance are independent gates.
**Tech Stack:** Existing Python, NumPy, Pillow; optional pinned Qwen2.5-VL in the existing objects CUDA environment.
**Spec:** ../specs/2026-12-02-quality-repair.md

## Global Constraints

Preserve inputs and historical outputs. No AI-as-human provenance. No full geometry claim for observed-surface proxies. A full seven-task release requires all seven tasks and every rule passing. Counts must not use a silently filtered inventory.

## Review Focus

- Reject stale decisions after geometry, masks or evidence images change.
- Validate distractor objects as well as correct answers.
- Do not promote proxy OBBs or automatic routes under strict policy.
- Do not certify global identity from frame-local category checks.
- Keep missing GPU/human/geometry inputs explicit in release status.

## Task 1: Strict acceptance

- [x] Add failing tests for unreviewed objects, distractors, incomplete inventory, small absolute distance gaps, proxy size and automatic route rejection.
- [x] Implement `spatial_pilot/qa_quality.py`: acceptance reasons per question, deterministic balanced accepted subset and release status.
- [x] Integrate with the QA CLI; strict exports are separate from proposal files.
- [x] Run the full CPU test suite.

## Task 2: Semantic evidence and inference

- [x] Test evidence selection, decision parsing and stale/hash checks.
- [x] Implement `spatial_pilot/semantic_review.py`: temporal mask cards, JSON decisions, optional CUDA Qwen2.5-VL inference, explicit AI provenance.
- [x] Add a reuse-geometry repair entry point, without silently redoing GPU geometry.
- [x] Run CPU checks; label GPU execution untested until actually run.

## Task 3: Rebuild and inspect

- [x] Preserve and quarantine the failed 14-question release.
- [x] Inspect temporal evidence, record supported AI decisions, rebuild accepted QA without padding missing tasks.
- [x] Export concrete pending requirements for human route/complete geometry/inventory.
- [ ] Request independent code review, fix blockers, commit and publish authorized repository changes.
- [ ] Execute H100 rerun if connection becomes available; inspect results before claiming acceptance.

## Execution record

- 2026-12-03: 111 CPU tests pass. Independent read-only review completed; evidence-binding, stale output, malformed input, ambiguous references, source/answer/route inconsistencies fixed with red-to-green regressions.
- Ruling: user explicitly disallowed H100 access. No remote connection was attempted; GPU runtime verification remains pending and the self-run script is documented.
- Ruling: keep the strict seven-task release incomplete rather than relabel AI routes as human or visible surfaces as complete metric geometry. Original 14 questions are quarantined; current local accepted subset contains two estimated absolute-distance questions.
- User visual feedback: replaced thick red outlines, then faint cyan contours, with amber boxes and a light mask tint; original video pixels are not modified.
