# Ballet Lab 2.0 — Local-First Implementation & Experiment Plan

**Owner:** Emi Matsui | **Repository:** new independent local Git repository (suggested folder BalletLab2; remote not yet chosen)  
**Revision:** 1.1 — greenfield, local-first | **Date:** 2026-12-26  
**Status:** Proposed; no implementation or performance results claimed.

This document supersedes the cloud-first and legacy-rebuild implementation plans. Build Ballet Lab 2.0 FROM SCRATCH in a new empty local project directory. The previous BalletLab repository is historical only: do not clone, inspect for migration, import its source, edit it, delete it, or make a branch in it. Design concepts may be reused, but all application code is new. It is the execution plan for Claude Code, not a request to deploy.

## 1. Product contract and constraints

Build a local single-user web app: Technique Lab, Performance Review, Reference Comparison and Progress Review. Camera and upload input, authorized built-in and user-provided references, real-time visual/audio cues, detailed post-practice feedback, optional raw-video retention, independent derived-history retention, and personalized goals.

Build one universal engine, not separate motion algorithms for hundreds of ballet steps. Four cooperating approaches:
- A: General motion analysis applies to observable movements even without labels.
- B: Reference alignment compares compatible performances without requiring a classifier.
- C: Few-shot recognition adds labeled examples and prototypes without rewriting algorithms.
- D: Zero-shot recognition experiments with unseen classes from semantic descriptions and suitable learned motion-language alignment.

Recognition, reference similarity and technique correctness are distinct. Unknown classes are legitimate. Technique-specific corrective claims require reviewed applicable criteria. No medical judgments, force/true center-of-mass claims from monocular video, or universal correctness.

**Constraints:** MacBook Air M1/8 GB; native arm64 Python environment; one heavy offline worker; lazy model loading; free or existing quota only; no login, Supabase, PostgreSQL, Redis, Celery, Kubernetes, Docker or Railway until a local release. Bind the API to localhost, validate HTTP/WebSocket origins, restrict upload sizes, safely name temporary files. No public deployment without further security design.

**Gemini:** natural-language generation, never a substitute for measurement. Free API requests contain only non-personal general cue categories and public/synthetic wording instructions. Personal values/times/IDs/history/video/landmarks stay local and are inserted in validated templates afterwards. Deterministic fallback works without a key or internet. No billing setup without authorization.

## 2. Architecture and contracts

Offline: authorized file → PoseEstimator adapter → canonical pose sequence → features → A + optional B/C/D → evidence → report → optional local persistence.

Live: browser camera → browser MediaPipe worker initially → timestamped landmarks over localhost WebSocket → shared incremental Python features → cue scheduler → visual/audio. Revisit live estimator after M1 benchmark. Do not send raw frames over API by default. Distinguish live causal processing from offline analysis; compare only compatible coordinate/model/feature versions.

Stack: React/TypeScript/Vite, Python/FastAPI/Pydantic, SQLite/SQLAlchemy/Alembic, NumPy/SciPy/OpenCV, pytest/Vitest/Playwright, MediaPipe and rtmlib/ONNX Runtime; optional PyTorch/MotionBERT research. Small dedicated local offline process; REST resource management/job polling; bounded live WebSocket.

| Contract | Required fields |
|---|---|
| PoseFrame | relative timestamp_ms, frame_id, image dimensions/orientation, named landmarks, coordinate space, quality/validity, estimator/version |
| PoseSequence | frames, capture context, sampling/drop policy, schema version |
| FeatureSeries | metric/version/unit, timestamps, values, validity mask, coordinate frame |
| Segment | interval, label or UNKNOWN, provenance, quality |
| MotionEmbedding | vector, encoder/version, joint mapping, window/pooling configuration |
| RecognitionResult | top-k candidates, per-engine raw score, accepted label or unknown, reason, separate human confirmation |
| AlignmentResult | original timestamp pairs, distance, overlap, timing difference, path quality |
| MetricResult | value or null, unit, coverage, reliability, interval, algorithm version |
| FeedbackEvent | evidence IDs, comparison basis, category, priority, limitations |
| AnalysisRun | immutable manifest, versions, state, execution provenance, retention |

Map landmarks by name and model convention. Never pretend MediaPipe 33 and COCO WholeBody 133 use identical indices. Keep common body joints plus optional hand/foot groups. Preserve 2D vs model-estimated 3D and camera vs body-relative semantics. Correct orientation/mirroring/aspect ratio; invalid data remains missing.

Evolutionary directories: backend/app/{api,schemas,services,repositories,infrastructure}; motion_engine/{contracts,pose,preprocessing,features,segmentation,alignment}; recognition_engine/{templates,embeddings,prototypes,semantic,fusion}; knowledge_engine; feedback_engine; personalization_engine; workers; tests; frontend/src/{features,workers,services}; shared/fixtures; scripts; docs/{decisions,experiments,benchmarks}; local data ignored by Git. Only create modules needed by current ticket.

## 3. Phase 0 — Greenfield project foundation

- [ ] FND-01 Create a new empty local project directory (suggested BalletLab2) and initialize a new Git repository. If the target directory is nonempty or already has a repository, stop and use a separate empty path with user approval; never overwrite it. Do not access or modify the old BalletLab repository.
- [ ] FND-02 Create the minimal new monorepo: backend/, frontend/, shared/fixtures/, docs/, scripts/, .gitignore and README. Record project constraints and initial architecture decision. Set up private local data directory (ignored by Git). No legacy code or data migration. Baselines are fresh implementations and model comparison experiments in this new project.
- [ ] FND-03 Create native local venv, confirm package compatibility, pin working dependency set; establish FastAPI health endpoint and React smoke.
- [ ] FND-04 Add concise CLAUDE.md referencing this plan, .env.example, private-data ignore rules, lint/type checks, pytest, and ADR/experiment templates.

**Gate G0:** independent new Git repository, minimal new application skeleton, documented fresh environment, real backend and frontend smoke checks. Original BalletLab untouched. No cloud infrastructure.

## 4. Phase 1 — Pose Estimation Model Benchmark

- [ ] POS-01 Implement PoseEstimator protocol (estimate/reset/metadata/close), canonical schemas, MediaPipe adapter and one lightweight RTMW whole-body candidate via rtmlib/ONNX Runtime. Verify licenses, checkpoint formats, runtime and actual installation.
- [ ] POS-02 Implement timestamp-aware streaming decoder and skeleton overlay preview. Handle missing points, invalid frames and orientation.
- [ ] POS-03 Create permitted clip manifest: clip ID, dancer pseudonym, recording group, technique if known, view, resolution/duration, source/consent. Keep raw clips private. Include different movement families, fast rotation, slow motion, partial occlusion and feet where possible.
- [ ] POS-04 Benchmark on matched clips: cold/warm p50/p95 latency, actual FPS, peak memory, dropped/invalid frames, shared-joint coverage. Independently annotated joint error if labels exist; otherwise no accuracy claim. Compare extra joints separately.
- [ ] POS-05 Try CoreML provider only if supported; confirm actual execution provider; CPU baseline first. Investigate RTMW3D and ViTPose after two basic candidates work, one model resident at a time. If memory/setup blocks, document and defer rather than force installation.

**Gate G1:** one reliable estimator + second adapter or documented blocker, CLI/overlay, model benchmark and explicit selection for live/offline. More keypoints does not mean better accuracy.

## 5. Phase 2 — Universal General Motion Analysis (A)

- [ ] MOT-01 Normalize named landmarks; maintain body-relative and camera-relative spaces, timestamps, validity masks, model/version metadata. Synthetic tests for zero-length vectors, missing points, aspect ratio and mirror semantics.
- [ ] MOT-02 Implement vector angles, relative joint positions, limb orientations, bilateral differences, actual timestamp-based velocities/accelerations and displacement proxies. Include units and quality.
- [ ] MOT-03 Compare unfiltered/fixed low-pass/One Euro Filter signals. Measure jitter versus lag using synthetic traces and authorized clips. Live must use causal data only.
- [ ] MOT-04 Build generic sliding windows, onset/offset candidates, motion primitives (flexion/extension/rotation proxies/translation/hold/repeat), hysteresis and duration/quality gates. Unknown phases supported. No per-technique hardcoding.
- [ ] MOT-05 Build reusable metric/quality summaries and timestamped evidence display using multiple movement families, including an unregistered motion. Shared fixtures, null when invalid.

**Gate G2:** arbitrary observable motion produces measurable generic features or abstention without requiring technique name. Independently test math and missingness, not just UI. Do not equate observations with correctness.

## 6. Phase 3 — Reference-Based Analysis (B) and first usable MVP

- [ ] REF-01 Register/import authorized reference with optional label, camera context, reference version, asset/source and feature/model config. Recognition examples are distinct from expert-approved reference exemplars.
- [ ] REF-02 Implement full DTW baseline for short multivariate sequences, compare known small alignments, then normalized-time/windowed DTW, score-only rolling memory and bounded backpointers. Handle missing overlap, unreachable endpoints and cell budget.
- [ ] REF-03 Separate aligned similarity, original timing and phase duration. Reject incompatible views/features or insufficient coverage. Return path mapped to original timestamps.
- [ ] REF-04 Introduce SQLite migrations for sessions/attempts, assets, reference versions, analysis runs, metrics/segments/events, jobs as needed. Persist only permitted data; private NPZ for large arrays if opted-in. Transactional commit, run uniqueness and idempotent requests.
- [ ] REF-05 Offline job manager: 202 + ID; queued → processing → terminal; one worker; poll/cancel; reconcile interrupted work on restart only if input still available and authorized. Prevent late result persistence after deletion. Cleanup temporary/staged artifacts. Reuse one result for different reports.
- [ ] REF-06 Local React file upload, reference chooser/import, job status, result timeline, side-by-side playback if permitted; generic textual evidence and retry. No required technique label.

**Gate G3 (first useful product):** compare previously unregistered technique to compatible user reference without changing algorithm code. Correct synthetic DTW tests, measured runtime/memory vs baseline, retention/job/cancel tests. Generic observations, no universal score.

## 7. Phase 4 — Few-Shot Recognition (C)

- [ ] REC-01 Data-driven technique registry (label, alias, family, descriptors, examples, versions). Add new labels via API/CLI and authorized support recordings, not code. Separate label confirmation from technical correctness.
- [ ] REC-02 Nearest-template DTW classifier, top-k and unknown; optional descriptor shortlist for many references when measured necessary.
- [ ] REC-03 Fixed-length handcrafted feature embedding baseline. Try frozen MotionBERT encoder only if native inference/license acceptable; explicitly verify skeleton mapping, normalization, temporal window, pooling and encoder version.
- [ ] REC-04 Prototype classifier: average compatible support embeddings per label; choose distance via validation. Version prototypes and track source examples. A fixed encoder with nearest prototype is the initial baseline, not a claim of episodically trained Prototypical Network.
- [ ] REC-05 Open-set rejection via absolute threshold, margin and quality. Do not call raw distance a probability. Evaluate 1/3/5-shot where sufficient data, compare template vs handcrafted vs optional learned embeddings. Split by recording/dancer, not neighboring frames. Report class-wise metrics, coverage, unknown false accepts and limitations.
- [ ] REC-06 User confirmation/correction stores independent labels and updates prototype when consented. Exclude held-out query/test examples from updates. Remove deleted source contributions.

**Gate G4:** new class registered through data; held-out query classified or honestly rejected; reproducible measured experiment with unknowns. If MotionBERT fails M1, preserve working baseline and report blocker.

## 8. Phase 5 — Zero-Shot Recognition (D), knowledge and fusion

- [ ] ZS-01 Create technique ontology/descriptor registry with public reviewed descriptions, body groups, motion primitives, optional phase order and source versions. Build manually comparable descriptor scoring baseline; clearly label as semantic heuristic, not trained cross-modal model.
- [ ] ZS-02 Pre-register held-out technique classes with zero support clips and candidate descriptions, plus unrelated unknowns. Strict zero-shot evaluation disables reference/support for held-out classes; generalized setting includes seen and unseen labels.
- [ ] ZS-03 Investigate compatible pretrained skeleton-language model or lightweight learned alignment (e.g. Skeleton-Cache). Verify licenses, joint convention, checkpoint, inference resources, class semantic vocabulary and pretraining overlap if known. Never directly compare arbitrary MotionBERT and text embeddings. No large-scale training on M1.
- [ ] ZS-04 Measure semantic baseline and learned model if feasible: top-1/top-k, per-class F1, coverage, unknown false acceptance, time/memory. If not feasible, keep research flag off or present unvalidated candidates explicitly with blocker. No fabricated zero-shot capability.
- [ ] FUS-01 Capability router executes A if quality sufficient, B if compatible reference, C if known examples, D if enabled. User-selected label is context, not verified recognition. B similarity not classification correctness.
- [ ] FUS-02 Compare best single recognizer, rule-based gating and optional weighted fusion only on validation-calibrated comparable scores. Renormalize for available scores; abstain on weak/conflicting evidence. Log provenance/limitations. A observational metrics separate.
- [ ] FUS-03 Apply general segmentation and candidate recognition to performance sequences/windows. Manual annotations separately versioned, unknown segments legal; avoid heavyweight inference on every frame.
- [ ] KNO-01 Store expert-reviewed technique criteria and source references separately from labels/templates. SQL retrieval by technique/phase/metric, optional graph later if useful. Without reviewed criteria output generic measurement and comparison only; no unsupported technical correction.

**Gate G5:** integrated router tests all four paths and unknown/no-reference/no-support conditions. A/B/C usable within stated constraints; D either evaluated and enabled or explicitly experimental/unavailable. Report genuine research failures. Do not block core app on D.

## 9. Phase 6 — Real-time system and feedback

Can start after G2/G3, before G4/G5 research is complete.

- [ ] LIV-01 Browser camera/permission/fallback, worker extracting pose and overlay; bounded pending-frame queue (latest observation wins, release stale frames). WebSocket timestamp/sequence IDs, size/origin validation, reject stale/out-of-order input.
- [ ] LIV-02 Incremental causal features, stateful windows, quality-based abstention; separate live provisional cues from offline results. Track dropped frames and timestamp gaps.
- [ ] LIV-03 Evidence ranking by quality, goal, recurrence, normalized deviation; experimental weights and stable ties. Visual/optional local spoken cues, per-rule/global cooldown, mute, stale cue cancellation, record displayed/started not merely generated. No Gemini every frame.
- [ ] LIV-04 Stop, pause, reload and camera-denial tests; release tracks/resources, no speech after stop, partial attempt explicitly labeled. Heavy offline job must not starve live loop; schedule after live if measured necessary.
- [ ] LIV-05 Post-practice detailed report, evidence intervals, retake, annotations; retained video replay or transient current session only. Compare live/offline output only when version/semantics compatible; measure p95 capture-to-cue, actual FPS, memory, coverage. Initial targets 15 analyzed FPS and 200 ms lightweight cue p95, not guaranteed.

**Gate G6:** live and uploaded routes, cue mute/stop/quality gate, post-practice retry. If too slow, reduce sampling or disable unsupported real-time cues, measure actual performance.

## 10. Phase 7 — Gemini, learning memory and personalization

- [ ] LLM-01 GeminiAdapter protocol; key/model in backend .env; check available model/free quota; bounded timeout/retry/rate; cache by public cue category, locale, prompt/model version. No personal fields in outbound payload or logs.
- [ ] LLM-02 Schema-bounded generic wording templates with permitted placeholders/observation categories, validate format, allowed claims and placeholders; put factual user measurements/evidence/time in local renderer. Fall back to deterministic templates on invalid/timeout/unavailable. Evaluate with synthetic scenarios and human-review clarity/faithfulness; no inventing advice.
- [ ] PER-01 Extend DB to local profile/preferences, delivery history, aggregate sources and versions. Filter compatible metrics by technique/goal/view/estimator/coordinate/version; aggregate per attempt first. Explicit consent and deletion.
- [ ] PER-02 Compute median/MAD, EWMA, recurring observations, sample count and trend. Show direction of changes only; no interpretation as improvement unless metric goal validated; no causal claims.
- [ ] PER-03 Rank goals by recurrence/recency/coverage/preference/goal relevance, cold-start from selected goal; provide evidence IDs, sample count and user override. Local SQL retrieval of relevant history. Clear/recompute aggregates when source data deleted; optional recommendation experiment later.
- [ ] PER-04 Progress Review and Next Focus UI; historical comparisons without raw video; independent raw/derived retention, export/delete/reset, startup cleanup. Preserve version/lineage; no duplicate large artifacts.

**Gate G7:** eligible history and preference change next focus; cold start and deletion tested. Gemini opt-in works with permitted non-personal requests; offline fallback works. Real user data never secretly leaves local machine.

## 11. Phase 8 — Local release and evaluation

- [ ] REL-01 Complete four modes and both capture/upload, reference chooser (including authorized built-ins), optional retention, replay when available, retry and progress. Explain disabled research features.
- [ ] REL-02 Unit, DB/API integration, fault tests and browser E2E: malformed files, invalid points, mixed coordinate spaces, duplicate jobs, crash/restart/cancel/delete, stale result, denied camera, muted audio, Gemini outage.
- [ ] REL-03 Run matched baseline and optimized experiments (below); log actual metrics, configuration and failures. No invented resume numbers.
- [ ] REL-04 Document local installation, source licenses, model downloads, test results, architecture, limitations and demo. Keep synthetic/sanitized fixture/report artifacts reproducible; private data out of public repo.
- [ ] REL-05 Demo unknown technique → generic analysis → register reference → compare → confirm optional predicted label → natural-language feedback → retry → progress/next focus. Demonstrate fallback behavior and genuine experimental status.
- [ ] REL-06 Only then consider auth, PostgreSQL, Redis/Celery, eventual Railway; revalidate pricing, terms and security before deployment.

**Gate G8:** local working app, user control, tests and reproducible measurement. If D remains unvalidated, call it experimental/disabled, not complete. Local release may be v0.x; no claim of production readiness.

## 12. Experiment registry

Every experiment saves run ID, git commit, OS/hardware, model/encoder/config/version, actual provider, input manifest digest, consent, data split, resolution/FPS, warm/cold, sample count, raw aggregate measurements, errors, decision and limitations. Use authorized real clips plus public-safe synthetic fixtures. Never publish private clips.

| ID | Question | Baseline and candidate | Metrics |
|---|---|---|---|
| E01 | Which pose estimator fits M1? | MediaPipe vs RTMW; optional RTMW3D | FPS, p95, RSS, validity, annotated shared-joint error if available |
| E02 | Filtering benefit? | raw/fixed low-pass vs One Euro | jitter, lag, coverage |
| E03 | DTW optimization? | full vs bounded + rolling memory | correct paths, runtime, memory, valid overlap |
| E04 | Few-shot new labels? | templates vs prototypes/optional frozen MotionBERT | 1/3/5 shot, top-k, F1, unknown rejection |
| E05 | Zero-shot unseen labels? | semantic descriptor vs compatible cross-modal model | held-out class metrics, unknown false accepts, cost |
| E06 | Fusion benefit? | best single vs routing/weighted fusion | F1, abstention/coverage, reliability, p95 |
| E07 | Gemini faithfulness? | template vs Gemini wording | human-reviewed groundedness, clarity, calls/latency |
| E08 | Personalization? | goal-only vs history-based rank | evidence consistency, cold-start, preference/reset scenarios |

Split by dancer/recording where possible; explicitly state if only one dancer means same-person exploratory results. For unseen classes separate support/train/validation/test; thresholds tuned on validation not test. If insufficient data, report not evaluable; no population claims. Negative experiment results are legitimate.

## 13. Minimal API and persistence checklist

REST version /api/v1: health/capabilities; POST sessions; sessions/{id}/attempts; attempts/{id}/assets; attempts/{id}/analyze; GET jobs/{id}; POST jobs/{id}/cancel; GET analysis-runs/{id}/result; GET/POST references; POST comparisons; POST recognition/examples; POST attempts/{id}/annotations; POST analysis-runs/{id}/report; GET progress; GET coach/recommendations; delete/export/reset. WS /live/{attempt_id}: versioned START, POSE_FRAME, STOP; quality, phase, metric, cue, error, completion results. Structured errors and idempotency. Implement progressively.

DB entities: local_profile, sessions, attempts, media_assets, techniques, reference_versions, analysis_runs, jobs, segments, metrics, feedback_events, deliveries, reports, recognition_examples, prototypes, annotations, aggregate_records/source links. Introduce only when corresponding feature needs them. Store large arrays privately outside DB if retained, record manifests; SQLite transactions and unique result keys. No persistent result/history when declined; temporary working state is cleaned. WAL optional after measuring; keep write transactions short.

## 14. Execution strategy for Claude Code

Critical path G0 → G1 → G2 → G3 (working user-facing product) → G6 → G7 → G8. G4/G5 follow G3 alongside core work when feasible; do not run simultaneous heavyweight experiments on 8 GB. D is research-gated. Do not stall useful A/B or coaching behind new classifiers.

First sprint: initialize the new repository and empty project skeleton, set up venv and smoke, implement PoseFrame + PoseEstimator + first two adapter attempts, gather authorized test clips, run E01. Next sprint universal geometry/features and arbitrary reference comparison. Sprint labels are scope units, not time estimates.

Read this complete file, create a brand-new project in an empty directory (or use the explicitly designated empty directory). Initialize its own Git history. Do not inspect the old BalletLab code or reuse it. Do not delete or overwrite any existing project. Work one meaningful ticket at a time, run real tests, record evidence, mark only completed requirements, maintain README/ADRs. Ask before paid/download-heavy/licensing-uncertain/destructive/deployment actions or sending personal data, and stop if privacy boundary cannot be maintained. Do not fake tests, metrics or advanced functionality. At each gate report files changed, actual commands/results, decisions, limitations, remaining blockers and next ticket. Treat experimental paths as such.

**Immediate task:** create the new empty project, FND-01 through FND-04, then POS-01; start the actual comparison experiment. No legacy migration, login or deployment. No Plié-only pipeline.

## 15. Technical references

Sources justify tools/research approaches, not Ballet Lab measurements. Verify package compatibility, checkpoint licenses and API terms before installation/use.

- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- [RTMW paper](https://arxiv.org/abs/2407.08634), [rtmlib](https://github.com/Tau-J/rtmlib)
- [ONNX Runtime CoreML provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [DTW user guide](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html), [One Euro Filter](https://github.com/casiez/OneEuroFilter)
- [Prototypical Networks](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf)
- [MotionBERT](https://motionbert.github.io/), [source](https://github.com/Walter0807/MotionBERT)
- [Skeleton-Cache, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/958b631012454391121f96fdc719d034-Abstract-Conference.html)
- [Group-aware cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/), [SQLite WAL](https://sqlite.org/wal.html)
- [Gemini structured outputs](https://ai.google.dev/gemini-api/docs/structured-output), [Gemini terms](https://ai.google.dev/gemini-api/terms), [pricing](https://ai.google.dev/gemini-api/docs/pricing)
