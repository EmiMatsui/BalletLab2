# Ballet Lab 2.0

Local, single-user ballet motion analysis app. The authoritative specification is
[docs/BalletLab_2.0_Local_First_Implementation_Plan.md](docs/BalletLab_2.0_Local_First_Implementation_Plan.md).
Read the relevant phase before starting a ticket. Current status is in README.md.

## Working rules

- Work on one ticket at a time, only in the phase the user asked for. Stop at each gate and report.
- Greenfield: never access, copy from or modify the old BalletLab repository.
- Create modules, dependencies and database tables only when the current ticket needs them.
- Run real tests. Never invent results, metrics or capabilities; record failures and blockers.
- Ask before paid services, large downloads, uncertain licenses, destructive actions, deployment,
  or sending personal data anywhere.
- Record significant decisions in docs/decisions and experiments in docs/experiments, using the
  templates there.

## Environment

- MacBook Air M1, 8 GB RAM. Native arm64 only. One heavy process and one loaded model at a time.
- Use the Conda environment `balletlab` (Python 3.11), not the venv the plan mentions and not the
  similarly named `ballet_lab`. Pin direct Python dependencies in environment.yml and refresh
  backend/constraints.txt.
- Do not upgrade MediaPipe past 0.10.21: later versions send usage metrics to Google (decision 0002).
- Backend port 8010, frontend port 5183. If a port is busy, do not stop someone else's process.

## Commands

    conda activate balletlab
    ./scripts/check.sh                 # all lint, type, test and build checks
    cd backend && python -m app        # API
    cd backend && python -m pytest     # backend tests
    cd frontend && npm run dev         # web app
    cd frontend && npm test            # frontend tests

## Architecture

- `backend/app`: FastAPI. Routes in `api/`, Pydantic models in `schemas/`, all under `/api/v1`.
- `backend/motion_engine`: motion analysis, independent of the web API. Pose data types are in
  `contracts/`, estimators in `pose/`. Estimators read local model files and never download.
- Measure motion from `preprocessing/normalize.py` arrays, not raw landmarks. Positions there have y
  up, true left and right even for mirror views, and NaN where a landmark is missing.
- Summaries use `MetricResult`: a missing value is None with a reason. Test new measurements against
  the known answers in `shared/fixtures/motions.json`.
- `motion_engine/references` stores reference performances in `data/references/`: raw estimator output,
  never features. A reference is not a recognition example and not proof of correct technique.
- `motion_engine/alignment/dtw.py` lines up two performances. Change its rules only together with
  `baseline.py`, the plain version that the tests compare it with.
- `motion_engine/comparison` matches moments by the pattern of movement, never by raw angles, and measures
  differences in degrees. Keep shape, timing and duration separate.
- `frontend/src`: React and TypeScript. UI in `features/`, API calls in `services/`.
- The browser calls `/api` on its own origin and Vite proxies it. Do not add permissive CORS.
- The API binds to 127.0.0.1 only. Validate origins on WebSockets and limit upload sizes when added.

## Domain rules

- One universal motion engine. No per-technique algorithms or hardcoded ballet steps.
- Recognition, reference similarity and technique correctness are three different things.
- UNKNOWN is a valid label. Missing or invalid data stays null; never fill it in silently.
- Map landmarks by name and model convention, never by shared index across models.
- Keep 2D, model-estimated 3D, camera-relative and body-relative data distinct.
- Compare only compatible model, coordinate and feature versions.
- Raw distances are not probabilities. No universal score, medical judgment, or force or true
  center-of-mass claim from monocular video.

## Privacy

- Videos, landmarks, metrics, history and IDs stay on this machine. Private files go in `data/`.
- Benchmark clips are listed in `data/clips/manifest.json`. Reports use clip IDs only, never file
  names, techniques or notes from that list.
- Never commit private media or secrets. `shared/fixtures/` is for synthetic or cleared data only.
- Gemini (Phase 7) may receive only generic, non-personal wording requests, and the app must work
  without it.
