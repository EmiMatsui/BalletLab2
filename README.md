# Ballet Lab 2.0

A local, single-user web app for analyzing ballet movement from video.

**Status: Phase 3 (comparison with a reference) in progress. Phases 1 and 2 are built, but still need
real dance clips.** The web app only shows whether the backend is
connected. From the command line, you can draw the skeleton found by MediaPipe or RTMW on a video, and create a
report of what moved and when, and store reference performances and
compare a video with one. Motion analysis has not been tested on real dance clips. See the
[implementation plan](docs/BalletLab_2.0_Local_First_Implementation_Plan.md).

## Requirements

- macOS on Apple silicon
- Conda
- Node.js 22.12 or later in the 22 series, 24, or 26 and later

## Setup

From the repository root:

    conda env create -f environment.yml    # first time
    conda env update -f environment.yml    # if the balletlab environment already exists
    (cd frontend && npm ci)

Download the pose models (about 90 MB, saved in `models/`):

    conda activate balletlab
    cd backend && python -m motion_engine.pose.models

`pip check` reports that MediaPipe is not supported on this platform. This is expected; see
[decision 0002](docs/decisions/0002-pose-estimator-candidates.md), which also covers model licenses.

No `.env` file is needed. To change ports, copy `.env.example` to `.env` and edit it.

## Run

Terminal 1, the API:

    conda activate balletlab
    cd backend
    python -m app

Terminal 2, the web app:

    cd frontend
    npm run dev

Open http://127.0.0.1:5183. The page should say "Backend connected". API documentation is at
http://127.0.0.1:8010/docs. Press Ctrl+C in each terminal to stop.

If a port is already in use, set a different one in `.env` and restart both servers.

## Preview a skeleton on a video

    conda activate balletlab
    cd backend
    python -m motion_engine.pose.preview ../data/clip.mp4
    python -m motion_engine.pose.preview ../data/clip.mp4 --estimator rtmw-coreml

The result is saved in `data/previews/`, which Git ignores. The dancer's left side is orange and the
right side is blue. Points the model could not find are left out. `rtmw-coreml` runs
RTMW on the GPU, and `rtmw` runs it more slowly on the CPU. Add `--mirrored` if the video is a mirror
view, or `--help` for all options.

## Report what moved in a video

    conda activate balletlab
    cd backend
    python -m motion_engine.report ../data/clip.mp4
    open ../data/reports/

The report is a page that works offline. It shows when each part moved or stayed still, angles over
time, lowest and highest values, and how much of each measurement was visible. Click a chart or a time
to go to that moment in the video. The page links to the video, so keep the video where it is. Some
formats play in Safari but not in Chrome.

The report describes movement in the picture. It does not name steps or judge technique. It is private:
keep it in `data/reports/`, which Git ignores. The options are the same as for the preview. Expect to
need up to about 150 MB of memory per minute of video, on top of the pose model.

## Store a reference performance

A reference is a performance to compare others with, such as a teacher's demonstration or your own
earlier attempt:

    conda activate balletlab
    cd backend
    python -m motion_engine.references add ../data/turn.mp4 --view front --camera fixed \
        --label "Slow turn" --source own_recording --i-have-permission
    python -m motion_engine.references list

The label is optional. Add `--expert-approved-by "my teacher"` if someone qualified agreed that it is a
good example. Use `update ref-001 VIDEO` to add a newer recording and `remove ref-001` to delete the
reference and its poses. The poses are saved in `data/references/`, which Git ignores. Videos are never
copied, changed or deleted.

## Compare a video with a reference

    conda activate balletlab
    cd backend
    python -m motion_engine.comparison ref-001 ../data/attempt.mp4 --view front --camera fixed

This prints three separate things: how the angles differ at matched moments, when things happen, and how
long each movement lasts. Times refer to the original videos. Standing still before and after the
movement is left out.

Film both from the same side, with the whole body visible. The app refuses to compare different camera
views or pose models, or recordings that hide too much. It does not give a score, and a difference is not
a mistake. Nothing is saved.

## List clips for the benchmark

Put videos you have permission to use in `data/clips/`, then describe each one:

    conda activate balletlab
    cd backend
    python -m motion_engine.benchmark.clips add ../data/clips/turn.mp4 \
        --dancer dancer-01 --group session-01 --family turns --view front \
        --trait fast_rotation --trait feet_visible \
        --source own_recording --i-have-permission
    python -m motion_engine.benchmark.clips check

Use the same `--group` for clips from one recording session. `check` verifies the files and shows
what is still missing. The videos and the list stay on this machine.

## Compare the pose models

After listing clips, close other heavy apps, plug in the Mac, and run:

    conda activate balletlab
    cd backend
    python -m motion_engine.benchmark.pose

This runs MediaPipe and both versions of RTMW on every clip, three rounds each, and saves a report in
`data/benchmarks/`. It measures speed, memory and how often points are found, not accuracy. See
[experiment E01](docs/experiments/E01-pose-estimators.md).

## Test

    conda activate balletlab
    ./scripts/check.sh

This runs Ruff, mypy, pytest, oxlint, Vitest, the TypeScript check and a production build. Tests that
need the pose models are skipped if the models are not downloaded.

## Layout

| Path | Contents |
|---|---|
| `backend/app/` | FastAPI application |
| `backend/motion_engine/` | Pose estimation, motion measurements, segmentation, reports, references and comparison |
| `backend/tests/` | Backend tests |
| `frontend/` | React, TypeScript and Vite application |
| `shared/fixtures/` | Synthetic or cleared test data |
| `scripts/` | Development scripts |
| `docs/` | Plan, decisions, experiments and benchmarks |
| `models/` | Downloaded model files, ignored by Git |
| `data/` | Private local data, ignored by Git |

## Privacy

Both servers listen only on 127.0.0.1. Git ignores `data/`, `.env`, video files and model weights.
