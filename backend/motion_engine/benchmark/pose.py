"""Compare pose estimators on the listed clips (experiment E01).

From the backend directory: python -m motion_engine.benchmark.pose
Results are saved in data/benchmarks, which Git ignores.
"""

import argparse
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np

from motion_engine.benchmark.clips import (
    CLIPS_DIR,
    ClipManifest,
    ManifestError,
    find_gaps,
    find_problems,
    load_manifest,
)
from motion_engine.benchmark.measure import ResultModel, RunResult, landmark_group
from motion_engine.contracts.landmarks import SHARED_BODY_LANDMARKS
from motion_engine.pose.factory import ESTIMATOR_NAMES

BACKEND_DIR: Final = Path(__file__).resolve().parents[2]
RESULTS_DIR: Final = BACKEND_DIR.parent / "data" / "benchmarks"


class Failure(ResultModel):
    estimator: str
    round: int
    message: str


class Environment(ResultModel):
    git_commit: str
    uncommitted_changes: bool
    operating_system: str
    hardware: str
    memory_gb: float
    python: str
    power: str
    load_average_at_start: float


class ClipFacts(ResultModel):
    """Details that are safe to report. File names, techniques and notes are left out."""

    clip_id: str
    dancer: str
    recording_group: str
    view: str
    traits: tuple[str, ...]
    width: int
    height: int
    average_fps: float | None
    duration_ms: float


class Experiment(ResultModel):
    schema_version: Literal["1"] = "1"
    run_id: str
    environment: Environment
    manifest_digest: str
    clips: tuple[ClipFacts, ...]
    coverage_gaps: tuple[str, ...]
    rounds: int
    results: dict[str, tuple[RunResult, ...]]
    failures: tuple[Failure, ...]


def _output_of(*command: str) -> str:
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, cwd=BACKEND_DIR, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def describe_environment() -> Environment:
    power = _output_of("pmset", "-g", "batt").partition("'")[2].partition("'")[0]
    chip = _output_of("sysctl", "-n", "machdep.cpu.brand_string")
    model = _output_of("sysctl", "-n", "hw.model")
    return Environment(
        git_commit=_output_of("git", "rev-parse", "--short", "HEAD") or "unknown",
        uncommitted_changes=bool(_output_of("git", "status", "--porcelain")),
        operating_system=f"macOS {platform.mac_ver()[0]} {platform.machine()}",
        hardware=f"{chip}, {model}",
        memory_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3,
        python=platform.python_version(),
        power=power or "unknown",
        load_average_at_start=round(os.getloadavg()[0], 2),
    )


def run_worker(estimator: str, folder: Path) -> RunResult:
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "result.json"
        done = subprocess.run(
            [sys.executable, "-m", "motion_engine.benchmark.measure", estimator, folder, output],
            cwd=BACKEND_DIR,
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            raise RuntimeError(
                f"exit code {done.returncode}: {lines[-1] if lines else 'no error message'}"
            )
        return RunResult.model_validate_json(output.read_bytes())


def run_experiment(
    folder: Path, manifest: ClipManifest, estimators: tuple[str, ...], rounds: int
) -> Experiment:
    environment = describe_environment()
    run_id = datetime.now(UTC).strftime("E01-%Y%m%dT%H%M%SZ")
    results: dict[str, list[RunResult]] = {name: [] for name in estimators}
    failures = []
    for index in range(rounds):
        # One model at a time. Reversing the order each round stops one model from always
        # running on a cooler machine.
        for name in estimators if index % 2 == 0 else reversed(estimators):
            print(f"Round {index + 1} of {rounds}: {name}", flush=True)
            try:
                results[name].append(run_worker(name, folder))
            except RuntimeError as error:
                failures.append(Failure(estimator=name, round=index + 1, message=str(error)))
    return Experiment(
        run_id=run_id,
        environment=environment,
        manifest_digest=manifest.digest(),
        clips=tuple(
            ClipFacts(
                clip_id=clip.clip_id,
                dancer=clip.dancer,
                recording_group=clip.recording_group,
                view=clip.view,
                traits=clip.traits,
                width=clip.measured.width,
                height=clip.measured.height,
                average_fps=clip.measured.average_fps,
                duration_ms=clip.measured.duration_ms,
            )
            for clip in manifest.clips
        ),
        coverage_gaps=tuple(find_gaps(manifest)),
        rounds=rounds,
        results={name: tuple(runs) for name, runs in results.items()},
        failures=tuple(failures),
    )


# Report


def _table(header: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    lines = [header, tuple("---" for _ in header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _span(values: list[float]) -> str:
    low, high = f"{min(values):.0f}", f"{max(values):.0f}"
    return low if low == high else f"{low} to {high}"


def _percentile(values: list[float], percentile: int) -> str:
    return f"{np.percentile(values, percentile):.1f}"


def warm_latencies(run: RunResult) -> list[float]:
    """Every frame except the first after loading, which is reported as the cold start."""
    return [value for clip in run.clips for value in clip.latencies_ms][1:]


def coverage(run: RunResult, group: str, clip_id: str | None = None) -> float | None:
    """Percentage of possible landmark positions found, counting frames without a person."""
    found = possible = 0
    for clip in run.clips:
        if clip_id in (None, clip.clip_id):
            counts = [
                n for name, n in clip.valid_landmarks.items() if landmark_group(name) == group
            ]
            found += sum(counts)
            possible += len(counts) * clip.frames
    return 100 * found / possible if possible else None


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}%"


def render_report(experiment: Experiment) -> str:
    env = experiment.environment
    completed = {name: runs for name, runs in experiment.results.items() if runs}
    speed, found, per_clip, weakest = [], [], [], []
    for name, runs in completed.items():
        warm = [value for run in runs for value in warm_latencies(run)]
        medians = [float(np.median(values)) for run in runs if (values := warm_latencies(run))]
        frames = sum(clip.frames for run in runs for clip in run.clips)
        elapsed = sum(clip.elapsed_ms for run in runs for clip in run.clips)
        speed.append(
            (
                name,
                _percentile(warm, 50) if warm else "-",
                _percentile(warm, 95) if warm else "-",
                _span(medians) if medians else "-",
                f"{frames / elapsed * 1000:.1f}",
                _span([run.load_ms for run in runs]),
                _span([run.clips[0].latencies_ms[0] for run in runs]),
                _span([run.peak_memory_mb for run in runs]),
            )
        )
        # Coverage does not depend on timing, so one round is enough.
        run = runs[0]
        total = sum(clip.frames for clip in run.clips)
        lost = sum(clip.frames_without_person for clip in run.clips)
        damaged = sum(clip.damaged_frames for clip in run.clips)
        groups = ("shared body", "toes", "hands", "face")
        found.append(
            (
                name,
                str(total),
                str(damaged),
                f"{lost} ({100 * lost / total:.1f}%)",
                *(_percent(coverage(run, group)) for group in groups),
            )
        )
        for clip in run.clips:
            values = [
                v
                for r in runs
                for c in r.clips
                if c.clip_id == clip.clip_id
                for v in c.latencies_ms
            ]
            per_clip.append(
                (
                    clip.clip_id,
                    name,
                    str(clip.frames),
                    str(clip.frames_without_person),
                    _percent(coverage(run, "shared body", clip.clip_id)),
                    _percentile(values, 50),
                    _percentile(values, 95),
                )
            )
        rates = {
            landmark: 100 * sum(clip.valid_landmarks[landmark] for clip in run.clips) / total
            for landmark in SHARED_BODY_LANDMARKS
        }
        lowest = sorted(rates.items(), key=lambda item: item[1])[:5]
        weakest.append((name, ", ".join(f"{n} {rate:.0f}%" for n, rate in lowest)))

    clips = [
        (
            clip.clip_id,
            clip.dancer,
            clip.recording_group,
            clip.view,
            ", ".join(clip.traits) or "-",
            f"{clip.width}x{clip.height}",
            f"{clip.average_fps:.1f}" if clip.average_fps else "-",
            f"{clip.duration_ms / 1000:.1f}",
        )
        for clip in experiment.clips
    ]
    models = [
        (
            name,
            runs[0].estimator.version,
            runs[0].estimator.model,
            runs[0].estimator.execution_provider,
        )
        for name, runs in completed.items()
    ]
    failures = [f"- {f.estimator}, round {f.round}: {f.message}" for f in experiment.failures]
    gaps = [f"- Clip set: {gap}." for gap in experiment.coverage_gaps]
    changes = " with uncommitted changes" if env.uncommitted_changes else ""
    sections = [
        "# E01: Which pose estimator fits this Mac?",
        f"- **Run ID:** {experiment.run_id}\n"
        f"- **Git commit:** {env.git_commit}{changes}\n"
        "- **Decision:** pending",
        "## Setup",
        f"- {env.hardware}, {env.memory_gb:.0f} GB, {env.operating_system}, Python {env.python}\n"
        f"- Power: {env.power}. Load average at start: {env.load_average_at_start}\n"
        f"- Rounds: {experiment.rounds}, each model alone in a new process, order reversed each "
        f"round\n- Clip manifest digest: `{experiment.manifest_digest}`",
        _table(("Estimator", "Version", "Model", "Runs on"), models),
        _table(("Clip", "Dancer", "Group", "View", "Traits", "Size", "FPS", "Seconds"), clips),
        "## Speed and memory",
        _table(
            (
                "Estimator",
                "Median ms",
                "95th percentile ms",
                "Median per round",
                "FPS with video reading",
                "Load ms",
                "First frame ms",
                "Peak memory MB",
            ),
            speed,
        ),
        "Times cover one frame inside the estimator, without video reading. They leave out the "
        "first frame after loading, which has its own column.",
        "## Landmarks found",
        _table(
            (
                "Estimator",
                "Frames",
                "Damaged frames",
                "No person found",
                "Shared body",
                "Toes",
                "Hands",
                "Face",
            ),
            found,
        ),
        "Only the shared body column is comparable, because the models define the other points "
        "differently.",
        _table(("Estimator", "Shared body points found least often"), weakest),
        "## By clip",
        _table(
            ("Clip", "Estimator", "Frames", "No person", "Shared body", "Median ms", "95th ms"),
            sorted(per_clip),
        ),
        "## Errors and limitations",
        "\n".join(
            [
                *(failures or ["- No failed runs."]),
                "- **This does not measure accuracy.** No joints were marked by hand. A point "
                "counts as found when the model is confident, even if it is in the wrong place.",
                "- Each model has its own confidence scale and cutoff, so coverage depends partly "
                "on those untuned cutoffs.",
                "- Peak memory includes Python, video reading and libraries.",
                *gaps,
            ]
        ),
    ]
    return "\n\n".join(sections) + "\n"


def main(
    arguments: list[str] | None = None, *, folder: Path = CLIPS_DIR, results: Path = RESULTS_DIR
) -> int:
    parser = argparse.ArgumentParser(description="Compare pose estimators on the listed clips.")
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 11), metavar="1-10")
    parser.add_argument("--estimator", action="append", choices=ESTIMATOR_NAMES)
    args = parser.parse_args(arguments)
    estimators = tuple(dict.fromkeys(args.estimator or ESTIMATOR_NAMES))

    try:
        manifest = load_manifest(folder)
        if not manifest.clips:
            raise ManifestError("no clips are listed; see 'List clips' in the README")
        if problems := find_problems(folder, manifest):
            raise ManifestError("fix the clip list first:\n  " + "\n  ".join(problems))
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    experiment = run_experiment(folder, manifest, estimators, args.rounds)
    output = results / experiment.run_id
    output.mkdir(parents=True)
    (output / "results.json").write_text(experiment.model_dump_json(indent=2), encoding="utf-8")
    report = render_report(experiment)
    (output / "report.md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nSaved in {output}")
    return 1 if experiment.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
