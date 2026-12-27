"""Compare smoothing filters on synthetic movement with a known answer (experiment E02).

From the backend directory: python -m motion_engine.benchmark.smoothing
Uses no private data, and gives the same report every time.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from motion_engine.preprocessing.smoothing import Array, Smoothing, low_pass, one_euro, two_pass

# Fixed before looking at any result.
MAX_DELAY_MS: Final = 1000 / 30
MAX_PEAK_LOSS: Final = 0.05

TRIALS: Final = 200
LEG: Final = 1.9
"""Hip to ankle, in torso lengths."""

# Measured on a still pose: standard deviation per axis, in torso lengths.
NOISE: Final = {"RTMW": 0.012, "MediaPipe": 0.005}

RAW: Final = Smoothing("none", lambda positions, times, unit: positions)
CANDIDATES: Final = {
    "Low-pass": [low_pass(cutoff) for cutoff in (1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12)],
    "One Euro": [
        one_euro(cutoff, beta)
        for cutoff in (0.5, 1, 1.5, 2, 3, 4)
        for beta in (0.25, 0.5, 1, 2, 4, 8)
    ],
    "Two-pass (looks ahead)": [two_pass(cutoff) for cutoff in (2, 3, 4, 5, 6, 8, 10, 12)],
}


def _ease(progress: Array) -> Array:
    """Smooth start and stop, from 0 to 1."""
    p = np.clip(progress, 0, 1)
    eased: Array = p**3 * (10 - 15 * p + 6 * p**2)
    return eased


def _ankle(elevation_degrees: Array) -> Array:
    angle = np.radians(elevation_degrees)
    ankle: Array = LEG * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return ankle


def _leg_angle(ankle: Array) -> Array:
    angle: Array = np.degrees(np.arctan2(ankle[..., 1], ankle[..., 0]))
    return angle


def _across(point: Array) -> Array:
    across: Array = point[..., 0]
    return across


@dataclass(frozen=True)
class Movement:
    name: str
    seconds: float
    path: Callable[[Array], Array]
    measure: Callable[[Array], Array]


STILL: Final = Movement("Still", 3, lambda t: _ankle(0.0 * t + 30.0), _leg_angle)
MOVEMENTS: Final = (
    Movement(
        "Slow leg lift (2.5 s)",
        4,
        lambda t: _ankle(-90.0 + 180.0 * _ease((t - 0.5) / 2.5)),
        _leg_angle,
    ),
    Movement(
        "Fast kick (0.3 s up)",
        2,
        lambda t: _ankle(-90.0 + 150.0 * (_ease((t - 0.5) / 0.3) - _ease((t - 0.8) / 0.4))),
        _leg_angle,
    ),
    Movement(
        "Spin (2 turns/s)",
        3,
        lambda t: np.stack([0.8 * np.sin(4 * np.pi * t), np.zeros(t.shape)], axis=1),
        _across,
    ),
)


@dataclass(frozen=True)
class Score:
    false_speed: float
    """Typical speed reported for a leg that is still, in degrees per second."""
    delay_ms: dict[str, float]
    peak_loss: dict[str, float]
    """Share of the movement's range missing at its peak."""
    error: dict[str, float]
    """Typical distance from the true position, in torso lengths."""

    @property
    def acceptable(self) -> bool:
        return (
            max(self.delay_ms.values()) <= MAX_DELAY_MS
            and max(self.peak_loss.values()) <= MAX_PEAK_LOSS
        )


def _delay_ms(times: Array, true: Array, output: Array) -> float:
    """The shift of the true movement that fits the output best."""
    shifts = np.arange(-50, 301, 1.0)
    # Skip the start, where a shifted curve has no earlier value.
    used = times >= 300
    errors = [
        np.square(np.interp(times[used] - shift, times, true) - output[used]).sum()
        for shift in shifts
    ]
    return float(shifts[int(np.argmin(errors))])


def score(smoothing: Smoothing, noise: float, fps: float, seed: int) -> Score:
    generator = np.random.default_rng(seed)

    def run(movement: Movement) -> tuple[Array, Array, Array]:
        times = np.arange(0, movement.seconds, 1 / fps)
        true = movement.path(times)
        # Each trial takes the place of one landmark.
        noisy = true[:, np.newaxis] + generator.normal(0, noise, (len(times), TRIALS, 2))
        return times * 1000, true, smoothing.apply(noisy, times * 1000, 1.0)

    times, _, output = run(STILL)
    angles = STILL.measure(output)
    speeds = (angles[2:] - angles[:-2]) / ((times[2:] - times[:-2]) / 1000)[:, np.newaxis]
    # Skip the first second, while the filters settle.
    false_speed = float(np.median(np.abs(speeds[round(fps) :])))

    delay, loss, error = {}, {}, {}
    for movement in MOVEMENTS:
        times, true, output = run(movement)
        expected = movement.measure(true)
        # Averaging the trials removes the noise and leaves what the filter did to the movement.
        average = movement.measure(output.mean(axis=1))
        delay[movement.name] = _delay_ms(times, expected, average)
        settled = times >= 300
        peak = expected[settled].max()
        loss[movement.name] = float(
            max(0, peak - average[settled].max()) / (peak - expected[settled].min())
        )
        distances = np.linalg.norm(output - true[:, np.newaxis], axis=2)
        error[movement.name] = float(np.sqrt(np.square(distances).mean()))
    return Score(false_speed, delay, loss, error)


def choose(candidates: list[Smoothing], noise: float, fps: float, seed: int) -> Smoothing | None:
    """The candidate with the least false speed among those within both limits."""
    scores = [(score(candidate, noise, fps, seed), candidate) for candidate in candidates]
    passing = [
        (result.false_speed, index) for index, (result, _) in enumerate(scores) if result.acceptable
    ]
    return scores[min(passing)[1]][1] if passing else None


def _row(label: str, smoothing: Smoothing, result: Score) -> str:
    names = [movement.name for movement in MOVEMENTS]
    cells = [
        label,
        smoothing.name,
        f"{result.false_speed:.1f}",
        " / ".join(f"{result.delay_ms[name]:.0f}" for name in names),
        " / ".join(f"{100 * result.peak_loss[name]:.1f}" for name in names),
        " / ".join(f"{result.error[name]:.3f}" for name in names),
        "yes" if result.acceptable else "no",
    ]
    return f"| {' | '.join(cells)} |"


def render_report(tuning_seed: int = 1, test_seed: int = 2) -> str:
    header = (
        "| Method | Setting | False speed, degrees/s | Delay, ms | Peak lost, % "
        "| Error, torso lengths | Within limits |\n|---|---|---|---|---|---|---|"
    )
    movements = "\n".join(
        f"{number}. {movement.name}" for number, movement in enumerate(MOVEMENTS, start=1)
    )
    sections = [
        "# E02: Which smoothing filter?",
        "Generated by `python -m motion_engine.benchmark.smoothing`. The movement is synthetic, "
        "with a known answer and random jitter as large as measured for each model on a still "
        "pose.",
        f"Limits, set in advance: at most {MAX_DELAY_MS:.0f} ms of delay and "
        f"{100 * MAX_PEAK_LOSS:.0f}% of the peak lost in every movement. Within them, the setting "
        "with the least false speed wins. Settings were chosen on one set of random trials and "
        "scored on another.",
        f"Delay, peak and error list three movements, in this order:\n\n{movements}",
    ]
    for model, noise in NOISE.items():
        for fps in (30, 15):
            rows = [_row("None", RAW, score(RAW, noise, fps, test_seed))]
            for method, candidates in CANDIDATES.items():
                chosen = choose(candidates, noise, fps, tuning_seed)
                rows.append(
                    _row(method, chosen, score(chosen, noise, fps, test_seed))
                    if chosen
                    else f"| {method} | no setting stays within the limits | | | | | no |"
                )
            sections += [
                f"## {model} jitter ({noise} torso lengths) at {fps} FPS",
                "\n".join([header, *rows]),
            ]
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    print(render_report(), end="")
