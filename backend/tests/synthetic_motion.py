"""Turn the shared synthetic motions into pose sequences. The format is in shared/fixtures."""

import json
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import (
    CoordinateSpace,
    EstimatorMetadata,
    ImageInfo,
    Landmark,
    PoseFrame,
    PoseSequence,
)

Array = NDArray[np.float64]
Motion = dict[str, Any]

FIXTURES: Final = Path(__file__).resolve().parents[2] / "shared" / "fixtures" / "motions.json"
MOTIONS: Final[dict[str, Motion]] = {
    motion["id"]: motion for motion in json.loads(FIXTURES.read_text())["motions"]
}

_TORSO_PIXELS: Final = 200
_IMAGE: Final = ImageInfo(width=1600, height=1000)
_CONVENTION: Final = LandmarkConvention.MEDIAPIPE_POSE_33
_ESTIMATOR: Final = EstimatorMetadata(
    name="synthetic", version="1", model="stick", convention=_CONVENTION, execution_provider="cpu"
)


def _channel(points: list[list[float]], times: Array) -> Array:
    """Smooth movement through the points, at rest at each of them."""
    result = np.full(times.shape, float(points[0][1]))
    for (t0, v0), (t1, v1) in zip(points, points[1:], strict=False):
        p = np.clip((times - t0) / (t1 - t0), 0, 1)
        result += (v1 - v0) * p**3 * (10 - 15 * p + 6 * p**2)
    return result


def _limb(start: Array, side: int, degrees: Array, length: float) -> Array:
    """The far end of a limb that points `degrees` away from straight down, to its own side."""
    angle = np.radians(degrees)
    end: Array = start + length * np.column_stack([side * np.sin(angle), -np.cos(angle)])
    return end


def _positions(channels: dict[str, list[list[float]]], times: Array) -> dict[str, Array]:
    """Landmarks in torso lengths, y up, with the hips at the origin height."""

    def value(name: str, default: float) -> Array:
        return _channel(channels.get(name, [[0, default]]), times)

    middle = np.column_stack([value("hips_x", 0), np.zeros(times.shape)])
    facing = value("facing", 1)
    sideways = np.column_stack([facing, np.zeros(times.shape)])
    points = {"nose": middle + [0, 1.35]}
    # A dancer who faces the camera has their left side on the right of the picture.
    for name, side in (("left", 1), ("right", -1)):
        shoulder = middle + [0, 1] + side * 0.25 * sideways
        hip = middle + side * 0.15 * sideways
        arm, leg = value(f"{name}_arm", 15), value(f"{name}_leg", 0)
        bend = 180 - value(f"{name}_knee", 180)
        elbow = _limb(shoulder, side, arm, 0.6)
        knee = _limb(hip, side, leg + bend / 2, 0.8)
        ankle = _limb(knee, side, leg - bend / 2, 0.8)
        points |= {
            f"{name}_shoulder": shoulder,
            f"{name}_elbow": elbow,
            f"{name}_wrist": _limb(elbow, side, arm + 180 - value(f"{name}_elbow", 180), 0.5),
            f"{name}_hip": hip,
            f"{name}_knee": knee,
            f"{name}_ankle": ankle,
            f"{name}_heel": ankle + [0, -0.1],
            f"{name}_foot_index": ankle + [side * 0.2, -0.1],
        }
    return points


def pose_sequence(
    motion: Motion, *, fps: float = 30, jitter_pixels: float = 0, seed: int = 0
) -> PoseSequence:
    times = np.arange(0, motion["seconds"] + 1e-9, 1 / fps)
    points = _positions(motion["channels"], times)
    noise = np.random.default_rng(seed)
    pixels = {
        name: values * [_TORSO_PIXELS, -_TORSO_PIXELS]
        + [_IMAGE.width / 2, _IMAGE.height / 2]
        + noise.normal(0, jitter_pixels, values.shape)
        for name, values in points.items()
    }
    frames = []
    for index, time in enumerate(times):
        hidden: set[str] = set()
        for part in motion.get("hidden", []):
            if part["from"] <= time <= part["to"]:
                everything = part["landmarks"] == "all"
                hidden.update(LANDMARK_NAMES[_CONVENTION] if everything else part["landmarks"])
        visible = {
            name: Landmark(x=values[index, 0], y=values[index, 1], valid=True)
            for name, values in pixels.items()
            if name not in hidden
        }
        frames.append(
            PoseFrame(
                frame_id=index,
                timestamp_ms=time * 1000,
                image=_IMAGE,
                estimator=_ESTIMATOR,
                person_detected=bool(visible),
                landmarks={CoordinateSpace.IMAGE_PIXELS: visible} if visible else {},
            )
        )
    return PoseSequence(source_fps=fps, sampling_policy="every_frame", frames=tuple(frames))
