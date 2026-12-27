"""Draw a pose on its image. Invalid points are never drawn or connected."""

from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.landmarks import SHARED_BODY_LANDMARKS, LandmarkConvention
from motion_engine.contracts.pose import CoordinateSpace, PoseFrame

# RGB. Blue and orange stay distinguishable with common color vision deficiencies.
LEFT_COLOR: Final = (255, 140, 0)
RIGHT_COLOR: Final = (0, 150, 255)
CENTER_COLOR: Final = (255, 255, 255)

_BODY: Final = (
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    *(
        (f"{side}_{start}", f"{side}_{end}")
        for side in ("left", "right")
        for start, end in (
            ("shoulder", "elbow"),
            ("elbow", "wrist"),
            ("shoulder", "hip"),
            ("hip", "knee"),
            ("knee", "ankle"),
            ("ankle", "heel"),
        )
    ),
)


def _both_sides(*edges: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple((f"{side}_{a}", f"{side}_{b}") for side in ("left", "right") for a, b in edges)


_FINGER_NAMES: Final = ("thumb", "forefinger", "middle_finger", "ring_finger", "pinky_finger")

SKELETON_EDGES: Final[dict[LandmarkConvention, tuple[tuple[str, str], ...]]] = {
    LandmarkConvention.MEDIAPIPE_POSE_33: (
        *_BODY,
        *_both_sides(
            ("heel", "foot_index"), ("wrist", "thumb"), ("wrist", "index"), ("wrist", "pinky")
        ),
    ),
    LandmarkConvention.COCO_WHOLEBODY_133: (
        *_BODY,
        *_both_sides(
            ("heel", "big_toe"),
            ("heel", "small_toe"),
            *(("hand_root", f"{finger}_1") for finger in _FINGER_NAMES),
            *((f"{f}_{joint}", f"{f}_{joint + 1}") for f in _FINGER_NAMES for joint in (1, 2, 3)),
        ),
    ),
}


def _color(name: str) -> tuple[int, int, int]:
    if name.startswith("left_"):
        return LEFT_COLOR
    if name.startswith("right_"):
        return RIGHT_COLOR
    return CENTER_COLOR


def missing_body_landmarks(pose: PoseFrame) -> list[str]:
    """Shared body landmarks with no usable position in this frame."""
    points = pose.landmarks.get(CoordinateSpace.IMAGE_PIXELS, {})
    return [n for n in SHARED_BODY_LANDMARKS if n not in points or not points[n].valid]


def draw_pose(rgb: NDArray[np.uint8], pose: PoseFrame) -> NDArray[np.uint8]:
    """Return a copy of the image with the skeleton and a status line.

    The image may be a resized version of the one the pose was estimated from.
    """
    canvas = np.ascontiguousarray(rgb).copy()
    height, width = canvas.shape[:2]
    scale_x, scale_y = width / pose.image.width, height / pose.image.height
    size = max(1, round(min(width, height) / 240))

    positions = {
        name: (round(point.x * scale_x), round(point.y * scale_y))
        for name, point in pose.landmarks.get(CoordinateSpace.IMAGE_PIXELS, {}).items()
        if point.valid and point.x is not None and point.y is not None
    }
    for start, end in SKELETON_EDGES[pose.estimator.convention]:
        if start in positions and end in positions:
            same_side = _color(start) == _color(end)
            color = _color(start) if same_side else CENTER_COLOR
            cv2.line(canvas, positions[start], positions[end], color, size, cv2.LINE_AA)
    for name, position in positions.items():
        detail = name.startswith("face_") or name[-1].isdigit()
        cv2.circle(canvas, position, size if detail else size * 2, _color(name), -1, cv2.LINE_AA)

    if not pose.person_detected:
        status = "no person detected"
    elif missing := missing_body_landmarks(pose):
        status = f"{len(missing)} of {len(SHARED_BODY_LANDMARKS)} body points missing"
    else:
        status = "all body points found"
    text = f"{pose.timestamp_ms / 1000:.2f} s  {status}"
    # At the top, so that it does not cover the feet.
    font_scale, origin = min(width, height) / 900 + 0.2, (size * 4, size * 12)
    for color, thickness in (((0, 0, 0), size + 3), ((255, 255, 255), size)):
        cv2.putText(
            canvas,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return canvas
