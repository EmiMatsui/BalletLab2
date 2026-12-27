# 0006: Pose normalization

- **Status:** accepted
- **Date:** 2026-12-26

## Context

Motion analysis (MOT-02 onward) needs positions that can be compared between recordings, without
hiding missing data or mixing up what is relative to the camera and what is relative to the body.

## Decision

| Space | Origin | Unit | Use |
|---|---|---|---|
| `camera_2d` | Center of the picture | Image height, on both axes | Travel across the picture |
| `model_3d` | Hips, set by the model | Meters, estimated | Input for `body_3d` |
| `body_2d`, `body_3d` | Mid-hips | Torso length | Shape of the pose |

- **Same directions everywhere:** x right, y up, and in 3D z toward the camera.
- **One divisor for both image axes.** MediaPipe divides x by the width and y by the height, which
  distorts every angle unless the picture is square.
- **One torso length per recording, the median.** A torso looks shorter when it leans toward or away
  from the camera, so scaling each frame separately would make the legs seem to grow in a forward
  bend.
- **Mirror views are undone:** x is flipped and left and right names are swapped. Both are needed,
  because a model names the sides as they appear in the picture.
- **Missing stays missing.** Invalid points are NaN. A frame without both hips has no body-space
  values. Without any usable torso, no frame has. Nothing is filled in or held over.
- Arrays carry timestamps, frame IDs, estimator details and a normalization version.

## Consequences

- Body space does not turn with the dancer. The same pose facing another way gives other values, so
  comparisons need similar camera views.
- If the dancer moves much closer to or farther from the camera, one torso length does not fit the
  whole recording.
- A recording that mostly shows a leaning torso gives a torso length that is too short.
- The 3D values are a model's guess, not measured depth.
- Live use cannot know the median in advance. It can pass a torso length measured during setup.
