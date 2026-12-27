# 0007: General motion features

- **Status:** accepted
- **Date:** 2026-12-26

## Decision

`general_features` measures any movement, whether or not its name is known. Each result is a
`FeatureSeries` with its unit, coordinate space, timestamps, estimator, version and coverage.

| Feature | Unit | Meaning |
|---|---|---|
| Joint angles | degrees | 180 is straight, 0 fully folded |
| Limb elevation | degrees | 90 straight up, 0 level, -90 straight down |
| Limb direction | degrees | Direction in the picture. It wraps around at 180 |
| Position from the hip | torso lengths | Wrists and ankles |
| Left minus right | degrees | A difference, not a fault. Many positions are uneven on purpose |
| Speed and acceleration | per second | From the real time between frames |
| Hip displacement | torso lengths | Travel across and up the picture since the first visible frame |

- **Speeds never bridge gaps.** They are missing next to a missing value, at both ends, and across
  pauses longer than 100 ms.
- **Uneven timing is handled exactly** for steady acceleration, by weighting the two neighboring
  steps.
- **Very short limbs give no angle.** Below 0.1 torso lengths, a limb points almost straight at the
  camera or was misplaced, so its direction would be mostly noise.
- **Ankle angles name the toe point used**, because MediaPipe and RTMW mark different points.

## Check against known motion

A public test photo slid across the picture for 1.6 seconds, with 10 empty frames. The limbs never
moved, so any limb speed is false.

| | MediaPipe | RTMW (Core ML) |
|---|---|---|
| True and measured travel, torso lengths | 1.920 and 1.895 | 1.880 and 1.869 |
| Largest travel error, torso lengths | 0.043 | 0.022 |
| Spread of six still angles (standard deviation) | 0.3 to 0.6 degrees | 0.9 to 2.6 degrees |
| Typical false speed of those angles | 1 to 6 degrees/s | 16 to 51 degrees/s |
| Largest false speed | 36 degrees/s | 308 degrees/s |

The adapter runs MediaPipe in video mode, which tracks between frames, while RTMW treats every frame
separately. That probably explains the difference. Steadier is not the same as more accurate, and
tracking may lag behind fast movement. MOT-03 has to measure both.

## Consequences

- 2D angles are angles in the picture. They match the real joint only when the limb moves in the
  plane of the picture. Turnout cannot be read from them.
- Elevation assumes a level camera.
- Speeds use the next frame, so they suit recorded video. Live use needs a version that only looks
  back.
- Speed and especially acceleration amplify jitter. Smoothing is MOT-03.
- The 0.1 and 100 ms limits are starting values, not tuned.
- These features describe movement. None of them says whether it is correct.
