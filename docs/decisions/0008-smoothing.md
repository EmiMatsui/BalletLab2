# 0008: Smoothing

- **Status:** accepted for now. Settings need checking on real dance clips.
- **Date:** 2026-12-26

## Context

Pose jitter makes still limbs appear to move, which mostly affects speeds. Smoothing reduces that but
adds delay. Full results are in [E02](../benchmarks/E02-smoothing.md).

## Results at 30 frames per second with RTMW's jitter

| | False speed of a still leg | Longest delay | Position error, slow lift / fast kick / spin |
|---|---|---|---|
| No smoothing | 5.1 degrees/s | 0 ms | 0.017 / 0.017 / 0.017 |
| Low-pass, 8 Hz | 3.2 degrees/s | 20 ms | 0.046 / 0.182 / 0.128 |
| **One Euro, 0.5 Hz, beta 2** | **0.7 degrees/s** | 23 ms | 0.039 / 0.084 / 0.169 |
| Two-pass, 12 Hz, recorded video only | 2.8 degrees/s | 2 ms | 0.011 / 0.076 / 0.052 |

## Check with the real models

A public test photo slid across the picture. The limbs never moved, so all of this speed is false.
Six joint and limb angles, in degrees per second:

| | Typical | Highest |
|---|---|---|
| MediaPipe, no smoothing | 2.2 | 36.1 |
| MediaPipe, One Euro | 1.8 | 22.1 |
| RTMW, no smoothing | 22.9 | 307.8 |
| RTMW, One Euro | 10.2 | 95.1 |

RTMW improves by about half here, less than in the synthetic test, because the whole body was
traveling. MediaPipe is already steady in video mode and gains little.

## Decision

- **Live speeds and cues:** One Euro with a 0.5 Hz minimum cutoff and beta 2 (`LIVE_SMOOTHING`). It
  had the least false speed within limits set in advance, at 30 and 15 frames per second.
- **Positions, angles and peaks:** no smoothing. While a limb moves, the delay or rounding from every
  filter usually costs more accuracy than the jitter does.
- **Nothing is smoothed automatically.** The caller chooses, and the filter name is stored with every
  result, so smoothed and unsmoothed values cannot be mixed up.
- Smoothing happens before conversion to body space, only uses real frame times, restarts after a gap
  of more than 100 ms, and never fills in missing points.

## Consequences

- The One Euro setting is at the edge of the settings tried for minimum cutoff, so a lower value could
  be better still. Tune it further only with real clips.
- The movements are simple and the jitter is random. Real errors also include sudden jumps, such as
  swapped legs, which these filters do not fix.
- A dancer who travels moves every landmark, so One Euro smooths less even when the limbs are still.
- With real clips, repeat the comparison before relying on these settings.
