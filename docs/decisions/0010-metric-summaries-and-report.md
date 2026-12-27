# 0010: Metric summaries and the motion report

- **Status:** accepted for now. Limits need checking on real dance clips.
- **Date:** 2026-12-26

## Decision

Every summary number is a `MetricResult`: a value or nothing, its unit, interval, share of frames
measured, reliability, reasons, and the versions behind it. The same code runs for every movement and
never receives a movement name.

| Rule | Value |
|---|---|
| No number | Under 50% of frames measured, or fewer than 3 values |
| Limited | Under 90% measured, a gap over 100 ms, or toe points of RTMW |
| Lowest and highest | Middle one of each three neighboring frames, so one misplaced frame is not a peak |
| Fastest change | Slope of a line fitted over 200 ms, as in decision 0009. Very short peaks look slower |
| Wobble in still parts | Width of the middle 90% of values. Includes the jitter of the pose model |

Reliability says how much was measured, not how accurate the pose model is.

**The report is one HTML file in `data/reports/`**, made by `python -m motion_engine.report`. It loads
nothing from the internet, and its security policy blocks attempts to. It links to the video instead
of copying it. The web app gets its own results page in REF-06 and can use the same data.

## Tests

`shared/fixtures/motions.json` holds seven synthetic movements with answers worked out by hand: bending,
one leg rising, arms, travel, turning, an unnamed mix, and one with hidden limbs. All seven give the
expected values, times, repetitions and missing results at 15, 30 and 60 frames per second, and at 30
with 1 pixel of jitter on a torso of 200 pixels, with wider tolerances. The math is tested without the
page.

A five-minute recording at 30 frames per second needed up to 0.8 GB of memory without the pose model,
and 2 seconds of analysis after pose estimation.

## Consequences

- Two misplaced frames in a row can still become a peak.
- Gentle movements are found late and end early. A 2-second drift was found 0.27 seconds late.
- The whole-body row includes the ankles, so the uncertain toes of RTMW can make a still dancer look as
  if something moves. Check which row moved.
- The synthetic figures are flat and simple. They prove the math, not the results on dancers.
