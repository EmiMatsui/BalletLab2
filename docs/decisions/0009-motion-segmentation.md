# 0009: Motion segmentation

- **Status:** accepted for now. Thresholds need checking on real dance clips.
- **Date:** 2026-12-26

## Decision

Each measurement is split into parts by the same rules for every joint and movement. No ballet step is
named anywhere in the code.

| Label | From |
|---|---|
| Flexion, extension | A joint angle getting smaller or larger in the picture |
| Raising, lowering | Elevation of the whole leg or the upper arm |
| Translation | Hips moving across or up and down the picture |
| Turning | Distance between the shoulders in the picture swinging. A sign of a turn, without direction |
| Hold | No movement for at least 300 ms |
| Unknown | Always with a reason: missing, too short, or slow change |

- **Speed is the slope of a line fitted over 200 ms**, not the difference between two frames. This
  resists jitter without adding delay, but it looks ahead, so live use needs another version.
- **Movement starts at one speed and ends at a lower one**, so labels do not flicker. For angles these
  are 30 and 12 degrees per second, and the total change must reach 10 degrees.
- **Gaps up to 100 ms** do not split a part, but lower its coverage. Longer gaps are unknown.
- **Repetitions** are at least three movements in the same direction with similar size and timing.
- **Whole-body phases** are moving, hold or unknown. Their edges are the candidate starts and ends.
- `sliding_windows` gives windows of equal time for later summaries and comparisons.

## Results

Synthetic knee bend and fast stretch (0.35 s), 300 trials per row, with random jitter. The larger
jitter is the most measured for a still RTMW angle. Errors are the middle 90% of trials.

| Frame rate | Jitter | Named correctly | False movements in 50 still minutes | Start error | End error |
|---|---|---|---|---|---|
| 30 | 0.5 degrees | 100% | 0 | -33 to 100 ms | -100 to 17 ms |
| 30 | 2.6 degrees | 100% | 0 | -167 to 102 ms | -133 to 167 ms |
| 15 | 0.5 degrees | 100% | 0 | 0 to 133 ms | -133 to -17 ms |
| 15 | 2.6 degrees | 100% | 0 | -67 to 200 ms | -200 to 117 ms |

On the public test photo sliding across the picture, both models gave the right result for travel and
for the empty frames. The still limbs gave no false movement with MediaPipe and two with RTMW, both
ankle angles that use its toe points.

## Consequences

- Starts and ends are candidates, accurate to about 0.1 to 0.2 seconds. Do not judge musical timing
  from them.
- Labels describe the picture. Turning can make a limb look as if it bends.
- Movement slower than the start speed is unknown, not a hold. Slow adagio may land here.
- Ankle labels from RTMW need caution until its toe points are checked on real clips.
- Synthetic jitter is random. Real errors, such as swapped legs, will cause mistakes not shown here.
