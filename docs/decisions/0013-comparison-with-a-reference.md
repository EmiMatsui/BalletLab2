# 0013: Comparison with a reference

- **Status:** accepted for now. Limits need checking on real dance clips.
- **Date:** 2026-12-26

## Decision

A comparison gives three separate results, never one score:

1. **Shape:** attempt minus reference for 12 angles at matched moments, in degrees.
2. **Timing:** how much slower the attempt is overall, and how early or late moments are apart from that.
3. **Duration:** how long each movement and hold lasts in each recording. The match only decides which
   parts belong together. A part that is split, joined or missing has no duration difference.

- **Moments are matched by the pattern of each angle, not its size.** For matching only, each angle is
  centered and divided by its range in that recording, or by 30 degrees if it varies less.
- **Stillness before and after the movement is left out,** except for 0.2 s. All times stay those of the
  original recordings.
- **Timing counts only moments when a matched angle moves.** Every moment of a hold looks the same.
- **Refused, with a reason:** another pose model or version, another camera view, an unknown or changing
  view, under 6 usable angles, under 70% usable frames, no possible match, or recordings that are too
  long. The same model on other hardware is allowed.
- An angle measured in under half of either recording has no value.
- **Ankles are left out,** because the toe points of RTMW are uncertain. Travel and turning do not
  influence the match, but their durations are compared.

## Why not match on the angles

If a leg rises to 50 degrees instead of 80, its hold is most like the instant at which the other leg passes
50 degrees. The match then stretches, and a lower leg looks like a timing mistake. Four synthetic movements
were made smaller, with 1 pixel of jitter, at the same speed and 20% slower:

| Size of the movement | Median matching error, on angles | On the pattern |
|---|---|---|
| Same | 0 to 17 ms | 0 to 33 ms |
| 80% | 67 to 300 ms | 0 to 33 ms |
| 60% | 133 to 475 ms | 0 to 50 ms |
| 40% | 233 to 642 ms | 25 to 100 ms |

## Consequences

- With no real difference in timing, the largest offset was still 0.1 to 0.2 s for movements of similar
  size, and up to 0.5 s for much smaller ones.
- If one limb moves in another pattern, the match is a compromise. The others then show false differences.
- A slower movement measures up to 15% too short, because its gentle start and end are missed, and holds
  next to it measure too long.
- Any two movements can be compared, even unrelated ones. Large differences may mean just that.
- A side view does not say which side faces the camera, so the user must film both from the same side.
- Recordings must start and end with the same movement.
