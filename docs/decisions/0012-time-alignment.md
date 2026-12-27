# 0012: Time alignment

- **Status:** accepted for now. The window and limits need checking on real dance clips.
- **Date:** 2026-12-26

## Decision

Two performances are lined up with dynamic time warping, written with NumPy only.

- **Difference between two frames:** root mean square over the measurements both have. The caller brings
  measurements to one scale first.
- **Step weights:** moving on in one performance counts a pair once, moving on in both counts it twice.
  The distance is then a true average, and it does not need the path.
- **Window of 20%, in relative time,** not frame numbers, because phone video has uneven timing and
  recordings differ in length and frame rate. 0 and 1 are the ends of the recording, even when the
  dancer is not visible there.
- **Missing data:** a frame with under half of its measurements is left out, so a short gap does not
  block the path. Two frames that share under half are never matched. Nothing is filled in.
- **Failures have a reason:** not enough data, no path, or too large. There is never a distance then.
- **At most 50 million pairs of frames.** The limit is checked before the work starts. Finding the path
  needs one byte per pair. The distance alone needs only three rows of numbers.

`baseline.py` holds the same rules as plain loops. The fast version must give the same path, failure and
distance, up to rounding.

## Results

Small examples match answers worked out by hand, and for sizes up to 5 by 5 no other path is better. The
two versions agreed on 300 random pairs with uneven timing, missing values and different windows.

From [E03](../benchmarks/E03-alignment.md), on made-up movement with a known answer:

- The window gave the same distance and timing error as no window, with 36% of the pairs.
- Two minutes took 0.3 s and 10 MB. Five minutes took 1.4 s and 47 MB.
- Half of the matched moments were within about 13 ms of the truth, and 95% within 46 ms.

## Consequences

- **The distance is never zero in practice.** Two copies of the same movement differed by 3.6 degrees from
  jitter alone. A distance is not a score, a probability or a measure of quality.
- First is matched with first and last with last. Different amounts of standing still before or after the
  movement distort the result, so recordings should be trimmed to the same movement.
- A performance more than 20% ahead or behind at some point is not lined up fully.
- During holds many matches are equally good, so timing there means little.
- Made-up movement never stands still and has only random jitter. Real clips will be harder.
