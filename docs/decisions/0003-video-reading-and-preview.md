# 0003: Video reading and skeleton preview

- **Status:** accepted
- **Date:** 2026-12-26

## Context

POS-02 needs frames with trustworthy times and orientation. Phone video often has uneven frame
timing, and stores portrait video sideways with a rotation flag.

## Decision

- **OpenCV with its bundled FFmpeg** reads video, one frame at a time. Synthetic files with known
  uneven timing and with 90, 180 and 270 degree rotation came back correct, so no new dependency is
  needed.
- **Timestamps come from the file**, relative to the first readable frame. They are never computed
  from the frame rate.
- **Damaged frames are skipped and counted.** OpenCV returns the same failure for a damaged frame
  and for the end of the file, so a simple read loop would silently drop everything after the
  damage. Skipped frames leave a gap in `frame_id` and in time.
- **Every frame is processed** (`every_frame`). Reduced sampling can be added if the benchmark
  shows it is needed.
- **Missing points are not drawn**, and no limb is drawn to them.

## Consequences

- The preview is for looking, not measuring. It has a constant frame rate of at most 60, a longest
  side of at most 1280 pixels, and no sound. Uneven or high-speed video can lose frames in the
  preview, but every frame is still analyzed.
- Preview writing uses macOS AVFoundation for H.264, so it works only on a Mac.
- OpenCV converts high dynamic range video to 8-bit color. The effect on accuracy is unknown.
- A mirror view cannot be detected automatically. The user has to declare it.
