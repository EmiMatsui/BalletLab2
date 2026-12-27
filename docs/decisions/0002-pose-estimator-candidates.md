# 0002: Pose estimator candidates and MediaPipe version

- **Status:** accepted
- **Date:** 2026-12-26

## Context

POS-01 needs two pose estimators behind one interface. Private video must stay on this machine.
MediaPipe Tasks now sends performance and usage metrics to Google, and its maintainers do not plan
an off switch (MediaPipe issue 6291). They state that input images are never sent.

## Decision

- **MediaPipe 0.10.21** with Pose Landmarker Full. A user's network test in that issue found no
  telemetry in this version. Do not upgrade without repeating the check below.
- **RTMW-m** (256x192) with the YOLOX-tiny person detector, through rtmlib and ONNX Runtime on CPU.
- Estimators only read local model files. `python -m motion_engine.pose.models` downloads them and
  verifies SHA-256 checksums.
- `backend/constraints.txt` pins every Python package, including indirect ones.

## Verified on 2026-12-26 (M1, macOS 14.5)

- Both estimators run as native arm64 with all network access denied by the macOS sandbox.
- MediaPipe opened no network sockets in 35 seconds, sampled about every 0.1 seconds, over 452
  frames. Its binaries contain none of the telemetry names or hosts reported for later versions.

## Licenses

| Item | License |
|---|---|
| MediaPipe and the Pose Landmarker Full model | Apache 2.0; model confirmed by a maintainer in issue 6306 |
| rtmlib | Apache 2.0 |
| ONNX Runtime | MIT |
| RTMW-m and YOLOX-tiny weights | Code is Apache 2.0. rtmlib warns that some training data is non-commercial |

The RTMW weights are accepted for personal research only. Review them before any commercial use or
redistribution.

## Consequences

- MediaPipe 0.10.21 requires NumPy 1.x, which holds back OpenCV and other packages.
- `pip check` reports that MediaPipe "is not supported on this platform". The wheel is mislabeled
  as x86_64 but contains arm64 binaries, so this message is expected.
- rtmlib does not convert color order. RTMW was trained on RGB and YOLOX on BGR, so the adapter
  gives each model its own order.
- rtmlib estimates a pose from the whole image when no person is found. The adapter returns an
  empty frame instead.
- Both adapters follow one person. RTMW picks the largest person in each frame, so it can switch
  between people when several are visible.
- Score thresholds (MediaPipe 0.5, RTMW 0.3) are starting values, not tuned. The two scores have
  different meanings and must not be compared.
