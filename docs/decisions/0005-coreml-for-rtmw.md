# 0005: Core ML for RTMW

- **Status:** accepted as an option. The default model is chosen after E01 runs on real clips.
- **Date:** 2026-12-26

## Context

On the CPU, RTMW took about 142 ms per frame, too slow for the plan's live target of 15 frames per
second. ONNX Runtime can run models through Apple's Core ML, on the GPU or Neural Engine.

## Measurements

One public test photo, M1 with 8 GB, macOS 14.5, ONNX Runtime 1.32.0, on battery. Each setting ran in
its own process, for up to 100 repeats or 5 seconds. Median milliseconds for the network alone:

| Setting | Pose network | Person detector | First run, pose / detector |
|---|---|---|---|
| CPU | 48.7 | 71.3 | 47 / 90 |
| Core ML, CPU and GPU | 8.2 | 15.6 | 290 / 304 |
| Core ML, CPU and Neural Engine | 25.2 | 40.8 | 56 / 124 |
| Core ML, macOS chooses (`ALL`) | 11.2 | 15.2 | 4843 / 3330 |
| Core ML, older `NeuralNetwork` format | 10.5 | no result within 45 s | 513 / - |

The Core ML rows used the `MLProgram` format unless noted, and were measured before
`RequireStaticInputShapes` was set. The complete estimator below includes it. Profiling showed Core ML doing all of the
pose network's work and about 95% of the detector's.

The complete estimator, on two synthetic clips of 48 frames and two rounds:

| Estimator | Median ms | 95th percentile ms | FPS with video reading | Load ms | Peak memory MB |
|---|---|---|---|---|---|
| mediapipe | 26.6 | 29.7 | 35.6 | 1159 to 1166 | 268 to 310 |
| rtmw | 142.7 | 214.1 | 6.8 | 234 to 365 | 359 to 406 |
| rtmw-coreml | 33.8 | 42.3 | 25.3 | 2191 to 3631 | 345 to 498 |

Across those 96 frames, CPU and Core ML agreed on which points were valid in every case. 99.9% of
points were in the same place, and the largest difference was 2.4 pixels.

## Decision

- Add `rtmw-coreml`, using `MLProgram` on the CPU and GPU. `rtmw` on the CPU stays as the reference.
- Set `RequireStaticInputShapes`. Without it, the detector crashes when nobody is in the frame.
- Never fall back silently. If Core ML is missing, creating the estimator fails. A test profiles both
  networks to confirm that Core ML does most of the work and matches the CPU.

## Deferred: RTMW3D and ViTPose

Both are optional in the plan, and nothing blocks them technically. They are deferred because E01
cannot compare models without real clips, and each needs another download and license review.

## Consequences

- These figures say nothing about accuracy or about dance footage.
- Loading takes 2 to 4 seconds, so a live session should load the model before it starts.
- Core ML uses the GPU, which the browser also uses. Measure them together before choosing it for
  live use.
- Results from `rtmw` and `rtmw-coreml` count as different estimators and are not mixed in one
  sequence.
