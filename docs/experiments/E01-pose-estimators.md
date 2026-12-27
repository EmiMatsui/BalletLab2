# E01: Which pose estimator fits this Mac?

- **Status:** benchmark ready, waiting for real clips. There are no results yet.
- **Decision:** pending

## Baseline and candidate

MediaPipe Pose Landmarker Full (baseline) and RTMW-m with YOLOX-tiny (candidate). RTMW runs
twice: on the CPU (`rtmw`) and through Core ML on the GPU (`rtmw-coreml`). See
[decision 0002](../decisions/0002-pose-estimator-candidates.md) for versions and licenses, and
[decision 0005](../decisions/0005-coreml-for-rtmw.md) for Core ML and early figures from synthetic clips.

## Method

- Every option processes every frame of the same listed clips. The run stops if a clip is missing or
  has changed.
- Each model runs alone in a new process, which gives a true cold start and separate peak memory.
- The default is three rounds with the model order reversed each round. The fanless MacBook Air
  slows down when hot, so the report shows the median for each round as well as the overall figures.
- Power source, system load, git commit, model versions and the clip manifest digest are recorded.

## Measurements

| Measurement | Meaning |
|---|---|
| Median and 95th percentile ms | Time in the estimator per frame, without video reading |
| FPS with video reading | Frames divided by total time, as an offline job would see it |
| Load and first frame ms | Cold start |
| Peak memory MB | Highest resident memory of the whole process |
| No person found | Frames where the model returned no person |
| Shared body | Share of the 19 common points found, counting frames without a person as missing |
| Toes, hands, face | Extra points, reported separately because the models define them differently |

## Limitations

- **Accuracy is not measured.** That needs joints marked by hand on some frames. A model can be
  confident and wrong.
- Coverage depends on each model's own untuned confidence cutoff.
- The benchmark measures offline use. Live use in the browser needs its own measurement.

## Reporting

Full results stay in `data/benchmarks/`, which Git ignores. They contain clip IDs and dancer
pseudonyms but no file names, techniques or notes. Copy a summary here only after checking it.
