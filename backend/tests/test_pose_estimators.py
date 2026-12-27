import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from motion_engine.contracts.pose import ImageInfo
from motion_engine.pose import onnx_session
from motion_engine.pose.base import PoseEstimator, VideoFrame, image_landmark, largest_box
from motion_engine.pose.factory import ESTIMATOR_NAMES, create_estimator
from motion_engine.pose.models import ALL_MODELS, RTMW_M, YOLOX_TINY, ModelFile, extract_payload
from motion_engine.pose.onnx_session import Hardware, create_session

IMAGE = ImageInfo(width=200, height=100)


def blank_frame(frame_id: int = 0, timestamp_ms: float = 0) -> VideoFrame:
    return VideoFrame(np.full((480, 640, 3), 127, np.uint8), frame_id, timestamp_ms)


def test_image_landmark_keeps_a_confident_point() -> None:
    point = image_landmark(10, 20, 0.9, min_score=0.5, image=IMAGE)
    assert (point.x, point.y, point.score, point.valid) == (10, 20, 0.9, True)


@pytest.mark.parametrize(
    ("x", "y", "score"),
    [(10, 20, 0.4), (-1, 20, 0.9), (200, 20, 0.9), (10, 100, 0.9), (float("nan"), 20, 0.9)],
)
def test_image_landmark_drops_unusable_coordinates(x: float, y: float, score: float) -> None:
    point = image_landmark(x, y, score, min_score=0.5, image=IMAGE)
    assert (point.x, point.y, point.valid, point.score) == (None, None, False, score)


def test_image_landmark_handles_a_missing_score() -> None:
    point = image_landmark(10, 20, float("nan"), min_score=0.5, image=IMAGE)
    assert (point.valid, point.score) == (False, None)


def test_largest_box() -> None:
    small, large = [0.0, 0.0, 10.0, 10.0], [50.0, 0.0, 90.0, 80.0]
    assert largest_box([small, large]) == large
    assert largest_box([]) is None


def test_video_frame_reports_upright_size_and_rejects_other_formats() -> None:
    assert (blank_frame().info.width, blank_frame().info.height) == (640, 480)
    with pytest.raises(ValueError, match="RGB"):
        VideoFrame(np.zeros((10, 10), np.uint8), 0, 0)


def test_missing_model_explains_how_to_get_it() -> None:
    with pytest.raises(FileNotFoundError, match="motion_engine.pose.models"):
        ModelFile("not-downloaded.onnx", "https://example.invalid", "").require()


def test_only_the_model_is_read_from_an_archive() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "ignored")
        archive.writestr("../nested/end2end.onnx", b"model")
    assert extract_payload(buffer.getvalue(), "https://example.invalid/a.zip") == b"model"


# The tests below run the real models. They need the downloaded files.


def require_models() -> None:
    if missing := [model.filename for model in ALL_MODELS if not model.path.is_file()]:
        pytest.skip(f"models not downloaded: {', '.join(missing)}")


@pytest.fixture(params=ESTIMATOR_NAMES)
def estimator(request: pytest.FixtureRequest) -> Iterator[PoseEstimator]:
    require_models()
    with create_estimator(request.param) as instance:
        yield instance


def test_empty_scene_has_no_person(estimator: PoseEstimator) -> None:
    pose = estimator.estimate(blank_frame(frame_id=7, timestamp_ms=33.4))

    assert not pose.person_detected
    assert pose.landmarks == {}
    assert (pose.frame_id, pose.timestamp_ms) == (7, 33.4)
    assert pose.estimator == estimator.metadata
    assert pose.estimator.execution_provider in ("cpu", "coreml-gpu")


def test_reset_allows_a_new_recording(estimator: PoseEstimator) -> None:
    estimator.estimate(blank_frame(timestamp_ms=1000))
    estimator.reset()
    assert estimator.estimate(blank_frame(timestamp_ms=0)).timestamp_ms == 0


@pytest.mark.parametrize("model", [YOLOX_TINY, RTMW_M], ids=["detector", "pose"])
def test_coreml_really_does_the_work_and_agrees_with_the_cpu(
    model: ModelFile, tmp_path: Path
) -> None:
    require_models()
    cpu = create_session(model.path, Hardware.CPU)
    coreml = create_session(model.path, Hardware.COREML_GPU, profile_prefix=tmp_path / "profile")
    shape = [size if isinstance(size, int) else 1 for size in cpu.get_inputs()[0].shape]
    image = np.random.default_rng(0).normal(size=shape).astype(np.float32)

    expected = cpu.run(None, {"input": image})
    actual = coreml.run(None, {"input": image})

    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_allclose(left, right, atol=0.01)
    # A session lists Core ML even if every step falls back, so look at where the time went.
    events = json.loads(Path(coreml.end_profiling()).read_text())
    spent = {"CoreMLExecutionProvider": 0, "CPUExecutionProvider": 0}
    for event in events:
        if event.get("cat") == "Node" and (provider := event["args"].get("provider")):
            spent[provider] += event["dur"]
    assert spent["CoreMLExecutionProvider"] > 0.8 * sum(spent.values())


def test_missing_coreml_is_an_error_instead_of_a_silent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_models()
    monkeypatch.setitem(onnx_session._PROVIDERS, Hardware.COREML_GPU, ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="Core ML is not available"):
        create_session(RTMW_M.path, Hardware.COREML_GPU)
