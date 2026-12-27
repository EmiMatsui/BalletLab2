import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import motion_engine.report.__main__ as command
from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import CoordinateSpace, PoseSequence
from motion_engine.report.data import report_data
from motion_engine.report.page import render
from motion_engine.summary.metrics import summarize_motion
from tests.synthetic_motion import MOTIONS, pose_sequence
from tests.synthetic_video import write_video
from tests.test_pose_video import FakeEstimator


def data_for(name: str) -> dict[str, Any]:
    return report_data(summarize_motion(pose_sequence(MOTIONS[name])), title=name)


def embedded(page: str) -> dict[str, Any]:
    match = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    assert match
    data: dict[str, Any] = json.loads(match[1])
    return data


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def test_missing_values_stay_null_with_a_reason() -> None:
    data = data_for("partly-hidden")
    knee = next(m for m in data["metrics"] if m["name"] == "Right knee angle")
    assert knee["results"]["maximum"]["value"] is None
    assert knee["results"]["maximum"]["issues"] == ["Never visible"]

    left, right = next(c for c in data["charts"] if c["title"] == "Knee angle")["lines"]
    assert set(right["values"]) == {None}
    assert left["values"][0] == 180 and left["values"][-1] is None
    assert len(left["values"]) == len(data["times"]) == 181


def test_events_match_the_summary() -> None:
    summary = summarize_motion(pose_sequence(MOTIONS["unregistered"]))
    data = report_data(summary, title="x")
    assert [e["id"] for e in data["events"]] == [e.id for e in summary.evidence]
    bend = next(e for e in data["events"] if e["text"] == "Right elbow angle gets smaller")
    assert bend["start"] == pytest.approx(500, abs=100)
    assert bend["results"]["change"]["value"] == pytest.approx(-110, abs=3)
    assert any(e["text"] == "Hips move left" for e in data["events"])


@pytest.mark.parametrize("name", MOTIONS)
def test_no_judgment_and_no_step_name(name: str) -> None:
    text = " ".join(strings(data_for(name))).lower()
    words = set(re.findall(r"[a-zé]+", text))
    banned = "correct incorrect wrong good bad error score plié plie relevé pirouette balance"
    assert not words & set(banned.split())


def test_every_measurement_of_both_models_has_a_plain_name() -> None:
    sequence = pose_sequence(MOTIONS["one-leg-rises"])
    convention = LandmarkConvention.COCO_WHOLEBODY_133
    frames = []
    for frame in sequence.frames:
        points = dict(frame.landmarks[CoordinateSpace.IMAGE_PIXELS])
        for side in ("left", "right"):
            points[f"{side}_big_toe"] = points[f"{side}_foot_index"]
        known = {n: p for n, p in points.items() if n in LANDMARK_NAMES[convention]}
        estimator = frame.estimator.model_copy(update={"convention": convention})
        landmarks = {CoordinateSpace.IMAGE_PIXELS: known}
        frames.append(frame.model_copy(update={"landmarks": landmarks, "estimator": estimator}))
    summary = summarize_motion(PoseSequence(sampling_policy="every_frame", frames=tuple(frames)))
    data = report_data(summary, title="x")

    assert len(data["rows"]) == 1 + len(summary.tracks)
    limits = {row["name"]: row.get("limit") for row in data["rows"]}
    assert limits["Left ankle angle"] == "Toe position uncertain"
    assert limits["Left knee angle"] is None
    assert not any("_" in text for text in strings(data["events"]))


def test_page_is_offline_and_data_cannot_break_out() -> None:
    title = "</script><script>alert(1)</script>&\u2028"
    data = data_for("travel") | {"title": title}
    page = render(data, Path('/tmp/a "b" <c>.mp4'))
    assert embedded(page) == data
    assert "alert(1)</script>" not in page
    assert "{{" not in page
    assert 'src="file:///' in page and "a%20%22b%22%20%3Cc%3E.mp4" in page
    assert "default-src 'none'" in page
    addresses = set(re.findall(r"https?://[^\"' ]+", page))
    assert addresses == {"http://www.w3.org/2000/svg"}  # a name, never fetched


def test_page_refuses_values_that_are_not_json() -> None:
    with pytest.raises(ValueError):
        render({"value": float("nan")})


@pytest.fixture
def fake_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(command, "create_estimator", lambda name: FakeEstimator())


@pytest.mark.usefixtures("fake_estimator")
def test_command_writes_a_report_and_protects_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = write_video(tmp_path / "clip.mp4", durations_ms=[40, 80, 40, 40])
    output = tmp_path / "new" / "report.html"
    assert command.main([str(video), "--output", str(output)]) == 0
    data = embedded(output.read_text())
    assert data["quality"]["frames"] == 4
    assert data["times"] == [0, 40, 120, 160]
    assert all(r["value"] is None for m in data["metrics"] for r in m["results"].values())
    assert [p.name for p in output.parent.iterdir()] == ["report.html"]

    for arguments in (["--output", str(output)], ["--output", str(tmp_path / "x.txt")]):
        with pytest.raises(SystemExit):
            command.main([str(video), *arguments])
    assert command.main([str(video), "--output", str(output), "--overwrite"]) == 0
    capsys.readouterr()


@pytest.mark.usefixtures("fake_estimator")
def test_command_reports_an_unreadable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(np.arange(200, dtype=np.uint8).tobytes())
    output = tmp_path / "report.html"
    assert command.main([str(bad), "--output", str(output)]) == 1
    assert "error:" in capsys.readouterr().err
    assert not output.exists()
