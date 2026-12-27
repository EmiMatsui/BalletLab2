import json
from pathlib import Path

import pytest

from motion_engine.benchmark.clips import MANIFEST_NAME, ManifestError, load_manifest, main
from tests.synthetic_video import damage_middle, write_video

DURATIONS = [40, 40, 120, 20, 40, 200, 40, 40]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    clips = tmp_path / "clips"
    clips.mkdir()
    write_video(clips / "first.mp4", durations_ms=DURATIONS, rotation=90)
    write_video(clips / "second.mp4", durations_ms=[40] * 8)
    return clips


def add(folder: Path, name: str = "first.mp4", **changes: str | None) -> int:
    options: dict[str, str | None] = {
        "dancer": "dancer-01",
        "group": "session-01",
        "family": "turns",
        "view": "front",
        "source": "own_recording",
    }
    arguments = ["add", str(folder / name), "--i-have-permission"]
    for option, value in (options | changes).items():
        if value is not None:
            arguments += [f"--{option}", value]
    return main(arguments, folder=folder)


def test_add_measures_the_video(folder: Path) -> None:
    assert add(folder, trait="feet_visible") == 0

    (clip,) = load_manifest(folder).clips
    assert (clip.clip_id, clip.file) == ("clip-001", "first.mp4")
    assert (clip.measured.width, clip.measured.height) == (48, 64), "size after rotation"
    assert clip.measured.rotation_applied_degrees == 90
    assert clip.measured.duration_ms == pytest.approx(500, abs=0.5)
    assert clip.measured.frames == 8
    assert clip.technique is None, "an unknown technique stays unknown"


def test_add_records_damage(folder: Path) -> None:
    damage_middle(folder / "second.mp4")
    assert add(folder, "second.mp4") == 0
    (clip,) = load_manifest(folder).clips
    assert (clip.measured.frames, clip.measured.damaged_frames) == (7, 1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dancer": "Anna"}, "dancer"),
        ({"group": "../elsewhere"}, "recording_group"),
        ({"source": "shared_with_me"}, "note is required"),
        ({"source": "licensed", "note": "  "}, "note is required"),
    ],
)
def test_add_rejects_bad_descriptions(
    folder: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, str], message: str
) -> None:
    assert add(folder, **changes) == 1
    assert message in capsys.readouterr().err
    assert not (folder / MANIFEST_NAME).exists()


def test_add_requires_confirmed_permission(folder: Path) -> None:
    arguments = ["add", str(folder / "first.mp4"), "--dancer", "dancer-01", "--group", "s-1"]
    arguments += ["--family", "turns", "--view", "front", "--source", "own_recording"]
    with pytest.raises(SystemExit):
        main(arguments, folder=folder)
    assert not (folder / MANIFEST_NAME).exists()


def test_add_rejects_files_outside_the_folder(folder: Path) -> None:
    write_video(folder.parent / "outside.mp4", durations_ms=[40] * 8)
    (folder / "link.mp4").symlink_to(folder.parent / "outside.mp4")

    for name in ("../outside.mp4", "link.mp4", "missing.mp4"):
        assert add(folder, name) == 1
    assert load_manifest(folder).clips == ()


def test_the_same_video_cannot_be_listed_twice(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add(folder)
    (folder / "copy.mp4").write_bytes((folder / "first.mp4").read_bytes())
    assert add(folder, "copy.mp4") == 1
    assert "already listed as clip-001" in capsys.readouterr().err


def test_removed_ids_are_not_reused_and_files_are_kept(folder: Path) -> None:
    add(folder)
    assert main(["remove", "clip-001"], folder=folder) == 0
    assert (folder / "first.mp4").exists()
    add(folder)
    assert [clip.clip_id for clip in load_manifest(folder).clips] == ["clip-002"]


def test_check_reports_files_and_gaps(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    add(folder, trait="fast_rotation")
    capsys.readouterr()

    assert main(["check"], folder=folder) == 0
    output = capsys.readouterr().out
    assert "Problems" not in output
    assert "second.mp4" in output
    assert "no clip with feet_visible" in output
    assert "no clip with fast_rotation" not in output
    assert "one person only" in output


def test_check_fails_when_a_file_changes_or_disappears(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add(folder)
    add(folder, "second.mp4")
    damage_middle(folder / "first.mp4")
    (folder / "second.mp4").unlink()

    assert main(["check"], folder=folder) == 1
    output = capsys.readouterr().out
    assert "clip-001: file has changed" in output
    assert "clip-002: file is missing" in output


def test_digest_changes_with_the_clips(folder: Path) -> None:
    add(folder)
    first = load_manifest(folder).digest()
    assert load_manifest(folder).digest() == first
    add(folder, "second.mp4")
    assert load_manifest(folder).digest() != first


def test_hand_edited_mistakes_are_reported_and_not_overwritten(folder: Path) -> None:
    add(folder)
    path = folder / MANIFEST_NAME
    data = json.loads(path.read_text())
    data["clips"][0]["file"] = "../../secret.mp4"
    path.write_text(json.dumps(data))

    with pytest.raises(ManifestError, match="inside the clips folder"):
        load_manifest(folder)
    before = path.read_bytes()
    assert add(folder, "second.mp4") == 1
    assert path.read_bytes() == before
