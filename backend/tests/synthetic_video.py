"""Build small MP4 files with uneven timing, rotation flags or damaged frames.

OpenCV can only write evenly timed, unrotated video, so the MP4 headers are edited afterwards.
OpenCV writes those headers after the image data, so resizing them does not move any frame.
"""

import struct
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"}
_ONE = 1 << 16
_MINUS_ONE = -_ONE & 0xFFFFFFFF


def _edit_boxes(data: bytes, edit: Callable[[bytes, bytes], bytes]) -> bytes:
    output, position = b"", 0
    while position < len(data):
        size, kind = struct.unpack(">I4s", data[position : position + 8])
        body = data[position + 8 : position + size]
        body = _edit_boxes(body, edit) if kind in _CONTAINERS else edit(kind, body)
        output += struct.pack(">I4s", len(body) + 8, kind) + body
        position += size
    return output


def write_video(
    path: Path,
    *,
    durations_ms: list[int],
    rotation: int = 0,
    size: tuple[int, int] = (64, 48),
) -> Path:
    """Write one frame per duration. The stored top-left quarter is red, the rest gray."""
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter.fourcc(*"mp4v"), 25.0, size)
    assert writer.isOpened()
    for index in range(len(durations_ms)):
        image = np.full((height, width, 3), 40 + index * 10, np.uint8)
        image[: height // 2, : width // 2] = (0, 0, 255)
        writer.write(image)
    writer.release()

    units_per_second = 0
    matrices = {
        90: (0, _ONE, 0, _MINUS_ONE, 0, 0, height * _ONE, 0),
        180: (_MINUS_ONE, 0, 0, 0, _MINUS_ONE, 0, width * _ONE, height * _ONE),
        270: (0, _MINUS_ONE, 0, _ONE, 0, 0, 0, width * _ONE),
    }

    def edit(kind: bytes, body: bytes) -> bytes:
        nonlocal units_per_second
        if kind == b"mdhd":
            units_per_second = struct.unpack(">I", body[12:16])[0]
            total = sum(durations_ms) * units_per_second // 1000
            return body[:16] + struct.pack(">I", total) + body[20:]
        if kind == b"elst":
            return body[:8] + struct.pack(">I", sum(durations_ms)) + body[12:]
        if kind == b"stts":
            entries = (struct.pack(">II", 1, d * units_per_second // 1000) for d in durations_ms)
            return struct.pack(">II", 0, len(durations_ms)) + b"".join(entries)
        if kind == b"tkhd" and rotation:
            return body[:40] + struct.pack(">9I", *matrices[rotation], 1 << 30) + body[76:]
        return body

    path.write_bytes(_edit_boxes(path.read_bytes(), edit))
    return path


def damage_middle(path: Path) -> None:
    """Overwrite part of the image data so that a frame cannot be decoded."""
    data = bytearray(path.read_bytes())
    start = data.find(b"mdat") + 4
    length = struct.unpack(">I", data[start - 8 : start - 4])[0]
    middle = start + length // 2
    data[middle : middle + 40] = b"\xff" * 40
    path.write_bytes(data)
