"""Model files used by the pose estimators.

Download them once with `python -m motion_engine.pose.models` from the backend directory.
Estimators only read local files and never download anything themselves.
"""

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

MODEL_DIR: Final = Path(__file__).resolve().parents[3] / "models"
_OPENMMLAB: Final = "https://download.openmmlab.com/mmpose/v1/projects"


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str
    """Digest of the final file, after extraction from a zip archive."""

    @property
    def path(self) -> Path:
        return MODEL_DIR / self.filename

    def require(self) -> Path:
        if not self.path.is_file():
            raise FileNotFoundError(
                f"{self.path} is missing. From backend/, run: python -m motion_engine.pose.models"
            )
        return self.path


MEDIAPIPE_POSE_FULL: Final = ModelFile(
    filename="pose_landmarker_full.task",
    url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task",
    sha256="5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
)
YOLOX_TINY: Final = ModelFile(
    filename="yolox_tiny_humanart_416x416.onnx",
    url=f"{_OPENMMLAB}/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
    sha256="ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
)
RTMW_M: Final = ModelFile(
    filename="rtmw_m_cocktail14_256x192.onnx",
    url=f"{_OPENMMLAB}/rtmw/onnx_sdk/rtmw-dw-m-s_simcc-cocktail14_270e-256x192_20231122.zip",
    sha256="936fca9632e6f9fa295bdc9090b4b936a1454470f0b09ef802d4790b9bbb563c",
)
ALL_MODELS: Final = (MEDIAPIPE_POSE_FULL, YOLOX_TINY, RTMW_M)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_payload(data: bytes, url: str) -> bytes:
    """Return the model bytes, reading only the .onnx member if the download is a zip."""
    if not url.endswith(".zip"):
        return data
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [name for name in archive.namelist() if name.endswith(".onnx")]
        if len(members) != 1:
            raise ValueError(f"expected one .onnx file in {url}, found {len(members)}")
        return archive.read(members[0])


def download(model: ModelFile) -> None:
    if model.path.is_file() and _digest(model.path.read_bytes()) == model.sha256:
        print(f"ok        {model.filename}")
        return
    print(f"download  {model.filename}", flush=True)
    with urllib.request.urlopen(model.url, timeout=60) as response:
        payload = extract_payload(response.read(), model.url)
    if _digest(payload) != model.sha256:
        raise ValueError(f"checksum mismatch for {model.filename}; nothing was saved")
    MODEL_DIR.mkdir(exist_ok=True)
    partial = model.path.with_suffix(".partial")
    partial.write_bytes(payload)
    partial.replace(model.path)


if __name__ == "__main__":
    for model_file in ALL_MODELS:
        download(model_file)
