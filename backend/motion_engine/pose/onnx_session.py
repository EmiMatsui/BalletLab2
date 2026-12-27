"""ONNX Runtime sessions that use exactly the hardware asked for, or fail."""

from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import onnxruntime as ort


class Hardware(StrEnum):
    CPU = "cpu"
    COREML_GPU = "coreml-gpu"
    """Core ML on the GPU. Small unsupported parts of a model still run on the CPU."""


_COREML: Final = "CoreMLExecutionProvider"
_CPU: Final = "CPUExecutionProvider"
_PROVIDERS: Final[dict[Hardware, list[Any]]] = {
    Hardware.CPU: [_CPU],
    Hardware.COREML_GPU: [
        # Leaving the choice to macOS ("ALL") was no faster and froze for seconds on the
        # first frame. See docs/decisions/0005.
        # Static shapes only: Core ML fails on the empty list of people in an empty scene.
        (
            _COREML,
            {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "CPUAndGPU",
                "RequireStaticInputShapes": "1",
            },
        ),
        _CPU,
    ],
}


def create_session(
    model: Path, hardware: Hardware, *, profile_prefix: Path | None = None
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only
    # Frames are processed one at a time. Core ML is slower with an open-ended batch size.
    options.add_free_dimension_override_by_name("batch", 1)
    if profile_prefix:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    session = ort.InferenceSession(str(model), options, providers=_PROVIDERS[hardware])
    # By default ONNX Runtime quietly continues on the CPU when Core ML is missing or fails.
    session.disable_fallback()
    if hardware is Hardware.COREML_GPU and _COREML not in session.get_providers():
        raise RuntimeError("Core ML is not available on this machine")
    return session
