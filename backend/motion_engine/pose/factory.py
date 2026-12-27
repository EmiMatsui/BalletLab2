"""Create a pose estimator by name."""

from typing import Final

from motion_engine.pose.base import PoseEstimator

ESTIMATOR_NAMES: Final = ("mediapipe", "rtmw", "rtmw-coreml")


def create_estimator(name: str) -> PoseEstimator:
    # Imported on demand so only the chosen model's libraries use memory.
    if name == "mediapipe":
        from motion_engine.pose.mediapipe_estimator import MediaPipePoseEstimator

        return MediaPipePoseEstimator()
    if name in ("rtmw", "rtmw-coreml"):
        from motion_engine.pose.onnx_session import Hardware
        from motion_engine.pose.rtmw_estimator import RtmwPoseEstimator

        hardware = Hardware.COREML_GPU if name == "rtmw-coreml" else Hardware.CPU
        return RtmwPoseEstimator(hardware=hardware)
    raise ValueError(f"unknown estimator: {name}")
