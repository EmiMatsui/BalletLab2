"""Create a pose estimator by name."""

from typing import Final

from motion_engine.pose.base import PoseEstimator

ESTIMATOR_NAMES: Final = ("mediapipe", "rtmw")


def create_estimator(name: str) -> PoseEstimator:
    # Imported on demand so only the chosen model's libraries use memory.
    if name == "mediapipe":
        from motion_engine.pose.mediapipe_estimator import MediaPipePoseEstimator

        return MediaPipePoseEstimator()
    if name == "rtmw":
        from motion_engine.pose.rtmw_estimator import RtmwPoseEstimator

        return RtmwPoseEstimator()
    raise ValueError(f"unknown estimator: {name}")
