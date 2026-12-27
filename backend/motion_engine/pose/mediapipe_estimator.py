"""MediaPipe Pose Landmarker: 33 landmarks in 2D, plus model-estimated 3D."""

from typing import Any, Final, Self

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import CoordinateSpace, EstimatorMetadata, Landmark, PoseFrame
from motion_engine.pose.base import VideoFrame, image_landmark
from motion_engine.pose.models import MEDIAPIPE_POSE_FULL

_CONVENTION: Final = LandmarkConvention.MEDIAPIPE_POSE_33


class MediaPipePoseEstimator:
    def __init__(self, min_visibility: float = 0.5) -> None:
        self._min_visibility = min_visibility
        self._model_path = str(MEDIAPIPE_POSE_FULL.require())
        self._landmarker = self._create()
        self._last_timestamp_ms = -1

    def _create(self) -> Any:
        return vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=self._model_path, delegate=BaseOptions.Delegate.CPU
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )

    @property
    def metadata(self) -> EstimatorMetadata:
        return EstimatorMetadata(
            name="mediapipe-pose-landmarker",
            version=mp.__version__,
            model=MEDIAPIPE_POSE_FULL.filename,
            convention=_CONVENTION,
            execution_provider="cpu",
        )

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        # MediaPipe needs whole milliseconds. The PoseFrame keeps the exact time.
        timestamp_ms = round(frame.timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("timestamps must increase by at least 1 ms; call reset() first")
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame.rgb))
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        self._last_timestamp_ms = timestamp_ms

        info = frame.info
        landmarks: dict[CoordinateSpace, dict[str, Landmark]] = {}
        if result.pose_landmarks:
            pixels: dict[str, Landmark] = {}
            world: dict[str, Landmark] = {}
            names = LANDMARK_NAMES[_CONVENTION]
            points = zip(
                names, result.pose_landmarks[0], result.pose_world_landmarks[0], strict=True
            )
            for name, point, world_point in points:
                pixel = image_landmark(
                    point.x * info.width,
                    point.y * info.height,
                    point.visibility,
                    min_score=self._min_visibility,
                    image=info,
                )
                pixels[name] = pixel
                world[name] = (
                    Landmark(
                        x=world_point.x,
                        y=world_point.y,
                        z=world_point.z,
                        score=pixel.score,
                        valid=True,
                    )
                    if pixel.valid
                    else Landmark(valid=False, score=pixel.score)
                )
            landmarks = {
                CoordinateSpace.IMAGE_PIXELS: pixels,
                CoordinateSpace.MODEL_WORLD_METERS: world,
            }
        return PoseFrame(
            frame_id=frame.frame_id,
            timestamp_ms=frame.timestamp_ms,
            image=info,
            estimator=self.metadata,
            person_detected=bool(landmarks),
            landmarks=landmarks,
        )

    def reset(self) -> None:
        self._landmarker.close()
        self._landmarker = self._create()
        self._last_timestamp_ms = -1

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
