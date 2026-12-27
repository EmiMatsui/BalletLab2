"""RTMW whole-body pose through rtmlib and ONNX Runtime: 133 landmarks in 2D."""

from contextlib import redirect_stdout
from importlib.metadata import version
from io import StringIO
from typing import Final, Self

import numpy as np
from rtmlib import YOLOX, RTMPose

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import CoordinateSpace, EstimatorMetadata, PoseFrame
from motion_engine.pose.base import VideoFrame, image_landmark, largest_box
from motion_engine.pose.models import RTMW_M, YOLOX_TINY

_CONVENTION: Final = LandmarkConvention.COCO_WHOLEBODY_133


class RtmwPoseEstimator:
    """Finds the largest person in each frame, then estimates that person's pose.

    Every frame is independent, so there is no tracking state between frames.
    """

    def __init__(self, min_score: float = 0.3) -> None:
        self._min_score = min_score
        detector_path, pose_path = YOLOX_TINY.require(), RTMW_M.require()
        with redirect_stdout(StringIO()):  # rtmlib prints a line per model
            self._detector = YOLOX(str(detector_path), model_input_size=(416, 416), device="cpu")
            self._pose = RTMPose(str(pose_path), model_input_size=(192, 256), device="cpu")

    @property
    def metadata(self) -> EstimatorMetadata:
        providers = {
            tool.session.get_providers()[0].removesuffix("ExecutionProvider").lower()
            for tool in (self._detector, self._pose)
        }
        return EstimatorMetadata(
            name="rtmw-rtmlib",
            version=f"rtmlib {version('rtmlib')}, onnxruntime {version('onnxruntime')}",
            model=f"{RTMW_M.filename} + {YOLOX_TINY.filename}",
            convention=_CONVENTION,
            execution_provider="+".join(sorted(providers)),
        )

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        info = frame.info
        # The two models expect different channel orders: YOLOX was trained on BGR and
        # RTMW on RGB. rtmlib does not convert, and its own examples pass BGR to both.
        box = largest_box(self._detector(np.ascontiguousarray(frame.rgb[:, :, ::-1])))

        landmarks = {}
        # Without a box, rtmlib would estimate a pose from the whole image and invent a person.
        if box is not None:
            points, scores = self._pose(frame.rgb, bboxes=[box])
            names = LANDMARK_NAMES[_CONVENTION]
            landmarks[CoordinateSpace.IMAGE_PIXELS] = {
                name: image_landmark(
                    float(x), float(y), float(score), min_score=self._min_score, image=info
                )
                for name, (x, y), score in zip(names, points[0], scores[0], strict=True)
            }
        return PoseFrame(
            frame_id=frame.frame_id,
            timestamp_ms=frame.timestamp_ms,
            image=info,
            estimator=self.metadata,
            person_detected=box is not None,
            landmarks=landmarks,
        )

    def reset(self) -> None:
        """Nothing to forget: frames are independent."""

    def close(self) -> None:
        """The ONNX Runtime sessions are released with this object."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
