"""
MotionMind AI - Level 4: Multi-Modal Holistic Perception Engine
Wraps MediaPipe Tasks API (HandLandmarker, PoseLandmarker, FaceLandmarker)
for synchronized upper-body, facial blendshape, and hand landmark tracking.
"""

import os
import urllib.request
from dataclasses import dataclass
from typing import Any, List, Optional
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_DIR = "models"

MODEL_URLS = {
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
    "face": (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    ),
}


@dataclass
class HolisticResult:
    """Container for per-frame multi-modal MediaPipe landmarks."""
    hand_landmarks: List[Any]
    pose_landmarks: Optional[List[Any]]
    face_landmarks: Optional[List[Any]]
    face_blendshapes: Optional[List[Any]]


def ensure_task_model(key: str, model_dir: str = MODEL_DIR) -> str:
    """Ensure the specified MediaPipe .task bundle exists locally."""
    filename, url = MODEL_URLS[key]
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        os.makedirs(model_dir, exist_ok=True)
        print(f"[Holistic] Downloading {filename}...")
        urllib.request.urlretrieve(url, path)
        print(f"[Holistic] Downloaded {filename}.")
    return path


class HolisticPerceptionEngine:
    """
    Coordinated MediaPipe Tasks runner for Hand, Pose, and Face tracking in VIDEO mode.
    """

    def __init__(self, enable_pose: bool = True, enable_face: bool = True, enable_hands: bool = True):
        self.hand_landmarker = None
        self.pose_landmarker = None
        self.face_landmarker = None

        if enable_hands:
            hand_path = ensure_task_model("hand")
            self.hand_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=hand_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )

        if enable_pose:
            pose_path = ensure_task_model("pose")
            self.pose_landmarker = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=pose_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )

        if enable_face:
            face_path = ensure_task_model("face")
            self.face_landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=face_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                    output_face_blendshapes=True,
                )
            )

    def process_rgb_frame(self, rgb_frame, timestamp_ms: int) -> HolisticResult:
        """Run enabled MediaPipe landmarkers synchronously on an RGB numpy frame."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        hands = []
        pose = None
        face = None
        blendshapes = None

        if self.hand_landmarker:
            hand_res = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            hands = list(hand_res.hand_landmarks) if hand_res.hand_landmarks else []

        if self.pose_landmarker:
            pose_res = self.pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            if pose_res.pose_landmarks:
                pose = list(pose_res.pose_landmarks[0])

        if self.face_landmarker:
            face_res = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
            if face_res.face_landmarks:
                face = list(face_res.face_landmarks[0])
            if face_res.face_blendshapes:
                blendshapes = list(face_res.face_blendshapes[0])

        return HolisticResult(
            hand_landmarks=hands,
            pose_landmarks=pose,
            face_landmarks=face,
            face_blendshapes=blendshapes,
        )

    def close(self) -> None:
        """Release all MediaPipe landmarker native resources."""
        for detector in (self.hand_landmarker, self.pose_landmarker, self.face_landmarker):
            if detector is not None:
                detector.close()
