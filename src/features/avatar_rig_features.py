"""
MotionMind AI - Level 4: Avatar Skeletal Rig & Facial Blendshape Extractor
Converts MediaPipe Pose (33 landmarks) and Face (landmarks + blendshapes)
into normalized 3D target coordinates, head rotations, and facial animation weights.
"""

import math
from typing import Any, Dict, List, Optional, Sequence
from src.features.hand_features import _get_xyz

# MediaPipe PoseLandmark indices
POSE_NOSE = 0
POSE_LEFT_EYE = 2
POSE_RIGHT_EYE = 5
POSE_LEFT_EAR = 7
POSE_RIGHT_EAR = 8
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def extract_pose_rig(pose_landmarks: Sequence[Any]) -> Dict[str, Any]:
    """
    Extract upper-body skeletal targets and IK wrist goals in avatar-local space.
    Origin is centered at the midpoint between left and right shoulders.
    """
    if len(pose_landmarks) < 17:
        raise ValueError(f"Expected at least 17 pose landmarks, received {len(pose_landmarks)}")

    ls = _get_xyz(pose_landmarks[POSE_LEFT_SHOULDER])
    rs = _get_xyz(pose_landmarks[POSE_RIGHT_SHOULDER])
    lw = _get_xyz(pose_landmarks[POSE_LEFT_WRIST])
    rw = _get_xyz(pose_landmarks[POSE_RIGHT_WRIST])
    le = _get_xyz(pose_landmarks[POSE_LEFT_ELBOW])
    re = _get_xyz(pose_landmarks[POSE_RIGHT_ELBOW])
    nose = _get_xyz(pose_landmarks[POSE_NOSE])

    shoulder_mid = (
        (ls[0] + rs[0]) * 0.5,
        (ls[1] + rs[1]) * 0.5,
        (ls[2] + rs[2]) * 0.5,
    )
    shoulder_width = math.sqrt(
        (ls[0] - rs[0]) ** 2 + (ls[1] - rs[1]) ** 2 + (ls[2] - rs[2]) ** 2
    )
    scale = shoulder_width if shoulder_width > 1e-4 else 0.35

    # Torso roll (shoulder tilt in XY) and yaw (shoulder depth difference)
    spine_roll = math.atan2(ls[1] - rs[1], ls[0] - rs[0])
    # Wrap near 0 when upright
    if spine_roll > math.pi * 0.5:
        spine_roll -= math.pi
    elif spine_roll < -math.pi * 0.5:
        spine_roll += math.pi
    spine_yaw = _clamp((rs[2] - ls[2]) / scale * 1.4, -0.8, 0.8)

    # Head pitch/yaw fallback from pose nose relative to shoulder midpoint
    head_yaw = _clamp(((nose[0] - shoulder_mid[0]) / scale) * 1.8, -0.9, 0.9)
    head_pitch = _clamp((0.55 - (shoulder_mid[1] - nose[1]) / scale) * 1.2, -0.7, 0.7)

    def to_avatar_space(pt: tuple) -> Dict[str, float]:
        # Invert Y because image Y points downward while 3D world Y points upward
        return {
            "x": round(_clamp((pt[0] - shoulder_mid[0]) / scale * 1.2, -2.5, 2.5), 3),
            "y": round(_clamp(-(pt[1] - shoulder_mid[1]) / scale * 1.2, -2.0, 2.0), 3),
            "z": round(_clamp(-(pt[2] - shoulder_mid[2]) / scale * 0.9, -1.5, 1.5), 3),
        }

    return {
        "torso": {
            "roll": round(_clamp(-spine_roll, -0.6, 0.6), 3),
            "yaw": round(spine_yaw, 3),
        },
        "head_pose": {
            "pitch": round(head_pitch, 3),
            "yaw": round(head_yaw, 3),
            "roll": round(_clamp(-spine_roll * 0.5, -0.5, 0.5), 3),
        },
        "ik_targets": {
            "left_wrist": to_avatar_space(lw),
            "right_wrist": to_avatar_space(rw),
            "left_elbow_hint": to_avatar_space(le),
            "right_elbow_hint": to_avatar_space(re),
        },
    }


def extract_face_rig(
    face_landmarks: Optional[Sequence[Any]] = None,
    face_blendshapes: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Extract head orientation and normalized facial expression weights [0.0, 1.0].
    Uses MediaPipe blendshapes when present, or geometric eye/mouth ratios as fallback.
    """
    expressions = {
        "blink_left": 0.0,
        "blink_right": 0.0,
        "mouth_open": 0.0,
        "smile": 0.0,
    }
    head_rotation = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

    # 1. Extract expressions from MediaPipe Face Blendshapes
    if face_blendshapes:
        bs_map: Dict[str, float] = {}
        for item in face_blendshapes:
            name = getattr(item, "category_name", None)
            score = getattr(item, "score", 0.0)
            if name:
                bs_map[name] = float(score)

        expressions["blink_left"] = round(_clamp(bs_map.get("eyeBlinkLeft", 0.0), 0.0, 1.0), 3)
        expressions["blink_right"] = round(_clamp(bs_map.get("eyeBlinkRight", 0.0), 0.0, 1.0), 3)
        expressions["mouth_open"] = round(_clamp(bs_map.get("jawOpen", 0.0), 0.0, 1.0), 3)
        smile_avg = 0.5 * (bs_map.get("mouthSmileLeft", 0.0) + bs_map.get("mouthSmileRight", 0.0))
        expressions["smile"] = round(_clamp(smile_avg, 0.0, 1.0), 3)

    # 2. Geometric head pose & fallback expressions from 468 FaceMesh landmarks
    if face_landmarks and len(face_landmarks) >= 400:
        nose_tip = _get_xyz(face_landmarks[1])
        left_cheek = _get_xyz(face_landmarks[234])
        right_cheek = _get_xyz(face_landmarks[454])
        forehead = _get_xyz(face_landmarks[10])
        chin = _get_xyz(face_landmarks[152])

        face_w = max(1e-4, abs(right_cheek[0] - left_cheek[0]))
        face_h = max(1e-4, abs(chin[1] - forehead[1]))
        mid_x = 0.5 * (left_cheek[0] + right_cheek[0])
        mid_y = 0.5 * (forehead[1] + chin[1])

        yaw = _clamp(((nose_tip[0] - mid_x) / face_w) * 2.2, -0.9, 0.9)
        pitch = _clamp(((nose_tip[1] - mid_y) / face_h) * 2.0, -0.7, 0.7)
        roll = _clamp(math.atan2(right_cheek[1] - left_cheek[1], face_w), -0.6, 0.6)
        head_rotation = {
            "pitch": round(pitch, 3),
            "yaw": round(yaw, 3),
            "roll": round(-roll, 3),
        }

        if not face_blendshapes:
            upper_lip = _get_xyz(face_landmarks[13])
            lower_lip = _get_xyz(face_landmarks[14])
            mouth_gap = abs(lower_lip[1] - upper_lip[1]) / face_h
            expressions["mouth_open"] = round(_clamp((mouth_gap - 0.015) * 8.0, 0.0, 1.0), 3)

    return {"head": head_rotation, "expressions": expressions}


class AvatarRigSmoother:
    """Temporal exponential smoother for full-body avatar rig dictionaries."""

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self.state: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        self.state = None

    def _lerp_dict(self, prev: Dict[str, Any], curr: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in curr.items():
            if isinstance(v, dict):
                out[k] = self._lerp_dict(prev.get(k, v), v)
            elif isinstance(v, (int, float)):
                p_val = float(prev.get(k, v))
                out[k] = round(self.alpha * float(v) + (1.0 - self.alpha) * p_val, 3)
            else:
                out[k] = v
        return out

    def update(self, rig_payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.state is None:
            self.state = rig_payload
            return rig_payload
        self.state = self._lerp_dict(self.state, rig_payload)
        return self.state
