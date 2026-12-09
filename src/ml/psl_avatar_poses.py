"""
MotionMind AI - Level 4: PSL 3D Avatar Sign Keyframes
Provides skeletal joint angle targets for the 3D avatar to perform Pakistani Sign Language signs.
"""

from typing import Dict, Any, Optional


PSL_AVATAR_KEYFRAMES: Dict[str, Dict[str, Any]] = {
    "PSL_SALAAM": {
        "head_pose": {"pitch": 0.08, "yaw": 0.0, "roll": 0.0},
        "pose_ik": {
            "right_shoulder_rot": {"x": -1.2, "z": 0.35},
            "right_elbow_rot": 1.35,
            "left_shoulder_rot": {"x": 0.0, "z": 0.0},
            "left_elbow_rot": 0.1,
        },
    },
    "PSL_SHUKRIYA": {
        "head_pose": {"pitch": 0.12, "yaw": 0.0, "roll": 0.0},
        "pose_ik": {
            "right_shoulder_rot": {"x": -0.9, "z": 0.15},
            "right_elbow_rot": 1.15,
            "left_shoulder_rot": {"x": 0.0, "z": 0.0},
            "left_elbow_rot": 0.1,
        },
    },
    "PSL_MADAD": {
        "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        "pose_ik": {
            "right_shoulder_rot": {"x": -0.7, "z": 0.25},
            "right_elbow_rot": 0.95,
            "left_shoulder_rot": {"x": -0.7, "z": -0.25},
            "left_elbow_rot": 0.95,
        },
    },
}


def get_psl_avatar_pose(sign_key: str) -> Optional[Dict[str, Any]]:
    """Return 3D avatar joint keyframes for a given PSL sign key."""
    return PSL_AVATAR_KEYFRAMES.get(sign_key)
