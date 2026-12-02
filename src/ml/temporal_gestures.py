"""
MotionMind AI - Level 3: Dynamic Temporal Gesture & Motion Sign Taxonomy
Defines movement-based HCI gestures (swipe, circle, wave) and motion-driven PSL words.
"""

from typing import Dict

TEMPORAL_GESTURE_CLASSES = [
    "Idle",                  # 0: Resting or minimal micro-movement
    "Swipe Left",            # 1: Rapid horizontal translation toward -X
    "Swipe Right",           # 2: Rapid horizontal translation toward +X
    "Swipe Up",              # 3: Rapid vertical upward motion (+Y)
    "Swipe Down",            # 4: Rapid vertical downward motion (-Y)
    "Circle CW",             # 5: Clockwise circular hand trajectory
    "Wave",                  # 6: Oscillating side-to-side greeting motion
    "Push Forward",          # 7: Forward thrust along Z-axis toward camera
    "PSL Assalam-o-Alaikum", # 8: Motion sign: Flat hand rising toward forehead and sweeping outward
    "PSL Madad",             # 9: Motion sign: Supporting palm lifting upward ("Help")
]

TEMPORAL_GESTURE_TO_ID: Dict[str, int] = {
    name: idx for idx, name in enumerate(TEMPORAL_GESTURE_CLASSES)
}
ID_TO_TEMPORAL_GESTURE: Dict[int, str] = {
    idx: name for idx, name in enumerate(TEMPORAL_GESTURE_CLASSES)
}

TEMPORAL_ACTION_MAP: Dict[str, str] = {
    "Idle": "NONE",
    "Swipe Left": "NAVIGATE_PREV",
    "Swipe Right": "NAVIGATE_NEXT",
    "Swipe Up": "ELEVATE_OBJECT",
    "Swipe Down": "DROP_OBJECT",
    "Circle CW": "ORBIT_CAMERA",
    "Wave": "GREET_WAVE",
    "Push Forward": "IMPULSE_PUSH",
    "PSL Assalam-o-Alaikum": "PSL_SIGN_GREET",
    "PSL Madad": "PSL_SIGN_HELP",
}


def get_temporal_gesture_name(class_id: int) -> str:
    """Return readable dynamic gesture name for a class ID."""
    return ID_TO_TEMPORAL_GESTURE.get(class_id, "Unknown")


def get_temporal_gesture_id(name: str) -> int:
    """Return integer class ID for a dynamic gesture name."""
    return TEMPORAL_GESTURE_TO_ID.get(name, -1)


def get_temporal_action(name: str) -> str:
    """Return semantic 3D/system action triggered by a dynamic gesture."""
    return TEMPORAL_ACTION_MAP.get(name, "NONE")
