"""
MotionMind AI - Level 4: Holistic WebSocket Telemetry Formatter & Broadcaster
Packages pose IK, head pose, facial blendshapes, and hand transforms into a unified JSON payload.
"""

from typing import Dict, Any, Optional


def build_holistic_payload(
    is_tracking: bool,
    fps: float,
    hand_transform: Optional[Dict[str, Any]] = None,
    gesture_info: Optional[Dict[str, Any]] = None,
    holistic_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a unified WebSocket telemetry packet for the Three.js Level 4 scene."""
    payload: Dict[str, Any] = {
        "is_tracking": is_tracking,
        "fps": round(float(fps), 1),
    }
    if hand_transform is not None:
        payload["transform"] = hand_transform
    if gesture_info is not None:
        payload["gesture"] = gesture_info
    if holistic_data is not None:
        payload["holistic"] = holistic_data
    return payload
