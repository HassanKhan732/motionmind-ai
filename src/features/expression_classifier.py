"""
MotionMind AI - Level 4: Facial Expression Classifier
Maps MediaPipe FaceLandmarker blendshape scores to discrete facial expressions.
"""

from typing import Dict


def classify_expression(blendshapes: Dict[str, float]) -> str:
    """
    Classify facial expression from normalized blendshape weights [0.0 - 1.0].
    """
    if not blendshapes:
        return "Neutral"

    jaw_open = blendshapes.get("jawOpen", 0.0)
    smile_l = blendshapes.get("mouthSmileLeft", 0.0)
    smile_r = blendshapes.get("mouthSmileRight", 0.0)
    blink_l = blendshapes.get("eyeBlinkLeft", 0.0)
    blink_r = blendshapes.get("eyeBlinkRight", 0.0)

    if jaw_open > 0.45:
        return "Surprised"
    if (smile_l + smile_r) * 0.5 > 0.40:
        return "Smiling"
    if blink_l > 0.55 and blink_r > 0.55:
        return "Blinking"
    return "Neutral"
