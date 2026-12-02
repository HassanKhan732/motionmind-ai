"""
MotionMind AI - Level 3: Real-Time Temporal Gesture Recognizer
Combines TemporalSequenceBuffer, kinematic sequence features, and the trained PyTorch model
with motion-energy gating, confidence thresholding, and trigger cooldowns.
"""

import os
import time
from typing import Any, List, Optional, Tuple
import numpy as np
import torch

from src.features.sequence_buffer import TemporalSequenceBuffer
from src.features.temporal_feature_extractor import extract_sequence_features
from src.ml.temporal_model import TemporalLSTMClassifier, TemporalTransformerClassifier
from src.ml.temporal_gestures import get_temporal_action


class RealTimeTemporalRecognizer:
    """
    Real-time sliding-window sequence classifier for dynamic motion gestures and PSL signs.
    """

    def __init__(
        self,
        checkpoint_path: str = "models/temporal_gesture.pt",
        min_confidence: float = 0.72,
        cooldown_sec: float = 0.85,
        min_motion_threshold: float = 0.04,
    ):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Temporal checkpoint not found at {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.arch = ckpt["arch"]
        self.seq_len = int(ckpt["seq_len"])
        self.input_dim = int(ckpt["input_dim"])
        self.classes: List[str] = list(ckpt["classes"])
        self.feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32)
        self.feat_std = np.asarray(ckpt["feat_std"], dtype=np.float32)

        if self.arch == "TemporalTransformer":
            self.model = TemporalTransformerClassifier(
                input_dim=self.input_dim,
                num_classes=len(self.classes),
            )
        else:
            self.model = TemporalLSTMClassifier(
                input_dim=self.input_dim,
                num_classes=len(self.classes),
            )

        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.buffer = TemporalSequenceBuffer(
            sequence_length=self.seq_len,
            min_motion_threshold=min_motion_threshold,
        )
        self.min_confidence = min_confidence
        self.cooldown_sec = cooldown_sec
        self._last_trigger_time = 0.0
        self.last_motion_gesture = "Idle"

    def reset(self) -> None:
        """Reset sliding window when hand leaves camera view."""
        self.buffer.reset()
        self.last_motion_gesture = "Idle"

    def update(self, landmarks: List[Any], timestamp: Optional[float] = None) -> Tuple[str, float, str, bool]:
        """
        Push a new 21-landmark frame into the sliding window and evaluate motion gesture.

        Returns:
            gesture_name (str): Predicted dynamic gesture or 'Idle' / 'Buffering'.
            confidence (float): Softmax probability [0.0, 1.0].
            action (str): Semantic action label from TEMPORAL_ACTION_MAP.
            triggered (bool): True only on fresh, non-cooldown gesture firing.
        """
        now = timestamp if timestamp is not None else time.time()
        is_full = self.buffer.add_frame(landmarks, timestamp=now)

        if not is_full:
            return "Buffering", 0.0, "NONE", False

        if not self.buffer.is_in_motion():
            self.last_motion_gesture = "Idle"
            return "Idle", 1.0, "NONE", False

        norm_seq = self.buffer.get_normalized_sequence()
        seq_feats = extract_sequence_features(norm_seq)
        seq_norm = (seq_feats - self.feat_mean) / self.feat_std

        tensor_in = torch.from_numpy(seq_norm).unsqueeze(0)  # (1, T, F)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        gesture_name = self.classes[pred_idx]

        if gesture_name == "Idle" or confidence < self.min_confidence:
            return "Idle", round(confidence, 3), "NONE", False

        action = get_temporal_action(gesture_name)
        triggered = False
        if (now - self._last_trigger_time) >= self.cooldown_sec:
            triggered = True
            self._last_trigger_time = now
            self.last_motion_gesture = gesture_name

        return gesture_name, round(confidence, 3), action, triggered
