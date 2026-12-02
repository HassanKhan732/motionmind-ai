"""
MotionMind AI - Level 3 Unit Tests: Temporal Sequence Models & Real-Time Recognition
Tests kinematic feature shapes, LSTM/Transformer forward passes, ONNX validity, and live recognizer.
"""

import os
import sys
import unittest
import numpy as np
import torch
import onnx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.temporal_feature_extractor import extract_sequence_features, TEMPORAL_FEATURE_DIM
from src.ml.temporal_model import TemporalLSTMClassifier, TemporalTransformerClassifier
from src.ml.temporal_dataset import _build_hand_for_motion, SEQUENCE_LENGTH
from src.ml.temporal_gestures import TEMPORAL_GESTURE_CLASSES
from src.ml.temporal_inference import RealTimeTemporalRecognizer


class TestTemporalPipeline(unittest.TestCase):

    def test_sequence_feature_extractor_shape(self):
        dummy_seq = np.random.randn(SEQUENCE_LENGTH, 21, 3).astype(np.float32)
        feats = extract_sequence_features(dummy_seq)
        self.assertEqual(feats.shape, (SEQUENCE_LENGTH, TEMPORAL_FEATURE_DIM))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_lstm_and_transformer_forward(self):
        batch = torch.randn(4, SEQUENCE_LENGTH, TEMPORAL_FEATURE_DIM)
        num_classes = len(TEMPORAL_GESTURE_CLASSES)

        lstm = TemporalLSTMClassifier(input_dim=TEMPORAL_FEATURE_DIM, num_classes=num_classes)
        transformer = TemporalTransformerClassifier(input_dim=TEMPORAL_FEATURE_DIM, num_classes=num_classes)

        out_lstm = lstm(batch)
        out_trans = transformer(batch)

        self.assertEqual(out_lstm.shape, (4, num_classes))
        self.assertEqual(out_trans.shape, (4, num_classes))

    def test_onnx_export_valid(self):
        onnx_path = "models/temporal_gesture.onnx"
        self.assertTrue(os.path.exists(onnx_path), "ONNX model must exist")
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)

    def test_realtime_recognizer_recognizes_motion(self):
        ckpt_path = "models/temporal_gesture.pt"
        self.assertTrue(os.path.exists(ckpt_path), "Trained PyTorch checkpoint must exist")

        recognizer = RealTimeTemporalRecognizer(checkpoint_path=ckpt_path, min_confidence=0.60, cooldown_sec=0.0)

        # Feed a 24-frame Swipe Right sequence
        final_pred = None
        for i in range(SEQUENCE_LENGTH):
            t = i / (SEQUENCE_LENGTH - 1)
            pts = _build_hand_for_motion("Swipe Right", t)
            name, conf, action, triggered = recognizer.update(pts, timestamp=100.0 + i * 0.033)
            final_pred = (name, conf, action, triggered)

        self.assertEqual(final_pred[0], "Swipe Right")
        self.assertGreater(final_pred[1], 0.70)
        self.assertEqual(final_pred[2], "NAVIGATE_NEXT")
        self.assertTrue(final_pred[3])

        # Reset and verify PSL motion word
        recognizer.reset()
        for i in range(SEQUENCE_LENGTH):
            t = i / (SEQUENCE_LENGTH - 1)
            pts = _build_hand_for_motion("PSL Assalam-o-Alaikum", t)
            name, conf, action, triggered = recognizer.update(pts, timestamp=200.0 + i * 0.033)
            final_pred = (name, conf, action, triggered)

        self.assertEqual(final_pred[0], "PSL Assalam-o-Alaikum")
        self.assertEqual(final_pred[2], "PSL_SIGN_GREET")


if __name__ == "__main__":
    unittest.main()
