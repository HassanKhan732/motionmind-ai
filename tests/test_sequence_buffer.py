"""
MotionMind AI - Unit Tests: Temporal Sequence Buffer
Tests sliding window buffering, normalization, displacement, and motion energy thresholds.
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.sequence_buffer import TemporalSequenceBuffer
from src.ml.dataset_generator import get_base_hand_skeleton


class TestSequenceBuffer(unittest.TestCase):

    def setUp(self):
        self.buf = TemporalSequenceBuffer(sequence_length=10, min_motion_threshold=0.05)
        self.base_hand = get_base_hand_skeleton()

    def test_buffer_empty_state(self):
        self.assertFalse(self.buf.is_full())
        self.assertFalse(self.buf.is_in_motion())
        self.assertEqual(self.buf.compute_motion_energy(), 0.0)

    def test_buffer_fills_to_capacity(self):
        for i in range(10):
            is_full = self.buf.add_frame(self.base_hand)
        self.assertTrue(is_full)
        self.assertTrue(self.buf.is_full())
        self.assertEqual(len(self.buf.frames), 10)

    def test_normalization_shape(self):
        for _ in range(5):
            self.buf.add_frame(self.base_hand)
        norm_seq = self.buf.get_normalized_sequence()
        self.assertEqual(norm_seq.shape, (10, 21, 3))

    def test_motion_energy_and_displacement(self):
        # Frame 1: at x=0.0
        hand1 = [list(pt) for pt in self.base_hand]
        self.buf.add_frame(hand1)

        # Frame 2: shifted along X by +0.20
        hand2 = [[pt[0] + 0.20, pt[1], pt[2]] for pt in self.base_hand]
        self.buf.add_frame(hand2)

        dx, dy, dz = self.buf.compute_temporal_displacement()
        self.assertAlmostEqual(dx, 0.20, places=2)
        self.assertGreater(self.buf.compute_motion_energy(), 0.05)
        self.assertTrue(self.buf.is_in_motion())

    def test_reset(self):
        for _ in range(5):
            self.buf.add_frame(self.base_hand)
        self.buf.reset()
        self.assertEqual(len(self.buf.frames), 0)
        self.assertFalse(self.buf.is_full())


if __name__ == "__main__":
    unittest.main()
