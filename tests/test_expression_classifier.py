"""
MotionMind AI - Unit Tests: Facial Expression Classifier
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features.expression_classifier import classify_expression


class TestExpressionClassifier(unittest.TestCase):

    def test_neutral_default(self):
        self.assertEqual(classify_expression({}), "Neutral")

    def test_surprised(self):
        self.assertEqual(classify_expression({"jawOpen": 0.7}), "Surprised")

    def test_smiling(self):
        self.assertEqual(
            classify_expression({"mouthSmileLeft": 0.6, "mouthSmileRight": 0.6}),
            "Smiling",
        )

    def test_blinking(self):
        self.assertEqual(
            classify_expression({"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.8}),
            "Blinking",
        )


if __name__ == "__main__":
    unittest.main()
