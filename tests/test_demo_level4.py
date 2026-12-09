"""
MotionMind AI - Unit Tests: Level 4 Demo Runner
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from demo_level4 import run_level4_demo


class TestDemoLevel4(unittest.TestCase):

    def test_level4_demo_runs_cleanly(self):
        run_level4_demo(delay_sec=0.001, stream_ws=False)


if __name__ == "__main__":
    unittest.main()
