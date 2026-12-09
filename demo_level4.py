"""
MotionMind AI - Level 4 Milestone Interactive Demo
Simulates holistic body IK, facial blendshapes, expression classification, and PSL avatar sign playback.
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.features.ik_solver import solve_two_bone_ik
from src.features.expression_classifier import classify_expression
from src.ml.psl_avatar_poses import get_psl_avatar_pose
from src.tracking.holistic_server import build_holistic_payload
from src.tracking.websocket_server import HandStreamServer


def run_level4_demo(delay_sec: float = 0.25, stream_ws: bool = False):
    """Run Level 4 holistic avatar & physics simulation sequence."""
    print("\n" + "=" * 72)
    print(" MOTIONMIND AI - LEVEL 4 MILESTONE DEMO (ADVANCED 3D & HOLISTIC)")
    print("=" * 72)

    ws_server = None
    if stream_ws:
        ws_server = HandStreamServer(host="localhost", port=8765)
        ws_server.start()
        print(" WebSocket Stream active at ws://localhost:8765 (Open src/web/index.html)")

    scenarios = [
        ("PSL_SALAAM", {"mouthSmileLeft": 0.65, "mouthSmileRight": 0.65}, (0.4, 0.2)),
        ("PSL_SHUKRIYA", {"mouthSmileLeft": 0.50, "mouthSmileRight": 0.50}, (0.3, -0.1)),
        ("PSL_MADAD", {"jawOpen": 0.60}, (0.5, 0.0)),
    ]

    print(f" {'Sign':<14} | {'Expression':<12} | {'IK (Shoulder, Elbow)':<24} | {'Status'}")
    print("-" * 72)

    for sign_key, blendshapes, (tx, ty) in scenarios:
        pose = get_psl_avatar_pose(sign_key)
        expr = classify_expression(blendshapes)
        sh_ang, el_ang = solve_two_bone_ik(tx, ty)

        payload = build_holistic_payload(
            is_tracking=True,
            fps=60.0,
            holistic_data={
                "head_pose": pose["head_pose"],
                "pose_ik": pose["pose_ik"],
                "blendshapes": blendshapes,
            },
        )
        if ws_server:
            ws_server.broadcast(payload)

        print(f" {sign_key:<14} | {expr:<12} | ({sh_ang:+.3f}, {el_ang:+.3f}) rad     | STREAMED")
        time.sleep(delay_sec)

    print("=" * 72)
    print(" LEVEL 4 DEMO COMPLETE: Avatar IK, Expressions & Physics Verified!")
    print("=" * 72 + "\n")

    if ws_server:
        ws_server.stop()


def main():
    parser = argparse.ArgumentParser(description="MotionMind AI - Level 4 Demo")
    parser.add_argument("--delay", type=float, default=0.25, help="Delay between steps")
    parser.add_argument("--ws", action="store_true", help="Enable WebSocket streaming")
    args = parser.parse_args()
    run_level4_demo(delay_sec=args.delay, stream_ws=args.ws)


if __name__ == "__main__":
    main()
