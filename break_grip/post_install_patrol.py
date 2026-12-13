#!/usr/bin/env python3
"""Post-install patrol: arm safe pose, reverse, turn, then move forward.

Base motion uses open-loop velocity commands through Mark1.motion_ctrl.mark1_ctrl,
following the calling pattern used by patrol_inspection_pipeline.py.
Run only in a cleared, supervised test area. No odometry feedback or obstacle
avoidance is used to terminate the translation commands.
"""

import math
import os
import sys
import time
from pathlib import Path

import json
import rclpy


OUTPUT_DIR = Path("/home/smmg/AAM/break_grip/pickplace")


PROJECT_ROOT = Path(
    os.environ.get("AAM_PROJECT_ROOT", "/home/smmg/AAM")
).resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from nav_msgs.msg import Odometry
from Mark1.motion_ctrl import mark1_ctrl
from Piper.piper_ctrl import connect_right


# ========================= Adjustable parameters =========================

ARM_JOINT_DEGREES = [-90.0, 30.0, -40.0, 0.0, 30.0, 0.0]

RETREAT_DISTANCE_M = 0.2
TURN_DEGREES = 90.0
FORWARD_TOTAL_DISTANCE_M = 1
WAYPOINT_INTERVAL_M = 0.25
PAUSE_SECONDS = 3.0

LINEAR_SPEED_M_S = 0.1
ROTATION_SPEED_RAD_S = 0.3
COMMAND_RATE_HZ = 20



def save_initial_odom():
    rclpy.init()
    node = rclpy.create_node("initial_odom_reader")
    latest = []

    node.create_subscription(
        Odometry,
        "/odom",
        lambda msg: latest.append(msg),
        10
    )

    try:
        while not latest:
            rclpy.spin_once(node, timeout_sec=0.1)

        msg = latest[-1]
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y * q.y + q.z * q.z)
        )

        data = {
            "installation_odom": {
                "x": float(p.x),
                "y": float(p.y),
                "yaw": float(yaw)
            },
            "grip_removal_status": "pending"
        }

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / "grip_removal.json"

        output_path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8"
        )

        print(f"Saved initial odom: {output_path}")
        print(data["installation_odom"])

    finally:
        node.destroy_node()
        rclpy.shutdown()



def move_arm_to_safe_pose():
    piper = connect_right(with_gripper=False)
    try:
        piper.enable()
        piper.set_speed(20)
        print(f"Arm -> safe joint pose: {ARM_JOINT_DEGREES}", flush=True)
        piper.move_joint(*ARM_JOINT_DEGREES)
        time.sleep(3.0)
    finally:
        piper.disconnect()
                 

def move_distance(distance_m, speed_m_s, label):
    """Open-loop translation: x velocity only, no yaw command."""
    speed = abs(float(speed_m_s))
    duration = abs(float(distance_m)) / speed

    if distance_m < 0:
        vx = -speed
    else:
        vx = speed

    print(
        f"{label}: distance={distance_m:+.3f} m, "
        f"vx={vx:+.3f} m/s, duration={duration:.2f} s",
        flush=True,
    )
    mark1_ctrl(
        vx=vx,
        vy=0.0,
        wz=0.0,
        duration=duration,
        rate_hz=COMMAND_RATE_HZ,
    )


def turn_base(angle_deg):
    """Open-loop in-place rotation using wz for the commanded duration."""
    angle_rad = math.radians(float(angle_deg))
    wz = math.copysign(ROTATION_SPEED_RAD_S, angle_rad)
    duration = abs(angle_rad) / ROTATION_SPEED_RAD_S

    print(
        f"Base turn: angle={angle_deg:+.1f} deg, "
        f"wz={wz:+.3f} rad/s, duration={duration:.2f} s",
        flush=True,
    )
    mark1_ctrl(
        vx=0.0,
        vy=0.0,
        wz=wz,
        duration=duration,
        rate_hz=COMMAND_RATE_HZ,
    )


def run_base_patrol():
    print("Step 1: reverse away from installation", flush=True)
    move_distance(
        -RETREAT_DISTANCE_M,
        LINEAR_SPEED_M_S,
        "Reverse away from installation",
    )

    print("Step 2: rotate base", flush=True)
    turn_base(TURN_DEGREES)

    print("Step 3: move forward along the new chassis +x direction", flush=True)
    travelled = 0.0

    while travelled + WAYPOINT_INTERVAL_M <= FORWARD_TOTAL_DISTANCE_M + 1e-9:
        segment = WAYPOINT_INTERVAL_M
        move_distance(
            segment,
            LINEAR_SPEED_M_S,
            f"Forward patrol waypoint {travelled + segment:.2f} m",
        )
        travelled += segment
        print(f"Pause {PAUSE_SECONDS:.1f} s at patrol waypoint", flush=True)
        time.sleep(PAUSE_SECONDS)

    remainder = FORWARD_TOTAL_DISTANCE_M - travelled
    if remainder > 1e-6:
        move_distance(
            remainder,
            LINEAR_SPEED_M_S,
            "Forward patrol final segment",
        )
        print(f"Pause {PAUSE_SECONDS:.1f} s at final patrol endpoint", flush=True)
        time.sleep(PAUSE_SECONDS)

    print("Post-install patrol motion complete.", flush=True)


def main():
    save_initial_odom()
    # move_arm_to_safe_pose()
    run_base_patrol()


if __name__ == "__main__":
    main()
