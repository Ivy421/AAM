#!/usr/bin/env python3
"""Open-loop Mark1 return using only vx translation (no vy commands).

The world-frame x and y displacement is handled as two straight segments:
1) rotate toward the world X direction, then translate using vx;
2) rotate toward the world Y direction, then translate using vx;
3) restore the recorded installation yaw.

Odom is read between stages to calculate each timed command. It is not monitored
during a motion command, so this remains open-loop execution.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.getenv("AAM_PROJECT_ROOT", "/home/smmg/AAM")).resolve()
sys.path.insert(0, str(ROOT))

from Mark1.motion_ctrl import mark1_ctrl


# ---------------------------- Adjustable parameters ----------------------------
REFERENCE_JSON = Path("/home/smmg/AAM/break_grip/pickplace/grip_removal.json")
ERROR_JSON = Path("/home/smmg/AAM/break_grip/pickplace/return_to_installation_error.json")

ROTATION_SPEED_RAD_S = 0.3
TRANSLATION_SPEED_M_S = 0.1
COMMAND_RATE_HZ = 20
SETTLE_TIME_S = 0.5
MOVE_DISTANCE_DEADBAND_M = 0.01
YAW_DEADBAND_RAD = 0.03


def read_odom(timeout_s=5.0):
    """Read one /odom message; return x [m], y [m], yaw [rad]."""
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init()
    node = rclpy.create_node("grip_removal_return_odom_reader")
    latest = []
    sub = node.create_subscription(
        Odometry, "/odom", lambda msg: latest.append(msg),
        qos_profile_sensor_data
    )

    try:
        start = time.monotonic()
        while not latest and time.monotonic() - start < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not latest:
            raise RuntimeError("No /odom message received")

        p = latest[-1].pose.pose.position
        q = latest[-1].pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        return float(p.x), float(p.y), float(yaw)
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()


def load_target():
    data = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
    odom = data["installation_odom"]
    return float(odom["x"]), float(odom["y"]), float(odom["yaw"])


def angle_diff(target, current):
    return math.atan2(math.sin(target - current), math.cos(target - current))


def rotate_open_loop(target_yaw, label):
    """Read yaw once, then rotate open-loop toward an absolute yaw target."""
    _, _, current_yaw = read_odom()
    error = angle_diff(target_yaw, current_yaw)

    print(
        f"[{label}] current yaw={math.degrees(current_yaw):.2f} deg, "
        f"target yaw={math.degrees(target_yaw):.2f} deg, "
        f"error={math.degrees(error):+.2f} deg",
        flush=True
    )

    if abs(error) <= YAW_DEADBAND_RAD:
        print(f"[{label}] yaw error is within deadband; skip rotation.", flush=True)
        return

    wz = math.copysign(ROTATION_SPEED_RAD_S, error)
    duration = abs(error) / ROTATION_SPEED_RAD_S
    print(
        f"[{label}] open-loop wz={wz:+.3f} rad/s, duration={duration:.2f} s",
        flush=True
    )
    mark1_ctrl(
        vx=0.0, vy=0.0, wz=wz,
        duration=duration, rate_hz=COMMAND_RATE_HZ
    )
    time.sleep(SETTLE_TIME_S)


def translate_forward_open_loop(distance_m, label):
    """Translate along current chassis +x/-x using vx only."""
    if abs(distance_m) <= MOVE_DISTANCE_DEADBAND_M:
        print(f"[{label}] distance within deadband; skip translation.", flush=True)
        return

    vx = math.copysign(TRANSLATION_SPEED_M_S, distance_m)
    duration = abs(distance_m) / TRANSLATION_SPEED_M_S

    print(
        f"[{label}] vx={vx:+.3f} m/s, distance={distance_m:+.4f} m, "
        f"duration={duration:.2f} s",
        flush=True
    )
    mark1_ctrl(
        vx=vx, vy=0.0, wz=0.0,
        duration=duration, rate_hz=COMMAND_RATE_HZ
    )
    time.sleep(SETTLE_TIME_S)


def main():
    target_x, target_y, target_yaw = load_target()

    print(f"Reference JSON: {REFERENCE_JSON}", flush=True)
    print(
        f"Installation target: x={target_x:.4f} m, y={target_y:.4f} m, "
        f"yaw={math.degrees(target_yaw):.2f} deg",
        flush=True
    )

    # Read initial position and determine the world-axis travel directions.
    current_x, current_y, _ = read_odom()
    dx = target_x - current_x
    dy = target_y - current_y

    # Stage 1: face world +X or -X, depending on the required X displacement.
    x_heading = 0.0 if dx >= 0.0 else math.pi
    rotate_open_loop(x_heading, "Stage 1 - Align for X")

    # Stage 2: move along world X using chassis vx only.
    current_x, current_y, current_yaw = read_odom()
    dx = target_x - current_x
    x_heading_error = angle_diff(x_heading, current_yaw)
    print(
        f"[Stage 2] current=({current_x:.4f}, {current_y:.4f}), "
        f"remaining world dx={dx:+.4f} m, heading residual="
        f"{math.degrees(x_heading_error):+.2f} deg",
        flush=True
    )
    # Re-align if the first timed rotation left a noticeable heading residual.
    if abs(x_heading_error) > YAW_DEADBAND_RAD:
        rotate_open_loop(x_heading, "Stage 2 - X heading trim")
    translate_forward_open_loop(dx, "Stage 2 - X translation")

    # Stage 3: face world +Y or -Y, depending on the remaining Y displacement.
    current_x, current_y, _ = read_odom()
    dy = target_y - current_y
    y_heading = math.pi / 2.0 if dy >= 0.0 else -math.pi / 2.0
    rotate_open_loop(y_heading, "Stage 3 - Align for Y")

    # Stage 4: move along world Y using chassis vx only; vy remains zero.
    current_x, current_y, current_yaw = read_odom()
    dy = target_y - current_y
    y_heading_error = angle_diff(y_heading, current_yaw)
    print(
        f"[Stage 4] current=({current_x:.4f}, {current_y:.4f}), "
        f"remaining world dy={dy:+.4f} m, heading residual="
        f"{math.degrees(y_heading_error):+.2f} deg",
        flush=True
    )
    if abs(y_heading_error) > YAW_DEADBAND_RAD:
        rotate_open_loop(y_heading, "Stage 4 - Y heading trim")
    translate_forward_open_loop(abs(dy), "Stage 4 - Y translation")

    # Stage 5: restore the recorded installation orientation.
    rotate_open_loop(target_yaw, "Stage 5 - Restore installation yaw")

    # Stage 6.1: one final yaw correction using the existing rotation settings.
    rotate_open_loop(target_yaw, "Stage 6 - Final yaw correction")

    # Stage 6.2: project the remaining world-frame position error onto the
    # current chassis X axis. The chassis yaw is held fixed during translation.
    current_x, current_y, current_yaw = read_odom()
    error_x = target_x - current_x
    error_y = target_y - current_y
    optimal_x_distance = (
        error_x * math.cos(current_yaw)
        + error_y * math.sin(current_yaw)
    )

    print(
        f"[Stage 6] current=({current_x:.4f}, {current_y:.4f}), "
        f"position error=({error_x:+.4f}, {error_y:+.4f}), "
        f"current yaw={math.degrees(current_yaw):.2f} deg",
        flush=True
    )
    print(
        f"[Stage 6] projected X compensation={optimal_x_distance:+.4f} m",
        flush=True
    )

    # X-only translation: translate_forward_open_loop sends vy=0 and wz=0.
    translate_forward_open_loop(
        optimal_x_distance,
        "Stage 6 - Final X compensation"
    )

    final_x, final_y, final_yaw = read_odom()
    residual_x = target_x - final_x
    residual_y = target_y - final_y
    residual_yaw = angle_diff(target_yaw, final_yaw)

    print(
        f"[Result] final odom=({final_x:.4f}, {final_y:.4f}, "
        f"{math.degrees(final_yaw):.2f} deg)",
        flush=True
    )
    print(
        f"[Result] residual: dx={residual_x:+.4f} m, "
        f"dy={residual_y:+.4f} m, "
        f"dyaw={math.degrees(residual_yaw):+.2f} deg",
        flush=True
    )

    error_data = {
        "reference_json": str(REFERENCE_JSON),
        "target_installation_odom": {
            "x_m": target_x,
            "y_m": target_y,
            "yaw_rad": target_yaw,
            "yaw_deg": math.degrees(target_yaw),
        },
        "stage6": {
            "odom_before_x_compensation": {
                "x_m": current_x,
                "y_m": current_y,
                "yaw_rad": current_yaw,
                "yaw_deg": math.degrees(current_yaw),
            },
            "position_error_before_x_compensation": {
                "x_m": error_x,
                "y_m": error_y,
            },
            "projected_x_compensation_m": optimal_x_distance,
        },
        "final_odom": {
            "x_m": final_x,
            "y_m": final_y,
            "yaw_rad": final_yaw,
            "yaw_deg": math.degrees(final_yaw),
        },
        "final_residual": {
            "x_m": residual_x,
            "y_m": residual_y,
            "yaw_rad": residual_yaw,
            "yaw_deg": math.degrees(residual_yaw),
            "position_error_norm_m": math.hypot(residual_x, residual_y),
        },
    }

    ERROR_JSON.parent.mkdir(parents=True, exist_ok=True)
    ERROR_JSON.write_text(json.dumps(error_data, indent=2), encoding="utf-8")
    print(f"[Result] Error report saved: {ERROR_JSON}", flush=True)


if __name__ == "__main__":
    main()
