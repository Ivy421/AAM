#!/usr/bin/env python3
"""Calculate Piper grip-hold pose compensation from Mark1 return odometry.

This script is calculation-only: it does not connect to or move the robot.
Output contains compensated joint_degrees and endpose (mm, degree).
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

ROOT = Path(os.getenv("AAM_PROJECT_ROOT", "/home/smmg/AAM")).resolve()
sys.path.insert(0, str(ROOT))

from Piper import endpose_reachability_safe as ik


# ------------------------------- Input paths --------------------------------
PICKPLACE_JSON = ROOT / "break_grip" / "pickplace" / "pick_place_endpose.json"
GRIP_REMOVAL_JSON = ROOT / "break_grip" / "pickplace" / "grip_removal.json"
RETURN_ERROR_JSON = ROOT / "break_grip" / "pickplace" / "return_to_installation_error.json"
OUTPUT_JSON = ROOT / "break_grip" / "pickplace" / "hold_grip_pose.json"

URDF_PATH = Path("/home/smmg/AAM/config/piper/piper_description.urdf")

# Chassis origin expressed in Piper arm_base_link frame, metres.
CHASSIS_ORIGIN_IN_ARM_BASE = np.array([-0.23, 0.21, 0.0], dtype=float)

# IK optimization settings.
POSITION_SCALE_M = 0.005
ROTATION_SCALE_RAD = math.radians(3.0)
MAX_NFEV = 2000


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def odom_to_transform(odom):
    """Build T_world_chassis from planar odom x/y [m], yaw [rad]."""
    x = float(odom.get("x_m", odom.get("x")))
    y = float(odom.get("y_m", odom.get("y")))
    yaw = float(odom.get("yaw_rad", odom.get("yaw")))

    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])
    T[:3, 3] = [x, y, 0.0]
    return T


def make_arm_chassis_transform():
    """Return T_arm_chassis: chassis coordinates -> Piper arm-base coordinates."""
    T = np.eye(4)
    T[:3, 3] = CHASSIS_ORIGIN_IN_ARM_BASE
    return T


def fk_endpose(model, q):
    data = model.createData()
    frame_id = model.getFrameId(ik.DEFAULT_EE_FRAME)
    M = ik.frame_pose(model, data, q, frame_id)
    return ik.se3_to_endpose(M), M


def solve_ik_from_seed(model, target_M, seed_degrees):
    """Solve IK initialized from the recorded fix_joint_degrees."""
    data = model.createData()
    frame_id = model.getFrameId(ik.DEFAULT_EE_FRAME)
    q_seed = np.deg2rad(np.asarray(seed_degrees, dtype=float).reshape(6))

    lb, ub = ik.get_safe_bounds(model)
    q_seed = np.clip(q_seed, lb, ub)

    def residual(q):
        current = ik.frame_pose(model, data, q, frame_id)
        position_error = current.translation - target_M.translation
        rotation_error = pin.log3(target_M.rotation.T @ current.rotation)
        return np.concatenate([
            position_error / POSITION_SCALE_M,
            rotation_error / ROTATION_SCALE_RAD,
        ])

    result = least_squares(
        residual,
        q_seed,
        bounds=(lb, ub),
        max_nfev=MAX_NFEV,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )

    q_solution = result.x
    achieved = ik.frame_pose(model, data, q_solution, frame_id)
    position_error_m = float(np.linalg.norm(achieved.translation - target_M.translation))
    rotation_error_rad = float(np.linalg.norm(
        pin.log3(target_M.rotation.T @ achieved.rotation)
    ))

    return {
        "q_rad": q_solution,
        "endpose": ik.se3_to_endpose(achieved).tolist(),
        "position_error_mm": position_error_m * 1000.0,
        "rotation_error_deg": math.degrees(rotation_error_rad),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickplace-json", type=Path, default=PICKPLACE_JSON)
    parser.add_argument("--grip-removal-json", type=Path, default=GRIP_REMOVAL_JSON)
    parser.add_argument("--return-error-json", type=Path, default=RETURN_ERROR_JSON)
    parser.add_argument("--output", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)
    args = parser.parse_args()

    pickplace = load_json(args.pickplace_json)
    grip_reference = load_json(args.grip_removal_json)
    return_error = load_json(args.return_error_json)

    fix_joint_degrees = pickplace["fix_joint_degrees"]

    # Original installation odom comes from grip_removal.json.
    T_WC_install = odom_to_transform(grip_reference["installation_odom"])

    # Actual final odom comes from return_to_installation_error.json.
    T_WC_return = odom_to_transform(return_error["final_odom"])

    # T_arm_chassis maps chassis-frame coordinates into Piper arm-base frame.
    T_AC = make_arm_chassis_transform()
    T_CA = np.linalg.inv(T_AC)

    ik.DEFAULT_URDF = str(args.urdf)
    model = ik.load_arm_model()
    if not model.existFrame(ik.DEFAULT_EE_FRAME):
        raise RuntimeError(f"End-effector frame not found: {ik.DEFAULT_EE_FRAME}")

    q_reference = np.deg2rad(np.asarray(fix_joint_degrees, dtype=float).reshape(6))
    data = model.createData()
    frame_id = model.getFrameId(ik.DEFAULT_EE_FRAME)
    T_AE_reference = ik.frame_pose(model, data, q_reference, frame_id)

    # Optional consistency check against the recorded fix_endpose.
    recorded_fix_endpose = pickplace.get("fix_endpose")
    fk_reference_endpose = ik.se3_to_endpose(T_AE_reference)

    # Preserve the same world-frame end-effector pose while the chassis has
    # returned to a slightly different odom pose.
    T_WE_reference = T_WC_install @ T_CA @ T_AE_reference
    T_AE_compensated = T_AC @ np.linalg.inv(T_WC_return) @ T_WE_reference

    target_M = pin.SE3(T_AE_compensated[:3, :3], T_AE_compensated[:3, 3])
    ik_result = solve_ik_from_seed(model, target_M, fix_joint_degrees)

    joint_degrees = np.rad2deg(ik_result["q_rad"]).astype(float).tolist()
    compensated_target_endpose = np.asarray(ik.se3_to_endpose(target_M), dtype=float).tolist()

    output = {
        "description": "Compensated Piper hold/grip pose; calculation only, no robot motion.",
        "source_files": {
            "pick_place_endpose_json": str(args.pickplace_json),
            "grip_removal_json": str(args.grip_removal_json),
            "return_error_json": str(args.return_error_json),
            "urdf": str(args.urdf),
        },
        "coordinate_convention": {
            "odom": "world/odom frame; x/y in metres, yaw in radians",
            "arm_endpose": "Piper arm base_link frame; xyz in mm, rpy in degrees",
            "joint_degrees": "six Piper arm joints in degrees",
            "chassis_origin_in_arm_base_m": CHASSIS_ORIGIN_IN_ARM_BASE.tolist(),
            "fixed_rotation_assumption": "Identity rotation between chassis and arm base, as used in 1_1_move_to_defects.py",
        },
        "reference_pose": {
            "fix_joint_degrees": [float(v) for v in fix_joint_degrees],
            "fk_fix_endpose": [float(v) for v in fk_reference_endpose],
            "recorded_fix_endpose": recorded_fix_endpose,
        },
        "compensated_pose": {
            "joint_degrees": [float(v) for v in joint_degrees],
            "endpose": [float(v) for v in ik_result["endpose"]],
            "target_endpose": [float(v) for v in compensated_target_endpose],
        },
        "ik_validation": {
            "achieved_endpose": [float(v) for v in ik_result["endpose"]],
            "position_error_mm": ik_result["position_error_mm"],
            "rotation_error_deg": ik_result["rotation_error_deg"],
            "optimizer_success": ik_result["optimizer_success"],
            "optimizer_message": ik_result["optimizer_message"],
            "seed_joint_degrees": [float(v) for v in fix_joint_degrees],
        },
        "base_return_error": return_error.get("final_residual"),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"[Reference] fix_joint_degrees: {fix_joint_degrees}")
    print(f"[Compensated] joint_degrees: {[round(v, 3) for v in joint_degrees]}")
    print(
        f"[IK] position error={ik_result['position_error_mm']:.3f} mm, "
        f"rotation error={ik_result['rotation_error_deg']:.3f} deg"
    )
    print(f"[Output] {args.output}")


if __name__ == "__main__":
    main()
