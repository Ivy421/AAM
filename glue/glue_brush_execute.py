"""Execute a saved brush plan without camera capture or IK optimization."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TRAVEL_SPEED = 20
CONTACT_SPEED = 5
SWEEP_SPEED = 6

GRIPPER_HOLD_MM = 0.0
GRIPPER_OPEN_MM = 30.0
GRIPPER_FORCE = 1.8

PICK_ABOVE_Z_MM = 40.0

SAFE_JOINT1 = 0
SAFE_JOINT1_DEG = 45
SAFE_JOINT2 = 1
SAFE_JOINT2_DEG = 65
SAFE_JOINT3 = 2
SAFE_JOINT3_DEG = -55


def execute_grasp(piper, pick):
    prepick_joint_degrees = pick["prepick_joint_degrees"]
    if prepick_joint_degrees is None:
        print("No pre-pick IK. Using the capture pose for retreat.")
        prepick_joint_degrees = piper.get_joint()
        require_pose(prepick_joint_degrees, "capture joints")
    joint_degrees = pick["joint_degrees"]
    # 1. Open gripper to 40 mm
    print('move to pre-pick brush')
    piper.move_gripper(
        40,
        force=1.5,
    )

    # 2. Move to pre-pick pose
    piper.set_speed(20)

    if pick["prepick_joint_degrees"] is not None:
        piper.move_joint(*prepick_joint_degrees)
        time.sleep(3)

    # 3. Slowly move to grasp pose
    piper.set_speed(4)
    print('move to pick brush')
    if pick["prepick_joint_degrees"] is None:
        move_direct(piper, joint_degrees)
    else:
        piper.move_joint(*joint_degrees)
        time.sleep(2)

    # Close gripper
    piper.move_gripper(
        0,
        force=1.5,
    )
    time.sleep(0.5)

    print('pull up brush')
    if pick["prepick_joint_degrees"] is None:
        move_direct(piper, prepick_joint_degrees)
    else:
        piper.move_joint(*prepick_joint_degrees)
        time.sleep(3)
    return prepick_joint_degrees


def move_direct(piper, joints):
    """Longer joint moves without a pre-pose need feedback before the next action."""
    piper.move_joint(*joints)
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        current = piper.get_joint()
        if current is not None and np.max(np.abs(np.subtract(current, joints))) < 1.0:
            time.sleep(0.5)
            return
        time.sleep(0.1)
    piper.stop()
    raise RuntimeError("Timed out waiting for the direct joint move.")


def move_joint(piper, joints):
    piper.move_joint(*joints)


def move_line(piper, endpose):
    piper.move_line(*endpose)


# ============================================================
# Initial motion
# ============================================================

def prepare_after_pick(piper, brush_pick):
    pick_endpose = np.asarray(brush_pick["endpose"], dtype=float)
    above_pick = pick_endpose.copy()
    above_pick[2] += PICK_ABOVE_Z_MM

    # Skip the legacy 40 mm waypoint when IK only found a shorter lift.
    if (brush_pick["prepick_joint_degrees"] is not None
            and brush_pick["prepick_endpose"][2] >= above_pick[2] - 1e-3):
        print("Move to transfer height")
        move_line(piper, above_pick.tolist())
        time.sleep(1)

    current_joint = list(piper.get_joint())
    current_joint[SAFE_JOINT2] = SAFE_JOINT2_DEG
    current_joint[SAFE_JOINT3] = SAFE_JOINT3_DEG
    move_joint(piper, current_joint)
    time.sleep(1)
    current_joint[SAFE_JOINT1] = SAFE_JOINT1_DEG
    move_joint(piper, current_joint)
    time.sleep(1)


# ============================================================
# Segment execution
# ============================================================

def execute_segments(piper, segments):
    for segment in segments:
        print(f"Executing segment {segment['segment_id']}", flush=True)
        if segment["pre_app_reachable"]:
            retreat = segment["pre_app_joint_degrees"]
            piper.set_speed(TRAVEL_SPEED)
            move_joint(piper, retreat)
            time.sleep(5)
        else:
            # Return to the preceding joint pose after a direct approach.
            retreat = piper.get_joint()
            require_pose(retreat, "current joints")
            print("No pre-contact IK. Direct contact and retreat at contact speed.")

        piper.set_speed(CONTACT_SPEED)
        if segment["pre_app_reachable"]:
            move_line(piper, segment["contact_endpose"])
            time.sleep(3)
        else:
            move_direct(piper, segment["contact_joint_degrees"])
        if segment["sweep_enabled"]:
            piper.set_speed(SWEEP_SPEED)
            for key in ("sweep_start_endpose", "sweep_end_endpose", "contact_endpose"):
                move_line(piper, segment[key])
                time.sleep(2)

        piper.set_speed(TRAVEL_SPEED if segment["pre_app_reachable"] else CONTACT_SPEED)
        if segment["pre_app_reachable"]:
            move_joint(piper, retreat)
            time.sleep(5)
        else:
            move_direct(piper, retreat)


def return_brush(piper, brush_pick, retreat):
    if brush_pick["prepick_joint_degrees"] is None:
        piper.set_speed(10)
        move_direct(piper, retreat)
        piper.set_speed(5)
        move_direct(piper, brush_pick["joint_degrees"])
        piper.move_gripper(GRIPPER_OPEN_MM, force=GRIPPER_FORCE)
        time.sleep(0.5)
        move_direct(piper, retreat)
        return

    piper.set_speed(10)

    print("\nReturn to pre-pick")
    safe_joint = list(brush_pick["joint_degrees"])
    safe_joint[SAFE_JOINT2] = SAFE_JOINT2_DEG
    safe_joint[SAFE_JOINT3] = SAFE_JOINT3_DEG

    move_joint(piper, safe_joint)
    time.sleep(6)
    #piper.set_speed(10)
    move_joint(piper, brush_pick["prepick_joint_degrees"])
    time.sleep(3)

    print("Return to pick")
    piper.set_speed(CONTACT_SPEED)
    move_line(piper, brush_pick["endpose"])
    time.sleep(1)
    print("Open gripper")
    piper.move_gripper(GRIPPER_OPEN_MM, force=GRIPPER_FORCE)
    time.sleep(0.5)

    move_joint(piper, brush_pick["prepick_joint_degrees"])
    time.sleep(1)
    move_joint(piper, safe_joint)
    time.sleep(2)


def require_pose(values, name):
    if (not isinstance(values, list) or len(values) != 6
            or not np.isfinite(np.asarray(values, dtype=float)).all()):
        raise ValueError(f"Invalid {name}")


def validate_plan(pick, plan):
    if plan.get("brush_pick") != pick:
        raise ValueError("Brush pose differs from the one used for planning.")
    if pick["prepick_joint_degrees"] is not None:
        require_pose(pick["prepick_joint_degrees"], "prepick joints")
        require_pose(pick["prepick_endpose"], "prepick endpose")
    for key in ("joint_degrees", "endpose"):
        require_pose(pick.get(key), key)
    segments = []
    for segment in plan["segments"]:
        if not segment.get("contact_reachable"):
            continue
        require_pose(segment.get("contact_joint_degrees"), "contact joints")
        if segment["pre_app_reachable"]:
            require_pose(segment.get("pre_app_joint_degrees"), "pre-contact joints")
        if segment["sweep_enabled"]:
            if not (segment["sweep_start_reachable"] and segment["sweep_end_reachable"]):
                segment["sweep_enabled"] = False
            else:
                for key in ("sweep_start_endpose", "sweep_end_endpose", "contact_endpose"):
                    require_pose(segment.get(key), key)
        segments.append(segment)
    if not segments:
        raise RuntimeError("No reachable contact. Brush will not be picked.")
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.expanduser().resolve() / "pickplace"
    pick = json.loads((directory / "glue_brush_pick_endpose.json").read_text(encoding="utf-8"))
    plan = json.loads((directory / "glue_applicate_endpose_brush.json").read_text(encoding="utf-8"))
    segments = validate_plan(pick, plan)

    from Piper.piper_ctrl import connect_right
    piper = connect_right()
    try:
        piper.clear_error()
        piper.enable()
        retreat = execute_grasp(piper, pick)
        prepare_after_pick(piper, pick)
        execute_segments(piper, segments)
        return_brush(piper, pick, retreat)
    finally:
        piper.disconnect()


if __name__ == "__main__":
    main()
