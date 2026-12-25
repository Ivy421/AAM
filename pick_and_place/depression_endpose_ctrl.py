"""Execute repair-block pick and fix after glue-brush task."""

import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))

from Piper.piper_ctrl import connect_right
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from Piper.endpose_reachability_safe import reachability_test, load_arm_model, frame_pose, get_safe_bounds, DEFAULT_EE_FRAME


def read_odom_once(timeout=5.0):
    import rclpy
    from nav_msgs.msg import Odometry

    rclpy.init(args=None)
    node = rclpy.create_node("installation_odom_snapshot")
    latest = {}

    def callback(msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        latest.update(x=float(p.x), y=float(p.y), yaw=float(yaw))

    node.create_subscription(Odometry, "/odom", callback, 10)
    deadline = time.monotonic() + timeout
    try:
        while not latest and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if not latest:
        raise TimeoutError("No odometry received from /odom.")
    return latest


def actual_endpose_from_joint_degrees(joint_degrees):
    model = load_arm_model()
    data = model.createData()
    frame_id = model.getFrameId(DEFAULT_EE_FRAME)
    q = np.deg2rad(np.asarray(joint_degrees, dtype=float).reshape(6))
    pose = frame_pose(model, data, q, frame_id)
    position_mm = pose.translation * 1000.0
    rpy_deg = Rotation.from_matrix(pose.rotation).as_euler("xyz", degrees=True)
    return np.r_[position_mm, rpy_deg].tolist()


def save_installation_reference(pickplace_dir, piper):
    # Capture the robot's measured joint state at the installed pose.
    joint_degrees = np.asarray(piper.get_joint(), dtype=float).reshape(6).tolist()
    endpose = actual_endpose_from_joint_degrees(joint_degrees)
    odom = read_odom_once()

    reference = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "installation_odom": odom,
        "installation_joint_degrees": joint_degrees,
        "installation_endpose": endpose,
        "odom_frame": "odom",
        "joint_unit": "degree",
        "endpose_unit": ["mm", "mm", "mm", "degree", "degree", "degree"],
        "grip_removal_status": "pending",
    }
    output_path = pickplace_dir / "grip_removal_reference.json"
    output_path.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved installation reference: {output_path}")


TRAVEL_SPEED = 15
APPROACH_SPEED = 8
GRAB_SPEED = 5
LEAVE_SPEED = 8
FIX_SPEED = 5
RETREAT_SPEED = 8

GRIPPER_CLOSE_MM = 0
GRIPPER_OPEN_MM = 30
GRIPPER_FORCE = 1.5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path): return json.loads(path.read_text(encoding="utf-8"))


def move_joint(piper, joints, speed):
    piper.set_speed(speed)
    piper.move_joint(*joints)

def move_line(piper, endpose, speed):
    piper.set_speed(speed)
    piper.move_line(*endpose)

def main():
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    pickplace_dir = run_dir / "pickplace"

    glue_pick = load_json(pickplace_dir / "glue_brush_pick_endpose.json")
    repair = load_json(pickplace_dir / "pick_place_endpose.json")

    glue_prepick = glue_pick["prepick_joint_degrees"]
    grab_joint = repair["grab_joint_degrees"]
    grab_endpose = repair['grab_endpose']
    leave_endpose = grab_endpose
    leave_endpose[2] +=20
    leave_clearance = repair["leave_clearance_joint_degrees"]
    pre_fix_joint = repair["pre_fix_joint_degrees"]
    fix_joint = repair["fix_joint_degrees"]
    fix_endpose = repair['fix_endpose']

    if not grab_joint or not fix_joint: raise RuntimeError("Grab or fix joint degrees are invalid.")
    if not pre_fix_joint: raise RuntimeError("pre_fix_joint_degrees is invalid.")

    printer_clearance = list(grab_joint)
    printer_clearance[0] = 110.0

    brush_clearance = list(printer_clearance)
    brush_clearance[0] = 85.0
    brush_clearance[1] = 70.0

    fix_clearance1 = brush_clearance
    fix_clearance1[0] = 45


    fix_clearance = list(fix_joint)
    fix_clearance[1] = 80.0
    fix_clearance[2] = -40.0

    piper = connect_right()

    try:
        piper.clear_error(clear_gripper=False)
        piper.enable()

        print('move to safe grab clearance')
        current_joint = piper.get_joint()
        current_joint[0] = grab_joint[0]
        current_joint[4] = 60
        current_joint[5] = grab_joint[5]
        move_joint(piper, current_joint, TRAVEL_SPEED)
        time.sleep(3)

        print("Move to grab")
        piper.move_gripper(GRIPPER_OPEN_MM, GRIPPER_FORCE )
        move_joint(piper, grab_joint, GRAB_SPEED)
        time.sleep(6)

        print("夹住 repair model")
        piper.move_gripper(GRIPPER_CLOSE_MM, force=GRIPPER_FORCE)
        time.sleep(0.5)

        print('pull up model')
        move_line(piper, leave_endpose, TRAVEL_SPEED)
        time.sleep(3)

        print("Move to brush clearance")
        move_joint(piper, current_joint, TRAVEL_SPEED)  #brush_clearance
        time.sleep(3)


        print("Move to fix clearance 1")
        move_joint(piper, fix_clearance1, TRAVEL_SPEED)
        time.sleep(5)

        #print("Move to brush avoidance clearance")
        #measured = piper.get_joint()
        #if measured is None or len(measured) != 6 or not np.isfinite(measured[5]):
        #    raise RuntimeError("Cannot read current J6 for brush clearance.")
        #brush_avoidance = [90.0, 70.0, -70.0, 0.0, 60.0, float(measured[5])]
        #move_joint(piper, brush_avoidance, TRAVEL_SPEED)
        #time.sleep(2)

        print("Move to fix clearance")
        move_joint(piper, fix_clearance, TRAVEL_SPEED)
        time.sleep(3)

        print("Move to pre-fix")
        move_joint(piper, pre_fix_joint, APPROACH_SPEED)
        time.sleep(3)

        print("Install repair model")
        #move_joint(piper, fix_joint, FIX_SPEED)
        move_line(piper, fix_endpose, FIX_SPEED)
        time.sleep(5)

        print("Save installation odom, actual joint degrees, and endpose")
        save_installation_reference(pickplace_dir, piper)

        print("PHYSICAL INSTALLATION COMPLETE, waiting for repair block curing....")
        for i in range (20):
            time.sleep(2)
            print(".")

    finally:
        piper.disconnect()


if __name__ == "__main__":
    main()
