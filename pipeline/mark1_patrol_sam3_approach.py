"""Run continuous Mark1 patrol, then locate and approach the first Gemini hit."""

import argparse
from collections import deque
from importlib import import_module
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline.mark1_continuous_patrol import interrupt_on_sigterm, run_motion

# In the reference planner, the chassis origin is (-0.23, +0.21, 0) in
# Piper base_link, with parallel axes. Convert arm points into chassis by
# subtracting that origin. All translations here are in meters.
CHASSIS_T_ARMBASE = np.array([
    [1.0, 0.0, 0.0, 0.23],
    [0.0, 1.0, 0.0, -0.21],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])
PIPER_SETTLE_TOLERANCE_DEG = 2.0
MIN_TRANSLATION_DURATION = 0.5


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def load_hand_eye(path):
    transform = np.load(path, allow_pickle=False)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("ecT must be a finite 4x4 matrix in meters.")
    r = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-3)
        or not np.isclose(np.linalg.det(r), 1.0, atol=1e-3)
    ):
        raise ValueError("ecT is not a rigid transform.")
    return transform


def read_arm_snapshot(piper, timeout=2.0):
    from scipy.spatial.transform import Rotation

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        joints, pose = piper.get_joint(), piper.get_endpose()
        if joints is not None and pose is not None:
            joints, pose = np.asarray(joints, dtype=float), np.asarray(pose, dtype=float)
            if joints.shape == pose.shape == (6,) and np.isfinite(np.r_[joints, pose]).all():
                transform = np.eye(4)
                # Piper project wrapper reports flange xyz in mm and rpy in deg.
                transform[:3, 3] = pose[:3] / 1000.0
                transform[:3, :3] = Rotation.from_euler("xyz", pose[3:], degrees=True).as_matrix()
                return joints, transform
        time.sleep(0.05)
    raise TimeoutError("Could not read right Piper joints and flange pose.")


def require_fixed_arm(piper, capture_joints):
    actual, _ = read_arm_snapshot(piper)
    if np.any(np.abs(actual - capture_joints) > PIPER_SETTLE_TOLERANCE_DEG):
        raise RuntimeError("Piper moved during screening. The capture camera pose cannot be reused.")


def reset_side_view_arm(piper, capture_joints):
    target = capture_joints.copy()
    target[0] = 0.0
    piper.enable()
    piper.set_speed(20)
    piper.move_joint(*target.tolist())
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        actual = piper.get_joint()
        if actual is not None and np.max(np.abs(np.asarray(actual) - target)) <= PIPER_SETTLE_TOLERANCE_DEG:
            return
        time.sleep(0.1)
    raise TimeoutError("Piper did not settle at J1=0 after side-view approach.")


def await_segmentation_prompts(run_dir, frame_id, timeout):
    path = run_dir / "segmentation_prompts.json"
    deadline = time.monotonic() + timeout
    print(f"Waiting for Gemini segmentation prompts for frame {frame_id}.", flush=True)
    while True:
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No segmentation prompts after {timeout:g} s for frame {frame_id}.")
            time.sleep(0.05)
            continue
        if result.get("frame_id") != frame_id:
            raise ValueError("Segmentation prompts refer to a different frame.")
        if result.get("status") != "ok":
            raise RuntimeError(f"Gemini segmentation prompt generation failed: {result.get('error')}")
        return path, result


def select_mask_at_point(masks, scores, shape, point, min_score):
    x, y = point
    scores = np.asarray(scores).reshape(-1)
    masks = np.asarray(masks)
    if not scores.size:
        return None
    if masks.ndim == 2 and scores.size == 1:
        masks = masks[None]
    if len(masks) != len(scores):
        raise ValueError("SAM3 mask and score counts differ.")
    for index in np.argsort(scores)[::-1]:
        score = float(scores[index])
        if not math.isfinite(score) or score < min_score:
            continue
        mask = np.squeeze(masks[index]) > 0
        if mask.shape == shape and mask[y, x]:
            return mask, score
    return None


def segment_frame(image_path, prompts_path, mask_path, checkpoint, min_score):
    import cv2
    from PIL import Image
    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    from AI_models.gemini import validate_prompts

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    options = {"enable_inst_interactivity": True}
    if checkpoint:
        options.update(checkpoint_path=str(checkpoint), load_from_HF=False)
    with Image.open(image_path) as image, torch.inference_mode():
        if (prompts["image_width"], prompts["image_height"]) != image.size:
            raise ValueError("Gemini prompt image size does not match the original RGB frame.")
        validate_prompts(prompts, image.width, image.height)
        point = prompts["point_prompt"]
        shape = (image.height, image.width)
        model = build_sam3_image_model(**options)
        processor = Sam3Processor(model)
        state = processor.set_image(image.convert("RGB"))
        selected = None
        for mode in ("short_prompt", "long_prompt"):
            processor.reset_all_prompts(state)
            result = processor.set_text_prompt(state=state, prompt=prompts[mode])
            selected = select_mask_at_point(
                result["masks"].detach().float().cpu().numpy(),
                result["scores"].detach().float().cpu().numpy(),
                shape, point, min_score,
            )
            if selected is not None:
                break
        if selected is None:
            mode = "point_prompt"
            processor.reset_all_prompts(state)
            masks, scores, _ = model.predict_inst(
                state, point_coords=np.asarray([point], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32), multimask_output=True,
            )
            selected = select_mask_at_point(masks, scores, shape, point, min_score)
        if selected is None:
            raise ValueError("SAM3 produced no mask above the score threshold containing the Gemini point.")
        mask, score = selected
        _, regions = cv2.connectedComponents(mask.astype(np.uint8))
        x, y = point
        mask = regions == regions[y, x]
    if not cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255):
        raise OSError(f"Failed to save {mask_path}")
    print(f"SAM3 selected {mode}, mask score: {score:.3f}", flush=True)


def center_from_depth(mask, raw_depth, config):
    import cv2

    k = config["color_intrinsic"]
    if mask.shape != raw_depth.shape or mask.shape != (k["height"], k["width"]):
        raise ValueError("Mask and color-aligned depth dimensions do not match.")
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    if n < 2:
        raise ValueError("SAM3 mask is empty.")
    component = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    inner = cv2.erode(component.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    depth_m = raw_depth.astype(float) * float(config["depth_scale"])
    valid = inner & np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 3.0)
    rows, cols = np.nonzero(valid)
    if rows.size < 50:
        raise ValueError(f"Only {rows.size} valid depth pixels inside the SAM3 mask.")
    z = depth_m[rows, cols]
    center_z = np.median(z)
    keep = np.abs(z - center_z) <= max(0.03, 3 * np.median(np.abs(z - center_z)))
    if int(keep.sum()) < 50:
        raise ValueError("Too few depth inliers after removing depth outliers.")
    z, cols, rows = z[keep], cols[keep], rows[keep]
    return np.median(np.column_stack([
        (cols - k["ppx"]) * z / k["fx"],
        (rows - k["ppy"]) * z / k["fy"],
        z,
    ]), axis=0)


def pose_at(history, capture_ns, max_skew_s=0.20):
    before = after = None
    for sample in history:
        if sample[0] <= capture_ns:
            before = sample
        if sample[0] >= capture_ns:
            after = sample
            break
    nearest = min((p for p in (before, after) if p is not None),
                  key=lambda p: abs(p[0] - capture_ns), default=None)
    limit_ns = max_skew_s * 1e9
    if nearest is None or abs(nearest[0] - capture_ns) > limit_ns:
        raise ValueError("No fresh /odom sample near the detected RGB-D frame.")
    if before and after and 0 < after[0] - before[0] <= 2 * limit_ns:
        alpha = (capture_ns - before[0]) / (after[0] - before[0])
        p, q = np.array(before[2:]), np.array(after[2:])
        delta = q - p
        delta[2] = wrap(delta[2])
        return p + alpha * delta
    return np.array(nearest[2:])


def plan_target(center_cam, armbase_t_camera, capture_pose, j1_deg):
    # Match the reference's side-view test. Front and slightly oblique views
    # keep their current camera orientation; side views end at arm J1=0.
    side_view = abs(j1_deg) > 45.0
    turn = math.radians(j1_deg) if side_view else 0.0
    center_chassis = (CHASSIS_T_ARMBASE @ armbase_t_camera @ np.r_[center_cam, 1.0])[:3]
    center_odom = np.r_[
        capture_pose[:2] + rotation(capture_pose[2]) @ center_chassis[:2],
        center_chassis[2],
    ]
    undo_j1 = np.eye(4)
    undo_j1[:2, :2] = rotation(-turn)
    target_camera = CHASSIS_T_ARMBASE @ undo_j1 @ armbase_t_camera
    return center_odom, target_camera, turn


def alignment_move(center_odom, target_camera, base_pose):
    center = np.r_[rotation(-base_pose[2]) @ (center_odom[:2] - base_pose[:2]), center_odom[2]]
    camera_center = target_camera[:3, 3]
    optical_axis = target_camera[:3, 2]
    relative = center - camera_center
    if abs(optical_axis[2]) < 1e-6:
        distance = float(relative @ optical_axis)
    else:
        distance = relative[2] / optical_axis[2]
    if distance <= 0:
        raise ValueError("Target would lie behind the planned camera optical axis.")
    return (center - (camera_center + distance * optical_axis))[:2]


def require_xy_limit(move_xy, args):
    if not np.isfinite(move_xy).all() or np.linalg.norm(move_xy) > args.max_approach:
        raise ValueError(f"Required XY translation {move_xy.tolist()} exceeds --max-approach.")


def print_translation(stage, move_xy):
    dx, dy = move_xy
    print(f"{stage}: dx={dx:+.4f} m, dy={dy:+.4f} m "
          f"(total={np.linalg.norm(move_xy):.4f} m)", flush=True)


def make_open_loop_translation(move_xy, args):
    """Match 1_1_move_to_defects: share one duration between the two axes."""
    dx, dy = map(float, move_xy)
    duration = max(
        abs(dx) / args.approach_speed_x,
        abs(dy) / args.approach_speed_y,
        MIN_TRANSLATION_DURATION,
    )
    if args.approach_speed is not None:
        duration = max(duration, math.hypot(dx, dy) / args.approach_speed)
    return {
        "vx": dx / duration, "vy": dy / duration, "wz": 0.0,
        "duration": duration, "rate_hz": args.rate_hz,
    }


def goto_target(base, center_odom, target_camera, stopped_pose, turn, args, read_pose, plan):
    """Use odom for the turn and one XY replan, then translate open loop."""
    tolerance = math.radians(3)
    limit = math.radians(args.max_turn_deg)
    if abs(turn) > limit:
        raise ValueError("Required turn exceeds --max-turn-deg.")
    yaw_goal = wrap(stopped_pose[2] + turn)
    period = 1.0 / args.rate_hz
    if turn:
        deadline = time.monotonic() + 2 * abs(turn) / args.turn_speed + 3
        try:
            while True:
                pose = read_pose()
                error = wrap(yaw_goal - pose[2])
                if abs(error) <= tolerance:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Mark1 approach turn timed out.")
                base.send_cmd(wz=float(np.clip(1.5 * error, -args.turn_speed, args.turn_speed)))
                time.sleep(period)
        finally:
            base.stop()

    # Real chassis XY can shift during rotation, so recompute after the turn.
    after_turn = read_pose(settle=0.25)
    move_xy = alignment_move(center_odom, target_camera, after_turn)
    plan["actual_translation_start_odom"] = after_turn.tolist()
    plan["recomputed_move_xy_m"] = move_xy.tolist()
    label = "XY 2/2 after actual turn" if turn else "XY 2/2 before translation (no turn)"
    print_translation(label, move_xy)
    require_xy_limit(move_xy, args)
    if np.linalg.norm(move_xy) <= 1e-6:
        print("Open-loop translation skipped: no XY motion required.", flush=True)
        return

    motion = make_open_loop_translation(move_xy, args)
    plan["open_loop_translation_command"] = motion
    print(f"Open-loop translation: vx={motion['vx']:+.4f} m/s, "
          f"vy={motion['vy']:+.4f} m/s, duration={motion['duration']:.3f} s", flush=True)
    base.move_for_velocity(**motion)


def run_mark1(args, hand_eye):
    import cv2
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from Piper.piper_ctrl import connect_right

    controller = import_module(args.control_module).Mark1BaseController
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, interrupt_on_sigterm)
    base = None
    piper = None
    try:
        piper = connect_right(with_gripper=False)
        capture_joints, arm_t_flange = read_arm_snapshot(piper)
        armbase_t_camera = arm_t_flange @ hand_eye
        base = controller()
        history = deque(maxlen=4000)

        def on_odom(msg):
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            history.append((time.time_ns(), time.monotonic(), p.x, p.y, yaw))

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        base.create_subscription(Odometry, "/odom", on_odom, qos)

        def spin(node, timeout_sec=0.0):
            rclpy.spin_once(node, timeout_sec=timeout_sec)
            rclpy.spin_once(node, timeout_sec=0.0)

        def read_pose(settle=0.0):
            start = time.monotonic()
            deadline = start + 0.8 + settle
            while rclpy.ok() and time.monotonic() < deadline:
                spin(base, timeout_sec=0.03)
                if history and history[-1][1] >= start + settle:
                    pose = np.array(history[-1][2:])
                    if np.isfinite(pose).all():
                        return pose
            raise TimeoutError("No fresh finite /odom during approach.")

        print(f"Waiting for /odom and RGB-D frames in {args.run_dir}; "
              f"Piper J1={capture_joints[0]:.2f} deg", flush=True)
        if args.ready_file:
            args.ready_file.touch(exist_ok=False)
        reason, detection = run_motion(base, args, spin, rclpy.ok)
        if args.result_file:
            args.result_file.write_text(json.dumps({
                "stop_reason": reason,
                "frame_id": detection["frame_id"] if detection else None,
            }), encoding="utf-8")
        if reason != "defect_detected":
            print(json.dumps({"stop_reason": reason}), flush=True)
            return
        print(json.dumps({"stop_reason": reason, "frame_id": detection["frame_id"]}), flush=True)

        read_pose(settle=0.25)
        capture_pose = pose_at(history, detection["host_received_ns"])
        require_fixed_arm(piper, capture_joints)
        prompts_path, prompts = await_segmentation_prompts(
            args.run_dir, detection["frame_id"], args.prompt_wait_timeout,
        )
        rgb = args.run_dir / detection["rgb_path"]
        depth = args.run_dir / detection["depth_path"]
        mask_path = args.run_dir / "sam3_mask.png"
        command = [
            args.sam3_python, str(Path(__file__).resolve()), "segment",
            str(rgb), str(prompts_path), str(mask_path),
            "--min-score", str(args.min_score),
        ]
        if args.sam3_checkpoint:
            command.extend(["--checkpoint", str(args.sam3_checkpoint.resolve())])
        subprocess.run(command, check=True)
        # The calibration file is produced locally by camera_functions.save_config.
        config = np.load(args.run_dir / "camera_config.npy", allow_pickle=True).item()
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError("Could not read the SAM3 mask.")
        center = center_from_depth(mask, np.load(depth, allow_pickle=False), config)
        target, target_camera, turn = plan_target(center, armbase_t_camera, capture_pose, capture_joints[0])
        if not np.isfinite(target).all():
            raise ValueError("Computed target coordinates are invalid.")
        stopped_pose = read_pose(settle=0.25)
        expected_pose = stopped_pose.copy()
        expected_pose[2] = wrap(expected_pose[2] + turn)
        move_xy = alignment_move(target, target_camera, expected_pose)
        print_translation("XY 1/2 before turn (planned)", move_xy)
        plan = {
            "frame_id": detection["frame_id"],
            "defect_text_prompt": prompts["long_prompt"],
            "segmentation_prompts": {
                key: prompts[key] for key in ("short_prompt", "long_prompt", "point_prompt")
            },
            "capture_pose_odom": capture_pose.tolist(),
            "capture_armbase_t_flange_m": arm_t_flange.tolist(),
            "stopped_pose_odom": stopped_pose.tolist(),
            "object_center_camera_m": center.tolist(),
            "target_xyz_odom_m": target.tolist(),
            "target_camera_center_chassis_m": target_camera[:3, 3].tolist(),
            "target_camera_optical_axis_chassis": target_camera[:3, 2].tolist(),
            "inspection_j1_deg": float(capture_joints[0]),
            "alignment_mode": "yaw_then_xy" if turn else "xy_only",
            "turn_deg": math.degrees(turn),
            "planned_move_xy_m": move_xy.tolist(),
            "approach_status": "planned",
        }
        plan_path = args.run_dir / "approach_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.execute_approach:
            plan["approach_status"] = "motion_error"
            try:
                require_fixed_arm(piper, capture_joints)
                require_xy_limit(move_xy, args)
                goto_target(base, target, target_camera, stopped_pose, turn, args, read_pose, plan)
                if turn:
                    reset_side_view_arm(piper, capture_joints)
                plan["approach_status"] = "open_loop_completed"
            finally:
                plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(plan, ensure_ascii=False), flush=True)
    finally:
        try:
            if base is not None:
                if rclpy.ok():
                    base.stop()
                base.destroy_node()
        finally:
            try:
                if piper is not None:
                    piper.disconnect()
            finally:
                rclpy.try_shutdown()


def main():
    if sys.argv[1:2] == ["segment"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("image", type=Path)
        parser.add_argument("prompts", type=Path)
        parser.add_argument("mask", type=Path)
        parser.add_argument("--checkpoint", type=Path)
        parser.add_argument("--min-score", type=float, default=0.4)
        args = parser.parse_args(sys.argv[2:])
        segment_frame(args.image, args.prompts, args.mask, args.checkpoint, args.min_score)
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path,
                        default=Path(os.getenv("AAM_PROJECT_ROOT", "/home/smmg/AAM")))
    parser.add_argument("--hand-eye", type=Path,
                        help="Override config/calibration/right_camera/ecT.npy")
    parser.add_argument("--control-module", default="motion_ctrl")
    parser.add_argument("--vx", type=float, default=0.05)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--rate-hz", type=float, default=20)
    parser.add_argument("--startup-timeout", type=float, default=45)
    parser.add_argument("--sam3-python", default=sys.executable)
    parser.add_argument("--sam3-checkpoint", type=Path)
    parser.add_argument("--min-score", type=float, default=0.4)
    parser.add_argument("--prompt-wait-timeout", type=float, default=45.0)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--execute-approach", action="store_true")
    parser.add_argument("--max-approach", type=float, default=0.40)
    parser.add_argument("--max-turn-deg", type=float, default=120)
    parser.add_argument("--approach-speed-x", type=float, default=0.08)
    parser.add_argument("--approach-speed-y", type=float, default=0.06)
    parser.add_argument("--approach-speed", type=float,
                        help="Optional additional XY speed magnitude cap in m/s")
    parser.add_argument("--turn-speed", type=float, default=0.12)
    args = parser.parse_args()
    for value in (
        args.vx, args.duration, args.rate_hz, args.startup_timeout,
        args.max_approach, args.max_turn_deg, args.approach_speed_x, args.approach_speed_y,
        args.turn_speed,
        args.prompt_wait_timeout,
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error("Motion parameters must be positive and finite.")
    if args.approach_speed is not None and (
        not math.isfinite(args.approach_speed) or args.approach_speed <= 0
    ):
        parser.error("--approach-speed must be positive and finite.")
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1.")
    args.run_dir = args.run_dir.resolve()
    if args.run_dir.exists():
        parser.error("Use a fresh run directory and start the Mark1 process first.")
    if args.sam3_checkpoint and not args.sam3_checkpoint.is_file():
        parser.error("SAM3 checkpoint file is missing.")
    sys.path.append(str(args.project_root.resolve()))
    ec_path = args.hand_eye or args.project_root / "config/calibration/right_camera/ecT.npy"
    run_mark1(args, load_hand_eye(ec_path))


if __name__ == "__main__":
    main()
