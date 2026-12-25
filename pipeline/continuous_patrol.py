"""Run the continuous screening and Mark1 workers as one patrol stage."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.mark1_patrol_sam3_approach import CHASSIS_T_ARMBASE


def add_continuous_arguments(parser, root):
    parser.add_argument("--patrol-vx", type=float, default=0.05)
    parser.add_argument("--patrol-duration", type=float, default=25.0)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--max-approach", type=float, default=0.40)
    parser.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL"))
    parser.add_argument("--gemini-python")
    parser.add_argument("--sam3-python")
    parser.add_argument("--sam3-checkpoint", type=Path)
    parser.set_defaults(hand_eye=root / "config/calibration/right_camera/ecT.npy")


def validate_continuous_arguments(parser, args):
    fields = (args.patrol_vx, args.patrol_duration, args.sample_interval, args.max_approach)
    if any(not math.isfinite(value) or value <= 0 for value in fields):
        parser.error("Continuous patrol speed, duration, sampling interval and approach bound must be positive.")
    if not args.dry_run:
        if not args.gemini_model:
            parser.error("Set --gemini-model or GEMINI_MODEL.")
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            parser.error("Set GEMINI_API_KEY or GOOGLE_API_KEY.")
        if not args.hand_eye.is_file():
            parser.error(f"Hand-eye calibration not found: {args.hand_eye}")


def continuous_cli_args(args):
    result = []
    for field in ("patrol_vx", "patrol_duration", "sample_interval", "max_approach",
                  "gemini_model", "gemini_python", "sam3_python", "sam3_checkpoint"):
        value = getattr(args, field)
        if value is not None:
            if isinstance(value, Path):
                value = value.resolve()
            result.extend([f"--{field.replace('_', '-')}", str(value)])
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stop_worker(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_continuous_patrol(root, trial, args):
    trial = trial.resolve()
    capture_dir = trial / "continuous_patrol"
    ready = trial / "mark1_ready"
    result = trial / "mark1_patrol_result.json"
    hand_eye = args.hand_eye.resolve()
    stamp_options = {"cwd": str(root), "start_new_session": True}
    motion_command = [
        sys.executable, str(root / "pipeline/mark1_patrol_sam3_approach.py"),
        "--project-root", str(root), "--run-dir", str(capture_dir),
        "--control-module", "Mark1.motion_ctrl", "--execute-approach",
        "--vx", str(args.patrol_vx), "--duration", str(args.patrol_duration),
        "--ready-file", str(ready), "--result-file", str(result),
        "--hand-eye", str(hand_eye), "--max-approach", str(args.max_approach),
    ]
    if args.sam3_python:
        motion_command.extend(["--sam3-python", args.sam3_python])
    if args.sam3_checkpoint:
        motion_command.extend(["--sam3-checkpoint", str(args.sam3_checkpoint.resolve())])
    capture_command = [
        args.gemini_python or sys.executable,
        str(root / "pipeline/continuous_patrol_screening_first_hit.py"),
        "--out-dir", str(capture_dir), "--model", args.gemini_model,
        "--batch-size", "1", "--sample-interval", str(args.sample_interval),
        "--duration", str(args.patrol_duration + 5),
    ]
    if args.dry_run:
        print("DRY RUN Mark1:", motion_command, flush=True)
        print("DRY RUN Gemini:", capture_command, flush=True)
        return {"stop_reason": "dry_run"}

    motion = subprocess.Popen(motion_command, **stamp_options)
    capture = None
    try:
        startup_deadline = time.monotonic() + 45
        while not ready.exists():
            if motion.poll() is not None:
                raise RuntimeError(f"Mark1 worker exited before ready: {motion.returncode}")
            if time.monotonic() >= startup_deadline:
                raise TimeoutError("Mark1 worker did not become ready.")
            time.sleep(0.05)
        capture = subprocess.Popen(capture_command, **stamp_options)
        stage_deadline = time.monotonic() + args.patrol_duration + 240
        while motion.poll() is None:
            if capture.poll() not in (None, 0):
                raise RuntimeError(f"Gemini/camera worker failed: {capture.returncode}")
            if time.monotonic() >= stage_deadline:
                raise TimeoutError("Continuous patrol/approach stage exceeded its time limit.")
            time.sleep(0.05)
        if motion.returncode != 0:
            raise RuntimeError(f"Mark1/SAM3 worker failed: {motion.returncode}")
        if capture.poll() not in (None, 0):
            raise RuntimeError(f"Gemini/camera worker failed: {capture.returncode}")
        recorded = read_json(result)
        if recorded["stop_reason"] == "duration_reached":
            stop_worker(capture)
            batches = capture_dir / "batches.jsonl"
            rows = [json.loads(line) for line in batches.read_text().splitlines(keepends=True)
                    if line.endswith("\n") and line.strip()] if batches.exists() else []
            pending = set()
            rows_by_frame = {frame for row in rows for frame in row["frame_ids"]}
            frames = capture_dir / "frames.jsonl"
            if frames.exists():
                pending = {json.loads(line)["frame_id"] for line in frames.read_text().splitlines(keepends=True)
                           if line.endswith("\n") and line.strip()} - rows_by_frame
            hits = capture_dir / "detections.jsonl"
            if hits.exists() and hits.read_bytes().endswith(b"\n"):
                return {"stop_reason": "late_suspect"}
            if pending or not rows or any(row["status"] != "ok" for row in rows):
                return {"stop_reason": "screening_incomplete"}
            return {"stop_reason": "no_suspect"}
        if recorded["stop_reason"] != "defect_detected":
            raise RuntimeError(f"Unexpected Mark1 stop: {recorded['stop_reason']}")

        # The worker releases the D435i before it produces the refinement prompts.
        if capture.wait(timeout=25) != 0:
            raise RuntimeError(f"Gemini/camera worker failed: {capture.returncode}")
        plan = read_json(capture_dir / "approach_plan.json")
        if plan["approach_status"] != "open_loop_completed":
            raise RuntimeError("Mark1 did not complete the open-loop approach.")
        first_hit = json.loads((capture_dir / "detections.jsonl").read_text().splitlines()[0])
        if first_hit["frame_id"] != plan["frame_id"] or plan["frame_id"] != recorded["frame_id"]:
            raise ValueError("Mark1 plan, stop record and Gemini hit refer to different frames.")
        return {**recorded, "plan": plan, "hit": first_hit, "capture_dir": capture_dir}
    finally:
        stop_worker(motion)
        stop_worker(capture)


def odom_t_chassis(pose):
    x, y, yaw = pose
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    transform[:3, 3] = [x, y, 0]
    return transform


def armbase_t_flange_from_capture(path):
    raw = read_json(path)
    pose = {key: val for item in raw for key, val in item.items()} if isinstance(raw, list) else raw
    transform = np.eye(4)
    # This is the same legacy integer-scaled endpose format as coarse_scan_center.
    transform[:3, :3] = Rotation.from_euler(
        "xyz", [float(pose[k]) / 1000 for k in ("rx", "ry", "rz")], degrees=True,
    ).as_matrix()
    transform[:3, 3] = [float(pose[k]) / 1_000_000 for k in ("x", "y", "z")]
    return transform


def reproject_target(target_odom, front_odom, front_pose, hand_eye, intrinsics):
    odom_t_camera = odom_t_chassis(front_odom) @ CHASSIS_T_ARMBASE @ front_pose @ hand_eye
    point = np.linalg.solve(odom_t_camera, np.r_[target_odom, 1.0])[:3]
    if not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError("Suspect target projects behind the front camera.")
    x, y, z = point
    u = int(round(intrinsics["fx"] * x / z + intrinsics["ppx"]))
    v = int(round(intrinsics["fy"] * y / z + intrinsics["ppy"]))
    if not (0 <= u < intrinsics["width"] and 0 <= v < intrinsics["height"]):
        raise ValueError(f"Suspect target projects outside front image: ({u}, {v}).")
    return (u, v), point
