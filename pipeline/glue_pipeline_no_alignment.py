"""Run the official glue-brush pipeline for one data run.

Capture alignment and brush frames, plan the whole job, then execute the saved motions.
"""

import argparse
import json
import time
from tempfile import TemporaryDirectory
import math
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(
    os.getenv("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1])
).expanduser().resolve()
GLUE_DIR = PROJECT_ROOT / "glue"
PICK_AND_PLACE_DIR = PROJECT_ROOT / "pick_and_place"

HAND_EYE_PATH = (
    PROJECT_ROOT / "config" / "calibration" / "right_camera" / "ecT.npy"
)
URDF_PATH = PROJECT_ROOT / "config" / "piper" / "piper_description.urdf"

SCRIPTS = {
    "alignment_viewpoint": GLUE_DIR / 'fuse_alignment_viewpoint.py',
    "alignment": GLUE_DIR / "fuse_alignment_fullDOF.py",
    "brush_pick": GLUE_DIR / "glue_servopick_endpose_brush.py",
    "glue_plan": GLUE_DIR / "glue_applicate_endpose_brush_execute_sweep.py",
    "glue_execute": GLUE_DIR / "glue_brush_execute.py",
    "fix_cal":PICK_AND_PLACE_DIR / "depression_endpose.py",
    "fix_model": PICK_AND_PLACE_DIR / "depression_endpose_ctrl.py",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Skip Fuse Alignment, localize/pick the glue brush, "
            "and plan/execute glue application from Mark1-motion data."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    execution_mode = parser.add_mutually_exclusive_group()
    execution_mode.add_argument(
        "--plan-only",
        action="store_true",
        help=(
            "Capture the brush image and calculate all poses, but do not "
            "grasp the brush or execute glue motion. Camera poses still move Piper."
        ),
    )
    execution_mode.add_argument(
        "--fix-model",
        action="store_true",
        help="Pick and install the repair model after glue application.",
    )
    return parser.parse_args()


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def command_text(command):
    return shlex.join([str(value) for value in command])


def run_script(script, *args):
    command = [sys.executable, str(script), *map(str, args)]
    print("\nRUN:", command_text(command), flush=True)
    subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)


def require_file(path, description):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def load_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {path}: {exc}") from exc


def require_finite_vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} values.")
    try:
        values = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f"{name} contains a non-finite value.")
    return values


def require_finite_matrix4(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be a 4x4 matrix.")
    return [
        require_finite_vector(row, 4, f"{name}[{index}]")
        for index, row in enumerate(value)
    ]


def validate_alignment_output(path):
    data = load_json(path)
    require_finite_matrix4(data.get("delta_T_base"), "delta_T_base")

    final_iou = data.get("final_mask_iou")
    if not isinstance(final_iou, (int, float)) or not math.isfinite(final_iou):
        raise ValueError("final_mask_iou is missing or non-finite.")
    if not 0.0 <= float(final_iou) <= 1.0:
        raise ValueError(f"final_mask_iou is outside [0, 1]: {final_iou}")

    print(f"Validated alignment: final IoU={float(final_iou):.6f}")
    return data


def validate_brush_pick_output(path):
    data = load_json(path)
    require_finite_matrix4(data.get("base_T_tag"), "base_T_tag")
    for key in (
        "endpose",
        "joint_degrees",
    ):
        require_finite_vector(data.get(key), 6, key)

    print("Validated brush pick pose and IK.")
    return data


def matrices_close(left, right, tolerance=1e-8):
    left_values = require_finite_matrix4(left, "alignment delta_T_base")
    right_values = require_finite_matrix4(right, "glue-plan delta_T_base")
    return all(
        abs(a - b) <= tolerance
        for left_row, right_row in zip(left_values, right_values)
        for a, b in zip(left_row, right_row)
    )


def validate_glue_output(path, alignment):
    data = load_json(path)
    segments = data.get("segments")
    generated_count = data.get("generated_segment_count")

    if not isinstance(segments, list) or not segments:
        raise ValueError("Glue plan contains no executable segments.")
    if generated_count != len(segments):
        raise ValueError(
            "generated_segment_count does not match the number of segments: "
            f"{generated_count} != {len(segments)}"
        )
    if alignment is not None:
        if not matrices_close(alignment.get("delta_T_base"), data.get("delta_T_base")):
            raise ValueError("Glue plan does not use the current alignment delta_T_base.")

    if not any(segment.get("contact_reachable") for segment in segments):
        raise ValueError("No reachable brush contact.")

    skipped = data.get("skipped_segments", [])
    pre_failed = data.get("pre_app_failed_segment_ids", [])
    print(
        "Validated glue result: "
        f"generated={len(segments)}, skipped={len(skipped)}, "
        f"pre-app-failed={len(pre_failed)}"
    )
    return data

def validate_repair_endpose_output(path):
    data = load_json(path)

    for key in (
        "grab_endpose",
        "fix_endpose",
        "grab_joint_degrees",
        "fix_joint_degrees",
        "pre_fix_joint_degrees",
    ):
        require_finite_vector(data.get(key), 6, key)

    leave_clearance = data.get("leave_clearance_joint_degrees")
    if leave_clearance is False:
        print("Warning: leave_clearance_joint_degrees is false.")
    else:
        require_finite_vector(
            leave_clearance,
            6,
            "leave_clearance_joint_degrees",
        )

    print("Validated repair-model pick/place endposes.")
    return data


def write_status(path, status):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def set_stage_status(status_path, status, stage, stage_status, error=None):
    record = status["stages"].setdefault(stage, {})
    record["status"] = stage_status
    if stage_status == "running":
        record["started_at"] = now_iso()
    if stage_status in ("completed", "failed"):
        record["finished_at"] = now_iso()
    if error is not None:
        record["error"] = str(error)
    status["current_stage"] = stage
    status["status"] = "failed" if stage_status == "failed" else "running"
    write_status(status_path, status)


def capture_alignment_frame(run_dir):
    """Move the right arm to the planned viewpoint and save one RGB-D frame."""
    pickplace = run_dir / "pickplace"
    viewpoint = load_json(pickplace / "fuse_alignment_viewpoint.json")
    joints = require_finite_vector(viewpoint.get("joint degrees"), 6, "viewpoint joints")
    print("Alignment viewpoint exists:", viewpoint["best viewpoint exist"])
    print("Alignment joint degrees:", joints, flush=True)

    capture_frame(pickplace, "fuse_align", joints, speed=15, wait=7.0)


def capture_apriltag(run_dir):
    capture_frame(run_dir / "pickplace", "apriltag", [90, 30, -30, 0, 50, 0], speed=20, wait=5.0)


def capture_frame(pickplace, name_prefix, joints, speed, wait):
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from camera import camera_functions
    from Piper.piper_ctrl import connect_right

    # A failed capture must not silently reuse files from a previous run.
    with TemporaryDirectory(dir=pickplace, prefix=f"{name_prefix}_capture_") as tmp:
        piper = connect_right()
        try:
            piper.enable()
            piper.set_speed(speed)
            piper.move_joint(*joints)
            time.sleep(wait)
            camera_functions.capture(
                img_save_path=tmp + os.sep,
                save_file_name=name_prefix,
                AUTO_SAVE_INTERVAL=2.0,
                MAX_SAVE_FRAMES=1,
                SAVE_CONFIG=1,
                post_process=1,
                SAVE_ENDPOSE=True,
            )
        finally:
            piper.disconnect()

        names = [f"{name_prefix}.{ext}" for ext in ("png", "npy", "json")] + ["camera_config.npy"]
        for name in names:
            path = Path(tmp) / name
            require_file(path, f"{name_prefix} capture")
            if not path.stat().st_size:
                raise ValueError(f"Empty {name_prefix} capture: {path}")
        for name in names:
            (Path(tmp) / name).replace(pickplace / name)


def run_pipeline(args):
    run_dir = args.run_dir.expanduser().resolve()
    completion_dir = run_dir / "completion"
    pickplace_dir = run_dir / "pickplace"

    plane = completion_dir / "step1" / "top_plane_motion.pcd"
    rest = completion_dir / "step1" / "rest_motion.pcd"
    surface = completion_dir / "fix_points_curve_motion.pcd"
    viewpoint = pickplace_dir / "fuse_alignment_viewpoint.json"
    orientation = completion_dir / "orientation_meta.npz"
    motion = completion_dir / "mark1_motion.json"
    fine_fuse_motion = completion_dir / "fine_fuse_motion.pcd"
    segments_json = completion_dir / "glue_brush_adaptive_segments.json"
    camera_config = pickplace_dir / "camera_config.npy"
    alignment_json = pickplace_dir / "iterative_correction.json"
    brush_pick_json = pickplace_dir / "glue_brush_pick_endpose.json"
    glue_output_json = pickplace_dir / "glue_applicate_endpose_brush.json"
    repair_endpose_json = pickplace_dir / "pick_place_endpose.json"
    status_path = pickplace_dir / "glue_pipeline_status.json"

    #for i in range (20):
    #    print('cooling down ...')
    #    time.sleep(3)
    #print(' ################# \n COOLING COMPLETE \n ################# \n ADHESIVE APPLICATION START \n #################')

    pickplace_dir.mkdir(parents=True, exist_ok=True)
    # Alignment-only inputs are retained but not required while alignment is disabled.
    # require_file(fine_fuse_motion, "Mark1-transformed fine fuse point cloud")
    # require_file(plane, "Mark1 top plane")
    # require_file(rest, "Mark1 remaining points")
    require_file(surface, "Mark1 contact surface")
    require_file(segments_json, "adaptive glue-brush segments")
    require_file(HAND_EYE_PATH, "right-camera hand-eye calibration")
    require_file(URDF_PATH, "Piper URDF")

    # Fuse Alignment is intentionally skipped in this run.
    # required_stages = ["alignment_viewpoint", "alignment", "brush_pick", "glue_plan"]
    required_stages = ["brush_pick", "glue_plan"]
    if not args.plan_only:
        required_stages.append("glue_execute")
    if args.fix_model:
        require_file(orientation, "repair orientation")
        require_file(motion, "Mark1 motion")
        require_file(completion_dir / "gripper_meta.npz", "gripper metadata")
        required_stages.extend(["fix_cal", "fix_model"])
    for stage in required_stages:
        script = SCRIPTS[stage]
        require_file(script, f"{stage} script")

    status = {
        "run_dir": str(run_dir),
        "mode": "plan-only" if args.plan_only else "execute",
        "started_at": now_iso(),
        "status": "running",
        "current_stage": None,
        "stages": {},
    }
    write_status(status_path, status)

    alignment = None
    current_stage = None

    try:
        # ----------------------------------------------------
        # Fuse Alignment (disabled; retained for future use)
        # ----------------------------------------------------
        # current_stage = "alignment"
        # set_stage_status(status_path, status, current_stage, "running")
        # run_script(
        #     SCRIPTS["alignment_viewpoint"],
        #     "--run-dir", run_dir,
        #     "--plane-pcd", plane,
        #     "--rest-pcd", rest,
        #     "--defect-pcd", surface,
        #     "--output-json", viewpoint,
        #     "--hand-eye", HAND_EYE_PATH,
        # )
        # require_file(viewpoint, "alignment viewpoint")
        # capture_alignment_frame(run_dir)
        #
        # run_script(
        #     SCRIPTS["alignment"],
        #     "--run-dir", run_dir,
        #     "--fuse-pcd", fine_fuse_motion,
        #     "--camera-config", camera_config,
        #     "--hand-eye", HAND_EYE_PATH,
        # )
        # require_file(alignment_json, "alignment result")
        # alignment = validate_alignment_output(alignment_json)
        # set_stage_status(status_path, status, current_stage, "completed")

        current_stage = "brush_capture"
        set_stage_status(status_path, status, current_stage, "running")
        capture_apriltag(run_dir)
        set_stage_status(status_path, status, current_stage, "completed")

        current_stage = "brush_pick"
        set_stage_status(status_path, status, current_stage, "running")
        brush_args = [
            "--output", brush_pick_json,
            "--run-dir", run_dir,
            "--camera-config", camera_config,
            "--hand-eye", HAND_EYE_PATH,
            "--urdf", URDF_PATH,
        ]
        run_script(SCRIPTS[current_stage], *brush_args)
        require_file(brush_pick_json, "brush pick result")
        validate_brush_pick_output(brush_pick_json)
        set_stage_status(status_path, status, current_stage, "completed")

        current_stage = "glue_plan"
        set_stage_status(status_path, status, current_stage, "running")
        glue_args = [
            "--run-dir", run_dir,
            "--brush-pick-json", brush_pick_json,
            "--segments-json", segments_json,
            # "--alignment-json", alignment_json,  # Fuse Alignment disabled.
            "--output", glue_output_json,
            "--urdf", URDF_PATH,
        ]
        run_script(SCRIPTS[current_stage], *glue_args)
        require_file(glue_output_json, "glue plan")
        validate_glue_output(glue_output_json, alignment)
        set_stage_status(status_path, status, current_stage, "completed")

        if args.fix_model:
            current_stage = "fix_cal"
            set_stage_status(status_path, status, current_stage, "running")

            run_script(
                SCRIPTS[current_stage],
                "--run-dir", run_dir,
                "--fix-points", surface,
                "--segments-json", segments_json,
                "--orientation-meta", orientation,
                "--mark1-motion", motion,
                # "--alignment-json", alignment_json,  # Fuse Alignment disabled.
            )

            require_file(repair_endpose_json, "repair-model pick/place endposes")
            validate_repair_endpose_output(repair_endpose_json)
            set_stage_status(status_path, status, current_stage, "completed")

        if not args.plan_only:
            current_stage = "glue_execute"
            set_stage_status(status_path, status, current_stage, "running")
            run_script(SCRIPTS[current_stage], "--run-dir", run_dir)
            set_stage_status(status_path, status, current_stage, "completed")

        if args.fix_model:
            current_stage = "fix_model"
            set_stage_status(status_path, status, current_stage, "running")

            run_script(
                SCRIPTS[current_stage],
                "--run-dir", run_dir,
            )

            set_stage_status(status_path, status, current_stage, "completed")

    except BaseException as exc:
        if current_stage is not None:
            set_stage_status(status_path, status, current_stage, "failed", error=exc)
        print(
            f"\nGLUE PIPELINE FAILED during stage '{current_stage}'. "
            "Do not automatically retry: inspect the Piper and brush state first.",
            file=sys.stderr,
        )
        raise

    status["status"] = "completed"
    status["current_stage"] = None
    status["finished_at"] = now_iso()
    write_status(status_path, status)

    print("\nGLUE PIPELINE COMPLETE")
    print("Status:", status_path)


def main():
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
