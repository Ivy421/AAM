import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.append(str(PROJECT_ROOT))
from pipeline.continuous_patrol import (
    add_continuous_arguments, continuous_cli_args, validate_continuous_arguments,
)

RUNS_DIR = PROJECT_ROOT / "data" / "runs"
PATROL_SCRIPT = PROJECT_ROOT / "pipeline" / "patrol_inspection_pipeline.py"
INITIAL_STEM = "start"


def make_run_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_run_dirs(run_id):
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def capture_initial_frame(run_dir, dry_run=False):
    """Capture one inspection frame; called from a waypoint, not during startup."""
    run_dir = Path(run_dir)
    image_path = run_dir / f"{INITIAL_STEM}.png"
    depth_path = run_dir / f"{INITIAL_STEM}.npy"
    endpose_path = run_dir / f"{INITIAL_STEM}.json"
    config_path = run_dir / "camera_config.npy"
    print(f"\n initial scene: {image_path}")
    if not dry_run:
        import camera.camera_functions as camera_functions

        run_dir.mkdir(parents=True, exist_ok=True)
        camera_functions.camera_syn_endpose_path = str(endpose_path)
        camera_functions.json = json
        camera_functions.capture(
            img_save_path=str(run_dir) + "/",
            save_file_name=INITIAL_STEM,
            AUTO_SAVE_INTERVAL=2.0,
            MAX_SAVE_FRAMES=1,
            SAVE_CONFIG=1,
            post_process=1,
            SAVE_ENDPOSE=True,
        )
    return image_path, depth_path, endpose_path, config_path


def write_run_meta(run_dir, run_id, waypoints_path, inspection_joints, patrol_mode):
    meta = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "patrol_mode": patrol_mode,
        "waypoints_path": str(waypoints_path) if waypoints_path else None,
        "inspection_joint_degrees": list(inspection_joints),
        "inspection_data_layout": "inspection_xxx/start.png, start.npy, start.json, camera_config.npy",
        "patrol_log_path": str(run_dir / "patrol_log.json"),
        "status": "initialized",
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=4), encoding="utf-8")
    return meta_path


def run_patrol_pipeline(
    run_dir, waypoints_path, inspection_joints, run_fine=False, printing=False, dry_run=False, fix_model=False,
    patrol_mode="stepwise", continuous_options=(),
):
    cmd = [
        sys.executable,
        str(PATROL_SCRIPT),
        "--run-dir", str(run_dir),
        "--patrol-mode", patrol_mode,
        "--inspection-joints", *[str(v) for v in inspection_joints],
    ]
    if patrol_mode == "stepwise":
        cmd.extend(["--waypoints", str(waypoints_path)])
    else:
        cmd.extend(continuous_options)
    if run_fine:
        cmd.append("--run-fine")
    if printing:
        cmd.append("--printing")
    if fix_model:
        cmd.append("--fix-model")
    if dry_run:
        cmd.append("--dry-run")
        
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="Patrol run ID; default is timestamp.")
    parser.add_argument("--patrol-mode", choices=("continuous", "stepwise"), default="continuous")
    parser.add_argument("--waypoints", type=Path, default=PROJECT_ROOT / "config" / "patrol" / "waypoints.json")
    parser.add_argument("--inspection-joints", type=float, nargs=6, default= [ -0, 30,-40, 0, 30, 0 ])
    parser.add_argument("--run-fine", action="store_true", help="Enable fine scan after confirmed coarse scan.")
    parser.add_argument("--printing", action="store_true", help="Enable printing in completion pipeline.")
    parser.add_argument("--fix-model", action="store_true", help="Install the repair model after gluing.")
    parser.add_argument("--dry-run", action="store_true", help="Preview the patrol without robot/camera motion.")
    add_continuous_arguments(parser, PROJECT_ROOT)
    args = parser.parse_args()
    if args.fix_model and not (args.run_fine and args.printing):
        parser.error("--fix-model requires --run-fine and --printing")

    waypoints_path = None
    continuous_options = []
    if args.patrol_mode == "stepwise":
        waypoints_path = args.waypoints.resolve()
        if not waypoints_path.is_file():
            parser.error(f"Waypoints file not found: {waypoints_path}")
    else:
        validate_continuous_arguments(parser, args)
        continuous_options = continuous_cli_args(args)

    run_id = args.run_id or make_run_id()
    run_dir = create_run_dirs(run_id)
    meta_path = write_run_meta(run_dir, run_id, waypoints_path, args.inspection_joints, args.patrol_mode)

    try:
        run_patrol_pipeline(
            run_dir, waypoints_path, args.inspection_joints,
            run_fine=args.run_fine, printing=args.printing,
            dry_run=args.dry_run, fix_model=args.fix_model,
            patrol_mode=args.patrol_mode, continuous_options=continuous_options,
        )
    except (Exception, KeyboardInterrupt):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log = run_dir / "patrol_log.json"
        entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
        meta["status"] = entries[-1]["status"] if entries else "error"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=4), encoding="utf-8")
        raise
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    log = run_dir / "patrol_log.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    meta["status"] = entries[-1]["status"] if entries else "patrol_finished"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=4), encoding="utf-8")


if __name__ == "__main__":
    main()
