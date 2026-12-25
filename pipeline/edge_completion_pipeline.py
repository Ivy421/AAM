import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(os.getenv("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DEFAULT_RUNS_DIR = PROJECT_ROOT / "data" / "runs"
COMPLETION_CODE_DIR = PROJECT_ROOT / "completion"

SCRIPTS = {
    "step1_topframe": COMPLETION_CODE_DIR / "step1_topframe.py",
    "step2_geometry": COMPLETION_CODE_DIR / "step2_select_geometry.py",
    "step2_5_center": COMPLETION_CODE_DIR / "step2.5_raycast_origin.py",             # "step2.5_center_offset.py"
    "step3_gt": COMPLETION_CODE_DIR / "step3_stage1_GT_generation.py",
    "step3_skeleton": COMPLETION_CODE_DIR / "step3_stage2_skeleton_filling.py",
    "step3_raycast": COMPLETION_CODE_DIR / "step3_stage3_raycast.py",
    "step4_mesh": COMPLETION_CODE_DIR / "step4_alphaShape_mesh.py",
    "depression_grip": COMPLETION_CODE_DIR / "Depression_grip.py",
    "depression_orient": COMPLETION_CODE_DIR / "Depression_model_orient.py",
    "step5_contact": COMPLETION_CODE_DIR / "step5_glue_contact_boundary.py",
    "mark1_close_to_defect": COMPLETION_CODE_DIR / "mark1_close_to_defect.py",
    # Imported and executed internally by mark1_close_to_defect.py.
    "installation_optimizer": COMPLETION_CODE_DIR / "installation_reachability_optimization.py",
    "glue_applicate_path": COMPLETION_CODE_DIR / "depression_glue_applicate_path_brush_adaptive.py",
    "printing": PROJECT_ROOT / "pipeline" / "printing_pipeline.py",
}


# ============================================================
# Pipeline utilities
# ============================================================

def run_script(script_path, *args,  dry_run=False):
    script_path = Path(script_path)
    if not script_path.exists():
        raise FileNotFoundError(f"Pipeline script not found: {script_path}")

    command = [sys.executable, str(script_path), *map(str, args)]
    print("\nRUN:", " ".join(command))

    if dry_run:
        return

    subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=True,
    )


def require_files(paths, stage_name, dry_run=False):
    if dry_run:
        return

    missing = [Path(path) for path in paths if not Path(path).is_file()]
    if missing:
        details = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            f"{stage_name} did not produce the expected files:\n{details}"
        )


def load_defect_type(confirmation_json):
    with open(confirmation_json, "r", encoding="utf-8") as file:
        data = json.load(file)
    return str(data.get("defect_type", "")).strip().lower()


# ============================================================
# Edge completion
# ============================================================

def run_edge_completion(run_dir, dry_run=False):
    run_dir = Path(run_dir).expanduser().resolve()

    # The user-confirmed layout: no extra "edge" subdirectory.
    completion_dir = run_dir / "completion"
    completion_dir.mkdir(parents=True, exist_ok=True)

    fine_scan_dir = run_dir / "construction" / "fine_scan"
    fine_pcd = fine_scan_dir / "fine_fuse.pcd"
    fine_result = fine_scan_dir / "fine_defect_center_result.npz"

    # Stage directories.
    step1_dir = completion_dir / "step1"
    step2_dir = completion_dir / "step2"
    step3_dir = completion_dir / "step3"
    step3_skeleton_dir = (
        step3_dir / "stage2_skeleton_filling"
    )
    step4_dir = completion_dir / "step4"

    # Shared intermediate files.
    top_result = step1_dir / "part2_top_plane_result.npz"
    frame_result = step1_dir / "stage1_plane_rest_result.npz"
    rest_pcd = step1_dir / "rest.pcd"
    geometry_result = step2_dir / "step2_geometry_result.npz"
    center_result = step2_dir / "step2_5_origin_test.npz"

    synthetic_gt = step3_dir / "synthetic_GT.pcd"

    # Actual output name in the current skeleton-filling script.
    # This is passed explicitly to raycasting instead of relying on its
    # stale default path "step3/stage2_skeleton_filling/pre_raycast_fusion.pcd".
    pre_raycast_fusion = (
        step3_skeleton_dir / "pre_raycast_fusion.pcd"
    )

    total_fuse = step3_dir / "total_fuse.pcd"
    fine_hit_points = step3_dir / "fine_hit_points.pcd"
    raycast_result = step3_dir / "raycast_result.npz"
    raycast_result_motion = step3_dir / "raycast_result_motion.npz"
    gt_hit_points = step3_dir / "gt_hit_points.pcd"
    gt_hit_points_motion = step3_dir / "gt_hit_points_motion.pcd"
    gt_top_hit_points = step3_dir / "gt_top_hit_points.pcd"
    gt_top_hit_points_motion = step3_dir / "gt_top_hit_points_motion.pcd"

    repair_mesh = step4_dir / "repair_block_raw.ply"
    repair_stl = step4_dir / "repair_block_raw.stl"

    model_with_gripper = completion_dir / "model_with_gripper.stl"
    gripper_only = completion_dir / "gripper_only.stl"
    gripper_meta = completion_dir / "gripper_meta.npz"
    model_oriented = completion_dir / "model_oriented.stl"
    orientation_meta = completion_dir / "orientation_meta.npz"

    fix_points_curve = completion_dir / "fix_points_curve.pcd"
    fix_points_curve_motion = (
        completion_dir / "fix_points_curve_motion.pcd"
    )
    fine_fuse_motion = completion_dir / "fine_fuse_motion.pcd"
    top_plane_motion = step1_dir / "top_plane_motion.pcd"
    rest_motion = step1_dir / "rest_motion.pcd"

    optimization_result = completion_dir / "installation_reachability_optimization.json"
    mark1_motion_json = completion_dir / "mark1_motion.json"
    pickplace_endpose_npz = run_dir / "pickplace" / "pick_place_endpose.npz"
    pickplace_endpose_json = run_dir / "pickplace" / "pick_place_endpose.json"

    print("\n========== EDGE COMPLETION PIPELINE ==========")
    print(f"Run directory       : {run_dir}")
    print(f"Completion directory: {completion_dir}")
    print(f"Fine Fuse           : {fine_pcd}")
    print(f"Fine Result         : {fine_result}")

    require_files(
        [fine_pcd, fine_result],
        "Input validation",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 1: Top plane extraction and rest-cloud separation
    # --------------------------------------------------------
    if not dry_run and fine_result.stat().st_mtime_ns < fine_pcd.stat().st_mtime_ns:
        raise RuntimeError("Fine fuse changed. Re-run defect_center_estimation.py before completion.")

    run_script(
        SCRIPTS["step1_topframe"],
        "--pcd", fine_pcd,
        "--fine-result", fine_result,
        "--output-dir", step1_dir,
        dry_run=dry_run,
    )
    require_files(
        [top_result, frame_result, rest_pcd, step1_dir / "top_plane.pcd"],
        "Step 1 - Top Plane Extraction",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 2: Primitive geometry fitting
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step2_geometry"],
        "--input-npz", top_result,
        "--output-dir", step2_dir,
        dry_run=dry_run,
    )
    require_files(
        [geometry_result],
        "Step 2 - Geometry Fitting",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 2.5: Defect center offset and ray-origin calculation
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step2_5_center"],
        "--completion-dir", completion_dir,
        # "--no-vis",
        dry_run=dry_run,
    )
    require_files(
        [center_result],
        "Step 2.5 - Center Offset",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 3.1: Synthetic GT generation
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step3_gt"],
        "--frame-result", frame_result,
        "--geometry-result", geometry_result,
        "--pcd", fine_pcd,
        "--output-dir", completion_dir,
        dry_run=dry_run,
    )
    require_files(
        [synthetic_gt],
        "Step 3.1 - Synthetic GT Generation",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 3.2: Skeleton-guided defect-point filling
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step3_skeleton"],
        "--frame-result", frame_result,
        "--center-result", center_result,
        "--pcd", fine_pcd,
        "--rest-pcd", rest_pcd,
        "--output-dir", completion_dir,
        dry_run=dry_run,
    )
    require_files(
        [
            step3_skeleton_dir / "merged_defect_surface.pcd",
            pre_raycast_fusion,
        ],
        "Step 3.2 - Skeleton Filling",
        dry_run=dry_run, )

    # --------------------------------------------------------
    # Step 3.3: Raycasting
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step3_raycast"],
        "--frame-result", frame_result,
        "--center-result", center_result,
        "--synthetic-gt", synthetic_gt,
        "--fine-pcd", pre_raycast_fusion,
        "--output-dir", completion_dir,
        dry_run=dry_run,
    )
    require_files(
        [
            fine_hit_points,
            total_fuse,
            raycast_result,
            gt_hit_points,
            gt_top_hit_points,
        ],
        "Step 3.3 - Raycasting",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 4: Alpha Shape mesh generation
    # --------------------------------------------------------
    run_script(
        SCRIPTS["step4_mesh"],
        "--boundary-pcd", total_fuse,
        "--output-dir", completion_dir,
        "--no-vis",
        dry_run=dry_run,
    )
    require_files(
        [repair_mesh, repair_stl],
        "Step 4 - Alpha Shape Mesh",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 4.5: Gripper generation
    # --------------------------------------------------------
    # The gripper generator consumes the Step 4 STL and Step 3 raycast metadata.
    # Its output is a separate installable model; Step 5 still uses the raw PLY.
    run_script(
        SCRIPTS["depression_grip"],
        "--completion-dir", completion_dir,
        "--input-stl", repair_stl,
        "--raycast-result", raycast_result,
        "--output-stl", model_with_gripper,
        "--gripper-only-stl", gripper_only,
        "--gripper-meta", gripper_meta,
        dry_run=dry_run,
    )
    require_files(
        [model_with_gripper, gripper_only, gripper_meta],
        "Step 4.5 - Depression Gripper Generation",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 4.6: Orient the complete repair block + gripper model
    # --------------------------------------------------------
    # Follow the previous completion_pipeline_modified.py order:
    # Grip generation -> model orientation -> downstream operations.
    # The updated orientation script reads the new raycast_result.npz
    # instead of the obsolete meta.npz / side_n_mark structure.
    run_script(
        SCRIPTS["depression_orient"],
        "--completion-dir", completion_dir,
        "--input-stl", model_with_gripper,
        "--output-stl", model_oriented,
        "--raycast-result", raycast_result,
        "--gripper-meta", gripper_meta,
        "--repair-only-geometry", repair_stl,
        "--repair-only-geometry-type", "stl",
        dry_run=dry_run,
    )
    require_files(
        [model_oriented, orientation_meta],
        "Step 4.6 - Depression Model Orientation",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 5: Glue contact-surface extraction
    # --------------------------------------------------------
    # Step 5 reads fine_hit_points.pcd + total_fuse.pcd + raw repair mesh.
    # Do not pass model_with_gripper.stl here: contact extraction is based on
    # the original repair-block surface, not the added gripper geometry.
    run_script(
        SCRIPTS["step5_contact"],
        "--completion-dir", completion_dir,
        "--no-vis",
        dry_run=dry_run,
    )
    require_files(
        [fix_points_curve],
        "Step 5 - Glue Contact Boundary",
        dry_run=dry_run,
    )

    # --------------------------------------------------------
    # Step 6: 2D Mark1 / Piper Grab-Fix reachability optimization
    # --------------------------------------------------------
    # The optimizer is imported and called inside mark1_close_to_defect.py.
    # Constraints: Grab reachable and Fix reachable.
    # Objective: maximize Fix Endpose normalized joint-limit margin.
    # No Pre-fix pose, contact normals, or segmentation data are used here.
    #if not dry_run and not SCRIPTS["installation_optimizer"].is_file():
    #    raise FileNotFoundError(
    #        "Missing installation optimization module imported by Mark1: "
    #        f"{SCRIPTS['installation_optimizer']}"
    #    )

    run_script(
        SCRIPTS["mark1_close_to_defect"],
        "--run-dir", run_dir,
        "--completion-dir", completion_dir,
        "--fix-points-curve", fix_points_curve,
        "--raycast-result", raycast_result,
        #"--orientation-meta", orientation_meta,
        dry_run=dry_run,
    )
    
    #require_files(
    #    [
    #        fix_points_curve_motion,
    #        top_plane_motion,
    #        rest_motion,
    #        fine_fuse_motion,
    #        raycast_result_motion,
    #        gt_hit_points_motion,
    #        gt_top_hit_points_motion,
    #        mark1_motion_json,
    #        optimization_result,
    #        pickplace_endpose_npz,
    #        pickplace_endpose_json,
    #    ],
    #    "Step 6 - Mark1 / Piper Grab-Fix Reachability Optimization",
    #    dry_run=dry_run,
    #)

    # --------------------------------------------------------
    # Step 7: Adaptive glue-contact segmentation in the new Base frame
    # --------------------------------------------------------
    # Run once, after Mark1 has moved and the contact surface has been
    # transformed into the post-Mark1 Base coordinate frame.
    run_script(
        SCRIPTS["glue_applicate_path"],
        "--fix-points", fix_points_curve_motion,
        "--out-dir", completion_dir,
        dry_run=dry_run,
    )

    require_files(
        [
            completion_dir / "glue_brush_adaptive_segments.json",
            completion_dir / "glue_brush_adaptive_segments.npz",
            completion_dir / "glue_brush_adaptive_centers.pcd",
        ],
        "Step 7 - Post-Mark1 Adaptive Glue Contact Segmentation",
        dry_run=dry_run,
    )

    print("\\nEDGE COMPLETION + GRIPPER + ORIENTATION + REACHABILITY OPTIMIZATION + GLUE SEGMENTATION COMPLETE")


# ============================================================
# Main pipeline dispatch
# ============================================================

def run_pipeline(run_dir, dry_run=False, printing=False, fix_model=False):
    run_dir = Path(run_dir).expanduser().resolve()

    confirmation_json = (
        run_dir
        / "perception"
        / "confirmation"
        / "multiview_confirmation.json"
    )
    if not confirmation_json.is_file():
        raise FileNotFoundError(
            f"Missing confirmation JSON: {confirmation_json}"
        )

    defect_type = load_defect_type(confirmation_json)
    print(f"defect_type: {defect_type}")

    # The current project configuration maps "depression" to this
    # Edge Completion workflow, as explicitly confirmed by the user.
    if defect_type == "depression":
        run_edge_completion(run_dir, dry_run=dry_run)
    else:
        raise ValueError(
            f"Unsupported defect_type for this pipeline: {defect_type!r}. "
            "This pipeline currently handles 'depression'."
        )

    if printing:
        printing_args = ["--run-dir", run_dir]
        if fix_model:
            printing_args.append("--fix-model")
        run_script(SCRIPTS["printing"], *printing_args, dry_run=dry_run)

    print("\nCOMPLETION PIPELINE COMPLETE")
    
    if sys.stdout.isatty():
        sys.stdout.flush()
        subprocess.run(["clear", "-x"], check = False )


def main():
    parser = argparse.ArgumentParser(
        description="Run depression completion, gripper generation, model orientation, and glue planning."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory: data/runs/xxxxxxxx",
    )
    parser.add_argument("--printing", action="store_true", help="Print after successful Edge Completion.")
    parser.add_argument("--fix-model", action="store_true", help="Install the repair model after gluing.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    args = parser.parse_args()
    if args.fix_model and not args.printing:
        parser.error("--fix-model requires --printing")

    run_pipeline(
        run_dir=args.run_dir,
        dry_run=args.dry_run,
        printing=args.printing,
        fix_model=args.fix_model,
    )


if __name__ == "__main__":
    main()
