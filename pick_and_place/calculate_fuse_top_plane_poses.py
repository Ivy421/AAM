"""Calculate Piper targets on the same top plane before and after fuse alignment."""

import argparse
import json
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--top-plane", type=Path, help="Override the pre-alignment top-plane PCD.")
    parser.add_argument("--urdf", type=Path, help="Override the Piper URDF.")
    parser.add_argument("--yaw-deg", type=float, help="Fix yaw for both targets. Default: free yaw.")
    parser.add_argument("--standoff-mm", type=float, default=0.0,
                        help="Add this Base Z distance to both plane heights.")
    return parser.parse_args()


def fit_plane(points):
    import numpy as np

    center = points.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(points - center, full_matrices=False)
    if singular_values[1] <= 1e-9 or abs(axes[-1, 2]) <= 1e-6:
        raise ValueError("Top-plane points must span a plane with a well-defined Z at fixed XY.")
    normal = axes[-1]
    return normal, float(-normal @ center)


def plane_target(points, normal, offset, standoff_mm):
    import numpy as np
    from scipy.spatial import ConvexHull

    xy_m = np.array([0.1, 0.0])
    z_mm = float(-(normal[:2] @ xy_m + offset) / normal[2] * 1000.0)
    hull = ConvexHull(points[:, :2])
    inside = np.all(hull.equations[:, :2] @ xy_m + hull.equations[:, 2] <= 1e-9)
    return {
        "plane_z_mm": z_mm,
        "xy_inside_top_plane_hull": bool(inside),
        "nearest_sample_xy_distance_mm": float(
            np.linalg.norm(points[:, :2] - xy_m, axis=1).min() * 1000.0
        ),
        "target_z_mm": z_mm + standoff_mm,
    }


def calculate_targets(points, delta, standoff_mm):
    import numpy as np

    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Top-plane PCD must contain at least three finite points.")
    if delta.shape != (4, 4) or not np.isfinite(delta).all():
        raise ValueError("delta_T_base must be a finite 4x4 matrix.")
    rotation, translation = delta[:3, :3], delta[:3, 3]
    if (not np.allclose(delta[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
        raise ValueError("delta_T_base must be a rigid transform.")

    normal, offset = fit_plane(points)
    aligned_points = points @ rotation.T + translation
    aligned_normal = rotation @ normal
    if abs(aligned_normal[2]) <= 1e-6:
        raise ValueError("Aligned top plane does not have a well-defined Z at fixed XY.")
    aligned_offset = offset - aligned_normal @ translation
    return {
        "raw": plane_target(points, normal, offset, standoff_mm),
        "aligned": plane_target(
            aligned_points, aligned_normal, aligned_offset, standoff_mm
        ),
    }


def find_reachable_target(ik, model, target_z_mm, yaw_deg):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    data = model.createData()
    frame_id = model.getFrameId(ik.DEFAULT_EE_FRAME)
    lower, upper = ik.get_safe_bounds(model)
    target_z_m = target_z_mm / 1000.0
    down = np.array([0.0, 0.0, -1.0])
    fixed_rotation = None
    if yaw_deg is not None:
        fixed_rotation = Rotation.from_euler("xyz", [180.0, 0.0, yaw_deg], degrees=True)

    def orientation_residual(pose):
        if fixed_rotation is None:
            return pose.rotation[:, 2] - down
        return (fixed_rotation.inv() * Rotation.from_matrix(pose.rotation)).as_rotvec()

    def residual(q):
        pose = ik.frame_pose(model, data, q, frame_id)
        x_m, _, z_m = pose.translation
        # A one-sided X penalty leaves positive X and all Y unconstrained.
        position_error = [min(0.0, x_m - 1e-6), z_m - target_z_m]
        return np.r_[np.asarray(position_error) / ik.POS_SCALE,
                     orientation_residual(pose) / ik.ROT_SCALE]

    rng = np.random.default_rng(0)
    seeds = [(lower + upper) / 2.0, *rng.uniform(lower, upper, size=(100, model.nq))]
    for seed in seeds:
        solution = least_squares(
            residual, seed, bounds=(lower, upper), max_nfev=500,
        )
        pose = ik.frame_pose(model, data, solution.x, frame_id)
        x_mm, y_mm, achieved_z_mm = (pose.translation * 1000.0).tolist()
        z_error_mm = achieved_z_mm - target_z_mm
        if fixed_rotation is None:
            tilt_error_rad = np.arccos(np.clip(pose.rotation[:, 2] @ down, -1.0, 1.0))
        else:
            tilt_error_rad = np.linalg.norm(orientation_residual(pose))
        rotation_error_deg = float(np.rad2deg(tilt_error_rad))
        if x_mm <= 0.0 or abs(z_error_mm) > 0.05 or rotation_error_deg > 0.05:
            continue

        solved_yaw_deg = float(np.rad2deg(np.arctan2(pose.rotation[1, 0], pose.rotation[0, 0])))
        return {
            "reachable": True,
            "endpose": [x_mm, y_mm, target_z_mm, 180.0, 0.0,
                        solved_yaw_deg if yaw_deg is None else yaw_deg],
            "joint_degrees": np.rad2deg(solution.x).tolist(),
            "achieved_endpose": ik.se3_to_endpose(pose).tolist(),
            "ik_z_error_mm": z_error_mm,
            "ik_rotation_error_deg": rotation_error_deg,
        }
    return {"reachable": False, "endpose": None, "joint_degrees": None}


def main():
    args = parse_args()
    import numpy as np
    import open3d as o3d

    run_dir = args.run_dir.expanduser().resolve()
    plane_path = (args.top_plane or run_dir / "completion" / "step1" / "top_plane_motion.pcd")
    plane_path = plane_path.expanduser().resolve()
    alignment_path = run_dir / "pickplace" / "iterative_correction.json"
    for path in (plane_path, alignment_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")

    if not np.isfinite(args.standoff_mm) or (
        args.yaw_deg is not None and not np.isfinite(args.yaw_deg)
    ):
        raise ValueError("Yaw and standoff must be finite.")
    points = np.asarray(o3d.io.read_point_cloud(str(plane_path)).points)
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    delta = np.asarray(alignment["delta_T_base"], dtype=float)
    targets = calculate_targets(points, delta, args.standoff_mm)

    root = Path(os.environ.get("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(root.resolve()))
    from Piper import endpose_reachability_safe as ik

    urdf = args.urdf or root / "config" / "piper" / "piper_description.urdf"
    if args.urdf or urdf.is_file():
        ik.DEFAULT_URDF = str(urdf.expanduser().resolve())

    model = ik.load_arm_model()
    for target in targets.values():
        target.update(find_reachable_target(ik, model, target["target_z_mm"], args.yaw_deg))

    print(json.dumps({
        "run_dir": str(run_dir),
        "raw_top_plane": str(plane_path),
        "alignment_json": str(alignment_path),
        "ee_frame": ik.DEFAULT_EE_FRAME,
        "endpose_order": ["x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg"],
        "plane_reference_xy_mm": [100.0, 0.0],
        "standoff_mm": args.standoff_mm,
        "fuse_base_z_translation_mm": float(delta[2, 3] * 1000.0),
        "aligned_minus_raw_z_mm": targets["aligned"]["plane_z_mm"] - targets["raw"]["plane_z_mm"],
        **targets,
    }, indent=2))
    return 0 if all(target["reachable"] for target in targets.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
