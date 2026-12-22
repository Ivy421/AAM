"""
fuse_alignment_viewpoint.py

1. Load Part-1 top/rest geometry and Part-2 defect surface.
2. Estimate defect surface center and outward normal by PCA.
3. Optimize J_area + J_obs inside a 45-degree cone around the defect normal.
4. Optimize positive working distance along each candidate direction.
5. Search Piper joint space for a reachable camera pose near the optimized ray, then across the cone if necessary.
6. Verify the rounded joint command against the full object and gripper boundary.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pinocchio as pin
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.optimize import differential_evolution, least_squares
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = Path(os.getenv("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.append(str(PROJECT_ROOT))
from Piper.endpose_reachability_safe import load_arm_model, get_safe_bounds, frame_pose, DEFAULT_EE_FRAME

CAMERA_CONFIG_PATH = PROJECT_ROOT / "config" / "calibration" / "right_camera" / "camera_config.npy"
HAND_EYE_PATH = PROJECT_ROOT / "config" / "calibration" / "right_camera" / "ecT.npy"
OUTPUT_NAME = "fuse_alignment_viewpoint.json"

MAX_NORMAL_ANGLE_DEG = 45
HORIZONTAL_MARGIN_PX = 10
VERTICAL_MARGIN_PX = 20
# Fingertips begin near row 380 in the 640 x 480 color stream.
GRIPPER_Y_LIMIT_PX = 370
MIN_DEPTH_M = 0.05

W_TOP = 0.45
W_SIDE = 0.55
LAMBDA_AREA = 0.5
LAMBDA_OBS = 0.5
W_MASK = 0.30
W_CONTOUR = 0.40
W_DEPTH = 0.30
CONTOUR_NORM_PX = 10.0
DEPTH_NORM_M = 0.010
PERTURB_TRANS_M = 0.001
PERTURB_YAW_DEG = 1.0
MASK_DILATE_ITER = 2

VIEW_OPT_MAXITER = 20
VIEW_OPT_POPSIZE = 8
VIEW_OPT_SEED = 1

LATERAL_TOL_M = 0.005
LOOK_ANGLE_TOL_DEG = 10.0
IK_RANDOM_SEEDS = 30
IK_MAX_NFEV = 500
IK_SEED = 1
FALLBACK_JOINT_DEGREES = [0.0, 20.0, -30.0, 0.0, 45.0, 20.0]

BASE_Z = np.array([0.0, 0.0, 1.0], dtype=float)
BASE_Y = np.array([0.0, 1.0, 0.0], dtype=float)
EULER_ORDER = "xyz"


def normalize(v):
    return np.asarray(v, dtype=float) / (np.linalg.norm(v) + 1e-12)


def load_matrix(path):
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.shape == () and arr.dtype == object:
        arr = arr.item()
    return np.asarray(arr, dtype=float)


def load_camera_intrinsic(path):
    cfg = np.load(path, allow_pickle=True)
    if isinstance(cfg, np.ndarray) and cfg.shape == ():
        cfg = cfg.item()
    intr = cfg["color_intrinsic"]
    return {"fx": float(intr["fx"]), "fy": float(intr["fy"]), "cx": float(intr["ppx"]), "cy": float(intr["ppy"]), "width": int(intr.get("width", 640)), "height": int(intr.get("height", 480))}


def load_points(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing viewpoint input: {path}")
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"Empty, unreadable or non-finite point cloud: {path}")
    return points.copy()



def estimate_defect_surface_frame(defect_points, inward_normal):
    center = defect_points.mean(axis=0)
    centered = defect_points - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = normalize(eigvecs[:, np.argmin(eigvals)])
    if np.dot(normal, inward_normal) > 0:
        normal = -normal
    return center, normal


def spherical_cap_direction(normal, azimuth_deg, deviation_deg):
    normal = normalize(normal)
    ref = BASE_Z if abs(float(np.dot(normal, BASE_Z))) < 0.95 else BASE_Y
    tangent_x = normalize(np.cross(normal, ref))
    tangent_y = normalize(np.cross(normal, tangent_x))
    az = np.deg2rad(azimuth_deg)
    dev = np.deg2rad(deviation_deg)
    tangent = np.cos(az) * tangent_x + np.sin(az) * tangent_y
    return normalize(np.cos(dev) * normal + np.sin(dev) * tangent)


def look_at_camera_pose(camera_position, target):
    z_cam = normalize(target - camera_position)
    up = BASE_Z if abs(float(np.dot(z_cam, BASE_Z))) < 0.95 else BASE_Y
    x_cam = normalize(np.cross(z_cam, up))
    y_cam = normalize(np.cross(z_cam, x_cam))
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
    T[:3, 3] = camera_position
    return T


def projection_bounds(points, pose, intr):
    """Return full-cloud extrema BEFORE clipping, rounding or occlusion removal."""
    cam = (points - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    depth = np.maximum(z, MIN_DEPTH_M)
    u = intr["fx"] * cam[:, 0] / depth + intr["cx"]
    v = intr["fy"] * cam[:, 1] / depth + intr["cy"]
    return np.array([u.min(), v.min(), u.max(), v.max(), z.min()])


def framing_error(bounds, intr, padding=0.0):
    """Positive violations in pixels, with depth scaled to comparable units."""
    left, top, right, bottom, near = bounds
    limit = min(intr["height"] - VERTICAL_MARGIN_PX, intr["gripper_y_limit"])
    return np.maximum([
        HORIZONTAL_MARGIN_PX + padding - left, VERTICAL_MARGIN_PX + padding - top,
        right - (intr["width"] - HORIZONTAL_MARGIN_PX - padding) + 1e-6,
        bottom - (limit - padding) + 1e-6,
        (MIN_DEPTH_M - near) * 1000 + 1e-6,
    ], 0.0)


def fits_frame(bounds, intr):
    return bool(np.all(framing_error(bounds, intr) == 0))


def framing_vertices(points):
    # The pinhole frustum is convex. Only hull vertices are needed during IK.
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        return points


def render_points(top_points, side_points, T_base_cam, intr):
    points = np.vstack([top_points, side_points])
    labels = np.concatenate([np.ones(len(top_points), dtype=np.uint8), np.full(len(side_points), 2, dtype=np.uint8)])
    Rcb = T_base_cam[:3, :3].T
    tbc = T_base_cam[:3, 3]
    cam = (Rcb @ (points - tbc).T).T
    z = cam[:, 2]
    u = intr["fx"] * cam[:, 0] / np.maximum(z, 1e-9) + intr["cx"]
    v = intr["fy"] * cam[:, 1] / np.maximum(z, 1e-9) + intr["cy"]
    valid = (z > MIN_DEPTH_M) & (u >= 0) & (u < intr["width"]) & (v >= 0) & (v < intr["height"])
    if not np.any(valid):
        return None
    ui = np.floor(u[valid]).astype(int)
    vi = np.floor(v[valid]).astype(int)
    zv = z[valid]
    lv = labels[valid]
    pixel_idx = vi * intr["width"] + ui
    order = np.lexsort((zv, pixel_idx))
    pixel_sorted = pixel_idx[order]
    first = np.r_[True, pixel_sorted[1:] != pixel_sorted[:-1]]
    keep = order[first]
    ui = ui[keep]
    vi = vi[keep]
    zv = zv[keep]
    lv = lv[keep]
    label_img = np.zeros((intr["height"], intr["width"]), dtype=np.uint8)
    depth_img = np.zeros((intr["height"], intr["width"]), dtype=np.float32)
    label_img[vi, ui] = lv
    depth_img[vi, ui] = zv
    mask = label_img > 0
    dense_mask = ndimage.binary_dilation(mask, iterations=MASK_DILATE_ITER)
    dense_mask = ndimage.binary_closing(dense_mask, iterations=1)
    top_area = int(np.count_nonzero(label_img == 1))
    side_area = int(np.count_nonzero(label_img == 2))
    depth_median = float(np.median(zv))
    return {"mask": dense_mask, "depth_median": depth_median, "top_area": top_area, "side_area": side_area}


def mask_iou(a, b):
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(inter / max(union, 1))


def contour_distance(a, b):
    edge_a = a & (~ndimage.binary_erosion(a))
    edge_b = b & (~ndimage.binary_erosion(b))
    if not np.any(edge_a) or not np.any(edge_b):
        return CONTOUR_NORM_PX
    dist_a = ndimage.distance_transform_edt(~edge_a)
    dist_b = ndimage.distance_transform_edt(~edge_b)
    return 0.5 * (float(np.mean(dist_a[edge_b])) + float(np.mean(dist_b[edge_a])))


def perturb_points(points, center, mode):
    if mode == "x":
        return points + np.array([PERTURB_TRANS_M, 0.0, 0.0])
    if mode == "y":
        return points + np.array([0.0, PERTURB_TRANS_M, 0.0])
    if mode == "z":
        return points + np.array([0.0, 0.0, PERTURB_TRANS_M])
    Rz = R.from_euler("z", PERTURB_YAW_DEG, degrees=True).as_matrix()
    return (Rz @ (points - center).T).T + center


def observability_score(top_points, side_points, center, T_base_cam, intr, nominal):
    values = []
    for mode in ("x", "y", "z", "yaw"):
        top_p = perturb_points(top_points, center, mode)
        side_p = perturb_points(side_points, center, mode)
        perturbed = render_points(top_p, side_p, T_base_cam, intr)
        if perturbed is None:
            values.append(1e-6)
            continue
        d_mask = 1.0 - mask_iou(nominal["mask"], perturbed["mask"])
        d_contour = min(contour_distance(nominal["mask"], perturbed["mask"]) / CONTOUR_NORM_PX, 1.0)
        d_depth = min(abs(perturbed["depth_median"] - nominal["depth_median"]) / DEPTH_NORM_M, 1.0)
        values.append(max(W_MASK * d_mask + W_CONTOUR * d_contour + W_DEPTH * d_depth, 1e-6))
    return float(np.prod(values) ** 0.25)


def working_distance(fraction, scale):
    # Map (0, 1) onto all positive distances. Scale sets the median, not a bound.
    return scale * fraction / (1.0 - fraction)


def deviation_deg(position, center, normal):
    delta = position - center
    if np.linalg.norm(delta) == 0:
        return 180.0
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(delta, normal)), delta @ normal)))


def candidate_pose(params, object_center, defect_center, defect_normal, distance_scale):
    radial = spherical_cap_direction(defect_normal, params[0], params[1])
    radius = working_distance(params[3], distance_scale)
    pose = look_at_camera_pose(defect_center + radius * radial, object_center)
    # Pitch toward camera +Y to move the object upward in the image.
    pose[:3, :3] = pose[:3, :3] @ R.from_euler("x", -params[2], degrees=True).as_matrix()
    return pose


def viewpoint_score(params, top_points, side_points, object_center, defect_center, defect_normal, distance_scale, intr, vertices):
    if not 0.0 < params[3] < 1.0:
        return -1e6
    T_base_cam = candidate_pose(params, object_center, defect_center, defect_normal, distance_scale)
    bounds = projection_bounds(vertices, T_base_cam, intr)
    if not fits_frame(bounds, intr):
        # Guide the search toward the valid window even if all initial poses miss.
        return -1.0 - float(np.linalg.norm(framing_error(bounds, intr)))
    return image_score(top_points, side_points, object_center, T_base_cam, intr)


def image_score(top_points, side_points, object_center, T_base_cam, intr):
    nominal = render_points(top_points, side_points, T_base_cam, intr)
    if nominal is None:
        return -1e6
    top_area = nominal["top_area"] / max(len(top_points), 1)
    side_area = nominal["side_area"] / max(len(side_points), 1)
    j_area = W_TOP * top_area + W_SIDE * side_area
    j_obs = observability_score(top_points, side_points, object_center, T_base_cam, intr, nominal)
    return float(LAMBDA_AREA * j_area + LAMBDA_OBS * j_obs)


def optimize_viewpoint(top_points, side_points, object_center, defect_center, defect_normal, intr, vertices):
    distance_scale = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), MIN_DEPTH_M)
    objective = lambda x: -viewpoint_score(x, top_points, side_points, object_center, defect_center, defect_normal, distance_scale, intr, vertices)
    bounds = [(-180.0, 180.0), (0.0, MAX_NORMAL_ANGLE_DEG), (0.0, LOOK_ANGLE_TOL_DEG), (0.0, 1.0)]
    result = differential_evolution(objective, bounds, maxiter=VIEW_OPT_MAXITER, popsize=VIEW_OPT_POPSIZE, seed=VIEW_OPT_SEED, polish=True, workers=1)
    azimuth_deg = float(result.x[0])
    if result.fun > 0:
        print("No valid theoretical viewpoint found within the search region.")
        return None
    print(f"Best working distance [mm]: {working_distance(result.x[3], distance_scale)*1000:.2f}")
    T_base_cam = candidate_pose(result.x, object_center, defect_center, defect_normal, distance_scale)
    if not fits_frame(projection_bounds(vertices, T_base_cam, intr), intr):
        print("No valid theoretical viewpoint found within the search region.")
        return None
    print(f"Camera downward pitch [deg]: {result.x[2]:.2f}")
    print("Defect center [m]:", np.round(defect_center, 6).tolist())
    print("Defect outward normal:", np.round(defect_normal, 6).tolist())
    print(f"Best cap azimuth [deg]: {azimuth_deg:.2f}")
    print(f"Best normal deviation [deg]: {result.x[1]:.2f}")
    return T_base_cam


def matrix_to_endpose_mm_deg(T_base_ee):
    xyz_mm = T_base_ee[:3, 3] * 1000.0
    rpy_deg = R.from_matrix(T_base_ee[:3, :3]).as_euler(EULER_ORDER, degrees=True)
    return [round(float(v), 2) for v in np.concatenate([xyz_mm, rpy_deg])]


def q_to_camera_pose(model, data, frame_id, q, T_ee_cam):
    pose = frame_pose(model, data, q, frame_id)
    T_base_ee = np.eye(4)
    T_base_ee[:3, :3] = pose.rotation
    T_base_ee[:3, 3] = pose.translation
    return T_base_ee, T_base_ee @ T_ee_cam


def lateral_error(position, center, direction):
    delta = position - center
    offset = delta - (delta @ direction) * direction
    return np.maximum(np.abs(offset) - LATERAL_TOL_M, 0.0)


def camera_look_angle_deg(T_base_cam, target):
    z_cam = normalize(T_base_cam[:3, 2])
    target_dir = normalize(target - T_base_cam[:3, 3])
    return float(np.rad2deg(np.arccos(np.clip(np.dot(z_cam, target_dir), -1.0, 1.0))))


def search_reachable_pose(best_T_base_cam, target, T_ee_cam, points, vertices, intr,
                          defect_center, defect_normal, top_points, side_points):
    model = load_arm_model()
    frame_id = model.getFrameId(DEFAULT_EE_FRAME)
    data = model.createData()
    lb, ub = get_safe_bounds(model)
    # Optimize inside the range representable by the 0.01-degree command.
    lower = np.ceil(np.rad2deg(lb) * 100) / 100
    upper = np.floor(np.rad2deg(ub) * 100) / 100
    lb, ub = np.deg2rad(lower), np.deg2rad(upper)
    rng = np.random.default_rng(IK_SEED)
    fallback_q = np.deg2rad(FALLBACK_JOINT_DEGREES)
    seeds = [np.clip(pin.neutral(model), lb, ub), np.clip(fallback_q, lb, ub)]
    seeds.extend(rng.uniform(lb, ub) for _ in range(IK_RANDOM_SEEDS))
    if best_T_base_cam is not None:
        preferred = best_T_base_cam[:3, 3]
        direction = normalize(preferred - defect_center)

    def evaluate(q):
        ee, cam = q_to_camera_pose(model, data, frame_id, q, T_ee_cam)
        angle = deviation_deg(cam[:3, 3], defect_center, defect_normal)
        look = camera_look_angle_deg(cam, target)
        return ee, cam, angle, look

    def residual(q, local):
        _, cam, angle, look = evaluate(q)
        frame = framing_error(projection_bounds(vertices, cam, intr), intr, padding=1.0)
        # Small interior targets compensate for rounding. Final tests use exact limits.
        errors = [frame / 5.0, [max(0., angle - MAX_NORMAL_ANGLE_DEG + 0.1),
                                max(0., look - LOOK_ANGLE_TOL_DEG + 0.1)]]
        if local:
            position = cam[:3, 3]
            errors.extend([lateral_error(position, defect_center, direction) / LATERAL_TOL_M,
                           (cam[:3, 2] - best_T_base_cam[:3, 2]) / 0.05,
                           [(position - preferred) @ direction]])
        return np.concatenate(errors)

    def check(q, local):
        ee, cam, angle, look = evaluate(q)
        bounds = projection_bounds(points, cam, intr)
        errors = framing_error(bounds, intr)
        failures = [name for name, err in zip(
            ("left", "top", "right", "bottom/gripper", "depth"), errors) if not err <= 0]
        if not np.all((lb <= q) & (q <= ub)):
            failures.append("joint_limits")
        if not angle <= MAX_NORMAL_ANGLE_DEG:
            failures.append("normal")
        if not look <= LOOK_ANGLE_TOL_DEG:
            failures.append("look")
        if local and np.linalg.norm(lateral_error(cam[:3, 3], defect_center, direction)) > 1e-6:
            failures.append("lateral")
        summary = (f"normal={angle:.3f} deg, look={look:.3f} deg, "
                   f"x=[{bounds[0]:.2f},{bounds[2]:.2f}], y=[{bounds[1]:.2f},{bounds[3]:.2f}], "
                   f"min_depth={bounds[4]*1000:.2f} mm")
        return ee, cam, failures, summary

    # Retry from both local solutions and independent starts without the ray constraint.
    local_solutions = []
    for local in (True, False):
        if local and best_T_base_cam is None:
            continue
        stage = "near ray" if local else "full cone"
        starts = seeds if local else local_solutions + seeds
        counts = {}
        best = None
        closest = None
        accepted = 0
        for q0 in starts:
            res = least_squares(residual, q0, args=(local,), bounds=(lb, ub), max_nfev=IK_MAX_NFEV)
            if local:
                local_solutions.append(res.x)
            degrees = np.round(np.rad2deg(res.x), 2)
            ee, cam, failures, summary = check(np.deg2rad(degrees), local)
            if failures:
                for reason in failures:
                    counts[reason] = counts.get(reason, 0) + 1
                if closest is None or res.cost < closest[0]:
                    closest = (res.cost, failures, summary)
                continue
            accepted += 1
            score = image_score(top_points, side_points, target, cam, intr)
            if best is None or score > best[0]:
                best = (score, ee, degrees.tolist())
        print(f"IK {stage}: {accepted}/{len(starts)} valid, rejection counts (overlap): {counts}")
        if best is not None:
            print(f"Selected {stage} image score: {best[0]:.6f}")
            return True, best[1], best[2]
        if closest is not None:
            print(f"Lowest residual ({stage}): {closest[2]}, failed {closest[1]}")

    ee, _, failures, summary = check(fallback_q, False)
    print(f"Fallback: {summary}, failed {failures}")
    if failures:
        raise RuntimeError(f"No valid viewpoint found. See IK diagnostics above. Fallback failed: {failures}")
    return False, ee, FALLBACK_JOINT_DEGREES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--camera-config", type=Path, default=CAMERA_CONFIG_PATH)
    parser.add_argument("--hand-eye", type=Path, default=HAND_EYE_PATH)
    parser.add_argument("--plane-pcd", type=Path)
    parser.add_argument("--rest-pcd", type=Path)
    parser.add_argument("--defect-pcd", type=Path)
    parser.add_argument("--gripper-y-limit", type=int,
                        help="Exclusive upper bound for image y in color pixels (default 370 at 480p).")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    completion_dir = run_dir / "completion"
    output_dir = run_dir / "pickplace"
    plane_path = args.plane_pcd or completion_dir / "step1" / "top_plane_motion.pcd"
    rest_path = args.rest_pcd or completion_dir / "step1" / "rest_motion.pcd"
    defect_surface_path = args.defect_pcd or completion_dir / "fix_points_curve_motion.pcd"
    output_path = args.output_json or output_dir / OUTPUT_NAME

    top_points = load_points(plane_path)
    side_points = load_points(rest_path)
    defect_points = load_points(defect_surface_path)
    if len(defect_points) < 3:
        raise ValueError(f"Need at least three defect points: {defect_surface_path}")
    object_center = np.vstack([top_points, side_points]).mean(axis=0)
    inward_normal = np.array([1.0, 0.0, 0.0])  # Base +X is the inward reference.
    defect_center, defect_normal = estimate_defect_surface_frame(defect_points, inward_normal)

    intr = load_camera_intrinsic(args.camera_config)
    limit = args.gripper_y_limit
    if limit is None:
        limit = int(GRIPPER_Y_LIMIT_PX * intr["height"] / 480)
    if not VERTICAL_MARGIN_PX < limit <= intr["height"]:
        raise ValueError(f"Invalid gripper y limit: {limit}")
    intr["gripper_y_limit"] = limit
    # Only Fine Fuse must fit the frame. Other clouds define geometry and scores.
    points = load_points(completion_dir / "fine_fuse_motion.pcd")
    vertices = framing_vertices(points)
    T_ee_cam = load_matrix(args.hand_eye)
    best_T_base_cam = optimize_viewpoint(top_points, side_points, object_center, defect_center, defect_normal, intr, vertices)
    found, T_base_ee, joint_degrees = search_reachable_pose(best_T_base_cam, object_center, T_ee_cam, points, vertices, intr, defect_center, defect_normal, top_points, side_points)
    camera = T_base_ee @ T_ee_cam
    position = camera[:3, 3]
    print(f"Final working distance [mm]: {1000*np.linalg.norm(position-defect_center):.2f}")
    print(f"Final normal deviation [deg]: {deviation_deg(position, defect_center, defect_normal):.2f}")
    bounds = projection_bounds(points, camera, intr)
    print(f"Fine Fuse projection x=[{bounds[0]:.2f}, {bounds[2]:.2f}], "
          f"y=[{bounds[1]:.2f}, {bounds[3]:.2f}], required y < {limit} px")

    result = {"best viewpoint exist": "yes" if found else "no", "endpose": matrix_to_endpose_mm_deg(T_base_ee), "joint degrees": [round(float(v), 2) for v in joint_degrees]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
