import sys
from pathlib import Path
import argparse
import os
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import show_point_cloud_for_three_seconds


# ============================================================
# Configuration
# ============================================================

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"

STEP1_DIR = os.path.join(DATA_DIR, "step1")
STEP3_DIR = os.path.join(DATA_DIR, "step3")
OUTPUT_DIR = STEP3_DIR

STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
STEP2_5_NPZ = os.path.join(STEP1_DIR, "..", "step2",
                           "step2_5_center_offset_result.npz")
SYNTHETIC_GT_PCD = os.path.join(STEP3_DIR, "synthetic_GT.pcd")
#FINE_FUSE_PCD = os.path.join(DATA_DIR, "fine_fuse_center.pcd")
FINE_FUSE_PCD = os.path.join(
    STEP3_DIR,
    "stage2_skeleton_filling",
    "pre_raycast_fusion.pcd"
)

# Defect-centered cylindrical ROI (meters).
ROI_RADIUS = 0.075
ROI_HEIGHT_PADDING = 0.010

# Ray sampling.
NUM_RAYS = 15000
IGNORE_START = 0.00          # 0 mm
RAY_STEP = 0.0005           # 0.5 mm
HIT_THRESHOLD = 0.0008         # 0.8 mm

# GT-only adaptive second-pass sampling.
GT_ADAPTIVE_ENABLED = True
GT_ADAPTIVE_DISTANCE = 0.010  # Only GT hits farther than 40 mm are refined.
GT_TARGET_SPACING = 0.002     # Desired approximate surface spacing: 2 mm.
GT_SUPPLEMENTARY_RAYS_PER_HIT = 20

# Second-round recentered raycasting. Keep the same ray count and all
# first-round sampling parameters.
RECENTERED_NUM_RAYS = NUM_RAYS
FINAL_DEDUP_VOXEL_SIZE = 0.0002  # 0.2 mm

# Metadata generation.
TOP_PLANE_DISTANCE_THRESHOLD = 0.0005  # 0.5 mm
REPAIR_CENTER_VOXEL_SIZE = 0.003       # 3 mm

# Optional interior sampling along valid Stage 2 rays.
inner_filling = 1
INNER_FILLING_STEP = 0.001  # 1 mm

# Local support check for rejecting isolated noise points.
NEIGHBOR_RADIUS = 0.001    # 1 mm
MIN_HIT_NEIGHBORS = 1

# Ray tube sampling for Fine Fuse (OBS) first hits.
RAY_TUBE_RADIUS = 0.005   # 5 mm
RAY_TUBE_HALF_LENGTH = 0.002  # +/- 3 mm along the ray

# Visualization.
NUM_DISPLAY_RAYS = 6
NUM_PURPLE_HIT_POINTS = 150
SHOW_ROI_VISUALIZATION = False
SHOW_RAY_VISUALIZATION = False
SHOW_FINAL_BOUNDARY = True

# Output files. Existing Stage 1 files in step3 are not modified.
GT_HITS_PCD = os.path.join(OUTPUT_DIR, "gt_hit_points.pcd")
GT_TOP_HITS_PCD = os.path.join(OUTPUT_DIR, "gt_top_hit_points.pcd")
FINE_HITS_PCD = os.path.join(OUTPUT_DIR, "fine_hit_points.pcd")
FINE_FIRST_HITS_PCD = os.path.join(OUTPUT_DIR, "fine_first_hit_points.pcd")
MERGED_HITS_PCD = os.path.join(OUTPUT_DIR, "boundary_hit_points_merged.pcd")
INNER_FILLING_PCD = os.path.join(OUTPUT_DIR, "boundary_inner_filling_points.pcd")
VOLUME_FILLED_PCD = os.path.join(OUTPUT_DIR, "total_fuse.pcd")
RESULT_NPZ = os.path.join(OUTPUT_DIR, "raycast_result.npz")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Raycast and merge the edge-completion boundary.")
    parser.add_argument("--frame-result", default=None, help="Step 1 plane-frame result NPZ.")
    parser.add_argument("--center-result", default=None, help="Step 2.5 center-offset result NPZ.")
    parser.add_argument("--synthetic-gt", default=None, help="Synthetic ground-truth point cloud.")
    parser.add_argument("--fine-pcd", default=None, help="Fine-fuse point cloud used for raycasting.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    parser.add_argument("--compare-origins", action="store_true",
                        help="Run Stage 1 and compare origins only, without writing production results.")
    parser.add_argument("--no-comparison-window", action="store_true",
                        help="Save comparison data without opening the Open3D window.")
    return parser.parse_args(argv)


def configure_paths(args):
    global DATA_DIR, STEP1_DIR, STEP3_DIR, OUTPUT_DIR
    global STEP1_FRAME_NPZ, STEP2_5_NPZ, SYNTHETIC_GT_PCD, FINE_FUSE_PCD
    global GT_HITS_PCD, GT_TOP_HITS_PCD, FINE_HITS_PCD, FINE_FIRST_HITS_PCD, MERGED_HITS_PCD
    global INNER_FILLING_PCD, VOLUME_FILLED_PCD, RESULT_NPZ

    if args.output_dir is not None:
        DATA_DIR = args.output_dir
        STEP1_DIR = os.path.join(DATA_DIR, "step1")
        STEP3_DIR = os.path.join(DATA_DIR, "step3")
        OUTPUT_DIR = STEP3_DIR
        STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
        STEP2_5_NPZ = os.path.join(DATA_DIR, "step2", "step2_5_center_offset_result.npz")
        SYNTHETIC_GT_PCD = os.path.join(STEP3_DIR, "synthetic_GT.pcd")
        FINE_FUSE_PCD = os.path.join(
            STEP3_DIR, "stage2_skeleton_filling", "pre_raycast_fusion.pcd"
        )
        GT_HITS_PCD = os.path.join(OUTPUT_DIR, "gt_hit_points.pcd")
        GT_TOP_HITS_PCD = os.path.join(OUTPUT_DIR, "gt_top_hit_points.pcd")
        FINE_HITS_PCD = os.path.join(OUTPUT_DIR, "fine_hit_points.pcd")
        FINE_FIRST_HITS_PCD = os.path.join(OUTPUT_DIR, "fine_first_hit_points.pcd")
        MERGED_HITS_PCD = os.path.join(OUTPUT_DIR, "boundary_hit_points_merged.pcd")
        INNER_FILLING_PCD = os.path.join(OUTPUT_DIR, "boundary_inner_filling_points.pcd")
        VOLUME_FILLED_PCD = os.path.join(OUTPUT_DIR, "total_fuse.pcd")
        RESULT_NPZ = os.path.join(OUTPUT_DIR, "raycast_result.npz")
    if args.frame_result is not None:
        STEP1_FRAME_NPZ = args.frame_result
    if args.center_result is not None:
        STEP2_5_NPZ = args.center_result
    if args.synthetic_gt is not None:
        SYNTHETIC_GT_PCD = args.synthetic_gt
    if args.fine_pcd is not None:
        FINE_FUSE_PCD = args.fine_pcd
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Data loading
# ============================================================

def load_inputs():
    stage1 = np.load(STEP1_FRAME_NPZ, allow_pickle=True)
    center_data = np.load(STEP2_5_NPZ, allow_pickle=True)

    gt_pcd = o3d.io.read_point_cloud(SYNTHETIC_GT_PCD)
    fine_pcd = o3d.io.read_point_cloud(FINE_FUSE_PCD)

    gt_points = np.asarray(gt_pcd.points)
    fine_points = np.asarray(fine_pcd.points)

    if len(gt_points) == 0:
        raise RuntimeError(f"Empty Synthetic GT point cloud: {SYNTHETIC_GT_PCD}")
    if len(fine_points) == 0:
        raise RuntimeError(f"Empty Fine Fuse point cloud: {FINE_FUSE_PCD}")

    roi_center = np.asarray(
        center_data["projected_defect_center_world"], dtype=float
    ).reshape(3)
    ray_origin = np.asarray(
        center_data["ray_origin_world"], dtype=float
    ).reshape(3)

    plane_origin = np.asarray(stage1["plane_origin"], dtype=float).reshape(3)
    u_axis = np.asarray(stage1["u_axis"], dtype=float).reshape(3)
    v_axis = np.asarray(stage1["v_axis"], dtype=float).reshape(3)
    n_axis = np.asarray(stage1["n_axis"], dtype=float).reshape(3)
    gt_height = float(np.asarray(stage1["extension_height_m"]).item())

    u_axis /= np.linalg.norm(u_axis)
    v_axis -= np.dot(v_axis, u_axis) * u_axis
    v_axis /= np.linalg.norm(v_axis)
    n_axis /= np.linalg.norm(n_axis)

    expected_v = np.cross(n_axis, u_axis)
    expected_v /= np.linalg.norm(expected_v)
    if np.dot(expected_v, v_axis) < 0:
        v_axis = -v_axis

    if np.dot(np.cross(u_axis, v_axis), n_axis) < 0.999:
        raise RuntimeError("Step 1 U/V/N frame is not right-handed and orthogonal.")

    return (
        gt_points, fine_points, roi_center, ray_origin,
        plane_origin, u_axis, v_axis, n_axis, gt_height,
    )


# ============================================================
# ROI filtering
# ============================================================

def local_coordinates(points, center, u_axis, v_axis, n_axis):
    relative = points - center[None, :]
    return np.column_stack((
        relative @ u_axis,
        relative @ v_axis,
        relative @ n_axis,
    ))


def filter_roi(points, center, u_axis, v_axis, n_axis, roi_height):
    local = local_coordinates(points, center, u_axis, v_axis, n_axis)
    radial_distance = np.linalg.norm(local[:, :2], axis=1)

    mask = (
        (radial_distance <= ROI_RADIUS)
        & (local[:, 2] >= 0.0)
        & (local[:, 2] <= roi_height)
    )
    return points[mask]


def calculate_max_ray_distance(ray_origin, roi_center, u_axis, v_axis,
                               n_axis, roi_height):
    local_origin = local_coordinates(
        ray_origin.reshape(1, 3), roi_center, u_axis, v_axis, n_axis
    )[0]

    radial_offset = np.linalg.norm(local_origin[:2])
    depth = local_origin[2]

    if radial_offset >= ROI_RADIUS or depth < 0.0 or depth > roi_height:
        raise RuntimeError(
            "ray_origin is outside the defect ROI. "
            f"Local ROI coordinates = {local_origin}"
        )

    max_radial = ROI_RADIUS + radial_offset
    max_depth = max(abs(depth), abs(roi_height - depth))
    return float(np.sqrt(max_radial**2 + max_depth**2) + RAY_STEP)


# ============================================================
# 3D direction sampling
# ============================================================

def fibonacci_sphere_directions(count):
    indices = np.arange(count, dtype=float)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))

    z = 1.0 - 2.0 * (indices + 0.5) / count
    radius = np.sqrt(1.0 - z * z)
    theta = golden_angle * indices

    directions = np.column_stack((
        radius * np.cos(theta),
        radius * np.sin(theta),
        z,
    ))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def generate_gt_adaptive_directions(
    base_directions, hit_distances, hit_source
):
    """Generate four local supplementary rays around each distant GT hit.

    The angular offset is distance-adaptive:
        delta_theta ~= target_surface_spacing / hit_distance

    Four rays are placed along +/- two orthogonal tangent directions.
    """
    candidate_indices = np.flatnonzero(
        (hit_source == 1)
        & np.isfinite(hit_distances)
        & (hit_distances > GT_ADAPTIVE_DISTANCE)
    )

    if not GT_ADAPTIVE_ENABLED or len(candidate_indices) == 0:
        return (
            np.empty((0, 3), dtype=float),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
        )

    supplementary = []
    parent_indices = []
    angular_offsets = []

    for ray_idx in candidate_indices:
        direction = base_directions[ray_idx]
        distance = hit_distances[ray_idx]

        delta_theta = GT_TARGET_SPACING / distance

        # Select a reference axis least aligned with the ray direction.
        reference = np.eye(3)[np.argmin(np.abs(direction))]
        e1 = np.cross(direction, reference)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(direction, e1)
        e2 /= np.linalg.norm(e2)

        tangent_offsets = (
            e1, -e1, e2, -e2
        )[:GT_SUPPLEMENTARY_RAYS_PER_HIT]

        for tangent in tangent_offsets:
            new_direction = direction + np.tan(delta_theta) * tangent
            new_direction /= np.linalg.norm(new_direction)

            supplementary.append(new_direction)
            parent_indices.append(ray_idx)
            angular_offsets.append(delta_theta)

    return (
        np.asarray(supplementary, dtype=float),
        np.asarray(parent_indices, dtype=int),
        np.asarray(angular_offsets, dtype=float),
    )


# ============================================================
# Ray marching and first-hit detection
# ============================================================

def raycast_first_hits(ray_origin, directions, gt_roi, fine_roi, max_distance):
    gt_tree = cKDTree(gt_roi)
    fine_tree = cKDTree(fine_roi)

    ray_count = len(directions)
    hit_points = np.full((ray_count, 3), np.nan, dtype=float)
    hit_distances = np.full(ray_count, np.nan, dtype=float)
    hit_source = np.zeros(ray_count, dtype=np.int8)
    rejected_candidates = np.zeros(ray_count, dtype=np.int32)

    # 0 = miss, 1 = GT hit, 2 = Fine Fuse hit, 3 = candidates rejected by support check.
    active = np.ones(ray_count, dtype=bool)
    steps = np.arange(
        IGNORE_START,
        max_distance + 0.5 * RAY_STEP,
        RAY_STEP,
    )

    for distance in steps:
        active_indices = np.flatnonzero(active)
        if len(active_indices) == 0:
            break

        sample_positions = (
            ray_origin[None, :]
            + distance * directions[active_indices]
        )

        gt_dist, gt_idx = gt_tree.query(sample_positions, k=1, workers=-1)
        fine_dist, fine_idx = fine_tree.query(sample_positions, k=1, workers=-1)

        choose_gt = gt_dist <= fine_dist
        nearest_dist = np.minimum(gt_dist, fine_dist)
        candidate_local = np.flatnonzero(nearest_dist <= HIT_THRESHOLD)

        if len(candidate_local) == 0:
            continue

        candidate_rays = active_indices[candidate_local]
        candidate_is_gt = choose_gt[candidate_local]

        candidate_points = np.empty((len(candidate_local), 3), dtype=float)
        candidate_points[candidate_is_gt] = gt_roi[gt_idx[candidate_local][candidate_is_gt]]
        candidate_points[~candidate_is_gt] = fine_roi[fine_idx[candidate_local][~candidate_is_gt]]

        # Require local point support to avoid accepting isolated noise.
        candidate_support = np.zeros(len(candidate_local), dtype=int)

        gt_candidates = np.flatnonzero(candidate_is_gt)
        if len(gt_candidates):
            neighborhoods = gt_tree.query_ball_point(
                candidate_points[gt_candidates], r=NEIGHBOR_RADIUS, workers=-1
            )
            candidate_support[gt_candidates] = np.fromiter(
                (len(x) for x in neighborhoods), dtype=int, count=len(gt_candidates)
            )

        fine_candidates = np.flatnonzero(~candidate_is_gt)
        if len(fine_candidates):
            neighborhoods = fine_tree.query_ball_point(
                candidate_points[fine_candidates], r=NEIGHBOR_RADIUS, workers=-1
            )
            candidate_support[fine_candidates] = np.fromiter(
                (len(x) for x in neighborhoods), dtype=int, count=len(fine_candidates)
            )

        supported = candidate_support >= MIN_HIT_NEIGHBORS
        rejected_rays = candidate_rays[~supported]
        rejected_candidates[rejected_rays] += 1

        accepted_local = np.flatnonzero(supported)
        if len(accepted_local) == 0:
            continue

        accepted_rays = candidate_rays[accepted_local]
        accepted_points = candidate_points[accepted_local]
        accepted_is_gt = candidate_is_gt[accepted_local]

        hit_points[accepted_rays] = accepted_points
        hit_distances[accepted_rays] = np.einsum(
            "ij,ij->i",
            accepted_points - ray_origin[None, :],
            directions[accepted_rays],
        )
        hit_source[accepted_rays] = np.where(accepted_is_gt, 1, 2)
        active[accepted_rays] = False

    # Mark rays that encountered candidates but never passed the support check.
    hit_source[(hit_source == 0) & (rejected_candidates > 0)] = 3

    return hit_points, hit_distances, hit_source, rejected_candidates


# ============================================================
# Fine Fuse ray-tube sampling
# ============================================================

def collect_fine_ray_tube_points(
    fine_roi,
    ray_origin,
    directions,
    hit_points,
    hit_distances,
    hit_source,
):
    """
    For each OBS first hit, collect all Fine Fuse ROI points inside a
    finite cylinder aligned with that ray.

    The cylinder is centered at the first-hit point:
      radial distance <= RAY_TUBE_RADIUS
      axial offset   <= RAY_TUBE_HALF_LENGTH

    Returns unique original Fine Fuse points and their ROI indices.
    """
    fine_tree = cKDTree(fine_roi)
    obs_ray_indices = np.flatnonzero(hit_source == 2)

    if len(obs_ray_indices) == 0:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=int)

    # A sphere enclosing the finite cylinder limits candidate lookup.
    query_radius = np.sqrt(
        RAY_TUBE_RADIUS ** 2 + RAY_TUBE_HALF_LENGTH ** 2
    )

    collected_indices = []

    for ray_idx in obs_ray_indices:
        hit_point = hit_points[ray_idx]
        ray_direction = directions[ray_idx]
        hit_distance = hit_distances[ray_idx]

        candidate_indices = fine_tree.query_ball_point(
            hit_point, r=query_radius
        )
        if not candidate_indices:
            continue

        candidate_indices = np.asarray(candidate_indices, dtype=int)
        relative = fine_roi[candidate_indices] - ray_origin[None, :]

        # Signed axial coordinate measured from the common ray origin.
        axial_positions = relative @ ray_direction
        axial_offset = axial_positions - hit_distance

        # Perpendicular distance from each candidate point to this ray.
        perpendicular_vectors = (
            relative - axial_positions[:, None] * ray_direction[None, :]
        )
        radial_distance = np.linalg.norm(perpendicular_vectors, axis=1)

        inside_tube = (
            (radial_distance <= RAY_TUBE_RADIUS)
            & (np.abs(axial_offset) <= RAY_TUBE_HALF_LENGTH)
        )

        if np.any(inside_tube):
            collected_indices.append(candidate_indices[inside_tube])

    if not collected_indices:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=int)

    # Deduplicate by original Fine Fuse ROI point index.
    unique_indices = np.unique(np.concatenate(collected_indices))
    return fine_roi[unique_indices], unique_indices


# ============================================================
# Second-center ray interior filling
# ============================================================

def generate_inner_filling_points(
    ray_origin, directions, hit_distances, hit_source,
    step=INNER_FILLING_STEP,
):
    """Sample valid Stage 2 rays from the recentered origin to their first hit."""
    filling = []
    valid_indices = np.flatnonzero(
        ((hit_source == 1) | (hit_source == 2))
        & np.isfinite(hit_distances)
        & (hit_distances > step)
    )

    for ray_idx in valid_indices:
        sample_distances = np.arange(step, hit_distances[ray_idx], step)
        if len(sample_distances) == 0:
            continue
        filling.append(
            ray_origin[None, :]
            + sample_distances[:, None] * directions[ray_idx][None, :]
        )

    if not filling:
        return np.empty((0, 3), dtype=float)

    return deduplicate_points(np.vstack(filling))


# ============================================================
# Visualization helpers
# ============================================================

def make_cloud(points, color):
    pcd = o3d.geometry.PointCloud()
    if len(points):
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
        pcd.paint_uniform_color(color)
    return pcd


def make_sphere(center, radius, color):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(np.asarray(center, dtype=float))
    sphere.paint_uniform_color(color)
    return sphere


def make_roi_cylinder(center, n_axis, radius, height):
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius, height=height, resolution=80, split=4
    )
    mesh.paint_uniform_color([1.0, 0.85, 0.10])

    z_axis = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_axis, n_axis)
    dot = np.clip(np.dot(z_axis, n_axis), -1.0, 1.0)

    if np.linalg.norm(cross) < 1e-9:
        rotation = np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        axis = cross / np.linalg.norm(cross)
        angle = np.arccos(dot)
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)

    mesh.rotate(rotation, center=np.zeros(3))
    mesh.translate(center + 0.5 * height * n_axis)
    return mesh


def select_evenly_spaced_indices(indices, count):
    if len(indices) <= count:
        return indices
    positions = np.linspace(0, len(indices) - 1, count).round().astype(int)
    return indices[positions]


def make_ray_lines(ray_origin, directions, hit_points, ray_indices):
    points = [ray_origin]
    lines = []
    for i, ray_index in enumerate(ray_indices):
        points.append(hit_points[ray_index])
        lines.append([0, i + 1])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.asarray(points))
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.paint_uniform_color([1.0, 0.55, 0.05])
    return line_set


def visualize_roi(gt_roi, fine_roi, ray_origin, roi_center, n_axis, roi_height):
    geometries = [
        make_cloud(gt_roi, [0.10, 0.75, 0.25]),
        make_cloud(fine_roi, [0.10, 0.35, 1.00]),
        make_roi_cylinder(roi_center, n_axis, ROI_RADIUS, roi_height),
        make_sphere(ray_origin, 0.004, [1.0, 0.05, 0.05]),
    ]

    print("\nROI visualization:")
    print("  Green  : Synthetic GT inside ROI")
    print("  Blue   : Fine Fuse inside ROI")
    print("  Yellow : cylindrical ROI boundary")
    print("  Red    : ray origin")

    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Stage 2 Raycast - ROI and Ray Origin",
        width=1500,
        height=950,
    )


def visualize_rays_and_hits(gt_roi, fine_roi, ray_origin, directions,
                            hit_points, hit_source, fine_tube_points):
    valid_indices = np.flatnonzero((hit_source == 1) | (hit_source == 2))
    display_ray_indices = select_evenly_spaced_indices(
        valid_indices, NUM_DISPLAY_RAYS
    )
    purple_indices = select_evenly_spaced_indices(
        np.arange(len(fine_tube_points)), NUM_PURPLE_HIT_POINTS
    )

    gt_hits = hit_points[hit_source == 1]
    fine_first_hits = hit_points[hit_source == 2]
    purple_points = fine_tube_points[purple_indices]

    geometries = [
        #make_cloud(gt_roi, [0.78, 0.78, 0.78]),
        #make_cloud(fine_roi, [0.48, 0.48, 0.48]),
        make_cloud(gt_hits, [0.10, 0.75, 0.25]),
        make_cloud(fine_first_hits, [0.10, 0.35, 1.00]),
        make_cloud(purple_points, [0.75, 0.05, 0.85]),
        make_sphere(ray_origin, 0.004, [1.0, 0.05, 0.05]),
    ]

    if len(display_ray_indices):
        geometries.append(make_ray_lines(
            ray_origin, directions, hit_points, display_ray_indices
        ))


    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Stage 2 Raycast - Six Rays and OBS Ray Tubes",
        width=1500,
        height=950,
    )

def visualize_final_boundary(gt_hits, fine_tube_points):
    geometries = [
        make_cloud(gt_hits, [0.10, 0.75, 0.25]),
        make_cloud(fine_tube_points, [0.10, 0.35, 1.00]),
    ]

    print("\nFinal boundary visualization:")
    print("  Green : Synthetic GT boundary hits")
    print("  Blue  : Fine Fuse ray-tube surface points")

    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Stage 2 Raycast - Final Boundary Hit Points",
        width=1500,
        height=950,
    )


# ============================================================
# Save results
# ============================================================

def save_point_cloud(points, path, color, *, optional=False):
    if len(points) == 0:
        if not optional:
            raise RuntimeError(f"Required point cloud is empty: {path}")
        print(f"Skipping empty diagnostic cloud (no file written): {path}")
        return
    pcd = make_cloud(points, color)
    if not o3d.io.write_point_cloud(path, pcd):
        raise RuntimeError(f"Failed to save point cloud: {path}")


def deduplicate_points(points, voxel_size=FINAL_DEDUP_VOXEL_SIZE):
    """Remove overlapping points between the two raycasting rounds."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)

    voxel_keys = np.floor(points / voxel_size).astype(np.int64)
    _, unique_indices = np.unique(voxel_keys, axis=0, return_index=True)
    return points[np.sort(unique_indices)]


def estimate_recentered_origin(gt_first_hits, fine_first_hits):
    """Estimate a balanced center from the two first-hit surface sets."""
    centers = []
    if len(gt_first_hits):
        centers.append(np.mean(gt_first_hits, axis=0))
    if len(fine_first_hits):
        centers.append(np.mean(fine_first_hits, axis=0))

    if not centers:
        raise RuntimeError("The first raycasting round produced no valid first-hit points.")

    # Equal weighting prevents the denser OBS cloud from dominating the center.
    return np.mean(np.asarray(centers), axis=0)


def select_stage2_origin(initial, estimated, gt_roi, fine_roi):
    # With a zero first step, a surface inside HIT_THRESHOLD stops every ray.
    gt_tree, obs_tree = cKDTree(gt_roi), cKDTree(fine_roi)
    def clearance(points):
        return np.minimum(gt_tree.query(points)[0], obs_tree.query(points)[0])

    distance = clearance(estimated)
    if distance > HIT_THRESHOLD:
        return estimated

    # Stay on the Stage 1 side of the first surface along the center shift.
    count = max(2, int(np.ceil(np.linalg.norm(estimated - initial) / RAY_STEP)) + 1)
    candidates = np.linspace(initial, estimated, count)
    distances = clearance(candidates)
    stop = np.flatnonzero(distances <= HIT_THRESHOLD)[0]
    if stop == 0:
        raise RuntimeError("Both ray origins are within HIT_THRESHOLD of a surface. "
                           "Check Step 2.5 ray_origin_world and the ROI clouds.")
    best = np.argmax(distances[:stop])
    print(f"Stage 2 origin adjusted: estimated clearance {distance * 1000:.2f} mm, "
          f"selected clearance {distances[best] * 1000:.2f} mm")
    return candidates[best]


def points_on_plane(points, plane_model, distance_threshold=TOP_PLANE_DISTANCE_THRESHOLD):
    """Select points whose absolute distance to the plane is within the threshold."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    normal = np.asarray(plane_model[:3], dtype=float)
    normal /= np.linalg.norm(normal)
    d = float(plane_model[3])
    distances = np.abs(points @ normal + d)
    return points[distances <= distance_threshold]


def calculate_centroid(points, name):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        raise RuntimeError(f"Cannot calculate {name}: point cloud is empty.")
    return np.mean(points, axis=0)


def save_results(
    gt_hits, fine_first_hits, fine_tube_points, fine_tube_indices,
    merged_points, fine_tube_points_raw, roi_center, roi_height,
    stage1_origin, stage1_directions, stage1_hit_points,
    stage1_hit_distances, stage1_hit_source, stage1_rejected,
    stage1_initial_ray_count, stage1_adaptive_parent_indices,
    stage1_adaptive_angles,
    stage2_origin, stage2_directions, stage2_hit_points,
    stage2_hit_distances, stage2_hit_source, stage2_rejected,
    stage2_initial_ray_count, stage2_adaptive_parent_indices,
    stage2_adaptive_angles, stage1_gt_hits, stage1_fine_first_hits,
    stage1_fine_tube_points, stage2_gt_hits, stage2_fine_first_hits,
    stage2_fine_tube_points, gt_top_hits, top_plane_center,
    repair_point_center, top_plane_model, u_axis, v_axis, n_axis,
):
    save_point_cloud(gt_hits, GT_HITS_PCD, [0.10, 0.75, 0.25])
    save_point_cloud(gt_top_hits, GT_TOP_HITS_PCD, [0.10, 0.75, 0.25])
    save_point_cloud(fine_first_hits, FINE_FIRST_HITS_PCD, [0.10, 0.35, 1.00])
    save_point_cloud(fine_tube_points, FINE_HITS_PCD, [0.10, 0.35, 1.00])
    save_point_cloud(merged_points, MERGED_HITS_PCD, [0.75, 0.05, 0.85])

    np.savez(
        RESULT_NPZ,
        # Final combined outputs.
        gt_hit_points=gt_hits,
        gt_top_hit_points=gt_top_hits,
        fine_first_hit_points=fine_first_hits,
        fine_tube_points=fine_tube_points,
        fine_tube_points_before_dedup=fine_tube_points_raw,
        fine_tube_roi_indices=fine_tube_indices,
        merged_boundary_points=merged_points,
        roi_center_world=roi_center,
        roi_radius_m=np.asarray(ROI_RADIUS),
        roi_height_m=np.asarray(roi_height),
        # Geometry metadata for downstream depression grip.
        top_plane_center=top_plane_center,
        repair_point_center=repair_point_center,
        top_plane_model=top_plane_model,
        u_axis=u_axis,
        v_axis=v_axis,
        n_axis=n_axis,
        # Stage-specific origins and raw ray results.
        stage1_ray_origin_world=stage1_origin,
        stage2_ray_origin_world=stage2_origin,
        stage1_ray_directions=stage1_directions,
        stage2_ray_directions=stage2_directions,
        stage1_hit_points=stage1_hit_points,
        stage2_hit_points=stage2_hit_points,
        stage1_hit_distances_m=stage1_hit_distances,
        stage2_hit_distances_m=stage2_hit_distances,
        stage1_hit_source=stage1_hit_source,
        stage2_hit_source=stage2_hit_source,
        stage1_rejected_candidate_counts=stage1_rejected,
        stage2_rejected_candidate_counts=stage2_rejected,
        # Stage-specific surface subsets.
        stage1_gt_hit_points=stage1_gt_hits,
        stage1_fine_first_hit_points=stage1_fine_first_hits,
        stage1_fine_tube_points=stage1_fine_tube_points,
        stage2_gt_hit_points=stage2_gt_hits,
        stage2_fine_first_hit_points=stage2_fine_first_hits,
        stage2_fine_tube_points=stage2_fine_tube_points,
        # Sampling metadata.
        stage1_initial_ray_count=np.asarray(stage1_initial_ray_count),
        stage2_initial_ray_count=np.asarray(stage2_initial_ray_count),
        stage1_adaptive_parent_ray_indices=stage1_adaptive_parent_indices,
        stage2_adaptive_parent_ray_indices=stage2_adaptive_parent_indices,
        stage1_adaptive_angular_offsets_rad=stage1_adaptive_angles,
        stage2_adaptive_angular_offsets_rad=stage2_adaptive_angles,
        recentered_num_rays=np.asarray(RECENTERED_NUM_RAYS),
        adaptive_enabled=np.asarray(GT_ADAPTIVE_ENABLED),
        adaptive_distance_threshold_m=np.asarray(GT_ADAPTIVE_DISTANCE),
        adaptive_target_spacing_m=np.asarray(GT_TARGET_SPACING),
        adaptive_rays_per_gt_hit=np.asarray(GT_SUPPLEMENTARY_RAYS_PER_HIT),
        ignore_start_m=np.asarray(IGNORE_START),
        ray_step_m=np.asarray(RAY_STEP),
        hit_threshold_m=np.asarray(HIT_THRESHOLD),
        neighbor_radius_m=np.asarray(NEIGHBOR_RADIUS),
        min_hit_neighbors=np.asarray(MIN_HIT_NEIGHBORS),
        ray_tube_radius_m=np.asarray(RAY_TUBE_RADIUS),
        ray_tube_half_length_m=np.asarray(RAY_TUBE_HALF_LENGTH),
        final_dedup_voxel_size_m=np.asarray(FINAL_DEDUP_VOXEL_SIZE),
    )

# ============================================================
# Main
# ============================================================

def compare_origins(initial, centroid, selected, directions, distances, sources,
                    gt_hits, obs_hits, gt_roi, fine_roi, roi_center, normal, height, show):
    """Estimate a maximum-clearance sphere on sampled Stage 1 ray interiors."""
    valid = np.isin(sources, [1, 2]) & np.isfinite(distances) & (distances > 0)
    if not valid.any() or not len(gt_hits) or not len(obs_hits):
        raise RuntimeError("Comparison needs positive ray lengths and both GT and OBS first hits.")
    # First hits are sparse. Check all observed/GT samples as well, including
    # surfaces hidden from the initial viewpoint. Never extend a missed ray.
    hits = cKDTree(np.unique(np.vstack((gt_hits, obs_hits)), axis=0))
    surfaces = cKDTree(np.vstack((gt_roi, fine_roi)))

    def clearance(points):
        relative = points - roi_center
        depth = relative @ normal
        radial = np.linalg.norm(relative - depth[:, None] * normal, axis=1)
        limit = np.minimum(np.minimum(depth, height - depth), ROI_RADIUS - radial)
        first = hits.query(points, workers=-1)[0]
        full = surfaces.query(points, workers=-1)[0]
        return np.minimum(np.minimum(first, full), limit)

    best = initial.copy()
    initial_r, centroid_r, selected_r = clearance(np.array([initial, centroid, selected]))
    radius = initial_r
    # Keep one real ray sample per 0.5 mm cell. A voxel centroid could lie
    # off the ray or on the other side of a thin wall.
    visited = set()
    ids = np.flatnonzero(valid)
    for start in range(0, len(ids), 4096):
        batch = ids[start:start + 4096]
        lengths = distances[batch]
        steps = np.arange(RAY_STEP, lengths.max(), RAY_STEP)
        row, col = np.nonzero(steps[None, :] < lengths[:, None])
        offsets = directions[batch[row]] * steps[col, None]
        cells = np.rint(offsets / RAY_STEP).astype(np.int32)
        cell_type = np.dtype((np.void, cells.strides[0]))
        keys, indices = np.unique(cells.view(cell_type).ravel(), return_index=True)
        keys = keys.tolist()
        fresh = [idx for key, idx in zip(keys, indices) if key not in visited]
        if not fresh:
            continue
        visited.update(keys)
        candidates = initial + offsets[fresh]
        radii = clearance(candidates)
        winner = np.argmax(radii)
        if radii[winner] > radius:
            radius = radii[winner]
            best = candidates[winner]

    # Refine inside the current sphere so the search stays in the same gap.
    grid = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    for scale in (0.5, 0.25, 0.125, 0.0625):
        offsets = grid * (scale * RAY_STEP)
        candidates = best + offsets[np.linalg.norm(offsets, axis=1) < radius]
        if not len(candidates):
            break
        radii = clearance(candidates)
        winner = np.argmax(radii)
        if radii[winner] > radius:
            best, radius = candidates[winner], radii[winner]

    if radius <= HIT_THRESHOLD:
        raise RuntimeError("No sphere candidate clears the ray hit threshold.")
    path = os.path.join(OUTPUT_DIR, "origin_comparison.npz")
    np.savez_compressed(
        path, stage1_ray_origin_world=initial, centroid_world=centroid,
        original_stage2_origin_world=selected, sphere_center_world=best,
        sphere_radius_m=radius, initial_clearance_m=initial_r,
        centroid_clearance_m=centroid_r, original_stage2_clearance_m=selected_r,
        stage1_gt_hit_points=gt_hits, stage1_fine_first_hit_points=obs_hits,
        sample_step_m=RAY_STEP, valid_ray_count=len(ids),
    )
    print("\nOrigin comparison only (no Stage 2 raycast)")
    for name, point, gap in (("Initial", initial, initial_r), ("Centroid", centroid, centroid_r),
                             ("Original Stage 2", selected, selected_r), ("Sphere", best, radius)):
        print(f"{name}: {point} m, clearance {gap * 1000:.3f} mm")
    print(f"Sphere vs original Stage 2: {np.linalg.norm(best-selected)*1000:.3f} mm")
    print(f"Saved: {path}")
    if not show:
        return
    size = min(0.001, radius / 5)
    wire = o3d.geometry.LineSet.create_from_triangle_mesh(
        o3d.geometry.TriangleMesh.create_sphere(radius=float(radius), resolution=12)
    )
    wire.translate(best)
    wire.paint_uniform_color([1., .83, 0.])
    objects = [
        make_cloud(obs_hits, [.08, .42, 1.]), make_cloud(gt_hits, [.05, .8, .25]),
        make_sphere(initial, size, [.7, .05, 1.]),
        make_sphere(centroid, size, [1., .45, 0.]),
        make_sphere(best, size, [1., .02, .02]), wire,
    ]
    if np.linalg.norm(selected - centroid) > 1e-8:
        print("Cyan: original Stage 2 origin after clearance adjustment")
        objects.append(make_sphere(selected, size, [0., 1., 1.]))
    show_point_cloud_for_three_seconds(
        objects, window_name="Blue OBS | Green GT | Purple initial | Orange centroid | Red sphere center",
        width=1280, height=900,
    )


def main(compare=False, show_comparison=True):
    (
        gt_points, fine_points, roi_center, ray_origin,
        plane_origin, u_axis, v_axis, n_axis, gt_height,
    ) = load_inputs()

    roi_height = gt_height + ROI_HEIGHT_PADDING

    gt_roi = filter_roi(
        gt_points, roi_center, u_axis, v_axis, n_axis, roi_height
    )
    fine_roi = filter_roi(
        fine_points, roi_center, u_axis, v_axis, n_axis, roi_height
    )

    if len(gt_roi) == 0 or len(fine_roi) == 0:
        raise RuntimeError(
            f"Empty ROI cloud: GT={len(gt_roi)}, Fine Fuse={len(fine_roi)}"
        )

    print("\n========== TWO-STAGE RECENTERED RAYCASTING ==========")
    print(f"Initial ray origin       : {ray_origin}")
    print(f"Rays per global pass     : {NUM_RAYS}")
    print(f"Ignore start             : {IGNORE_START * 1000:.1f} mm")
    print(f"Ray step                 : {RAY_STEP * 1000:.2f} mm")
    print(f"Hit threshold            : {HIT_THRESHOLD * 1000:.1f} mm")

    # ========================================================
    # Stage 1: original raycasting + GT adaptive sampling.
    # ========================================================
    stage1_max_distance = calculate_max_ray_distance(
        ray_origin, roi_center, u_axis, v_axis, n_axis, roi_height
    )
    stage1_initial_directions = fibonacci_sphere_directions(NUM_RAYS)

    stage1_initial_points, stage1_initial_distances, stage1_initial_source, stage1_initial_rejected = (
        raycast_first_hits(
            ray_origin, stage1_initial_directions,
            gt_roi, fine_roi, stage1_max_distance
        )
    )

    stage1_adaptive_directions, stage1_adaptive_parent_indices, stage1_adaptive_angles = (
        generate_gt_adaptive_directions(
            stage1_initial_directions,
            stage1_initial_distances,
            stage1_initial_source,
        )
    )

    if len(stage1_adaptive_directions):
        stage1_adaptive_points, stage1_adaptive_distances, stage1_adaptive_source, stage1_adaptive_rejected = (
            raycast_first_hits(
                ray_origin, stage1_adaptive_directions,
                gt_roi, fine_roi, stage1_max_distance
            )
        )
    else:
        stage1_adaptive_points = np.empty((0, 3), dtype=float)
        stage1_adaptive_distances = np.empty(0, dtype=float)
        stage1_adaptive_source = np.empty(0, dtype=np.int8)
        stage1_adaptive_rejected = np.empty(0, dtype=np.int32)

    stage1_directions = np.vstack((stage1_initial_directions, stage1_adaptive_directions))
    stage1_hit_points = np.vstack((stage1_initial_points, stage1_adaptive_points))
    stage1_hit_distances = np.concatenate((stage1_initial_distances, stage1_adaptive_distances))
    stage1_hit_source = np.concatenate((stage1_initial_source, stage1_adaptive_source))
    stage1_rejected = np.concatenate((stage1_initial_rejected, stage1_adaptive_rejected))

    stage1_gt_hits = stage1_hit_points[stage1_hit_source == 1]
    stage1_fine_first_hits = stage1_hit_points[stage1_hit_source == 2]
    stage1_fine_tube_points, stage1_fine_tube_indices = collect_fine_ray_tube_points(
        fine_roi, ray_origin, stage1_directions,
        stage1_hit_points, stage1_hit_distances, stage1_hit_source,
    )

    # ========================================================
    # Stage 2: estimate a new center, then repeat the same raycast.
    # ========================================================
    # ========================================================
    # Uniform sampling for center estimation
    # ========================================================]
    CENTER_VOXEL_SIZE = 0.003  # 3 mm

    gt_pcd = o3d.geometry.PointCloud()
    gt_pcd.points = o3d.utility.Vector3dVector(stage1_gt_hits)
    obs_pcd = o3d.geometry.PointCloud()
    obs_pcd.points = o3d.utility.Vector3dVector(stage1_fine_first_hits)
    gt_center_pcd = gt_pcd.voxel_down_sample( CENTER_VOXEL_SIZE)
    obs_center_pcd = obs_pcd.voxel_down_sample( CENTER_VOXEL_SIZE )
    gt_center_points = np.asarray(gt_center_pcd.points)
    obs_center_points = np.asarray(obs_center_pcd.points)


    recentered_origin = estimate_recentered_origin(
        gt_center_points, obs_center_points
    )
    centroid_origin = recentered_origin
    recentered_origin = select_stage2_origin(ray_origin, centroid_origin, gt_roi, fine_roi)
    if compare:
        compare_origins(
            ray_origin, centroid_origin, recentered_origin, stage1_directions,
            stage1_hit_distances, stage1_hit_source, stage1_gt_hits,
            stage1_fine_first_hits, gt_roi, fine_roi, roi_center, n_axis,
            gt_height, show_comparison,
        )
        return
    stage2_max_distance = calculate_max_ray_distance(
        recentered_origin, roi_center, u_axis, v_axis, n_axis, roi_height
    )

    gt_center_distance = cKDTree(gt_roi).query(recentered_origin, k=1)[0]
    fine_center_distance = cKDTree(fine_roi).query(recentered_origin, k=1)[0]

    print("\n========== RECENTERING ==========")
    print(f"Stage 1 origin            : {ray_origin}")
    print(f"Selected Stage 2 origin  : {recentered_origin}")
    print(f"Center displacement       : {np.linalg.norm(recentered_origin - ray_origin) * 1000:.2f} mm")
    print(f"Nearest GT surface       : {gt_center_distance * 1000:.2f} mm")
    print(f"Nearest OBS surface      : {fine_center_distance * 1000:.2f} mm")

    stage2_initial_directions = fibonacci_sphere_directions(RECENTERED_NUM_RAYS)
    stage2_initial_points, stage2_initial_distances, stage2_initial_source, stage2_initial_rejected = (
        raycast_first_hits(
            recentered_origin, stage2_initial_directions,
            gt_roi, fine_roi, stage2_max_distance
        )
    )

    stage2_adaptive_directions, stage2_adaptive_parent_indices, stage2_adaptive_angles = (
        generate_gt_adaptive_directions(
            stage2_initial_directions,
            stage2_initial_distances,
            stage2_initial_source,
        )
    )

    if len(stage2_adaptive_directions):
        stage2_adaptive_points, stage2_adaptive_distances, stage2_adaptive_source, stage2_adaptive_rejected = (
            raycast_first_hits(
                recentered_origin, stage2_adaptive_directions,
                gt_roi, fine_roi, stage2_max_distance
            )
        )
    else:
        stage2_adaptive_points = np.empty((0, 3), dtype=float)
        stage2_adaptive_distances = np.empty(0, dtype=float)
        stage2_adaptive_source = np.empty(0, dtype=np.int8)
        stage2_adaptive_rejected = np.empty(0, dtype=np.int32)

    stage2_directions = np.vstack((stage2_initial_directions, stage2_adaptive_directions))
    stage2_hit_points = np.vstack((stage2_initial_points, stage2_adaptive_points))
    stage2_hit_distances = np.concatenate((stage2_initial_distances, stage2_adaptive_distances))
    stage2_hit_source = np.concatenate((stage2_initial_source, stage2_adaptive_source))
    stage2_rejected = np.concatenate((stage2_initial_rejected, stage2_adaptive_rejected))

    stage2_gt_hits = stage2_hit_points[stage2_hit_source == 1]
    stage2_fine_first_hits = stage2_hit_points[stage2_hit_source == 2]
    stage2_fine_tube_points, stage2_fine_tube_indices = collect_fine_ray_tube_points(
        fine_roi, recentered_origin, stage2_directions,
        stage2_hit_points, stage2_hit_distances, stage2_hit_source,
    )

    # ========================================================
    # Final merge: combine both origins and remove near duplicates.
    # ========================================================
    all_gt_hits = np.vstack((stage1_gt_hits, stage2_gt_hits))
    all_fine_first_hits = np.vstack((stage1_fine_first_hits, stage2_fine_first_hits))

    all_fine_tube_indices = np.unique(np.concatenate((
        stage1_fine_tube_indices, stage2_fine_tube_indices
    )))
    all_fine_tube_points_raw = fine_roi[all_fine_tube_indices]
    all_fine_tube_points = deduplicate_points(all_fine_tube_points_raw)

    merged_raw = np.vstack((all_gt_hits, all_fine_tube_points_raw))
    merged_hits = deduplicate_points(merged_raw)
    all_gt_hits = deduplicate_points(all_gt_hits)
    all_fine_first_hits = deduplicate_points(all_fine_first_hits)
    all_fine_tube_points = deduplicate_points(all_fine_tube_points)

    # Optional interior filling along rays emitted from the Stage 2 center.
    inner_filling_points = np.empty((0, 3), dtype=float)
    volume_filled_points = merged_hits.copy()

    if inner_filling == 1:
        inner_filling_points = generate_inner_filling_points(
            recentered_origin,
            stage2_directions,
            stage2_hit_distances,
            stage2_hit_source,
            step=INNER_FILLING_STEP,
        )
        volume_filled_points = deduplicate_points(
            np.vstack((merged_hits, inner_filling_points))
        )

    # ========================================================
    # Geometry metadata and top-surface GT hits.
    # ========================================================
    top_plane_model = np.concatenate((
        n_axis,
        np.asarray([-np.dot(n_axis, plane_origin)], dtype=float)
    ))

    gt_top_points = points_on_plane(
        gt_points, top_plane_model, TOP_PLANE_DISTANCE_THRESHOLD
    )
    gt_top_hits = points_on_plane(
        all_gt_hits, top_plane_model, TOP_PLANE_DISTANCE_THRESHOLD
    )

    top_plane_center = calculate_centroid(
        gt_top_points, "top_plane_center"
    )

    repair_center_pcd = o3d.geometry.PointCloud()
    repair_center_pcd.points = o3d.utility.Vector3dVector(volume_filled_points)
    repair_center_pcd = repair_center_pcd.voxel_down_sample(
        REPAIR_CENTER_VOXEL_SIZE
    )
    repair_point_center = calculate_centroid(
        np.asarray(repair_center_pcd.points), "repair_point_center"
    )

    print("\n========== TWO-STAGE RAYCAST RESULT ==========")
    print(f"Stage 1 rays               : {len(stage1_directions)}")
    print(f"Stage 1 GT hits            : {len(stage1_gt_hits)}")
    print(f"Stage 1 OBS first hits     : {len(stage1_fine_first_hits)}")
    print(f"Stage 1 OBS tube points    : {len(stage1_fine_tube_points)}")
    print(f"Stage 2 rays               : {len(stage2_directions)}")
    print(f"Stage 2 GT hits            : {len(stage2_gt_hits)}")
    print(f"Stage 2 OBS first hits     : {len(stage2_fine_first_hits)}")
    print(f"Stage 2 OBS tube points    : {len(stage2_fine_tube_points)}")
    print(f"Final GT hits              : {len(all_gt_hits)}")
    print(f"Final OBS first hits       : {len(all_fine_first_hits)}")
    print(f"Final OBS tube points      : {len(all_fine_tube_points)}")
    print(f"Final merged boundary      : {len(merged_hits)}")
    if inner_filling == 1:
        print(f"Inner filling step         : {INNER_FILLING_STEP * 1000:.2f} mm")
        print(f"Inner filling points       : {len(inner_filling_points)}")
        print(f"Boundary + filling points  : {len(volume_filled_points)}")
    print(f"Dedup voxel size           : {FINAL_DEDUP_VOXEL_SIZE * 1000:.2f} mm")

    print(f"Top plane center         : {top_plane_center}")
    print(f"Repair point center      : {repair_point_center}")
    print(f"GT top hit points        : {len(gt_top_hits)}")

    save_results(
        all_gt_hits, all_fine_first_hits, all_fine_tube_points,
        all_fine_tube_indices, merged_hits, all_fine_tube_points_raw, roi_center, roi_height,
        ray_origin, stage1_directions, stage1_hit_points,
        stage1_hit_distances, stage1_hit_source, stage1_rejected,
        len(stage1_initial_directions), stage1_adaptive_parent_indices,
        stage1_adaptive_angles,
        recentered_origin, stage2_directions, stage2_hit_points,
        stage2_hit_distances, stage2_hit_source, stage2_rejected,
        len(stage2_initial_directions), stage2_adaptive_parent_indices,
        stage2_adaptive_angles,
        stage1_gt_hits, stage1_fine_first_hits, stage1_fine_tube_points,
        stage2_gt_hits, stage2_fine_first_hits, stage2_fine_tube_points,
        gt_top_hits, top_plane_center, repair_point_center,
        top_plane_model, u_axis, v_axis, n_axis,
    )

    # Save per-stage point clouds for direct comparison.
    save_point_cloud(stage1_gt_hits, os.path.join(OUTPUT_DIR, "stage1_gt_hits.pcd"), [0.10, 0.75, 0.25], optional=True)
    save_point_cloud(stage1_fine_tube_points, os.path.join(OUTPUT_DIR, "stage1_fine_tube_points.pcd"), [0.10, 0.35, 1.00], optional=True)
    save_point_cloud(stage2_gt_hits, os.path.join(OUTPUT_DIR, "stage2_gt_hits.pcd"), [0.10, 0.75, 0.25], optional=True)
    save_point_cloud(stage2_fine_tube_points, os.path.join(OUTPUT_DIR, "stage2_fine_tube_points.pcd"), [0.10, 0.35, 1.00], optional=True)

    if inner_filling == 1:
        save_point_cloud(
            inner_filling_points, INNER_FILLING_PCD, [1.0, 0.35, 0.05], optional=True
        )
        save_point_cloud(
            volume_filled_points, VOLUME_FILLED_PCD, [0.75, 0.05, 0.85]
        )

    print("\nSaved outputs:")
    print(f"  {GT_HITS_PCD}")
    print(f"  {GT_TOP_HITS_PCD}")
    print(f"  {FINE_FIRST_HITS_PCD}")
    print(f"  {FINE_HITS_PCD}")
    print(f"  {MERGED_HITS_PCD}")
    if inner_filling == 1:
        if len(inner_filling_points):
            print(f"  {INNER_FILLING_PCD}")
        print(f"  {VOLUME_FILLED_PCD}")
    print(f"  {RESULT_NPZ}")

    #if SHOW_ROI_VISUALIZATION:
    #    visualize_roi(
    #        gt_roi, fine_roi, ray_origin, roi_center, n_axis, roi_height
    #    )

    if SHOW_RAY_VISUALIZATION:
        visualize_rays_and_hits(
            gt_roi, fine_roi, ray_origin, stage1_directions,
            stage1_hit_points, stage1_hit_source, stage1_fine_tube_points
        )
        visualize_rays_and_hits(
            gt_roi, fine_roi, recentered_origin, stage2_directions,
            stage2_hit_points, stage2_hit_source, stage2_fine_tube_points
        )

    if SHOW_FINAL_BOUNDARY:
        visualize_final_boundary(all_gt_hits, all_fine_tube_points)



if __name__ == "__main__":
    args = parse_args()
    configure_paths(args)
    main(compare=args.compare_origins, show_comparison=not args.no_comparison_window)
