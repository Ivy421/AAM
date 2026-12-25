import sys
from pathlib import Path
import argparse
import os
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import show_point_cloud_for_three_seconds

# ============================================================
# Configuration
# ============================================================
DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"
STEP1_DIR = os.path.join(DATA_DIR, "step1")
STEP2_DIR = os.path.join(DATA_DIR, "step2")
STEP3_DIR = os.path.join(DATA_DIR, "step3")

STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
STEP2_5_NPZ = os.path.join(STEP2_DIR, "step2_5_center_offset_result.npz")
FINE_FUSE_PCD = r"E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_fuse.pcd"
REST_PCD = os.path.join(STEP1_DIR, "rest.pcd")
TOP_PLANE_PCD = os.path.join(STEP1_DIR, "top_plane.pcd")

OUTPUT_DIR = os.path.join(STEP3_DIR, "stage2_skeleton_filling")

ROI_RADIUS = 0.075                 # 75 mm
ROI_HEIGHT_PADDING = 0.010         # 10 mm beyond GT height
NON_TOP_MIN_DEPTH = 0.001          # exclude top-plane band: 1 mm

LAYER_STEP = 0.001                # 1.5 mm
LAYER_HALF_BAND = 0.00075          # +/- 0.75 mm
GRID_RES = 0.0005                  # 0.5 mm UV raster
MORPH_CLOSE_ITER = 1
MAX_BRIDGE_PIXELS = 18          # 9 mm at GRID_RES = 0.5 mm
MIN_LAYER_LENGTH_RATIO = 0.30  # below this ratio: Invalid
COMPLETE_LAYER_LENGTH_RATIO = 0.70  # at/above this ratio: Complete; otherwise Partial
REFERENCE_WEIGHT_NEAR = 0.70  # k+1 layer weight
REFERENCE_WEIGHT_FAR = 0.30   # k+2 layer weight
REFERENCE_MATCH_MAX_ERROR = 0.01  # 6 mm, observed-to-reference consistency
ENDPOINT_BRIDGE_SAMPLES = 12

MIN_LAYER_POINTS = 20
MIN_SKELETON_PIXELS = 8
REPRESENTATIVE_SAMPLES = 120
SPLINE_SMOOTHING = 0.0000001
FILLING_POINT_STEP = 0.0005          # 0.5 mm arc-length sampling
SKELETON_EXISTING_DISTANCE = 0.0005  # exclude samples near original skeleton

SHOW_VISUALIZATION = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Fill edge-completion layers using skeleton curves.")
    parser.add_argument("--frame-result", default=None, help="Step 1 plane-frame result NPZ.")
    parser.add_argument("--center-result", default=None, help="Step 2.5 center-offset result NPZ.")
    parser.add_argument("--pcd", default=None, help="Input fused point cloud.")
    parser.add_argument("--rest-pcd", default=None, help="Step 1 rest-point cloud.")
    parser.add_argument("--top-plane-pcd", default=None, help="Step 1 top-plane point cloud.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global DATA_DIR, STEP1_DIR, STEP2_DIR, STEP3_DIR
    global STEP1_FRAME_NPZ, STEP2_5_NPZ, FINE_FUSE_PCD, REST_PCD
    global TOP_PLANE_PCD, OUTPUT_DIR

    if args.output_dir is not None:
        DATA_DIR = args.output_dir
        STEP1_DIR = os.path.join(DATA_DIR, "step1")
        STEP2_DIR = os.path.join(DATA_DIR, "step2")
        STEP3_DIR = os.path.join(DATA_DIR, "step3")
        STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
        STEP2_5_NPZ = os.path.join(STEP2_DIR, "step2_5_center_offset_result.npz")
        REST_PCD = os.path.join(STEP1_DIR, "rest.pcd")
        TOP_PLANE_PCD = os.path.join(STEP1_DIR, "top_plane.pcd")
        OUTPUT_DIR = os.path.join(STEP3_DIR, "stage2_skeleton_filling")
    if args.frame_result is not None:
        STEP1_FRAME_NPZ = args.frame_result
    if args.center_result is not None:
        STEP2_5_NPZ = args.center_result
    if args.pcd is not None:
        FINE_FUSE_PCD = args.pcd
    if args.rest_pcd is not None:
        REST_PCD = args.rest_pcd
    if args.top_plane_pcd is not None:
        TOP_PLANE_PCD = args.top_plane_pcd
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Geometry helpers
# ============================================================
def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / (np.linalg.norm(v) + 1e-12)


def make_cloud(points, color):
    cloud = o3d.geometry.PointCloud()
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points):
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.paint_uniform_color(color)
    return cloud


def project_local(points, origin, u, v, n):
    rel = np.asarray(points) - origin[None, :]
    return np.column_stack((rel @ u, rel @ v, rel @ n))


# ============================================================
# Zhang-Suen skeletonization (adapted from Part 2)
# ============================================================
def draw_grid_line(mask, p0, p1):
    """Draw a 1-pixel line between two (row, col) grid coordinates."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    steps = int(np.max(np.abs(p1 - p0))) + 1
    ys = np.rint(np.linspace(p0[0], p1[0], steps)).astype(int)
    xs = np.rint(np.linspace(p0[1], p1[1], steps)).astype(int)
    valid = (
        (ys >= 0) & (ys < mask.shape[0])
        & (xs >= 0) & (xs < mask.shape[1])
    )
    mask[ys[valid], xs[valid]] = True


def bridge_wall_components(mask, min_area=2, max_bridge_pixels=18):
    """
    Connect nearby raster components by drawing straight lines between
    their nearest pixels. Start from the largest component and add the
    nearest remaining component while its gap is within the threshold.
    """
    mask = np.asarray(mask, dtype=bool)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)

    label_ids = np.arange(1, count + 1)
    areas = np.asarray(ndimage.sum(mask, labels, index=label_ids))
    keep_ids = label_ids[areas >= min_area]
    if len(keep_ids) == 0:
        keep_ids = np.asarray([label_ids[int(np.argmax(areas))]])

    start_label = int(keep_ids[int(np.argmax(areas[keep_ids - 1]))])
    connected = labels == start_label
    remaining = set(int(x) for x in keep_ids if int(x) != start_label)

    while remaining:
        _, nearest = ndimage.distance_transform_edt(
            ~connected, return_indices=True
        )
        best_label = None
        best_source = None
        best_target = None
        best_distance = np.inf

        for label_id in remaining:
            coords = np.column_stack(np.where(labels == label_id))
            if len(coords) == 0:
                continue
            nearest_coords = nearest[:, coords[:, 0], coords[:, 1]].T
            distances = np.linalg.norm(coords - nearest_coords, axis=1)
            idx = int(np.argmin(distances))
            if distances[idx] < best_distance:
                best_distance = float(distances[idx])
                best_label = label_id
                best_source = coords[idx]
                best_target = nearest_coords[idx]

        if best_label is None or best_distance > max_bridge_pixels:
            break

        draw_grid_line(connected, best_source, best_target)
        connected |= labels == best_label
        remaining.remove(best_label)

    return connected


def skeletonize_zhang_suen(mask, max_iter=200):
    image = np.asarray(mask, dtype=bool).copy()
    if image.sum() == 0:
        return image

    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = np.pad(image, 1, mode="constant", constant_values=False)
            p2, p3 = p[:-2, 1:-1], p[:-2, 2:]
            p4, p5 = p[1:-1, 2:], p[2:, 2:]
            p6, p7 = p[2:, 1:-1], p[2:, :-2]
            p8, p9 = p[1:-1, :-2], p[:-2, :-2]
            neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
            count = sum(neighbors)
            transitions = np.zeros_like(image, dtype=np.int16)
            for a, b in zip(neighbors, neighbors[1:] + neighbors[:1]):
                transitions += (~a & b)

            if step == 0:
                side_rule = ~(p2 & p4 & p6) & ~(p4 & p6 & p8)
            else:
                side_rule = ~(p2 & p4 & p8) & ~(p2 & p6 & p8)

            remove = image & (count >= 2) & (count <= 6) & (transitions == 1) & side_rule
            if np.any(remove):
                image[remove] = False
                changed = True
        if not changed:
            break
    return image


# ============================================================
# Extract and order the main skeleton path
# ============================================================
def extract_main_path(skeleton):
    labels, count = ndimage.label(skeleton, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.empty((0, 2))

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = labels == np.argmax(sizes)
    pixels = np.column_stack(np.where(main))
    if len(pixels) < 2:
        return pixels.astype(float)

    lookup = {tuple(p): i for i, p in enumerate(pixels)}
    rows, cols, weights = [], [], []
    for i, (y, x) in enumerate(pixels):
        for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1)):
            j = lookup.get((int(y + dy), int(x + dx)))
            if j is not None:
                w = np.sqrt(2.0) if dy and dx else 1.0
                rows.extend((i, j))
                cols.extend((j, i))
                weights.extend((w, w))

    graph = coo_matrix((weights, (rows, cols)), shape=(len(pixels), len(pixels))).tocsr()
    d0 = dijkstra(graph, directed=False, indices=0)
    a = int(np.argmax(d0))
    da, predecessors = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    b = int(np.argmax(da))

    ids = [b]
    current = b
    while current != a:
        current = int(predecessors[current])
        if current < 0:
            break
        ids.append(current)
    return pixels[np.asarray(ids[::-1], dtype=int)].astype(float)


def resample_path(path, count):
    if len(path) < 2:
        return np.empty((0, 2))
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    if arc[-1] < 1e-9:
        return np.empty((0, 2))
    target = np.linspace(0.0, arc[-1], count)
    return np.column_stack([np.interp(target, arc, path[:, k]) for k in range(2)])


# ============================================================
# Load inputs and extract non-top-plane defect ROI
# ============================================================
def load_inputs():
    frame = np.load(STEP1_FRAME_NPZ, allow_pickle=True)
    center_data = np.load(STEP2_5_NPZ, allow_pickle=True)
    fine = o3d.io.read_point_cloud(FINE_FUSE_PCD)
    points = np.asarray(fine.points)

    rest_pcd = o3d.io.read_point_cloud(REST_PCD)
    top_plane_pcd= o3d.io.read_point_cloud(TOP_PLANE_PCD)

    origin = np.asarray(frame["plane_origin"], dtype=float).reshape(3)
    u = normalize(np.asarray(frame["u_axis"], dtype=float).reshape(3))
    v = np.asarray(frame["v_axis"], dtype=float).reshape(3)
    n = normalize(np.asarray(frame["n_axis"], dtype=float).reshape(3))
    v = normalize(v - np.dot(v, u) * u)
    expected_v = normalize(np.cross(n, u))
    if np.dot(expected_v, v) < 0:
        v = -v
    if np.dot(np.cross(u, v), n) < 0.999:
        raise RuntimeError("Step 1 U/V/N frame is not right-handed and orthogonal.")

    center = np.asarray(center_data["projected_defect_center_world"], dtype=float).reshape(3)
    gt_height = float(np.asarray(frame["extension_height_m"]).item())
    return points, rest_pcd, top_plane_pcd, origin, u, v, n, center, gt_height


def extract_roi(points, origin, u, v, n, center, gt_height):
    local = project_local(points, origin, u, v, n)
    center_uv = project_local(center.reshape(1, 3), origin, u, v, n)[0, :2]
    radius = np.linalg.norm(local[:, :2] - center_uv[None, :], axis=1)
    depth = local[:, 2]
    keep = (
        (radius <= ROI_RADIUS)
        & (depth > NON_TOP_MIN_DEPTH)
        & (depth <= gt_height + ROI_HEIGHT_PADDING)
    )
    return points[keep], depth[keep], center_uv


# ============================================================
# Per-layer rasterization and skeleton extraction
# ============================================================
def make_layer_skeleton(layer_points, target_depth, origin, u, v, n,
                        u_min, v_min, width, height):
    local = project_local(layer_points, origin, u, v, n)
    x = np.rint((local[:, 0] - u_min) / GRID_RES).astype(int)
    y = np.rint((local[:, 1] - v_min) / GRID_RES).astype(int)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)

    occupancy = np.zeros((height, width), dtype=bool)
    occupancy[y[valid], x[valid]] = True
    structure = np.ones((3, 3), dtype=bool)

    # 1. First morphological closing.
    if MORPH_CLOSE_ITER:
        occupancy = ndimage.binary_closing(
            occupancy, structure=structure, iterations=MORPH_CLOSE_ITER
        )

    # 2. Bridge small gaps between nearby occupancy components.
    # GRID_RES=0.5 mm; 18 pixels therefore corresponds to 9 mm.
    occupancy = bridge_wall_components(
        occupancy, min_area=2, max_bridge_pixels=MAX_BRIDGE_PIXELS
    )

    # 3. Second closing reinforces the newly connected wall fragments.
    occupancy = ndimage.binary_closing(
        occupancy, structure=structure, iterations=1
    )

    # 4. Zhang-Suen skeletonization.
    skeleton = skeletonize_zhang_suen(occupancy)

    # 5. Preserve small skeleton fragments and bridge nearby residual gaps.
    skeleton = bridge_wall_components(
        skeleton, min_area=2, max_bridge_pixels=MAX_BRIDGE_PIXELS
    )

    sy, sx = np.where(skeleton)
    uv = np.column_stack((u_min + sx * GRID_RES, v_min + sy * GRID_RES))
    world = (
        origin[None, :] + uv[:, 0:1] * u[None, :]
        + uv[:, 1:2] * v[None, :] + target_depth * n[None, :]
    ) if len(uv) else np.empty((0, 3))
    return skeleton, world


# Fit one representative curve independently for each layer
# ============================================================
def resample_curve_by_step(curve, step):
    """Uniformly sample a 3D fitted curve by arc length."""
    curve = np.asarray(curve, dtype=float)
    if len(curve) < 2:
        return np.empty((0, 3))

    segment_lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(segment_lengths)]
    if arc[-1] < 1e-9:
        return np.empty((0, 3))

    target = np.arange(0.0, arc[-1], step)
    if len(target) == 0 or arc[-1] - target[-1] > 1e-9:
        target = np.r_[target, arc[-1]]
    return np.column_stack([
        np.interp(target, arc, curve[:, axis]) for axis in range(3)
    ])


def fit_layer_representative_curve(path_uv, depth, origin, u, v, n):
    """
    Fit a 2D B-spline to this layer's main skeleton path, then map it
    back to 3D while preserving this layer's actual depth.
    """
    if len(path_uv) < 4:
        return np.empty((0, 3)), np.empty((0, 3))

    sampled_uv = resample_path(path_uv, REPRESENTATIVE_SAMPLES)
    if len(sampled_uv) < 4:
        return np.empty((0, 3)), np.empty((0, 3))

    # Remove any numerically duplicated consecutive samples.
    keep = np.r_[True, np.linalg.norm(np.diff(sampled_uv, axis=0), axis=1) > 1e-10]
    sampled_uv = sampled_uv[keep]
    if len(sampled_uv) < 4:
        return np.empty((0, 3)), np.empty((0, 3))

    spline_degree = min(3, len(sampled_uv) - 1)
    tck, _ = splprep(
        sampled_uv.T,
        s=SPLINE_SMOOTHING * len(sampled_uv),
        k=spline_degree,
    )
    fitted_uv = np.column_stack(
        splev(np.linspace(0.0, 1.0, REPRESENTATIVE_SAMPLES), tck)
    )

    def uv_to_world(uv):
        return (
            origin[None, :]
            + uv[:, 0:1] * u[None, :]
            + uv[:, 1:2] * v[None, :]
            + depth * n[None, :]
        )

    return uv_to_world(sampled_uv), uv_to_world(fitted_uv)


# ============================================================
# Inter-layer reference construction and partial-path completion
# ============================================================
def path_length(path):
    if len(path) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def resample_open_path(path, count=REPRESENTATIVE_SAMPLES):
    return resample_path(np.asarray(path, dtype=float), count)


def align_reference_direction(reference, target):
    """Choose reference direction whose endpoints best match target endpoints."""
    if len(reference) < 2 or len(target) < 2:
        return reference
    direct = (
        np.linalg.norm(reference[0] - target[0])
        + np.linalg.norm(reference[-1] - target[-1])
    )
    reverse = (
        np.linalg.norm(reference[-1] - target[0])
        + np.linalg.norm(reference[0] - target[-1])
    )
    return reference if direct <= reverse else reference[::-1].copy()


def weighted_reference_curve(path_near, path_far):
    """Build a weighted reference after arc-length resampling and direction alignment."""
    near = resample_open_path(path_near)
    far = resample_open_path(path_far)
    if len(near) == 0 or len(far) == 0:
        return np.empty((0, 2))
    far = align_reference_direction(far, near)
    return (
        REFERENCE_WEIGHT_NEAR * near
        + REFERENCE_WEIGHT_FAR * far
    )


def hermite_bridge(p0, p1, tangent0, tangent1, samples=ENDPOINT_BRIDGE_SAMPLES):
    """Cubic Hermite connector between an observed endpoint and reference point."""
    distance = float(np.linalg.norm(p1 - p0))
    if distance < 1e-9:
        return np.asarray([p0, p1])
    m0 = normalize(tangent0) * distance
    m1 = normalize(tangent1) * distance
    t = np.linspace(0.0, 1.0, samples)
    h00 = 2*t**3 - 3*t**2 + 1
    h10 = t**3 - 2*t**2 + t
    h01 = -2*t**3 + 3*t**2
    h11 = t**3 - t**2
    return (
        h00[:, None] * p0
        + h10[:, None] * m0
        + h01[:, None] * p1
        + h11[:, None] * m1
    )


def complete_partial_path(observed, reference):
    """
    Extend a partial observed open path using the corresponding ends of a
    full inter-layer reference. Observed points remain unchanged; Hermite
    segments connect observed endpoints to the matched reference positions.
    """
    observed = np.asarray(observed, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if len(observed) < 2 or len(reference) < 4:
        return observed.copy(), np.empty((0, 2)), False, np.inf

    reference = align_reference_direction(reference, observed)
    d_start = np.linalg.norm(reference - observed[0], axis=1)
    d_end = np.linalg.norm(reference - observed[-1], axis=1)
    i_start = int(np.argmin(d_start))
    i_end = int(np.argmin(d_end))

    # If both observed endpoints map to nearly the same reference location,
    # the correspondence is ambiguous; do not force completion.
    if abs(i_end - i_start) < max(3, int(0.08 * len(reference))):
        return observed.copy(), np.empty((0, 2)), False, max(
            float(d_start[i_start]), float(d_end[i_end])
        )

    # Orient the observed path so its start maps before its end on reference.
    if i_start > i_end:
        observed = observed[::-1].copy()
        d_start, d_end = d_end, d_start
        i_start, i_end = i_end, i_start

    match_error = max(float(d_start[i_start]), float(d_end[i_end]))
    if match_error > REFERENCE_MATCH_MAX_ERROR:
        return observed.copy(), np.empty((0, 2)), False, match_error

    # Endpoint tangents estimated from a short local segment.
    tangent_start = observed[min(4, len(observed)-1)] - observed[0]
    tangent_end = observed[-1] - observed[max(0, len(observed)-5)]

    # Reference tails outside the observed segment.
    left_tail = reference[:i_start + 1]
    right_tail = reference[i_end:]

    left_bridge = hermite_bridge(
        left_tail[-1], observed[0],
        reference[min(i_start + 1, len(reference)-1)] - reference[max(0, i_start-1)],
        tangent_start,
    )
    right_bridge = hermite_bridge(
        observed[-1], right_tail[0],
        tangent_end,
        reference[min(i_end + 1, len(reference)-1)] - reference[max(0, i_end-1)],
    )

    completed = np.vstack((
        left_tail[:-1],
        left_bridge,
        observed,
        right_bridge[1:],
        right_tail[1:],
    ))
    added = np.vstack((left_tail[:-1], left_bridge[1:-1], right_bridge[1:-1], right_tail[1:]))
    return completed, added, True, match_error


# ============================================================
# Output and visualization
# ============================================================
def main():
    points, rest_pcd, top_plane_pcd, origin, u, v, n, center, gt_height = load_inputs()
    roi_points, roi_depths, center_uv = extract_roi(
        points, origin, u, v, n, center, gt_height
    )

    u_min, v_min = center_uv - ROI_RADIUS
    width = int(np.ceil(2 * ROI_RADIUS / GRID_RES)) + 1
    height = int(np.ceil(2 * ROI_RADIUS / GRID_RES)) + 1

    depth_min = max(NON_TOP_MIN_DEPTH, float(roi_depths.min()))
    depth_max = min(gt_height + ROI_HEIGHT_PADDING, float(roi_depths.max()))
    layer_depths = np.arange(
        depth_min + 0.5 * LAYER_STEP, depth_max, LAYER_STEP
    )

    records, skeleton_clouds = [], []
    print("\n========== LAYER-WISE SKELETON EXTRACTION ==========")
    print(f"Fine Fuse input points : {len(points)}")
    print(f"Non-top ROI points     : {len(roi_points)}")
    print(f"ROI radius             : {ROI_RADIUS * 1000:.1f} mm")
    print(f"Layer step             : {LAYER_STEP * 1000:.1f} mm")
    print(f"UV grid resolution     : {GRID_RES * 1000:.2f} mm")

    for i, depth in enumerate(layer_depths):
        mask = np.abs(roi_depths - depth) <= LAYER_HALF_BAND
        layer = roi_points[mask]
        if len(layer) < MIN_LAYER_POINTS:
            records.append({"depth": depth, "count": len(layer),
                            "skeleton_count": 0, "valid": False, "path_uv": np.empty((0, 2)),
                            "path_length": 0.0, "status": "invalid_sparse"})
            continue

        skeleton, skeleton_world = make_layer_skeleton(
            layer, depth, origin, u, v, n,
            u_min, v_min, width, height
        )
        path_pixels = extract_main_path(skeleton)
        if len(path_pixels):
            path_uv = np.column_stack((
                u_min + path_pixels[:, 1] * GRID_RES,
                v_min + path_pixels[:, 0] * GRID_RES
            ))
        else:
            path_uv = np.empty((0, 2))

        valid_layer = (
            len(skeleton_world) >= MIN_SKELETON_PIXELS and len(path_uv) >= 2
        )
        if len(skeleton_world):
            skeleton_clouds.append(skeleton_world)

        records.append({
            "depth": depth, "count": len(layer),
            "skeleton_count": len(skeleton_world),
            "valid": valid_layer,
            "path_uv": path_uv if valid_layer else np.empty((0, 2)),
            "path_length": path_length(path_uv) if valid_layer else 0.0,
            "status": "candidate" if valid_layer else "invalid_short"
        })
        print(
            f"Layer {i:03d} | depth={depth*1000:7.2f} mm | "
            f"points={len(layer):6d} | skeleton={len(skeleton_world):5d} | "
            f"valid={valid_layer}"
        )

    all_skeletons = (
        np.vstack(skeleton_clouds) if skeleton_clouds
        else np.empty((0, 3))
    )

    # Stage A: remove non-representative short skeleton layers.
    candidate_lengths = np.asarray(
        [r["path_length"] for r in records if r.get("valid", False) and r["path_length"] > 0]
    )
    median_length = float(np.median(candidate_lengths)) if len(candidate_lengths) else 0.0
    min_layer_length = MIN_LAYER_LENGTH_RATIO * median_length

    for record in records:
        if not record.get("valid", False):
            record["layer_type"] = "Invalid"
            continue

        if record["path_length"] < min_layer_length:
            record["valid"] = False
            record["status"] = "filtered_short"
            record["layer_type"] = "Invalid"
        elif record["path_length"] >= COMPLETE_LAYER_LENGTH_RATIO * median_length:
            record["layer_type"] = "Complete"
            record["status"] = "complete"
        else:
            record["layer_type"] = "Partial"
            record["status"] = "partial"

    # Build independent fitted paths for all retained layers.
    for record in records:
        if record.get("valid", False):
            record["path_resampled"] = resample_open_path(record["path_uv"])
        else:
            record["path_resampled"] = np.empty((0, 2))

    # Stage B/C: only Complete shallower layers may be used as references.
    # Partial layers remain eligible for completion, but never act as references.
    completed_skeletons = []
    added_completion_points = []
    completion_records = []

    for i, record in enumerate(records):
        if not record.get("valid", False):
            record["completion_status"] = "invalid"
            continue

        original_path = record["path_resampled"]
        completed_path = original_path.copy()
        added = np.empty((0, 2))
        completion_ok = False
        match_error = np.nan

        # Complete layers are trusted as references and are not themselves
        # modified by inter-layer completion.
        if record.get("layer_type") == "Complete":
            reference_ids = []
        else:
            # Search upward (toward smaller depth) for the nearest two
            # Complete layers. Partial layers are deliberately skipped.
            reference_ids = [
                j for j in range(i - 1, -1, -1)
                if records[j].get("layer_type") == "Complete"
                and len(records[j].get("path_resampled", [])) >= 4
            ][:2]

        if record.get("layer_type") == "Complete":
            pass
        elif len(reference_ids) == 2:
            reference = weighted_reference_curve(
                records[reference_ids[0]]["path_uv"],
                records[reference_ids[1]]["path_uv"],
            )
            completed_path, added, completion_ok, match_error = complete_partial_path(
                original_path, reference
            )
        elif len(reference_ids) == 1:
            # A single Complete layer can provide a weaker fallback reference.
            reference = resample_open_path(records[reference_ids[0]]["path_uv"])
            completed_path, added, completion_ok, match_error = complete_partial_path(
                original_path, reference
            )

        record["completed_path_uv"] = completed_path
        record["completion_status"] = "completed" if completion_ok else "kept_observed"
        record["reference_layer_indices"] = np.asarray(reference_ids, dtype=int)
        record["reference_match_error"] = match_error

        if completion_ok and len(added):
            added_world = (
                origin[None, :]
                + added[:, 0:1] * u[None, :]
                + added[:, 1:2] * v[None, :]
                + record["depth"] * n[None, :]
            )
            added_completion_points.append(added_world)

        # Retain the observed skeleton path separately from generated points.
        fitted_samples, fitted_curve = fit_layer_representative_curve(
            completed_path, record["depth"], origin, u, v, n
        )
        record["fitted_curve"] = fitted_curve
        if len(fitted_curve):
            completed_skeletons.append(fitted_curve)
            completion_records.append(record)

    completed_curves_all = (
        np.vstack(completed_skeletons) if completed_skeletons
        else np.empty((0, 3))
    )
    added_points_all = (
        np.vstack(added_completion_points) if added_completion_points
        else np.empty((0, 3))
    )

    # Stage D: Use all valid completed skeleton curves as filling points.
    filling_points = []

    for record in records:
        if (
            record.get("layer_type") == "Complete"
            or record.get("completion_status") == "completed"
        ):
            fitted_curve = record.get("fitted_curve", np.empty((0, 3)))

            if len(fitted_curve):
                filling_points.append(fitted_curve)

    filling_points_all = (
        np.vstack(filling_points)
        if filling_points else np.empty((0, 3))
    )

    # Merge the generated filling points with the complete original Step 1 rest cloud.
    rest_points = np.asarray(rest_pcd.points)
    merged_points = np.vstack((rest_points, filling_points_all))
    merged_pcd = o3d.geometry.PointCloud()
    merged_pcd.points = o3d.utility.Vector3dVector(merged_points)
    
    pre_raycast_points = np.vstack((top_plane_pcd.points, merged_points))
    pre_raycast_pcd = o3d.geometry.PointCloud()
    pre_raycast_pcd.points = o3d.utility.Vector3dVector(pre_raycast_points)


    # Keep original fitted curves for comparison, and save completed curves separately.
    original_curve_clouds = []
    original_curve_samples = []
    original_curve_layer_indices = []
    original_curve_layer_depths = []
    original_offsets = [0]

    for layer_index, record in enumerate(records):
        if not record.get("valid", False):
            continue
        _, original_fitted = fit_layer_representative_curve(
            record["path_uv"], record["depth"], origin, u, v, n
        )
        if len(original_fitted):
            original_curve_clouds.append(original_fitted)
            original_curve_samples.append(
                resample_open_path(record["path_uv"])
            )
            original_curve_layer_indices.append(layer_index)
            original_curve_layer_depths.append(record["depth"])
            original_offsets.append(original_offsets[-1] + len(original_fitted))

    original_curves_all = (
        np.vstack(original_curve_clouds) if original_curve_clouds
        else np.empty((0, 3))
    )
    original_samples_all = (
        np.vstack(original_curve_samples) if original_curve_samples
        else np.empty((0, 2))
    )

    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "fine_fuse_non_top_roi.pcd"),
        make_cloud(roi_points, [0.65, 0.65, 0.65])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "layer_skeletons_all.pcd"),
        make_cloud(all_skeletons, [0.10, 0.45, 1.00])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "representative_curves_original.pcd"),
        make_cloud(original_curves_all, [0.10, 0.45, 1.00])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "representative_curves_completed.pcd"),
        make_cloud(completed_curves_all, [0.95, 0.05, 0.75])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "skeleton_completion_added_points.pcd"),
        make_cloud(added_points_all, [1.00, 0.45, 0.05])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "defect_filling_added_points.pcd"),
        make_cloud(filling_points_all, [1.00, 0.45, 0.05])
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "merged_defect_surface.pcd"),
        merged_pcd
    )
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "pre_raycast_fusion.pcd"),
        pre_raycast_pcd
    )

    np.savez(
        os.path.join(OUTPUT_DIR, "skeleton_curve_result.npz"),
        layer_depths=np.asarray([r["depth"] for r in records]),
        layer_point_counts=np.asarray([r["count"] for r in records]),
        layer_skeleton_counts=np.asarray([r["skeleton_count"] for r in records]),
        layer_path_lengths=np.asarray([r.get("path_length", 0.0) for r in records]),
        layer_valid=np.asarray([r.get("valid", False) for r in records]),
        layer_status=np.asarray([r.get("status", "") for r in records]),
        layer_type=np.asarray([r.get("layer_type", "Invalid") for r in records]),
        completion_status=np.asarray([r.get("completion_status", "") for r in records]),
        reference_match_error=np.asarray([r.get("reference_match_error", np.nan) for r in records]),
        all_skeleton_points=all_skeletons,
        original_representative_curves=original_curves_all,
        completed_representative_curves=completed_curves_all,
        added_completion_points=added_points_all,
        #defect_filling_curve_samples=filling_curve_samples_all,
        defect_filling_added_points=filling_points_all,
        original_curve_layer_indices=np.asarray(original_curve_layer_indices, dtype=int),
        original_curve_layer_depths=np.asarray(original_curve_layer_depths, dtype=float),
        min_layer_length=np.asarray(min_layer_length),
        median_layer_length=np.asarray(median_length),
        reference_weight_near=np.asarray(REFERENCE_WEIGHT_NEAR),
        reference_weight_far=np.asarray(REFERENCE_WEIGHT_FAR),
        roi_radius_m=np.asarray(ROI_RADIUS),
        layer_step_m=np.asarray(LAYER_STEP),
        grid_res_m=np.asarray(GRID_RES)
    )

    print("\n========== SKELETON FILTERING AND INTER-LAYER COMPLETION ==========")
    print(f"Candidate layers              : {len(records)}")
    print(f"Median valid path length      : {median_length * 1000:.2f} mm")
    print(f"Minimum retained path length : {min_layer_length * 1000:.2f} mm")
    print(f"Complete-layer threshold     : {COMPLETE_LAYER_LENGTH_RATIO * median_length * 1000:.2f} mm")
    print(f"Complete layers                : {sum(r.get('layer_type') == 'Complete' for r in records)}")
    print(f"Partial layers                 : {sum(r.get('layer_type') == 'Partial' for r in records)}")
    print(f"Invalid layers                 : {sum(r.get('layer_type') == 'Invalid' for r in records)}")
    print(f"Completed layers               : {sum(r.get('completion_status') == 'completed' for r in records)}")
    print(f"Output directory               : {OUTPUT_DIR}")

    if SHOW_VISUALIZATION:
        center_marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.003)
        center_marker.translate(center)
        center_marker.paint_uniform_color([1.0, 0.05, 0.05])

        geometries = [
            make_cloud(rest_points, [0.68, 0.68, 0.68]),
            make_cloud(filling_points_all, [1.0, 0.0, 0.0]),
            center_marker,
        ]

        show_point_cloud_for_three_seconds(   geometries, window_name="Stage 2 - skeleton extraction and point filling", )
                # ========================================================
        # Visualization 2: Original Rest + New Filling Points
        # ========================================================
        rest_filling_geometries = [
            make_cloud(rest_points, [0.68, 0.68, 0.68]),       # Original Rest: Gray
            make_cloud(filling_points_all, [1.0, 0.0, 0.0]),  # Filling: Red
        ]

        #o3d.visualization.draw_geometries( rest_filling_geometries, window_name="Original Rest + New Defect Filling Points"   )

        show_point_cloud_for_three_seconds([merged_pcd])



if __name__ == "__main__":
    configure_paths(parse_args())
    main()
