import argparse
import cv2
import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath


# ============================================================
# Configuration
# ============================================================

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"

STEP1_DIR = os.path.join(DATA_DIR, "step1")
STEP2_DIR = os.path.join(DATA_DIR, "step2")

TOP_RESULT_NPZ = os.path.join(STEP1_DIR, "part2_top_plane_result.npz")
FRAME_RESULT_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
GEOMETRY_RESULT_NPZ = os.path.join(STEP2_DIR, "step2_geometry_result.npz")
FINE_FUSE_PCD = r"E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_fuse.pcd"

# Initial engineering values. Tune independently after visualization.
NORMAL_INWARD_OFFSET = 0.005   # 10 mm, inward along Step 1 n_axis
ROI_MM = 75.0
SAMPLE_MM = 0.5
REFERENCE_MM = 35.0
MIN_DEVIATION_MM = 2.5
MAD_FACTOR = 3.0
MERGE_GAP_MM = 2.0
MIN_LENGTH_MM = 6.0
MIN_DEPTH_MM = 4.0
MIN_AREA_MM2 = 25.0
VERTEX_TOL_MM = 3.0

# Visualization
SHOW_TOP_PLANE_RESULT = True
SHOW_3D_RESULT = True
SAVE_FIGURES = True

# Output names are new and unique: existing Step 2 files are not modified.
OUTPUT_NPZ = os.path.join(STEP2_DIR, "step2_5_center_offset_result.npz")
OUTPUT_TXT = os.path.join(STEP2_DIR, "step2_5_center_offset_summary.txt")
OUTPUT_TOP_PNG = os.path.join(STEP2_DIR, "step2_5_center_offset_topview.png")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Estimate the inward defect-center offset.")
    parser.add_argument("--top-result", default=None, help="Step 1 top-plane result NPZ.")
    parser.add_argument("--frame-result", default=None, help="Step 1 plane-frame result NPZ.")
    parser.add_argument("--geometry-result", default=None, help="Step 2 geometry result NPZ.")
    parser.add_argument("--pcd", default=None, help="Input fused point cloud.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global DATA_DIR, STEP1_DIR, STEP2_DIR
    global TOP_RESULT_NPZ, FRAME_RESULT_NPZ, GEOMETRY_RESULT_NPZ, FINE_FUSE_PCD
    global OUTPUT_NPZ, OUTPUT_TXT, OUTPUT_TOP_PNG

    if args.output_dir is not None:
        DATA_DIR = args.output_dir
        STEP1_DIR = os.path.join(DATA_DIR, "step1")
        STEP2_DIR = os.path.join(DATA_DIR, "step2")
        TOP_RESULT_NPZ = os.path.join(STEP1_DIR, "part2_top_plane_result.npz")
        FRAME_RESULT_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
        GEOMETRY_RESULT_NPZ = os.path.join(STEP2_DIR, "step2_geometry_result.npz")
        OUTPUT_NPZ = os.path.join(STEP2_DIR, "step2_5_center_offset_result.npz")
        OUTPUT_TXT = os.path.join(STEP2_DIR, "step2_5_center_offset_summary.txt")
        OUTPUT_TOP_PNG = os.path.join(STEP2_DIR, "step2_5_center_offset_topview.png")
    if args.top_result is not None:
        TOP_RESULT_NPZ = args.top_result
    if args.frame_result is not None:
        FRAME_RESULT_NPZ = args.frame_result
    if args.geometry_result is not None:
        GEOMETRY_RESULT_NPZ = args.geometry_result
    if args.pcd is not None:
        FINE_FUSE_PCD = args.pcd
    os.makedirs(STEP2_DIR, exist_ok=True)


# ============================================================
# Basic geometry
# ============================================================

def normalize(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / norm


def signed_polygon_area(vertices):
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def closest_point_on_segment(point, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-15:
        return a.copy(), 0.0
    t = np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0)
    return a + t * ab, float(t)


def find_nearest_boundary_and_inward_normal(point_uv, vertices_uv):
    """
    Find the closest point on the selected primitive boundary and estimate
    its inward normal. Polygon vertex order determines the inward side.
    """
    vertices = np.asarray(vertices_uv, dtype=float).reshape(-1, 2)
    if len(vertices) < 3:
        raise ValueError("Primitive boundary requires at least 3 vertices.")

    area = signed_polygon_area(vertices)
    if abs(area) < 1e-12:
        raise ValueError("Selected primitive polygon is degenerate.")

    # CCW polygon: interior is to the left of each directed edge.
    orientation = 1.0 if area > 0 else -1.0

    candidates = []
    for i in range(len(vertices)):
        a = vertices[i]
        b = vertices[(i + 1) % len(vertices)]
        q, t = closest_point_on_segment(point_uv, a, b)

        tangent = normalize(b - a)
        inward = orientation * np.array([-tangent[1], tangent[0]])

        distance = float(np.linalg.norm(point_uv - q))
        candidates.append((distance, q, t, inward, i))

    min_distance = min(item[0] for item in candidates)
    closest = [item for item in candidates if item[0] <= min_distance + 0.0005]

    # Averaging adjacent edge normals naturally gives an angle-bisector
    # direction near a polygon corner and a smooth local normal on an ellipse.
    inward_vectors = np.asarray([item[3] for item in closest])
    inward_normal = normalize(inward_vectors.sum(axis=0))

    # Use the closest projection from the best segment.
    best = min(candidates, key=lambda item: item[0])
    boundary_point = best[1]

    # Confirm that the selected normal points into the fitted primitive.
    closed_vertices = np.vstack([vertices, vertices[0]])
    polygon = PolygonPath(closed_vertices, closed=True)
    test_distance = 0.001
    test_point = boundary_point + test_distance * inward_normal
    if not polygon.contains_point(test_point):
        inward_normal = -inward_normal

    return boundary_point, inward_normal, min_distance


# ============================================================
# Coordinate conversion
# ============================================================

def uv_to_world(uv, origin, u_axis, v_axis):
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    return (
        origin[None, :]
        + uv[:, 0:1] * u_axis[None, :]
        + uv[:, 1:2] * v_axis[None, :]
    )


def world_to_uv(point_world, origin, u_axis, v_axis):
    relative = np.asarray(point_world, dtype=float).reshape(3) - origin
    return np.array([
        np.dot(relative, u_axis),
        np.dot(relative, v_axis),
    ])


# ============================================================
# Load Step 1 / Step 2 results
# ============================================================

def load_inputs():
    top_data = np.load(TOP_RESULT_NPZ, allow_pickle=True)
    frame_data = np.load(FRAME_RESULT_NPZ, allow_pickle=True)
    geometry_data = np.load(GEOMETRY_RESULT_NPZ, allow_pickle=True)

    primitive = str(np.asarray(geometry_data["selected_primitive"]).item())
    vertices_uv = np.asarray(
        geometry_data["selected_vertices_uv"], dtype=float
    ).reshape(-1, 2)

    plane_origin = np.asarray(
        frame_data["plane_origin"], dtype=float
    ).reshape(3)
    u_axis = normalize(np.asarray(frame_data["u_axis"], dtype=float).reshape(3))
    v_axis = np.asarray(frame_data["v_axis"], dtype=float).reshape(3)
    n_axis = normalize(np.asarray(frame_data["n_axis"], dtype=float).reshape(3))

    # Orthogonalize V against U while preserving the inward N direction.
    v_axis = v_axis - np.dot(v_axis, u_axis) * u_axis
    v_axis = normalize(v_axis)

    expected_v = normalize(np.cross(n_axis, u_axis))
    if np.dot(expected_v, v_axis) < 0:
        v_axis = -v_axis

    if np.dot(np.cross(u_axis, v_axis), n_axis) < 0.999:
        raise RuntimeError("Step 1 U/V/N frame is not right-handed and orthogonal.")

    projected_center = np.asarray(
        top_data["projected_defect_center_world"], dtype=float
    ).reshape(3)
    contour_uv = np.asarray(top_data["contour_uv"], dtype=float).reshape(-1, 2)

    fine_fuse = o3d.io.read_point_cloud(FINE_FUSE_PCD)
    fine_points = np.asarray(fine_fuse.points)
    if len(fine_points) == 0:
        raise RuntimeError(f"Empty Fine Fuse point cloud: {FINE_FUSE_PCD}")

    defect_uv = world_to_uv(
        projected_center, plane_origin, u_axis, v_axis
    )

    return (
        primitive,
        vertices_uv,
        contour_uv,
        plane_origin,
        u_axis,
        v_axis,
        n_axis,
        projected_center,
        defect_uv,
        fine_fuse,
        fine_points,
    )


# ============================================================
# Two-stage defect-center offset
# ============================================================

def local_sides(center, vertices):
    """Clip each finite side analytically to the disk. All inputs here are mm."""
    sides = {}
    for i, start in enumerate(vertices):
        edge = vertices[(i + 1) % 4] - start
        length = np.linalg.norm(edge)
        tangent = normalize(edge)
        foot = (center - start) @ tangent
        delta = start + foot * tangent - center
        span2 = ROI_MM**2 - delta @ delta
        if span2 <= 0:
            continue
        span = np.sqrt(span2)
        lo, hi = max(0., foot - span), min(length, foot + span)
        if hi - lo <= 1e-8:  # touching only a vertex is not a second side
            continue
        sides[i] = dict(start=start, tangent=tangent, length=length,
                        lo=lo, hi=hi, delta=delta)
    return sides


def missing_profile(side, center, polygon):
    """Sample only the clipped segment. Positive distances represent missing material."""
    lo, hi = side["lo"], side["hi"]
    s = np.linspace(lo, hi, int(np.ceil((hi - lo) / SAMPLE_MM)) + 1)
    step = s[1] - s[0]
    xy = side["start"] + s[:, None] * side["tangent"]
    raw = np.array([max(0., -cv2.pointPolygonTest(polygon, tuple(p), True)) for p in xy])
    reference = raw[(np.linalg.norm(xy - center, axis=1) >= REFERENCE_MM)
                    & (s > VERTEX_TOL_MM) & (s < side["length"] - VERTEX_TOL_MM)]
    # A very short reference cannot establish the nominal fitting error.
    enough = len(reference) * step >= MIN_LENGTH_MM
    base = float(np.median(reference)) if enough else 0.
    sigma = 1.4826 * np.median(np.abs(reference - base)) if enough else 0.
    threshold = max(MIN_DEVIATION_MM, MAD_FACTOR * sigma)
    depth = np.maximum(raw - base, 0.)
    indices = np.flatnonzero(depth > threshold)
    segments = []
    gaps = (np.diff(indices) - 1) * step
    for group in np.split(indices, np.flatnonzero(gaps > MERGE_GAP_MM + 1e-8) + 1):
        if not len(group):
            continue
        a, b = group[0], group[-1]
        width = s[b] - s[a]
        if width + 1e-8 < MIN_LENGTH_MM:
            continue
        values = depth[a:b+1]
        p90 = np.percentile(values, 90)
        area = (values.sum() - (values[0] + values[-1]) / 2) * step
        if p90 >= MIN_DEPTH_MM and area >= MIN_AREA_MM2:
            segments.append(dict(a=a, b=b, peak=raw[a:b+1].max(),
                                 width=width, p90=p90, area=area))
    side.update(s=s, xy=xy, raw=raw, base=base, threshold=threshold,
                enough=enough, segments=segments)


def rectangle_decision(center_uv, vertices_uv, contour_uv):
    center, vertices = center_uv * 1000., vertices_uv * 1000.
    sides = local_sides(center, vertices)
    if not sides:
        raise ValueError("No rectangle side intersects the 75 mm ROI. Check the defect center.")
    if len(sides) == 1:
        return sides, list(sides), "single_roi"

    polygon = np.ascontiguousarray(contour_uv, dtype=np.float32).reshape(-1, 2) * 1000.
    if len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError("Invalid observed contour")
    valid = []
    for i, side in sides.items():
        missing_profile(side, center, polygon)
        valid.extend((i, seg) for seg in side["segments"])
    if not valid:
        nearest = min(sides, key=lambda i: np.linalg.norm(
            closest_point_on_segment(center, vertices[i], vertices[(i+1) % 4])[0] - center))
        return sides, [nearest], "low_confidence_nearest"

    # Rank qualified segments by actual maximum separation, not length or area.
    i, best = max(valid, key=lambda pair: pair[1]["peak"])
    for j, other in valid:
        if (i - j) % 4 not in (1, 3):
            continue
        left, right = ((i, best), (j, other)) if (i + 1) % 4 == j else ((j, other), (i, best))
        prev, curr = sides[left[0]], sides[right[0]]
        vertex = vertices[right[0]]
        if np.linalg.norm(vertex - center) > ROI_MM + 1e-8:
            continue
        gap1 = prev["length"] - prev["s"][left[1]["b"]]
        gap2 = curr["s"][right[1]["a"]]
        # Require missing support at the common vertex itself on both profiles.
        if (max(gap1, gap2) <= VERTEX_TOL_MM
                and prev["raw"][-1] > prev["base"] + prev["threshold"]
                and curr["raw"][0] > curr["base"] + curr["threshold"]):
            return sides, [left[0], right[0]], "both_connected"
    return sides, [i], "single_max_gap"


def calculate_center_offsets(
    projected_center,
    defect_uv,
    vertices_uv,
    plane_origin,
    u_axis,
    v_axis,
    n_axis,
    contour_uv=None,
):
    # Keep original nearest-boundary diagnostics and non-rectangle behavior.
    boundary_point_uv, inward_uv, boundary_distance = (
        find_nearest_boundary_and_inward_normal(defect_uv, vertices_uv)
    )

    offset_uv = -0.5 * boundary_distance * inward_uv
    sides, selected, mode = {}, [], "nearest_nonrectangle"
    if len(vertices_uv) == 4:
        sides, selected, mode = rectangle_decision(defect_uv, vertices_uv, contour_uv)
        offset_uv = 0.5 * sum(sides[i]["delta"] for i in selected) / 1000.
        if np.linalg.norm(offset_uv) > 1e-12:
            inward_uv = -normalize(offset_uv)
    inward_center_uv = defect_uv + offset_uv

    # Reconstruct the 3D point on the top plane after UV offset.
    inward_center_world = uv_to_world(
        inward_center_uv.reshape(1, 2),
        plane_origin,
        u_axis,
        v_axis,
    )[0]

    # Stage 2: move inward along the top-plane normal.
    ray_origin = inward_center_world + NORMAL_INWARD_OFFSET * n_axis

    inward_direction_world = normalize(
        inward_uv[0] * u_axis + inward_uv[1] * v_axis
    )

    return {
        "sides": sides,
        "selected": selected,
        "mode": mode,
        "boundary_point_uv": boundary_point_uv,
        "boundary_distance_m": boundary_distance,
        "offset_uv": offset_uv,
        "inward_direction_uv": inward_uv,
        "inward_direction_world": inward_direction_world,
        "inward_defect_center_uv": inward_center_uv,
        "inward_defect_center_world": inward_center_world,
        "ray_origin_world": ray_origin,
    }


# ============================================================
# Visualization helpers
# ============================================================

def make_sphere(center, radius, color):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(np.asarray(center, dtype=float))
    sphere.paint_uniform_color(color)
    return sphere


def make_line(points, color):
    line = o3d.geometry.LineSet()
    line.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    line.lines = o3d.utility.Vector2iVector([[0, 1]])
    line.paint_uniform_color(color)
    return line


def visualize_top_plane(
    contour_uv,
    vertices_uv,
    defect_uv,
    result,
):
    sides = result["sides"]
    profiles = [(i, side) for i, side in sides.items() if "raw" in side]
    if profiles:
        fig = plt.figure(figsize=(14, 8))
        grid = fig.add_gridspec(len(profiles), 2, width_ratios=[1.4, 1])
        ax = fig.add_subplot(grid[:, 0])
        for row, (i, side) in enumerate(profiles):
            chart = fig.add_subplot(grid[row, 1])
            chart.plot(side["s"], side["raw"], color="steelblue", label="Missing distance")
            chart.axhline(side["base"], color="gray", ls=":", label="Baseline")
            chart.axhline(side["base"] + side["threshold"], color="orange", ls="--", label="Threshold")
            for seg in side["segments"]:
                chart.axvspan(side["s"][seg["a"]], side["s"][seg["b"]], color="red", alpha=.16)
            chart.set(xlabel=f"S{i+1} distance along side (mm)", ylabel="Gap (mm)")
            if row == 0:
                chart.legend(fontsize=8)
    else:
        fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(
        np.r_[contour_uv[:, 0], contour_uv[0, 0]],
        np.r_[contour_uv[:, 1], contour_uv[0, 1]],
        color="lightgray",
        linewidth=1.2,
        label="Observed top contour",
    )

    closed_primitive = np.vstack([vertices_uv, vertices_uv[0]])
    ax.plot(
        closed_primitive[:, 0],
        closed_primitive[:, 1],
        color="green",
        linewidth=2.2,
        label="Selected primitive",
    )

    boundary_uv = result["boundary_point_uv"]
    inward_center_uv = result["inward_defect_center_uv"]
    if sides:
        ax.add_patch(plt.Circle(defect_uv, ROI_MM / 1000, fill=False, ls="--", color="gray"))
        for i, side in sides.items():
            ends = (side["start"] + np.array([[side["lo"]], [side["hi"]]]) * side["tangent"]) / 1000
            chosen = i in result["selected"]
            ax.plot(*ends.T, color="royalblue" if chosen else "lightblue", lw=3,
                    label=f"S{i+1}" + (" selected" if chosen else " candidate"))
            for seg in side.get("segments", []):
                xy = side["xy"][seg["a"]:seg["b"]+1] / 1000
                ax.plot(*xy.T, color="crimson", lw=4)
        if len(result["selected"]) == 2:
            ax.scatter(*vertices_uv[result["selected"][1]], color="gold", edgecolor="black",
                       s=80, label="Shared vertex", zorder=6)

    ax.scatter(
        defect_uv[0], defect_uv[1],
        s=100, c="magenta", marker="x",
        linewidths=2.5, label="Original projected center", zorder=5,
    )
    ax.scatter(
        boundary_uv[0], boundary_uv[1],
        s=65, c="orange", edgecolors="black",
        label="Nearest primitive boundary point", zorder=6,
    )
    ax.arrow(
        defect_uv[0], defect_uv[1],
        inward_center_uv[0] - defect_uv[0],
        inward_center_uv[1] - defect_uv[1],
        width=0.0005,
        head_width=0.003,
        head_length=0.004,
        length_includes_head=True,
        color="darkorange",
        label="UV offset",
        zorder=7,
    )
    ax.scatter(
        inward_center_uv[0], inward_center_uv[1],
        s=85, c="red", edgecolors="black",
        label="Offset center", zorder=8,
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("U (m)")
    ax.set_ylabel("V (m)")
    ax.set_title(f"Step 2.5 — {result['mode']}  |  red segments: valid gaps")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()

    if SAVE_FIGURES:
        fig.savefig(OUTPUT_TOP_PNG, dpi=220, bbox_inches="tight")

    if SHOW_TOP_PLANE_RESULT:
        plt.show()
    plt.close(fig)


def visualize_3d(
    fine_fuse,
    vertices_uv,
    plane_origin,
    u_axis,
    v_axis,
    n_axis,
    projected_center,
    result,
):
    geometries = []

    cloud = o3d.geometry.PointCloud(fine_fuse)
    cloud.paint_uniform_color([0.72, 0.72, 0.72])
    geometries.append(cloud)

    primitive_world = uv_to_world(
        vertices_uv, plane_origin, u_axis, v_axis
    )
    primitive_world = np.vstack([primitive_world, primitive_world[0]])
    primitive_lines = o3d.geometry.LineSet()
    primitive_lines.points = o3d.utility.Vector3dVector(primitive_world)
    primitive_lines.lines = o3d.utility.Vector2iVector([
        [i, i + 1] for i in range(len(primitive_world) - 1)
    ])
    primitive_lines.paint_uniform_color([0.0, 0.8, 0.15])
    geometries.append(primitive_lines)

    inward_center = result["inward_defect_center_world"]
    ray_origin = result["ray_origin_world"]

    # Original projected center.
    geometries.append(make_sphere(projected_center, 0.004, [1.0, 0.0, 1.0]))

    # After UV offset.
    geometries.append(make_sphere(inward_center, 0.004, [1.0, 0.25, 0.0]))
    geometries.append(make_line(
        [projected_center, inward_center], [1.0, 0.45, 0.0]
    ))

    # Final ray origin after inward normal offset.
    geometries.append(make_sphere(ray_origin, 0.0045, [1.0, 0.85, 0.0]))
    geometries.append(make_line(
        [inward_center, ray_origin], [1.0, 0.85, 0.0]
    ))

    # Show the inward N-axis direction at the final center.
    geometries.append(make_line(
        [inward_center, inward_center + 0.025 * n_axis],
        [0.0, 0.7, 0.2],
    ))

    print("\n3D visualization legend:")
    print("  Gray    : Fine Fuse point cloud")
    print("  Green   : selected primitive boundary on top plane")
    print("  Magenta : original projected defect center")
    print("  Orange  : center after UV offset")
    print("  Yellow  : final 3D ray origin")
    print("  Orange line: UV inward displacement")
    print("  Yellow line: N-axis inward displacement")
    print("  Green line : inward N-axis direction")

    o3d.visualization.draw_geometries(
        geometries,
        window_name="Step 2.5 - Final 3D Ray Origin",
        width=1500,
        height=950,
    )


# ============================================================
# Save new outputs only
# ============================================================

def decision_summary(result):
    lines = [f"Mode: {result['mode']} | selected sides (1-based): {[i+1 for i in result['selected']]}"]
    for i, side in result["sides"].items():
        if "raw" not in side:
            lines.append(f"S{i+1}: only side in ROI, skipped profile")
            continue
        lines.append(f"S{i+1}: baseline={side['base']:.2f} mm, threshold above baseline="
                     f"{side['threshold']:.2f} mm, reference sufficient={side['enough']}")
        for seg in side["segments"]:
            lines.append(f"  length={seg['width']:.2f} mm, peak={seg['peak']:.2f} mm, "
                         f"P90={seg['p90']:.2f} mm, integral={seg['area']:.2f} mm^2")
    return "\n".join(lines)


def save_results(
    primitive,
    projected_center,
    defect_uv,
    plane_origin,
    u_axis,
    v_axis,
    n_axis,
    result,
):
    np.savez(
        OUTPUT_NPZ,
        selected_primitive=np.asarray(primitive),
        offset_mode=result["mode"],
        selected_side_ids=np.asarray(result["selected"], dtype=int) + 1,
        roi_side_ids=np.asarray(list(result["sides"]), dtype=int) + 1,
        projected_defect_center_world=projected_center,
        projected_defect_center_uv=defect_uv,
        nearest_primitive_boundary_uv=result["boundary_point_uv"],
        boundary_distance_m=np.asarray(result["boundary_distance_m"]),
        inward_direction_uv=result["inward_direction_uv"],
        inward_direction_world=result["inward_direction_world"],
        inward_defect_center_uv=result["inward_defect_center_uv"],
        inward_defect_center_world=result["inward_defect_center_world"],
        ray_origin_world=result["ray_origin_world"],
        uv_inward_offset_m=np.asarray(np.linalg.norm(result["offset_uv"])),
        offset_uv_m=result["offset_uv"],
        normal_inward_offset_m=np.asarray(NORMAL_INWARD_OFFSET),
        plane_origin=plane_origin,
        u_axis=u_axis,
        v_axis=v_axis,
        n_axis=n_axis,
    )

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("Step 2.5 - Defect Center Offset\n")
        f.write(f"Selected primitive: {primitive}\n")
        f.write(decision_summary(result) + "\n")
        f.write(f"UV offset vector (mm): {result['offset_uv'] * 1000}\n")
        f.write(f"Normal inward offset (mm): {NORMAL_INWARD_OFFSET * 1000:.3f}\n")
        f.write(f"Original projected center (m): {projected_center.tolist()}\n")
        f.write(f"Original center UV (m): {defect_uv.tolist()}\n")
        f.write(f"Nearest primitive boundary UV (m): {result['boundary_point_uv'].tolist()}\n")
        f.write(f"Distance to primitive boundary (mm): {result['boundary_distance_m'] * 1000:.3f}\n")
        f.write(f"Inward direction UV: {result['inward_direction_uv'].tolist()}\n")
        f.write(f"Inward defect center UV (m): {result['inward_defect_center_uv'].tolist()}\n")
        f.write(f"Inward defect center world (m): {result['inward_defect_center_world'].tolist()}\n")
        f.write(f"Final ray origin world (m): {result['ray_origin_world'].tolist()}\n")


# ============================================================
# Main
# ============================================================

def main():
    (
        primitive,
        vertices_uv,
        contour_uv,
        plane_origin,
        u_axis,
        v_axis,
        n_axis,
        projected_center,
        defect_uv,
        fine_fuse,
        fine_points,
    ) = load_inputs()

    result = calculate_center_offsets(
        projected_center,
        defect_uv,
        vertices_uv,
        plane_origin,
        u_axis,
        v_axis,
        n_axis,
        contour_uv=contour_uv,
    )

    closed_vertices = np.vstack([vertices_uv, vertices_uv[0]])
    polygon = PolygonPath(closed_vertices, closed=True)
    inward_inside = polygon.contains_point(result["inward_defect_center_uv"])
    observed = cv2.pointPolygonTest(
        np.ascontiguousarray(contour_uv, dtype=np.float32),
        tuple(result["inward_defect_center_uv"]), True,
    )
    clearance = np.min(np.linalg.norm(fine_points - result["ray_origin_world"], axis=1))

    print("\n========== STEP 2.5: DEFECT CENTER OFFSET ==========")
    print(f"Primitive: {primitive}")
    print(decision_summary(result))
    if result["mode"] == "low_confidence_nearest":
        print("[WARNING] No valid missing segment. Using the nearest side only.")
    print(f"Fine Fuse points: {len(fine_points)}")
    print(f"Original projected center (world): {projected_center}")
    print(f"Original projected center (UV): {defect_uv}")
    print(f"Nearest primitive boundary (UV): {result['boundary_point_uv']}")
    print(f"Boundary distance: {result['boundary_distance_m'] * 1000:.2f} mm")
    print(f"Inward direction (UV): {result['inward_direction_uv']}")
    print(f"UV offset vector (mm): {result['offset_uv'] * 1000}")
    print(f"Inward center (UV): {result['inward_defect_center_uv']}")
    print(f"Inward center inside primitive: {inward_inside}")
    print(f"Normal inward offset: {NORMAL_INWARD_OFFSET * 1000:.2f} mm")
    print(f"Final ray origin (world): {result['ray_origin_world']}")
    print(f"Ray origin to nearest fine point: {clearance * 1000:.2f} mm")
    if observed >= 0:
        print("[WARNING] Offset center is on or inside the observed top contour.")

    if not inward_inside:
        print(
            "[WARNING] The UV-offset center is outside the fitted primitive. "
            "Inspect the projected center and the selected primitive."
        )

    save_results(
        primitive,
        projected_center,
        defect_uv,
        plane_origin,
        u_axis,
        v_axis,
        n_axis,
        result,
    )

    print(f"\nSaved new outputs:")
    print(f"  {OUTPUT_NPZ}")
    print(f"  {OUTPUT_TXT}")
    if SAVE_FIGURES:
        print(f"  {OUTPUT_TOP_PNG}")
    print("Existing Step 2 result files were not opened for writing or modified.")

    if SHOW_TOP_PLANE_RESULT or SAVE_FIGURES:
        visualize_top_plane(
            contour_uv, vertices_uv, defect_uv, result
        )

    if SHOW_3D_RESULT:
        visualize_3d(
            fine_fuse,
            vertices_uv,
            plane_origin,
            u_axis,
            v_axis,
            n_axis,
            projected_center,
            result,
        )


if __name__ == "__main__":
    configure_paths(parse_args())
    main()
