import argparse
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
UV_INWARD_OFFSET = 0.010       # 10 mm, inward on the top-plane UV frame
NORMAL_INWARD_OFFSET = 0.010   # 10 mm, inward along Step 1 n_axis

# Visualization
SHOW_TOP_PLANE_RESULT = False
SHOW_3D_RESULT = False
SAVE_FIGURES = False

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

def calculate_center_offsets(
    projected_center,
    defect_uv,
    vertices_uv,
    plane_origin,
    u_axis,
    v_axis,
    n_axis,
):
    # Stage 1: move inward on the fitted primitive in the UV plane.
    boundary_point_uv, inward_uv, boundary_distance = (
        find_nearest_boundary_and_inward_normal(defect_uv, vertices_uv)
    )

    inward_center_uv = defect_uv + (boundary_distance/2) *(-inward_uv) # UV_INWARD_OFFSET * (-inward_uv)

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
        "boundary_point_uv": boundary_point_uv,
        "boundary_distance_m": boundary_distance,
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
    inward_uv = result["inward_direction_uv"]
    inward_center_uv = result["inward_defect_center_uv"]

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
        label="UV inward offset",
        zorder=7,
    )
    ax.scatter(
        inward_center_uv[0], inward_center_uv[1],
        s=85, c="red", edgecolors="black",
        label="Inward defect center", zorder=8,
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("U (m)")
    ax.set_ylabel("V (m)")
    ax.set_title("Step 2.5 — Defect-center inward offset on top plane")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()

    if SAVE_FIGURES:
        fig.savefig(OUTPUT_TOP_PNG, dpi=220, bbox_inches="tight")

    plt.show()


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

    # After UV inward offset.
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
    print("  Orange  : center after UV inward offset")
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
        projected_defect_center_world=projected_center,
        projected_defect_center_uv=defect_uv,
        nearest_primitive_boundary_uv=result["boundary_point_uv"],
        boundary_distance_m=np.asarray(result["boundary_distance_m"]),
        inward_direction_uv=result["inward_direction_uv"],
        inward_direction_world=result["inward_direction_world"],
        inward_defect_center_uv=result["inward_defect_center_uv"],
        inward_defect_center_world=result["inward_defect_center_world"],
        ray_origin_world=result["ray_origin_world"],
        uv_inward_offset_m=np.asarray(UV_INWARD_OFFSET),
        normal_inward_offset_m=np.asarray(NORMAL_INWARD_OFFSET),
        plane_origin=plane_origin,
        u_axis=u_axis,
        v_axis=v_axis,
        n_axis=n_axis,
    )

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("Step 2.5 - Defect Center Offset\n")
        f.write(f"Selected primitive: {primitive}\n")
        f.write(f"UV inward offset (mm): {UV_INWARD_OFFSET * 1000:.3f}\n")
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
    )

    closed_vertices = np.vstack([vertices_uv, vertices_uv[0]])
    polygon = PolygonPath(closed_vertices, closed=True)
    inward_inside = polygon.contains_point(result["inward_defect_center_uv"])

    print("\n========== STEP 2.5: DEFECT CENTER OFFSET ==========")
    print(f"Primitive: {primitive}")
    print(f"Fine Fuse points: {len(fine_points)}")
    print(f"Original projected center (world): {projected_center}")
    print(f"Original projected center (UV): {defect_uv}")
    print(f"Nearest primitive boundary (UV): {result['boundary_point_uv']}")
    print(f"Boundary distance: {result['boundary_distance_m'] * 1000:.2f} mm")
    print(f"Inward direction (UV): {result['inward_direction_uv']}")
    print(f"UV inward offset: {UV_INWARD_OFFSET * 1000:.2f} mm")
    print(f"Inward center (UV): {result['inward_defect_center_uv']}")
    print(f"Inward center inside primitive: {inward_inside}")
    print(f"Normal inward offset: {NORMAL_INWARD_OFFSET * 1000:.2f} mm")
    print(f"Final ray origin (world): {result['ray_origin_world']}")

    if not inward_inside:
        print(
            "[WARNING] The UV-offset center is outside the fitted primitive. "
            "Reduce UV_INWARD_OFFSET or inspect the selected primitive."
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

    if SHOW_TOP_PLANE_RESULT:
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
