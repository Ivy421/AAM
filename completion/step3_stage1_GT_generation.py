import sys
from pathlib import Path
import argparse
import os
import numpy as np
import open3d as o3d
from matplotlib.path import Path as PolygonPath

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import show_point_cloud_for_three_seconds


# ============================================================
# Configuration
# ============================================================

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"

STEP1_DIR = os.path.join(DATA_DIR, "step1")
STEP2_DIR = os.path.join(DATA_DIR, "step2")

STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
STEP2_GEOMETRY_NPZ = os.path.join(STEP2_DIR, "step2_geometry_result.npz")

# Use the same fused cloud that was filtered and processed in Step 1.
FINE_FUSE_PCD = r"E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_fuse.pcd"

OUTPUT_DIR = os.path.join(DATA_DIR, "step3")

# Surface sampling interval (meters).
SURFACE_SAMPLE_STEP = 0.0005

# Visualization
SHOW_FINE_FUSE = False
SHOW_VISUALIZATION = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate synthetic ground truth for edge completion.")
    parser.add_argument("--frame-result", default=None, help="Step 1 plane-frame result NPZ.")
    parser.add_argument("--geometry-result", default=None, help="Step 2 geometry result NPZ.")
    parser.add_argument("--pcd", default=None, help="Input fused point cloud.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global DATA_DIR, STEP1_DIR, STEP2_DIR, STEP1_FRAME_NPZ
    global STEP2_GEOMETRY_NPZ, FINE_FUSE_PCD, OUTPUT_DIR

    if args.output_dir is not None:
        DATA_DIR = args.output_dir
        STEP1_DIR = os.path.join(DATA_DIR, "step1")
        STEP2_DIR = os.path.join(DATA_DIR, "step2")
        STEP1_FRAME_NPZ = os.path.join(STEP1_DIR, "stage1_plane_rest_result.npz")
        STEP2_GEOMETRY_NPZ = os.path.join(STEP2_DIR, "step2_geometry_result.npz")
        OUTPUT_DIR = os.path.join(DATA_DIR, "step3")
    if args.frame_result is not None:
        STEP1_FRAME_NPZ = args.frame_result
    if args.geometry_result is not None:
        STEP2_GEOMETRY_NPZ = args.geometry_result
    if args.pcd is not None:
        FINE_FUSE_PCD = args.pcd
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Load Step 1 / Step 2 results
# ============================================================

def load_inputs():
    step1 = np.load(STEP1_FRAME_NPZ, allow_pickle=True)
    step2 = np.load(STEP2_GEOMETRY_NPZ, allow_pickle=True)

    fine_fuse = o3d.io.read_point_cloud(FINE_FUSE_PCD)
    fine_points = np.asarray(fine_fuse.points)
    if len(fine_points) == 0:
        raise RuntimeError(f"Empty fine-fuse point cloud: {FINE_FUSE_PCD}")

    primitive = str(np.asarray(step2["selected_primitive"]).item())
    vertices_uv = np.asarray(
        step2["selected_vertices_uv"], dtype=float
    ).reshape(-1, 2)

    # Step 1 Stage A-C: fitted top-plane frame and Q95 extension height.
    plane_origin = np.asarray(step1["plane_origin"], dtype=float).reshape(3)
    u_axis = np.asarray(step1["u_axis"], dtype=float).reshape(3)
    v_axis = np.asarray(step1["v_axis"], dtype=float).reshape(3)
    n_axis = np.asarray(step1["n_axis"], dtype=float).reshape(3)
    height = float(np.asarray(step1["extension_height_m"]).item())

    # Normalize and preserve the Step 1 inward direction.
    u_axis /= np.linalg.norm(u_axis)
    v_axis -= np.dot(v_axis, u_axis) * u_axis
    v_axis /= np.linalg.norm(v_axis)
    n_axis /= np.linalg.norm(n_axis)

    # Enforce a right-handed orthogonal frame without flipping inward n_axis.
    expected_v = np.cross(n_axis, u_axis)
    expected_v /= np.linalg.norm(expected_v)
    if np.dot(expected_v, v_axis) < 0:
        v_axis = -v_axis

    if np.dot(np.cross(u_axis, v_axis), n_axis) < 0.999:
        raise RuntimeError("Step 1 U/V/N frame is not right-handed and orthogonal.")

    if height <= 0:
        raise RuntimeError(f"Invalid Step 1 extension height: {height:.6f} m")

    return (
        primitive,
        vertices_uv,
        plane_origin,
        u_axis,
        v_axis,
        n_axis,
        height,
        fine_fuse,
        fine_points,
    )


# ============================================================
# UV / 3D conversion
# ============================================================

def uv_depth_to_world(uv, depth, origin, u_axis, v_axis, n_axis):
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    depth = np.asarray(depth, dtype=float).reshape(-1)

    return (
        origin[None, :]
        + uv[:, 0:1] * u_axis[None, :]
        + uv[:, 1:2] * v_axis[None, :]
        + depth[:, None] * n_axis[None, :]
    )


# ============================================================
# Surface sampling
# ============================================================

def sample_polygon_face(vertices_uv, step):
    u_min, v_min = vertices_uv.min(axis=0)
    u_max, v_max = vertices_uv.max(axis=0)

    u_values = np.arange(u_min, u_max + step * 0.5, step)
    v_values = np.arange(v_min, v_max + step * 0.5, step)

    uu, vv = np.meshgrid(u_values, v_values)
    candidates = np.column_stack((uu.ravel(), vv.ravel()))

    closed_vertices = np.vstack([vertices_uv, vertices_uv[0]])
    polygon = PolygonPath(closed_vertices, closed=True)
    inside = polygon.contains_points(candidates, radius=step * 0.25)
    return candidates[inside]


def sample_edge(a, b, step):
    length = np.linalg.norm(b - a)
    count = max(2, int(np.ceil(length / step)) + 1)
    t = np.linspace(0.0, 1.0, count)
    return a[None, :] + t[:, None] * (b - a)[None, :]


def remove_duplicate_points(points, tolerance):
    quantized = np.round(points / tolerance).astype(np.int64)
    _, indices = np.unique(quantized, axis=0, return_index=True)
    return points[np.sort(indices)]


def build_synthetic_gt(
    vertices_uv,
    height,
    origin,
    u_axis,
    v_axis,
    n_axis,
    step,
):
    # 1. Top and bottom planar surfaces.
    face_uv = sample_polygon_face(vertices_uv, step)

    top_points = uv_depth_to_world(
        face_uv,
        np.zeros(len(face_uv)),
        origin, u_axis, v_axis, n_axis,
    )

    bottom_points = uv_depth_to_world(
        face_uv,
        np.full(len(face_uv), height),
        origin, u_axis, v_axis, n_axis,
    )

    # 2. Extruded side surfaces: one side for every primitive boundary edge.
    depth_count = max(2, int(np.ceil(height / step)) + 1)
    depth_values = np.linspace(0.0, height, depth_count)

    side_surfaces = []
    for i in range(len(vertices_uv)):
        a = vertices_uv[i]
        b = vertices_uv[(i + 1) % len(vertices_uv)]
        edge_uv = sample_edge(a, b, step)

        edge_indices, depth_grid = np.meshgrid(
            np.arange(len(edge_uv)),
            depth_values,
        )

        side_uv = edge_uv[edge_indices.ravel()]
        side_depth = depth_grid.ravel()

        side_points = uv_depth_to_world(
            side_uv,
            side_depth,
            origin, u_axis, v_axis, n_axis,
        )
        side_surfaces.append(side_points)

    # 3. Merge all six surfaces (or the corresponding number of polygon sides).
    all_surface_points = np.vstack([
        top_points,
        bottom_points,
        *side_surfaces,
    ])

    all_surface_points = remove_duplicate_points(
        all_surface_points,
        tolerance=step * 0.25,
    )

    return all_surface_points, top_points, bottom_points, side_surfaces


# ============================================================
# Save point clouds and metadata
# ============================================================

def save_point_cloud(points, path, color):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    pcd.paint_uniform_color(color)

    if not o3d.io.write_point_cloud(path, pcd):
        raise RuntimeError(f"Failed to save point cloud: {path}")
    return pcd


def save_outputs(
    primitive,
    vertices_uv,
    origin,
    u_axis,
    v_axis,
    n_axis,
    height,
    top_points,
    bottom_points,
    side_surfaces,
    synthetic_points,
):
    save_point_cloud(
        synthetic_points,
        os.path.join(OUTPUT_DIR, "synthetic_GT.pcd"),
        [0.10, 0.75, 0.25],
    )

    save_point_cloud(
        top_points,
        os.path.join(OUTPUT_DIR, "synthetic_GT_top.pcd"),
        [0.10, 0.45, 1.00],
    )

    save_point_cloud(
        bottom_points,
        os.path.join(OUTPUT_DIR, "synthetic_GT_bottom.pcd"),
        [1.00, 0.55, 0.05],
    )

    for i, side_points in enumerate(side_surfaces, start=1):
        save_point_cloud(
            side_points,
            os.path.join(OUTPUT_DIR, f"synthetic_GT_side_{i}.pcd"),
            [1.00, 0.20, 0.15],
        )

    np.savez(
        os.path.join(OUTPUT_DIR, "synthetic_GT_metadata.npz"),
        primitive=primitive,
        vertices_uv=vertices_uv,
        plane_origin=origin,
        u_axis=u_axis,
        v_axis=v_axis,
        n_axis=n_axis,
        extension_height_m=np.asarray(height),
        surface_sample_step_m=np.asarray(SURFACE_SAMPLE_STEP),
        top_points=top_points,
        bottom_points=bottom_points,
        side_count=np.asarray(len(side_surfaces)),
        synthetic_points=synthetic_points,
    )


# ============================================================
# Visualization
# ============================================================

def visualize_comparison(
    fine_fuse,
    synthetic_points,
    top_points,
    bottom_points,
    side_surfaces,
    vertices_uv,
    origin,
    u_axis,
    v_axis,
    n_axis,
    height,
):
    geometries = []

    if SHOW_FINE_FUSE:
        fine_vis = o3d.geometry.PointCloud(fine_fuse)
        fine_vis.paint_uniform_color([0.58, 0.58, 0.58])
        geometries.append(fine_vis)

    gt_vis = o3d.geometry.PointCloud()
    gt_vis.points = o3d.utility.Vector3dVector(synthetic_points)
    gt_vis.paint_uniform_color([0.10, 0.75, 0.25])
    geometries.append(gt_vis)

    top_vis = o3d.geometry.PointCloud()
    top_vis.points = o3d.utility.Vector3dVector(top_points)
    top_vis.paint_uniform_color([0.10, 0.45, 1.00])
    geometries.append(top_vis)

    bottom_vis = o3d.geometry.PointCloud()
    bottom_vis.points = o3d.utility.Vector3dVector(bottom_points)
    bottom_vis.paint_uniform_color([1.00, 0.55, 0.05])
    geometries.append(bottom_vis)

    side_colors = [
        [1.00, 0.15, 0.15],
        [0.95, 0.25, 0.65],
        [0.75, 0.20, 0.95],
        [0.95, 0.40, 0.10],
    ]

    for i, side_points in enumerate(side_surfaces):
        side_vis = o3d.geometry.PointCloud()
        side_vis.points = o3d.utility.Vector3dVector(side_points)
        side_vis.paint_uniform_color(side_colors[i % len(side_colors)])
        geometries.append(side_vis)

    # Draw the top and bottom primitive boundaries and extrusion edges.
    top_vertices = (
        origin[None, :]
        + vertices_uv[:, 0:1] * u_axis[None, :]
        + vertices_uv[:, 1:2] * v_axis[None, :]
    )
    bottom_vertices = top_vertices + height * n_axis[None, :]

    n = len(vertices_uv)
    line_points = np.vstack([top_vertices, bottom_vertices])
    lines = []

    for i in range(n):
        j = (i + 1) % n
        lines.append([i, j])
        lines.append([i + n, j + n])
        lines.append([i, i + n])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(line_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.paint_uniform_color([0.05, 0.05, 0.05])
    geometries.append(line_set)

    print("\n========== VISUALIZATION LEGEND ==========")
    print("Gray       : fine_fuse_center.pcd")
    print("Green      : complete synthetic GT")
    print("Blue       : synthetic GT top surface")
    print("Orange     : synthetic GT bottom surface")
    print("Red/purple : synthetic GT side surfaces")
    print("Black      : primitive boundary and extrusion edges")

    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Step 3 Stage D - Synthetic GT vs fine_fuse",
        width=1500,
        height=950,
    )


# ============================================================
# Main
# ============================================================

def main():
    (
        primitive,
        vertices_uv,
        origin,
        u_axis,
        v_axis,
        n_axis,
        height,
        fine_fuse,
        fine_points,
    ) = load_inputs()


    print("\n========== STAGE D: SYNTHETIC GT GENERATION ==========")
    print(f"Selected primitive       : {primitive}")
    print(f"Boundary vertices        : {len(vertices_uv)}")
    print(f"Fine-fuse points         : {len(fine_points)}")
    print(f"Top-plane origin         : {origin}")
    print(f"U axis                   : {u_axis}")
    print(f"V axis                   : {v_axis}")
    print(f"Inward N axis            : {n_axis}")
    print(f"Rest PCD Q95 height      : {height * 1000:.2f} mm")
    print(f"Surface sample interval  : {SURFACE_SAMPLE_STEP * 1000:.2f} mm")

    synthetic_points, top_points, bottom_points, side_surfaces = build_synthetic_gt(
        vertices_uv,
        height,
        origin,
        u_axis,
        v_axis,
        n_axis,
        SURFACE_SAMPLE_STEP,
    )

    save_outputs(
        primitive,
        vertices_uv,
        origin,
        u_axis,
        v_axis,
        n_axis,
        height,
        top_points,
        bottom_points,
        side_surfaces,
        synthetic_points,
    )

    print("\n========== SYNTHETIC GT RESULT ==========")
    print(f"Top surface points       : {len(top_points)}")
    print(f"Bottom surface points    : {len(bottom_points)}")
    for i, points in enumerate(side_surfaces, start=1):
        print(f"Side surface {i} points  : {len(points)}")
    print(f"Total unique GT points   : {len(synthetic_points)}")
    print(f"Extrusion height         : {height * 1000:.2f} mm")
    print(f"Saved output directory   : {OUTPUT_DIR}")

    if SHOW_VISUALIZATION:
        visualize_comparison(
            fine_fuse,
            synthetic_points,
            top_points,
            bottom_points,
            side_surfaces,
            vertices_uv,
            origin,
            u_axis,
            v_axis,
            n_axis,
            height,
        )


if __name__ == "__main__":
    configure_paths(parse_args())
    main()
