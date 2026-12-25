import sys
from pathlib import Path
import argparse
import os
import cv2
import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import (
    show_plots_for_three_seconds,
    show_point_cloud_for_three_seconds,
)


# ============================================================
# Configuration
# ============================================================

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"

PCD_PATH = r"E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_fuse.pcd"
NPZ_PATH = r"E:\HKUSTGZ\AAM\construction\data\fine_scan\fine_point_result.npz"

OUTPUT_DIR = os.path.join(DATA_DIR, "step1")

# RANSAC top-plane extraction
RANSAC_DISTANCE_THRESHOLD = 0.003   # 1.5 mm
RANSAC_N = 3
RANSAC_ITERATIONS = 3000

# UV occupancy map
GRID_RESOLUTION = 0.0005             # 0.5 mm / pixel
MORPH_KERNEL_SIZE = 5
MORPH_CLOSE_ITERATIONS = 2
MORPH_DILATE_ITERATIONS = 1

# Keep-largest-cluster filtering (DBSCAN, units: m)
CLUSTER_EPS = 0.010
CLUSTER_MIN_POINTS = 30

# Direction pointing from the top surface into the object.
# Keep consistent with depression_completion_part1.py.
INWARD_REFERENCE = np.array([0.0, 0.0, 1.0])

# Rest-point depth statistic
REST_DEPTH_QUANTILE = 0.95

# Visualization
SHOW_ORIGINAL_CLOUD = False
SHOW_2D_RESULT = False
SHOW_3D_RESULT = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract the edge-completion top-plane frame.")
    parser.add_argument("--pcd", default=None, help="Input fused point cloud.")
    parser.add_argument("--fine-result", default=None, help="Input fine-point extraction result NPZ.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global PCD_PATH, NPZ_PATH, OUTPUT_DIR

    if args.pcd is not None:
        PCD_PATH = args.pcd
    if args.fine_result is not None:
        NPZ_PATH = args.fine_result
    if args.output_dir is not None:
        OUTPUT_DIR = args.output_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Plane and projection
# ============================================================

def load_data():
    pcd = o3d.io.read_point_cloud(PCD_PATH)
    points = np.asarray(pcd.points)

    npz = np.load(NPZ_PATH, allow_pickle=True)
    defect_center = np.asarray(
        npz["defect_roi_center_world_m"], dtype=float
    ).reshape(3)

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    return pcd, defect_center


def keep_largest_cluster(pcd):
    points = np.asarray(pcd.points)
    labels = np.asarray(
        pcd.cluster_dbscan(
            eps=CLUSTER_EPS,
            min_points=CLUSTER_MIN_POINTS,
            print_progress=True,
        )
    )

    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        raise RuntimeError(
            "DBSCAN found no valid cluster. Adjust CLUSTER_EPS / CLUSTER_MIN_POINTS."
        )

    cluster_ids, counts = np.unique(valid_labels, return_counts=True)
    largest_id = cluster_ids[np.argmax(counts)]
    indices = np.where(labels == largest_id)[0]

    largest = pcd.select_by_index(indices)
    print("\\n========== KEEP LARGEST CLUSTER ==========")
    print(f"Input points: {len(points)}")
    print(f"Cluster count (excluding noise): {len(cluster_ids)}")
    print(f"Largest cluster ID: {largest_id}")
    print(f"Largest cluster points: {len(indices)}")
    return largest


def extract_top_plane(pcd):
    plane_model, inlier_indices = pcd.segment_plane(
        distance_threshold=RANSAC_DISTANCE_THRESHOLD,
        ransac_n=RANSAC_N,
        num_iterations=RANSAC_ITERATIONS,
    )

    plane_model = np.asarray(plane_model, dtype=float)
    normal = plane_model[:3]
    normal /= np.linalg.norm(normal)

    # Orient the plane normal toward the object interior.
    if np.dot(normal, INWARD_REFERENCE) > 0:
        plane_model = -plane_model
        normal = -normal

    a, b, c, d = plane_model

    top_plane = pcd.select_by_index(inlier_indices)
    rest_pcd = pcd.select_by_index(inlier_indices, invert=True)

    print("\n========== RANSAC TOP PLANE ==========")
    print(f"Plane: {a:.6f} x + {b:.6f} y + {c:.6f} z + {d:.6f} = 0")
    print(f"Normal: {normal}")
    print(f"Top-plane points: {len(inlier_indices)}")
    print(f"Rest points: {len(rest_pcd.points)}")

    return plane_model, normal, top_plane, rest_pcd


def build_uv_frame(points, normal):
    """PCA basis on the RANSAC top-plane inliers."""
    n_axis = np.asarray(normal, dtype=float)
    n_axis /= np.linalg.norm(n_axis)
    origin = points.mean(axis=0)

    centered = points - origin
    planar_points = centered - np.outer(centered @ n_axis, n_axis)
    covariance = np.cov(planar_points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]

    axis1 = eigenvectors[:, order[0]]
    axis2 = eigenvectors[:, order[1]]
    axis1 = axis1 - np.dot(axis1, n_axis) * n_axis
    axis2 = axis2 - np.dot(axis2, n_axis) * n_axis
    axis1 /= np.linalg.norm(axis1)
    axis2 /= np.linalg.norm(axis2)

    # Match the U-axis sign convention in depression_completion_part1.py:
    # U points opposite to world +X (toward the robot base convention).
    world_x = np.array([1.0, 0.0, 0.0])
    u_axis = axis1 if abs(np.dot(axis1, world_x)) >= abs(np.dot(axis2, world_x)) else axis2
    if np.dot(world_x, u_axis) > 0:
        u_axis = -u_axis

    v_axis = np.cross(n_axis, u_axis)
    v_axis /= np.linalg.norm(v_axis)

    return origin, u_axis, v_axis


def estimate_rest_extension_height(rest_pcd, origin, n_axis):
    rest_points = np.asarray(rest_pcd.points)
    if len(rest_points) == 0:
        raise RuntimeError("RANSAC rest point cloud is empty; cannot estimate extension height.")

    depths = (rest_points - origin) @ n_axis
    positive_depths = depths[depths > 0.0]
    if len(positive_depths) == 0:
        raise RuntimeError(
            "No positive inward rest-point depths found. Check INWARD_REFERENCE and plane-normal direction."
        )

    height = float(np.quantile(positive_depths, REST_DEPTH_QUANTILE))
    print("\\n========== STAGE A-C: TOP PLANE / REST DEPTH ==========")
    print(f"Top-plane PCA centroid: {origin}")
    print(f"Inward normal n_axis: {n_axis}")
    print(f"Rest points: {len(rest_points)}")
    print(f"Positive inward depth points: {len(positive_depths)}")
    print(f"Rest depth Q{REST_DEPTH_QUANTILE * 100:.0f}: {height * 1000:.2f} mm")
    return height, depths


def project_to_uv(points, origin, u_axis, v_axis):
    relative = points - origin
    u = relative @ u_axis
    v = relative @ v_axis
    return np.column_stack((u, v))


def project_point_to_plane(point, plane_model):
    normal = np.asarray(plane_model[:3], dtype=float)
    normal /= np.linalg.norm(normal)
    d = float(plane_model[3])

    signed_distance = np.dot(normal, point) + d
    return point - signed_distance * normal


# ============================================================
# Binary top-plane footprint and contour
# ============================================================

def build_binary_top_plane(all_points, origin, u_axis, v_axis):
    uv = project_to_uv(all_points, origin, u_axis, v_axis)

    uv_min = uv.min(axis=0)
    uv_max = uv.max(axis=0)

    margin = 0.005  # 5 mm margin
    uv_min -= margin
    uv_max += margin

    width = int(np.ceil((uv_max[0] - uv_min[0]) / GRID_RESOLUTION)) + 1
    height = int(np.ceil((uv_max[1] - uv_min[1]) / GRID_RESOLUTION)) + 1

    # OpenCV image coordinates: column -> U, row -> V.
    cols = np.round((uv[:, 0] - uv_min[0]) / GRID_RESOLUTION).astype(int)
    rows = np.round((uv[:, 1] - uv_min[1]) / GRID_RESOLUTION).astype(int)

    mask = np.zeros((height, width), dtype=np.uint8)
    valid = (
        (rows >= 0) & (rows < height) &
        (cols >= 0) & (cols < width)
    )
    mask[rows[valid], cols[valid]] = 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel,
        iterations=MORPH_CLOSE_ITERATIONS
    )

    if MORPH_DILATE_ITERATIONS > 0:
        mask = cv2.dilate(
            mask, kernel,
            iterations=MORPH_DILATE_ITERATIONS
        )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        raise RuntimeError("No contour found in the top-plane binary map.")

    contour = max(contours, key=cv2.contourArea)
    contour_pixels = contour[:, 0, :]

    contour_uv = np.column_stack((
        uv_min[0] + contour_pixels[:, 0] * GRID_RESOLUTION,
        uv_min[1] + contour_pixels[:, 1] * GRID_RESOLUTION
    ))

    # Occupied pixel centers mapped back onto the fitted plane.
    occupied_rows, occupied_cols = np.where(mask > 0)
    occupied_uv = np.column_stack((
        uv_min[0] + occupied_cols * GRID_RESOLUTION,
        uv_min[1] + occupied_rows * GRID_RESOLUTION
    ))

    return mask, uv_min, contour_uv, occupied_uv, uv


def uv_to_world(uv, origin, u_axis, v_axis):
    return (
        origin[None, :]
        + uv[:, 0:1] * u_axis[None, :]
        + uv[:, 1:2] * v_axis[None, :]
    )


# ============================================================
# Visualization and saving
# ============================================================

def save_outputs(
    plane_model,
    origin,
    u_axis,
    v_axis,
    mask,
    uv_min,
    contour_uv,
    occupied_uv,
    contour_world,
    occupied_world,
    defect_center,
    projected_center,
):
    np.savez(
        os.path.join(OUTPUT_DIR, "part2_top_plane_result.npz"),
        plane_model=np.asarray(plane_model),
        plane_origin=origin,
        u_axis=u_axis,
        v_axis=v_axis,
        uv_min=uv_min,
        grid_resolution=GRID_RESOLUTION,
        contour_uv=contour_uv,
        contour_world=contour_world,
        defect_center_world=defect_center,
        projected_defect_center_world=projected_center,
        binary_mask=mask,
    )

    binary_pcd = o3d.geometry.PointCloud()
    binary_pcd.points = o3d.utility.Vector3dVector(occupied_world)
    binary_pcd.paint_uniform_color([0.20, 0.42, 0.82])
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "top_binary_plane.pcd"),
        binary_pcd
    )

    contour_pcd = o3d.geometry.PointCloud()
    contour_pcd.points = o3d.utility.Vector3dVector(contour_world)
    contour_pcd.paint_uniform_color([1.0, 0.20, 0.05])
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "top_contour.pcd"),
        contour_pcd
    )

    center_pcd = o3d.geometry.PointCloud()
    center_pcd.points = o3d.utility.Vector3dVector(
        projected_center.reshape(1, 3)
    )
    center_pcd.paint_uniform_color([1.0, 0.65, 0.0])
    o3d.io.write_point_cloud(
        os.path.join(OUTPUT_DIR, "projected_defect_center.pcd"),
        center_pcd
    )


def visualize_2d(mask, uv_min, defect_uv, contour_uv):
    import matplotlib.pyplot as plt

    height, width = mask.shape
    extent = [
        uv_min[0],
        uv_min[0] + width * GRID_RESOLUTION,
        uv_min[1],
        uv_min[1] + height * GRID_RESOLUTION,
    ]

    plt.figure(figsize=(10, 8))
    plt.imshow(
        mask,
        origin="lower",
        extent=extent,
        cmap="Blues",
        interpolation="nearest"
    )
    plt.plot(
        contour_uv[:, 0], contour_uv[:, 1],
        color="red", linewidth=1.5, label="Top contour"
    )
    plt.scatter(
        defect_uv[0], defect_uv[1],
        c="orange", edgecolors="black",
        s=100, label="Projected defect center", zorder=5
    )
    plt.axis("equal")
    plt.xlabel("U (m)")
    plt.ylabel("V (m)")
    plt.title("Top-plane binary footprint and projected defect center")
    plt.legend()
    plt.tight_layout()
    show_plots_for_three_seconds()


def visualize_3d(
    original_pcd,
    top_plane,
    occupied_world,
    contour_world,
    projected_center,
    normal,
):
    geometries = []

    if SHOW_ORIGINAL_CLOUD:
        original = o3d.geometry.PointCloud(original_pcd)
        original.paint_uniform_color([0.72, 0.72, 0.72])
        geometries.append(original)

    top = o3d.geometry.PointCloud()
    top.points = o3d.utility.Vector3dVector(
        np.asarray(top_plane.points)
    )
    top.paint_uniform_color([0.25, 0.75, 0.85])
    geometries.append(top)

    footprint = o3d.geometry.PointCloud()
    footprint.points = o3d.utility.Vector3dVector(occupied_world)
    footprint.paint_uniform_color([0.20, 0.42, 0.90])
    geometries.append(footprint)

    contour = o3d.geometry.PointCloud()
    contour.points = o3d.utility.Vector3dVector(contour_world)
    contour.paint_uniform_color([1.0, 0.05, 0.02])
    geometries.append(contour)

    if len(contour_world) >= 2:
        line_points = np.vstack((contour_world, contour_world[0]))
        lines = [[i, i + 1] for i in range(len(contour_world))]
        lines[-1] = [len(contour_world) - 1, 0]

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(line_points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.paint_uniform_color([1.0, 0.15, 0.02])
        geometries.append(line_set)

    center_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.003)
    center_sphere.translate(projected_center)
    center_sphere.paint_uniform_color([1.0, 0.55, 0.0])
    geometries.append(center_sphere)

    normal_line = o3d.geometry.LineSet()
    normal_line.points = o3d.utility.Vector3dVector([
        projected_center,
        projected_center + normal * 0.025
    ])
    normal_line.lines = o3d.utility.Vector2iVector([[0, 1]])
    normal_line.paint_uniform_color([0.0, 0.8, 0.2])
    geometries.append(normal_line)

    print("\n3D visualization legend:")
    print("  Gray  : original fused point cloud")
    print("  Cyan  : RANSAC top-plane inliers")
    print("  Blue  : binary top-plane footprint")
    print("  Red   : extracted outer contour")
    print("  Orange: projected defect center")
    print("  Green : top-plane normal")

    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Part 2 - Top Plane / Contour / Defect Center",
        width=1400,
        height=900
    )


# ============================================================
# Main
# ============================================================

def main():
    pcd, defect_center = load_data()
    pcd = keep_largest_cluster(pcd)
    all_points = np.asarray(pcd.points)

    plane_model, normal, top_plane, rest_pcd = extract_top_plane(pcd)

    top_points = np.asarray(top_plane.points)
    origin, u_axis, v_axis = build_uv_frame(top_points, normal)
    extension_height, rest_depths = estimate_rest_extension_height(
        rest_pcd, origin, normal
    )

    # Save the classified point clouds for inspection / reuse in Stage 3.
    o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "top_plane.pcd"), top_plane)
    o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, "rest.pcd"), rest_pcd)

    # Project the semantic defect center onto the fitted top plane.
    projected_center = project_point_to_plane(
        defect_center, plane_model
    )

    # NOTE:
    # Rest-point projection onto the top plane is intentionally disabled.
    # The binary footprint and contour are generated from top-plane inliers only.
    # projected_source = np.vstack((
    #     np.asarray(top_plane.points),
    #     np.asarray(rest_pcd.points)
    # ))

    projected_source = np.asarray(top_plane.points)
    mask, uv_min, contour_uv, occupied_uv, _ = build_binary_top_plane(
        projected_source, origin, u_axis, v_axis
    )

    defect_uv = project_to_uv(
        projected_center.reshape(1, 3),
        origin, u_axis, v_axis
    )[0]

    contour_world = uv_to_world(
        contour_uv, origin, u_axis, v_axis
    )
    occupied_world = uv_to_world(
        occupied_uv, origin, u_axis, v_axis
    )

    save_outputs(
        plane_model,
        origin,
        u_axis,
        v_axis,
        mask,
        uv_min,
        contour_uv,
        occupied_uv,
        contour_world,
        occupied_world,
        defect_center,
        projected_center,
    )

    np.savez(
        os.path.join(OUTPUT_DIR, "stage1_plane_rest_result.npz"),
        plane_model=plane_model,
        plane_origin=origin,
        u_axis=u_axis,
        v_axis=v_axis,
        n_axis=normal,
        extension_height_m=np.asarray(extension_height),
        rest_depths_m=rest_depths,
        top_plane_points=top_points,
    )

    print("\n========== PART 2 RESULT ==========")
    print(f"Original points: {len(all_points)}")
    print(f"Top-plane points: {len(top_points)}")
    print(f"Rest points: {len(rest_pcd.points)}")
    print(f"Extension height (rest Q95): {extension_height * 1000:.2f} mm")
    print(f"Binary footprint pixels: {len(occupied_world)}")
    print(f"Contour points: {len(contour_world)}")
    print(f"Defect center (world, m): {defect_center}")
    print(f"Projected center (world, m): {projected_center}")
    print(f"Projected center (UV, m): {defect_uv}")
    print(f"U axis: {u_axis}")
    print(f"V axis: {v_axis}")
    print(f"Saved results to: {OUTPUT_DIR}")

    if SHOW_2D_RESULT:
        visualize_2d(mask, uv_min, defect_uv, contour_uv)

    if SHOW_3D_RESULT:
        visualize_3d(
            pcd,
            top_plane,
            occupied_world,
            contour_world,
            projected_center,
            normal,
        )


if __name__ == "__main__":
    configure_paths(parse_args())
    main()
