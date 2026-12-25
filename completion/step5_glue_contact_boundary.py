"""
step4_glue_contact_boundary.py

Extract the repair-block contact-surface point set used by the glue-planning
pipeline.

Inputs (all in robot Base Frame):
    completion/step3/boundary_hit_points_merged.pcd
        Defect-object boundary points from raycasting.
    completion/step3/total_fuse.pcd
        Repair-block point cloud; used to verify support for sampled mesh points.
    completion/step4/repair_block_raw.ply
        Reconstructed repair-block surface mesh.

Output:
    completion/fix_points_curve.pcd

The output is a narrow 3D contact-surface point set (a surface strip), not a
one-dimensional perimeter polyline. This matches the input expected by the
existing adaptive sponge-brush glue path planner.
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import show_point_cloud_for_three_seconds


# ============================================================
# Default parameters
# ============================================================

CONTACT_DISTANCE = 0.0020       # Mesh-to-defect boundary distance: 2 mm
MESH_SUPPORT_DISTANCE = 0.0030  # Mesh sample must be supported by total_fuse
MESH_SAMPLE_COUNT = 120000
VISUALIZE = True


# ============================================================
# Input / output paths
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract the repair-block contact surface for glue planning."
    )
    parser.add_argument(
        "--completion-dir",
        type=Path,
        required=True,
        help="Run completion directory: data/runs/xxxxxxxx/completion",
    )
    parser.add_argument(
        "--contact-distance",
        type=float,
        default=CONTACT_DISTANCE,
        help="Maximum distance from repair mesh surface to defect boundary points (m).",
    )
    parser.add_argument(
        "--mesh-support-distance",
        type=float,
        default=MESH_SUPPORT_DISTANCE,
        help="Maximum distance from sampled mesh point to total_fuse points (m).",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=MESH_SAMPLE_COUNT,
        help="Number of points sampled from repair_block_raw.ply.",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="Disable Open3D visualization.",
    )
    return parser.parse_args()


# ============================================================
# Geometry utilities
# ============================================================

def load_point_cloud(path: Path, label: str) -> np.ndarray:
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=float)
    if len(points) == 0:
        raise RuntimeError(f"{label} point cloud is empty: {path}")
    return points


def load_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise RuntimeError(f"Repair-block mesh is empty: {path}")
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def extract_contact_surface(
    mesh: o3d.geometry.TriangleMesh,
    defect_points: np.ndarray,
    repair_points: np.ndarray,
    contact_distance: float,
    support_distance: float,
    sample_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample the repair mesh, then retain samples that:
      1. are close to the defect-object boundary cloud;
      2. are supported by the original repair-block point cloud.

    Returns:
      contact_points, defect_distances, support_distances
    """
    mesh_samples = mesh.sample_points_poisson_disk(
        number_of_points=sample_count,
        init_factor=5,
    )
    sample_points = np.asarray(mesh_samples.points, dtype=float)

    if len(sample_points) == 0:
        raise RuntimeError("No points were sampled from the repair-block mesh.")

    defect_tree = cKDTree(defect_points)
    repair_tree = cKDTree(repair_points)

    defect_distances, _ = defect_tree.query(
        sample_points, k=1, workers=-1
    )
    support_distances, _ = repair_tree.query(
        sample_points, k=1, workers=-1
    )

    contact_mask = (
        (defect_distances <= contact_distance)
        & (support_distances <= support_distance)
    )

    contact_points = sample_points[contact_mask]
    if len(contact_points) < 20:
        raise RuntimeError(
            "Too few contact-surface points were extracted "
            f"({len(contact_points)}). "
            f"Current thresholds: contact={contact_distance * 1000:.2f} mm, "
            f"mesh support={support_distance * 1000:.2f} mm. "
            "Inspect the input alignment and increase contact-distance only "
            "if the geometric gap is expected."
        )

    return (
        contact_points,
        defect_distances[contact_mask],
        support_distances[contact_mask],
    )


# ============================================================
# Visualization
# ============================================================

def make_cloud(points: np.ndarray, color) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        np.asarray(points, dtype=float)
    )
    cloud.paint_uniform_color(color)
    return cloud


def visualize_result(
    mesh: o3d.geometry.TriangleMesh,
    defect_points: np.ndarray,
    contact_points: np.ndarray,
):
    mesh_show = o3d.geometry.TriangleMesh(mesh)
    mesh_show.paint_uniform_color([0.72, 0.72, 0.72])

    # Display a subset of defect boundary points to keep the view responsive.
    if len(defect_points) > 50000:
        indices = np.linspace(
            0, len(defect_points) - 1, 50000
        ).astype(int)
        defect_display = defect_points[indices]
    else:
        defect_display = defect_points

    geometries = [
        mesh_show,
        make_cloud(defect_display, [0.10, 0.55, 0.95]),
        make_cloud(contact_points, [1.00, 0.10, 0.05]),
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.03),
    ]

    print("\nVisualization:")
    print("  Grey  : repair-block mesh")
    print("  Blue  : defect-object boundary points")
    print("  Red   : extracted contact-surface points")
    show_point_cloud_for_three_seconds(
        geometries,
        window_name="Repair Block Contact Surface for Glue Planning",
        width=1500,
        height=950,
        mesh_show_back_face=True,
    )


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    completion_dir = args.completion_dir.expanduser().resolve()
    step3_dir = completion_dir / "step3"
    step4_dir = completion_dir / "step4"

    defect_boundary_path = step3_dir / "fine_hit_points.pcd"
    repair_points_path = step3_dir / "total_fuse.pcd"
    repair_mesh_path = step4_dir / "repair_block_raw.ply"
    output_path = completion_dir / "fix_points_curve.pcd"

    defect_points = load_point_cloud(
        defect_boundary_path, "Defect boundary"
    )
    repair_points = load_point_cloud(
        repair_points_path, "Repair-block"
    )
    mesh = load_mesh(repair_mesh_path)

    print("\n========== GLUE CONTACT BOUNDARY EXTRACTION ==========")
    print(f"Defect boundary points : {len(defect_points)}")
    print(f"Repair-block points    : {len(repair_points)}")
    print(f"Repair mesh vertices   : {len(mesh.vertices)}")
    print(f"Repair mesh triangles  : {len(mesh.triangles)}")
    print(f"Contact threshold      : {args.contact_distance * 1000:.2f} mm")
    print(f"Mesh support threshold : {args.mesh_support_distance * 1000:.2f} mm")

    contact_points, defect_distances, support_distances = extract_contact_surface(
        mesh=mesh,
        defect_points=defect_points,
        repair_points=repair_points,
        contact_distance=args.contact_distance,
        support_distance=args.mesh_support_distance,
        sample_count=args.sample_count,
    )

    contact_cloud = make_cloud(contact_points, [1.0, 0.10, 0.05])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_path), contact_cloud):
        raise OSError(f"Failed to write contact cloud: {output_path}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise OSError(f"Missing or empty contact cloud after write: {output_path}")

    print(f"Contact points        : {len(contact_points)}")
    print(f"Saved                 : {output_path}")

    if not args.no_vis:
        visualize_result(mesh, defect_points, contact_points)


if __name__ == "__main__":
    main()
