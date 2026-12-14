import argparse
import os
import numpy as np
import open3d as o3d
import pymeshlab
from scipy.spatial import cKDTree


# ============================================================
# Configuration (consistent with step3_stage2_raycast.py)
# ============================================================

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"
STEP3_DIR = os.path.join(DATA_DIR, "step3")
OUTPUT_DIR = os.path.join(DATA_DIR, "step4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BOUNDARY_PCD = os.path.join(
    STEP3_DIR, "sparse_filling_test", "boundary_quadratic_filled.pcd"
)
BOUNDARY_PCD = os.path.join(STEP3_DIR, "total_fuse.pcd")

# No additional local surface filling is performed in this test.
REMOVE_OUTLIERS = True
SOR_NB_NEIGHBORS = 20
SOR_STD_RATIO = 2.5

# Normal estimation.
NORMAL_RADIUS = 0.01
NORMAL_MAX_NN = 40
NORMAL_ORIENTATION_K = 30

# BPA reconstruction.
BPA_RADIUS_FACTORS = (1.5, 2.5, 4.0)

# Poisson reconstruction.
POISSON_DEPTH = 9
POISSON_WIDTH = 0
POISSON_SCALE = 1.1
POISSON_LINEAR_FIT = False
POISSON_DENSITY_QUANTILE = 0.02

# Alpha Shape reconstruction.
ALPHA_SHAPE_ALPHA = 0.003
ALPHA_SMOOTH_ITERATIONS = 3
ALPHA_MAX_HOLE_SIZE = 200

# Mesh validation / sampling.
MESH_SAMPLE_POINTS = 50000

RAW_PCD_OUT = os.path.join(OUTPUT_DIR, "boundary_input.pcd")
BPA_MESH_OUT = os.path.join(OUTPUT_DIR, "boundary_bpa.ply")
POISSON_MESH_OUT = os.path.join(OUTPUT_DIR, "boundary_poisson.ply")
ALPHA_MESH_OUT = os.path.join(OUTPUT_DIR, "repair_block_raw.ply")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build a mesh from the completed edge boundary.")
    parser.add_argument("--boundary-pcd", default=None, help="Input completed boundary point cloud.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global DATA_DIR, STEP3_DIR, OUTPUT_DIR, BOUNDARY_PCD
    global RAW_PCD_OUT, BPA_MESH_OUT, POISSON_MESH_OUT, ALPHA_MESH_OUT

    if args.output_dir is not None:
        DATA_DIR = args.output_dir
        STEP3_DIR = os.path.join(DATA_DIR, "step3")
        OUTPUT_DIR = os.path.join(DATA_DIR, "step4")
        BOUNDARY_PCD = os.path.join(STEP3_DIR, "total_fuse.pcd")
        RAW_PCD_OUT = os.path.join(OUTPUT_DIR, "boundary_input.pcd")
        BPA_MESH_OUT = os.path.join(OUTPUT_DIR, "boundary_bpa.ply")
        POISSON_MESH_OUT = os.path.join(OUTPUT_DIR, "boundary_poisson.ply")
        ALPHA_MESH_OUT = os.path.join(OUTPUT_DIR, "repair_block_raw.ply")
    if args.boundary_pcd is not None:
        BOUNDARY_PCD = args.boundary_pcd
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Utilities
# ============================================================

def load_boundary_cloud():
    pcd = o3d.io.read_point_cloud(BOUNDARY_PCD)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Empty boundary point cloud: {BOUNDARY_PCD}")
    pcd.paint_uniform_color([0.55, 0.60, 0.68])
    return pcd


def estimate_spacing(pcd):
    points = np.asarray(pcd.points)
    distances, _ = cKDTree(points).query(points, k=2, workers=-1)
    valid = distances[:, 1]
    valid = valid[np.isfinite(valid) & (valid > 0)]
    return float(np.median(valid))


def preprocess_cloud(pcd):
    processed = o3d.geometry.PointCloud(pcd)

    if REMOVE_OUTLIERS and len(processed.points) > SOR_NB_NEIGHBORS:
        processed, _ = processed.remove_statistical_outlier(
            nb_neighbors=SOR_NB_NEIGHBORS,
            std_ratio=SOR_STD_RATIO,
        )

    if len(processed.points) < 10:
        raise RuntimeError("Too few points remain for surface reconstruction.")

    return processed


def estimate_and_orient_normals(pcd):
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=NORMAL_RADIUS,
            max_nn=NORMAL_MAX_NN,
        )
    )
    pcd.orient_normals_consistent_tangent_plane(NORMAL_ORIENTATION_K)
    return pcd


def reconstruct_bpa(pcd, spacing):
    radii = [spacing * factor for factor in BPA_RADIUS_FACTORS]
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd,
        o3d.utility.DoubleVector(radii),
    )
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    return mesh, radii


def reconstruct_poisson(pcd):
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=POISSON_DEPTH,
        width=POISSON_WIDTH,
        scale=POISSON_SCALE,
        linear_fit=POISSON_LINEAR_FIT,
    )

    densities = np.asarray(densities)
    density_threshold = np.quantile(densities, POISSON_DENSITY_QUANTILE)
    low_density = densities < density_threshold
    mesh.remove_vertices_by_mask(low_density)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    return mesh, density_threshold


def close_mesh_holes(mesh, max_hole_size):
    """Close mesh holes with PyMeshLab, then convert back to Open3D."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    mesh_set = pymeshlab.MeshSet()
    mesh_set.add_mesh(
        pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=triangles),
        "alpha_shape",
    )
    mesh_set.meshing_close_holes(maxholesize=max_hole_size)

    closed = mesh_set.current_mesh()
    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(closed.vertex_matrix())
    result.triangles = o3d.utility.Vector3iVector(closed.face_matrix())
    result.remove_degenerate_triangles()
    result.remove_duplicated_triangles()
    result.remove_duplicated_vertices()
    result.remove_unreferenced_vertices()
    result.compute_vertex_normals()
    return result


def reconstruct_alpha_shape(pcd):
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
        pcd, ALPHA_SHAPE_ALPHA
    )
    if len(mesh.triangles) == 0:
        raise RuntimeError(
            "Alpha Shape reconstruction failed; mesh is empty. "
            "Try adjusting ALPHA_SHAPE_ALPHA."
        )

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    if ALPHA_SMOOTH_ITERATIONS > 0:
        mesh = mesh.filter_smooth_taubin(
            number_of_iterations=ALPHA_SMOOTH_ITERATIONS
        )
        mesh.compute_vertex_normals()

    mesh = close_mesh_holes(mesh, ALPHA_MAX_HOLE_SIZE)
    return mesh


def triangle_quality(mesh):
    triangles = np.asarray(mesh.triangles)
    vertices = np.asarray(mesh.vertices)
    if len(triangles) == 0:
        return np.nan, np.nan

    tri = vertices[triangles]
    a = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    b = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
    c = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)
    semiperimeter = 0.5 * (a + b + c)
    area_sq = (
        semiperimeter
        * (semiperimeter - a)
        * (semiperimeter - b)
        * (semiperimeter - c)
    )
    area = np.sqrt(np.maximum(area_sq, 0.0))

    denominator = a * a + b * b + c * c
    quality = np.zeros_like(area)
    valid = denominator > 1e-15
    quality[valid] = 4.0 * np.sqrt(3.0) * area[valid] / denominator[valid]
    return float(np.mean(quality)), float(np.quantile(quality, 0.05))


def point_mesh_deviation(source_pcd, mesh):
    if len(mesh.triangles) == 0:
        return np.nan, np.nan, np.nan

    mesh_samples = mesh.sample_points_uniformly(number_of_points=MESH_SAMPLE_POINTS)
    source_points = np.asarray(source_pcd.points)
    sample_points = np.asarray(mesh_samples.points)

    source_to_mesh = cKDTree(sample_points).query(
        source_points, k=1, workers=-1
    )[0]
    mesh_to_source = cKDTree(source_points).query(
        sample_points, k=1, workers=-1
    )[0]
    distances = np.concatenate((source_to_mesh, mesh_to_source))
    return (
        float(np.mean(distances)),
        float(np.quantile(distances, 0.95)),
        float(np.max(distances)),
    )


def validate_mesh(name, mesh, source_pcd):
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    _, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    component_count = len(cluster_n_triangles)

    mean_quality, p05_quality = triangle_quality(mesh)
    mean_dev, p95_dev, max_dev = point_mesh_deviation(source_pcd, mesh)

    print(f"\n========== {name} VALIDATION ==========")
    print(f"Vertices                 : {len(mesh.vertices)}")
    print(f"Triangles                : {len(mesh.triangles)}")
    print(f"Watertight               : {mesh.is_watertight()}")
    print(f"Connected components     : {component_count}")
    print(f"Non-manifold edges       : {len(mesh.get_non_manifold_edges())}")
    print(f"Mean triangle quality    : {mean_quality:.4f}")
    print(f"5th percentile quality   : {p05_quality:.4f}")
    print(f"Point-mesh mean deviation: {mean_dev * 1000:.3f} mm")
    print(f"Point-mesh P95 deviation : {p95_dev * 1000:.3f} mm")
    print(f"Point-mesh max deviation : {max_dev * 1000:.3f} mm")


def show_mesh(name, source_pcd, mesh):
    mesh_vis = o3d.geometry.TriangleMesh(mesh)
    mesh_vis.paint_uniform_color([0.72, 0.76, 0.82])
    mesh_vis.compute_vertex_normals()

    #cloud_vis = o3d.geometry.PointCloud(source_pcd)
    #cloud_vis.paint_uniform_color([0.10, 0.45, 0.95])

    o3d.visualization.draw_geometries(
        [mesh_vis, ], #cloud_vis
        window_name=name,
        width=1500,
        height=950,
        mesh_show_back_face=True,
    )


# ============================================================
# Main
# ============================================================

def main():
    print("========== STEP 4: TEST MESH RECONSTRUCTION ==========")
    print(f"Input boundary cloud: {BOUNDARY_PCD}")

    raw_pcd = load_boundary_cloud()
    print(f"Raw boundary points : {len(raw_pcd.points)}")
    o3d.io.write_point_cloud(RAW_PCD_OUT, raw_pcd)

    surface_pcd = preprocess_cloud(raw_pcd)
    print(f"Points after SOR    : {len(surface_pcd.points)}")

    spacing = estimate_spacing(surface_pcd)
    print(f"Median point spacing: {spacing * 1000:.3f} mm")

    surface_pcd = estimate_and_orient_normals(surface_pcd)

    ## Method A: Ball Pivoting Algorithm.
    #bpa_mesh, bpa_radii = reconstruct_bpa(surface_pcd, spacing)
    #print(f"\nBPA radii           : {[round(r * 1000, 3) for r in bpa_radii]} mm")
    #o3d.io.write_triangle_mesh(BPA_MESH_OUT, bpa_mesh)
    #validate_mesh("BPA", bpa_mesh, surface_pcd)
    #show_mesh("Step 4 - Ball Pivoting Reconstruction", surface_pcd, bpa_mesh)
#
    ## Method B: Poisson Surface Reconstruction.
    #poisson_mesh, density_threshold = reconstruct_poisson(surface_pcd)
    #print(f"\nPoisson density threshold: {density_threshold:.6f}")
    #o3d.io.write_triangle_mesh(POISSON_MESH_OUT, poisson_mesh)
    #validate_mesh("Poisson", poisson_mesh, surface_pcd)
    #show_mesh("Step 4 - Poisson Reconstruction", surface_pcd, poisson_mesh)

    # Method C: Alpha Shape + Taubin smoothing + hole closing.
    alpha_mesh = reconstruct_alpha_shape(surface_pcd)
    print(f"\nAlpha Shape alpha   : {ALPHA_SHAPE_ALPHA * 1000:.3f} mm")
    print(f"Alpha smoothing     : {ALPHA_SMOOTH_ITERATIONS} iterations")
    print(f"Alpha max hole size : {ALPHA_MAX_HOLE_SIZE}")
    o3d.io.write_triangle_mesh(ALPHA_MESH_OUT, alpha_mesh)
    validate_mesh("Alpha Shape", alpha_mesh, surface_pcd)
    show_mesh("Step 4 - Alpha Shape Reconstruction", surface_pcd, alpha_mesh)  #

    print("\nSaved outputs:")
    print(f"  {RAW_PCD_OUT}")
    print(f"  {BPA_MESH_OUT}")
    print(f"  {POISSON_MESH_OUT}")
    print(f"  {ALPHA_MESH_OUT}")


if __name__ == "__main__":
    configure_paths(parse_args())
    main()
