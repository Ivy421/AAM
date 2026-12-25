"""Estimate a 3D ray origin from Step 1 and Step 2 geometry."""
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from timed_visualization import (
    show_plots_for_three_seconds,
    show_point_cloud_for_three_seconds,
)

DEPTH_M = 0.005
SHOW_VISUALIZATION = False

def find_circle(mask, uv_min, step, vertices, center, radius):
    """Use the Step 1 lattice, extending it where a missing corner exceeds the mask."""
    if not (np.isfinite(step) and np.isfinite(radius) and step > 0 and radius > 0):
        raise ValueError("Invalid grid resolution or ROI radius")
    half = int(np.ceil(radius / step)) + 2
    offset = np.rint((center - uv_min) / step).astype(int) - half
    start = uv_min + offset * step
    size = 2 * half + 1
    rows, cols = np.ogrid[:size, :size]
    roi = ((start[0] + cols * step - center[0])**2 +
           (start[1] + rows * step - center[1])**2 <= radius**2)
    observed = np.zeros_like(roi)
    x, y = offset
    h, w = mask.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + size), min(h, y + size)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("ROI does not overlap Step 1 grid")
    observed[y0-y:y1-y, x0-x:x1-x] = mask[y0:y1, x0:x1] != 0

    # Test pixel centers against the convex Step 2 primitive without rounding its edges.
    nominal = np.ones_like(roi)
    polygon = (vertices - start) / step
    if cv2.contourArea(polygon.astype(np.float32), oriented=True) < 0:
        polygon = polygon[::-1]
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = b - a
        nominal &= dx * (rows - a[1]) - dy * (cols - a[0]) >= -1e-7

    missing = roi & nominal & ~observed
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        missing.astype(np.uint8), connectivity=8)
    if count < 2:
        raise ValueError("No missing region in ROI. Check the center, footprint and primitive.")
    areas = stats[1:, cv2.CC_STAT_AREA] * step**2
    largest = labels == 1 + np.argmax(areas)
    distance = cv2.distanceTransform(largest.astype(np.uint8), cv2.DIST_L2,
                                     cv2.DIST_MASK_PRECISE)
    # For equal maxima prefer the location closest to the original marker.
    candidates = np.argwhere(distance == distance.max())[:, ::-1] * step + start
    best = candidates[np.argmin(np.linalg.norm(candidates - center, axis=1))]
    touches_roi = np.any(cv2.dilate(largest.astype(np.uint8), np.ones((3, 3), np.uint8)) & ~roi)
    return dict(observed=observed, nominal=nominal, roi=roi, missing=missing,
                largest=largest, distance_m=distance * step, uv_min=start,
                grid_resolution=step, circle_center_uv=best, radius_m=float(distance.max()) * step,
                areas_m2=areas, touches_roi=touches_roi)


def plot(data, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
    step = data["grid_resolution"] * 1000
    x, y = data["uv_min"] * 1000 - step / 2
    h, w = data["roi"].shape
    extent = [x, x + w * step, y, y + h * step]
    center = data["roi_center_uv"] * 1000
    best = data["circle_center_uv"] * 1000
    radius = data["radius_m"] * 1000
    v = data["vertices_uv"] * 1000
    v = np.vstack([v, v[0]])
    for ax in axes:
        ax.set(xlim=extent[:2], ylim=extent[2:], xlabel="U (mm)", ylabel="V (mm)", aspect="equal")
        ax.add_patch(plt.Circle(center, data["roi_radius_m"] * 1000, fill=False, ls="--", color="gray"))
        ax.plot(*v.T, color="seagreen", lw=1.5, label="Fitted primitive")
        ax.scatter(*center, color="magenta", marker="x", s=75, label="Projected defect", zorder=5)
    axes[0].imshow(data["observed"], origin="lower", extent=extent, cmap="Blues", vmin=0, vmax=1.4)
    axes[0].set_title("Observed top plane and ROI")
    axes[0].legend(fontsize=8)
    from matplotlib.colors import ListedColormap
    axes[1].imshow(data["missing"].astype(int) + data["largest"], origin="lower",
                   extent=extent, cmap=ListedColormap(["white", "#bac3cd", "#eda44f"]), vmin=0, vmax=2)
    axes[1].set_title(f"Largest gap in orange ({len(data['areas_m2'])} regions)")
    heat = axes[2].imshow(np.ma.masked_where(~data["largest"], data["distance_m"] * 1000),
                          extent=extent, origin="lower", cmap="viridis", vmin=0)
    fig.colorbar(heat, ax=axes[2], shrink=.65, label="Clearance (mm)")
    axes[2].set_title(f"Maximum inscribed circle, r = {radius:.2f} mm")
    for ax in axes[1:]:
        ax.add_patch(plt.Circle(best, radius, fill=False, color="black"))
        ax.scatter(*best, color="red", edgecolor="white", s=60, zorder=6, label="Circle center")
    axes[2].legend(fontsize=8)
    fig.savefig(path, dpi=170)
    if show:
        show_plots_for_three_seconds()
    plt.close(fig)


def show_3d(step1, data):
    import open3d as o3d

    projected = data["projected_defect_center_world"]
    circle = data["circle_center_world"]
    ray = data["ray_origin_world"]
    axes = np.stack([data["u_axis"], data["v_axis"]])
    objects = []
    for filename, color in [("top_plane.pcd", [0.35, 0.7, 0.9]),
                            ("rest.pcd", [0.62, 0.62, 0.62])]:
        cloud = o3d.io.read_point_cloud(str(step1 / filename))
        if cloud.is_empty():
            raise ValueError(f"Missing or empty Step 1 cloud: {step1 / filename}")
        uv = (np.asarray(cloud.points) - projected) @ axes.T
        ids = np.flatnonzero(np.linalg.norm(uv, axis=1) <= data["roi_radius_m"])
        if len(ids):
            objects.append(cloud.select_by_index(ids.tolist()).paint_uniform_color(color))

    for point, color in [(projected, [1., 0., 1.]), (circle, [1., .55, 0.]), (ray, [1., 0., 0.])]:
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=.0014)
        ball.compute_vertex_normals()
        objects.append(ball.translate(point).paint_uniform_color(color))

    angle = np.linspace(0, 2 * np.pi, 101)
    ring = circle + data["radius_m"] * np.column_stack((np.cos(angle), np.sin(angle))) @ axes
    for points, color in [(ring, [0., .65, .15]), ([circle, ray], [0., 0., 0.])]:
        lines = o3d.geometry.LineSet()
        lines.points = o3d.utility.Vector3dVector(points)
        lines.lines = o3d.utility.Vector2iVector([[i, i+1] for i in range(len(points)-1)])
        objects.append(lines.paint_uniform_color(color))
    front = axes[0] - 1.5 * data["n_axis"]
    show_point_cloud_for_three_seconds(
        objects, window_name="Magenta: projected defect | Orange: circle center | Red: ray origin (5 mm)",
        lookat=ray, front=front / np.linalg.norm(front), up=axes[1], zoom=0.45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion-dir", type=Path, required=True)
    parser.add_argument("--radius-mm", type=float, default=75.)
    parser.add_argument("--no-vis", action="store_true")
    args = parser.parse_args()
    folder = args.completion_dir / "step2"
    with np.load(args.completion_dir / "step1/part2_top_plane_result.npz") as top, \
            np.load(folder / "step2_geometry_result.npz") as geo:
        origin = top["plane_origin"].reshape(3)
        axes = np.stack([top["u_axis"], top["v_axis"]]).reshape(2, 3)
        projected = top["projected_defect_center_world"].reshape(3)
        center = axes @ (projected - origin)
        vertices = geo["selected_vertices_uv"].reshape(-1, 2)
        if not np.allclose(center, geo["defect_center_uv"], atol=1e-6):
            raise ValueError("Step 1 and Step 2 centers differ. Check the input run.")
        radius = args.radius_mm / 1000
        data = find_circle(top["binary_mask"], top["uv_min"].reshape(2),
                           float(top["grid_resolution"].item()), vertices, center, radius)
    best = data["circle_center_uv"]
    data.update(roi_center_uv=center, roi_radius_m=radius, vertices_uv=vertices,
                projected_defect_center_world=projected, circle_center_world=origin + best @ axes)
    step1 = args.completion_dir / "step1"
    with np.load(step1 / "stage1_plane_rest_result.npz") as frame:
        normal = frame["n_axis"].astype(float).reshape(3)
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("Invalid Step 1 n_axis")
    normal /= length
    if not np.allclose(np.cross(*axes), normal, atol=1e-5):
        raise ValueError("Step 1 n_axis and UV axes are inconsistent")
    data.update(plane_origin=origin, u_axis=axes[0], v_axis=axes[1], n_axis=normal,
                normal_inward_offset_m=DEPTH_M,
                ray_origin_world=data["circle_center_world"] + DEPTH_M * normal)
    if data["touches_roi"]:
        print("Warning: selected region reaches ROI edge. Circle may be clipped.")
    print("Projected UV (mm):", center * 1000)
    print("Largest missing area (mm^2):", data["areas_m2"].max() * 1e6)
    print("Circle UV (mm):", best * 1000, "radius (mm):", data["radius_m"] * 1000)
    print("Circle on top plane (m):", data["circle_center_world"])
    print("3D ray origin after 5 mm inward shift (m):", data["ray_origin_world"])
    np.savez_compressed(folder / "step2_5_origin_test.npz", **data)
    if SHOW_VISUALIZATION:
        plot(data, folder / "step2_5_origin_test.png", not args.no_vis)
        show_3d(step1, data)


if __name__ == "__main__":
    main()
