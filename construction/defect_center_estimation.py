"""Re-localize the defect on fine_fuse using the coarse contour RGB frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

import contour_mode_mapping as contour_ops


K = 15
PLANE_THRESHOLD = 0.003


def camera_from_fuse(coarse, fine, idx, rgb_path):
    with np.load(coarse / "coarse_point_result.npz") as data:
        pose = np.asarray(data["bcT_collection"][idx], dtype=float)
    path = fine / "fine_icp.json"
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    name = "coarse:" + rgb_path.stem
    matches = [r for r in records if r["global_name"] == name]
    if len(matches) != 1 or not matches[0]["kept"]:
        raise RuntimeError(f"No accepted Fine ICP transform for {name}")
    correction = np.asarray(matches[0]["transformation"], dtype=float)
    return np.linalg.inv(correction @ pose)


def nearest_top_points(xyz, indices, transform, intrinsic, shape, marker):
    # Keep the original fine_fuse indices through both projection filters.
    cam = xyz[indices] @ transform[:3, :3].T + transform[:3, 3]
    valid = np.isfinite(cam).all(axis=1) & (cam[:, 2] > 1e-6)
    indices, cam = indices[valid], cam[valid]
    fx, fy, cx, cy = (float(intrinsic[k]) for k in ("fx", "fy", "ppx", "ppy"))
    uv = cam[:, :2] / cam[:, 2:3] * [fx, fy] + [cx, cy]
    inside = ((uv >= 0) & (uv < [shape[1], shape[0]])).all(axis=1)
    indices, uv = indices[inside], uv[inside]
    if len(indices) < K:
        raise ValueError(f"Only {len(indices)} top-plane points in view, need {K}")
    distances = np.linalg.norm(uv - marker, axis=1)
    order = np.argsort(distances)[:K]
    return indices[order], uv[order], distances[order]


def select_region(args, raw, points, intrinsic, cbT, idx, rgb_path, pcd_path):
    frame_dir = pcd_path.parent
    # Stage 1: project cloud, extract silhouette, and detect contour anomalies.
    mask, depth_img, point_idx = contour_ops.build_visible_mask_from_projected_pcd(
        points, intrinsic, cbT, raw.shape,
        dilation=args.mask_dilation, closing=args.mask_closing
    )
    projection = raw.copy()
    visible = point_idx >= 0
    projection[visible] = 0.45 * raw[visible] + 0.55 * np.array([0, 255, 0])
    if not cv2.imwrite(str(frame_dir / "fine_reprojection.png"), projection):
        raise IOError("Could not save reprojection")
    contour_raw = contour_ops.extract_external_contour(mask)
    height, width = raw.shape[:2]
    if np.any((contour_raw <= 0) | (contour_raw >= [width - 1, height - 1])):
        print("WARNING: silhouette touches image border. Check clipped candidates.")
    contour = contour_ops.resample_contour_by_arclength(contour_raw, args.resample_step)
    contour = contour_ops.smooth_closed_contour(contour, args.smooth_window)
    curvature, fluctuation, score = contour_ops.compute_contour_anomaly_scores(
        contour, args.curvature_k
    )
    regions = contour_ops.detect_contour_anomaly_segments(
        contour, score, args.max_regions,
        args.score_percentile, args.min_segment_points, merge_arc_px=args.merge_arc_px
    )
    contour_ops.assign_support_points(regions, contour, point_idx)
    for region in regions:
        x0, y0, x1, y1 = region["bbox"]
        region["near_image_border"] = bool(min(x0, y0, width-1-x1, height-1-y1) <= 2)
    if not regions:
        raise RuntimeError(
            "No contour candidates generated. Check projected mask or adjust "
            "--score-percentile / --min-segment-points."
        )

    # Stage 2: write labeled image to the same filename expected by old automation.
    labeled_path = frame_dir / "label_corner.png"
    labeled = contour_ops.draw_regions_on_image(raw, contour, regions)
    if not cv2.imwrite(str(labeled_path), labeled):
        raise IOError(f"Failed to save labeled image: {labeled_path}")

    # Diagnostic images from the contour-based method.
    cv2.imwrite(str(frame_dir / "contour_region_mask_debug.png"), mask)
    debug = raw.copy()
    for xy, value in zip(contour, score):
        px = tuple(np.rint(xy).astype(int))
        cv2.circle(debug, px, 2, (0, int(255 * (1 - value)), int(255 * value)), -1)
    cv2.imwrite(str(frame_dir / "contour_region_score_debug.png"), debug)

    np.savez_compressed(frame_dir / "projection_contour.npz",
                        contour_xy=contour, score=score, curvature=curvature,
                        depth_m=depth_img, point_index=point_idx, camera_from_fuse=cbT)
    candidate_ids = [region["region_id"] for region in regions]

    # Keep the legacy mapping filename; R1/R2/... are the mapping keys.
    mapping = {region["region_id"]: region for region in regions}
    mapping["_metadata"] = {
        "target_index": idx,
        "pcd_path": str(pcd_path),
        "pose_source": str(frame_dir / "fine_icp.json"),
        "camera_from_fuse": cbT.tolist(),
        "rgb_path": str(rgb_path),
        "labeled_image_path": str(labeled_path),
        "candidate_ids": candidate_ids,
        "parameters": {
            "resample_step": args.resample_step,
            "smooth_window": args.smooth_window,
            "curvature_k": args.curvature_k,
            "score_percentile": args.score_percentile,
            "max_regions": args.max_regions,
            "merge_arc_px": args.merge_arc_px,
            "min_segment_points": args.min_segment_points,
        },
    }
    mapping_path = frame_dir / "corner_label_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    print(f"RGB: {rgb_path}")
    print(f"Candidates: {candidate_ids}")
    for region in regions:
        if len(region["source_region_ids"]) > 1:
            print("Merged", region["source_region_ids"], "->", region["region_id"])
    print(f"Saved labeled image: {labeled_path}")

    messages = contour_ops.build_defect_region_prompt(
        str(rgb_path), str(labeled_path), contour_ops.TEXT_PROMPT, candidate_ids
    )
    response = contour_ops.qwen3_inference(messages, model_name="qwen3.7-plus")
    label = contour_ops.parse_region_label(response, candidate_ids)
    selection = dict(mapping[label], label=label, raw_response=str(response),
                     corner_mode=label, target_index=idx, rgb_path=str(rgb_path))
    (frame_dir / "corner_mapping_result.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return label, np.asarray(selection["center_pixel"], float).reshape(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--resample-step", type=float, default=3.0)
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--curvature-k", type=int, default=4)
    parser.add_argument("--score-percentile", type=float, default=50)
    parser.add_argument("--max-regions", type=int, default=5)
    parser.add_argument("--merge-arc-px", type=float, default=30.0,
                        help="Merge adjacent candidates below this contour arc length in original pixels (0 disables).")
    parser.add_argument("--min-segment-points", type=int, default=3)
    parser.add_argument("--mask-dilation", type=int, default=5)
    parser.add_argument("--mask-closing", type=int, default=9)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    coarse = run / "construction" / "coarse_scan"
    fine = run / "construction" / "fine_scan"
    idx, rgb_path = contour_ops.load_rgb_sequence_index(coarse)
    transform = camera_from_fuse(coarse, fine, idx, rgb_path)
    pcd_path = fine / "fine_fuse.pcd"
    image = cv2.imread(str(rgb_path))
    if image is None:
        raise FileNotFoundError(rgb_path)
    intrinsic = np.load(run / "camera_config.npy", allow_pickle=True).item()["color_intrinsic"]
    if not isinstance(intrinsic, dict):
        k = np.asarray(intrinsic).reshape(3, 3)
        intrinsic = dict(fx=k[0, 0], fy=k[1, 1], ppx=k[0, 2], ppy=k[1, 2])

    cloud = o3d.io.read_point_cloud(str(pcd_path))
    xyz = np.asarray(cloud.points)
    finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    if len(finite) < K:
        raise ValueError(f"Insufficient points in {pcd_path}")
    label, marker = select_region(
        args, image, xyz, intrinsic, transform, idx, rgb_path, pcd_path
    )
    clean = cloud.select_by_index(finite.tolist())
    o3d.utility.random.seed(42)
    plane, inliers = clean.segment_plane(
        distance_threshold=PLANE_THRESHOLD, ransac_n=3, num_iterations=3000
    )
    # Open3D refits the plane after selecting the consensus set.
    candidates = finite[np.asarray(inliers, dtype=int)]
    residual = np.abs(xyz[candidates] @ plane[:3] + plane[3]) / np.linalg.norm(plane[:3])
    top = candidates[residual <= PLANE_THRESHOLD]
    selected, uv, distances = nearest_top_points(
        xyz, top, transform, intrinsic, image.shape, marker
    )
    center = xyz[selected].mean(axis=0)
    print(f"Top plane: {len(top)}/{len(finite)} points | plane: {plane}")
    print(f"{label} pixel: {marker} | center in fine_fuse (m): {center}")
    print(f"Pixel distances (min/median/max): {np.percentile(distances, [0, 50, 100])}")
    if distances[-1] > 10:
        print("WARNING: 15th point >10 px away. Check projection and plane before using center.")
    result = dict(defect_label=label, corner_pixel_xy=marker.tolist(),
                  defect_roi_center_world_m=center.tolist(), coordinate_frame="fine_fuse",
                  nearest_k=K, nearest_pixel_distances_px=distances.tolist(),
                  nearest_indices=selected.tolist(), nearest_xyz_m=xyz[selected].tolist(),
                  nearest_uv=uv.tolist(), plane_model=plane.tolist(), top_count=len(top),
                  ransac_threshold_m=PLANE_THRESHOLD, pcd_path=str(pcd_path),
                  rgb_path=str(rgb_path), camera_from_fuse=transform.tolist())
    output = fine / "fine_defect_center_result.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for pt in np.rint(uv).astype(int):
        cv2.circle(image, tuple(pt), 2, (0, 165, 255), -1)
    cv2.drawMarker(image, tuple(np.rint(marker).astype(int)), (0, 0, 255),
                   cv2.MARKER_TILTED_CROSS, 16, 2)
    if not cv2.imwrite(str(fine / "fine_defect_center_projection.png"), image):
        raise IOError("Cannot save projection image")

    # Publish the completion input only after all required stages succeed.
    target = fine / "fine_defect_center_result.npz"
    tmp = target.with_suffix(".tmp.npz")
    with np.load(fine / "fine_point_result.npz") as source:
        coarse_center = source["defect_roi_center_world_m"].reshape(3)
    np.savez_compressed(
        tmp, **result, top_plane_indices=top, coarse_defect_center_world_m=coarse_center,
        selected_label=label, center_pixel=marker, target_index=idx,
    )
    tmp.replace(target)
    print("Saved:", target)


if __name__ == "__main__":
    main()
