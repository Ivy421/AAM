#!/usr/bin/env python3
"""Contour-curvature candidate generation + Qwen MLLM defect-region selection.

Uses the same CLI inputs, project-relative paths, Qwen inference entry point,
and legacy output filenames as Depression_corner_mode_mapping.py.
"""
import os
import sys
import json
import re
import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

PROJECT_ROOT = Path(os.getenv("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.append(str(PROJECT_ROOT))

from AI_models.qwen import qwen3_inference

TEXT_PROMPT = "a defective object with a local edge defect"


def transform_points(points, T):
    """Same coordinate-transform convention as Depression_corner_mode_mapping.py."""
    points = np.asarray(points, dtype=np.float64)
    return points @ np.asarray(T, dtype=np.float64)[:3, :3].T + np.asarray(T)[:3, 3]


def project_points_to_image(points_3d, K, cbT=None):
    """Reuse original pinhole projection; return pixels, valid, camera XYZ."""
    camera_points = transform_points(points_3d, cbT) if cbT is not None else np.asarray(points_3d)
    depth = camera_points[:, 2]
    valid = np.isfinite(camera_points).all(axis=1) & (depth > 1e-6)
    pixels = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = K['fx'] * camera_points[valid, 0] / depth[valid] + K['ppx']
    pixels[valid, 1] = K['fy'] * camera_points[valid, 1] / depth[valid] + K['ppy']
    return pixels, valid, camera_points


def keep_largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.zeros_like(mask)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def fill_holes(mask):
    """Fill true enclosed holes using border-connected background.

    Padding ensures seed (0,0) is background even when the object touches
    the image boundary.
    """
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    h, w = padded.shape
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    filled = cv2.bitwise_or(padded, cv2.bitwise_not(flood))
    return filled[1:-1, 1:-1]


def build_visible_mask_from_projected_pcd(points, K, cbT, shape,
                                          dilation=5, closing=9, closing_iters=2):
    h, w = shape[:2]
    pixels, valid, camera_points = project_points_to_image(points, K, cbT)
    original_idx = np.flatnonzero(valid)
    uv = np.rint(pixels[valid]).astype(np.int32)
    z = camera_points[valid, 2]
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < w) &
              (uv[:, 1] >= 0) & (uv[:, 1] < h))
    uv, z, original_idx = uv[inside], z[inside], original_idx[inside]
    if len(uv) == 0:
        raise RuntimeError('No projected points fall inside the selected RGB image.')

    # Vectorized nearest-point z-buffer: stable ascending depth order.
    linear = uv[:, 1].astype(np.int64) * w + uv[:, 0]
    order = np.lexsort((z, linear))
    linear_sorted = linear[order]
    first = np.r_[True, np.diff(linear_sorted) != 0]
    kept = order[first]
    depth_img = np.full(h * w, np.inf, np.float32)
    point_index_img = np.full(h * w, -1, np.int32)
    depth_img[linear[kept]] = z[kept]
    point_index_img[linear[kept]] = original_idx[kept]
    depth_img = depth_img.reshape(h, w)
    point_index_img = point_index_img.reshape(h, w)

    mask = np.where(np.isfinite(depth_img), 255, 0).astype(np.uint8)
    if dilation > 1:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)))
    if closing > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing, closing))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=closing_iters)
    mask = keep_largest_component(fill_holes(mask))
    if np.count_nonzero(mask) < 30:
        raise RuntimeError('Projected mask is too small; check point cloud frame and camera transform.')
    return mask, depth_img, point_index_img


def extract_external_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError('Could not extract a closed outer silhouette.')
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    if len(contour) < 20:
        raise RuntimeError('Not enough contour points for curvature analysis.')
    return contour


def resample_contour_by_arclength(contour, step_px=3.0):
    pts = np.asarray(contour, dtype=np.float64)
    closed = np.vstack([pts, pts[0]])
    ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(ds)]
    total = cumulative[-1]
    if total < step_px * 12:
        return pts
    positions = np.arange(0, total, step_px)
    x = np.interp(positions, cumulative, closed[:, 0])
    y = np.interp(positions, cumulative, closed[:, 1])
    return np.column_stack((x, y))


def smooth_closed_contour(contour, window=5):
    """Circular moving-average smoothing; do not over-smooth small chips."""
    pts = np.asarray(contour, dtype=np.float64)
    window = max(1, min(int(window) | 1, (len(pts) // 2) * 2 - 1))
    half = window // 2
    return np.mean(np.stack([np.roll(pts, k, axis=0) for k in range(-half, half + 1)]), axis=0)


def robust_normalize(x):
    lo, hi = np.percentile(x, [5, 95])
    return np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo + 1e-8 else np.zeros_like(x)


def compute_contour_anomaly_scores(contour, k=4, local_window=9):
    """Turning angle and its local fluctuation; proposals, not defect proof."""
    p = np.asarray(contour, dtype=np.float64)
    n = len(p)
    k = max(1, min(k, (n - 1) // 3))
    before = p - np.roll(p, k, axis=0)
    after = np.roll(p, -k, axis=0) - p
    before /= np.maximum(np.linalg.norm(before, axis=1, keepdims=True), 1e-9)
    after /= np.maximum(np.linalg.norm(after, axis=1, keepdims=True), 1e-9)
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    dot = np.sum(before * after, axis=1)
    curvature = np.abs(np.arctan2(cross, dot))
    radius = max(1, local_window // 2)
    neighborhood = np.stack([np.roll(curvature, j) for j in range(-radius, radius + 1)])
    fluctuation = neighborhood.std(axis=0)
    # Weighted toward local complexity, but isolated sharp corners can still appear.
    score = .45 * robust_normalize(curvature) + .55 * robust_normalize(fluctuation)
    return curvature, fluctuation, score


def circular_runs_from_mask(flags):
    flags = np.asarray(flags, dtype=bool)
    n = len(flags)
    if not np.any(flags):
        return []
    if np.all(flags):
        return [np.arange(n)]
    # Begin immediately after a False index: wraparound components merge correctly.
    start = (int(np.flatnonzero(~flags)[0]) + 1) % n
    order = (start + np.arange(n)) % n
    shifted = flags[order]
    boundary = np.diff(np.r_[False, shifted, False].astype(np.int8))
    starts = np.flatnonzero(boundary == 1)
    ends = np.flatnonzero(boundary == -1)
    return [order[a:b] for a, b in zip(starts, ends)]


def merge_contour_regions(contour, score, regions, threshold_px):
    """Join adjacent runs along the closed polyline, retaining the best rank."""
    if not np.isfinite(threshold_px) or threshold_px < 0:
        raise ValueError("merge distance must be finite and non-negative")
    n = len(contour)
    mask = np.zeros(n, dtype=bool)
    ranks = np.full(n, len(regions), dtype=int)
    for rank, region in enumerate(regions):
        mask[region['indices']] = True
        ranks[region['indices']] = rank

    # Each gap includes both endpoint edges, including the last-to-first seam.
    edges = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1)
    if len(regions) > 1 and threshold_px > 0:
        gaps = circular_runs_from_mask(~mask)
        lengths = [float(edges[np.r_[gap[0] - 1, gap]].sum()) for gap in gaps]
        # Leave one cut so a chain of merges never closes onto itself.
        longest = int(np.argmax(lengths))
        for i, (gap, length) in enumerate(zip(gaps, lengths)):
            if i != longest and length < threshold_px:
                mask[gap] = True

    merged = []
    for ids in circular_runs_from_mask(mask):
        members = np.unique(ranks[ids])
        members = members[members < len(regions)]
        best = int(members[0])
        xy = contour[ids]
        arc = np.r_[0., np.cumsum(edges[ids[:-1]])]
        center = [float(np.interp(arc[-1] / 2, arc, coord)) for coord in xy.T]
        merged.append({
            'region_id': f'R{best + 1}',
            'source_region_ids': [f'R{r + 1}' for r in members],
            'indices': ids.tolist(),
            'center_pixel': center,
            'bbox': np.r_[xy.min(axis=0), xy.max(axis=0)].tolist(),
            'mean_score': float(score[ids].mean()),
            'max_score': float(score[ids].max()),
            'segment_length_points': len(ids),
            'arc_length_px': float(arc[-1]),
            'region_score': regions[best]['region_score'],
        })
    return sorted(merged, key=lambda region: int(region['region_id'][1:]))


def detect_contour_anomaly_segments(contour, score, max_regions=5,
                                    percentile=85, min_points=3, merge_gap=2,
                                    merge_arc_px=30.0):
    flags = score >= np.percentile(score, percentile)
    # Close small gaps along the circular contour, without making assumptions
    # about an ideal rectangle or perspective.
    if merge_gap > 0:
        for _ in range(merge_gap):
            flags = flags | (np.roll(flags, 1) & np.roll(flags, -1))
    regions = []
    for ids in circular_runs_from_mask(flags):
        if len(ids) < min_points:
            continue
        mean = float(score[ids].mean())
        peak = float(score[ids].max())
        region_score = .55 * mean + .45 * peak + .05 * min(len(ids), 15) / 15
        regions.append({
            'indices': ids.astype(int).tolist(),
            'region_score': region_score,
        })
    regions.sort(key=lambda x: x['region_score'], reverse=True)
    return merge_contour_regions(contour, score, regions, merge_arc_px)[:max_regions]


def assign_support_points(regions, contour, index_img, radius=6):
    h, w = index_img.shape
    for region in regions:
        samples = contour[np.asarray(region['indices'], dtype=int)]
        collected = []
        for pt in samples:
            x, y = np.rint(pt).astype(int)
            x0, x1 = max(0, x - radius), min(w, x + radius + 1)
            y0, y1 = max(0, y - radius), min(h, y + radius + 1)
            if x0 < x1 and y0 < y1:
                values = index_img[y0:y1, x0:x1]
                collected.extend(values[values >= 0].tolist())
        region['support_point_indices'] = sorted(set(collected))


def draw_regions_on_image(raw, contour, regions, scale=1.2, border=120):
    img = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, border, border, border, border,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    transform = lambda xy: np.rint(np.asarray(xy) * scale + border).astype(np.int32)
    cv2.polylines(img, [transform(contour).reshape(-1, 1, 2)], True, (0, 210, 240), 2)
    colors = [(0, 0, 230), (230, 70, 0), (0, 140, 255), (10, 145, 10), (200, 0, 170)]
    h, w = img.shape[:2]
    for i, reg in enumerate(regions):
        color = colors[i % len(colors)]
        poly = transform(contour[np.asarray(reg['indices'], dtype=int)])
        if len(poly) >= 2:
            cv2.polylines(img, [poly.reshape(-1, 1, 2)], False, color, 5)
        center = transform(reg['center_pixel'])
        cv2.circle(img, tuple(center), 8, color, -1)
        cv2.circle(img, tuple(center), 11, (255, 255, 255), 2)
        label = reg['region_id']
        font, font_scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.05, 3
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thick)
        tx = int(np.clip(center[0] + 18, 4, max(4, w - tw - 8)))
        ty = int(np.clip(center[1] - 18, th + 8, max(th + 8, h - baseline - 4)))
        cv2.rectangle(img, (tx - 5, ty - th - 5), (tx + tw + 5, ty + baseline + 5), (255, 255, 255), -1)
        cv2.rectangle(img, (tx - 5, ty - th - 5), (tx + tw + 5, ty + baseline + 5), color, 2)
        cv2.putText(img, label, (tx, ty), font, font_scale, color, thick, cv2.LINE_AA)
    return img


def load_rgb_sequence_index(frame_dir):
    with open(frame_dir / 'coarse_png_sequence.json', encoding='utf-8') as f:
        sequence = json.load(f)
    with open(frame_dir / 'coarse_icp_result.json', encoding='utf-8') as f:
        target_index = int(json.load(f)['target_index'])
    item = sequence[target_index]
    if isinstance(item, dict):
        item = item.get('png', item.get('name', item.get('filename')))
    if not isinstance(item, str):
        raise ValueError('Unsupported entry in coarse_png_sequence.json')
    filename = item if Path(item).suffix else item + '.png'
    return target_index, frame_dir / filename



def build_defect_region_prompt(source_image_path, labeled_image_path,
                               object_name, candidate_ids):
    labels = ", ".join(candidate_ids)
    text_prompt = (
        f"The first image shows {object_name}. The second image marks "
        f"automatically generated contour-anomaly candidate regions: {labels}. "
        "Select the candidate label closest to the actual damaged or chipped "
        "edge region. Distinguish damage from normal object boundaries and "
        "ordinary geometric corners. Return only one label exactly as shown "
        "(for example, R1). Do not provide explanations."
    )
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": text_prompt},
            {"type": "image", "image": source_image_path},
            {"type": "image", "image": labeled_image_path},
        ],
    }]


def parse_region_label(model_output, candidate_ids):
    if model_output is None:
        raise ValueError("Qwen returned an empty response.")
    text = str(model_output).strip().upper()
    allowed = {str(x).upper() for x in candidate_ids}

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("label", "region_id", "candidate"):
                value = str(data.get(key, "")).strip().upper()
                if value in allowed:
                    return value
    except Exception:
        pass

    matches = re.findall(r"(?<![A-Z0-9])R\d+(?![A-Z0-9])", text)
    for label in reversed(matches):
        if label in allowed:
            return label

    raise ValueError(
        f"Cannot parse a valid R-label from Qwen response: {model_output!r}; "
        f"available candidates: {sorted(allowed)}"
    )


def configure_automation_paths(args):
    # Same path convention and CLI overrides as Depression_corner_mode_mapping.py.
    if args.run_dir:
        run_dir = Path(args.run_dir)
        frame_dir = run_dir / "construction" / "coarse_scan"
        camera_config = run_dir / "camera_config.npy"
    else:
        frame_dir = Path(args.coarse_scan_dir) if args.coarse_scan_dir else (
            PROJECT_ROOT / "construction" / "data" / "coarse_scan"
        )
        camera_config = Path(args.camera_config) if args.camera_config else (
            PROJECT_ROOT / "config" / "calibration" / "right_camera" / "camera_config.npy"
        )

    if args.coarse_scan_dir:
        frame_dir = Path(args.coarse_scan_dir)
    if args.camera_config:
        camera_config = Path(args.camera_config)

    frame_dir.mkdir(parents=True, exist_ok=True)
    return frame_dir, camera_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--coarse-scan-dir", type=Path, default=None)
    parser.add_argument("--camera-config", type=Path, default=None)
    parser.add_argument("--text-prompt", default=None)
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

    frame_dir, camera_config = configure_automation_paths(args)
    object_prompt = args.text_prompt or TEXT_PROMPT

    # Same input files and target-frame selection as the legacy script.
    idx, rgb_path = load_rgb_sequence_index(frame_dir)
    raw = cv2.imread(str(rgb_path))
    if raw is None:
        raise FileNotFoundError(f"Cannot load RGB image: {rgb_path}")

    pcd_path = frame_dir / "coarse_fuse.pcd"
    points = np.asarray(o3d.io.read_point_cloud(str(pcd_path)).points)
    if len(points) == 0:
        raise RuntimeError(f"No points found in {pcd_path}")
    if not camera_config.exists():
        raise FileNotFoundError(f"Camera config not found: {camera_config}")

    intrinsic = np.load(str(camera_config), allow_pickle=True).item()["color_intrinsic"]
    frame_data = np.load(str(frame_dir / "coarse_point_result.npz"), allow_pickle=True)
    bcT = frame_data["bcT_collection"][idx]
    cbT = np.linalg.inv(bcT)

    # Stage 1: project cloud, extract silhouette, and detect contour anomalies.
    mask, depth_img, point_idx = build_visible_mask_from_projected_pcd(
        points, intrinsic, cbT, raw.shape,
        dilation=args.mask_dilation, closing=args.mask_closing
    )
    contour_raw = extract_external_contour(mask)
    contour = resample_contour_by_arclength(contour_raw, args.resample_step)
    contour = smooth_closed_contour(contour, args.smooth_window)
    curvature, fluctuation, score = compute_contour_anomaly_scores(
        contour, args.curvature_k
    )
    regions = detect_contour_anomaly_segments(
        contour, score, args.max_regions,
        args.score_percentile, args.min_segment_points, merge_arc_px=args.merge_arc_px
    )
    assign_support_points(regions, contour, point_idx)
    if not regions:
        raise RuntimeError(
            "No contour candidates generated. Check projected mask or adjust "
            "--score-percentile / --min-segment-points."
        )

    # Stage 2: write labeled image to the same filename expected by old automation.
    labeled_path = frame_dir / "label_corner.png"
    labeled = draw_regions_on_image(raw, contour, regions)
    if not cv2.imwrite(str(labeled_path), labeled):
        raise IOError(f"Failed to save labeled image: {labeled_path}")

    # Diagnostic images from the contour-based method.
    cv2.imwrite(str(frame_dir / "contour_region_mask_debug.png"), mask)
    debug = raw.copy()
    for xy, value in zip(contour, score):
        px = tuple(np.rint(xy).astype(int))
        cv2.circle(debug, px, 2, (0, int(255 * (1 - value)), int(255 * value)), -1)
    cv2.imwrite(str(frame_dir / "contour_region_score_debug.png"), debug)

    candidate_ids = [region["region_id"] for region in regions]

    # Keep the legacy mapping filename; R1/R2/... are the mapping keys.
    mapping = {region["region_id"]: region for region in regions}
    mapping["_metadata"] = {
        "target_index": idx,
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
    print(f"Saved mapping: {mapping_path}")

    # Stage 3: same Qwen function/model and two-image message interface as legacy.
    messages = build_defect_region_prompt(
        str(rgb_path), str(labeled_path), object_prompt, candidate_ids
    )
    raw_response = qwen3_inference(messages, model_name="qwen3.7-plus")
    selected_region = parse_region_label(raw_response, candidate_ids)
    selected_data = mapping[selected_region]

    # Preserve legacy keys for callers that read label/corner_mode.
    # corner_mode is now an R-label compatibility alias, not a geometric UV mode.
    result = {
        "raw_response": str(raw_response),
        "label": selected_region,
        "corner_mode": selected_region,
        "region_id": selected_region,
        "target_index": idx,
        "center_pixel": selected_data["center_pixel"],
        "bbox": selected_data["bbox"],
        "support_point_indices": selected_data.get("support_point_indices", []),
    }
    inference_result_path = frame_dir / "corner_mapping_result.json"
    with open(inference_result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Qwen raw response:", raw_response)
    print("Selected defect region:", selected_region)
    print("Saved inference result:", inference_result_path)
    print("Finished: contour-adaptive candidate generation + Qwen selection.")


if __name__ == "__main__":
    main()

