import argparse
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

DATA_DIR = r"E:\HKUSTGZ\AAM\construction\data\completion_result\depression"
INPUT_NPZ = os.path.join(DATA_DIR, "step1", "part2_top_plane_result.npz")
OUTPUT_DIR = os.path.join(DATA_DIR, "step2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFECT_EXCLUSION_RADIUS = 0.030  # m; tune for defect size
ROBUST_LOSS = "soft_l1"
F_SCALE = 0.0015
N_ELLIPSE_SAMPLES = 1000

SHOW_VISUALIZATION = False

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Fit a primitive to the extracted edge contour.")
    parser.add_argument("--input-npz", default=None, help="Step 1 top-plane result NPZ.")
    parser.add_argument("--output-dir", default=None, help="Completion output root containing stage subdirectories.")
    return parser.parse_args(argv)


def configure_paths(args):
    global INPUT_NPZ, OUTPUT_DIR

    if args.output_dir is not None:
        INPUT_NPZ = os.path.join(
            args.output_dir, "step1", "part2_top_plane_result.npz"
        )
        OUTPUT_DIR = args.output_dir
    if args.input_npz is not None:
        INPUT_NPZ = args.input_npz
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_input():
    d = np.load(INPUT_NPZ, allow_pickle=True)
    contour = np.asarray(d["contour_uv"], float).reshape(-1, 2)
    center_world = np.asarray(d["projected_defect_center_world"], float).reshape(3)
    origin = np.asarray(d["plane_origin"], float).reshape(3)
    u = np.asarray(d["u_axis"], float).reshape(3)
    v = np.asarray(d["v_axis"], float).reshape(3)
    rel = center_world - origin
    center_uv = np.array([rel @ u, rel @ v])
    return contour, center_uv


def remove_defect_neighborhood(contour, center):
    excluded = np.linalg.norm(contour - center, axis=1) <= DEFECT_EXCLUSION_RADIUS
    fit_points = contour[~excluded]
    if len(fit_points) < 10:
        raise RuntimeError("Too few fitting points. Reduce DEFECT_EXCLUSION_RADIUS.")
    return fit_points, excluded


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def point_segment_distance(points, a, b):
    ab = b - a
    t = np.clip(((points - a) @ ab) / (ab @ ab + 1e-15), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(points - proj, axis=1)


def point_polygon_distance(points, vertices):
    ds = [
        point_segment_distance(points, vertices[i], vertices[(i + 1) % len(vertices)])
        for i in range(len(vertices))
    ]
    return np.min(np.vstack(ds), axis=0)


def rect_vertices(p):
    cx, cy, log_w, log_h, theta = p
    w, h = np.exp(log_w), np.exp(log_h)
    q = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])
    return q @ rot(theta).T + [cx, cy]


def fit_rectangle(points):
    (cx, cy), (w, h), angle = cv2.minAreaRect(points.astype(np.float32).reshape(-1, 1, 2))
    if w < h:
        w, h, angle = h, w, angle + 90
    p0 = np.array([cx, cy, np.log(max(w, 1e-6)), np.log(max(h, 1e-6)), np.deg2rad(angle)])
    fun = lambda p: point_polygon_distance(points, rect_vertices(p))
    r = least_squares(fun, p0, loss=ROBUST_LOSS, f_scale=F_SCALE, max_nfev=3000)
    return make_result("rectangle", r.x, rect_vertices(r.x), fun(r.x), 5)


def fit_triangle(points):
    hull = cv2.convexHull(points.astype(np.float32).reshape(-1, 1, 2))
    perim = cv2.arcLength(hull, True)
    init = None
    for eps in [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16]:
        approx = cv2.approxPolyDP(hull, eps * perim, True)
        if len(approx) == 3:
            init = approx[:, 0, :].astype(float)
            break
    if init is None:
        hp = hull[:, 0, :].astype(float)
        p0 = hp[np.argmax(np.linalg.norm(hp - hp.mean(axis=0), axis=1))]
        p1 = hp[np.argmax(np.linalg.norm(hp - p0, axis=1))]
        direction = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-12)
        normal = np.array([-direction[1], direction[0]])
        p2 = hp[np.argmax(np.abs((hp - p0) @ normal))]
        init = np.array([p0, p1, p2])

    def fun(flat):
        v = flat.reshape(3, 2)
        return point_polygon_distance(points, v)

    r = least_squares(fun, init.ravel(), loss=ROBUST_LOSS, f_scale=F_SCALE, max_nfev=4000)
    vertices = r.x.reshape(3, 2)
    area2 = abs(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
    if area2 < 1e-8:
        raise RuntimeError("Triangle fit degenerated.")
    return make_result("triangle", r.x, vertices, fun(r.x), 6)


def ellipse_points(p, n=N_ELLIPSE_SAMPLES):
    cx, cy, log_a, log_b, theta = p
    a, b = np.exp(log_a), np.exp(log_b)
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    q = np.column_stack([a*np.cos(t), b*np.sin(t)])
    return q @ rot(theta).T + [cx, cy]


def fit_ellipse(points):
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(points.astype(np.float32).reshape(-1, 1, 2))
    a, b = d1/2, d2/2
    if a < b:
        a, b, angle = b, a, angle + 90
    p0 = np.array([cx, cy, np.log(max(a, 1e-6)), np.log(max(b, 1e-6)), np.deg2rad(angle)])

    def fun(p):
        boundary = ellipse_points(p)
        return np.linalg.norm(points[:, None, :] - boundary[None, :, :], axis=2).min(axis=1)

    r = least_squares(fun, p0, loss=ROBUST_LOSS, f_scale=F_SCALE, max_nfev=2500)
    return make_result("ellipse", r.x, ellipse_points(r.x), fun(r.x), 5)


def make_result(name, params, vertices, residuals, k):
    n = len(residuals)
    rss = max(float(np.sum(residuals**2)), 1e-15)
    bic = n * np.log(rss / n) + k * np.log(n)
    return dict(name=name, params=np.asarray(params), vertices=np.asarray(vertices),
                residuals=np.asarray(residuals), k=k, rss=rss, bic=float(bic))


def describe(m):
    p = m["params"]
    if m["name"] == "rectangle":
        cx, cy, lw, lh, theta = p
        return dict(center_uv_m=[float(cx), float(cy)], width_m=float(np.exp(lw)),
                    height_m=float(np.exp(lh)), rotation_deg=float(np.rad2deg(theta)))
    if m["name"] == "triangle":
        return dict(vertices_uv_m=m["vertices"].tolist())
    cx, cy, la, lb, theta = p
    return dict(center_uv_m=[float(cx), float(cy)], semi_major_axis_m=float(np.exp(la)),
                semi_minor_axis_m=float(np.exp(lb)), rotation_deg=float(np.rad2deg(theta)))




def visualize_selected_primitive(contour, fit_points, excluded, defect_center, selected):
    """Show the selected primitive alone, overlaid on the observed contour."""
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(contour[:, 0], contour[:, 1], s=5, c="lightgray",
               label="Original contour", zorder=1)
    ax.scatter(contour[excluded, 0], contour[excluded, 1], s=10, c="orange",
               label="Excluded defect neighborhood", zorder=2)
    ax.scatter(fit_points[:, 0], fit_points[:, 1], s=6, c="royalblue",
               label="Fitting points", zorder=3)

    name = selected["name"]
    vertices = np.asarray(selected["vertices"], dtype=float)

    if name in ("rectangle", "triangle"):
        closed = np.vstack([vertices, vertices[0]])
        ax.plot(closed[:, 0], closed[:, 1], color="limegreen", linewidth=3,
                label=f"Selected {name}", zorder=4)
        ax.scatter(vertices[:, 0], vertices[:, 1], s=75, c="red",
                   edgecolors="black", label="Primitive vertices", zorder=5)
        for i, point in enumerate(vertices):
            ax.annotate(f"P{i + 1}", (point[0], point[1]),
                        xytext=(7, 7), textcoords="offset points",
                        fontsize=10, color="darkred", weight="bold", zorder=6)

    elif name == "ellipse":
        ax.plot(vertices[:, 0], vertices[:, 1], color="limegreen", linewidth=3,
                label="Selected ellipse", zorder=4)
        cx, cy, log_a, log_b, theta = selected["params"]
        a, b = np.exp(log_a), np.exp(log_b)
        major_dir = np.array([np.cos(theta), np.sin(theta)])
        minor_dir = np.array([-np.sin(theta), np.cos(theta)])
        center = np.array([cx, cy])
        major_ends = np.vstack([center - a * major_dir, center + a * major_dir])
        minor_ends = np.vstack([center - b * minor_dir, center + b * minor_dir])
        ax.plot(major_ends[:, 0], major_ends[:, 1], color="crimson", linewidth=2,
                label="Major axis", zorder=5)
        ax.plot(minor_ends[:, 0], minor_ends[:, 1], color="darkorange", linewidth=2,
                label="Minor axis", zorder=5)
        ax.scatter(cx, cy, s=85, c="yellow", edgecolors="black",
                   label="Ellipse center", zorder=6)
        ax.scatter(major_ends[:, 0], major_ends[:, 1], s=45, c="crimson",
                   edgecolors="black", zorder=6)
        ax.scatter(minor_ends[:, 0], minor_ends[:, 1], s=45, c="darkorange",
                   edgecolors="black", zorder=6)

    ax.scatter(defect_center[0], defect_center[1], s=110, c="magenta", marker="x",
               linewidths=2.5, label="Defect center", zorder=7)
    ax.set_title(f"Selected primitive vs. observed contour: {name}")
    ax.set_xlabel("U (m)")
    ax.set_ylabel("V (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "step2_selected_primitive_overlay.png"),
                dpi=220, bbox_inches="tight")
    return fig


def main():
    contour, defect_center = load_input()
    fit_points, excluded = remove_defect_neighborhood(contour, defect_center)

    print("========== CONTOUR EXCLUSION ==========")
    print(f"Original contour points : {len(contour)}")
    print(f"Excluded points         : {excluded.sum()}")
    print(f"Fitting points          : {len(fit_points)}")
    print(f"Exclusion radius        : {DEFECT_EXCLUSION_RADIUS*1000:.1f} mm")

    candidates = []
    for fn in [fit_rectangle, fit_triangle, fit_ellipse]:
        try:
            m = fn(fit_points)
            candidates.append(m)
            print(f'{m["name"]:10s} RSS={m["rss"]:.8e}  BIC={m["bic"]:.6f}')
        except Exception as e:
            print(f"{fn.__name__} failed: {e}")

    if not candidates:
        raise RuntimeError("All primitive fits failed.")
    selected = min(candidates, key=lambda x: x["bic"])

    print("\\n========== SELECTED PRIMITIVE ==========")
    print("Primitive:", selected["name"])
    print("BIC:", selected["bic"])
    for k, v in describe(selected).items():
        print(f"{k}: {v}")

    np.savez(
        os.path.join(OUTPUT_DIR, "step2_geometry_result.npz"),
        selected_primitive=selected["name"],
        selected_parameters=selected["params"],
        selected_vertices_uv=selected["vertices"],
        selected_bic=selected["bic"],
        selected_rss=selected["rss"],
        candidate_names=np.array([m["name"] for m in candidates]),
        candidate_bics=np.array([m["bic"] for m in candidates]),
        candidate_rss=np.array([m["rss"] for m in candidates]),
        contour_uv=contour,
        fit_contour_uv=fit_points,
        excluded_contour_uv=contour[excluded],
        defect_center_uv=defect_center,
    )

    with open(os.path.join(OUTPUT_DIR, "selected_geometry.txt"), "w", encoding="utf-8") as f:
        f.write(f"Selected primitive: {selected['name']}\\n")
        f.write(f"BIC: {selected['bic']:.8f}\\nRSS: {selected['rss']:.10e}\\n")
        for k, v in describe(selected).items():
            f.write(f"{k}: {v}\\n")
        f.write("\\nCandidate comparison:\\n")
        for m in sorted(candidates, key=lambda x: x["bic"]):
            f.write(f'{m["name"]}: BIC={m["bic"]:.8f}, RSS={m["rss"]:.10e}\\n')

    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    ax[0].scatter(contour[:, 0], contour[:, 1], s=3, c="lightgray", label="Original contour")
    ax[0].scatter(contour[excluded, 0], contour[excluded, 1], s=9, c="orange", label="Excluded neighborhood")
    ax[0].scatter(fit_points[:, 0], fit_points[:, 1], s=4, c="royalblue", label="Fitting contour")
    ax[0].scatter(*defect_center, s=90, c="red", marker="x", label="Defect center")
    ax[0].set_title("Defect-neighborhood exclusion")
    ax[0].set_xlabel("U (m)"); ax[0].set_ylabel("V (m)")
    ax[0].axis("equal"); ax[0].legend()

    ax[1].scatter(contour[:, 0], contour[:, 1], s=3, c="lightgray", label="Original contour")
    ax[1].scatter(fit_points[:, 0], fit_points[:, 1], s=4, c="royalblue", label="Fitting points")
    colors = {"rectangle": "green", "triangle": "purple", "ellipse": "darkorange"}
    for m in candidates:
        v = np.vstack([m["vertices"], m["vertices"][0]])
        chosen = m["name"] == selected["name"]
        ax[1].plot(v[:, 0], v[:, 1], color=colors[m["name"]],
                   linewidth=3 if chosen else 1.5,
                   linestyle="-" if chosen else "--",
                   label=f'{m["name"]} BIC={m["bic"]:.1f}' + (" SELECTED" if chosen else ""))
    ax[1].scatter(*defect_center, s=90, c="red", marker="x", label="Defect center")
    ax[1].set_title(f'Selected primitive: {selected["name"]}')
    ax[1].set_xlabel("U (m)"); ax[1].set_ylabel("V (m)")
    ax[1].axis("equal"); ax[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "step2_primitive_fitting.png"), dpi=200, bbox_inches="tight")

    # Additional window: selected primitive overlaid with the observed contour.
    if SHOW_VISUALIZATION:
        visualize_selected_primitive( contour, fit_points, excluded, defect_center, selected)
        plt.show()

    print(f"\\nSaved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    configure_paths(parse_args())
    main()
