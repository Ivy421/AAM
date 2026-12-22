"""Print the Piper pose and joint angles for a plate point in the base frame."""

from pathlib import Path
import os
import sys


PLATE_CENTER_BASE_MM = ( -231.807, 162.245, 240.243 )  # Replace with measured xb, yb, zb.
STANDOFF_MM = 0.0  # Positive puts the end origin above the plate center.


def main():
    import numpy as np
    from scipy.optimize import least_squares

    root = Path(os.environ.get("AAM_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(root))
    from Piper.endpose_reachability_safe import (
        DEFAULT_EE_FRAME,
        frame_pose,
        get_safe_bounds,
        load_arm_model,
    )

    target_mm = np.array(PLATE_CENTER_BASE_MM) + [0, 0, STANDOFF_MM]
    target_m = target_mm / 1000.0
    end_z = np.array([0.0, 0.0, -1.0])
    model = load_arm_model()
    data = model.createData()
    frame_id = model.getFrameId(DEFAULT_EE_FRAME)
    lower, upper = get_safe_bounds(model)

    def residual(q):
        pose = frame_pose(model, data, q, frame_id)
        return np.r_[(pose.translation - target_m) / 0.1, pose.rotation[:, 2] - end_z]

    rng = np.random.default_rng(1)
    seeds = [(lower + upper) / 2, *rng.uniform(lower, upper, size=(16, model.nq))]
    for seed in seeds:
        q = least_squares(residual, seed, bounds=(lower, upper), max_nfev=500).x
        pose = frame_pose(model, data, q, frame_id)
        position_error_mm = np.linalg.norm(pose.translation - target_m) * 1000.0
        axis_error = np.linalg.norm(pose.rotation[:, 2] - end_z)
        if position_error_mm <= 0.1 and axis_error <= 0.001:
            break
    else:
        raise SystemExit("IK failed to reach the plate target with end +Z down.")

    # In xyz Euler angles, roll=180 and pitch=0 give end +Z = base -Z at any yaw.
    yaw_deg = np.degrees(np.arctan2(pose.rotation[1, 0], pose.rotation[0, 0]))
    endpose = [*target_mm, 180.0, 0.0, yaw_deg]
    print("Endpose [X, Y, Z, roll, pitch, yaw] (mm, deg):", [round(float(v), 4) for v in endpose])
    print("Joint degrees [J1, J2, J3, J4, J5, J6]:", np.degrees(q).round(4).tolist())


if __name__ == "__main__":
    main()
