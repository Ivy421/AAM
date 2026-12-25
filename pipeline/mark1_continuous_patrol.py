"""Drive Mark1 forward while continuous_patrol_screening.py checks for defects.

Start this script first with a new --run-dir. Start the camera script with
the same path through --out-dir. The two processes exchange JSONL files.
"""

import argparse
from importlib import import_module
import json
import math
from pathlib import Path
import signal
import time


def first_detection(run_dir):
    path = run_dir / "detections.jsonl"
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.endswith("\n"):
                    # Writer may still be appending the current record.
                    continue
                record = json.loads(line)
                frame_id = record.get("frame_id")
                if type(frame_id) is int and frame_id > 0:
                    return record
    except FileNotFoundError:
        pass
    return None


def capture_ready(run_dir):
    try:
        return (run_dir / "frames.jsonl").stat().st_size > 0
    except FileNotFoundError:
        return False


def run_motion(base, args, spin_once, ros_ok):
    """Return the stop reason and the first detection, when available."""
    period = 1.0 / args.rate_hz
    startup_deadline = time.monotonic() + args.startup_timeout
    try:
        while ros_ok():
            spin_once(base, timeout_sec=0.0)
            detection = first_detection(args.run_dir)
            if detection is not None:
                return "defect_detected", detection
            if base.x is not None and capture_ready(args.run_dir):
                break
            if time.monotonic() >= startup_deadline:
                raise TimeoutError(
                    "Startup timed out. Check /odom and the camera's frames.jsonl."
                )
            time.sleep(period)
        else:
            return "ros_shutdown", None

        print(f"Moving forward at {args.vx:g} m/s for up to {args.duration:g} s.", flush=True)
        deadline = time.monotonic() + args.duration
        while ros_ok():
            spin_once(base, timeout_sec=0.0)
            detection = first_detection(args.run_dir)
            if detection is not None:
                return "defect_detected", detection
            now = time.monotonic()
            if now >= deadline:
                return "duration_reached", None
            base.send_cmd(vx=args.vx, vy=0.0, wz=0.0)
            time.sleep(min(period, max(0.0, deadline - time.monotonic())))
        return "ros_shutdown", None
    finally:
        if ros_ok():
            base.stop()


def interrupt_on_sigterm(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Same path as camera --out-dir")
    parser.add_argument("--control-module", default="motion_ctrl",
                        help="Importable module defining Mark1BaseController")
    parser.add_argument("--vx", type=float, default=0.10, help="Forward speed in m/s")
    parser.add_argument("--duration", type=float, default=8.0, help="Maximum motion time in seconds")
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--startup-timeout", type=float, default=45.0)
    args = parser.parse_args()
    for value in (args.vx, args.duration, args.rate_hz, args.startup_timeout):
        if not math.isfinite(value) or value <= 0:
            parser.error("Speed, duration, rate and startup timeout must be positive and finite.")
    if args.run_dir.exists():
        parser.error("Use a new run directory and start the Mark1 script before the camera script.")

    import rclpy
    from rclpy.signals import SignalHandlerOptions

    controller = import_module(args.control_module).Mark1BaseController
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, interrupt_on_sigterm)
    base = None
    try:
        base = controller()
        print(f"Waiting for /odom and RGB-D frames in {args.run_dir.resolve()}", flush=True)
        reason, detection = run_motion(base, args, rclpy.spin_once, rclpy.ok)
    except KeyboardInterrupt:
        reason, detection = "interrupted", None
    finally:
        if base is not None:
            base.destroy_node()
        rclpy.try_shutdown()

    result = {"stop_reason": reason}
    if detection is not None:
        result.update(
            frame_id=detection["frame_id"],
            defect_text_prompt=detection.get("defect_text_prompt"),
            rgb_path=detection.get("rgb_path"),
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
