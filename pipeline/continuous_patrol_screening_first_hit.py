"""Continuous screening worker for the AAM patrol coordinator."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from AI_models.gemini import create_two_stage_screener
from camera.continuous_capture import capture_samples


def append_json(path, data):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")


def process_rough_batch(samples, screen, out_dir, save_frames):
    records = {}
    for sample in samples:
        save_frames(out_dir / "frames", sample.stem, sample.color, sample.depth)
        record = {
            "frame_id": sample.frame_id,
            "rgb_path": f"frames/{sample.stem}.png",
            "depth_path": f"frames/{sample.stem}.npy",
            "camera_timestamp_ms": sample.camera_timestamp_ms,
            "host_received_ns": sample.host_received_ns,
        }
        if not (out_dir / record["rgb_path"]).is_file():
            raise OSError(f"Could not save {record['rgb_path']}")
        records[sample.frame_id] = record
        append_json(out_dir / "frames.jsonl", record)

    start = time.monotonic()
    row = {"frame_ids": list(records)}
    result = None
    try:
        hit = screen(samples)
        if hit is not None and hit["frame_id"] not in records:
            raise ValueError(f"Gemini returned an unknown frame_id: {hit['frame_id']}")
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
    else:
        row.update(status="ok", candidate_count=int(hit is not None))
        if hit is not None:
            candidate = {**records[hit["frame_id"]], **hit}
            append_json(out_dir / "detections.jsonl", candidate)
            selected = next(s for s in samples if s.frame_id == hit["frame_id"])
            result = selected, candidate
    row["inference_seconds"] = round(time.monotonic() - start, 3)
    append_json(out_dir / "batches.jsonl", row)
    print(f"Rough batch {row['frame_ids']}: {row['status']} ({row['inference_seconds']} s)", flush=True)
    return result


def screen_until_hit(samples, screen, out_dir, save_frames, batch_size):
    def skip(sample, reason):
        append_json(out_dir / "skipped_frames.jsonl", {
            "frame_id": sample.frame_id,
            "host_received_ns": sample.host_received_ns,
            "reason": reason,
        })

    pending = deque(maxlen=batch_size)
    future = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for sample in samples:
                if future is not None and future.done():
                    if future.result() is not None:
                        skip(sample, "discarded_after_first_hit")
                        break
                    future = None
                if len(pending) == batch_size:
                    skip(pending[0], "replaced_by_newer_frame")
                pending.append(sample)
                if future is None and len(pending) == batch_size:
                    future = worker.submit(
                        process_rough_batch, list(pending), screen, out_dir, save_frames,
                    )
                    pending.clear()
        finally:
            samples.close()

        hit = future.result() if future is not None else None
        if hit is not None:
            for sample in pending:
                skip(sample, "discarded_after_first_hit")
            return hit
        if pending:
            return process_rough_batch(list(pending), screen, out_dir, save_frames)
    return None


def refine_first_hit(hit, refine, out_dir):
    sample, candidate = hit
    path = out_dir / "segmentation_prompts.json"
    temporary = path.with_suffix(".tmp")
    print(f"Rough screening stopped. Generating SAM3 prompts for frame {sample.frame_id}.", flush=True)
    try:
        prompts = refine(sample, candidate)
        result = {"status": "ok", "frame_id": sample.frame_id, **prompts}
    except Exception as exc:
        result = {
            "status": "error", "frame_id": sample.frame_id,
            "error": f"{type(exc).__name__}: {exc}",
        }
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    if result["status"] == "error":
        raise RuntimeError(result["error"])
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL"))
    parser.add_argument("--prompt", type=Path, default=ROOT / "config/prompt/continuous_rough.json")
    parser.add_argument("--refine-prompt", type=Path, default=ROOT / "config/prompt/continuous_refine.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()
    if not args.model or not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        parser.error("Set a Gemini model and API key.")
    if (
        not all(math.isfinite(x) for x in (args.duration, args.sample_interval, args.timeout))
        or args.duration < 0 or min(args.sample_interval, args.timeout, args.batch_size) <= 0
    ):
        parser.error("Invalid duration, sampling interval, timeout or batch size.")

    from camera.camera_functions import save_frames

    client, screen, refine = create_two_stage_screener(args)
    try:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "detections.jsonl").touch()
        samples = capture_samples(args.out_dir, args.sample_interval, args.duration)
        hit = screen_until_hit(samples, screen, args.out_dir, save_frames, args.batch_size)
        if hit is not None:
            refine_first_hit(hit, refine, args.out_dir)
    finally:
        client.close()


if __name__ == "__main__":
    main()
