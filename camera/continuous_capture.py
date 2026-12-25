"""Continuous D435i acquisition using the project's camera profile."""

from dataclasses import dataclass
import time


@dataclass
class Sample:
    frame_id: int
    camera_timestamp_ms: float
    host_received_ns: int
    color: object
    depth: object

    @property
    def stem(self):
        return f"frame_{self.frame_id:06d}"


def capture_samples(out_dir, interval, duration):
    import numpy as np
    import pyrealsense2 as rs
    from camera.camera_functions import (
        COLOR_WIDTH, COLOR_HEIGHT, DEPTH_WIDTH, DEPTH_HEIGHT,
        FPS, WARMUP_FRAMES, save_config,
    )

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
    profile = pipeline.start(config)
    try:
        sensor = profile.get_device().first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1)
        if sensor.supports(rs.option.laser_power):
            limits = sensor.get_option_range(rs.option.laser_power)
            sensor.set_option(rs.option.laser_power, limits.min + 0.8 * (limits.max - limits.min))
        color_profile = profile.get_stream(rs.stream.color)
        depth_profile = profile.get_stream(rs.stream.depth)
        save_config(
            depth_profile.as_video_stream_profile().get_intrinsics(),
            color_profile.as_video_stream_profile().get_intrinsics(),
            depth_profile.get_extrinsics_to(color_profile),
            sensor.get_depth_scale(), out_dir,
        )
        align = rs.align(rs.stream.color)
        for _ in range(WARMUP_FRAMES):
            pipeline.wait_for_frames(3000)

        start = next_sample = time.monotonic()
        frame_id = 0
        print("D435i ready for continuous patrol.", flush=True)
        while duration == 0 or time.monotonic() - start < duration:
            frames = pipeline.wait_for_frames(3000)
            received_ns = time.time_ns()
            now = time.monotonic()
            if now < next_sample or (duration and now - start >= duration):
                continue
            aligned = align.process(frames)
            color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
            if not color or not depth:
                continue
            frame_id += 1
            next_sample = now + interval
            yield Sample(
                frame_id, color.get_timestamp(), received_ns,
                np.asanyarray(color.get_data()).copy(),
                np.asanyarray(depth.get_data()).copy(),
            )
    finally:
        pipeline.stop()
