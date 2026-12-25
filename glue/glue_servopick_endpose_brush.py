"""Estimate the AprilTag pose and Piper grasp pose for the glue brush."""

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glue import glue_servopick_endpose as base


BRUSH_GRASP_POINT_TAG_MM = np.array([-50, 0, -35], dtype=float)
BRUSH_TAG_FAMILY = "tag36h11"
BRUSH_TAG_X_FROM_DETECTED_AXIS = "+y"

DEFAULT_OUTPUT_NAME = "glue_brush_pick_endpose.json"


def main():
    args = base.parse_args()
    args.tag_family = BRUSH_TAG_FAMILY
    args.needle_axis = BRUSH_TAG_X_FROM_DETECTED_AXIS
    if args.run_dir and args.output is None:
        args.output = args.run_dir.expanduser().resolve() / "pickplace" / DEFAULT_OUTPUT_NAME
    base.main(args, grasp_point_tag_mm=BRUSH_GRASP_POINT_TAG_MM, optional_prepick=True)


if __name__ == "__main__":
    main()
