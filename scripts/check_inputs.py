#!/usr/bin/env python3
"""Inspect the first frame and local dependencies without starting ROS or CUDA."""

import argparse
from importlib.machinery import PathFinder
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from ActiveSceneFlow.ros_io import DEFAULT_MODEL, frame_files, model_file


def pointnet_available():
    """Find the nested module without executing lib/__init__.py."""
    flow_root = Path(__file__).resolve().parent / "ActiveSceneFlow"
    spec = PathFinder.find_spec("lib", [str(flow_root), *sys.path])
    if spec is None or not spec.submodule_search_locations:
        return False
    return PathFinder.find_spec("lib.pointnet2_utils", spec.submodule_search_locations) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="same directory as DATASET_PATH")
    parser.add_argument("--predicted", action="store_true", help="check ActiveSceneFlow inputs")
    parser.add_argument("--single-sequence", action="store_true",
                        help="for predicted flow with MULTI_FILE:=false")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--result-path", type=Path, help="a new TUM output filename")
    args = parser.parse_args()
    errors = []
    try:
        files = frame_files(args.dataset, args.predicted and not args.single_sequence)
        first = files[0]
        print(f"Found {len(files)} frames. Inspecting archive keys in {first}")
        required = {"pos1", "gt", "s_fg_mask"}
        if args.predicted:
            required.update({"pos2", "ego_flow", "t_fg_mask"})
        with ZipFile(first) as archive:
            keys = {name[:-4] for name in archive.namelist() if name.endswith(".npy")}
        if args.predicted and "pre_ego_flow" in keys:
            required.add("pre_gt")
        if required - keys:
            errors.append("Missing frame keys: " + ", ".join(sorted(required - keys)))
    except (BadZipFile, OSError, ValueError) as exc:
        errors.append(str(exc))

    modules = ["numpy", "pyquaternion", "rospy", "sensor_msgs", "std_msgs"]
    if args.predicted:
        modules.extend(["torch", "scipy", "sklearn", "torch_scatter", "einops", "tensorboardX", "tqdm"])
        if not pointnet_available():
            errors.append("Missing lib.pointnet2_utils. Add its parent project to PYTHONPATH.")
        try:
            model_file(args.model_path)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        errors.append("Missing Python modules: " + ", ".join(missing))

    if args.result_path is not None:
        path = args.result_path.expanduser()
        if os.path.lexists(path):
            errors.append(f"RESULT_PATH already exists: {path}")
        elif not path.parent.is_dir() or not os.access(path.parent, os.W_OK | os.X_OK):
            errors.append(f"RESULT_PATH needs a writable parent directory: {path.parent}")
    for error in errors:
        print("ERROR: " + error, file=sys.stderr)
    if errors:
        return 1
    print("Inputs and modules found. Array contents, model compatibility and ROS were not tested.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
