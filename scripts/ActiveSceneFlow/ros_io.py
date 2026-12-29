"""Inputs shared by the SSF-SLAM ROS publishers.

Keep heavyweight imports local so a preflight can run without ROS or CUDA.
"""

from collections.abc import Mapping
from pathlib import Path


DEFAULT_MODEL = Path(__file__).resolve().parent / "pretrained_model" / "model.best.t7"


def frame_files(directory, multi_file=False):
    """Return sorted CARLA frame paths for either supported directory layout."""
    if not directory:
        raise ValueError("Provide DATASET_PATH for the selected recording or sequence")
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"DATASET_PATH is not a directory: {root}")
    patterns = ("*/rm_road/SF/*/*.npz", "*/rm_road/SF/*.npz") if multi_file else ("*.npz",)
    paths = sorted(str(p) for pattern in patterns for p in root.glob(pattern) if p.is_file())
    if not paths:
        layout = "recordings under */rm_road/SF/" if multi_file else "a single sequence"
        raise FileNotFoundError(f"No .npz frames found in {root}. Expected {layout}.")
    return paths


def model_file(path):
    """Accept the original directory argument or a checkpoint filename."""
    if not path:
        raise ValueError("Set MODEL_PATH or --model_path to a TFlow checkpoint")
    path = Path(path).expanduser()
    if path.is_dir():
        path /= "model.best.t7"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty TFlow checkpoint: {path}")
    return path


def read_checkpoint(path):
    """Read state dictionaries on CPU, including with the original PyTorch 1.9 API."""
    from inspect import signature
    import torch

    options = {"map_location": "cpu"}
    if "weights_only" in signature(torch.load).parameters:
        options["weights_only"] = True
    return torch.load(str(path), **options)


def load_tflow(net, path):
    """Load a complete state dict on the selected device, with or without DataParallel."""
    import torch

    state = read_checkpoint(model_file(path))
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Expected a TFlow state dictionary in {path}")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model = net.module if isinstance(net, torch.nn.DataParallel) else net
    model.load_state_dict(state, strict=True)


def require_pointnet2():
    """Give an actionable error before the TFlow imports use the custom operators."""
    try:
        from lib import pointnet2_utils
    except (ImportError, OSError) as exc:
        raise ImportError(
            "ActiveSceneFlow needs lib.pointnet2_utils and its compiled extension. "
            "Add the directory containing lib/ to PYTHONPATH."
        ) from exc
    for name in ("knn", "grouping_operation", "gather_operation", "furthest_point_sample", "three_nn"):
        if not hasattr(pointnet2_utils, name):
            raise ImportError(f"ActiveSceneFlow needs lib.pointnet2_utils.{name}")


def solve_rt(src, dst):
    """Estimate the rigid transform from src to dst, correcting reflections."""
    import numpy as np

    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or not len(src):
        raise ValueError("Expected matching, non-empty N x 3 point arrays")
    src_mean = src.mean(axis=0, keepdims=True)
    dst_mean = dst.mean(axis=0, keepdims=True)
    covariance = (src - src_mean).T @ (dst - dst_mean)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[2, :] *= -1
        rotation = vt.T @ u.T
    # A float32 SVD can miss the orthogonality tolerance used by pyquaternion.
    # Repeat the same fit at higher precision only for those scans.
    if rotation.dtype == np.float32 and not np.allclose(
            rotation @ rotation.T, np.eye(3), rtol=1e-5, atol=1e-8):
        return solve_rt(src.astype(np.float64), dst.astype(np.float64))
    translation = -rotation @ src_mean.T + dst_mean.T
    return rotation, translation


def cloud_message(points, intensity=False):
    """Pack XYZ data and, where advertised, a zero intensity channel."""
    import numpy as np
    import rospy
    from sensor_msgs.msg import PointCloud2, PointField

    xyz = np.asarray(points, dtype="<f4")
    if xyz.ndim not in (2, 3) or xyz.shape[-1] != 3:
        raise ValueError(f"Expected three XYZ coordinates per point, got {xyz.shape}")
    fields = ("x", "y", "z")
    if intensity:
        fields += ("intensity",)
        zeros = np.zeros((*xyz.shape[:-1], 1), dtype="<f4")
        xyz = np.concatenate((xyz, zeros), axis=-1)
    msg = PointCloud2()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = "livox_frame"
    msg.height = xyz.shape[1] if xyz.ndim == 3 else 1
    msg.width = xyz.shape[0]
    msg.fields = [PointField(name, 4 * index, PointField.FLOAT32, 1)
                  for index, name in enumerate(fields)]
    msg.is_bigendian = False
    msg.point_step = 4 * len(fields)
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = False
    msg.data = xyz.tobytes()
    return msg


def prepare_experiment(args, model_source):
    """Preserve opt-in training backups without deleting an existing experiment."""
    if args.eval or not args.rm_history:
        return

    from shutil import copyfile

    folder = Path(args.model_dir) / args.exp_name
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "models").mkdir()
    root = Path(__file__).resolve().parent
    sources = ("main.py", model_source, "utils/utils.py", "utils/soflow.py",
               "utils/hnfflow.py", "SetCover.py", "HPR.py")
    for source in sources:
        filename = args.model + ".py" if source == model_source else Path(source).name
        copyfile(root / source, folder / (filename + ".backup"))
