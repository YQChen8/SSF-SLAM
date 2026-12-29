# SSF-SLAM

**Semantic Scene Flow-Based SLAM for Dynamic Traffic Scenes**

Yinqi Chen, Meiying Zhang, Rui Ma, Qi Hao

[Experiment](figures/experiment.gif) &nbsp; · &nbsp; [ROS launch files](launch) &nbsp; · &nbsp; [Odometry](src/lidarOdometry.cpp) &nbsp; · &nbsp; [Mapping](src/mapOptmization.cpp)

A passing car can move between LiDAR scans even when the sensor stays still. SSF-SLAM uses semantic scene flow to separate that motion from the stationary background, then uses the remaining points to estimate the vehicle pose and build a local map.

<p align="center">
  <img src="figures/introduction.png" width="560" alt="Overview of semantic scene flow and mapping in dynamic traffic">
</p>

## Choose the input

The two ROS launch files use different data readers. The distinction matters when setting `DATASET_PATH`.

| Mode | Launch file | Input directory |
| --- | --- | --- |
| Ground-truth flow and masks | [run_Seg.launch](launch/run_Seg.launch) | One sequence containing ordered `.npz` files |
| Predicted flow with ActiveSceneFlow | [run_noSeg_ActiveSceneFlow.launch](launch/run_noSeg_ActiveSceneFlow.launch) | Parent of the recording folders when `multi_file = True` |

For the CARLA scene flow data, see [SUScape](https://suscape.net/datasets/sceneflow) and [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA). A typical layout is shown below.

```text
train/
└── record2023_0410_1057/
    └── rm_road/SF/00/
        ├── 000000.npz
        └── 000001.npz
```

[PointCloudOdometry.py](scripts/PointCloudOdometry.py) reads `pos1`, `gt` and `s_fg_mask` from each file. The [ActiveSceneFlow loader](scripts/ActiveSceneFlow/utils/datasets/carla.py) reads paired point clouds, ego motion and scene flow. For the segmentation inputs, include both `s_fg_mask` and `t_fg_mask`.

## Build the ROS package

Use a ROS 1 catkin workspace with RViz. The [build configuration](CMakeLists.txt) uses PCL, OpenCV, Ceres, Boost, GTSAM, Eigen and TBB. See [package.xml](package.xml) for the ROS dependencies.

Source your ROS 1 installation, then build the `sloam` package in a workspace. Skip the clone step if you already have the package in `src/`.

```bash
WS="$HOME/ssf_slam_ws"
mkdir -p "$WS/src"
cd "$WS/src"
git clone https://github.com/YQChen8/SSF-SLAM.git
cd "$WS"
catkin_make
source devel/setup.bash
rospack find sloam
```

**Python nodes.** The two reader scripts start with machine-specific Python paths. Point their first lines to local interpreters that can import `rospy`, the ROS message packages, NumPy and `pyquaternion`. Make sure the scripts are executable.

**Predicted flow.** Set up the CUDA and PointNet++ dependencies for [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA). Its [utilities](scripts/ActiveSceneFlow/utils/soflow.py) import `lib.pointnet2_utils`. The original experiments used GPU-enabled PyTorch 1.9.0, while the historical [dependency list](requirement.txt) pins 1.1.0. Resolve the PyTorch, torchvision and CUDA versions together before installing the remaining packages.

## Run a sequence

In the sourced workspace, set the path to your recordings. Use a fresh results directory for each run because the [mapping node](src/mapOptmization.cpp) appends poses to `RESULT_PATH`.

```bash
RECORDS=/absolute/path/to/carla_scene_flow/train
SEQUENCE="$RECORDS/record2023_0410_1057/rm_road/SF/00"
RESULTS=$(mktemp -d "$WS/results.XXXXXXXX")
```

### Ground-truth input

Point `SEQUENCE` at a single folder of frame files. The reader sorts every entry by name, so keep unrelated files out of that folder.

```bash
roslaunch sloam run_Seg.launch \
  DATASET_PATH:="$SEQUENCE" RESULT_PATH:="$RESULTS/seg.tum"
```

### ActiveSceneFlow input

Stop the first launch before starting another. In [main_sju_occ_ros.py](scripts/ActiveSceneFlow/main_sju_occ_ros.py), set the `--model_path` default to the directory containing `model.best.t7`. The repository includes a [checkpoint directory](scripts/ActiveSceneFlow/pretrained_model). You can also pass the directory as a node argument in your local launch file.

With the default `multi_file = True`, the loader looks under `<recording>/rm_road/SF/<sequence>/` for each recording in `RECORDS`. For a single sequence, set `multi_file = False` in the [loader](scripts/ActiveSceneFlow/utils/datasets/carla.py) and pass `SEQUENCE` instead.

```bash
roslaunch sloam run_noSeg_ActiveSceneFlow.launch \
  DATASET_PATH:="$RECORDS" RESULT_PATH:="$RESULTS/asf.tum"
```

## Inspect the trajectory

Each output row contains a timestamp, three translation values and a quaternion in `qx qy qz qw` order. Plot a trajectory directly with [evo](https://github.com/MichaelGrupp/evo/wiki/evo_traj).

```bash
evo_traj tum "$RESULTS/seg.tum" -p
```

For runs already converted to KITTI format, the original comparison uses the segmentation run as its reference. Compare runs from the same sequence.

```bash
evo_traj kitti 00_Seg.kitti 00_onlyPC.kitti 00_SF.kitti 00_SSF.kitti --ref=00_Seg.kitti -p
```

![SSF-SLAM experiment showing the vehicle trajectory and local point cloud map](figures/experiment.gif)

## Acknowledgements

This project builds on [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA), [S-LOAM](https://github.com/haocaichao/S-LOAM), [evo](https://github.com/MichaelGrupp/evo) and [PointNet++](https://github.com/charlesq34/pointnet2).
