# SSF-SLAM

**Odometry and mapping code for [SSF-PAN](https://github.com/YQChen8/SSF-PAN), Section V-A**

Contributors to the SSF-SLAM implementation

Yinqi Chen, Meiying Zhang, Rui Ma, Qi Hao

[SSF-PAN · IEEE RA-L 2025](https://doi.org/10.1109/LRA.2025.3619749) &nbsp; · &nbsp; [SLAM experiments](https://arxiv.org/html/2501.16754v1#S5.SS1) &nbsp; · &nbsp; [Experiment](figures/experiment.gif) &nbsp; · &nbsp; [ROS launch files](launch) &nbsp; · &nbsp; [Odometry](src/lidarOdometry.cpp) &nbsp; · &nbsp; [Mapping](src/mapOptmization.cpp)

This repository contains the ROS implementation for the odometry experiments in **SSF-PAN**. A passing car can move between LiDAR scans even when the sensor stays still. SSF-SLAM uses semantic scene flow to separate that motion from the stationary background, then uses the remaining points to estimate the vehicle pose and build a local map.

> **Licenses vary by component.** The [root license](LICENSE) is BSD-3-Clause. The training utilities include GPLv3 and LGPLv3 code. [Review third-party code and model notices](THIRD_PARTY.md).

<p align="center">
  <img src="figures/introduction.png" width="560" alt="Overview of semantic scene flow and mapping in dynamic traffic">
</p>

## Where this fits in SSF-PAN

[Section V-A of SSF-PAN](https://arxiv.org/html/2501.16754v1#S5.SS1) compares odometry with different ways of filtering moving objects. Figure 6 plots the resulting trajectories. In the diagram below, follow the static points into the odometry branch. Visit the [main SSF-PAN repository](https://github.com/YQChen8/SSF-PAN) for the full paper, citation and CARLA navigation setup.

[![Static points support mapping while moving points feed planning, as illustrated in SSF-PAN Figure 2](figures/ssf-pan-system.png)](https://arxiv.org/html/2501.16754v1)

*System diagram from Figure 2 of the [SSF-PAN preprint](https://arxiv.org/abs/2501.16754). The study appears in IEEE Robotics and Automation Letters, vol. 10, no. 11, pp. 12173–12180, 2025.*

## Choose the input

The two ROS launch files use different data readers. The distinction matters when setting `DATASET_PATH`.

| Mode | Launch file | Input directory |
| --- | --- | --- |
| Ground-truth flow and masks | [run_Seg.launch](launch/run_Seg.launch) | One sequence containing ordered `.npz` files |
| Predicted flow with ActiveSceneFlow | [run_noSeg_ActiveSceneFlow.launch](launch/run_noSeg_ActiveSceneFlow.launch) | Parent of the recording folders, or a single sequence with `MULTI_FILE:=false` |

For the CARLA scene flow data, see [SUScape](https://suscape.net/datasets/sceneflow) and [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA). A typical layout is shown below.

```text
train/
└── record2023_0410_1057/
    └── rm_road/SF/00/
        ├── 000000.npz
        └── 000001.npz
```

[PointCloudOdometry.py](scripts/PointCloudOdometry.py) reads `pos1`, `gt` and `s_fg_mask` from each file. The [ActiveSceneFlow loader](scripts/ActiveSceneFlow/utils/datasets/carla.py) reads `pos1`, `pos2`, `ego_flow` and `gt`. Its default sampler also needs `s_fg_mask` and `t_fg_mask`, even when the predicted-flow publisher uses Gaussian mixture clustering to select the background. The default sample size is 8,192 points per scan.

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

### Python environment

The publishers use `python3` from your `PATH`. In the sourced ROS environment, use an interpreter that can import `rospy`, `sensor_msgs` and `std_msgs`. Install NumPy and `pyquaternion` for the ground-truth reader.

```bash
python3 -m pip install numpy pyquaternion
```

Predicted flow also uses a CUDA-enabled PyTorch build, SciPy, scikit-learn, TensorBoardX, tqdm, einops and a compatible `torch_scatter` build. Match PyTorch to the CUDA extensions. The historical [dependency list](requirement.txt) pins PyTorch 1.1.0, while the original experiments used 1.9.0.

The [ActiveSceneFlow utilities](scripts/ActiveSceneFlow/utils/soflow.py) need the external `lib.pointnet2_utils` package and its compiled operators, including `knn` and `grouping_operation`. This extension is absent from the checkout. With a compatible [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA) environment, expose the directory containing `lib/` before launching predicted flow.

```bash
POINTNET2_ROOT=/absolute/path/to/project/containing/lib
export PYTHONPATH="$POINTNET2_ROOT:${PYTHONPATH:-}"
```

## Run a sequence

Set the paths in the terminal where you sourced the catkin workspace. The [mapping node](src/mapOptmization.cpp) creates a new TUM file for each launch. It refuses to overwrite or append to an existing file. If you omit `RESULT_PATH`, roslaunch generates a unique filename under `$HOME/.ros/`. The parent directory must already exist.

```bash
PACKAGE=$(rospack find sloam)
RECORDS=/absolute/path/to/carla_scene_flow/train
SEQUENCE="$RECORDS/record2023_0410_1057/rm_road/SF/00"
RESULTS=$(mktemp -d "$WS/results.XXXXXXXX")
```

The optional [preflight](scripts/check_inputs.py) checks sorted frame paths, the first archive's keys, module discovery and the requested output path. For predicted flow it also checks the TFlow file. It does not start ROS, execute the neural network or write outputs.

### Ground-truth input

Point `SEQUENCE` at one directory containing ordered `.npz` frames.

```bash
python3 "$PACKAGE/scripts/check_inputs.py" "$SEQUENCE" --result-path "$RESULTS/seg.tum"
roslaunch sloam run_Seg.launch \
  DATASET_PATH:="$SEQUENCE" RESULT_PATH:="$RESULTS/seg.tum"
```

### ActiveSceneFlow input

Stop the previous launch before starting another. By default, [the publisher](scripts/ActiveSceneFlow/main_sju_occ_ros.py) uses the [bundled TFlow checkpoint](scripts/ActiveSceneFlow/pretrained_model) and searches `<recording>/rm_road/SF/<sequence>/` under `RECORDS`. To use a different trusted checkpoint, pass a filename or the directory containing `model.best.t7` with `MODEL_PATH` and supply the same value to the preflight with `--model-path`.

```bash
python3 "$PACKAGE/scripts/check_inputs.py" "$RECORDS" --predicted --result-path "$RESULTS/asf.tum"
roslaunch sloam run_noSeg_ActiveSceneFlow.launch \
  DATASET_PATH:="$RECORDS" RESULT_PATH:="$RESULTS/asf.tum"
```

For a direct comparison with the same ground-truth sequence, select one sequence explicitly.

```bash
python3 "$PACKAGE/scripts/check_inputs.py" "$SEQUENCE" --predicted --single-sequence
roslaunch sloam run_noSeg_ActiveSceneFlow.launch \
  MULTI_FILE:=false DATASET_PATH:="$SEQUENCE" RESULT_PATH:="$RESULTS/asf-single.tum"
```

The other launch files preserve experimental variants. The two ActiveSceneFlow segmentation variants need their own `MODEL_PATH`. The PointNet segmentation variant also needs its separate classifier project and weights under `POINTNET_SEG_ROOT`. The BiFlow variant references an external publisher.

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

## Offline tests

Run the tests from the package root with NumPy and a C++11 compiler. Install PyTorch and `pyquaternion` to include the predicted-input and ground-truth publisher tests. The tests use temporary files and synthetic data.

```bash
cd "$PACKAGE"
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest discover -s tests -v
```

## Earlier training scripts

The ROS walkthrough above uses the dataset publishers. The older ActiveSceneFlow training scripts expect `--dataset_path` and their own dataset splits. The two `main_sju_occ` scripts keep existing experiment folders intact and refuse to start a fresh run over an existing folder when `--rm_history=True`. Pick a new experiment name for each fresh run. The classification prototypes use earlier sample layouts and are outside the ROS walkthrough.

## Acknowledgements

This project builds on [ActiveSceneFlow](https://github.com/SJWang2015/ActiveSceneFlow_CARLA), [S-LOAM](https://github.com/haocaichao/S-LOAM), [evo](https://github.com/MichaelGrupp/evo) and [PointNet++](https://github.com/charlesq34/pointnet2).
