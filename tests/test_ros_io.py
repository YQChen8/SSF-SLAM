"""CPU tests of the SSF-SLAM data path using synthetic point clouds."""

from collections import namedtuple
from importlib.util import find_spec
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from ActiveSceneFlow import ros_io


class TestPublisher(unittest.TestCase):
    def setUp(self):
        field = namedtuple("PointField", "name offset datatype count")
        field.FLOAT32 = 7
        self.rospy = MagicMock()
        self.rospy.Time.now.return_value = 42
        self.rospy.is_shutdown.return_value = False
        self.publishers = {}

        def publisher(topic, message_type, queue_size):
            self.publishers[topic] = MagicMock()
            return self.publishers[topic]

        self.rospy.Publisher.side_effect = publisher
        messages = SimpleNamespace(PointCloud2=lambda: SimpleNamespace(header=SimpleNamespace()),
                                   PointField=field)
        modules = patch.dict(sys.modules, {
            "rospy": self.rospy, "sensor_msgs.msg": messages,
            "std_msgs.msg": SimpleNamespace(Float64MultiArray=SimpleNamespace),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def test_pointcloud_field_offsets_match_packed_bytes(self):
        xyz = np.array([[1., 2., 3.], [4., 5., 6.]])
        for intensity in (False, True):
            msg = ros_io.cloud_message(xyz, intensity)
            self.assertEqual(msg.header.frame_id, "livox_frame")
            self.assertEqual(msg.header.stamp, 42)
            self.assertEqual(msg.point_step, 16 if intensity else 12)
            self.assertEqual(len(msg.data), msg.height * msg.row_step)
            self.assertEqual(msg.fields[-1].offset + 4, msg.point_step)
            values = np.frombuffer(msg.data, dtype="<f4").reshape(2, -1)
            np.testing.assert_array_equal(values[:, :3], xyz)
            if intensity:
                np.testing.assert_array_equal(values[:, 3], 0)

    @unittest.skipUnless(find_spec("pyquaternion"), "Ground-truth node needs pyquaternion")
    def test_ground_truth_publisher_uses_background_only(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [str(scripts), *sys.path]):
            root = Path(tmp)
            self.rospy.get_param.return_value = tmp
            points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [9., 9., 9.]])
            for index in (2, 1):
                flow = np.tile([index, 0., 0.], (len(points), 1))
                flow[-1] = [100., 100., 100.]
                np.savez(root / f"{index}.npz", pos1=points, gt=flow, s_fg_mask=[0, 0, 0, 0, 1])
            (root / "other.txt").write_text("skip this file")
            runpy.run_path(str(scripts / "PointCloudOdometry.py"), run_name="__main__")
            self.rospy.Rate.assert_called_once_with(10)
            self.assertEqual(self.publishers["velodyne_points"].publish.call_count, 2)
            messages = self.publishers["frame_odom1"].publish.call_args_list
            self.assertEqual(len(messages), 2)
            for index, call in enumerate(messages, 1):
                pose = call.args[0].data
                np.testing.assert_allclose(pose[:6], [-index, 0., 0., 0., 0., 0.], atol=1e-8)
                self.assertAlmostEqual(abs(pose[6]), 1.)


class TestTransforms(unittest.TestCase):
    def test_known_rigid_transform(self):
        points = np.random.RandomState(8).normal(size=(20, 3))
        expected = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rotated = points @ expected.T + [1., 2., 3.]
        rotation, translation = ros_io.solve_rt(points, rotated)
        np.testing.assert_allclose(rotation, expected, atol=1e-12)
        np.testing.assert_allclose(translation, [[1.], [2.], [3.]], atol=1e-12)

    def test_reflection_still_returns_a_proper_rotation(self):
        points = np.random.RandomState(9).normal(size=(20, 3))
        mirrored = points * [-1., 1., 1.]
        rotation, translation = ros_io.solve_rt(points, mirrored)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        fitted = points @ rotation.T + translation.T
        np.testing.assert_allclose(fitted.mean(axis=0), mirrored.mean(axis=0), atol=1e-12)

    @unittest.skipUnless(find_spec("pyquaternion"), "Publisher needs pyquaternion")
    def test_float32_cloud_can_be_published_as_a_quaternion(self):
        from pyquaternion import Quaternion

        points = np.random.RandomState(1).normal(size=(160, 3)).astype(np.float32)
        displacement = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        rotation, translation = ros_io.solve_rt(points, points + displacement)
        self.assertAlmostEqual(abs(Quaternion(matrix=rotation).w), 1., places=6)
        np.testing.assert_allclose(translation.ravel(), displacement, atol=1e-6)


@unittest.skipUnless(find_spec("torch"), "ActiveSceneFlow tests need PyTorch on CPU")
class TestPredictedInputs(unittest.TestCase):
    def test_masked_sampling_and_optional_batch_masks(self):
        from ActiveSceneFlow.utils.datasets.carla import Batch, CARLA3D

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "record" / "rm_road" / "SF" / "00"
            folder.mkdir(parents=True)
            points = np.arange(8300 * 3, dtype=np.float32).reshape(-1, 3)
            mask = np.arange(8300) < 200
            np.savez(folder / "0000.npz", pos1=points, pos2=points, gt=points,
                     ego_flow=points, s_fg_mask=mask, t_fg_mask=mask)
            (root / "unrelated").mkdir()
            (folder / "other.txt").write_text("skip this file")
            for return_masks in (False, True):
                dataset = CARLA3D(root, 8192, "test", use_fg_inds=return_masks)
                single = CARLA3D(folder, 8192, "test", multi_file=False)
                self.assertEqual(list(dataset.filenames), list(single.filenames))
                batch = Batch([dataset[0]])
                self.assertEqual(batch["sequence"][0].shape, (1, 8192, 3))
                self.assertEqual("mask" in batch.data, return_masks)
                self.assertEqual(batch["ground_truth"][1].shape, (1, 8192, 3))
            np.savez(folder / "0000.npz", pos1=points, pos2=points, gt=points, ego_flow=points)
            with self.assertRaisesRegex(ValueError, "s_fg_mask and t_fg_mask"):
                single[0]

    def test_strict_checkpoint_loading_with_or_without_dataparallel_prefix(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(2, 1)
            state = {"weight": torch.ones((1, 2)), "bias": torch.ones(1)}
            path = Path(tmp) / "model.best.t7"
            torch.save(state, path)
            ros_io.load_tflow(model, tmp)
            self.assertTrue(torch.equal(model.weight, state["weight"]))
            wrapped = {"module." + k: v + 2 for k, v in state.items()}
            torch.save({"state_dict": wrapped}, path)
            ros_io.load_tflow(model, path)
            self.assertTrue(torch.equal(model.bias, wrapped["module.bias"]))
            torch.save({"weight": state["weight"]}, path)
            with self.assertRaisesRegex(RuntimeError, "bias"):
                ros_io.load_tflow(model, path)


class TestDependencies(unittest.TestCase):
    def test_missing_custom_operator_has_a_specific_diagnostic(self):
        with patch.dict(sys.modules, {"lib": SimpleNamespace(pointnet2_utils=SimpleNamespace())}):
            with self.assertRaisesRegex(ImportError, "lib.pointnet2_utils.knn"):
                ros_io.require_pointnet2()

    def test_prepare_experiment_does_not_delete_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(model_dir=tmp, exp_name="run", eval=False, rm_history=True)
            run = Path(tmp) / args.exp_name
            run.mkdir()
            previous = run / "previous.txt"
            previous.write_text("old experiment")
            with self.assertRaises(FileExistsError):
                ros_io.prepare_experiment(args, "TFlowV3_Occlussion.py")
            self.assertEqual(previous.read_text(), "old experiment")
