"""Offline launch, trajectory and read-only preflight tests."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def test_launch_inputs(self):
        for path in (ROOT / "launch").glob("*.launch"):
            with self.subTest(launch=path.name):
                tree = ET.parse(path)
                args = {arg.get("name"): arg.get("default") for arg in tree.findall("arg")}
                self.assertIn("DATASET_PATH", args)
                self.assertIsNone(args["DATASET_PATH"])
                self.assertIn("$(anon ", args["RESULT_PATH"])
                self.assertFalse(set(re.findall(r"\$\(arg (\w+)\)", path.read_text())) - set(args))
                mapper = tree.find("node[@type='mapOptmization']")
                self.assertEqual(mapper.get("required"), "true")
                self.assertIsNone(mapper.get("respawn"))
                if path.name == "run_noSeg_ActiveSceneFlow.launch":
                    self.assertEqual(args["MULTI_FILE"], "true")
                    self.assertTrue(args["MODEL_PATH"].endswith("pretrained_model/model.best.t7"))

    @unittest.skipUnless(shutil.which("c++"), "A C++11 compiler is required")
    def test_fresh_trajectory_and_tum_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "writer"
            output = Path(tmp) / "trajectory.tum"
            subprocess.run(["c++", "-std=c++11", "-I", str(ROOT / "include"),
                            str(ROOT / "tests/trajectory_writer_test.cpp"), "-o", str(exe)],
                           check=True, timeout=30)
            subprocess.run([str(exe), str(output)], check=True, timeout=10)
            self.assertEqual(output.read_text().splitlines(), [
                f"{stamp:.6f} 1.000000 2.000000 -3.000000 0.000000 0.000000 0.600000 0.800000"
                for stamp in (4.25, 5.0)
            ])

    def test_preflight_is_read_only_and_rejects_old_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            modules = folder / "modules"
            (modules / "lib").mkdir(parents=True)
            names = ("numpy", "pyquaternion", "rospy", "sensor_msgs", "std_msgs", "torch",
                     "scipy", "sklearn", "torch_scatter", "einops", "tensorboardX", "tqdm",
                     "lib/__init__", "lib/pointnet2_utils")
            for name in names:
                (modules / (name + ".py")).write_text("raise AssertionError('unexpected import')")
            with ZipFile(folder / "0000.npz", "w") as archive:
                for key in ("pos1", "pos2", "gt", "ego_flow", "s_fg_mask", "t_fg_mask"):
                    archive.writestr(key + ".npy", "placeholder")
            checkpoint = folder / "model.best.t7"
            checkpoint.write_text("placeholder")
            output = folder / "result.tum"
            command = [
                sys.executable, "-S", str(ROOT / "scripts/check_inputs.py"), tmp, "--predicted",
                "--single-sequence", "--model-path", tmp, "--result-path", str(output),
            ]
            env = dict(os.environ, PYTHONPATH=str(modules))
            env.pop("PYTHONDONTWRITEBYTECODE", None)
            before = {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
            result = subprocess.run(command, env=env, cwd=tmp, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in folder.rglob("*")})
            output.write_text("previous result")
            checkpoint.unlink()
            result = subprocess.run(command, env=env, cwd=tmp, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn("already exists", result.stderr)
            self.assertIn("TFlow checkpoint", result.stderr)
            self.assertEqual(output.read_text(), "previous result")
