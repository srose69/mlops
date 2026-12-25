"""CPU-only tests of the EXPERIMENTAL_NATIVE_SM120 build policy; never compiles or claims CUDA execution.

Run: python -m unittest discover -s build/tests -v
The nvcc executable below is a fixture that only answers --version / --list-gpu-code and refuses compilation.
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("mlops_test_torch_ext_native", ROOT / "build" / "torch_ext.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
ENV = ("EXPERIMENTAL_SM120_PTX", "EXPERIMENTAL_NATIVE_SM120", "MLOPS_ARCHS", "TORCH_CUDA_ARCH_LIST")
CODES = {50, 75, 80, 86, 89, 90, 100, 120}


class NativeArchitectureTests(unittest.TestCase):
    def select(self, devices=(), env=None, codes=CODES):
        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(is_available=lambda: bool(devices), device_count=lambda: len(devices),
                                          get_device_capability=lambda i: devices[i])
        clean = {k: v for k, v in os.environ.items() if k not in ENV}
        clean.update(env or {})
        with patch.dict(os.environ, clean, clear=True), patch.dict(sys.modules, {"torch": fake}), \
                patch.object(helper, "nvcc_version", return_value=(13, 0)), \
                patch.object(helper, "toolkit_codes", return_value=set(codes)), contextlib.redirect_stderr(io.StringIO()):
            return helper.target_archs("unit-test", "/unused", sm89_fp8=True)

    def test_default_still_rejects_sm120(self):
        with self.assertRaises(SystemExit):
            self.select(devices=((12, 0),))

    def test_native_visible_and_listed(self):
        on = {"EXPERIMENTAL_NATIVE_SM120": "1"}
        self.assertEqual(self.select(devices=((12, 0),), env=on), [120])
        self.assertEqual(self.select(env=dict(on, MLOPS_ARCHS="89 120")), [89, 120])

    def test_native_respects_toolkit(self):
        with self.assertRaises(SystemExit):
            self.select(env={"EXPERIMENTAL_NATIVE_SM120": "1", "MLOPS_ARCHS": "120"}, codes={89, 90})

    def test_modes_are_exclusive(self):
        with self.assertRaises(SystemExit):
            self.select(env={"EXPERIMENTAL_NATIVE_SM120": "1", "EXPERIMENTAL_SM120_PTX": "1"})


class NativeRelinkTests(unittest.TestCase):
    def test_switch_is_passed_to_make(self):
        class StubBuildExtension:
            def run(self):
                pass

        torch = types.ModuleType("torch")
        utils = types.ModuleType("torch.utils")
        cpp = types.ModuleType("torch.utils.cpp_extension")
        cpp.CUDA_HOME, cpp.BuildExtension = "/unused-cuda", StubBuildExtension
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "torch": torch, "torch.utils": utils, "torch.utils.cpp_extension": cpp}), \
                patch.dict(os.environ, {"MLOPS_OBJDIR": tmp, "EXPERIMENTAL_NATIVE_SM120": "1"}), \
                patch.object(helper.subprocess, "check_call") as make, contextlib.redirect_stderr(io.StringIO()):
            builder = helper.make_build("unit-test", "/package", "mlops_optimizers", [89, 120], {"NVFP4EFFMA_DIR": "/dependency"})()
            builder.extensions, builder.build_temp = [types.SimpleNamespace(extra_objects=[], depends=None)], tmp
            builder.run()
            self.assertIn("EXPERIMENTAL_NATIVE_SM120=1", make.call_args.args[0])
            self.assertIn("ARCHS=89 120", make.call_args.args[0])


class NativeMakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.nvcc = Path(self.tmp.name) / "nvcc-fixture"
        self.write_fixture("sm_89\nsm_90\nsm_100\nsm_120\n")
        self.env = {k: v for k, v in os.environ.items() if k not in ENV and k != "MAKEFLAGS"}

    def write_fixture(self, codes):
        self.nvcc.write_text("#!/bin/sh\ncase \"$1\" in\n  --list-gpu-code) printf '%s' '" + codes + "';;\n"
                             "  --version) echo 'Cuda compilation tools, release 13.0, V13.0.0';;\n"
                             "  *) echo 'TEST FIXTURE REFUSES COMPILATION' >&2; exit 77;;\nesac\n")

    def make(self, *args, ok=True):
        result = subprocess.run(["make", "--no-print-directory", "-n", "JOBS=1", f"NVCC=sh {self.nvcc}",
                                 "NVFP4EFFMA_DIR=", "E5M2EFFMA_DIR=", *args],
                                cwd=ROOT / "positional", env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result

    def test_native_accepts_sm120(self):
        result = self.make("lib", "test-bin", "ARCHS=89 120", "TEST_ARCH=120", "EXPERIMENTAL_NATIVE_SM120=1")
        lines = [line for line in result.stdout.splitlines() if line.startswith(f"sh {self.nvcc} ")]
        self.assertTrue(lines)
        self.assertTrue(any("-gencode arch=compute_120,code=sm_120" in line for line in lines))
        self.assertTrue(any("-arch=sm_120" in line for line in lines))
        self.assertTrue(all("code=compute_" not in line for line in lines))

    def test_default_rejects_sm120(self):
        self.make("lib", "ARCHS=120", "TEST_ARCH=120", ok=False)

    def test_modes_are_exclusive(self):
        result = self.make("lib", "EXPERIMENTAL_NATIVE_SM120=1", "EXPERIMENTAL_SM120_PTX=1", ok=False)
        self.assertIn("alternatives", result.stderr)

    def test_toolkit_without_sm120(self):
        self.write_fixture("sm_89\nsm_90\n")
        self.make("lib", "ARCHS=120", "TEST_ARCH=120", "EXPERIMENTAL_NATIVE_SM120=1", ok=False)


if __name__ == "__main__":
    unittest.main()
