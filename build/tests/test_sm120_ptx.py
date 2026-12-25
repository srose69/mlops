"""CPU-only build-selection regressions; never compiles or claims CUDA execution.

Run: python -m unittest discover -s build/tests -v
Optional real-header dry runs:
  MLOPS_TEST_NVFP4EFFMA_DIR=/path/to/nvfp4effma python -m unittest discover -s build/tests -v
The nvcc executable below is explicitly a version-query fixture: it refuses compilation.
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
spec = importlib.util.spec_from_file_location("mlops_test_torch_ext", ROOT / "build" / "torch_ext.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
ENV = ("EXPERIMENTAL_SM120_PTX", "MLOPS_ARCHS", "TORCH_CUDA_ARCH_LIST")


class ArchitectureTests(unittest.TestCase):
    def select(self, devices=(), env=None, version=(12, 1), fp8=True):
        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(is_available=lambda: bool(devices), device_count=lambda: len(devices),
                                          get_device_capability=lambda i: devices[i])
        clean = {k: v for k, v in os.environ.items() if k not in ENV}
        clean.update(env or {})
        with patch.dict(os.environ, clean, clear=True), patch.dict(sys.modules, {"torch": fake}), \
                patch.object(helper, "nvcc_version", return_value=version), contextlib.redirect_stderr(io.StringIO()):
            return helper.target_archs("unit-test", "/unused", sm89_fp8=fp8)

    def test_default_unchanged(self):
        self.assertEqual(self.select(devices=((6, 1), (8, 9))), [61, 89])
        self.assertEqual(self.select(), helper.SUPPORTED)
        self.assertEqual(self.select(env={"MLOPS_ARCHS": "61 89"}), [61, 89])
        self.assertEqual(self.select(env={"TORCH_CUDA_ARCH_LIST": "6.1;8.9+PTX"}), [61, 89])

    def test_default_sm120_rejected(self):
        with self.assertRaises(SystemExit):
            self.select(devices=((12, 0),))
        self.assertEqual(self.select(devices=((8, 0), (12, 0))), [80])

    def test_only_exact_opt_in_value(self):
        for value in ("0", "true", "yes", ""):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.select(devices=((12, 0),), env={"EXPERIMENTAL_SM120_PTX": value})

    def test_opt_in_always_single_89(self):
        for devices in ((), ((12, 0),), ((8, 0), (12, 0))):
            for architecture_env in ({}, {"MLOPS_ARCHS": "120"}, {"TORCH_CUDA_ARCH_LIST": "12.0"},
                                     {"MLOPS_ARCHS": "61 89"}):
                with self.subTest(devices=devices, env=architecture_env):
                    env = dict(architecture_env, EXPERIMENTAL_SM120_PTX="1")
                    self.assertEqual(self.select(devices=devices, env=env), [89])

    def test_toolkit_minimum(self):
        for v in ((11, 8), (12, 0), (0, 0)):
            with self.subTest(version=v), self.assertRaisesRegex(SystemExit, "requires nvcc 12.1"):
                self.select(env={"EXPERIMENTAL_SM120_PTX": "1"}, version=v)
        for v in ((12, 1), (12, 8), (13, 0)):
            self.assertEqual(self.select(env={"EXPERIMENTAL_SM120_PTX": "1"}, version=v), [89])
        self.assertEqual(self.select(env={"MLOPS_ARCHS": "61 89"}, version=(12, 0)), [61])


class ExtensionRelinkTests(unittest.TestCase):
    def test_archive_is_tracked_for_relink(self):
        class StubBuildExtension:
            def run(self):
                self.called_super = True

        torch = types.ModuleType("torch")
        utils = types.ModuleType("torch.utils")
        cpp = types.ModuleType("torch.utils.cpp_extension")
        cpp.CUDA_HOME, cpp.BuildExtension = "/unused-cuda", StubBuildExtension
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "torch": torch, "torch.utils": utils, "torch.utils.cpp_extension": cpp}), \
                patch.dict(os.environ, {"MLOPS_OBJDIR": tmp}), \
                patch.object(helper.subprocess, "check_call") as make, \
                contextlib.redirect_stderr(io.StringIO()):
            builder = helper.make_build("unit-test", "/package", "mlops_optimizers", [89],
                                        {"NVFP4EFFMA_DIR": "/dependency", "E5M2EFFMA_DIR": None})()
            ext = types.SimpleNamespace(extra_objects=[], depends=None)
            builder.extensions, builder.build_temp = [ext], tmp
            builder.run()
            archive = str(Path(tmp) / "libmlops_optimizers.a")
            self.assertEqual(ext.extra_objects, [archive])
            self.assertEqual(ext.depends, [archive])
            self.assertTrue(builder.called_super)
            self.assertIn("ARCHS=89", make.call_args.args[0])
            self.assertIn("NVFP4EFFMA_DIR=/dependency", make.call_args.args[0])
            self.assertFalse(any(x.startswith("E5M2EFFMA_DIR=") for x in make.call_args.args[0]))


class MakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.nvcc = self.directory / "nvcc-version-fixture"
        self.nvcc_command = "sh " + str(self.nvcc)  # also works on noexec /tmp
        self.set_version("12.1")
        self.env = {k: v for k, v in os.environ.items() if k not in ENV and k != "MAKEFLAGS"}

    def set_version(self, version):
        self.nvcc.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then\n'
                             f"  printf '%s\\n' 'Cuda compilation tools, release {version}, V{version}.0'\n"
                             'else\n  printf "%s\\n" "TEST FIXTURE REFUSES COMPILATION" >&2; exit 77\nfi\n')
        self.nvcc.chmod(0o755)

    def run_make(self, cwd, *args, ok=True):
        result = subprocess.run(["make", "--no-print-directory", f"NVCC={self.nvcc_command}", "JOBS=1",
                                 "NVFP4EFFMA_DIR=", "E5M2EFFMA_DIR=", *args],
                                cwd=cwd, env=self.env, text=True, capture_output=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_native_and_all_packages_have_ptx(self):
        nv_headers = os.environ.get("MLOPS_TEST_NVFP4EFFMA_DIR")
        packages = ["attention", "vocab", "positional"]
        if nv_headers:
            self.assertTrue((Path(nv_headers) / "src" / "nvfp4effma.cuh").is_file())
            packages += ["optimizers", "norm"]
        for pkg in packages:
            with self.subTest(package=pkg):
                deps = [f"NVFP4EFFMA_DIR={nv_headers}",
                        f"NVFP4EFFMA_LIB={nv_headers}/out/libnvfp4effma.a"] if nv_headers else []
                result = self.run_make(ROOT / pkg, "-n", "lib", "test-bin", "ARCHS=native", "TEST_ARCH=120",
                                       "EXPERIMENTAL_SM120_PTX=1", *deps)
                commands = [line for line in result.stdout.splitlines()
                            if line.startswith(self.nvcc_command + " ")]
                self.assertTrue(commands)
                for line in commands:
                    self.assertIn("-gencode arch=compute_89,code=sm_89", line)
                    self.assertIn("-gencode arch=compute_89,code=compute_89", line)
                    self.assertNotIn("-arch=sm_120", line)
                    self.assertNotIn("compute_120", line)
                    self.assertNotIn("e5m2", line.lower())

    def test_default_make_sass_and_rejection(self):
        result = self.run_make(ROOT / "positional", "-n", "lib", "test-bin", "ARCHS=89", "TEST_ARCH=89")
        commands = [line for line in result.stdout.splitlines() if line.startswith(self.nvcc_command + " ")]
        self.assertTrue(commands)
        self.assertTrue(any("code=sm_89" in line for line in commands))
        self.assertTrue(any("-arch=sm_89" in line for line in commands))
        self.assertTrue(all("code=compute_89" not in line for line in commands))
        self.run_make(ROOT / "positional", "-n", "lib", "ARCHS=120", "TEST_ARCH=120", ok=False)
        self.run_make(ROOT / "positional", "-n", "lib", "ARCHS=120", "TEST_ARCH=120",
                      "EXPERIMENTAL_SM120_PTX=0", ok=False)

    def test_make_old_toolkit_fails_explicitly(self):
        self.set_version("12.0")
        result = self.run_make(ROOT / "positional", "-n", "lib", "EXPERIMENTAL_SM120_PTX=1", ok=False)
        self.assertIn("requires nvcc 12.1", result.stderr)

    def test_stamp_mode_switch_and_no_unneeded_rebuild(self):
        # Tiny real Make execution, NOT a CUDA library: probe.o is a text fixture
        # recording flags so the rebuild/invalidation logic can run without nvcc.
        makefile = self.directory / "Makefile"
        makefile.write_text(f"MLOPS_ROOT := {ROOT}\ninclude {ROOT}/build/arch.mk\n"
                            "OBJS := probe\nOBJDIR := obj\nLIB_CONFIG_NAME := fixture\n"
                            "all: obj/probe.o\nobj/probe.o:\n"
                            "\t@mkdir -p obj\n"
                            "\t@printf '%s\\n' '$(GENCODE)' > $@\n"
                            "\t@printf '%s\\n' rebuilt >> calls.txt\n"
                            "$(eval $(call track_build_config,))\n")
        base = ("ARCHS=89", "TEST_ARCH=89")
        self.run_make(self.directory, *base)
        first = (self.directory / "obj/probe.o").stat().st_mtime_ns
        self.run_make(self.directory, *base)
        self.assertEqual((self.directory / "obj/probe.o").stat().st_mtime_ns, first)
        self.run_make(self.directory, *base, "EXPERIMENTAL_SM120_PTX=1")
        self.assertIn("code=compute_89", (self.directory / "obj/probe.o").read_text())
        self.run_make(self.directory, *base)
        self.assertNotIn("code=compute_89", (self.directory / "obj/probe.o").read_text())
        self.assertEqual((self.directory / "calls.txt").read_text().splitlines(), ["rebuilt"] * 3)


if __name__ == "__main__":
    unittest.main()
