"""Check pip CUDA selection without invoking a compiler or setuptools setup."""
from pathlib import Path
import os
import runpy
import tempfile
import unittest
from unittest.mock import patch

from setuptools import Distribution


with patch('setuptools.setup'):
    build = runpy.run_path(str(Path(__file__).with_name('setup.py')))


class CudaBuildTest(unittest.TestCase):
    def test_auto_detects_nvcc(self):
        with patch.dict(os.environ, {}, clear=True), patch('shutil.which', return_value='/cuda/bin/nvcc'):
            self.assertEqual(build['cuda_build_setting'](), 'ON')

    def test_auto_without_compiler_is_cpu(self):
        with patch.dict(os.environ, {}, clear=True), patch('shutil.which', return_value=None):
            self.assertEqual(build['cuda_build_setting'](), 'OFF')

    def test_explicit_compiler_enables_cuda(self):
        with patch.dict(os.environ, {'CUDACXX': '/custom/nvcc'}, clear=True), patch('shutil.which', return_value=None):
            self.assertEqual(build['cuda_build_setting'](), 'ON')

    def test_explicit_setting_overrides_detection(self):
        for setting, compiler in [('ON', None), ('OFF', '/cuda/bin/nvcc')]:
            with self.subTest(setting=setting), patch.dict(os.environ, {'STACKING_CORE_ENABLE_CUDA': setting.lower()}, clear=True), patch('shutil.which', return_value=compiler):
                self.assertEqual(build['cuda_build_setting'](), setting)

    def test_invalid_setting_is_not_silently_cpu(self):
        with patch.dict(os.environ, {'STACKING_CORE_ENABLE_CUDA': 'typo'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'AUTO, ON, or OFF'):
                build['cuda_build_setting']()

    def test_configure_always_passes_setting_including_when_reusing_build_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            command = build['CMakeBuild'](Distribution())
            command.initialize_options()
            command.build_temp = directory
            command.build_lib = directory
            extension = build['CMakeExtension']('stacking_core._native')
            for setting in ('ON', 'OFF'):
                with patch.dict(os.environ, {'STACKING_CORE_ENABLE_CUDA': setting}), patch('subprocess.run') as run:
                    command.build_extension(extension)
                    configure = run.call_args_list[0].args[0]
                    self.assertIn(f'-DSTACKING_CORE_ENABLE_CUDA={setting}', configure)
                    self.assertEqual(run.call_count, 2)


if __name__ == '__main__':
    unittest.main()
