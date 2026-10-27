from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

import nanobind
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parents[1]


def atomic_copy(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix="._native-", suffix=output.suffix,
        delete=False,
    ) as handle:
        staged_copy = Path(handle.name)
    try:
        shutil.copy2(source, staged_copy)
        os.replace(staged_copy, output)
    finally:
        staged_copy.unlink(missing_ok=True)


def cuda_build_setting() -> str:
    """Enable CUDA for local pip builds when a compiler is available."""
    setting = os.environ.get("STACKING_CORE_ENABLE_CUDA", "AUTO").upper()
    if setting not in {"AUTO", "ON", "OFF"}:
        raise ValueError("STACKING_CORE_ENABLE_CUDA must be AUTO, ON, or OFF")
    if setting == "AUTO":
        return "ON" if os.environ.get("CUDACXX") or shutil.which("nvcc") else "OFF"
    return setting


class CMakeExtension(Extension):
    def __init__(self, name: str) -> None:
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def copy_extensions_to_source(self) -> None:
        build_py = self.get_finalized_command("build_py")
        for extension in self.extensions:
            inplace, built = self._get_inplace_equivalent(build_py, extension)
            atomic_copy(Path(built), Path(inplace))

    def build_extension(self, extension: Extension) -> None:
        output = Path(self.get_ext_fullpath(extension.name)).resolve()
        # Editable installs give a fresh build_temp per run; a fixed directory
        # lets CMake rebuild incrementally.
        build_dir = Path(__file__).resolve().parent / "build" / "cmake"
        build_dir.mkdir(parents=True, exist_ok=True)
        staged_output = build_dir / "python" / "stacking_core"

        build_type = "Debug" if self.debug else "Release"
        configure = [
            "cmake",
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            f"-DCMAKE_BUILD_TYPE={build_type}",
            "-DBUILD_TESTING=OFF",
            "-DSTACKING_CORE_BUILD_PYTHON=ON",
            f"-DSTACKING_CORE_ENABLE_CUDA={cuda_build_setting()}",
            f"-DSTACKING_CORE_PYTHON_OUTPUT_DIR={staged_output}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nanobind.cmake_dir()}",
        ]
        subprocess.run(configure, check=True)

        build = [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "stacking-core-python",
        ]
        if not os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL"):
            build.extend(["-j", str(self.parallel or os.cpu_count())])
        subprocess.run(build, check=True)

        # A running consumer may have the old extension mmap'd. Replacing its
        # inode keeps that mapping valid while a new process gets this build.
        atomic_copy(staged_output / output.name, output)


setup(
    ext_modules=[CMakeExtension("stacking_core._native")],
    cmdclass={"build_ext": CMakeBuild},
    packages=["stacking_core"],
)
