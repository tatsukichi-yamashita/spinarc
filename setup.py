"""Builds libspinarc and bundles the default 8.28 MiB .spnx model into platform-tagged wheels (py3-none-<plat>)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

DEFAULT_MODEL_NAME = "spinarc_v1_4teacher_fusion.spnx"
cmdclass: dict[str, type] = {}


def _compile_shared_lib(root: Path, out_so: Path) -> None:
    inc = root / "include"
    src = root / "src" / "c_api.cpp"
    portable = os.environ.get("SPINARC_PORTABLE_WHEEL") == "1"
    portable_isa = os.environ.get("SPINARC_PORTABLE_ISA", "avx2").lower()
    archflags = os.environ.get("ARCHFLAGS", "").split()
    machine = platform.machine().lower()
    if "-arch" in archflags:
        if "x86_64" in archflags and "arm64" not in archflags:
            machine = "x86_64"
        elif "arm64" in archflags and "x86_64" not in archflags:
            machine = "arm64"
    is_x86_64 = machine in ("x86_64", "amd64")

    if os.name == "nt" and shutil.which("cl") and not os.environ.get("CXX"):
        flags = [
            "cl", "/nologo", "/std:c++17", "/O2", "/EHsc", "/fp:precise",
            "/DSPN_BUILDING_DLL", f"/I{inc}", str(src), "/LD", f"/Fe:{out_so}",
        ]
        if is_x86_64 and portable_isa != "baseline":
            flags.insert(6, "/arch:AVX2")
        subprocess.check_call(flags)
        return

    cxx = os.environ.get("CXX", "clang++" if platform.system() == "Darwin" else "g++")
    flags = [
        "-std=c++17", "-O3", "-ffp-contract=off", "-DSPN_BUILDING_DLL",
        "-shared", f"-I{inc}", str(src), "-o", str(out_so),
    ]
    if os.name == "nt":
        flags[4:4] = ["-static", "-static-libgcc", "-static-libstdc++"]
        flags.append("-lpthread")
    else:
        flags[4:4] = ["-fPIC", "-pthread"]
        if platform.system() == "Darwin" and archflags:
            flags[4:4] = archflags

    if not portable:
        flags.insert(2, "-march=native")
    elif is_x86_64 and portable_isa != "baseline":
        flags[2:2] = ["-mavx2", "-mfma"]

    subprocess.check_call([cxx, *flags])


class BuildWithSharedLib(build_py):
    def run(self) -> None:
        root = Path(__file__).resolve().parent
        lib_dir = Path(self.build_lib) / "spinarc" / "_lib"
        lib_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if platform.system() == "Darwin" else (".dll" if os.name == "nt" else ".so")
        _compile_shared_lib(root, lib_dir / f"libspinarc{ext}")

        if os.environ.get("SPINARC_NO_BUNDLE_MODEL") != "1":
            model_src = root / "artifacts" / DEFAULT_MODEL_NAME
            if not model_src.is_file():
                raise FileNotFoundError(f"Default bundled model missing: {model_src}")
            data_dir = Path(self.build_lib) / "spinarc" / "_data"
            data_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_src, data_dir / DEFAULT_MODEL_NAME)

        super().run()


cmdclass["build_py"] = BuildWithSharedLib

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class PlatformCtypesWheel(_bdist_wheel):
        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = PlatformCtypesWheel
except ImportError:
    pass


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(cmdclass=cmdclass, distclass=BinaryDistribution)
