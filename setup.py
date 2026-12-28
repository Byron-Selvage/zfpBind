"""
Build the zfpBind extension.

``pyproject.toml`` holds all package metadata. This file tells
setuptools how to build ``zfpbind._core``.

The zfp C library (git submodule in ``extern/zfp``, at zfp commit ``f55520c``)
is compiled directly into the extension along with the Cython bindings, so
zfpBind has no runtime dependency on a system zfp installation.
"""

import sys
from glob import glob

from Cython.Build import cythonize
from setuptools import Extension, setup

ZFP = "extern/zfp"

zfp_sources = sorted(glob(f"{ZFP}/src/*.c"))
if not zfp_sources:
    sys.exit(
        f"zfp sources not found in {ZFP}. If you cloned the repository, run "
        "'git submodule update --init' (or clone with --recursive)."
    )

extension = Extension(
    "zfpbind._core",
    sources=["zfpbind/_core.pyx", *zfp_sources],
    include_dirs=[f"{ZFP}/include", "zfpbind"],
    depends=[
        "zfpbind/_zfparray.hpp",
        "zfpbind/_zfpstream.hpp",
        "zfpbind/_zfp.pxd",
    ],
    libraries=[] if sys.platform == "win32" else ["m"],
    language="c++",
)

setup(ext_modules=cythonize([extension], language_level=3))
