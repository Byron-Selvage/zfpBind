"""
zfpBind: Python bindings for the zfp compressed number format.

zfpBind exposes two parts of `zfp <https://github.com/LLNL/zfp>`_, with all
compression done by zfp's C/C++ code:

* :func:`~zfpbind.stream.compress` / :func:`~zfpbind.stream.decompress`:
  whole-array compression in any zfp mode, using standard zfp streams.
* :class:`~zfpbind.array.ZfpArray`: zfp's fixed-rate compressed arrays, with
  NumPy-style random access reads and writes.

The :mod:`zfpbind.translation` module converts between NumPy arrays and zfp.
"""

from importlib.metadata import PackageNotFoundError, version

from zfpbind._core import ZFP_VERSION
from zfpbind.array import ZfpArray
from zfpbind.modes import MODES, resolve_mode
from zfpbind.stream import StreamInfo, compress, decompress, stream_info

try:
    __version__ = version("zfpBind")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

__all__ = [
    "MODES",
    "ZFP_VERSION",
    "StreamInfo",
    "ZfpArray",
    "compress",
    "decompress",
    "resolve_mode",
    "stream_info",
]
