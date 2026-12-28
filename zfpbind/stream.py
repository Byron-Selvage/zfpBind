"""
Whole-array compression with zfp's stream API.

:func:`compress` produces a standard zfp stream with a full zfp header (the
same format written by the ``zfp`` command line tool and ``zfpy``), and
:func:`decompress` reads one back. Every zfp compression mode and scalar type
is supported. Streams must be decompressed as a whole. See
:class:`~zfpbind.array.ZfpArray` for random access.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zfpbind import _core
from zfpbind.modes import resolve_mode
from zfpbind.translation import (
    STREAM_DTYPES,
    as_byte_buffer,
    as_zfp_array,
    check_shape,
    zfp_strides,
)

# C-contiguous arrays of these dtypes need no translation before compression.
_FAST_DTYPES = frozenset(STREAM_DTYPES)


@dataclass(frozen=True, slots=True)
class StreamInfo:
    """
    Metadata stored in a zfp stream header.

    :ivar dtype: Data type of the compressed array.
    :vartype dtype: numpy.dtype
    :ivar shape: Shape of the compressed array.
    :vartype shape: tuple[int, ...]
    :ivar mode: Name of the zfp compression mode (see :mod:`zfpbind.modes`).
    :vartype mode: str
    :ivar params: Parameters of the mode, as stored by zfp. Passing them back
        to :func:`compress` reproduces the same compression settings.
    :vartype params: dict
    """

    dtype: np.dtype
    shape: tuple[int, ...]
    mode: str
    params: dict


def compress(
    array,
    *,
    rate: float | None = None,
    precision: int | None = None,
    tolerance: float | None = None,
    reversible: bool = False,
    minbits: int | None = None,
    maxbits: int | None = None,
    maxprec: int | None = None,
    minexp: int | None = None,
    threads: int | None = None,
) -> bytes:
    """
    Compress an array into a zfp stream.

    Exactly one compression mode must be selected; see
    :func:`~zfpbind.modes.resolve_mode` for the meaning of each parameter.

    :param array: Array-like with dtype ``int32``, ``int64``, ``float32`` or
        ``float64`` and 1 to 4 non-empty dimensions. Non-contiguous arrays are
        read in place using zfp's strided access.
    :param rate: Fixed-rate mode: compressed bits per value.
    :type rate: float or None
    :param precision: Fixed-precision mode: uncompressed bit planes to keep.
    :type precision: int or None
    :param tolerance: Fixed-accuracy mode: maximum absolute error. zfp
        ignores this for integer data.
    :type tolerance: float or None
    :param reversible: Reversible (lossless) mode.
    :type reversible: bool
    :param minbits: Expert mode: minimum bits per block.
    :type minbits: int or None
    :param maxbits: Expert mode: maximum bits per block.
    :type maxbits: int or None
    :param maxprec: Expert mode: maximum bit planes per block.
    :type maxprec: int or None
    :param minexp: Expert mode: smallest bit plane exponent to encode.
    :type minexp: int or None
    :param threads: Number of threads to compress with. ``None`` uses one
        thread per MiB of data, up to the number of CPUs available. The
        resulting stream is the same for any number of threads.
    :type threads: int or None
    :returns: The zfp stream, header included.
    :rtype: bytes
    :raises TypeError: If the dtype is not supported by zfp.
    :raises ValueError: If the shape, mode parameters or thread count are
        not supported.
    """
    mode, params = resolve_mode(
        rate=rate,
        precision=precision,
        tolerance=tolerance,
        reversible=reversible,
        minbits=minbits,
        maxbits=maxbits,
        maxprec=maxprec,
        minexp=minexp,
    )
    if (
        type(array) is np.ndarray
        and array.dtype in _FAST_DTYPES
        and array.flags.c_contiguous
    ):
        check_shape(array.shape)
        strides = None
    else:
        array, strides = zfp_strides(as_zfp_array(array))
    return _core.compress(array, strides, mode, params, _threads(threads))


def stream_info(buffer) -> StreamInfo:
    """
    Read the header of a zfp stream without decompressing it.

    :param buffer: Bytes-like object or ``uint8`` array holding the stream.
    :returns: The stream's dtype, shape and compression settings.
    :rtype: StreamInfo
    :raises ValueError: If the buffer does not start with a zfp header.
    """
    return StreamInfo(*_core.read_header(_byte_buffer(buffer)))


def decompress(buffer, *, threads: int | None = None) -> np.ndarray:
    """
    Decompress a zfp stream that includes a full zfp header.

    Fixed-rate streams decompress on several threads. In the other modes
    each block's position depends on the blocks before it, so zfp decodes
    them in order on one thread.

    :param buffer: Bytes-like object or ``uint8`` array holding the stream,
        e.g. the output of :func:`compress`.
    :param threads: Number of threads for fixed-rate streams. ``None`` uses
        one thread per MiB of output, up to the number of CPUs available.
    :type threads: int or None
    :returns: The decompressed array, in C order.
    :rtype: numpy.ndarray
    :raises ValueError: If the buffer is not a valid zfp stream or
        ``threads`` is not positive.
    """
    return _core.decompress(_byte_buffer(buffer), _threads(threads))


def _byte_buffer(buffer):
    """
    ``bytes`` as they are (the compiled core reads them directly), anything
    else through :func:`~zfpbind.translation.as_byte_buffer`.
    """
    return buffer if type(buffer) is bytes else as_byte_buffer(buffer)


def _threads(threads) -> int:
    """
    Validate a ``threads`` argument. 0 lets ``_core`` choose.
    """
    if threads is None:
        return 0
    if type(threads) is int and threads > 0:
        return threads
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError(
            f"threads must be a positive integer or None, got {threads!r}."
        )
    return int(threads)
