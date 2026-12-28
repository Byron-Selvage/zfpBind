# distutils: language = c++
# cython: language_level=3, embedsignature=True
"""
Compiled core of zfpBind.

Cython layer over the zfp C library (stream compression) and zfp's C++
fixed-rate compressed arrays (via ``_zfparray.hpp``). Inputs are validated and
normalized by the pure Python modules (see :mod:`zfpbind.translation`), so the
functions here assume well-formed NumPy arrays and only deal with pointers,
shapes and strides.

This module is private. Use the public API in :mod:`zfpbind`.
"""

from cpython.buffer cimport PyBUF_STRIDES, PyBuffer_Release, PyObject_GetBuffer
from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset
from libcpp.string cimport string

from zfpbind._zfp cimport *

import os

import numpy as np

# Bytes read when parsing a header: ZFP_HEADER_MAX_BITS rounded up to whole
# 64-bit words, with room to spare.
cdef enum:
    _HEADER_BYTES = 64

#: Arrays get one thread per 2^20 uncompressed bytes, up to the number
#: of CPUs available. Smaller arrays aren't worth starting a thread for.
PARALLEL_MIN_BYTES = 1 << 20
#: Outputs at least this large have their pages faulted in by a helper
#: thread during single-threaded decompression.
PREFAULT_MIN_BYTES = 4 << 20


def _available_cpus():
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


cdef unsigned _CPUS = _available_cpus()
cdef size_t _PARALLEL_MIN_BYTES = PARALLEL_MIN_BYTES

ZFP_VERSION = ZFP_VERSION_STRING.decode("ascii")
MIN_BITS = ZFP_MIN_BITS
MAX_BITS = ZFP_MAX_BITS
MAX_PREC = ZFP_MAX_PREC
MIN_EXP = ZFP_MIN_EXP

_TYPES = {
    "int32": zfp_type_int32,
    "int64": zfp_type_int64,
    "float32": zfp_type_float,
    "float64": zfp_type_double,
}
_TYPE_NAMES = {value: key for key, value in _TYPES.items()}
_TYPES_BY_NUM = {np.dtype(name).num: value for name, value in _TYPES.items()}
_DTYPES = {value: np.dtype(name) for name, value in _TYPES.items()}
_MODE_NAMES = {
    zfp_mode_expert: "expert",
    zfp_mode_fixed_rate: "fixed-rate",
    zfp_mode_fixed_precision: "fixed-precision",
    zfp_mode_fixed_accuracy: "fixed-accuracy",
    zfp_mode_reversible: "reversible",
}


cdef inline void* _address(array) except? NULL:
    """
    Address of the first element of a NumPy array (strided arrays included).
    The caller keeps ``array`` alive while the address is in use.
    """
    cdef Py_buffer view
    PyObject_GetBuffer(array, &view, PyBUF_STRIDES)
    cdef void* address = view.buf
    PyBuffer_Release(&view)
    return address


cdef zfp_type _type(dtype) except zfp_type_none:
    """zfp scalar type of a native-byte-order NumPy dtype or dtype name."""
    if isinstance(dtype, str):
        dtype = np.dtype(dtype)
    try:
        return _TYPES_BY_NUM[dtype.num]
    except KeyError:
        raise TypeError(f"zfp does not support dtype {dtype.name!r}") from None


cdef int _set_mode(zfp_stream* zfp, str mode, dict params, zfp_type type,
                   uint dims) except -1:
    """Configure ``zfp`` for one of zfp's compression modes."""
    if mode == "fixed-rate":
        zfp_stream_set_rate(zfp, params["rate"], type, dims, 0)
    elif mode == "fixed-precision":
        zfp_stream_set_precision(zfp, params["precision"])
    elif mode == "fixed-accuracy":
        zfp_stream_set_accuracy(zfp, params["tolerance"])
    elif mode == "reversible":
        zfp_stream_set_reversible(zfp)
    elif mode == "expert":
        if not zfp_stream_set_params(
            zfp, params["minbits"], params["maxbits"], params["maxprec"],
            params["minexp"]
        ):
            raise ValueError(f"zfp rejected the expert mode parameters {params}")
    else:
        raise ValueError(f"unknown zfp compression mode {mode!r}")
    return 0


cdef zfp_field* _field(void* pointer, zfp_type type, tuple shape,
                       tuple strides) except NULL:
    """
    Build a zfp field for a NumPy array. ``shape`` and ``strides`` (in
    elements) are in NumPy order and are reversed into zfp order (x fastest).
    ``strides=None`` means C-contiguous.
    """
    cdef zfp_field* field = zfp_field_alloc()
    zfp_field_set_pointer(field, pointer)
    zfp_field_set_type(field, type)
    n = shape[::-1]
    s = (0, 0, 0, 0) if strides is None else strides[::-1]
    if len(n) == 1:
        zfp_field_set_size_1d(field, n[0])
        zfp_field_set_stride_1d(field, s[0])
    elif len(n) == 2:
        zfp_field_set_size_2d(field, n[0], n[1])
        zfp_field_set_stride_2d(field, s[0], s[1])
    elif len(n) == 3:
        zfp_field_set_size_3d(field, n[0], n[1], n[2])
        zfp_field_set_stride_3d(field, s[0], s[1], s[2])
    else:
        zfp_field_set_size_4d(field, n[0], n[1], n[2], n[3])
        zfp_field_set_stride_4d(field, s[0], s[1], s[2], s[3])
    return field


def compress(array, tuple strides, str mode, dict params, int threads=0):
    """
    Compress ``array`` into a zfp stream with a full zfp header.

    :param array: Array with a zfp-supported dtype, native byte order and
        1 to 4 non-empty dimensions.
    :param strides: Strides of ``array`` in elements (NumPy order), or
        ``None`` if it is C-contiguous.
    :param mode: zfp compression mode name.
    :param params: Parameters of ``mode``.
    :param threads: Number of threads, or 0 to choose from the array size.
    :returns: The compressed stream.
    :rtype: bytes
    """
    cdef zfp_type type = _type(array.dtype)
    cdef unsigned nthreads = _threads(threads, array.nbytes)
    cdef zfp_field* field = _field(_address(array), type, array.shape, strides)
    cdef zfp_stream* zfp = zfp_stream_open(NULL)
    cdef bitstream* stream = NULL
    cdef unsigned char* buffer = NULL
    cdef size_t capacity, size
    try:
        _set_mode(zfp, mode, params, type, array.ndim)
        capacity = zfp_stream_maximum_size(zfp, field)
        if capacity == 0:
            raise ValueError("array is too large for a zfp stream")
        # zfp writes every byte it reports, so the buffer needs no zero fill.
        # Pages past the compressed size are never touched.
        buffer = <unsigned char*>malloc(capacity)
        if buffer == NULL:
            raise MemoryError()
        stream = stream_open(buffer, capacity)
        zfp_stream_set_bit_stream(zfp, stream)
        zfp_stream_rewind(zfp)
        if not zfp_write_header(zfp, field, ZFP_HEADER_FULL):
            raise RuntimeError("zfp failed to write the stream header")
        with nogil:
            size = stream_compress(zfp, field, nthreads)
        if size == 0:
            raise RuntimeError("zfp compression failed")
        return PyBytes_FromStringAndSize(<char*>buffer, size)
    finally:
        zfp_field_free(field)
        zfp_stream_close(zfp)
        if stream != NULL:
            stream_close(stream)
        free(buffer)


cdef size_t _open_header(zfp_stream* zfp, const unsigned char[::1] data,
                         bitstream** stream, zfp_field* field,
                         unsigned char* scratch) except 0:
    """
    Read the stream header of ``data`` into ``zfp`` and ``field``.

    Returns the number of header bits.
    """
    cdef size_t n = min(<size_t>data.shape[0], <size_t>_HEADER_BYTES)
    cdef size_t bits
    memset(scratch, 0, _HEADER_BYTES)
    if n:
        memcpy(scratch, &data[0], n)
    stream[0] = stream_open(scratch, _HEADER_BYTES)
    zfp_stream_set_bit_stream(zfp, stream[0])
    zfp_stream_rewind(zfp)
    bits = zfp_read_header(zfp, field, ZFP_HEADER_FULL)
    if bits == 0 or 8 * n < bits:
        raise ValueError("buffer is not a valid zfp stream (missing or corrupt header)")
    if zfp_field_type(field) not in _TYPE_NAMES:
        raise ValueError("zfp stream has an unsupported scalar type")
    return bits


cdef tuple _shape(zfp_field* field):
    """Shape of ``field`` in NumPy order."""
    cdef size_t size[4]
    cdef uint dims = zfp_field_dimensionality(field)
    zfp_field_size(field, size)
    if dims == 1:
        return (size[0],)
    if dims == 2:
        return (size[1], size[0])
    if dims == 3:
        return (size[2], size[1], size[0])
    return (size[3], size[2], size[1], size[0])


cdef uint64 _block_bits(zfp_stream* zfp, zfp_field* field) noexcept:
    """
    Most bits zfp reads or writes for one block of the stream whose header
    was just read, or 0 if that can't be determined.

    This is the per-block term of ``zfp_stream_maximum_size()`` (src/zfp.c).
    The decoder never reads more than this per block, and reads exactly this
    many when it equals ``minbits`` (fixed-rate streams). The result is checked
    against zfp's own ``zfp_stream_maximum_size()``, so a change in zfp can't
    make the bound silently too small.
    """
    cdef uint minbits, maxbits, maxprec, dims
    cdef int minexp
    cdef uint64 bits, values
    cdef zfp_type type = zfp_field_type(field)
    zfp_stream_params(zfp, &minbits, &maxbits, &maxprec, &minexp)
    cdef bint reversible = minexp < ZFP_MIN_EXP
    dims = zfp_field_dimensionality(field)
    values = 1u << (2 * dims)
    if type == zfp_type_int32:
        bits = 5 if reversible else 0
    elif type == zfp_type_int64:
        bits = 6 if reversible else 0
    elif type == zfp_type_float:
        bits = 1 + 1 + 8 + 5 if reversible else 1 + 8
    else:
        bits = 1 + 1 + 11 + 6 if reversible else 1 + 11
    bits += values - 1 + values * min(maxprec, zfp_field_precision(field))
    bits = max(min(bits, <uint64>maxbits), <uint64>minbits)
    if _round_words(ZFP_HEADER_MAX_BITS + zfp_field_blocks(field) * bits) != \
            zfp_stream_maximum_size(zfp, field):
        return 0
    return bits


cdef inline uint64 _round_words(uint64 bits) noexcept nogil:
    """Bytes in the whole 64-bit words holding ``bits`` bits."""
    return (bits + stream_word_bits - 1) // stream_word_bits * stream_word_bits // 8


cdef inline size_t _prefault_min_bytes():
    """``PREFAULT_MIN_BYTES``, read at call time so tests can change it."""
    return PREFAULT_MIN_BYTES


cdef unsigned _threads(int requested, size_t nbytes):
    """Thread count for an array of ``nbytes`` uncompressed bytes."""
    if requested > 0:
        return requested
    return max(1, min(_CPUS, nbytes // _PARALLEL_MIN_BYTES))


def read_header(const unsigned char[::1] data):
    """
    Read the header of a zfp stream.

    :param data: The compressed stream.
    :returns: ``(dtype, shape in NumPy order, mode name, mode params)``.
    :rtype: tuple
    """
    cdef zfp_stream* zfp = zfp_stream_open(NULL)
    cdef zfp_field* field = zfp_field_alloc()
    cdef bitstream* stream = NULL
    cdef unsigned char scratch[_HEADER_BYTES]
    cdef uint minbits, maxbits, maxprec, dims
    cdef int minexp
    try:
        _open_header(zfp, data, &stream, field, scratch)
        dims = zfp_field_dimensionality(field)
        mode = _MODE_NAMES.get(zfp_stream_compression_mode(zfp), "expert")
        zfp_stream_params(zfp, &minbits, &maxbits, &maxprec, &minexp)
        if mode == "fixed-rate":
            params = {"rate": zfp_stream_rate(zfp, dims)}
        elif mode == "fixed-precision":
            params = {"precision": zfp_stream_precision(zfp)}
        elif mode == "fixed-accuracy":
            params = {"tolerance": zfp_stream_accuracy(zfp)}
        elif mode == "reversible":
            params = {}
        else:
            params = {"minbits": minbits, "maxbits": maxbits,
                      "maxprec": maxprec, "minexp": minexp}
        return _DTYPES[zfp_field_type(field)], _shape(field), mode, params
    finally:
        zfp_field_free(field)
        zfp_stream_close(zfp)
        if stream != NULL:
            stream_close(stream)


def read_limit(const unsigned char[::1] data):
    """
    Most bytes zfp can read when decompressing ``data`` (0 if unknown).

    Used by the tests to check when :func:`decompress` decodes in place.
    """
    cdef zfp_stream* zfp = zfp_stream_open(NULL)
    cdef zfp_field* field = zfp_field_alloc()
    cdef bitstream* stream = NULL
    cdef unsigned char scratch[_HEADER_BYTES]
    try:
        header_bits = _open_header(zfp, data, &stream, field, scratch)
        bits = _block_bits(zfp, field)
        if bits == 0:
            return 0
        return _round_words(header_bits + zfp_field_blocks(field) * bits)
    finally:
        zfp_field_free(field)
        zfp_stream_close(zfp)
        if stream != NULL:
            stream_close(stream)


def decompress(const unsigned char[::1] data, int threads=0):
    """
    Decompress a zfp stream.

    zfp does not bounds-check reads, but no block reads more than a fixed
    number of bits (see :func:`_block_bits`). The decoder reads ``data`` in
    place and switches to a zero-padded copy of the last few blocks when
    the rest of the buffer could be too short, so truncated or corrupt input
    can't read past the end. Fixed-rate streams decode on several threads.

    :param data: The compressed stream, including its zfp header.
    :param threads: Number of threads, or 0 to choose from the array size.
        Only fixed-rate streams use more than one.
    :returns: The decompressed array, in C order.
    :rtype: numpy.ndarray
    """
    cdef zfp_stream* zfp = zfp_stream_open(NULL)
    cdef zfp_field* field = zfp_field_alloc()
    cdef bitstream* stream = NULL
    cdef unsigned char scratch[_HEADER_BYTES]
    cdef unsigned char* padded = NULL
    cdef const unsigned char* source = &data[0] if data.shape[0] else NULL
    cdef size_t n = data.shape[0]
    cdef size_t header_bits, limit, nbytes
    cdef uint64 bits
    cdef bint fixed_rate, prefault
    cdef unsigned nthreads
    cdef uint minbits, maxbits, maxprec
    cdef int minexp
    try:
        header_bits = _open_header(zfp, data, &stream, field, scratch)
        stream_close(stream)
        stream = NULL
        zfp_stream_set_bit_stream(zfp, NULL)
        out = np.empty(_shape(field), dtype=_DTYPES[zfp_field_type(field)])
        nbytes = out.nbytes
        nthreads = _threads(threads, nbytes)
        zfp_field_set_pointer(field, _address(out))
        bits = _block_bits(zfp, field)
        zfp_stream_params(zfp, &minbits, &maxbits, &maxprec, &minexp)
        fixed_rate = bits != 0 and bits == minbits
        prefault = nbytes >= _prefault_min_bytes()
        if bits == 0:
            # Can't bound the reads per block: decode from a copy padded to
            # zfp's bound for the whole stream instead.
            limit = zfp_stream_maximum_size(zfp, field)
            if limit == 0:
                raise ValueError("zfp stream is too large to decompress")
            fixed_rate = False
        else:
            limit = _round_words(header_bits + zfp_field_blocks(field) * bits)
        if n < limit and (bits == 0 or (fixed_rate and nthreads > 1)):
            # calloc gets large blocks from the OS already zeroed, so the
            # padding costs nothing unless zfp actually reads it.
            padded = <unsigned char*>calloc(limit, 1)
            if padded == NULL:
                raise MemoryError()
            with nogil:
                memcpy(padded, source, n)
            source = padded
            n = limit
        with nogil:
            stream_decompress(zfp, field, source, n, header_bits, bits,
                              fixed_rate, nthreads, prefault)
        return out
    finally:
        zfp_field_free(field)
        zfp_stream_close(zfp)
        if stream != NULL:
            stream_close(stream)
        free(padded)


cdef class CompressedArray:
    """
    Owner of one of zfp's fixed-rate compressed arrays (``zfp::arrayN``).

    Index arguments (``lo``, ``hi``, coordinates) are in NumPy order and have
    already been bounds-checked by the caller.
    """

    cdef ArrayBase* array

    def __dealloc__(self):
        del self.array

    @staticmethod
    def create(str dtype, tuple shape, double rate, size_t cache_size):
        """Create a zero-initialized zfp array."""
        cdef size_t n[4]
        for k, extent in enumerate(shape):
            n[k] = extent
        cdef CompressedArray obj = CompressedArray.__new__(CompressedArray)
        obj.array = create(_type(dtype), len(shape), n, rate, cache_size)
        return obj

    @staticmethod
    def deserialize(const unsigned char[::1] data, size_t cache_size):
        """Rebuild a zfp array from :meth:`serialize` output."""
        if data.shape[0] == 0:
            raise ValueError("buffer is too small to hold a zfp array header")
        cdef CompressedArray obj = CompressedArray.__new__(CompressedArray)
        obj.array = deserialize(<const char*>&data[0], data.shape[0], cache_size)
        return obj

    @property
    def dtype(self):
        return _TYPE_NAMES[self.array.scalar_type()]

    @property
    def shape(self):
        cdef size_t n[4]
        self.array.shape(n)
        return tuple(n[k] for k in range(self.array.ndim()))

    @property
    def rate(self):
        return self.array.rate()

    @property
    def compressed_size(self):
        return self.array.compressed_size()

    @property
    def cache_size(self):
        return self.array.cache_size()

    @cache_size.setter
    def cache_size(self, size_t value):
        self.array.set_cache_size(value)

    def flush_cache(self):
        self.array.flush_cache()

    def read(self, tuple lo, tuple hi, out):
        """Read the box ``[lo, hi)`` into the C-contiguous array ``out``."""
        cdef size_t a[4]
        cdef size_t b[4]
        for k in range(len(lo)):
            a[k] = lo[k]
            b[k] = hi[k]
        self.array.read_box(a, b, _address(out))

    def write(self, tuple lo, tuple hi, data):
        """Write the C-contiguous array ``data`` into the box ``[lo, hi)``."""
        cdef size_t a[4]
        cdef size_t b[4]
        for k in range(len(lo)):
            a[k] = lo[k]
            b[k] = hi[k]
        self.array.write_box(a, b, _address(data))

    def write_points(self, coords, values):
        """
        Write individual elements.

        :param coords: C-contiguous ``uintp`` array of shape ``(n, ndim)``.
        :param values: C-contiguous array of ``n`` values.
        """
        self.array.write_points(
            values.shape[0], <const size_t*>_address(coords), _address(values)
        )

    def serialize(self):
        """zfp array header followed by the compressed data."""
        cdef string data = self.array.serialize()
        return <bytes>data
