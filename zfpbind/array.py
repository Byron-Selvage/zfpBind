"""
Random access to compressed data with zfp's compressed arrays.

:class:`ZfpArray` wraps zfp's C++ compressed array classes
(``zfp::array1`` to ``zfp::array4``). Data stays compressed in memory, split
into blocks of 4^d values that zfp decompresses on demand, so reading or
writing a slice only touches the blocks it overlaps. zfp keeps recently used
blocks decompressed in a software cache and writes modified blocks back when
they leave the cache or the array is serialized.

zfp's limitations for compressed arrays apply:

* Only **fixed-rate** mode is supported, since random access requires every
  block to have the same compressed size.
* Only ``float32`` and ``float64`` data are supported.
* zfp rounds the rate up so each block fills a whole number of 64-bit words.
* Serialization supports at most 2048 bits per block (e.g. a rate of at most
  2048 / 4^d bits per value, so 8 bits per value for 4-D arrays).

For other modes, compress whole arrays with :func:`zfpbind.compress`.
"""

from __future__ import annotations

import numpy as np

from zfpbind import _core
from zfpbind.translation import (
    ARRAY_DTYPES,
    as_byte_buffer,
    as_zfp_array,
    normalize_key,
)


class ZfpArray:
    """
    A fixed-rate zfp compressed array with NumPy-style random access.

    Indexing works like a NumPy array: ``za[key]`` returns a new
    :class:`numpy.ndarray` and ``za[key] = value`` writes into the
    compressed array, following NumPy's broadcasting and casting rules. Only
    the zfp blocks overlapped by ``key`` are decompressed.

    .. code-block:: python

        import numpy as np
        from zfpbind import ZfpArray

        data = np.random.default_rng(0).normal(size=(1000, 2000))
        za = ZfpArray(data, rate=16)
        window = za[100:200, 500:600]   # decompresses only those blocks
        za[0, :] = 0.0                  # writes through zfp's cache
        blob = za.tobytes()             # zfp header + compressed data
        za2 = ZfpArray.frombytes(blob)

    :param data: Array-like of ``float32`` or ``float64`` values with 1 to 4
        non-empty dimensions.
    :param rate: Compressed bits per value. zfp rounds this up to a whole
        number of 64-bit words per block. See :attr:`rate`.
    :type rate: float
    :param cache_size: Minimum size, in bytes, of zfp's cache of decompressed
        blocks. ``0`` lets zfp pick its default size.
    :type cache_size: int
    :raises TypeError: If the dtype is not ``float32`` or ``float64``.
    :raises ValueError: If the shape is not supported or ``rate`` is not
        positive.
    """

    def __init__(self, data, rate: float, *, cache_size: int = 0):
        data = np.ascontiguousarray(as_zfp_array(data, ARRAY_DTYPES))
        rate = float(rate)
        if not rate > 0:
            raise ValueError(f"rate must be positive, got {rate}.")
        self._array = _core.CompressedArray.create(
            data.dtype.name, data.shape, rate, int(cache_size)
        )
        zeros = (0,) * data.ndim
        self._array.write(zeros, data.shape, data)

    @classmethod
    def frombytes(cls, buffer, *, cache_size: int = 0) -> ZfpArray:
        """
        Rebuild an array from the output of :meth:`tobytes`.

        :param buffer: Bytes-like object or ``uint8`` array.
        :param cache_size: Minimum cache size in bytes; ``0`` for zfp's
            default.
        :type cache_size: int
        :returns: The compressed array.
        :rtype: ZfpArray
        :raises ValueError: If the buffer does not hold a fixed-rate zfp
            array.
        :raises RuntimeError: If zfp rejects the header.
        """
        obj = cls.__new__(cls)
        obj._array = _core.CompressedArray.deserialize(
            as_byte_buffer(buffer), int(cache_size)
        )
        return obj

    def tobytes(self) -> bytes:
        """
        Serialize the array as zfp's array header followed by the compressed
        data.

        Pending writes in the cache are flushed first. Use :meth:`frombytes`
        to load the result.

        :rtype: bytes
        :raises RuntimeError: If zfp cannot write a header for this array's
            rate (more than 2048 bits per block).
        """
        return self._array.serialize()

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Shape of the array.

        :rtype: tuple[int, ...]
        """
        return self._array.shape

    @property
    def dtype(self) -> np.dtype:
        """
        Data type of the array.

        :rtype: numpy.dtype
        """
        return np.dtype(self._array.dtype)

    @property
    def ndim(self) -> int:
        """
        Number of dimensions.

        :rtype: int
        """
        return len(self.shape)

    @property
    def size(self) -> int:
        """
        Number of elements.

        :rtype: int
        """
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        """
        Size of the uncompressed data in bytes.

        :rtype: int
        """
        return self.size * self.dtype.itemsize

    @property
    def rate(self) -> float:
        """
        Actual compressed bits per value, after zfp's rounding.

        :rtype: float
        """
        return self._array.rate

    @property
    def compressed_nbytes(self) -> int:
        """
        Size of the compressed data in bytes, excluding the header and cache.

        :rtype: int
        """
        return self._array.compressed_size

    @property
    def compression_ratio(self) -> float:
        """
        Uncompressed size divided by compressed size.

        :rtype: float
        """
        return self.nbytes / self.compressed_nbytes

    @property
    def cache_size(self) -> int:
        """
        Size of zfp's cache of decompressed blocks in bytes. Setting it
        flushes the cache first.

        :rtype: int
        """
        return self._array.cache_size

    @cache_size.setter
    def cache_size(self, value: int) -> None:
        self._array.cache_size = int(value)

    def flush_cache(self) -> None:
        """
        Compress any modified blocks held in zfp's cache.

        This happens automatically when blocks are evicted and before
        serialization. Call it to bound the memory held by modified blocks.
        """
        self._array.flush_cache()

    def __getitem__(self, key) -> np.ndarray:
        """
        Decompress the elements selected by ``key``.

        :param key: A NumPy-style index.
        :returns: A new array with NumPy's result shape.
        :rtype: numpy.ndarray
        """
        norm = normalize_key(key, self.shape)
        box = np.empty(norm.box_shape, dtype=self.dtype)
        if box.size:
            self._array.read(norm.lo, norm.hi, box)
        return box[norm.local]

    def __setitem__(self, key, value) -> None:
        """
        Write ``value`` into the elements selected by ``key``.

        Follows NumPy assignment semantics (broadcasting, casting, last write
        wins for repeated indices). Only the selected elements are written.

        :param key: A NumPy-style index.
        :param value: Value(s) to write.
        """
        norm = normalize_key(key, self.shape)
        box = np.empty(norm.box_shape, dtype=self.dtype)
        box[norm.local] = value
        if not box.size:
            return
        if norm.is_box:
            self._array.write(norm.lo, norm.hi, box)
            return
        # Strided or advanced index: write only the selected elements.
        flat = np.arange(box.size).reshape(box.shape)[norm.local]
        flat = np.unique(flat)
        coords = np.stack(np.unravel_index(flat, box.shape), axis=-1)
        coords = np.ascontiguousarray(
            coords + np.asarray(norm.lo), dtype=np.uintp
        )
        values = np.ascontiguousarray(box.reshape(-1)[flat])
        self._array.write_points(coords, values)

    def to_numpy(self) -> np.ndarray:
        """
        Decompress the whole array.

        :rtype: numpy.ndarray
        """
        return self[...]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if copy is False:
            raise ValueError(
                "ZfpArray must decompress to convert to a NumPy array."
            )
        out = self.to_numpy()
        return out if dtype is None else out.astype(dtype, copy=False)

    def __len__(self) -> int:
        return self.shape[0]

    def __reduce__(self):
        return (_from_bytes, (self.tobytes(), self.cache_size))

    def __repr__(self) -> str:
        return (
            f"ZfpArray(shape={self.shape}, dtype={self.dtype}, "
            f"rate={self.rate:g}, compression_ratio={self.compression_ratio:.1f})"
        )


def _from_bytes(buffer: bytes, cache_size: int) -> ZfpArray:
    """Unpickle helper for :class:`ZfpArray`."""
    return ZfpArray.frombytes(buffer, cache_size=cache_size)
