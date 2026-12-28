"""
Translation layer between NumPy and zfp.

zfp and NumPy handle arrays differently. This module converts between the
two so that users can work with NumPy arrays while the compiled core
only ever sees inputs zfp can handle.

* **Data types.** zfp compresses ``int32``, ``int64``, ``float32`` and
  ``float64``. Arrays in non-native byte order are converted to native order.
  Other dtypes are rejected rather than silently cast.
* **Dimensions.** zfp supports 1 to 4 dimensions and no empty arrays.
* **Axis order.** NumPy's last axis varies fastest (C order) while zfp's ``x``
  axis varies fastest, so NumPy shape ``(nz, ny, nx)`` maps to zfp
  ``(nx, ny, nz)``. The compiled core does this reversal.
* **Strides.** zfp reads strided data directly, so non-contiguous arrays are
  compressed without a copy when their strides are whole elements.
* **Indexing.** NumPy index keys are reduced to the bounding box zfp has to
  touch plus a key that applies the rest of the index to that box (see
  :func:`normalize_key`).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

# Data types zfp can compress with its stream API.
STREAM_DTYPES = tuple(
    np.dtype(t) for t in (np.int32, np.int64, np.float32, np.float64)
)

# Data types supported by zfp's compressed (random access) arrays.
ARRAY_DTYPES = tuple(np.dtype(t) for t in (np.float32, np.float64))


def native_dtype(dtype, supported=STREAM_DTYPES) -> np.dtype:
    """
    Get the native byte order version of ``dtype``, checking zfp supports it.

    :param dtype: Any object accepted by :class:`numpy.dtype`.
    :param supported: The dtypes allowed. (default: :data:`STREAM_DTYPES`)
    :type supported: tuple[numpy.dtype, ...]
    :returns: The dtype in native byte order.
    :rtype: numpy.dtype
    :raises TypeError: If zfp does not support the dtype.
    """
    dtype = np.dtype(dtype)
    native = dtype.newbyteorder("=")
    if native not in supported:
        names = ", ".join(d.name for d in supported)
        raise TypeError(
            f"zfp does not support dtype {dtype}; supported dtypes are {names}."
        )
    return native


def check_shape(shape: tuple[int, ...]) -> None:
    """
    Check zfp can represent an array of ``shape``.

    :param shape: The array shape.
    :type shape: tuple[int, ...]
    :raises ValueError: If the array is not 1 to 4 dimensional or is empty.
    """
    if not 1 <= len(shape) <= 4:
        raise ValueError(
            f"zfp supports 1 to 4 dimensional arrays, got {len(shape)} dimensions."
        )
    if 0 in shape:
        raise ValueError(f"zfp cannot compress empty arrays (shape {shape}).")


def as_zfp_array(array, supported=STREAM_DTYPES) -> np.ndarray:
    """
    Convert ``array`` into an array zfp can read.

    The result has a supported dtype in native byte order, 1 to 4 dimensions,
    and at least one element. Data is only copied when the byte order has to
    change or the input is not already an array.

    :param array: Array-like input.
    :param supported: The dtypes allowed. (default: :data:`STREAM_DTYPES`)
    :type supported: tuple[numpy.dtype, ...]
    :returns: The array, possibly non-contiguous.
    :rtype: numpy.ndarray
    :raises TypeError: If the dtype is not supported.
    :raises ValueError: If the shape is not supported.
    """
    array = np.asarray(array)
    dtype = native_dtype(array.dtype, supported)
    check_shape(array.shape)
    return array.astype(dtype, copy=False)


def zfp_strides(array: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """
    Get strides, in elements, zfp can use to read ``array``.

    zfp treats a stride of 0 as "contiguous", so arrays with zero strides
    (e.g. from :func:`numpy.broadcast_to`) and arrays whose strides are not
    whole elements are copied to C order first.

    :param array: An array returned by :func:`as_zfp_array`.
    :type array: numpy.ndarray
    :returns: The (possibly copied) array and its strides in elements.
    :rtype: tuple[numpy.ndarray, tuple[int, ...]]
    """
    itemsize = array.itemsize
    if not array.flags.c_contiguous:
        strides = array.strides
        if all(s != 0 and s % itemsize == 0 for s in strides):
            return array, tuple(s // itemsize for s in strides)
        array = np.ascontiguousarray(array)
    strides = []
    step = 1
    for n in reversed(array.shape):
        strides.append(step)
        step *= n
    return array, tuple(reversed(strides))


def as_byte_buffer(buffer) -> np.ndarray:
    """
    View a bytes-like object as a 1-D ``uint8`` array without copying.

    Accepts ``bytes``, ``bytearray``, ``memoryview`` and NumPy arrays.

    :param buffer: The compressed data.
    :returns: A contiguous 1-D ``uint8`` array.
    :rtype: numpy.ndarray
    """
    if isinstance(buffer, np.ndarray):
        return np.ascontiguousarray(buffer).reshape(-1).view(np.uint8)
    return np.frombuffer(buffer, dtype=np.uint8)


@dataclass(frozen=True)
class NormalizedKey:
    """
    A NumPy index key reduced to the box zfp has to read or write.

    ``array[key]`` equals ``box[local]``, where ``box`` holds the elements
    ``lo[i] <= index < hi[i]`` along each axis ``i``.

    :ivar lo: Inclusive start of the box along each axis.
    :vartype lo: tuple[int, ...]
    :ivar hi: Exclusive end of the box along each axis.
    :vartype hi: tuple[int, ...]
    :ivar local: Key that selects the requested elements from the box.
    :vartype local: tuple
    :ivar is_box: True if the key selects every element of the box (only
        integers and unit-step slices), so a write covers the whole box.
    :vartype is_box: bool
    """

    lo: tuple[int, ...]
    hi: tuple[int, ...]
    local: tuple
    is_box: bool

    @property
    def box_shape(self) -> tuple[int, ...]:
        """
        Shape of the box.

        :rtype: tuple[int, ...]
        """
        return tuple(b - a for a, b in zip(self.lo, self.hi))


def _expand_key(key, ndim: int) -> list:
    """
    Turn ``key`` into a list of per-axis components without Ellipsis.

    Boolean arrays are replaced by their ``nonzero()`` integer arrays, which
    is how NumPy itself interprets them.
    """
    if not isinstance(key, tuple):
        key = (key,)
    parts = []
    for k in key:
        if k is None or k is Ellipsis or isinstance(k, slice):
            parts.append(k)
        elif isinstance(k, (bool, np.bool_)):
            raise IndexError("boolean scalar indices are not supported.")
        elif isinstance(k, (list, tuple, np.ndarray)):
            arr = np.asarray(k)
            if arr.dtype == np.bool_:
                if arr.ndim == 0:
                    raise IndexError(
                        "boolean scalar indices are not supported."
                    )
                parts.append(arr)  # expanded once its axes are known
            elif arr.dtype.kind in "iu" or arr.size == 0:
                parts.append(arr.astype(np.intp))
            else:
                raise IndexError(
                    "arrays used as indices must be of integer or boolean type."
                )
        else:
            try:
                parts.append(operator.index(k))
            except TypeError:
                raise IndexError(f"unsupported index {k!r}.") from None

    used = sum(_n_axes(p) for p in parts)
    if used > ndim:
        raise IndexError(
            f"too many indices for array: array is {ndim}-dimensional, "
            f"but {used} were indexed."
        )
    n_ellipsis = sum(1 for p in parts if p is Ellipsis)
    if n_ellipsis > 1:
        raise IndexError("an index can only have a single ellipsis ('...').")
    fill = [slice(None)] * (ndim - used)
    if n_ellipsis:
        i = next(i for i, p in enumerate(parts) if p is Ellipsis)
        parts[i : i + 1] = fill
    else:
        parts.extend(fill)
    return parts


def _n_axes(part) -> int:
    """
    Number of array axes a key component consumes.
    """
    if part is None or part is Ellipsis:
        return 0
    if isinstance(part, np.ndarray) and part.dtype == np.bool_:
        return part.ndim
    return 1


def _expand_masks(parts: list, shape: tuple[int, ...]) -> list:
    """
    Replace boolean masks by their ``nonzero()`` integer arrays, checking
    each mask matches the shape of the axes it covers.
    """
    out = []
    axis = 0
    for part in parts:
        n = _n_axes(part)
        if isinstance(part, np.ndarray) and part.dtype == np.bool_:
            covered = shape[axis : axis + n]
            if part.shape != covered:
                raise IndexError(
                    f"boolean index of shape {part.shape} does not match the "
                    f"indexed array dimensions {covered}."
                )
            out.extend(part.nonzero())
        else:
            out.append(part)
        axis += n
    return out


def normalize_key(key, shape: tuple[int, ...]) -> NormalizedKey:
    """
    Reduce a NumPy index ``key`` to the bounding box zfp has to access.

    Supports everything basic NumPy indexing does (integers, slices with any
    step, ``Ellipsis``, ``None``) plus integer and boolean array indices.
    Applying :attr:`NormalizedKey.local` to the box reproduces NumPy's result
    exactly, including the placement of advanced-index dimensions.

    :param key: A NumPy-style index.
    :param shape: Shape of the array being indexed.
    :type shape: tuple[int, ...]
    :returns: The box bounds and the key to apply to the box.
    :rtype: NormalizedKey
    :raises IndexError: If the key is invalid or out of bounds.
    """
    lo, hi, local = [], [], []
    is_box = True
    axis = 0
    for part in _expand_masks(_expand_key(key, len(shape)), shape):
        if part is None:
            local.append(None)
            is_box = False
            continue
        n = shape[axis]
        if isinstance(part, slice):
            start, stop, step = part.indices(n)
            r = range(start, stop, step)
            if len(r) == 0:
                a, b, sub = 0, 0, slice(0, 0)
            elif step > 0:
                a, b = r[0], r[-1] + 1
                sub = slice(0, b - a, step)
            else:
                a, b = r[-1], r[0] + 1
                sub = slice(b - a - 1, None, step)
            if step != 1:
                is_box = False
        elif isinstance(part, np.ndarray):
            idx = np.where(part < 0, part + n, part)
            if idx.size and (idx.min() < 0 or idx.max() >= n):
                bad = part[(idx < 0) | (idx >= n)].flat[0]
                raise IndexError(
                    f"index {bad} is out of bounds for axis {axis} with size {n}"
                )
            if idx.size:
                a, b = int(idx.min()), int(idx.max()) + 1
            else:
                a, b = 0, 0
            sub = idx - a
            is_box = False
        else:
            i = part + n if part < 0 else part
            if not 0 <= i < n:
                raise IndexError(
                    f"index {part} is out of bounds for axis {axis} with size {n}"
                )
            a, b, sub = i, i + 1, 0
        lo.append(a)
        hi.append(b)
        local.append(sub)
        axis += 1
    return NormalizedKey(tuple(lo), tuple(hi), tuple(local), is_box)
