"""
Tests for the NumPy <-> zfp translation layer.
"""

import numpy as np
import pytest

from zfpbind.translation import (
    as_byte_buffer,
    as_zfp_array,
    native_dtype,
    normalize_key,
    zfp_strides,
)

SHAPE = (6, 7, 5)

# Keys covering basic, advanced and mixed NumPy indexing.
KEYS = [
    0,
    -1,
    (1, 2, 3),
    (-6, -7, -5),
    slice(None),
    slice(1, 4),
    slice(None, None, 2),
    slice(None, None, -1),
    slice(5, 0, -2),
    slice(4, 2),
    (Ellipsis, 2),
    (1, Ellipsis),
    (None, 1, slice(2, 5)),
    (slice(1, 3), None, Ellipsis, None),
    [0, 3, 3, 1],
    ([0, 5], [6, 1]),
    (slice(None), [4, 0, 2]),
    ([1, 2], slice(None), [0, 4]),
    (np.array([[0, 1], [2, 3]]), 2),
    np.array([True, False, True, False, False, True]),
    (slice(None), np.arange(7) % 2 == 0),
    np.ones((6, 7), dtype=bool),
    (np.int64(2), np.int32(-1)),
    [],
    ([], 1),
]


def reference_array():
    """
    An array whose values identify their position.
    """
    return np.arange(np.prod(SHAPE)).reshape(SHAPE)


def box_key(norm):
    """
    Slices selecting the box of a normalized key.
    """
    return tuple(slice(a, b) for a, b in zip(norm.lo, norm.hi))


class TestNormalizeKey:
    """
    Tests for :func:`zfpbind.translation.normalize_key`.
    """

    @pytest.mark.parametrize("key", KEYS, ids=repr)
    def test_matches_numpy(self, key):
        """
        Indexing the box with the local key reproduces NumPy indexing.
        """
        array = reference_array()
        norm = normalize_key(key, SHAPE)
        box = array[box_key(norm)]
        np.testing.assert_array_equal(box[norm.local], array[key])

    @pytest.mark.parametrize("key", KEYS, ids=repr)
    def test_setitem_matches_numpy(self, key):
        """
        Assigning through the box reproduces NumPy assignment.
        """
        expected = reference_array()
        expected[key] = -1
        actual = reference_array()
        norm = normalize_key(key, SHAPE)
        box = actual[box_key(norm)].copy()
        box[norm.local] = -1
        actual[box_key(norm)] = box
        np.testing.assert_array_equal(actual, expected)

    def test_box_is_minimal(self):
        """
        The box only spans the requested elements.
        """
        norm = normalize_key((slice(1, 5, 3), [4, 2]), SHAPE)
        assert norm.lo == (1, 2, 0)
        assert norm.hi == (5, 5, 5)
        assert not norm.is_box

    def test_is_box(self):
        """
        Integers and unit-step slices select the whole box.
        """
        assert normalize_key((1, slice(2, 4)), SHAPE).is_box
        assert not normalize_key(slice(None, None, 2), SHAPE).is_box
        assert not normalize_key(None, SHAPE).is_box

    @pytest.mark.parametrize(
        "key",
        [
            6,
            -7,
            (0, 7),
            [0, 6],
            (0, 0, 0, 0),
            (Ellipsis, Ellipsis),
            1.5,
            True,
            np.array([True, False]),
            (0, np.ones((7, 5, 1), dtype=bool)),
        ],
        ids=repr,
    )
    def test_invalid_keys(self, key):
        """
        Invalid keys raise IndexError like NumPy.
        """
        with pytest.raises(IndexError):
            normalize_key(key, SHAPE)


class TestArrayConversion:
    """
    Tests for dtype, shape and stride handling.
    """

    @pytest.mark.parametrize("dtype", ["i4", "i8", "f4", "f8", ">f8", ">i4"])
    def test_supported_dtypes(self, dtype):
        """
        Supported dtypes are converted to native byte order.
        """
        array = as_zfp_array(np.arange(4, dtype=dtype))
        assert array.dtype.isnative
        np.testing.assert_array_equal(array, np.arange(4))

    @pytest.mark.parametrize("dtype", ["i2", "u4", "f2", "c16", "bool", "O"])
    def test_unsupported_dtypes(self, dtype):
        """
        Unsupported dtypes are rejected rather than cast.
        """
        with pytest.raises(TypeError, match="zfp does not support"):
            native_dtype(dtype)

    @pytest.mark.parametrize("shape", [(), (1, 1, 1, 1, 1), (0,), (3, 0)])
    def test_unsupported_shapes(self, shape):
        """
        zfp supports only 1 to 4 dimensional, non-empty arrays.
        """
        with pytest.raises(ValueError):
            as_zfp_array(np.zeros(shape))

    def test_strided_view_is_not_copied(self):
        """
        Arrays with whole-element strides are read in place.
        """
        view = np.zeros((8, 10))[::2, ::-3]
        array, strides = zfp_strides(view)
        assert array is view
        assert strides == (20, -3)

    def test_zero_strides_are_copied(self):
        """
        zfp reads a zero stride as "contiguous", so broadcast arrays are copied.
        """
        view = np.broadcast_to(np.arange(4.0), (3, 4))
        array, strides = zfp_strides(view)
        assert array.flags.c_contiguous
        assert strides == (4, 1)

    @pytest.mark.parametrize(
        "buffer", [b"abc", bytearray(b"abc"), memoryview(b"abc")]
    )
    def test_byte_buffers(self, buffer):
        """
        Bytes-like objects are viewed as uint8 arrays.
        """
        out = as_byte_buffer(buffer)
        assert out.dtype == np.uint8
        assert bytes(out) == b"abc"

    def test_numpy_byte_buffer(self):
        """
        NumPy arrays are viewed as flat bytes.
        """
        out = as_byte_buffer(np.arange(3, dtype=np.uint8).reshape(3, 1))
        assert out.shape == (3,)
