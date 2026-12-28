"""
Tests for random access with zfp compressed arrays.
"""

import copy
import pickle

import numpy as np
import pytest

from zfpbind import ZfpArray, compress

from .conftest import smooth_array

SHAPES = [(97,), (13, 21), (9, 6, 11), (5, 6, 7, 3)]

RATE = 32

READ_KEYS = [
    0,
    -1,
    slice(None),
    slice(3, 9),
    slice(None, None, -3),
    (Ellipsis, 2),
    (None, Ellipsis),
    [4, 0, 4],
    np.arange(37) % 3 == 0,
]

WRITE_KEYS = [
    1,
    slice(2, 7),
    (slice(None), 3),
    (Ellipsis, slice(None, None, 4)),
    ([0, 12, 12], [1, 2, 3]),
    (slice(None, None, -2), [5, 9]),
]


class TestConstruction:
    """
    Tests for creating compressed arrays.
    """

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_roundtrip(self, shape, dtype):
        """
        Decompressing the array recovers the data within zfp's error.
        """
        data = smooth_array(shape, dtype)
        za = ZfpArray(data, rate=RATE)
        out = np.asarray(za)
        assert out.dtype == dtype
        assert out.shape == shape
        np.testing.assert_allclose(out, data, atol=1e-5)

    def test_properties(self, array_2d):
        """
        Array properties describe the compressed array.
        """
        za = ZfpArray(array_2d, rate=8)
        assert za.shape == array_2d.shape
        assert za.ndim == 2
        assert za.size == array_2d.size
        assert len(za) == array_2d.shape[0]
        assert za.dtype == np.float64
        assert za.nbytes == array_2d.nbytes
        assert za.rate == 8
        assert za.compression_ratio == pytest.approx(
            za.nbytes / za.compressed_nbytes
        )
        assert "ZfpArray" in repr(za)

    def test_compressed_size_matches_rate(self):
        """
        Compressed size is ``rate`` bits per value for whole blocks.
        """
        za = ZfpArray(smooth_array((64, 64)), rate=16)
        assert za.compressed_nbytes == 64 * 64 * 16 // 8

    def test_rate_rounded_to_words(self):
        """
        zfp rounds array rates up to whole 64-bit words per block.
        """
        # A 2D block has 16 values, so the rate is a multiple of 64 / 16 = 4.
        assert ZfpArray(smooth_array((8, 8)), rate=1).rate == 4
        assert ZfpArray(smooth_array((8, 8)), rate=5).rate == 8

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float16])
    def test_only_floats(self, dtype):
        """
        zfp compressed arrays support only float32 and float64.
        """
        with pytest.raises(TypeError):
            ZfpArray(np.zeros(8, dtype=dtype), rate=8)

    @pytest.mark.parametrize("rate", [0, -2])
    def test_invalid_rate(self, rate):
        """
        The rate must be positive.
        """
        with pytest.raises(ValueError):
            ZfpArray(np.zeros(8), rate=rate)

    def test_cache_size(self, array_2d):
        """
        The cache size can be set at construction and changed later.
        """
        za = ZfpArray(array_2d, rate=8, cache_size=1 << 16)
        assert za.cache_size >= 1 << 16
        za.cache_size = 1 << 20
        assert za.cache_size >= 1 << 20


class TestRandomAccess:
    """
    Tests for indexing compressed arrays like NumPy arrays.
    """

    @pytest.fixture
    def pair(self, array_2d):
        """
        A compressed array and its decompressed reference.
        """
        za = ZfpArray(array_2d, rate=RATE)
        return za, za.to_numpy()

    @pytest.mark.parametrize("key", READ_KEYS, ids=repr)
    def test_read(self, pair, key):
        """
        Reads match indexing the decompressed array.
        """
        za, ref = pair
        np.testing.assert_array_equal(za[key], ref[key])

    @pytest.mark.parametrize("key", WRITE_KEYS, ids=repr)
    @pytest.mark.parametrize("value", [0.5, "array"])
    def test_write(self, pair, key, value):
        """
        Writes match assigning into the decompressed array.
        """
        za, ref = pair
        if value == "array":
            value = np.linspace(-1, 1, ref[key].size).reshape(ref[key].shape)
        ref[key] = value
        za[key] = value
        np.testing.assert_allclose(za.to_numpy(), ref, atol=1e-6)

    def test_write_only_touches_selected_blocks(self, pair):
        """
        Blocks outside the write are not re-encoded.
        """
        za, ref = pair
        za[0:4, 0:4] = 1.0
        np.testing.assert_array_equal(za[4:, :], ref[4:, :])
        np.testing.assert_array_equal(za[:, 4:], ref[:, 4:])

    def test_broadcast_and_cast(self, pair):
        """
        Assignment follows NumPy broadcasting and casting.
        """
        za, ref = pair
        za[:, 1:3] = np.array([1, 2])
        ref[:, 1:3] = np.array([1, 2])
        np.testing.assert_allclose(za.to_numpy(), ref, atol=1e-6)

    def test_bad_broadcast(self, pair):
        """
        Values that do not broadcast raise like NumPy.
        """
        za, _ = pair
        with pytest.raises(ValueError):
            za[0:3, 0:3] = np.ones(4)

    def test_out_of_bounds(self, pair):
        """
        Out of bounds keys raise IndexError.
        """
        za, _ = pair
        with pytest.raises(IndexError):
            za[100]
        with pytest.raises(IndexError):
            za[0, 53] = 1.0

    def test_empty_selection(self, pair):
        """
        Empty selections read and write nothing.
        """
        za, ref = pair
        assert za[5:5].shape == (0, ref.shape[1])
        za[5:5] = 1.0
        np.testing.assert_array_equal(za.to_numpy(), ref)

    def test_array_protocol(self, pair):
        """
        ``__array__`` supports dtype and refuses copy=False.
        """
        za, ref = pair
        assert np.asarray(za, dtype=np.float32).dtype == np.float32
        with pytest.raises(ValueError):
            za.__array__(copy=False)


class TestSerialization:
    """
    Tests for serializing compressed arrays.
    """

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_roundtrip(self, shape, dtype):
        """
        Serialized arrays load back identically.
        """
        za = ZfpArray(smooth_array(shape, dtype), rate=8)
        loaded = ZfpArray.frombytes(za.tobytes())
        assert loaded.shape == za.shape
        assert loaded.dtype == za.dtype
        assert loaded.rate == za.rate
        np.testing.assert_array_equal(loaded.to_numpy(), za.to_numpy())

    def test_pending_writes_are_flushed(self, array_2d):
        """
        Writes still in zfp's cache are included in the serialized data.
        """
        za = ZfpArray(array_2d, rate=RATE)
        za[3, 3] = 42.0
        loaded = ZfpArray.frombytes(za.tobytes())
        assert loaded[3, 3] == pytest.approx(42.0)

    def test_numpy_buffer(self, array_2d):
        """
        Arrays load from uint8 NumPy buffers.
        """
        za = ZfpArray(array_2d, rate=8)
        buffer = np.frombuffer(za.tobytes(), dtype=np.uint8)
        np.testing.assert_array_equal(ZfpArray.frombytes(buffer)[...], za[...])

    def test_size_mismatch(self, array_2d):
        """
        Truncated or padded buffers are rejected.
        """
        blob = ZfpArray(array_2d, rate=8).tobytes()
        with pytest.raises(ValueError, match="does not match"):
            ZfpArray.frombytes(blob[:-8])
        with pytest.raises(ValueError, match="does not match"):
            ZfpArray.frombytes(blob + b"\0" * 8)

    @pytest.mark.parametrize("buffer", [b"", b"short", b"\0" * 64])
    def test_invalid_buffer(self, buffer):
        """
        Buffers without a zfp header are rejected.
        """
        with pytest.raises((ValueError, RuntimeError)):
            ZfpArray.frombytes(buffer)

    def test_only_fixed_rate_streams(self, array_2d):
        """
        zfp can only load fixed-rate data as a compressed array.
        """
        with pytest.raises(RuntimeError, match="fixed-rate"):
            ZfpArray.frombytes(compress(array_2d, tolerance=1e-3))

    def test_short_header_limit(self):
        """
        zfp serializes arrays with at most 2048 bits per block.
        """
        za = ZfpArray(smooth_array((4, 4, 4, 4)), rate=12)  # 3072 bits/block
        with pytest.raises(RuntimeError, match="short headers"):
            za.tobytes()

    def test_pickle_and_copy(self, array_2d):
        """
        Arrays pickle and copy via their serialized form.
        """
        za = ZfpArray(array_2d, rate=8)
        for other in (pickle.loads(pickle.dumps(za)), copy.deepcopy(za)):
            np.testing.assert_array_equal(other.to_numpy(), za.to_numpy())
