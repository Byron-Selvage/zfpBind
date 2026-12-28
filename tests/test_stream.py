"""
Tests for whole-array compression with zfp streams.
"""

import numpy as np
import pytest

from zfpbind import _core, compress, decompress, stream_info

from .conftest import smooth_array

SHAPES = [(97,), (13, 21), (9, 6, 11), (5, 6, 7, 3)]
FLOAT_DTYPES = [np.float32, np.float64]
INT_DTYPES = [np.int32, np.int64]


class TestRoundTrip:
    """
    Compress -> decompress in every mode.
    """

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_reversible_is_lossless(self, shape, dtype):
        """
        Reversible mode reproduces the input exactly.
        """
        data = smooth_array(shape)
        if np.dtype(dtype).kind == "i":
            data = data * 2**20
        data = data.astype(dtype)
        out = decompress(compress(data, reversible=True))
        assert out.dtype == data.dtype
        assert out.shape == data.shape
        np.testing.assert_array_equal(out, data)

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize("tolerance", [1e-1, 1e-3, 1e-6])
    def test_fixed_accuracy_bound(self, shape, dtype, tolerance):
        """
        Fixed-accuracy mode respects the error tolerance.
        """
        data = smooth_array(shape, dtype)
        out = decompress(compress(data, tolerance=tolerance))
        assert np.abs(out - data).max() <= tolerance

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_fixed_rate_size(self, dtype):
        """
        Fixed-rate mode spends ``rate`` bits per value.
        """
        data = smooth_array((64, 64), dtype)
        for rate in (2, 8, 16):
            blob = compress(data, rate=rate)
            # zfp header is at most 19 bytes. 64x64 is a whole number of blocks.
            assert (
                data.size * rate / 8 <= len(blob) <= data.size * rate / 8 + 24
            )

    def test_precision_improves_accuracy(self, array_2d):
        """
        More bit planes give smaller errors.
        """
        errors = [
            np.abs(decompress(compress(array_2d, precision=p)) - array_2d).max()
            for p in (8, 16, 32)
        ]
        assert errors[0] > errors[1] > errors[2]

    def test_expert_mode(self, array_2d):
        """
        Expert parameters are passed to zfp and recorded in the header.
        """
        blob = compress(
            array_2d, minbits=1, maxbits=256, maxprec=20, minexp=-30
        )
        info = stream_info(blob)
        assert info.mode == "expert"
        assert info.params == {
            "minbits": 1,
            "maxbits": 256,
            "maxprec": 20,
            "minexp": -30,
        }
        out = decompress(blob)
        assert np.abs(out - array_2d).max() < 1e-2

    @pytest.mark.parametrize(
        "dtype, precision", [(np.int32, 28), (np.int64, 60)]
    )
    def test_integer_lossy(self, dtype, precision):
        """
        zfp compresses integers in fixed-precision mode.

        Precision counts bit planes from the top of zfp's integer range
        (2^30 for int32, 2^62 for int64).
        """
        data = (smooth_array((30, 30)) * 2**20).astype(dtype)
        out = decompress(compress(data, precision=precision))
        assert out.dtype == dtype
        assert np.abs(out.astype(float) - data).max() < 2**8

    def test_full_range_int32_reversible(self):
        """
        Reversible mode handles the full int32 range.
        """
        rng = np.random.default_rng(1)
        info = np.iinfo(np.int32)
        data = rng.integers(info.min, info.max, size=(20, 20), dtype=np.int32)
        np.testing.assert_array_equal(
            decompress(compress(data, reversible=True)), data
        )

    def test_non_finite_reversible(self, array_2d):
        """
        Reversible mode preserves NaN and infinity.
        """
        data = array_2d.copy()
        data[1, 2] = np.nan
        data[3, 4] = -np.inf
        out = decompress(compress(data, reversible=True))
        np.testing.assert_array_equal(out, data)


class TestInputs:
    """
    Tests for the inputs compress accepts.
    """

    def test_strided_input(self, array_2d):
        """
        Strided views compress identically to contiguous copies.
        """
        view = array_2d[::2, ::-3]
        expected = compress(np.ascontiguousarray(view), rate=12)
        assert compress(view, rate=12) == expected

    def test_fortran_order(self, array_2d):
        """
        Fortran-ordered arrays compress identically to C-ordered arrays.
        """
        fortran = np.asfortranarray(array_2d)
        assert compress(fortran, tolerance=1e-4) == compress(
            array_2d, tolerance=1e-4
        )

    def test_byte_swapped(self, array_2d):
        """
        Non-native byte order is converted.
        """
        swapped = array_2d.astype(array_2d.dtype.newbyteorder())
        assert compress(swapped, reversible=True) == compress(
            array_2d, reversible=True
        )

    def test_list_input(self):
        """
        Array-likes are accepted.
        """
        out = decompress(compress([[1.0, 2.0], [3.0, 4.0]], reversible=True))
        np.testing.assert_array_equal(out, [[1.0, 2.0], [3.0, 4.0]])

    def test_unsupported_dtype(self):
        """
        Unsupported dtypes raise TypeError.
        """
        with pytest.raises(TypeError):
            compress(np.zeros(8, dtype=np.int16), reversible=True)

    @pytest.mark.parametrize("shape", [(), (0,), (2, 2, 2, 2, 2)])
    def test_unsupported_shape(self, shape):
        """
        Unsupported shapes raise ValueError.
        """
        with pytest.raises(ValueError):
            compress(np.zeros(shape), reversible=True)

    def test_requires_mode(self, array_2d):
        """
        A compression mode must be given.
        """
        with pytest.raises(ValueError, match="exactly one"):
            compress(array_2d)


class TestStreamFormat:
    """
    Tests for the stream format and header.
    """

    @pytest.mark.parametrize(
        "kwargs, mode",
        [
            ({"rate": 8}, "fixed-rate"),
            ({"precision": 12}, "fixed-precision"),
            ({"tolerance": 2**-10}, "fixed-accuracy"),
            ({"reversible": True}, "reversible"),
        ],
    )
    def test_stream_info(self, array_2d, kwargs, mode):
        """
        The header records dtype, shape and compression settings.
        """
        info = stream_info(compress(array_2d, **kwargs))
        assert info.dtype == array_2d.dtype
        assert info.shape == array_2d.shape
        assert info.mode == mode
        assert info.params == {
            k: v for k, v in kwargs.items() if k != "reversible"
        }

    def test_params_reproduce_stream(self, array_2d):
        """
        Header params passed back to compress reproduce the stream.
        """
        blob = compress(array_2d, tolerance=1e-3)
        info = stream_info(blob)
        assert compress(array_2d, **info.params) == blob

    @pytest.mark.parametrize(
        "buffer_type",
        [bytes, bytearray, memoryview, lambda b: np.frombuffer(b, "u1")],
    )
    def test_buffer_types(self, array_2d, buffer_type):
        """
        Any bytes-like buffer can be decompressed.
        """
        blob = compress(array_2d, reversible=True)
        np.testing.assert_array_equal(decompress(buffer_type(blob)), array_2d)

    @pytest.mark.parametrize("buffer", [b"", b"not a zfp stream", b"\0" * 64])
    def test_invalid_stream(self, buffer):
        """
        Buffers without a zfp header raise ValueError.
        """
        with pytest.raises(ValueError):
            decompress(buffer)

    def test_truncated_stream_is_safe(self, array_2d):
        """
        Truncated streams decode without reading past the buffer.
        """
        blob = compress(array_2d, tolerance=1e-6)
        out = decompress(blob[: len(blob) // 2])
        assert out.shape == array_2d.shape


MODE_KWARGS = [
    {"rate": 1},
    {"rate": 4.5},
    {"rate": 16},
    {"rate": 33},
    {"precision": 12},
    {"tolerance": 1e-4},
    {"reversible": True},
    {"minbits": 100, "maxbits": 300, "maxprec": 20},
]


class TestBoundedReads:
    """
    zfp does not bounds-check reads, so decompress either decodes a buffer
    long enough for any input or pads a copy of it.
    """

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    @pytest.mark.parametrize("kwargs", MODE_KWARGS, ids=str)
    def test_read_limit(self, shape, dtype, kwargs):
        """
        The read limit covers every valid stream and equals the length of a
        fixed-rate stream, so fixed-rate streams decode without a copy.
        """
        data = smooth_array(shape)
        if np.dtype(dtype).kind == "i":
            data = data * 2**20
        blob = compress(data.astype(dtype), **kwargs)
        limit = _core.read_limit(np.frombuffer(blob, np.uint8))
        if "rate" in kwargs:
            assert limit == len(blob)
        else:
            assert len(blob) <= limit

    @pytest.mark.parametrize("kwargs", MODE_KWARGS, ids=str)
    def test_corrupt_payload_is_safe(self, array_2d, kwargs):
        """
        Garbage after a valid header decodes to garbage, not a crash.
        """
        blob = compress(array_2d, **kwargs)
        noise = np.random.default_rng(0).bytes(len(blob) - 24)
        out = decompress(blob[:24] + noise)  # 24 bytes hold the largest header
        assert out.shape == array_2d.shape

    def test_truncated_fixed_rate_stream_is_safe(self, array_2d):
        """
        A fixed-rate stream that is too short is padded before decoding.
        """
        blob = compress(array_2d, rate=8)
        out = decompress(blob[: len(blob) // 2])
        assert out.shape == array_2d.shape

    @pytest.mark.parametrize("threads", [1, 4])
    @pytest.mark.parametrize("kwargs", MODE_KWARGS, ids=str)
    def test_truncated_and_corrupt_with_threads(
        self, array_2d, kwargs, threads
    ):
        """
        Bad input stays safe on the single- and multi-threaded paths.
        """
        blob = compress(array_2d, **kwargs)
        noise = np.random.default_rng(1).bytes(len(blob) - 24)
        for bad in (blob[: len(blob) // 3], blob[:24] + noise):
            assert decompress(bad, threads=threads).shape == array_2d.shape


# Shapes with several blocks per thread and partial edge blocks.
THREAD_SHAPES = [(1001,), (37, 211), (13, 9, 70), (5, 6, 7, 9)]
THREAD_COUNTS = [1, 2, 3, 8, 64]


class TestThreads:
    """
    Threads never change the results.
    """

    @pytest.mark.parametrize("shape", THREAD_SHAPES)
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    @pytest.mark.parametrize("kwargs", MODE_KWARGS, ids=str)
    def test_same_stream_and_values(self, shape, dtype, kwargs):
        """
        Every thread count writes the same stream and decodes the same values.
        """
        data = smooth_array(shape)
        if np.dtype(dtype).kind == "i":
            data = data * 2**20
        data = data.astype(dtype)
        blob = compress(data, threads=1, **kwargs)
        expected = decompress(blob, threads=1)
        for threads in THREAD_COUNTS:
            assert compress(data, threads=threads, **kwargs) == blob
            np.testing.assert_array_equal(
                decompress(blob, threads=threads), expected
            )

    def test_strided_input(self, array_2d):
        """
        Threads read strided input the same way as one thread.
        """
        view = array_2d[::2, ::-3]
        assert compress(view, tolerance=1e-4, threads=4) == compress(
            np.ascontiguousarray(view), tolerance=1e-4, threads=1
        )

    @pytest.mark.parametrize("kwargs", MODE_KWARGS, ids=str)
    def test_prefault_helper(self, monkeypatch, kwargs):
        """
        Decoding with the page-prefaulting helper thread gives the same values.
        """
        data = smooth_array((97, 61, 5))
        blob = compress(data, **kwargs)
        expected = decompress(blob, threads=1)
        monkeypatch.setattr(_core, "PREFAULT_MIN_BYTES", 0)
        np.testing.assert_array_equal(decompress(blob, threads=1), expected)

    def test_automatic_threads(self):
        """
        The default thread count gives the same stream as one thread.
        """
        data = smooth_array((512, 600))  # over 2 MiB: several threads
        blob = compress(data, rate=10)
        assert blob == compress(data, rate=10, threads=1)
        np.testing.assert_array_equal(
            decompress(blob), decompress(blob, threads=1)
        )

    @pytest.mark.parametrize("threads", [0, -1, 1.5, True, "2"])
    def test_invalid_thread_count(self, array_2d, threads):
        """
        Thread counts must be positive integers.
        """
        with pytest.raises((ValueError, TypeError)):
            compress(array_2d, rate=8, threads=threads)
        blob = compress(array_2d, rate=8)
        with pytest.raises((ValueError, TypeError)):
            decompress(blob, threads=threads)


class TestZfpyInterop:
    """
    Streams are interchangeable with LLNL's official zfpy bindings.
    """

    @pytest.fixture(autouse=True)
    def zfpy(self):
        """
        Skip if zfpy is not installed.
        """
        return pytest.importorskip("zfpy")

    @pytest.mark.parametrize(
        "kwargs", [{"rate": 8}, {"precision": 16}, {"tolerance": 1e-4}, {}]
    )
    def test_zfpy_reads_our_streams(self, zfpy, array_2d, kwargs):
        """
        zfpy decompresses zfpBind streams.
        """
        blob = compress(array_2d, **(kwargs or {"reversible": True}))
        np.testing.assert_array_equal(
            zfpy.decompress_numpy(blob), decompress(blob)
        )

    @pytest.mark.parametrize(
        "kwargs", [{"rate": 8}, {"precision": 16}, {"tolerance": 1e-4}, {}]
    )
    def test_we_read_zfpy_streams(self, zfpy, array_2d, kwargs):
        """
        zfpBind decompresses zfpy streams.
        """
        blob = zfpy.compress_numpy(array_2d, **kwargs)
        np.testing.assert_array_equal(
            decompress(blob), zfpy.decompress_numpy(blob)
        )
