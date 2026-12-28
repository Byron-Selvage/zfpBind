# Cython header file
# Includes declarations for the parts of the zfp C API and the zfpBind C++
# array wrapper (_zfparray.hpp) used by zfpbind._core.

from libcpp.string cimport string


# Functions & types we need from zfp's C API
cdef extern from "zfp.h" nogil:
    ctypedef unsigned int uint
    ctypedef int zfp_bool
    ctypedef unsigned long long uint64

    ctypedef enum zfp_type:
        zfp_type_none
        zfp_type_int32
        zfp_type_int64
        zfp_type_float
        zfp_type_double

    ctypedef enum zfp_mode:
        zfp_mode_null
        zfp_mode_expert
        zfp_mode_fixed_rate
        zfp_mode_fixed_precision
        zfp_mode_fixed_accuracy
        zfp_mode_reversible

    ctypedef struct bitstream:
        pass
    ctypedef struct zfp_stream:
        pass
    ctypedef struct zfp_field:
        pass

    enum:
        ZFP_HEADER_FULL
        ZFP_HEADER_MAX_BITS
        ZFP_MIN_BITS
        ZFP_MAX_BITS
        ZFP_MAX_PREC
        ZFP_MIN_EXP

    const char* ZFP_VERSION_STRING

    const size_t stream_word_bits

    bitstream* stream_open(void* buffer, size_t bytes)
    void stream_close(bitstream* stream)

    zfp_stream* zfp_stream_open(bitstream* stream)
    void zfp_stream_close(zfp_stream* zfp)
    void zfp_stream_set_bit_stream(zfp_stream* zfp, bitstream* stream)
    void zfp_stream_rewind(zfp_stream* zfp)
    size_t zfp_stream_maximum_size(const zfp_stream* zfp, const zfp_field* field)

    zfp_mode zfp_stream_compression_mode(const zfp_stream* zfp)
    double zfp_stream_rate(const zfp_stream* zfp, uint dims)
    uint zfp_stream_precision(const zfp_stream* zfp)
    double zfp_stream_accuracy(const zfp_stream* zfp)
    void zfp_stream_params(const zfp_stream* zfp, uint* minbits, uint* maxbits,
                           uint* maxprec, int* minexp)

    void zfp_stream_set_reversible(zfp_stream* zfp)
    double zfp_stream_set_rate(zfp_stream* zfp, double rate, zfp_type type,
                               uint dims, zfp_bool align)
    uint zfp_stream_set_precision(zfp_stream* zfp, uint precision)
    double zfp_stream_set_accuracy(zfp_stream* zfp, double tolerance)
    zfp_bool zfp_stream_set_params(zfp_stream* zfp, uint minbits, uint maxbits,
                                   uint maxprec, int minexp)

    zfp_field* zfp_field_alloc()
    void zfp_field_free(zfp_field* field)
    zfp_type zfp_field_type(const zfp_field* field)
    uint zfp_field_dimensionality(const zfp_field* field)
    size_t zfp_field_size(const zfp_field* field, size_t* size)
    size_t zfp_field_blocks(const zfp_field* field)
    uint zfp_field_precision(const zfp_field* field)
    void zfp_field_set_pointer(zfp_field* field, void* pointer)
    zfp_type zfp_field_set_type(zfp_field* field, zfp_type type)
    void zfp_field_set_size_1d(zfp_field* field, size_t nx)
    void zfp_field_set_size_2d(zfp_field* field, size_t nx, size_t ny)
    void zfp_field_set_size_3d(zfp_field* field, size_t nx, size_t ny, size_t nz)
    void zfp_field_set_size_4d(zfp_field* field, size_t nx, size_t ny, size_t nz,
                               size_t nw)
    void zfp_field_set_stride_1d(zfp_field* field, ptrdiff_t sx)
    void zfp_field_set_stride_2d(zfp_field* field, ptrdiff_t sx, ptrdiff_t sy)
    void zfp_field_set_stride_3d(zfp_field* field, ptrdiff_t sx, ptrdiff_t sy,
                                 ptrdiff_t sz)
    void zfp_field_set_stride_4d(zfp_field* field, ptrdiff_t sx, ptrdiff_t sy,
                                 ptrdiff_t sz, ptrdiff_t sw)

    size_t zfp_compress(zfp_stream* zfp, const zfp_field* field)
    size_t zfp_decompress(zfp_stream* zfp, zfp_field* field)
    size_t zfp_write_header(zfp_stream* zfp, const zfp_field* field, uint mask)
    size_t zfp_read_header(zfp_stream* zfp, zfp_field* field, uint mask)


# Our wrapper over zfp's C++ arrays
cdef extern from "_zfparray.hpp" namespace "zfpbind":
    cdef cppclass ArrayBase:
        int ndim()
        zfp_type scalar_type()
        void shape(size_t* out)
        double rate()
        size_t compressed_size()
        size_t cache_size()
        void set_cache_size(size_t bytes) except +
        void flush_cache() except +
        void read_box(const size_t* lo, const size_t* hi, void* out) except +
        void write_box(const size_t* lo, const size_t* hi, const void* data) except +
        void write_points(size_t n, const size_t* coords, const void* values) except +
        string serialize() except +

    ArrayBase* create(zfp_type type, int ndim, const size_t* shape, double rate,
                      size_t cache_size) except +
    ArrayBase* deserialize(const char* data, size_t size, size_t cache_size) except +


# Parallel stream drivers
cdef extern from "_zfpstream.hpp" namespace "zfpbind" nogil:
    size_t stream_compress "zfpbind::compress" (
        zfp_stream* zfp, const zfp_field* field, unsigned threads) except +
    void stream_decompress "zfpbind::decompress" (
        zfp_stream* zfp, const zfp_field* field, const unsigned char* data,
        size_t n, size_t header_bits, size_t maxbits, bint fixed_rate,
        unsigned threads, bint prefault) except +
