// Block-level drivers for zfp's stream API, used by zfpbind._core.
//
// These loops replace zfp_compress() / zfp_decompress() (src/template/
// compress.c, decompress.c and ompcompress.c) with the same block order and
// the same per-block functions from zfp's public API, so the streams are
// bit-for-bit identical to zfp's. Adds:
//
// * Compression in any mode on several threads. Each thread encodes a range
//   of blocks into its own bit stream and the streams are joined bit for bit.
// * Decompression of fixed-rate streams on several threads. Block i starts at
//   a known bit offset, so each thread seeks to its first block.
// * Decompression in place without padding the whole input. zfp does not
//   bounds-check reads, but no block reads more than maxbits bits, so the
//   decoder reads the caller's buffer until fewer than maxbits bits are left
//   and then switches to a small zero-padded copy of the rest.
// * Page faults on the output buffer taken by a helper thread ahead of the
//   single-threaded decoder.
//

#ifndef ZFPBIND_ZFPSTREAM_HPP
#define ZFPBIND_ZFPSTREAM_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#include "zfp.h"

namespace zfpbind {

// ---------------------------------------------------------------------------
// Overloads over zfp's per-type, per-dimension block functions.

#define ZFPBIND_BLOCK_OPS(T, S)                                                         \
  inline void encode_full(zfp_stream* z, const T* p, const ptrdiff_t* s, unsigned d) {  \
    switch (d) {                                                                        \
      case 1: zfp_encode_block_strided_##S##_1(z, p, s[0]); break;                      \
      case 2: zfp_encode_block_strided_##S##_2(z, p, s[0], s[1]); break;                \
      case 3: zfp_encode_block_strided_##S##_3(z, p, s[0], s[1], s[2]); break;          \
      default: zfp_encode_block_strided_##S##_4(z, p, s[0], s[1], s[2], s[3]); break;   \
    }                                                                                   \
  }                                                                                     \
  inline void encode_part(zfp_stream* z, const T* p, const size_t* c, const ptrdiff_t* s, \
                          unsigned d) {                                                 \
    switch (d) {                                                                        \
      case 1: zfp_encode_partial_block_strided_##S##_1(z, p, c[0], s[0]); break;        \
      case 2: zfp_encode_partial_block_strided_##S##_2(z, p, c[0], c[1], s[0], s[1]);   \
        break;                                                                          \
      case 3: zfp_encode_partial_block_strided_##S##_3(z, p, c[0], c[1], c[2], s[0],    \
                                                       s[1], s[2]); break;              \
      default: zfp_encode_partial_block_strided_##S##_4(z, p, c[0], c[1], c[2], c[3],   \
                                                        s[0], s[1], s[2], s[3]); break; \
    }                                                                                   \
  }                                                                                     \
  inline void decode_full(zfp_stream* z, T* p, const ptrdiff_t* s, unsigned d) {        \
    switch (d) {                                                                        \
      case 1: zfp_decode_block_strided_##S##_1(z, p, s[0]); break;                      \
      case 2: zfp_decode_block_strided_##S##_2(z, p, s[0], s[1]); break;                \
      case 3: zfp_decode_block_strided_##S##_3(z, p, s[0], s[1], s[2]); break;          \
      default: zfp_decode_block_strided_##S##_4(z, p, s[0], s[1], s[2], s[3]); break;   \
    }                                                                                   \
  }                                                                                     \
  inline void decode_part(zfp_stream* z, T* p, const size_t* c, const ptrdiff_t* s,     \
                          unsigned d) {                                                 \
    switch (d) {                                                                        \
      case 1: zfp_decode_partial_block_strided_##S##_1(z, p, c[0], s[0]); break;        \
      case 2: zfp_decode_partial_block_strided_##S##_2(z, p, c[0], c[1], s[0], s[1]);   \
        break;                                                                          \
      case 3: zfp_decode_partial_block_strided_##S##_3(z, p, c[0], c[1], c[2], s[0],    \
                                                       s[1], s[2]); break;              \
      default: zfp_decode_partial_block_strided_##S##_4(z, p, c[0], c[1], c[2], c[3],   \
                                                        s[0], s[1], s[2], s[3]); break; \
    }                                                                                   \
  }

ZFPBIND_BLOCK_OPS(int32, int32)
ZFPBIND_BLOCK_OPS(int64, int64)
ZFPBIND_BLOCK_OPS(float, float)
ZFPBIND_BLOCK_OPS(double, double)
#undef ZFPBIND_BLOCK_OPS

// ---------------------------------------------------------------------------
// Field geometry in zfp order (x fastest), with zfp's default strides.

struct Grid {
  unsigned dims;
  size_t n[4];      // values per dimension
  ptrdiff_t s[4];   // strides in values
  size_t m[4];      // blocks per dimension
  size_t blocks;

  explicit Grid(const zfp_field* f) {
    dims = zfp_field_dimensionality(f);
    const size_t size[4] = {f->nx, f->ny, f->nz, f->nw};
    const ptrdiff_t stride[4] = {f->sx, f->sy, f->sz, f->sw};
    ptrdiff_t contiguous = 1;
    blocks = 1;
    for (unsigned i = 0; i < 4; i++) {
      n[i] = i < dims ? size[i] : 1;
      s[i] = i < dims && stride[i] ? stride[i] : contiguous;
      m[i] = (n[i] + 3) / 4;
      contiguous *= (ptrdiff_t)n[i];
      blocks *= m[i];
    }
  }
};

// Run fn(block, data pointer, partial-block counts or nullptr) for blocks
// [b0, b1) in zfp's order.
template <typename T, typename Fn>
void for_blocks(const Grid& g, T* data, size_t b0, size_t b1, Fn fn) {
  size_t b[4];
  size_t rest = b0;
  for (unsigned i = 0; i < 4; i++) {
    b[i] = rest % g.m[i];
    rest /= g.m[i];
  }
  for (size_t k = b0; k < b1; k++) {
    T* p = data;
    size_t c[4];
    bool partial = false;
    for (unsigned i = 0; i < g.dims; i++) {
      size_t x = 4 * b[i];
      p += g.s[i] * (ptrdiff_t)x;
      c[i] = std::min<size_t>(g.n[i] - x, 4);
      partial |= c[i] < 4;
    }
    if (!fn(k, p, partial ? c : nullptr))
      return;
    for (unsigned i = 0; i < 4 && ++b[i] == g.m[i]; i++)
      b[i] = 0;
  }
}

// ---------------------------------------------------------------------------
// Threads.

// Run task(0) ... task(tasks - 1) on up to `threads` threads, the calling
// thread included. Tasks are handed out in order as threads become free.
template <typename Task>
void parallel_for(size_t tasks, unsigned threads, Task task) {
  std::atomic<size_t> next(0);
  auto worker = [&]() {
    for (size_t t; (t = next.fetch_add(1)) < tasks;)
      task(t);
  };
  std::vector<std::thread> pool;
  unsigned extra = (unsigned)std::min<size_t>(threads, tasks);
  for (unsigned i = 1; i < extra; i++) {
    try {
      pool.emplace_back(worker);
    } catch (...) {
      break;  // run the rest on the threads already started
    }
  }
  worker();
  for (auto& t : pool)
    t.join();
}

// Writes one byte per page of [begin, end) ahead of a single-threaded
// decoder, so that the decoder doesn't take the page faults. The decoder
// calls wait(offset) before writing below `offset`; the helper only ever
// writes at or above the offset it has published, so the two never touch
// the same byte.
class Prefaulter {
 public:
  Prefaulter(unsigned char* begin, size_t bytes) : begin_(begin), bytes_(bytes), done_(0) {
    try {
      thread_ = std::thread([this]() { run(); });
    } catch (...) {
      done_.store(bytes_);  // no helper: the decoder takes its own faults
    }
  }
  ~Prefaulter() {
    stop_.store(true);
    if (thread_.joinable())
      thread_.join();
  }
  void wait(size_t offset) {
    offset = std::min(offset, bytes_);
    while (done_.load(std::memory_order_acquire) < offset)
      std::this_thread::yield();
  }

 private:
  void run() {
    const size_t page = 4096;
    const size_t step = 64 * page;  // publish progress every 256 KiB
    volatile unsigned char* p = begin_;
    for (size_t off = 0; off < bytes_ && !stop_.load(std::memory_order_relaxed);) {
      size_t end = std::min(off + step, bytes_);
      for (size_t q = off; q < end; q += page)
        p[q] = 0;
      off = end;
      done_.store(off, std::memory_order_release);
    }
    done_.store(bytes_, std::memory_order_release);
  }

  unsigned char* begin_;
  size_t bytes_;
  std::atomic<size_t> done_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// ---------------------------------------------------------------------------
// Compression.

template <typename T>
size_t compress_impl(zfp_stream* zfp, const zfp_field* field, unsigned threads) {
  const Grid g(field);
  const T* data = static_cast<const T*>(field->data);
  bitstream* dst = zfp_stream_bit_stream(zfp);
  size_t chunks = std::min<size_t>(threads, g.blocks);

  if (chunks <= 1) {
    for_blocks(g, data, 0, g.blocks, [&](size_t, const T* p, const size_t* c) {
      if (c)
        encode_part(zfp, p, c, g.s, g.dims);
      else
        encode_full(zfp, p, g.s, g.dims);
      return true;
    });
  } else {
    // Largest stream a chunk of n blocks can produce==
    size_t n = 4 * ((g.blocks + chunks - 1) / chunks);
    zfp_field f = *field;
    switch (g.dims) {
      case 1: f.nx = n; break;
      case 2: f.nx = 4; f.ny = n; break;
      case 3: f.nx = 4; f.ny = 4; f.nz = n; break;
      default: f.nx = 4; f.ny = 4; f.nz = 4; f.nw = n; break;
    }
    size_t capacity = zfp_stream_maximum_size(zfp, &f);
    std::vector<void*> buffers(chunks, nullptr);
    std::vector<bitstream*> streams(chunks, nullptr);
    struct Cleanup {
      std::vector<void*>& b;
      std::vector<bitstream*>& s;
      ~Cleanup() {
        for (size_t i = 0; i < b.size(); i++) {
          if (s[i]) stream_close(s[i]);
          std::free(b[i]);
        }
      }
    } cleanup{buffers, streams};
    for (size_t i = 0; i < chunks; i++) {
      buffers[i] = std::malloc(capacity);
      if (!buffers[i])
        throw std::bad_alloc();
      streams[i] = stream_open(buffers[i], capacity);
      if (!streams[i])
        throw std::bad_alloc();
    }
    parallel_for(chunks, threads, [&](size_t i) {
      zfp_stream local = *zfp;
      zfp_stream_set_bit_stream(&local, streams[i]);
      size_t b0 = (size_t)((uint64_t)g.blocks * i / chunks);
      size_t b1 = (size_t)((uint64_t)g.blocks * (i + 1) / chunks);
      for_blocks(g, data, b0, b1, [&](size_t, const T* p, const size_t* c) {
        if (c)
          encode_part(&local, p, c, g.s, g.dims);
        else
          encode_full(&local, p, g.s, g.dims);
        return true;
      });
    });
    // join the chunk streams bit for bit
    for (size_t i = 0; i < chunks; i++) {
      bitstream_size bits = stream_wtell(streams[i]);
      stream_flush(streams[i]);
      stream_rewind(streams[i]);
      stream_copy(dst, streams[i], bits);
    }
  }
  stream_flush(dst);
  return stream_size(dst);
}

// Compress `field` into the stream of `zfp`, whose header has already been
// written. Returns the stream size in bytes.
inline size_t compress(zfp_stream* zfp, const zfp_field* field, unsigned threads) {
  switch (zfp_field_type(field)) {
    case zfp_type_int32: return compress_impl<int32>(zfp, field, threads);
    case zfp_type_int64: return compress_impl<int64>(zfp, field, threads);
    case zfp_type_float: return compress_impl<float>(zfp, field, threads);
    case zfp_type_double: return compress_impl<double>(zfp, field, threads);
    default: return 0;
  }
}

// ---------------------------------------------------------------------------
// Decompression.

// RAII owner of a bit stream and, optionally, the buffer behind it.
struct OwnedStream {
  bitstream* stream = nullptr;
  void* buffer = nullptr;
  OwnedStream() = default;
  OwnedStream(const OwnedStream&) = delete;
  OwnedStream& operator=(const OwnedStream&) = delete;
  ~OwnedStream() {
    if (stream) stream_close(stream);
    std::free(buffer);
  }
};

// Decode blocks [0, blocks) one after another from `data` (n bytes, the
// header already read, `header_bits` long). No block reads more than
// `maxbits` bits.
template <typename T>
void decompress_serial(zfp_stream* zfp, const Grid& g, T* out, const unsigned char* data,
                       size_t n, size_t header_bits, size_t maxbits, bool prefault) {
  OwnedStream source, tail;
  source.stream = stream_open(const_cast<unsigned char*>(data), n);
  if (!source.stream)
    throw std::bad_alloc();
  stream_rseek(source.stream, header_bits);
  zfp_stream_set_bit_stream(zfp, source.stream);
  // the reader fetches whole words, so only whole words of `data` are safe
  const uint64_t safe_bits = (uint64_t)(n / 8) * 64;

  // NumPy's axis 0 (zfp's slowest axis) splits the output into slabs of
  // 4 rows, decoded in order. The C-contiguous output is one block of memory.
  const unsigned last = g.dims - 1;
  const size_t row_bytes = sizeof(T) * (size_t)g.s[last];
  const size_t slab_blocks = g.blocks / g.m[last];
  const size_t out_bytes = row_bytes * g.n[last];
  Prefaulter* helper = nullptr;
  struct HelperOwner {
    Prefaulter*& p;
    ~HelperOwner() { delete p; }
  } owner{helper};
  if (prefault)
    helper = new Prefaulter(reinterpret_cast<unsigned char*>(out), out_bytes);

  for_blocks(g, out, 0, g.blocks, [&](size_t k, T* p, const size_t* c) {
    if (!tail.stream && stream_rtell(zfp_stream_bit_stream(zfp)) + maxbits > safe_bits) {
      // Fewer than maxbits readable bits left: continue from a zero-padded
      // copy of the rest of the stream, large enough for the worst case.
      uint64_t pos = stream_rtell(zfp_stream_bit_stream(zfp));
      size_t word = (size_t)(pos / 64);
      uint64_t bits = pos - 64 * (uint64_t)word + (uint64_t)(g.blocks - k) * maxbits;
      size_t bytes = (size_t)((bits + 63) / 64 * 8);
      tail.buffer = std::calloc(bytes, 1);
      if (!tail.buffer)
        throw std::bad_alloc();
      size_t left = n > 8 * word ? n - 8 * word : 0;
      std::memcpy(tail.buffer, data + 8 * word, std::min(left, bytes));
      tail.stream = stream_open(tail.buffer, bytes);
      if (!tail.stream)
        throw std::bad_alloc();
      stream_rseek(tail.stream, pos - 64 * (uint64_t)word);
      zfp_stream_set_bit_stream(zfp, tail.stream);
    }
    if (helper && k % slab_blocks == 0)
      helper->wait(row_bytes * 4 * (k / slab_blocks + 1));
    if (c)
      decode_part(zfp, p, c, g.s, g.dims);
    else
      decode_full(zfp, p, g.s, g.dims);
    return true;
  });
}

// Fixed-rate stream: every block is exactly `maxbits` bits, so threads decode
// separate block ranges. `data` must hold the whole stream (n >= the read
// limit).
template <typename T>
void decompress_fixed_rate(zfp_stream* zfp, const Grid& g, T* out, const unsigned char* data,
                           size_t n, size_t header_bits, size_t maxbits, unsigned threads) {
  size_t chunks = std::min<size_t>(threads, g.blocks);
  std::vector<OwnedStream> streams(chunks);
  for (auto& s : streams) {
    s.stream = stream_open(const_cast<unsigned char*>(data), n);
    if (!s.stream)
      throw std::bad_alloc();
  }
  parallel_for(chunks, threads, [&](size_t i) {
    size_t b0 = (size_t)((uint64_t)g.blocks * i / chunks);
    size_t b1 = (size_t)((uint64_t)g.blocks * (i + 1) / chunks);
    stream_rseek(streams[i].stream, header_bits + (uint64_t)b0 * maxbits);
    zfp_stream local = *zfp;
    zfp_stream_set_bit_stream(&local, streams[i].stream);
    for_blocks(g, out, b0, b1, [&](size_t, T* p, const size_t* c) {
      if (c)
        decode_part(&local, p, c, g.s, g.dims);
      else
        decode_full(&local, p, g.s, g.dims);
      return true;
    });
  });
}

template <typename T>
void decompress_impl(zfp_stream* zfp, const zfp_field* field, const unsigned char* data,
                     size_t n, size_t header_bits, size_t maxbits, bool fixed_rate,
                     unsigned threads, bool prefault) {
  const Grid g(field);
  T* out = static_cast<T*>(field->data);
  if (fixed_rate && threads > 1 && g.blocks > 1)
    decompress_fixed_rate(zfp, g, out, data, n, header_bits, maxbits, threads);
  else
    decompress_serial(zfp, g, out, data, n, header_bits, maxbits, prefault);
}

// Decompress the stream in `data` (n bytes) into the C-contiguous array at
// field->data. `zfp` and `field` hold the parsed header, `header_bits` long;
// no block may read more than `maxbits` bits. Fixed-rate streams use up to
// `threads` threads and need n to cover the whole stream.
inline void decompress(zfp_stream* zfp, const zfp_field* field, const unsigned char* data,
                       size_t n, size_t header_bits, size_t maxbits, bool fixed_rate,
                       unsigned threads, bool prefault) {
  switch (zfp_field_type(field)) {
    case zfp_type_int32:
      decompress_impl<int32>(zfp, field, data, n, header_bits, maxbits, fixed_rate, threads, prefault);
      break;
    case zfp_type_int64:
      decompress_impl<int64>(zfp, field, data, n, header_bits, maxbits, fixed_rate, threads, prefault);
      break;
    case zfp_type_float:
      decompress_impl<float>(zfp, field, data, n, header_bits, maxbits, fixed_rate, threads, prefault);
      break;
    default:
      decompress_impl<double>(zfp, field, data, n, header_bits, maxbits, fixed_rate, threads, prefault);
      break;
  }
}

}  // namespace zfpbind

#endif  // ZFPBIND_ZFPSTREAM_HPP
