// Type-erased wrapper around zfp's fixed-rate compressed arrays
// (zfp::array1f ... zfp::array4d) so Cython only has to bind one class.
//
// All compression, caching and (de)serialization is done by zfp itself. This
// file just adapts zfp's per-dimension API to N-d boxes in NumPy (C) order.
// NumPy axis 0 is the slowest varying axis, while zfp's x axis is the fastest,
// so NumPy shape (d0, d1, d2) maps to zfp (nx, ny, nz) = (d2, d1, d0).

#ifndef ZFPBIND_ZFPARRAY_HPP
#define ZFPBIND_ZFPARRAY_HPP

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include "zfp.h"
#include "zfp/array1.hpp"
#include "zfp/array2.hpp"
#include "zfp/array3.hpp"
#include "zfp/array4.hpp"

namespace zfpbind {

// Size in bytes of the (short) header zfp writes for a compressed array.
static const size_t HEADER_BYTES =
  (ZFP_MAGIC_BITS + ZFP_META_BITS + ZFP_MODE_SHORT_BITS + 7) / 8;

// Per-dimensionality construction and element access. ``n`` and ``ix`` are in
// zfp order (x first).
template <int D> struct Access;

template <> struct Access<1> {
  template <class A> static A* make(const size_t* n, double rate, size_t cache)
  { return new A(n[0], rate, 0, cache); }
  template <class A> static typename A::value_type get(const A& a, const size_t* ix)
  { return a(ix[0]); }
  template <class A> static void set(A& a, const size_t* ix, typename A::value_type v)
  { a(ix[0]) = v; }
};

template <> struct Access<2> {
  template <class A> static A* make(const size_t* n, double rate, size_t cache)
  { return new A(n[0], n[1], rate, 0, cache); }
  template <class A> static typename A::value_type get(const A& a, const size_t* ix)
  { return a(ix[0], ix[1]); }
  template <class A> static void set(A& a, const size_t* ix, typename A::value_type v)
  { a(ix[0], ix[1]) = v; }
};

template <> struct Access<3> {
  template <class A> static A* make(const size_t* n, double rate, size_t cache)
  { return new A(n[0], n[1], n[2], rate, 0, cache); }
  template <class A> static typename A::value_type get(const A& a, const size_t* ix)
  { return a(ix[0], ix[1], ix[2]); }
  template <class A> static void set(A& a, const size_t* ix, typename A::value_type v)
  { a(ix[0], ix[1], ix[2]) = v; }
};

template <> struct Access<4> {
  template <class A> static A* make(const size_t* n, double rate, size_t cache)
  { return new A(n[0], n[1], n[2], n[3], rate, 0, cache); }
  template <class A> static typename A::value_type get(const A& a, const size_t* ix)
  { return a(ix[0], ix[1], ix[2], ix[3]); }
  template <class A> static void set(A& a, const size_t* ix, typename A::value_type v)
  { a(ix[0], ix[1], ix[2], ix[3]) = v; }
};

// Extent of zfp axis ``k`` (0 = x). zfp arrays only define size_y() etc. for
// the dimensions they have, hence the specializations.
template <class A, int D> struct Dims;
template <class A> struct Dims<A, 1> { static size_t get(const A& a, int) { return a.size_x(); } };
template <class A> struct Dims<A, 2> {
  static size_t get(const A& a, int k) { return k == 0 ? a.size_x() : a.size_y(); }
};
template <class A> struct Dims<A, 3> {
  static size_t get(const A& a, int k) { return k == 0 ? a.size_x() : k == 1 ? a.size_y() : a.size_z(); }
};
template <class A> struct Dims<A, 4> {
  static size_t get(const A& a, int k)
  { return k == 0 ? a.size_x() : k == 1 ? a.size_y() : k == 2 ? a.size_z() : a.size_w(); }
};

// Dimension- and type-independent interface used from Cython. All index
// arguments (lo, hi, shape, coords) are in NumPy order.
class ArrayBase {
public:
  virtual ~ArrayBase() {}
  virtual int ndim() const = 0;
  virtual zfp_type scalar_type() const = 0;
  virtual void shape(size_t* out) const = 0;
  virtual double rate() const = 0;
  virtual size_t compressed_size() const = 0;
  virtual size_t cache_size() const = 0;
  virtual void set_cache_size(size_t bytes) = 0;
  virtual void flush_cache() = 0;
  // Read the box [lo, hi) into a C-contiguous buffer of the box's shape.
  virtual void read_box(const size_t* lo, const size_t* hi, void* out) = 0;
  // Write a C-contiguous buffer of the box's shape into the box [lo, hi).
  virtual void write_box(const size_t* lo, const size_t* hi, const void* in) = 0;
  // Write ``n`` individual elements; ``coords`` is (n, ndim) row-major.
  virtual void write_points(size_t n, const size_t* coords, const void* values) = 0;
  // zfp array header followed by the compressed data.
  virtual std::string serialize() = 0;
};

template <class A, int D>
class ArrayImpl : public ArrayBase {
public:
  typedef typename A::value_type T;

  explicit ArrayImpl(A* array) : a(array) {}
  ~ArrayImpl() { delete a; }

  int ndim() const { return D; }
  zfp_type scalar_type() const { return a->scalar_type(); }

  void shape(size_t* out) const
  {
    for (int k = 0; k < D; k++)
      out[D - 1 - k] = Dims<A, D>::get(*a, k);
  }

  double rate() const { return a->rate(); }
  size_t compressed_size() const { return a->compressed_size(); }
  size_t cache_size() const { return a->cache_size(); }
  void set_cache_size(size_t bytes) { a->set_cache_size(bytes); }
  void flush_cache() { a->flush_cache(); }

  void read_box(const size_t* lo, const size_t* hi, void* out)
  {
    T* p = static_cast<T*>(out);
    if (is_full(lo, hi)) {
      a->get(p);
      return;
    }
    size_t cur[4], ix[4];
    const size_t total = box_size(lo, hi, cur);
    for (size_t n = 0; n < total; n++) {
      to_zfp(cur, ix);
      p[n] = Access<D>::get(*a, ix);
      advance(cur, lo, hi);
    }
  }

  void write_box(const size_t* lo, const size_t* hi, const void* in)
  {
    const T* p = static_cast<const T*>(in);
    if (is_full(lo, hi)) {
      a->set(p);
      return;
    }
    size_t cur[4], ix[4];
    const size_t total = box_size(lo, hi, cur);
    for (size_t n = 0; n < total; n++) {
      to_zfp(cur, ix);
      Access<D>::set(*a, ix, p[n]);
      advance(cur, lo, hi);
    }
  }

  void write_points(size_t n, const size_t* coords, const void* values)
  {
    const T* p = static_cast<const T*>(values);
    size_t ix[4];
    for (size_t i = 0; i < n; i++) {
      to_zfp(coords + i * D, ix);
      Access<D>::set(*a, ix, p[i]);
    }
  }

  std::string serialize()
  {
    typename A::header h(*a);
    const size_t hsize = h.size_bytes(ZFP_DATA_HEADER);
    const size_t csize = a->compressed_size();
    const void* data = a->compressed_data(); // flushes the cache
    std::string out(hsize + csize, '\0');
    std::memcpy(&out[0], h.data(), hsize);
    std::memcpy(&out[hsize], data, csize);
    return out;
  }

private:
  A* a;

  static void to_zfp(const size_t* numpy_ix, size_t* zfp_ix)
  {
    for (int k = 0; k < D; k++)
      zfp_ix[k] = numpy_ix[D - 1 - k];
  }

  bool is_full(const size_t* lo, const size_t* hi) const
  {
    size_t s[4];
    shape(s);
    for (int k = 0; k < D; k++)
      if (lo[k] != 0 || hi[k] != s[k])
        return false;
    return true;
  }

  static size_t box_size(const size_t* lo, const size_t* hi, size_t* cur)
  {
    size_t total = 1;
    for (int k = 0; k < D; k++) {
      cur[k] = lo[k];
      total *= hi[k] - lo[k];
    }
    return total;
  }

  // Step ``cur`` through the box in C order (last axis fastest).
  static void advance(size_t* cur, const size_t* lo, const size_t* hi)
  {
    for (int k = D - 1; k >= 0; k--) {
      if (++cur[k] < hi[k])
        return;
      cur[k] = lo[k];
    }
  }
};

template <class A, int D>
ArrayBase* make_array(const size_t* shape, double rate, size_t cache_size)
{
  size_t n[4];
  for (int k = 0; k < D; k++)
    n[k] = shape[D - 1 - k];
  return new ArrayImpl<A, D>(Access<D>::template make<A>(n, rate, cache_size));
}

template <class A, int D>
ArrayBase* load_array(const zfp::array::header& h, const char* data, size_t size, size_t cache_size)
{
  A* a = new A(h);
  if (a->compressed_size() != size) {
    delete a;
    throw std::invalid_argument("compressed data size does not match the zfp array header");
  }
  std::memcpy(a->compressed_data(), data, size);
  if (cache_size)
    a->set_cache_size(cache_size);
  return new ArrayImpl<A, D>(a);
}

// Create a zero-initialized fixed-rate array. ``shape`` is in NumPy order.
inline ArrayBase* create(zfp_type type, int ndim, const size_t* shape, double rate, size_t cache_size)
{
  const bool f = type == zfp_type_float;
  if (type != zfp_type_float && type != zfp_type_double)
    throw std::invalid_argument("zfp compressed arrays support only float32 and float64");
  switch (ndim) {
    case 1: return f ? make_array<zfp::array1f, 1>(shape, rate, cache_size) : make_array<zfp::array1d, 1>(shape, rate, cache_size);
    case 2: return f ? make_array<zfp::array2f, 2>(shape, rate, cache_size) : make_array<zfp::array2d, 2>(shape, rate, cache_size);
    case 3: return f ? make_array<zfp::array3f, 3>(shape, rate, cache_size) : make_array<zfp::array3d, 3>(shape, rate, cache_size);
    case 4: return f ? make_array<zfp::array4f, 4>(shape, rate, cache_size) : make_array<zfp::array4d, 4>(shape, rate, cache_size);
    default: throw std::invalid_argument("zfp compressed arrays support only 1 to 4 dimensions");
  }
}

// Rebuild an array from the bytes produced by ArrayBase::serialize().
inline ArrayBase* deserialize(const char* data, size_t size, size_t cache_size)
{
  if (size < HEADER_BYTES)
    throw std::invalid_argument("buffer is too small to hold a zfp array header");
  // zfp's header parser does not depend on the array type it is declared in.
  zfp::array1d::header h(data, HEADER_BYTES);
  const char* body = data + HEADER_BYTES;
  const size_t n = size - HEADER_BYTES;
  const bool f = h.scalar_type() == zfp_type_float;
  if (h.scalar_type() != zfp_type_float && h.scalar_type() != zfp_type_double)
    throw std::invalid_argument("zfp compressed arrays support only float32 and float64");
  switch (h.dimensionality()) {
    case 1: return f ? load_array<zfp::array1f, 1>(h, body, n, cache_size) : load_array<zfp::array1d, 1>(h, body, n, cache_size);
    case 2: return f ? load_array<zfp::array2f, 2>(h, body, n, cache_size) : load_array<zfp::array2d, 2>(h, body, n, cache_size);
    case 3: return f ? load_array<zfp::array3f, 3>(h, body, n, cache_size) : load_array<zfp::array3d, 3>(h, body, n, cache_size);
    case 4: return f ? load_array<zfp::array4f, 4>(h, body, n, cache_size) : load_array<zfp::array4d, 4>(h, body, n, cache_size);
    default: throw std::invalid_argument("zfp header has an unsupported dimensionality");
  }
}

} // namespace zfpbind

#endif
