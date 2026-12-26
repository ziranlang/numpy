#include "../bytes/ieee754.h"

/* Bit-preserving scalar packing for byte views and array I/O. */
static int np_word_size(Value name) {
  int size = np_dtype_bytes(name);
  if (size < 1 || size > 8 || np_kind(name) == 'c' || np_kind(name) == 'O') {
    py_throw("TypeError", "unsupported binary dtype");
  }
  return size;
}

static void np_pack(uint8_t *buf, Value name, Value val) {
  int n = np_word_size(name);
  double x = zx_number(val);
  if (np_kind(name) == 'f') {
    ziran_pack_float(buf, x, n);
    return;
  }
  uint64_t bits = x < 0 ? (uint64_t)(int64_t)x : (uint64_t)x;
  for (int i = 0; i < n; i++) {
    buf[i] = (uint8_t)(bits >> (8 * i));
  }
}

static Value np_unpack(const uint8_t *buf, Value name) {
  int n = np_word_size(name);
  if (np_kind(name) == 'f') {
    return zx(ziran_unpack_float(buf, n));
  }
  uint64_t u = 0;
  for (int j = n - 1; j >= 0; j--) {
    u = (u << 8) | buf[j];
  }
  int k = np_kind(name);
  if (k == 'b') {
    return zx_bool(u != 0);
  }
  if (k == 'i' && (buf[n - 1] & 128)) {
    if (n < 8) {
      u |= ~(uint64_t)0 << (8 * n);
    }
    return zx((double)(int64_t)u);
  }
  return zx((double)u);
}

static int np_rec_width(Value d);
static void np_rec_encode(Value bytes, int at, Value d, Value v, int swap);
static int nio_mul(int a, int b);

static Value np_bytes(Value a) {
  Value data = zx_get(a, "_data"), name = np_dtype_name(a);
  if (!py_absent(zx_get(a, "_column"))) {
    Value dtype = zx_get(a, "dtype");
    int size = np_rec_width(dtype);
    Value raw = zxv_new_bytes(zx(nio_mul(size, zx_length(data))));
    for (int i = 0; i < zx_length(data); i++) {
      np_rec_encode(raw, i * size, dtype, zx_get(data, i), 0);
    }
    return raw;
  }
  int width = np_word_size(name), n = zx_length(data);
  if (n > 2147483647 / width) {
    py_throw("OverflowError", "array too large");
  }
  Value out = zxv_new_bytes(zx(n * width));
  for (int i = 0; i < n; i++) {
    uint8_t buf[8];
    np_pack(buf, name, zx_get(data, i));
    for (int j = 0; j < width; j++) {
      zx_set(out, i * width + j, buf[j]);
    }
  }
  return out;
}

static Value np_buffer(Value buffer, Value type, int count, int offset) {
  Value name = np_dtype_name(type);
  int width = np_word_size(name);
  buffer = py_contiguous_bytes(buffer);
  int n = zx_length(buffer);
  if (offset < 0 || offset > n || (count < 0 && (n - offset) % width) ||
      count > (n - offset) / width) {
    py_throw("ValueError", "buffer size or offset does not match dtype");
  }
  if (count < 0) {
    count = (n - offset) / width;
  }
  Value data = zx_array();
  for (int i = 0; i < count; i++) {
    uint8_t b[8];
    for (int j = 0; j < width; j++) {
      b[j] = np_dim(buffer, offset + i * width + j);
    }
    zx_set(data, i, np_unpack(b, name));
  }
  return np_make(data, py_tuple_from_array(zx_list(count)), name);
}

static void np_attach_operators(Value a);

static Value np_io_method(Value arr, Value op, Value args);

static Value np_matrix_ptp(Value a, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value axis = py_arg(args, argc, 0, kw, "axis", zx_null());
  Value result = np_reduce_axis(zx("ptp"), py_list_concat(zx_list(a), args));
  if (py_absent(axis) || !np_is_array(result) || zx_length(np_dims(result)) != 1) {
    return result;
  }
  return np_expand(result, np_axis(zx_number(axis), 2));
}

static Value np_method(Value ctx, Value args) {
  Value a = zx_get(ctx, 0), op = zx_get(ctx, 1), all = py_list_concat(zx_list(a), args),
        s = np_dims(a), data = zx_get(a, "_data"), name = np_dtype_name(a),
        x = zx_get(args, 0), y = zx_get(args, 1);
  int rank = zx_length(s), n = zx_length(data);
  if (zx_equal(op, "dump") || zx_equal(op, "dumps") || zx_equal(op, "tofile")) {
    return np_io_method(a, op, args);
  }
  if (zx_equal(op, "T")) {
    return np_layout(zx("transpose"), all);
  }
  if (zx_equal(op, "mT")) {
    return np_layout(zx("swapaxes"), zx_list(a, -2, -1));
  }
  if (zx_equal(op, "to_device")) {
    if (!zx_equal(x, "cpu")) {
      py_throw("ValueError", "device must be cpu");
    }
    return a;
  }
  if (zx_equal(op, "item")) {
    if (!zx_length(args) && n != 1) {
      py_throw("ValueError", "can only convert an array of size 1");
    }
    if (zx_length(args) > 1 || zxv_is_array(x)) {
      return np_getitem(a,
                        zx_list(zx_length(args) > 1 ? py_tuple_from_array(args) : x));
    }
    return np_scalar(name,
                     zx_get(data, py_absent(x) ? 0 : np_normalize(zx_number(x), n)));
  }
  if (zx_equal(op, "astype") || zx_equal(op, "copy")) {
    return np_array_query(op, all);
  }
  if (zx_equal(op, "clip")) {
    return np_clip(zx_bool(1), all);
  }
  if (zx_equal(op, "round")) {
    return np_elementwise(zx(NP_ROUND), all);
  }
  if (zx_equal(op, "real") || zx_equal(op, "imag") || zx_equal(op, "conj") ||
      zx_equal(op, "conjugate")) {
    int imag = zx_equal(op, "imag"), real = zx_equal(op, "real");
    if (np_kind(name) != 'c') {
      return imag ? np_fill_ctor(zx(0), zx_list(s, name)) : a;
    }
    Value values = zx_array();
    for (int i = 0; i < n; i++) {
      Value v = zx_get(data, i);
      double r = zxv_is_number(v) ? zx_number(v) : zx_number(zx_get(v, "real")),
             im = zxv_is_number(v) ? 0 : zx_number(zx_get(v, "imag"));
      zx_set(values, i,
             real   ? zx(r)
             : imag ? zx(im)
                    : zx_props("real", r, "imag", -im));
    }
    Value part = zx(zx_equal(name, "complex64") ? "float32" : "float64");
    return np_make(values, s, real || imag ? part : name);
  }
  if (zx_equal(op, "diagonal") || zx_equal(op, "trace")) {
    if (rank != 2 || zx_length(args) > 1) {
      return la_layout(zx(zx_equal(op, "trace") ? LA_TRACE : LA_DIAGONAL), all);
    }
    int rows = np_dim(s, 0), cols = np_dim(s, 1), k = py_absent(x) ? 0 : zx_number(x);
    Value diag = zx_array();
    for (int i = k < 0 ? -k : 0; i < rows && i + k < cols; i++) {
      zxv_append(diag, zx_get(data, i * cols + i + k));
    }
    return zx_equal(op, "trace")
               ? np_reduce_axis(zx("sum"), zx_list(np_vector_of(diag, name)))
               : np_vector_of(diag, name);
  }
  if (zx_equal(op, "transpose") && zx_length(args) > 1) {
    return np_permute(a, args);
  }
  if (zx_equal(op, "ravel") || zx_equal(op, "transpose") || zx_equal(op, "repeat") ||
      zx_equal(op, "squeeze") || zx_equal(op, "swapaxes")) {
    return np_layout(op, all);
  }
  if (zx_equal(op, "compress")) {
    return np_indexing(op, zx_list(x, a, y));
  }
  if (zx_equal(op, "put") || zx_equal(op, "take") || zx_equal(op, "nonzero") ||
      zx_equal(op, "choose")) {
    return np_indexing(op, all);
  }
  if (zx_equal(op, "argsort") || zx_equal(op, "argpartition") ||
      zx_equal(op, "searchsorted")) {
    return np_ordering(op, all);
  }
  if (zx_equal(op, "partition") || zx_equal(op, "sort") || zx_equal(op, "fill")) {
    np_writeable(a);
    int fill = zx_equal(op, "fill");
    Value ordered = fill ? zx_null() : zx_get(np_ordering(op, all), "_data");
    for (int i = 0; i < n; i++) {
      np_put(a, i, fill ? x : zx_get(ordered, i));
    }
    return zx_null();
  }
  if (zx_equal(op, "view")) {
    if (np_rec_spec(x)) {
      return np_rec_reinterpret(a, np_rec_dtype(x, zx_null(), zx_null()));
    }
    if (np_structured(a) && !py_absent(x) && !zx_truth(zx_get(x, "_recarray_type"))) {
      return np_rec_reinterpret(a, np_rec_leaf(x, zx_null(), 0));
    }
    if (!py_absent(x) && zx_truth(zx_get(x, "_recarray_type"))) {
      return np_rec_attach(np_view_shape(a, s), zx_get(a, "dtype"));
    }
    if (py_absent(x) || zx_equal(name, np_dtype_name(x))) {
      return np_view_shape(a, s);
    }
    Value arr = np_buffer(np_bytes(a), x, -1, 0);
    if (rank > 0) {
      int last = np_dim(s, rank - 1) * np_word_size(name),
          width = np_word_size(np_dtype_name(x));
      if (last % width) {
        py_throw("ValueError", "incompatible item size");
      }
      arr = np_view_shape(arr, np_splice_shape(s, rank - 1, 1, zx_list(last / width)));
    }
    return arr;
  }
  if (zx_equal(op, "setflags")) {
    Value kw;
    int count = py_split_args(args, &kw);
    Value write = py_arg(args, count, 0, kw, "write", zx_null());
    if (!py_absent(write)) {
      zx_set(a, "_readonly", zx_bool(!zx_truth(write)));
      zx_set(zx_get(a, "flags"), "writeable", zx_bool(zx_truth(write)));
    }
    return zx_null();
  }
  if (zx_equal(op, "data")) {
    return zx_props("nbytes", zx_get(a, "nbytes"), "shape", s, "ndim", rank, "itemsize",
                    zx_get(a, "itemsize"), "readonly",
                    zx_bool(zx_truth(zx_get(a, "_readonly"))), "tobytes",
                    zx_get(a, "tobytes"), "tolist", zx_get(a, "tolist"));
  }
  if (zx_equal(op, "tobytes") || zx_equal(op, "tostring")) {
    return np_bytes(a);
  }
  if (zx_equal(op, "byteswap") || zx_equal(op, "getfield") ||
      zx_equal(op, "setfield")) {
    int swap = zx_equal(op, "byteswap"), set = zx_equal(op, "setfield"),
        inplace = set || (swap && zx_truth(x));
    Value type = swap ? name : np_dtype_name(set ? y : x),
          off = zx_get(args, set ? 2 : 1);
    int width = np_word_size(name), size = np_word_size(type),
        offset = py_absent(off) ? 0 : zx_number(off);
    if (offset < 0 || offset + size > width) {
      py_throw("ValueError", "invalid field offset");
    }
    if (inplace) {
      np_writeable(a);
    }
    Value result = inplace ? data : zx_array();
    for (int i = 0; i < n; i++) {
      uint8_t b[8];
      np_pack(b, name, zx_get(data, i));
      if (swap) {
        for (int j = 0; j < width / 2; j++) {
          uint8_t t = b[j];
          b[j] = b[width - j - 1];
          b[width - j - 1] = t;
        }
      } else if (set) {
        np_pack(b + offset, type, x);
      }
      zx_set(result, i, np_unpack(b + (set ? 0 : offset), set ? name : type));
    }
    if (inplace) {
      np_store(a, result);
    }
    return set ? zx_null() : inplace ? a : np_make(result, s, type);
  }
  if (zx_equal(op, "resize")) {
    np_writeable(a);
    Value dims = np_parse_shape(zx_length(args) == 1 ? x : args);
    int size = np_shape_size(dims);
    if (size != n && !py_absent(zx_get(a, "base"))) {
      py_throw("ValueError", "cannot resize a view");
    }
    if (size < n) {
      zxv_splice(data, size, n - size, zx_undefined());
    }
    for (int i = n; i < size; i++) {
      zx_set(data, i, np_structured(a) ? np_rec_row(zx_get(a, "dtype"), zx(0)) : zx(0));
    }
    zx_set(a, "shape", dims);
    zx_set(a, "size", size);
    zx_set(a, "ndim", zx_length(dims));
    Value dtype = zx_get(a, "dtype"), base = zx_get(a, "base");
    np_attach(a, name);
    if (!py_absent(base)) {
      zx_set(a, "base", base);
      zx_set(zx_get(a, "flags"), "owndata", zx_bool(0));
    }
    if (zx_truth(zx_get(a, "_recarray"))) {
      np_rec_attach(a, dtype);
    }
    return zx_null();
  }
  return np_reduce_axis(op, all);
}

static void np_attach(Value a, Value dtype) {
  Value name = np_dtype_name(dtype), shape = np_dims(a), data = zx_get(a, "_data"),
        strides = zx_array();
  int item = np_dtype_bytes(name), rank = zx_length(shape), n = zx_length(data),
      contig = 1;
  for (int j = 0; j < rank; j++) {
    if (np_dim(shape, j) > 1) {
      contig++;
    }
    zx_set(strides, j, n ? item * np_stride(shape, j) : 0);
  }
  Value type = np_descriptor(name);
  if (np_kind(name) == 'U') {
    item = np_text_width(type, data, 1);
  }
  zx_set(a, "dtype", type);
  zx_set(a, "itemsize", item);
  zx_set(a, "nbytes", item * n);
  zx_set(a, "strides", py_tuple_from_array(strides));
  zx_set(a, "device", "cpu");
  zx_set(a, "base", zx_null());
  Value flat = zxv_bind(np_flat_property, a);
  zxv_define_property(a, zx("flat"), zx_props("get", flat, "set", flat));
  zx_set(a, "ctypes", zx_props("shape", shape, "strides", strides));
  zx_set(a, "flags",
         zx_props("writeable", zx_bool(1), "c_contiguous", zx_bool(1), "f_contiguous",
                  zx_bool(!n || contig <= 2), "owndata", zx_bool(1), "aligned",
                  zx_bool(1)));
  const char *const names[] = {
      "T",         "mT",           "real",      "imag",     "data",
      "all",       "any",          "argmax",    "argmin",   "argpartition",
      "argsort",   "astype",       "byteswap",  "choose",   "clip",
      "compress",  "conj",         "conjugate", "copy",     "cumprod",
      "cumsum",    "diagonal",     "fill",      "getfield", "item",
      "max",       "mean",         "min",       "nonzero",  "partition",
      "prod",      "put",          "ravel",     "repeat",   "resize",
      "round",     "searchsorted", "setfield",  "setflags", "sort",
      "squeeze",   "std",          "sum",       "swapaxes", "take",
      "to_device", "tobytes",      "tostring",  "trace",    "transpose",
      "var",       "view",         "dump",      "dumps",    "tofile"};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    Value op = zx(names[i]), fn = zxv_bind(np_method, zx_list(a, op));
    if (i < 5) {
      zxv_define_property(a, op, zx_props("get", fn));
    } else {
      zx_set(a, op, fn);
    }
  }
  np_attach_operators(a);
}

#include "numpy_records.h"
