#ifndef ZIRAN_NUMPY_IO_H
#define ZIRAN_NUMPY_IO_H

#include <limits.h>
#include "../bytes/ieee754.h"

/* Paths use the same portable filesystem as Python open(). Borrowed streams
 * keep their cursor and ownership, including BytesIO and StringIO. */
static Value nio_path(Value v) {
  if (zxv_is_string(v)) {
    return v;
  }
  return zx_get(v, "_raw");
}

static Value nio_open(Value path, const char *mode) {
  return zx_call(zxv_import("ziran/python/builtin_io.c", "open"), path, mode);
}

static int nio_int(Value v) {
  double n = zx_number(v);
  if (!(n >= -INT_MAX && n <= INT_MAX && floor(n) == n)) {
    py_throw("ValueError", "expected integer parameter");
  }
  return (int)n;
}

static int nio_add(int a, int b) {
  if (a < 0 || b < 0 || a > INT_MAX - b) {
    py_throw("ValueError", "invalid file size or offset");
  }
  return a + b;
}

static int nio_mul(int a, int b) {
  if (a < 0 || b < 0 || (a && b > INT_MAX / a)) {
    py_throw("ValueError", "array is too large");
  }
  return a * b;
}

static int nio_count(Value shape) {
  int count = 1;
  if (zx_length(shape) > 64) {
    py_throw("ValueError", "too many dimensions");
  }
  for (int i = 0; i < zx_length(shape); i++) {
    count = nio_mul(count, nio_int(zx_get(shape, i)));
  }
  return count;
}

static void nio_append(Value dst, Value src) {
  int pos = zx_length(dst);
  nio_add(pos, zx_length(src));
  for (int i = 0; i < zx_length(src); i++) {
    zx_set(dst, pos + i, zx_get(src, i));
  }
}

static Value nio_utf8(Value text) {
  size_t n;
  char *s = py_cstr(text, &n);
  Value bytes = py_make_bytes((uint8_t *)s, n);
  free(s);
  return bytes;
}

static Value nio_text(Value bytes) {
  if (zxv_is_string(bytes)) {
    return bytes;
  }
  size_t n;
  uint8_t *s = py_bytes_data(bytes, &n);
  Value text = py_str_n((const char *)s, n);
  free(s);
  return text;
}

static Value nio_read(Value file, int offset, int count, int text) {
  Value path = nio_path(file);
  if (text && zxv_is_array(file)) {
    return zx_method(file, "join", "\n");
  }
  int own = zxv_is_string(path);
  Value f = own ? nio_open(path, "rb") : file;
  if (offset) {
    zx_method(f, "seek", offset, 1);
  }
  Value bytes = count < 0 ? zx_method(f, "read") : zx_method(f, "read", count);
  if (own) {
    zx_method(f, "close");
  }
  if (text && own && zx_truth(zx_method(path, "endsWith", ".gz"))) {
    bytes = zx_call(zxv_import("ziran/python-compression/gzip.c", "decompress"), bytes);
  }
  return text ? nio_text(bytes) : bytes;
}

static Value nio_write(Value file, Value content, const char *ext, int text) {
  Value path = nio_path(file);
  int own = zxv_is_string(path);
  if (own && ext && !zx_truth(zx_method(path, "endsWith", ext))) {
    path = zx_join(path, ext);
  }
  int gzip = text && own && zx_truth(zx_method(path, "endsWith", ".gz"));
  if (gzip) {
    content = zx_call(zxv_import("ziran/python-compression/gzip.c", "compress"),
                      nio_utf8(content));
  }
  Value f = own ? nio_open(path, text && !gzip ? "w" : "wb") : file;
  Value mode = zx_get(f, "mode");
  if (!own && text &&
      ((zxv_is_string(mode) && zx_truth(zx_method(mode, "includes", "b"))) ||
       zx_truth(zx_get(f, "$binary")))) {
    content = nio_utf8(content);
  }
  zx_method(f, "write", content);
  if (own) {
    zx_method(f, "close");
  }
  return zx_null();
}

/* ZIP, NPY and pickle all use little-endian field lengths. */
static void nio_put(Value buf, uint32_t word, int size) {
  int at = zx_length(buf);
  for (int j = 0; j < size; j++) {
    zx_set(buf, at + j, word & 255u);
    word >>= 8;
  }
}

static uint32_t nio_word(Value buf, int offset, int size) {
  if (nio_add(offset, size) > zx_length(buf)) {
    py_throw("ValueError", "truncated binary file");
  }
  uint32_t word = 0;
  for (int j = size - 1; j >= 0; j--) {
    word = (word << 8) | (unsigned)np_dim(buf, offset + j);
  }
  return word;
}

static int nio_size(Value bytes, int at, int width) {
  uint32_t value = nio_word(bytes, at, width);
  if (value > INT_MAX) {
    py_throw("ValueError", "file exceeds portable array limit");
  }
  return (int)value;
}

static Value nio_slice(Value buf, int start, int size) {
  int end = nio_add(start, size);
  if (end > zx_length(buf)) {
    py_throw("ValueError", "incomplete array data");
  }
  return zx_method(buf, "slice", start, end);
}

static Value nio_name(Value type) {
  if (zxv_is_string(type)) {
    int c = zx_char_code(type, 0);
    if (c == '<' || c == '>' || c == '=' || c == '|') {
      type = zx_method(type, "slice", 1);
    }
    if (zx_equal(type, "b1") || zx_equal(type, "?")) {
      return zx("bool");
    }
    if (zx_equal(type, "c16")) {
      return zx("complex128");
    }
  }
  Value name = np_dtype_name(type);
  if (zx_length(name) > 12) {
    py_throw("TypeError", "unsupported dtype");
  }
  int kind = np_kind(name), width = np_dtype_bytes(name);
  if (!((kind == 'b' && width == 1) ||
        ((kind == 'i' || kind == 'u') &&
         (width == 1 || width == 2 || width == 4 || width == 8)) ||
        (kind == 'f' && (width == 2 || width == 4 || width == 8)) ||
        (kind == 'c' && (width == 8 || width == 16)))) {
    py_throw("TypeError", "expected a numeric dtype");
  }
  return name;
}

static Value nio_descriptor(Value name) {
  return zx_get(np_descriptor(name), "str");
}

static Value nio_decode(const uint8_t *src, Value name, int big) {
  int parts = np_kind(name) == 'c' ? 2 : 1, width = np_dtype_bytes(name) / parts;
  Value type = parts == 2 ? zx(width == 8 ? "float64" : "float32") : name;
  Value fields[2];
  for (int p = 0; p < parts; p++) {
    uint8_t b[8];
    for (int j = 0; j < width; j++) {
      b[j] = src[p * width + (big ? width - 1 - j : j)];
    }
    fields[p] = np_kind(type) == 'f' && width >= 4 ? zx(ziran_unpack_float(b, width))
                                                   : np_unpack(b, type);
  }
  return parts == 2 ? zx_props("real", fields[0], "imag", fields[1]) : fields[0];
}

static void nio_encode(uint8_t *dst, Value name, Value x, int big) {
  int parts = np_kind(name) == 'c' ? 2 : 1, width = np_dtype_bytes(name) / parts;
  Value type = parts == 2 ? zx(width == 8 ? "float64" : "float32") : name;
  for (int p = 0; p < parts; p++) {
    uint8_t b[8];
    Value v = x;
    if (parts == 2) {
      v = zxv_is_number(x) ? (p ? zx(0) : x) : zx_get(x, p ? "imag" : "real");
    }
    if (np_kind(type) == 'f' && width >= 4) {
      ziran_pack_float(b, zx_number(v), width);
    } else {
      np_pack(b, type, v);
    }
    for (int j = 0; j < width; j++) {
      dst[p * width + (big ? width - 1 - j : j)] = b[j];
    }
  }
}

static Value nio_raw(Value a) {
  Value name = nio_name(a), data = zx_get(a, "_data");
  if (np_kind(name) != 'c' && np_kind(name) != 'f') {
    return np_bytes(a);
  }
  int width = np_dtype_bytes(name);
  Value bytes = zxv_new_bytes(zx(nio_mul(width, zx_length(data))));
  for (int i = 0; i < zx_length(data); i++) {
    uint8_t b[16];
    nio_encode(b, name, zx_get(data, i), 0);
    for (int j = 0; j < width; j++) {
      zx_set(bytes, i * width + j, b[j]);
    }
  }
  return bytes;
}

static int nio_order(int i, Value shape, int fortran) {
  if (!fortran) {
    return i;
  }
  int at = 0;
  for (int j = (int)zx_length(shape) - 1; j >= 0; j--) {
    int d = np_dim(shape, j);
    at = at * d + i % d;
    i /= d;
  }
  return at;
}

static Value nio_array(Value bytes, int offset, Value shape, Value type, int fortran) {
  Value name = nio_name(type), data = zx_array();
  int width = np_dtype_bytes(name), count = nio_count(shape),
      big = zxv_is_string(type) && zx_char_code(type, 0) == '>';
  if (nio_add(offset, nio_mul(count, width)) > zx_length(bytes)) {
    py_throw("ValueError", "truncated array data");
  }
  for (int i = 0; i < count; i++) {
    uint8_t b[16];
    int at = offset + nio_order(i, shape, fortran) * width;
    for (int j = 0; j < width; j++) {
      b[j] = np_dim(bytes, at + j);
    }
    zx_set(data, i, nio_decode(b, name, big));
  }
  return np_make(data, py_tuple_from_array(shape), name);
}

#include "numpy_io_map.h"
#include "numpy_io_pickle.h"
#include "numpy_io_binary.h"
#include "numpy_io_text.h"

static Value np_io_method(Value arr, Value op, Value args) {
  if (zx_equal(op, "tofile")) {
    return nio_tofile(arr, args);
  }
  Value bytes = nio_pickle(arr);
  if (zx_equal(op, "dumps")) {
    return bytes;
  }
  Value kw;
  size_t n = py_split_args(args, &kw);
  return nio_write(py_require_arg(args, n, 0, kw, "file"), bytes, NULL, 0);
}

#define NP_IO_EXPORTS()                                                                \
  zxv_export(                                                                          \
      "save", zxv_bind(nio_save, zx_null()),                                           \
      "(file: any, arr: any, allow_pickle?: boolean, fix_imports?: boolean) => null"); \
  zxv_export("load", zxv_bind(nio_load, zx_null()),                                    \
             "(file: any, mmap_mode?: any, allow_pickle?: boolean, fix_imports?: "     \
             "boolean, encoding?: string) => any");                                    \
  zxv_export("savez", zxv_bind(nio_savez, zx(0)),                                      \
             "(file: any, ...args: any[]) => null");                                   \
  zxv_export("savez_compressed", zxv_bind(nio_savez, zx(1)),                           \
             "(file: any, ...args: any[]) => null");                                   \
  zxv_export("savetxt", zxv_bind(nio_savetxt, zx_null()),                              \
             "(fname: any, X: any, fmt?: any, delimiter?: string, newline?: string, "  \
             "header?: string, footer?: string, comments?: string, encoding?: "        \
             "string) => null");                                                       \
  zxv_export("loadtxt", zxv_bind(nio_loadtxt, zx(0)),                                  \
             "(fname: any, ...args: any[]) => any");                                   \
  zxv_export("genfromtxt", zxv_bind(nio_loadtxt, zx(1)),                               \
             "(fname: any, ...args: any[]) => any");                                   \
  zxv_export("fromfile", zxv_bind(nio_fromfile, zx_null()),                            \
             "(file: any, dtype?: any, count?: number, sep?: string, offset?: "        \
             "number) => any");                                                        \
  zxv_export("fromregex", zxv_bind(nio_fromregex, zx_null()),                          \
             "(file: any, regexp: any, dtype: any, encoding?: string) => any");        \
  zxv_export("memmap", zxv_bind(nio_memmap, zx_null()),                                \
             "(filename: any, dtype?: any, mode?: string, offset?: number, shape?: "   \
             "any, order?: string) => any")
#endif
