#ifndef ZIRAN_PY_NUMPY_H
#define ZIRAN_PY_NUMPY_H

#include "../math/digits.h"
#include "../python/py_case.h"
#include "../python/py_common.h"
#include "../python/py_slice.h"
#include "../python/py_text.h"
#include <zx.h>

/* Python hands over a float as an object where it has to differ from an int. Array
 * data holds plain numbers. */
static int np_is_number(zx_value value) {
  return zxv_is_number(value) || py_is_float(value);
}

static zx_value np_plain(zx_value value) {
  return !zxv_is_number(value) && py_is_float(value) ? zxv_number(zx_number(value))
                                                     : value;
}

static zx_value np_plain_data(zx_value data) {
  double count = zxv_length(data);
  for (double i = 0; i < count; i++) {
    zx_value value = zxv_get(data, zxv_number(i));
    if (!zxv_is_number(value) && py_is_float(value)) {
      zxv_set(data, zxv_number(i), zxv_number(zx_number(value)));
    }
  }
  return data;
}

/* Shapes and other integer lists compare item by item. */
static int np_same_shape(zx_value a, zx_value b) {
  double count = zxv_length(a);
  if (count != zxv_length(b)) {
    return 0;
  }
  for (double i = 0; i < count; i++) {
    if (!zxv_equal(zxv_get(a, zxv_number(i)), zxv_get(b, zxv_number(i)))) {
      return 0;
    }
  }
  return 1;
}

/* str(int) for a dimension, a count or an index. */
static zx_value np_int_text(double value) {
  char text[32];
  snprintf(text, sizeof text, "%.0f", value);
  return zxv_string(text);
}

/* The integers of SHAPE written with SEPARATOR between them. */
static zx_value np_shape_text(zx_value shape, const char *separator) {
  double count = zxv_length(shape);
  zx_value parts = zxv_array();
  for (double i = 0; i < count; i++) {
    zxv_append(parts, np_int_text(zxv_as_number(zxv_get(shape, zxv_number(i)))));
  }
  return zxv_join_items(parts, zxv_string(separator));
}

/* The decimal digits of finite non-negative M rounded to KEEP significant
 * digits, ties to even like C and Python formatting, and the decimal
 * exponent of the first digit. Zero has the single digit 0. */
static int np_round_digits(double m, int keep, char digits[ZIRAN_EXACT_DIGITS],
                           int *exponent) {
  if (m == 0) {
    digits[0] = '0';
    *exponent = 0;
    return 1;
  }
  int point, count = ziran_exact_digits(m, digits, &point);
  count = ziran_round_digits(digits, count, keep, &point);
  *exponent = point - 1;
  return count;
}

/* d.ddd with PLACES digits after the point from np_round_digits. */
static zx_value np_mantissa_text(const char *digits, int count, int places) {
  char text[128];
  int at = 0;
  text[at++] = digits[0];
  if (places > 0) {
    text[at++] = '.';
    for (int i = 1; i <= places && at < (int)sizeof text; i++) {
      text[at++] = i < count ? digits[i] : '0';
    }
  }
  return zxv_string_from_utf8(text, (unsigned)at);
}

/* The digits of a non-negative integer-valued M in RADIX 8 or 16, exact for
 * every double because the radix is a power of two. */
static zx_value np_radix_text(double m, int radix) {
  char reversed[1100];
  int at = 0;
  do {
    reversed[at++] = "0123456789abcdef"[(int)fmod(m, radix)];
    m = floor(m / radix);
  } while (m > 0 && at < (int)sizeof reversed);
  char text[1100];
  for (int i = 0; i < at; i++) {
    text[i] = reversed[at - 1 - i];
  }
  return zxv_string_from_utf8(text, (unsigned)at);
}

/* Shared C99 ndarray representation & operations for numpy and numpy.linalg. */

static int np_is_array(zx_value v) {
  return !py_absent(v) && !zxv_is_array(v) && !zxv_is_string(v) &&
         zxv_truth(zxv_get(v, zxv_string("_ndarray")));
}

static size_t np_shape_size(zx_value shape) {
  size_t nd = (size_t)zxv_length(shape);

  size_t total = 1;
  for (size_t i = 0; i < nd; i++) {
    double dim = zxv_as_number(zxv_get(shape, zxv_number((double)i)));
    if (dim < 0 || floor(dim) != dim || !isfinite(dim) || dim > 2147483647 ||
        total * dim > 2147483647) {
      py_throw("ValueError", "invalid array dimensions");
    }
    total *= (size_t)dim;
  }
  return total;
}

static zx_value np_make(zx_value data, zx_value shape, zx_value dtype);
#ifdef NP_EXTEND_ARRAY
static void np_attach(zx_value a, zx_value dtype);
#endif

static zx_value np_parse_shape(zx_value shape_arg) {
  if (np_is_number(shape_arg)) {
    return py_tuple_from_array(zxv_list(np_plain(shape_arg)));
  }
  return py_tuple_from_array(py_to_array(shape_arg));
}

static zx_value np_tolist_rec(zx_value data, zx_value shape, size_t dim,
                              size_t *offset) {
  size_t nd = (size_t)zxv_length(shape);
  size_t count = (size_t)zxv_as_number(zxv_get(shape, zxv_number((double)dim)));
  zx_value out = zxv_array();
  if (dim + 1 == nd) {
    for (size_t i = 0; i < count; i++) {
      zxv_set(out, zxv_number((double)i),
              zxv_get(data, zxv_number((double)((*offset)++))));
    }
    return out;
  }
  for (size_t i = 0; i < count; i++) {
    zxv_set(out, zxv_number((double)i), np_tolist_rec(data, shape, dim + 1, offset));
  }
  return out;
}

static zx_value np_tolist(zx_value self, zx_value args) {
  (void)args;
  zx_value data = zxv_get(self, zxv_string("_data"));
  zx_value shape = zxv_get(self, zxv_string("shape"));
  if (zxv_length(shape) == 0) {
    return zxv_get(data, zxv_number(0));
  }
  size_t off = 0;
  return np_tolist_rec(data, shape, 0, &off);
}

static zx_value np_str_rec(zx_value data, zx_value shape, size_t dim, size_t *offset) {
  size_t nd = (size_t)zxv_length(shape);
  size_t count = (size_t)zxv_as_number(zxv_get(shape, zxv_number((double)dim)));
  zx_value parts = zxv_array();
  if (dim + 1 == nd) {
    for (size_t i = 0; i < count; i++) {
      double v = zxv_as_number(zxv_get(data, zxv_number((double)((*offset)++))));
      char buf[64];
      if (floor(v) == v && fabs(v) < 1e15) {
        snprintf(buf, sizeof(buf), "%.0f.", v);
      } else {
        snprintf(buf, sizeof(buf), "%g", v);
      }
      zxv_set(parts, zxv_number((double)i), zxv_string(buf));
    }
    return zxv_concat(zxv_string("["),
                      zxv_concat(py_join(zxv_string(" "), parts), zxv_string("]")));
  }
  for (size_t i = 0; i < count; i++) {
    zxv_set(parts, zxv_number((double)i), np_str_rec(data, shape, dim + 1, offset));
  }
  return zxv_concat(zxv_string("["),
                    zxv_concat(py_join(zxv_string("\n "), parts), zxv_string("]")));
}

static zx_value np_str(zx_value self, zx_value args) {
  (void)args;
  zx_value shape = zxv_get(self, zxv_string("shape"));
  if (zxv_length(shape) == 0) {
    return zxv_string("[]");
  }
  size_t off = 0;
  return np_str_rec(zxv_get(self, zxv_string("_data")), shape, 0, &off);
}

static zx_value np_repr(zx_value self, zx_value args) {
  return zxv_concat(zxv_string("array("),
                    zxv_concat(np_str(self, args), zxv_string(")")));
}

static zx_value np_len(zx_value self, zx_value args) {
  (void)args;
  zx_value shape = zxv_get(self, zxv_string("shape"));
  return zxv_length(shape) > 0 ? zxv_get(shape, zxv_number(0)) : zxv_number(0);
}

static zx_value np_getitem(zx_value self, zx_value args) {
  zx_value idx_v = zxv_get(args, zxv_number(0));
  zx_value shape = zxv_get(self, zxv_string("shape"));
  zx_value data = zxv_get(self, zxv_string("_data"));
  zx_value dtype = zxv_get(self, zxv_string("dtype"));
  size_t nd = (size_t)zxv_length(shape);
  if (zxv_is_array(idx_v) && (size_t)zxv_length(idx_v) == nd) {
    size_t flat = 0;
    for (size_t d = 0; d < nd; d++) {
      long long dim_sz =
          (long long)zxv_as_number(zxv_get(shape, zxv_number((double)d)));
      long long k = (long long)zxv_as_number(zxv_get(idx_v, zxv_number((double)d)));
      if (k < 0) {
        k += dim_sz;
      }
      if (k < 0 || k >= dim_sz) {
        py_throw("IndexError", "index out of bounds");
      }
      flat = flat * (size_t)dim_sz + (size_t)k;
    }
    return zxv_get(data, zxv_number((double)flat));
  }
  long long dim0 = (long long)zxv_as_number(zxv_get(shape, zxv_number(0)));
  long long k = (long long)zxv_as_number(idx_v);
  if (k < 0) {
    k += dim0;
  }
  if (k < 0 || k >= dim0) {
    py_throw("IndexError", "index out of bounds");
  }
  if (nd == 1) {
    return zxv_get(data, zxv_number((double)k));
  }
  size_t stride = np_shape_size(shape) / (size_t)dim0;
  zx_value sub_data = zxv_array();
  for (size_t i = 0; i < stride; i++) {
    zxv_set(sub_data, zxv_number((double)i),
            zxv_get(data, zxv_number((double)((size_t)k * stride + i))));
  }
  zx_value sub_shape = zxv_array();
  for (size_t d = 1; d < nd; d++) {
    zxv_set(sub_shape, zxv_number((double)(d - 1)),
            zxv_get(shape, zxv_number((double)d)));
  }
  return np_make(sub_data, py_tuple_from_array(sub_shape), dtype);
}

static zx_value np_setitem(zx_value self, zx_value args) {
  if (zxv_truth(zxv_get(self, zxv_string("_readonly")))) {
    py_throw("ValueError", "assignment destination is read-only");
  }
  zx_value idx_v = zxv_get(args, zxv_number(0));
  zx_value val = zxv_get(args, zxv_number(1));
  zx_value shape = zxv_get(self, zxv_string("shape"));
  zx_value data = zxv_get(self, zxv_string("_data"));
  size_t nd = (size_t)zxv_length(shape);
  if (zxv_is_array(idx_v) && (size_t)zxv_length(idx_v) == nd) {
    size_t flat = 0;
    for (size_t d = 0; d < nd; d++) {
      long long dim_sz =
          (long long)zxv_as_number(zxv_get(shape, zxv_number((double)d)));
      long long k = (long long)zxv_as_number(zxv_get(idx_v, zxv_number((double)d)));
      if (k < 0) {
        k += dim_sz;
      }
      if (k < 0 || k >= dim_sz) {
        py_throw("IndexError", "index out of bounds");
      }
      flat = flat * (size_t)dim_sz + (size_t)k;
    }
    zxv_set(data, zxv_number((double)flat), zxv_number(zxv_as_number(val)));
    return zxv_null();
  }
  if (nd != 1) {
    py_throw("ValueError", "use [r, c] indexing for multi-dim assignment");
  }
  long long dim0 = (long long)zxv_as_number(zxv_get(shape, zxv_number(0)));
  long long k = (long long)zxv_as_number(idx_v);
  if (k < 0) {
    k += dim0;
  }
  if (k < 0 || k >= dim0) {
    py_throw("IndexError", "index out of bounds");
  }
  zxv_set(data, zxv_number((double)k), zxv_number(zxv_as_number(val)));
  return zxv_null();
}

static zx_value np_getslice(zx_value self, zx_value args) {
  zx_value shape = zxv_get(self, zxv_string("shape"));
  zx_value data = zxv_get(self, zxv_string("_data"));
  long long n0 = (long long)zxv_as_number(zxv_get(shape, zxv_number(0)));
  ZxRange plan = py_slice_plan(args, n0);
  size_t stride = np_shape_size(shape) / (size_t)(n0 ? n0 : 1);
  zx_value out_data = zxv_array();
  size_t oidx = 0, rows = 0;
  for (long long row = 0; row < plan.count; row++) {
    long long r = plan.first + row * plan.step;
    for (size_t s = 0; s < stride; s++) {
      zxv_set(out_data, zxv_number((double)oidx++),
              zxv_get(data, zxv_number((double)((size_t)r * stride + s))));
    }
    rows++;
  }
  zx_value out_shape = zxv_array();
  zxv_set(out_shape, zxv_number(0), zxv_number((double)rows));
  for (size_t d = 1; d < (size_t)zxv_length(shape); d++) {
    zxv_set(out_shape, zxv_number((double)d), zxv_get(shape, zxv_number((double)d)));
  }
  return np_make(out_data, py_tuple_from_array(out_shape),
                 zxv_get(self, zxv_string("dtype")));
}

static zx_value np_iter(zx_value self, zx_value args) {
  (void)args;
  size_t len = (size_t)zxv_as_number(np_len(self, zxv_array()));
  zx_value rows = zxv_array();
  for (size_t i = 0; i < len; i++) {
    zxv_set(rows, zxv_number((double)i),
            np_getitem(self, zxv_list(zxv_number((double)i))));
  }
  return py_list_iterator(rows);
}

/* The flat values as they came, so that a dtype can still tell 1.0 from 1. */
static zx_value np_read_nested(zx_value val, zx_value *shape_out) {
  zx_value data = zxv_array();
  if (np_is_array(val)) {
    *shape_out = zxv_get(val, zxv_string("shape"));
    zx_value src = zxv_get(val, zxv_string("_data"));
    for (size_t i = 0; i < (size_t)zxv_length(src); i++) {
      zxv_set(data, zxv_number((double)i), zxv_get(src, zxv_number((double)i)));
    }
    return data;
  }
  if (np_is_number(val) || zxv_is_string(val) ||
      zxv_equal(zxv_typeof(val), zxv_string("boolean"))) {
    *shape_out = py_tuple_from_array(zxv_array());
    return zxv_list(val);
  }
  zx_value arr = py_to_array(val);
  size_t len0 = (size_t)zxv_length(arr);
  if (len0 == 0) {
    *shape_out = py_tuple_from_array(zxv_list(zxv_number(0)));
    return data;
  }
  zx_value first = zxv_get(arr, zxv_number(0));
  if (zxv_is_array(first) || np_is_array(first)) {
    zx_value inner_shape = zxv_undefined();
    size_t oidx = 0;
    for (size_t i = 0; i < len0; i++) {
      zx_value sub_shape = zxv_undefined();
      zx_value sub_data =
          np_read_nested(zxv_get(arr, zxv_number((double)i)), &sub_shape);
      if (i == 0) {
        inner_shape = sub_shape;
      } else if (!np_same_shape(sub_shape, inner_shape)) {
        py_throw("ValueError", "inhomogeneous array shape");
      }
      for (size_t j = 0; j < (size_t)zxv_length(sub_data); j++) {
        zxv_set(data, zxv_number((double)oidx++),
                zxv_get(sub_data, zxv_number((double)j)));
      }
    }
    zx_value full = zxv_array();
    zxv_set(full, zxv_number(0), zxv_number((double)len0));
    for (size_t d = 0; d < (size_t)zxv_length(inner_shape); d++) {
      zxv_set(full, zxv_number((double)(d + 1)),
              zxv_get(inner_shape, zxv_number((double)d)));
    }
    *shape_out = py_tuple_from_array(full);
    return data;
  }
  for (size_t i = 0; i < len0; i++) {
    zxv_set(data, zxv_number((double)i), zxv_get(arr, zxv_number((double)i)));
  }
  *shape_out = py_tuple_from_array(zxv_list(zxv_number((double)len0)));
  return data;
}

static zx_value np_from_nested(zx_value val, zx_value *shape_out) {
  return np_plain_data(np_read_nested(val, shape_out));
}

static zx_value np_as_array(zx_value v) {
  if (np_is_array(v)) {
    return v;
  }
  zx_value shape = zxv_undefined();
  zx_value data = np_from_nested(v, &shape);
  return np_make(data, shape, zxv_string("float64"));
}

static zx_value np_binop(zx_value a, zx_value b, int op) {
  /* op: 0=+, 1=-, 2=*, 3=/, 4=pow, 5=rsub, 6=rdiv */
  zx_value shape = zxv_get(a, zxv_string("shape"));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t na = (size_t)zxv_length(da);
  zx_value out = zxv_array();
  if (np_is_number(b)) {
    double s = zx_number(b);
    for (size_t i = 0; i < na; i++) {
      double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
      double r = op == 0   ? x + s
                 : op == 1 ? x - s
                 : op == 2 ? x * s
                 : op == 3 ? x / s
                 : op == 4 ? pow(x, s)
                 : op == 5 ? s - x
                           : s / x;
      zxv_set(out, zxv_number((double)i), zxv_number(r));
    }
    return np_make(out, shape, zxv_string("float64"));
  }
  zx_value ab = np_as_array(b);
  zx_value sb = zxv_get(ab, zxv_string("shape"));
  zx_value db = zxv_get(ab, zxv_string("_data"));
  size_t nb = (size_t)zxv_length(db);
  if (na == nb) {
    for (size_t i = 0; i < na; i++) {
      double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
      double y = zxv_as_number(zxv_get(db, zxv_number((double)i)));
      double r = op == 0   ? x + y
                 : op == 1 ? x - y
                 : op == 2 ? x * y
                 : op == 3 ? x / y
                 : op == 4 ? pow(x, y)
                 : op == 5 ? y - x
                           : y / x;
      zxv_set(out, zxv_number((double)i), zxv_number(r));
    }
    return np_make(out, shape, zxv_string("float64"));
  }
  /* Simple 2D + 1D row broadcast. */
  if (zxv_length(shape) == 2 && zxv_length(sb) == 1 &&
      (size_t)zxv_as_number(zxv_get(shape, zxv_number(1))) == nb) {
    for (size_t i = 0; i < na; i++) {
      double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
      double y = zxv_as_number(zxv_get(db, zxv_number((double)(i % nb))));
      double r = op == 0   ? x + y
                 : op == 1 ? x - y
                 : op == 2 ? x * y
                 : op == 3 ? x / y
                 : op == 4 ? pow(x, y)
                 : op == 5 ? y - x
                           : y / x;
      zxv_set(out, zxv_number((double)i), zxv_number(r));
    }
    return np_make(out, shape, zxv_string("float64"));
  }
  py_throw("ValueError", "operands could not be broadcast together");
  return zxv_undefined();
}

static zx_value np_add_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 0);
}

static zx_value np_sub_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 1);
}

static zx_value np_rsub_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 5);
}

static zx_value np_mul_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 2);
}

static zx_value np_div_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 3);
}

static zx_value np_rdiv_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 6);
}

static zx_value np_pow_m(zx_value self, zx_value args) {
  return np_binop(self, zxv_get(args, zxv_number(0)), 4);
}

#include "numpy_linalg_tensor.h"

static zx_value np_matmul_m(zx_value self, zx_value args) {
  return la_product_op(zxv_number(LA_MM), zxv_list(self, zxv_get(args, zxv_number(0))));
}

static zx_value np_dot_m(zx_value self, zx_value args) {
  return la_product_op(zxv_number(LA_DOT),
                       zxv_list(self, zxv_get(args, zxv_number(0))));
}

static zx_value np_transpose_impl(zx_value self, zx_value args) {
  (void)args;
  zx_value shape = zxv_get(self, zxv_string("shape"));
  zx_value data = zxv_get(self, zxv_string("_data"));
  size_t nd = (size_t)zxv_length(shape);
  if (nd <= 1) {
    return self;
  }
  if (nd != 2) {
    py_throw("ValueError", "transpose supports 1D and 2D arrays");
  }
  size_t r = (size_t)zxv_as_number(zxv_get(shape, zxv_number(0)));
  size_t c = (size_t)zxv_as_number(zxv_get(shape, zxv_number(1)));
  zx_value out = zxv_array();
  for (size_t i = 0; i < r; i++) {
    for (size_t j = 0; j < c; j++) {
      zxv_set(out, zxv_number((double)(j * r + i)),
              zxv_get(data, zxv_number((double)(i * c + j))));
    }
  }
  return np_make(
      out, py_tuple_from_array(zxv_list(zxv_number((double)c), zxv_number((double)r))),
      zxv_get(self, zxv_string("dtype")));
}

static zx_value np_reshape_m(zx_value self, zx_value args) {
  zx_value shape = (zxv_length(args) == 1)
                       ? np_parse_shape(zxv_get(args, zxv_number(0)))
                       : py_tuple_from_array(args);
  zx_value data = zxv_get(self, zxv_string("_data"));
  size_t total = (size_t)zxv_length(data);
  size_t nd = (size_t)zxv_length(shape), neg = nd, known = 1;
  for (size_t i = 0; i < nd; i++) {
    long long d = (long long)zxv_as_number(zxv_get(shape, zxv_number((double)i)));
    if (d < 0) {
      if (neg != nd) {
        py_throw("ValueError", "can only specify one unknown dimension");
      }
      neg = i;
    } else {
      known *= (size_t)d;
    }
  }
  if (neg != nd) {
    if (known == 0 || total % known != 0) {
      py_throw("ValueError", "cannot reshape array");
    }
    zxv_set(shape, zxv_number((double)neg), zxv_number((double)(total / known)));
  } else if (known != total) {
    py_throw("ValueError", "cannot reshape array of given size");
  }
  zx_value view = np_make(data, shape, zxv_get(self, zxv_string("dtype")));
  zxv_set(view, zxv_string("base"), self);
  return view;
}

static zx_value np_flatten_m(zx_value self, zx_value args) {
  (void)args;
  zx_value data = zxv_get(self, zxv_string("_data"));
  zx_value copy = zxv_array();
  size_t len = (size_t)zxv_length(data);
  for (size_t i = 0; i < len; i++) {
    zxv_set(copy, zxv_number((double)i), zxv_get(data, zxv_number((double)i)));
  }
  return np_make(copy, py_tuple_from_array(zxv_list(zxv_number((double)len))),
                 zxv_get(self, zxv_string("dtype")));
}

static zx_value np_reduce_m(zx_value kind, zx_value args) {
  int mode = (int)zxv_as_number(kind);
  /* 0=sum, 1=mean, 2=min, 3=max, 4=argmin, 5=argmax, 6=prod, 7=std, 8=var */
  zx_value self = zxv_get(args, zxv_number(0));
  zx_value data = zxv_get(self, zxv_string("_data"));
  size_t n = (size_t)zxv_length(data);
  if (n == 0 && (mode == 2 || mode == 3 || mode == 4 || mode == 5)) {
    py_throw("ValueError", "zero-size array reduction");
  }
  if (mode == 6) {
    double p = 1.0;
    for (size_t i = 0; i < n; i++) {
      p *= zxv_as_number(zxv_get(data, zxv_number((double)i)));
    }
    return zxv_number(p);
  }
  double sum = 0.0, best = n ? zxv_as_number(zxv_get(data, zxv_number(0))) : 0.0;
  size_t best_i = 0;
  for (size_t i = 0; i < n; i++) {
    double x = zxv_as_number(zxv_get(data, zxv_number((double)i)));
    sum += x;
    if ((mode == 2 || mode == 4) && x < best) {
      best = x;
      best_i = i;
    }
    if ((mode == 3 || mode == 5) && x > best) {
      best = x;
      best_i = i;
    }
  }
  if (mode == 0) {
    return zxv_number(sum);
  }
  if (mode == 1) {
    return zxv_number(sum / (double)n);
  }
  if (mode == 2 || mode == 3) {
    return zxv_number(best);
  }
  if (mode == 4 || mode == 5) {
    return zxv_number((double)best_i);
  }
  double mu = sum / (double)n, ss = 0.0;
  for (size_t i = 0; i < n; i++) {
    double d = zxv_as_number(zxv_get(data, zxv_number((double)i))) - mu;
    ss += d * d;
  }
  double v = ss / (double)n;
  return zxv_number(mode == 7 ? sqrt(v) : v);
}

static zx_value np_sum_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(0), zxv_list(self));
}

static zx_value np_mean_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(1), zxv_list(self));
}

static zx_value np_min_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(2), zxv_list(self));
}

static zx_value np_max_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(3), zxv_list(self));
}

static zx_value np_argmin_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(4), zxv_list(self));
}

static zx_value np_argmax_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(5), zxv_list(self));
}

static zx_value np_prod_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(6), zxv_list(self));
}

static zx_value np_std_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(7), zxv_list(self));
}

static zx_value np_var_b(zx_value self, zx_value args) {
  (void)args;
  return np_reduce_m(zxv_number(8), zxv_list(self));
}

/* NumPy 2.x keeps these names as descriptors which fail on instance access.
 * Put them on the common representation, including linalg-produced arrays. */
static zx_value np_removed_attribute(zx_value name, zx_value args) {
  (void)args;
  if (zxv_equal(name, zxv_string("itemset"))) {
    py_throw("AttributeError", "`itemset` was removed from the ndarray class in "
                               "NumPy 2.0. Use `arr[index] = value` instead.");
  }
  if (zxv_equal(name, zxv_string("newbyteorder"))) {
    py_throw("AttributeError", "`newbyteorder` was removed from the ndarray class "
                               "in NumPy 2.0. Use "
                               "`arr.view(arr.dtype.newbyteorder(order))` instead.");
  }
  py_throw("AttributeError", "`ptp` was removed from the ndarray class in NumPy "
                             "2.0. Use np.ptp(arr, ...) instead.");
  return zxv_null();
}

static int np_is_removed_attribute(zx_value name) {
  return zxv_equal(name, zxv_string("itemset")) ||
         zxv_equal(name, zxv_string("newbyteorder")) ||
         zxv_equal(name, zxv_string("ptp"));
}

static zx_value np_readonly_attribute(zx_value name, zx_value args) {
  (void)args;
  py_throw_val("AttributeError",
               zxv_join_items(
                   zxv_list(zxv_string("attribute '"), name,
                            zxv_string("' of 'numpy.ndarray' objects is not writable")),
                   zxv_string("")));
  return zxv_null();
}

static zx_value np_delattr(zx_value self, zx_value args) {
  zx_value name = zxv_get(args, zxv_number(0));
  if (np_is_removed_attribute(name)) {
    return np_readonly_attribute(name, args);
  }
  /* Inspect keys without evaluating a possibly throwing descriptor. */
  int enumerable = zxv_index(zxv_own_keys(self), name, 0) >= 0;
  if (!zxv_truth(zxv_delete_property(self, name))) {
    return np_readonly_attribute(name, args);
  }
  if (!enumerable) {
    py_throw_val(
        "AttributeError",
        zxv_join_items(zxv_list(zxv_string("'numpy.ndarray' object has no attribute '"),
                                name, zxv_string("'")),
                       zxv_string("")));
  }
  return zxv_null();
}

static zx_value np_make(zx_value data, zx_value shape, zx_value dtype) {
  size_t nd = (size_t)zxv_length(shape);
  size_t sz = (size_t)zxv_length(data);
  zx_value obj = zxv_record("_ndarray", zxv_boolean(1), "_data", data, "shape", shape,
                            "ndim", zxv_number((double)nd), "size",
                            zxv_number((double)sz), "dtype", dtype);
  const char *const removed[] = {"itemset", "newbyteorder", "ptp"};
  for (size_t i = 0; i < sizeof(removed) / sizeof(removed[0]); i++) {
    zx_value name = zxv_string(removed[i]);
    zxv_define_property(obj, name,
                        zxv_record("get", zxv_bind(np_removed_attribute, name), "set",
                                   zxv_bind(np_readonly_attribute, name)));
  }
  zxv_set(obj, zxv_string("tolist"), zxv_bind(np_tolist, obj));
  zxv_set(obj, zxv_string("reshape"), zxv_bind(np_reshape_m, obj));
  zxv_set(obj, zxv_string("flatten"), zxv_bind(np_flatten_m, obj));
#ifdef NP_EXTEND_ARRAY
  np_attach(obj, dtype);
#else
  zxv_set(obj, zxv_string("ravel"), zxv_bind(np_flatten_m, obj));
  zxv_set(obj, zxv_string("copy"), zxv_bind(np_flatten_m, obj));
  zxv_set(obj, zxv_string("transpose"), zxv_bind(np_transpose_impl, obj));
  zxv_set(obj, zxv_string("sum"), zxv_bind(np_sum_b, obj));
  zxv_set(obj, zxv_string("mean"), zxv_bind(np_mean_b, obj));
  zxv_set(obj, zxv_string("min"), zxv_bind(np_min_b, obj));
  zxv_set(obj, zxv_string("max"), zxv_bind(np_max_b, obj));
  zxv_set(obj, zxv_string("argmin"), zxv_bind(np_argmin_b, obj));
  zxv_set(obj, zxv_string("argmax"), zxv_bind(np_argmax_b, obj));
  zxv_set(obj, zxv_string("prod"), zxv_bind(np_prod_b, obj));
  zxv_set(obj, zxv_string("std"), zxv_bind(np_std_b, obj));
  zxv_set(obj, zxv_string("var"), zxv_bind(np_var_b, obj));
#endif
  zxv_set(obj, zxv_string("dot"), zxv_bind(np_dot_m, obj));
  zxv_set(obj, zxv_string("__len__"), zxv_bind(np_len, obj));
  zxv_set(obj, zxv_string("__getitem__"), zxv_bind(np_getitem, obj));
  zxv_set(obj, zxv_string("__setitem__"), zxv_bind(np_setitem, obj));
  zxv_set(obj, zxv_string("__delattr__"), zxv_bind(np_delattr, obj));
  zxv_set(obj, zxv_string("__getslice__"), zxv_bind(np_getslice, obj));
  zxv_set(obj, zxv_string("__iter__"), zxv_bind(np_iter, obj));
  zxv_set(obj, zxv_string("__str__"), zxv_bind(np_str, obj));
  zxv_set(obj, zxv_string("__repr__"), zxv_bind(np_repr, obj));
  zxv_set(obj, zxv_string("__add__"), zxv_bind(np_add_m, obj));
  zxv_set(obj, zxv_string("__radd__"), zxv_bind(np_add_m, obj));
  zxv_set(obj, zxv_string("__sub__"), zxv_bind(np_sub_m, obj));
  zxv_set(obj, zxv_string("__rsub__"), zxv_bind(np_rsub_m, obj));
  zxv_set(obj, zxv_string("__mul__"), zxv_bind(np_mul_m, obj));
  zxv_set(obj, zxv_string("__rmul__"), zxv_bind(np_mul_m, obj));
  zxv_set(obj, zxv_string("__truediv__"), zxv_bind(np_div_m, obj));
  zxv_set(obj, zxv_string("__rtruediv__"), zxv_bind(np_rdiv_m, obj));
  zxv_set(obj, zxv_string("__pow__"), zxv_bind(np_pow_m, obj));
  zxv_set(obj, zxv_string("__matmul__"), zxv_bind(np_matmul_m, obj));
#ifndef NP_EXTEND_ARRAY
  zxv_define_property(obj, zxv_string("T"),
                      zxv_record("get", zxv_bind(np_transpose_impl, obj)));
#endif
  return obj;
}

#endif
