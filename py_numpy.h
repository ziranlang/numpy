#ifndef ZIRAN_PY_NUMPY_H
#define ZIRAN_PY_NUMPY_H

#include "py_common.h"

/* Shared C99 ndarray representation & operations for numpy and numpy.linalg. */

static int np_is_array(zx_value v) {
  return !py_absent(v) && !zxv_is_array(v) && !zxv_is_string(v) &&
         zxv_truth(zxv_get(v, zxv_string("_ndarray")));
}

static size_t np_shape_size(zx_value shape) {
  size_t nd = (size_t)zxv_length(shape);
  if (nd == 0) {
    return 0;
  }
  size_t total = 1;
  for (size_t i = 0; i < nd; i++) {
    total *= (size_t)zxv_as_number(zxv_get(shape, zxv_number((double)i)));
  }
  return total;
}

static zx_value np_make(zx_value data, zx_value shape, zx_value dtype);

static zx_value np_parse_shape(zx_value shape_arg) {
  if (zxv_is_number(shape_arg)) {
    return py_tuple_from_array(zxv_list(shape_arg));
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
    return zxv_array();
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
    return zxv_concat(
        zxv_string("["),
        zxv_concat(zxv_method1(parts, "join", zxv_string(" ")), zxv_string("]")));
  }
  for (size_t i = 0; i < count; i++) {
    zxv_set(parts, zxv_number((double)i), np_str_rec(data, shape, dim + 1, offset));
  }
  return zxv_concat(
      zxv_string("["),
      zxv_concat(zxv_method1(parts, "join", zxv_string("\n ")), zxv_string("]")));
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
  zx_value lo_v = zxv_get(args, zxv_number(0));
  zx_value hi_v = zxv_get(args, zxv_number(1));
  zx_value step_v = zxv_get(args, zxv_number(2));
  zx_value shape = zxv_get(self, zxv_string("shape"));
  zx_value data = zxv_get(self, zxv_string("_data"));
  long long n0 = (long long)zxv_as_number(zxv_get(shape, zxv_number(0)));
  long long step = py_absent(step_v) ? 1 : (long long)zxv_as_number(step_v);
  if (step == 0) {
    py_throw("ValueError", "slice step cannot be zero");
  }
  long long lo =
      py_absent(lo_v) ? (step > 0 ? 0 : n0 - 1) : (long long)zxv_as_number(lo_v);
  long long hi =
      py_absent(hi_v) ? (step > 0 ? n0 : -n0 - 1) : (long long)zxv_as_number(hi_v);
  if (lo < 0) {
    lo += n0;
  }
  if (hi < 0 && !py_absent(hi_v)) {
    hi += n0;
  }
  if (step > 0) {
    if (lo < 0) {
      lo = 0;
    }
    if (hi > n0) {
      hi = n0;
    }
  } else {
    if (lo >= n0) {
      lo = n0 - 1;
    }
    if (hi < -1) {
      hi = -1;
    }
  }
  size_t stride = np_shape_size(shape) / (size_t)(n0 ? n0 : 1);
  zx_value out_data = zxv_array();
  size_t oidx = 0, rows = 0;
  for (long long r = lo; step > 0 ? r < hi : r > hi; r += step) {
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
  return zxv_method0(rows, "values");
}

static zx_value np_from_nested(zx_value val, zx_value *shape_out) {
  zx_value data = zxv_array();
  if (np_is_array(val)) {
    *shape_out = zxv_get(val, zxv_string("shape"));
    zx_value src = zxv_get(val, zxv_string("_data"));
    for (size_t i = 0; i < (size_t)zxv_length(src); i++) {
      zxv_set(data, zxv_number((double)i), zxv_get(src, zxv_number((double)i)));
    }
    return data;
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
          np_from_nested(zxv_get(arr, zxv_number((double)i)), &sub_shape);
      if (i == 0) {
        inner_shape = sub_shape;
      } else if (np_shape_size(sub_shape) != np_shape_size(inner_shape)) {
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
    zxv_set(data, zxv_number((double)i),
            zxv_number(zxv_as_number(zxv_get(arr, zxv_number((double)i)))));
  }
  *shape_out = py_tuple_from_array(zxv_list(zxv_number((double)len0)));
  return data;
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
  if (zxv_is_number(b)) {
    double s = zxv_as_number(b);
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

static zx_value np_matmul_pair(zx_value a, zx_value b) {
  a = np_as_array(a);
  b = np_as_array(b);
  zx_value sa = zxv_get(a, zxv_string("shape"));
  zx_value sb = zxv_get(b, zxv_string("shape"));
  zx_value da = zxv_get(a, zxv_string("_data"));
  zx_value db = zxv_get(b, zxv_string("_data"));
  size_t na = (size_t)zxv_length(sa), nb = (size_t)zxv_length(sb);
  if (na == 1 && nb == 1) {
    size_t k = (size_t)zxv_as_number(zxv_get(sa, zxv_number(0)));
    if (k != (size_t)zxv_as_number(zxv_get(sb, zxv_number(0)))) {
      py_throw("ValueError", "shapes not aligned");
    }
    double sum = 0.0;
    for (size_t i = 0; i < k; i++) {
      sum += zxv_as_number(zxv_get(da, zxv_number((double)i))) *
             zxv_as_number(zxv_get(db, zxv_number((double)i)));
    }
    return zxv_number(sum);
  }
  if (na == 2 && nb == 2) {
    size_t r = (size_t)zxv_as_number(zxv_get(sa, zxv_number(0)));
    size_t k = (size_t)zxv_as_number(zxv_get(sa, zxv_number(1)));
    size_t k2 = (size_t)zxv_as_number(zxv_get(sb, zxv_number(0)));
    size_t c = (size_t)zxv_as_number(zxv_get(sb, zxv_number(1)));
    if (k != k2) {
      py_throw("ValueError", "matmul: Input operand mismatch");
    }
    zx_value out = zxv_array();
    for (size_t i = 0; i < r; i++) {
      for (size_t j = 0; j < c; j++) {
        double sum = 0.0;
        for (size_t p = 0; p < k; p++) {
          sum += zxv_as_number(zxv_get(da, zxv_number((double)(i * k + p)))) *
                 zxv_as_number(zxv_get(db, zxv_number((double)(p * c + j))));
        }
        zxv_set(out, zxv_number((double)(i * c + j)), zxv_number(sum));
      }
    }
    return np_make(
        out,
        py_tuple_from_array(zxv_list(zxv_number((double)r), zxv_number((double)c))),
        zxv_string("float64"));
  }
  if (na == 2 && nb == 1) {
    size_t r = (size_t)zxv_as_number(zxv_get(sa, zxv_number(0)));
    size_t k = (size_t)zxv_as_number(zxv_get(sa, zxv_number(1)));
    if (k != (size_t)zxv_as_number(zxv_get(sb, zxv_number(0)))) {
      py_throw("ValueError", "matmul: Input operand mismatch");
    }
    zx_value out = zxv_array();
    for (size_t i = 0; i < r; i++) {
      double sum = 0.0;
      for (size_t p = 0; p < k; p++) {
        sum += zxv_as_number(zxv_get(da, zxv_number((double)(i * k + p)))) *
               zxv_as_number(zxv_get(db, zxv_number((double)p)));
      }
      zxv_set(out, zxv_number((double)i), zxv_number(sum));
    }
    return np_make(out, py_tuple_from_array(zxv_list(zxv_number((double)r))),
                   zxv_string("float64"));
  }
  py_throw("ValueError", "unsupported matmul dimensions");
  return zxv_undefined();
}

static zx_value np_matmul_m(zx_value self, zx_value args) {
  return np_matmul_pair(self, zxv_get(args, zxv_number(0)));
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
  return np_make(data, shape, zxv_get(self, zxv_string("dtype")));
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

static zx_value np_make(zx_value data, zx_value shape, zx_value dtype) {
  size_t nd = (size_t)zxv_length(shape);
  size_t sz = (size_t)zxv_length(data);
  zx_value obj = zxv_record("_ndarray", zxv_boolean(1), "_data", data, "shape", shape,
                            "ndim", zxv_number((double)nd), "size",
                            zxv_number((double)sz), "dtype", dtype);
  zxv_set(obj, zxv_string("tolist"), zxv_bind(np_tolist, obj));
  zxv_set(obj, zxv_string("reshape"), zxv_bind(np_reshape_m, obj));
  zxv_set(obj, zxv_string("flatten"), zxv_bind(np_flatten_m, obj));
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
  zxv_set(obj, zxv_string("dot"), zxv_bind(np_matmul_m, obj));
  zxv_set(obj, zxv_string("__len__"), zxv_bind(np_len, obj));
  zxv_set(obj, zxv_string("__getitem__"), zxv_bind(np_getitem, obj));
  zxv_set(obj, zxv_string("__setitem__"), zxv_bind(np_setitem, obj));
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
  zxv_define_property(obj, zxv_string("T"),
                      zxv_record("get", zxv_bind(np_transpose_impl, obj)));
  return obj;
}

/* ---- Linear algebra helpers (shared by numpy.linalg) ---- */

static zx_value np_linalg_norm(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value a = np_as_array(py_require_arg(args, n, 0, kw, "x"));
  zx_value ord_v = py_arg(args, n, 1, kw, "ord", zxv_null());
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  if (py_absent(ord_v) || (zxv_is_number(ord_v) && zxv_as_number(ord_v) == 2.0)) {
    double ss = 0.0;
    for (size_t i = 0; i < len; i++) {
      double v = zxv_as_number(zxv_get(da, zxv_number((double)i)));
      ss += v * v;
    }
    return zxv_number(sqrt(ss));
  }
  double ord = zxv_as_number(ord_v);
  if (ord == 1.0) {
    double s = 0.0;
    for (size_t i = 0; i < len; i++) {
      s += fabs(zxv_as_number(zxv_get(da, zxv_number((double)i))));
    }
    return zxv_number(s);
  }
  double p = 0.0;
  for (size_t i = 0; i < len; i++) {
    p += pow(fabs(zxv_as_number(zxv_get(da, zxv_number((double)i)))), ord);
  }
  return zxv_number(pow(p, 1.0 / ord));
}

static size_t check_square_matrix(zx_value a, double **buf_out) {
  a = np_as_array(a);
  zx_value shape = zxv_get(a, zxv_string("shape"));
  if (zxv_length(shape) != 2) {
    py_throw("ValueError", "matrix must be 2-dimensional");
  }
  size_t r = (size_t)zxv_as_number(zxv_get(shape, zxv_number(0)));
  size_t c = (size_t)zxv_as_number(zxv_get(shape, zxv_number(1)));
  if (r != c) {
    py_throw("ValueError", "matrix must be square");
  }
  zx_value da = zxv_get(a, zxv_string("_data"));
  double *m = (double *)malloc(r * r * sizeof(double));
  for (size_t i = 0; i < r * r; i++) {
    m[i] = zxv_as_number(zxv_get(da, zxv_number((double)i)));
  }
  *buf_out = m;
  return r;
}

static zx_value np_linalg_det(zx_value ctx, zx_value args) {
  (void)ctx;
  double *m = NULL;
  size_t n = check_square_matrix(zxv_get(args, zxv_number(0)), &m);
  double det = 1.0;
  for (size_t i = 0; i < n; i++) {
    size_t piv = i;
    for (size_t r = i + 1; r < n; r++) {
      if (fabs(m[r * n + i]) > fabs(m[piv * n + i])) {
        piv = r;
      }
    }
    if (piv != i) {
      for (size_t c = i; c < n; c++) {
        double t = m[i * n + c];
        m[i * n + c] = m[piv * n + c];
        m[piv * n + c] = t;
      }
      det = -det;
    }
    if (fabs(m[i * n + i]) < 1e-15) {
      free(m);
      return zxv_number(0.0);
    }
    det *= m[i * n + i];
    for (size_t r = i + 1; r < n; r++) {
      double f = m[r * n + i] / m[i * n + i];
      for (size_t c = i + 1; c < n; c++) {
        m[r * n + c] -= f * m[i * n + c];
      }
    }
  }
  free(m);
  return zxv_number(det);
}

static zx_value np_linalg_solve(zx_value ctx, zx_value args) {
  (void)ctx;
  double *a = NULL;
  size_t n = check_square_matrix(zxv_get(args, zxv_number(0)), &a);
  zx_value b_arr = np_as_array(zxv_get(args, zxv_number(1)));
  zx_value sb = zxv_get(b_arr, zxv_string("shape"));
  zx_value db = zxv_get(b_arr, zxv_string("_data"));
  size_t b_cols =
      zxv_length(sb) == 1 ? 1 : (size_t)zxv_as_number(zxv_get(sb, zxv_number(1)));
  if ((size_t)zxv_as_number(zxv_get(sb, zxv_number(0))) != n) {
    free(a);
    py_throw("ValueError", "incompatible dimensions in linalg.solve");
  }
  double *b = (double *)malloc(n * b_cols * sizeof(double));
  for (size_t i = 0; i < n * b_cols; i++) {
    b[i] = zxv_as_number(zxv_get(db, zxv_number((double)i)));
  }
  for (size_t i = 0; i < n; i++) {
    size_t piv = i;
    for (size_t r = i + 1; r < n; r++) {
      if (fabs(a[r * n + i]) > fabs(a[piv * n + i])) {
        piv = r;
      }
    }
    if (piv != i) {
      for (size_t c = 0; c < n; c++) {
        double t = a[i * n + c];
        a[i * n + c] = a[piv * n + c];
        a[piv * n + c] = t;
      }
      for (size_t c = 0; c < b_cols; c++) {
        double t = b[i * b_cols + c];
        b[i * b_cols + c] = b[piv * b_cols + c];
        b[piv * b_cols + c] = t;
      }
    }
    double diag = a[i * n + i];
    if (fabs(diag) < 1e-15) {
      free(a);
      free(b);
      py_throw("ValueError", "Singular matrix");
    }
    for (size_t c = i; c < n; c++) {
      a[i * n + c] /= diag;
    }
    for (size_t c = 0; c < b_cols; c++) {
      b[i * b_cols + c] /= diag;
    }
    for (size_t r = 0; r < n; r++) {
      if (r == i) {
        continue;
      }
      double f = a[r * n + i];
      for (size_t c = i; c < n; c++) {
        a[r * n + c] -= f * a[i * n + c];
      }
      for (size_t c = 0; c < b_cols; c++) {
        b[r * b_cols + c] -= f * b[i * b_cols + c];
      }
    }
  }
  zx_value out = zxv_array();
  for (size_t i = 0; i < n * b_cols; i++) {
    zxv_set(out, zxv_number((double)i), zxv_number(b[i]));
  }
  free(a);
  free(b);
  return np_make(out, sb, zxv_string("float64"));
}

static zx_value np_linalg_inv(zx_value ctx, zx_value args) {
  double *a = NULL;
  size_t n = check_square_matrix(zxv_get(args, zxv_number(0)), &a);
  free(a);
  zx_value eye = zxv_array();
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < n; j++) {
      zxv_set(eye, zxv_number((double)(i * n + j)), zxv_number(i == j ? 1.0 : 0.0));
    }
  }
  zx_value id_mat = np_make(
      eye, py_tuple_from_array(zxv_list(zxv_number((double)n), zxv_number((double)n))),
      zxv_string("float64"));
  return np_linalg_solve(ctx, zxv_list(zxv_get(args, zxv_number(0)), id_mat));
}

static zx_value np_linalg_namespace(void) {
  zx_value ns = zxv_object();
  zxv_set(ns, zxv_string("norm"), zxv_bind(np_linalg_norm, zxv_undefined()));
  zxv_set(ns, zxv_string("det"), zxv_bind(np_linalg_det, zxv_undefined()));
  zxv_set(ns, zxv_string("inv"), zxv_bind(np_linalg_inv, zxv_undefined()));
  zxv_set(ns, zxv_string("solve"), zxv_bind(np_linalg_solve, zxv_undefined()));
  return ns;
}

#endif
