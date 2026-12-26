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
static void np_attach(zx_value a, zx_value dtype);
static zx_value np_dtype_name(zx_value value);
static zx_value np_typed_array(zx_value obj, zx_value dtype, int copy_mode);
static zx_value np_reshaped(zx_value a, zx_value shape);
static zx_value np_getitem(zx_value self, zx_value args);
static zx_value np_setitem(zx_value self, zx_value args);
static zx_value np_getslice(zx_value self, zx_value args);
static zx_value np_iter(zx_value self, zx_value args);
static zx_value np_str(zx_value self, zx_value args);
static zx_value np_repr(zx_value self, zx_value args);
static zx_value np_put(zx_value a, int offset, zx_value value);

/* Makes Python's floats. It is set when a Python program imports NumPy, and stays unset
 * for languages with one type of number. */
static zx_value np_float_factory, np_complex_factory;
static int np_python_numbers;

static int np_in_python(void) {
  return np_python_numbers;
}

/* An element of an array of type NAME as the program sees it. */
static zx_value np_scalar(zx_value name, zx_value value) {
  int kind = zxv_char_code(name, 0);
  if (kind == 'r' && zxv_is_array(value)) {
    return py_tuple_from_array(py_list_copy(value));
  }
  if (np_in_python() && kind == 'f' && zxv_is_number(value)) {
    return zxv_call1(np_float_factory, value);
  }
  if (np_in_python() && kind == 'c') {
    return zxv_is_number(value)
               ? zxv_call2(np_complex_factory, value, zxv_number(0))
               : zxv_call2(np_complex_factory, zxv_get(value, zxv_string("real")),
                           zxv_get(value, zxv_string("imag")));
  }
  return value;
}

static zx_value np_parse_shape(zx_value shape_arg) {
  if (np_is_number(shape_arg)) {
    return py_tuple_from_array(zxv_list(np_plain(shape_arg)));
  }
  return py_tuple_from_array(py_to_array(shape_arg));
}

static zx_value np_tolist_rec(zx_value name, zx_value data, zx_value shape, size_t dim,
                              size_t *offset) {
  size_t nd = (size_t)zxv_length(shape);
  size_t count = (size_t)zxv_as_number(zxv_get(shape, zxv_number((double)dim)));
  zx_value out = zxv_array();
  if (dim + 1 == nd) {
    for (size_t i = 0; i < count; i++) {
      zxv_set(out, zxv_number((double)i),
              np_scalar(name, zxv_get(data, zxv_number((double)((*offset)++)))));
    }
    return out;
  }
  for (size_t i = 0; i < count; i++) {
    zxv_set(out, zxv_number((double)i),
            np_tolist_rec(name, data, shape, dim + 1, offset));
  }
  return out;
}

static zx_value np_tolist(zx_value self, zx_value args) {
  (void)args;
  zx_value data = zxv_get(self, zxv_string("_data"));
  zx_value shape = zxv_get(self, zxv_string("shape"));
  if (zxv_length(shape) == 0) {
    return np_scalar(np_dtype_name(self), zxv_get(data, zxv_number(0)));
  }
  size_t off = 0;
  return np_tolist_rec(np_dtype_name(self), data, shape, 0, &off);
}

static zx_value np_len(zx_value self, zx_value args) {
  (void)args;
  zx_value shape = zxv_get(self, zxv_string("shape"));
  if (!zxv_length(shape)) {
    py_throw("TypeError", "len() of unsized object");
  }
  return zxv_get(shape, zxv_number(0));
}

static const char *np_infer_leaf(Value v);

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
  if (np_infer_leaf(val)) {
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
  return np_typed_array(v, zxv_null(), 0);
}

#include "numpy_linalg_tensor.h"

static zx_value np_matmul_m(zx_value self, zx_value args) {
  return la_product_op(zxv_number(LA_MM), zxv_list(self, zxv_get(args, zxv_number(0))));
}

static zx_value np_dot_m(zx_value self, zx_value args) {
  return la_product_op(zxv_number(LA_DOT),
                       zxv_list(self, zxv_get(args, zxv_number(0))));
}

static zx_value np_reshape_m(zx_value self, zx_value args) {
  zx_value shape = (zxv_length(args) == 1)
                       ? np_parse_shape(zxv_get(args, zxv_number(0)))
                       : py_tuple_from_array(args);
  shape = py_tuple_from_array(py_list_copy(shape));
  size_t total = np_shape_size(zxv_get(self, zxv_string("shape")));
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
    py_throw_val("ValueError",
                 zx_join("cannot reshape array of size ", np_int_text((double)total),
                         " into shape (", np_shape_text(shape, ","),
                         nd == 1 ? ",)" : ")"));
  }
  return np_reshaped(self, shape);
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

/* NumPy 2.x keeps these names as descriptors which fail on instance access.
 * Put them on the common representation, including linalg-produced arrays. */
static zx_value np_removed_attribute(zx_value context, zx_value args) {
  zx_value self = zxv_get(context, zxv_number(0)),
           name = zxv_get(context, zxv_number(1));
  if (zxv_truth(zxv_get(self, zxv_string("_recarray")))) {
    py_throw_val(
        "AttributeError",
        zxv_join_items(zxv_list(zxv_string("recarray has no attribute "), name),
                       zxv_string("")));
  }
  if (zxv_equal(name, zxv_string("ptp")) &&
      zxv_truth(zxv_get(self, zxv_string("_matrix_ptp")))) {
    return zxv_get(self, zxv_string("_matrix_ptp"));
  }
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
                        zxv_record("get",
                                   zxv_bind(np_removed_attribute, zxv_list(obj, name)),
                                   "set", zxv_bind(np_readonly_attribute, name)));
  }
  zxv_set(obj, zxv_string("tolist"), zxv_bind(np_tolist, obj));
  zxv_set(obj, zxv_string("reshape"), zxv_bind(np_reshape_m, obj));
  zxv_set(obj, zxv_string("flatten"), zxv_bind(np_flatten_m, obj));
  np_attach(obj, dtype);
  zxv_set(obj, zxv_string("dot"), zxv_bind(np_dot_m, obj));
  zxv_set(obj, zxv_string("__len__"), zxv_bind(np_len, obj));
  zxv_set(obj, zxv_string("__getitem__"), zxv_bind(np_getitem, obj));
  zxv_set(obj, zxv_string("__setitem__"), zxv_bind(np_setitem, obj));
  zxv_set(obj, zxv_string("__delattr__"), zxv_bind(np_delattr, obj));
  zxv_set(obj, zxv_string("__getslice__"), zxv_bind(np_getslice, obj));
  zxv_set(obj, zxv_string("__iter__"), zxv_bind(np_iter, obj));
  zxv_set(obj, zxv_string("__str__"), zxv_bind(np_str, obj));
  zxv_set(obj, zxv_string("__repr__"), zxv_bind(np_repr, obj));
  zxv_set(obj, zxv_string("__matmul__"), zxv_bind(np_matmul_m, obj));
  return obj;
}

#endif
