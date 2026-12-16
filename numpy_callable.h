#ifndef ZIRAN_NUMPY_CALLABLE_H
#define ZIRAN_NUMPY_CALLABLE_H

#include "py_numpy.h"

/* Object-callable adapters: vectorize, frompyfunc, fromfunction,
 * apply_along_axis, apply_over_axes, iteration helpers, emath and the
 * exceptions namespace. Iterator adapters use the shared Python next/iter
 * protocol; shape and yielded-value rules remain NumPy semantics. */

static zx_value np_error_message(zx_value message, zx_value args) {
  (void)args;
  return message;
}

static zx_value np_axis_error_type(void);

static zx_value np_axis_error(zx_value context, zx_value args) {
  (void)context;
  zx_value message;
  if (zxv_length(args) >= 2) {
    message = zxv_concat(
        zxv_concat(zxv_string("axis "), zxv_to_string(zxv_get(args, zxv_number(0)))),
        zxv_concat(zxv_string(" is out of bounds for array of dimension "),
                   zxv_to_string(zxv_get(args, zxv_number(1)))));
  } else if (zxv_length(args) == 1) {
    message = zxv_to_string(zxv_get(args, zxv_number(0)));
  } else {
    message = zxv_string("");
  }
  return zxv_record("$type", np_axis_error_type(), "kind", zxv_string("AxisError"),
                    "args", py_tuple_from_array(args), "message", message, "__str__",
                    zxv_bind(np_error_message, message));
}

static zx_value np_axis_error_type(void) {
  static zx_value type;
  if (!zxv_equal(zxv_typeof(type), zxv_string("function"))) {
    type = zxv_bind(np_axis_error, zxv_undefined());
    zxv_set(type, zxv_string("kind"), zxv_string("AxisError"));
    zxv_set(type, zxv_string("__name__"), zxv_string("AxisError"));
  }
  return type;
}

static zx_value np_too_hard_error_type(void);

static zx_value np_too_hard_error(zx_value context, zx_value args) {
  (void)context;
  zx_value message = zxv_length(args) == 0 ? zxv_string("")
                     : zxv_length(args) == 1
                         ? zxv_to_string(zxv_get(args, zxv_number(0)))
                         : zxv_to_string(args);
  return zxv_record("$type", np_too_hard_error_type(), "kind",
                    zxv_string("TooHardError"), "args", py_tuple_from_array(args),
                    "message", message, "__str__", zxv_bind(np_error_message, message));
}

static zx_value np_too_hard_error_type(void) {
  static zx_value type;
  if (!zxv_equal(zxv_typeof(type), zxv_string("function"))) {
    type = zxv_bind(np_too_hard_error, zxv_undefined());
    zxv_set(type, zxv_string("kind"), zxv_string("TooHardError"));
    zxv_set(type, zxv_string("__name__"), zxv_string("TooHardError"));
  }
  return type;
}

/* Row-major coordinate tuple for a flat index; callers guarantee dim > 0. */
static zx_value np_coords(zx_value shape, size_t index) {
  return py_tuple_from_array(np_positions(shape, (int)index));
}

/* Map a callable over every leaf; vectorize and frompyfunc share this core
 * but differ in result dtype: frompyfunc yields object, vectorize infers. */
static zx_value np_callmap_core(zx_value fn, zx_value args, zx_value dtype) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value x = py_require_arg(args, n, 0, kw, "array");
  zx_value shape;
  zx_value data = np_from_nested(x, &shape);
  zx_value out = zxv_array();
  for (size_t i = 0; i < (size_t)zxv_length(data); i++) {
    zxv_set(out, zxv_number((double)i),
            zxv_call1(fn, zxv_get(data, zxv_number((double)i))));
  }
  return np_make(out, shape, dtype);
}

static zx_value np_callmap_infer(zx_value fn, zx_value args);

static zx_value np_vectorize(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value fn = py_require_arg(args, n, 0, kw, "pyfunc");
  return zxv_bind(np_callmap_infer, fn);
}

static zx_value np_callmap_infer(zx_value fn, zx_value args) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value x = py_require_arg(args, n, 0, kw, "array");
  zx_value shape;
  zx_value data = np_from_nested(x, &shape);
  zx_value out = zxv_array();
  for (size_t i = 0; i < (size_t)zxv_length(data); i++) {
    zxv_set(out, zxv_number((double)i),
            zxv_call1(fn, zxv_get(data, zxv_number((double)i))));
  }
  return np_make(out, shape, zxv_string(np_infer_dtype(out)));
}

static zx_value np_callmap_object(zx_value fn, zx_value args) {
  return np_callmap_core(fn, args, zxv_string("object"));
}

static zx_value np_frompyfunc(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value fn = py_require_arg(args, n, 0, kw, "func");
  int nin = (int)zxv_as_number(py_require_arg(args, n, 1, kw, "nin"));
  int nout = (int)zxv_as_number(py_require_arg(args, n, 2, kw, "nout"));
  if (nin != 1 || nout != 1) {
    py_throw("NotImplementedError", "frompyfunc supports nin == nout == 1");
  }
  return zxv_bind(np_callmap_object, fn);
}

static zx_value np_fromfunction(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value fn = py_require_arg(args, n, 0, kw, "function");
  zx_value shape = np_parse_shape(py_require_arg(args, n, 1, kw, "shape"));
  size_t count = np_shape_size(shape);
  zx_value data = zxv_array();
  for (size_t i = 0; i < count; i++) {
    zxv_set(data, zxv_number((double)i), zxv_call(fn, np_coords(shape, i)));
  }
  return np_make(data, shape, zxv_string("float64"));
}

static zx_value np_apply_along_axis(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value fn = py_require_arg(args, n, 0, kw, "func1d");
  zx_value arr = np_as_array(py_require_arg(args, n, 2, kw, "array"));
  int axis = (int)zxv_as_number(py_require_arg(args, n, 1, kw, "axis"));
  zx_value shape = zxv_get(arr, zxv_string("shape"));
  int nd = zxv_length(shape);
  if (axis < 0) {
    axis += nd;
  }
  if (axis < 0 || axis >= nd) {
    py_throw("ValueError", "axis out of bounds");
  }
  int outer = 1, inner = 1;
  for (int d = 0; d < axis; d++) {
    outer *= (int)zxv_as_number(zxv_get(shape, zxv_number((double)d)));
  }
  for (int d = axis + 1; d < nd; d++) {
    inner *= (int)zxv_as_number(zxv_get(shape, zxv_number((double)d)));
  }
  int axis_len = (int)zxv_as_number(zxv_get(shape, zxv_number((double)axis)));
  zx_value data = zxv_get(arr, zxv_string("_data"));
  zx_value out = zxv_array();
  for (int o = 0; o < outer; o++) {
    for (int k = 0; k < inner; k++) {
      zx_value row = zxv_array();
      for (int j = 0; j < axis_len; j++) {
        zxv_set(
            row, zxv_number((double)j),
            zxv_get(data, zxv_number((double)(o * axis_len * inner + j * inner + k))));
      }
      zx_value row_arr =
          np_make(row, py_tuple_from_array(zxv_list(zxv_number((double)axis_len))),
                  zxv_get(arr, zxv_string("dtype")));
      zxv_set(out, zxv_number((double)(o * inner + k)), zxv_call1(fn, row_arr));
    }
  }
  zx_value out_shape = zxv_array();
  int j = 0;
  for (int d = 0; d < nd; d++) {
    if (d != axis) {
      zxv_set(out_shape, zxv_number((double)j++),
              zxv_get(shape, zxv_number((double)d)));
    }
  }
  return np_make(out, py_tuple_from_array(out_shape), zxv_string(np_infer_dtype(out)));
}

static zx_value np_apply_over_axes(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value fn = py_require_arg(args, n, 0, kw, "func");
  zx_value cur = np_as_array(py_require_arg(args, n, 1, kw, "a"));
  zx_value axes = py_require_arg(args, n, 2, kw, "axes");
  int rank = zxv_length(zxv_get(cur, zxv_string("shape")));
  for (size_t k = 0; k < (size_t)zxv_length(axes); k++) {
    int axis = (int)zxv_as_number(zxv_get(axes, zxv_number((double)k)));
    if (axis < 0) {
      axis += rank;
    }
    cur = np_as_array(zxv_call2(fn, cur, zxv_number((double)axis)));
    int nd = zxv_length(zxv_get(cur, zxv_string("shape")));
    if (nd < rank) {
      /* A reduced axis is reinserted as length one, matching upstream. */
      zx_value reduced = zxv_get(cur, zxv_string("shape"));
      zx_value shape = zxv_array();
      int j = 0;
      for (int d = 0; d < rank; d++) {
        zxv_set(shape, zxv_number((double)d),
                d == axis ? zxv_number(1) : zxv_get(reduced, zxv_number((double)j++)));
      }
      cur = np_make(zxv_get(cur, zxv_string("_data")), py_tuple_from_array(shape),
                    zxv_get(cur, zxv_string("dtype")));
    }
  }
  return cur;
}

static Value np_cursor_self(Value self, Value args) {
  (void)args;
  return self;
}

/* A single-element property-backed storage view, as used for mapped arrays.
 * The bound owner keeps the source alive and reads its current value. */
static Value np_cursor_element(Value owner, Value args) {
  (void)args;
  return zx_get(zx_get(zx_get(owner, 0), "_data"), zx_get(owner, 1));
}

static Value np_cursor_view(Value cursor, Value operand, int offset) {
  Value data = zx_props("length", 1);
  zxv_define_property(
      data, zx("0"),
      zx_props("get", zxv_bind(np_cursor_element, zx_list(operand, offset))));
  Value view = np_make(data, py_tuple_from_array(zx_array()), np_dtype_name(operand));
  zx_set(view, "base", cursor);
  zx_set(view, "_readonly", zx_bool(1));
  zx_set(zx_get(view, "flags"), "writeable", zx_bool(0));
  zx_set(zx_get(view, "flags"), "owndata", zx_bool(0));
  return view;
}

static Value np_cursor_next(Value self, Value args) {
  (void)args;
  int i = zx_number(zx_get(self, "_index"));
  int count = zx_number(zx_get(self, "_count"));
  if (i >= count) {
    return zx_props("done", zx_bool(1));
  }
  Value shape = zx_get(self, "_shape"), result;
  int mode = zx_number(zx_get(self, "_mode"));
  if (mode == 0) {
    result = np_coords(shape, (size_t)i);
  } else if (mode == 1) {
    result = py_tuple_from_array(
        zx_list(np_coords(shape, (size_t)i), zx_get(zx_get(self, "_data"), i)));
  } else {
    Value operands = zx_get(self, "_operands"), values = zx_array();
    int n = zx_length(operands);
    for (int j = 0; j < n; j++) {
      Value operand = zx_get(operands, j);
      int offset = np_broadcast_offset(np_dims(operand), shape, i);
      zx_set(values, j, np_cursor_view(self, operand, offset));
    }
    result = n == 1 ? zx_get(values, 0) : py_tuple_from_array(values);
  }
  zx_set(self, "_index", i + 1);
  return zx_props("done", zx_bool(0), "value", result);
}

static Value np_cursor(int mode, Value shape, int count) {
  Value self = zx_props("_mode", mode, "_shape", shape, "_index", 0, "_count", count);
  zx_set(self, "next", zxv_bind(np_cursor_next, self));
  zx_set(self, "__iter__", zxv_bind(np_cursor_self, self));
  return self;
}

static zx_value np_ndenumerate(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value arr = np_typed_array(py_require_arg(args, n, 0, kw, "arr"), zx_null(), 0);
  zx_value shape = zxv_get(arr, zxv_string("shape"));
  size_t count = np_shape_size(shape);
  zx_value data = zxv_get(arr, zxv_string("_data"));
  zx_value out = np_cursor(1, shape, (int)count);
  zx_set(out, "_data", data);
  return out;
}

static zx_value np_ndindex(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  (void)kw;
  size_t n = py_split_args(args, &kw);
  zx_value dims;
  if (n == 1 && zxv_is_array(zxv_get(args, zxv_number(0)))) {
    dims = py_to_array(zxv_get(args, zxv_number(0)));
  } else {
    dims = zxv_array();
    for (size_t i = 0; i < n; i++) {
      zxv_set(dims, zxv_number((double)i), zxv_get(args, zxv_number((double)i)));
    }
  }
  zx_value shape = py_tuple_from_array(dims);
  for (size_t i = 0; i < (size_t)zxv_length(shape); i++) {
    Value dim = zx_get(shape, (int)i);
    if (!zxv_is_number(dim) || floor(zx_number(dim)) != zx_number(dim)) {
      py_throw("TypeError", "an integer is required");
    }
    if (zx_number(dim) < 0) {
      py_throw("ValueError", "negative dimensions are not allowed");
    }
  }
  size_t count = np_shape_size(shape);
  return np_cursor(0, shape, (int)count);
}

static zx_value np_nditer(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  Value input = py_require_arg(args, n, 0, kw, "op");
  Value raw = zxv_is_array(input) ? input : zx_list(input);
  if (!zx_length(raw)) {
    py_throw("ValueError", "Must provide at least one operand");
  }
  Value operands = zx_array(), shape = zx_array();
  for (int i = 0; i < zx_length(raw); i++) {
    Value operand = np_typed_array(zx_get(raw, i), zx_null(), 0);
    zx_set(operands, i, operand);
    shape = np_broadcast_shape(shape, np_dims(operand));
  }
  int count = (int)np_shape_size(shape);
  if (!count) {
    py_throw("ValueError", "Iteration of zero-sized operands is not enabled");
  }
  Value out = np_cursor(2, shape, count);
  zx_set(out, "_operands", operands);
  return out;
}

/* np.emath: real results for nonnegative inputs, complex branch cuts for
 * negative reals (sqrt -> i*sqrt(-x), log family -> log(-x) + i*pi). */
static zx_value np_emath_one(int op, zx_value v) {
  double x = zxv_as_number(v);
  if (x >= 0 || isnan(x)) {
    return zxv_number(op == 0   ? sqrt(x)
                      : op == 1 ? log(x)
                      : op == 2 ? log10(x)
                                : log2(x));
  }
  double real = op == 0 ? 0 : op == 1 ? log(-x) : op == 2 ? log10(-x) : log2(-x);
  double imag = op == 0   ? sqrt(-x)
                : op == 1 ? M_PI
                : op == 2 ? M_PI / log(10)
                          : M_PI / log(2);
  return zxv_record("real", zxv_number(real), "imag", zxv_number(imag));
}

static zx_value np_emath(zx_value mode, zx_value args) {
  int op = (int)zxv_as_number(mode); /* 0 sqrt, 1 log, 2 log10, 3 log2 */
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value x = py_require_arg(args, n, 0, kw, "x");
  if (!np_is_array(x) && !zxv_is_array(x)) {
    return np_emath_one(op, x);
  }
  zx_value shape;
  zx_value data = np_from_nested(x, &shape);
  zx_value out = zxv_array();
  int complex_out = 0;
  for (size_t i = 0; i < (size_t)zxv_length(data); i++) {
    zx_value v = np_emath_one(op, zxv_get(data, zxv_number((double)i)));
    if (!zxv_is_number(v)) {
      complex_out = 1;
    }
    zxv_set(out, zxv_number((double)i), v);
  }
  return np_make(out, shape, zxv_string(complex_out ? "complex128" : "float64"));
}

static zx_value np_emath_namespace(void) {
  zx_value ns = zxv_object();
  zxv_set(ns, zxv_string("sqrt"), zxv_bind(np_emath, zxv_number(0)));
  zxv_set(ns, zxv_string("log"), zxv_bind(np_emath, zxv_number(1)));
  zxv_set(ns, zxv_string("log10"), zxv_bind(np_emath, zxv_number(2)));
  zxv_set(ns, zxv_string("log2"), zxv_bind(np_emath, zxv_number(3)));
  return ns;
}

static zx_value np_exceptions_namespace(void) {
  zx_value ns = zxv_object();
  zxv_set(ns, zxv_string("AxisError"), np_axis_error_type());
  zxv_set(ns, zxv_string("TooHardError"), np_too_hard_error_type());
  return ns;
}

#endif
