#ifndef ZIRAN_NUMPY_CALLABLE_H
#define ZIRAN_NUMPY_CALLABLE_H

#include "py_numpy.h"

/* Object-callable adapters: vectorize, frompyfunc, fromfunction,
 * apply_along_axis, apply_over_axes, iteration helpers, emath and the
 * exceptions namespace. Iterator adapters use the shared Python next/iter
 * protocol; shape and yielded-value rules remain NumPy semantics. */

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
  zx_value x = np_as_array(py_require_arg(args, n, 0, kw, "array")),
           from = np_dtype_name(x);
  zx_value shape;
  zx_value data = np_from_nested(x, &shape);
  zx_value out = zxv_array();
  for (size_t i = 0; i < (size_t)zxv_length(data); i++) {
    zxv_set(out, zxv_number((double)i),
            zxv_call1(fn, np_scalar(from, zxv_get(data, zxv_number((double)i)))));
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
  zx_value x = np_as_array(py_require_arg(args, n, 0, kw, "array")),
           from = np_dtype_name(x);
  zx_value shape;
  zx_value data = np_from_nested(x, &shape);
  zx_value out = zxv_array();
  for (size_t i = 0; i < (size_t)zxv_length(data); i++) {
    zxv_set(out, zxv_number((double)i),
            zxv_call1(fn, np_scalar(from, zxv_get(data, zxv_number((double)i)))));
  }
  return zxv_length(shape) ? np_make(zxv_get(np_as_array(out), zxv_string("_data")),
                                     shape, np_dtype_name(np_as_array(out)))
                           : zxv_get(out, zxv_number(0));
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
  if (np_in_python()) {
    /* The function gets one array of positions for each axis. */
    zx_value grids = np_grids(zxv_string("indices"), zxv_list(shape)),
             each = zxv_array();
    for (int i = 0; i < zxv_length(shape); i++) {
      zxv_append(each, np_typed_array(
                           np_getitem(grids, zxv_list(zxv_number(i))),
                           py_arg(args, n, 2, kw, "dtype", zxv_string("float64")), 0));
    }
    return zxv_call(fn, each);
  }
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
  /* Results that are arrays take the place of the axis. */
  zx_value made = np_as_array(out), each = np_dims(made);
  if (zxv_length(each) > 1) {
    made = np_make(zxv_get(made, zxv_string("_data")),
                   py_tuple_from_array(py_list_concat(
                       out_shape, zxv_range(each, 1, zxv_length(each) - 1))),
                   np_dtype_name(made));
    return np_layout(zxv_string("moveaxis"),
                     zxv_list(made, zxv_number(nd - 1), zxv_number(axis)));
  }
  return zxv_length(out_shape)
             ? np_make(zxv_get(made, zxv_string("_data")),
                       py_tuple_from_array(out_shape), np_dtype_name(made))
             : la_get(out, 0);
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
  Value operand = zx_get(owner, 0), data = zx_get(operand, "_data"),
        offset = zx_get(owner, 1);
  if (zx_length(args)) {
    np_writeable(operand);
    return np_put(operand, (int)zx_number(offset), zx_get(args, 0));
  }
  return zx_get(data, offset);
}

static Value np_cursor_view(Value cursor, Value operand, int offset, int writable) {
  Value data = zx_list(zx_null());
  Value access = zxv_bind(np_cursor_element, zx_list(operand, offset));
  Value property = zx_props("get", access);
  if (writable) {
    zx_set(property, "set", access);
  }
  zxv_define_property(data, zx("0"), property);
  Value view = np_make(data, py_tuple_from_array(zx_array()), np_dtype_name(operand));
  zx_set(view, "base", cursor);
  zx_set(view, "_readonly", zx_bool(!writable));
  zx_set(zx_get(view, "flags"), "writeable", zx_bool(writable));
  zx_set(zx_get(view, "flags"), "owndata", zx_bool(0));
  return view;
}

static int np_cursor_flat(Value self, int index) {
  Value axes = zx_get(self, "_iteration_axes"), shape = zx_get(self, "_shape");
  if (zxv_is_array(axes)) {
    int flat = 0;
    for (int j = zx_length(axes) - 1; j >= 0; j--) {
      int axis = zx_number(zx_get(axes, j)), width = np_dim(shape, axis);
      flat += (index % width) * np_stride(shape, axis);
      index /= width;
    }
    return flat;
  }
  if (!zx_truth(zx_get(self, "_fortran"))) {
    return index;
  }
  int flat = 0;
  for (int d = 0; d < zx_length(shape); d++) {
    int width = np_dim(shape, d);
    flat += (index % width) * np_stride(shape, d);
    index /= width;
  }
  return flat;
}

/* Nested iteration maps each group's coordinates onto absolute operand axes.
 * Bases are per operand: broadcasting gives some operands a zero stride. */
static Value np_cursor_offsets(Value self, int index) {
  Value operands = zx_get(self, "_operands"), offsets = zx_array(),
        shape = zx_get(self, "_shape"), axes = zx_get(self, "_nested_axes"),
        bases = zx_get(self, "_nested_bases");
  int nested = zxv_is_array(axes);
  if (!zx_number(zx_get(self, "_count"))) {
    return bases;
  }
  int flat = np_cursor_flat(self, index);
  Value coords = nested ? np_positions(shape, flat) : zx_null();
  for (int j = 0; j < zx_length(operands); j++) {
    Value dims = np_dims(zx_get(operands, j));
    int offset =
        nested ? zx_number(zx_get(bases, j)) : np_broadcast_offset(dims, shape, flat);
    for (int d = 0; nested && d < zx_length(axes); d++) {
      int axis = zx_number(zx_get(axes, d));
      if (np_dim(dims, axis) != 1) {
        offset += np_dim(coords, d) * np_stride(dims, axis);
      }
    }
    zx_set(offsets, j, offset);
  }
  return offsets;
}

/* Advancing a parent repositions every descendant without consuming a value.
 * Previously yielded scalar views keep their original storage location. */
static void np_nested_reset_children(Value parent) {
  Value child = zx_get(parent, "_nested_child");
  while (!py_absent(child)) {
    zx_set(child, "_nested_bases",
           np_cursor_offsets(parent, zx_number(zx_get(parent, "_current"))));
    zx_set(child, "_index", 0);
    zx_set(child, "_current", 0);
    zx_set(child, "_finished", zx_bool(!zx_number(zx_get(child, "_count"))));
    parent = child;
    child = zx_get(parent, "_nested_child");
  }
}

static Value np_iteration_views(Value self, int flat) {
  Value operands = zx_get(self, "_operands"), result = zx_array(),
        shape = zx_get(self, "_shape");
  int count = zx_number(zx_get(self, "_count"));
  for (int i = 0; i < zx_length(operands); i++) {
    Value operand = zx_get(operands, i), at = zx_array();
    for (int k = 0; k < count; k++) {
      zxv_append(at, zx_get(np_cursor_offsets(self, k), i));
    }
    Value view = np_view(operand, at, flat ? zx_list(count) : shape);
    if (!zx_truth(zx_get(zx_get(self, "_writable"), i))) {
      np_lock(view);
    }
    zxv_append(result, view);
  }
  return py_tuple_from_array(result);
}

static Value np_cursor_values(Value self, int index) {
  if (zx_truth(zx_get(self, "_external"))) {
    Value views = np_iteration_views(self, 1);
    return zx_length(views) == 1 ? zx_get(views, 0) : views;
  }
  Value operands = zx_get(self, "_operands"), values = zx_array(),
        writable = zx_get(self, "_writable"), offsets = np_cursor_offsets(self, index);
  int n = zx_length(operands);
  for (int j = 0; j < n; j++) {
    Value operand = zx_get(operands, j);
    int offset = zx_number(zx_get(offsets, j));
    zx_set(values, j,
           np_cursor_view(self, operand, offset, zx_truth(zx_get(writable, j))));
  }
  return n == 1 ? zx_get(values, 0) : py_tuple_from_array(values);
}

static Value np_cursor_next(Value self, Value args) {
  (void)args;
  int mode = zx_number(zx_get(self, "_mode"));
  if (mode == 0) {
    if (zx_truth(zx_get(self, "_finished"))) {
      return zx_props("done", zx_bool(1));
    }
    Value coords = zx_get(self, "_coords"), shape = zx_get(self, "_shape");
    Value result = py_tuple_from_array(py_to_array(coords));
    int carry = 1;
    for (int d = zx_length(shape) - 1; d >= 0; d--) {
      double next = zx_number(zx_get(coords, d)) + 1;
      if (next < zx_number(zx_get(shape, d))) {
        zx_set(coords, d, next);
        carry = 0;
        break;
      }
      zx_set(coords, d, 0);
    }
    zx_set(self, "_finished", zx_bool(carry));
    return zx_props("done", zx_bool(0), "value", result);
  }
  int i = zx_number(zx_get(self, "_index"));
  int count = zx_number(zx_get(self, "_count"));
  if (i >= count || zx_truth(zx_get(self, "_finished"))) {
    zx_set(self, "_finished", zx_bool(1));
    return zx_props("done", zx_bool(1));
  }
  Value shape = zx_get(self, "_shape"), result;
  if (mode == 3) {
    result = np_scalar(np_dtype_name(zx_get(self, "base")),
                       zx_get(zx_get(self, "_data"), i));
  } else if (mode == 1) {
    result = py_tuple_from_array(
        zx_list(np_coords(shape, (size_t)i),
                np_scalar(zx_get(self, "_type"), zx_get(zx_get(self, "_data"), i))));
  } else {
    int changed = i != zx_number(zx_get(self, "_current"));
    zx_set(self, "_current", i);
    if (changed) {
      np_nested_reset_children(self);
    }
    result = np_cursor_values(self, i);
  }
  zx_set(self, "_current", i);
  zx_set(self, "_index", zx_truth(zx_get(self, "_external")) ? count : i + 1);
  return zx_props("done", zx_bool(0), "value", result);
}

static Value np_cursor(int mode, Value shape, int count) {
  Value self = zx_props("_mode", mode, "_shape", shape, "_index", 0, "_count", count);
  zx_set(self, "next", zxv_bind(np_cursor_next, self));
  zx_set(self, "__iter__", zxv_bind(np_cursor_self, self));
  return self;
}

static Value np_flatiter_construct(Value context, Value args) {
  (void)context;
  (void)args;
  py_throw("TypeError", "cannot create 'numpy.flatiter' instances");
  return zx_null();
}

static Value np_flatiter_type(void) {
  static Value type;
  if (!zx_equal(zxv_typeof(type), "function")) {
    type = zxv_bind(np_flatiter_construct, zx_null());
    zx_set(type, "__name__", "flatiter");
  }
  return type;
}

static Value np_flat_state(Value context, Value args) {
  (void)args;
  Value self = zx_get(context, 0), key = zx_get(context, 1);
  int index = zx_number(zx_get(self, "_index"));
  if (zx_equal(key, "index")) {
    return zx(index);
  }
  if (zx_equal(key, "__len__")) {
    return zx_get(self, "_count");
  }
  Value shape = zx_get(self, "_shape"), coords = zx_array();
  for (int d = 0; d < zx_length(shape); d++) {
    int stride = np_stride(shape, d);
    zx_set(coords, d, stride ? index / stride : 0);
    if (stride) {
      index %= stride;
    }
  }
  return py_tuple_from_array(coords);
}

static int np_flat_index(Value index, int count) {
  Value conversion = zx_get(index, "__index__");
  if (zx_equal(zxv_typeof(conversion), "function")) {
    index = zx_method(index, "__index__");
  }
  double number = zx_number(index);
  if (!zxv_is_number(index) || !isfinite(number) || floor(number) != number) {
    py_throw("IndexError", "unsupported iterator index");
  }
  if (number < -count || number >= count) {
    py_throw_val("IndexError",
                 zxv_concat(zxv_concat(zxv_concat(zx("index "), zx_text(index)),
                                       zx(" is out of bounds for axis 0 with size ")),
                            zx_text(zx(count))));
  }
  return (int)(number < 0 ? number + count : number);
}

static Value np_flat_slice(Value context, Value args) {
  Value self = zx_get(context, 0), op = zx_get(context, 1),
        parent = zx_get(self, "base"), data = zx_get(self, "_data");
  int count = zx_number(zx_get(self, "_count")), write = !zx_equal(op, "__getslice__");
  if (write && zx_truth(zx_get(parent, "_readonly"))) {
    py_throw("ValueError", "underlying array is read-only");
  }
  Value dtype = np_dtype_name(parent);
  if (!write) {
    zx_set(self, "_index", 0);
    zx_set(self, "_finished", zx_bool(0));
    return np_getslice(np_make(data, py_tuple_from_array(zx_list(count)), dtype), args);
  }
  /* The generic Python __setslice__ protocol supplies normalized bounds.
   * Preserve its reverse -1 sentinel instead of treating it as the last item. */
  Value bounds = py_to_array(args);
  double step = zx_number(zx_get(bounds, 2));
  if (step < 0 && zx_equal(op, "__setslice__")) {
    for (int j = 0; j < 2; j++) {
      if (zx_number(zx_get(bounds, j)) == -1) {
        zx_set(bounds, j, -count - 1);
      }
    }
  }
  ZxRange plan = py_slice_plan(bounds, count);
  Value values = np_flat(zx_get(args, 3));
  int n = zx_length(values);
  for (long long j = 0; n && j < plan.count; j++) {
    int at = (int)(plan.first + j * plan.step);
    zx_set(data, at, np_put(parent, at, zx_get(values, (int)(j % n))));
  }
  if (n) {
    zx_set(self, "_index", 0);
    zx_set(self, "_finished", zx_bool(0));
  }
  return zx_null();
}

static Value np_flat_access(Value context, Value args) {
  Value self = zx_get(context, 0), op = zx_get(context, 1),
        parent = zx_get(self, "base"), data = zx_get(self, "_data"),
        dtype = np_dtype_name(parent);
  int count = zx_number(zx_get(self, "_count"));
  if (zx_equal(op, "copy")) {
    return np_flatten_m(parent, args);
  }
  if (zx_equal(op, "__array__")) {
    Value view = np_make(data, py_tuple_from_array(zx_list(count)), dtype);
    zx_set(view, "base", parent);
    zx_set(view, "_readonly", zx_get(parent, "_readonly"));
    zx_set(zx_get(view, "flags"), "writeable",
           zx_bool(!zx_truth(zx_get(parent, "_readonly"))));
    zx_set(zx_get(view, "flags"), "owndata", zx_bool(0));
    return view;
  }
  Value key = zx_get(args, 0);
  int write = zx_equal(op, "__setitem__");
  if (write && zx_truth(zx_get(parent, "_readonly"))) {
    py_throw("ValueError", "underlying array is read-only");
  }
  if (zxv_is_array(key) && zx_truth(zx_get(key, "$tuple"))) {
    if (!zx_length(key) && !write) {
      return parent;
    }
    if (zx_length(key) != 1) {
      py_throw("IndexError", "unsupported iterator index");
    }
    key = zx_get(key, 0);
  }
  if (zx_equal(zxv_typeof(zx_get(key, "indices")), "function")) {
    Value bounds =
        zx_list(zx_get(key, "start"), zx_get(key, "stop"), zx_get(key, "step"));
    if (write) {
      zx_set(bounds, 3, zx_get(args, 1));
    }
    return np_flat_slice(zx_list(self, write ? "setraw" : "__getslice__"), bounds);
  }
  if (!write) {
    zx_set(self, "_index", 0);
    zx_set(self, "_finished", zx_bool(0));
  }
  if (zx_equal(zxv_typeof(key), "boolean")) {
    if (zx_truth(key)) {
      int at = write ? zx_number(zx_get(self, "_index")) : 0;
      if (write) {
        zx_set(data, at, np_put(parent, at, zx_get(args, 1)));
        return zx_null();
      }
      return np_scalar(dtype, zx_get(data, at));
    }
    return write ? zx_null()
                 : np_make(zx_array(), py_tuple_from_array(zx_list(0)), dtype);
  }
  if (zxv_is_array(key) || np_is_array(key)) {
    int mask = np_is_array(key) && np_kind(np_dtype_name(key)) == 'b';
    int kind = np_is_array(key) ? np_kind(np_dtype_name(key)) : 'i';
    if (kind != 'i' && kind != 'u' && kind != 'b') {
      py_throw("IndexError", "unsupported iterator index");
    }
    Value shape, indices = np_from_nested(key, &shape), out = zx_array(),
                 values = write ? np_flat(zx_get(args, 1)) : zx_array();
    int n = zx_length(indices), used = 0, nv = zx_length(values);
    if (mask && zx_length(shape) != 1) {
      py_throw("ValueError", "boolean index array should have 1 dimension");
    }
    if (mask && n > count) {
      py_throw("ValueError", write ? "boolean index array has too many values"
                                   : "too many boolean indices");
    }
    for (int j = 0; j < n; j++) {
      if (mask && !zx_truth(zx_get(indices, j))) {
        continue;
      }
      Value index = zx_get(indices, j);
      if (zxv_is_array(key)) {
        index = np_cast_one(zx("int64"), index);
      }
      int at = mask ? j : np_flat_index(index, count);
      if (write) {
        if (nv) {
          zx_set(data, at, np_put(parent, at, zx_get(values, used % nv)));
          zx_set(self, "_index", at);
          zx_set(self, "_finished", zx_bool(0));
        }
      } else {
        zx_set(out, used, zx_get(data, at));
      }
      used++;
    }
    return write
               ? zx_null()
               : np_make(out, mask ? py_tuple_from_array(zx_list(used)) : shape, dtype);
  }
  int at = np_flat_index(key, count);
  if (!write) {
    return np_scalar(dtype, zx_get(data, at));
  }
  Value value = zx_get(args, 1);
  if (zxv_is_array(value) || (np_is_array(value) && zx_length(np_dims(value)))) {
    zx_set(self, "_index", 0);
    zx_set(self, "_finished", zx_bool(0));
    py_throw("ValueError", "Error setting single item of array.");
  }
  if (np_is_array(value)) {
    value = zx_get(zx_get(value, "_data"), 0);
  }
  zx_set(data, at, np_put(parent, at, value));
  zx_set(self, "_index", 0);
  zx_set(self, "_finished", zx_bool(0));
  return zx_null();
}

static Value np_flat_property(Value parent, Value args) {
  Value data = zx_get(parent, "_data");
  if (zx_length(args)) {
    if (zx_truth(zx_get(parent, "_readonly"))) {
      py_throw("ValueError", "array is read-only");
    }
    Value values = np_flat(zx_get(args, 0));
    int count = zx_length(values);
    for (int j = 0; count && j < zx_length(data); j++) {
      np_put(parent, j, zx_get(values, j % count));
    }
    return zx_null();
  }
  Value self = np_cursor(3, np_dims(parent), zx_length(data));
  zx_set(self, "_data", data);
  zx_set(self, "base", parent);
  zx_set(self, "$type", np_flatiter_type());
  const char *const properties[] = {"index", "coords"};
  for (int j = 0; j < 2; j++) {
    Value getter = zxv_bind(np_flat_state, zx_list(self, zx(properties[j])));
    zxv_define_property(self, zx(properties[j]), zx_props("get", getter));
  }
  zx_set(self, "__len__", zxv_bind(np_flat_state, zx_list(self, "__len__")));
  const char *const methods[] = {"__getitem__", "__setitem__", "copy", "__array__"};
  for (int j = 0; j < 4; j++) {
    zx_set(self, methods[j], zxv_bind(np_flat_access, zx_list(self, zx(methods[j]))));
  }
  zx_set(self, "__getslice__", zxv_bind(np_flat_slice, zx_list(self, "__getslice__")));
  zx_set(self, "__setslice__", zxv_bind(np_flat_slice, zx_list(self, "__setslice__")));
  return self;
}

static Value np_nditer(Value mode, Value args);

static Value np_nditer_property(Value context, Value args) {
  (void)args;
  Value self = zx_get(context, 0), key = zx_get(context, 1);
  if (zx_truth(zx_get(self, "_closed"))) {
    py_throw("ValueError", "Iterator is invalid");
  }
  if (zx_equal(key, "itviews")) {
    return np_iteration_views(self, !zx_truth(zx_get(self, "has_multi_index")));
  }
  if (zx_equal(key, "finished")) {
    return zx_get(self, "_finished");
  }
  if (zx_truth(zx_get(self, "_finished"))) {
    py_throw("ValueError", "Iterator is past the end");
  }
  int current = zx_number(zx_get(self, "_current"));
  if (zx_equal(key, "value")) {
    return np_cursor_values(self, current);
  }
  if (zx_equal(key, "iterindex")) {
    return zx(current);
  }
  int flat = np_cursor_flat(self, current);
  Value shape = zx_get(self, "_shape");
  if (zx_equal(key, "multi_index")) {
    if (!zx_truth(zx_get(self, "has_multi_index"))) {
      py_throw("ValueError", "Iterator is not tracking a multi-index");
    }
    return np_coords(shape, (size_t)flat);
  }
  if (!zx_truth(zx_get(self, "has_index"))) {
    py_throw("ValueError", "Iterator does not have an index");
  }
  if (zx_truth(zx_get(self, "_f_index"))) {
    Value coords = np_positions(shape, flat);
    int index = 0, stride = 1;
    for (int d = 0; d < zx_length(shape); d++) {
      index += np_dim(coords, d) * stride;
      stride *= np_dim(shape, d);
    }
    return zx(index);
  }
  return zx(flat);
}

static Value np_nditer_method(Value context, Value args) {
  (void)args;
  Value self = zx_get(context, 0), key = zx_get(context, 1);
  if (zx_equal(key, "close") || zx_equal(key, "__exit__")) {
    zx_set(self, "_closed", zx_bool(1));
    zx_set(self, "_finished", zx_bool(1));
    return zx_null();
  }
  if (zx_truth(zx_get(self, "_closed"))) {
    py_throw("ValueError", "Iterator is invalid");
  }
  if (zx_equal(key, "__enter__")) {
    return self;
  }
  if (zx_equal(key, "debug_print")) {
    if (zx_length(args)) {
      py_throw("TypeError", "nditer.debug_print() takes no arguments");
    }
    zxv_print(zx_join("nditer: operands=", zx_text(zx_get(self, "nop")),
                      " size=", zx_text(zx_get(self, "itersize")),
                      " index=", zx_text(zx_get(self, "_current"))));
    return zx_null();
  }
  if (zx_equal(key, "copy")) {
    Value copy = np_nditer(zx_get(self, "_mode_arg"), zx_get(self, "_args"));
    const char *fields[] = {"_index",    "_current",  "_finished", "_shape",
                            "_count",    "_operands", "_external", "itersize",
                            "iterrange", "shape",     "ndim",      "has_multi_index"};
    for (int j = 0; j < 12; j++) {
      zx_set(copy, fields[j], zx_get(self, fields[j]));
    }
    return copy;
  }
  if (zx_equal(key, "remove_axis")) {
    if (zx_truth(zx_get(self, "has_index"))) {
      py_throw("RuntimeError",
               "Iterator RemoveAxis may not be called on an index is being tracked");
    }
    if (!zx_truth(zx_get(self, "has_multi_index"))) {
      py_throw("RuntimeError", "Iterator RemoveAxis requires a multi-index");
    }
    Value shape = zx_get(self, "_shape"), operands = zx_get(self, "_operands"),
          reduced = zx_array();
    int axis = np_axis(zx_number(zx_get(args, 0)), zx_length(shape));
    Value dims = np_splice_shape(shape, axis, 1, zx_array());
    int stride = np_stride(shape, axis), count = np_shape_size(dims);
    for (int j = 0; j < zx_length(operands); j++) {
      Value at = zx_array();
      for (int i = 0; i < count; i++) {
        int full = (i / stride) * stride * np_dim(shape, axis) + i % stride;
        zxv_append(at, zx_get(np_cursor_offsets(self, full), j));
      }
      zxv_append(reduced, np_view(zx_get(operands, j), at, dims));
    }
    zx_set(self, "_operands", reduced);
    zx_set(self, "_shape", dims);
    zx_set(self, "shape", py_tuple_from_array(dims));
    zx_set(self, "ndim", zx_length(dims));
    zx_set(self, "itersize", count);
    zx_set(self, "_count", count);
    zx_set(self, "iterrange", py_tuple_from_array(zx_list(0, count)));
    key = zx("reset");
  }
  if (zx_equal(key, "remove_multi_index") || zx_equal(key, "enable_external_loop")) {
    if (zx_equal(key, "enable_external_loop")) {
      if (zx_truth(zx_get(self, "has_index")) ||
          zx_truth(zx_get(self, "has_multi_index"))) {
        py_throw("ValueError",
                 "Iterator flag EXTERNAL_LOOP cannot be used if an index is tracked");
      }
      zx_set(self, "_external", zx_bool(1));
    }
    zx_set(self, "has_multi_index", zx_bool(0));
    zx_set(self, "ndim", 1);
    zx_set(self, "shape", py_tuple_from_array(zx_list(zx_get(self, "_count"))));
    key = zx("reset");
  }
  if (zx_equal(key, "reset")) {
    zx_set(self, "_index", 0);
    zx_set(self, "_current", 0);
    zx_set(self, "_finished", zx_bool(!zx_number(zx_get(self, "_count"))));
    np_nested_reset_children(self);
    return zx_null();
  }
  int current = zx_truth(zx_get(self, "_external"))
                    ? zx_number(zx_get(self, "_count"))
                    : zx_number(zx_get(self, "_current")) + 1;
  int finished = zx_truth(zx_get(self, "_finished")) ||
                 current >= zx_number(zx_get(self, "_count"));
  zx_set(self, "_current", current);
  zx_set(self, "_index", current);
  zx_set(self, "_finished", zx_bool(finished));
  if (!finished) {
    np_nested_reset_children(self);
  }
  return zx_bool(!finished);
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
  zx_set(out, "_type", np_dtype_name(arr));
  return out;
}

static Value np_ndincr(Value self, Value args) {
  if (zx_truth(zx_get(np_cursor_next(self, args), "done"))) {
    py_throw("StopIteration", "");
  }
  return zx_null();
}

static zx_value np_ndindex(zx_value mode, zx_value args) {
  (void)mode;
  zx_value kw;
  (void)kw;
  size_t n = py_split_args(args, &kw);
  zx_value dims;
  if (n == 1 && zxv_is_array(zxv_get(args, zxv_number(0))) &&
      zx_truth(zx_get(zx_get(args, 0), "$tuple"))) {
    dims = py_to_array(zxv_get(args, zxv_number(0)));
  } else {
    dims = zxv_array();
    for (size_t i = 0; i < n; i++) {
      zxv_set(dims, zxv_number((double)i), zxv_get(args, zxv_number((double)i)));
    }
  }
  zx_value shape = py_tuple_from_array(dims);
  Value coords = zx_array();
  int empty = 0;
  for (size_t i = 0; i < (size_t)zxv_length(shape); i++) {
    Value dim = zx_get(shape, (int)i);
    if (zxv_is_array(dim)) {
      py_throw("TypeError", "'list' object cannot be interpreted as an integer");
    }
    if (py_is_float(dim)) {
      py_throw("TypeError", "'float' object cannot be interpreted as an integer");
    }
    if (!zxv_is_number(dim)) {
      py_throw("TypeError", "an integer is required");
    }
    if (zx_number(dim) < 0) {
      py_throw("ValueError", "negative dimensions are not allowed");
    }
    empty |= zx_number(dim) == 0;
    zx_set(coords, (int)i, 0);
  }
  Value out = np_cursor(0, shape, 0);
  zx_set(out, "ndincr", zxv_bind(np_ndincr, out));
  zx_set(out, "_coords", coords);
  zx_set(out, "_finished", zx_bool(empty));
  return out;
}

static Value np_nditer_shape_text(Value shape) {
  return zx_join("(", np_shape_text(shape, ","), zx_length(shape) == 1 ? "," : "", ")");
}

static zx_value np_nditer(zx_value mode, zx_value args) {
  int nested = zxv_is_array(mode);
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  Value input = py_require_arg(args, n, 0, kw, "op");
  Value global = py_arg(args, n, 1, kw, "flags", zx_null());
  int zerosize = 0, refs = 0, multi = 0, cindex = 0, findex = 0, reduce = 0;
  if (!py_absent(global)) {
    if (!zxv_is_array(global)) {
      py_throw("ValueError",
               "Iterator global flags must be a list or tuple of strings");
    }
    for (int j = 0; j < zx_length(global); j++) {
      Value flag = zx_get(global, j);
      if (zx_equal(flag, "zerosize_ok")) {
        zerosize = 1;
      } else if (zx_equal(flag, "refs_ok")) {
        refs = 1;
      } else if (zx_equal(flag, "multi_index")) {
        multi = 1;
      } else if (zx_equal(flag, "c_index")) {
        cindex = 1;
      } else if (zx_equal(flag, "f_index")) {
        findex = 1;
      } else if (zx_equal(flag, "reduce_ok")) {
        reduce = 1;
      } else {
        py_throw_val("ValueError",
                     zxv_concat(zxv_concat(zx("Unexpected iterator global flag \""),
                                           zx_text(flag)),
                                zx("\"")));
      }
    }
  }
  if (cindex && findex) {
    py_throw("ValueError",
             "Iterator flags C_INDEX and F_INDEX cannot both be specified");
  }
  Value order = py_arg(args, n, 4, kw, "order", zx("K"));
  order = py_absent(order) ? zx("K") : py_upper(order);
  if (!zx_equal(order, "C") && !zx_equal(order, "F") && !zx_equal(order, "A") &&
      !zx_equal(order, "K")) {
    py_throw_val(
        "ValueError",
        zxv_concat(
            zxv_concat(zx("order must be one of 'C', 'F', 'A', or 'K' (got '"), order),
            zx("')")));
  }
  Value raw = zxv_is_array(input) ? input : zx_list(input);
  if (!zx_length(raw)) {
    py_throw("ValueError", "Must provide at least one operand");
  }
  Value operands = zx_array(), shape = zx_array(), writable = zx_array(),
        no_broadcast = zx_array(), operand_shapes = zx_array(), bases = zx_array();
  int all_fortran = 1;
  Value opflags = py_arg(args, n, 2, kw, "op_flags", zx_null());
  for (int i = 0; i < zx_length(raw); i++) {
    Value operand = np_typed_array(zx_get(raw, i), zx_null(), 0);
    if (np_kind(np_dtype_name(operand)) == 'O' && !refs) {
      py_throw("TypeError", "Iterator operand or requested dtype holds references, but "
                            "the NPY_ITER_REFS_OK flag was not enabled");
    }
    int write = 0, access = 0, no_bcast = 0;
    if (!py_absent(opflags)) {
      if (!zxv_is_array(opflags)) {
        py_throw("ValueError",
                 "op_flags must be a tuple or array of per-op flag-tuples");
      }
      Value flags = zxv_is_array(zx_get(opflags, 0)) ? zx_get(opflags, i) : opflags;
      for (int j = 0; j < zx_length(flags); j++) {
        Value flag = zx_get(flags, j);
        if (zx_equal(flag, "readonly")) {
          access++;
        } else if (zx_equal(flag, "readwrite") || zx_equal(flag, "writeonly")) {
          access++;
          write = 1;
        } else if (zx_equal(flag, "no_broadcast")) {
          no_bcast = 1;
        } else {
          py_throw_val("ValueError",
                       zxv_concat(zxv_concat(zx("Unexpected per-op iterator flag \""),
                                             zx_text(flag)),
                                  zx("\"")));
        }
      }
      if (access != 1) {
        py_throw("ValueError", "Only one of the iterator flags READWRITE, READONLY, "
                               "and WRITEONLY may be specified for an operand");
      }
    }
    if (write) {
      np_writeable(operand);
    }
    zx_set(writable, i, zx_bool(write));
    zx_set(no_broadcast, i, zx_bool(no_bcast));
    zx_set(operands, i, operand);
    Value dims = np_dims(operand), projected = dims;
    if (zx_length(dims) > 1 && !zx_truth(zx_get(operand, "_fortran"))) {
      all_fortran = 0;
    }
    if (nested) {
      projected = zx_array();
      for (int j = 0; j < zx_length(mode); j++) {
        int axis = zx_number(zx_get(mode, j));
        if (axis >= zx_length(dims)) {
          char message[160];
          snprintf(message, sizeof(message),
                   "Iterator input op_axes[%d][%d] (==%d) is not a valid axis of "
                   "op[%d], which has %d dimensions ",
                   i, j, axis, i, (int)zx_length(dims));
          py_throw("ValueError", message);
        }
        zx_set(projected, j, zx_get(dims, axis));
      }
      zx_set(bases, i, 0);
    }
    zx_set(operand_shapes, i, projected);
    if (!nested) {
      shape = np_broadcast_shape(shape, projected);
    }
  }
  for (int i = 0; nested && i < zx_length(operands); i++) {
    Value projected = zx_get(operand_shapes, i);
    for (int j = 0; j < zx_length(shape); j++) {
      int left = np_dim(shape, j), right = np_dim(projected, j);
      if (left != right && left != 1 && right != 1) {
        Value message = zx("operands could not be broadcast together with remapped "
                           "shapes [original->remapped]: ");
        for (int k = 0; k < zx_length(operands); k++) {
          message = zx_join(message, np_nditer_shape_text(np_dims(zx_get(operands, k))),
                            "->", np_nditer_shape_text(zx_get(operand_shapes, k)), " ");
        }
        py_throw_val("ValueError", message);
      }
    }
    shape = np_broadcast_shape(shape, projected);
  }
  int count = (int)np_shape_size(shape);
  for (int i = 0; i < zx_length(operands); i++) {
    int broadcasts = !np_same_shape(zx_get(operand_shapes, i), shape);
    if (broadcasts && zx_truth(zx_get(no_broadcast, i))) {
      py_throw("ValueError",
               "non-broadcastable operand does not match the broadcast shape");
    }
    if (broadcasts && zx_truth(zx_get(writable, i)) && !reduce) {
      py_throw("ValueError",
               "output operand requires a reduction, but reduction is not enabled");
    }
  }
  if (!count && !zerosize) {
    py_throw("ValueError", "Iteration of zero-sized operands is not enabled");
  }
  Value out = np_cursor(2, shape, count);
  zx_set(out, "_args", args);
  zx_set(out, "_mode_arg", mode);
  zx_set(out, "_operands", operands);
  zx_set(out, "_writable", writable);
  zx_set(out, "_fortran", zx_bool(zx_equal(order, "F")));
  zx_set(out, "_f_index", zx_bool(findex));
  zx_set(out, "_current", 0);
  zx_set(out, "_finished", zx_bool(!count));
  Value types = zx_array();
  int needs_api = 0;
  for (int i = 0; i < zx_length(operands); i++) {
    Value type = zx_get(zx_get(operands, i), "dtype");
    zxv_append(types, type);
    needs_api |= zx_truth(zx_get(type, "hasobject"));
  }
  zx_set(out, "dtypes", py_tuple_from_array(types));
  zx_set(out, "iterrange", py_tuple_from_array(zx_list(0, count)));
  zx_set(out, "has_delayed_bufalloc", zx_bool(0)); /* No buffered mode. */
  zx_set(out, "iterationneedsapi", zx_bool(needs_api));
  if (multi) {
    zx_set(out, "shape", py_tuple_from_array(py_list_copy(shape)));
    zx_set(out, "ndim", zx_length(shape));
  }
  zx_set(out, "itersize", count);
  zx_set(out, "nop", zx_length(operands));
  zx_set(out, "operands", py_tuple_from_array(operands));
  zx_set(out, "has_multi_index", zx_bool(multi));
  zx_set(out, "has_index", zx_bool(cindex || findex));
  if (nested) {
    zx_set(out, "_nested_axes", mode);
    zx_set(out, "_nested_bases", bases);
    Value axes = zx_array();
    int fortran = zx_equal(order, "F") || (zx_equal(order, "A") && all_fortran);
    for (int j = 0; j < zx_length(mode); j++) {
      zx_set(axes, j, fortran ? zx_length(mode) - 1 - j : j);
    }
    if (zx_equal(order, "K")) {
      /* Contiguous storage follows physical operand axis order. The logical
       * group shape remains in the supplied order for multi_index/index. */
      for (int j = 1; j < zx_length(axes); j++) {
        int at = j;
        while (at > 0) {
          int left = zx_number(zx_get(axes, at - 1)),
              right = zx_number(zx_get(axes, at));
          int reversed = np_dim(mode, left) > np_dim(mode, right);
          if (all_fortran) {
            reversed = np_dim(mode, left) < np_dim(mode, right);
          }
          if (!reversed) {
            break;
          }
          zx_set(axes, at - 1, right);
          zx_set(axes, at, left);
          at--;
        }
      }
    }
    zx_set(out, "_iteration_axes", axes);
  }
  const char *properties[] = {"finished", "value",       "iterindex",
                              "index",    "multi_index", "itviews"};
  for (int j = 0; j < 6; j++) {
    Value key = zx(properties[j]);
    zxv_define_property(
        out, key, zx_props("get", zxv_bind(np_nditer_property, zx_list(out, key))));
  }
  const char *methods[] = {"reset",
                           "close",
                           "iternext",
                           "__enter__",
                           "__exit__",
                           "copy",
                           "remove_axis",
                           "remove_multi_index",
                           "enable_external_loop",
                           "debug_print"};
  for (int j = 0; j < 10; j++) {
    Value key = zx(methods[j]);
    zx_set(out, key, zxv_bind(np_nditer_method, zx_list(out, key)));
  }
  return out;
}

static Value np_nested_iters(Value context, Value args) {
  (void)context;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value input = py_require_arg(args, n, 0, kw, "op"),
        axes = py_arg(args, n, 1, kw, "axes", zxv_undefined());
  /* Lua nil crosses as undefined. Preserve the supplied argument slot before
   * the shared optional-argument parser trims trailing undefined values. */
  if (zx_equal(axes, zxv_undefined()) && zx_length(args) >= 2 && py_absent(kw)) {
    axes = zx_null();
  }
  if (zx_equal(axes, zxv_undefined())) {
    py_throw("TypeError", "axes");
  }
  if (!zxv_is_array(axes)) {
    py_throw("ValueError", "axes must be a tuple of axis arrays");
  }
  if (zx_length(axes) < 2) {
    py_throw("ValueError", "axes must have at least 2 entries for nested iteration");
  }
  Value groups = zx_array(), seen = zx_array();
  int total = 0;
  for (int i = 0; i < zx_length(axes); i++) {
    Value source = zx_get(axes, i), group = zx_array();
    if (!zxv_is_array(source)) {
      py_throw("ValueError", "Each item in axes must be a an integer tuple");
    }
    total += zx_length(source);
    if (total > 64) {
      py_throw("ValueError", "Too many axes given");
    }
    for (int j = 0; j < zx_length(source); j++) {
      Value axis = zx_get(source, j);
      if (zx_equal(zxv_typeof(axis), "boolean")) {
        axis = zx(zx_truth(axis) ? 1 : 0);
      } else if (!py_absent(axis) && (zx_equal(zxv_typeof(axis), "object") ||
                                      zx_equal(zxv_typeof(axis), "function"))) {
        Value conversion = zx_get(axis, "__index__");
        if (zx_equal(zxv_typeof(conversion), "function")) {
          axis = zx_method(axis, "__index__");
        }
      }
      double number = zx_number(axis);
      if (!zxv_is_number(axis) || !isfinite(number) || floor(number) != number ||
          number < 0 || number >= 64) {
        py_throw("ValueError", "An axis is out of bounds");
      }
      int value = (int)number;
      if (zx_truth(zx_get(seen, value))) {
        py_throw("ValueError", "An axis is used more than once");
      }
      zx_set(seen, value, zx_bool(1));
      zx_set(group, j, value);
    }
    zx_set(groups, i, group);
  }
  Value iterator_args = zx_list(input, py_arg(args, n, 2, kw, "flags", zx_null()),
                                py_arg(args, n, 3, kw, "op_flags", zx_null()),
                                py_arg(args, n, 4, kw, "op_dtypes", zx_null()),
                                py_arg(args, n, 5, kw, "order", zx("K")),
                                py_arg(args, n, 6, kw, "casting", zx("safe")));
  Value out = zx_array();
  for (int i = 0; i < zx_length(groups); i++) {
    Value iterator = np_nditer(zx_get(groups, i), iterator_args);
    zx_set(out, i, iterator);
    if (i) {
      zx_set(zx_get(out, i - 1), "_nested_child", iterator);
    }
  }
  np_nested_reset_children(zx_get(out, 0));
  return py_tuple_from_array(out);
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
    zx_value v = np_emath_one(op, x);
    return np_scalar(zxv_string(zxv_is_number(v) ? "float64" : "complex128"), v);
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
