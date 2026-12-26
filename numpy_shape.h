static Value np_range(int n) {
  Value out = zx_array();
  for (int i = 0; i < n; i++) {
    zx_set(out, i, i);
  }
  return out;
}

static int np_wrap(int x, int n) {
  int i = x % n;
  return i < 0 ? i + n : i;
}

static Value np_view_shape(Value a, Value shape) {
  if (np_shape_size(shape) != np_shape_size(np_dims(a))) {
    py_throw("ValueError", "size mismatch");
  }
  return np_reshaped(a, shape);
}

static Value np_expand(Value a, int axis) {
  Value shape = np_dims(a);
  return np_view_shape(
      a, np_splice_shape(shape, np_axis(axis, zx_length(shape) + 1), 0, zx_list(1)));
}

static Value np_atleast(Value a, int rank) {
  if (zx_length(np_dims(a)) == 1 && rank > 1) {
    a = np_expand(a, 0);
  }
  while (zx_length(np_dims(a)) < rank) {
    a = np_expand(a, -1);
  }
  return a;
}

static Value np_permute(Value a, Value axes) {
  Value s = np_dims(a), dims = zx_array(), strides = zx_array(), out = zx_array(),
        seen = zx_array();
  int rank = zx_length(s), size = np_shape_size(s);
  if (zx_length(axes) != rank) {
    py_throw("ValueError", "axes don't match array");
  }
  for (int j = 0; j < rank; j++) {
    int axis = np_axis(np_dim(axes, j), rank);
    if (zx_truth(zx_get(seen, axis))) {
      py_throw("ValueError", "repeated axis");
    }
    zx_set(seen, axis, 1);
    zx_set(dims, j, zx_get(s, axis));
    zx_set(strides, j, np_stride(s, axis));
  }
  for (int i = 0; i < size; i++) {
    int k = 0, p = i;
    for (int j = rank - 1; j >= 0; j--) {
      int width = np_dim(dims, j);
      k += p % width * np_dim(strides, j);
      p /= width;
    }
    zxv_append(out, zx(k));
  }
  return np_view(a, out, dims);
}

static Value np_bcast_to(Value a, Value shape) {
  Value s = np_dims(a);
  if (!np_same_shape(np_broadcast_shape(s, shape), shape)) {
    py_throw("ValueError", "cannot broadcast to requested shape");
  }
  Value at = zx_array();
  int n = np_shape_size(shape);
  a = np_as_array(a);
  for (int i = 0; i < n; i++) {
    zxv_append(at, zx(np_broadcast_offset(s, shape, i)));
  }
  Value result = np_view(a, at, shape);
  np_lock(result);
  return result;
}

static Value np_broadcast_step(Value self, Value args) {
  (void)args;
  int index = zx_number(zx_get(self, "index"));
  if (index >= zx_number(zx_get(self, "size"))) {
    return zx_props("done", zx_bool(1));
  }
  Value iters = zx_get(self, "iters"), row = zx_array();
  for (int i = 0; i < zx_length(iters); i++) {
    Value iter = zx_get(iters, i);
    zx_set(iter, "_index", index);
    zxv_append(row, zx_get(zx_method(iter, "next"), "value"));
  }
  zx_set(self, "index", index + 1);
  return zx_props("done", zx_bool(0), "value", py_tuple_from_array(row));
}

static Value np_broadcast_reset(Value self, Value args) {
  (void)args;
  Value iters = zx_get(self, "iters");
  for (int i = 0; i < zx_length(iters); i++) {
    Value iter = zx_get(iters, i);
    zx_set(iter, "_index", 0);
    zx_set(iter, "_finished", zx_bool(0));
  }
  zx_set(self, "index", 0);
  return zx_null();
}

static Value np_layout(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), z = zx_get(args, 2);
  if (zx_equal(op, "broadcast_shapes") || zx_equal(op, "broadcast_arrays") ||
      zx_equal(op, "broadcast")) {
    Value dims = zx_array(), arrays = zx_array();
    int shapes = zx_equal(op, "broadcast_shapes");
    for (int i = 0; i < argc; i++) {
      Value obj = zx_get(args, i);
      dims = np_broadcast_shape(dims, shapes ? np_parse_shape(obj)
                                             : np_dims(np_operand(obj)));
    }
    if (shapes) {
      return dims;
    }
    if (zx_equal(op, "broadcast")) {
      Value iters = zx_array();
      for (int i = 0; i < argc; i++) {
        Value original = np_as_array(zx_get(args, i));
        Value flat = np_flat_property(np_bcast_to(original, dims), zx_array());
        zx_set(flat, "base", original);
        zxv_append(iters, flat);
      }
      Value out = zx_props("shape", dims, "nd", zx_length(dims), "ndim",
                           zx_length(dims), "size", np_shape_size(dims), "numiter",
                           argc, "index", 0, "iters", py_tuple_from_array(iters));
      zx_set(out, "reset", zxv_bind(np_broadcast_reset, out));
      zx_set(out, "next", zxv_bind(np_broadcast_step, out));
      return out;
    }
    for (int i = 0; i < argc; i++) {
      zx_set(arrays, i, np_bcast_to(np_operand(zx_get(args, i)), dims));
    }
    return py_tuple_from_array(arrays);
  }
  Value a = np_as_array(x), s = np_dims(a), data = zx_get(a, "_data"),
        dtype = np_dtype_name(a), out = zx_array(), dims = zx_array();
  int rank = zx_length(s), n = zx_length(data);
  if (zx_equal(op, "shares_memory") || zx_equal(op, "may_share_memory")) {
    return zx_bool(n && np_is_array(y) && np_overlap(a, y));
  }
  if (zx_equal(op, "broadcast_to")) {
    return np_bcast_to(a, np_parse_shape(y));
  }
  if (zx_equal(op, "ravel")) {
    int fortran = zx_equal(py_arg(args, argc, 1, kw, "order", zx("C")), "F");
    return np_view_shape(fortran ? np_layout(zx("transpose"), zx_list(a)) : a,
                         zx_list(n));
  }
  if (zx_equal(op, "resize")) {
    dims = np_parse_shape(y);
    int size = np_shape_size(dims);
    for (int i = 0; i < size; i++) {
      zx_set(out, i, n ? zx_get(data, i % n) : zx(0));
    }
    return np_make(out, dims, dtype);
  }
  if (zxv_starts_with(op, zx("atleast_"))) {
    return np_atleast(a, zx_char_code(op, 8) - '0');
  }
  if (zx_equal(op, "expand_dims")) {
    return np_expand(a, zx_number(py_require_arg(args, argc, 1, kw, "axis")));
  }
  if (zx_equal(op, "squeeze")) {
    Value v = py_arg(args, argc, 1, kw, "axis", zx_null());
    int axis = py_absent(v) ? -1 : np_axis(zx_number(v), rank);
    for (int i = 0; i < rank; i++) {
      if (axis == i && np_dim(s, i) != 1) {
        py_throw("ValueError", "cannot squeeze axis with size other than one");
      }
      if (np_dim(s, i) != 1 || (axis != -1 && axis != i)) {
        zxv_append(dims, zx_get(s, i));
      }
    }
    return np_view_shape(a, dims);
  }
  if (zx_equal(op, "transpose") || zx_equal(op, "permute_dims")) {
    Value axes = py_arg(args, argc, 1, kw, "axes", zx_null());
    Value reversed = np_range(rank);
    py_list_reverse(reversed);
    return np_permute(a, py_absent(axes) ? reversed : axes);
  }
  if (zx_equal(op, "swapaxes") || zx_equal(op, "moveaxis") ||
      zx_equal(op, "rollaxis")) {
    int src = np_axis(zx_number(y), rank), dst = py_absent(z) ? 0 : zx_number(z);
    Value perm = np_range(rank);
    if (zx_equal(op, "rollaxis")) {
      if (dst < 0) {
        dst += rank;
      }
      if (dst < 0 || dst > rank) {
        py_throw("AxisError", "invalid start");
      }
      if (dst > src) {
        dst--;
      }
    } else {
      dst = np_axis(dst, rank);
    }
    if (zx_equal(op, "swapaxes")) {
      zx_set(perm, src, dst);
      zx_set(perm, dst, src);
    } else {
      perm = np_splice_shape(perm, src, 1, zx_array());
      perm = np_splice_shape(perm, dst, 0, zx_list(src));
    }
    return np_permute(a, perm);
  }
  if (zx_equal(op, "rot90")) {
    int turns = np_wrap(zx_number(py_arg(args, argc, 1, kw, "k", zx(1))), 4);
    Value axes = py_arg(args, argc, 2, kw, "axes", zx_list(0, 1));
    int u = np_axis(np_dim(axes, 0), rank), v = np_axis(np_dim(axes, 1), rank);
    if (u == v) {
      py_throw("ValueError", "axes must be different");
    }
    for (int i = 0; i < turns; i++) {
      Value perm = np_range(rank);
      zx_set(perm, u, v);
      zx_set(perm, v, u);
      a = np_layout(zx("flip"), zx_list(np_permute(a, perm), u));
    }
    return a;
  }
  if (zx_equal(op, "tile")) {
    Value reps = np_parse_shape(y);
    int m = zx_length(reps), r = m > rank ? m : rank;
    for (int j = 0; j < r; j++) {
      zx_set(dims, j,
             (j < r - rank ? 1 : np_dim(s, j - r + rank)) *
                 (j < r - m ? 1 : np_dim(reps, j - r + m)));
    }
    int size = np_shape_size(dims);
    for (int i = 0; i < size; i++) {
      int pos = i, idx = 0, stride = 1;
      for (int j = r - 1; j >= r - rank; j--) {
        int d = np_dim(s, j - r + rank);
        idx += pos % np_dim(dims, j) % d * stride;
        stride *= d;
        pos /= np_dim(dims, j);
      }
      zx_set(out, i, zx_get(data, idx));
    }
    return np_make(out, py_tuple_from_array(dims), dtype);
  }
  int repeat = zx_equal(op, "repeat"), roll = zx_equal(op, "roll");
  Value ax = py_arg(args, argc, repeat || roll ? 2 : 1, kw, "axis", zx_null());
  if (zx_equal(op, "flipud")) {
    ax = zx(0);
  }
  if (zx_equal(op, "fliplr")) {
    ax = zx(1);
  }
  int axis = py_absent(ax) ? -1 : np_axis(zx_number(ax), rank),
      width = axis < 0 ? n : np_dim(s, axis),
      stride = axis < 0 ? 1 : np_stride(s, axis);
  if (repeat) {
    int length = 0;
    Value indices = zx_array();
    if (zxv_is_array(y) && zx_length(y) != width) {
      py_throw("ValueError", "invalid repeats");
    }
    for (int j = 0; j < width; j++) {
      int count = zxv_is_array(y) ? np_dim(y, j) : zx_number(y);
      if (count < 0) {
        py_throw("ValueError", "negative repeats");
      }
      for (int k = 0; k < count; k++) {
        zx_set(indices, length++, j);
      }
    }
    dims = axis < 0 ? zx_list(length) : np_splice_shape(s, axis, 1, zx_list(length));
    int size = np_shape_size(dims);
    for (int i = 0; i < size; i++) {
      zx_set(out, i,
             zx_get(data, (i / stride / length * width +
                           np_dim(indices, i / stride % length)) *
                                  stride +
                              i % stride));
    }
    return np_make(out, py_tuple_from_array(dims), dtype);
  }
  for (int i = 0; i < n; i++) {
    int j = i / stride % width,
        target = roll ? np_wrap(j - (int)zx_number(y), width) : width - 1 - j,
        from = i + (target - j) * stride;
    zxv_append(out, roll ? zx_get(data, from) : zx(from));
  }
  return roll ? np_make(out, s, dtype) : np_view(a, out, s);
}
