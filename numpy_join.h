/* Gather contiguous blocks along an arbitrary axis. */
static Value np_join_axis(Value arrays, int axis) {
  int count = zx_length(arrays);
  if (!count) {
    py_throw("ValueError", "need at least one array");
  }
  Value first = zx_get(arrays, 0), shape = np_dims(first),
        dims = zx_method(shape, "slice"), out = zx_array(),
        dtype = np_dtype_name(first);
  int rank = zx_length(shape);
  axis = np_axis(axis, rank);
  int width = 0, groups = 1, stride = np_stride(shape, axis);
  for (int i = 0; i < axis; i++) {
    groups *= np_dim(shape, i);
  }
  for (int j = 0; j < count; j++) {
    Value a = zx_get(arrays, j), s = np_dims(a);
    if (zx_length(s) != rank) {
      py_throw("ValueError", "all arrays must have the same number of dimensions");
    }
    for (int k = 0; k < rank; k++) {
      if (k != axis && np_dim(s, k) != np_dim(shape, k)) {
        py_throw("ValueError", "array dimensions do not match");
      }
    }
    width += np_dim(s, axis);
    dtype = np_promote(dtype, np_dtype_name(a));
  }
  zx_set(dims, axis, width);
  int p = 0;
  for (int i = 0; i < groups; i++) {
    for (int j = 0; j < count; j++) {
      Value a = zx_get(arrays, j), data = zx_get(a, "_data");
      int block = np_dim(np_dims(a), axis) * stride;
      for (int k = 0; k < block; k++) {
        zx_set(out, p++, zx_get(data, i * block + k));
      }
    }
  }
  return np_make(out, py_tuple_from_array(dims), dtype);
}

static int np_block_depth(Value a) {
  if (!zxv_is_array(a)) {
    return 0;
  }
  if (!zx_length(a)) {
    py_throw("ValueError", "empty block");
  }
  return 1 + np_block_depth(zx_get(a, 0));
}

static int np_block_rank(Value a) {
  if (!zxv_is_array(a)) {
    return zx_length(np_dims(a));
  }
  int rank = 0;
  for (int i = 0; i < zx_length(a); i++) {
    int r = np_block_rank(zx_get(a, i));
    if (r > rank) {
      rank = r;
    }
  }
  return rank;
}

static Value np_block(Value tree, int depth, int rank) {
  if (!depth) {
    Value a = np_as_array(tree);
    while (zx_length(np_dims(a)) < rank) {
      a = np_expand(a, 0);
    }
    return a;
  }
  if (!zxv_is_array(tree)) {
    py_throw("ValueError", "inconsistent block depth");
  }
  Value parts = zx_array();
  for (int i = 0; i < zx_length(tree); i++) {
    zx_set(parts, i, np_block(zx_get(tree, i), depth - 1, rank));
  }
  return np_join_axis(parts, rank - depth);
}

static Value np_slice_axis(Value a, int axis, int start, int stop, int squeeze) {
  Value s = np_dims(a), data = zx_get(a, "_data"), out = zx_array();
  int stride = np_stride(s, axis), width = np_dim(s, axis);
  if (stop < start) {
    stop = start;
  }
  int len = stop - start;
  Value dims = np_splice_shape(s, axis, 1, squeeze ? zx_array() : zx_list(len));
  int size = np_shape_size(dims);
  for (int i = 0; i < size; i++) {
    zx_set(out, i,
           zx_get(data,
                  (i / (len * stride) * width + start) * stride + i % (len * stride)));
  }
  return np_make(out, py_tuple_from_array(dims), np_dtype_name(a));
}

static Value np_join_arrays(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), parts = zx_array();
  int append = zx_equal(op, "append"), unstack = zx_equal(op, "unstack");
  if (zx_equal(op, "block") || zx_equal(op, "bmat")) {
    int depth = np_block_depth(x), rank = np_block_rank(x);
    return np_block(x, depth, rank > depth ? rank : depth);
  }
  if (unstack || zx_truth(zx_method(op, "endsWith", "split"))) {
    Value a = np_as_array(x), s = np_dims(a);
    int axis = zx_equal(op, "hsplit") && zx_length(s) > 1 ? 1
               : zx_equal(op, "dsplit")
                   ? 2
                   : zx_number(py_arg(args, argc, unstack ? 1 : 2, kw, "axis", zx(0)));
    axis = np_axis(axis, zx_length(s));
    int width = np_dim(s, axis), custom = !unstack && zxv_is_array(y),
        count = unstack  ? width
                : custom ? zx_length(y) + 1
                         : zx_number(y),
        start = 0;
    if (!unstack && count <= 0) {
      py_throw("ValueError", "number of sections must be positive");
    }
    if (!custom && !unstack && !zx_equal(op, "array_split") && width % count) {
      py_throw("ValueError", "array split does not result in an equal division");
    }
    for (int i = 0; i < count; i++) {
      int stop = custom ? (i == count - 1 ? width : np_dim(y, i))
                        : start + width / count + (i < width % count);
      if (stop < 0) {
        stop += width;
      }
      if (stop < 0) {
        stop = 0;
      }
      if (stop > width) {
        stop = width;
      }
      zx_set(parts, i, np_slice_axis(a, axis, start, stop, unstack));
      start = stop;
    }
    return unstack ? py_tuple_from_array(parts) : parts;
  }
  Value arrays = append ? zx_list(x, y) : py_to_array(x);
  Value ax = py_arg(args, argc, append ? 2 : 1, kw, "axis", append ? zx_null() : zx(0));
  int axis = py_absent(ax) ? 0 : zx_number(ax);
  for (int i = 0; i < zx_length(arrays); i++) {
    Value a = np_as_array(zx_get(arrays, i));
    int rank = zx_length(np_dims(a));
    if (py_absent(ax)) {
      a = np_flatten_m(a, zx_array());
    } else if (zx_equal(op, "stack")) {
      a = np_expand(a, axis);
    } else if (zx_equal(op, "vstack") || zx_equal(op, "row_stack")) {
      axis = 0;
      a = np_atleast(a, 2);
    } else if (zx_equal(op, "column_stack")) {
      axis = 1;
      if (rank < 2) {
        a = np_expand(np_atleast(a, 1), 1);
      }
    } else if (zx_equal(op, "hstack")) {
      axis = rank <= 1 ? 0 : 1;
      a = np_atleast(a, 1);
    } else if (zx_equal(op, "dstack")) {
      axis = 2;
      a = np_atleast(a, 3);
    }
    zx_set(parts, i, a);
  }
  return np_join_axis(parts, axis);
}
