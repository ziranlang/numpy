/* IndexExpression only chooses whether to wrap a key. Slice values and bound
 * conversion are shared with the Python slice builtin. */
static Value np_index_expression_get(Value self, Value args) {
  Value item = zx_get(args, 0);
  if (py_truth(zx_get(self, "maketuple")) &&
      !(zxv_is_array(item) && zx_truth(zx_get(item, "$tuple")))) {
    return py_tuple_from_array(zx_list(item));
  }
  return item;
}

static Value np_index_expression_slice(Value self, Value args) {
  return np_index_expression_get(
      self, zx_list(py_slice_new(zx_get(args, 0), zx_get(args, 1), zx_get(args, 2))));
}

static Value np_index_expression(int tuple) {
  Value object = zx_props("maketuple", zx_bool(tuple));
  zx_set(object, "__getitem__", zxv_bind(np_index_expression_get, object));
  zx_set(object, "__getslice__", zxv_bind(np_index_expression_slice, object));
  return object;
}

static int np_normalize(int i, int n) {
  if (i < 0) {
    i += n;
  }
  if (i < 0 || i >= n) {
    py_throw("IndexError", "index out of bounds");
  }
  return i;
}

static Value np_positions(Value dims, int i) {
  Value coords = zx_array();
  for (int j = zx_length(dims) - 1; j >= 0; j--) {
    int width = np_dim(dims, j);
    zx_set(coords, j, i % width);
    i /= width;
  }
  return coords;
}

static Value np_columns(Value rows, int n) {
  Value cols = zx_array();
  for (int j = 0; j < n; j++) {
    Value data = zx_array();
    for (int i = 0; i < zx_length(rows); i++) {
      zx_set(data, i, zx_get(zx_get(rows, i), j));
    }
    zx_set(cols, j, np_vector_of(data, zx("int64")));
  }
  return py_tuple_from_array(cols);
}

static Value np_grids(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  int indices = zx_equal(op, "indices"), outer = zx_equal(op, "ix_"),
      xy = zx_equal(op, "meshgrid") && argc > 1 &&
           zx_equal(py_arg(args, argc, 99, kw, "indexing", zx("xy")), "xy");
  Value dims = indices ? np_parse_shape(zx_get(args, 0)) : zx_array(),
        result = zx_array(), values = zx_array();
  int rank = indices ? zx_length(dims) : argc;
  for (int i = 0; i < rank; i++) {
    int j = xy && i < 2 ? 1 - i : i;
    Value v = indices ? np_range(np_dim(dims, i)) : np_flat(zx_get(args, i));
    zx_set(values, i, v);
    if (!indices) {
      zx_set(dims, j, zx_length(v));
    }
  }
  for (int i = 0; i < rank; i++) {
    int j = xy && i < 2 ? 1 - i : i;
    Value shape = zx_array();
    for (int k = 0; k < rank; k++) {
      zx_set(shape, k, k == j ? np_dim(dims, k) : 1);
    }
    Value axis =
        np_make(zx_get(values, i), py_tuple_from_array(shape),
                indices ? zx("int64") : np_dtype_name(np_as_array(zx_get(args, i))));
    zx_set(result, i,
           outer ? axis : np_array_query(zx("copy"), zx_list(np_bcast_to(axis, dims))));
  }
  return indices ? np_join_arrays(zx("stack"), zx_list(result))
                 : py_tuple_from_array(result);
}

/* Anything of the type NAME, to find a common type with more values. */
static Value np_like(Value name) {
  return np_make(zx_array(), zx_list(0), name);
}

static Value np_indexing(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), z = zx_get(args, 2), out = zx_array();
  if (zx_equal(op, "indices") || zx_equal(op, "ix_") || zx_equal(op, "meshgrid")) {
    return np_grids(op, args);
  }
  if (zx_equal(op, "mask_indices")) {
    int n = zx_number(x);
    Value a = np_fill_ctor(zx(1), zx_list(zx_list(n, n)));
    return np_indexing(zx("nonzero"), zx_list(zx_call(y, a, py_absent(z) ? zx(0) : z)));
  }
  if ((zxv_find(op, zx("_indices"), 0) >= 0)) {
    int from = zxv_ends_with(op, zx("_from"));
    Value shape = np_dims(np_operand(x));
    int n = from ? np_dim(shape, 0) : zx_number(x),
        m = from           ? np_dim(shape, 1)
            : py_absent(z) ? n
                           : zx_number(z),
        k = py_absent(y) ? 0 : zx_number(y);
    if (zxv_starts_with(op, zx("diag"))) {
      int rank = from ? zx_length(shape) : py_absent(y) ? 2 : zx_number(y);
      for (int i = 0; i < rank; i++) {
        zx_set(out, i, np_vector_of(np_range(n), zx("int64")));
      }
      return py_tuple_from_array(out);
    }
    int lower = zxv_starts_with(op, zx("tril"));
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < m; j++) {
        if (lower ? j - i <= k : j - i >= k) {
          zxv_append(out, zx_list(i, j));
        }
      }
    }
    return np_columns(out, 2);
  }
  if (zx_equal(op, "ravel_multi_index")) {
    Value shape = np_parse_shape(y), indices = py_to_array(x);
    if (zx_length(indices) != zx_length(shape)) {
      py_throw("ValueError", "wrong number of indices");
    }
    Value dims = zx_array(), cols = zx_array();
    for (int j = 0; j < zx_length(shape); j++) {
      Value c = np_operand(zx_get(indices, j));
      zx_set(cols, j, c);
      dims = np_broadcast_shape(dims, np_dims(c));
    }
    int size = np_shape_size(dims);
    for (int i = 0; i < size; i++) {
      int v = 0;
      for (int j = 0; j < zx_length(shape); j++) {
        int k = zx_number(np_element(zx_get(cols, j), dims, i)),
            width = np_dim(shape, j);
        if (k < 0 || k >= width) {
          py_throw("ValueError", "invalid coordinate");
        }
        v = v * width + k;
      }
      zx_set(out, i, v);
    }
    return zx_length(dims) ? np_make(out, dims, zx("int64")) : zx_get(out, 0);
  }
  int compress = zx_equal(op, "compress") || zx_equal(op, "extract"),
      select = zx_equal(op, "select");
  Value a = np_as_array(compress ? y
                        : select ? zx_get(x, 0)
                                 : x),
        s = np_dims(a), data = zx_get(a, "_data"), dtype = np_dtype_name(a);
  int n = zx_length(data), rank = zx_length(s);
  if (zx_equal(op, "unravel_index")) {
    Value dims = np_parse_shape(y);
    int size = np_shape_size(dims);
    for (int i = 0; i < n; i++) {
      int pos = np_dim(data, i);
      if (pos < 0 || pos >= size) {
        py_throw("ValueError", "invalid flat index");
      }
      Value row = np_positions(dims, pos);
      if (!rank) {
        return py_tuple_from_array(row);
      }
      zx_set(out, i, row);
    }
    return np_columns(out, zx_length(dims));
  }
  if (zx_equal(op, "nonzero") || zx_equal(op, "flatnonzero") ||
      zx_equal(op, "argwhere")) {
    int flat = zx_equal(op, "flatnonzero");
    for (int i = 0; i < n; i++) {
      if (zx_truth(zx_get(data, i))) {
        zxv_append(out, flat ? zx(i) : np_positions(s, i));
      }
    }
    if (flat) {
      return np_vector_of(out, zx("int64"));
    }
    if (zx_equal(op, "argwhere")) {
      return np_make(np_from_nested(out, &s),
                     py_tuple_from_array(zx_list(zx_length(out), rank)), zx("int64"));
    }
    return np_columns(out, rank);
  }
  if (zx_equal(op, "fill_diagonal")) {
    np_writeable(a);
    if (rank < 2) {
      py_throw("ValueError", "array must be at least 2-d");
    }
    int step = 0, width = np_dim(s, 0);
    for (int i = 0; i < rank; i++) {
      step += np_stride(s, i);
      if (np_dim(s, i) < width) {
        width = np_dim(s, i);
      }
    }
    Value vals = np_flat(y);
    for (int i = 0; i < width && zx_length(vals); i++) {
      np_put(a, i * step, zx_get(vals, i % zx_length(vals)));
    }
    return zx_null();
  }
  if (zx_equal(op, "choose") || select || zx_equal(op, "piecewise")) {
    int choose = zx_equal(op, "choose");
    Value conds = select ? x : y, values = select || choose ? y : z, vs = zx_array(),
          cs = zx_array(), type = zx_null();
    int count = zx_length(conds);
    for (int i = 0; i < zx_length(values); i++) {
      Value v = np_operand(zx_get(values, i));
      zx_set(vs, i, v);
      s = np_broadcast_shape(s, np_dims(v));
    }
    if (!choose) {
      for (int i = 0; i < count; i++) {
        Value c = np_operand(zx_get(conds, i));
        zx_set(cs, i, c);
        s = np_broadcast_shape(s, np_dims(c));
      }
    }
    for (int i = 0; i < zx_length(vs); i++) {
      Value v = zx_get(vs, i);
      if (!zx_equal(zxv_typeof(v), "function")) {
        type = py_absent(type) ? v : np_like(np_pair_type(type, v));
      }
    }
    if (select) {
      Value other = py_absent(z) ? zx(0) : z;
      type = py_absent(type) ? other : np_like(np_pair_type(type, other));
    }
    if (!select && !choose) {
      type = a;
    }
    dtype = py_absent(type)     ? zx("float64")
            : np_is_array(type) ? np_dtype_name(type)
                                : np_leaf_type(type);
    int length = np_shape_size(s);
    for (int i = 0; i < length; i++) {
      int j = -1;
      if (choose) {
        j = np_normalize(zx_number(np_element(a, s, i)), count);
      } else {
        for (int k = 0; k < count; k++) {
          if (zx_truth(np_element(zx_get(cs, k), s, i))) {
            j = k;
            if (select) {
              break;
            }
          }
        }
      }
      Value val = j >= 0                             ? zx_get(vs, j)
                  : select && !py_absent(z)          ? z
                  : !select && zx_length(vs) > count ? zx_get(vs, count)
                                                     : zx(0);
      Value item = zx_equal(zxv_typeof(val), "function")
                       ? zx_call(val, np_scalar(dtype, zx_get(data, i)))
                       : np_element(val, s, i);
      zxv_append(out, np_cast_one(dtype, item));
    }
    return np_make(out, s, dtype);
  }
  if (zx_equal(op, "copyto") || zx_equal(op, "putmask") || zx_equal(op, "place")) {
    np_writeable(a);
    int copy = zx_equal(op, "copyto"), place = zx_equal(op, "place"), p = 0;
    Value vals = np_flat(copy ? y : z), mask = copy ? zx_null() : np_flat(y);
    if (!copy && zx_length(mask) != n) {
      py_throw("ValueError", "mask size mismatch");
    }
    if (!zx_length(vals) && n) {
      py_throw("ValueError", "empty values");
    }
    for (int i = 0; i < n; i++) {
      if (copy || zx_truth(zx_get(mask, i))) {
        np_put(a, i, zx_get(vals, (place ? p : i) % zx_length(vals)));
        p++;
      }
    }
    return zx_null();
  }
  if (zx_equal(op, "trim_zeros")) {
    int l = 0, r = n;
    Value mode = py_absent(y) ? zx("fb") : py_lower(y);
    if (zxv_find(mode, zx("f"), 0) >= 0) {
      while (l < r && !np_at(data, l)) {
        l++;
      }
    }
    if (zxv_find(mode, zx("b"), 0) >= 0) {
      while (l < r && !np_at(data, r - 1)) {
        r--;
      }
    }
    return np_vector_of(zxv_range(data, l, r - l), dtype);
  }
  int insert = zx_equal(op, "insert"), del = zx_equal(op, "delete"),
      put = zx_equal(op, "put") || zx_equal(op, "put_along_axis"),
      along = (zxv_find(op, zx("along"), 0) >= 0);
  Value ax =
      zx_equal(op, "put") || zx_equal(op, "extract")
          ? zx_null()
          : py_arg(args, argc, insert || (put && along) ? 3 : 2, kw, "axis", zx_null());
  int axis = py_absent(ax) ? -1 : np_axis(zx_number(ax), rank),
      width = axis < 0 ? n : np_dim(s, axis),
      stride = axis < 0 ? 1 : np_stride(s, axis);
  Value idx = compress ? np_flat(x) : np_flat(y),
        is = compress ? zx_array() : np_dims(np_operand(y));
  if (compress || del) {
    Value keep = zx_array();
    for (int i = 0; i < width; i++) {
      if (compress
              ? zx_truth(zx_get(idx, i))
              : zxv_index(idx, zx(i), 0) < 0 && zxv_index(idx, zx(i - width), 0) < 0) {
        zxv_append(keep, zx(i));
      }
    }
    idx = keep;
    is = zx_list(zx_length(idx));
  }
  if (insert) {
    int at = zx_number(y);
    if (at < 0) {
      at += width;
    }
    if (at < 0 || at > width) {
      py_throw("IndexError", "insert index out of bounds");
    }
    Value vals = np_flat(z);
    int length = axis < 0 ? zx_length(vals) : 1;
    Value shape = axis < 0 ? zx_list(n + length)
                           : np_splice_shape(s, axis, 1, zx_list(width + 1));
    int size = np_shape_size(shape), p = 0, j = 0;
    for (int i = 0; i < size; i++) {
      int t = i / stride % (width + length);
      zx_set(out, i,
             t >= at && t < at + length ? zx_get(vals, j++ % zx_length(vals))
                                        : zx_get(data, p++));
    }
    return np_make(out, py_tuple_from_array(shape), dtype);
  }
  Value shape = along || axis < 0 ? is : np_splice_shape(s, axis, 1, is);
  int size = np_shape_size(shape), items = zx_length(idx);
  Value vals = put ? np_flat(z) : zx_array();
  if (put) {
    np_writeable(a);
    if (!zx_length(vals)) {
      return zx_null();
    }
  }
  for (int i = 0; i < size; i++) {
    int span = along && axis >= 0 ? np_dim(shape, axis) : items;
    int j = np_normalize(np_dim(idx, along ? i : i / stride % items), width);
    int at = (i / stride / span * width + j) * stride + i % stride;
    if (at < 0 || at >= n) {
      py_throw("IndexError", "index out of bounds");
    }
    if (put) {
      np_put(a, at, zx_get(vals, i % zx_length(vals)));
    } else {
      zx_set(out, i, zx_get(data, at));
    }
  }
  return put                 ? zx_null()
         : !zx_length(shape) ? np_scalar(dtype, zx_get(out, 0))
                             : np_make(out, py_tuple_from_array(shape), dtype);
}
