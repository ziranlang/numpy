static int np_find(Value data, double x, int right) {
  int lo = 0, hi = zx_length(data);
  while (lo < hi) {
    int i = lo + (hi - lo) / 2;
    double y = np_at(data, i);
    if (right ? !np_less(x, y) : np_less(y, x)) {
      lo = i + 1;
    } else {
      hi = i;
    }
  }
  return lo;
}

static Value np_gather(Value data, Value indices) {
  Value result = zx_array();
  for (int i = 0; i < zx_length(indices); i++) {
    zx_set(result, i, zx_get(data, np_dim(indices, i)));
  }
  return result;
}

static Value np_ordering(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), a = np_as_array(x),
        data = zx_get(a, "_data"), s = np_dims(a), out = zx_array();
  int n = zx_length(data);
  if (zx_equal(op, "array_equal") || zx_equal(op, "array_equiv")) {
    Value b = np_as_array(y), t = np_dims(b);
    if (zx_equal(op, "array_equal") && !np_same_shape(s, t)) {
      return zx_bool(0);
    }
    for (int i = 1; i <= zx_length(s) && i <= zx_length(t); i++) {
      int l = np_dim(s, zx_length(s) - i), r = np_dim(t, zx_length(t) - i);
      if (l != r && l != 1 && r != 1) {
        return zx_bool(0);
      }
    }
    Value shape = np_broadcast_shape(s, t);
    int nan = zx_truth(py_arg(args, argc, 2, kw, "equal_nan", zx_bool(0)));
    int size = np_shape_size(shape);
    for (int i = 0; i < size; i++) {
      Value l = np_element(a, shape, i), r = np_element(b, shape, i);
      if (!zx_equal(l, r) &&
          !(zxv_is_number(l) && nan && isnan(zx_number(l)) && isnan(zx_number(r)))) {
        return zx_bool(0);
      }
    }
    return zx_bool(1);
  }
  if (zx_equal(op, "searchsorted") || zx_equal(op, "digitize")) {
    int digit = zx_equal(op, "digitize");
    if (!digit && zx_length(s) != 1) {
      py_throw("ValueError", "object too deep for desired array");
    }
    Value keys = digit ? x : y, bins = digit ? np_flat(y) : data;
    int right = digit
                    ? !zx_truth(py_arg(args, argc, 2, kw, "right", zx_bool(0)))
                    : zx_equal(py_arg(args, argc, 2, kw, "side", zx("left")), "right");
    int rev = digit && zx_length(bins) > 1 &&
              np_at(bins, 0) > np_at(bins, zx_length(bins) - 1);
    if (rev) {
      bins = py_list_copy(bins);
      py_list_reverse(bins);
    }
    Value q = np_as_array(keys), v = zx_get(q, "_data");
    for (int i = 0; i < zx_length(v); i++) {
      int pos = np_find(bins, np_at(v, i), right);
      zx_set(out, i, rev ? zx_length(bins) - pos : pos);
    }
    return zx_length(np_dims(q)) ? np_make(out, np_dims(q), zx("int64"))
                                 : zx_get(out, 0);
  }
  if (zx_equal(op, "lexsort")) {
    Value keys = py_to_array(x);
    if (!zx_length(keys)) {
      py_throw("TypeError", "need sequence of keys");
    }
    Value idx = zx_array();
    int len = zx_length(np_flat(zx_get(keys, 0)));
    for (int i = 0; i < len; i++) {
      zx_set(idx, i, i);
    }
    for (int j = 0; j < zx_length(keys); j++) {
      Value key = np_flat(zx_get(keys, j));
      if (zx_length(key) != len) {
        py_throw("ValueError", "keys must have same shape");
      }
      idx = np_gather(idx, np_order(np_gather(key, idx)));
    }
    return np_vector_of(idx, zx("int64"));
  }
  if (zxv_ends_with(op, zx("sort")) || zxv_ends_with(op, zx("partition")) ||
      zx_equal(op, "sort_complex")) {
    int partition = zxv_ends_with(op, zx("partition")),
        indices = zxv_starts_with(op, zx("arg"));
    Value ax = py_arg(args, argc, partition ? 2 : 1, kw, "axis", zx(-1));
    if (py_absent(ax)) {
      s = zx_list(n);
    } else if (!zx_length(s)) {
      py_throw("AxisError", "axis -1 is out of bounds for array of dimension 0");
    }
    int axis = py_absent(ax) ? 0 : np_axis(zx_number(ax), zx_length(s)),
        width = np_dim(s, axis), step = np_stride(s, axis);
    if (partition && width) {
      np_axis(zx_number(y), width);
    }
    for (int i = 0; width && i < n / width; i++) {
      int base = i / step * width * step + i % step;
      Value lane = zx_array();
      for (int j = 0; j < width; j++) {
        zx_set(lane, j, zx_get(data, base + j * step));
      }
      Value order = np_order(lane);
      for (int j = 0; j < width; j++) {
        zx_set(out, base + j * step,
               indices ? zx_get(order, j) : zx_get(lane, np_dim(order, j)));
      }
    }
    return np_make(out, py_tuple_from_array(s),
                   indices                        ? zx("int64")
                   : zx_equal(op, "sort_complex") ? zx("complex128")
                                                  : np_dtype_name(a));
  }
  if (zx_equal(op, "isin") || zx_equal(op, "in1d")) {
    Value other = np_flat(y);
    int inv = zx_truth(py_arg(args, argc, 3, kw, "invert", zx_bool(0)));
    for (int i = 0; i < n; i++) {
      zx_set(out, i, zx_bool(inv != (zxv_index(other, zx_get(data, i), 0) >= 0)));
    }
    return np_make(out, zx_equal(op, "in1d") ? py_tuple_from_array(zx_list(n)) : s,
                   zx("bool"));
  }
  int unique = zxv_starts_with(op, zx("unique"));
  Value other = unique ? zx_array() : np_flat(y), all = py_list_concat(data, other),
        idx = np_order(all), counts = zx_array(), inv = zx_array(), first = zx_array();
  int m = 0;
  for (int i = 0; i < zx_length(idx);) {
    int start = i, mask = 0, k = np_dim(idx, i);
    Value val = zx_get(all, k);
    do {
      int pos = np_dim(idx, i);
      mask |= pos < n ? 1 : 2;
      zx_set(inv, pos, m);
      i++;
    } while (i < zx_length(idx) &&
             (zx_equal(zx_get(all, np_dim(idx, i)), val) ||
              (isnan(zx_number(val)) && zxv_is_number(val) &&
               isnan(np_at(all, np_dim(idx, i))) && zx_equal(op, "unique"))));
    if (unique || zx_equal(op, "union1d") ||
        (zx_equal(op, "intersect1d") && mask == 3) ||
        (zx_equal(op, "setxor1d") && mask != 3) ||
        (zx_equal(op, "setdiff1d") && mask == 1)) {
      zx_set(counts, m, i - start);
      zx_set(first, m, k);
      zx_set(out, m++, zx_get(all, k));
    }
  }
  Value values = np_vector_of(
      out, unique ? np_dtype_name(a)
                  : np_promote(np_dtype_name(a), np_dtype_name(np_as_array(y))));
  if (!unique || zx_equal(op, "unique_values")) {
    return values;
  }
  Value inverse = np_make(inv, s, zx("int64"));
  if (zx_equal(op, "unique")) {
    Value tuple = zx_list(values);
    if (zx_truth(py_arg(args, argc, 1, kw, "return_index", zx_bool(0)))) {
      zxv_append(tuple, np_vector_of(first, zx("int64")));
    }
    if (zx_truth(py_arg(args, argc, 2, kw, "return_inverse", zx_bool(0)))) {
      zxv_append(tuple, inverse);
    }
    if (zx_truth(py_arg(args, argc, 3, kw, "return_counts", zx_bool(0)))) {
      zxv_append(tuple, np_vector_of(counts, zx("int64")));
    }
    return zx_length(tuple) == 1 ? values : py_tuple_from_array(tuple);
  }
  Value result = zx_props("values", values);
  if (!zx_equal(op, "unique_inverse")) {
    zx_set(result, "counts", np_vector_of(counts, zx("int64")));
  }
  if (!zx_equal(op, "unique_counts")) {
    zx_set(result, "inverse_indices", inverse);
  }
  if (zx_equal(op, "unique_all")) {
    zx_set(result, "indices", np_vector_of(first, zx("int64")));
  }
  return result;
}
