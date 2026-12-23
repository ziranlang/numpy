static Value np_edges(Value data, Value bins, Value range) {
  if (zxv_is_array(bins) || np_is_array(bins)) {
    return np_flat(bins);
  }
  int count = py_absent(bins) ? 10 : zx_number(bins);
  if (count < 1) {
    py_throw("ValueError", "bins must be positive");
  }
  double lo = 0, hi = 1;
  if (!py_absent(range)) {
    lo = np_at(range, 0);
    hi = np_at(range, 1);
  } else if (zx_length(data)) {
    lo = hi = np_at(data, 0);
    for (int i = 1; i < zx_length(data); i++) {
      double v = np_at(data, i);
      if (v < lo) {
        lo = v;
      }
      if (v > hi) {
        hi = v;
      }
    }
  }
  if (lo > hi || !isfinite(lo) || !isfinite(hi)) {
    py_throw("ValueError", "invalid histogram range");
  }
  if (lo == hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  Value edges = zx_array();
  for (int i = 0; i <= count; i++) {
    zx_set(edges, i, i == count ? hi : lo + (hi - lo) * i / count);
  }
  return edges;
}

static Value np_histogram(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw), two = zx_equal(op, "histogram2d"),
      multi = zx_equal(op, "histogramdd");
  Value x = zx_get(args, 0), a = np_as_array(x), cols = zx_array(), edges = zx_array(),
        dims = zx_array(), out = zx_array();
  int rank = multi ? np_dim(np_dims(a), 1) : two ? 2 : 1;
  int bi = two ? 2 : 1;
  Value bins = py_arg(args, argc, bi, kw, "bins", zx(10)),
        range = py_arg(args, argc, bi + 1, kw, "range", zx_null());
  if (multi && zx_length(np_dims(a)) != 2) {
    py_throw("ValueError", "sample must have shape (n,d)");
  }
  int n = multi ? np_dim(np_dims(a), 0) : zx_length(np_flat(x));
  for (int j = 0; j < rank; j++) {
    Value col = multi ? zx_array() : np_flat(zx_get(args, j));
    if (multi) {
      Value data = zx_get(a, "_data");
      for (int i = 0; i < n; i++) {
        zx_set(col, i, zx_get(data, i * rank + j));
      }
    }
    if (zx_length(col) != n) {
      py_throw("ValueError", "sample length mismatch");
    }
    Value e =
        np_edges(col, (multi || two) && zxv_is_array(bins) ? zx_get(bins, j) : bins,
                 (multi || two) && !py_absent(range) ? zx_get(range, j) : range);
    if (zx_length(e) < 2) {
      py_throw("ValueError", "too few edges");
    }
    Value given = (multi || two) && zxv_is_array(bins) ? zx_get(bins, j) : bins;
    zx_set(edges, j,
           np_vector_of(e, zxv_is_array(given) || np_is_array(given)
                               ? np_dtype_name(np_as_array(given))
                               : zx("float64")));
    zx_set(cols, j, col);
    zx_set(dims, j, zx_length(e) - 1);
  }
  if (zx_equal(op, "histogram_bin_edges")) {
    return zx_get(edges, 0);
  }
  int size = np_shape_size(dims);
  for (int i = 0; i < size; i++) {
    zx_set(out, i, 0);
  }
  Value weights =
      py_arg(args, argc, bi + (multi || two ? 3 : 2), kw, "weights", zx_null());
  if (!py_absent(weights)) {
    weights = np_flat(weights);
  }
  for (int i = 0; i < n; i++) {
    int pos = 0;
    for (int j = 0; j < rank; j++) {
      Value e = zx_get(zx_get(edges, j), "_data");
      double v = np_at(zx_get(cols, j), i);
      int width = np_dim(dims, j),
          k = v == np_at(e, width) ? width - 1 : np_find(e, v, 1) - 1;
      if (k < 0 || k >= width) {
        pos = -1;
        break;
      }
      pos = pos * width + k;
    }
    if (pos >= 0) {
      zx_set(out, pos, np_at(out, pos) + (py_absent(weights) ? 1 : np_at(weights, i)));
    }
  }
  Value result = np_make(out, py_tuple_from_array(dims),
                         zx(two || multi || !py_absent(weights) ? "float64" : "int64"));
  return py_tuple_from_array(two ? zx_list(result, zx_get(edges, 0), zx_get(edges, 1))
                                 : zx_list(result, multi ? edges : zx_get(edges, 0)));
}

static Value np_numeric(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = py_arg(args, argc, 1, kw, "dtype", zx_null()),
        out = zx_array();
  if (zxv_starts_with(op, zx("histogram"))) {
    return np_histogram(op, args);
  }
  if (zx_equal(op, "frombuffer")) {
    return np_buffer(x, y, zx_number(py_arg(args, argc, 2, kw, "count", zx(-1))),
                     zx_number(py_arg(args, argc, 3, kw, "offset", zx(0))));
  }
  if (zx_equal(op, "from_dlpack")) {
    if (!np_is_array(x)) {
      py_throw("TypeError", "expected a CPU array");
    }
    Value view = np_view_shape(x, np_dims(x));
    zx_set(view, "_readonly", zx_bool(1));
    zx_set(zx_get(view, "flags"), "writeable", zx_bool(0));
    return view;
  }
  if (zx_equal(op, "fromiter")) {
    x = py_require_arg(args, argc, 0, kw, "iter");
    y = py_require_arg(args, argc, 1, kw, "dtype");
    Value requested = py_arg(args, argc, 2, kw, "count", zx(-1));
    double limit = zx_number(requested);
    if (py_is_float(requested)) {
      py_throw("TypeError", "'float' object cannot be interpreted as an integer");
    }
    if (!zxv_is_number(requested)) {
      py_throw("TypeError", "an integer is required");
    }
    Value source = x;
    if (zx_equal(zxv_typeof(zx_get(source, "__iter__")), "function")) {
      source = zx_method(source, "__iter__");
    }
    int lazy = zx_equal(zxv_typeof(zx_get(source, "next")), "function");
    if (!lazy) {
      if (!zxv_is_array(source) && !zxv_is_string(source) && !py_is_bytes(source)) {
        py_throw("TypeError", "object is not iterable");
      }
      source = py_to_array(source);
    }
    int j = 0;
    while (limit == -1 || j < limit) {
      Value item;
      if (lazy) {
        Value next = zx_method(source, "next");
        if (zx_truth(zx_get(next, "done"))) {
          break;
        }
        item = zx_get(next, "value");
      } else {
        if (j >= zx_length(source)) {
          break;
        }
        item = zx_get(source, j);
      }
      /* Cast as each item is read, so conversion errors do not drain the
       * remainder of a stateful input. */
      zx_set(out, j++, np_cast_one(np_dtype_name(y), item));
    }
    if (limit > j) {
      py_throw_val(
          "ValueError",
          zxv_concat(zxv_concat(zx("iterator too short: Expected "), zx_text(limit)),
                     zxv_concat(zx(" but iterator had only "),
                                zxv_concat(zx_text(j), zx(" items.")))));
    }
    return np_make(out, py_tuple_from_array(zx_list(j)), np_dtype_name(y));
  }
  if (zx_equal(op, "fromstring")) {
    int count = zx_number(py_arg(args, argc, 2, kw, "count", zx(-1)));
    Value sep = py_arg(args, argc, 3, kw, "sep", zx(" "));
    Value src = py_split(py_strip(x), sep);
    int j = 0;
    for (int i = 0; i < zx_length(src) && (count < 0 || j < count); i++) {
      Value v = zx_get(src, i);
      v = py_strip(v);
      if (!zx_length(v)) {
        continue;
      }
      v = zx(zx_number(v));
      zx_set(out, j++, v);
    }
    if (count > j) {
      py_throw("ValueError", "iterator too short");
    }
    return np_typed_array(out, y, 2);
  }
  if (zx_equal(op, "logspace") || zx_equal(op, "geomspace")) {
    int geo = zx_equal(op, "geomspace"),
        n = zx_number(py_arg(args, argc, 2, kw, "num", zx(50))),
        end = zx_truth(py_arg(args, argc, 3, kw, "endpoint", zx_bool(1)));
    double a = zx_number(x), b = zx_number(y),
           base = zx_number(py_arg(args, argc, 4, kw, "base", zx(10)));
    if (n < 0 || (geo && (!a || !b))) {
      py_throw("ValueError", "invalid sample range");
    }
    for (int i = 0; i < n; i++) {
      double t = n <= 1 ? 0 : (double)i / (n - end);
      zx_set(out, i, geo ? a * pow(b / a, t) : pow(base, a + (b - a) * t));
    }
    return np_vector(out);
  }
  Value a = np_as_array(x), s = np_dims(a), data = zx_get(a, "_data");
  int n = zx_length(data), rank = zx_length(s);
  if (zx_equal(op, "bincount")) {
    int size = zx_number(py_arg(args, argc, 2, kw, "minlength", zx(0)));
    Value weights = py_arg(args, argc, 1, kw, "weights", zx_null());
    if (!py_absent(weights)) {
      weights = np_flat(weights);
    }
    for (int i = 0; i < n; i++) {
      int k = np_dim(data, i);
      if (k < 0 || k != np_at(data, i)) {
        py_throw("ValueError", "expected nonnegative integers");
      }
      if (k >= size) {
        size = k + 1;
      }
    }
    for (int i = 0; i < size; i++) {
      zx_set(out, i, 0);
    }
    for (int i = 0; i < n; i++) {
      int k = np_dim(data, i);
      zx_set(out, k, np_at(out, k) + (py_absent(weights) ? 1 : np_at(weights, i)));
    }
    return np_vector_of(out, zx(py_absent(weights) ? "int64" : "float64"));
  }
  if (zx_equal(op, "packbits") || zx_equal(op, "unpackbits")) {
    int pack = zx_equal(op, "packbits"),
        little = zx_equal(py_arg(args, argc, pack ? 2 : 3, kw, "bitorder", zx("big")),
                          "little");
    int length = pack ? (n + 7) / 8 : 8 * n;
    for (int i = 0; i < length; i++) {
      int v = 0;
      if (pack) {
        for (int j = 0; j < 8 && 8 * i + j < n; j++) {
          if (np_at(data, 8 * i + j)) {
            v |= 1 << (little ? j : 7 - j);
          }
        }
      } else {
        v = (np_dim(data, i / 8) >> (little ? i % 8 : 7 - i % 8)) & 1;
      }
      zx_set(out, i, v);
    }
    return np_make(out, py_tuple_from_array(zx_list(length)), zx("uint8"));
  }
  if (zx_equal(op, "pad")) {
    Value pad = np_parse_shape(y),
          mode = py_arg(args, argc, 2, kw, "mode", zx("constant")), shape = zx_array(),
          before = zx_array();
    for (int i = 0; i < rank; i++) {
      Value spec = zxv_is_array(zx_get(pad, 0)) ? zx_get(pad, i) : pad;
      int lo = np_dim(spec, 0), hi = np_dim(spec, zx_length(spec) - 1);
      if (lo < 0 || hi < 0) {
        py_throw("ValueError", "negative padding");
      }
      zx_set(before, i, lo);
      zx_set(shape, i, lo + hi + np_dim(s, i));
    }
    int size = np_shape_size(shape);
    Value fill = py_arg(args, argc, 99, kw, "constant_values", zx(0));
    for (int i = 0; i < size; i++) {
      int pos = 0, valid = 1;
      Value coords = np_positions(shape, i);
      for (int j = 0; j < rank; j++) {
        int u = np_dim(coords, j) - np_dim(before, j), w = np_dim(s, j);
        if (u < 0 || u >= w) {
          if (zx_equal(mode, "constant")) {
            valid = 0;
            break;
          }
          if (!w) {
            py_throw("ValueError", "empty axis");
          }
          if (zx_equal(mode, "edge") || w == 1) {
            u = u < 0 ? 0 : w - 1;
          } else if (zx_equal(mode, "wrap")) {
            u = np_wrap(u, w);
          } else if (zx_equal(mode, "reflect") || zx_equal(mode, "symmetric")) {
            int period = 2 * (w - zx_equal(mode, "reflect"));
            u = np_wrap(u, period);
            if (u >= w) {
              u = period - u - zx_equal(mode, "symmetric");
            }
          } else {
            py_throw("ValueError", "unknown padding mode");
          }
        }
        pos = pos * w + u;
      }
      zx_set(out, i, valid ? zx_get(data, pos) : fill);
    }
    return np_make(out, py_tuple_from_array(shape), np_dtype_name(a));
  }
  int diff = zx_equal(op, "diff"), ediff = zx_equal(op, "ediff1d");
  if (ediff) {
    s = zx_list(n);
    rank = 1;
  }
  int axis =
          ediff
              ? 0
              : np_axis(zx_number(py_arg(args, argc, diff ? 2 : 3, kw, "axis", zx(-1))),
                        rank),
      stride = np_stride(s, axis), width = np_dim(s, axis);
  if (diff || ediff) {
    int count = ediff ? 1 : zx_number(py_arg(args, argc, 1, kw, "n", zx(1)));
    if (count < 0) {
      py_throw("ValueError", "negative order");
    }
    while (count-- && width) {
      Value next = zx_array();
      int p = 0;
      for (int i = 0; i < n; i++) {
        if (i / stride % width + 1 < width) {
          zx_set(next, p++, np_at(data, i + stride) - np_at(data, i));
        }
      }
      data = next;
      n = zx_length(data);
      width--;
    }
    if (ediff) {
      Value begin = py_arg(args, argc, 2, kw, "to_begin", zx_null());
      if (!py_absent(begin)) {
        data = py_list_concat(np_flat(begin), data);
      }
      if (!py_absent(y)) {
        data = py_list_concat(data, np_flat(y));
      }
      return np_vector_of(data, np_dtype_name(a));
    }
    return np_make(data,
                   py_tuple_from_array(np_splice_shape(s, axis, 1, zx_list(width))),
                   np_dtype_name(a));
  }
  Value shape = np_splice_shape(s, axis, 1, zx_array()),
        xs = py_absent(y) ? zx_null() : np_flat(y);
  double dx = zx_number(py_arg(args, argc, 2, kw, "dx", zx(1)));
  int size = np_shape_size(shape);
  for (int i = 0; i < size; i++) {
    int start = i / stride * width * stride + i % stride;
    double sum = 0;
    for (int j = 1; j < width; j++) {
      int k = start + j * stride;
      double delta = py_absent(xs)            ? dx
                     : zx_length(xs) == width ? np_at(xs, j) - np_at(xs, j - 1)
                                              : np_at(xs, k) - np_at(xs, k - stride);
      sum += delta * (np_at(data, k) + np_at(data, k - stride)) * 0.5;
    }
    if (!zx_length(shape)) {
      return np_scalar(zx("float64"), zx(sum));
    }
    zx_set(out, i, sum);
  }
  return np_make(out, py_tuple_from_array(shape), zx("float64"));
}
