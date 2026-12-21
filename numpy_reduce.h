/* An axis is a set of strided lanes in the flat row-major buffer. */
static int np_dim(Value a, int i) {
  return (int)zx_number(zx_get(a, i));
}

static double np_at(Value a, int i) {
  return zx_number(zx_get(a, i));
}

static int np_axis(int axis, int rank) {
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    py_throw("AxisError", "axis is out of bounds");
  }
  return axis;
}

static int np_stride(Value shape, int axis) {
  int n = 1;
  for (int i = axis + 1; i < zx_length(shape); i++) {
    n *= np_dim(shape, i);
  }
  return n;
}

static Value np_vector(Value data) {
  return np_make(data, py_tuple_from_array(zx_list(zx_length(data))), zx("float64"));
}

static Value np_flat(Value a) {
  return zx_get(np_as_array(a), "_data");
}

static Value np_splice_shape(Value s, int axis, int count, Value replacement) {
  Value result = zxv_range(s, 0, axis);
  if (zxv_is_array(replacement)) {
    zxv_splice(result, zx_length(result), 0, replacement);
  } else {
    zxv_append(result, replacement);
  }
  zxv_splice(result, zx_length(result), 0,
             zxv_range(s, axis + count, zx_length(s) - axis - count));
  return result;
}

static int np_less(double a, double b) {
  return !isnan(a) && (isnan(b) || a < b);
}

/* Stable index mergesort, keeping NaNs at the end and equal keys in input order. */
static Value np_order(Value data) {
  int n = zx_length(data);
  Value idx = zx_array(), tmp = zx_array();
  for (int i = 0; i < n; i++) {
    zx_set(idx, i, i);
  }
  for (int width = 1; width < n; width *= 2) {
    for (int start = 0; start < n; start += 2 * width) {
      int a = start, b = start + width, end = b + width;
      if (end > n) {
        end = n;
      }
      for (int j = start; j < end; j++) {
        int right = b < end &&
                    (a >= start + width ||
                     np_less(np_at(data, np_dim(idx, b)), np_at(data, np_dim(idx, a))));
        int k = right ? b++ : a++;
        zx_set(tmp, j, zx_get(idx, k));
      }
    }
    Value swap = tmp;
    tmp = idx;
    idx = swap;
  }
  return idx;
}

static Value np_reduce_axis(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value a = np_as_array(py_require_arg(args, argc, 0, kw, "a")), s = np_dims(a),
        data = zx_get(a, "_data"), out = zx_array();
  int skip = zxv_starts_with(op, zx("nan"));
  if (skip) {
    op = zxv_units_after(op, 3);
  }
  int quant = zx_equal(op, "quantile") || zx_equal(op, "percentile"),
      median = zx_equal(op, "median"), cum = zxv_starts_with(op, zx("cum")),
      prod = zx_equal(op, "prod") || zx_equal(op, "cumprod") ||
             zx_equal(op, "cumulative_prod"),
      avg = zx_equal(op, "average");
  Value ax = py_arg(args, argc, quant ? 2 : 1, kw, "axis", zx_null()),
        weights = avg ? py_arg(args, argc, 2, kw, "weights", zx_null()) : zx_null();
  if (!py_absent(weights)) {
    weights = np_flat(weights);
  }
  int flat = py_absent(ax), axis = flat ? -1 : np_axis(zx_number(ax), zx_length(s)),
      width = flat ? zx_length(data) : np_dim(s, axis),
      step = flat ? 1 : np_stride(s, axis),
      keep = zx_truth(py_arg(args, argc, 99, kw, "keepdims", zx_bool(0)));
  Value dims = zx_array();
  for (int i = 0; i < zx_length(s); i++) {
    if (!flat && i != axis) {
      zxv_append(dims, zx_get(s, i));
    } else if (keep) {
      zxv_append(dims, zx(1));
    }
  }
  int lanes = np_shape_size(dims);
  double q = quant ? zx_number(py_require_arg(args, argc, 1, kw, "q")) /
                         (zx_equal(op, "percentile") ? 100 : 1)
                   : 0.5,
         ddof = zx_number(py_arg(args, argc, 4, kw, "ddof", zx(0)));
  if (quant && (q < 0 || q > 1)) {
    py_throw("ValueError", "quantile out of bounds");
  }
  if (!py_absent(weights) && zx_length(weights) != width &&
      zx_length(weights) != zx_length(data)) {
    py_throw("ValueError", "weights do not match data");
  }
  for (int i = 0; i < lanes; i++) {
    int start = (i / step) * width * step + i % step, count = 0, nz = 0, lo = 0, hi = 0;
    double low = 0, high = 0, sum = 0, product = 1, mean = 0, m2 = 0, total = 0;
    Value values = zx_array();
    for (int j = 0; j < width; j++) {
      int k = start + j * step;
      double x = np_at(data, k);
      if (!(skip && isnan(x))) {
        double w = py_absent(weights)
                       ? 1
                       : np_at(weights, zx_length(weights) == width ? j : k);
        if (!count || x < low || (isnan(x) && !isnan(low))) {
          low = x;
          lo = j;
        }
        if (!count || x > high || (isnan(x) && !isnan(high))) {
          high = x;
          hi = j;
        }
        if (quant || median) {
          zx_set(values, count, x);
        }
        count++;
        nz += x != 0;
        sum += x * w;
        total += w;
        product *= x;
        double delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
      }
      if (cum) {
        zx_set(out, k, prod ? product : sum);
      }
    }
    if (cum) {
      continue;
    }
    Value v = zx(sum);
    if (prod) {
      v = zx(product);
    } else if (zx_equal(op, "all")) {
      v = zx_bool(nz == count);
    } else if (zx_equal(op, "any")) {
      v = zx_bool(nz > 0);
    } else if (zx_equal(op, "count_nonzero")) {
      v = zx(nz);
    } else if (avg || zx_equal(op, "mean")) {
      if (avg && total == 0) {
        py_throw("ZeroDivisionError", "weights sum to zero");
      }
      v = zx(count ? sum / total : NAN);
    } else if (zx_equal(op, "var") || zx_equal(op, "std")) {
      double var = count > ddof ? m2 / (count - ddof) : NAN;
      v = zx(zx_equal(op, "std") ? sqrt(var) : var);
    } else if (quant || median) {
      double pos = q * (count - 1);
      Value order = np_order(values);
      if (!count || isnan(low)) {
        v = zx(NAN);
      } else {
        double x = np_at(values, np_dim(order, (int)pos)),
               y = np_at(values, np_dim(order, (int)ceil(pos)));
        v = zx(x + (pos - floor(pos)) * (y - x));
      }
    } else if (!zx_equal(op, "sum")) {
      if (!count && (!width || zx_equal(op, "argmin") || zx_equal(op, "argmax"))) {
        py_throw("ValueError", "cannot reduce an empty sequence");
      }
      v = zx(!count                                        ? NAN
             : zx_equal(op, "argmin")                      ? lo
             : zx_equal(op, "argmax")                      ? hi
             : zx_equal(op, "ptp")                         ? high - low
             : zx_equal(op, "min") || zx_equal(op, "amin") ? low
                                                           : high);
    }
    if (!zx_length(dims)) {
      return v;
    }
    zx_set(out, i, v);
  }
  if (cum) {
    dims = flat ? zx_list(zx_length(data)) : s;
  }
  return np_make(out, py_tuple_from_array(dims),
                 zx(zx_equal(op, "any") || zx_equal(op, "all") ? "bool" : "float64"));
}
