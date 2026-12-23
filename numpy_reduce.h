/* Sums, extremes, averages and running totals over axes. */
enum {
  NP_R_SUM,
  NP_R_PROD,
  NP_R_ALL,
  NP_R_ANY,
  NP_R_COUNT,
  NP_R_MEAN,
  NP_R_AVERAGE,
  NP_R_VAR,
  NP_R_STD,
  NP_R_MEDIAN,
  NP_R_QUANTILE,
  NP_R_PERCENTILE,
  NP_R_ARGMIN,
  NP_R_ARGMAX,
  NP_R_MIN,
  NP_R_MAX,
  NP_R_PTP,
  NP_R_CUMSUM,
  NP_R_CUMPROD
};

static int np_reduction(Value op) {
  static const struct {
    const char *name;
    int kind;
  } names[] = {{"sum", NP_R_SUM},
               {"prod", NP_R_PROD},
               {"all", NP_R_ALL},
               {"any", NP_R_ANY},
               {"count_nonzero", NP_R_COUNT},
               {"mean", NP_R_MEAN},
               {"average", NP_R_AVERAGE},
               {"var", NP_R_VAR},
               {"std", NP_R_STD},
               {"median", NP_R_MEDIAN},
               {"quantile", NP_R_QUANTILE},
               {"percentile", NP_R_PERCENTILE},
               {"argmin", NP_R_ARGMIN},
               {"argmax", NP_R_ARGMAX},
               {"min", NP_R_MIN},
               {"amin", NP_R_MIN},
               {"max", NP_R_MAX},
               {"amax", NP_R_MAX},
               {"ptp", NP_R_PTP},
               {"cumsum", NP_R_CUMSUM},
               {"cumulative_sum", NP_R_CUMSUM},
               {"cumprod", NP_R_CUMPROD},
               {"cumulative_prod", NP_R_CUMPROD}};

  for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
    if (zx_equal(op, names[i].name)) {
      return names[i].kind;
    }
  }
  py_throw("ValueError", "unknown reduction");
  return 0;
}

/* NumPy adds long runs in halves, which decides the last digits of a sum. */
static double np_pairwise(const double *x, int n) {
  if (n < 8) {
    double sum = 0;
    for (int i = 0; i < n; i++) {
      sum += x[i];
    }
    return sum;
  }
  if (n <= 128) {
    double r[8];
    int i = 8;
    memcpy(r, x, sizeof r);
    for (; i < n - n % 8; i += 8) {
      for (int j = 0; j < 8; j++) {
        r[j] += x[i + j];
      }
    }
    double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) {
      sum += x[i];
    }
    return sum;
  }
  int half = n / 2;
  half -= half % 8;
  return np_pairwise(x, half) + np_pairwise(x + half, n - half);
}

static double np_total(const double *x, int n, int pairs) {
  double sum = 0;
  if (pairs) {
    return np_pairwise(x, n);
  }
  for (int i = 0; i < n; i++) {
    sum += x[i];
  }
  return sum;
}

static int np_by_size(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return np_less(x, y) ? -1 : np_less(y, x);
}

/* The value at Q of the N sorted numbers in X. */
static double np_quantile(const double *x, int n, double q) {
  if (!n || isnan(x[n - 1])) {
    return NAN;
  }
  double at = q * (n - 1), low = floor(at), t = at - low, a = x[(int)low],
         b = x[(int)low + 1 < n ? (int)low + 1 : n - 1];
  return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}

/* One lane of numbers reduced to one. PAIRS tells how NumPy adds them. */
static double np_reduce_lane(int kind, double *x, double *w, int n, double q,
                             double ddof, int pairs) {
  double best = n ? x[0] : NAN, other = best;
  int at = 0, count = 0;
  switch (kind) {
  case NP_R_SUM:
    return np_total(x, n, pairs);
  case NP_R_MEAN:
    return n ? np_total(x, n, pairs) / n : NAN;
  case NP_R_PROD:
    best = 1;
    for (int i = 0; i < n; i++) {
      best *= x[i];
    }
    return best;
  case NP_R_AVERAGE: {
    if (!w) {
      return n ? np_total(x, n, pairs) / n : NAN;
    }
    double scale = np_total(w, n, pairs);
    if (scale == 0) {
      py_throw("ZeroDivisionError", "Weights sum to zero, can't be normalized");
    }
    for (int i = 0; i < n; i++) {
      x[i] *= w[i];
    }
    return np_total(x, n, pairs) / scale;
  }
  case NP_R_VAR:
  case NP_R_STD: {
    double mean = np_total(x, n, pairs) / n;
    for (int i = 0; i < n; i++) {
      x[i] = (x[i] - mean) * (x[i] - mean);
    }
    double var = np_total(x, n, pairs) / (n > ddof ? n - ddof : 0);
    return kind == NP_R_STD ? sqrt(var) : var;
  }
  case NP_R_MEDIAN:
    qsort(x, (size_t)n, sizeof *x, np_by_size);
    return !n || isnan(x[n - 1]) ? NAN
           : n % 2               ? x[n / 2]
                                 : (x[n / 2 - 1] + x[n / 2]) / 2;
  case NP_R_QUANTILE:
  case NP_R_PERCENTILE:
    qsort(x, (size_t)n, sizeof *x, np_by_size);
    return np_quantile(x, n, q);
  case NP_R_ALL:
  case NP_R_ANY:
  case NP_R_COUNT:
    for (int i = 0; i < n; i++) {
      count += x[i] != 0;
    }
    return kind == NP_R_ALL ? count == n : kind == NP_R_ANY ? count > 0 : count;
  }
  int low = kind == NP_R_ARGMIN || kind == NP_R_MIN;
  for (int i = 1; i < n && !isnan(best); i++) {
    if (isnan(x[i]) || (low ? x[i] < best : x[i] > best)) {
      best = x[i];
      at = i;
    }
    other = x[i] < other || isnan(x[i]) ? x[i] : other;
  }
  return kind == NP_R_ARGMIN || kind == NP_R_ARGMAX ? at
         : kind == NP_R_PTP                         ? best - other
                                                    : best;
}

static Value np_reduce_type(int kind, Value name, Value asked) {
  int k = np_kind(name);
  if (kind == NP_R_ALL || kind == NP_R_ANY) {
    return zx("bool");
  }
  if (kind == NP_R_COUNT || kind == NP_R_ARGMIN || kind == NP_R_ARGMAX) {
    return zx("int64");
  }
  if (!py_absent(asked)) {
    return np_dtype_name(asked);
  }
  if (kind == NP_R_MIN || kind == NP_R_MAX || kind == NP_R_PTP || k == 'f' ||
      k == 'c') {
    return name;
  }
  if (kind == NP_R_SUM || kind == NP_R_PROD || kind == NP_R_CUMSUM ||
      kind == NP_R_CUMPROD) {
    return k == 'u' ? zx("uint64") : k == 'O' ? name : zx("int64");
  }
  return zx("float64");
}

/* Complex numbers and texts, which only have these few reductions. */
static Value np_reduce_values(int kind, Value lane, Value type) {
  int n = zx_length(lane);
  Value best = zx_get(lane, 0);
  if (np_kind(type) != 'c' && kind != NP_R_MIN && kind != NP_R_MAX &&
      kind != NP_R_ARGMIN && kind != NP_R_ARGMAX) {
    py_throw("TypeError", "cannot perform reduce with flexible type");
  }
  if (np_kind(np_leaf_type(best)) == 'U') {
    int at = 0, low = kind == NP_R_MIN || kind == NP_R_ARGMIN;
    for (int i = 1; i < n; i++) {
      Value v = zx_get(lane, i);
      if (low ? !zxv_less_equal(best, v) : !zxv_less_equal(v, best)) {
        best = v;
        at = i;
      }
    }
    return kind == NP_R_MIN || kind == NP_R_MAX ? best : zx(at);
  }
  double complex sum = 0, product = 1;
  for (int i = 0; i < n; i++) {
    double complex z = np_complex(zx_get(lane, i));
    sum += z;
    product *= z;
  }
  if (kind != NP_R_SUM && kind != NP_R_MEAN && kind != NP_R_PROD) {
    py_throw("TypeError", "this reduction is not available for complex numbers");
  }
  return np_complex_value(kind == NP_R_PROD  ? product
                          : kind == NP_R_SUM ? sum
                                             : sum / n);
}

static Value np_reduce_axis(Value op, Value args);

/* Several quantiles give one more axis in front. */
static Value np_quantiles(Value op, Value args, Value kw, Value points) {
  Value parts = zx_array(), all = np_flat(points);
  for (int i = 0; i < zx_length(all); i++) {
    Value one = zx_list(zx_get(args, 0), zx_get(all, i), zx_get(args, 2));
    Value keep = py_absent(kw) ? zx_null() : zx_get(kw, "keepdims"),
          axis = py_absent(kw) ? zx_null() : zx_get(kw, "axis");
    if (!py_absent(axis)) {
      zx_set(one, 2, axis);
    }
    zxv_append(parts,
               np_reduce_axis(op, zx_truth(keep)
                                      ? zx_list(zx_get(one, 0), zx_get(one, 1),
                                                zx_get(one, 2), zx_null(), zx_null(),
                                                zx_null(), zx_null(), zx_bool(1))
                                      : one));
  }
  return np_typed_array(parts, zx("float64"), 0);
}

static Value np_reduce_axis(Value op, Value args) {
  Value kw, name, type, dims = zx_array(), full = zx_array(), out = zx_array();
  int argc = py_split_args(args, &kw), skip = zxv_starts_with(op, zx("nan"));
  int kind = np_reduction(skip ? zxv_units_after(op, 3) : op);
  int quant = kind == NP_R_QUANTILE || kind == NP_R_PERCENTILE,
      cum = kind == NP_R_CUMSUM || kind == NP_R_CUMPROD,
      typed = kind == NP_R_SUM || kind == NP_R_PROD || kind == NP_R_MEAN ||
              kind == NP_R_VAR || kind == NP_R_STD || cum;
  Value a = np_settled(np_as_array(py_require_arg(args, argc, 0, kw, "a"))),
        shape = np_dims(a), data = zx_get(a, "_data"),
        ax = py_arg(args, argc, quant ? 2 : 1, kw, "axis", zx_null()),
        asked = typed ? py_arg(args, argc, 2, kw, "dtype", zx_null()) : zx_null(),
        weights = kind == NP_R_AVERAGE ? py_arg(args, argc, 2, kw, "weights", zx_null())
                                       : zx_null(),
        initial = py_arg(args, argc, 99, kw, "initial", zx_null()),
        where = py_arg(args, argc, 99, kw, "where", zx_null()),
        target = py_arg(args, argc, 99, kw, "out", zx_null());
  int rank = zx_length(shape), n = zx_length(data), flat = py_absent(ax), last = 1,
      keep = zx_truth(py_arg(args, argc, quant ? 7 : 99, kw, "keepdims", zx_bool(0)));
  double q = 0.5,
         ddof = zx_number(py_arg(args, argc, 4, kw, "ddof",
                                 py_arg(args, argc, 99, kw, "correction", zx(0))));
  if (quant) {
    Value points = py_require_arg(args, argc, 1, kw, "q");
    if (zxv_is_array(points) || np_is_array(points)) {
      return np_quantiles(op, args, kw, points);
    }
    q = zx_number(points) / (kind == NP_R_PERCENTILE ? 100 : 1);
    if (!(q >= 0 && q <= 1)) {
      py_throw("ValueError", kind == NP_R_PERCENTILE
                                 ? "Percentiles must be in the range [0, 100]"
                                 : "Quantiles must be in the range [0, 1]");
    }
  }
  /* The lanes: which elements belong together, in order. */
  Value picked = zx_array(), outer = zx_array(), inner = zx_array();
  for (int i = 0; i < rank; i++) {
    zxv_append(picked, zx(flat));
  }
  Value axes = flat ? zx_array() : zxv_is_array(ax) ? ax : zx_list(ax);
  for (int i = 0; i < zx_length(axes); i++) {
    int axis = np_axis(zx_number(zx_get(axes, i)), rank);
    if (zx_truth(zx_get(picked, axis))) {
      py_throw("ValueError", "duplicate value in 'axis'");
    }
    zx_set(picked, axis, 1);
  }
  zxv_append(outer, zx(0));
  zxv_append(inner, zx(0));
  for (int i = 0; i < rank; i++) {
    int hit = np_dim(picked, i), width = np_dim(shape, i), stride = np_stride(shape, i);
    Value *list = hit ? &inner : &outer, next = zx_array();
    for (int j = 0; j < zx_length(*list); j++) {
      for (int k = 0; k < width; k++) {
        zxv_append(next, zx(np_dim(*list, j) + k * stride));
      }
    }
    *list = next;
    last = hit || (last && width == 1);
    if (!hit) {
      zxv_append(dims, zx_get(shape, i));
    }
    zxv_append(full, hit ? zx(1) : zx_get(shape, i));
  }
  int lanes = zx_length(outer), width = zx_length(inner);
  name = np_dtype_name(a);
  type = np_reduce_type(kind, name, asked);
  int values = strchr("cUO", np_kind(name)) && kind != NP_R_ALL && kind != NP_R_ANY &&
               kind != NP_R_COUNT;
  int least = kind >= NP_R_ARGMIN && kind <= NP_R_PTP;
  if (least && !width && py_absent(initial) && lanes) {
    py_throw("ValueError",
             kind == NP_R_ARGMIN   ? "attempt to get argmin of an empty sequence"
             : kind == NP_R_ARGMAX ? "attempt to get argmax of an empty sequence"
             : kind == NP_R_MIN    ? "zero-size array to reduction operation minimum "
                                     "which has no identity"
                                   : "zero-size array to reduction operation maximum "
                                     "which has no identity");
  }
  Value scale = py_absent(weights) ? zx_null() : np_flat(weights),
        mask = py_absent(where) ? zx_null() : np_bcast_to(np_as_array(where), shape);
  if (!py_absent(scale) && zx_length(scale) != width && zx_length(scale) != n) {
    py_throw("ValueError", "weights do not match data");
  }
  if (!py_absent(mask)) {
    mask = zx_get(mask, "_data");
  }
  if (cum) {
    for (int i = 0; i < n; i++) {
      zxv_append(out, zx(0));
    }
  }
  double *lane = malloc(((size_t)width + 1) * 2 * sizeof *lane);
  if (!lane) {
    py_throw("MemoryError", "cannot reduce the array");
  }
  double *w = py_absent(scale) ? NULL : lane + width + 1;
  for (int i = 0; i < lanes; i++) {
    int start = np_dim(outer, i), count = 0;
    double run = kind == NP_R_CUMPROD;
    Value v, some = zx_array();
    for (int j = 0; j < width; j++) {
      int k = start + np_dim(inner, j);
      Value item = zx_get(data, k);
      if (!py_absent(mask) && !zx_truth(zx_get(mask, k))) {
        continue;
      }
      if (values) {
        zxv_append(some, item);
        continue;
      }
      double x =
          kind <= NP_R_COUNT && kind >= NP_R_ALL ? zx_truth(item) : zx_number(item);
      if (skip && isnan(x)) {
        if (kind == NP_R_ARGMIN || kind == NP_R_ARGMAX) {
          x = kind == NP_R_ARGMIN ? INFINITY : -INFINITY;
        } else if (cum) {
          x = kind == NP_R_CUMPROD;
        } else {
          continue;
        }
      }
      if (cum) {
        run = kind == NP_R_CUMPROD ? run * x : run + x;
        zx_set(out, k, np_settle(type, zx(run)));
        continue;
      }
      if (w) {
        w[count] = np_at(scale, zx_length(scale) == width ? j : k);
      }
      lane[count++] = x;
    }
    if (cum) {
      continue;
    }
    if (!py_absent(initial) && !values) {
      double x = zx_number(initial);
      if (kind == NP_R_MIN || kind == NP_R_MAX) {
        lane[count++] = x;
      }
      v = zx(np_reduce_lane(kind, lane, w, count, q, ddof, last));
      v = kind == NP_R_SUM    ? zx(zx_number(v) + x)
          : kind == NP_R_PROD ? zx(zx_number(v) * x)
                              : v;
    } else {
      v = values ? np_reduce_values(kind, some, type)
                 : zx(np_reduce_lane(kind, lane, w, count, q, ddof, last));
    }
    zxv_append(out, np_kind(type) == 'U' ? v : np_settle(type, v));
  }
  free(lane);
  dims = cum ? flat ? zx_list(n) : shape : keep ? full : dims;
  if (!py_absent(target)) {
    for (int i = 0; i < zx_length(out); i++) {
      np_put(target, i, zx_get(out, i));
    }
    return target;
  }
  return zx_length(dims) ? np_make(out, py_tuple_from_array(dims), type)
                         : np_scalar(type, zx_get(out, 0));
}
