#include "../statistics/moments.h"

/* Real-valued signal processing. Kernel reversal distinguishes convolution
 * from correlation. Centering is relative to the length of the shorter input. */
static Value np_convolution(Value x, Value y, Value mode, int corr) {
  Value a = np_flat(x), b = np_flat(y);
  int n = zx_length(a), m = zx_length(b);
  if (!n || !m) {
    py_throw("ValueError", "empty signal");
  }
  int small = m < n ? m : n, large = m > n ? m : n, len = n + m - 1, start = 0;
  if (zx_equal(mode, "same")) {
    start = corr && m > n ? small / 2 : (small - 1) / 2;
    len = large;
  } else if (zx_equal(mode, "valid")) {
    start = small - 1;
    len = large - small + 1;
  } else if (!zx_equal(mode, "full")) {
    py_throw("ValueError", "invalid convolution mode");
  }
  Value data = zx_array();
  for (int i = 0; i < len; i++) {
    double v = 0;
    for (int j = 0; j < m; j++) {
      int pos = start + i - j;
      if (pos >= 0 && pos < n) {
        v += np_at(a, pos) * np_at(b, corr ? m - 1 - j : j);
      }
    }
    zx_set(data, i, v);
  }
  return np_vector_of(
      data, np_promote(np_dtype_name(np_as_array(x)), np_dtype_name(np_as_array(y))));
}

static Value np_covariance(Value x, Value y, int rowvar, int ddof, int normalize) {
  Value rows = zx_array(), out = zx_array();
  int width = 0;
  for (int i = 0; i < 2; i++) {
    Value a = i ? y : x;
    if (py_absent(a)) {
      continue;
    }
    a = np_as_array(a);
    if (!rowvar && zx_length(np_dims(a)) > 1) {
      a = np_layout(zx("transpose"), zx_list(a));
    }
    Value vals = np_tolist(np_atleast(a, 2), zx_array());
    for (int j = 0; j < zx_length(vals); j++) {
      Value r = zx_get(vals, j);
      if (zx_length(rows) && width != zx_length(r)) {
        py_throw("ValueError", "sample sizes differ");
      }
      width = zx_length(r);
      zxv_append(rows, r);
    }
  }
  size_t count = zx_length(rows);
  size_t stride = count + (size_t)width + 1;
  if (stride < count || (count && stride > SIZE_MAX / sizeof(double) / count)) {
    py_throw("MemoryError", "covariance matrix is too large");
  }
  double *data = malloc((count ? count * stride : 1) * sizeof(double));
  if (!data) {
    py_throw("MemoryError", "cannot allocate covariance matrix");
  }
  double *means = data + count * width, *matrix = means + count;
  for (size_t i = 0; i < count; i++) {
    Value row = zx_get(rows, i);
    for (int j = 0; j < width; j++) {
      data[i * width + j] = np_at(row, j);
    }
  }
  ziran_covariance_matrix(data, count, width, (double)width - ddof, normalize, means,
                          matrix);
  for (size_t i = 0; i < count * count; i++) {
    zx_set(out, i, matrix[i]);
  }
  free(data);
  return count == 1
             ? np_scalar(zx("float64"), zx_get(out, 0))
             : np_make(out, py_tuple_from_array(zx_list(count, count)), zx("float64"));
}

static Value np_signal(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), out = zx_array();
  if (zx_equal(op, "correlate") || zx_equal(op, "convolve")) {
    int corr = zx_equal(op, "correlate");
    return np_convolution(
        x, y, py_arg(args, argc, 2, kw, "mode", zx(corr ? "valid" : "full")), corr);
  }
  if (zx_equal(op, "cov") || zx_equal(op, "corrcoef")) {
    int rowvar = zx_truth(py_arg(args, argc, 2, kw, "rowvar", zx_bool(1))),
        bias = zx_truth(py_arg(args, argc, 3, kw, "bias", zx_bool(0)));
    return np_covariance(x, y, rowvar,
                         zx_number(py_arg(args, argc, 4, kw, "ddof", zx(1 - bias))),
                         zx_equal(op, "corrcoef"));
  }
  if (zx_equal(op, "interp")) {
    Value xp = np_flat(y), fp = np_flat(zx_get(args, 2)), data = np_flat(x);
    int n = zx_length(xp);
    if (!n || zx_length(fp) != n) {
      py_throw("ValueError", "invalid interpolation data");
    }
    Value left = py_arg(args, argc, 3, kw, "left", zx_get(fp, 0)),
          right = py_arg(args, argc, 4, kw, "right", zx_get(fp, n - 1));
    for (int i = 0; i < zx_length(data); i++) {
      double v = np_at(data, i);
      int k = np_find(xp, v, 1);
      if (!k) {
        zx_set(out, i, left);
      } else if (k == n) {
        zx_set(out, i, v == np_at(xp, n - 1) ? zx_get(fp, n - 1) : right);
      } else {
        zx_set(out, i,
               np_at(fp, k - 1) + (v - np_at(xp, k - 1)) *
                                      (np_at(fp, k) - np_at(fp, k - 1)) /
                                      (np_at(xp, k) - np_at(xp, k - 1)));
      }
    }
    return np_is_number(x) ? np_scalar(zx("float64"), zx_get(out, 0))
                           : np_make(out, np_dims(np_operand(x)), zx("float64"));
  }
  if (zx_equal(op, "unwrap") || zx_equal(op, "gradient")) {
    Value a = np_as_array(x), s = np_dims(a), data = zx_get(a, "_data"),
          result = zx_array();
    int grad = zx_equal(op, "gradient"), rank = zx_length(s);
    Value ax = py_arg(args, argc, grad ? 99 : 2, kw, "axis", grad ? zx_null() : zx(-1));
    int first = py_absent(ax) ? 0 : np_axis(zx_number(ax), rank),
        end = py_absent(ax) ? rank : first + 1;
    for (int axis = first; axis < end; axis++) {
      int width = np_dim(s, axis), stride = np_stride(s, axis), n = zx_length(data);
      double dx = argc <= 1 ? 1 : zx_number(zx_get(args, argc > 2 ? axis + 1 : 1)),
             period = zx_number(py_arg(args, argc, 99, kw, "period", zx(2 * M_PI))),
             limit = py_absent(y) ? period / 2 : zx_number(y);
      if (grad && width < 2) {
        py_throw("ValueError", "gradient requires two samples");
      }
      out = zx_array();
      for (int i = 0; width && i < n / width; i++) {
        int base = i / stride * width * stride + i % stride;
        double correction = 0;
        for (int j = 0; j < width; j++) {
          int p = base + j * stride;
          if (grad) {
            int l = j ? p - stride : p, r = j + 1 < width ? p + stride : p;
            zx_set(out, p,
                   (np_at(data, r) - np_at(data, l)) / ((l < p && r > p ? 2 : 1) * dx));
          } else {
            if (j) {
              double delta = np_at(data, p) - np_at(data, p - stride),
                     wrapped = delta - period * floor(delta / period + 0.5);
              if (wrapped == -period / 2 && delta > 0) {
                wrapped = period / 2;
              }
              if (fabs(delta) >= limit) {
                correction += wrapped - delta;
              }
            }
            zx_set(out, p, np_at(data, p) + correction);
          }
        }
      }
      zxv_append(result, np_make(out, s, zx("float64")));
    }
    return zx_length(result) == 1 ? zx_get(result, 0) : py_tuple_from_array(result);
  }
  int m = zx_number(x);
  double beta = zx_number(y);
  for (int i = 0; i < m; i++) {
    double u = m > 1 ? (double)i / (m - 1) : 0.5, t = 2 * u - 1, w = 2 * M_PI * u;
    double v = zx_equal(op, "bartlett")   ? 1 - fabs(t)
               : zx_equal(op, "blackman") ? 0.42 - 0.5 * cos(w) + 0.08 * cos(2 * w)
               : zx_equal(op, "hamming")  ? 0.54 - 0.46 * cos(w)
               : zx_equal(op, "kaiser")   ? np_i0(beta * sqrt(1 - t * t)) / np_i0(beta)
                                          : 0.5 - 0.5 * cos(w);
    zx_set(out, i, v);
  }
  return np_vector(out);
}

/* Direct DFT works for arbitrary transform lengths, including prime sizes. */
static Value np_fourier(Value op, Value args) {
  Value input = zx_get(args, 0), y = zx_get(args, 1), data = zx_array();
  if (zx_equal(op, "fftfreq") || zx_equal(op, "rfftfreq")) {
    int n = zx_number(input), m = zx_equal(op, "rfftfreq") ? n / 2 + 1 : n;
    double d = py_absent(y) ? 1 : zx_number(y);
    for (int i = 0; i < m; i++) {
      zx_set(data, i, (double)(m == n && i >= (n + 1) / 2 ? i - n : i) / (n * d));
    }
    return np_vector(data);
  }
  Value values = np_flat(input);
  int len = zx_length(values), n = py_absent(y) ? len : zx_number(y);
  if (n <= 0) {
    py_throw("ValueError", "invalid transform length");
  }
  int inv = zx_equal(op, "ifft"), m = zx_equal(op, "rfft") ? n / 2 + 1 : n;
  for (int k = 0; k < m; k++) {
    double re = 0, im = 0;
    for (int i = 0; i < n && i < len; i++) {
      double theta = (inv ? 2 : -2) * M_PI * k * i / n;
      Value v = zx_get(values, i);
      double r = np_is_number(v) ? zx_number(v) : zx_number(zx_get(v, "real")),
             b = np_is_number(v) ? 0 : zx_number(zx_get(v, "imag"));
      re += r * cos(theta) - b * sin(theta);
      im += r * sin(theta) + b * cos(theta);
    }
    zx_set(data, k, zx_props("real", inv ? re / n : re, "imag", inv ? im / n : im));
  }
  return np_make(data, py_tuple_from_array(zx_list(m)), zx("complex128"));
}

static Value np_fft_namespace(void) {
  Value api = zx_object();
  const char *const ops[] = {"fft", "ifft", "rfft", "fftfreq", "rfftfreq"};
  for (int i = 0; i < 5; i++) {
    zx_set(api, ops[i], zxv_bind(np_fourier, zx(ops[i])));
  }
  return api;
}
