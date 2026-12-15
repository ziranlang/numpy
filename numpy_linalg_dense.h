#ifndef ZIRAN_NUMPY_LINALG_DENSE_H
#define ZIRAN_NUMPY_LINALG_DENSE_H
#include "numpy_linalg_tensor.h"

static double *la_buffer(int count) {
  double *v = (double *)calloc((size_t)la_max(1, count), sizeof(double));
  if (!v) {
    py_throw("MemoryError", "cannot allocate matrix");
  }
  return v;
}

static void la_store(zx_value data, int from, const double *v, int count) {
  for (int j = 0; j < count; j++) {
    la_set(data, from + j, v[j]);
  }
}

static zx_value la_array(const double *a, int rows, int cols) {
  int d[2];
  d[0] = rows;
  d[1] = cols;
  zx_value values = zxv_array();
  la_store(values, 0, a, cols < 0 ? rows : la_mul(rows, cols));
  return la_result(values, cols < 0 ? 1 : 2, d);
}

static void la_swap(double *x, double *y) {
  double temp = *x;
  *x = *y;
  *y = temp;
}

static void la_mm(const double complex *a, const double complex *b, double complex *c,
                  int m, int n, int p) {
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < p; j++) {
      double complex sum = 0;
      for (int k = 0; k < n; k++) {
        sum += a[i * n + k] * b[k * p + j];
      }
      c[i * p + j] = sum;
    }
  }
}

static double complex *la_zbuffer(int count) {
  double complex *v =
      (double complex *)calloc((size_t)la_max(1, count), sizeof(double complex));
  if (!v) {
    py_throw("MemoryError", "cannot allocate complex matrix");
  }
  return v;
}

static double complex *la_zcopy(zx_value data, int from, int count, int *nonreal) {
  double complex *a = la_zbuffer(count);
  for (int j = 0; j < count; j++) {
    zx_value value = la_get(data, from + j);
    *nonreal |= la_is_complex(value);
    a[j] = la_number(value);
  }
  return a;
}

static void la_zstore(zx_value data, int from, const double complex *x, int count,
                      int nonreal) {
  for (int j = 0; j < count; j++) {
    la_complex_store(data, from + j, x[j], nonreal);
  }
}

static void la_zeye(double complex *x, int n) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      x[i * n + j] = i == j;
    }
  }
}

static void la_zswap(double complex *a, double complex *b) {
  double complex temp = *a;
  *a = *b;
  *b = temp;
}

/* Avoid squaring the pivot magnitude in complex division. */
static double complex la_quotient(double complex x, double complex y) {
  double a = creal(y), b = cimag(y);
  if (b == 0) {
    return creal(x) / a + I * (cimag(x) / a);
  }
  double scale = fmax(fabs(a), fabs(b));
  a /= scale;
  b /= scale;
  double r = creal(x) / scale, t = cimag(x) / scale, d = a * a + b * b;
  return (r * a + t * b) / d + I * ((t * a - r * b) / d);
}

/* Eliminate a and all right hand sides together. The pivot sign and log
 * magnitude remain usable when a direct product would over/underflow. */
static double complex la_eliminate(double complex *a, int n, double complex *b,
                                   int cols, double *logdet) {
  double complex sign = 1;
  *logdet = 0;
  for (int k = 0; k < n; k++) {
    int best = k;
    for (int i = k + 1; i < n; i++) {
      if (cabs(a[i * n + k]) > cabs(a[best * n + k])) {
        best = i;
      }
    }
    if (best != k) {
      for (int j = k; j < n; j++) {
        la_zswap(&a[best * n + j], &a[k * n + j]);
      }
      for (int j = 0; j < cols; j++) {
        la_zswap(&b[best * cols + j], &b[k * cols + j]);
      }
      sign = -sign;
    }
    double complex pivot = a[k * n + k];
    if (cabs(pivot) == 0) {
      *logdet = -INFINITY;
      return 0;
    }
    sign *= la_quotient(pivot, cabs(pivot));
    *logdet += log(cabs(pivot));
    for (int i = k + 1; i < n; i++) {
      double complex f = la_quotient(a[i * n + k], pivot);
      for (int j = k + 1; j < n; j++) {
        a[i * n + j] -= f * a[k * n + j];
      }
      for (int j = 0; j < cols; j++) {
        b[i * cols + j] -= f * b[k * cols + j];
      }
    }
  }
  for (int i = n - 1; i >= 0; i--) {
    for (int j = 0; j < cols; j++) {
      double complex x = b[i * cols + j];
      for (int k = i + 1; k < n; k++) {
        x -= a[i * n + k] * b[k * cols + j];
      }
      b[i * cols + j] = la_quotient(x, a[i * n + i]);
    }
  }
  return sign;
}

static void la_matrix(const LaTensor *a, int square) {
  if (a->rank < 2) {
    la_fail("array must be at least two-dimensional");
  }
  if (square && a->dim[a->rank - 1] != a->dim[a->rank - 2]) {
    la_fail("last two dimensions must be square");
  }
}

static zx_value la_solve(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a, b;
  la_read(&a, py_require_arg(args, argc, 0, kw, "a"));
  la_matrix(&a, 1);
  la_read(&b, py_require_arg(args, argc, 1, kw, "b"));
  int n = a.dim[a.rank - 1], matrix = b.rank > 1, cols = matrix ? b.dim[b.rank - 1] : 1;
  if (!b.rank || b.dim[b.rank - 1 - matrix] != n) {
    py_throw("ValueError", "incompatible dimensions in solve");
  }
  int ba = a.rank - 2, bb = b.rank - 1 - matrix, rank = la_max(ba, bb), dims[LA_DIMS],
      sa[LA_DIMS], sb[LA_DIMS];
  la_rank(rank + 1 + matrix);
  for (int j = 0; j < rank; j++) {
    int x = j + ba - rank, y = j + bb - rank;
    dims[j] = la_broadcast(x < 0 ? 1 : a.dim[x], y < 0 ? 1 : b.dim[y]);
    sa[j] = x < 0 || a.dim[x] == 1 ? 0 : a.step[x];
    sb[j] = y < 0 || b.dim[y] == 1 ? 0 : b.step[y];
  }
  int count = la_product(dims, rank);
  dims[rank] = n;
  if (matrix) {
    dims[rank + 1] = cols;
  }
  la_product(dims, rank + 1 + matrix);
  zx_value values = zxv_array();
  for (int k = 0; k < count; k++) {
    int nonreal = 0;
    double logdet;
    double complex *m =
        la_zcopy(a.data, la_offset(k, rank, dims, sa), la_mul(n, n), &nonreal);
    double complex *x =
        la_zcopy(b.data, la_offset(k, rank, dims, sb), la_mul(n, cols), &nonreal);
    int ok = cabs(la_eliminate(m, n, x, cols, &logdet)) != 0;
    free(m);
    if (!ok) {
      free(x);
      la_fail("Singular matrix");
    }
    la_zstore(values, k * n * cols, x, n * cols, nonreal);
    free(x);
  }
  return la_result(values, rank + 1 + matrix, dims);
}

static zx_value la_tensor_solve(zx_value inverse, zx_value args) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  LaTensor a, b;
  la_read(&a, py_require_arg(args, n, 0, kw, "a"));
  int rank = a.rank, split, dims[LA_DIMS], steps[LA_DIMS], shape[LA_DIMS], r = 0;
  int inv = zxv_truth(inverse);
  if (inv) {
    split = la_int(py_arg(args, n, 1, kw, "ind", zxv_number(2)));
    if (split <= 0) {
      py_throw("ValueError", "ind must be positive");
    }
    split = la_min(rank, split);
    for (int j = 0; j < rank; j++) {
      dims[j] = a.dim[j];
      steps[j] = a.step[j];
    }
  } else {
    la_read(&b, py_require_arg(args, n, 1, kw, "b"));
    split = b.rank;
    if (split > rank) {
      la_fail("incompatible tensor dimensions");
    }
    zx_value axes = py_arg(args, n, 2, kw, "axes", zxv_null());
    int ids[LA_DIMS], count = py_absent(axes) ? 0 : la_axes(axes, rank, ids), k = 0;
    for (int j = 0; j < rank; j++) {
      int keep = 1;
      for (int i = 0; i < count; i++) {
        if (ids[i] == j) {
          keep = 0;
        }
      }
      if (keep) {
        dims[k] = a.dim[j];
        steps[k++] = a.step[j];
      }
    }
    for (int i = 0; i < count; i++) {
      dims[k] = a.dim[ids[i]];
      steps[k++] = a.step[ids[i]];
    }
  }
  int size = la_product(dims, split), cols = inv ? size : 1;
  if (size != la_product(dims + split, rank - split) || (!inv && size != b.size)) {
    la_fail("tensor does not reshape to a square matrix");
  }
  int nonreal = 0;
  double ld;
  double complex *m = la_zbuffer(a.size),
                 *rhs = inv ? la_zbuffer(a.size) : la_zcopy(b.data, 0, size, &nonreal);
  for (int i = 0; i < a.size; i++) {
    zx_value value = la_get(a.data, la_offset(i, rank, dims, steps));
    nonreal |= la_is_complex(value);
    m[i] = la_number(value);
  }
  if (inv) {
    la_zeye(rhs, size);
  }
  int ok = cabs(la_eliminate(m, size, rhs, cols, &ld)) != 0;
  free(m);
  if (!ok) {
    free(rhs);
    la_fail("Singular matrix");
  }
  zx_value data = zxv_array();
  la_zstore(data, 0, rhs, size * cols, nonreal);
  free(rhs);
  for (int i = split; i < rank; i++) {
    shape[r++] = dims[i];
  }
  if (inv) {
    for (int i = 0; i < split; i++) {
      shape[r++] = dims[i];
    }
  }
  return la_result(data, r, shape);
}

enum { LA_DET, LA_SLOG, LA_INV, LA_POWER, LA_CHOL };

static zx_value la_square(zx_value ctx, zx_value args) {
  int op = (int)zxv_as_number(ctx);
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a;
  la_read(&a, py_require_arg(args, argc, 0, kw, "a"));
  la_matrix(&a, 1);
  int n = a.dim[a.rank - 1], size = la_mul(n, n), count = la_product(a.dim, a.rank - 2);
  int exponent = op == LA_POWER ? la_int(py_require_arg(args, argc, 1, kw, "n")) : 0;
  int upper =
      op == LA_CHOL && zxv_truth(py_arg(args, argc, 1, kw, "upper", zxv_boolean(0)));
  zx_value data = zxv_array(), logs = zxv_array();
  for (int k = 0; k < count; k++) {
    int nonreal = 0;
    double ld;
    double complex *m = la_zcopy(a.data, k * size, size, &nonreal);
    if (op == LA_DET || op == LA_SLOG) {
      double complex sign = la_eliminate(m, n, NULL, 0, &ld);
      free(m);
      la_complex_store(data, k, op == LA_SLOG ? sign : sign * exp(ld), nonreal);
      if (op == LA_SLOG) {
        la_set(logs, k, ld);
      }
      continue;
    }
    double complex *x = la_zbuffer(size);
    if (op == LA_CHOL) {
      for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
          double complex v = upper ? conj(m[j * n + i]) : m[i * n + j];
          for (int p = 0; p < j; p++) {
            v -= x[i * n + p] * conj(x[j * n + p]);
          }
          if (i == j && creal(v) <= 0) {
            free(m);
            free(x);
            la_fail("Matrix is not positive definite");
          }
          x[i * n + j] = i == j ? sqrt(creal(v)) : la_quotient(v, x[j * n + j]);
        }
      }
      if (upper) {
        for (int i = 0; i < n; i++) {
          for (int j = 0; j < i; j++) {
            x[j * n + i] = conj(x[i * n + j]);
            x[i * n + j] = 0;
          }
        }
      }
    } else {
      la_zeye(x, n);
      if (op == LA_INV || exponent < 0) {
        if (cabs(la_eliminate(m, n, x, n, &ld)) == 0) {
          free(m);
          free(x);
          la_fail("Singular matrix");
        }
      }
      if (op == LA_POWER) {
        int p = exponent;
        if (p < 0) {
          p = -p;
          double complex *z = m;
          m = x;
          x = z;
          la_zeye(x, n);
        }
        double complex *tmp = la_zbuffer(size);
        while (p) {
          if (p % 2) {
            la_mm(x, m, tmp, n, n, n);
            double complex *z = x;
            x = tmp;
            tmp = z;
          }
          p /= 2;
          if (p) {
            la_mm(m, m, tmp, n, n, n);
            double complex *z = m;
            m = tmp;
            tmp = z;
          }
        }
        free(tmp);
      }
    }
    la_zstore(data, k * size, x, size, nonreal);
    free(x);
    free(m);
  }
  zx_value result = la_result(data, op <= LA_SLOG ? a.rank - 2 : a.rank, a.dim);
  if (op == LA_SLOG) {
    return la_named_pair("sign", result, "logabsdet",
                         la_result(logs, a.rank - 2, a.dim));
  }
  return result;
}

/* Householder QR. The lower triangle stores the tails of the reflectors,
 * as needed for the transposed packed representation in raw mode. */
static void la_householder(double complex *r, int m, int n, double complex *q, int cols,
                           double complex *tau) {
  for (int k = 0; k < la_min(m, n); k++) {
    double tail = 0;
    for (int i = k + 1; i < m; i++) {
      tail = hypot(tail, cabs(r[i * n + k]));
    }
    double complex x = r[k * n + k];
    tau[k] = 0;
    if (!tail && !cimag(x)) {
      continue;
    }
    double beta = -copysign(hypot(cabs(x), tail), creal(x));
    tau[k] = la_quotient(beta - x, beta);
    for (int i = k + 1; i < m; i++) {
      r[i * n + k] = la_quotient(r[i * n + k], x - beta);
    }
    r[k * n + k] = beta;
    for (int j = k + 1; j < n; j++) {
      double complex sum = r[k * n + j];
      for (int i = k + 1; i < m; i++) {
        sum += conj(r[i * n + k]) * r[i * n + j];
      }
      sum *= conj(tau[k]);
      r[k * n + j] -= sum;
      for (int i = k + 1; i < m; i++) {
        r[i * n + j] -= sum * r[i * n + k];
      }
    }
  }
  if (!q) {
    return;
  }
  /* Apply the reflectors in reverse to just the requested columns of I.
   * Reduced QR for a tall matrix needs only m*min(m,n) workspace. */
  for (int j = 0; j < cols; j++) {
    q[j * cols + j] = 1;
  }
  for (int k = la_min(m, n) - 1; k >= 0; k--) {
    for (int j = k; j < cols; j++) {
      double complex sum = q[k * cols + j];
      for (int i = k + 1; i < m; i++) {
        sum += conj(r[i * n + k]) * q[i * cols + j];
      }
      sum *= tau[k];
      q[k * cols + j] -= sum;
      for (int i = k + 1; i < m; i++) {
        q[i * cols + j] -= sum * r[i * n + k];
      }
    }
  }
}

static zx_value la_qr(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a;
  la_read(&a, py_require_arg(args, argc, 0, kw, "a"));
  la_matrix(&a, 0);
  zx_value mode = py_arg(args, argc, 1, kw, "mode", zxv_string("reduced"));
  int raw = zxv_equal(mode, zxv_string("raw")), only = zxv_equal(mode, zxv_string("r")),
      full = zxv_equal(mode, zxv_string("complete"));
  if (!raw && !only && !full && !zxv_equal(mode, zxv_string("reduced"))) {
    py_throw("ValueError", "unrecognized mode");
  }
  int d = a.rank - 2, m = a.dim[d], n = a.dim[d + 1], k = la_min(m, n),
      p = full ? m : k, count = la_product(a.dim, d);
  zx_value first = zxv_array(), second = zxv_array();
  int qi = 0, ri = 0;
  for (int z = 0; z < count; z++) {
    int nonreal = 0;
    double complex *r = la_zcopy(a.data, z * m * n, m * n, &nonreal),
                   *tau = la_zbuffer(k),
                   *q = only || raw ? NULL : la_zbuffer(la_mul(m, p));
    la_householder(r, m, n, q, p, tau);
    if (raw) {
      for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
          la_complex_store(first, qi++, r[i * n + j], nonreal);
        }
      }
      la_zstore(second, ri, tau, k, nonreal);
      ri += k;
    } else {
      if (!only) {
        for (int i = 0; i < m; i++) {
          for (int j = 0; j < p; j++) {
            la_complex_store(first, qi++, q[i * p + j], nonreal);
          }
        }
      }
      for (int i = 0; i < p; i++) {
        for (int j = 0; j < n; j++) {
          la_complex_store(second, ri++, i <= j ? r[i * n + j] : 0, nonreal);
        }
      }
    }
    free(r);
    free(q);
    free(tau);
  }
  a.dim[d] = raw ? n : m;
  a.dim[d + 1] = raw ? m : p;
  zx_value x = only ? zxv_null() : la_result(first, d + 2, a.dim);
  a.dim[d] = raw ? k : p;
  a.dim[d + 1] = n;
  zx_value y = la_result(second, raw ? d + 1 : d + 2, a.dim);
  if (only) {
    return y;
  }
  return raw ? py_tuple_from_array(zxv_list(x, y)) : la_named_pair("Q", x, "R", y);
}
#endif
