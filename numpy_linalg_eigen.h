#ifndef ZIRAN_NUMPY_LINALG_EIGEN_H
#define ZIRAN_NUMPY_LINALG_EIGEN_H
#include "numpy_linalg_svd.h"

/* Diagonalize a Hermitian matrix by cyclic Jacobi sweeps. */
static int la_symmetric(double complex *a, int n, double complex *q, int upper) {
  for (int i = 0; i < n; i++) {
    a[i * n + i] = creal(a[i * n + i]);
    for (int j = 0; j < i; j++) {
      if (upper) {
        a[i * n + j] = conj(a[j * n + i]);
      } else {
        a[j * n + i] = conj(a[i * n + j]);
      }
    }
  }
  la_zeye(q, n);
  int done = 0;
  for (int sweep = 0; sweep < 80 && !done; sweep++) {
    done = 1;
    for (int p = 0; p < n; p++) {
      for (int r = p + 1; r < n; r++) {
        double x = creal(a[p * n + p]), y = creal(a[r * n + r]),
               off = cabs(a[p * n + r]);
        if (fabs(off) <= DBL_EPSILON * (fabs(x) + fabs(y))) {
          continue;
        }
        double t = la_tangent(y - x, off), c = 1 / hypot(1, t);
        double complex s = c * t * la_quotient(a[p * n + r], off);
        a[p * n + p] = x - t * off;
        a[r * n + r] = y + t * off;
        a[p * n + r] = a[r * n + p] = 0;
        for (int i = 0; i < n; i++) {
          if (i != p && i != r) {
            double complex u = a[i * n + p], v = a[i * n + r];
            a[i * n + p] = c * u - conj(s) * v;
            a[p * n + i] = conj(a[i * n + p]);
            a[i * n + r] = s * u + c * v;
            a[r * n + i] = conj(a[i * n + r]);
          }
        }
        la_rotate(q, n, n, p, r, c, s);
        done = 0;
      }
    }
  }
  for (int j = 0; j < n; j++) {
    int k = j;
    for (int i = j + 1; i < n; i++) {
      if (creal(a[i * n + i]) < creal(a[k * n + k])) {
        k = i;
      }
    }
    if (k == j) {
      continue;
    }
    la_zswap(&a[j * n + j], &a[k * n + k]);
    for (int i = 0; i < n; i++) {
      la_zswap(&q[i * n + j], &q[i * n + k]);
    }
  }
  return done;
}

/* Unitary similarity G H G*, accumulating Q G* for the eigenvectors. */
static void la_givens(double complex *h, double complex *q, int n, int i, int j,
                      double complex x, double complex y) {
  double norm = hypot(cabs(x), cabs(y));
  if (norm == 0) {
    return;
  }
  double complex c = x / norm, s = y / norm;
  for (int k = 0; k < n; k++) {
    double complex u = h[i * n + k], v = h[j * n + k];
    h[i * n + k] = conj(c) * u + conj(s) * v;
    h[j * n + k] = c * v - s * u;
  }
  for (int k = 0; k < n; k++) {
    double complex u = h[k * n + i], v = h[k * n + j];
    h[k * n + i] = c * u + s * v;
    h[k * n + j] = conj(c) * v - conj(s) * u;
    u = q[k * n + i];
    v = q[k * n + j];
    q[k * n + i] = c * u + s * v;
    q[k * n + j] = conj(c) * v - conj(s) * u;
  }
}

/* Hessenberg reduction followed by implicit, shifted QR. Complex shifts allow
 * conjugate eigenpairs of real non-symmetric inputs to deflate independently. */
static int la_schur(double complex *h, double complex *q, int n) {
  for (int i = 0; i < n; i++) {
    q[i * n + i] = 1;
  }
  for (int j = 0; j < n - 2; j++) {
    for (int i = n - 1; i > j + 1; i--) {
      if (cabs(h[i * n + j]) == 0) {
        continue;
      }
      la_givens(h, q, n, i - 1, i, h[(i - 1) * n + j], h[i * n + j]);
      h[i * n + j] = 0;
    }
  }
  for (int hi = n - 1; hi > 0; hi--) {
    int iteration = 0;
    while (1) {
      int lo = hi;
      while (lo > 0 && cabs(h[lo * n + lo - 1]) >
                           DBL_EPSILON * (cabs(h[lo * n + lo]) +
                                          cabs(h[(lo - 1) * n + lo - 1]))) {
        lo--;
      }
      if (lo) {
        h[lo * n + lo - 1] = 0;
      }
      if (lo == hi) {
        break;
      }
      if (++iteration > 120) {
        return 0;
      }
      double complex a = h[(hi - 1) * n + hi - 1], b = h[(hi - 1) * n + hi],
                     c = h[hi * n + hi - 1], d = h[hi * n + hi];
      double complex t = (a - d) / 2.0, r = csqrt(t * t + b * c);
      double complex shift = d + t + (cabs(t + r) < cabs(t - r) ? r : -r);
      if (iteration % 20 == 0) {
        shift = d + cabs(c);
      }
      for (int k = lo; k < hi; k++) {
        double complex x = k == lo ? h[k * n + k] - shift : h[k * n + k - 1];
        double complex y = k == lo ? h[(k + 1) * n + k] : h[(k + 1) * n + k - 1];
        la_givens(h, q, n, k, k + 1, x, y);
        if (k > lo) {
          h[(k + 1) * n + k - 1] = 0;
        }
      }
    }
  }
  return 1;
}

static int la_general_eig(const double complex *a, int complex_input, int n, int batch,
                          zx_value values, zx_value vectors, int want) {
  int nn = la_mul(n, n);
  double complex *h =
      (double complex *)calloc((size_t)la_max(1, nn), sizeof(double complex));
  double complex *q =
      (double complex *)calloc((size_t)la_max(1, nn), sizeof(double complex));
  double complex *x =
      (double complex *)calloc((size_t)la_max(1, n), sizeof(double complex));
  if (!h || !q || !x) {
    free(h);
    free(q);
    free(x);
    py_throw("MemoryError", "cannot allocate eigenvalue workspace");
  }
  double scale = 0;
  for (int i = 0; i < nn; i++) {
    scale = fmax(scale, cabs(a[i]));
  }
  if (!scale) {
    scale = 1;
  }
  for (int i = 0; i < nn; i++) {
    h[i] = la_quotient(a[i], scale);
  }
  int ok = la_schur(h, q, n), nonreal = complex_input;
  for (int j = 0; j < n; j++) {
    if (fabs(cimag(h[j * n + j])) > 64 * DBL_EPSILON) {
      nonreal = 1;
    }
  }
  /* Real input has conjugate pairs. Roundoff in separate QR deflations can
   * leave slightly different real parts. Pair the nearest conjugates, retain
   * a shared real part, and place the positive imaginary member first. */
  int *order = (int *)calloc((size_t)la_max(1, n), sizeof(int));
  if (!order) {
    free(h);
    free(q);
    free(x);
    py_throw("MemoryError", "cannot allocate eigenvalue order");
  }
  for (int i = 0; i < n; i++) {
    order[i] = i;
  }
  if (nonreal && !complex_input) {
    for (int i = 0; i < n; i++) {
      int j = order[i];
      double complex lambda = h[j * n + j];
      if (fabs(cimag(lambda)) <= 64 * DBL_EPSILON) {
        h[j * n + j] = creal(lambda);
        continue;
      }
      if (i + 1 == n) {
        break;
      }
      int best = i + 1;
      double error = INFINITY;
      for (int k = i + 1; k < n; k++) {
        int l = order[k];
        double dist = cabs(h[l * n + l] - conj(lambda));
        if (dist < error) {
          error = dist;
          best = k;
        }
      }
      int l = order[best];
      lambda = (lambda + conj(h[l * n + l])) / 2.0;
      h[j * n + j] = lambda;
      h[l * n + l] = conj(lambda);
      order[best] = order[i + 1];
      order[i] = cimag(lambda) > 0 ? j : l;
      order[i + 1] = cimag(lambda) > 0 ? l : j;
      i++;
    }
  }
  for (int col = 0; col < n && ok; col++) {
    int j = order[col];
    double complex lambda = h[j * n + j];
    la_complex_store(values, batch * n + col, lambda * scale, nonreal);
    if (!want) {
      continue;
    }
    x[j] = 1;
    for (int i = j - 1; i >= 0; i--) {
      double complex sum = 0, denom = lambda - h[i * n + i];
      for (int k = i + 1; k <= j; k++) {
        sum += h[i * n + k] * x[k];
      }
      if (cabs(denom) < DBL_EPSILON) {
        denom = DBL_EPSILON;
      }
      x[i] = sum / denom;
      double length = cabs(x[i]);
      if (length > 1) {
        for (int k = i; k <= j; k++) {
          x[k] /= length;
        }
      }
    }
    double norm = 0;
    double complex pivot = 0;
    for (int i = 0; i < n; i++) {
      double complex sum = 0;
      for (int k = 0; k <= j; k++) {
        sum += q[i * n + k] * x[k];
      }
      norm = hypot(norm, cabs(sum));
      if (cabs(sum) > cabs(pivot)) {
        pivot = sum;
      }
    }
    double complex phase = conj(pivot) / (cabs(pivot) * norm);
    for (int i = 0; i < n; i++) {
      double complex sum = 0;
      for (int k = 0; k <= j; k++) {
        sum += q[i * n + k] * x[k];
      }
      la_complex_store(vectors, batch * nn + i * n + col, sum * phase, nonreal);
    }
  }
  free(order);
  free(h);
  free(q);
  free(x);
  return ok;
}

enum { LA_EIG, LA_VALS, LA_EIGH, LA_VALSH };

static zx_value la_eigen(zx_value ctx, zx_value args) {
  int op = (int)zxv_as_number(ctx);
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a;
  la_read(&a, py_require_arg(args, argc, 0, kw, "a"));
  la_matrix(&a, 1);
  int n = a.dim[a.rank - 1], count = la_product(a.dim, a.rank - 2),
      want = op == LA_EIG || op == LA_EIGH;
  zx_value uplo = py_arg(args, argc, 1, kw, "UPLO", zxv_string("L"));
  int upper = zxv_equal(uplo, zxv_string("U")) || zxv_equal(uplo, zxv_string("u"));
  if (!upper && !zxv_equal(uplo, zxv_string("L")) &&
      !zxv_equal(uplo, zxv_string("l"))) {
    py_throw("ValueError", "UPLO must be L or U");
  }
  zx_value values = zxv_array(), vectors = zxv_array();
  for (int z = 0; z < count; z++) {
    int complex_input = 0;
    double complex *m = la_zcopy(a.data, z * n * n, n * n, &complex_input);
    int ok;
    for (int i = 0; i < n * n; i++) {
      if (!isfinite(cabs(m[i]))) {
        free(m);
        la_fail("array must not contain infs or NaNs");
      }
    }
    if (op >= LA_EIGH) {
      double complex *q = la_zbuffer(n * n);
      ok = la_symmetric(m, n, q, upper);
      for (int j = 0; j < n; j++) {
        la_set(values, z * n + j, creal(m[j * n + j]));
      }
      if (want) {
        la_zstore(vectors, z * n * n, q, n * n, complex_input);
      }
      free(q);
    } else {
      ok = la_general_eig(m, complex_input, n, z, values, vectors, want);
    }
    free(m);
    if (!ok) {
      la_fail("eigenvalues did not converge");
    }
  }
  zx_value val = la_result(values, a.rank - 1, a.dim);
  if (!want) {
    return val;
  }
  return la_named_pair("eigenvalues", val, "eigenvectors",
                       la_result(vectors, a.rank, a.dim));
}
#endif
