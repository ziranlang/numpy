#ifndef ZIRAN_NUMPY_LINALG_SVD_H
#define ZIRAN_NUMPY_LINALG_SVD_H
#include "numpy_linalg_dense.h"

static void la_rotate(double complex *a, int rows, int cols, int i, int j, double c,
                      double complex s) {
  for (int r = 0; r < rows; r++) {
    double complex x = a[r * cols + i], y = a[r * cols + j];
    a[r * cols + i] = c * x - conj(s) * y;
    a[r * cols + j] = s * x + c * y;
  }
}

static double la_tangent(double delta, double off) {
  double tau = delta / (2 * off);
  return copysign(1.0, tau) / (fabs(tau) + hypot(1, tau));
}

/* Complete null singular subspaces from canonical basis vectors. Two passes
 * of modified Gram-Schmidt keep the new columns orthogonal to the range. */
static void la_complete(double complex *a, int rows, int cols, int start) {
  int basis = 0;
  for (int j = start; j < cols; j++) {
    double length = 0;
    while (basis < rows && length <= sqrt(DBL_EPSILON)) {
      for (int i = 0; i < rows; i++) {
        a[i * cols + j] = i == basis;
      }
      basis++;
      for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < j; k++) {
          double complex dot = 0;
          for (int i = 0; i < rows; i++) {
            dot += a[i * cols + j] * conj(a[i * cols + k]);
          }
          for (int i = 0; i < rows; i++) {
            a[i * cols + j] -= dot * a[i * cols + k];
          }
        }
      }
      length = 0;
      for (int i = 0; i < rows; i++) {
        length = hypot(length, cabs(a[i * cols + j]));
      }
    }
    if (length > 0) {
      for (int i = 0; i < rows; i++) {
        a[i * cols + j] /= length;
      }
    }
  }
}

/* One-sided Jacobi orthogonalizes columns directly, avoiding the loss of
 * relative accuracy from taking eigenvalues of the normal equations. For a
 * wide input work on its conjugate transpose and exchange the two singular bases. */
static int la_jacobi_svd(const double complex *a, int m, int n, double *s,
                         double complex *u, double complex *v, int full) {
  int rows = la_max(m, n), cols = la_min(m, n), stride = full ? rows : cols;
  double complex *x = m >= n ? u : v, *y = m >= n ? v : u;
  int vectors = x != NULL;
  if (!vectors) {
    stride = cols;
    x = la_zbuffer(la_mul(rows, cols));
  }
  if (y) {
    la_zeye(y, cols);
  }
  double scale = 0;
  for (int i = 0; i < m * n; i++) {
    if (!isfinite(cabs(a[i]))) {
      if (!vectors) {
        free(x);
      }
      return 0;
    }
    scale = fmax(scale, cabs(a[i]));
  }
  if (!scale) {
    scale = 1;
  }
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      x[i * stride + j] =
          la_quotient(m >= n ? a[i * n + j] : conj(a[j * n + i]), scale);
    }
  }
  int done = 0;
  for (int sweep = 0; sweep < 80 && !done; sweep++) {
    done = 1;
    for (int p = 0; p < cols; p++) {
      for (int q = p + 1; q < cols; q++) {
        double aa = 0, bb = 0;
        double complex ab = 0;
        for (int i = 0; i < rows; i++) {
          double complex h = x[i * stride + p], k = x[i * stride + q];
          aa += creal(conj(h) * h);
          bb += creal(conj(k) * k);
          ab += conj(h) * k;
        }
        if (cabs(ab) <= DBL_EPSILON * sqrt(aa) * sqrt(bb) * rows || !aa || !bb) {
          continue;
        }
        double t = la_tangent(bb - aa, cabs(ab)), c = 1 / hypot(1, t);
        double complex rotation = c * t * la_quotient(ab, cabs(ab));
        la_rotate(x, rows, stride, p, q, c, rotation);
        if (y) {
          la_rotate(y, cols, cols, p, q, c, rotation);
        }
        done = 0;
      }
    }
  }
  for (int j = 0; j < cols; j++) {
    double norm = 0;
    for (int i = 0; i < rows; i++) {
      norm = hypot(norm, cabs(x[i * stride + j]));
    }
    s[j] = norm * scale;
    if (vectors && norm) {
      for (int i = 0; i < rows; i++) {
        x[i * stride + j] /= norm;
      }
    }
  }
  for (int j = 0; j < cols; j++) {
    int k = j;
    for (int i = j + 1; i < cols; i++) {
      if (s[i] > s[k]) {
        k = i;
      }
    }
    if (k == j) {
      continue;
    }
    la_swap(s + j, s + k);
    if (vectors) {
      for (int i = 0; i < rows; i++) {
        la_zswap(&x[i * stride + j], &x[i * stride + k]);
      }
      for (int i = 0; i < cols; i++) {
        la_zswap(&y[i * cols + j], &y[i * cols + k]);
      }
    }
  }
  if (vectors) {
    int r = cols;
    while (r && !s[r - 1]) {
      r--;
    }
    la_complete(x, rows, stride, r);
  } else {
    free(x);
  }
  return done;
}

static double la_matrix_measure(const double complex *a, int m, int n, zx_value order) {
  if (py_absent(order) || zxv_equal(order, zxv_string("fro")) ||
      zxv_equal(order, zxv_string("f"))) {
    double length = 0;
    for (int j = 0; j < m * n; j++) {
      length = hypot(length, cabs(a[j]));
    }
    return length;
  }
  int nuclear = zxv_equal(order, zxv_string("nuc"));
  double ord = nuclear ? 2 : zxv_as_number(order);
  if (fabs(ord) == 2) {
    int k = la_min(m, n);
    if (!k && !nuclear) {
      py_throw("ValueError", "empty singular value array");
    }
    double *s = la_buffer(k);
    if (!la_jacobi_svd(a, m, n, s, NULL, NULL, 0)) {
      free(s);
      la_fail("SVD did not converge");
    }
    double val = 0;
    if (nuclear) {
      for (int i = 0; i < k; i++) {
        val += s[i];
      }
    } else {
      val = s[ord < 0 ? k - 1 : 0];
    }
    free(s);
    return val;
  }
  if (fabs(ord) != 1 && !isinf(ord)) {
    py_throw("ValueError", "invalid matrix norm order");
  }
  int byrow = isinf(ord);
  double result = ord > 0 ? 0 : INFINITY;
  if (!(byrow ? m : n)) {
    py_throw("ValueError", "zero-size reduction");
  }
  for (int i = 0; i < (byrow ? m : n); i++) {
    double sum = 0;
    for (int j = 0; j < (byrow ? n : m); j++) {
      sum += cabs(a[byrow ? i * n + j : j * n + i]);
    }
    result = ord > 0 ? fmax(result, sum) : fmin(result, sum);
  }
  return result;
}

static double la_vector_measure(const double complex *a, int n, zx_value order) {
  if (zxv_is_string(order)) {
    py_throw("ValueError", "invalid vector norm order");
  }
  double p = py_absent(order) ? 2 : zxv_as_number(order),
         sum = p == -INFINITY ? INFINITY : 0;
  if (!n && isinf(p)) {
    py_throw("ValueError", "zero-size reduction");
  }
  for (int i = 0; i < n; i++) {
    double x = cabs(a[i]);
    if (p == 2) {
      sum = hypot(sum, x);
    } else if (p == 0) {
      sum += x != 0;
    } else if (p == INFINITY) {
      sum = fmax(sum, x);
    } else if (p == -INFINITY) {
      sum = fmin(sum, x);
    } else {
      sum += pow(x, p);
    }
  }
  return p == 2 || p == 0 || isinf(p) ? sum : pow(sum, 1 / p);
}

enum { LA_NORM, LA_VNORM, LA_MNORM };

static zx_value la_norm(zx_value ctx, zx_value args) {
  int mode = (int)zxv_as_number(ctx);
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  LaTensor a;
  la_read(&a, py_require_arg(args, n, 0, kw, "x"));
  zx_value order = py_arg(args, n,
                          mode == LA_NORM    ? 1
                          : mode == LA_VNORM ? 3
                                             : 2,
                          kw, "ord", zxv_null());
  zx_value axis = mode == LA_MNORM ? zxv_null()
                                   : py_arg(args, n, mode == LA_NORM ? 2 : 1, kw,
                                            "axis", zxv_null());
  int keep = zxv_truth(py_arg(args, n,
                              mode == LA_NORM    ? 3
                              : mode == LA_VNORM ? 2
                                                 : 1,
                              kw, "keepdims", zxv_boolean(0)));
  int axes[LA_DIMS], used[LA_DIMS] = {0}, d[LA_DIMS], step[LA_DIMS], od[LA_DIMS],
                     os[LA_DIMS], rank = 0, r;
  if (mode == LA_MNORM) {
    la_matrix(&a, 0);
    axes[0] = a.rank - 2;
    axes[1] = a.rank - 1;
    r = 2;
  } else if (!py_absent(axis)) {
    r = la_axes(axis, a.rank, axes);
  } else {
    r = a.rank;
    for (int j = 0; j < r; j++) {
      axes[j] = j;
    }
  }
  if (mode == LA_NORM && r != 1 && r != 2 && (!py_absent(order) || !py_absent(axis))) {
    py_throw("ValueError", "improper number of dimensions to norm");
  }
  for (int j = 0; j < r; j++) {
    used[axes[j]] = 1;
    d[j] = a.dim[axes[j]];
    step[j] = a.step[axes[j]];
  }
  for (int j = 0; j < a.rank; j++) {
    if (keep || !used[j]) {
      od[rank] = used[j] ? 1 : a.dim[j];
      os[rank++] = a.step[j];
    }
  }
  int count = la_product(od, rank), len = la_product(d, r);
  zx_value out = zxv_array();
  double complex *values = la_zbuffer(len);
  for (int j = 0; j < count; j++) {
    int base = la_offset(j, rank, od, os);
    for (int i = 0; i < len; i++) {
      zx_value v = la_get(a.data, base + la_offset(i, r, d, step));
      values[i] = la_number(v);
    }
    la_set(out, j,
           mode != LA_VNORM && r == 2 ? la_matrix_measure(values, d[0], d[1], order)
                                      : la_vector_measure(values, len, order));
  }
  free(values);
  return la_result(out, rank, od);
}

enum { LA_SVD, LA_SVALS, LA_PINV, LA_RANK, LA_LSTSQ, LA_COND };

static zx_value la_spectral(zx_value ctx, zx_value args) {
  int op = (int)zxv_as_number(ctx);
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a, b;
  la_read(&a, py_require_arg(args, argc, 0, kw,
                             op == LA_RANK                     ? "A"
                             : op == LA_COND || op == LA_SVALS ? "x"
                                                               : "a"));
  if (op == LA_RANK && a.rank < 2) {
    for (int j = 0; j < a.size; j++) {
      if (cabs(la_number(la_get(a.data, j))) != 0) {
        return zxv_number(1);
      }
    }
    return zxv_number(0);
  }
  la_matrix(&a, 0);
  int d = a.rank - 2, m = a.dim[d], n = a.dim[d + 1], k = la_min(m, n),
      count = la_product(a.dim, d), rhs = 0;
  int full = op == LA_SVD &&
             zxv_truth(py_arg(args, argc, 1, kw, "full_matrices", zxv_boolean(1)));
  int uv = op == LA_SVD &&
           zxv_truth(py_arg(args, argc, 2, kw, "compute_uv", zxv_boolean(1)));
  int vectors = uv || op == LA_PINV || op == LA_LSTSQ;
  int uc = full ? m : k, vc = full ? n : k;
  zx_value tol = py_arg(args, argc, op == LA_LSTSQ ? 2 : 1, kw,
                        op == LA_RANK   ? "tol"
                        : op == LA_COND ? "p"
                                        : "rcond",
                        zxv_null());
  zx_value rtol = py_arg(args, argc, 3, kw, "rtol", zxv_undefined());
  if ((op == LA_RANK || op == LA_PINV) && !py_absent(tol) && !py_absent(rtol)) {
    py_throw("ValueError", "cannot set both tolerances");
  }
  int hermitian = (op == LA_RANK || op == LA_PINV || op == LA_SVD) &&
                  zxv_truth(py_arg(args, argc, op == LA_SVD ? 3 : 2, kw, "hermitian",
                                   zxv_boolean(0)));
  if (hermitian) {
    la_matrix(&a, 1);
  }
  if (op == LA_LSTSQ) {
    la_read(&b, py_require_arg(args, argc, 1, kw, "b"));
    if (d || b.rank < 1 || b.rank > 2 || b.dim[0] != m) {
      la_fail("Incompatible dimensions");
    }
    rhs = b.rank == 1 ? 1 : b.dim[1];
  }
  if (op == LA_COND && !k) {
    la_fail("condition number is not defined on empty arrays");
  }
  zx_value vals = zxv_array(), us = zxv_array(), vs = zxv_array(), out = zxv_array(),
           answer = zxv_null();
  for (int z = 0; z < count; z++) {
    int nonreal = 0;
    double complex *matrix = la_zcopy(a.data, z * m * n, m * n, &nonreal);
    if (hermitian) {
      for (int i = 0; i < n; i++) {
        matrix[i * n + i] = creal(matrix[i * n + i]);
        for (int j = 0; j < i; j++) {
          matrix[j * n + i] = conj(matrix[i * n + j]);
        }
      }
    }
    if (op == LA_COND && !py_absent(tol) && fabs(zxv_as_number(tol)) != 2) {
      if (m != n) {
        free(matrix);
        la_fail("matrix must be square");
      }
      double ld;
      double complex *inv = la_zbuffer(n * n);
      double norm = la_matrix_measure(matrix, m, n, tol);
      la_zeye(inv, n);
      int ok = cabs(la_eliminate(matrix, n, inv, n, &ld)) != 0;
      la_set(out, z, ok ? norm * la_matrix_measure(inv, n, n, tol) : INFINITY);
      free(matrix);
      free(inv);
      continue;
    }
    double *s = la_buffer(k);
    double complex *u = vectors ? la_zbuffer(la_mul(m, uc)) : NULL,
                   *v = vectors ? la_zbuffer(la_mul(n, vc)) : NULL;
    if (!la_jacobi_svd(matrix, m, n, s, u, v, full)) {
      free(matrix);
      free(s);
      free(u);
      free(v);
      la_fail("SVD did not converge");
    }
    double rel = la_max(m, n) * DBL_EPSILON;
    if (op == LA_PINV && zxv_equal(rtol, zxv_undefined())) {
      rel = 1e-15;
    }
    if (!py_absent(rtol)) {
      rel = zxv_as_number(rtol);
    }
    if ((op == LA_PINV || op == LA_LSTSQ) && !py_absent(tol)) {
      rel = zxv_as_number(tol);
    }
    if (op == LA_LSTSQ && rel < 0) {
      rel = DBL_EPSILON;
    }
    double cutoff =
        op == LA_RANK && !py_absent(tol) ? zxv_as_number(tol) : (k ? s[0] * rel : 0);
    int rank = 0;
    while (rank < k && s[rank] > cutoff) {
      rank++;
    }
    if (op == LA_RANK) {
      la_set(out, z, rank);
    } else if (op == LA_COND) {
      int reverse = !py_absent(tol) && zxv_as_number(tol) < 0;
      if (!s[0] || (!reverse && !s[k - 1])) {
        la_set(out, z, INFINITY);
      } else {
        la_set(out, z, reverse ? s[k - 1] / s[0] : s[0] / s[k - 1]);
      }
    } else if (op == LA_PINV || op == LA_LSTSQ) {
      double complex *pinv = la_zbuffer(n * m);
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
          for (int l = 0; l < rank; l++) {
            pinv[i * m + j] += la_quotient(v[i * k + l] * conj(u[j * k + l]), s[l]);
          }
        }
      }
      if (op == LA_PINV) {
        la_zstore(out, z * m * n, pinv, m * n, nonreal);
      } else {
        double complex *y = la_zcopy(b.data, 0, b.size, &nonreal),
                       *x = la_zbuffer(la_mul(n, rhs));
        double *res = la_buffer(rhs);
        la_mm(pinv, y, x, n, m, rhs);
        int nr = m > n && rank == n ? rhs : 0;
        for (int j = 0; j < nr; j++) {
          for (int i = 0; i < m; i++) {
            double complex err = -y[i * rhs + j];
            for (int l = 0; l < n; l++) {
              err += matrix[i * n + l] * x[l * rhs + j];
            }
            res[j] += creal(conj(err) * err);
          }
        }
        zx_value solution = zxv_array();
        la_zstore(solution, 0, x, n * rhs, nonreal);
        int shape[2] = {n, rhs};
        answer = py_tuple_from_array(zxv_list(la_result(solution, b.rank, shape),
                                              la_array(res, nr, -1), zxv_number(rank),
                                              la_array(s, k, -1)));
        free(y);
        free(x);
        free(res);
      }
      free(pinv);
    } else {
      la_store(vals, z * k, s, k);
      if (uv) {
        la_zstore(us, z * m * uc, u, m * uc, nonreal);
        for (int j = 0; j < vc; j++) {
          for (int i = 0; i < n; i++) {
            la_complex_store(vs, (z * vc + j) * n + i, conj(v[i * vc + j]), nonreal);
          }
        }
      }
    }
    free(matrix);
    free(s);
    free(u);
    free(v);
  }
  if (op == LA_LSTSQ) {
    return answer;
  }
  if (op == LA_RANK || op == LA_COND) {
    return la_result(out, d, a.dim);
  }
  if (op == LA_PINV) {
    a.dim[d] = n;
    a.dim[d + 1] = m;
    return la_result(out, d + 2, a.dim);
  }
  a.dim[d] = k;
  zx_value sigma = la_result(vals, d + 1, a.dim);
  if (!uv) {
    return sigma;
  }
  a.dim[d] = m;
  a.dim[d + 1] = uc;
  zx_value left = la_result(us, d + 2, a.dim);
  a.dim[d] = vc;
  a.dim[d + 1] = n;
  zx_value right = la_result(vs, d + 2, a.dim);
  answer = py_tuple_from_array(zxv_list(left, sigma, right));
  zxv_set(answer, zxv_string("U"), left);
  zxv_set(answer, zxv_string("S"), sigma);
  zxv_set(answer, zxv_string("Vh"), right);
  return answer;
}
#endif
