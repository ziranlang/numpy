#ifndef ZIRAN_NUMPY_LINALG_EIGEN_H
#define ZIRAN_NUMPY_LINALG_EIGEN_H
#include "numpy_linalg_svd.h"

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
      ok = ziran_la_symmetric(m, n, q, upper);
      for (int j = 0; j < n; j++) {
        la_set(values, z * n + j, creal(m[j * n + j]));
      }
      if (want) {
        la_zstore(vectors, z * n * n, q, n * n, complex_input);
      }
      free(q);
    } else {
      int *order = (int *)calloc((size_t)la_max(n, 1), sizeof(int));
      if (!order) {
        free(m);
        py_throw("MemoryError", "cannot allocate eigenvalue order");
      }
      double complex *q = la_zbuffer(n * n), *work = la_zbuffer(n), *w = la_zbuffer(n),
                     *v = want ? la_zbuffer(n * n) : NULL;
      ok = ziran_la_general_eig(m, n, &complex_input, w, v, q, work, order);
      if (ok) {
        la_zstore(values, z * n, w, n, complex_input);
        if (want) {
          la_zstore(vectors, z * n * n, v, n * n, complex_input);
        }
      }
      free(order);
      free(q);
      free(work);
      free(w);
      free(v);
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
