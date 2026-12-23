#include <zx.h>

/* numpy.linalg shares the arrays and settings of numpy itself. */
static void zx_module_init(void) {
  zxv_export("_python_numeric", zxv_import("./numpy.c", "_python_numeric"));
  zx_value linalg = zxv_import("./numpy.c", "linalg");
  zxv_export("norm", zxv_get(linalg, zxv_string("norm")));
  zxv_export("det", zxv_get(linalg, zxv_string("det")));
  zxv_export("inv", zxv_get(linalg, zxv_string("inv")));
  zxv_export("solve", zxv_get(linalg, zxv_string("solve")));
  zxv_export("LinAlgError", zxv_get(linalg, zxv_string("LinAlgError")));
  zxv_export("cholesky", zxv_get(linalg, zxv_string("cholesky")));
  zxv_export("cond", zxv_get(linalg, zxv_string("cond")));
  zxv_export("cross", zxv_get(linalg, zxv_string("cross")));
  zxv_export("diagonal", zxv_get(linalg, zxv_string("diagonal")));
  zxv_export("eig", zxv_get(linalg, zxv_string("eig")));
  zxv_export("eigh", zxv_get(linalg, zxv_string("eigh")));
  zxv_export("eigvals", zxv_get(linalg, zxv_string("eigvals")));
  zxv_export("eigvalsh", zxv_get(linalg, zxv_string("eigvalsh")));
  zxv_export("lstsq", zxv_get(linalg, zxv_string("lstsq")));
  zxv_export("matrix_norm", zxv_get(linalg, zxv_string("matrix_norm")));
  zxv_export("matrix_power", zxv_get(linalg, zxv_string("matrix_power")));
  zxv_export("matrix_rank", zxv_get(linalg, zxv_string("matrix_rank")));
  zxv_export("multi_dot", zxv_get(linalg, zxv_string("multi_dot")));
  zxv_export("outer", zxv_get(linalg, zxv_string("outer")));
  zxv_export("pinv", zxv_get(linalg, zxv_string("pinv")));
  zxv_export("qr", zxv_get(linalg, zxv_string("qr")));
  zxv_export("slogdet", zxv_get(linalg, zxv_string("slogdet")));
  zxv_export("svd", zxv_get(linalg, zxv_string("svd")));
  zxv_export("svdvals", zxv_get(linalg, zxv_string("svdvals")));
  zxv_export("tensordot", zxv_get(linalg, zxv_string("tensordot")));
  zxv_export("tensorinv", zxv_get(linalg, zxv_string("tensorinv")));
  zxv_export("tensorsolve", zxv_get(linalg, zxv_string("tensorsolve")));
  zxv_export("trace", zxv_get(linalg, zxv_string("trace")));
  zxv_export("vector_norm", zxv_get(linalg, zxv_string("vector_norm")));
  zxv_export("matmul", zxv_get(linalg, zxv_string("matmul")));
  zxv_export("matrix_transpose", zxv_get(linalg, zxv_string("matrix_transpose")));
  zxv_export("vecdot", zxv_get(linalg, zxv_string("vecdot")));
}
