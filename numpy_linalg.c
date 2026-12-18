#include "numpy_linalg.h"

static void zx_module_init(void) {
  zxv_export("norm", zxv_bind(la_norm, zxv_number(LA_NORM)));
  zxv_export("det", zxv_bind(la_square, zxv_number(LA_DET)));
  zxv_export("inv", zxv_bind(la_square, zxv_number(LA_INV)));
  zxv_export("solve", zxv_bind(la_solve, zxv_number(0)));
  zxv_export("LinAlgError", la_error_type());
  zxv_export("cholesky", zxv_bind(la_square, zxv_number(LA_CHOL)));
  zxv_export("cond", zxv_bind(la_spectral, zxv_number(LA_COND)));
  zxv_export("cross", zxv_bind(la_cross, zxv_number(1)));
  zxv_export("diagonal", zxv_bind(la_layout, zxv_number(LA_LDIAGONAL)));
  zxv_export("eig", zxv_bind(la_eigen, zxv_number(LA_EIG)));
  zxv_export("eigh", zxv_bind(la_eigen, zxv_number(LA_EIGH)));
  zxv_export("eigvals", zxv_bind(la_eigen, zxv_number(LA_VALS)));
  zxv_export("eigvalsh", zxv_bind(la_eigen, zxv_number(LA_VALSH)));
  zxv_export("lstsq", zxv_bind(la_spectral, zxv_number(LA_LSTSQ)));
  zxv_export("matrix_norm", zxv_bind(la_norm, zxv_number(LA_MNORM)));
  zxv_export("matrix_power", zxv_bind(la_square, zxv_number(LA_POWER)));
  zxv_export("matrix_rank", zxv_bind(la_spectral, zxv_number(LA_RANK)));
  zxv_export("multi_dot", zxv_bind(la_multi, zxv_number(0)));
  zxv_export("outer", zxv_bind(la_product_op, zxv_number(LA_STRICT_OUTER)));
  zxv_export("pinv", zxv_bind(la_spectral, zxv_number(LA_PINV)));
  zxv_export("qr", zxv_bind(la_qr, zxv_number(0)));
  zxv_export("slogdet", zxv_bind(la_square, zxv_number(LA_SLOG)));
  zxv_export("svd", zxv_bind(la_spectral, zxv_number(LA_SVD)));
  zxv_export("svdvals", zxv_bind(la_spectral, zxv_number(LA_SVALS)));
  zxv_export("tensordot", zxv_bind(la_product_op, zxv_number(LA_TENSOR)));
  zxv_export("tensorinv", zxv_bind(la_tensor_solve, zxv_number(1)));
  zxv_export("tensorsolve", zxv_bind(la_tensor_solve, zxv_number(0)));
  zxv_export("trace", zxv_bind(la_layout, zxv_number(LA_LTRACE)));
  zxv_export("vector_norm", zxv_bind(la_norm, zxv_number(LA_VNORM)));
  zxv_export("matmul", zxv_bind(la_product_op, zxv_number(LA_MM)));
  zxv_export("matrix_transpose", zxv_bind(la_layout, zxv_number(LA_TRANSPOSE)));
  zxv_export("vecdot", zxv_bind(la_product_op, zxv_number(LA_VEC)));
}
