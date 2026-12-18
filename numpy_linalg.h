#ifndef ZIRAN_NUMPY_LINALG_H
#define ZIRAN_NUMPY_LINALG_H
#include "py_numpy.h"
#include "numpy_linalg_eigen.h"
#include "numpy_linalg_einsum.h"

static zx_value la_namespace(void) {
  zx_value ns = zxv_object();
  zxv_set(ns, zxv_string("norm"), zxv_bind(la_norm, zxv_number(LA_NORM)));
  zxv_set(ns, zxv_string("det"), zxv_bind(la_square, zxv_number(LA_DET)));
  zxv_set(ns, zxv_string("inv"), zxv_bind(la_square, zxv_number(LA_INV)));
  zxv_set(ns, zxv_string("solve"), zxv_bind(la_solve, zxv_number(0)));
  zxv_set(ns, zxv_string("LinAlgError"), la_error_type());
  zxv_set(ns, zxv_string("cholesky"), zxv_bind(la_square, zxv_number(LA_CHOL)));
  zxv_set(ns, zxv_string("cond"), zxv_bind(la_spectral, zxv_number(LA_COND)));
  zxv_set(ns, zxv_string("cross"), zxv_bind(la_cross, zxv_number(1)));
  zxv_set(ns, zxv_string("diagonal"), zxv_bind(la_layout, zxv_number(LA_LDIAGONAL)));
  zxv_set(ns, zxv_string("eig"), zxv_bind(la_eigen, zxv_number(LA_EIG)));
  zxv_set(ns, zxv_string("eigh"), zxv_bind(la_eigen, zxv_number(LA_EIGH)));
  zxv_set(ns, zxv_string("eigvals"), zxv_bind(la_eigen, zxv_number(LA_VALS)));
  zxv_set(ns, zxv_string("eigvalsh"), zxv_bind(la_eigen, zxv_number(LA_VALSH)));
  zxv_set(ns, zxv_string("lstsq"), zxv_bind(la_spectral, zxv_number(LA_LSTSQ)));
  zxv_set(ns, zxv_string("matrix_norm"), zxv_bind(la_norm, zxv_number(LA_MNORM)));
  zxv_set(ns, zxv_string("matrix_power"), zxv_bind(la_square, zxv_number(LA_POWER)));
  zxv_set(ns, zxv_string("matrix_rank"), zxv_bind(la_spectral, zxv_number(LA_RANK)));
  zxv_set(ns, zxv_string("multi_dot"), zxv_bind(la_multi, zxv_number(0)));
  zxv_set(ns, zxv_string("outer"),
          zxv_bind(la_product_op, zxv_number(LA_STRICT_OUTER)));
  zxv_set(ns, zxv_string("pinv"), zxv_bind(la_spectral, zxv_number(LA_PINV)));
  zxv_set(ns, zxv_string("qr"), zxv_bind(la_qr, zxv_number(0)));
  zxv_set(ns, zxv_string("slogdet"), zxv_bind(la_square, zxv_number(LA_SLOG)));
  zxv_set(ns, zxv_string("svd"), zxv_bind(la_spectral, zxv_number(LA_SVD)));
  zxv_set(ns, zxv_string("svdvals"), zxv_bind(la_spectral, zxv_number(LA_SVALS)));
  zxv_set(ns, zxv_string("tensordot"), zxv_bind(la_product_op, zxv_number(LA_TENSOR)));
  zxv_set(ns, zxv_string("tensorinv"), zxv_bind(la_tensor_solve, zxv_number(1)));
  zxv_set(ns, zxv_string("tensorsolve"), zxv_bind(la_tensor_solve, zxv_number(0)));
  zxv_set(ns, zxv_string("trace"), zxv_bind(la_layout, zxv_number(LA_LTRACE)));
  zxv_set(ns, zxv_string("vector_norm"), zxv_bind(la_norm, zxv_number(LA_VNORM)));
  zxv_set(ns, zxv_string("matmul"), zxv_bind(la_product_op, zxv_number(LA_MM)));
  zxv_set(ns, zxv_string("matrix_transpose"),
          zxv_bind(la_layout, zxv_number(LA_TRANSPOSE)));
  zxv_set(ns, zxv_string("vecdot"), zxv_bind(la_product_op, zxv_number(LA_VEC)));
  return ns;
}

/* The compiler collects literal exports inside zx_module_init. */
#define NP_LINALG_EXPORTS()                                                            \
  zxv_export("dot", zxv_bind(la_product_op, zxv_number(LA_DOT)));                                    \
  zxv_export("inner", zxv_bind(la_product_op, zxv_number(LA_INNER)));                                               \
  zxv_export("outer", zxv_bind(la_product_op, zxv_number(LA_OUTER)));                                    \
  zxv_export("kron", zxv_bind(la_kron, zxv_number(0)));     \
  zxv_export("vdot", zxv_bind(la_product_op, zxv_number(LA_VDOT)));                                               \
  zxv_export("matvec", zxv_bind(la_product_op, zxv_number(LA_MV)));                                             \
  zxv_export("vecmat", zxv_bind(la_product_op, zxv_number(LA_VM)));                                             \
  zxv_export("cross", zxv_bind(la_cross, zxv_number(0)));                                                 \
  zxv_export("einsum", zxv_bind(la_einsum, zxv_number(0)));                                           \
  zxv_export("einsum_path", zxv_bind(la_einsum, zxv_number(1)));                                           \
  zxv_export("trace", zxv_bind(la_layout, zxv_number(LA_TRACE)));                                                     \
  zxv_export("diagonal", zxv_bind(la_layout, zxv_number(LA_DIAGONAL)));      \
  zxv_export("diag", zxv_bind(la_layout, zxv_number(LA_DIAG)));                                           \
  zxv_export("diagflat", zxv_bind(la_layout, zxv_number(LA_FLAT)));                                           \
  zxv_export("tri", zxv_bind(la_layout, zxv_number(LA_TRI)));               \
  zxv_export("triu", zxv_bind(la_layout, zxv_number(LA_UPPER)));                                           \
  zxv_export("tril", zxv_bind(la_layout, zxv_number(LA_LOWER)));                                           \
  zxv_export("vander", zxv_bind(la_layout, zxv_number(LA_VANDER)));                     \
  zxv_export("tensordot", zxv_bind(la_product_op, zxv_number(LA_TENSOR)));                                   \
  zxv_export("matmul", zxv_bind(la_product_op, zxv_number(LA_MM)));                                             \
  zxv_export("matrix_transpose", zxv_bind(la_layout, zxv_number(LA_TRANSPOSE)));                                                       \
  zxv_export("vecdot", zxv_bind(la_product_op, zxv_number(LA_VEC)));                              \
  zxv_export("linalg", la_namespace())
#endif
