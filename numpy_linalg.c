#include "numpy_linalg.h"

static void zx_module_init(void) {
  zxv_export("norm", zxv_bind(la_norm, zxv_number(LA_NORM)),
             "(x: any, ord?: any, axis?: any, keepdims?: boolean) => number");
  zxv_export("det", zxv_bind(la_square, zxv_number(LA_DET)), "(a: any) => number");
  zxv_export("inv", zxv_bind(la_square, zxv_number(LA_INV)), "(a: any) => any");
  zxv_export("solve", zxv_bind(la_solve, zxv_number(0)), "(a: any, b: any) => any");
  zxv_export("LinAlgError", la_error_type(), "(...args: any[]) => any");
  zxv_export("cholesky", zxv_bind(la_square, zxv_number(LA_CHOL)),
             "(a: any, upper?: boolean) => any");
  zxv_export("cond", zxv_bind(la_spectral, zxv_number(LA_COND)),
             "(x: any, p?: any) => any");
  zxv_export("cross", zxv_bind(la_cross, zxv_number(1)),
             "(x1: any, x2: any, axis?: number) => any");
  zxv_export("diagonal", zxv_bind(la_layout, zxv_number(LA_LDIAGONAL)),
             "(x: any, offset?: number) => any");
  zxv_export("eig", zxv_bind(la_eigen, zxv_number(LA_EIG)), "(a: any) => any");
  zxv_export("eigh", zxv_bind(la_eigen, zxv_number(LA_EIGH)),
             "(a: any, UPLO?: string) => any");
  zxv_export("eigvals", zxv_bind(la_eigen, zxv_number(LA_VALS)), "(a: any) => any");
  zxv_export("eigvalsh", zxv_bind(la_eigen, zxv_number(LA_VALSH)),
             "(a: any, UPLO?: string) => any");
  zxv_export("lstsq", zxv_bind(la_spectral, zxv_number(LA_LSTSQ)),
             "(a: any, b: any, rcond?: number) => any");
  zxv_export("matrix_norm", zxv_bind(la_norm, zxv_number(LA_MNORM)),
             "(x: any, keepdims?: boolean, ord?: any) => any");
  zxv_export("matrix_power", zxv_bind(la_square, zxv_number(LA_POWER)),
             "(a: any, n: number) => any");
  zxv_export("matrix_rank", zxv_bind(la_spectral, zxv_number(LA_RANK)),
             "(A: any, tol?: number, hermitian?: boolean, rtol?: number) => any");
  zxv_export("multi_dot", zxv_bind(la_multi, zxv_number(0)),
             "(arrays: any, out?: any) => any");
  zxv_export("outer", zxv_bind(la_product_op, zxv_number(LA_STRICT_OUTER)),
             "(x1: any, x2: any) => any");
  zxv_export("pinv", zxv_bind(la_spectral, zxv_number(LA_PINV)),
             "(a: any, rcond?: number, hermitian?: boolean, rtol?: number) => any");
  zxv_export("qr", zxv_bind(la_qr, zxv_number(0)), "(a: any, mode?: string) => any");
  zxv_export("slogdet", zxv_bind(la_square, zxv_number(LA_SLOG)), "(a: any) => any");
  zxv_export("svd", zxv_bind(la_spectral, zxv_number(LA_SVD)),
             "(a: any, full_matrices?: boolean, compute_uv?: boolean, hermitian?: "
             "boolean) => any");
  zxv_export("svdvals", zxv_bind(la_spectral, zxv_number(LA_SVALS)), "(x: any) => any");
  zxv_export("tensordot", zxv_bind(la_product_op, zxv_number(LA_TENSOR)),
             "(x1: any, x2: any, axes?: any) => any");
  zxv_export("tensorinv", zxv_bind(la_tensor_solve, zxv_number(1)),
             "(a: any, ind?: number) => any");
  zxv_export("tensorsolve", zxv_bind(la_tensor_solve, zxv_number(0)),
             "(a: any, b: any, axes?: any) => any");
  zxv_export("trace", zxv_bind(la_layout, zxv_number(LA_LTRACE)),
             "(x: any, offset?: number, dtype?: any) => any");
  zxv_export("vector_norm", zxv_bind(la_norm, zxv_number(LA_VNORM)),
             "(x: any, axis?: any, keepdims?: boolean, ord?: number) => any");
  zxv_export("matmul", zxv_bind(la_product_op, zxv_number(LA_MM)),
             "(x1: any, x2: any) => any");
  zxv_export("matrix_transpose", zxv_bind(la_layout, zxv_number(LA_TRANSPOSE)),
             "(x: any) => any");
  zxv_export("vecdot", zxv_bind(la_product_op, zxv_number(LA_VEC)),
             "(x1: any, x2: any, axis?: number) => any");
}
