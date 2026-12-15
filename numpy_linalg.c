#include "py_numpy.h"

static void zx_module_init(void) {
  zxv_export("norm", zxv_bind(np_linalg_norm, zxv_undefined()),
             "(x: any, ord?: number) => number");
  zxv_export("det", zxv_bind(np_linalg_det, zxv_undefined()), "(a: any) => number");
  zxv_export("inv", zxv_bind(np_linalg_inv, zxv_undefined()), "(a: any) => any");
  zxv_export("solve", zxv_bind(np_linalg_solve, zxv_undefined()),
             "(a: any, b: any) => any");
}
