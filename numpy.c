#include "py_numpy.h"

static zx_value np_array(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value obj = py_require_arg(args, n, 0, kw, "object");
  zx_value dtype = py_arg(args, n, 1, kw, "dtype", zxv_string("float64"));
  zx_value shape = zxv_undefined();
  zx_value data = np_from_nested(obj, &shape);
  return np_make(data, shape, dtype);
}

static zx_value np_fill_ctor(zx_value mode_v, zx_value args) {
  int mode = (int)zxv_as_number(mode_v); /* 0=zeros, 1=ones, 2=full */
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value shape = np_parse_shape(py_require_arg(args, n, 0, kw, "shape"));
  double fill = mode == 0 ? 0.0
                : mode == 1
                    ? 1.0
                    : zxv_as_number(py_require_arg(args, n, 1, kw, "fill_value"));
  zx_value dtype =
      py_arg(args, n, mode == 2 ? 2 : 1, kw, "dtype", zxv_string("float64"));
  size_t total = np_shape_size(shape);
  zx_value data = zxv_array();
  for (size_t i = 0; i < total; i++) {
    zxv_set(data, zxv_number((double)i), zxv_number(fill));
  }
  return np_make(data, shape, dtype);
}

static zx_value np_arange(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  double start = 0.0, stop = 0.0, step = 1.0;
  if (n == 1) {
    stop = zxv_as_number(zxv_get(args, zxv_number(0)));
  } else {
    start = zxv_as_number(py_require_arg(args, n, 0, kw, "start"));
    stop = zxv_as_number(py_require_arg(args, n, 1, kw, "stop"));
    step = zxv_as_number(py_arg(args, n, 2, kw, "step", zxv_number(1.0)));
  }
  if (step == 0.0) {
    py_throw("ZeroDivisionError", "step cannot be zero");
  }
  zx_value data = zxv_array();
  size_t idx = 0;
  for (double x = start; step > 0 ? x < stop - 1e-12 : x > stop + 1e-12; x += step) {
    zxv_set(data, zxv_number((double)idx++), zxv_number(x));
  }
  return np_make(data, py_tuple_from_array(zxv_list(zxv_number((double)idx))),
                 zxv_string("float64"));
}

static zx_value np_linspace(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  double start = zxv_as_number(py_require_arg(args, n, 0, kw, "start"));
  double stop = zxv_as_number(py_require_arg(args, n, 1, kw, "stop"));
  int num = (int)zxv_as_number(py_arg(args, n, 2, kw, "num", zxv_number(50)));
  int endpoint = zxv_truth(py_arg(args, n, 3, kw, "endpoint", zxv_boolean(1)));
  if (num < 0) {
    py_throw("ValueError", "Number of samples must be non-negative");
  }
  zx_value data = zxv_array();
  if (num == 1) {
    zxv_set(data, zxv_number(0), zxv_number(start));
  } else if (num > 1) {
    double div = (double)(endpoint ? num - 1 : num);
    for (int i = 0; i < num; i++) {
      zxv_set(data, zxv_number((double)i),
              zxv_number(start + (stop - start) * ((double)i / div)));
    }
  }
  return np_make(data, py_tuple_from_array(zxv_list(zxv_number((double)num))),
                 zxv_string("float64"));
}

static zx_value np_eye(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t N = (size_t)zxv_as_number(py_require_arg(args, argc, 0, kw, "N"));
  zx_value mv = py_arg(args, argc, 1, kw, "M", zxv_null());
  size_t M = py_absent(mv) ? N : (size_t)zxv_as_number(mv);
  long long k = (long long)zxv_as_number(py_arg(args, argc, 2, kw, "k", zxv_number(0)));
  zx_value data = zxv_array();
  for (size_t r = 0; r < N; r++) {
    for (size_t c = 0; c < M; c++) {
      zxv_set(data, zxv_number((double)(r * M + c)),
              zxv_number(((long long)c - (long long)r == k) ? 1.0 : 0.0));
    }
  }
  return np_make(
      data, py_tuple_from_array(zxv_list(zxv_number((double)N), zxv_number((double)M))),
      zxv_string("float64"));
}

static zx_value np_diag(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  zx_value sh = zxv_get(a, zxv_string("shape"));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t nd = (size_t)zxv_length(sh);
  if (nd == 1) {
    size_t n = (size_t)zxv_as_number(zxv_get(sh, zxv_number(0)));
    zx_value out = zxv_array();
    for (size_t r = 0; r < n; r++) {
      for (size_t c = 0; c < n; c++) {
        zxv_set(out, zxv_number((double)(r * n + c)),
                r == c ? zxv_get(da, zxv_number((double)r)) : zxv_number(0.0));
      }
    }
    return np_make(
        out,
        py_tuple_from_array(zxv_list(zxv_number((double)n), zxv_number((double)n))),
        zxv_string("float64"));
  }
  size_t r = (size_t)zxv_as_number(zxv_get(sh, zxv_number(0)));
  size_t c = (size_t)zxv_as_number(zxv_get(sh, zxv_number(1)));
  size_t n = r < c ? r : c;
  zx_value out = zxv_array();
  for (size_t i = 0; i < n; i++) {
    zxv_set(out, zxv_number((double)i), zxv_get(da, zxv_number((double)(i * c + i))));
  }
  return np_make(out, py_tuple_from_array(zxv_list(zxv_number((double)n))),
                 zxv_string("float64"));
}

static zx_value np_ufunc(zx_value op_v, zx_value args) {
  int op = (int)zxv_as_number(op_v);
  /* 0=sqrt, 1=exp, 2=log, 3=sin, 4=cos, 5=abs, 6=floor, 7=ceil, 8=round */
  zx_value v = zxv_get(args, zxv_number(0));
  if (zxv_is_number(v)) {
    double x = zxv_as_number(v);
    double r = op == 0   ? sqrt(x)
               : op == 1 ? exp(x)
               : op == 2 ? log(x)
               : op == 3 ? sin(x)
               : op == 4 ? cos(x)
               : op == 5 ? fabs(x)
               : op == 6 ? floor(x)
               : op == 7 ? ceil(x)
                         : round(x);
    return zxv_number(r);
  }
  zx_value a = np_as_array(v);
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
    double r = op == 0   ? sqrt(x)
               : op == 1 ? exp(x)
               : op == 2 ? log(x)
               : op == 3 ? sin(x)
               : op == 4 ? cos(x)
               : op == 5 ? fabs(x)
               : op == 6 ? floor(x)
               : op == 7 ? ceil(x)
                         : round(x);
    zxv_set(out, zxv_number((double)i), zxv_number(r));
  }
  return np_make(out, zxv_get(a, zxv_string("shape")), zxv_string("float64"));
}

static zx_value np_top_bin(zx_value op_v, zx_value args) {
  zx_value a0 = zxv_get(args, zxv_number(0));
  zx_value a1 = zxv_get(args, zxv_number(1));
  int op = (int)zxv_as_number(op_v);
  if (zxv_is_number(a0) && zxv_is_number(a1)) {
    double x = zxv_as_number(a0), y = zxv_as_number(a1);
    double r = op == 0   ? x + y
               : op == 1 ? x - y
               : op == 2 ? x * y
               : op == 3 ? x / y
                         : pow(x, y);
    return zxv_number(r);
  }
  if (zxv_is_number(a0) && op != 4) {
    int flip = op == 1 ? 5 : op == 3 ? 6 : op;
    return np_binop(np_as_array(a1), a0, flip);
  }
  return np_binop(np_as_array(a0), a1, op);
}

static zx_value np_top_red(zx_value mode_v, zx_value args) {
  return np_reduce_m(mode_v, zxv_list(np_as_array(zxv_get(args, zxv_number(0)))));
}

static zx_value np_dot(zx_value ctx, zx_value args) {
  (void)ctx;
  return np_matmul_pair(zxv_get(args, zxv_number(0)), zxv_get(args, zxv_number(1)));
}

static zx_value np_reshape_top(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  return np_reshape_m(a, zxv_list(zxv_get(args, zxv_number(1))));
}

static zx_value np_transpose_top(zx_value ctx, zx_value args) {
  (void)ctx;
  return np_transpose_impl(np_as_array(zxv_get(args, zxv_number(0))), zxv_array());
}

static zx_value np_concatenate(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value seq = py_to_array(py_require_arg(args, n, 0, kw, "arrays"));
  zx_value out = zxv_array();
  size_t slen = (size_t)zxv_length(seq), oidx = 0;
  for (size_t i = 0; i < slen; i++) {
    zx_value a = np_as_array(zxv_get(seq, zxv_number((double)i)));
    zx_value da = zxv_get(a, zxv_string("_data"));
    for (size_t j = 0; j < (size_t)zxv_length(da); j++) {
      zxv_set(out, zxv_number((double)oidx++), zxv_get(da, zxv_number((double)j)));
    }
  }
  return np_make(out, py_tuple_from_array(zxv_list(zxv_number((double)oidx))),
                 zxv_string("float64"));
}

static zx_value np_clip(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  zx_value lo_v = zxv_get(args, zxv_number(1));
  zx_value hi_v = zxv_get(args, zxv_number(2));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
    if (!py_absent(lo_v) && x < zxv_as_number(lo_v)) {
      x = zxv_as_number(lo_v);
    }
    if (!py_absent(hi_v) && x > zxv_as_number(hi_v)) {
      x = zxv_as_number(hi_v);
    }
    zxv_set(out, zxv_number((double)i), zxv_number(x));
  }
  return np_make(out, zxv_get(a, zxv_string("shape")), zxv_string("float64"));
}

static zx_value np_where(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value cond = py_to_array(zxv_get(args, zxv_number(0)));
  zx_value x = np_as_array(zxv_get(args, zxv_number(1)));
  zx_value y = np_as_array(zxv_get(args, zxv_number(2)));
  zx_value dx = zxv_get(x, zxv_string("_data"));
  zx_value dy = zxv_get(y, zxv_string("_data"));
  size_t len = (size_t)zxv_length(cond);
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    zxv_set(out, zxv_number((double)i),
            zxv_truth(zxv_get(cond, zxv_number((double)i)))
                ? zxv_get(dx, zxv_number((double)i))
                : zxv_get(dy, zxv_number((double)i)));
  }
  return np_make(out, zxv_get(x, zxv_string("shape")), zxv_string("float64"));
}

static zx_value np_cumsum(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  zx_value out = zxv_array();
  double acc = 0.0;
  for (size_t i = 0; i < len; i++) {
    acc += zxv_as_number(zxv_get(da, zxv_number((double)i)));
    zxv_set(out, zxv_number((double)i), zxv_number(acc));
  }
  return np_make(out, py_tuple_from_array(zxv_list(zxv_number((double)len))),
                 zxv_string("float64"));
}

static int cmp_dbl(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static zx_value np_sort(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  double *buf = (double *)malloc((len ? len : 1) * sizeof(double));
  for (size_t i = 0; i < len; i++) {
    buf[i] = zxv_as_number(zxv_get(da, zxv_number((double)i)));
  }
  qsort(buf, len, sizeof(double), cmp_dbl);
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    zxv_set(out, zxv_number((double)i), zxv_number(buf[i]));
  }
  free(buf);
  return np_make(out, zxv_get(a, zxv_string("shape")), zxv_string("float64"));
}

static zx_value np_argsort(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  zx_value da = zxv_get(a, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    zxv_set(out, zxv_number((double)i), zxv_number((double)i));
  }
  for (size_t i = 1; i < len; i++) {
    double cur = zxv_as_number(zxv_get(out, zxv_number((double)i)));
    double cv = zxv_as_number(zxv_get(da, zxv_number(cur)));
    size_t j = i;
    while (j > 0) {
      double prev = zxv_as_number(zxv_get(out, zxv_number((double)(j - 1))));
      if (zxv_as_number(zxv_get(da, zxv_number(prev))) <= cv) {
        break;
      }
      zxv_set(out, zxv_number((double)j), zxv_number(prev));
      j--;
    }
    zxv_set(out, zxv_number((double)j), zxv_number(cur));
  }
  return np_make(out, zxv_get(a, zxv_string("shape")), zxv_string("int64"));
}

static zx_value np_unique(zx_value ctx, zx_value args) {
  zx_value sorted = np_sort(ctx, args);
  zx_value da = zxv_get(sorted, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da), oidx = 0;
  zx_value out = zxv_array();
  for (size_t i = 0; i < len; i++) {
    double v = zxv_as_number(zxv_get(da, zxv_number((double)i)));
    if (oidx == 0 || zxv_as_number(zxv_get(out, zxv_number((double)(oidx - 1)))) != v) {
      zxv_set(out, zxv_number((double)oidx++), zxv_number(v));
    }
  }
  return np_make(out, py_tuple_from_array(zxv_list(zxv_number((double)oidx))),
                 zxv_string("float64"));
}

static zx_value np_allclose(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value a = np_as_array(py_require_arg(args, n, 0, kw, "a"));
  zx_value b = np_as_array(py_require_arg(args, n, 1, kw, "b"));
  double rtol = zxv_as_number(py_arg(args, n, 2, kw, "rtol", zxv_number(1e-5)));
  double atol = zxv_as_number(py_arg(args, n, 3, kw, "atol", zxv_number(1e-8)));
  zx_value da = zxv_get(a, zxv_string("_data"));
  zx_value db = zxv_get(b, zxv_string("_data"));
  size_t len = (size_t)zxv_length(da);
  if (len != (size_t)zxv_length(db)) {
    return zxv_boolean(0);
  }
  for (size_t i = 0; i < len; i++) {
    double x = zxv_as_number(zxv_get(da, zxv_number((double)i)));
    double y = zxv_as_number(zxv_get(db, zxv_number((double)i)));
    if (fabs(x - y) > atol + rtol * fabs(y)) {
      return zxv_boolean(0);
    }
  }
  return zxv_boolean(1);
}

static void zx_module_init(void) {
  zxv_export("pi", zxv_number(3.14159265358979323846), "number");
  zxv_export("e", zxv_number(2.71828182845904523536), "number");
  zxv_export("inf", zxv_number(INFINITY), "number");
  zxv_export("nan", zxv_number(NAN), "number");
  zxv_export("array", zxv_bind(np_array, zxv_undefined()),
             "(object: any, dtype?: string) => any");
  zxv_export("asarray", zxv_bind(np_array, zxv_undefined()),
             "(a: any, dtype?: string) => any");
  zxv_export("zeros", zxv_bind(np_fill_ctor, zxv_number(0)),
             "(shape: any, dtype?: string) => any");
  zxv_export("ones", zxv_bind(np_fill_ctor, zxv_number(1)),
             "(shape: any, dtype?: string) => any");
  zxv_export("empty", zxv_bind(np_fill_ctor, zxv_number(0)),
             "(shape: any, dtype?: string) => any");
  zxv_export("full", zxv_bind(np_fill_ctor, zxv_number(2)),
             "(shape: any, fill_value: number, dtype?: string) => any");
  zxv_export("arange", zxv_bind(np_arange, zxv_undefined()),
             "(start: number, stop?: number, step?: number) => any");
  zxv_export("linspace", zxv_bind(np_linspace, zxv_undefined()),
             "(start: number, stop: number, num?: number, endpoint?: boolean) => any");
  zxv_export("eye", zxv_bind(np_eye, zxv_undefined()),
             "(N: number, M?: number, k?: number) => any");
  zxv_export("identity", zxv_bind(np_eye, zxv_undefined()), "(n: number) => any");
  zxv_export("diag", zxv_bind(np_diag, zxv_undefined()), "(v: any) => any");
  zxv_export("reshape", zxv_bind(np_reshape_top, zxv_undefined()),
             "(a: any, newshape: any) => any");
  zxv_export("transpose", zxv_bind(np_transpose_top, zxv_undefined()),
             "(a: any) => any");
  zxv_export("concatenate", zxv_bind(np_concatenate, zxv_undefined()),
             "(arrays: any[]) => any");
  zxv_export("clip", zxv_bind(np_clip, zxv_undefined()),
             "(a: any, a_min: any, a_max: any) => any");
  zxv_export("where", zxv_bind(np_where, zxv_undefined()),
             "(condition: any, x: any, y: any) => any");
  zxv_export("dot", zxv_bind(np_dot, zxv_undefined()), "(a: any, b: any) => any");
  zxv_export("matmul", zxv_bind(np_dot, zxv_undefined()), "(x1: any, x2: any) => any");
  zxv_export("sum", zxv_bind(np_top_red, zxv_number(0)), "(a: any) => number");
  zxv_export("mean", zxv_bind(np_top_red, zxv_number(1)), "(a: any) => number");
  zxv_export("min", zxv_bind(np_top_red, zxv_number(2)), "(a: any) => number");
  zxv_export("max", zxv_bind(np_top_red, zxv_number(3)), "(a: any) => number");
  zxv_export("argmin", zxv_bind(np_top_red, zxv_number(4)), "(a: any) => number");
  zxv_export("argmax", zxv_bind(np_top_red, zxv_number(5)), "(a: any) => number");
  zxv_export("prod", zxv_bind(np_top_red, zxv_number(6)), "(a: any) => number");
  zxv_export("std", zxv_bind(np_top_red, zxv_number(7)), "(a: any) => number");
  zxv_export("var", zxv_bind(np_top_red, zxv_number(8)), "(a: any) => number");
  zxv_export("cumsum", zxv_bind(np_cumsum, zxv_undefined()), "(a: any) => any");
  zxv_export("sort", zxv_bind(np_sort, zxv_undefined()), "(a: any) => any");
  zxv_export("argsort", zxv_bind(np_argsort, zxv_undefined()), "(a: any) => any");
  zxv_export("unique", zxv_bind(np_unique, zxv_undefined()), "(ar: any) => any");
  zxv_export("allclose", zxv_bind(np_allclose, zxv_undefined()),
             "(a: any, b: any, rtol?: number, atol?: number) => boolean");
  zxv_export("add", zxv_bind(np_top_bin, zxv_number(0)), "(x1: any, x2: any) => any");
  zxv_export("subtract", zxv_bind(np_top_bin, zxv_number(1)),
             "(x1: any, x2: any) => any");
  zxv_export("multiply", zxv_bind(np_top_bin, zxv_number(2)),
             "(x1: any, x2: any) => any");
  zxv_export("divide", zxv_bind(np_top_bin, zxv_number(3)),
             "(x1: any, x2: any) => any");
  zxv_export("power", zxv_bind(np_top_bin, zxv_number(4)), "(x1: any, x2: any) => any");
  zxv_export("sqrt", zxv_bind(np_ufunc, zxv_number(0)), "(x: any) => any");
  zxv_export("exp", zxv_bind(np_ufunc, zxv_number(1)), "(x: any) => any");
  zxv_export("log", zxv_bind(np_ufunc, zxv_number(2)), "(x: any) => any");
  zxv_export("sin", zxv_bind(np_ufunc, zxv_number(3)), "(x: any) => any");
  zxv_export("cos", zxv_bind(np_ufunc, zxv_number(4)), "(x: any) => any");
  zxv_export("abs", zxv_bind(np_ufunc, zxv_number(5)), "(x: any) => any");
  zxv_export("fabs", zxv_bind(np_ufunc, zxv_number(5)), "(x: any) => any");
  zxv_export("floor", zxv_bind(np_ufunc, zxv_number(6)), "(x: any) => any");
  zxv_export("ceil", zxv_bind(np_ufunc, zxv_number(7)), "(x: any) => any");
  zxv_export("round", zxv_bind(np_ufunc, zxv_number(8)), "(x: any) => any");
  zxv_export("linalg", np_linalg_namespace(), "any");
}
