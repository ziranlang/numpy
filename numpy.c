#include <zx.h>
#define NP_EXTEND_ARRAY
#include "py_numpy.h"

static Value np_dtype_name(Value v);
static Value np_typed_array(Value obj, Value dtype, int copy);

static zx_value np_array(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value obj = py_require_arg(args, n, 0, kw, "object");
  return np_typed_array(obj, py_arg(args, n, 1, kw, "dtype", zx_null()), zx_truth(ctx));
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
  return np_make(data, shape, np_dtype_name(dtype));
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

static zx_value np_reshape_top(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  return np_reshape_m(a, zxv_list(zxv_get(args, zxv_number(1))));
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

#include "numpy_ufunc.h"
#include "numpy_types.h"
#include "numpy_reduce.h"
#include "numpy_order.h"
#include "numpy_shape.h"
#include "numpy_join.h"
#include "numpy_index.h"
#include "numpy_methods.h"
#include "numpy_io.h"
#include "numpy_numeric.h"
#include "numpy_linalg.h"
#include "numpy_signal.h"
#include "numpy_poly.h"
#include "numpy_dates.h"
#include "numpy_options.h"

static void zx_module_init(void) {
  np_init_options();
  NP_IO_EXPORTS();
  zxv_export("poly", zxv_bind(np_polynomial, zx("poly")), "(...args: any[]) => any");
  zxv_export("poly1d", zxv_bind(np_polynomial, zx("poly1d")),
             "(...args: any[]) => any");
  zxv_export("polyadd", zxv_bind(np_polynomial, zx("polyadd")),
             "(...args: any[]) => any");
  zxv_export("polyder", zxv_bind(np_polynomial, zx("polyder")),
             "(...args: any[]) => any");
  zxv_export("polydiv", zxv_bind(np_polynomial, zx("polydiv")),
             "(...args: any[]) => any");
  zxv_export("polyfit", zxv_bind(np_polynomial, zx("polyfit")),
             "(...args: any[]) => any");
  zxv_export("polyint", zxv_bind(np_polynomial, zx("polyint")),
             "(...args: any[]) => any");
  zxv_export("polymul", zxv_bind(np_polynomial, zx("polymul")),
             "(...args: any[]) => any");
  zxv_export("polysub", zxv_bind(np_polynomial, zx("polysub")),
             "(...args: any[]) => any");
  zxv_export("polyval", zxv_bind(np_polynomial, zx("polyval")),
             "(...args: any[]) => any");
  zxv_export("roots", zxv_bind(np_polynomial, zx("roots")), "(...args: any[]) => any");
  zxv_export("polynomial", np_poly_namespace(), "any");
  zxv_export("datetime64", zxv_bind(np_dates, zx("datetime64")),
             "(...args: any[]) => any");
  zxv_export("timedelta64", zxv_bind(np_dates, zx("timedelta64")),
             "(...args: any[]) => any");
  zxv_export("datetime_data", zxv_bind(np_dates, zx("datetime_data")),
             "(...args: any[]) => any");
  zxv_export("datetime_as_string", zxv_bind(np_dates, zx("datetime_as_string")),
             "(...args: any[]) => any");
  zxv_export("isnat", zxv_bind(np_dates, zx("isnat")), "(...args: any[]) => any");
  zxv_export("busdaycalendar", zxv_bind(np_dates, zx("busdaycalendar")),
             "(...args: any[]) => any");
  zxv_export("is_busday", zxv_bind(np_dates, zx("is_busday")),
             "(...args: any[]) => any");
  zxv_export("busday_offset", zxv_bind(np_dates, zx("busday_offset")),
             "(...args: any[]) => any");
  zxv_export("busday_count", zxv_bind(np_dates, zx("busday_count")),
             "(...args: any[]) => any");
  zxv_export("get_printoptions", zxv_bind(np_options, zx("get_printoptions")),
             "(...args: any[]) => any");
  zxv_export("set_printoptions", zxv_bind(np_options, zx("set_printoptions")),
             "(...args: any[]) => any");
  zxv_export("printoptions", zxv_bind(np_options, zx("printoptions")),
             "(...args: any[]) => any");
  zxv_export("geterr", zxv_bind(np_options, zx("geterr")), "(...args: any[]) => any");
  zxv_export("seterr", zxv_bind(np_options, zx("seterr")), "(...args: any[]) => any");
  zxv_export("errstate", zxv_bind(np_options, zx("errstate")),
             "(...args: any[]) => any");
  zxv_export("geterrcall", zxv_bind(np_options, zx("geterrcall")),
             "(...args: any[]) => any");
  zxv_export("seterrcall", zxv_bind(np_options, zx("seterrcall")),
             "(...args: any[]) => any");
  zxv_export("getbufsize", zxv_bind(np_options, zx("getbufsize")),
             "(...args: any[]) => any");
  zxv_export("setbufsize", zxv_bind(np_options, zx("setbufsize")),
             "(...args: any[]) => any");
  zxv_export("format_float_positional",
             zxv_bind(np_format, zx("format_float_positional")),
             "(...args: any[]) => any");
  zxv_export("format_float_scientific",
             zxv_bind(np_format, zx("format_float_scientific")),
             "(...args: any[]) => any");
  zxv_export("base_repr", zxv_bind(np_format, zx("base_repr")),
             "(...args: any[]) => any");
  zxv_export("binary_repr", zxv_bind(np_format, zx("binary_repr")),
             "(...args: any[]) => any");
  zxv_export("array2string", zxv_bind(np_format, zx("array2string")),
             "(...args: any[]) => any");
  zxv_export("array_repr", zxv_bind(np_format, zx("array_repr")),
             "(...args: any[]) => any");
  zxv_export("array_str", zxv_bind(np_format, zx("array_str")),
             "(...args: any[]) => any");

  np_constructors = zx_object();
  zxv_export("sqrt", zxv_bind(np_elementwise, zx(NP_SQRT)), "(x: any) => any");
  zxv_export("exp", zxv_bind(np_elementwise, zx(NP_EXP)), "(x: any) => any");
  zxv_export("log", zxv_bind(np_elementwise, zx(NP_LOG)), "(x: any) => any");
  zxv_export("sin", zxv_bind(np_elementwise, zx(NP_SIN)), "(x: any) => any");
  zxv_export("cos", zxv_bind(np_elementwise, zx(NP_COS)), "(x: any) => any");
  zxv_export("tan", zxv_bind(np_elementwise, zx(NP_TAN)), "(x: any) => any");
  zxv_export("sinh", zxv_bind(np_elementwise, zx(NP_SINH)), "(x: any) => any");
  zxv_export("cosh", zxv_bind(np_elementwise, zx(NP_COSH)), "(x: any) => any");
  zxv_export("tanh", zxv_bind(np_elementwise, zx(NP_TANH)), "(x: any) => any");
  zxv_export("fabs", zxv_bind(np_elementwise, zx(NP_FABS)), "(x: any) => any");
  zxv_export("floor", zxv_bind(np_elementwise, zx(NP_FLOOR)), "(x: any) => any");
  zxv_export("ceil", zxv_bind(np_elementwise, zx(NP_CEIL)), "(x: any) => any");
  zxv_export("trunc", zxv_bind(np_elementwise, zx(NP_TRUNC)), "(x: any) => any");
  zxv_export("log2", zxv_bind(np_elementwise, zx(NP_LOG2)), "(x: any) => any");
  zxv_export("log10", zxv_bind(np_elementwise, zx(NP_LOG10)), "(x: any) => any");
  zxv_export("log1p", zxv_bind(np_elementwise, zx(NP_LOG1P)), "(x: any) => any");
  zxv_export("expm1", zxv_bind(np_elementwise, zx(NP_EXPM1)), "(x: any) => any");
  zxv_export("cbrt", zxv_bind(np_elementwise, zx(NP_CBRT)), "(x: any) => any");
  zxv_export("asin", zxv_bind(np_elementwise, zx(NP_ASIN)), "(x: any) => any");
  zxv_export("arcsin", zxv_bind(np_elementwise, zx(NP_ARCSIN)), "(x: any) => any");
  zxv_export("acos", zxv_bind(np_elementwise, zx(NP_ACOS)), "(x: any) => any");
  zxv_export("arccos", zxv_bind(np_elementwise, zx(NP_ARCCOS)), "(x: any) => any");
  zxv_export("atan", zxv_bind(np_elementwise, zx(NP_ATAN)), "(x: any) => any");
  zxv_export("arctan", zxv_bind(np_elementwise, zx(NP_ARCTAN)), "(x: any) => any");
  zxv_export("asinh", zxv_bind(np_elementwise, zx(NP_ASINH)), "(x: any) => any");
  zxv_export("arcsinh", zxv_bind(np_elementwise, zx(NP_ARCSINH)), "(x: any) => any");
  zxv_export("acosh", zxv_bind(np_elementwise, zx(NP_ACOSH)), "(x: any) => any");
  zxv_export("arccosh", zxv_bind(np_elementwise, zx(NP_ARCCOSH)), "(x: any) => any");
  zxv_export("atanh", zxv_bind(np_elementwise, zx(NP_ATANH)), "(x: any) => any");
  zxv_export("arctanh", zxv_bind(np_elementwise, zx(NP_ARCTANH)), "(x: any) => any");
  zxv_export("abs", zxv_bind(np_elementwise, zx(NP_ABS)), "(x: any) => any");
  zxv_export("absolute", zxv_bind(np_elementwise, zx(NP_ABS)), "(x: any) => any");
  zxv_export("exp2", zxv_bind(np_elementwise, zx(NP_EXP2)), "(x: any) => any");
  zxv_export("square", zxv_bind(np_elementwise, zx(NP_SQUARE)), "(x: any) => any");
  zxv_export("negative", zxv_bind(np_elementwise, zx(NP_NEGATIVE)), "(x: any) => any");
  zxv_export("positive", zxv_bind(np_elementwise, zx(NP_POSITIVE)), "(x: any) => any");
  zxv_export("real", zxv_bind(np_elementwise, zx(NP_POSITIVE)), "(x: any) => any");
  zxv_export("real_if_close", zxv_bind(np_elementwise, zx(NP_POSITIVE)),
             "(x: any) => any");
  zxv_export("conj", zxv_bind(np_elementwise, zx(NP_POSITIVE)), "(x: any) => any");
  zxv_export("conjugate", zxv_bind(np_elementwise, zx(NP_POSITIVE)), "(x: any) => any");
  zxv_export("imag", zxv_bind(np_elementwise, zx(NP_IMAG)), "(x: any) => any");
  zxv_export("rad2deg", zxv_bind(np_elementwise, zx(NP_RAD2DEG)), "(x: any) => any");
  zxv_export("degrees", zxv_bind(np_elementwise, zx(NP_RAD2DEG)), "(x: any) => any");
  zxv_export("deg2rad", zxv_bind(np_elementwise, zx(NP_DEG2RAD)), "(x: any) => any");
  zxv_export("radians", zxv_bind(np_elementwise, zx(NP_DEG2RAD)), "(x: any) => any");
  zxv_export("rint", zxv_bind(np_elementwise, zx(NP_RINT)), "(x: any) => any");
  zxv_export("round", zxv_bind(np_elementwise, zx(NP_ROUND)),
             "(x: any, decimals?: number) => any");
  zxv_export("around", zxv_bind(np_elementwise, zx(NP_ROUND)),
             "(x: any, decimals?: number) => any");
  zxv_export("fix", zxv_bind(np_elementwise, zx(NP_FIX)), "(x: any) => any");
  zxv_export("sign", zxv_bind(np_elementwise, zx(NP_SIGN)), "(x: any) => any");
  zxv_export("sinc", zxv_bind(np_elementwise, zx(NP_SINC)), "(x: any) => any");
  zxv_export("spacing", zxv_bind(np_elementwise, zx(NP_SPACING)), "(x: any) => any");
  zxv_export("angle", zxv_bind(np_elementwise, zx(NP_ANGLE)), "(x: any) => any");
  zxv_export("reciprocal", zxv_bind(np_elementwise, zx(NP_RECIPROCAL)),
             "(x: any) => any");
  zxv_export("nan_to_num", zxv_bind(np_elementwise, zx(NP_NAN_TO_NUM)),
             "(x: any) => any");
  zxv_export("i0", zxv_bind(np_elementwise, zx(NP_I0)), "(x: any) => any");
  zxv_export("bitwise_invert", zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)),
             "(x: any) => any");
  zxv_export("bitwise_not", zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)),
             "(x: any) => any");
  zxv_export("invert", zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)),
             "(x: any) => any");
  zxv_export("bitwise_count", zxv_bind(np_elementwise, zx(NP_BITWISE_COUNT)),
             "(x: any) => any");
  zxv_export("isfinite", zxv_bind(np_elementwise, zx(NP_ISFINITE)), "(x: any) => any");
  zxv_export("isinf", zxv_bind(np_elementwise, zx(NP_ISINF)), "(x: any) => any");
  zxv_export("isnan", zxv_bind(np_elementwise, zx(NP_ISNAN)), "(x: any) => any");
  zxv_export("isneginf", zxv_bind(np_elementwise, zx(NP_ISNEGINF)), "(x: any) => any");
  zxv_export("isposinf", zxv_bind(np_elementwise, zx(NP_ISPOSINF)), "(x: any) => any");
  zxv_export("logical_not", zxv_bind(np_elementwise, zx(NP_LOGICAL_NOT)),
             "(x: any) => any");
  zxv_export("signbit", zxv_bind(np_elementwise, zx(NP_SIGNBIT)), "(x: any) => any");
  zxv_export("iscomplex", zxv_bind(np_elementwise, zx(NP_ISCOMPLEX)),
             "(x: any) => any");
  zxv_export("isreal", zxv_bind(np_elementwise, zx(NP_ISREAL)), "(x: any) => any");
  zxv_export("add", zxv_bind(np_elementwise, zx(NP_ADD)), "(x: any, y: any) => any");
  zxv_export("subtract", zxv_bind(np_elementwise, zx(NP_SUBTRACT)),
             "(x: any, y: any) => any");
  zxv_export("multiply", zxv_bind(np_elementwise, zx(NP_MULTIPLY)),
             "(x: any, y: any) => any");
  zxv_export("power", zxv_bind(np_elementwise, zx(NP_POWER)),
             "(x: any, y: any) => any");
  zxv_export("pow", zxv_bind(np_elementwise, zx(NP_POWER)), "(x: any, y: any) => any");
  zxv_export("float_power", zxv_bind(np_elementwise, zx(NP_POWER)),
             "(x: any, y: any) => any");
  zxv_export("divide", zxv_bind(np_elementwise, zx(NP_DIVIDE)),
             "(x: any, y: any) => any");
  zxv_export("true_divide", zxv_bind(np_elementwise, zx(NP_DIVIDE)),
             "(x: any, y: any) => any");
  zxv_export("floor_divide", zxv_bind(np_elementwise, zx(NP_FLOOR_DIVIDE)),
             "(x: any, y: any) => any");
  zxv_export("mod", zxv_bind(np_elementwise, zx(NP_MOD)), "(x: any, y: any) => any");
  zxv_export("remainder", zxv_bind(np_elementwise, zx(NP_MOD)),
             "(x: any, y: any) => any");
  zxv_export("fmod", zxv_bind(np_elementwise, zx(NP_FMOD)), "(x: any, y: any) => any");
  zxv_export("arctan2", zxv_bind(np_elementwise, zx(NP_ARCTAN2)),
             "(x: any, y: any) => any");
  zxv_export("atan2", zxv_bind(np_elementwise, zx(NP_ARCTAN2)),
             "(x: any, y: any) => any");
  zxv_export("copysign", zxv_bind(np_elementwise, zx(NP_COPYSIGN)),
             "(x: any, y: any) => any");
  zxv_export("hypot", zxv_bind(np_elementwise, zx(NP_HYPOT)),
             "(x: any, y: any) => any");
  zxv_export("minimum", zxv_bind(np_elementwise, zx(NP_MINIMUM)),
             "(x: any, y: any) => any");
  zxv_export("maximum", zxv_bind(np_elementwise, zx(NP_MAXIMUM)),
             "(x: any, y: any) => any");
  zxv_export("fmin", zxv_bind(np_elementwise, zx(NP_FMIN)), "(x: any, y: any) => any");
  zxv_export("fmax", zxv_bind(np_elementwise, zx(NP_FMAX)), "(x: any, y: any) => any");
  zxv_export("heaviside", zxv_bind(np_elementwise, zx(NP_HEAVISIDE)),
             "(x: any, y: any) => any");
  zxv_export("ldexp", zxv_bind(np_elementwise, zx(NP_LDEXP)),
             "(x: any, y: any) => any");
  zxv_export("nextafter", zxv_bind(np_elementwise, zx(NP_NEXTAFTER)),
             "(x: any, y: any) => any");
  zxv_export("logaddexp", zxv_bind(np_elementwise, zx(NP_LOGADDEXP)),
             "(x: any, y: any) => any");
  zxv_export("logaddexp2", zxv_bind(np_elementwise, zx(NP_LOGADDEXP2)),
             "(x: any, y: any) => any");
  zxv_export("gcd", zxv_bind(np_elementwise, zx(NP_GCD)), "(x: any, y: any) => any");
  zxv_export("lcm", zxv_bind(np_elementwise, zx(NP_LCM)), "(x: any, y: any) => any");
  zxv_export("bitwise_and", zxv_bind(np_elementwise, zx(NP_BITWISE_AND)),
             "(x: any, y: any) => any");
  zxv_export("bitwise_xor", zxv_bind(np_elementwise, zx(NP_BITWISE_XOR)),
             "(x: any, y: any) => any");
  zxv_export("bitwise_or", zxv_bind(np_elementwise, zx(NP_BITWISE_OR)),
             "(x: any, y: any) => any");
  zxv_export("left_shift", zxv_bind(np_elementwise, zx(NP_LEFT_SHIFT)),
             "(x: any, y: any) => any");
  zxv_export("bitwise_left_shift", zxv_bind(np_elementwise, zx(NP_LEFT_SHIFT)),
             "(x: any, y: any) => any");
  zxv_export("right_shift", zxv_bind(np_elementwise, zx(NP_RIGHT_SHIFT)),
             "(x: any, y: any) => any");
  zxv_export("bitwise_right_shift", zxv_bind(np_elementwise, zx(NP_RIGHT_SHIFT)),
             "(x: any, y: any) => any");
  zxv_export("less", zxv_bind(np_elementwise, zx(NP_LESS)), "(x: any, y: any) => any");
  zxv_export("less_equal", zxv_bind(np_elementwise, zx(NP_LESS_EQUAL)),
             "(x: any, y: any) => any");
  zxv_export("greater", zxv_bind(np_elementwise, zx(NP_GREATER)),
             "(x: any, y: any) => any");
  zxv_export("greater_equal", zxv_bind(np_elementwise, zx(NP_GREATER_EQUAL)),
             "(x: any, y: any) => any");
  zxv_export("equal", zxv_bind(np_elementwise, zx(NP_EQUAL)),
             "(x: any, y: any) => any");
  zxv_export("not_equal", zxv_bind(np_elementwise, zx(NP_NOT_EQUAL)),
             "(x: any, y: any) => any");
  zxv_export("logical_and", zxv_bind(np_elementwise, zx(NP_LOGICAL_AND)),
             "(x: any, y: any) => any");
  zxv_export("logical_or", zxv_bind(np_elementwise, zx(NP_LOGICAL_OR)),
             "(x: any, y: any) => any");
  zxv_export("logical_xor", zxv_bind(np_elementwise, zx(NP_LOGICAL_XOR)),
             "(x: any, y: any) => any");
  zxv_export("isclose", zxv_bind(np_elementwise, zx(NP_ISCLOSE)),
             "(x: any, y: any, rtol?: number, atol?: number) => any");
  zxv_export("modf", zxv_bind(np_pair, zx("modf")), "(...args: any[]) => any");
  zxv_export("frexp", zxv_bind(np_pair, zx("frexp")), "(...args: any[]) => any");
  zxv_export("divmod", zxv_bind(np_pair, zx("divmod")), "(...args: any[]) => any");
  zxv_export("bool", np_type_ctor("bool"), "(...args: any[]) => any");
  zxv_export("bool_", np_type_ctor("bool"), "(...args: any[]) => any");
  zxv_export("int8", np_type_ctor("int8"), "(...args: any[]) => any");
  zxv_export("byte", np_type_ctor("int8"), "(...args: any[]) => any");
  zxv_export("int16", np_type_ctor("int16"), "(...args: any[]) => any");
  zxv_export("short", np_type_ctor("int16"), "(...args: any[]) => any");
  zxv_export("int32", np_type_ctor("int32"), "(...args: any[]) => any");
  zxv_export("intc", np_type_ctor("int32"), "(...args: any[]) => any");
  zxv_export("int64", np_type_ctor("int64"), "(...args: any[]) => any");
  zxv_export("int_", np_type_ctor("int64"), "(...args: any[]) => any");
  zxv_export("long", np_type_ctor("int64"), "(...args: any[]) => any");
  zxv_export("longlong", np_type_ctor("int64"), "(...args: any[]) => any");
  zxv_export("intp", np_type_ctor("int64"), "(...args: any[]) => any");
  zxv_export("uint8", np_type_ctor("uint8"), "(...args: any[]) => any");
  zxv_export("ubyte", np_type_ctor("uint8"), "(...args: any[]) => any");
  zxv_export("uint16", np_type_ctor("uint16"), "(...args: any[]) => any");
  zxv_export("ushort", np_type_ctor("uint16"), "(...args: any[]) => any");
  zxv_export("uint32", np_type_ctor("uint32"), "(...args: any[]) => any");
  zxv_export("uintc", np_type_ctor("uint32"), "(...args: any[]) => any");
  zxv_export("uint64", np_type_ctor("uint64"), "(...args: any[]) => any");
  zxv_export("uint", np_type_ctor("uint64"), "(...args: any[]) => any");
  zxv_export("ulong", np_type_ctor("uint64"), "(...args: any[]) => any");
  zxv_export("ulonglong", np_type_ctor("uint64"), "(...args: any[]) => any");
  zxv_export("uintp", np_type_ctor("uint64"), "(...args: any[]) => any");
  zxv_export("float16", np_type_ctor("float16"), "(...args: any[]) => any");
  zxv_export("half", np_type_ctor("float16"), "(...args: any[]) => any");
  zxv_export("single", np_type_ctor("float32"), "(...args: any[]) => any");
  zxv_export("float32", np_type_ctor("float32"), "(...args: any[]) => any");
  zxv_export("double", np_type_ctor("float64"), "(...args: any[]) => any");
  zxv_export("float64", np_type_ctor("float64"), "(...args: any[]) => any");
  zxv_export("float128", np_type_ctor("float128"), "(...args: any[]) => any");
  zxv_export("longdouble", np_type_ctor("float128"), "(...args: any[]) => any");
  zxv_export("csingle", np_type_ctor("complex64"), "(...args: any[]) => any");
  zxv_export("complex64", np_type_ctor("complex64"), "(...args: any[]) => any");
  zxv_export("complex128", np_type_ctor("complex128"), "(...args: any[]) => any");
  zxv_export("cdouble", np_type_ctor("complex128"), "(...args: any[]) => any");
  zxv_export("complex256", np_type_ctor("complex256"), "(...args: any[]) => any");
  zxv_export("clongdouble", np_type_ctor("complex256"), "(...args: any[]) => any");
  zxv_export("object_", np_type_ctor("object"), "(...args: any[]) => any");
  zxv_export("bytes_", np_type_ctor("bytes"), "(...args: any[]) => any");
  zxv_export("str_", np_type_ctor("str"), "(...args: any[]) => any");
  zxv_export("void", np_type_ctor("void"), "(...args: any[]) => any");
  zxv_export("integer", np_type_ctor("integer"), "(...args: any[]) => any");
  zxv_export("unsignedinteger", np_type_ctor("unsignedinteger"),
             "(...args: any[]) => any");
  zxv_export("signedinteger", np_type_ctor("signedinteger"), "(...args: any[]) => any");
  zxv_export("inexact", np_type_ctor("inexact"), "(...args: any[]) => any");
  zxv_export("floating", np_type_ctor("floating"), "(...args: any[]) => any");
  zxv_export("complexfloating", np_type_ctor("complexfloating"),
             "(...args: any[]) => any");
  zxv_export("flexible", np_type_ctor("flexible"), "(...args: any[]) => any");
  zxv_export("character", np_type_ctor("character"), "(...args: any[]) => any");
  zxv_export("generic", np_type_ctor("generic"), "(...args: any[]) => any");
  zxv_export("number", np_type_ctor("number"), "(...args: any[]) => any");
  zxv_export("dtype", zxv_bind(np_type_query, zx("dtype")), "(...args: any[]) => any");
  zxv_export("issubdtype", zxv_bind(np_type_query, zx("issubdtype")),
             "(...args: any[]) => any");
  zxv_export("isdtype", zxv_bind(np_type_query, zx("isdtype")),
             "(...args: any[]) => any");
  zxv_export("iinfo", zxv_bind(np_type_query, zx("iinfo")), "(...args: any[]) => any");
  zxv_export("finfo", zxv_bind(np_type_query, zx("finfo")), "(...args: any[]) => any");
  zxv_export("can_cast", zxv_bind(np_type_query, zx("can_cast")),
             "(...args: any[]) => any");
  zxv_export("promote_types", zxv_bind(np_type_query, zx("promote_types")),
             "(...args: any[]) => any");
  zxv_export("result_type", zxv_bind(np_type_query, zx("result_type")),
             "(...args: any[]) => any");
  zxv_export("common_type", zxv_bind(np_type_query, zx("common_type")),
             "(...args: any[]) => any");
  zxv_export("min_scalar_type", zxv_bind(np_type_query, zx("min_scalar_type")),
             "(...args: any[]) => any");
  zxv_export("mintypecode", zxv_bind(np_type_query, zx("mintypecode")),
             "(...args: any[]) => any");
  zxv_export("typename", zxv_bind(np_type_query, zx("typename")),
             "(...args: any[]) => any");
  zxv_export("isscalar", zxv_bind(np_type_query, zx("isscalar")),
             "(...args: any[]) => any");
  zxv_export("iterable", zxv_bind(np_type_query, zx("iterable")),
             "(...args: any[]) => any");
  zxv_export("isrealobj", zxv_bind(np_type_query, zx("isrealobj")),
             "(...args: any[]) => any");
  zxv_export("iscomplexobj", zxv_bind(np_type_query, zx("iscomplexobj")),
             "(...args: any[]) => any");
  zxv_export("True_", zx_bool(1), "any");
  zxv_export("False_", zx_bool(0), "any");
  zxv_export("newaxis", zx_null(), "any");
  zxv_export("little_endian", zx_bool(1), "any");
  zxv_export("euler_gamma", zx(0.57721566490153286), "any");
  zxv_export("ScalarType", np_scalar_types(), "any");
  zxv_export("sctypeDict", np_type_map(), "any");
  zxv_export("typecodes", np_typecodes(), "any");
  zxv_export("astype", zxv_bind(np_array_query, zx("astype")),
             "(...args: any[]) => any");
  zxv_export("asanyarray", zxv_bind(np_array_query, zx("asanyarray")),
             "(...args: any[]) => any");
  zxv_export("asarray_chkfinite", zxv_bind(np_array_query, zx("asarray_chkfinite")),
             "(...args: any[]) => any");
  zxv_export("ascontiguousarray", zxv_bind(np_array_query, zx("ascontiguousarray")),
             "(...args: any[]) => any");
  zxv_export("asfortranarray", zxv_bind(np_array_query, zx("asfortranarray")),
             "(...args: any[]) => any");
  zxv_export("asmatrix", zxv_bind(np_array_query, zx("asmatrix")),
             "(...args: any[]) => any");
  zxv_export("matrix", zxv_bind(np_array_query, zx("matrix")),
             "(...args: any[]) => any");
  zxv_export("require", zxv_bind(np_array_query, zx("require")),
             "(...args: any[]) => any");
  zxv_export("isfortran", zxv_bind(np_array_query, zx("isfortran")),
             "(...args: any[]) => any");
  zxv_export("ndarray", zxv_bind(np_array_query, zx("ndarray")),
             "(...args: any[]) => any");
  zxv_export("shape", zxv_bind(np_array_query, zx("shape")), "(...args: any[]) => any");
  zxv_export("size", zxv_bind(np_array_query, zx("size")), "(...args: any[]) => any");
  zxv_export("ndim", zxv_bind(np_array_query, zx("ndim")), "(...args: any[]) => any");
  zxv_export("copy", zxv_bind(np_array_query, zx("copy")), "(...args: any[]) => any");
  zxv_export("zeros_like", zxv_bind(np_array_query, zx("zeros_like")),
             "(...args: any[]) => any");
  zxv_export("ones_like", zxv_bind(np_array_query, zx("ones_like")),
             "(...args: any[]) => any");
  zxv_export("empty_like", zxv_bind(np_array_query, zx("empty_like")),
             "(...args: any[]) => any");
  zxv_export("full_like", zxv_bind(np_array_query, zx("full_like")),
             "(...args: any[]) => any");
  zxv_export("all", zxv_bind(np_reduce_axis, zx("all")), "(...args: any[]) => any");
  zxv_export("any", zxv_bind(np_reduce_axis, zx("any")), "(...args: any[]) => any");
  zxv_export("argmax", zxv_bind(np_reduce_axis, zx("argmax")),
             "(...args: any[]) => any");
  zxv_export("argmin", zxv_bind(np_reduce_axis, zx("argmin")),
             "(...args: any[]) => any");
  zxv_export("max", zxv_bind(np_reduce_axis, zx("max")), "(...args: any[]) => any");
  zxv_export("amax", zxv_bind(np_reduce_axis, zx("amax")), "(...args: any[]) => any");
  zxv_export("min", zxv_bind(np_reduce_axis, zx("min")), "(...args: any[]) => any");
  zxv_export("amin", zxv_bind(np_reduce_axis, zx("amin")), "(...args: any[]) => any");
  zxv_export("mean", zxv_bind(np_reduce_axis, zx("mean")), "(...args: any[]) => any");
  zxv_export("sum", zxv_bind(np_reduce_axis, zx("sum")), "(...args: any[]) => any");
  zxv_export("prod", zxv_bind(np_reduce_axis, zx("prod")), "(...args: any[]) => any");
  zxv_export("std", zxv_bind(np_reduce_axis, zx("std")), "(...args: any[]) => any");
  zxv_export("var", zxv_bind(np_reduce_axis, zx("var")), "(...args: any[]) => any");
  zxv_export("ptp", zxv_bind(np_reduce_axis, zx("ptp")), "(...args: any[]) => any");
  zxv_export("count_nonzero", zxv_bind(np_reduce_axis, zx("count_nonzero")),
             "(...args: any[]) => any");
  zxv_export("average", zxv_bind(np_reduce_axis, zx("average")),
             "(...args: any[]) => any");
  zxv_export("median", zxv_bind(np_reduce_axis, zx("median")),
             "(...args: any[]) => any");
  zxv_export("percentile", zxv_bind(np_reduce_axis, zx("percentile")),
             "(...args: any[]) => any");
  zxv_export("quantile", zxv_bind(np_reduce_axis, zx("quantile")),
             "(...args: any[]) => any");
  zxv_export("nanargmax", zxv_bind(np_reduce_axis, zx("nanargmax")),
             "(...args: any[]) => any");
  zxv_export("nanargmin", zxv_bind(np_reduce_axis, zx("nanargmin")),
             "(...args: any[]) => any");
  zxv_export("nanmax", zxv_bind(np_reduce_axis, zx("nanmax")),
             "(...args: any[]) => any");
  zxv_export("nanmin", zxv_bind(np_reduce_axis, zx("nanmin")),
             "(...args: any[]) => any");
  zxv_export("nanmean", zxv_bind(np_reduce_axis, zx("nanmean")),
             "(...args: any[]) => any");
  zxv_export("nanprod", zxv_bind(np_reduce_axis, zx("nanprod")),
             "(...args: any[]) => any");
  zxv_export("nansum", zxv_bind(np_reduce_axis, zx("nansum")),
             "(...args: any[]) => any");
  zxv_export("nanstd", zxv_bind(np_reduce_axis, zx("nanstd")),
             "(...args: any[]) => any");
  zxv_export("nanvar", zxv_bind(np_reduce_axis, zx("nanvar")),
             "(...args: any[]) => any");
  zxv_export("nanmedian", zxv_bind(np_reduce_axis, zx("nanmedian")),
             "(...args: any[]) => any");
  zxv_export("nanpercentile", zxv_bind(np_reduce_axis, zx("nanpercentile")),
             "(...args: any[]) => any");
  zxv_export("nanquantile", zxv_bind(np_reduce_axis, zx("nanquantile")),
             "(...args: any[]) => any");
  zxv_export("cumsum", zxv_bind(np_reduce_axis, zx("cumsum")),
             "(...args: any[]) => any");
  zxv_export("cumprod", zxv_bind(np_reduce_axis, zx("cumprod")),
             "(...args: any[]) => any");
  zxv_export("cumulative_sum", zxv_bind(np_reduce_axis, zx("cumulative_sum")),
             "(...args: any[]) => any");
  zxv_export("cumulative_prod", zxv_bind(np_reduce_axis, zx("cumulative_prod")),
             "(...args: any[]) => any");
  zxv_export("nancumprod", zxv_bind(np_reduce_axis, zx("nancumprod")),
             "(...args: any[]) => any");
  zxv_export("nancumsum", zxv_bind(np_reduce_axis, zx("nancumsum")),
             "(...args: any[]) => any");
  zxv_export("sort", zxv_bind(np_ordering, zx("sort")), "(...args: any[]) => any");
  zxv_export("argsort", zxv_bind(np_ordering, zx("argsort")),
             "(...args: any[]) => any");
  zxv_export("lexsort", zxv_bind(np_ordering, zx("lexsort")),
             "(...args: any[]) => any");
  zxv_export("partition", zxv_bind(np_ordering, zx("partition")),
             "(...args: any[]) => any");
  zxv_export("argpartition", zxv_bind(np_ordering, zx("argpartition")),
             "(...args: any[]) => any");
  zxv_export("sort_complex", zxv_bind(np_ordering, zx("sort_complex")),
             "(...args: any[]) => any");
  zxv_export("searchsorted", zxv_bind(np_ordering, zx("searchsorted")),
             "(...args: any[]) => any");
  zxv_export("digitize", zxv_bind(np_ordering, zx("digitize")),
             "(...args: any[]) => any");
  zxv_export("unique", zxv_bind(np_ordering, zx("unique")), "(...args: any[]) => any");
  zxv_export("unique_all", zxv_bind(np_ordering, zx("unique_all")),
             "(...args: any[]) => any");
  zxv_export("unique_counts", zxv_bind(np_ordering, zx("unique_counts")),
             "(...args: any[]) => any");
  zxv_export("unique_values", zxv_bind(np_ordering, zx("unique_values")),
             "(...args: any[]) => any");
  zxv_export("unique_inverse", zxv_bind(np_ordering, zx("unique_inverse")),
             "(...args: any[]) => any");
  zxv_export("union1d", zxv_bind(np_ordering, zx("union1d")),
             "(...args: any[]) => any");
  zxv_export("setdiff1d", zxv_bind(np_ordering, zx("setdiff1d")),
             "(...args: any[]) => any");
  zxv_export("setxor1d", zxv_bind(np_ordering, zx("setxor1d")),
             "(...args: any[]) => any");
  zxv_export("intersect1d", zxv_bind(np_ordering, zx("intersect1d")),
             "(...args: any[]) => any");
  zxv_export("isin", zxv_bind(np_ordering, zx("isin")), "(...args: any[]) => any");
  zxv_export("in1d", zxv_bind(np_ordering, zx("in1d")), "(...args: any[]) => any");
  zxv_export("array_equal", zxv_bind(np_ordering, zx("array_equal")),
             "(...args: any[]) => any");
  zxv_export("array_equiv", zxv_bind(np_ordering, zx("array_equiv")),
             "(...args: any[]) => any");
  zxv_export("transpose", zxv_bind(np_layout, zx("transpose")),
             "(...args: any[]) => any");
  zxv_export("permute_dims", zxv_bind(np_layout, zx("permute_dims")),
             "(...args: any[]) => any");
  zxv_export("moveaxis", zxv_bind(np_layout, zx("moveaxis")),
             "(...args: any[]) => any");
  zxv_export("swapaxes", zxv_bind(np_layout, zx("swapaxes")),
             "(...args: any[]) => any");
  zxv_export("rollaxis", zxv_bind(np_layout, zx("rollaxis")),
             "(...args: any[]) => any");
  zxv_export("flip", zxv_bind(np_layout, zx("flip")), "(...args: any[]) => any");
  zxv_export("fliplr", zxv_bind(np_layout, zx("fliplr")), "(...args: any[]) => any");
  zxv_export("flipud", zxv_bind(np_layout, zx("flipud")), "(...args: any[]) => any");
  zxv_export("rot90", zxv_bind(np_layout, zx("rot90")), "(...args: any[]) => any");
  zxv_export("roll", zxv_bind(np_layout, zx("roll")), "(...args: any[]) => any");
  zxv_export("ravel", zxv_bind(np_layout, zx("ravel")), "(...args: any[]) => any");
  zxv_export("resize", zxv_bind(np_layout, zx("resize")), "(...args: any[]) => any");
  zxv_export("squeeze", zxv_bind(np_layout, zx("squeeze")), "(...args: any[]) => any");
  zxv_export("expand_dims", zxv_bind(np_layout, zx("expand_dims")),
             "(...args: any[]) => any");
  zxv_export("atleast_1d", zxv_bind(np_layout, zx("atleast_1d")),
             "(...args: any[]) => any");
  zxv_export("atleast_2d", zxv_bind(np_layout, zx("atleast_2d")),
             "(...args: any[]) => any");
  zxv_export("atleast_3d", zxv_bind(np_layout, zx("atleast_3d")),
             "(...args: any[]) => any");
  zxv_export("repeat", zxv_bind(np_layout, zx("repeat")), "(...args: any[]) => any");
  zxv_export("tile", zxv_bind(np_layout, zx("tile")), "(...args: any[]) => any");
  zxv_export("broadcast", zxv_bind(np_layout, zx("broadcast")),
             "(...args: any[]) => any");
  zxv_export("broadcast_to", zxv_bind(np_layout, zx("broadcast_to")),
             "(...args: any[]) => any");
  zxv_export("broadcast_shapes", zxv_bind(np_layout, zx("broadcast_shapes")),
             "(...args: any[]) => any");
  zxv_export("broadcast_arrays", zxv_bind(np_layout, zx("broadcast_arrays")),
             "(...args: any[]) => any");
  zxv_export("shares_memory", zxv_bind(np_layout, zx("shares_memory")),
             "(...args: any[]) => any");
  zxv_export("may_share_memory", zxv_bind(np_layout, zx("may_share_memory")),
             "(...args: any[]) => any");
  zxv_export("concat", zxv_bind(np_join_arrays, zx("concat")),
             "(...args: any[]) => any");
  zxv_export("concatenate", zxv_bind(np_join_arrays, zx("concatenate")),
             "(...args: any[]) => any");
  zxv_export("stack", zxv_bind(np_join_arrays, zx("stack")), "(...args: any[]) => any");
  zxv_export("append", zxv_bind(np_join_arrays, zx("append")),
             "(...args: any[]) => any");
  zxv_export("row_stack", zxv_bind(np_join_arrays, zx("row_stack")),
             "(...args: any[]) => any");
  zxv_export("column_stack", zxv_bind(np_join_arrays, zx("column_stack")),
             "(...args: any[]) => any");
  zxv_export("hstack", zxv_bind(np_join_arrays, zx("hstack")),
             "(...args: any[]) => any");
  zxv_export("vstack", zxv_bind(np_join_arrays, zx("vstack")),
             "(...args: any[]) => any");
  zxv_export("dstack", zxv_bind(np_join_arrays, zx("dstack")),
             "(...args: any[]) => any");
  zxv_export("split", zxv_bind(np_join_arrays, zx("split")), "(...args: any[]) => any");
  zxv_export("array_split", zxv_bind(np_join_arrays, zx("array_split")),
             "(...args: any[]) => any");
  zxv_export("hsplit", zxv_bind(np_join_arrays, zx("hsplit")),
             "(...args: any[]) => any");
  zxv_export("vsplit", zxv_bind(np_join_arrays, zx("vsplit")),
             "(...args: any[]) => any");
  zxv_export("dsplit", zxv_bind(np_join_arrays, zx("dsplit")),
             "(...args: any[]) => any");
  zxv_export("unstack", zxv_bind(np_join_arrays, zx("unstack")),
             "(...args: any[]) => any");
  zxv_export("block", zxv_bind(np_join_arrays, zx("block")), "(...args: any[]) => any");
  zxv_export("bmat", zxv_bind(np_join_arrays, zx("bmat")), "(...args: any[]) => any");
  zxv_export("take", zxv_bind(np_indexing, zx("take")), "(...args: any[]) => any");
  zxv_export("put", zxv_bind(np_indexing, zx("put")), "(...args: any[]) => any");
  zxv_export("take_along_axis", zxv_bind(np_indexing, zx("take_along_axis")),
             "(...args: any[]) => any");
  zxv_export("put_along_axis", zxv_bind(np_indexing, zx("put_along_axis")),
             "(...args: any[]) => any");
  zxv_export("copyto", zxv_bind(np_indexing, zx("copyto")), "(...args: any[]) => any");
  zxv_export("putmask", zxv_bind(np_indexing, zx("putmask")),
             "(...args: any[]) => any");
  zxv_export("place", zxv_bind(np_indexing, zx("place")), "(...args: any[]) => any");
  zxv_export("choose", zxv_bind(np_indexing, zx("choose")), "(...args: any[]) => any");
  zxv_export("compress", zxv_bind(np_indexing, zx("compress")),
             "(...args: any[]) => any");
  zxv_export("extract", zxv_bind(np_indexing, zx("extract")),
             "(...args: any[]) => any");
  zxv_export("select", zxv_bind(np_indexing, zx("select")), "(...args: any[]) => any");
  zxv_export("piecewise", zxv_bind(np_indexing, zx("piecewise")),
             "(...args: any[]) => any");
  zxv_export("nonzero", zxv_bind(np_indexing, zx("nonzero")),
             "(...args: any[]) => any");
  zxv_export("flatnonzero", zxv_bind(np_indexing, zx("flatnonzero")),
             "(...args: any[]) => any");
  zxv_export("argwhere", zxv_bind(np_indexing, zx("argwhere")),
             "(...args: any[]) => any");
  zxv_export("fill_diagonal", zxv_bind(np_indexing, zx("fill_diagonal")),
             "(...args: any[]) => any");
  zxv_export("diag_indices", zxv_bind(np_indexing, zx("diag_indices")),
             "(...args: any[]) => any");
  zxv_export("diag_indices_from", zxv_bind(np_indexing, zx("diag_indices_from")),
             "(...args: any[]) => any");
  zxv_export("tril_indices", zxv_bind(np_indexing, zx("tril_indices")),
             "(...args: any[]) => any");
  zxv_export("triu_indices", zxv_bind(np_indexing, zx("triu_indices")),
             "(...args: any[]) => any");
  zxv_export("tril_indices_from", zxv_bind(np_indexing, zx("tril_indices_from")),
             "(...args: any[]) => any");
  zxv_export("triu_indices_from", zxv_bind(np_indexing, zx("triu_indices_from")),
             "(...args: any[]) => any");
  zxv_export("mask_indices", zxv_bind(np_indexing, zx("mask_indices")),
             "(...args: any[]) => any");
  zxv_export("ravel_multi_index", zxv_bind(np_indexing, zx("ravel_multi_index")),
             "(...args: any[]) => any");
  zxv_export("unravel_index", zxv_bind(np_indexing, zx("unravel_index")),
             "(...args: any[]) => any");
  zxv_export("indices", zxv_bind(np_indexing, zx("indices")),
             "(...args: any[]) => any");
  zxv_export("ix_", zxv_bind(np_indexing, zx("ix_")), "(...args: any[]) => any");
  zxv_export("meshgrid", zxv_bind(np_indexing, zx("meshgrid")),
             "(...args: any[]) => any");
  zxv_export("insert", zxv_bind(np_indexing, zx("insert")), "(...args: any[]) => any");
  zxv_export("delete", zxv_bind(np_indexing, zx("delete")), "(...args: any[]) => any");
  zxv_export("trim_zeros", zxv_bind(np_indexing, zx("trim_zeros")),
             "(...args: any[]) => any");
  zxv_export("diff", zxv_bind(np_numeric, zx("diff")), "(...args: any[]) => any");
  zxv_export("ediff1d", zxv_bind(np_numeric, zx("ediff1d")), "(...args: any[]) => any");
  zxv_export("trapezoid", zxv_bind(np_numeric, zx("trapezoid")),
             "(...args: any[]) => any");
  zxv_export("trapz", zxv_bind(np_numeric, zx("trapz")), "(...args: any[]) => any");
  zxv_export("logspace", zxv_bind(np_numeric, zx("logspace")),
             "(...args: any[]) => any");
  zxv_export("geomspace", zxv_bind(np_numeric, zx("geomspace")),
             "(...args: any[]) => any");
  zxv_export("pad", zxv_bind(np_numeric, zx("pad")), "(...args: any[]) => any");
  zxv_export("packbits", zxv_bind(np_numeric, zx("packbits")),
             "(...args: any[]) => any");
  zxv_export("unpackbits", zxv_bind(np_numeric, zx("unpackbits")),
             "(...args: any[]) => any");
  zxv_export("bincount", zxv_bind(np_numeric, zx("bincount")),
             "(...args: any[]) => any");
  zxv_export("histogram", zxv_bind(np_numeric, zx("histogram")),
             "(...args: any[]) => any");
  zxv_export("histogram2d", zxv_bind(np_numeric, zx("histogram2d")),
             "(...args: any[]) => any");
  zxv_export("histogramdd", zxv_bind(np_numeric, zx("histogramdd")),
             "(...args: any[]) => any");
  zxv_export("histogram_bin_edges", zxv_bind(np_numeric, zx("histogram_bin_edges")),
             "(...args: any[]) => any");
  zxv_export("fromiter", zxv_bind(np_numeric, zx("fromiter")),
             "(...args: any[]) => any");
  zxv_export("frombuffer", zxv_bind(np_numeric, zx("frombuffer")),
             "(...args: any[]) => any");
  zxv_export("from_dlpack", zxv_bind(np_numeric, zx("from_dlpack")),
             "(...args: any[]) => any");
  zxv_export("fromstring", zxv_bind(np_numeric, zx("fromstring")),
             "(...args: any[]) => any");
  NP_LINALG_EXPORTS();
  zxv_export("bartlett", zxv_bind(np_signal, zx("bartlett")),
             "(...args: any[]) => any");
  zxv_export("blackman", zxv_bind(np_signal, zx("blackman")),
             "(...args: any[]) => any");
  zxv_export("hamming", zxv_bind(np_signal, zx("hamming")), "(...args: any[]) => any");
  zxv_export("hanning", zxv_bind(np_signal, zx("hanning")), "(...args: any[]) => any");
  zxv_export("kaiser", zxv_bind(np_signal, zx("kaiser")), "(...args: any[]) => any");
  zxv_export("convolve", zxv_bind(np_signal, zx("convolve")),
             "(...args: any[]) => any");
  zxv_export("correlate", zxv_bind(np_signal, zx("correlate")),
             "(...args: any[]) => any");
  zxv_export("cov", zxv_bind(np_signal, zx("cov")), "(...args: any[]) => any");
  zxv_export("corrcoef", zxv_bind(np_signal, zx("corrcoef")),
             "(...args: any[]) => any");
  zxv_export("interp", zxv_bind(np_signal, zx("interp")), "(...args: any[]) => any");
  zxv_export("unwrap", zxv_bind(np_signal, zx("unwrap")), "(...args: any[]) => any");
  zxv_export("gradient", zxv_bind(np_signal, zx("gradient")),
             "(...args: any[]) => any");
  zxv_export("fft", np_fft_namespace(), "any");

  zxv_export("pi", zxv_number(3.14159265358979323846), "number");
  zxv_export("e", zxv_number(2.71828182845904523536), "number");
  zxv_export("inf", zxv_number(INFINITY), "number");
  zxv_export("nan", zxv_number(NAN), "number");
  zxv_export("array", zxv_bind(np_array, zxv_boolean(1)),
             "(object: any, dtype?: any) => any");
  zxv_export("asarray", zxv_bind(np_array, zxv_undefined()),
             "(a: any, dtype?: any) => any");
  zxv_export("zeros", zxv_bind(np_fill_ctor, zxv_number(0)),
             "(shape: any, dtype?: any) => any");
  zxv_export("ones", zxv_bind(np_fill_ctor, zxv_number(1)),
             "(shape: any, dtype?: any) => any");
  zxv_export("empty", zxv_bind(np_fill_ctor, zxv_number(0)),
             "(shape: any, dtype?: any) => any");
  zxv_export("full", zxv_bind(np_fill_ctor, zxv_number(2)),
             "(shape: any, fill_value: number, dtype?: any) => any");
  zxv_export("arange", zxv_bind(np_arange, zxv_undefined()),
             "(start: number, stop?: number, step?: number) => any");
  zxv_export("linspace", zxv_bind(np_linspace, zxv_undefined()),
             "(start: number, stop: number, num?: number, endpoint?: boolean) => any");
  zxv_export("eye", zxv_bind(np_eye, zxv_undefined()),
             "(N: number, M?: number, k?: number) => any");
  zxv_export("identity", zxv_bind(np_eye, zxv_undefined()), "(n: number) => any");
  zxv_export("reshape", zxv_bind(np_reshape_top, zxv_undefined()),
             "(a: any, newshape: any) => any");
  zxv_export("clip", zxv_bind(np_clip, zxv_undefined()),
             "(a: any, a_min: any, a_max: any) => any");
  zxv_export("where", zxv_bind(np_where, zxv_undefined()),
             "(condition: any, x: any, y: any) => any");
  zxv_export("allclose", zxv_bind(np_allclose, zxv_undefined()),
             "(a: any, b: any, rtol?: number, atol?: number) => boolean");
}
