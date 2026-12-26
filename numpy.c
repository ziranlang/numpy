#include <zx.h>
#include "py_numpy.h"

static Value np_cast_one(Value name, Value x);
static Value np_flat_property(Value parent, Value args);

static Value np_array_query(Value op, Value args);
static Value np_fill_ctor(Value mode, Value args);
static Value np_clip(Value method, Value args);
static Value np_reduce_axis(Value op, Value args);
static Value np_elementwise(Value mode, Value args);
static Value np_indexing(Value op, Value args);
static Value np_layout(Value op, Value args);
static Value np_pair_type(Value a, Value b);
static Value np_leaf_type(Value value);
static Value np_scalar_text(Value value, Value name);
static Value np_shape_tuple(Value shape);
static Value np_complex_value(double complex z);
static double complex np_complex(Value value);
static Value np_operand(Value x);
static Value np_settled(Value a);
static int np_is_view(Value a);
static Value np_print_options;
static Value np_array_type(void);
static void np_writeable(Value a);

#include "numpy_ufunc.h"
#include "numpy_types.h"
#include "numpy_reduce_base.h"
#include "numpy_view.h"
#include "numpy_elementwise.h"
#include "numpy_shape.h"
#include "numpy_reduce.h"
#include "numpy_order.h"
#include "numpy_join.h"
#include "numpy_index.h"
#include "numpy_methods.h"
#include "numpy_io.h"
#include "numpy_numeric.h"
#include "numpy_linalg.h"
#include "numpy_signal.h"
#include "numpy_poly.h"
#include "numpy_dates.h"
#include "numpy_text.h"
#include "numpy_options.h"
#include "numpy_callable.h"
#include "numpy_operators.h"
#include "numpy_scalars.h"
#include "numpy_ufunc_methods.h"

static Value np_matrix_member(Value ctx, Value args) {
  (void)args;
  Value a = zx_get(ctx, 0), shape = np_dims(a);
  switch ((int)zx_number(zx_get(ctx, 1))) {
  case 0:
    return np_reshape_m(a, zx_list(shape));
  case 1:
    return np_layout(zx("ravel"), zx_list(a));
  case 2:
    return np_layout(zx("transpose"), zx_list(zx_method(a, "conjugate")));
  case 3:
    return np_dim(shape, 0) == np_dim(shape, 1) ? la_square(zx(LA_INV), zx_list(a))
                                                : la_spectral(zx(LA_PINV), zx_list(a));
  default:
    return np_layout(zx("transpose"), zx_list(a));
  }
}

static zx_value np_array(zx_value ctx, zx_value args) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value obj = py_require_arg(args, n, 0, kw, "object");
  zx_value copy_v = py_arg(args, n, 2, kw, "copy", zxv_undefined());
  /* Lua nil crosses the value boundary as undefined. Positional arity
   * still distinguishes an explicit third argument from an omitted copy. */
  if (zxv_equal(copy_v, zxv_undefined()) && zxv_length(args) == 3 && py_absent(kw)) {
    copy_v = zxv_null();
  }
  /* null must be checked before py_absent: None is an explicit reuse
   * request, not the array default. */
  int copy_mode = zxv_equal(copy_v, zxv_null()) ? 0
                  : py_absent(copy_v)           ? (zxv_truth(ctx) ? 2 : 0)
                  : zxv_truth(copy_v)           ? 2
                                                : 1;
  return np_typed_array(obj, py_arg(args, n, 1, kw, "dtype", zx_null()), copy_mode);
}

static zx_value np_fill_ctor(zx_value mode_v, zx_value args) {
  int mode = (int)zxv_as_number(mode_v); /* 0=zeros, 1=ones, 2=full */
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value shape = np_parse_shape(py_require_arg(args, n, 0, kw, "shape")),
           fill = mode == 2 ? py_require_arg(args, n, 1, kw, "fill_value") : zx(mode),
           dtype = py_arg(args, n, mode == 2 ? 2 : 1, kw, "dtype", zx_null());
  if (py_absent(dtype)) {
    dtype = mode == 2 ? np_nested_type(fill, zx_null()) : zx("float64");
  }
  if (np_rec_spec(dtype)) {
    Value records = np_rec_ctor(zx("recarray"), zx_list(shape, dtype));
    if (mode != 0) {
      zx_method(records, "fill", fill);
    }
    return records;
  }
  zx_value name = np_dtype_name(dtype), data = zxv_array();
  size_t total = np_shape_size(shape);
  if (np_kind(name) == 'U' && mode == 0) {
    fill = zx("");
  }
  if (np_is_array(fill) || zxv_is_array(fill)) {
    return np_array_query(zx("copy"),
                          zx_list(np_bcast_to(np_typed_array(fill, name, 0), shape)));
  }
  fill = np_cast_one(name, np_plain(fill));
  for (size_t i = 0; i < total; i++) {
    zxv_append(data, fill);
  }
  return np_make(data, shape, name);
}

static void np_arange_bound_throw(double v, const char *canon) {
  if (v >= 9223372036854775808.0 || v < -9223372036854775808.0) {
    py_throw("OverflowError", "Python int too large to convert to C long");
  }
  char buf[160];
  snprintf(buf, sizeof(buf), "Python integer %.0f out of bounds for %s", v, canon);
  py_throw("OverflowError", buf);
}

/* Canonical integer dtype ranges for the arange start/step bound checks.
 * Upstream casts the start scalar strictly, weak-casts the step on the
 * first in-loop addition (so step only raises once at least two values
 * exist), and wraps later additions in dtype arithmetic. */
static int np_int_bounds(Value name, double *lo, double *hi, const char **canon) {
  if (zx_equal(name, "int8") || zx_equal(name, "byte")) {
    *lo = -128.0;
    *hi = 127.0;
    *canon = "int8";
  } else if (zx_equal(name, "int16") || zx_equal(name, "short")) {
    *lo = -32768.0;
    *hi = 32767.0;
    *canon = "int16";
  } else if (zx_equal(name, "int32") || zx_equal(name, "intc")) {
    *lo = -2147483648.0;
    *hi = 2147483647.0;
    *canon = "int32";
  } else if (zx_equal(name, "int64") || zx_equal(name, "int_") ||
             zx_equal(name, "intp") || zx_equal(name, "long") ||
             zx_equal(name, "longlong")) {
    *lo = -9223372036854775808.0;
    *hi = 9223372036854775808.0;
    *canon = "int64";
  } else if (zx_equal(name, "uint8") || zx_equal(name, "ubyte")) {
    *lo = 0.0;
    *hi = 255.0;
    *canon = "uint8";
  } else if (zx_equal(name, "uint16") || zx_equal(name, "ushort")) {
    *lo = 0.0;
    *hi = 65535.0;
    *canon = "uint16";
  } else if (zx_equal(name, "uint32") || zx_equal(name, "uintc")) {
    *lo = 0.0;
    *hi = 4294967295.0;
    *canon = "uint32";
  } else if (zx_equal(name, "uint64") || zx_equal(name, "uint_") ||
             zx_equal(name, "uintp") || zx_equal(name, "ulong") ||
             zx_equal(name, "ulonglong")) {
    *lo = 0.0;
    *hi = 18446744073709551616.0;
    *canon = "uint64";
  } else {
    return 0;
  }
  return 1;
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
  zx_value dtype_v = py_arg(args, n, 3, kw, "dtype", zx_null());
  if (!isfinite(start) || !isfinite(stop) || !isfinite(step)) {
    py_throw("ValueError", "arange: cannot compute length");
  }
  int integral = floor(start) == start && floor(stop) == stop && floor(step) == step;
  for (size_t i = 0; i < 3; i++) {
    integral = integral && !(i < n && py_is_float(zx_get(args, (int)i)));
  }
  double c;
  if (integral) {
    double diff = step > 0 ? stop - start : start - stop;
    double mag = fabs(step);
    c = floor(diff / mag) + (fmod(diff, mag) > 0 ? 1 : 0);
  } else {
    c = ceil((stop - start) / step);
  }
  /* Bound before the size_t cast: a huge finite count must not risk an
   * out-of-range conversion; clamp negatives and NaN to an empty range. */
  if (!(c >= 0)) {
    c = 0;
  }
  if (c > 2147483647) {
    py_throw("ValueError", "Maximum allowed size exceeded");
  }
  size_t count = (size_t)c;
  zx_value name = py_absent(dtype_v) ? zxv_string(integral ? "int64" : "float64")
                                     : np_dtype_name(dtype_v);
  double blo = 0.0, bhi = 0.0;
  const char *canon = "";
  if (!py_absent(dtype_v) && np_int_bounds(name, &blo, &bhi, &canon)) {
    if (start < blo || start > bhi) {
      np_arange_bound_throw(start, canon);
    }
    if (count >= 2 && (step < blo || step > bhi)) {
      np_arange_bound_throw(step, canon);
    }
  }
  zx_value data = zxv_array();
  /* NumPy takes the step between the first two values that it stores. */
  double delta = start + step - start;
  for (size_t i = 0; i < count; i++) {
    zxv_append(data, zxv_number(start + (double)i * delta));
  }
  if (!py_absent(dtype_v)) {
    for (size_t i = 0; i < count; i++) {
      zxv_set(data, zxv_number((double)i),
              np_cast_one(name, zxv_get(data, zxv_number((double)i))));
    }
  }
  return np_make(data, py_tuple_from_array(zxv_list(zxv_number((double)count))), name);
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
    double div = (double)(endpoint ? num - 1 : num), step = (stop - start) / div;
    for (int i = 0; i < num; i++) {
      zxv_set(data, zxv_number((double)i),
              zxv_number(endpoint && i == num - 1 ? stop
                         : step != 0              ? i * step + start
                                                  : i / div * (stop - start) + start));
    }
  }
  zx_value out = np_vector(data), dtype = py_arg(args, n, 5, kw, "dtype", zx_null());
  if (!py_absent(dtype)) {
    out = np_typed_array(out, dtype, 0);
  }
  if (!zx_truth(py_arg(args, n, 4, kw, "retstep", zx_bool(0)))) {
    return out;
  }
  int parts = endpoint ? num - 1 : num;
  return py_tuple_from_array(
      zx_list(out, np_scalar(zx("float64"), zx(parts ? (stop - start) / parts : NAN))));
}

static zx_value np_eye(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  size_t N = (size_t)zxv_as_number(py_require_arg(args, argc, 0, kw, "N"));
  zx_value mv = py_arg(args, argc, 1, kw, "M", zxv_null());
  size_t M = py_absent(mv) ? N : (size_t)zxv_as_number(mv);
  long long k = (long long)zxv_as_number(py_arg(args, argc, 2, kw, "k", zxv_number(0)));
  zx_value data = zxv_array(),
           name = np_dtype_name(py_arg(args, argc, 3, kw, "dtype", zx_null())),
           one = np_cast_one(name, zx(1)), zero = np_cast_one(name, zx(0));
  for (size_t r = 0; r < N; r++) {
    for (size_t c = 0; c < M; c++) {
      zxv_set(data, zxv_number((double)(r * M + c)),
              (long long)c - (long long)r == k ? one : zero);
    }
  }
  return np_make(
      data, py_tuple_from_array(zxv_list(zxv_number((double)N), zxv_number((double)M))),
      name);
}

static zx_value np_reshape_top(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value a = np_as_array(zxv_get(args, zxv_number(0)));
  return np_reshape_m(a, zxv_list(zxv_get(args, zxv_number(1))));
}

static zx_value np_clip(zx_value method, zx_value args) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  int named = zx_truth(method);
  zx_value a = py_require_arg(args, n, 0, kw, "a"),
           low = py_arg(args, n, 1, kw, named ? "min" : "a_min", zx_null()),
           high = py_arg(args, n, 2, kw, named ? "max" : "a_max", zx_null());
  low = py_arg(args, 0, 1, kw, "min", low);
  high = py_arg(args, 0, 2, kw, "max", high);
  a = zxv_is_array(a) ? np_as_array(a) : a;
  if (!py_absent(low)) {
    a = np_elementwise(zx(NP_MAXIMUM), zx_list(a, low));
  }
  return py_absent(high) ? a : np_elementwise(zx(NP_MINIMUM), zx_list(a, high));
}

static zx_value np_where(zx_value ctx, zx_value args) {
  (void)ctx;
  Value cond = np_as_array(zx_get(args, 0));
  if (zx_length(args) < 2) {
    return np_indexing(zx("nonzero"), zx_list(cond));
  }
  Value x = np_operand(zx_get(args, 1)), y = np_operand(zx_get(args, 2)),
        type = np_pair_type(x, y), out = zx_array(),
        shape = np_broadcast_shape(np_dims(cond),
                                   np_broadcast_shape(np_dims(x), np_dims(y)));
  int n = zx_length(shape) ? np_shape_size(shape) : 1;
  for (int i = 0; i < n; i++) {
    zxv_append(
        out, np_cast_one(type, np_element(zx_truth(np_element(cond, shape, i)) ? x : y,
                                          shape, i)));
  }
  return np_make(out, shape, type);
}

static zx_value np_allclose(zx_value ctx, zx_value args) {
  (void)ctx;
  return np_reduce_axis(zx("all"), zx_list(np_elementwise(zx(NP_ISCLOSE), args)));
}

static Value np_array_type(void) {
  static Value type;
  if (!zx_equal(zxv_typeof(type), "function")) {
    type = zxv_bind(np_array_query, zx("ndarray"));
    zx_set(type, "__name__", "ndarray");
    zx_set(type, "__module__", "numpy");
  }
  return type;
}

static Value np_python(Value unused, Value args) {
  (void)unused;
  np_python_numbers = 1;
  np_float_factory = zx_get(args, 0);
  np_complex_factory = zx_get(args, 1);
  Value errors = zx_get(args, 2), value = zx_get(errors, "ValueError");
  zx_set(np_axis_error_type(), "__bases__",
         py_tuple_from_array(zx_list(value, zx_get(errors, "IndexError"))));
  zx_set(la_error_type(), "__bases__", py_tuple_from_array(zx_list(value)));
  return zx_object();
}

#include "numpy_namespaces.h"

static void zx_module_init(void) {
  np_init_options();
  zxv_export("_python_numeric", zxv_bind(np_python, zx_undefined()));
  NP_IO_EXPORTS();
  zxv_export("index_exp", np_index_expression(1));
  zxv_export("s_", np_index_expression(0));
  zxv_export("poly", zxv_bind(np_polynomial, zx("poly")));
  zxv_export("poly1d", zxv_bind(np_polynomial, zx("poly1d")));
  zxv_export("polyadd", zxv_bind(np_polynomial, zx("polyadd")));
  zxv_export("polyder", zxv_bind(np_polynomial, zx("polyder")));
  zxv_export("polydiv", zxv_bind(np_polynomial, zx("polydiv")));
  zxv_export("polyfit", zxv_bind(np_polynomial, zx("polyfit")));
  zxv_export("polyint", zxv_bind(np_polynomial, zx("polyint")));
  zxv_export("polymul", zxv_bind(np_polynomial, zx("polymul")));
  zxv_export("polysub", zxv_bind(np_polynomial, zx("polysub")));
  zxv_export("polyval", zxv_bind(np_polynomial, zx("polyval")));
  zxv_export("roots", zxv_bind(np_polynomial, zx("roots")));
  zxv_export("polynomial", np_poly_namespace());
  zxv_export_optional("datetime64", np_date_type("datetime64"));
  zxv_export_optional("timedelta64", np_date_type("timedelta64"));
  zxv_export("datetime_data", zxv_bind(np_dates, zx("datetime_data")));
  zxv_export("datetime_as_string", zxv_bind(np_dates, zx("datetime_as_string")));
  zxv_export("isnat", zxv_bind(np_dates, zx("isnat")));
  zxv_export("busdaycalendar", zxv_bind(np_dates, zx("busdaycalendar")));
  zxv_export("is_busday", zxv_bind(np_dates, zx("is_busday")));
  zxv_export("busday_offset", zxv_bind(np_dates, zx("busday_offset")));
  zxv_export("busday_count", zxv_bind(np_dates, zx("busday_count")));
  zxv_export("get_printoptions", zxv_bind(np_options, zx("get_printoptions")));
  zxv_export("set_printoptions", zxv_bind(np_options, zx("set_printoptions")));
  zxv_export("printoptions", zxv_bind(np_options, zx("printoptions")));
  zxv_export("geterr", zxv_bind(np_options, zx("geterr")));
  zxv_export("seterr", zxv_bind(np_options, zx("seterr")));
  zxv_export("errstate", zxv_bind(np_options, zx("errstate")));
  zxv_export("geterrcall", zxv_bind(np_options, zx("geterrcall")));
  zxv_export("seterrcall", zxv_bind(np_options, zx("seterrcall")));
  zxv_export("getbufsize", zxv_bind(np_options, zx("getbufsize")));
  zxv_export("setbufsize", zxv_bind(np_options, zx("setbufsize")));
  zxv_export("format_float_positional",
             zxv_bind(np_format, zx("format_float_positional")));
  zxv_export("format_float_scientific",
             zxv_bind(np_format, zx("format_float_scientific")));
  zxv_export("base_repr", zxv_bind(np_format, zx("base_repr")));
  zxv_export("binary_repr", zxv_bind(np_format, zx("binary_repr")));
  zxv_export("array2string", zxv_bind(np_format, zx("array2string")));
  zxv_export("array_repr", zxv_bind(np_format, zx("array_repr")));
  zxv_export("array_str", zxv_bind(np_format, zx("array_str")));

  np_constructors = zx_object();
  Value core_ns = zx_props("array", zxv_bind(np_array, zx_bool(1)), "asarray",
                           zxv_bind(np_array, zx_undefined()), "arange",
                           zxv_bind(np_arange, zx_null()));
  zxv_export("core", core_ns);
  Value lib_ns = zx_props("scimath", np_emath_namespace());
  zxv_export("lib", lib_ns);
  Value typing_ns = zx_props("NDArray", zx_props("__origin__", np_array_type()));
  zxv_export("typing", typing_ns);
  zxv_export("dtypes", np_dtypes_namespace());
  Value ctypeslib_ns = zx_props("as_ctypes_type", zxv_bind(np_ctype, zx_null()));
  zxv_export("ctypeslib", ctypeslib_ns);
  Value f2py_ns = zx_props("crackfortran",
                           zx_props("stripcomma", zxv_bind(np_strip_comma, zx_null())));
  zxv_export("f2py", f2py_ns);
  Value ma_ns = zx_props("array", zxv_bind(np_mask_array, zx_null()), "masked_array",
                         zxv_bind(np_mask_array, zx_null()));
  zxv_export("ma", ma_ns);
  Value random_ns = zx_props("RandomState", zxv_bind(np_random_state, zx_null()));
  zxv_export("random", random_ns);
  zxv_export("char", np_strings_namespace());
  zxv_export("strings", np_strings_namespace());
  zxv_export("mgrid", np_grid_index(zx("mgrid")));
  zxv_export("ogrid", np_grid_index(zx("ogrid")));
  zxv_export("r_", np_grid_index(zx("r_")));
  zxv_export("c_", np_grid_index(zx("c_")));
  zxv_export("info", zxv_bind(np_info, zx_null()));
  zxv_export("show_config", zxv_bind(np_show_config, zx_null()));
  zxv_export("show_runtime", zxv_bind(np_show_runtime, zx_null()));
  zxv_export("get_include", zxv_bind(np_include_path, zx_null()));
  Value testing_ns =
      zx_props("assert_array_equal", zxv_bind(np_assert_arrays, zx_bool(0)),
               "assert_allclose", zxv_bind(np_assert_arrays, zx_bool(1)));
  zxv_export("testing", testing_ns);
  Value tester = zxv_bind(np_self_test, zx_null());
  zx_set(tester, "module_name", "numpy");
  zxv_export("test", tester);
  Value rec = np_records_namespace();
  zxv_export("rec", rec);
  zxv_export("recarray", zx_get(rec, "recarray"));

  zxv_export("sqrt", np_ufun(zxv_bind(np_elementwise, zx(NP_SQRT)), 1, zx_null()));
  zxv_export("exp", np_ufun(zxv_bind(np_elementwise, zx(NP_EXP)), 1, zx_null()));
  zxv_export("log", np_ufun(zxv_bind(np_elementwise, zx(NP_LOG)), 1, zx_null()));
  zxv_export("sin", np_ufun(zxv_bind(np_elementwise, zx(NP_SIN)), 1, zx_null()));
  zxv_export("cos", np_ufun(zxv_bind(np_elementwise, zx(NP_COS)), 1, zx_null()));
  zxv_export("tan", np_ufun(zxv_bind(np_elementwise, zx(NP_TAN)), 1, zx_null()));
  zxv_export("sinh", np_ufun(zxv_bind(np_elementwise, zx(NP_SINH)), 1, zx_null()));
  zxv_export("cosh", np_ufun(zxv_bind(np_elementwise, zx(NP_COSH)), 1, zx_null()));
  zxv_export("tanh", np_ufun(zxv_bind(np_elementwise, zx(NP_TANH)), 1, zx_null()));
  zxv_export("fabs", np_ufun(zxv_bind(np_elementwise, zx(NP_FABS)), 1, zx_null()));
  zxv_export("floor", np_ufun(zxv_bind(np_elementwise, zx(NP_FLOOR)), 1, zx_null()));
  zxv_export("ceil", np_ufun(zxv_bind(np_elementwise, zx(NP_CEIL)), 1, zx_null()));
  zxv_export("trunc", np_ufun(zxv_bind(np_elementwise, zx(NP_TRUNC)), 1, zx_null()));
  zxv_export("log2", np_ufun(zxv_bind(np_elementwise, zx(NP_LOG2)), 1, zx_null()));
  zxv_export("log10", np_ufun(zxv_bind(np_elementwise, zx(NP_LOG10)), 1, zx_null()));
  zxv_export("log1p", np_ufun(zxv_bind(np_elementwise, zx(NP_LOG1P)), 1, zx_null()));
  zxv_export("expm1", np_ufun(zxv_bind(np_elementwise, zx(NP_EXPM1)), 1, zx_null()));
  zxv_export("cbrt", np_ufun(zxv_bind(np_elementwise, zx(NP_CBRT)), 1, zx_null()));
  zxv_export("asin", np_ufun(zxv_bind(np_elementwise, zx(NP_ASIN)), 1, zx_null()));
  zxv_export("arcsin", np_ufun(zxv_bind(np_elementwise, zx(NP_ARCSIN)), 1, zx_null()));
  zxv_export("acos", np_ufun(zxv_bind(np_elementwise, zx(NP_ACOS)), 1, zx_null()));
  zxv_export("arccos", np_ufun(zxv_bind(np_elementwise, zx(NP_ARCCOS)), 1, zx_null()));
  zxv_export("atan", np_ufun(zxv_bind(np_elementwise, zx(NP_ATAN)), 1, zx_null()));
  zxv_export("arctan", np_ufun(zxv_bind(np_elementwise, zx(NP_ARCTAN)), 1, zx_null()));
  zxv_export("asinh", np_ufun(zxv_bind(np_elementwise, zx(NP_ASINH)), 1, zx_null()));
  zxv_export("arcsinh",
             np_ufun(zxv_bind(np_elementwise, zx(NP_ARCSINH)), 1, zx_null()));
  zxv_export("acosh", np_ufun(zxv_bind(np_elementwise, zx(NP_ACOSH)), 1, zx_null()));
  zxv_export("arccosh",
             np_ufun(zxv_bind(np_elementwise, zx(NP_ARCCOSH)), 1, zx_null()));
  zxv_export("atanh", np_ufun(zxv_bind(np_elementwise, zx(NP_ATANH)), 1, zx_null()));
  zxv_export("arctanh",
             np_ufun(zxv_bind(np_elementwise, zx(NP_ARCTANH)), 1, zx_null()));
  zxv_export("abs", np_ufun(zxv_bind(np_elementwise, zx(NP_ABS)), 1, zx_null()));
  zxv_export("absolute", np_ufun(zxv_bind(np_elementwise, zx(NP_ABS)), 1, zx_null()));
  zxv_export("exp2", np_ufun(zxv_bind(np_elementwise, zx(NP_EXP2)), 1, zx_null()));
  zxv_export("square", np_ufun(zxv_bind(np_elementwise, zx(NP_SQUARE)), 1, zx_null()));
  zxv_export("negative",
             np_ufun(zxv_bind(np_elementwise, zx(NP_NEGATIVE)), 1, zx_null()));
  zxv_export("positive",
             np_ufun(zxv_bind(np_elementwise, zx(NP_POSITIVE)), 1, zx_null()));
  zxv_export("real", zxv_bind(np_elementwise, zx(NP_REAL)));
  zxv_export("real_if_close", zxv_bind(np_real_if_close, zx_null()));
  zxv_export("conj", np_ufun(zxv_bind(np_elementwise, zx(NP_CONJUGATE)), 1, zx_null()));
  zxv_export("conjugate",
             np_ufun(zxv_bind(np_elementwise, zx(NP_CONJUGATE)), 1, zx_null()));
  zxv_export("imag", zxv_bind(np_elementwise, zx(NP_IMAG)));
  zxv_export("rad2deg",
             np_ufun(zxv_bind(np_elementwise, zx(NP_RAD2DEG)), 1, zx_null()));
  zxv_export("degrees",
             np_ufun(zxv_bind(np_elementwise, zx(NP_RAD2DEG)), 1, zx_null()));
  zxv_export("deg2rad",
             np_ufun(zxv_bind(np_elementwise, zx(NP_DEG2RAD)), 1, zx_null()));
  zxv_export("radians",
             np_ufun(zxv_bind(np_elementwise, zx(NP_DEG2RAD)), 1, zx_null()));
  zxv_export("rint", np_ufun(zxv_bind(np_elementwise, zx(NP_RINT)), 1, zx_null()));
  zxv_export("round", zxv_bind(np_elementwise, zx(NP_ROUND)));
  zxv_export("around", zxv_bind(np_elementwise, zx(NP_ROUND)));
  zxv_export("fix", zxv_bind(np_elementwise, zx(NP_FIX)));
  zxv_export("sign", np_ufun(zxv_bind(np_elementwise, zx(NP_SIGN)), 1, zx_null()));
  zxv_export("sinc", zxv_bind(np_elementwise, zx(NP_SINC)));
  zxv_export("spacing",
             np_ufun(zxv_bind(np_elementwise, zx(NP_SPACING)), 1, zx_null()));
  zxv_export("angle", zxv_bind(np_elementwise, zx(NP_ANGLE)));
  zxv_export("reciprocal",
             np_ufun(zxv_bind(np_elementwise, zx(NP_RECIPROCAL)), 1, zx_null()));
  zxv_export("nan_to_num", zxv_bind(np_elementwise, zx(NP_NAN_TO_NUM)));
  zxv_export("i0", zxv_bind(np_elementwise, zx(NP_I0)));
  zxv_export("bitwise_invert",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)), 1, zx_null()));
  zxv_export("bitwise_not",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)), 1, zx_null()));
  zxv_export("invert",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_INVERT)), 1, zx_null()));
  zxv_export("bitwise_count",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_COUNT)), 1, zx_null()));
  zxv_export("isfinite",
             np_ufun(zxv_bind(np_elementwise, zx(NP_ISFINITE)), 1, zx_null()));
  zxv_export("isinf", np_ufun(zxv_bind(np_elementwise, zx(NP_ISINF)), 1, zx_null()));
  zxv_export("isnan", np_ufun(zxv_bind(np_elementwise, zx(NP_ISNAN)), 1, zx_null()));
  zxv_export("isneginf", zxv_bind(np_elementwise, zx(NP_ISNEGINF)));
  zxv_export("isposinf", zxv_bind(np_elementwise, zx(NP_ISPOSINF)));
  zxv_export("logical_not",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LOGICAL_NOT)), 1, zx_null()));
  zxv_export("signbit",
             np_ufun(zxv_bind(np_elementwise, zx(NP_SIGNBIT)), 1, zx_null()));
  zxv_export("iscomplex", zxv_bind(np_elementwise, zx(NP_ISCOMPLEX)));
  zxv_export("isreal", zxv_bind(np_elementwise, zx(NP_ISREAL)));
  zxv_export(
      "add",
      np_binary_ufunc(np_ufun(zxv_bind(np_elementwise, zx(NP_ADD)), 2, zx(0)), NP_ADD));
  zxv_export(
      "subtract",
      np_binary_ufunc(np_ufun(zxv_bind(np_elementwise, zx(NP_SUBTRACT)), 2, zx_null()),
                      NP_SUBTRACT));
  zxv_export(
      "multiply",
      np_binary_ufunc(np_ufun(zxv_bind(np_elementwise, zx(NP_MULTIPLY)), 2, zx(1)),
                      NP_MULTIPLY));
  zxv_export("power", np_ufun(zxv_bind(np_elementwise, zx(NP_POWER)), 2, zx_null()));
  zxv_export("pow", np_ufun(zxv_bind(np_elementwise, zx(NP_POWER)), 2, zx_null()));
  zxv_export("float_power",
             np_ufun(zxv_bind(np_elementwise, zx(NP_POWER)), 2, zx_null()));
  zxv_export("divide", np_ufun(zxv_bind(np_elementwise, zx(NP_DIVIDE)), 2, zx_null()));
  zxv_export("true_divide",
             np_ufun(zxv_bind(np_elementwise, zx(NP_DIVIDE)), 2, zx_null()));
  zxv_export("floor_divide",
             np_ufun(zxv_bind(np_elementwise, zx(NP_FLOOR_DIVIDE)), 2, zx_null()));
  zxv_export("mod", np_ufun(zxv_bind(np_elementwise, zx(NP_MOD)), 2, zx_null()));
  zxv_export("remainder", np_ufun(zxv_bind(np_elementwise, zx(NP_MOD)), 2, zx_null()));
  zxv_export("fmod", np_ufun(zxv_bind(np_elementwise, zx(NP_FMOD)), 2, zx_null()));
  zxv_export("arctan2",
             np_ufun(zxv_bind(np_elementwise, zx(NP_ARCTAN2)), 2, zx_null()));
  zxv_export("atan2", np_ufun(zxv_bind(np_elementwise, zx(NP_ARCTAN2)), 2, zx_null()));
  zxv_export("copysign",
             np_ufun(zxv_bind(np_elementwise, zx(NP_COPYSIGN)), 2, zx_null()));
  zxv_export("hypot", np_ufun(zxv_bind(np_elementwise, zx(NP_HYPOT)), 2, zx(0)));
  zxv_export("minimum",
             np_ufun(zxv_bind(np_elementwise, zx(NP_MINIMUM)), 2, zx_null()));
  zxv_export("maximum",
             np_ufun(zxv_bind(np_elementwise, zx(NP_MAXIMUM)), 2, zx_null()));
  zxv_export("fmin", np_ufun(zxv_bind(np_elementwise, zx(NP_FMIN)), 2, zx_null()));
  zxv_export("fmax", np_ufun(zxv_bind(np_elementwise, zx(NP_FMAX)), 2, zx_null()));
  zxv_export("heaviside",
             np_ufun(zxv_bind(np_elementwise, zx(NP_HEAVISIDE)), 2, zx_null()));
  zxv_export("ldexp", np_ufun(zxv_bind(np_elementwise, zx(NP_LDEXP)), 2, zx_null()));
  zxv_export("nextafter",
             np_ufun(zxv_bind(np_elementwise, zx(NP_NEXTAFTER)), 2, zx_null()));
  zxv_export("logaddexp", np_ufun(zxv_bind(np_elementwise, zx(NP_LOGADDEXP)), 2,
                                  zxv_number(-INFINITY)));
  zxv_export("logaddexp2", np_ufun(zxv_bind(np_elementwise, zx(NP_LOGADDEXP2)), 2,
                                   zxv_number(-INFINITY)));
  zxv_export("gcd", np_ufun(zxv_bind(np_elementwise, zx(NP_GCD)), 2, zx(0)));
  zxv_export("lcm", np_ufun(zxv_bind(np_elementwise, zx(NP_LCM)), 2, zx_null()));
  zxv_export("bitwise_and",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_AND)), 2, zx(-1)));
  zxv_export("bitwise_xor",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_XOR)), 2, zx(0)));
  zxv_export("bitwise_or",
             np_ufun(zxv_bind(np_elementwise, zx(NP_BITWISE_OR)), 2, zx(0)));
  zxv_export("left_shift",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LEFT_SHIFT)), 2, zx_null()));
  zxv_export("bitwise_left_shift",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LEFT_SHIFT)), 2, zx_null()));
  zxv_export("right_shift",
             np_ufun(zxv_bind(np_elementwise, zx(NP_RIGHT_SHIFT)), 2, zx_null()));
  zxv_export("bitwise_right_shift",
             np_ufun(zxv_bind(np_elementwise, zx(NP_RIGHT_SHIFT)), 2, zx_null()));
  zxv_export("less", np_ufun(zxv_bind(np_elementwise, zx(NP_LESS)), 2, zx_null()));
  zxv_export("less_equal",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LESS_EQUAL)), 2, zx_null()));
  zxv_export("greater",
             np_ufun(zxv_bind(np_elementwise, zx(NP_GREATER)), 2, zx_null()));
  zxv_export("greater_equal",
             np_ufun(zxv_bind(np_elementwise, zx(NP_GREATER_EQUAL)), 2, zx_null()));
  zxv_export("equal", np_ufun(zxv_bind(np_elementwise, zx(NP_EQUAL)), 2, zx_null()));
  zxv_export("not_equal",
             np_ufun(zxv_bind(np_elementwise, zx(NP_NOT_EQUAL)), 2, zx_null()));
  zxv_export("logical_and",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LOGICAL_AND)), 2, zx_bool(1)));
  zxv_export("logical_or",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LOGICAL_OR)), 2, zx_bool(0)));
  zxv_export("logical_xor",
             np_ufun(zxv_bind(np_elementwise, zx(NP_LOGICAL_XOR)), 2, zx_bool(0)));
  zxv_export("isclose", zxv_bind(np_elementwise, zx(NP_ISCLOSE)));
  zxv_export("modf", zxv_bind(np_pair, zx("modf")));
  zxv_export("frexp", zxv_bind(np_pair, zx("frexp")));
  zxv_export("divmod", zxv_bind(np_pair, zx("divmod")));
  zxv_export_optional("bool", np_type_ctor("bool"));
  zxv_export_optional("bool_", np_type_ctor("bool"));
  zxv_export_optional("int8", np_type_ctor("int8"));
  zxv_export_optional("byte", np_type_ctor("int8"));
  zxv_export_optional("int16", np_type_ctor("int16"));
  zxv_export_optional("short", np_type_ctor("int16"));
  zxv_export_optional("int32", np_type_ctor("int32"));
  zxv_export_optional("intc", np_type_ctor("int32"));
  zxv_export_optional("int64", np_type_ctor("int64"));
  zxv_export_optional("int_", np_type_ctor("int64"));
  zxv_export_optional("long", np_type_ctor("int64"));
  zxv_export_optional("longlong", np_type_ctor("int64"));
  zxv_export_optional("intp", np_type_ctor("int64"));
  zxv_export_optional("uint8", np_type_ctor("uint8"));
  zxv_export_optional("ubyte", np_type_ctor("uint8"));
  zxv_export_optional("uint16", np_type_ctor("uint16"));
  zxv_export_optional("ushort", np_type_ctor("uint16"));
  zxv_export_optional("uint32", np_type_ctor("uint32"));
  zxv_export_optional("uintc", np_type_ctor("uint32"));
  zxv_export_optional("uint64", np_type_ctor("uint64"));
  zxv_export_optional("uint", np_type_ctor("uint64"));
  zxv_export_optional("ulong", np_type_ctor("uint64"));
  zxv_export_optional("ulonglong", np_type_ctor("uint64"));
  zxv_export_optional("uintp", np_type_ctor("uint64"));
  zxv_export_optional("float16", np_type_ctor("float16"));
  zxv_export_optional("half", np_type_ctor("float16"));
  zxv_export_optional("single", np_type_ctor("float32"));
  zxv_export_optional("float32", np_type_ctor("float32"));
  zxv_export_optional("double", np_type_ctor("float64"));
  zxv_export_optional("float64", np_type_ctor("float64"));
  zxv_export_optional("float128", np_type_ctor("float128"));
  zxv_export_optional("longdouble", np_type_ctor("float128"));
  zxv_export_optional("csingle", np_type_ctor("complex64"));
  zxv_export_optional("complex64", np_type_ctor("complex64"));
  zxv_export_optional("complex128", np_type_ctor("complex128"));
  zxv_export_optional("cdouble", np_type_ctor("complex128"));
  zxv_export_optional("complex256", np_type_ctor("complex256"));
  zxv_export_optional("clongdouble", np_type_ctor("complex256"));
  zxv_export_optional("object_", np_type_ctor("object"));
  zxv_export_optional("bytes_", np_type_ctor("bytes"));
  zxv_export_optional("str_", np_type_ctor("str"));
  zxv_export_optional("void", np_type_ctor("void"));
  zxv_export_optional("record", np_type_ctor("record"));
  zxv_export_optional("integer", np_type_ctor("integer"));
  zxv_export_optional("unsignedinteger", np_type_ctor("unsignedinteger"));
  zxv_export_optional("signedinteger", np_type_ctor("signedinteger"));
  zxv_export_optional("inexact", np_type_ctor("inexact"));
  zxv_export_optional("floating", np_type_ctor("floating"));
  zxv_export_optional("complexfloating", np_type_ctor("complexfloating"));
  zxv_export_optional("flexible", np_type_ctor("flexible"));
  zxv_export_optional("character", np_type_ctor("character"));
  zxv_export_optional("generic", np_type_ctor("generic"));
  zxv_export_optional("number", np_type_ctor("number"));
  zxv_export("dtype", zxv_bind(np_type_query, zx("dtype")));
  zxv_export("issubdtype", zxv_bind(np_type_query, zx("issubdtype")));
  zxv_export("isdtype", zxv_bind(np_type_query, zx("isdtype")));
  zxv_export("iinfo", zxv_bind(np_type_query, zx("iinfo")));
  zxv_export("finfo", zxv_bind(np_type_query, zx("finfo")));
  zxv_export("can_cast", zxv_bind(np_type_query, zx("can_cast")));
  zxv_export("promote_types", zxv_bind(np_type_query, zx("promote_types")));
  zxv_export("result_type", zxv_bind(np_type_query, zx("result_type")));
  zxv_export("common_type", zxv_bind(np_type_query, zx("common_type")));
  zxv_export("min_scalar_type", zxv_bind(np_type_query, zx("min_scalar_type")));
  zxv_export("mintypecode", zxv_bind(np_type_query, zx("mintypecode")));
  zxv_export("typename", zxv_bind(np_type_query, zx("typename")));
  zxv_export("isscalar", zxv_bind(np_type_query, zx("isscalar")));
  zxv_export("iterable", zxv_bind(np_type_query, zx("iterable")));
  zxv_export("isrealobj", zxv_bind(np_type_query, zx("isrealobj")));
  zxv_export("iscomplexobj", zxv_bind(np_type_query, zx("iscomplexobj")));
  zxv_export("True_", zx_bool(1));
  zxv_export("False_", zx_bool(0));
  zxv_export("newaxis", zx_null());
  zxv_export("little_endian", zx_bool(1));
  zxv_export("euler_gamma", zx(0.57721566490153286));
  zxv_export_optional("ScalarType", np_scalar_types());
  zxv_export_optional("sctypeDict", np_type_map());
  zxv_export("typecodes", np_typecodes());
  zxv_export("astype", zxv_bind(np_array_query, zx("astype")));
  zxv_export("asanyarray", zxv_bind(np_array_query, zx("asanyarray")));
  zxv_export("asarray_chkfinite", zxv_bind(np_array_query, zx("asarray_chkfinite")));
  zxv_export("ascontiguousarray", zxv_bind(np_array_query, zx("ascontiguousarray")));
  zxv_export("asfortranarray", zxv_bind(np_array_query, zx("asfortranarray")));
  zxv_export("asmatrix", zxv_bind(np_array_query, zx("asmatrix")));
  zxv_export("matrix", zxv_bind(np_array_query, zx("matrix")));
  zxv_export("require", zxv_bind(np_array_query, zx("require")));
  zxv_export("isfortran", zxv_bind(np_array_query, zx("isfortran")));
  zxv_export("ndarray", np_array_type());
  zxv_export("shape", zxv_bind(np_array_query, zx("shape")));
  zxv_export("size", zxv_bind(np_array_query, zx("size")));
  zxv_export("ndim", zxv_bind(np_array_query, zx("ndim")));
  zxv_export("copy", zxv_bind(np_array_query, zx("copy")));
  zxv_export("zeros_like", zxv_bind(np_array_query, zx("zeros_like")));
  zxv_export("ones_like", zxv_bind(np_array_query, zx("ones_like")));
  zxv_export("empty_like", zxv_bind(np_array_query, zx("empty_like")));
  zxv_export("full_like", zxv_bind(np_array_query, zx("full_like")));
  zxv_export("all", zxv_bind(np_reduce_axis, zx("all")));
  zxv_export("any", zxv_bind(np_reduce_axis, zx("any")));
  zxv_export("argmax", zxv_bind(np_reduce_axis, zx("argmax")));
  zxv_export("argmin", zxv_bind(np_reduce_axis, zx("argmin")));
  zxv_export("max", zxv_bind(np_reduce_axis, zx("max")));
  zxv_export("amax", zxv_bind(np_reduce_axis, zx("amax")));
  zxv_export("min", zxv_bind(np_reduce_axis, zx("min")));
  zxv_export("amin", zxv_bind(np_reduce_axis, zx("amin")));
  zxv_export("mean", zxv_bind(np_reduce_axis, zx("mean")));
  zxv_export("sum", zxv_bind(np_reduce_axis, zx("sum")));
  zxv_export("prod", zxv_bind(np_reduce_axis, zx("prod")));
  zxv_export("std", zxv_bind(np_reduce_axis, zx("std")));
  zxv_export("var", zxv_bind(np_reduce_axis, zx("var")));
  zxv_export("ptp", zxv_bind(np_reduce_axis, zx("ptp")));
  zxv_export("count_nonzero", zxv_bind(np_reduce_axis, zx("count_nonzero")));
  zxv_export("average", zxv_bind(np_reduce_axis, zx("average")));
  zxv_export("median", zxv_bind(np_reduce_axis, zx("median")));
  zxv_export("percentile", zxv_bind(np_reduce_axis, zx("percentile")));
  zxv_export("quantile", zxv_bind(np_reduce_axis, zx("quantile")));
  zxv_export("nanargmax", zxv_bind(np_reduce_axis, zx("nanargmax")));
  zxv_export("nanargmin", zxv_bind(np_reduce_axis, zx("nanargmin")));
  zxv_export("nanmax", zxv_bind(np_reduce_axis, zx("nanmax")));
  zxv_export("nanmin", zxv_bind(np_reduce_axis, zx("nanmin")));
  zxv_export("nanmean", zxv_bind(np_reduce_axis, zx("nanmean")));
  zxv_export("nanprod", zxv_bind(np_reduce_axis, zx("nanprod")));
  zxv_export("nansum", zxv_bind(np_reduce_axis, zx("nansum")));
  zxv_export("nanstd", zxv_bind(np_reduce_axis, zx("nanstd")));
  zxv_export("nanvar", zxv_bind(np_reduce_axis, zx("nanvar")));
  zxv_export("nanmedian", zxv_bind(np_reduce_axis, zx("nanmedian")));
  zxv_export("nanpercentile", zxv_bind(np_reduce_axis, zx("nanpercentile")));
  zxv_export("nanquantile", zxv_bind(np_reduce_axis, zx("nanquantile")));
  zxv_export("cumsum", zxv_bind(np_reduce_axis, zx("cumsum")));
  zxv_export("cumprod", zxv_bind(np_reduce_axis, zx("cumprod")));
  zxv_export("cumulative_sum", zxv_bind(np_reduce_axis, zx("cumulative_sum")));
  zxv_export("cumulative_prod", zxv_bind(np_reduce_axis, zx("cumulative_prod")));
  zxv_export("nancumprod", zxv_bind(np_reduce_axis, zx("nancumprod")));
  zxv_export("nancumsum", zxv_bind(np_reduce_axis, zx("nancumsum")));
  zxv_export("sort", zxv_bind(np_ordering, zx("sort")));
  zxv_export("argsort", zxv_bind(np_ordering, zx("argsort")));
  zxv_export("lexsort", zxv_bind(np_ordering, zx("lexsort")));
  zxv_export("partition", zxv_bind(np_ordering, zx("partition")));
  zxv_export("argpartition", zxv_bind(np_ordering, zx("argpartition")));
  zxv_export("sort_complex", zxv_bind(np_ordering, zx("sort_complex")));
  zxv_export("searchsorted", zxv_bind(np_ordering, zx("searchsorted")));
  zxv_export("digitize", zxv_bind(np_ordering, zx("digitize")));
  zxv_export("unique", zxv_bind(np_ordering, zx("unique")));
  zxv_export("unique_all", zxv_bind(np_ordering, zx("unique_all")));
  zxv_export("unique_counts", zxv_bind(np_ordering, zx("unique_counts")));
  zxv_export("unique_values", zxv_bind(np_ordering, zx("unique_values")));
  zxv_export("unique_inverse", zxv_bind(np_ordering, zx("unique_inverse")));
  zxv_export("union1d", zxv_bind(np_ordering, zx("union1d")));
  zxv_export("setdiff1d", zxv_bind(np_ordering, zx("setdiff1d")));
  zxv_export("setxor1d", zxv_bind(np_ordering, zx("setxor1d")));
  zxv_export("intersect1d", zxv_bind(np_ordering, zx("intersect1d")));
  zxv_export("isin", zxv_bind(np_ordering, zx("isin")));
  zxv_export("in1d", zxv_bind(np_ordering, zx("in1d")));
  zxv_export("array_equal", zxv_bind(np_ordering, zx("array_equal")));
  zxv_export("array_equiv", zxv_bind(np_ordering, zx("array_equiv")));
  zxv_export("transpose", zxv_bind(np_layout, zx("transpose")));
  zxv_export("permute_dims", zxv_bind(np_layout, zx("permute_dims")));
  zxv_export("moveaxis", zxv_bind(np_layout, zx("moveaxis")));
  zxv_export("swapaxes", zxv_bind(np_layout, zx("swapaxes")));
  zxv_export("rollaxis", zxv_bind(np_layout, zx("rollaxis")));
  zxv_export("flip", zxv_bind(np_layout, zx("flip")));
  zxv_export("fliplr", zxv_bind(np_layout, zx("fliplr")));
  zxv_export("flipud", zxv_bind(np_layout, zx("flipud")));
  zxv_export("rot90", zxv_bind(np_layout, zx("rot90")));
  zxv_export("roll", zxv_bind(np_layout, zx("roll")));
  zxv_export("ravel", zxv_bind(np_layout, zx("ravel")));
  zxv_export("resize", zxv_bind(np_layout, zx("resize")));
  zxv_export("squeeze", zxv_bind(np_layout, zx("squeeze")));
  zxv_export("expand_dims", zxv_bind(np_layout, zx("expand_dims")));
  zxv_export("atleast_1d", zxv_bind(np_layout, zx("atleast_1d")));
  zxv_export("atleast_2d", zxv_bind(np_layout, zx("atleast_2d")));
  zxv_export("atleast_3d", zxv_bind(np_layout, zx("atleast_3d")));
  zxv_export("repeat", zxv_bind(np_layout, zx("repeat")));
  zxv_export("tile", zxv_bind(np_layout, zx("tile")));
  zxv_export("broadcast", zxv_bind(np_layout, zx("broadcast")));
  zxv_export("broadcast_to", zxv_bind(np_layout, zx("broadcast_to")));
  zxv_export("broadcast_shapes", zxv_bind(np_layout, zx("broadcast_shapes")));
  zxv_export("broadcast_arrays", zxv_bind(np_layout, zx("broadcast_arrays")));
  zxv_export("shares_memory", zxv_bind(np_layout, zx("shares_memory")));
  zxv_export("may_share_memory", zxv_bind(np_layout, zx("may_share_memory")));
  zxv_export("concat", zxv_bind(np_join_arrays, zx("concat")));
  zxv_export("concatenate", zxv_bind(np_join_arrays, zx("concatenate")));
  zxv_export("stack", zxv_bind(np_join_arrays, zx("stack")));
  zxv_export("append", zxv_bind(np_join_arrays, zx("append")));
  zxv_export("row_stack", zxv_bind(np_join_arrays, zx("row_stack")));
  zxv_export("column_stack", zxv_bind(np_join_arrays, zx("column_stack")));
  zxv_export("hstack", zxv_bind(np_join_arrays, zx("hstack")));
  zxv_export("vstack", zxv_bind(np_join_arrays, zx("vstack")));
  zxv_export("dstack", zxv_bind(np_join_arrays, zx("dstack")));
  zxv_export("split", zxv_bind(np_join_arrays, zx("split")));
  zxv_export("array_split", zxv_bind(np_join_arrays, zx("array_split")));
  zxv_export("hsplit", zxv_bind(np_join_arrays, zx("hsplit")));
  zxv_export("vsplit", zxv_bind(np_join_arrays, zx("vsplit")));
  zxv_export("dsplit", zxv_bind(np_join_arrays, zx("dsplit")));
  zxv_export("unstack", zxv_bind(np_join_arrays, zx("unstack")));
  zxv_export("block", zxv_bind(np_join_arrays, zx("block")));
  zxv_export("bmat", zxv_bind(np_join_arrays, zx("bmat")));
  zxv_export("take", zxv_bind(np_indexing, zx("take")));
  zxv_export("put", zxv_bind(np_indexing, zx("put")));
  zxv_export("take_along_axis", zxv_bind(np_indexing, zx("take_along_axis")));
  zxv_export("put_along_axis", zxv_bind(np_indexing, zx("put_along_axis")));
  zxv_export("copyto", zxv_bind(np_indexing, zx("copyto")));
  zxv_export("putmask", zxv_bind(np_indexing, zx("putmask")));
  zxv_export("place", zxv_bind(np_indexing, zx("place")));
  zxv_export("choose", zxv_bind(np_indexing, zx("choose")));
  zxv_export("compress", zxv_bind(np_indexing, zx("compress")));
  zxv_export("extract", zxv_bind(np_indexing, zx("extract")));
  zxv_export("select", zxv_bind(np_indexing, zx("select")));
  zxv_export("piecewise", zxv_bind(np_indexing, zx("piecewise")));
  zxv_export("nonzero", zxv_bind(np_indexing, zx("nonzero")));
  zxv_export("flatnonzero", zxv_bind(np_indexing, zx("flatnonzero")));
  zxv_export("argwhere", zxv_bind(np_indexing, zx("argwhere")));
  zxv_export("fill_diagonal", zxv_bind(np_indexing, zx("fill_diagonal")));
  zxv_export("diag_indices", zxv_bind(np_indexing, zx("diag_indices")));
  zxv_export("diag_indices_from", zxv_bind(np_indexing, zx("diag_indices_from")));
  zxv_export("tril_indices", zxv_bind(np_indexing, zx("tril_indices")));
  zxv_export("triu_indices", zxv_bind(np_indexing, zx("triu_indices")));
  zxv_export("tril_indices_from", zxv_bind(np_indexing, zx("tril_indices_from")));
  zxv_export("triu_indices_from", zxv_bind(np_indexing, zx("triu_indices_from")));
  zxv_export("mask_indices", zxv_bind(np_indexing, zx("mask_indices")));
  zxv_export("ravel_multi_index", zxv_bind(np_indexing, zx("ravel_multi_index")));
  zxv_export("unravel_index", zxv_bind(np_indexing, zx("unravel_index")));
  zxv_export("indices", zxv_bind(np_indexing, zx("indices")));
  zxv_export("ix_", zxv_bind(np_indexing, zx("ix_")));
  zxv_export("meshgrid", zxv_bind(np_indexing, zx("meshgrid")));
  zxv_export("insert", zxv_bind(np_indexing, zx("insert")));
  zxv_export("delete", zxv_bind(np_indexing, zx("delete")));
  zxv_export("trim_zeros", zxv_bind(np_indexing, zx("trim_zeros")));
  zxv_export("diff", zxv_bind(np_numeric, zx("diff")));
  zxv_export("ediff1d", zxv_bind(np_numeric, zx("ediff1d")));
  zxv_export("trapezoid", zxv_bind(np_numeric, zx("trapezoid")));
  zxv_export("trapz", zxv_bind(np_numeric, zx("trapz")));
  zxv_export("logspace", zxv_bind(np_numeric, zx("logspace")));
  zxv_export("geomspace", zxv_bind(np_numeric, zx("geomspace")));
  zxv_export("pad", zxv_bind(np_numeric, zx("pad")));
  zxv_export("packbits", zxv_bind(np_numeric, zx("packbits")));
  zxv_export("unpackbits", zxv_bind(np_numeric, zx("unpackbits")));
  zxv_export("bincount", zxv_bind(np_numeric, zx("bincount")));
  zxv_export("histogram", zxv_bind(np_numeric, zx("histogram")));
  zxv_export("histogram2d", zxv_bind(np_numeric, zx("histogram2d")));
  zxv_export("histogramdd", zxv_bind(np_numeric, zx("histogramdd")));
  zxv_export("histogram_bin_edges", zxv_bind(np_numeric, zx("histogram_bin_edges")));
  zxv_export("fromiter", zxv_bind(np_numeric, zx("fromiter")));
  zxv_export("frombuffer", zxv_bind(np_numeric, zx("frombuffer")));
  zxv_export("from_dlpack", zxv_bind(np_numeric, zx("from_dlpack")));
  zxv_export("fromstring", zxv_bind(np_numeric, zx("fromstring")));
  zxv_export("vectorize", zxv_bind(np_vectorize, zxv_undefined()));
  zxv_export("frompyfunc", zxv_bind(np_frompyfunc, zxv_undefined()));
  zxv_export("fromfunction", zxv_bind(np_fromfunction, zxv_undefined()));
  zxv_export("apply_along_axis", zxv_bind(np_apply_along_axis, zxv_undefined()));
  zxv_export("apply_over_axes", zxv_bind(np_apply_over_axes, zxv_undefined()));
  zxv_export("ndenumerate", zxv_bind(np_ndenumerate, zxv_undefined()));
  zxv_export("flatiter", np_flatiter_type());
  zxv_export("ndindex", zxv_bind(np_ndindex, zxv_undefined()));
  zxv_export("nditer", zxv_bind(np_nditer, zxv_undefined()));
  zxv_export("nested_iters", zxv_bind(np_nested_iters, zxv_undefined()));
  zxv_export("emath", np_emath_namespace());
  zxv_export("exceptions", np_exceptions_namespace());
  NP_LINALG_EXPORTS();
  zxv_export("bartlett", zxv_bind(np_signal, zx("bartlett")));
  zxv_export("blackman", zxv_bind(np_signal, zx("blackman")));
  zxv_export("hamming", zxv_bind(np_signal, zx("hamming")));
  zxv_export("hanning", zxv_bind(np_signal, zx("hanning")));
  zxv_export("kaiser", zxv_bind(np_signal, zx("kaiser")));
  zxv_export("convolve", zxv_bind(np_signal, zx("convolve")));
  zxv_export("correlate", zxv_bind(np_signal, zx("correlate")));
  zxv_export("cov", zxv_bind(np_signal, zx("cov")));
  zxv_export("corrcoef", zxv_bind(np_signal, zx("corrcoef")));
  zxv_export("interp", zxv_bind(np_signal, zx("interp")));
  zxv_export("unwrap", zxv_bind(np_signal, zx("unwrap")));
  zxv_export("gradient", zxv_bind(np_signal, zx("gradient")));
  zxv_export("fft", np_fft_namespace());

  zxv_export("pi", zxv_number(3.14159265358979323846));
  zxv_export("e", zxv_number(2.71828182845904523536));
  zxv_export("inf", zxv_number(INFINITY));
  zxv_export("nan", zxv_number(NAN));
  zxv_export("array", zxv_bind(np_array, zxv_boolean(1)));
  zxv_export("asarray", zxv_bind(np_array, zxv_undefined()));
  zxv_export("zeros", zxv_bind(np_fill_ctor, zxv_number(0)));
  zxv_export("ones", zxv_bind(np_fill_ctor, zxv_number(1)));
  zxv_export("empty", zxv_bind(np_fill_ctor, zxv_number(0)));
  zxv_export("full", zxv_bind(np_fill_ctor, zxv_number(2)));
  zxv_export("arange", zxv_bind(np_arange, zxv_undefined()));
  zxv_export("linspace", zxv_bind(np_linspace, zxv_undefined()));
  zxv_export("eye", zxv_bind(np_eye, zxv_undefined()));
  zxv_export("identity", zxv_bind(np_eye, zxv_undefined()));
  zxv_export("reshape", zxv_bind(np_reshape_top, zxv_undefined()));
  zxv_export("clip", zxv_bind(np_clip, zxv_undefined()));
  zxv_export("where", zxv_bind(np_where, zxv_undefined()));
  zxv_export("allclose", zxv_bind(np_allclose, zxv_undefined()));
}
