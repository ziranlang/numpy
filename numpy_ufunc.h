#include <zx.h>

/* Right-aligned NumPy broadcasting. Dimensions of length one have zero stride. */
static Value np_broadcast_shape(Value a, Value b) {
  int m = zx_length(a), n = zx_length(b), rank = m > n ? m : n;
  Value dims = zx_array();
  for (int i = 0; i < rank; i++) {
    int x = i < rank - m ? 1 : zx_number(zx_get(a, i - rank + m));
    int y = i < rank - n ? 1 : zx_number(zx_get(b, i - rank + n));
    if (x != y && x != 1 && y != 1) {
      py_throw("ValueError", "operands could not be broadcast together");
    }
    zx_set(dims, i, x == 1 ? y : x);
  }
  return py_tuple_from_array(dims);
}

static int np_broadcast_offset(Value shape, Value result, int index) {
  int stride = 1, offset = 0;
  for (int i = zx_length(shape) - 1, j = zx_length(result) - 1; i >= 0; i--, j--) {
    int size = zx_number(zx_get(shape, i)), to = zx_number(zx_get(result, j));
    if (size > 1) {
      offset += index % to * stride;
    }
    stride *= size;
    index /= to;
  }
  return offset;
}

static double np_even(double x) {
  double f = floor(x);
  return x - f < 0.5 || (x - f == 0.5 && fmod(f, 2) == 0) ? f : f + 1;
}

static double np_round(double x, double digits) {
  double scale = pow(10, digits);
  return np_even(x * scale) / scale;
}

static double np_i0(double x) {
  double sum = 1, part = 1;
  for (int i = 1; i < 1024; i++) {
    part *= x * x / (4.0 * i * i);
    sum += part;
    if (part < sum * 1e-16 || !isfinite(sum)) {
      break;
    }
  }
  return sum;
}

static int np_popcount(double x) {
  unsigned long long v = (unsigned long long)fabs(x);
  int n = 0;
  while (v) {
    v &= v - 1;
    n++;
  }
  return n;
}

static double np_gcd(double x, double y) {
  x = fabs(x);
  y = fabs(y);
  if (!isfinite(x) || !isfinite(y)) {
    py_throw("TypeError", "expected integers");
  }
  while (y) {
    double tmp = fmod(x, y);
    x = y;
    y = tmp;
  }
  return x;
}

enum {
  NP_SQRT,
  NP_EXP,
  NP_LOG,
  NP_SIN,
  NP_COS,
  NP_TAN,
  NP_SINH,
  NP_COSH,
  NP_TANH,
  NP_FABS,
  NP_FLOOR,
  NP_CEIL,
  NP_TRUNC,
  NP_LOG2,
  NP_LOG10,
  NP_LOG1P,
  NP_EXPM1,
  NP_CBRT,
  NP_ASIN,
  NP_ARCSIN,
  NP_ACOS,
  NP_ARCCOS,
  NP_ATAN,
  NP_ARCTAN,
  NP_ASINH,
  NP_ARCSINH,
  NP_ACOSH,
  NP_ARCCOSH,
  NP_ATANH,
  NP_ARCTANH,
  NP_ABS,
  NP_EXP2,
  NP_SQUARE,
  NP_NEGATIVE,
  NP_POSITIVE,
  NP_IMAG,
  NP_RAD2DEG,
  NP_DEG2RAD,
  NP_RINT,
  NP_ROUND,
  NP_FIX,
  NP_SIGN,
  NP_SINC,
  NP_SPACING,
  NP_ANGLE,
  NP_RECIPROCAL,
  NP_NAN_TO_NUM,
  NP_I0,
  NP_BITWISE_INVERT,
  NP_BITWISE_COUNT,
  NP_ISFINITE,
  NP_ISINF,
  NP_ISNAN,
  NP_ISNEGINF,
  NP_ISPOSINF,
  NP_LOGICAL_NOT,
  NP_SIGNBIT,
  NP_ISCOMPLEX,
  NP_ISREAL,
  NP_ADD,
  NP_SUBTRACT,
  NP_MULTIPLY,
  NP_POWER,
  NP_DIVIDE,
  NP_FLOOR_DIVIDE,
  NP_MOD,
  NP_FMOD,
  NP_ARCTAN2,
  NP_COPYSIGN,
  NP_HYPOT,
  NP_MINIMUM,
  NP_MAXIMUM,
  NP_FMIN,
  NP_FMAX,
  NP_HEAVISIDE,
  NP_LDEXP,
  NP_NEXTAFTER,
  NP_LOGADDEXP,
  NP_LOGADDEXP2,
  NP_GCD,
  NP_LCM,
  NP_BITWISE_AND,
  NP_BITWISE_XOR,
  NP_BITWISE_OR,
  NP_LEFT_SHIFT,
  NP_RIGHT_SHIFT,
  NP_LESS,
  NP_LESS_EQUAL,
  NP_GREATER,
  NP_GREATER_EQUAL,
  NP_EQUAL,
  NP_NOT_EQUAL,
  NP_LOGICAL_AND,
  NP_LOGICAL_OR,
  NP_LOGICAL_XOR,
  NP_ISCLOSE
};

static Value np_scalar_math(int op, double x, double y, double imag, double rtol,
                            double atol) {
  switch (op) {
  case NP_SQRT:
    return zx(sqrt(x));
  case NP_EXP:
    return zx(exp(x));
  case NP_LOG:
    return zx(log(x));
  case NP_SIN:
    return zx(sin(x));
  case NP_COS:
    return zx(cos(x));
  case NP_TAN:
    return zx(tan(x));
  case NP_SINH:
    return zx(sinh(x));
  case NP_COSH:
    return zx(cosh(x));
  case NP_TANH:
    return zx(tanh(x));
  case NP_FABS:
    return zx(fabs(x));
  case NP_FLOOR:
    return zx(floor(x));
  case NP_CEIL:
    return zx(ceil(x));
  case NP_TRUNC:
    return zx(trunc(x));
  case NP_LOG2:
    return zx(log2(x));
  case NP_LOG10:
    return zx(log10(x));
  case NP_LOG1P:
    return zx(log1p(x));
  case NP_EXPM1:
    return zx(expm1(x));
  case NP_CBRT:
    return zx(cbrt(x));
  case NP_ASIN:
    return zx(asin(x));
  case NP_ARCSIN:
    return zx(asin(x));
  case NP_ACOS:
    return zx(acos(x));
  case NP_ARCCOS:
    return zx(acos(x));
  case NP_ATAN:
    return zx(atan(x));
  case NP_ARCTAN:
    return zx(atan(x));
  case NP_ASINH:
    return zx(asinh(x));
  case NP_ARCSINH:
    return zx(asinh(x));
  case NP_ACOSH:
    return zx(acosh(x));
  case NP_ARCCOSH:
    return zx(acosh(x));
  case NP_ATANH:
    return zx(atanh(x));
  case NP_ARCTANH:
    return zx(atanh(x));
  case NP_ABS:
    /* Complex magnitude: |a + bi| = hypot(a, b). */
    return imag != 0 ? zx(hypot(x, imag)) : zx(fabs(x));
  case NP_EXP2:
    return zx(exp2(x));
  case NP_SQUARE:
    return zx(x * x);
  case NP_NEGATIVE:
    return zx(-x);
  case NP_POSITIVE:
    return zx(x);
  case NP_IMAG:
    return zx(0);
  case NP_RAD2DEG:
    return zx(x * 180 / M_PI);
  case NP_DEG2RAD:
    return zx(x * M_PI / 180);
  case NP_RINT:
    return zx(np_even(x));
  case NP_ROUND:
    return zx(np_round(x, y));
  case NP_FIX:
    return zx(trunc(x));
  case NP_SIGN:
    return zx(isnan(x) ? x : (x > 0) - (x < 0));
  case NP_SINC:
    return zx(x == 0 ? 1 : sin(M_PI * x) / (M_PI * x));
  case NP_SPACING:
    return zx(nextafter(x, signbit(x) ? -INFINITY : INFINITY) - x);
  case NP_ANGLE:
    return zx(atan2(0, x));
  case NP_RECIPROCAL:
    return zx(1 / x);
  case NP_NAN_TO_NUM:
    return zx(isnan(x) ? 0 : isinf(x) ? copysign(1.7976931348623157e308, x) : x);
  case NP_I0:
    return zx(np_i0(x));
  case NP_BITWISE_INVERT:
    return zx(~(long long)x);
  case NP_BITWISE_COUNT:
    return zx(np_popcount(x));
  case NP_ISFINITE:
    return zx_bool(isfinite(x));
  case NP_ISINF:
    return zx_bool(isinf(x));
  case NP_ISNAN:
    return zx_bool(isnan(x));
  case NP_ISNEGINF:
    return zx_bool(isinf(x) && x < 0);
  case NP_ISPOSINF:
    return zx_bool(isinf(x) && x > 0);
  case NP_LOGICAL_NOT:
    return zx_bool(!x);
  case NP_SIGNBIT:
    return zx_bool(signbit(x));
  case NP_ISCOMPLEX:
    return zx_bool(imag != 0);
  case NP_ISREAL:
    return zx_bool(imag == 0);
  case NP_ADD:
    return imag != 0 ? zxv_record("real", zxv_number(x + y), "imag", zxv_number(imag))
                     : zx(x + y);
  case NP_SUBTRACT:
    return imag != 0 ? zxv_record("real", zxv_number(x - y), "imag", zxv_number(imag))
                     : zx(x - y);
  case NP_MULTIPLY:
    return imag != 0
               ? zxv_record("real", zxv_number(x * y), "imag", zxv_number(imag * y))
               : zx(x * y);
  case NP_POWER:
    return zx(pow(x, y));
  case NP_DIVIDE:
    return imag != 0
               ? zxv_record("real", zxv_number(x / y), "imag", zxv_number(imag / y))
               : zx(x / y);
  case NP_FLOOR_DIVIDE:
    return zx(floor(x / y));
  case NP_MOD:
    return zx(x - floor(x / y) * y);
  case NP_FMOD:
    return zx(fmod(x, y));
  case NP_ARCTAN2:
    return zx(atan2(x, y));
  case NP_COPYSIGN:
    return zx(copysign(x, y));
  case NP_HYPOT:
    return zx(hypot(x, y));
  case NP_MINIMUM:
    return zx(isnan(x) || isnan(y) ? NAN : fmin(x, y));
  case NP_MAXIMUM:
    return zx(isnan(x) || isnan(y) ? NAN : fmax(x, y));
  case NP_FMIN:
    return zx(fmin(x, y));
  case NP_FMAX:
    return zx(fmax(x, y));
  case NP_HEAVISIDE:
    return zx(isnan(x) ? x : x == 0 ? y : x > 0);
  case NP_LDEXP:
    return zx(ldexp(x, (int)y));
  case NP_NEXTAFTER:
    return zx(nextafter(x, y));
  case NP_LOGADDEXP:
    return zx(x == y ? x + log(2) : fmax(x, y) + log1p(exp(-fabs(x - y))));
  case NP_LOGADDEXP2:
    return zx(x == y ? x + 1 : fmax(x, y) + log2(1 + exp2(-fabs(x - y))));
  case NP_GCD:
    return zx(np_gcd(x, y));
  case NP_LCM:
    return zx(x && y ? fabs(x / np_gcd(x, y) * y) : 0);
  case NP_BITWISE_AND:
    return zx((long long)x & (long long)y);
  case NP_BITWISE_XOR:
    return zx((long long)x ^ (long long)y);
  case NP_BITWISE_OR:
    return zx((long long)x | (long long)y);
  case NP_LEFT_SHIFT:
    return zx(
        y < 0 || y >= 64 ? 0 : (long long)((unsigned long long)(long long)x << (int)y));
  case NP_RIGHT_SHIFT:
    return zx(y < 0 || y >= 64 ? (x < 0 ? -1 : 0) : ((long long)x >> (int)y));
  case NP_LESS:
    return zx_bool(x < y);
  case NP_LESS_EQUAL:
    return zx_bool(x <= y);
  case NP_GREATER:
    return zx_bool(x > y);
  case NP_GREATER_EQUAL:
    return zx_bool(x >= y);
  case NP_EQUAL:
    return zx_bool(x == y);
  case NP_NOT_EQUAL:
    return zx_bool(x != y);
  case NP_LOGICAL_AND:
    return zx_bool(x && y);
  case NP_LOGICAL_OR:
    return zx_bool(x || y);
  case NP_LOGICAL_XOR:
    return zx_bool(!!x != !!y);
  case NP_ISCLOSE:
    return zx_bool(
        x == y || (isfinite(x) && isfinite(y) && fabs(x - y) <= atol + rtol * fabs(y)));
  }
  py_throw("ValueError", "invalid ufunc");
  return zx_null();
}

static Value np_dims(Value obj) {
  return np_is_array(obj) ? zx_get(obj, "shape") : zx_array();
}

static Value np_operand(Value x) {
  if (!np_is_array(x) && zx_equal(zxv_typeof(zx_get(x, "__array__")), "function")) {
    return np_typed_array(x, zx_null(), 0);
  }
  return zxv_is_array(x) ? np_as_array(x) : x;
}

static Value np_element(Value a, Value shape, int i) {
  return np_is_array(a) ? zx_get(zx_get(a, "_data"),
                                 np_broadcast_offset(zx_get(a, "shape"), shape, i))
                        : a;
}

static Value np_elementwise(Value mode, Value args) {
  int op = zx_number(mode);
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value a = np_operand(py_require_arg(args, n, 0, kw, "x"));
  Value b = op >= NP_ADD     ? np_operand(py_require_arg(args, n, 1, kw, "y"))
            : op == NP_ROUND ? py_arg(args, n, 1, kw, "decimals", zx(0))
                             : zx(0);
  double rtol = zx_number(py_arg(args, n, 2, kw, "rtol", zx(1e-5))),
         atol = zx_number(py_arg(args, n, 3, kw, "atol", zx(1e-8)));
  Value shape = np_broadcast_shape(np_dims(a), np_dims(b)), data = zx_array();
  int length = zx_length(shape) ? np_shape_size(shape) : 1;
  int complex_out = 0;
  for (int i = 0; i < length; i++) {
    Value left = np_element(a, shape, i), right = np_element(b, shape, i);
    double x = zx_number(left), y = zx_number(right), imag = 0;
    if (!py_absent(left) && zx_equal(zxv_typeof(left), "object") &&
        !py_absent(zx_get(left, "imag"))) {
      x = zx_number(zx_get(left, "real"));
      imag = zx_number(zx_get(left, "imag"));
    }
    if (imag != 0 &&
        (op == NP_ADD || op == NP_SUBTRACT || op == NP_MULTIPLY || op == NP_DIVIDE)) {
      complex_out = 1;
    }
    Value v = np_scalar_math(op, x, y, imag, rtol, atol);
    if (!zx_length(shape)) {
      return v;
    }
    zx_set(data, i, v);
  }
  return np_make(data, shape,
                 zx(complex_out                                           ? "complex128"
                    : (op >= NP_ISFINITE && op < NP_ADD) || op >= NP_LESS ? "bool"
                                                                          : "float64"));
}

/* Ufuncs expose nin/nout/identity metadata on the bound function object;
 * a null identity means the ufunc has none, matching upstream None. */
static Value np_ufun(Value fn, int nin, Value identity) {
  zxv_set(fn, zxv_string("nin"), zxv_number(nin));
  zxv_set(fn, zxv_string("nout"), zxv_number(1));
  zxv_set(fn, zxv_string("identity"), py_absent(identity) ? zx_null() : identity);
  return fn;
}

static Value np_pair(Value mode, Value args) {
  Value x = np_operand(zx_get(args, 0)),
        y = zx_equal(mode, "divmod") ? np_operand(zx_get(args, 1)) : zx(0);
  Value shape = np_broadcast_shape(np_dims(x), np_dims(y)), left = zx_array(),
        right = zx_array();
  int length = zx_length(shape) ? np_shape_size(shape) : 1;
  for (int i = 0; i < length; i++) {
    double a = zx_number(np_element(x, shape, i)),
           b = zx_number(np_element(y, shape, i)), l, r;
    if (zx_equal(mode, "modf")) {
      l = modf(a, &r);
    } else if (zx_equal(mode, "frexp")) {
      int e = 0;
      l = frexp(a, &e);
      r = e;
    } else {
      l = floor(a / b);
      r = a - l * b;
    }
    if (!zx_length(shape)) {
      return py_tuple_from_array(zx_list(l, r));
    }
    zx_set(left, i, l);
    zx_set(right, i, r);
  }
  return py_tuple_from_array(zx_list(
      np_make(left, shape, zx("float64")),
      np_make(right, shape, zx(zx_equal(mode, "frexp") ? "int32" : "float64"))));
}
