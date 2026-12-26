/* What a function of each element gives: its type, its values and their text form. */

/* The type of a value that is no array, as NumPy sees it alone. */
static Value np_leaf_type(Value v) {
  const char *leaf = np_infer_leaf(v);
  return zx(leaf ? leaf : "object");
}

static int np_kind_rank(int kind) {
  const char *order = "b iu f c", *at = strchr(order, kind);
  return kind && at ? (int)(at - order) / 2 : 9;
}

/* The common type of two operands. A Python number takes the type of an array that can
 * hold its kind. */
static Value np_pair_type(Value a, Value b) {
  int left = np_is_array(a), right = np_is_array(b);
  Value x = left ? np_dtype_name(a) : np_leaf_type(a),
        y = right ? np_dtype_name(b) : np_leaf_type(b);
  if (left != right) {
    Value array = left ? x : y, number = left ? y : x;
    if (np_kind_rank(np_kind(number)) <= np_kind_rank(np_kind(array))) {
      return array;
    }
    if (np_kind(number) == 'c' && np_kind(array) == 'f' && np_dtype_bytes(array) <= 4) {
      return zx("complex64");
    }
    if (np_kind_rank(np_kind(number)) < 9) {
      return number;
    }
  }
  return np_promote(x, y);
}

static const char *np_ufunc_name(int op) {
  switch (op) {
  case NP_ADD:
    return "add";
  case NP_SUBTRACT:
    return "subtract";
  case NP_MULTIPLY:
    return "multiply";
  case NP_DIVIDE:
    return "divide";
  case NP_POWER:
    return "power";
  case NP_FLOOR_DIVIDE:
    return "floor_divide";
  case NP_MOD:
    return "remainder";
  case NP_BITWISE_AND:
    return "bitwise_and";
  case NP_BITWISE_OR:
    return "bitwise_or";
  case NP_BITWISE_XOR:
    return "bitwise_xor";
  case NP_BITWISE_INVERT:
    return "invert";
  case NP_LEFT_SHIFT:
    return "left_shift";
  case NP_RIGHT_SHIFT:
    return "right_shift";
  }
  return "ufunc";
}

static Value np_ufunc_type(int op, Value a, Value b) {
  Value name = op >= NP_ADD     ? np_pair_type(a, b)
               : np_is_array(a) ? np_dtype_name(a)
                                : np_leaf_type(a);
  int kind = np_kind(name), bytes = np_dtype_bytes(name);
  if ((op >= NP_ISFINITE && op < NP_ADD) || op >= NP_LESS) {
    return zx("bool");
  }
  switch (op) {
  case NP_BITWISE_COUNT:
    return zx("uint8");
  case NP_BITWISE_AND:
  case NP_BITWISE_OR:
  case NP_BITWISE_XOR:
  case NP_BITWISE_INVERT:
  case NP_LEFT_SHIFT:
  case NP_RIGHT_SHIFT:
    if (kind == 'f' || kind == 'c') {
      py_throw_val("TypeError",
                   zx_join("ufunc '", np_ufunc_name(op),
                           "' not supported for the input types, and the inputs could "
                           "not be safely coerced to any supported types according to "
                           "the casting rule ''safe''"));
    }
    return kind == 'b' && (op == NP_LEFT_SHIFT || op == NP_RIGHT_SHIFT) ? zx("int8")
                                                                        : name;
  case NP_SUBTRACT:
    if (kind == 'b') {
      py_throw("TypeError",
               "numpy boolean subtract, the `-` operator, is not supported, use the "
               "bitwise_xor, the `^` operator, or the logical_xor function instead.");
    }
    return name;
  case NP_NEGATIVE:
    if (kind == 'b') {
      py_throw(
          "TypeError",
          "The numpy boolean negative, the `-` operator, is not supported, use the "
          "`~` operator or the logical_not function instead.");
    }
    return name;
  case NP_ABS:
    return kind == 'c' ? zx(bytes == 8 ? "float32" : "float64") : name;
  case NP_POWER:
  case NP_FLOOR_DIVIDE:
  case NP_MOD:
  case NP_FMOD:
  case NP_SQUARE:
  case NP_SIGN:
    return kind == 'b' ? zx("int8") : name;
  case NP_ADD:
  case NP_MULTIPLY:
  case NP_MINIMUM:
  case NP_MAXIMUM:
  case NP_FMIN:
  case NP_FMAX:
  case NP_GCD:
  case NP_LCM:
  case NP_POSITIVE:
  case NP_CONJUGATE:
  case NP_FLOOR:
  case NP_CEIL:
  case NP_TRUNC:
  case NP_FIX:
  case NP_ROUND:
  case NP_RECIPROCAL:
  case NP_NAN_TO_NUM:
    return name;
  case NP_IMAG:
  case NP_REAL:
    return kind == 'c' ? zx(bytes == 8 ? "float32" : "float64") : name;
  }
  if (kind == 'f') {
    return name;
  }
  if (kind == 'c') {
    return op == NP_ANGLE || op == NP_FABS ? zx("float64") : name;
  }
  if (op >= NP_ADD) {
    return zx("float64");
  }
  return zx(bytes == 1 ? "float16" : bytes == 2 ? "float32" : "float64");
}

static double complex np_complex(Value v) {
  return py_absent(v) || !zx_equal(zxv_typeof(v), "object") || py_is_float(v)
             ? zx_number(v)
             : zx_number(zx_get(v, "real")) + I * zx_number(zx_get(v, "imag"));
}

static Value np_complex_value(double complex z) {
  return zx_props("real", creal(z), "imag", cimag(z));
}

/* Functions of complex numbers, or undefined where only the real part counts. */
static Value np_complex_math(int op, double complex x, double complex y) {
  switch (op) {
  case NP_ADD:
    return np_complex_value(x + y);
  case NP_SUBTRACT:
    return np_complex_value(x - y);
  case NP_MULTIPLY:
    return np_complex_value(x * y);
  case NP_DIVIDE: {
    double c = creal(y), d = cimag(y), a = creal(x), b = cimag(x);
    if (fabs(c) >= fabs(d)) {
      double ratio = d / c, scale = 1 / (c + d * ratio);
      return np_complex_value((a + b * ratio) * scale + I * ((b - a * ratio) * scale));
    }
    double ratio = c / d, scale = 1 / (c * ratio + d);
    return np_complex_value((a * ratio + b) * scale + I * ((b * ratio - a) * scale));
  }
  case NP_POWER: {
    double n = creal(y);
    if (!cimag(y) && n == floor(n) && fabs(n) <= 100) {
      double complex out = 1, base = x;
      for (int k = (int)fabs(n); k; k >>= 1) {
        out = k & 1 ? out * base : out;
        base *= base;
      }
      return n < 0 ? np_complex_math(NP_DIVIDE, 1, out) : np_complex_value(out);
    }
    return np_complex_value(cexp(y * clog(x)));
  }
  case NP_NEGATIVE:
    return np_complex_value(-x);
  case NP_SQUARE:
    return np_complex_value(x * x);
  case NP_SQRT:
    return np_complex_value(csqrt(x));
  case NP_EXP:
    return np_complex_value(cexp(x));
  case NP_LOG:
    return np_complex_value(clog(x));
  case NP_ANGLE:
    return zx(atan2(cimag(x), creal(x)));
  case NP_IMAG:
    return zx(cimag(x));
  case NP_REAL:
    return zx(creal(x));
  case NP_POSITIVE:
    return np_complex_value(x);
  case NP_CONJUGATE:
    return np_complex_value(conj(x));
  case NP_EQUAL:
    return zx_bool(creal(x) == creal(y) && cimag(x) == cimag(y));
  case NP_NOT_EQUAL:
    return zx_bool(creal(x) != creal(y) || cimag(x) != cimag(y));
  }
  return zx_undefined();
}

static Value np_text_math(int op, Value x, Value y) {
  int texts = zxv_is_string(x) && zxv_is_string(y);
  if (op == NP_EQUAL || op == NP_NOT_EQUAL) {
    return zx_bool((texts && zx_equal(x, y)) == (op == NP_EQUAL));
  }
  if (texts && op == NP_ADD) {
    return zx_join(x, y);
  }
  if (!texts || op < NP_LESS || op > NP_GREATER_EQUAL) {
    py_throw_val("TypeError", zx_join("ufunc '", np_ufunc_name(op),
                                      "' did not contain a loop with signature "
                                      "matching types"));
  }
  int less = zxv_less_equal(x, y), more = zxv_less_equal(y, x);
  return zx_bool(op == NP_LESS         ? !more
                 : op == NP_LESS_EQUAL ? less
                 : op == NP_GREATER    ? !less
                                       : more);
}

/* The value V of a function as an element of type NAME. */
static Value np_settle(Value name, Value v) {
  int kind = np_kind(name);
  if (kind == 'i' || kind == 'u') {
    return isfinite(zx_number(v)) ? np_cast_one(name, v) : zx(0);
  }
  if (kind == 'f' && np_dtype_bytes(name) < 8) {
    return zx(np_narrow(name, zx_number(v)));
  }
  return kind == 'b' && !zx_equal(zxv_typeof(v), "boolean") ? zx_bool(zx_truth(v)) : v;
}

static Value np_elementwise(Value mode, Value args) {
  int op = zx_number(mode), binary = op >= NP_ADD;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value a = np_operand(py_require_arg(args, n, 0, kw, "x"));
  Value b = binary           ? np_operand(py_require_arg(args, n, 1, kw, "y"))
            : op == NP_ROUND ? py_arg(args, n, 1, kw, "decimals", zx(0))
                             : zx(0);
  double rtol = zx_number(py_arg(args, n, 2, kw, "rtol", zx(1e-5))),
         atol = zx_number(py_arg(args, n, 3, kw, "atol", zx(1e-8)));
  Value shape = np_broadcast_shape(np_dims(a), np_dims(b)), out = zx_array();
  int length = zx_length(shape) ? np_shape_size(shape) : 1, left = np_is_array(a),
      right = np_is_array(b);
  if ((op == NP_EQUAL || op == NP_NOT_EQUAL) && py_absent(b)) {
    for (int i = 0; i < length; i++) {
      zxv_append(out, zx_bool(op == NP_NOT_EQUAL));
    }
    return zx_length(shape) ? np_make(out, shape, zx("bool")) : zx_get(out, 0);
  }
  Value type = np_ufunc_type(op, a, b), xs = left ? zx_get(a, "_data") : zx_list(a),
        ys = right ? zx_get(b, "_data") : zx_list(b);
  int same = np_same_shape(np_dims(a), shape), like = np_same_shape(np_dims(b), shape),
      text = binary && (np_kind(np_leaf_type(zx_get(xs, 0))) == 'U' ||
                        np_kind(np_leaf_type(zx_get(ys, 0))) == 'U'),
      complex_in = np_kind(type) == 'c' || (left && np_kind(np_dtype_name(a)) == 'c') ||
                   (right && np_kind(np_dtype_name(b)) == 'c') ||
                   np_kind(np_leaf_type(zx_get(xs, 0))) == 'c' ||
                   np_kind(np_leaf_type(zx_get(ys, 0))) == 'c';
  int whole = strchr("iu", np_kind(type)) != NULL, flip = np_kind(type) == 'b';
  if (text && op == NP_ADD) {
    type = zx("str");
  }
  for (int i = 0; i < length; i++) {
    Value l = zx_get(xs, !left  ? 0
                         : same ? i
                                : np_broadcast_offset(np_dims(a), shape, i)),
          r = zx_get(ys, !right ? 0
                         : like ? i
                                : np_broadcast_offset(np_dims(b), shape, i)),
          v = zx_undefined();
    if (text) {
      v = np_text_math(op, l, r);
    } else if (complex_in) {
      v = np_complex_math(op, np_complex(l), np_complex(r));
    } else if (flip && op == NP_BITWISE_INVERT) {
      v = zx_bool(!zx_truth(l));
    }
    if (zx_equal(v, zx_undefined())) {
      double x = complex_in ? creal(np_complex(l)) : zx_number(l),
             y = complex_in ? creal(np_complex(r)) : zx_number(r);
      if (whole && op == NP_POWER && y < 0) {
        py_throw("ValueError", "Integers to negative integer powers are not allowed.");
      }
      v = np_settle(
          type,
          np_scalar_math(op, x, y, complex_in ? cimag(np_complex(l)) : 0, rtol, atol));
    }
    if (!zx_length(shape)) {
      return np_scalar(type, v);
    }
    zxv_append(out, v);
  }
  return np_make(out, shape, type);
}

/* Ufuncs expose nin/nout/identity metadata on the bound function object;
 * a null identity means the ufunc has none, matching upstream None. */
static Value np_ufun(Value fn, int nin, Value identity) {
  zxv_set(fn, zxv_string("nin"), zxv_number(nin));
  zxv_set(fn, zxv_string("nout"), zxv_number(1));
  zx_set(fn, "nargs", nin + 1);
  zx_set(fn, "signature", zx_null());
  zxv_set(fn, zxv_string("identity"), py_absent(identity) ? zx_null() : identity);
  return fn;
}

static Value np_pair(Value mode, Value args) {
  int divide = zx_equal(mode, "divmod");
  Value x = np_operand(zx_get(args, 0)),
        y = divide ? np_operand(zx_get(args, 1)) : zx(0);
  Value shape = np_broadcast_shape(np_dims(x), np_dims(y)), left = zx_array(),
        right = zx_array();
  Value type = divide ? np_ufunc_type(NP_MOD, x, y) : np_ufunc_type(NP_SQRT, x, y),
        other = zx_equal(mode, "frexp") ? zx("int32") : type;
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
      l = np_floor_divide(a, b);
      r = np_remainder(a, b);
    }
    Value first = np_settle(type, zx(l)), second = np_settle(other, zx(r));
    if (!zx_length(shape)) {
      return py_tuple_from_array(
          zx_list(np_scalar(type, first), np_scalar(other, second)));
    }
    zxv_append(left, first);
    zxv_append(right, second);
  }
  return py_tuple_from_array(
      zx_list(np_make(left, shape, type), np_make(right, shape, other)));
}

/* Complex numbers whose imaginary parts are all rounding errors become real. */
static Value np_real_if_close(Value self, Value args) {
  (void)self;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value a = np_operand(py_require_arg(args, n, 0, kw, "a"));
  double tol = zx_number(py_arg(args, n, 1, kw, "tol", zx(100)));
  Value imag = np_elementwise(zx(NP_IMAG), zx_list(a)),
        parts = np_is_array(imag) ? zx_get(imag, "_data") : zx_list(imag);
  if (tol > 1) {
    tol *= 2.220446049250313e-16;
  }
  for (int i = 0; i < zx_length(parts); i++) {
    if (!(fabs(zx_number(zx_get(parts, i))) < tol)) {
      return a;
    }
  }
  return np_elementwise(zx(NP_REAL), zx_list(a));
}
