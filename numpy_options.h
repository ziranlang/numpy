/* Option dictionaries are snapshots. Entering a context saves the previous
 * state and exiting it restores the exact settings, including nested calls. */
static Value np_print_options, np_errors, np_error_handler;
static int np_bufsize;

static void np_init_options(void) {
  np_print_options = zx_props(
      "edgeitems", 3, "threshold", 1000, "floatmode", "maxprec", "precision", 8,
      "suppress", zx_bool(0), "linewidth", 75, "nanstr", "nan", "infstr", "inf", "sign",
      "-", "formatter", zx_null(), "legacy", zx_bool(0), "override_repr", zx_null());
  np_errors =
      zx_props("divide", "warn", "over", "warn", "under", "ignore", "invalid", "warn");
  np_error_handler = zx_null();
  np_bufsize = 8192;
}

static Value np_snapshot(Value src) {
  Value keys = zxv_keys(src), obj = zx_object();
  for (int j = 0; j < zx_length(keys); j++) {
    Value k = zx_get(keys, j);
    zx_set(obj, k, zx_get(src, k));
  }
  return obj;
}

static Value np_options(Value op, Value args);

static Value np_enter(Value ctx, Value args) {
  (void)args;
  int print = zx_truth(zx_get(ctx, "print"));
  zx_set(ctx, "previous", print ? np_print_options : np_errors);
  np_options(zx(print ? "set_printoptions" : "seterr"), zx_get(ctx, "args"));
  return print ? np_snapshot(np_print_options) : zx_null();
}

static Value np_exit(Value ctx, Value args) {
  (void)args;
  if (zx_truth(zx_get(ctx, "print"))) {
    np_print_options = zx_get(ctx, "previous");
  } else {
    np_errors = zx_get(ctx, "previous");
  }
  return zx_null();
}

static Value np_options(Value op, Value args) {
  Value kw;
  int n = py_split_args(args, &kw);
  Value x = zx_get(args, 0);
  if (zx_equal(op, "get_printoptions")) {
    return np_snapshot(np_print_options);
  }
  if (zx_equal(op, "geterr")) {
    return np_snapshot(np_errors);
  }
  if (zx_equal(op, "geterrcall")) {
    return np_error_handler;
  }
  if (zx_equal(op, "getbufsize")) {
    return zx(np_bufsize);
  }
  if (zx_equal(op, "setbufsize")) {
    int old = np_bufsize, size = zx_number(x);
    if (size < 16 || size > 16000000 || size % 16) {
      py_throw("ValueError", "invalid buffer size");
    }
    np_bufsize = size;
    return zx(old);
  }
  if (zx_equal(op, "seterrcall")) {
    Value prev = np_error_handler;
    if (!py_absent(x) && !zx_equal(zxv_typeof(x), "function") &&
        !zx_equal(zxv_typeof(zx_get(x, "write")), "function")) {
      py_throw("ValueError", "expected callable or writable object");
    }
    np_error_handler = x;
    return prev;
  }
  if (zx_equal(op, "printoptions") || zx_equal(op, "errstate")) {
    Value ctx = zx_props("print", zx_bool(zx_equal(op, "printoptions")), "args", args);
    return zx_props("__enter__", zxv_bind(np_enter, ctx), "__exit__",
                    zxv_bind(np_exit, ctx));
  }
  if (zx_equal(op, "seterr")) {
    Value prev = np_errors, next = np_snapshot(prev);
    const char *const keys[] = {"divide", "over", "under", "invalid"};
    Value all = py_arg(args, n, 0, kw, "all", zx_null());
    for (int i = 0; i < 4; i++) {
      Value mode = py_arg(args, n, i + 1, kw, keys[i], all);
      if (!py_absent(mode)) {
        if (zxv_index(zx_list("ignore", "warn", "raise", "call", "print", "log"), mode,
                      0) < 0) {
          py_throw("ValueError", "invalid floating point error mode");
        }
        zx_set(next, keys[i], mode);
      }
    }
    np_errors = next;
    return prev;
  }
  const char *const names[] = {"precision", "threshold", "edgeitems", "linewidth",
                               "suppress",  "nanstr",    "infstr",    "formatter",
                               "sign",      "floatmode", "legacy",    "override_repr"};
  Value next = np_snapshot(np_print_options);
  for (int i = 0; i < 12; i++) {
    Value v = py_arg(args, n, i, kw, names[i], zx_null());
    if (!py_absent(v)) {
      zx_set(next, names[i], v);
    }
  }
  np_print_options = next;
  return zx_null();
}

static Value np_base(double value, int radix, int padding, int binary, int width) {
  if (radix < 2 || radix > 36) {
    py_throw("ValueError", "invalid base");
  }
  char buf[70];
  int end = 69, neg = value < 0;
  buf[end] = 0;
  uint64_t v = (uint64_t)fabs(value);
  if (binary && width > 0 && neg) {
    if (width < 64 && v > ((uint64_t)1 << (width - 1))) {
      py_throw("ValueError", "insufficient width");
    }
    v = (uint64_t)0 - v;
    if (width < 64) {
      v &= ((uint64_t)1 << width) - 1;
    }
    neg = 0;
  }
  do {
    buf[--end] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[v % radix];
    v /= radix;
  } while (v);
  int len = 69 - end;
  if (binary && width > 0 && width < len) {
    py_throw("ValueError", "insufficient width");
  }
  int count = binary ? (width > len ? width - len : 0) : padding;
  return zx_join(neg ? "-" : "", zxv_repeat(zx("0"), count > 0 ? count : 0), buf + end);
}

static Value np_float_text(double x, int precision, int scientific) {
  if (!isfinite(x)) {
    return isnan(x) ? zx_get(np_print_options, "nanstr")
                    : zx_join(x < 0 ? "-" : "", zx_get(np_print_options, "infstr"));
  }
  if (precision > 100 || precision < 0) {
    py_throw("ValueError", "invalid precision");
  }
  /* Exact decimal digits rounded once, ties to even; zero takes no sign. */
  int exp = 0;
  Value dec;
  if (scientific) {
    char digits[ZIRAN_EXACT_DIGITS];
    int count = np_round_digits(fabs(x), precision + 1, digits, &exp);
    dec = np_mantissa_text(digits, count, precision);
    if (x < 0) {
      dec = zx_join("-", dec);
    }
  } else {
    char text[512];
    snprintf(text, sizeof text, "%.*f", precision, x == 0 ? 0.0 : x);
    dec = zx(text);
  }
  int end = zx_length(dec);
  if (precision) {
    while (end > 0 && zx_char_code(dec, end - 1) == '0') {
      end--;
    }
  }
  Value prefix = zxv_units(dec, 0, end);
  if (!scientific) {
    return prefix;
  }
  char exponent[16];
  snprintf(exponent, sizeof exponent, "e%c%02d", exp < 0 ? '-' : '+', abs(exp));
  return zx_join(prefix, exponent);
}

static Value np_render(Value data, Value dims, int depth, int *pos, int repr,
                       int floating, int precision, Value sep) {
  Value parts = zx_array();
  int width = np_dim(dims, depth);
  for (int j = 0; j < width; j++) {
    Value item;
    if (depth + 1 < zx_length(dims)) {
      item = np_render(data, dims, depth + 1, pos, repr, floating, precision, sep);
    } else {
      Value v = zx_get(data, (*pos)++);
      item = floating ? np_float_text(zx_number(v), precision, 0) : zx_text(v);
    }
    zx_set(parts, j, item);
  }
  Value join = depth + 1 == zx_length(dims)
                   ? sep
                   : zx_join(repr ? ",\n" : "\n",
                             zxv_repeat(zx(" "), depth + 1 + (repr ? 6 : 0)));
  return zx_join("[", py_join(join, parts), "]");
}

static Value np_format(Value op, Value args) {
  Value kw;
  int n = py_split_args(args, &kw);
  Value x = zx_get(args, 0);
  if (zx_equal(op, "binary_repr")) {
    return np_base(zx_number(x), 2, 0, 1,
                   zx_number(py_arg(args, n, 1, kw, "width", zx(0))));
  }
  if (zx_equal(op, "base_repr")) {
    return np_base(zx_number(x), zx_number(py_arg(args, n, 1, kw, "base", zx(2))),
                   zx_number(py_arg(args, n, 2, kw, "padding", zx(0))), 0, 0);
  }
  if (zxv_starts_with(op, zx("format_float"))) {
    return np_float_text(zx_number(x),
                         zx_number(py_arg(args, n, 1, kw, "precision", zx(15))),
                         zx_equal(op, "format_float_scientific"));
  }
  Value a = np_as_array(x), dims = np_dims(a), data = zx_get(a, "_data");
  int p = 0, repr = zx_equal(op, "array_repr"),
      precision = zx_number(
          py_arg(args, n, 2, kw, "precision", zx_get(np_print_options, "precision"))),
      floating = np_kind(np_dtype_name(a)) == 'f';
  Value sep = py_arg(args, n, 4, kw, "separator", zx(repr ? ", " : " "));
  Value text = zx_length(dims)
                   ? np_render(data, dims, 0, &p, repr, floating, precision, sep)
                   : zx_text(zx_get(data, 0));
  return repr ? zx_join("array(", text, ")") : text;
}
