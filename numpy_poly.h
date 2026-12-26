/* Descending coefficients for the module-level functions, ascending for
 * numpy.polynomial.polynomial. Both use Horner evaluation. */
static Value np_poly_eval(Value coeff, Value x, int ascending) {
  Value type = np_dtype_name(np_as_array(coeff));
  coeff = np_flat(coeff);
  Value a = np_as_array(x), data = zx_get(a, "_data"), out = zx_array();
  int n = zx_length(coeff);
  for (int i = 0; i < zx_length(data); i++) {
    double v = 0;
    for (int j = 0; j < n; j++) {
      v = v * np_at(data, i) + np_at(coeff, ascending ? n - 1 - j : j);
    }
    zx_set(out, i, v);
  }
  type = np_promote(type, np_dtype_name(a));
  return zx_length(np_dims(a)) ? np_make(out, np_dims(a), type)
                               : np_scalar(type, zx_get(out, 0));
}

static Value np_poly_call(Value coeff, Value args) {
  return np_poly_eval(coeff, zx_get(args, 0), 0);
}

static Value np_coeff(Value a) {
  if (!py_absent(a) && !py_absent(zx_get(a, "coeffs"))) {
    a = zx_get(a, "coeffs");
  }
  return np_as_array(a);
}

static Value np_poly_trim(Value a) {
  int i = 0;
  while (i + 1 < zx_length(a) && np_at(a, i) == 0) {
    i++;
  }
  return zxv_range(a, i, zx_length(a) - i);
}

static Value np_polynomial(Value op, Value args);

static Value np_poly_member(Value context, Value args) {
  Value op = zx_get(context, 0), coeff = zx_get(context, 1),
        variable = zx_get(context, 2);
  Value result = np_polynomial(op, py_list_concat(zx_list(coeff), args));
  if (zx_equal(op, "roots")) {
    return result;
  }
  return np_polynomial(zx("poly1d"), zx_list(result, zx_bool(0), variable));
}

static Value np_polynomial(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1), source = np_coeff(x),
        a = zx_get(source, "_data"), type = np_dtype_name(source), out = zx_array();
  int n = zx_length(a);
  if (zx_equal(op, "series")) {
    return np_poly_eval(np_coeff(y), x, 1);
  }
  if (zx_equal(op, "polyval")) {
    return np_poly_eval(source, y, 0);
  }
  if (zx_equal(op, "polyfit")) {
    int deg = zx_number(py_require_arg(args, argc, 2, kw, "deg"));
    if (deg < 0 || !n) {
      py_throw("ValueError", "invalid polynomial fit");
    }
    Value matrix = zx_array();
    for (int i = 0; i < n; i++) {
      Value row = zx_array();
      double power = 1;
      for (int j = deg; j >= 0; j--) {
        zx_set(row, j, power);
        power *= np_at(a, i);
      }
      zx_set(matrix, i, row);
    }
    return zx_get(la_spectral(zx(LA_LSTSQ), zx_list(matrix, y)), 0);
  }
  if (zx_equal(op, "poly")) {
    out = zx_list(1);
    if (!n) {
      return zx(1);
    }
    if (zx_length(np_dims(np_operand(x))) == 2) {
      a = np_flat(la_eigen(zx(LA_VALS), zx_list(x)));
    }
    for (int i = 0; i < zx_length(a); i++) {
      out = np_flat(np_convolution(out, zx_list(1, -np_at(a, i)), zx("full"), 0));
    }
    return np_vector(out);
  }
  if (zx_equal(op, "roots")) {
    a = np_poly_trim(a);
    int degree = zx_length(a) - 1;
    if (degree < 1) {
      return np_vector(out);
    }
    double lead = np_at(a, 0);
    for (int i = 0; i < degree; i++) {
      Value row = zx_array();
      for (int j = 0; j < degree; j++) {
        zx_set(row, j, !i ? -np_at(a, j + 1) / lead : i == j + 1 ? 1 : 0);
      }
      zx_set(out, i, row);
    }
    return la_eigen(zx(LA_VALS), zx_list(out));
  }
  if (zx_equal(op, "poly1d")) {
    if (zx_truth(y)) {
      a = np_flat(np_polynomial(zx("poly"), zx_list(x)));
      type = zx("float64");
    }
    a = np_poly_trim(a);
    if (!zx_length(a)) {
      a = zx_list(0);
    }
    Value coeff = np_vector_of(a, type);
    int order = zx_length(a) - 1;
    Value polynomial = zx_props(
        "c", coeff, "coef", coeff, "coeffs", coeff, "coefficients", coeff, "order",
        order, "o", order, "variable", py_arg(args, argc, 2, kw, "variable", zx("x")),
        "__call__", zxv_bind(np_poly_call, coeff));
    Value variable = zx_get(polynomial, "variable");
    Value roots = zxv_bind(np_poly_member, zx_list("roots", coeff, variable));
    zxv_define_property(polynomial, zx("r"), zx_props("get", roots));
    zxv_define_property(polynomial, zx("roots"), zx_props("get", roots));
    zx_set(polynomial, "deriv",
           zxv_bind(np_poly_member, zx_list("polyder", coeff, variable)));
    zx_set(polynomial, "integ",
           zxv_bind(np_poly_member, zx_list("polyint", coeff, variable)));
    return polynomial;
  }
  if (zx_equal(op, "polyint") || zx_equal(op, "polyder")) {
    int integral = zx_equal(op, "polyint"),
        m = zx_number(py_arg(args, argc, 1, kw, "m", zx(1)));
    Value k = py_arg(args, argc, 2, kw, "k", zx(0));
    if (m < 0) {
      py_throw("ValueError", "negative order");
    }
    for (int i = 0; i < m; i++) {
      out = zx_array();
      n = zx_length(a);
      for (int j = 0; j < (integral ? n : n - 1); j++) {
        zx_set(out, j, integral ? np_at(a, j) / (n - j) : np_at(a, j) * (n - 1 - j));
      }
      if (integral) {
        zx_set(out, n, zxv_is_array(k) ? zx_get(k, i) : k);
      }
      a = out;
    }
    return np_vector_of(a, integral ? zx("float64") : type);
  }
  Value other = np_coeff(y), b = zx_get(other, "_data");
  type = np_promote(type, np_dtype_name(other));
  int m = zx_length(b);
  if (zx_equal(op, "polymul")) {
    return np_convolution(np_vector_of(np_poly_trim(a), np_dtype_name(source)),
                          np_vector_of(np_poly_trim(b), np_dtype_name(other)),
                          zx("full"), 0);
  }
  if (zx_equal(op, "polydiv")) {
    Value rem = py_list_copy(a);
    if (!m || !np_at(b, 0)) {
      py_throw("ZeroDivisionError", "leading coefficient of divisor is zero");
    }
    for (int i = 0; i <= n - m; i++) {
      double q = np_at(rem, i) / np_at(b, 0);
      zx_set(out, i, q);
      for (int j = 0; j < m; j++) {
        zx_set(rem, i + j, np_at(rem, i + j) - q * np_at(b, j));
      }
    }
    if (!zx_length(out)) {
      out = zx_list(0);
    }
    int offset = 0;
    while (offset < n - 1 && fabs(np_at(rem, offset)) < 1e-8) {
      offset++;
    }
    return py_tuple_from_array(zx_list(
        np_vector(out), np_vector(zxv_range(rem, offset, zx_length(rem) - offset))));
  }
  int size = n > m ? n : m;
  for (int i = 0; i < size; i++) {
    double u = i < size - n ? 0 : np_at(a, i - size + n),
           v = i < size - m ? 0 : np_at(b, i - size + m);
    zx_set(out, i, zx_equal(op, "polysub") ? u - v : u + v);
  }
  return np_vector_of(out, type);
}

static Value np_poly_namespace(void) {
  return zx_props("polynomial",
                  zx_props("polyval", zxv_bind(np_polynomial, zx("series"))));
}
