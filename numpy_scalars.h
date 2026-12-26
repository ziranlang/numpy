/* Unbound NumPy scalar methods take the receiver as their first argument.
 * Primitive ZX numbers erase width, so retain the constructor's dtype in the
 * descriptor and use the same rank-zero kernels as ndarray. */
static Value np_scalar_dtype(Value owner, Value v) {
  if (zx_equal(owner, "record") || zx_equal(owner, "void")) {
    return zx("void");
  }
  if (zx_equal(owner, "object")) {
    return np_leaf_type(v);
  }
  if (np_dtype_bytes(owner) || zx_equal(owner, "bool") || zx_equal(owner, "str") ||
      zx_equal(owner, "bytes")) {
    return owner;
  }
  if (zx_equal(owner, "unsignedinteger")) {
    return zx("uint64");
  }
  if (zx_equal(owner, "floating")) {
    return zx("float64");
  }
  if (zx_equal(owner, "complexfloating")) {
    return zx("complex128");
  }
  return np_leaf_type(v);
}

static Value np_scalar_raw(Value a, Value args) {
  (void)args;
  return nio_raw(a);
}

static Value np_scalar_member(Value ctx, Value args) {
  Value owner = zx_get(ctx, 0), op = zx_get(ctx, 1),
        v = py_require_arg(args, zx_length(args), 0, zx_null(), "self");
  Value type = np_scalar_dtype(owner, v), rest = zx_array();
  for (int i = 1; i < zx_length(args); i++) {
    zxv_append(rest, zx_get(args, i));
  }
  if (zx_equal(op, "itemset")) {
    py_throw("AttributeError", "`itemset` was removed from scalar types in NumPy 2.0 "
                               "because scalars are immutable.");
  }
  if (zx_equal(op, "ptp")) {
    py_throw("AttributeError", "`ptp` was removed from scalar types in NumPy 2.0. For "
                               "a scalar, the range of values always equals 0.");
  }
  if (zx_equal(op, "newbyteorder")) {
    py_throw("AttributeError",
             "`newbyteorder` was removed from scalar types in NumPy 2.0. Use "
             "`sc.view(sc.dtype.newbyteorder(order))` instead.");
  }
  int date = zx_equal(owner, "datetime64") || zx_equal(owner, "timedelta64");
  int binary = zx_equal(type, "bytes") || zx_equal(type, "void");
  if (date || binary || zx_equal(type, "str")) {
    if (zx_equal(op, "round")) {
      py_throw("TypeError", "ufunc 'rint' not supported for the input types");
    }
    if (zx_equal(op, "conj") || zx_equal(op, "conjugate") || zx_equal(op, "real")) {
      return v;
    }
    if (zx_equal(op, "all") || zx_equal(op, "any")) {
      return zx_bool(date ? zx_truth(zx_get(v, "_ticks")) : zx_truth(v));
    }
  }
  if (date || binary) {
    if (zx_equal(op, "T")) {
      return v;
    }
    if (zx_equal(op, "copy") || zx_equal(op, "squeeze") ||
        (!zx_length(rest) && (zx_equal(op, "view") || zx_equal(op, "transpose")))) {
      return v;
    }
    if (zx_equal(op, "to_device") && zx_equal(zx_get(rest, 0), "cpu")) {
      return v;
    }
    if (zx_equal(op, "argmin") || zx_equal(op, "argmax")) {
      return zx(0);
    }
    if (date) {
      if (zx_equal(op, "dtype")) {
        return zx_get(v, "dtype");
      }
      if (zx_equal(op, "min") || zx_equal(op, "max")) {
        return v;
      }
      if (zx_equal(op, "imag")) {
        Value name = zx_get(zx_get(v, "dtype"), "name");
        return np_dates(owner,
                        zx_list(0, zxv_units(name, zx_length(owner) + 1,
                                             zx_length(name) - zx_length(owner) - 2)));
      }
      if (zx_equal(op, "astype")) {
        return np_date_cast(v, rest);
      }
      type = zx("int64");
      v = zx_get(v, "_ticks");
    } else {
      int width = zx_length(v);
      if (zx_equal(op, "dtype")) {
        Value dtype = np_descriptor(type);
        zx_set(dtype, "name", zx_join(type, np_int_text(width * 8)));
        zx_set(dtype, "itemsize", width);
        return dtype;
      }
      if (zx_equal(op, "flags") && zx_equal(type, "void")) {
        return zx_props("owndata", zx_bool(1), "writeable", zx_bool(1), "aligned",
                        zx_bool(1), "c_contiguous", zx_bool(1), "f_contiguous",
                        zx_bool(1));
      }
      if (zx_equal(op, "nbytes") || zx_equal(op, "itemsize")) {
        return zx(width);
      }
      if (zx_equal(op, "tobytes") || zx_equal(op, "tostring") || zx_equal(op, "item") ||
          zx_equal(op, "tolist")) {
        return v;
      }
      if (zx_equal(op, "imag")) {
        return zxv_new_bytes(zx(zx_equal(type, "bytes") ? 0 : width));
      }
    }
  }
  if (zx_equal(op, "as_integer_ratio")) {
    double x = zx_number(v), den = 1;
    if (!isfinite(x)) {
      py_throw(isnan(x) ? "ValueError" : "OverflowError",
               "cannot convert non-finite float to integer ratio");
    }
    while (trunc(x) != x && isfinite(den)) {
      x *= 2;
      den *= 2;
    }
    if (!isfinite(den)) {
      py_throw("OverflowError", "denominator exceeds numeric range");
    }
    return py_tuple_from_array(zx_list(x, den));
  }
  if (zx_equal(op, "bit_count")) {
    return zx(np_popcount(zx_number(v)));
  }
  if (zx_equal(op, "is_integer")) {
    return zx_bool(isfinite(zx_number(v)) && trunc(zx_number(v)) == zx_number(v));
  }
  if (zx_equal(op, "numerator") || zx_equal(op, "T")) {
    return v;
  }
  if (zx_equal(op, "denominator")) {
    return zx(1);
  }
  if (zx_equal(op, "diagonal") || zx_equal(op, "trace")) {
    py_throw("ValueError", "diag requires an array of at least two dimensions");
  }
  if (zx_equal(op, "nonzero")) {
    py_throw("ValueError", "Calling nonzero on 0d arrays is not allowed. Use "
                           "np.atleast_1d(scalar).nonzero() instead.");
  }
  if (zx_equal(op, "setfield")) {
    py_throw("TypeError", "Can't set fields in a non-void array scalar.");
  }
  if (zx_equal(op, "searchsorted")) {
    py_throw("ValueError", "object of too small depth for desired array");
  }
  if (zx_equal(op, "sort")) {
    py_throw("AxisError", "axis -1 is out of bounds for array of dimension 0");
  }
  if (zx_equal(op, "swapaxes")) {
    char message[100];
    snprintf(message, sizeof message,
             "axis1: axis %.0f is out of bounds for array of dimension 0",
             zx_number(zx_get(rest, 0)));
    py_throw("AxisError", message);
  }
  if (zx_equal(op, "choose") &&
      (np_kind(type) == 'f' || np_kind(type) == 'c' || zx_equal(type, "uint64"))) {
    py_throw("TypeError", "cannot cast scalar to an integer index");
  }
  if (zx_equal(op, "round") && zx_equal(type, "bool")) {
    type = zx("float16");
  }
  /* A single complex sample has no ordering ambiguity and no spread.
   * Preserve both components even for frontends with primitive numbers. */
  if (np_kind(type) == 'c' && !zx_length(rest)) {
    double complex z = np_complex(v);
    if (zx_equal(op, "argmin") || zx_equal(op, "argmax")) {
      return zx(0);
    }
    if (zx_equal(op, "min") || zx_equal(op, "max") || zx_equal(op, "prod") ||
        zx_equal(op, "sum") || zx_equal(op, "mean")) {
      return v;
    }
    if (zx_equal(op, "std") || zx_equal(op, "var")) {
      return zx(isfinite(creal(z)) && isfinite(cimag(z)) ? 0.0 : NAN);
    }
    if (zx_equal(op, "all") || zx_equal(op, "any")) {
      return zx_bool(z != 0);
    }
    if (zx_equal(op, "cumprod") || zx_equal(op, "cumsum")) {
      return np_vector_of(zx_list(np_complex_value(z)), type);
    }
    if (zx_equal(op, "round")) {
      return np_scalar(type,
                       np_complex_value(np_even(creal(z)) + I * np_even(cimag(z))));
    }
  }
  Value a =
      np_make(zx_list(np_cast_one(type, v)), py_tuple_from_array(zx_array()), type);
  if (zx_equal(op, "dump") || zx_equal(op, "dumps")) {
    Value bytes = nio_pickle_scalar(a);
    return zx_equal(op, "dumps")
               ? bytes
               : nio_write(py_require_arg(rest, zx_length(rest), 0, zx_null(), "file"),
                           bytes, NULL, 0);
  }
  if (np_kind(type) == 'c') {
    if (zx_equal(op, "data")) {
      return zx_props("nbytes", np_dtype_bytes(type), "itemsize", np_dtype_bytes(type),
                      "ndim", 0, "shape", np_dims(a), "readonly", zx_bool(1), "tobytes",
                      zxv_bind(np_scalar_raw, a));
    }
    if (zx_equal(op, "tobytes") || zx_equal(op, "tostring")) {
      return nio_raw(a);
    }
    if (zx_equal(op, "getfield")) {
      Value to = nio_name(zx_get(rest, 0));
      int offset = zx_length(rest) > 1 ? zx_number(zx_get(rest, 1)) : 0;
      if (offset < 0 || offset > np_dtype_bytes(type) - np_dtype_bytes(to)) {
        py_throw("ValueError", "invalid field offset");
      }
      return np_tolist(nio_array(nio_raw(a), offset, np_dims(a), to, 0), zx_array());
    }
  }
  if (zx_truth(zx_get(ctx, 2))) {
    np_lock(a);
  }
  if (zx_equal(op, "dtype") && zx_equal(type, "str")) {
    zx_set(zx_get(a, "dtype"), "name",
           zx_join("str", np_int_text(8 * zx_number(zx_get(a, "itemsize")))));
  }
  if (zx_equal(op, "argsort")) {
    a = np_flatten_m(a, zx_array());
  }
  if (zx_equal(op, "astype") && np_kind(type) == 'c' &&
      np_kind(np_dtype_name(zx_get(rest, 0))) != 'c') {
    a = np_make(zx_list(creal(np_complex(v))), np_dims(a), zx("float64"));
  }
  Value member = zx_get(a, op);
  Value result = zx_truth(zx_get(ctx, 2)) ? member : zxv_call(member, rest);
  if (np_is_array(result) && !zx_length(np_dims(result))) {
    return np_tolist(result, zx_array());
  }
  return result;
}

/* Python's shared string methods represent bytes by one code unit per byte. */
static Value np_byte_units(Value v) {
  if (!py_is_bytes(v)) {
    return v;
  }
  Value units = zx_array();
  for (int i = 0; i < zx_length(v); i++) {
    zxv_append(units, zxv_char(zx_number(zx_get(v, i))));
  }
  return zxv_join_items(units, zx(""));
}

static Value np_units_bytes(Value v) {
  if (zxv_is_array(v)) {
    for (int i = 0; i < zx_length(v); i++) {
      zx_set(v, i, np_units_bytes(zx_get(v, i)));
    }
    return v;
  }
  if (!zxv_is_string(v)) {
    return v;
  }
  Value bytes = zxv_new_bytes(zx(zx_length(v)));
  for (int i = 0; i < zx_length(v); i++) {
    zx_set(bytes, i, zx_char_code(v, i));
  }
  return bytes;
}

static Value np_string_member(Value ctx, Value args) {
  int binary = zx_truth(zx_get(ctx, 1));
  Value self = py_require_arg(args, zx_length(args), 0, zx_null(), "self"),
        rest = zx_array();
  for (int i = 1; i < zx_length(args); i++) {
    Value arg = zx_get(args, i);
    zxv_append(rest, binary ? np_byte_units(arg) : arg);
  }
  Value fn = zxv_import("../python/string_methods.c", "method");
  Value result = zx_call(fn, binary ? np_byte_units(self) : self, zx_get(ctx, 0), rest,
                         zx_bool(binary));
  return binary ? np_units_bytes(result) : result;
}

static void np_bind_scalar_members(Value fn, Value name) {
  if (zx_equal(name, "bytes") || zx_equal(name, "str")) {
    const char *const shared[] = {
        "capitalize",   "center",   "count",   "endswith",  "expandtabs",
        "find",         "index",    "isalnum", "isalpha",   "isascii",
        "isdigit",      "islower",  "isspace", "istitle",   "isupper",
        "ljust",        "lower",    "lstrip",  "partition", "removeprefix",
        "removesuffix", "replace",  "rfind",   "rindex",    "rjust",
        "rpartition",   "rsplit",   "rstrip",  "split",     "startswith",
        "strip",        "swapcase", "title",   "upper",     "zfill"};
    for (size_t i = 0; i < sizeof(shared) / sizeof(*shared); i++) {
      Value key = zx(shared[i]);
      zx_set(fn, key,
             zxv_bind(np_string_member, zx_list(key, zx_equal(name, "bytes"))));
    }
  }
  const char *const properties[] = {
      "T",     "base", "data",     "device",  "dtype",        "flags",
      "flat",  "imag", "itemsize", "nbytes",  "ndim",         "real",
      "shape", "size", "strides",  "itemset", "newbyteorder", "ptp"};
  const char *const methods[] = {
      "all",       "any",       "argmax",  "argmin",   "argsort",      "astype",
      "byteswap",  "choose",    "clip",    "compress", "conj",         "conjugate",
      "copy",      "cumprod",   "cumsum",  "diagonal", "dump",         "dumps",
      "tofile",    "fill",      "flatten", "getfield", "item",         "max",
      "mean",      "min",       "nonzero", "prod",     "put",          "ravel",
      "repeat",    "reshape",   "resize",  "round",    "searchsorted", "setfield",
      "setflags",  "sort",      "squeeze", "std",      "sum",          "swapaxes",
      "take",      "to_device", "tobytes", "tolist",   "tostring",     "trace",
      "transpose", "var",       "view"};
  for (size_t i = 0; i < sizeof(properties) / sizeof(*properties); i++) {
    Value key = zx(properties[i]);
    zx_set(fn, key,
           zx_props("__get__", zxv_bind(np_scalar_member, zx_list(name, key, 1))));
  }
  for (size_t i = 0; i < sizeof(methods) / sizeof(*methods); i++) {
    Value key = zx(methods[i]);
    zx_set(fn, key, zxv_bind(np_scalar_member, zx_list(name, key, 0)));
  }
  if (np_kind(name) == 'f' && np_dtype_bytes(name)) {
    zx_set(fn, "as_integer_ratio",
           zxv_bind(np_scalar_member, zx_list(name, "as_integer_ratio", 0)));
  }
  int integer = np_subtype(name, zx("integer")) && !zx_equal(name, "inexact");
  if (integer || zx_equal(name, "signedinteger")) {
    zx_set(
        fn, "numerator",
        zx_props("__get__", zxv_bind(np_scalar_member, zx_list(name, "numerator", 1))));
    zx_set(fn, "denominator",
           zx_props("__get__",
                    zxv_bind(np_scalar_member, zx_list(name, "denominator", 1))));
    if (np_dtype_bytes(name)) {
      zx_set(fn, "bit_count",
             zxv_bind(np_scalar_member, zx_list(name, "bit_count", 0)));
    }
  }
  if (integer || zx_equal(name, "signedinteger") ||
      (np_kind(name) == 'f' && np_dtype_bytes(name))) {
    zx_set(fn, "is_integer",
           zxv_bind(np_scalar_member, zx_list(name, "is_integer", 0)));
  }
}

static Value np_date_type(const char *name) {
  Value fn = zxv_bind(np_dates, zx(name));
  np_bind_scalar_members(fn, zx(name));
  return fn;
}
