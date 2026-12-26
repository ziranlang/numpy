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

/* NumPy 2.2.4 scalar storage. Use the array codecs for ordinary numeric
 * fields. The Linux extended format is x87 with six unspecified padding bytes;
 * write zeros there instead of exposing host stack memory. */
static Value np_extended_bytes(Value v, int complex_value) {
  Value out = zxv_new_bytes(zx(complex_value ? 32 : 16));
  for (int i = 0; i < (complex_value ? 2 : 1); i++) {
    double x = complex_value ? (i ? cimag(np_complex(v)) : creal(np_complex(v)))
                             : zx_number(v);
    int e = 0;
    double fraction = frexp(fabs(x), &e);
    uint64_t bits = !isfinite(x) ? ((uint64_t)(isnan(x) ? 0xc0 : 0x80) << 56)
                                 : (uint64_t)ldexp(fraction, 64);
    int exponent = (!isfinite(x) ? 32767
                    : x == 0     ? 0
                                 : e + 16382) |
                   (signbit(x) ? 32768 : 0);
    for (int j = 0; j < 8; j++) {
      zx_set(out, i * 16 + j, (int)((bits >> (8 * j)) & 255));
    }
    zx_set(out, i * 16 + 8, exponent & 255);
    zx_set(out, i * 16 + 9, exponent >> 8);
  }
  return out;
}

static Value np_scalar_storage(Value type, Value v, int date) {
  if (!zxv_is_number(v) && !zxv_is_string(v) && !py_is_bytes(v) &&
      !py_absent(zx_get(v, "_swapped"))) {
    return zx_get(v, "_swapped");
  }
  if (date) {
    type = zx("int64");
    v = zx_get(v, "_ticks");
  }
  if (zx_equal(type, "str")) {
    Value bytes = zx_array();
    for (size_t i = 0; i < (size_t)zx_length(v);) {
      nio_put(bytes, py_string_point(v, &i), 4);
    }
    return zxv_new_bytes(bytes);
  }
  if (zx_equal(type, "void") && !py_absent(zx_get(v, "_record_row"))) {
    Value row = zx_get(v, "_record_row"), dtype = zx_get(v, "dtype");
    Value a = zx_props("_data", zx_list(row), "dtype", dtype, "nbytes",
                       zx_get(dtype, "itemsize"));
    return np_rec_method(zx_list(a, "tobytes"), zx_array());
  }
  if (zx_equal(type, "bytes") || zx_equal(type, "void")) {
    return v;
  }
  if (zx_equal(type, "float128") || zx_equal(type, "complex256")) {
    return np_extended_bytes(v, np_kind(type) == 'c');
  }
  return nio_raw(
      np_make(zx_list(np_cast_one(type, v)), py_tuple_from_array(zx_array()), type));
}

static void np_pickle_pair(NioPickle *p) {
  nio_opcode(p, 134);
  nio_memo(p);
  nio_opcode(p, 'R');
  nio_memo(p);
}

/* Flexible dtypes carry size and alignment, date dtypes add a unit tuple.
 * Reuse the protocol-2 writer and its Latin-1 byte encoding. */
static Value np_storage_pickle(Value type, Value v, Value raw, int date) {
  int k = np_kind(type), n = zx_length(raw), unicode = k == 'U',
      flex = unicode || k == 'V' || k == 'S';
  char code[2] = {(char)(date ? (zx_equal(type, "datetime64") ? 'M' : 'm') : k), 0};
  NioPickle state = {zx_array(), 0, 0, 0}, *p = &state;
  nio_opcode(p, 128);
  nio_opcode(p, 2);
  nio_literal(p, "cnumpy._core.multiarray\nscalar\n");
  nio_memo(p);
  nio_literal(p, "cnumpy\ndtype\n");
  nio_memo(p);
  nio_pstring(p, nio_utf8(zx_join(code, np_int_text(unicode ? n / 4 : n))));
  nio_opcode(p, 137);
  nio_opcode(p, 136);
  nio_opcode(p, 135);
  nio_memo(p);
  nio_opcode(p, 'R');
  nio_memo(p);
  nio_opcode(p, '(');
  nio_pint(p, date ? 4 : 3);
  nio_pstring(p, nio_utf8(zx(flex && !unicode ? "|" : "<")));
  nio_literal(p, "NNN");
  nio_pint(p, flex ? n : -1);
  nio_pint(p, flex ? (unicode ? 4 : 1) : -1);
  nio_pint(p, unicode ? 8 : 0);
  int codec = 0, latin = 0;
  if (date) {
    nio_opcode(p, '}');
    nio_memo(p);
    nio_opcode(p, '(');
    codec = p->memo;
    nio_literal(p, "c_codecs\nencode\n");
    nio_memo(p);
    nio_pstring(p, nio_utf8(np_date_unit(v)));
    latin = p->memo;
    nio_pstring(p, nio_utf8(zx("latin1")));
    np_pickle_pair(p);
    for (int i = 0; i < 3; i++) {
      nio_pint(p, 1);
    }
    nio_opcode(p, 't');
    nio_memo(p);
    nio_opcode(p, 134);
    nio_memo(p);
  }
  nio_opcode(p, 't');
  nio_memo(p);
  nio_opcode(p, 'b');
  if (date) {
    nio_opcode(p, 'h');
    nio_opcode(p, codec);
  } else {
    nio_literal(p, "c_codecs\nencode\n");
    nio_memo(p);
  }
  nio_pstring(p, raw);
  if (date) {
    nio_opcode(p, 'h');
    nio_opcode(p, latin);
  } else {
    nio_pstring(p, nio_utf8(zx("latin1")));
  }
  np_pickle_pair(p);
  np_pickle_pair(p);
  nio_opcode(p, '.');
  return zxv_new_bytes(p->bytes);
}

static Value np_storage_data(Value bytes, Value args) {
  (void)args;
  return bytes;
}

static Value np_storage_method(Value op, Value type, Value v, Value rest, int date) {
  Value bytes = np_scalar_storage(type, v, date);
  int n = zx_length(bytes);
  if (zx_equal(op, "data")) {
    return zx_props("nbytes", n, "itemsize", n, "ndim", 0, "shape",
                    py_tuple_from_array(zx_array()), "readonly",
                    zx_bool(!zx_equal(type, "void")), "tobytes",
                    zxv_bind(np_storage_data, bytes));
  }
  if (zx_equal(op, "getfield") || zx_equal(op, "setfield")) {
    int set = zx_equal(op, "setfield");
    Value to = nio_name(zx_get(rest, set));
    int width = np_dtype_bytes(to),
        offset = zx_length(rest) > set + 1 ? zx_number(zx_get(rest, set + 1)) : 0;
    if (offset < 0 || offset > n - width) {
      py_throw("ValueError", "new type plus offset is larger than original type");
    }
    if (set) {
      // A standalone void owns its value. Only array-backed records write through.
      Value row = zx_get(v, "_record_row");
      uint8_t buf[16];
      nio_encode(buf, to, zx_get(rest, 0), 0);
      if (py_absent(row)) {
        return zx_null();
      }
      np_writeable(zx_get(v, "base"));
      for (int j = 0; j < width; j++) {
        zx_set(bytes, offset + j, buf[j]);
      }
      Value types = zx_get(zx_get(v, "dtype"), "_types");
      for (int col = 0, pos = 0; col < zx_length(types); col++) {
        Value field = zx_get(types, col);
        int size = np_word_size(field);
        if (pos < offset + width && pos + size > offset) {
          for (int j = 0; j < size; j++) {
            buf[j] = zx_number(zx_get(bytes, pos + j));
          }
          zx_set(row, col, np_unpack(buf, field));
        }
        pos += size;
      }
      return zx_null();
    }
    return np_tolist(nio_array(bytes, offset, py_tuple_from_array(zx_array()), to, 0),
                     zx_array());
  }
  if (zx_equal(op, "byteswap")) {
    if (zx_truth(zx_get(rest, 0))) {
      py_throw("ValueError", "cannot byteswap a scalar in-place");
    }
    int width = np_kind(type) == 'c'                                ? n / 2
                : zx_equal(type, "str")                             ? 4
                : zx_equal(type, "bytes") || zx_equal(type, "void") ? 1
                                                                    : n;
    if (width <= 1) {
      return v;
    }
    Value swapped = zxv_new_bytes(zx(n));
    for (int i = 0; i < n; i++) {
      zx_set(swapped, i, zx_get(bytes, i + width - 1 - 2 * (i % width)));
    }
    if (np_kind(type) == 'c' && width <= 8) {
      return np_tolist(nio_array(swapped, 0, py_tuple_from_array(zx_array()), type, 0),
                       zx_array());
    }
    return zx_props("_swapped", swapped, "dtype", zx_get(v, "dtype"));
  }
  if (zx_equal(op, "dump") || zx_equal(op, "dumps")) {
    bytes = np_storage_pickle(type, v, bytes, date);
  }
  if (zx_equal(op, "dump") || zx_equal(op, "tofile")) {
    return nio_write(py_require_arg(rest, zx_length(rest), 0, zx_null(), "file"), bytes,
                     NULL, 0);
  }
  return bytes;
}

static void np_scalar_ufunc_error(Value op, Value type, Value v, Value rest, int date) {
  int clip = zx_equal(op, "clip"), delta = zx_equal(type, "timedelta64");
  const char *name = clip                  ? "clip"
                     : zx_equal(op, "min") ? "minimum"
                     : zx_equal(op, "max") ? "maximum"
                     : delta || zx_equal(op, "prod") || zx_equal(op, "cumprod")
                         ? "multiply"
                         : "add";
  Value dtype;
  if (date) {
    dtype = zx_join("dtype('<", delta ? "m" : "M", "8[", np_date_unit(v), "]')");
    if (!clip) {
      py_throw_val("UFuncTypeError",
                   zx_join("ufunc '", name, "' cannot use operands with types ", dtype,
                           " and ", dtype));
    }
    dtype = zx("<class 'numpy.dtypes.DateTime64DType'>");
  } else {
    int width = zx_length(v);
    if (zx_equal(type, "str")) {
      width = zx_length(np_scalar_storage(type, v, 0)) / 4;
    }
    dtype = zx_join("dtype('",
                    zx_equal(type, "str")     ? "<U"
                    : zx_equal(type, "bytes") ? "S"
                                              : "V",
                    np_int_text(width), "')");
  }
  Value types = zx_list(dtype);
  if (clip) {
    for (int i = 0; i < 2; i++) {
      Value arg = zx_get(rest, i);
      if (!py_absent(arg)) {
        zxv_append(types,
                   date ? zx(py_is_float(arg) ? "<class 'numpy.dtypes._PyFloatDType'>"
                                              : "<class 'numpy.dtypes._PyLongDType'>")
                        : zx_join("dtype('", np_leaf_type(arg), "')"));
      }
    }
  } else {
    zxv_append(types, dtype);
  }
  py_throw_val("UFuncTypeError",
               zx_join("ufunc '", name,
                       "' did not contain a loop with signature matching types (",
                       zxv_join_items(types, zx(", ")), ") -> None"));
}

static Value np_record_pprint(Value v) {
  Value names = zx_get(zx_get(v, "dtype"), "names"), rows = zx_array();
  int width = 0;
  if (py_absent(names)) {
    py_throw("TypeError", "'NoneType' object is not iterable");
  }
  for (int i = 0; i < zx_length(names); i++) {
    if (zx_length(zx_get(names, i)) > width) {
      width = zx_length(zx_get(names, i));
    }
  }
  for (int i = 0; i < zx_length(names); i++) {
    Value name = zx_get(names, i), parts = zx_array();
    for (int j = zx_length(name); j < width; j++) {
      zxv_append(parts, zx(" "));
    }
    zxv_append(rows, zx_join(zxv_join_items(parts, zx("")), name, ": ",
                             zx_text(zx_get(v, name))));
  }
  return zxv_join_items(rows, zx("\n"));
}

static Value np_scalar_member(Value ctx, Value args) {
  Value owner = zx_get(ctx, 0), op = zx_get(ctx, 1),
        v = py_require_arg(args, zx_length(args), 0, zx_null(), "self");
  Value type = np_scalar_dtype(owner, v), rest = zx_array();
  for (int i = 1; i < zx_length(args); i++) {
    zxv_append(rest, zx_get(args, i));
  }
  if (zx_equal(op, "pprint")) {
    return np_record_pprint(v);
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
  int delta = zx_equal(owner, "timedelta64"), opaque = zx_equal(type, "void"),
      text = zx_equal(type, "str"),
      extended = zx_equal(type, "float128") || zx_equal(type, "complex256");
  if (((date || binary || text || extended) &&
       (zx_equal(op, "data") || zx_equal(op, "tobytes") || zx_equal(op, "tostring") ||
        zx_equal(op, "dump") || zx_equal(op, "dumps") || zx_equal(op, "tofile") ||
        zx_equal(op, "getfield"))) ||
      (opaque && zx_equal(op, "setfield")) ||
      (zx_equal(op, "byteswap") &&
       (date || binary || text || extended || np_kind(type) == 'c'))) {
    return np_storage_method(op, type, v, rest, date);
  }
  if (date || binary || text) {
    if (zx_equal(op, "choose")) {
      py_throw("TypeError", "cannot cast scalar to an integer index");
    }
    if (opaque && (zx_equal(op, "argmin") || zx_equal(op, "argmax"))) {
      py_throw("TypeError", "data type not ordered");
    }
    if (date && (zx_equal(op, "item") || zx_equal(op, "tolist"))) {
      return np_date_item(v, delta);
    }
    if (delta) {
      if (zx_equal(op, "sum") || zx_equal(op, "mean") || zx_equal(op, "numerator")) {
        return v;
      }
      if (zx_equal(op, "denominator")) {
        return zx(1);
      }
      if (zx_equal(op, "is_integer")) {
        return zx_bool(1);
      }
      if (zx_equal(op, "clip")) {
        double x = zx_number(zx_get(v, "_ticks"));
        for (int i = 0; i < 2; i++) {
          Value bound = zx_get(rest, i);
          if (py_absent(bound)) {
            continue;
          }
          double limit =
              zx_number(zxv_is_number(bound) ? bound : zx_get(bound, "_ticks"));
          if (i ? x > limit : x < limit) {
            x = limit;
          }
        }
        return np_dates(owner, zx_list(x, np_date_unit(v)));
      }
      if (zx_equal(op, "cumsum")) {
        return np_vector_of(zx_list(zx_get(v, "_ticks")), zx_get(v, "dtype"));
      }
    }
    int additive = zx_equal(op, "sum") || zx_equal(op, "mean") ||
                   zx_equal(op, "cumsum") || zx_equal(op, "std") || zx_equal(op, "var");
    if (additive && (text || zx_equal(type, "bytes"))) {
      py_throw("TypeError", "the resolved dtypes are not compatible with add.reduce");
    }
    if (additive || zx_equal(op, "prod") || zx_equal(op, "cumprod") ||
        zx_equal(op, "clip") ||
        (!date && (zx_equal(op, "max") || zx_equal(op, "min")))) {
      np_scalar_ufunc_error(op, type, v, rest, date);
    }
    if (binary && zx_equal(op, "astype")) {
      Value target = np_dtype_name(zx_get(rest, 0));
      if (np_kind(target) == 'U') {
        return nio_text(v);
      }
      if (np_kind(target) == 'S' || np_kind(target) == 'V') {
        return v;
      }
      Value literal = nio_text(v);
      if (isnan(zx_number(literal))) {
        py_throw("ValueError", "invalid numeric literal");
      }
      return np_cast_one(target, literal);
    }
    if ((binary || date) && (zx_equal(op, "fill") || zx_equal(op, "put"))) {
      Value input = zx_get(rest, zx_equal(op, "put") ? 1 : 0);
      if (zx_equal(op, "put")) {
        input = zx_get(np_flat(input), 0);
      }
      if (opaque && !py_is_bytes(input)) {
        py_throw("TypeError", "a bytes-like object is required");
      }
      if (zx_equal(op, "put")) {
        Value indices = np_flat(zx_get(rest, 0));
        for (int i = 0; i < zx_length(indices); i++) {
          int pos = np_dim(indices, i);
          if (pos != 0 && pos != -1) {
            py_throw("IndexError", "index out of bounds");
          }
        }
      }
      return zx_null();
    }
    if ((binary || date) &&
        (zx_equal(op, "reshape") || zx_equal(op, "ravel") || zx_equal(op, "flatten") ||
         zx_equal(op, "repeat") || zx_equal(op, "take") || zx_equal(op, "compress"))) {
      Value a =
          np_make(zx_list(date ? zx_get(v, "_ticks") : v),
                  py_tuple_from_array(zx_array()), date ? zx_get(v, "dtype") : type);
      return zxv_call(zx_get(a, op), rest);
    }
  }
  if (np_kind(type) == 'c' && zx_equal(op, "clip")) {
    double complex x = np_complex(v);
    for (int i = 0; i < 2; i++) {
      if (py_absent(zx_get(rest, i))) {
        continue;
      }
      double complex b = np_complex(zx_get(rest, i));
      if (isnan(creal(x)) || isnan(cimag(x))) {
        break;
      }
      int less = creal(x) < creal(b) || (creal(x) == creal(b) && cimag(x) < cimag(b));
      if (isnan(creal(b)) || isnan(cimag(b)) || (i ? !less : less)) {
        x = b;
      }
    }
    return np_scalar(type, np_complex_value(x));
  }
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

static Value np_translation_table(Value args, int binary) {
  Value from = zx_get(args, 0), to = zx_get(args, 1),
        out = binary ? zxv_new_bytes(zx(256)) : zx_object();
  if (binary) {
    if (!py_is_bytes(from) || !py_is_bytes(to)) {
      py_throw("TypeError", "expected two bytes arguments");
    }
    if (zx_length(from) != zx_length(to)) {
      py_throw("ValueError", "maketrans arguments must have same length");
    }
    for (int i = 0; i < 256; i++) {
      zx_set(out, i, i);
    }
    for (int i = 0; i < zx_length(from); i++) {
      zx_set(out, zx_get(from, i), zx_get(to, i));
    }
  } else if (zx_length(args) == 1) {
    Value entries = py_map_entries(from);
    for (int i = 0; i < zx_length(entries); i++) {
      Value entry = zx_get(entries, i), key = zx_get(entry, 0);
      if (zxv_is_string(key)) {
        size_t pos = 0;
        if (!zx_length(key)) {
          py_throw("ValueError", "expected one character");
        }
        unsigned c = py_string_point(key, &pos);
        if (pos != (size_t)zx_length(key)) {
          py_throw("ValueError", "expected one character");
        }
        key = zx(c);
      }
      zx_set(out, key, zx_get(entry, 1));
    }
  } else {
    size_t a = 0, b = 0;
    while (a < (size_t)zx_length(from) && b < (size_t)zx_length(to)) {
      unsigned x = py_string_point(from, &a), y = py_string_point(to, &b);
      zx_set(out, x, y);
    }
    if (a != (size_t)zx_length(from) || b != (size_t)zx_length(to)) {
      py_throw("ValueError", "maketrans arguments must have same length");
    }
    Value del = zx_length(args) > 2 ? zx_get(args, 2) : zx("");
    for (size_t i = 0; i < (size_t)zx_length(del);) {
      zx_set(out, py_string_point(del, &i), zx_null());
    }
  }
  return out;
}

static Value np_translate(Value self, Value table, Value del, int binary) {
  if (binary && !py_absent(table) && zx_length(table) != 256) {
    py_throw("ValueError", "translation table must be 256 characters long");
  }
  Value out = zx_array();
  for (size_t i = 0; i < (size_t)zx_length(self);) {
    unsigned c =
        binary ? (unsigned)zx_number(zx_get(self, i++)) : py_string_point(self, &i);
    if (binary && !py_absent(del) && zxv_index(del, zx(c), 0) >= 0) {
      continue;
    }
    Value replacement =
        py_absent(table) ? zx_undefined() : np_text_lookup(table, zx(c));
    if (zx_equal(replacement, zx_undefined())) {
      replacement = zx(c);
    }
    if (zx_equal(replacement, zx_null())) {
      continue;
    }
    if (!binary && zxv_is_number(replacement)) {
      if (zx_number(replacement) < 0 || zx_number(replacement) > 0x10ffff) {
        py_throw("ValueError", "character mapping out of range");
      }
      replacement = py_string_character(zx_number(replacement));
    }
    zxv_append(out, replacement);
  }
  return binary ? zxv_new_bytes(out) : zxv_join_items(out, zx(""));
}

static Value np_extra_string(Value ctx, Value args) {
  Value op = zx_get(ctx, 0),
        self = py_require_arg(args, zx_length(args), 0, zx_null(), "self"),
        arg = zx_get(args, 1);
  int binary = zx_truth(zx_get(ctx, 1));
  if (zx_equal(op, "maketrans")) {
    return np_translation_table(args, binary);
  }
  if (zx_equal(op, "translate")) {
    return np_translate(self, arg, zx_get(args, 2), binary);
  }
  if (zx_equal(op, "casefold")) {
    return zx_call(zxv_import("../text/standards.c", "transform"), self, 4);
  }
  if (zx_equal(op, "format") || zx_equal(op, "format_map")) {
    Value rest = zx_array();
    for (int i = 1; i < zx_length(args); i++) {
      zxv_append(rest, zx_get(args, i));
    }
    return np_brace_format(self, rest, zx_equal(op, "format_map"));
  }
  if (zx_equal(op, "join")) {
    Value items = py_to_array(arg), pieces = zx_array();
    for (int i = 0; i < zx_length(items); i++) {
      Value item = zx_get(items, i);
      if (binary ? !py_is_bytes(item) : !zxv_is_string(item)) {
        py_throw("TypeError", "invalid sequence item for join");
      }
      zxv_append(pieces, binary ? np_byte_units(item) : item);
    }
    Value joined = zxv_join_items(pieces, binary ? np_byte_units(self) : self);
    return binary ? np_units_bytes(joined) : joined;
  }
  if (zx_equal(op, "splitlines")) {
    Value lines =
        np_split_lines(binary ? np_byte_units(self) : self, zx_truth(arg), binary);
    return binary ? np_units_bytes(lines) : lines;
  }
  if (zx_equal(op, "encode") || zx_equal(op, "decode")) {
    Value encoding = py_absent(arg)
                         ? zx("utf-8")
                         : zx_call(zxv_import("../text/casing.c", "lowercase"), arg);
    if (zx_equal(encoding, "utf-8") || zx_equal(encoding, "utf8")) {
      if (!binary) {
        return nio_utf8(self);
      }
      Value text = nio_text(self), back = nio_utf8(text);
      if (!zx_equal(zx_get(args, 2), "replace")) {
        for (int i = 0; i < zx_length(self); i++) {
          if (!zx_equal(zx_get(self, i), zx_get(back, i))) {
            py_throw("UnicodeDecodeError", "invalid UTF-8 sequence");
          }
        }
      }
      return text;
    }
    int ascii = zx_equal(encoding, "ascii");
    if (!ascii && !zx_equal(encoding, "latin-1") && !zx_equal(encoding, "latin1")) {
      py_throw("LookupError", "unknown encoding");
    }
    Value units = binary ? np_byte_units(self) : self;
    for (int i = 0; i < zx_length(units); i++) {
      if (zx_char_code(units, i) > (ascii ? 127 : 255)) {
        py_throw(binary ? "UnicodeDecodeError" : "UnicodeEncodeError",
                 "character out of range");
      }
    }
    return binary ? units : np_units_bytes(units);
  }
  if (zx_equal(op, "hex")) {
    Value parts = zx_array();
    int group = zx_length(args) > 2 ? zx_number(zx_get(args, 2)) : 1;
    if (!py_absent(arg) && zx_length(arg) != 1) {
      py_throw("ValueError", "sep must be length 1");
    }
    for (int i = 0; i < zx_length(self); i++) {
      if (i && !py_absent(arg) && group &&
          ((group > 0 ? (int)zx_length(self) - i : i) % group == 0)) {
        zxv_append(parts, np_byte_units(arg));
      }
      char digits[2];
      zx_hex_encode_byte(zx_number(zx_get(self, i)), digits);
      zxv_append(parts, zxv_string_from_utf8(digits, 2));
    }
    return zxv_join_items(parts, zx(""));
  }
  if (zx_equal(op, "fromhex")) {
    Value bytes = zx_array();
    int high = -1;
    for (int i = 0; i < zx_length(self); i++) {
      int c = zx_char_code(self, i);
      if (high < 0 && (c == 32 || (c >= 9 && c <= 13))) {
        continue;
      }
      int d = zx_hex_digit(c);
      if (d < 0) {
        py_throw("ValueError", "non-hexadecimal number found in fromhex");
      }
      if (high < 0) {
        high = d;
      } else {
        zxv_append(bytes, zx(high * 16 + d));
        high = -1;
      }
    }
    if (high >= 0) {
      py_throw("ValueError", "incomplete hexadecimal byte");
    }
    return zxv_new_bytes(bytes);
  }
  return np_text_predicate(op, self);
}

static void np_bind_scalar_members(Value fn, Value name) {
  if (zx_equal(name, "bytes") || zx_equal(name, "str")) {
    int binary = zx_equal(name, "bytes");
    const char *const extra[] = {"join",
                                 "splitlines",
                                 "maketrans",
                                 "translate",
                                 binary ? "decode" : "encode",
                                 binary ? "hex" : "casefold",
                                 binary ? "fromhex" : "format",
                                 "format_map",
                                 "isdecimal",
                                 "isnumeric",
                                 "isidentifier",
                                 "isprintable"};
    for (size_t i = 0; i < (binary ? 7 : sizeof(extra) / sizeof(*extra)); i++) {
      zx_set(fn, extra[i], zxv_bind(np_extra_string, zx_list(extra[i], binary)));
    }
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
  if (zx_equal(name, "float64")) {
    zx_set(fn, "hex", zxv_bind(np_float_hex, zx_bool(0)));
    zx_set(fn, "fromhex", zxv_bind(np_float_hex, zx_bool(1)));
  }
  if (zx_equal(name, "record")) {
    zx_set(fn, "pprint", zxv_bind(np_scalar_member, zx_list(name, "pprint", 0)));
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
  int integer = zx_equal(name, "timedelta64") ||
                np_subtype(name, zx("integer")) && !zx_equal(name, "inexact");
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
