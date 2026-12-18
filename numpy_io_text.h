#ifndef ZIRAN_NUMPY_IO_TEXT_H
#define ZIRAN_NUMPY_IO_TEXT_H

static int nio_space(int c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

static int nio_digit(int c) {
  return c >= '0' && c <= '9';
}

static Value nio_repeat(const char *s, int count) {
  return zx_method(zx(s), "repeat", count);
}

static Value nio_format_scalar(Value v, Value fmt) {
  if (zx_equal(fmt, "%s")) {
    return zx_text(v);
  }
  int first = zx_number(zx_method(fmt, "indexOf", "%"));
  if (first < 0) {
    py_throw("ValueError", "format needs a conversion");
  }
  int i = first + 1, plus = 0, space = 0, left = 0, zero = 0, alternate = 0;
  while (i < zx_length(fmt)) {
    int c = zx_char_code(fmt, i);
    if (c == '+') {
      plus = 1;
    } else if (c == ' ') {
      space = 1;
    } else if (c == '-') {
      left = 1;
    } else if (c == '0') {
      zero = 1;
    } else if (c == '#') {
      alternate = 1;
    } else {
      break;
    }
    i++;
  }
  int width = 0, precision = 6;
  while (nio_digit(zx_char_code(fmt, i))) {
    if (width > 100000) {
      py_throw("ValueError", "field too wide");
    }
    width = width * 10 + zx_char_code(fmt, i++) - '0';
  }
  if (zx_char_code(fmt, i) == '.') {
    i++;
    precision = 0;
    while (nio_digit(zx_char_code(fmt, i))) {
      precision = precision * 10 + zx_char_code(fmt, i++) - '0';
      if (precision > 100) {
        py_throw("ValueError", "precision out of range");
      }
    }
  }
  int c = zx_char_code(fmt, i++), lower = c >= 'A' && c <= 'Z' ? c + 32 : c;
  double x = zx_number(v), m = fabs(x);
  Value sign = zx(signbit(x) && !isnan(x) ? "-"
                  : plus                  ? "+"
                  : space                 ? " "
                                          : ""),
        digits;
  if (lower == 's') {
    digits = zx_text(v);
    sign = zx("");
  } else if (!isfinite(x)) {
    digits = zx(isnan(x) ? "nan" : "inf");
  } else if (lower == 'd' || lower == 'i' || lower == 'u') {
    digits = zx_text(trunc(m));
  } else if (lower == 'x' || lower == 'o') {
    digits = zx_method(zx(trunc(m)), "toString", lower == 'x' ? 16 : 8);
  } else if (lower == 'e' || lower == 'f' || lower == 'g') {
    int exponent = 0;
    if (lower == 'g') {
      if (!precision) {
        precision = 1;
      }
      Value sci = zx_method(zx(m), "toExponential", precision - 1);
      exponent = zx_number(zx_get(zx_method(sci, "split", "e"), 1));
    }
    int use_exp =
        lower == 'e' || (lower == 'g' && (exponent < -4 || exponent >= precision));
    int places = lower == 'g' ? precision - 1 - (use_exp ? 0 : exponent) : precision;
    Value suffix = zx("");
    if (use_exp) {
      Value parts = zx_method(zx_method(zx(m), "toExponential", places), "split", "e");
      digits = zx_get(parts, 0);
      int exp = zx_number(zx_get(parts, 1));
      suffix =
          zx_join(exp < 0 ? "e-" : "e+", abs(exp) < 10 ? "0" : "", zx_text(abs(exp)));
    } else {
      digits = zx_method(zx(m), "toFixed", places);
    }
    if (lower == 'g' && !alternate && places) {
      int end = zx_length(digits);
      while (end > 0 && zx_char_code(digits, end - 1) == '0') {
        end--;
      }
      if (end > 0 && zx_char_code(digits, end - 1) == '.') {
        end--;
      }
      digits = zx_method(digits, "slice", 0, end);
    }
    if (!places && alternate) {
      digits = zx_join(digits, ".");
    }
    digits = zx_join(digits, suffix);
  } else {
    py_throw("ValueError", "unsupported number format");
  }
  if (c != lower) {
    digits = zx_method(digits, "toUpperCase");
  }
  int pad = width - zx_length(sign) - zx_length(digits);
  Value padding = pad > 0 ? nio_repeat(zero && !left ? "0" : " ", pad) : zx("");
  return zx_join(zx_method(fmt, "slice", 0, first), !zero && !left ? padding : zx(""),
                 sign, zero && !left ? padding : zx(""), digits,
                 left ? padding : zx(""), zx_method(fmt, "slice", i));
}

static Value nio_tofile(Value arr, Value args) {
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "fid"),
        sep = py_arg(args, n, 1, kw, "sep", zx("")),
        fmt = py_arg(args, n, 2, kw, "format", zx("%s"));
  if (!zx_length(sep)) {
    return nio_write(file, nio_raw(arr), NULL, 0);
  }
  Value parts = zx_array(), data = zx_get(arr, "_data");
  for (int i = 0; i < zx_length(data); i++) {
    Value x = zx_get(data, i), s = nio_format_scalar(x, fmt);
    if (zx_equal(fmt, "%s") && np_kind(np_dtype_name(arr)) == 'f' &&
        isfinite(zx_number(x)) && trunc(zx_number(x)) == zx_number(x) &&
        !zx_truth(zx_method(s, "includes", "e"))) {
      s = zx_join(s, ".0");
    }
    zx_set(parts, i, s);
  }
  return nio_write(file, zx_method(parts, "join", sep), NULL, 1);
}

static void nio_comment(Value lines, Value value, Value comments) {
  if (!zx_length(value)) {
    return;
  }
  Value parts = zx_method(value, "split", "\n");
  for (int i = 0; i < zx_length(parts); i++) {
    zx_set(lines, zx_length(lines), zx_join(comments, zx_get(parts, i)));
  }
}

static Value nio_savetxt(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "fname"),
        a = np_as_array(py_require_arg(args, n, 1, kw, "X"));
  Value fmt = py_arg(args, n, 2, kw, "fmt", zx("%.18e")),
        sep = py_arg(args, n, 3, kw, "delimiter", zx(" ")),
        newline = py_arg(args, n, 4, kw, "newline", zx("\n")),
        header = py_arg(args, n, 5, kw, "header", zx("")),
        footer = py_arg(args, n, 6, kw, "footer", zx("")),
        comments = py_arg(args, n, 7, kw, "comments", zx("# "));
  Value shape = np_dims(a), data = zx_get(a, "_data"), lines = zx_array();
  if (zx_length(shape) < 1 || zx_length(shape) > 2) {
    py_throw("ValueError", "expected a one- or two-dimensional array");
  }
  int rows = np_dim(shape, 0), cols = zx_length(shape) == 2 ? np_dim(shape, 1) : 1;
  if (zxv_is_array(fmt) && zx_length(fmt) != cols) {
    py_throw("ValueError", "format length does not match columns");
  }
  nio_comment(lines, header, comments);
  for (int i = 0; i < rows; i++) {
    Value parts = zx_array();
    for (int j = 0; j < cols; j++) {
      Value v = zx_get(data, i * cols + j),
            format = zxv_is_array(fmt) ? zx_get(fmt, j) : fmt;
      if (np_kind(np_dtype_name(a)) == 'c') {
        Value real = zx_get(v, "real"), imag = zx_get(v, "imag");
        zx_set(parts, j,
               zx_join(" (", nio_format_scalar(real, format),
                       zx_number(imag) < 0 ? "" : "+", nio_format_scalar(imag, format),
                       "j)"));
      } else {
        zx_set(parts, j, nio_format_scalar(v, format));
      }
    }
    zx_set(lines, zx_length(lines), zx_method(parts, "join", sep));
  }
  nio_comment(lines, footer, comments);
  return nio_write(
      file,
      zx_length(lines) ? zx_join(zx_method(lines, "join", newline), newline) : zx(""),
      NULL, 1);
}

/* Preserve empty delimited fields. With a whitespace separator each run
 * represents one boundary, including newlines for text-mode fromfile. */
static Value nio_split(Value line, Value sep, Value quote, Value comments) {
  Value fields = zx_array();
  int n = zx_length(line),
      space = py_absent(sep) || !zx_length(sep) || !zx_length(zx_method(sep, "trim"));
  int q = py_absent(quote) ? -1 : zx_char_code(quote, 0), inside = 0, at = 0, i = 0;
  Value pieces = zx_array();
  while (i < n) {
    int c = zx_char_code(line, i);
    if (c == q) {
      zx_set(pieces, zx_length(pieces), zx_method(line, "slice", at, i));
      if (inside && zx_char_code(line, i + 1) == q) {
        zx_set(pieces, zx_length(pieces), quote);
        i++;
      } else {
        inside = !inside;
      }
      at = ++i;
      continue;
    }
    if (!inside && !py_absent(comments) && zx_length(comments) &&
        zx_truth(zx_method(line, "startsWith", comments, i))) {
      break;
    }
    if (!inside &&
        (space ? nio_space(c) : zx_truth(zx_method(line, "startsWith", sep, i)))) {
      if (!space || at < i || zx_length(pieces)) {
        zx_set(pieces, zx_length(pieces), zx_method(line, "slice", at, i));
        zx_set(fields, zx_length(fields),
               zx_method(zx_method(pieces, "join", ""), "trim"));
        pieces = zx_array();
      }
      i += space ? 1 : (int)zx_length(sep);
      at = i;
      continue;
    }
    i++;
  }
  if (inside) {
    py_throw("ValueError", "unclosed quoted field");
  }
  if (i > at || zx_length(pieces) || (!space && zx_length(fields))) {
    zx_set(pieces, zx_length(pieces), zx_method(line, "slice", at, i));
    Value last = zx_method(zx_method(pieces, "join", ""), "trim");
    if (zx_length(last) || zx_length(fields)) {
      zx_set(fields, zx_length(fields), last);
    }
  }
  return fields;
}

static Value nio_parse_number(Value s, Value name, int loose) {
  if (zx_equal(name, "str")) {
    return s;
  }
  if (zx_equal(name, "bytes")) {
    return nio_utf8(s);
  }
  Value text = zx_method(s, "toLowerCase");
  if (zx_equal(text, "true") || zx_equal(text, "false")) {
    return np_cast_one(name, zx_bool(zx_equal(text, "true")));
  }
  double x = zx_number(s);
  if (zx_equal(text, "inf") || zx_equal(text, "+inf")) {
    x = INFINITY;
  } else if (zx_equal(text, "-inf")) {
    x = -INFINITY;
  } else if (!zx_length(s) || (isnan(x) && !zx_equal(text, "nan"))) {
    if (!loose) {
      py_throw("ValueError", "could not convert text to number");
    }
    x = np_kind(name) == 'f' ? NAN : -1;
  }
  return np_cast_one(name, zx(x));
}

static Value nio_fromfile(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "file"),
        type = py_arg(args, n, 1, kw, "dtype", zx("float64")), name = nio_name(type),
        sep = py_arg(args, n, 3, kw, "sep", zx(""));
  int count = nio_int(py_arg(args, n, 2, kw, "count", zx(-1))),
      offset = nio_int(py_arg(args, n, 4, kw, "offset", zx(0))),
      width = np_dtype_bytes(name);
  if (zx_length(sep)) {
    if (offset) {
      py_throw("TypeError", "offset is only permitted for binary files");
    }
    Value fields = nio_split(nio_read(file, 0, -1, 1), sep, zx_null(), zx_null()),
          values = zx_array();
    for (int i = 0; i < zx_length(fields) && (count < 0 || i < count); i++) {
      Value s = zx_get(fields, i);
      if (!zx_length(s)) {
        break;
      }
      zx_set(values, i, nio_parse_number(s, name, 0));
    }
    return np_make(values, py_tuple_from_array(zx_list(zx_length(values))), name);
  }
  Value bytes = nio_read(file, offset, count < 0 ? -1 : nio_mul(count, width), 0);
  return nio_array(bytes, 0, zx_list((int)zx_length(bytes) / width), type, 0);
}

static Value nio_loadtxt(Value general, Value args) {
  Value kw;
  size_t n = py_split_args(args, &kw);
  int gen = zx_truth(general);
  Value file = py_require_arg(args, n, 0, kw, "fname"),
        type = py_arg(args, n, 1, kw, "dtype", zx("float64")),
        name = np_dtype_name(type);
  Value comments = py_arg(args, n, 2, kw, "comments", zx("#")),
        sep = py_arg(args, n, 3, kw, "delimiter", zx_null());
  Value converters = py_arg(args, n, gen ? 6 : 4, kw, "converters", zx_null()),
        cols = py_arg(args, n, gen ? 9 : 6, kw, "usecols", zx_null());
  int skip = nio_int(
          py_arg(args, n, gen ? 4 : 5, kw, gen ? "skip_header" : "skiprows", zx(0))),
      footer = gen ? nio_int(py_arg(args, n, 5, kw, "skip_footer", zx(0))) : 0;
  int unpack = zx_truth(py_arg(args, n, gen ? 17 : 7, kw, "unpack", zx_bool(0))),
      ndmin = nio_int(py_arg(args, n, gen ? 23 : 8, kw, "ndmin", zx(0)));
  Value maxrows = py_arg(args, n, gen ? 21 : 10, kw, "max_rows", zx_null()),
        quote = gen ? zx_null() : py_arg(args, n, 11, kw, "quotechar", zx_null());
  int max = py_absent(maxrows) ? INT_MAX : nio_int(maxrows);
  if (skip < 0 || footer < 0 || max < 0 || ndmin < 0 || ndmin > 2) {
    py_throw("ValueError", "invalid row or dimension option");
  }
  if (!py_absent(sep) && !zxv_is_string(sep)) {
    py_throw("TypeError", "expected a string delimiter");
  }
  if (gen && zx_truth(py_arg(args, n, 18, kw, "usemask", zx_bool(0)))) {
    py_throw("NotImplementedError", "masked arrays are not supported");
  }
  Value missing = gen ? py_arg(args, n, 7, kw, "missing_values", zx_null()) : zx_null();
  Value fill = gen ? py_arg(args, n, 8, kw, "filling_values", zx_null()) : zx_null();
  int loose = gen && zx_truth(py_arg(args, n, 19, kw, "loose", zx_bool(1)));
  if (zxv_is_number(cols)) {
    cols = zx_list(cols);
  }
  if (zxv_is_string(cols)) {
    cols = zx_method(cols, "split", ",");
  }
  if (zxv_is_string(missing)) {
    missing = zx_method(missing, "split", ",");
  }
  Value lines = zx_method(nio_read(file, 0, -1, 1), "split", "\n"), rows = zx_array();
  int width = -1;
  for (int i = skip; i < zx_length(lines) && zx_length(rows) < max; i++) {
    Value fields = nio_split(zx_get(lines, i), sep, quote, comments);
    if (!zx_length(fields)) {
      continue;
    }
    int count = py_absent(cols) ? zx_length(fields) : zx_length(cols);
    if (width < 0) {
      width = count;
    }
    if (width != count) {
      if (gen && !zx_truth(py_arg(args, n, 20, kw, "invalid_raise", zx_bool(1)))) {
        continue;
      }
      py_throw("ValueError", "inconsistent column count");
    }
    zx_set(rows, zx_length(rows), fields);
  }
  int height = (int)zx_length(rows) - footer;
  if (height < 0) {
    height = 0;
  }
  if (width < 0) {
    width = py_absent(cols) ? 1 : (int)zx_length(cols);
  }
  nio_mul(height, width);
  Value data = zx_array();
  for (int i = 0; i < height; i++) {
    Value fields = zx_get(rows, i);
    for (int j = 0; j < width; j++) {
      int col = py_absent(cols)
                    ? j
                    : np_normalize(nio_int(zx_get(cols, j)), zx_length(fields));
      Value token = zx_get(fields, col), v;
      Value conv = converters;
      if (!py_absent(conv) && !zx_equal(zxv_typeof(conv), "function")) {
        conv = py_is_map(conv) ? zx_method(conv, "get", col) : zx_get(conv, col);
      }
      int absent =
          !zx_length(token) ||
          (!py_absent(missing) && zx_number(zx_method(missing, "indexOf", token)) >= 0);
      if (gen && absent) {
        v = zxv_is_array(fill) ? zx_get(fill, j) : fill;
        if (py_absent(v)) {
          v = zx(np_kind(name) == 'f' ? NAN : np_kind(name) == 'b' ? 0 : -1);
        }
        v = np_cast_one(name, v);
      } else if (!py_absent(conv)) {
        v = np_cast_one(name, zx_call(conv, token));
      } else {
        v = nio_parse_number(token, name, loose);
      }
      zx_set(data, unpack ? j * height + i : i * width + j, v);
    }
  }
  Value shape = unpack ? zx_list(width, height) : zx_list(height, width);
  if (ndmin < 2 && (height == 1 || width == 1)) {
    shape = height == 1 && width == 1 && !ndmin ? zx_array() : zx_list(height * width);
  }
  return np_make(data, py_tuple_from_array(shape), name);
}

static Value nio_record_get(Value self, Value args) {
  Value key = zx_get(args, 0);
  if (!zxv_is_string(key)) {
    return np_getitem(self, args);
  }
  Value names = zx_get(zx_get(self, "dtype"), "names"), items = zx_get(self, "_data"),
        data = zx_array();
  int col = zx_number(zx_method(names, "indexOf", key));
  if (col < 0) {
    py_throw("ValueError", "unknown field name");
  }
  for (int i = 0; i < zx_length(items); i++) {
    zx_set(data, i, zx_get(zx_get(items, i), col));
  }
  return np_make(data, zx_get(self, "shape"),
                 zx_get(zx_get(self, "_field_types"), col));
}

static Value nio_fromregex(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "file"),
        pattern = py_require_arg(args, n, 1, kw, "regexp"),
        type = py_require_arg(args, n, 2, kw, "dtype");
  Value fields = zxv_is_string(type) ? zx_method(type, "split", ",") : type;
  if (!zxv_is_array(fields) || !zx_length(fields) ||
      (zxv_is_string(type) && zx_length(fields) < 2)) {
    py_throw("TypeError", "fromregex requires a structured dtype");
  }
  Value names = zx_array(), types = zx_array();
  int size = 0;
  for (int j = 0; j < zx_length(fields); j++) {
    Value field = zx_get(fields, j),
          name = zxv_is_array(field) ? zx_get(field, 0) : zx_join("f", zx_text(j));
    Value spec = zxv_is_array(field) ? zx_get(field, 1) : zx_method(field, "trim");
    Value dtype;
    if (zxv_is_string(spec) &&
        (zx_char_code(spec, 0) == 'U' || zx_char_code(spec, 0) == 'S')) {
      int unicode = zx_char_code(spec, 0) == 'U';
      dtype = zx(unicode ? "str" : "bytes");
      size =
          nio_add(size, nio_mul(unicode ? 4 : 1, nio_int(zx_method(spec, "slice", 1))));
    } else {
      dtype = nio_name(spec);
      size = nio_add(size, np_dtype_bytes(dtype));
    }
    zx_set(names, j, name);
    zx_set(types, j, dtype);
  }
  Value text = nio_read(file, 0, -1, 1),
        matches =
            zxv_is_string(pattern)
                ? zx_call(zxv_import("ziran/python-re/re.c", "findall"), pattern, text)
                : zx_method(pattern, "findall", text);
  Value rows = zx_array();
  for (int i = 0; i < zx_length(matches); i++) {
    Value match = zx_get(matches, i), row = zx_array();
    if (!zxv_is_array(match)) {
      match = zx_list(match);
    }
    if (zx_length(match) != zx_length(types)) {
      py_throw("ValueError", "regular expression groups and dtype fields disagree");
    }
    for (int j = 0; j < zx_length(types); j++) {
      zx_set(row, j, nio_parse_number(zx_get(match, j), zx_get(types, j), 0));
    }
    zx_set(rows, i, py_tuple_from_array(row));
  }
  Value a = np_make(rows, py_tuple_from_array(zx_list(zx_length(rows))), zx("void"));
  Value descriptor = zx_get(a, "dtype");
  zx_set(descriptor, "names", py_tuple_from_array(names));
  zx_set(descriptor, "itemsize", size);
  zx_set(a, "itemsize", size);
  zx_set(a, "nbytes", nio_mul(size, zx_length(rows)));
  zx_set(a, "_field_types", types);
  zx_set(a, "__getitem__", zxv_bind(nio_record_get, a));
  return a;
}
#endif
