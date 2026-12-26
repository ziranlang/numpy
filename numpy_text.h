/* Arrays as text, by the rules of NumPy's arrayprint. */

/* The shortest digits that give X again: 0.DIGITS times ten to POINT. */
static int np_shortest(double x, Value name, char *digits, int *point) {
  int count = 0, seen = 0, exponent = 0;
  x = fabs(x);
  *point = 1;
  digits[0] = '0';
  if (x == 0) {
    return 1;
  }
  if (np_kind(name) == 'f' && np_dtype_bytes(name) < 8) {
    char exact[ZIRAN_EXACT_DIGITS];
    for (int keep = 1; keep <= 9; keep++) {
      count = np_round_digits(x, keep, exact, &exponent);
      Value mantissa = np_mantissa_text(exact, count, count - 1);
      double back = zx_number(zx_join(mantissa, "e", np_int_text(exponent)));
      if (keep == 9 || np_narrow(name, back) == x) {
        break;
      }
    }
    memcpy(digits, exact, (size_t)count);
    *point = exponent + 1;
  } else {
    Value text = zx_text(x);
    int n = zx_length(text), after = 0;
    for (int i = 0; i < n; i++) {
      int c = zx_char_code(text, i);
      if (c == 'e') {
        exponent = (int)zx_number(zxv_units(text, i + 1, n));
        break;
      }
      if (c == '.') {
        seen = 1;
      } else {
        after += seen;
        if (count || c != '0') {
          digits[count++] = (char)c;
        }
      }
    }
    *point = count - after + exponent;
  }
  while (count > 1 && digits[count - 1] == '0') {
    count--;
  }
  return count;
}

/* X with at most PLACES digits after the point, as "12." and "5" in PARTS. */
static Value np_positional(double x, Value name, int places) {
  char digits[ZIRAN_EXACT_DIGITS], text[512];
  int point, count = np_shortest(x, name, digits, &point), at = 0;
  if (count - point > places) {
    snprintf(text, sizeof text, "%.*f", places, fabs(x));
    at = (int)strlen(text);
    while (places && text[at - 1] == '0') {
      at--;
    }
    if (!places) {
      text[at++] = '.';
    }
  } else {
    for (int i = 0; i < point; i++) {
      text[at++] = i < count ? digits[i] : '0';
    }
    if (point <= 0) {
      text[at++] = '0';
    }
    text[at++] = '.';
    for (int i = point; i < count; i++) {
      text[at++] = i < 0 ? '0' : digits[i];
    }
  }
  int dot = 0;
  while (text[dot] != '.') {
    dot++;
  }
  Value whole = zxv_string_from_utf8(text, (unsigned)dot);
  return zx_list(zx_join(signbit(x) ? "-" : "", whole),
                 zxv_string_from_utf8(text + dot + 1, (unsigned)(at - dot - 1)));
}

/* X as "1", "5" and "e-05". */
static Value np_scientific(double x, Value name, int places) {
  char digits[ZIRAN_EXACT_DIGITS], power[16];
  int point, count = np_shortest(x, name, digits, &point);
  if (count > places + 1) {
    count = np_round_digits(fabs(x), places + 1, digits, &point);
    point++;
    while (count > 1 && digits[count - 1] == '0') {
      count--;
    }
  }
  int exponent = x == 0 ? 0 : point - 1;
  snprintf(power, sizeof power, "e%c%02d", exponent < 0 ? '-' : '+', abs(exponent));
  return zx_list(zx_join(signbit(x) ? "-" : "", zxv_string_from_utf8(digits, 1)),
                 zxv_string_from_utf8(digits + 1, (unsigned)(count - 1)), zx(power));
}

/* str() of a float, as Python writes it. */
static Value np_float_str(double x, Value name) {
  if (!isfinite(x)) {
    return zx(isnan(x) ? "nan" : x < 0 ? "-inf" : "inf");
  }
  char digits[ZIRAN_EXACT_DIGITS];
  int point;
  np_shortest(x, name, digits, &point);
  if (x != 0 && (point < -3 || point > 16)) {
    Value parts = np_scientific(x, name, 20);
    return zx_join(zx_get(parts, 0), zx_length(zx_get(parts, 1)) ? "." : "",
                   zx_get(parts, 1), zx_get(parts, 2));
  }
  Value parts = np_positional(x, name, 400);
  return zx_join(zx_get(parts, 0), ".",
                 zx_length(zx_get(parts, 1)) ? zx_get(parts, 1) : zx("0"));
}

typedef struct {
  Value name;
  int kind, exponent, places, left, right, tail, fixed, plus;
} NpFormat;

static Value np_trim_end(Value text) {
  int n = zx_length(text);
  while (n && zx_char_code(text, n - 1) == ' ') {
    n--;
  }
  return zxv_units(text, 0, n);
}

/* repr() of a text or of another object. */
static Value np_quoted(Value v) {
  if (!zxv_is_string(v)) {
    int own = !py_absent(v) && zx_equal(zxv_typeof(zx_get(v, "__repr__")), "function");
    return py_absent(v) ? zx("None") : own ? zx_method(v, "__repr__") : zx_text(v);
  }
  int single = zxv_find(v, zx("'"), 0) >= 0, both = zxv_find(v, zx("\""), 0) >= 0;
  const char *mark = single && !both ? "\"" : "'";
  Value parts = zx_list(mark);
  for (int i = 0; i < zx_length(v); i++) {
    int c = zx_char_code(v, i);
    char code[8];
    if (c == '\\' || (c == '\'' && *mark == '\'')) {
      zxv_append(parts, zx("\\"));
    }
    if (c < 32 || c == 127) {
      snprintf(code, sizeof code,
               c == '\n'   ? "\\n"
               : c == '\t' ? "\\t"
               : c == '\r' ? "\\r"
                           : "\\x%02x",
               c);
      zxv_append(parts, zx(code));
    } else {
      zxv_append(parts, zxv_units(v, i, 1));
    }
  }
  zxv_append(parts, zx(mark));
  return zxv_join_items(parts, zx(""));
}

static int np_wider(int width, Value text) {
  int n = zx_length(text);
  return n > width ? n : width;
}

/* The common width and number of digits for the floats of VALUES. */
static NpFormat np_float_format(Value values, Value name, int places, int plus) {
  NpFormat f = {name, 'f', 0, places, 0, 0, 0, 0, plus};
  double low = INFINITY, high = 0;
  int n = zx_length(values), odd = 0, negative = 0;
  for (int i = 0; i < n; i++) {
    double x = np_at(values, i), size = fabs(x);
    if (!isfinite(x)) {
      odd = 1;
      negative |= x < 0;
    } else if (size > 0) {
      low = size < low ? size : low;
      high = size > high ? size : high;
    }
  }
  int small = zx_truth(zx_get(np_print_options, "suppress")),
      whole = zx_equal(zx_get(np_print_options, "floatmode"), "fixed");
  if (high > 0) {
    f.exponent = high >= 1e8 || (!small && (low < 0.0001 || high / low > 1000));
  }
  for (int i = 0; i < n; i++) {
    double x = np_at(values, i);
    if (isfinite(x)) {
      Value parts =
          f.exponent ? np_scientific(x, name, places) : np_positional(x, name, places);
      Value first = zx_get(parts, 0);
      f.left = np_wider(f.left, plus && !signbit(x) ? zx_join("+", first) : first);
      f.right = np_wider(f.right, zx_get(parts, 1));
      f.tail = f.exponent ? np_wider(f.tail, zx_get(parts, 2)) : 0;
    }
  }
  f.fixed = f.exponent || whole;
  if (whole) {
    f.right = places;
  }
  if (odd) {
    int point = f.right + 1, nan = 3 - point, infinite = 3 + (negative || plus) - point;
    f.left = nan > f.left ? nan : f.left;
    f.left = infinite > f.left ? infinite : f.left;
  }
  return f;
}

static Value np_spaces(int count) {
  return zxv_repeat(zx(" "), count > 0 ? count : 0);
}

static Value np_float_item(const NpFormat *f, double x) {
  if (!isfinite(x)) {
    Value text = zx_join(x < 0     ? "-"
                         : f->plus ? "+"
                                   : "",
                         zx_get(np_print_options, isnan(x) ? "nanstr" : "infstr"));
    return zx_join(np_spaces(f->left + f->right + 1 - zx_length(text)), text);
  }
  Value parts = f->exponent ? np_scientific(x, f->name, f->places)
                            : np_positional(x, f->name, f->places);
  Value first = zx_get(parts, 0), after = zx_get(parts, 1);
  if (f->plus && !signbit(x)) {
    first = zx_join("+", first);
  }
  int missing = f->right - zx_length(after);
  Value fill =
      f->fixed ? zxv_repeat(zx("0"), missing > 0 ? missing : 0) : np_spaces(missing);
  return zx_join(np_spaces(f->left - zx_length(first)), first, ".", after, fill,
                 f->exponent ? zx_get(parts, 2) : zx(""));
}

typedef struct {
  NpFormat first, second;
  int width;
  Value data, dims, name, gap;
  int line, edge;
} NpText;

static Value np_plain_item(Value v, Value name) {
  int kind = np_kind(name);
  if (kind == 'b') {
    return zx(zx_truth(v) ? "True" : "False");
  }
  if (kind == 'U') {
    return np_quoted(v);
  }
  if (kind == 'O' || kind == 'S' || kind == 'V') {
    return zx_equal(zxv_typeof(v), "boolean") ? zx(zx_truth(v) ? "True" : "False")
           : zxv_is_number(v)                 ? zx_text(v)
                                              : np_quoted(v);
  }
  return np_int_text(zx_number(v));
}

static Value np_item_text(const NpText *t, int at) {
  Value v = zx_get(t->data, at);
  int kind = np_kind(t->name);
  if (kind == 'f') {
    return np_float_item(&t->first, zx_number(v));
  }
  if (kind == 'c') {
    int plain = zxv_is_number(v);
    Value real = np_float_item(&t->first, zx_number(plain ? v : zx_get(v, "real"))),
          imag = np_float_item(&t->second, plain ? 0 : zx_number(zx_get(v, "imag")));
    int n = zx_length(np_trim_end(imag));
    return zx_join(real, zxv_units(imag, 0, n), "j", np_spaces(zx_length(imag) - n));
  }
  Value text = np_plain_item(v, t->name);
  return zx_join(np_spaces(t->width - zx_length(text)), text);
}

/* Adds WORD to LINE, or starts a new line that begins with INDENT spaces. */
static Value np_extend(Value *lines, Value line, Value word, int width, int indent) {
  if (zx_length(line) + zx_length(word) > width && zx_length(line) > indent) {
    zxv_append(*lines, np_trim_end(line));
    line = np_spaces(indent);
  }
  return zx_join(line, word);
}

static Value np_block_text(const NpText *t, int axis, int offset, int indent,
                           int width) {
  int rank = zx_length(t->dims), left = rank - axis;
  if (!left) {
    return np_item_text(t, offset);
  }
  int n = np_dim(t->dims, axis), stride = np_stride(t->dims, axis);
  int cut = t->edge && 2 * t->edge < n;
  Value lines = zx_array();
  if (left == 1) {
    int stop = zx_length(np_trim_end(t->gap)), room = width - (stop > 1 ? stop : 1);
    Value line = np_spaces(indent);
    for (int i = 0; i < n; i++) {
      if (cut && i == t->edge) {
        line = zx_join(np_extend(&lines, line, zx("..."), room, indent), t->gap);
        i = n - t->edge;
      }
      line =
          np_extend(&lines, line, np_item_text(t, offset + i * stride), room, indent);
      if (i + 1 < n) {
        line = zx_join(line, t->gap);
      }
    }
    zxv_append(lines, line);
    Value text = zxv_join_items(lines, zx("\n"));
    return zx_join("[", zxv_units(text, indent, zx_length(text)), "]");
  }
  for (int i = 0; i < n; i++) {
    if (cut && i == t->edge) {
      zxv_append(lines, zx("..."));
      i = n - t->edge;
    }
    zxv_append(lines,
               np_block_text(t, axis + 1, offset + i * stride, indent + 1, width - 1));
  }
  Value gap =
      zx_join(np_trim_end(t->gap), zxv_repeat(zx("\n"), left - 1), np_spaces(indent));
  return zx_join("[", zxv_join_items(lines, gap), "]");
}

/* The elements that a shortened array still shows. */
static void np_shown(Value out, Value data, Value dims, int axis, int offset,
                     int edge) {
  if (axis == zx_length(dims)) {
    zxv_append(out, zx_get(data, offset));
    return;
  }
  int n = np_dim(dims, axis), stride = np_stride(dims, axis);
  for (int i = 0; i < n; i++) {
    if (2 * edge < n && i == edge) {
      i = n - edge;
    }
    np_shown(out, data, dims, axis + 1, offset + i * stride, edge);
  }
}

static Value np_array_text(Value a, Value gap, int prefix, int suffix, int places) {
  NpText t = {.data = zx_get(a, "_data"),
              .dims = np_dims(a),
              .name = np_dtype_name(a),
              .gap = gap,
              .line = (int)zx_number(zx_get(np_print_options, "linewidth")) - suffix};
  int n = zx_length(t.data), kind = np_kind(t.name);
  Value shown = t.data;
  if (!n) {
    return zx("[]");
  }
  if (n > zx_number(zx_get(np_print_options, "threshold"))) {
    t.edge = (int)zx_number(zx_get(np_print_options, "edgeitems"));
    shown = zx_array();
    np_shown(shown, t.data, t.dims, 0, 0, t.edge);
  }
  if (kind == 'f') {
    t.first = np_float_format(shown, t.name, places, 0);
  } else if (kind == 'c') {
    Value real = zx_array(), imag = zx_array();
    for (int i = 0; i < zx_length(shown); i++) {
      Value v = zx_get(shown, i);
      int plain = zxv_is_number(v);
      zxv_append(real, zx(zx_number(plain ? v : zx_get(v, "real"))));
      zxv_append(imag, zx(plain ? 0 : zx_number(zx_get(v, "imag"))));
    }
    t.first = np_float_format(real, zx("float64"), places, 0);
    t.second = np_float_format(imag, zx("float64"), places, 1);
  } else if (kind == 'i' || kind == 'u' || kind == 'b') {
    for (int i = 0; i < zx_length(shown); i++) {
      t.width = np_wider(t.width, np_plain_item(zx_get(shown, i), t.name));
    }
    if (kind == 'b' && zx_length(t.dims)) {
      t.width = 5;
    }
  }
  return np_block_text(&t, 0, 0, prefix + 1, t.line);
}

static int np_places(void) {
  return (int)zx_number(zx_get(np_print_options, "precision"));
}

/* str() of one element. */
static Value np_scalar_text(Value v, Value name) {
  int kind = np_kind(name);
  return kind == 'f'   ? np_float_str(zx_number(v), name)
         : kind == 'U' ? zx_text(v)
                       : np_plain_item(v, name);
}

static Value np_str(Value self, Value args) {
  (void)args;
  Value name = np_dtype_name(self);
  if (!zx_length(np_dims(self)) && np_kind(name) != 'c') {
    return np_scalar_text(zx_get(zx_get(self, "_data"), 0), name);
  }
  return np_array_text(self, zx(" "), 0, 0, np_places());
}

/* The type as np.array(..., dtype=...) takes it. */
static Value np_type_text(Value a) {
  Value name = np_dtype_name(a);
  return np_kind(name) == 'U'
             ? zx_join("'", zx_method(zx_get(a, "dtype"), "__str__"), "'")
             : name;
}

static Value np_shape_tuple(Value shape) {
  return zx_join("(", np_shape_text(shape, ", "), zx_length(shape) == 1 ? ",)" : ")");
}

static Value np_repr_with(Value a, Value gap, int places) {
  Value text = zx_join("array(", np_array_text(a, gap, 6, 1, places)),
        name = np_dtype_name(a), shape = np_dims(a), extra = zx_array();
  int n = zx_length(zx_get(a, "_data")), kind = np_kind(name);
  int implied = n && (zx_equal(name, "int64") || zx_equal(name, "float64") ||
                      zx_equal(name, "complex128") || kind == 'b');
  if ((!n && (zx_length(shape) != 1 || np_dim(shape, 0))) ||
      n > zx_number(zx_get(np_print_options, "threshold"))) {
    zxv_append(extra, zx_join("shape=", np_shape_tuple(shape)));
  }
  if (!implied) {
    zxv_append(extra, zx_join("dtype=", np_type_text(a)));
  }
  if (!zx_length(extra)) {
    return zx_join(text, ")");
  }
  text = zx_join(text, ",");
  Value rest = zx_join(zxv_join_items(extra, zx(", ")), ")");
  int from = 0;
  for (int i = 0; i < zx_length(text); i++) {
    if (zx_char_code(text, i) == '\n') {
      from = i + 1;
    }
  }
  int wide = zx_length(text) - from + zx_length(rest) + 1 >
             zx_number(zx_get(np_print_options, "linewidth"));
  return zx_join(text, wide ? "\n      " : " ", rest);
}

static Value np_repr(Value self, Value args) {
  (void)args;
  return np_repr_with(self, zx(", "), np_places());
}

#include "../text/unicode.h"
#include "../bytes/ziran_bytes.h"

#include "../python-string/py_unicode.h"

static Value np_float_hex(Value parse, Value args) {
  Value v = py_require_arg(args, zx_length(args), 0, zx_null(), "value");
  if (!zx_truth(parse)) {
    double x = zx_number(v);
    if (isnan(x)) {
      return zx("nan");
    }
    if (isinf(x)) {
      return zx(x < 0 ? "-inf" : "inf");
    }
    if (x == 0) {
      return zx(signbit(x) ? "-0x0.0p+0" : "0x0.0p+0");
    }
    int exp;
    double f = frexp(fabs(x), &exp) * 2;
    exp--;
    if (exp < -1022) {
      f = ldexp(f, exp + 1022);
      exp = -1022;
    }
    char digits[14], buf[40];
    int leading = (int)f;
    f -= leading;
    for (int i = 0; i < 13; i++) {
      f *= 16;
      digits[i] = "0123456789abcdef"[(int)f];
      f -= trunc(f);
    }
    digits[13] = 0;
    snprintf(buf, sizeof buf, "%s0x%d.%sp%+d", x < 0 ? "-" : "", leading, digits, exp);
    return zx(buf);
  }
  if (!zxv_is_string(v)) {
    py_throw("TypeError", "fromhex requires a string");
  }
  int i = 0, n = zx_length(v), negative = 0, dot = 0, count = 0, exp = 0;
  while (i < n && zx_text_is_space(zx_char_code(v, i))) {
    i++;
  }
  while (n > i && zx_text_is_space(zx_char_code(v, n - 1))) {
    n--;
  }
  if (i < n && (zx_char_code(v, i) == '-' || zx_char_code(v, i) == '+')) {
    negative = zx_char_code(v, i++) == '-';
  }
  Value word =
      zx_call(zxv_import("../text/casing.c", "lowercase"), zxv_units(v, i, n - i));
  if (zx_equal(word, "inf") || zx_equal(word, "infinity")) {
    return zx(negative ? -INFINITY : INFINITY);
  }
  if (zx_equal(word, "nan")) {
    return zx(NAN);
  }
  if (i + 1 < n && zx_char_code(v, i) == '0' &&
      ((int)zx_char_code(v, i + 1) | 32) == 'x') {
    i += 2;
  }
  double mantissa = 0;
  for (; i < n; i++) {
    int c = zx_char_code(v, i);
    if (c == '.' && !dot) {
      dot = 1;
      continue;
    }
    int digit = zx_hex_digit(c);
    if (digit < 0) {
      break;
    }
    count++;
    mantissa = mantissa * 16 + digit;
    if (dot) {
      exp -= 4;
    }
  }
  if (i < n && ((int)zx_char_code(v, i) | 32) == 'p') {
    i++;
    int sign = 1, power = 0;
    if (i < n && (zx_char_code(v, i) == '-' || zx_char_code(v, i) == '+')) {
      sign = zx_char_code(v, i++) == '-' ? -1 : 1;
    }
    if (i == n) {
      count = 0;
    }
    for (; i < n; i++) {
      int c = zx_char_code(v, i);
      if (c < '0' || c > '9') {
        break;
      }
      if (power < 100000) {
        power = power * 10 + c - '0';
      }
    }
    exp += sign * power;
  }
  if (i != n || !count) {
    py_throw("ValueError", "invalid hexadecimal floating-point string");
  }
  double x = ldexp(mantissa, exp);
  if (isinf(x)) {
    py_throw("OverflowError", "hexadecimal value too large to represent as a float");
  }
  return np_scalar(zx("float64"), zx(negative ? -x : x));
}
