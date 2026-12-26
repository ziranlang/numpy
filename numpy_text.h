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

/* Differences between the shared Unicode 15.1 categories and CPython 3.13
 * str predicates. Each table is the symmetric difference over all code points
 * between the indicated expression below and the corresponding predicate.
 * XID_Continue uses ("A" + chr(cp)).isidentifier(). */
static const ZxTextUnicodeRange np_numeric_diff[] = {
    {0xb2, 0xb3},       {0xb9, 0xb9},       {0xbc, 0xbe},       {0x9f4, 0x9f9},
    {0xb72, 0xb77},     {0xbf0, 0xbf2},     {0xc78, 0xc7e},     {0xd58, 0xd5e},
    {0xd70, 0xd78},     {0xf2a, 0xf33},     {0x1369, 0x137c},   {0x16ee, 0x16f0},
    {0x17f0, 0x17f9},   {0x19da, 0x19da},   {0x2070, 0x2070},   {0x2074, 0x2079},
    {0x2080, 0x2089},   {0x2150, 0x2182},   {0x2185, 0x2189},   {0x2460, 0x249b},
    {0x24ea, 0x24ff},   {0x2776, 0x2793},   {0x2cfd, 0x2cfd},   {0x3007, 0x3007},
    {0x3021, 0x3029},   {0x3038, 0x303a},   {0x3192, 0x3195},   {0x3220, 0x3229},
    {0x3248, 0x324f},   {0x3251, 0x325f},   {0x3280, 0x3289},   {0x32b1, 0x32bf},
    {0x3405, 0x3405},   {0x3483, 0x3483},   {0x382a, 0x382a},   {0x3b4d, 0x3b4d},
    {0x4e00, 0x4e00},   {0x4e03, 0x4e03},   {0x4e07, 0x4e07},   {0x4e09, 0x4e09},
    {0x4e24, 0x4e24},   {0x4e5d, 0x4e5d},   {0x4e8c, 0x4e8c},   {0x4e94, 0x4e94},
    {0x4e96, 0x4e96},   {0x4eac, 0x4eac},   {0x4ebf, 0x4ec0},   {0x4edf, 0x4edf},
    {0x4ee8, 0x4ee8},   {0x4f0d, 0x4f0d},   {0x4f70, 0x4f70},   {0x4fe9, 0x4fe9},
    {0x5006, 0x5006},   {0x5104, 0x5104},   {0x5146, 0x5146},   {0x5169, 0x5169},
    {0x516b, 0x516b},   {0x516d, 0x516d},   {0x5341, 0x5341},   {0x5343, 0x5345},
    {0x534c, 0x534c},   {0x53c1, 0x53c4},   {0x56db, 0x56db},   {0x58f1, 0x58f1},
    {0x58f9, 0x58f9},   {0x5e7a, 0x5e7a},   {0x5efe, 0x5eff},   {0x5f0c, 0x5f0e},
    {0x5f10, 0x5f10},   {0x62d0, 0x62d0},   {0x62fe, 0x62fe},   {0x634c, 0x634c},
    {0x67d2, 0x67d2},   {0x6d1e, 0x6d1e},   {0x6f06, 0x6f06},   {0x7396, 0x7396},
    {0x767e, 0x767e},   {0x7695, 0x7695},   {0x79ed, 0x79ed},   {0x8086, 0x8086},
    {0x842c, 0x842c},   {0x8cae, 0x8cae},   {0x8cb3, 0x8cb3},   {0x8d30, 0x8d30},
    {0x920e, 0x920e},   {0x94a9, 0x94a9},   {0x9621, 0x9621},   {0x9646, 0x9646},
    {0x964c, 0x964c},   {0x9678, 0x9678},   {0x96f6, 0x96f6},   {0xa6e6, 0xa6ef},
    {0xa830, 0xa835},   {0xf96b, 0xf96b},   {0xf973, 0xf973},   {0xf978, 0xf978},
    {0xf9b2, 0xf9b2},   {0xf9d1, 0xf9d1},   {0xf9d3, 0xf9d3},   {0xf9fd, 0xf9fd},
    {0x10107, 0x10133}, {0x10140, 0x10178}, {0x1018a, 0x1018b}, {0x102e1, 0x102fb},
    {0x10320, 0x10323}, {0x10341, 0x10341}, {0x1034a, 0x1034a}, {0x103d1, 0x103d5},
    {0x10858, 0x1085f}, {0x10879, 0x1087f}, {0x108a7, 0x108af}, {0x108fb, 0x108ff},
    {0x10916, 0x1091b}, {0x109bc, 0x109bd}, {0x109c0, 0x109cf}, {0x109d2, 0x109ff},
    {0x10a40, 0x10a48}, {0x10a7d, 0x10a7e}, {0x10a9d, 0x10a9f}, {0x10aeb, 0x10aef},
    {0x10b58, 0x10b5f}, {0x10b78, 0x10b7f}, {0x10ba9, 0x10baf}, {0x10cfa, 0x10cff},
    {0x10e60, 0x10e7e}, {0x10f1d, 0x10f26}, {0x10f51, 0x10f54}, {0x10fc5, 0x10fcb},
    {0x11052, 0x11065}, {0x111e1, 0x111f4}, {0x1173a, 0x1173b}, {0x118ea, 0x118f2},
    {0x11c5a, 0x11c6c}, {0x11fc0, 0x11fd4}, {0x12400, 0x1246e}, {0x16b5b, 0x16b61},
    {0x16e80, 0x16e96}, {0x1d2c0, 0x1d2d3}, {0x1d2e0, 0x1d2f3}, {0x1d360, 0x1d378},
    {0x1e8c7, 0x1e8cf}, {0x1ec71, 0x1ecab}, {0x1ecad, 0x1ecaf}, {0x1ecb1, 0x1ecb4},
    {0x1ed01, 0x1ed2d}, {0x1ed2f, 0x1ed3d}, {0x1f100, 0x1f10c}, {0x20001, 0x20001},
    {0x20064, 0x20064}, {0x200e2, 0x200e2}, {0x20121, 0x20121}, {0x2092a, 0x2092a},
    {0x20983, 0x20983}, {0x2098c, 0x2098c}, {0x2099c, 0x2099c}, {0x20aea, 0x20aea},
    {0x20afd, 0x20afd}, {0x20b19, 0x20b19}, {0x22390, 0x22390}, {0x22998, 0x22998},
    {0x23b1b, 0x23b1b}, {0x2626d, 0x2626d}, {0x2f890, 0x2f890}};
static const ZxTextUnicodeRange np_start_diff[] = {
    {0xb2, 0xb3},       {0xb9, 0xb9},       {0xbc, 0xbe},       {0x37a, 0x37a},
    {0x9f4, 0x9f9},     {0xb72, 0xb77},     {0xbf0, 0xbf2},     {0xc78, 0xc7e},
    {0xd58, 0xd5e},     {0xd70, 0xd78},     {0xe33, 0xe33},     {0xeb3, 0xeb3},
    {0xf2a, 0xf33},     {0x1369, 0x137c},   {0x17f0, 0x17f9},   {0x1885, 0x1886},
    {0x19da, 0x19da},   {0x2070, 0x2070},   {0x2074, 0x2079},   {0x2080, 0x2089},
    {0x2118, 0x2118},   {0x212e, 0x212e},   {0x2150, 0x215f},   {0x2189, 0x2189},
    {0x2460, 0x249b},   {0x24ea, 0x24ff},   {0x2776, 0x2793},   {0x2cfd, 0x2cfd},
    {0x2e2f, 0x2e2f},   {0x3192, 0x3195},   {0x3220, 0x3229},   {0x3248, 0x324f},
    {0x3251, 0x325f},   {0x3280, 0x3289},   {0x32b1, 0x32bf},   {0xa830, 0xa835},
    {0xfc5e, 0xfc63},   {0xfdfa, 0xfdfb},   {0xfe70, 0xfe70},   {0xfe72, 0xfe72},
    {0xfe74, 0xfe74},   {0xfe76, 0xfe76},   {0xfe78, 0xfe78},   {0xfe7a, 0xfe7a},
    {0xfe7c, 0xfe7c},   {0xfe7e, 0xfe7e},   {0xff9e, 0xff9f},   {0x10107, 0x10133},
    {0x10175, 0x10178}, {0x1018a, 0x1018b}, {0x102e1, 0x102fb}, {0x10320, 0x10323},
    {0x10858, 0x1085f}, {0x10879, 0x1087f}, {0x108a7, 0x108af}, {0x108fb, 0x108ff},
    {0x10916, 0x1091b}, {0x109bc, 0x109bd}, {0x109c0, 0x109cf}, {0x109d2, 0x109ff},
    {0x10a40, 0x10a48}, {0x10a7d, 0x10a7e}, {0x10a9d, 0x10a9f}, {0x10aeb, 0x10aef},
    {0x10b58, 0x10b5f}, {0x10b78, 0x10b7f}, {0x10ba9, 0x10baf}, {0x10cfa, 0x10cff},
    {0x10e60, 0x10e7e}, {0x10f1d, 0x10f26}, {0x10f51, 0x10f54}, {0x10fc5, 0x10fcb},
    {0x11052, 0x11065}, {0x111e1, 0x111f4}, {0x1173a, 0x1173b}, {0x118ea, 0x118f2},
    {0x11c5a, 0x11c6c}, {0x11fc0, 0x11fd4}, {0x16b5b, 0x16b61}, {0x16e80, 0x16e96},
    {0x1d2c0, 0x1d2d3}, {0x1d2e0, 0x1d2f3}, {0x1d360, 0x1d378}, {0x1e8c7, 0x1e8cf},
    {0x1ec71, 0x1ecab}, {0x1ecad, 0x1ecaf}, {0x1ecb1, 0x1ecb4}, {0x1ed01, 0x1ed2d},
    {0x1ed2f, 0x1ed3d}, {0x1f100, 0x1f10c}};
static const ZxTextUnicodeRange np_continuation_diff[] = {
    {0xb2, 0xb3},       {0xb7, 0xb7},       {0xb9, 0xb9},       {0xbc, 0xbe},
    {0x37a, 0x37a},     {0x387, 0x387},     {0x488, 0x489},     {0x61c, 0x61c},
    {0x903, 0x903},     {0x93b, 0x93b},     {0x93e, 0x940},     {0x949, 0x94c},
    {0x94e, 0x94f},     {0x982, 0x983},     {0x9be, 0x9c0},     {0x9c7, 0x9c8},
    {0x9cb, 0x9cc},     {0x9d7, 0x9d7},     {0x9f4, 0x9f9},     {0xa03, 0xa03},
    {0xa3e, 0xa40},     {0xa83, 0xa83},     {0xabe, 0xac0},     {0xac9, 0xac9},
    {0xacb, 0xacc},     {0xb02, 0xb03},     {0xb3e, 0xb3e},     {0xb40, 0xb40},
    {0xb47, 0xb48},     {0xb4b, 0xb4c},     {0xb57, 0xb57},     {0xb72, 0xb77},
    {0xbbe, 0xbbf},     {0xbc1, 0xbc2},     {0xbc6, 0xbc8},     {0xbca, 0xbcc},
    {0xbd7, 0xbd7},     {0xbf0, 0xbf2},     {0xc01, 0xc03},     {0xc41, 0xc44},
    {0xc78, 0xc7e},     {0xc82, 0xc83},     {0xcbe, 0xcbe},     {0xcc0, 0xcc4},
    {0xcc7, 0xcc8},     {0xcca, 0xccb},     {0xcd5, 0xcd6},     {0xcf3, 0xcf3},
    {0xd02, 0xd03},     {0xd3e, 0xd40},     {0xd46, 0xd48},     {0xd4a, 0xd4c},
    {0xd57, 0xd5e},     {0xd70, 0xd78},     {0xd82, 0xd83},     {0xdcf, 0xdd1},
    {0xdd8, 0xddf},     {0xdf2, 0xdf3},     {0xf2a, 0xf33},     {0xf3e, 0xf3f},
    {0xf7f, 0xf7f},     {0x102b, 0x102c},   {0x1031, 0x1031},   {0x1038, 0x1038},
    {0x103b, 0x103c},   {0x1056, 0x1057},   {0x1062, 0x1064},   {0x1067, 0x106d},
    {0x1083, 0x1084},   {0x1087, 0x108c},   {0x108f, 0x108f},   {0x109a, 0x109c},
    {0x1372, 0x137c},   {0x1715, 0x1715},   {0x1734, 0x1734},   {0x17b6, 0x17b6},
    {0x17be, 0x17c5},   {0x17c7, 0x17c8},   {0x17f0, 0x17f9},   {0x180e, 0x180e},
    {0x1923, 0x1926},   {0x1929, 0x192b},   {0x1930, 0x1931},   {0x1933, 0x1938},
    {0x1a19, 0x1a1a},   {0x1a55, 0x1a55},   {0x1a57, 0x1a57},   {0x1a61, 0x1a61},
    {0x1a63, 0x1a64},   {0x1a6d, 0x1a72},   {0x1abe, 0x1abe},   {0x1b04, 0x1b04},
    {0x1b35, 0x1b35},   {0x1b3b, 0x1b3b},   {0x1b3d, 0x1b41},   {0x1b43, 0x1b44},
    {0x1b82, 0x1b82},   {0x1ba1, 0x1ba1},   {0x1ba6, 0x1ba7},   {0x1baa, 0x1baa},
    {0x1be7, 0x1be7},   {0x1bea, 0x1bec},   {0x1bee, 0x1bee},   {0x1bf2, 0x1bf3},
    {0x1c24, 0x1c2b},   {0x1c34, 0x1c35},   {0x1ce1, 0x1ce1},   {0x1cf7, 0x1cf7},
    {0x200b, 0x200b},   {0x200e, 0x200f},   {0x202a, 0x202e},   {0x203f, 0x2040},
    {0x2054, 0x2054},   {0x2060, 0x2064},   {0x2066, 0x2070},   {0x2074, 0x2079},
    {0x2080, 0x2089},   {0x20dd, 0x20e0},   {0x20e2, 0x20e4},   {0x2118, 0x2118},
    {0x212e, 0x212e},   {0x2150, 0x215f},   {0x2189, 0x2189},   {0x2460, 0x249b},
    {0x24ea, 0x24ff},   {0x2776, 0x2793},   {0x2cfd, 0x2cfd},   {0x2e2f, 0x2e2f},
    {0x302e, 0x302f},   {0x30fb, 0x30fb},   {0x3192, 0x3195},   {0x3220, 0x3229},
    {0x3248, 0x324f},   {0x3251, 0x325f},   {0x3280, 0x3289},   {0x32b1, 0x32bf},
    {0xa670, 0xa672},   {0xa823, 0xa824},   {0xa827, 0xa827},   {0xa830, 0xa835},
    {0xa880, 0xa881},   {0xa8b4, 0xa8c3},   {0xa952, 0xa953},   {0xa983, 0xa983},
    {0xa9b4, 0xa9b5},   {0xa9ba, 0xa9bb},   {0xa9be, 0xa9c0},   {0xaa2f, 0xaa30},
    {0xaa33, 0xaa34},   {0xaa4d, 0xaa4d},   {0xaa7b, 0xaa7b},   {0xaa7d, 0xaa7d},
    {0xaaeb, 0xaaeb},   {0xaaee, 0xaaef},   {0xaaf5, 0xaaf5},   {0xabe3, 0xabe4},
    {0xabe6, 0xabe7},   {0xabe9, 0xabea},   {0xabec, 0xabec},   {0xfc5e, 0xfc63},
    {0xfdfa, 0xfdfb},   {0xfe33, 0xfe34},   {0xfe4d, 0xfe4f},   {0xfe70, 0xfe70},
    {0xfe72, 0xfe72},   {0xfe74, 0xfe74},   {0xfe76, 0xfe76},   {0xfe78, 0xfe78},
    {0xfe7a, 0xfe7a},   {0xfe7c, 0xfe7c},   {0xfe7e, 0xfe7e},   {0xfeff, 0xfeff},
    {0xff3f, 0xff3f},   {0xff65, 0xff65},   {0x10107, 0x10133}, {0x10175, 0x10178},
    {0x1018a, 0x1018b}, {0x102e1, 0x102fb}, {0x10320, 0x10323}, {0x10858, 0x1085f},
    {0x10879, 0x1087f}, {0x108a7, 0x108af}, {0x108fb, 0x108ff}, {0x10916, 0x1091b},
    {0x109bc, 0x109bd}, {0x109c0, 0x109cf}, {0x109d2, 0x109ff}, {0x10a40, 0x10a48},
    {0x10a7d, 0x10a7e}, {0x10a9d, 0x10a9f}, {0x10aeb, 0x10aef}, {0x10b58, 0x10b5f},
    {0x10b78, 0x10b7f}, {0x10ba9, 0x10baf}, {0x10cfa, 0x10cff}, {0x10e60, 0x10e7e},
    {0x10f1d, 0x10f26}, {0x10f51, 0x10f54}, {0x10fc5, 0x10fcb}, {0x11000, 0x11000},
    {0x11002, 0x11002}, {0x11052, 0x11065}, {0x11082, 0x11082}, {0x110b0, 0x110b2},
    {0x110b7, 0x110b8}, {0x1112c, 0x1112c}, {0x11145, 0x11146}, {0x11182, 0x11182},
    {0x111b3, 0x111b5}, {0x111bf, 0x111c0}, {0x111ce, 0x111ce}, {0x111e1, 0x111f4},
    {0x1122c, 0x1122e}, {0x11232, 0x11233}, {0x11235, 0x11235}, {0x112e0, 0x112e2},
    {0x11302, 0x11303}, {0x1133e, 0x1133f}, {0x11341, 0x11344}, {0x11347, 0x11348},
    {0x1134b, 0x1134d}, {0x11357, 0x11357}, {0x11362, 0x11363}, {0x11435, 0x11437},
    {0x11440, 0x11441}, {0x11445, 0x11445}, {0x114b0, 0x114b2}, {0x114b9, 0x114b9},
    {0x114bb, 0x114be}, {0x114c1, 0x114c1}, {0x115af, 0x115b1}, {0x115b8, 0x115bb},
    {0x115be, 0x115be}, {0x11630, 0x11632}, {0x1163b, 0x1163c}, {0x1163e, 0x1163e},
    {0x116ac, 0x116ac}, {0x116ae, 0x116af}, {0x116b6, 0x116b6}, {0x11720, 0x11721},
    {0x11726, 0x11726}, {0x1173a, 0x1173b}, {0x1182c, 0x1182e}, {0x11838, 0x11838},
    {0x118ea, 0x118f2}, {0x11930, 0x11935}, {0x11937, 0x11938}, {0x1193d, 0x1193d},
    {0x11940, 0x11940}, {0x11942, 0x11942}, {0x119d1, 0x119d3}, {0x119dc, 0x119df},
    {0x119e4, 0x119e4}, {0x11a39, 0x11a39}, {0x11a57, 0x11a58}, {0x11a97, 0x11a97},
    {0x11c2f, 0x11c2f}, {0x11c3e, 0x11c3e}, {0x11c5a, 0x11c6c}, {0x11ca9, 0x11ca9},
    {0x11cb1, 0x11cb1}, {0x11cb4, 0x11cb4}, {0x11d8a, 0x11d8e}, {0x11d93, 0x11d94},
    {0x11d96, 0x11d96}, {0x11ef5, 0x11ef6}, {0x11f03, 0x11f03}, {0x11f34, 0x11f35},
    {0x11f3e, 0x11f3f}, {0x11f41, 0x11f41}, {0x11fc0, 0x11fd4}, {0x16b5b, 0x16b61},
    {0x16e80, 0x16e96}, {0x16f51, 0x16f87}, {0x16ff0, 0x16ff1}, {0x1bca0, 0x1bca3},
    {0x1d165, 0x1d166}, {0x1d16d, 0x1d17a}, {0x1d2c0, 0x1d2d3}, {0x1d2e0, 0x1d2f3},
    {0x1d360, 0x1d378}, {0x1e8c7, 0x1e8cf}, {0x1ec71, 0x1ecab}, {0x1ecad, 0x1ecaf},
    {0x1ecb1, 0x1ecb4}, {0x1ed01, 0x1ed2d}, {0x1ed2f, 0x1ed3d}, {0x1f100, 0x1f10c},
    {0xe0001, 0xe0001}, {0xe0020, 0xe007f}};
static const ZxTextUnicodeRange np_printable_diff[] = {
    {0x61c, 0x61c},     {0x903, 0x903},     {0x93b, 0x93b},     {0x93e, 0x940},
    {0x949, 0x94c},     {0x94e, 0x94f},     {0x982, 0x983},     {0x9be, 0x9c0},
    {0x9c7, 0x9c8},     {0x9cb, 0x9cc},     {0x9d7, 0x9d7},     {0xa03, 0xa03},
    {0xa3e, 0xa40},     {0xa83, 0xa83},     {0xabe, 0xac0},     {0xac9, 0xac9},
    {0xacb, 0xacc},     {0xb02, 0xb03},     {0xb3e, 0xb3e},     {0xb40, 0xb40},
    {0xb47, 0xb48},     {0xb4b, 0xb4c},     {0xb57, 0xb57},     {0xbbe, 0xbbf},
    {0xbc1, 0xbc2},     {0xbc6, 0xbc8},     {0xbca, 0xbcc},     {0xbd7, 0xbd7},
    {0xc01, 0xc03},     {0xc41, 0xc44},     {0xc82, 0xc83},     {0xcbe, 0xcbe},
    {0xcc0, 0xcc4},     {0xcc7, 0xcc8},     {0xcca, 0xccb},     {0xcd5, 0xcd6},
    {0xcf3, 0xcf3},     {0xd02, 0xd03},     {0xd3e, 0xd40},     {0xd46, 0xd48},
    {0xd4a, 0xd4c},     {0xd57, 0xd57},     {0xd82, 0xd83},     {0xdcf, 0xdd1},
    {0xdd8, 0xddf},     {0xdf2, 0xdf3},     {0xf3e, 0xf3f},     {0xf7f, 0xf7f},
    {0x102b, 0x102c},   {0x1031, 0x1031},   {0x1038, 0x1038},   {0x103b, 0x103c},
    {0x1056, 0x1057},   {0x1062, 0x1064},   {0x1067, 0x106d},   {0x1083, 0x1084},
    {0x1087, 0x108c},   {0x108f, 0x108f},   {0x109a, 0x109c},   {0x1715, 0x1715},
    {0x1734, 0x1734},   {0x17b6, 0x17b6},   {0x17be, 0x17c5},   {0x17c7, 0x17c8},
    {0x180e, 0x180e},   {0x1923, 0x1926},   {0x1929, 0x192b},   {0x1930, 0x1931},
    {0x1933, 0x1938},   {0x1a19, 0x1a1a},   {0x1a55, 0x1a55},   {0x1a57, 0x1a57},
    {0x1a61, 0x1a61},   {0x1a63, 0x1a64},   {0x1a6d, 0x1a72},   {0x1b04, 0x1b04},
    {0x1b35, 0x1b35},   {0x1b3b, 0x1b3b},   {0x1b3d, 0x1b41},   {0x1b43, 0x1b44},
    {0x1b82, 0x1b82},   {0x1ba1, 0x1ba1},   {0x1ba6, 0x1ba7},   {0x1baa, 0x1baa},
    {0x1be7, 0x1be7},   {0x1bea, 0x1bec},   {0x1bee, 0x1bee},   {0x1bf2, 0x1bf3},
    {0x1c24, 0x1c2b},   {0x1c34, 0x1c35},   {0x1ce1, 0x1ce1},   {0x1cf7, 0x1cf7},
    {0x200b, 0x200f},   {0x202a, 0x202e},   {0x2060, 0x2064},   {0x2066, 0x206f},
    {0x302e, 0x302f},   {0xa823, 0xa824},   {0xa827, 0xa827},   {0xa880, 0xa881},
    {0xa8b4, 0xa8c3},   {0xa952, 0xa953},   {0xa983, 0xa983},   {0xa9b4, 0xa9b5},
    {0xa9ba, 0xa9bb},   {0xa9be, 0xa9c0},   {0xaa2f, 0xaa30},   {0xaa33, 0xaa34},
    {0xaa4d, 0xaa4d},   {0xaa7b, 0xaa7b},   {0xaa7d, 0xaa7d},   {0xaaeb, 0xaaeb},
    {0xaaee, 0xaaef},   {0xaaf5, 0xaaf5},   {0xabe3, 0xabe4},   {0xabe6, 0xabe7},
    {0xabe9, 0xabea},   {0xabec, 0xabec},   {0xfeff, 0xfeff},   {0x11000, 0x11000},
    {0x11002, 0x11002}, {0x11082, 0x11082}, {0x110b0, 0x110b2}, {0x110b7, 0x110b8},
    {0x1112c, 0x1112c}, {0x11145, 0x11146}, {0x11182, 0x11182}, {0x111b3, 0x111b5},
    {0x111bf, 0x111c0}, {0x111ce, 0x111ce}, {0x1122c, 0x1122e}, {0x11232, 0x11233},
    {0x11235, 0x11235}, {0x112e0, 0x112e2}, {0x11302, 0x11303}, {0x1133e, 0x1133f},
    {0x11341, 0x11344}, {0x11347, 0x11348}, {0x1134b, 0x1134d}, {0x11357, 0x11357},
    {0x11362, 0x11363}, {0x11435, 0x11437}, {0x11440, 0x11441}, {0x11445, 0x11445},
    {0x114b0, 0x114b2}, {0x114b9, 0x114b9}, {0x114bb, 0x114be}, {0x114c1, 0x114c1},
    {0x115af, 0x115b1}, {0x115b8, 0x115bb}, {0x115be, 0x115be}, {0x11630, 0x11632},
    {0x1163b, 0x1163c}, {0x1163e, 0x1163e}, {0x116ac, 0x116ac}, {0x116ae, 0x116af},
    {0x116b6, 0x116b6}, {0x11720, 0x11721}, {0x11726, 0x11726}, {0x1182c, 0x1182e},
    {0x11838, 0x11838}, {0x11930, 0x11935}, {0x11937, 0x11938}, {0x1193d, 0x1193d},
    {0x11940, 0x11940}, {0x11942, 0x11942}, {0x119d1, 0x119d3}, {0x119dc, 0x119df},
    {0x119e4, 0x119e4}, {0x11a39, 0x11a39}, {0x11a57, 0x11a58}, {0x11a97, 0x11a97},
    {0x11c2f, 0x11c2f}, {0x11c3e, 0x11c3e}, {0x11ca9, 0x11ca9}, {0x11cb1, 0x11cb1},
    {0x11cb4, 0x11cb4}, {0x11d8a, 0x11d8e}, {0x11d93, 0x11d94}, {0x11d96, 0x11d96},
    {0x11ef5, 0x11ef6}, {0x11f03, 0x11f03}, {0x11f34, 0x11f35}, {0x11f3e, 0x11f3f},
    {0x11f41, 0x11f41}, {0x16f51, 0x16f87}, {0x16ff0, 0x16ff1}, {0x1bca0, 0x1bca3},
    {0x1d165, 0x1d166}, {0x1d16d, 0x1d17a}, {0xe0001, 0xe0001}, {0xe0020, 0xe007f}};

#define NP_DIFF(name, c)                                                               \
  zx_text_unicode_contains(c, np_##name##_diff,                                        \
                           sizeof(np_##name##_diff) / sizeof(ZxTextUnicodeRange))

static Value np_text_predicate(Value op, Value s) {
  int printable = zx_equal(op, "isprintable"), numeric = zx_equal(op, "isnumeric"),
      decimal = zx_equal(op, "isdecimal");
  for (size_t at = 0; at < (size_t)zx_length(s);) {
    int first = !at;
    unsigned c = py_string_point(s, &at);
    int ok = decimal     ? zx_text_is_decimal(c)
             : numeric   ? zx_text_is_decimal(c) ^ NP_DIFF(numeric, c)
             : printable ? (c == 32 || zx_text_is_alnum(c) || zx_text_is_symbol(c) ||
                            zx_text_is_combining(c)) ^
                               NP_DIFF(printable, c)
             : first ? (c == '_' || (zx_text_is_alnum(c) && !zx_text_is_decimal(c))) ^
                           NP_DIFF(start, c)
                     : (c == '_' || zx_text_is_alnum(c) || zx_text_is_combining(c)) ^
                           NP_DIFF(continuation, c);
    if (!ok) {
      return zx_bool(0);
    }
  }
  return zx_bool(printable || zx_length(s));
}

#undef NP_DIFF

static Value np_split_lines(Value s, int keep, int binary) {
  Value lines = zx_array();
  int start = 0, n = zx_length(s);
  for (int i = 0; i < n; i++) {
    int c = zx_char_code(s, i);
    if (c == 10 || c == 13 ||
        (!binary && (c == 11 || c == 12 || (c >= 28 && c <= 30) || c == 133 ||
                     c == 0x2028 || c == 0x2029))) {
      int end = i;
      if (c == 13 && i + 1 < n && zx_char_code(s, i + 1) == 10) {
        i++;
      }
      zxv_append(lines, zxv_units(s, start, (keep ? i + 1 : end) - start));
      start = i + 1;
    }
  }
  if (start < n) {
    zxv_append(lines, zxv_units_after(s, start));
  }
  return lines;
}

static Value np_text_lookup(Value obj, Value key) {
  return py_is_map(obj) ? zx_method(obj, "get", key, zx_undefined()) : zx_get(obj, key);
}

static Value np_brace_format(Value s, Value args, int mapped) {
  Value out = zx_array(), kw;
  int argc = py_split_args(args, &kw), next = 0, automatic = 0, manual = 0;
  if (mapped) {
    kw = zx_get(args, 0);
  }
  int n = zx_length(s);
  for (int i = 0; i < n;) {
    int c = zx_char_code(s, i++);
    if (c != '{' && c != '}') {
      zxv_append(out, zxv_char(c));
      continue;
    }
    if (i < n && zx_char_code(s, i) == c) {
      zxv_append(out, zxv_char(c));
      i++;
      continue;
    }
    if (c == '}') {
      py_throw("ValueError", "Single '}' encountered in format string");
    }
    int start = i, digits = 1;
    while (i < n && zx_char_code(s, i) != '}' && zx_char_code(s, i) != ':') {
      int ch = zx_char_code(s, i++);
      digits &= ch >= '0' && ch <= '9';
    }
    Value key = zxv_units(s, start, i - start), spec = zx(""), v;
    if (i < n && zx_char_code(s, i) == ':') {
      start = ++i;
      while (i < n && zx_char_code(s, i) != '}') {
        i++;
      }
      spec = zxv_units(s, start, i - start);
    }
    if (i == n) {
      py_throw("ValueError", "expected '}' before end of string");
    }
    i++;
    if (digits) {
      if (mapped) {
        py_throw("ValueError", "Format string contains positional fields");
      }
      if (zx_length(key)) {
        manual = 1;
      } else {
        automatic = 1;
      }
      if (automatic && manual) {
        py_throw("ValueError", "cannot mix automatic and manual field numbering");
      }
      double idx = automatic ? next++ : zx_number(key);
      if (idx >= argc) {
        py_throw("IndexError", "replacement index out of range");
      }
      v = zx_get(args, idx);
    } else {
      if (py_absent(kw)) {
        py_throw_val("KeyError", key);
      }
      v = np_text_lookup(kw, key);
      if (zx_equal(v, zx_undefined())) {
        py_throw_val("KeyError", key);
      }
    }
    if (zx_length(spec)) {
      v = zx_call(zxv_import("../python/format.c", "format"), v, spec,
                  zxv_is_string(v)                                        ? "str"
                  : py_is_float(v) || trunc(zx_number(v)) != zx_number(v) ? "float"
                                                                          : "int");
    }
    zxv_append(out, zx_text(v));
  }
  return zxv_join_items(out, zx(""));
}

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
