#include "../bytes/ieee754.h"

/* Type identifiers are shared by callable scalar constructors, dtype queries,
 * and the data conversions performed by array, asarray and astype. */
static const char *const np_aliases[][2] = {{"bool", "bool"},
                                            {"bool_", "bool"},
                                            {"int8", "int8"},
                                            {"byte", "int8"},
                                            {"int16", "int16"},
                                            {"short", "int16"},
                                            {"int32", "int32"},
                                            {"intc", "int32"},
                                            {"int64", "int64"},
                                            {"int_", "int64"},
                                            {"long", "int64"},
                                            {"longlong", "int64"},
                                            {"intp", "int64"},
                                            {"uint8", "uint8"},
                                            {"ubyte", "uint8"},
                                            {"uint16", "uint16"},
                                            {"ushort", "uint16"},
                                            {"uint32", "uint32"},
                                            {"uintc", "uint32"},
                                            {"uint64", "uint64"},
                                            {"uint", "uint64"},
                                            {"ulong", "uint64"},
                                            {"ulonglong", "uint64"},
                                            {"uintp", "uint64"},
                                            {"float16", "float16"},
                                            {"half", "float16"},
                                            {"single", "float32"},
                                            {"float32", "float32"},
                                            {"double", "float64"},
                                            {"float64", "float64"},
                                            {"float128", "float128"},
                                            {"longdouble", "float128"},
                                            {"csingle", "complex64"},
                                            {"complex64", "complex64"},
                                            {"complex128", "complex128"},
                                            {"cdouble", "complex128"},
                                            {"complex256", "complex256"},
                                            {"clongdouble", "complex256"},
                                            {"object_", "object"},
                                            {"bytes_", "bytes"},
                                            {"str_", "str"},
                                            {"void", "void"}};
static Value np_constructors;
static void np_bind_scalar_members(Value fn, Value name);

static Value np_dtype_name(Value value) {
  if (py_absent(value)) {
    return zx("float64");
  }
  if (np_is_array(value)) {
    value = zx_get(value, "dtype");
  }
  if (!zxv_is_string(value)) {
    if (!py_absent(value) && zxv_is_string(zx_get(value, "name")) &&
        !zx_equal(zxv_typeof(value), "function")) {
      return zx_get(value, "name");
    }
    Value keys = zxv_keys(np_constructors);
    for (int i = 0; i < zx_length(keys); i++) {
      Value name = zx_get(keys, i);
      if (zx_equal(zx_get(np_constructors, name), value)) {
        return name;
      }
    }
    Value name = zx_get(value, "__name__");
    if (!zxv_is_string(name)) {
      name = zx_get(value, "name");
    }
    if (zxv_is_string(name)) {
      return np_dtype_name(name);
    }
    if (np_is_number(value)) {
      return zx(py_is_float(value) ? "float64" : "int64");
    }
    py_throw("TypeError", "expected a data type");
  }
  if (zx_equal(value, "int") || zx_equal(value, "i8")) {
    return zx("int64");
  }
  if (zx_equal(value, "float") || zx_equal(value, "f8")) {
    return zx("float64");
  }
  if (zx_equal(value, "complex")) {
    return zx("complex128");
  }
  if (zx_length(value) == 2) {
    Value kind = zx_get(value, 0);
    int size = zx_number(zx_get(value, 1));
    if ((zx_equal(kind, "i") || zx_equal(kind, "u") || zx_equal(kind, "f") ||
         zx_equal(kind, "c")) &&
        size > 0) {
      return zx_join(zx_equal(kind, "i")   ? "int"
                     : zx_equal(kind, "u") ? "uint"
                     : zx_equal(kind, "f") ? "float"
                                           : "complex",
                     zx_text(zx(8 * size)));
    }
  }
  for (size_t i = 0; i < sizeof(np_aliases) / sizeof(np_aliases[0]); i++) {
    if (zx_equal(value, np_aliases[i][0])) {
      return zx(np_aliases[i][1]);
    }
  }
  return value;
}

static int np_dtype_bytes(Value name) {
  if (zx_equal(name, "bool")) {
    return 1;
  }
  if (zx_equal(name, "object")) {
    return 8;
  }
  int bits = 0;
  for (int i = 0; i < zx_length(name); i++) {
    int c = zx_char_code(name, i);
    if (c >= '0' && c <= '9') {
      bits = bits * 10 + c - '0';
    }
  }
  return bits / 8;
}

static int np_kind(Value name) {
  if (zx_equal(name, "bool")) {
    return 'b';
  }
  if (zx_equal(name, "bytes")) {
    return 'S';
  }
  if (zx_equal(name, "str")) {
    return 'U';
  }
  if (zx_equal(name, "object")) {
    return 'O';
  }
  if (zx_equal(name, "void")) {
    return 'V';
  }
  return zx_char_code(name, 0);
}

static Value np_dtype_text(Value self, Value args) {
  (void)args;
  Value name = zx_get(self, "name");
  return np_kind(name) == 'U' ? zx_get(self, "str") : name;
}

static Value np_dtype_repr(Value self, Value args) {
  int object = zx_equal(zx_get(self, "name"), "object");
  return zx_join("dtype('", object ? zx("O") : np_dtype_text(self, args), "')");
}

static Value np_dtype_equal(Value context, Value args) {
  Value other = zx_get(args, 0);
  int same = !py_absent(other) && !zxv_is_number(other) && !zxv_is_array(other) &&
             zx_equal(zx_get(zx_get(context, 0), "name"), np_dtype_name(other));
  return zx_bool(same == zx_truth(zx_get(context, 1)));
}

/* The characters of the longest text, as "<U5", and the bytes they take. */
static int np_text_width(Value type, Value data, int width) {
  for (int i = 0; i < zx_length(data); i++) {
    Value v = zx_get(data, i);
    int n = zxv_is_string(v) ? zx_length(v) : 0;
    width = n > width ? n : width;
  }
  zx_set(type, "str", zx_join("<U", np_int_text(width)));
  zx_set(type, "itemsize", 4 * width);
  return 4 * width;
}

static Value np_descriptor(Value val);

static Value np_dtype_order(Value self, Value args) {
  Value order = zx_get(args, 0), old = zx_get(self, "byteorder");
  int c = py_absent(order) ? 'S' : zx_char_code(order, 0);
  if (c == 's' || c == 'S') {
    c = zx_equal(old, ">") ? '<' : '>';
  } else if (c == 'l' || c == 'L') {
    c = '<';
  } else if (c == 'b' || c == 'B') {
    c = '>';
  } else if (c == 'n' || c == 'N') {
    c = '=';
  } else if (c == 'i' || c == 'I') {
    c = '|';
  }
  if (c != '<' && c != '>' && c != '=' && c != '|') {
    py_throw("ValueError", "invalid byte order");
  }
  if (zx_equal(old, "|") || c == '|') {
    return self;
  }
  Value result = np_descriptor(zx_get(self, "name")), text = zx_get(self, "str");
  zx_set(result, "byteorder", c == '>' ? ">" : c == '<' ? "<" : "=");
  zx_set(result, "isnative", zx_bool(c != '>'));
  zx_set(result, "str",
         zx_join(c == '>' ? ">" : "<", zxv_units(text, 1, zx_length(text) - 1)));
  return result;
}

static Value np_rec_dtype(Value specs, Value names, Value columns);
static Value np_rec_layout(Value specs, Value names, Value columns, Value titles,
                           int aligned, Value order, int depth);
static Value np_rec_leaf(Value spec, Value order, int depth);
static Value np_rec_ctor(Value op, Value args);
static Value np_rec_reinterpret(Value a, Value d);

static int np_rec_spec(Value d) {
  return !py_absent(d) && (zxv_is_array(d) || py_is_map(d) ||
                           (!zxv_is_string(d) && (!py_absent(zx_get(d, "_types")) ||
                                                  !py_absent(zx_get(d, "formats")))) ||
                           (zxv_is_string(d) && zx_length(py_split(d, zx(","))) > 1));
}

static Value np_dtype_descr(Value self, Value args) {
  (void)args;
  Value names = zx_get(self, "names");
  if (!py_absent(names)) {
    Value fields = zx_get(self, "fields"), out = zx_array();
    int end = 0;
    for (int j = 0; j < zx_length(names); j++) {
      Value key = zx_get(names, j), entry = zx_get(fields, key),
            field = zx_get(entry, 0);
      int offset = zx_number(zx_get(entry, 1));
      if (offset < end) {
        py_throw("ValueError",
                 "dtype.descr is not defined for overlapping or out-of-order fields");
      }
      if (offset > end) {
        zxv_append(out, py_tuple_from_array(
                            zx_list("", zx_join("|V", np_int_text(offset - end)))));
      }
      if (zx_length(entry) > 2) {
        key = py_tuple_from_array(zx_list(zx_get(entry, 2), key));
      }
      zxv_append(out, py_tuple_from_array(zx_list(key, py_absent(zx_get(field, "names"))
                                                           ? zx_get(field, "str")
                                                           : zx_get(field, "descr"))));
      end = offset + zx_number(zx_get(field, "itemsize"));
    }
    int trailing = zx_number(zx_get(self, "itemsize")) - end;
    if (trailing > 0) {
      zxv_append(
          out, py_tuple_from_array(zx_list("", zx_join("|V", np_int_text(trailing)))));
    }
    return out;
  }
  return zx_list(py_tuple_from_array(zx_list("", zx_get(self, "str"))));
}

static Value np_type_ctor(const char *name);

/* A dtype can need its scalar class even without a direct import of it. */
static Value np_descriptor_type(Value name) {
  Value ctor = zx_get(np_constructors, name);
  if (py_absent(ctor)) {
    for (size_t i = 0; i < sizeof(np_aliases) / sizeof(*np_aliases); i++) {
      if (zx_equal(name, np_aliases[i][1])) {
        return np_type_ctor(np_aliases[i][1]);
      }
    }
  }
  return ctor;
}

static Value np_descriptor(Value val) {
  Value name = np_dtype_name(val);
  int size = np_dtype_bytes(name);
  char code[2] = {(char)np_kind(name), 0};
  Value d = zx_props("name", name, "kind", zx(code), "itemsize", size, "isnative",
                     zx_bool(1), "byteorder", size > 1 ? "=" : "|", "str",
                     zx_join(size > 1 ? "<" : "|", code, zx_text(zx(size))), "type",
                     np_descriptor_type(name));
  /* NumPy 2 type numbers and ABI characters for the homogeneous dtypes. */
  int k = code[0];
  int num = k == 'b'               ? 0
            : k == 'i' || k == 'u' ? (size == 1   ? 1
                                      : size == 2 ? 3
                                      : size == 4 ? 5
                                                  : 7) +
                                         (k == 'u')
            : k == 'f' ? (size == 2   ? 23
                          : size == 4 ? 11
                          : size == 8 ? 12
                                      : 13)
            : k == 'c' ? (size == 8    ? 14
                          : size == 16 ? 15
                                       : 16)
            : k == 'O' ? 17
            : k == 'S' ? 18
            : k == 'U' ? 19
            : k == 'V' ? 20
            : k == 'd' ? 21
                       : 22;
  char symbol[2] = {"?bBhHiIlLqQfdgFDGOSUVMme"[num], 0};
  if (k == 'O' || k == 'U') {
    zx_set(d, "byteorder", k == 'O' ? "|" : "=");
    zx_set(d, "str", k == 'O' ? "|O" : "<U0");
  }
  zx_set(d, "char", zx(symbol));
  zx_set(d, "num", num);
  zx_set(d, "alignment", k == 'c' ? size / 2 : k == 'U' ? 4 : size ? size : 1);
  zx_set(d, "flags", k == 'O' ? 63 : k == 'U' ? 8 : 0);
  zx_set(d, "hasobject", zx_bool(k == 'O'));
  zx_set(d, "isalignedstruct", zx_bool(0));
  zx_set(d, "isbuiltin", num == 21 || num == 22 ? 0 : 1);
  zx_set(d, "ndim", 0);
  zx_set(d, "shape", py_tuple_from_array(zx_array()));
  zx_set(d, "fields", zx_null());
  zx_set(d, "names", zx_null());
  zx_set(d, "metadata", zx_null());
  zx_set(d, "subdtype", zx_null());
  zx_set(d, "base", d);
  zxv_define_property(d, zx("descr"), zx_props("get", zxv_bind(np_dtype_descr, d)));
  zx_set(d, "newbyteorder", zxv_bind(np_dtype_order, d));
  zx_set(d, "__str__", zxv_bind(np_dtype_text, d));
  zx_set(d, "__repr__", zxv_bind(np_dtype_repr, d));
  zx_set(d, "__eq__", zxv_bind(np_dtype_equal, zx_list(d, 1)));
  zx_set(d, "__ne__", zxv_bind(np_dtype_equal, zx_list(d, 0)));
  return d;
}

/* X rounded to a float type of fewer bytes. */
static double np_narrow(Value name, double x) {
  int bytes = np_dtype_bytes(name);
  if (bytes == 4) {
    return (float)x;
  }
  if (bytes == 2 && isfinite(x)) {
    uint8_t half[2];
    ziran_pack_float(half, x, 2);
    return ziran_unpack_float(half, 2);
  }
  return x;
}

static Value np_cast_one(Value name, Value x) {
  int k = np_kind(name);
  if (k == 'b') {
    return zx_bool(zx_truth(x));
  }
  if (k == 'O' || k == 'V' || k == 'S') {
    return x;
  }
  if (k == 'U') {
    return zxv_is_string(x) ? x : np_scalar_text(x, np_leaf_type(x));
  }
  if (k == 'c') {
    return np_complex_value(np_complex(x));
  }
  double v = zx_number(x);
  if (!isfinite(v) && (k == 'i' || k == 'u')) {
    return zx(k == 'i' && np_dtype_bytes(name) == 8 ? -9223372036854775808.0 : 0);
  }
  if (k == 'i' || k == 'u') {
    int bits = np_dtype_bytes(name) * 8;
    if (bits <= 0) {
      py_throw("TypeError", "cannot construct abstract integer");
    }
    double mod = ldexp(1, bits);
    v = fmod(trunc(v), mod);
    if (k == 'u' && v < 0) {
      v += mod;
    }
    if (k == 'i') {
      if (v >= mod / 2) {
        v -= mod;
      } else if (v < -mod / 2) {
        v += mod;
      }
    }
  }
  return zx(k == 'f' ? np_narrow(name, v) : v == 0 ? 0 : v);
}

/* The value V, whose type NAME can hold, as an element of that type. */
static Value np_fit(Value name, Value v) {
  int k = np_kind(name);
  if (k == 'O' || k == 'V' || k == 'S' ||
      (k != 'b' && k != 'c' && k != 'U' && zxv_is_number(v) &&
       np_dtype_bytes(name) == 8)) {
    return v;
  }
  return np_cast_one(name, v);
}

static Value np_rec_construct_scalar(Value value, Value dtype);

static Value np_scalar_ctor(Value name, Value args) {
  Value v = zx_length(args) ? zx_get(args, 0) : zx(0);
  if (zx_equal(name, "record")) {
    Value kw;
    int argc = py_split_args(args, &kw);
    v = py_require_arg(args, argc, 0, kw, "value");
    Value dtype = py_arg(args, argc, 1, kw, "dtype", zx_null());
    if (!py_absent(dtype)) {
      return np_rec_construct_scalar(v, dtype);
    }
  }
  if (zx_equal(name, "record") && zxv_is_number(v)) {
    double width = zx_number(v);
    if (width < 0 || width > 2147483647 || floor(width) != width) {
      py_throw("ValueError", "invalid record size");
    }
    return zxv_new_bytes(v);
  }
  if ((zx_equal(name, "bytes") || zx_equal(name, "record") || zx_equal(name, "void")) &&
      (zxv_is_array(v) || py_is_bytes(v))) {
    size_t n;
    uint8_t *buf = py_bytes_data(v, &n);
    Value out = py_make_bytes(buf, n);
    free(buf);
    return out;
  }
  if (zxv_is_array(v) || np_is_array(v)) {
    return np_typed_array(v, name, 2);
  }
  return np_scalar(name, np_cast_one(name, v));
}

static Value np_type_ctor(const char *name) {
  if (py_absent(np_constructors)) {
    np_constructors = zx_object();
  }
  Value fn = zx_get(np_constructors, name);
  if (py_absent(fn)) {
    fn = zxv_bind(np_scalar_ctor, zx(name));
    zx_set(np_constructors, name, fn);
    np_bind_scalar_members(fn, zx(name));
  }
  return fn;
}

static Value np_type_map(void) {
  Value dict = zx_object();
  for (size_t i = 0; i < sizeof(np_aliases) / sizeof(np_aliases[0]); i++) {
    zx_set(dict, np_aliases[i][0], np_type_ctor(np_aliases[i][1]));
  }
  return dict;
}

static Value np_scalar_types(void) {
  Value list = zx_array();
  for (size_t i = 0; i < sizeof(np_aliases) / sizeof(np_aliases[0]); i++) {
    Value ctor = np_type_ctor(np_aliases[i][1]);
    if (zxv_index(list, ctor, 0) < 0) {
      zxv_append(list, ctor);
    }
  }
  return py_tuple_from_array(list);
}

static Value np_typecodes(void) {
  return zx_props("Character", "c", "Integer", "bhilqp", "UnsignedInteger", "BHILQP",
                  "Float", "efdg", "Complex", "FDG", "AllInteger", "bhilqpBHILQP",
                  "AllFloat", "efdgFDG", "Datetime", "Mm", "All",
                  "?bhilqpBHILQPefdgFDGSUVOMm");
}

static int np_subtype(Value name, Value kind) {
  int c = np_kind(name);
  if (zx_equal(name, kind) || zx_equal(kind, "generic")) {
    return 1;
  }
  if (zx_equal(kind, "integer") || zx_equal(kind, "integral")) {
    return c == 'u' || c == 'i';
  }
  if (zx_equal(kind, "number") || zx_equal(kind, "numeric")) {
    return c == 'u' || c == 'i' || c == 'f' || c == 'c';
  }
  if (zx_equal(kind, "inexact")) {
    return c == 'f' || c == 'c';
  }
  if (zx_equal(kind, "floating") || zx_equal(kind, "real floating")) {
    return c == 'f';
  }
  if (zx_equal(kind, "complexfloating") || zx_equal(kind, "complex floating")) {
    return c == 'c';
  }
  if (zx_equal(kind, "signedinteger") || zx_equal(kind, "signed integer")) {
    return c == 'i';
  }
  if (zx_equal(kind, "unsignedinteger") || zx_equal(kind, "unsigned integer")) {
    return c == 'u';
  }
  if (zx_equal(kind, "flexible")) {
    return c == 'U' || c == 'S' || c == 'V';
  }
  if (zx_equal(kind, "character")) {
    return c == 'U' || c == 'S';
  }
  return 0;
}

static Value np_promote(Value a, Value b) {
  int x = np_kind(a), y = np_kind(b), n = np_dtype_bytes(a), m = np_dtype_bytes(b);
  if (x == 'O' || y == 'O' || x == 'V' || y == 'V') {
    return zx("object");
  }
  if (x == 'U' || y == 'U' || x == 'S' || y == 'S') {
    return x == 'U' || y == 'U' ? zx("str") : zx("bytes");
  }
  if (x == 'b') {
    return b;
  }
  if (y == 'b') {
    return a;
  }
  if (x == y) {
    return n >= m ? a : b;
  }
  if (x == 'c' || y == 'c') {
    int small = (x == 'c' ? n : m) == 8 && (x == 'c' ? m : n) <= 4;
    return zx(small ? "complex64" : "complex128");
  }
  if (x == 'f' || y == 'f') {
    int size = x == 'f' ? n : m, other = x == 'f' ? m : n;
    return zx(size > 8                  ? "float128"
              : size == 8 || other >= 4 ? "float64"
              : size == 4 || other == 2 ? "float32"
                                        : "float16");
  }
  int sign = x == 'i' ? n : m, unsign = x == 'u' ? n : m;
  int bytes = sign > unsign ? sign : unsign * 2;
  return bytes > 8 ? zx("float64") : zx_join("int", zx_text(zx(8 * bytes)));
}

static Value np_type_query(Value op, Value args) {
  Value x = zx_get(args, 0), y = zx_get(args, 1);
  if (zx_equal(op, "dtype") && np_rec_spec(x)) {
    Value kw;
    int argc = py_split_args(args, &kw);
    return np_rec_layout(x, zx_null(), zx_null(), zx_null(),
                         zx_truth(py_arg(args, argc, 1, kw, "align", zx_bool(0))),
                         zx_null(), 0);
  }
  if (zx_equal(op, "isscalar")) {
    return zx_bool(!np_is_array(x) && !zxv_is_array(x) && !py_absent(x) &&
                   !py_is_map(x) &&
                   !zx_equal(zxv_typeof(zx_get(x, "__iter__")), "function"));
  }
  if (zx_equal(op, "iterable")) {
    return zx_bool(zxv_is_array(x) || np_is_array(x) || zxv_is_string(x) ||
                   zx_equal(zxv_typeof(zx_get(x, "__iter__")), "function"));
  }
  if (zx_equal(op, "mintypecode")) {
    Value types = py_to_array(x);
    const char *order = "GDFgdf";
    for (int i = 0; order[i]; i++) {
      for (int j = 0; j < zx_length(types); j++) {
        if (zx_char_code(zx_get(types, j), 0) == order[i]) {
          return zx_get(types, j);
        }
      }
    }
    return zx("d");
  }
  if (zx_equal(op, "typename")) {
    const char *codes = "bBhHiIlLqQfdgFDG";
    const char *const desc[] = {"signed char",
                                "unsigned char",
                                "short",
                                "unsigned short",
                                "integer",
                                "unsigned integer",
                                "long integer",
                                "unsigned long integer",
                                "long long integer",
                                "unsigned long long integer",
                                "single precision",
                                "double precision",
                                "long precision",
                                "complex single precision",
                                "complex double precision",
                                "complex long double precision"};
    for (int i = 0; codes[i]; i++) {
      if (codes[i] == zx_char_code(x, 0)) {
        return zx(desc[i]);
      }
    }
    py_throw("KeyError", "unknown type code");
  }
  if (zx_equal(op, "min_scalar_type")) {
    double v = zx_number(x);
    if (trunc(v) != v) {
      return np_descriptor(zx(fabs(v) <= 65504 ? "float16" : "float64"));
    }
    int bits = 8;
    while (bits < 64 && (v < 0 ? v < -ldexp(1, bits - 1) : v >= ldexp(1, bits))) {
      bits *= 2;
    }
    return np_descriptor(zx_join(v < 0 ? "int" : "uint", zx_text(zx(bits))));
  }
  Value a = np_dtype_name(zxv_is_array(x) ? np_as_array(x) : x);
  int k = np_kind(a), bytes = np_dtype_bytes(a), bits = bytes * 8;
  if (zx_equal(op, "dtype")) {
    return np_descriptor(a);
  }
  if (zx_equal(op, "isrealobj") || zx_equal(op, "iscomplexobj")) {
    return zx_bool((k == 'c') == zx_equal(op, "iscomplexobj"));
  }
  if (zx_equal(op, "issubdtype") || zx_equal(op, "isdtype")) {
    return zx_bool(np_subtype(a, np_dtype_name(y)));
  }
  if (zx_equal(op, "iinfo")) {
    if (k != 'i' && k != 'u') {
      py_throw("ValueError", "not an integer data type");
    }
    double bound = ldexp(1, bits - (k == 'i'));
    return zx_props("dtype", np_descriptor(a), "bits", bits, "max", bound - 1, "min",
                    k == 'i' ? -bound : 0);
  }
  if (zx_equal(op, "finfo")) {
    if (k == 'c') {
      bits /= 2;
    } else if (k != 'f') {
      py_throw("ValueError", "not an inexact data type");
    }
    int mant = bits == 16 ? 10 : bits == 32 ? 23 : bits == 64 ? 52 : 63;
    int exp = bits == 16 ? 16 : bits == 32 ? 128 : bits == 64 ? 1024 : 16384;
    double eps = ldexp(1, -mant), high = ldexp(2 - eps, exp - 1);
    return zx_props("bits", bits, "eps", eps, "epsneg", eps / 2, "nmant", mant, "max",
                    high, "min", -high, "tiny", ldexp(1, 2 - exp), "smallest_normal",
                    ldexp(1, 2 - exp));
  }
  if (zx_equal(op, "can_cast")) {
    Value b = np_dtype_name(y);
    return zx_bool(zx_equal(np_promote(a, b), b));
  }
  for (int i = 1; i < zx_length(args); i++) {
    a = np_promote(a, np_dtype_name(zx_get(args, i)));
  }
  if (zx_equal(op, "common_type")) {
    return np_type_ctor(np_kind(a) == 'c' ? "complex128"
                        : np_kind(a) == 'f'
                            ? np_dtype_bytes(a) == 4 ? "float32" : "float64"
                            : "float64");
  }
  return np_descriptor(a);
}

/* NumPy promotes leaves as str > complex128 > float64 > int64 > bool;
 * unknown leaves force object dtype. Complex numbers are stored as
 * {real, imag} props and must never pass through numeric casts. */
static const char *np_infer_leaf(Value v) {
  if (zxv_is_string(v)) {
    return "str";
  }
  if (zxv_is_number(v)) {
    double x = zxv_as_number(v);
    return floor(x) == x && (np_in_python() || fabs(x) < 4503599627370496.0)
               ? "int64"
               : "float64";
  }
  if (zxv_equal(zxv_typeof(v), zxv_string("boolean"))) {
    return "bool";
  }
  if (py_is_float(v)) {
    return "float64";
  }
  if (!py_absent(v) && !zxv_is_array(v) && !np_is_array(v) &&
      !py_absent(zxv_get(v, zxv_string("real"))) &&
      !py_absent(zxv_get(v, zxv_string("imag")))) {
    return "complex128";
  }
  return NULL;
}

static int np_infer_rank(const char *name) {
  if (strcmp(name, "str") == 0) {
    return 0;
  }
  if (strcmp(name, "complex128") == 0) {
    return 1;
  }
  if (strcmp(name, "float64") == 0) {
    return 2;
  }
  if (strcmp(name, "int64") == 0) {
    return 3;
  }
  return 4;
}

static const char *np_infer_dtype(Value data) {
  const char *out = NULL;
  int rank = 5;
  for (int i = 0; i < zx_length(data); i++) {
    const char *leaf = np_infer_leaf(zx_get(data, i));
    if (!leaf) {
      return "object";
    }
    int r = np_infer_rank(leaf);
    if (r < rank) {
      rank = r;
      out = leaf;
    }
  }
  return out ? out : "float64";
}

/* The common type of the arrays and values in a nested list. */
static Value np_nested_type(Value v, Value found) {
  if (np_is_array(v)) {
    return py_absent(found) ? np_dtype_name(v) : np_promote(found, np_dtype_name(v));
  }
  const char *leaf = np_infer_leaf(v);
  if (leaf || py_absent(v) || zxv_is_string(v)) {
    Value name = zx(leaf ? leaf : "object");
    return py_absent(found) ? name : np_promote(found, name);
  }
  Value items = py_to_array(v);
  for (int i = 0; i < zx_length(items); i++) {
    found = np_nested_type(zx_get(items, i), found);
  }
  return found;
}

/* copy_mode: 0 = reuse when possible (copy None), 1 = never copy (False),
 * 2 = always copy (True / np.array default). */
static Value np_typed_array(Value obj, Value dtype, int copy_mode) {
  if (np_rec_spec(dtype)) {
    return np_rec_ctor(zx("array"), zx_list(obj, dtype));
  }
  if (!np_is_array(obj) && zx_equal(zxv_typeof(zx_get(obj, "__array__")), "function")) {
    obj = zx_method(obj, "__array__", dtype);
    if (!np_is_array(obj)) {
      py_throw("ValueError", "object __array__ method not producing an array");
    }
  }
  int matches = np_is_array(obj) && (py_absent(dtype) || zx_equal(np_dtype_name(dtype),
                                                                  np_dtype_name(obj)));
  if (copy_mode == 0 && matches) {
    return obj;
  }
  if (copy_mode == 1 && matches) {
    return obj;
  }
  if (copy_mode == 1) {
    py_throw("ValueError",
             "Unable to avoid copy while creating an array as requested.");
  }
  Value shape;
  Value data = np_read_nested(obj, &shape);
  Value from = np_nested_type(obj, zx_null());
  Value name = !py_absent(dtype) ? np_dtype_name(dtype)
               : py_absent(from) ? zx("float64")
                                 : from;
  int text = np_kind(name) == 'U', least = 0;
  for (int i = 0; i < zx_length(data); i++) {
    Value v = zx_get(data, i);
    if (text && !zxv_is_string(v)) {
      int kind = np_kind(np_is_array(obj) ? from : np_leaf_type(v)),
          room = kind == 'f'   ? 32
                 : kind == 'b' ? 5
                               : 21;
      least = room > least ? room : least;
    }
    v = text && !zxv_is_string(v) && zxv_is_number(np_plain(v))
            ? np_scalar_text(np_plain(v), np_is_array(obj) ? from : np_leaf_type(v))
        : py_absent(dtype) ? np_fit(name, np_plain(v))
                           : np_cast_one(name, np_plain(v));
    zx_set(data, i, v);
  }
  Value out = np_make(data, shape, name);
  if (least) {
    /* NumPy leaves room for the longest number of the type. */
    np_text_width(zx_get(out, "dtype"), data, least);
  }
  return out;
}

static Value np_matrix_member(Value ctx, Value args);
static Value np_matrix_ptp(Value a, Value args);

static Value np_array_query(Value op, Value args) {
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = py_arg(args, n, 1, kw, "dtype", zx_null());
  if (zx_equal(op, "ndarray")) {
    return np_fill_ctor(zx(0), args);
  }
  Value a = np_operand(x);
  Value shape = np_dims(a);
  if (zx_equal(op, "shape")) {
    return shape;
  }
  if (zx_equal(op, "ndim")) {
    return zx(zx_length(shape));
  }
  if (zx_equal(op, "size")) {
    return py_absent(y) ? zx(zx_length(shape) ? np_shape_size(shape) : 1)
                        : zx_get(shape, zx_number(y));
  }
  if (zx_equal(op, "isfortran")) {
    return zx_bool(zx_truth(zx_get(a, "_fortran")) && zx_length(shape) > 1);
  }
  if (zxv_ends_with(op, zx("_like"))) {
    int full = zx_equal(op, "full_like");
    Value fill = full ? py_require_arg(args, n, 1, kw, "fill_value")
                      : zx(zx_equal(op, "ones_like") ? 1 : 0);
    if (full) {
      y = py_arg(args, n, 2, kw, "dtype", zx_null());
    }
    return np_fill_ctor(
        zx(2), zx_list(shape, fill, np_dtype_name(py_absent(y) ? np_as_array(a) : y)));
  }
  Value out =
      np_typed_array(x, y,
                     zx_equal(op, "copy") || zx_equal(op, "astype") ||
                             zx_equal(op, "matrix") || zx_equal(op, "asfortranarray")
                         ? 2
                         : 0);
  if (zx_equal(op, "asarray_chkfinite")) {
    Value data = zx_get(out, "_data");
    for (int i = 0; i < zx_length(data); i++) {
      if (!isfinite(zx_number(zx_get(data, i)))) {
        py_throw("ValueError", "array must not contain infs or NaNs");
      }
    }
  }
  if (zx_equal(op, "asfortranarray")) {
    zx_set(out, "_fortran", zx_bool(1));
  }
  if (zx_equal(op, "asmatrix") || zx_equal(op, "matrix")) {
    int ndim = zx_length(zx_get(out, "shape"));
    if (ndim > 2) {
      py_throw("ValueError", "matrix must be 2-dimensional");
    }
    out = np_reshape_m(out, ndim < 2 ? zx_list(1, zx_get(out, "size"))
                                     : zx_list(zx_get(out, "shape")));
    zx_set(out, "_matrix_ptp", zxv_bind(np_matrix_ptp, out));
    const char *const keys[] = {"A", "A1", "H", "I", "T"};
    for (int i = 0; i < 5; i++) {
      Value fn = zxv_bind(np_matrix_member, zx_list(out, i));
      zx_set(out, zx_join("get", keys[i]), fn);
      if (i < 4) {
        zxv_define_property(out, zx(keys[i]), zx_props("get", fn));
      }
    }
  }
  return out;
}
