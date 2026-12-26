/* NumPy 2.2 records.py (BSD-3-Clause) defines the constructor conventions.
 * Keep one typed tuple per element. Column views use ndarray's index map, so
 * fields, sliced fields and scalar attributes all address the same rows. */
static int nio_int(Value v);
static int nio_add(int a, int b);
static int nio_mul(int a, int b);
static Value nio_name(Value type);
static int nio_order(int i, Value shape, int fortran);
static void nio_encode(uint8_t *dst, Value name, Value x, int big);
static Value nio_decode(const uint8_t *src, Value name, int big);
static Value np_rec_layout(Value specs, Value names, Value columns, Value titles,
                           int aligned, Value order, int depth);

static int np_rec_width(Value d) {
  int width = nio_int(zx_get(d, "itemsize"));
  if (width < 1) {
    py_throw("ValueError", "expected a positive field size");
  }
  return width;
}

static Value np_rec_child(Value dtype, int j) {
  return zx_get(zx_get(dtype, "_children"), j);
}

static int np_rec_offset(Value dtype, int j) {
  return np_dim(zx_get(dtype, "_offsets"), j);
}

static Value np_rec_option(Value map, const char *key) {
  return py_is_map(map) ? zx_method(map, "get", key) : zx_get(map, key);
}

static int np_rec_roundup(int size, int alignment) {
  return nio_add(size, (alignment - size % alignment) % alignment);
}

/* A field descriptor carries its storage width separately from the primitive
 * cast name. Nested descriptors use the same layout and byte codec recursively. */
static Value np_rec_leaf(Value spec, Value order, int depth) {
  if (depth > 32) {
    py_throw("ValueError", "record nesting too deep");
  }
  if (zxv_is_array(spec) || py_is_map(spec)) {
    return np_rec_layout(spec, zx_null(), zx_null(), zx_null(), 0, order, depth + 1);
  }
  if (!py_absent(spec) && !zxv_is_string(spec) && !py_absent(zx_get(spec, "kind")) &&
      !py_absent(zx_get(spec, "str"))) {
    return spec;
  }
  if (np_is_array(spec)) {
    spec = zx_get(zx_get(spec, "dtype"), "str");
  }
  if (zxv_is_string(spec)) {
    spec = py_strip(spec);
    int prefix = zx_char_code(spec, 0);
    if (prefix == '<' || prefix == '>' || prefix == '|' || prefix == '=') {
      if (py_absent(order)) {
        order = zx_get(spec, 0);
      }
      spec = zxv_units_after(spec, 1);
    }
  }
  int big = zx_equal(order, ">") || zx_equal(order, "big") || zx_equal(order, "B");
  int k = zxv_is_string(spec) ? zx_char_code(spec, 0) : 0;
  if (k == 'S' || k == 'U' || k == 'V' || k == 'a') {
    int count = 0;
    for (int i = 1; i < zx_length(spec); i++) {
      int digit = zx_char_code(spec, i) - 48;
      if (digit < 0 || digit > 9) {
        py_throw("TypeError", "invalid field width");
      }
      count = nio_add(nio_mul(count, 10), digit);
    }
    if (!count) {
      py_throw("ValueError", "a fixed field width is required");
    }
    int unicode = k == 'U', width = nio_mul(count, unicode ? 4 : 1);
    Value d = np_descriptor(zx(unicode ? "str" : k == 'V' ? "void" : "bytes"));
    zx_set(d, "itemsize", width);
    zx_set(d, "alignment", unicode ? 4 : 1);
    zx_set(d, "str",
           zx_join(unicode    ? (big ? ">U" : "<U")
                   : k == 'V' ? "|V"
                              : "|S",
                   np_int_text(count)));
    zx_set(d, "byteorder", unicode ? (big ? ">" : "=") : "|");
    zx_set(d, "isnative", zx_bool(!unicode || !big));
    return d;
  }
  if (zx_equal(spec, "O") || zx_equal(spec, "O8") || zx_equal(spec, "object") ||
      zx_equal(spec, "object_")) {
    return np_descriptor(zx("object"));
  }
  Value d = np_descriptor(nio_name(spec));
  return big ? np_dtype_order(d, zx_list(">")) : d;
}

static Value np_rec_layout(Value specs, Value names, Value columns, Value titles,
                           int aligned, Value order, int depth) {
  if (depth > 32) {
    py_throw("ValueError", "record nesting too deep");
  }
  Value offsets = zx_null(), total = zx_null();
  if (!py_absent(specs) && !py_absent(zx_get(specs, "_types"))) {
    return specs;
  }
  if (!py_absent(specs) &&
      (py_is_map(specs) || (!zxv_is_array(specs) && !zxv_is_string(specs) &&
                            !py_absent(zx_get(specs, "formats"))))) {
    names = np_rec_option(specs, "names");
    offsets = np_rec_option(specs, "offsets");
    titles = np_rec_option(specs, "titles");
    total = np_rec_option(specs, "itemsize");
    aligned = aligned || zx_truth(np_rec_option(specs, "aligned"));
    specs = np_rec_option(specs, "formats");
  }
  if (zxv_is_string(specs)) {
    specs = py_split(specs, zx(","));
  }
  if (zxv_is_string(names)) {
    names = py_split(names, zx(","));
  }
  int count = py_absent(specs) ? (py_absent(columns) ? 0 : zx_length(columns))
                               : zx_length(specs),
      size = 0, alignment = 1, flags = 16, native = 1;
  if (!count || (!py_absent(columns) && count != zx_length(columns)) ||
      (!py_absent(offsets) && zx_length(offsets) != count)) {
    py_throw("ValueError", "invalid record format count");
  }
  Value keys = zx_array(), types = zx_array(), fields = zx_object(),
        children = zx_array(), positions = zx_array(),
        dtype = np_descriptor(zx("void"));
  for (int j = 0; j < count; j++) {
    Value spec = py_absent(specs) ? zx_get(columns, j) : zx_get(specs, j),
          key = py_absent(names) ? zx_null() : zx_get(names, j),
          title = py_absent(titles) ? zx_null() : zx_get(titles, j);
    if (zxv_is_array(spec)) {
      if (zx_length(spec) != 2) {
        py_throw("TypeError", "expected a field name and dtype");
      }
      key = zx_get(spec, 0);
      spec = zx_get(spec, 1);
      if (zxv_is_array(key)) {
        title = zx_get(key, 0);
        key = zx_get(key, 1);
      }
    }
    if (!py_absent(key) && !zxv_is_string(key)) {
      py_throw("TypeError", "field names must be strings");
    }
    key = py_absent(key) || !zx_length(key) ? zx_join("f", np_int_text(j))
                                            : py_strip(key);
    if (!py_absent(zx_get(fields, key)) ||
        (!py_absent(title) &&
         (zx_equal(key, title) || !py_absent(zx_get(fields, title))))) {
      py_throw("ValueError", "duplicate field name");
    }
    Value d = np_rec_leaf(spec, order, depth);
    int align = aligned ? zx_number(zx_get(d, "alignment")) : 1;
    if (align < 1) {
      py_throw("ValueError", "invalid alignment");
    }
    if (align > alignment) {
      alignment = align;
    }
    int start =
        py_absent(offsets) ? np_rec_roundup(size, align) : nio_int(zx_get(offsets, j));
    if (start < 0 || start % align) {
      py_throw("ValueError", "invalid field offset");
    }
    int end = nio_add(start, np_rec_width(d));
    if (start < size) {
      for (int k = 0; k < j; k++) {
        int prev = np_dim(positions, k);
        Value prior = zx_get(children, k);
        if (start < prev + np_rec_width(prior) && prev < end) {
          if (zx_truth(zx_get(prior, "hasobject")) ||
              zx_truth(zx_get(d, "hasobject"))) {
            py_throw("TypeError", "object fields cannot overlap");
          }
          zx_set(dtype, "_overlap", zx_bool(1));
        }
      }
    }
    if (end > size) {
      size = end;
    }
    flags |= (int)zx_number(zx_get(d, "flags")) & 11;
    native = native && zx_truth(zx_get(d, "isnative"));
    zxv_append(keys, key);
    zxv_append(types, zx_get(d, "name"));
    zxv_append(children, d);
    zxv_append(positions, zx(start));
    Value field = zx_list(d, start);
    if (!py_absent(title)) {
      zxv_append(field, title);
      if (zxv_is_string(title)) {
        zx_set(fields, title, field);
      }
    }
    zx_set(fields, key, py_tuple_from_array(field));
  }
  size = np_rec_roundup(size, alignment);
  if (!py_absent(total)) {
    int width = nio_int(total);
    if (width < size || width % alignment) {
      py_throw("ValueError", "invalid record size");
    }
    size = width;
  }
  if (size > 268435455) {
    py_throw("ValueError", "record too large");
  }
  zx_set(dtype, "names", py_tuple_from_array(keys));
  zx_set(dtype, "fields", fields);
  zx_set(dtype, "_types", types);
  zx_set(dtype, "_children", children);
  zx_set(dtype, "_offsets", positions);
  zx_set(dtype, "flags", flags | (aligned ? 128 : 0));
  zx_set(dtype, "alignment", alignment);
  zx_set(dtype, "isalignedstruct", zx_bool(aligned));
  zx_set(dtype, "hasobject", zx_bool(flags & 1));
  zx_set(dtype, "isnative", zx_bool(native));
  zx_set(dtype, "itemsize", size);
  zx_set(dtype, "type", np_type_ctor("record"));
  zx_set(dtype, "name", zx_join("record", np_int_text(size * 8)));
  zx_set(dtype, "str", zx_join("|V", np_int_text(size)));
  return dtype;
}

static Value np_rec_dtype(Value specs, Value names, Value columns) {
  return np_rec_layout(specs, names, columns, zx_null(), 0, zx_null(), 0);
}

static Value np_rec_cast(Value d, Value value) {
  if (!py_absent(zx_get(d, "names"))) {
    return np_rec_row(d, value);
  }
  int width = np_rec_width(d);
  Value kind = zx_get(d, "kind");
  if (zx_equal(kind, "U")) {
    Value text = np_cast_one(zx("str"), value);
    size_t at = 0;
    for (int j = 0; j < width / 4 && at < (size_t)zx_length(text); j++) {
      py_string_point(text, &at);
    }
    return zxv_units(text, 0, at);
  }
  if (zx_equal(kind, "S") || zx_equal(kind, "V")) {
    if (!py_is_bytes(value)) {
      Value text = np_cast_one(zx("str"), value), bytes = zx_array();
      for (int j = 0; j < zx_length(text); j++) {
        int c = zx_char_code(text, j);
        if (c > 127) {
          py_throw("UnicodeEncodeError", "non-ASCII byte field");
        }
        zxv_append(bytes, zx(c));
      }
      value = zxv_new_bytes(bytes);
    }
    int n = zx_length(value) < width ? zx_length(value) : width;
    if (zx_equal(kind, "S")) {
      while (n && np_dim(value, n - 1) == 0) {
        n--;
      }
    }
    Value bytes = zxv_new_bytes(zx(zx_equal(kind, "V") ? width : n));
    for (int i = 0; i < n; i++) {
      zx_set(bytes, i, zx_get(value, i));
    }
    return bytes;
  }
  return np_cast_one(zx_get(d, "name"), value);
}

static void np_rec_encode(Value bytes, int at, Value d, Value v, int swap) {
  int width = np_rec_width(d), big = zx_equal(zx_get(d, "byteorder"), ">") != swap;
  Value names = zx_get(d, "names"), kind = zx_get(d, "kind");
  if (!py_absent(names)) {
    Value raw = zx_get(v, "_padding");
    if (!py_absent(raw)) {
      for (int i = 0; i < width; i++) {
        zx_set(bytes, at + i, zx_get(raw, i));
      }
    }
    for (int j = 0; j < zx_length(names); j++) {
      np_rec_encode(bytes, at + np_rec_offset(d, j), np_rec_child(d, j), zx_get(v, j),
                    swap);
    }
    return;
  }
  if (zx_equal(kind, "O")) {
    py_throw("TypeError", "object fields have no portable binary representation");
  }
  if (zx_equal(kind, "U")) {
    size_t cursor = 0;
    for (int i = 0; i < width; i += 4) {
      unsigned point = cursor < (size_t)zx_length(v) ? py_string_point(v, &cursor) : 0;
      for (int j = 0; j < 4; j++) {
        zx_set(bytes, at + i + (big ? 3 - j : j), (point >> (8 * j)) & 255);
      }
    }
    return;
  }
  if (zx_equal(kind, "S") || zx_equal(kind, "V")) {
    for (int i = 0; i < width; i++) {
      zx_set(bytes, at + i, i < zx_length(v) ? zx_get(v, i) : zx(0));
    }
    return;
  }
  if (width > 16) {
    py_throw("ValueError", "invalid primitive field width");
  }
  uint8_t b[16];
  nio_encode(b, zx_get(d, "name"), v, big);
  for (int i = 0; i < width; i++) {
    zx_set(bytes, at + i, b[i]);
  }
}

static Value np_rec_decode(Value bytes, int at, Value d) {
  int width = np_rec_width(d), big = zx_equal(zx_get(d, "byteorder"), ">");
  Value names = zx_get(d, "names"), kind = zx_get(d, "kind");
  if (!py_absent(names)) {
    Value row = zx_array();
    int used = 0;
    for (int j = 0; j < zx_length(names); j++) {
      Value child = np_rec_child(d, j);
      zxv_append(row, np_rec_decode(bytes, at + np_rec_offset(d, j), child));
      used = nio_add(used, np_rec_width(child));
    }
    if (used < width || zx_truth(zx_get(d, "_overlap"))) {
      zx_set(row, "_padding", zx_method(bytes, "slice", at, at + width));
    }
    return py_tuple_from_array(row);
  }
  if (zx_equal(kind, "O")) {
    py_throw("TypeError", "cannot load object pointers");
  }
  if (zx_equal(kind, "U")) {
    Value parts = zx_array();
    int last = 0;
    for (int i = 0; i < width; i += 4) {
      unsigned cp = 0;
      for (int j = 0; j < 4; j++) {
        cp = (cp << 8) | np_dim(bytes, at + i + (big ? j : 3 - j));
      }
      if (cp > 0x10ffff) {
        py_throw("ValueError", "invalid Unicode field");
      }
      zxv_append(parts, py_string_character(cp));
      if (cp) {
        last = zx_length(parts);
      }
    }
    return zxv_join_items(zx_method(parts, "slice", 0, last), zx(""));
  }
  if (zx_equal(kind, "S") || zx_equal(kind, "V")) {
    return np_rec_cast(d, zx_method(bytes, "slice", at, at + width));
  }
  if (width > 16) {
    py_throw("ValueError", "invalid primitive field width");
  }
  uint8_t b[16];
  for (int i = 0; i < width; i++) {
    b[i] = np_dim(bytes, at + i);
  }
  return nio_decode(b, zx_get(d, "name"), big);
}

static int np_rec_index(Value dtype, Value key) {
  Value names = zx_get(dtype, "names");
  if (py_absent(names)) {
    py_throw("TypeError", "array has no named fields");
  }
  if (zxv_is_number(key)) {
    return np_normalize(zx_number(key), zx_length(names));
  }
  int col = zxv_index(names, key, 0);
  if (col < 0 && !py_absent(zx_get(zx_get(dtype, "fields"), key))) {
    Value alias = zx_get(zx_get(dtype, "fields"), key);
    for (int j = 0; j < zx_length(names); j++) {
      if (zx_equal(zx_get(zx_get(dtype, "fields"), zx_get(names, j)), alias)) {
        return j;
      }
    }
  }
  if (col < 0) {
    py_throw("ValueError", "unknown field name");
  }
  return col;
}

static Value np_rec_row(Value dtype, Value row) {
  Value types = zx_get(dtype, "_types"), out = zx_array();
  if (!py_absent(row) && !py_absent(zx_get(row, "_record_row"))) {
    row = zx_get(row, "_record_row");
  }
  if (zxv_is_array(row) && zx_length(row) != zx_length(types)) {
    py_throw("ValueError", "wrong number of fields");
  }
  for (int j = 0; j < zx_length(types); j++) {
    Value v = zxv_is_array(row) ? zx_get(row, j) : row;
    zxv_append(out, np_rec_cast(np_rec_child(dtype, j), v));
  }
  if (zxv_is_array(row) && !py_absent(zx_get(row, "_padding"))) {
    zx_set(out, "_padding", zx_get(row, "_padding"));
  }
  if (zx_truth(zx_get(dtype, "_overlap"))) {
    Value bytes = zxv_new_bytes(zx(np_rec_width(dtype)));
    np_rec_encode(bytes, 0, dtype, out, 0);
    return np_rec_decode(bytes, 0, dtype);
  }
  return py_tuple_from_array(out);
}

/* A projected element is either a named child or a byte range. The latter
 * may straddle several parent elements when a view changes item size. */
static Value np_rec_access(Value projection, Value data, int index, int write,
                           Value value) {
  Value parent = zx_get(projection, "parent"), src = zx_get(parent, "dtype"),
        target = zx_get(projection, "target");
  int col = zx_number(zx_get(projection, "col"));
  if (col >= 0 && !(write && zx_truth(zx_get(src, "_overlap")))) {
    Value row = zx_get(data, index);
    if (!write) {
      return zx_get(row, col);
    }
    zx_set(row, col, np_rec_cast(target, value));
    if (np_is_view(parent)) {
      np_put(parent, index, row);
    }
    return zx_null();
  }
  int size = np_rec_width(src), width = np_rec_width(target);
  int start = nio_add(nio_mul(index, zx_number(zx_get(projection, "step"))),
                      zx_number(zx_get(projection, "offset")));
  int end = nio_add(start, width), first = start / size, last = (end - 1) / size;
  if (last >= zx_length(data)) {
    py_throw("ValueError", "view outside array");
  }
  Value bytes = zxv_new_bytes(zx(nio_mul(last - first + 1, size)));
  for (int i = first; i <= last; i++) {
    np_rec_encode(bytes, (i - first) * size, src, zx_get(data, i), 0);
  }
  if (!write) {
    return np_rec_decode(bytes, start % size, target);
  }
  np_rec_encode(bytes, start % size, target, np_rec_cast(target, value), 0);
  for (int i = first; i <= last; i++) {
    np_put(parent, i, np_rec_decode(bytes, (i - first) * size, src));
  }
  return zx_null();
}

static Value np_rec_project(Value a, Value d, int col, int offset, int step,
                            Value shape) {
  Value projection = zx_props("parent", a, "target", d, "col", col, "offset", offset,
                              "step", step),
        at = np_range(np_shape_size(shape));
  Value parts = zx_props("_root", zx_get(a, "_data"), "_at", at, "_column", projection);
  Value field = np_make(np_gathered(parts, zx_null()), py_tuple_from_array(shape),
                        zx_get(d, "name"));
  zx_set(field, "_root", zx_get(parts, "_root"));
  zx_set(field, "_at", at);
  zx_set(field, "_column", projection);
  zxv_define_property(field, zx("_data"),
                      zx_props("get", zxv_bind(np_gathered, parts)));
  zx_set(field, "base", a);
  zx_set(field, "dtype", d);
  zx_set(field, "itemsize", np_rec_width(d));
  zx_set(field, "nbytes", nio_mul(zx_length(at), np_rec_width(d)));
  Value flags = zx_get(field, "flags");
  zx_set(flags, "owndata", zx_bool(0));
  if (step == np_rec_width(zx_get(a, "dtype"))) {
    zx_set(field, "strides", zx_get(a, "strides"));
  }
  if (zx_length(at) > 1 && step != np_rec_width(d)) {
    zx_set(flags, "c_contiguous", zx_bool(0));
    zx_set(flags, "f_contiguous", zx_bool(0));
  }
  if (zx_truth(zx_get(a, "_readonly"))) {
    np_lock(field);
  }
  return py_absent(zx_get(d, "names")) ? field : np_rec_attach(field, d);
}

static Value np_rec_field(Value a, Value args) {
  Value dtype = zx_get(a, "dtype"), value = zx_get(args, 1);
  int col = np_rec_index(dtype, zx_get(args, 0));
  Value field =
      np_rec_project(a, np_rec_child(dtype, col), col, np_rec_offset(dtype, col),
                     np_rec_width(dtype), np_dims(a));
  if (py_absent(value)) {
    return field;
  }
  return np_setitem(field,
                    zx_list(zx_length(np_dims(a)) ? zx_props("$slice", 1)
                                                  : py_tuple_from_array(zx_array()),
                            value));
}

static Value np_rec_reinterpret(Value a, Value d) {
  Value src = zx_get(a, "dtype"), shape = py_list_copy(np_dims(a));
  int width = np_rec_width(d), old = np_rec_width(src), rank = zx_length(shape);
  if (zx_truth(zx_get(src, "hasobject")) || zx_truth(zx_get(d, "hasobject"))) {
    py_throw("TypeError", "Cannot change data-type for array of references.");
  }
  if (old != width) {
    if (!rank || !width || !old || np_dim(zx_get(a, "strides"), rank - 1) != old) {
      py_throw("ValueError", "last axis must be contiguous");
    }
    int span = nio_mul(np_dim(shape, rank - 1), old);
    if (span % width) {
      py_throw("ValueError", "incompatible item size");
    }
    zx_set(shape, rank - 1, span / width);
  }
  return np_rec_project(a, d, -1, 0, width, shape);
}

static Value np_rec_scalar_field(Value self, Value args) {
  Value dtype = zx_get(self, "dtype"), row = zx_get(self, "_record_row");
  int col = np_rec_index(dtype, zx_get(args, 0));
  Value type = zx_get(zx_get(dtype, "_types"), col), d = np_rec_child(dtype, col);
  if (!py_absent(zx_get(d, "names")) && zx_length(args) == 1) {
    return np_rec_scalar(np_rec_field(zx_get(self, "base"), zx_list(col)),
                         zx_number(zx_get(self, "_index")));
  }
  if (zx_length(args) > 1) {
    Value base = zx_get(self, "base");
    np_writeable(base);
    np_put(np_rec_field(base, zx_list(col)), zx_number(zx_get(self, "_index")),
           zx_get(args, 1));
    return zx_null();
  }
  return np_scalar(type, zx_get(row, col));
}

static Value np_rec_property(Value ctx, Value args) {
  Value a = zx_get(ctx, 0), all = py_list_concat(zx_list(zx_get(ctx, 1)), args);
  return np_is_array(a) ? np_rec_field(a, all) : np_rec_scalar_field(a, all);
}

static void np_rec_properties(Value a, Value dtype) {
  Value names = zx_get(dtype, "names"), keys = zxv_own_keys(a);
  for (int i = 0; i < zx_length(names); i++) {
    Value key = zx_get(names, i);
    if (zxv_index(keys, key, 0) >= 0 || np_is_removed_attribute(key)) {
      continue;
    }
    Value fn = zxv_bind(np_rec_property, zx_list(a, i));
    zxv_define_property(a, key, zx_props("get", fn, "set", fn));
  }
}

static Value np_rec_tuple(Value a, Value args) {
  (void)args;
  return py_tuple_from_array(py_list_copy(zx_get(a, "_record_row")));
}

/* A retained scalar addresses its slot even when a whole row is replaced. */
static Value np_rec_current(Value ctx, Value args) {
  (void)args;
  return zx_get(zx_get(zx_get(ctx, 0), "_data"), zx_get(ctx, 1));
}

static Value np_rec_scalar(Value a, int index) {
  Value dtype = zx_get(a, "dtype");
  Value scalar = zx_props("dtype", dtype, "base", a, "itemsize", zx_get(a, "itemsize"));
  zxv_define_property(scalar, zx("_record_row"),
                      zx_props("get", zxv_bind(np_rec_current, zx_list(a, index))));
  zx_set(scalar, "_index", index);
  zx_set(scalar, "__getitem__", zxv_bind(np_rec_scalar_field, scalar));
  zx_set(scalar, "__setitem__", zxv_bind(np_rec_scalar_field, scalar));
  zx_set(scalar, "tolist", zxv_bind(np_rec_tuple, scalar));
  zx_set(scalar, "item", zxv_bind(np_rec_tuple, scalar));
  np_rec_properties(scalar, dtype);
  return scalar;
}

static Value np_rec_copy(Value a, Value rows, Value shape) {
  Value data = zx_array(), dtype = zx_get(a, "dtype");
  for (int i = 0; i < zx_length(rows); i++) {
    zxv_append(data, np_rec_row(dtype, zx_get(rows, i)));
  }
  return np_rec_attach(np_make(data, py_tuple_from_array(shape), dtype), dtype);
}

/* Sort each axis lane by stable passes from the least significant field.
 * Fields omitted from order still break ties in declaration order. */
static Value np_rec_order(Value a, Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw), partition = zxv_ends_with(op, zx("partition")),
      indices = zxv_starts_with(op, zx("arg"));
  Value dtype = zx_get(a, "dtype"), names = zx_get(dtype, "names"),
        rows = zx_get(a, "_data"), shape = np_dims(a), out = zx_array(),
        priority = zx_array();
  Value order = py_arg(args, argc, partition + 2, kw, "order", zx_null()),
        ax = py_arg(args, argc, partition, kw, "axis", zx(-1));
  if (!indices) {
    np_writeable(a);
  }
  if (zxv_is_string(order)) {
    order = zx_list(order);
  }
  if (!py_absent(order)) {
    for (int i = 0; i < zx_length(order); i++) {
      Value col = zx(np_rec_index(dtype, zx_get(order, i)));
      if (zxv_index(priority, col, 0) >= 0) {
        py_throw("ValueError", "duplicate field in order");
      }
      zxv_append(priority, col);
    }
  }
  for (int j = 0; j < zx_length(names); j++) {
    if (zxv_index(priority, zx(j), 0) < 0) {
      zxv_append(priority, zx(j));
    }
  }
  if (py_absent(ax)) {
    shape = zx_list(zx_length(rows));
  }
  int axis = py_absent(ax) ? 0 : np_axis(zx_number(ax), zx_length(shape)),
      width = np_dim(shape, axis), step = np_stride(shape, axis);
  if (partition && width) {
    np_axis(zx_number(py_require_arg(args, argc, 0, kw, "kth")), width);
  }
  for (int i = 0; width && i < zx_length(rows) / width; i++) {
    int start = i / step * width * step + i % step;
    Value at = np_range(width);
    for (int j = zx_length(priority) - 1; j >= 0; j--) {
      Value key = zx_array();
      for (int k = 0; k < width; k++) {
        zxv_append(key, zx_get(zx_get(rows, start + np_dim(at, k) * step),
                               zx_get(priority, j)));
      }
      at = np_gather(at, np_order(key));
    }
    for (int k = 0; k < width; k++) {
      zx_set(out, start + k * step,
             indices ? zx_get(at, k) : zx_get(rows, start + np_dim(at, k) * step));
    }
  }
  if (indices) {
    return np_make(out, py_tuple_from_array(shape), zx("int64"));
  }
  for (int i = 0; i < zx_length(rows); i++) {
    np_put(a, i, zx_get(out, i));
  }
  return zx_null();
}

static Value np_rec_ufunc_error(Value ctx, Value args) {
  (void)ctx;
  static Value type;
  if (!zx_equal(zxv_typeof(type), "function")) {
    type = zxv_bind(np_rec_ufunc_error, zx_null());
    zx_set(type, "kind", "UFuncTypeError");
    zx_set(type, "__name__", "UFuncTypeError");
  }
  Value message = zx_get(args, 0);
  return zx_props("$type", type, "kind", "UFuncTypeError", "args",
                  py_tuple_from_array(args), "message", message, "__str__",
                  zxv_bind(np_error_message, message));
}

/* A structured dtype has no numeric reduction loop. Numeric recarray views
 * continue to use the ordinary ndarray methods. */
static Value np_rec_reduction(Value ctx, Value args) {
  (void)args;
  Value a = zx_get(ctx, 0), op = zx_get(ctx, 1),
        descr = zx_get(zx_get(a, "dtype"), "descr"), items = zx_array();
  if (zx_equal(op, "argmin") || zx_equal(op, "argmax")) {
    py_throw("TypeError", "data type not ordered");
  }
  if (zx_equal(op, "round")) {
    py_throw(
        "TypeError",
        "ufunc 'rint' not supported for the input types, and the inputs could not be "
        "safely coerced to any supported types according to the casting rule ''safe''");
  }
  for (int j = 0; j < zx_length(descr); j++) {
    Value pair = zx_get(descr, j);
    zxv_append(items, zx_join("('", zx_get(pair, 0), "', '", zx_get(pair, 1), "')"));
  }
  Value type =
      zx_join("dtype((numpy.record, [", zxv_join_items(items, zx(", ")), "]))");
  if (zx_equal(op, "all") || zx_equal(op, "any")) {
    py_throw_val("TypeError",
                 zx_join("Iterator operand 1 dtype could not be cast from ", type,
                         " to dtype('bool') according to the rule 'unsafe'"));
  }
  const char *name = zx_equal(op, "min")                               ? "minimum"
                     : zx_equal(op, "max")                             ? "maximum"
                     : zx_equal(op, "prod") || zx_equal(op, "cumprod") ? "multiply"
                                                                       : "add";
  Value message = zx_join("ufunc '", name,
                          "' did not contain a loop with signature matching types (",
                          type, ", ", type, ") -> None");
  zxv_throw(np_rec_ufunc_error(zx_null(), zx_list(message)));
  return zx_null();
}

static Value np_rec_method(Value ctx, Value args) {
  Value a = zx_get(ctx, 0), op = zx_get(ctx, 1), dtype = zx_get(a, "dtype"),
        rows = zx_get(a, "_data"), x = zx_get(args, 0), types = zx_get(dtype, "_types");
  int n = zx_length(rows);
  if (zx_equal(op, "nonzero")) {
    Value mask = zx_array();
    for (int i = 0; i < n; i++) {
      Value row = zx_get(rows, i);
      int any = 0;
      for (int j = 0; j < zx_length(types); j++) {
        if (zx_number(zx_get(row, j)) != 0) {
          any = 1;
          break;
        }
      }
      zxv_append(mask, zx_bool(any));
    }
    return np_indexing(op, zx_list(np_make(mask, np_dims(a), zx("bool"))));
  }
  if (zxv_ends_with(op, zx("sort")) || zxv_ends_with(op, zx("partition"))) {
    return np_rec_order(a, op, args);
  }
  if (zx_equal(op, "copy") || zx_equal(op, "flatten")) {
    return np_rec_copy(a, rows, zx_equal(op, "copy") ? np_dims(a) : zx_list(n));
  }
  if (zx_equal(op, "getfield") || zx_equal(op, "setfield")) {
    int set = zx_equal(op, "setfield");
    Value target = np_rec_leaf(zx_get(args, set), zx_null(), 0),
          offset = zx_get(args, set + 1);
    int off = py_absent(offset) ? 0 : nio_int(offset), width = np_rec_width(dtype);
    if (off < 0 || off > width - np_rec_width(target)) {
      py_throw("ValueError", "invalid field offset");
    }
    for (int j = 0; j < zx_length(types); j++) {
      if (off == np_rec_offset(dtype, j) &&
          zx_equal(zx_get(np_rec_child(dtype, j), "str"), zx_get(target, "str")) &&
          py_absent(zx_get(target, "names"))) {
        return np_rec_field(a, zx_list(j, set ? x : zx_null()));
      }
    }
    if (zx_truth(zx_get(dtype, "hasobject")) || zx_truth(zx_get(target, "hasobject"))) {
      py_throw("TypeError", "cannot reinterpret object fields");
    }
    Value field = np_rec_project(a, target, -1, off, width, np_dims(a));
    if (!set) {
      return field;
    }
    return np_setitem(field,
                      zx_list(zx_length(np_dims(a)) ? zx_props("$slice", 1)
                                                    : py_tuple_from_array(zx_array()),
                              x));
  }
  if (zx_equal(op, "tobytes") || zx_equal(op, "tostring") || zx_equal(op, "tofile") ||
      zx_equal(op, "byteswap")) {
    int swap = zx_equal(op, "byteswap"), width = np_rec_width(dtype);
    int fortran =
        !swap && !zx_equal(op, "tofile") &&
        (zx_equal(x, "F") || (zx_equal(x, "A") && zx_truth(zx_get(a, "_fortran"))));
    Value out = zxv_new_bytes(zx(nio_mul(width, n)));
    for (int i = 0; i < n; i++) {
      np_rec_encode(out, nio_order(i, np_dims(a), fortran) * width, dtype,
                    zx_get(rows, i), swap);
    }
    if (swap) {
      Value dest = zx_truth(x) ? a : np_rec_copy(a, rows, np_dims(a));
      np_writeable(dest);
      for (int i = 0; i < n; i++) {
        np_put(dest, i, np_rec_decode(out, i * width, dtype));
      }
      return dest;
    }
    return zx_equal(op, "tofile")
               ? np_io_method(np_buffer(out, zx("uint8"), -1, 0), op, args)
               : out;
  }
  /* Selection kernels work on row positions, never on flattened fields. */
  Value indices = np_make(np_range(n), np_dims(a), zx("int64"));
  Value picked = np_method(zx_list(indices, op), args), data = zx_array(),
        at = zx_get(picked, "_data");
  if (!np_is_array(picked)) {
    return np_rec_scalar(a, zx_number(picked));
  }
  for (int i = 0; i < zx_length(at); i++) {
    zxv_append(data, zx_get(rows, zx_get(at, i)));
  }
  return np_rec_copy(a, data, np_dims(picked));
}

static Value np_rec_attach(Value a, Value dtype) {
  zx_set(a, "_recarray", zx_bool(1));
  zx_set(a, "field", zxv_bind(np_rec_field, a));
  if (py_absent(zx_get(dtype, "names"))) {
    return a;
  }
  zx_set(a, "dtype", dtype);
  zx_set(a, "_records", zx_bool(1));
  const char *const ops[] = {
      "copy",    "flatten",  "getfield", "setfield",  "tobytes",     "tostring",
      "tofile",  "byteswap", "take",     "repeat",    "compress",    "diagonal",
      "nonzero", "sort",     "argsort",  "partition", "argpartition"};
  for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); i++) {
    zx_set(a, ops[i], zxv_bind(np_rec_method, zx_list(a, ops[i])));
  }
  const char *const reductions[] = {"sum",    "prod", "mean",    "max",    "min",
                                    "std",    "var",  "cumprod", "cumsum", "argmin",
                                    "argmax", "all",  "any",     "round",  "trace"};
  for (size_t i = 0; i < sizeof(reductions) / sizeof(reductions[0]); i++) {
    zx_set(a, reductions[i], zxv_bind(np_rec_reduction, zx_list(a, reductions[i])));
  }
  np_rec_properties(a, dtype);
  return a;
}

static Value np_rec_construct_scalar(Value value, Value spec) {
  Value dtype = np_rec_dtype(spec, zx_null(), zx_null());
  Value a = np_rec_attach(np_make(zx_list(np_rec_row(dtype, value)),
                                  py_tuple_from_array(zx_array()), dtype),
                          dtype);
  return np_rec_scalar(a, 0);
}

static Value np_rec_ctor(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  int alloc = zx_equal(op, "recarray"), array = zx_equal(op, "array"),
      cols = zx_equal(op, "fromarrays"), binary = zx_equal(op, "fromstring"),
      fmt = alloc || array ? 5
            : binary       ? 4
                           : 3;
  Value obj = py_require_arg(args, argc, 0, kw,
                             alloc    ? "shape"
                             : array  ? "obj"
                             : binary ? "datastring"
                             : cols   ? "arrayList"
                                      : "recList");
  Value dtype = py_arg(args, argc, 1, kw, "dtype", zx_null()),
        shape = alloc ? obj : py_arg(args, argc, 2, kw, "shape", zx_null()),
        formats = py_arg(args, argc, fmt, kw, "formats", zx_null()),
        names = py_arg(args, argc, fmt + 1, kw, "names", zx_null());
  int aligned =
      zx_truth(py_arg(args, argc, fmt + (alloc ? 4 : 3), kw, "aligned", zx_bool(0)));
  Value byteorder =
      py_arg(args, argc, fmt + (alloc ? 3 : 4), kw, "byteorder", zx_null());
  Value titles = py_arg(args, argc, fmt + 2, kw, "titles", zx_null());
  Value strides =
      alloc || array ? py_arg(args, argc, 4, kw, "strides", zx_null()) : zx_null();
  Value order = alloc ? py_arg(args, argc, 10, kw, "order", zx("C")) : zx("C");
  if (!zx_equal(order, "C") && !zx_equal(order, "F")) {
    py_throw("ValueError", "invalid array order");
  }
  if (!py_absent(dtype)) {
    formats = dtype;
  }
  if (array && np_is_array(obj)) {
    int copy = zx_truth(py_arg(args, argc, 10, kw, "copy", zx_bool(1)));
    if (!py_absent(formats)) {
      Value d = np_rec_layout(formats, names, zx_null(), titles, aligned, byteorder, 0);
      Value view = np_rec_reinterpret(obj, d);
      return copy ? np_rec_copy(view, zx_get(view, "_data"), np_dims(view)) : view;
    }
    if (np_structured(obj)) {
      return copy ? np_rec_copy(obj, zx_get(obj, "_data"), np_dims(obj)) : obj;
    }
    Value source = copy ? np_typed_array(obj, zx_null(), 2) : obj;
    return np_rec_attach(np_reshaped(source, np_dims(source)), zx_get(source, "dtype"));
  }
  Value buffer = alloc ? py_arg(args, argc, 2, kw, "buf", zx_null())
                 : binary || (array && py_is_bytes(obj)) ? obj
                                                         : zx_null();
  int empty = alloc || py_absent(obj) || !py_absent(buffer);
  Value columns = zx_null(), rows = zx_array();
  if (!empty) {
    cols = cols || (array && np_is_array(zx_get(obj, 0)));
    if (!cols && zx_length(obj) && !py_absent(formats) &&
        zx_truth(zx_get(zx_get(obj, 0), "$tuple"))) {
      dtype = np_rec_layout(formats, names, zx_null(), titles, aligned, byteorder, 0);
      shape = py_absent(shape) ? py_tuple_from_array(zx_list(zx_length(obj)))
                               : np_parse_shape(shape);
      if (np_shape_size(shape) != (size_t)zx_length(obj)) {
        py_throw("ValueError", "shape mismatch");
      }
      for (int i = 0; i < zx_length(obj); i++) {
        zxv_append(rows, np_rec_row(dtype, zx_get(obj, i)));
      }
      return np_rec_attach(np_make(rows, shape, dtype), dtype);
    }
    /* With an explicit dtype NumPy treats tuples as rows and a nested list
     * as an array of scalar values broadcast across every field. */
    if (!cols && !py_absent(formats) && zxv_is_array(zx_get(obj, 0)) &&
        !zx_truth(zx_get(zx_get(obj, 0), "$tuple"))) {
      Value source = np_as_array(obj), data = zx_get(source, "_data");
      dtype = np_rec_layout(formats, names, zx_null(), titles, aligned, byteorder, 0);
      shape = py_absent(shape) ? np_dims(source) : np_parse_shape(shape);
      if (np_shape_size(shape) != (size_t)zx_length(data)) {
        py_throw("ValueError", "shape mismatch");
      }
      for (int i = 0; i < zx_length(data); i++) {
        zxv_append(rows, np_rec_row(dtype, zx_get(data, i)));
      }
      return np_rec_attach(np_make(rows, shape, dtype), dtype);
    }
    int count = cols ? zx_length(obj) : zx_length(zx_get(obj, 0));
    columns = zx_array();
    if (!cols) {
      for (int i = 0; i < zx_length(obj); i++) {
        if (zx_length(zx_get(obj, i)) != count) {
          py_throw("ValueError", "inconsistent row length");
        }
      }
    }
    for (int j = 0; j < count; j++) {
      Value values = cols ? zx_get(obj, j) : zx_array();
      if (!cols) {
        for (int i = 0; i < zx_length(obj); i++) {
          zxv_append(values, zx_get(zx_get(obj, i), j));
        }
      }
      Value column = np_as_array(values);
      if (j && !np_same_shape(np_dims(column), np_dims(zx_get(columns, 0)))) {
        py_throw("ValueError", "array shape mismatch");
      }
      zxv_append(columns, column);
    }
    if (py_absent(shape)) {
      shape = count ? np_dims(zx_get(columns, 0)) : zx_list(0);
    }
    if (!count) {
      columns = zx_null();
    }
  }
  dtype = np_rec_layout(formats, names, columns, titles, aligned, byteorder, 0);
  if (aligned) {
    zx_set(dtype, "alignment", 1);
    zx_set(dtype, "isalignedstruct", zx_bool(0));
    zx_set(dtype, "flags", (int)zx_number(zx_get(dtype, "flags")) & 127);
  }
  int width = zx_number(zx_get(dtype, "itemsize"));
  int offset = empty ? nio_int(py_arg(args, argc, 3, kw, "offset", zx(0))) : 0;
  if (!py_absent(buffer)) {
    buffer = py_contiguous_bytes(buffer);
    if (offset < 0 || offset > zx_length(buffer)) {
      py_throw("ValueError", "invalid buffer offset");
    }
    if (py_absent(shape)) {
      shape = zx((zx_length(buffer) - offset) / width);
    }
  }
  if (py_absent(shape)) {
    py_throw("ValueError", "missing shape");
  }
  shape = np_parse_shape(shape);
  int n = np_shape_size(shape);
  if (n > 2147483647 / width) {
    py_throw("ValueError", "record array too large");
  }
  if (!empty &&
      n != (py_absent(columns) ? 0 : zx_number(zx_get(zx_get(columns, 0), "size")))) {
    py_throw("ValueError", "shape mismatch");
  }
  Value types = zx_get(dtype, "_types");
  int rank = zx_length(shape), fortran = zx_equal(order, "F");
  if (!py_absent(strides) && zx_length(strides) != rank) {
    py_throw("ValueError", "strides and shape must have the same length");
  }
  Value steps = zx_array();
  int pitch = width;
  for (int j = 0; j < rank; j++) {
    int axis = fortran ? j : rank - j - 1;
    zx_set(steps, axis, py_absent(strides) ? pitch : nio_int(zx_get(strides, axis)));
    pitch = nio_mul(pitch, np_dim(shape, axis));
  }
  for (int i = 0; i < n; i++) {
    if (!py_absent(buffer)) {
      double pos = offset;
      int rest = i;
      for (int j = rank - 1; j >= 0; j--) {
        int dim = np_dim(shape, j);
        pos += (double)(rest % dim) * np_dim(steps, j);
        rest /= dim;
      }
      if (pos < 0 || pos > zx_length(buffer) - width) {
        py_throw("ValueError", "strides are incompatible with buffer size");
      }
      zxv_append(rows, np_rec_decode(buffer, (int)pos, dtype));
      continue;
    }
    Value row = zx_array();
    for (int j = 0; j < zx_length(types); j++) {
      Value type = zx_get(types, j);
      Value zero = zx_equal(type, "str") || zx_equal(type, "bytes") ? zx("") : zx(0);
      zxv_append(row, empty ? zero : zx_get(zx_get(zx_get(columns, j), "_data"), i));
    }
    zxv_append(rows, np_rec_row(dtype, row));
  }
  Value a = np_rec_attach(np_make(rows, shape, dtype), dtype);
  zx_set(a, "strides", py_tuple_from_array(steps));
  if (!py_absent(strides) || fortran) {
    int c = 1, f = 1, span = width;
    for (int j = 0; j < rank; j++) {
      if (np_dim(shape, j) > 1) {
        c = c && np_dim(steps, j) == width * np_stride(shape, j);
        f = f && np_dim(steps, j) == span;
      }
      span *= np_dim(shape, j);
    }
    zx_set(zx_get(a, "flags"), "c_contiguous", zx_bool(c));
    zx_set(zx_get(a, "flags"), "f_contiguous", zx_bool(f));
    zx_set(a, "_fortran", zx_bool(f && !c));
  }
  if (!py_absent(buffer)) {
    np_lock(a);
    zx_set(a, "base", buffer);
    zx_set(zx_get(a, "flags"), "owndata", zx_bool(0));
  }
  return a;
}

static Value np_records_namespace(void) {
  Value ctor = zxv_bind(np_rec_ctor, zx("recarray"));
  zx_set(ctor, "_recarray_type", zx_bool(1));
  Value rec = zx_props("fromstring", zxv_bind(np_rec_ctor, zx("fromstring")), "array",
                       zxv_bind(np_rec_ctor, zx("array")), "fromrecords",
                       zxv_bind(np_rec_ctor, zx("fromrecords")), "fromarrays",
                       zxv_bind(np_rec_ctor, zx("fromarrays")), "recarray", ctor,
                       "record", np_type_ctor("record"));
  return rec;
}
