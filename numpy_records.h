/* NumPy 2.2 records.py (BSD-3-Clause) defines the constructor conventions.
 * Keep one typed tuple per element. Column views use ndarray's index map, so
 * fields, sliced fields and scalar attributes all address the same rows. */
static int np_rec_index(Value dtype, Value key) {
  Value names = zx_get(dtype, "names");
  if (py_absent(names)) {
    py_throw("TypeError", "array has no named fields");
  }
  if (zxv_is_number(key)) {
    return np_normalize(zx_number(key), zx_length(names));
  }
  int col = zxv_index(names, key, 0);
  if (col < 0) {
    py_throw("ValueError", "unknown field name");
  }
  return col;
}

static Value np_rec_row(Value dtype, Value row) {
  Value types = zx_get(dtype, "_types"), out = zx_array();
  if (!py_absent(zx_get(row, "_record_row"))) {
    row = zx_get(row, "_record_row");
  }
  if (zxv_is_array(row) && zx_length(row) != zx_length(types)) {
    py_throw("ValueError", "wrong number of fields");
  }
  for (int j = 0; j < zx_length(types); j++) {
    Value type = zx_get(types, j), v = zxv_is_array(row) ? zx_get(row, j) : row;
    zxv_append(out, np_cast_one(type, v));
  }
  return py_tuple_from_array(out);
}

static Value np_rec_field(Value a, Value args) {
  Value dtype = zx_get(a, "dtype"), value = zx_get(args, 1);
  int col = np_rec_index(dtype, zx_get(args, 0));
  Value root = np_is_view(a) ? zx_get(a, "_root") : zx_get(a, "_data"),
        at = np_is_view(a) ? zx_get(a, "_at") : np_range(zx_number(zx_get(a, "size")));
  Value parts = zx_props("_root", root, "_at", at, "_column", col);
  Value field = np_make(np_gathered(parts, zx_null()), np_dims(a),
                        zx_get(zx_get(dtype, "_types"), col));
  zx_set(field, "_root", root);
  zx_set(field, "_at", at);
  zx_set(field, "_column", col);
  zxv_define_property(field, zx("_data"),
                      zx_props("get", zxv_bind(np_gathered, parts)));
  zx_set(field, "base", a);
  zx_set(field, "strides", zx_get(a, "strides"));
  Value flags = zx_get(field, "flags");
  zx_set(flags, "owndata", zx_bool(0));
  if (zx_length(at) > 1 && zx_length(zx_get(dtype, "names")) > 1) {
    zx_set(flags, "c_contiguous", zx_bool(0));
    zx_set(flags, "f_contiguous", zx_bool(0));
  }
  if (zx_truth(zx_get(a, "_readonly"))) {
    np_lock(field);
  }
  if (py_absent(value)) {
    return field;
  }
  return np_setitem(field, zx_list(zx_props("$slice", 1), value));
}

static Value np_rec_scalar_field(Value self, Value args) {
  Value dtype = zx_get(self, "dtype"), row = zx_get(self, "_record_row");
  int col = np_rec_index(dtype, zx_get(args, 0));
  Value type = zx_get(zx_get(dtype, "_types"), col);
  if (zx_length(args) > 1) {
    np_writeable(zx_get(self, "base"));
    zx_set(row, col, np_cast_one(type, zx_get(args, 1)));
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
    Value type = np_dtype_name(zx_get(args, set)), offset = zx_get(args, set + 1);
    int off = py_absent(offset) ? 0 : zx_number(offset);
    for (int j = 0; j < zx_length(types); j++) {
      if (!off && zx_equal(zx_get(types, j), type)) {
        return np_rec_field(a, zx_list(j, set ? x : zx_null()));
      }
      off -= np_dtype_bytes(zx_get(types, j));
    }
    py_throw("ValueError", "field does not match record layout");
  }
  if (zx_equal(op, "tobytes") || zx_equal(op, "tostring") || zx_equal(op, "tofile") ||
      zx_equal(op, "byteswap")) {
    int swap = zx_equal(op, "byteswap");
    Value out = swap ? (zx_truth(x) ? a : np_rec_copy(a, rows, np_dims(a)))
                     : zxv_new_bytes(zx_get(a, "nbytes"));
    if (swap) {
      np_writeable(out);
    }
    int pos = 0;
    for (int i = 0; i < n; i++) {
      Value row = zx_get(rows, i),
            dest = swap ? zx_get(zx_get(out, "_data"), i) : zx_null();
      for (int j = 0; j < zx_length(types); j++) {
        Value type = zx_get(types, j);
        int width = np_word_size(type);
        uint8_t b[8], reverse[8];
        np_pack(b, type, zx_get(row, j));
        for (int k = 0; k < width; k++) {
          if (swap) {
            reverse[width - 1 - k] = b[k];
          } else {
            zx_set(out, pos++, b[k]);
          }
        }
        if (swap) {
          zx_set(dest, j, np_unpack(reverse, type));
        }
      }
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

static Value np_rec_dtype(Value specs, Value names, Value columns) {
  if (!py_absent(specs) && !py_absent(zx_get(specs, "_types"))) {
    return specs;
  }
  if (zxv_is_string(specs)) {
    specs = py_split(specs, zx(","));
  }
  if (zxv_is_string(names)) {
    names = py_split(names, zx(","));
  }
  int count = py_absent(specs) ? zx_length(columns) : zx_length(specs), size = 0;
  if (!count || (!py_absent(columns) && count != zx_length(columns))) {
    py_throw("ValueError", "invalid record format count");
  }
  Value keys = zx_array(), types = zx_array(), fields = zx_object(),
        dtype = np_descriptor(zx("void"));
  for (int j = 0; j < count; j++) {
    Value spec = py_absent(specs) ? zx_get(columns, j) : zx_get(specs, j);
    Value key = py_absent(names) ? zx_null() : zx_get(names, j);
    if (zxv_is_array(spec)) {
      if (zx_length(spec) != 2) {
        py_throw("TypeError", "expected a name and dtype");
      }
      key = zx_get(spec, 0);
      spec = zx_get(spec, 1);
    }
    if (!py_absent(key) && !zxv_is_string(key)) {
      py_throw("TypeError", "field names must be strings");
    }
    key = py_absent(key) || !zx_length(key) ? zx_join("f", np_int_text(j))
                                            : py_strip(key);
    if (zxv_index(keys, key, 0) >= 0) {
      py_throw("ValueError", "duplicate field name");
    }
    Value type = np_dtype_name(zxv_is_string(spec) ? py_strip(spec) : spec);
    if (!zx_equal(type, "bool") && !zx_equal(type, "int8") &&
        !zx_equal(type, "int16") && !zx_equal(type, "int32") &&
        !zx_equal(type, "int64") && !zx_equal(type, "uint8") &&
        !zx_equal(type, "uint16") && !zx_equal(type, "uint32") &&
        !zx_equal(type, "uint64") && !zx_equal(type, "float16") &&
        !zx_equal(type, "float32") && !zx_equal(type, "float64")) {
      py_throw("TypeError", "unsupported record field type");
    }
    int width = np_word_size(type);
    if (size > 268435455 - width) {
      py_throw("ValueError", "record too large");
    }
    zxv_append(keys, key);
    zxv_append(types, type);
    zx_set(fields, key, py_tuple_from_array(zx_list(np_descriptor(type), size)));
    size += width;
  }
  zx_set(dtype, "names", py_tuple_from_array(keys));
  zx_set(dtype, "fields", fields);
  zx_set(dtype, "_types", types);
  zx_set(dtype, "itemsize", size);
  zx_set(dtype, "type", np_type_ctor("record"));
  zx_set(dtype, "name", zx_join("record", np_int_text(size * 8)));
  zx_set(dtype, "str", zx_join("|V", np_int_text(size)));
  return dtype;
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
  Value aligned = py_arg(args, argc, fmt + (alloc ? 4 : 3), kw, "aligned", zx_bool(0));
  Value byteorder =
      py_arg(args, argc, fmt + (alloc ? 3 : 4), kw, "byteorder", zx_null());
  if (zx_truth(aligned) ||
      (!py_absent(byteorder) && !zx_equal(byteorder, "<") &&
       !zx_equal(byteorder, "=")) ||
      !py_absent(py_arg(args, argc, fmt + 2, kw, "titles", zx_null())) ||
      ((array || alloc) &&
       !py_absent(py_arg(args, argc, 4, kw, "strides", zx_null()))) ||
      (alloc && !zx_equal(py_arg(args, argc, 10, kw, "order", zx("C")), "C"))) {
    py_throw("TypeError", "expected a packed, native-order record layout");
  }
  if (!py_absent(dtype)) {
    formats = dtype;
  }
  if (array && np_is_array(obj)) {
    int copy = zx_truth(py_arg(args, argc, 10, kw, "copy", zx_bool(1)));
    if (!py_absent(formats)) {
      py_throw("TypeError", "recarray reinterpretation requires an explicit view");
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
    /* With an explicit dtype NumPy treats tuples as rows and a nested list
     * as an array of scalar values broadcast across every field. */
    if (!cols && !py_absent(formats) && zxv_is_array(zx_get(obj, 0)) &&
        !zx_truth(zx_get(zx_get(obj, 0), "$tuple"))) {
      Value source = np_as_array(obj), data = zx_get(source, "_data");
      dtype = np_rec_dtype(formats, names, zx_null());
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
  dtype = np_rec_dtype(formats, names, columns);
  int width = zx_number(zx_get(dtype, "itemsize"));
  int offset = empty ? zx_number(py_arg(args, argc, 3, kw, "offset", zx(0))) : 0;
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
  if (n > 2147483647 / width ||
      (!py_absent(buffer) && n > (zx_length(buffer) - offset) / width)) {
    py_throw("ValueError", "record array too large");
  }
  if (!empty &&
      n != (py_absent(columns) ? 0 : zx_number(zx_get(zx_get(columns, 0), "size")))) {
    py_throw("ValueError", "shape mismatch");
  }
  Value types = zx_get(dtype, "_types");
  for (int i = 0; i < n; i++) {
    Value row = zx_array();
    for (int j = 0; j < zx_length(types); j++) {
      Value value = zx(0);
      if (!py_absent(buffer)) {
        Value type = zx_get(types, j);
        uint8_t bytes[8];
        for (int k = 0; k < np_word_size(type); k++) {
          bytes[k] = np_dim(buffer, offset++);
        }
        value = np_unpack(bytes, type);
      } else if (!empty) {
        value = zx_get(zx_get(zx_get(columns, j), "_data"), i);
      }
      zxv_append(row, value);
    }
    zxv_append(rows, np_rec_row(dtype, row));
  }
  Value a = np_rec_attach(np_make(rows, shape, dtype), dtype);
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
