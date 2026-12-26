/* Views and indexing. A view records which elements of another array's data it shows:
 * "_root" is that data and "_at" their positions. Reading its "_data" gathers them, so
 * code that writes into gathered data stores it back with np_store. */

static Value np_rec_access(Value projection, Value data, int index, int write,
                           Value value);
static Value np_rec_attach(Value a, Value dtype);
static Value np_rec_field(Value a, Value args);
static Value np_rec_scalar(Value a, int index);
static Value np_rec_copy(Value a, Value rows, Value shape);
static Value np_rec_row(Value dtype, Value row);

static int np_structured(Value a) {
  return zx_truth(zx_get(a, "_records"));
}

static void np_lock(Value a) {
  zx_set(a, "_readonly", zx_bool(1));
  zx_set(zx_get(a, "flags"), "writeable", zx_bool(0));
}

static int np_is_view(Value a) {
  return zxv_is_array(zx_get(a, "_at"));
}

static Value np_gathered(Value view, Value args) {
  (void)args;
  Value root = zx_get(view, "_root"), at = zx_get(view, "_at"), out = zx_array();
  Value col = zx_get(view, "_column");
  if (!py_absent(col)) {
    root = zx_get(zx_get(col, "parent"), "_data");
  }
  for (int i = 0; i < zx_length(at); i++) {
    int index = np_dim(at, i);
    zxv_append(out, py_absent(col) ? zx_get(root, index)
                                   : np_rec_access(col, root, index, 0, zx_null()));
  }
  return out;
}

/* The elements of A at the positions AT, in SHAPE. */
static Value np_view(Value a, Value at, Value shape) {
  Value root = zx_get(a, "_data"), base = zx_get(a, "base");
  if (np_is_view(a)) {
    Value own = zx_get(a, "_at"), places = zx_array();
    int n = zx_length(at);
    root = zx_get(a, "_root");
    for (int i = 0; i < n; i++) {
      zxv_append(places, zx_get(own, zx_get(at, i)));
    }
    at = places;
  }
  Value parts = zx_props("_root", root, "_at", at, "_column", zx_get(a, "_column"));
  Value view = np_make(np_gathered(parts, zx_null()), py_tuple_from_array(shape),
                       np_dtype_name(a));
  if (!py_absent(zx_get(a, "_column"))) {
    zx_set(view, "dtype", zx_get(a, "dtype"));
    zx_set(view, "itemsize", zx_get(a, "itemsize"));
    zx_set(view, "nbytes", zx_length(at) * zx_number(zx_get(a, "itemsize")));
  }
  zx_set(view, "_column", zx_get(a, "_column"));
  zx_set(view, "_root", root);
  zx_set(view, "_at", at);
  zxv_define_property(view, zx("_data"), zx_props("get", zxv_bind(np_gathered, parts)));
  zx_set(view, "base", py_absent(base) ? a : base);
  zx_set(zx_get(view, "flags"), "owndata", zx_bool(0));
  if (zx_truth(zx_get(a, "_readonly"))) {
    np_lock(view);
  }
  return zx_truth(zx_get(a, "_recarray")) ? np_rec_attach(view, zx_get(a, "dtype"))
                                          : view;
}

static void np_view_write(Value a, Value index, Value value) {
  Value root = zx_get(a, "_root"), col = zx_get(a, "_column");
  if (py_absent(col)) {
    zx_set(root, index, value);
  } else {
    np_rec_access(col, zx_get(zx_get(col, "parent"), "_data"), zx_number(index), 1,
                  value);
  }
}

/* DATA was read from A and changed. */
static void np_store(Value a, Value data) {
  if (np_is_view(a)) {
    Value at = zx_get(a, "_at");
    int n = zx_length(at);
    for (int i = 0; i < n; i++) {
      np_view_write(a, zx_get(at, i), zx_get(data, i));
    }
  }
}

static Value np_put(Value a, int offset, Value value) {
  value = np_structured(a) ? np_rec_row(zx_get(a, "dtype"), value)
                           : np_cast_one(np_dtype_name(a), value);
  if (np_is_view(a)) {
    np_view_write(a, zx_get(zx_get(a, "_at"), offset), value);
  } else {
    zx_set(zx_get(a, "_data"), offset, value);
  }
  return value;
}

/* The same elements for code that only reads them, without gathering at each read. */
static Value np_settled(Value a) {
  if (!np_is_view(a)) {
    return a;
  }
  Value out = np_make(zx_get(a, "_data"), zx_get(a, "shape"), np_dtype_name(a));
  if (zx_truth(zx_get(a, "_readonly"))) {
    np_lock(out);
  }
  return out;
}

static int np_overlap(Value a, Value b) {
  Value left = np_is_view(a) ? zx_get(a, "_root") : zx_get(a, "_data"),
        right = np_is_view(b) ? zx_get(b, "_root") : zx_get(b, "_data");
  Value x = zx_get(a, "_column"), y = zx_get(b, "_column");
  if (!py_absent(x) && !py_absent(y) && !zx_equal(zx_get(x, "col"), zx_get(y, "col")) &&
      zx_number(zx_get(x, "col")) >= 0 && zx_number(zx_get(y, "col")) >= 0) {
    return 0;
  }
  if (!zx_equal(left, right) || !zx_length(left)) {
    return 0;
  }
  if (!np_is_view(a) || !np_is_view(b)) {
    return zx_length(zx_get(np_is_view(a) ? a : b, "shape")) == 0 ||
           np_shape_size(zx_get(np_is_view(a) ? a : b, "shape")) > 0;
  }
  Value seen = zxv_new_map(zx_array()), at = zx_get(a, "_at"), to = zx_get(b, "_at");
  for (int i = 0; i < zx_length(at); i++) {
    zx_method(seen, "set", zx_get(at, i), zx(1));
  }
  for (int i = 0; i < zx_length(to); i++) {
    if (!py_absent(zx_method(seen, "get", zx_get(to, i)))) {
      return 1;
    }
  }
  return 0;
}

/* --- indices --- */

static void np_no_index(void) {
  py_throw("IndexError",
           "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and "
           "integer or boolean arrays are valid indices");
}

/* A whole number used as an index, or 0 when VALUE is none. */
static int np_whole(Value value, double *number) {
  if (!np_is_array(value) && !zxv_is_array(value) && !zxv_is_string(value) &&
      !zxv_is_number(value) && !py_absent(value) &&
      zx_equal(zxv_typeof(zx_get(value, "__index__")), "function")) {
    value = zx_method(value, "__index__");
  }
  if (np_is_array(value) && !zx_length(zx_get(value, "shape")) &&
      strchr("iu", np_kind(np_dtype_name(value)))) {
    value = zx_get(zx_get(value, "_data"), 0);
  }
  if (!zxv_is_number(value) || py_is_float(value)) {
    return 0;
  }
  *number = zx_number(value);
  return 1;
}

static int np_place(double k, int width, int axis) {
  if (k < -width || k >= width) {
    py_throw_val("IndexError",
                 zx_join("index ", np_int_text(k), " is out of bounds for axis ",
                         np_int_text(axis), " with size ", np_int_text(width)));
  }
  return (int)(k < 0 ? k + width : k);
}

static int np_is_slice(Value key) {
  return !py_absent(key) && !zxv_is_array(key) && !zxv_is_string(key) &&
         !zxv_is_number(key) && zx_truth(zx_get(key, "$slice"));
}

static int np_is_ellipsis(Value key) {
  return !py_absent(key) && !zxv_is_array(key) && !zxv_is_string(key) &&
         !zxv_is_number(key) && !np_is_array(key) &&
         zx_equal(py_type_name(key), "ellipsis");
}

/* The arrays of an advanced index, one for each axis it takes. */
static void np_index_arrays(Value items, Value part, Value shape, int axis) {
  Value a = np_settled(np_typed_array(part, zx_null(), 0)), data = zx_get(a, "_data"),
        dims = np_dims(a);
  int kind = np_kind(np_dtype_name(a)), rank = zx_length(dims);
  if (kind != 'b') {
    if (kind != 'i' && kind != 'u' && zx_length(data)) {
      py_throw("IndexError", "arrays used as indices must be of integer (or boolean) "
                             "type");
    }
    zxv_append(items, a);
    return;
  }
  for (int j = 0; j < rank; j++) {
    int width = axis + j < zx_length(shape) ? np_dim(shape, axis + j) : -1;
    if (width < 0) {
      py_throw_val("IndexError",
                   zx_join("too many indices for array: array is ",
                           np_int_text(zx_length(shape)), "-dimensional, but ",
                           np_int_text(axis + rank), " were indexed"));
    }
    if (width != np_dim(dims, j)) {
      py_throw_val("IndexError",
                   zx_join("boolean index did not match indexed array along axis ",
                           np_int_text(axis + j), "; size of axis is ",
                           np_int_text(width),
                           " but size of corresponding boolean axis is ",
                           np_int_text(np_dim(dims, j))));
    }
  }
  Value found = zx_array();
  for (int j = 0; j < rank; j++) {
    zxv_append(found, zx_array());
  }
  for (int i = 0; i < zx_length(data); i++) {
    if (zx_truth(zx_get(data, i))) {
      int rest = i;
      for (int j = rank - 1; j >= 0; j--) {
        zxv_append(zx_get(found, j), zx(rest % np_dim(dims, j)));
        rest /= np_dim(dims, j);
      }
    }
  }
  for (int j = 0; j < rank; j++) {
    Value places = zx_get(found, j);
    zxv_append(items, np_make(places, py_tuple_from_array(zx_list(zx_length(places))),
                              zx("int64")));
  }
}

/* The positions that KEY selects in A, and their SHAPE. COPIES tells whether Python
 * gives a copy of them instead of a view. */
static Value np_select(Value a, Value key, Value *shape, int *copies) {
  Value dims = np_dims(a), items = zx_array(), parts, whole = zx_props("$slice", 1);
  int rank = zx_length(dims), used = 0, gap = -1, arrays = 0;
  int tuple =
      zxv_is_array(key) && (zx_truth(zx_get(key, "$tuple")) ||
                            (!np_in_python() && zx_length(key) == rank && rank > 1));
  parts = tuple ? key : zx_list(key);
  for (int i = 0; i < zx_length(parts); i++) {
    Value part = zx_get(parts, i);
    double number;
    int before = zx_length(items);
    if (py_absent(part)) {
      zxv_append(items, zx_null());
      continue;
    }
    if (np_is_ellipsis(part)) {
      if (gap >= 0) {
        py_throw("IndexError", "an index can only have a single ellipsis ('...')");
      }
      gap = before;
      continue;
    }
    if (np_is_slice(part)) {
      zxv_append(items, part);
    } else if (np_whole(part, &number)) {
      zxv_append(items, zx(number));
    } else if (np_is_array(part) || zxv_is_array(part)) {
      np_index_arrays(items, part, dims, used);
      arrays = 1;
    } else {
      np_no_index();
    }
    used += zx_length(items) - before;
  }
  if (used > rank) {
    py_throw_val("IndexError",
                 zx_join("too many indices for array: array is ", np_int_text(rank),
                         "-dimensional, but ", np_int_text(used), " were indexed"));
  }
  Value fill = zx_array();
  for (int i = used; i < rank; i++) {
    zxv_append(fill, whole);
  }
  zxv_splice(items, gap < 0 ? zx_length(items) : gap, 0, fill);

  /* Advanced indices broadcast together. They stay in place if they are next to each
   * other, and go first otherwise. */
  Value common = zx_array();
  int first = -1, last = -1, count = zx_length(items);
  for (int i = 0; i < count && arrays; i++) {
    Value item = zx_get(items, i);
    if (np_is_array(item)) {
      common = np_broadcast_shape(common, np_dims(item));
    }
    if (np_is_array(item) || zxv_is_number(item)) {
      first = first < 0 ? i : first;
      last = last < 0 || last == i - 1 ? i : count;
    }
  }
  int size = np_shape_size(common), apart = last == count;
  Value block = zx_array(), at = zx_list(0), out = zx_array();
  for (int i = 0; i < size; i++) {
    zxv_append(block, zx(0));
  }
  for (int i = 0, axis = 0; i < count && arrays; i++) {
    Value item = zx_get(items, i);
    if (np_is_array(item) || zxv_is_number(item)) {
      int width = np_dim(dims, axis), stride = np_stride(dims, axis);
      for (int j = 0; j < size; j++) {
        zx_set(block, j,
               np_dim(block, j) +
                   np_place(zx_number(np_element(item, common, j)), width, axis) *
                       stride);
      }
    }
    axis += !py_absent(item);
  }
  for (int i = apart ? -1 : 0, axis = 0; i < count; i++) {
    Value item = i < 0 ? zx(0) : zx_get(items, i), steps = zx_array();
    int advanced = arrays && (i < 0 || np_is_array(item) || zxv_is_number(item));
    if (advanced) {
      if (i < 0 || (i == first && !apart)) {
        steps = block;
        zxv_splice(out, zx_length(out), 0, common);
      } else {
        steps = zx_list(0);
      }
    } else if (py_absent(item)) {
      steps = zx_list(0);
      zxv_append(out, zx(1));
    } else {
      int width = np_dim(dims, axis), stride = np_stride(dims, axis);
      if (zxv_is_number(item)) {
        steps = zx_list(np_place(zx_number(item), width, axis) * stride);
      } else {
        ZxRange plan = py_slice_plan(
            zx_list(zx_get(item, "start"), zx_get(item, "stop"), zx_get(item, "step")),
            width);
        for (long long j = 0; j < plan.count; j++) {
          zxv_append(steps, zx((double)((plan.first + j * plan.step) * stride)));
        }
        zxv_append(out, zx((double)plan.count));
      }
    }
    axis += i >= 0 && !py_absent(item);
    int n = zx_length(at), m = zx_length(steps);
    if (m == 1 && !np_dim(steps, 0)) {
      continue;
    }
    Value next = zx_array();
    for (int j = 0; j < n; j++) {
      for (int k = 0; k < m; k++) {
        zxv_append(next, zx(np_dim(at, j) + np_dim(steps, k)));
      }
    }
    at = next;
  }
  *shape = out;
  *copies = arrays;
  return at;
}

static Value np_getitem(Value self, Value args) {
  Value key = zx_get(args, 0), shape = np_dims(self);
  if (np_structured(self) && zxv_is_string(key)) {
    return np_rec_field(self, args);
  }
  if (zxv_is_number(key) && !py_is_float(key) && zx_length(shape) == 1) {
    int k = np_place(zx_number(key), np_dim(shape, 0), 0);
    if (np_structured(self)) {
      return np_rec_scalar(self, k);
    }

    Value value = np_is_view(self)
                      ? zx_get(zx_get(self, "_root"), zx_get(zx_get(self, "_at"), k))
                      : zx_get(zx_get(self, "_data"), k);
    Value col = zx_get(self, "_column");
    return np_scalar(np_dtype_name(self),
                     py_absent(col)
                         ? value
                         : np_rec_access(col, zx_get(zx_get(col, "parent"), "_data"),
                                         np_dim(zx_get(self, "_at"), k), 0, zx_null()));
  }
  int copies;
  Value at = np_select(self, key, &shape, &copies);
  if (!zx_length(shape) && !copies) {
    if (np_structured(self)) {
      return np_rec_scalar(self, np_dim(at, 0));
    }
    return np_scalar(np_dtype_name(self),
                     zx_get(zx_get(np_view(self, at, shape), "_data"), 0));
  }
  if (!copies) {
    return np_view(self, at, shape);
  }
  Value data = zx_get(self, "_data"), out = zx_array();
  for (int i = 0; i < zx_length(at); i++) {
    zxv_append(out, zx_get(data, zx_get(at, i)));
  }
  if (np_structured(self)) {
    return np_rec_copy(self, out, shape);
  }
  return np_make(out, py_tuple_from_array(shape), np_dtype_name(self));
}

static Value np_getslice(Value self, Value args) {
  return np_getitem(self,
                    zx_list(zx_props("$slice", 1, "start", zx_get(args, 0), "stop",
                                     zx_get(args, 1), "step", zx_get(args, 2))));
}

static void np_writeable(Value a) {
  if (zx_truth(zx_get(a, "_readonly"))) {
    py_throw("ValueError", "assignment destination is read-only");
  }
}

static Value np_setitem(Value self, Value args) {
  np_writeable(self);
  Value shape, value = zx_get(args, 1), dtype = np_dtype_name(self);
  int copies;
  if (np_structured(self) && zxv_is_string(zx_get(args, 0))) {
    return np_rec_field(self, args);
  }
  Value at = np_select(self, zx_get(args, 0), &shape, &copies);
  if (np_structured(self)) {
    Value rows = np_structured(value) ? zx_get(value, "_data") : value;
    int many = zxv_is_array(rows) && zxv_is_array(zx_get(rows, 0));
    if (many && zx_length(rows) != zx_length(at)) {
      py_throw("ValueError", "record count mismatch");
    }
    for (int i = 0; i < zx_length(at); i++) {
      np_put(self, np_dim(at, i), many ? zx_get(rows, i) : rows);
    }
    return zx_null();
  }
  Value source = np_settled(np_typed_array(value, zx_null(), 0)),
        from = np_dims(source);
  int n = zx_length(at), extra = zx_length(from) - zx_length(shape), fits = 1;
  if (strchr("iu", np_kind(dtype)) && !zx_length(from) &&
      !isfinite(zx_number(zx_get(zx_get(source, "_data"), 0))) &&
      np_kind(np_dtype_name(source)) == 'f') {
    int nan = isnan(zx_number(zx_get(zx_get(source, "_data"), 0)));
    py_throw(nan ? "ValueError" : "OverflowError",
             nan ? "cannot convert float NaN to integer"
                 : "cannot convert float infinity to integer");
  }
  Value short_shape = zx_array();
  for (int j = 0; j < zx_length(from); j++) {
    if (j < extra) {
      fits = fits && np_dim(from, j) == 1;
    } else {
      int to = np_dim(shape, j - extra);
      fits = fits && (np_dim(from, j) == 1 || np_dim(from, j) == to);
      zxv_append(short_shape, zx_get(from, j));
    }
  }
  if (!fits) {
    py_throw_val("ValueError",
                 zx_join("could not broadcast input array from shape ",
                         np_shape_tuple(from), " into shape ", np_shape_tuple(shape)));
  }
  Value data = zx_get(source, "_data"), taken = zx_array();
  for (int i = 0; i < n; i++) {
    zxv_append(taken, zx_get(data, np_broadcast_offset(short_shape, shape, i)));
  }
  for (int i = 0; i < n; i++) {
    np_put(self, np_dim(at, i), zx_get(taken, i));
  }
  return zx_null();
}

static Value np_iter(Value self, Value args) {
  (void)args;
  Value shape = np_dims(self), rows = zx_array();
  if (!zx_length(shape)) {
    py_throw("TypeError", "iteration over a 0-d array");
  }
  Value data = zx_length(shape) == 1 ? zx_get(self, "_data") : zx_null(),
        dtype = np_dtype_name(self);
  int n = np_dim(shape, 0);
  for (int i = 0; i < n; i++) {
    zxv_append(rows, py_absent(data) || np_structured(self)
                         ? np_getitem(self, zx_list(i))
                         : np_scalar(dtype, zx_get(data, i)));
  }
  return py_list_iterator(rows);
}

/* A with another shape. The elements stay shared. */
static Value np_reshaped(Value a, Value shape) {
  if (np_is_view(a)) {
    Value at = zx_array();
    int n = np_shape_size(shape);
    for (int i = 0; i < n; i++) {
      zxv_append(at, zx(i));
    }
    return np_view(a, at, shape);
  }
  Value b = np_make(zx_get(a, "_data"), py_tuple_from_array(shape), np_dtype_name(a)),
        base = zx_get(a, "base");
  zx_set(b, "base", py_absent(base) ? a : base);
  zx_set(zx_get(b, "flags"), "owndata", zx_bool(0));
  if (zx_truth(zx_get(a, "_readonly"))) {
    np_lock(b);
  }
  return zx_truth(zx_get(a, "_recarray")) ? np_rec_attach(b, zx_get(a, "dtype")) : b;
}
