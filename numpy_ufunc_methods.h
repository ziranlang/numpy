/* Iterate in independent lanes along the selected axis. Reuse the actual
 * callable for every update, including repeated, unbuffered at() indices. */
static Value np_binary_method(Value ctx, Value args) {
  Value fn = zx_get(ctx, 0), mode = zx_get(ctx, 1), kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1);
  if (zx_equal(mode, "resolve_dtypes")) {
    if (zx_length(x) != 3 || py_absent(zx_get(x, 0)) || py_absent(zx_get(x, 1))) {
      py_throw("TypeError", "expected two input dtypes and an output dtype");
    }
    Value common = np_descriptor(
        np_promote(np_dtype_name(zx_get(x, 0)), np_dtype_name(zx_get(x, 1))));
    return py_tuple_from_array(zx_list(common, common, common));
  }
  Value a = np_as_array(x), shape = np_dims(a), data = zx_get(a, "_data"),
        type = np_dtype_name(a);
  int rank = zx_length(shape);
  if (zx_equal(mode, "outer")) {
    Value b = np_as_array(y), dims = py_list_copy(shape);
    for (int i = 0; i < zx_length(np_dims(b)); i++) {
      zxv_append(dims, zx(1));
    }
    return zxv_call2(fn, np_reshaped(a, py_tuple_from_array(dims)), b);
  }
  if (zx_equal(mode, "at")) {
    if (!np_is_array(x) || rank != 1) {
      py_throw("ValueError", "at requires a one-dimensional destination");
    }
    np_writeable(a);
    Value indices = np_flat(y), values = np_flat(zx_get(args, 2));
    int n = zx_length(data), m = zx_length(values);
    if (m != 1 && m != zx_length(indices)) {
      py_throw("ValueError", "array is not broadcastable to correct shape");
    }
    for (int i = 0; i < zx_length(indices); i++) {
      int at = np_dim(indices, i);
      if (at < 0) {
        at += n;
      }
      if (at < 0 || at >= n) {
        py_throw("IndexError", "index out of bounds");
      }
      np_put(a, at,
             np_settle(type, zxv_call2(fn, zx_get(zx_get(a, "_data"), at),
                                       zx_get(values, m == 1 ? 0 : i))));
    }
    return zx_null();
  }
  int segments = zx_equal(mode, "reduceat"), scan = zx_equal(mode, "accumulate");
  Value axis_arg = py_arg(args, argc, segments ? 2 : 1, kw, "axis", zx(0));
  if (!rank || py_absent(axis_arg)) {
    if (scan || segments) {
      py_throw("TypeError", "cannot accumulate on a scalar or multiple axes");
    }
    shape = zx_list(zx_length(data));
    rank = 1;
    axis_arg = zx(0);
  }
  int axis = np_axis(zx_number(axis_arg), rank), width = np_dim(shape, axis),
      stride = np_stride(shape, axis);
  Value starts = segments ? np_flat(y) : zx_null(), out = zx_array();
  int groups = segments ? zx_length(starts) : scan ? width : 1;
  Value dims =
      np_splice_shape(shape, axis, 1, segments || scan ? zx_list(groups) : zx_array());
  int outer = 1;
  for (int j = 0; j < axis; j++) {
    outer *= np_dim(shape, j);
  }
  if (zx_equal(type, "bool") || (np_dtype_bytes(type) < 8 && np_kind(type) == 'i')) {
    type = zx("int64");
  }
  if (np_kind(type) == 'u' && np_dtype_bytes(type) < 8) {
    type = zx("uint64");
  }
  for (int j = 0; segments && j < groups; j++) {
    if (np_dim(starts, j) < 0 || np_dim(starts, j) >= width) {
      py_throw("IndexError", "reduceat index out of bounds");
    }
  }
  for (int block = 0; block < outer; block++) {
    for (int lane = 0; lane < stride; lane++) {
      int base = block * width * stride + lane;
      Value acc = zx_get(fn, "identity");
      for (int g = 0; g < groups; g++) {
        int first = segments ? np_dim(starts, g) : scan ? g : 0;
        int end = segments && g + 1 < groups ? np_dim(starts, g + 1)
                  : scan                     ? g + 1
                                             : width;
        if (!scan || !g) {
          acc = width ? zx_get(data, base + first * stride) : zx_get(fn, "identity");
          first++;
        }
        if (!width && py_absent(acc)) {
          py_throw("ValueError", "zero-size reduction without identity");
        }
        for (int k = first; k < end; k++) {
          acc = np_settle(type, zxv_call2(fn, acc, zx_get(data, base + k * stride)));
        }
        zx_set(out, (block * groups + g) * stride + lane, acc);
      }
    }
  }
  return zx_length(dims) ? np_make(out, dims, type) : np_scalar(type, zx_get(out, 0));
}

static Value np_binary_ufunc(Value fn, int op) {
  const char *methods[] = {"reduce", "accumulate", "reduceat",
                           "at",     "outer",      "resolve_dtypes"};
  for (int i = 0; i < 6; i++) {
    Value key = zx(methods[i]);
    zx_set(fn, key, zxv_bind(np_binary_method, zx_list(fn, key)));
  }
  if (op == NP_ADD) {
    /* NumPy 2.2 add loop descriptors, in dispatch order. */
    const char *loops[] = {"?"
                           "?->?",
                           "bb->b",
                           "BB->B",
                           "hh->h",
                           "HH->H",
                           "ii->i",
                           "II->I",
                           "ll->l",
                           "LL->L",
                           "qq->q",
                           "QQ->Q",
                           "ee->e",
                           "ff->f",
                           "dd->d",
                           "gg->g",
                           "FF->F",
                           "DD->D",
                           "GG->G",
                           "Mm->M",
                           "mm->m",
                           "mM->M",
                           "OO->O"};
    Value types = zx_array();
    for (size_t i = 0; i < sizeof loops / sizeof loops[0]; i++) {
      zxv_append(types, zx(loops[i]));
    }
    zx_set(fn, "types", types);
    zx_set(fn, "ntypes", zx_length(types));
  }
  return fn;
}
