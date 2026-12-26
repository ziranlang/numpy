#ifndef ZIRAN_NUMPY_IO_PICKLE_H
#define ZIRAN_NUMPY_IO_PICKLE_H

/* ndarray.dump uses pickle protocol 2. Walk only its supported ndarray
 * reduction, in either direction. No globals or callables are evaluated. */
typedef struct {
  Value bytes;
  int read, at, memo;
} NioPickle;

static void nio_bad_pickle(void) {
  py_throw("ValueError", "unsupported numeric ndarray pickle");
}

static int nio_peek(NioPickle *p) {
  return nio_word(p->bytes, p->at, 1);
}

static uint32_t nio_field(NioPickle *p, uint32_t value, int width) {
  if (p->read) {
    value = nio_word(p->bytes, p->at, width);
  } else {
    nio_put(p->bytes, value, width);
  }
  p->at = nio_add(p->at, width);
  return value;
}

static void nio_opcode(NioPickle *p, int op) {
  if (nio_field(p, op, 1) != (uint32_t)op) {
    nio_bad_pickle();
  }
}

static void nio_literal(NioPickle *p, const char *text) {
  while (*text) {
    nio_opcode(p, (unsigned char)*text++);
  }
}

static void nio_memo(NioPickle *p) {
  int id = p->memo++;
  nio_opcode(p, id < 256 ? 'q' : 'r');
  if (nio_field(p, id, id < 256 ? 1 : 4) != (uint32_t)id) {
    nio_bad_pickle();
  }
}

static int nio_pint(NioPickle *p, int x) {
  int op = p->read ? nio_peek(p)
                   : (x >= 0 && x <= 255     ? 'K'
                      : x >= 0 && x <= 65535 ? 'M'
                                             : 'J');
  if (op != 'K' && op != 'M' && op != 'J') {
    nio_bad_pickle();
  }
  nio_opcode(p, op);
  return (int)nio_field(p, (uint32_t)x, op == 'K' ? 1 : op == 'M' ? 2 : 4);
}

static Value nio_pstring(NioPickle *p, Value bytes) {
  nio_opcode(p, 'X');
  int n = 0;
  if (!p->read) {
    n = zx_length(bytes);
    for (int i = 0; i < zx_length(bytes); i++) {
      if (np_dim(bytes, i) > 127) {
        n = nio_add(n, 1);
      }
    }
  }
  n = (int)nio_field(p, n, 4);
  int end = nio_add(p->at, n);
  if (p->read) {
    if (end > zx_length(p->bytes)) {
      nio_bad_pickle();
    }
    Value out = zx_array();
    while (p->at < end) {
      int c = nio_field(p, 0, 1);
      if (c >= 128) {
        if ((c != 194 && c != 195) || p->at >= end) {
          nio_bad_pickle();
        }
        int b = nio_field(p, 0, 1);
        if (b < 128 || b > 191) {
          nio_bad_pickle();
        }
        c = ((c & 3) << 6) | (b & 63);
      }
      zx_set(out, zx_length(out), c);
    }
    bytes = zxv_new_bytes(out);
  } else {
    for (int i = 0; i < zx_length(bytes); i++) {
      int c = np_dim(bytes, i);
      if (c >= 128) {
        nio_opcode(p, 192 | (c >> 6));
        c = 128 | (c & 63);
      }
      nio_opcode(p, c);
    }
  }
  nio_memo(p);
  return bytes;
}

/* Protocol 2 uses memo references for field names, orders and shared dtypes.
 * Parse just the dtype state grammar, without dispatching pickle globals. */
static int nio_ref(NioPickle *p, int id) {
  int wide = p->read ? nio_peek(p) == 'j' : id >= 256;
  nio_opcode(p, wide ? 'j' : 'h');
  int value = (int)nio_field(p, id, wide ? 4 : 1);
  if (value < 0 || value >= p->memo) {
    nio_bad_pickle();
  }
  return value;
}

static int nio_isref(NioPickle *p) {
  return nio_peek(p) == 'h' || nio_peek(p) == 'j';
}

static Value nio_rec_text(NioPickle *p, Value memo, Value text, int share) {
  if (p->read && nio_isref(p)) {
    Value v = zx_get(memo, nio_ref(p, 0));
    if (!zxv_is_string(v)) {
      nio_bad_pickle();
    }
    return v;
  }
  if (!p->read && share) {
    int id = zxv_index(memo, text, 0);
    if (id >= 0) {
      nio_ref(p, id);
      return text;
    }
  }
  nio_opcode(p, 'X');
  Value bytes = p->read ? zx_null() : nio_utf8(text);
  int n = (int)nio_field(p, p->read ? 0 : zx_length(bytes), 4);
  if (p->read) {
    text = nio_text(nio_slice(p->bytes, p->at, n));
  } else {
    nio_append(p->bytes, bytes);
  }
  p->at = nio_add(p->at, n);
  zx_set(memo, p->memo, text);
  nio_memo(p);
  return text;
}

static Value nio_record_state(NioPickle *p, Value memo, Value input, int global,
                              int depth) {
  if (depth > 32) {
    nio_bad_pickle();
  }
  int read = p->read, top = depth == 0;
  Value text = read ? zx("") : zx_get(input, "str"),
        kind = read ? zx("") : zx_get(input, "kind");
  if (!top) {
    int id = global;
    if (!read && !zx_equal(kind, "V") && !zx_equal(kind, "U") && !zx_equal(kind, "S") &&
        zx_truth(zx_get(input, "isnative"))) {
      for (int i = global + 1; i < p->memo; i++) {
        Value cached = zx_get(memo, i);
        if (!py_absent(cached) && !zxv_is_string(cached) &&
            zx_equal(zx_get(cached, "str"), text)) {
          id = i;
          break;
        }
      }
    }
    int ref = nio_ref(p, id);
    if (ref != global) {
      Value d = zx_get(memo, ref);
      if (py_absent(d) || zxv_is_string(d)) {
        nio_bad_pickle();
      }
      return d;
    }
  }
  Value code = zx_null();
  if (top) {
    nio_literal(p, "cnumpy\nrecord\n");
    nio_memo(p);
  } else {
    code = nio_rec_text(p, memo,
                        read                  ? zx_null()
                        : zx_equal(kind, "O") ? zx("O8")
                                              : zxv_units_after(text, 1),
                        0);
  }
  nio_opcode(p, 137);
  nio_opcode(p, 136);
  nio_opcode(p, 135);
  nio_memo(p);
  nio_opcode(p, 'R');
  int slot = p->memo;
  nio_memo(p);
  nio_opcode(p, '(');
  if (nio_pint(p, 3) != 3) {
    nio_bad_pickle();
  }
  Value order = nio_rec_text(p, memo, read ? zx_null() : zx_get(text, 0), 1);
  nio_opcode(p, 'N');
  Value names = read ? zx_array() : zx_get(input, "names"), formats = zx_array(),
        offsets = zx_array(), titles = zx_array();
  int structured = read ? nio_peek(p) != 'N' : !py_absent(names);
  if (structured) {
    int marked = read ? nio_peek(p) == '(' : zx_length(names) > 3;
    if (marked) {
      nio_opcode(p, '(');
    }
    if (read) {
      while (nio_peek(p) == 'X' || nio_isref(p)) {
        zxv_append(names, nio_rec_text(p, memo, zx_null(), 1));
      }
    } else {
      for (int j = 0; j < zx_length(names); j++) {
        Value key = zx_get(names, j);
        nio_rec_text(p, memo, key, zx_length(key) == 1);
      }
    }
    int n = zx_length(names);
    if (!n || (!marked && n > 3)) {
      nio_bad_pickle();
    }
    nio_opcode(p, marked ? 't' : 132 + n);
    nio_memo(p);
    nio_opcode(p, '}');
    nio_memo(p);
    int multiple =
        read
            ? nio_peek(p) == '('
            : n > 1 || zx_length(zx_get(zx_get(input, "fields"), zx_get(names, 0))) > 2;
    if (multiple) {
      nio_opcode(p, '(');
    }
    for (int j = 0; j < n; j++) {
      Value key = zx_get(names, j);
      if (!zx_equal(key, nio_rec_text(p, memo, key, 1))) {
        nio_bad_pickle();
      }
      Value d = nio_record_state(p, memo, read ? zx_null() : np_rec_child(input, j),
                                 global, depth + 1);
      zxv_append(formats, d);
      zxv_append(offsets, zx(nio_pint(p, read ? 0 : np_rec_offset(input, j))));
      Value title = read ? zx_null() : zx_get(zx_get(zx_get(input, "fields"), key), 2);
      int titled = read ? nio_peek(p) != 134 : !py_absent(title);
      if (titled) {
        title = nio_rec_text(p, memo, title, 0);
      }
      zxv_append(titles, title);
      nio_opcode(p, titled ? 135 : 134);
      int pair = p->memo;
      nio_memo(p);
      if (titled) {
        if (!zx_equal(title, nio_rec_text(p, memo, title, 1)) ||
            nio_ref(p, pair) != pair) {
          nio_bad_pickle();
        }
      }
    }
    nio_opcode(p, multiple ? 'u' : 's');
  } else {
    nio_literal(p, "NN");
  }
  int flex =
      structured || zx_equal(kind, "S") || zx_equal(kind, "U") || zx_equal(kind, "V");
  int width = nio_pint(p, !read && flex ? np_rec_width(input) : -1),
      alignment =
          nio_pint(p, !read && flex ? zx_number(zx_get(input, "alignment")) : -1);
  int flags = nio_pint(p, read ? 0 : zx_number(zx_get(input, "flags")));
  nio_opcode(p, 't');
  nio_memo(p);
  nio_opcode(p, 'b');
  Value result = input;
  if (read) {
    if (structured) {
      if (width < 1 || alignment < 1) {
        nio_bad_pickle();
      }
      Value spec = zx_props("names", names, "formats", formats, "offsets", offsets,
                            "titles", titles, "itemsize", width);
      result = np_rec_layout(spec, zx_null(), zx_null(), zx_null(), flags & 128,
                             zx_null(), depth);
    } else {
      if (top || py_absent(code)) {
        nio_bad_pickle();
      }
      result = np_rec_leaf(code, order, depth);
      if (width != -1 && width != np_rec_width(result)) {
        nio_bad_pickle();
      }
    }
  }
  zx_set(memo, slot, result);
  return result;
}

static Value nio_pickle_dtype(NioPickle *p, Value input) {
  int read = p->read;
  nio_literal(p, "cnumpy\ndtype\n");
  nio_memo(p);
  if (read ? nio_peek(p) == 'c' : np_structured(input)) {
    Value memo = zx_array();
    zx_set(memo, 4, "b");
    zx_set(memo, 5, "latin1");
    return nio_record_state(p, memo, read ? zx_null() : zx_get(input, "dtype"),
                            p->memo - 1, 0);
  }
  Value descr = read ? zx("") : nio_descriptor(nio_name(input));
  Value code = nio_text(nio_pstring(p, nio_utf8(zxv_units_after(descr, 1))));
  nio_opcode(p, 137);
  nio_opcode(p, 136);
  nio_opcode(p, 135);
  nio_memo(p);
  nio_opcode(p, 'R');
  nio_memo(p);
  nio_opcode(p, '(');
  if (nio_pint(p, 3) != 3) {
    nio_bad_pickle();
  }
  Value order = nio_text(nio_pstring(p, nio_utf8(zxv_units(descr, 0, 1))));
  nio_literal(p, "NNN");
  if (nio_pint(p, -1) != -1 || nio_pint(p, -1) != -1 || nio_pint(p, 0) != 0) {
    nio_bad_pickle();
  }
  nio_opcode(p, 't');
  nio_memo(p);
  nio_opcode(p, 'b');
  return zx_join(order, code);
}

/* A scalar reduction stores (dtype, raw bytes), without ndarray shape or state. */
static Value nio_pickle_scalar(Value input) {
  NioPickle state = {zx_array(), 0, 0, 0};
  NioPickle *p = &state;
  nio_opcode(p, 128);
  nio_opcode(p, 2);
  nio_literal(p, "cnumpy._core.multiarray\nscalar\n");
  nio_memo(p);
  nio_pickle_dtype(p, input);
  nio_literal(p, "c_codecs\nencode\n");
  nio_memo(p);
  nio_pstring(p, nio_raw(input));
  nio_pstring(p, nio_utf8(zx("latin1")));
  for (int i = 0; i < 2; i++) {
    nio_opcode(p, 134);
    nio_memo(p);
    nio_opcode(p, 'R');
    nio_memo(p);
  }
  nio_opcode(p, '.');
  return zxv_new_bytes(p->bytes);
}

/* Object rows are lists of tuples in protocol 2. Only primitive data is
 * accepted. Never resolve arbitrary globals or execute a pickle reduction. */
static Value nio_record_value(NioPickle *p, Value memo, Value d, Value v) {
  Value names = zx_get(d, "names");
  int read = p->read;
  if (!py_absent(names)) {
    int count = zx_length(names);
    Value row = zx_array();
    if (count > 3) {
      nio_opcode(p, '(');
    }
    for (int j = 0; j < count; j++) {
      Value item = nio_record_value(p, memo, np_rec_child(d, j),
                                    read ? zx_null() : zx_get(v, j));
      zxv_append(row, item);
    }
    nio_opcode(p, count > 3 ? 't' : 132 + count);
    nio_memo(p);
    return py_tuple_from_array(row);
  }
  if (read) {
    int op = nio_peek(p);
    if (op == 'N') {
      nio_opcode(p, op);
      return zx_null();
    }
    if (op == 136 || op == 137) {
      nio_opcode(p, op);
      return zx_bool(op == 136);
    }
    if (op == 'X' || nio_isref(p)) {
      return nio_rec_text(p, memo, zx_null(), 1);
    }
    if (op == 'G') {
      uint8_t b[8];
      nio_opcode(p, op);
      for (int j = 7; j >= 0; j--) {
        b[j] = nio_field(p, 0, 1);
      }
      return zx(ziran_unpack_float(b, 8));
    }
    return zx(nio_pint(p, 0));
  }
  if (py_absent(v)) {
    nio_opcode(p, 'N');
  } else if (zxv_is_string(v)) {
    nio_rec_text(p, memo, v, 0);
  } else if (zx_equal(zxv_typeof(v), "boolean")) {
    nio_opcode(p, zx_truth(v) ? 136 : 137);
  } else if (zxv_is_number(v) || py_is_float(v)) {
    double n = zx_number(v);
    if (zx_equal(zx_get(d, "kind"), "f") || py_is_float(v) || floor(n) != n ||
        !isfinite(n)) {
      uint8_t b[8];
      ziran_pack_float(b, n, 8);
      nio_opcode(p, 'G');
      for (int j = 7; j >= 0; j--) {
        nio_opcode(p, b[j]);
      }
    } else {
      nio_pint(p, nio_int(v));
    }
  } else {
    py_throw("TypeError", "unsupported object field in record pickle");
  }
  return v;
}

static Value nio_record_list(NioPickle *p, Value dtype, Value shape, Value input) {
  int n = nio_count(shape);
  Value data = p->read ? zx_null() : zx_get(input, "_data"), rows = zx_array(),
        memo = zx_array();
  nio_opcode(p, ']');
  nio_memo(p);
  for (int i = 0; i < n;) {
    int batch = n - i > 1000 ? 1000 : n - i;
    if (batch > 1) {
      nio_opcode(p, '(');
    }
    for (int j = 0; j < batch; j++, i++) {
      Value row =
          nio_record_value(p, memo, dtype, p->read ? zx_null() : zx_get(data, i));
      if (p->read) {
        zxv_append(rows, np_rec_row(dtype, row));
      }
    }
    nio_opcode(p, batch > 1 ? 'e' : 'a');
  }
  nio_opcode(p, 't');
  nio_memo(p);
  nio_literal(p, "b.");
  if (!p->read) {
    return zxv_new_bytes(p->bytes);
  }
  return np_rec_attach(np_make(rows, py_tuple_from_array(shape), dtype), dtype);
}

static Value nio_pickled_array(Value input, int read) {
  NioPickle state = {read ? input : zx_array(), read, 0, 0};
  NioPickle *p = &state;
  nio_opcode(p, 128);
  nio_opcode(p, 2);
  nio_literal(p, "cnumpy._core.multiarray\n_reconstruct\n");
  nio_memo(p);
  nio_literal(p, "cnumpy");
  int rec = read ? nio_peek(p) == '.' : zx_truth(zx_get(input, "_recarray"));
  nio_literal(p, rec ? ".rec\nrecarray\n" : "\nndarray\n");
  nio_memo(p);
  if (nio_pint(p, 0) != 0) {
    nio_bad_pickle();
  }
  nio_opcode(p, 133);
  nio_memo(p);
  nio_literal(p, "c_codecs\nencode\n");
  nio_memo(p);
  if (!zx_equal(nio_text(nio_pstring(p, nio_utf8(zx("b")))), "b") ||
      !zx_equal(nio_text(nio_pstring(p, nio_utf8(zx("latin1")))), "latin1")) {
    nio_bad_pickle();
  }
  nio_opcode(p, 134);
  nio_memo(p);
  nio_opcode(p, 'R');
  nio_memo(p);
  nio_opcode(p, 135);
  nio_memo(p);
  nio_opcode(p, 'R');
  nio_memo(p);
  nio_opcode(p, '(');
  if (nio_pint(p, 1) != 1) {
    nio_bad_pickle();
  }
  Value shape = read ? zx_array() : np_dims(input);
  int rank = zx_length(shape);
  if (read ? nio_peek(p) == ')' : rank == 0) {
    nio_opcode(p, ')');
  } else {
    int marked = read ? nio_peek(p) == '(' : rank > 3;
    if (marked) {
      nio_opcode(p, '(');
    }
    if (read) {
      while (nio_peek(p) == 'K' || nio_peek(p) == 'M' || nio_peek(p) == 'J') {
        if (rank >= 64) {
          nio_bad_pickle();
        }
        zx_set(shape, rank++, nio_pint(p, 0));
      }
      if (!rank || (!marked && rank > 3)) {
        nio_bad_pickle();
      }
    } else {
      for (int i = 0; i < rank; i++) {
        nio_pint(p, np_dim(shape, i));
      }
    }
    nio_opcode(p, marked ? 't' : 132 + rank);
    nio_memo(p);
  }
  Value dtype = nio_pickle_dtype(p, input);
  int fortran = read ? nio_peek(p) == 136
                     : np_structured(input) && zx_truth(zx_get(input, "_fortran"));
  nio_opcode(p, fortran ? 136 : 137);
  int structured = !zxv_is_string(dtype);
  if (structured && zx_truth(zx_get(dtype, "hasobject"))) {
    return nio_record_list(p, dtype, shape, input);
  }
  Value raw = read         ? zx_null()
              : structured ? zx_method(input, "tobytes", fortran ? "F" : "C")
                           : nio_raw(input);
  if (read ? nio_peek(p) == 'c' : !zx_length(raw)) {
    nio_literal(p, "c__builtin__\nbytes\n");
    nio_memo(p);
    nio_literal(p, ")R");
    nio_memo(p);
    raw = zxv_new_bytes(zx(0));
  } else {
    nio_opcode(p, 'h');
    int same = read ? nio_peek(p) == 7 : zx_length(raw) == 1 && np_dim(raw, 0) == 'b';
    if (same) {
      nio_opcode(p, 7);
      raw = nio_utf8(zx("b"));
    } else {
      nio_opcode(p, 3);
      raw = nio_pstring(p, raw);
      nio_opcode(p, 'h');
      nio_opcode(p, 5);
      nio_opcode(p, 134);
      nio_memo(p);
      nio_opcode(p, 'R');
      nio_memo(p);
    }
  }
  nio_opcode(p, 't');
  nio_memo(p);
  nio_literal(p, "b.");
  if (!read) {
    return zxv_new_bytes(p->bytes);
  }
  if (structured) {
    int n = nio_count(shape), width = np_rec_width(dtype);
    if (nio_mul(n, width) != zx_length(raw)) {
      nio_bad_pickle();
    }
    Value rows = zx_array();
    for (int i = 0; i < n; i++) {
      zxv_append(rows, np_rec_decode(raw, nio_order(i, shape, fortran) * width, dtype));
    }
    Value result =
        np_rec_attach(np_make(rows, py_tuple_from_array(shape), dtype), dtype);
    if (fortran) {
      int span = width;
      Value strides = zx_array();
      for (int j = 0; j < rank; j++) {
        zxv_append(strides, zx(span));
        span = nio_mul(span, np_dim(shape, j));
      }
      zx_set(result, "strides", py_tuple_from_array(strides));
      zx_set(result, "_fortran", zx_bool(1));
      zx_set(zx_get(result, "flags"), "f_contiguous", zx_bool(1));
      zx_set(zx_get(result, "flags"), "c_contiguous", zx_bool(0));
    }
    return result;
  }
  if (nio_mul(nio_count(shape), np_dtype_bytes(nio_name(dtype))) != zx_length(raw)) {
    nio_bad_pickle();
  }
  Value a = nio_array(raw, 0, shape, dtype, fortran);
  return rec ? np_rec_attach(a, zx_get(a, "dtype")) : a;
}

static Value nio_pickle(Value arr) {
  return nio_pickled_array(arr, 0);
}
#endif
