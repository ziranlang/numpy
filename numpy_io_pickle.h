#ifndef ZIRAN_NUMPY_IO_PICKLE_H
#define ZIRAN_NUMPY_IO_PICKLE_H

/* ndarray.dump uses pickle protocol 2. Walk only its numeric ndarray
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
  nio_opcode(p, 'q');
  nio_opcode(p, p->memo++);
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

static Value nio_pickle_dtype(NioPickle *p, Value input) {
  int read = p->read;
  nio_literal(p, "cnumpy\ndtype\n");
  nio_memo(p);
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
  int fortran = read && nio_peek(p) == 136;
  nio_opcode(p, fortran ? 136 : 137);
  Value raw = read ? zx_null() : nio_raw(input);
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
