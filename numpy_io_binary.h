#ifndef ZIRAN_NUMPY_IO_BINARY_H
#define ZIRAN_NUMPY_IO_BINARY_H

static Value nio_npy(Value input) {
  Value a = np_as_array(input), shape = np_dims(a), type = nio_descriptor(nio_name(a));
  Value header =
      zx_join("{'descr': '", type, "', 'fortran_order': False, 'shape': (",
              zx_method(shape, "join", ", "), zx_length(shape) == 1 ? "," : "", "), }");
  /* NPY version 1 reserves growth space for the leading dimension and
   * pads the prefix, header and newline to the next 64-byte boundary. */
  int spare = zx_length(shape) ? 21 - (int)zx_length(zx_text(zx_get(shape, 0))) : 0;
  int pad = spare + 64 - ((11 + (int)zx_length(header) + spare) % 64);
  header = zx_join(header, zx_method(zx(" "), "repeat", pad), "\n");
  Value out = zx_list(147, 'N', 'U', 'M', 'P', 'Y', 1, 0);
  nio_put(out, zx_length(header), 2);
  nio_append(out, nio_utf8(header));
  nio_append(out, nio_raw(a));
  return zxv_new_bytes(out);
}

static Value nio_save(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "file"),
        a = py_require_arg(args, n, 1, kw, "arr");
  return nio_write(file, nio_npy(a), ".npy", 0);
}

static void nio_bad_npy(void) {
  py_throw("ValueError", "invalid NPY header");
}

static int nio_key(Value header, const char *name) {
  int at = zx_number(zx_method(header, "indexOf", zx_join("'", name, "'")));
  if (at < 0) {
    at = zx_number(zx_method(header, "indexOf", zx_join("\"", name, "\"")));
  }
  if (at < 0) {
    nio_bad_npy();
  }
  at = zx_number(zx_method(header, "indexOf", ":", at));
  if (at < 0) {
    nio_bad_npy();
  }
  do {
    at++;
  } while (zx_char_code(header, at) == ' ');
  return at;
}

static int nio_prefix(Value bytes, int limit) {
  if (zx_length(bytes) < 10 || np_dim(bytes, 0) != 147 ||
      !zx_equal(nio_text(nio_slice(bytes, 1, 5)), "NUMPY")) {
    nio_bad_npy();
  }
  int version = np_dim(bytes, 6);
  if (version < 1 || version > 3 || np_dim(bytes, 7)) {
    nio_bad_npy();
  }
  int size = version == 1 ? 2 : 4, length = nio_size(bytes, 8, size);
  if (length > limit) {
    py_throw("ValueError", "array header exceeds max_header_size");
  }
  return nio_add(8 + size, length);
}

static Value nio_parse_npy(Value bytes, Value stream, Value file, Value mode,
                           int limit) {
  int start = nio_prefix(bytes, limit), head = np_dim(bytes, 6) == 1 ? 10 : 12;
  Value header = nio_text(nio_slice(bytes, head, start - head));
  int i = nio_key(header, "descr"), quote = zx_char_code(header, i);
  if (quote != '\'' && quote != '"') {
    py_throw("TypeError", "structured NPY dtype is not supported");
  }
  int end = zx_number(zx_method(header, "indexOf", zxv_char(quote), i + 1));
  if (end <= i + 1 || end - i > 10) {
    nio_bad_npy();
  }
  Value type = zx_method(header, "slice", i + 1, end), name = nio_name(type);
  i = nio_key(header, "fortran_order");
  int fortran = zx_equal(zx_method(header, "slice", i, i + 4), "True");
  if (!fortran && !zx_equal(zx_method(header, "slice", i, i + 5), "False")) {
    nio_bad_npy();
  }
  Value shape = zx_array();
  i = nio_key(header, "shape");
  if (zx_char_code(header, i++) != '(') {
    nio_bad_npy();
  }
  while (1) {
    while (zx_char_code(header, i) == ' ') {
      i++;
    }
    if (zx_char_code(header, i) == ')') {
      break;
    }
    int begin = i;
    while (zx_char_code(header, i) >= '0' && zx_char_code(header, i) <= '9') {
      i++;
    }
    if (i == begin || zx_length(shape) >= 64) {
      nio_bad_npy();
    }
    zx_set(shape, zx_length(shape), nio_int(zx_method(header, "slice", begin, i)));
    while (zx_char_code(header, i) == ' ') {
      i++;
    }
    if (zx_char_code(header, i) == ')') {
      break;
    }
    if (zx_char_code(header, i++) != ',') {
      nio_bad_npy();
    }
  }
  int size = nio_mul(nio_count(shape), np_dtype_bytes(name));
  if (!py_absent(mode)) {
    if (!zxv_is_string(nio_path(file))) {
      py_throw("ValueError", "mmap_mode requires a path");
    }
    return nio_memmap(zx_null(),
                      zx_list(file, type, mode, start, shape, fortran ? "F" : "C"));
  }
  if (!py_absent(stream)) {
    bytes = zx_method(stream, "read", size);
    start = 0;
  }
  return nio_array(bytes, start, shape, type, fortran);
}

/* NPZ is a ZIP of independent NPY streams. Use the shared ZIP codec's raw
 * DEFLATE and CRC routines, and the central directory for member sizes.
 * NumPy also writes ZIP64 local headers for small streamed entries. */
static uint32_t nio_crc(Value bytes) {
  return (uint32_t)zx_number(
      zx_call(zxv_import("ziran/python-compression/zlib.c", "crc32"), bytes));
}

static void nio_zip_entry(Value out, Value index, Value key, Value array, int method) {
  Value name = nio_utf8(zx_join(key, ".npy")), data = nio_npy(array);
  if (zx_length(name) > 65535) {
    py_throw("ValueError", "archive key is too long");
  }
  Value packed = method
                     ? zx_call(zxv_import("ziran/python-compression/zlib.c", "compress"),
                               data, 6, -15)
                     : data;
  int offset = zx_length(out);
  uint32_t crc = nio_crc(data);
  for (int pass = 0; pass < 2; pass++) {
    Value target = pass ? index : out;
    nio_put(target, pass ? 0x02014b50u : 0x04034b50u, 4);
    if (pass) {
      nio_put(target, 0x0314, 2);
    }
    nio_put(target, 20, 2);
    nio_put(target, 0x800, 2);
    nio_put(target, method, 2);
    nio_put(target, 0, 2);
    nio_put(target, 33, 2);
    nio_put(target, crc, 4);
    nio_put(target, zx_length(packed), 4);
    nio_put(target, zx_length(data), 4);
    nio_put(target, zx_length(name), 2);
    nio_put(target, 0, 2);
    if (pass) {
      nio_put(target, 0, 4);
      nio_put(target, 0, 2);
      nio_put(target, 0x01800000u, 4);
      nio_put(target, offset, 4);
    }
    nio_append(target, name);
  }
  nio_append(out, packed);
}

static Value nio_savez(Value compressed, Value args) {
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "file"), out = zx_array(),
        index = zx_array(), keys = py_absent(kw) ? zx_array() : zxv_keys(kw);
  int method = zx_truth(compressed) ? 8 : 0, count = 0;
  if (n + zx_length(keys) > 65536) {
    py_throw("ValueError", "too many ZIP entries");
  }
  for (int i = 0; i < zx_length(keys); i++) {
    Value key = zx_get(keys, i);
    if (zx_equal(key, "allow_pickle") || zx_equal(key, "file")) {
      continue;
    }
    nio_zip_entry(out, index, key, zx_get(kw, key), method);
    count++;
  }
  for (size_t i = 1; i < n; i++) {
    Value key = zx_join("arr_", zx_text(i - 1));
    if (!py_absent(kw) && !py_absent(zx_get(kw, key))) {
      py_throw("ValueError", "duplicate array name");
    }
    nio_zip_entry(out, index, key, zx_get(args, i), method);
    count++;
  }
  int offset = zx_length(out);
  nio_append(out, index);
  nio_put(out, 0x06054b50u, 4);
  nio_put(out, 0, 4);
  nio_put(out, count, 2);
  nio_put(out, count, 2);
  nio_put(out, zx_length(index), 4);
  nio_put(out, offset, 4);
  nio_put(out, 0, 2);
  return nio_write(file, zxv_new_bytes(out), ".npz", 0);
}

static void nio_bad_zip(void) {
  py_throw("ValueError", "invalid NPZ archive");
}

static Value nio_zip_get(Value state, Value args) {
  Value bytes = zx_get(state, "bytes"), key = zx_get(args, 0),
        names = zx_get(state, "names");
  if (py_absent(bytes)) {
    py_throw("ValueError", "archive is closed");
  }
  int i = zx_number(zx_method(names, "indexOf", key));
  if (i < 0) {
    i = zx_number(zx_method(names, "indexOf", zx_join(key, ".npy")));
  }
  if (i < 0) {
    py_throw("KeyError", "unknown archive member");
  }
  int at = np_dim(zx_get(state, "entries"), i), local = nio_size(bytes, at + 42, 4);
  int method = nio_size(bytes, at + 10, 2), size = nio_size(bytes, at + 24, 4),
      length = nio_size(bytes, at + 20, 4);
  if (nio_add(local, 30) > zx_length(bytes) ||
      nio_word(bytes, local, 4) != 0x04034b50u ||
      nio_word(bytes, local + 8, 2) != (unsigned)method ||
      (nio_word(bytes, at + 8, 2) & 1)) {
    nio_bad_zip();
  }
  int pos = nio_add(local + 30, nio_size(bytes, local + 26, 2));
  if (!zx_equal(nio_text(nio_slice(bytes, local + 30, pos - local - 30)),
                zx_get(names, i))) {
    nio_bad_zip();
  }
  pos = nio_add(pos, nio_size(bytes, local + 28, 2));
  if (nio_add(pos, length) > np_dim(state, 0)) {
    nio_bad_zip();
  }
  Value data = nio_slice(bytes, pos, length);
  if (method == 8) {
    data = zx_call(zxv_import("ziran/python-compression/zlib.c", "decompress"), data, -15);
  } else if (method != 0) {
    py_throw("NotImplementedError", "unsupported ZIP compression");
  }
  if (zx_length(data) != size || nio_crc(data) != nio_word(bytes, at + 16, 4)) {
    nio_bad_zip();
  }
  if (size < 6 || np_dim(data, 0) != 147) {
    return data;
  }
  return nio_parse_npy(data, zx_null(), zx_null(), zx_null(), np_dim(state, 1));
}

static Value nio_zip_close(Value state, Value args) {
  (void)args;
  zx_set(state, "bytes", zx_null());
  return zx_null();
}

static Value nio_zip_enter(Value self, Value args) {
  (void)args;
  return self;
}

static Value nio_archive(Value bytes, int limit) {
  int len = zx_length(bytes), end = len - 22;
  for (; end >= 0 && len - end <= 65557; end--) {
    if (nio_word(bytes, end, 4) == 0x06054b50u &&
        nio_size(bytes, end + 20, 2) == len - end - 22) {
      break;
    }
  }
  if (end < 0 || len - end > 65557 || nio_word(bytes, end + 4, 4)) {
    nio_bad_zip();
  }
  int entries = nio_size(bytes, end + 10, 2), at = nio_size(bytes, end + 16, 4);
  if (nio_add(at, nio_size(bytes, end + 12, 4)) != end) {
    nio_bad_zip();
  }
  Value keys = zx_array(), names = zx_array(), starts = zx_array(),
        state = zx_props("bytes", bytes, "names", names, "entries", starts),
        obj = zx_props("files", keys);
  zx_set(state, 0, at);
  zx_set(state, 1, limit);
  for (int i = 0; i < entries; i++) {
    if (nio_add(at, 46) > end || nio_word(bytes, at, 4) != 0x02014b50u) {
      nio_bad_zip();
    }
    int size = nio_size(bytes, at + 28, 2);
    Value name = nio_text(nio_slice(bytes, at + 46, size));
    Value key = zx_truth(zx_method(name, "endsWith", ".npy"))
                    ? zx_method(name, "slice", 0, -4)
                    : name;
    zx_set(keys, i, key);
    zx_set(names, i, name);
    zx_set(starts, i, at);
    at = nio_add(at + 46,
                 size + nio_size(bytes, at + 30, 2) + nio_size(bytes, at + 32, 2));
  }
  if (at != end) {
    nio_bad_zip();
  }
  Value get = zxv_bind(nio_zip_get, state), close = zxv_bind(nio_zip_close, state);
  zx_set(obj, "__getitem__", get);
  zx_set(obj, "get", get);
  zx_set(obj, "close", close);
  zx_set(obj, "__enter__", zxv_bind(nio_zip_enter, obj));
  zx_set(obj, "__exit__", close);
  return obj;
}

static Value nio_load_stream(Value context, Value ignored) {
  (void)ignored;
  Value f = zx_get(context, 0), mode = zx_get(context, 2);
  int allow = zx_truth(zx_get(context, 3)), limit = np_dim(context, 4);
  Value first = zx_method(f, "read", 8);
  if (!zx_length(first)) {
    py_throw("EOFError", "no data left in file");
  }
  if (np_dim(first, 0) == 147) {
    int n = np_dim(first, 6) == 1 ? 2 : 4;
    Value header = py_to_array(first);
    nio_append(header, zx_method(f, "read", n));
    int end = nio_prefix(header, limit);
    nio_append(header, zx_method(f, "read", end - 8 - n));
    return nio_parse_npy(zxv_new_bytes(header), f, zx_get(context, 1), mode, limit);
  }
  Value bytes = py_to_array(first);
  nio_append(bytes, zx_method(f, "read"));
  bytes = zxv_new_bytes(bytes);
  if (zx_length(bytes) >= 4 &&
      (nio_word(bytes, 0, 4) == 0x04034b50u || nio_word(bytes, 0, 4) == 0x06054b50u)) {
    return nio_archive(bytes, limit);
  }
  if (!allow) {
    py_throw("ValueError", "cannot load pickled data when allow_pickle=False");
  }
  return nio_pickled_array(bytes, 1);
}

static Value nio_load(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "file"),
        mode = py_arg(args, n, 1, kw, "mmap_mode", zx_null()),
        allow = py_arg(args, n, 2, kw, "allow_pickle", zx_bool(0));
  int limit = nio_int(py_arg(args, n, 5, kw, "max_header_size", zx(10000)));
  int own = zxv_is_string(nio_path(file));
  Value f = own ? nio_open(file, "rb") : file;
  Value result =
      zxv_protect(zxv_bind(nio_load_stream, zx_list(f, file, mode, allow, limit)));
  if (own) {
    zx_method(f, "close");
  }
  if (!zx_truth(zx_get(result, 0))) {
    zxv_throw(zx_get(result, 1));
  }
  return zx_get(result, 1);
}
#endif
