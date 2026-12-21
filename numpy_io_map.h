#ifndef ZIRAN_NUMPY_IO_MAP_H
#define ZIRAN_NUMPY_IO_MAP_H

/* A ZX FILE owns a reference to a portable filesystem inode. Address the
 * inode's current storage on every access, so resizing a file cannot leave
 * a stale pointer. Private mappings retain only their modified elements. */
typedef struct NioMapping {
  FILE *stream;
  double id;
  struct NioMapping *next;
} NioMapping;

static NioMapping *nio_maps;
static double nio_next_id;

static NioMapping **nio_find_map(Value map) {
  double id = zx_number(zx_get(map, "id"));
  NioMapping **ref = &nio_maps;
  while (*ref && (*ref)->id != id) {
    ref = &(*ref)->next;
  }
  return ref;
}

static Value nio_map_close(Value map, Value args) {
  (void)args;
  NioMapping **link = nio_find_map(map), *rec = *link;
  if (rec) {
    *link = rec->next;
    fclose(rec->stream);
    free(rec);
    zx_set(map, "closed", zx_bool(1));
  }
  return zx_null();
}

static FILE *nio_stream(Value map) {
  NioMapping *rec = *nio_find_map(map);
  if (!rec) {
    py_throw("ValueError", "memory map is closed");
  }
  return rec->stream;
}

static Value nio_map_flush(Value map, Value args) {
  (void)args;
  if (fflush(nio_stream(map))) {
    py_throw("OSError", "flush failed");
  }
  return zx_null();
}

static Value nio_access(Value context, Value args) {
  Value map = zx_get(context, 0), name = zx_get(map, "dtype"),
        mode = zx_get(map, "mode");
  FILE *stream = nio_stream(map);
  int at = np_dim(context, 1), width = (int)zx_number(zx_get(map, "width")),
      big = zx_truth(zx_get(map, "big"));
  if ((size_t)(at + width) > stream->file->length) {
    py_throw("ValueError", "mapped file was truncated");
  }
  uint8_t *data = stream->file->data + at;
  int private_map = zx_equal(mode, "c");
  if (zx_length(args)) {
    if (zx_equal(mode, "r")) {
      py_throw("ValueError", "assignment destination is read-only");
    }
    uint8_t tmp[16];
    nio_encode(private_map ? tmp : data, name, zx_get(args, 0), big);
    if (private_map) {
      zx_set(context, 2, nio_decode(tmp, name, big));
    } else {
      stream->dirty = 1;
      stream->file->modified = stream->file->changed = __c_file_time();
    }
    return zx_null();
  }
  if (private_map && zx_length(context) == 3) {
    return zx_get(context, 2);
  }
  return nio_decode(data, name, big);
}

static Value nio_memmap(Value unused, Value args) {
  (void)unused;
  Value kw;
  size_t n = py_split_args(args, &kw);
  Value file = py_require_arg(args, n, 0, kw, "filename"), path = nio_path(file);
  if (!zxv_is_string(path)) {
    path = zx_get(file, "name");
  }
  if (!zxv_is_string(path)) {
    py_throw("TypeError", "memmap requires a filesystem path or named file");
  }
  Value type = py_arg(args, n, 1, kw, "dtype", zx("uint8")), name = nio_name(type),
        mode = py_arg(args, n, 2, kw, "mode", zx("r+"));
  int offset = nio_int(py_arg(args, n, 3, kw, "offset", zx(0))),
      width = np_dtype_bytes(name);
  Value shape = py_arg(args, n, 4, kw, "shape", zx_null()),
        order = py_arg(args, n, 5, kw, "order", zx("C"));
  if (zx_equal(mode, "readonly")) {
    mode = zx("r");
  }
  if (zx_equal(mode, "readwrite")) {
    mode = zx("r+");
  }
  if (zx_equal(mode, "write")) {
    mode = zx("w+");
  }
  if (zx_equal(mode, "copyonwrite")) {
    mode = zx("c");
  }
  int create = zx_equal(mode, "w+"), readonly = zx_equal(mode, "r"),
      shared = create || zx_equal(mode, "r+"), fortran = zx_equal(order, "F");
  if ((!shared && !readonly && !zx_equal(mode, "c")) || offset < 0 ||
      (!fortran && !zx_equal(order, "C"))) {
    py_throw("ValueError", "invalid memory map mode, offset or order");
  }
  if (create && py_absent(shape)) {
    py_throw("ValueError", "shape required for write mode");
  }
  int count = -1, end = 0;
  if (!py_absent(shape)) {
    shape = np_parse_shape(shape);
    count = nio_count(shape);
    end = nio_add(offset, nio_mul(count, width));
  }
  size_t len;
  char *filename = py_cstr(path, &len);
  if (strlen(filename) != len) {
    free(filename);
    py_throw("ValueError", "embedded null character");
  }
  FILE *stream = fopen(filename, create ? "w+b" : shared ? "r+b" : "rb");
  free(filename);
  if (!stream) {
    py_throw("FileNotFoundError", "cannot open mapped file");
  }
  size_t bytes = stream->file->length;
  if (count < 0) {
    if (bytes > INT_MAX || bytes < (size_t)offset || (bytes - offset) % width) {
      fclose(stream);
      py_throw("ValueError", "size is not a multiple of dtype size");
    }
    count = (int)(bytes - offset) / width;
    shape = py_tuple_from_array(zx_list(count));
    end = (int)bytes;
  }
  if ((size_t)end > bytes &&
      (!shared || fseek(stream, end - 1, SEEK_SET) || fputc(0, stream) == EOF)) {
    fclose(stream);
    py_throw("ValueError", "file is shorter than the requested mapping");
  }
  NioMapping *rec = malloc(sizeof(NioMapping));
  if (!rec) {
    fclose(stream);
    py_throw("MemoryError", "cannot allocate file mapping");
  }
  rec->stream = stream;
  rec->id = ++nio_next_id;
  rec->next = nio_maps;
  nio_maps = rec;
  Value map =
      zx_props("id", rec->id, "dtype", name, "width", width, "mode", mode, "big",
               zx_bool(zxv_is_string(type) && zx_char_code(type, 0) == '>'), "closed",
               zx_bool(0));
  zx_set(map, "close", zxv_bind(nio_map_close, map));
  zx_set(map, "flush", zxv_bind(nio_map_flush, map));
  Value data = zx_array();
  for (int i = 0; i < count; i++) {
    zxv_append(data, zx_null());
  }
  for (int i = 0; i < count; i++) {
    Value access = zxv_bind(
        nio_access, zx_list(map, offset + nio_order(i, shape, fortran) * width));
    zxv_define_property(
        data, zx_text(i),
        zx_props("get", access, "set", access, "enumerable", zx_bool(1)));
  }
  Value a = np_make(data, shape, name), flags = zx_get(a, "flags");
  zx_set(a, "_mmap", map);
  zx_set(a, "base", map);
  zx_set(a, "filename", path);
  zx_set(a, "mode", mode);
  zx_set(a, "offset", offset);
  zx_set(a, "flush", zx_get(map, "flush"));
  zx_set(a, "_readonly", zx_bool(readonly));
  zx_set(flags, "writeable", zx_bool(!readonly));
  zx_set(flags, "owndata", zx_bool(0));
  if (fortran) {
    Value strides = zx_array();
    int s = width;
    for (int j = 0; j < zx_length(shape); j++) {
      zx_set(strides, j, count ? s : 0);
      s = nio_mul(s, np_dim(shape, j));
    }
    zx_set(a, "strides", py_tuple_from_array(strides));
    zx_set(flags, "c_contiguous", zx_get(flags, "f_contiguous"));
    zx_set(flags, "f_contiguous", zx_bool(1));
  }
  return a;
}
#endif
