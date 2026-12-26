#include "../statistics/mt19937.h"
#include "include/numpy_random.h"

static Value np_samples(Value state, Value args) {
  Value size = zx_get(args, 0),
        shape = py_absent(size) ? zx_list(1) : np_parse_shape(size), out = zx_array();
  for (int i = 0; i < zx_length(shape); i++) {
    if (np_dim(shape, i) < 0) {
      py_throw("ValueError", "negative dimensions are not allowed");
    }
  }
  size_t n = np_shape_size(shape);
  Value data = zx_get(state, "words");
  int pos = (int)zx_number(zx_get(state, "pos"));
  uint32_t words[ZIRAN_MT_WORDS];
  for (int i = 0; i < ZIRAN_MT_WORDS; i++) {
    words[i] = (uint32_t)zx_number(zx_get(data, i));
  }
  for (size_t i = 0; i < n; i++) {
    if (pos == ZIRAN_MT_WORDS) {
      ziran_mt_twist(words);
      pos = 0;
    }
    double x =
        np_mt_sample(ziran_mt_temper(words[pos]), ziran_mt_temper(words[pos + 1]));
    pos += 2;
    zxv_append(out, zx(x));
  }
  for (int i = 0; i < ZIRAN_MT_WORDS; i++) {
    zx_set(data, i, (double)words[i]);
  }
  zx_set(state, "pos", pos);
  return py_absent(size) ? zx_get(out, 0) : np_make(out, shape, zx("float64"));
}

static Value np_random_state(Value unused, Value args) {
  (void)unused;
  Value seed = zx_get(args, 0);
  if (!np_is_number(seed)) {
    py_throw("TypeError", "an integer seed is required");
  }
  double x = zx_number(seed);
  if (!(x >= 0 && x <= 4294967295.0 && floor(x) == x)) {
    py_throw("ValueError", "expected a uint32 seed");
  }
  uint32_t words[ZIRAN_MT_WORDS];
  np_mt_initialize(words, (uint32_t)x);
  Value data = zx_array();
  for (int i = 0; i < ZIRAN_MT_WORDS; i++) {
    zx_set(data, i, (double)words[i]);
  }
  Value sample = zxv_bind(np_samples, zx_props("words", data, "pos", ZIRAN_MT_WORDS));
  return zx_props("random_sample", sample, "random", sample, "sample", sample, "ranf",
                  sample);
}

static Value np_mask_operation(Value ctx, Value args) {
  Value self = zx_get(ctx, 0), key = zx_get(ctx, 1), a = zx_get(self, "data"),
        mask = np_flat(zx_get(self, "mask")), data = np_flat(a), out = zx_array();
  int fill = zx_equal(key, "filled");
  for (int i = 0; i < zx_length(data); i++) {
    if (!py_truth(zx_get(mask, i))) {
      zxv_append(out, zx_get(data, i));
    } else if (fill) {
      zxv_append(out, np_settle(np_dtype_name(a), py_absent(zx_get(args, 0))
                                                      ? zx_get(self, "fill_value")
                                                      : zx_get(args, 0)));
    }
  }
  if (fill) {
    return np_make(out, np_dims(a), np_dtype_name(a));
  }
  if (zx_equal(key, "count")) {
    return zx(zx_length(out));
  }
  Value v = np_vector_of(out, np_dtype_name(a));
  return zx_equal(key, "compressed") ? v : np_reduce_axis(key, zx_list(v));
}

static Value np_mask_array(Value unused, Value args) {
  (void)unused;
  Value kw;
  int argc = py_split_args(args, &kw);
  Value a = np_as_array(py_require_arg(args, argc, 0, kw, "data")),
        m = np_flat(py_arg(args, argc, 4, kw, "mask", zx_bool(0))), mask = zx_array();
  int n = zx_length(np_flat(a));
  if (zx_length(m) != 1 && zx_length(m) != n) {
    py_throw("MaskError", "Mask and data not compatible");
  }
  for (int i = 0; i < n; i++) {
    zxv_append(mask, zx_bool(py_truth(zx_get(m, i % zx_length(m)))));
  }
  Value obj =
      zx_props("data", a, "mask", np_make(mask, np_dims(a), zx("bool")), "fill_value",
               py_arg(args, argc, 5, kw, "fill_value",
                      zx_equal(zx_get(zx_get(a, "dtype"), "kind"), "f") ? zx(1e20)
                                                                        : zx(999999)));
  Value keys = zx_list("compressed", "filled", "count", "sum", "mean", "min", "max");
  for (int i = 0; i < zx_length(keys); i++) {
    Value k = zx_get(keys, i);
    zx_set(obj, k, zxv_bind(np_mask_operation, zx_list(obj, k)));
  }
  return obj;
}

static Value np_grid_get(Value key, Value args) {
  Value item = zx_get(args, 0), items = zxv_is_array(item) ? item : zx_list(item),
        axes = zx_array();
  int join = zx_equal(key, "r_") || zx_equal(key, "c_");
  for (int i = 0; i < zx_length(items); i++) {
    Value v = zx_get(items, i), stop = zx_get(v, "stop");
    if (!py_absent(stop)) {
      Value start = zx_get(v, "start"), step = zx_get(v, "step");
      v = np_arange(zx_null(), zx_list(py_absent(start) ? zx(0) : start, stop,
                                       py_absent(step) ? zx(1) : step));
    } else if (!join) {
      py_throw("TypeError", "expected a bounded slice");
    } else if (np_is_number(v)) {
      v = zx_list(v);
    }
    zxv_append(axes, v);
  }
  if (join) {
    return np_join_arrays(zx(zx_equal(key, "r_") ? "hstack" : "column_stack"),
                          zx_list(axes));
  }
  if (zx_length(axes) == 1) {
    return zx_get(axes, 0);
  }
  if (zx_equal(key, "ogrid")) {
    return np_grids(zx("ix_"), axes);
  }
  return np_join_arrays(zx("stack"), zx_list(np_grids(zx("ij"), axes)));
}

static Value np_grid_slice(Value key, Value args) {
  return np_grid_get(
      key, zx_list(py_slice_new(zx_get(args, 0), zx_get(args, 1), zx_get(args, 2))));
}

static Value np_grid_index(Value key) {
  return zx_props("__getitem__", zxv_bind(np_grid_get, key), "__getslice__",
                  zxv_bind(np_grid_slice, key));
}

static Value np_string_vector(Value key, Value args) {
  Value a = np_as_array(zx_get(args, 0)), flat = np_flat(a), out = zx_array();
  for (int i = 0; i < zx_length(flat); i++) {
    Value call = py_list_copy(args);
    zx_set(call, 0, zx_get(flat, i));
    zxv_append(out, np_string_member(zx_list(key, zx_bool(0)), call));
  }
  return np_make(out, np_dims(a),
                 zx_length(out) ? np_dtype_name(np_as_array(out)) : np_dtype_name(a));
}

static Value np_strings_namespace(void) {
  Value obj = zx_object(),
        keys = zx_list("upper", "lower", "strip", "lstrip", "rstrip", "capitalize",
                       "title", "swapcase", "startswith", "endswith", "find", "count");
  for (int i = 0; i < zx_length(keys); i++) {
    Value k = zx_get(keys, i);
    zx_set(obj, k, zxv_bind(np_string_vector, k));
  }
  return obj;
}

static Value np_dtype_factory(Value name, Value args) {
  (void)args;
  return np_descriptor(name);
}

static Value np_dtypes_namespace(void) {
  Value obj = zx_object(),
        names = zx_list("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32",
                        "UInt64", "Float16", "Float32", "Float64", "Complex64",
                        "Complex128", "Bool");
  for (int i = 0; i < zx_length(names); i++) {
    Value k = zx_get(names, i);
    zx_set(obj, zx_join(k, "DType"),
           zxv_bind(np_dtype_factory,
                    np_string_member(zx_list("lower", zx_bool(0)), zx_list(k))));
  }
  return obj;
}

static Value np_c_instance(Value dtype, Value args) {
  return zx_props("value", np_settle(dtype, zx_length(args) ? zx_get(args, 0) : zx(0)));
}

static Value np_ctype(Value unused, Value args) {
  (void)unused;
  Value name = zx_get(np_descriptor(zx_get(args, 0)), "name");
  Value types = zx_props("int8", "c_byte", "int16", "c_short", "int32", "c_int",
                         "int64", "c_long", "uint8", "c_ubyte", "uint16", "c_ushort",
                         "uint32", "c_uint", "uint64", "c_ulong", "float32", "c_float",
                         "float64", "c_double", "bool", "c_bool");
  Value c = zx_get(types, name);
  if (py_absent(c)) {
    py_throw("NotImplementedError", "no corresponding scalar C type");
  }
  Value ctor = zxv_bind(np_c_instance, name);
  zx_set(ctor, "__name__", c);
  return ctor;
}

static Value np_strip_comma(Value unused, Value args) {
  (void)unused;
  return np_string_member(zx_list("removesuffix", zx_bool(0)),
                          zx_list(zx_get(args, 0), ","));
}

static Value np_assert_arrays(Value close, Value args) {
  Value ok = zx_truth(close) ? np_allclose(zx_null(), args)
                             : np_ordering(zx("array_equal"), args);
  if (!py_truth(ok)) {
    py_throw("AssertionError", "Arrays differ");
  }
  return zx_null();
}

static Value np_self_test(Value unused, Value args) {
  (void)unused;
  (void)args;
  Value a = np_arange(zx_null(), zx_list(1, 6, 2));
  return zx_bool(
      py_truth(np_ordering(zx("array_equal"), zx_list(a, zx_list(1, 3, 5)))) &&
      zx_number(np_reduce_axis(zx("sum"), zx_list(a))) == 9);
}

static Value np_include_path(Value unused, Value args) {
  (void)unused;
  if (zx_length(args)) {
    py_throw("TypeError", "get_include takes no arguments");
  }
  return zx("modules/numpy/include");
}

static Value np_show_runtime(Value unused, Value args) {
  (void)unused;
  if (zx_length(args)) {
    py_throw("TypeError", "show_runtime takes no arguments");
  }
  zxv_print(zx_join(
      "Ziran portable C99, double precision bits: ", zx_text(zx(sizeof(double) * 8)),
      ", pointer bits: ", zx_text(zx(sizeof(void *) * 8))));
  return zx_null();
}

static Value np_show_config(Value unused, Value args) {
  (void)unused;
  Value kw;
  int argc = py_split_args(args, &kw);
  Value mode = py_arg(args, argc, 0, kw, "mode", zx("stdout"));
  if (zx_equal(mode, "stdout")) {
    return np_show_runtime(zx_null(), zx_array());
  }
  if (!zx_equal(mode, "dicts")) {
    py_throw("AttributeError", "invalid mode");
  }
  return zxv_new_map(zx_list(
      zx_list("Compilers", zxv_new_map(zx_list(zx_list(
                               "c", zx_props("name", "Ziran", "standard", "C99"))))),
      zx_list("Machine Information",
              zxv_new_map(zx_list(
                  zx_list("host", zx_props("pointer_bits", (int)sizeof(void *) * 8))))),
      zx_list("Build Dependencies",
              zxv_new_map(zx_list(zx_list("blas", zx_props("found", zx_bool(0))),
                                  zx_list("lapack", zx_props("found", zx_bool(0)))))),
      zx_list("SIMD Extensions", zxv_new_map(zx_list(zx_list("baseline", zx_array()),
                                                     zx_list("found", zx_array()))))));
}

static Value np_info(Value unused, Value args) {
  (void)unused;
  Value kw;
  int argc = py_split_args(args, &kw);
  Value a = zx_get(args, 0), stream = py_arg(args, argc, 2, kw, "output", zx_null()),
        text = zx("NumPy compatibility for Ziran\n");
  if (np_is_array(a)) {
    Value dims = np_dims(a);
    text = zx("class:  ndarray\nshape:  (");
    for (int i = 0; i < zx_length(dims); i++) {
      text = zx_join(text, i ? ", " : "", zx_text(zx_get(dims, i)));
    }
    text = zx_join(text, zx_length(dims) == 1 ? ",)\n" : ")\n",
                   "itemsize:  ", zx_text(zx_get(a, "itemsize")),
                   "\ntype: ", np_dtype_name(a), "\n");
  }
  if (py_absent(stream)) {
    zxv_print(text);
  } else {
    zx_method(stream, "write", text);
  }
  return zx_null();
}
