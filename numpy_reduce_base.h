/* An axis is a set of strided lanes in the flat row-major buffer. */
static int np_dim(Value a, int i) {
  return (int)zx_number(zx_get(a, i));
}

static double np_at(Value a, int i) {
  return zx_number(zx_get(a, i));
}

static zx_value np_error_message(zx_value message, zx_value args) {
  (void)args;
  return message;
}

static zx_value np_axis_error_type(void);

static zx_value np_axis_error(zx_value context, zx_value args) {
  (void)context;
  zx_value message;
  if (zxv_length(args) >= 2) {
    message = zxv_concat(
        zxv_concat(zxv_string("axis "), zxv_to_string(zxv_get(args, zxv_number(0)))),
        zxv_concat(zxv_string(" is out of bounds for array of dimension "),
                   zxv_to_string(zxv_get(args, zxv_number(1)))));
  } else if (zxv_length(args) == 1) {
    message = zxv_to_string(zxv_get(args, zxv_number(0)));
  } else {
    message = zxv_string("");
  }
  return zxv_record("$type", np_axis_error_type(), "kind", zxv_string("AxisError"),
                    "args", py_tuple_from_array(args), "message", message, "__str__",
                    zxv_bind(np_error_message, message));
}

static zx_value np_axis_error_type(void) {
  static zx_value type;
  if (!zxv_equal(zxv_typeof(type), zxv_string("function"))) {
    type = zxv_bind(np_axis_error, zxv_undefined());
    zxv_set(type, zxv_string("kind"), zxv_string("AxisError"));
    zxv_set(type, zxv_string("__name__"), zxv_string("AxisError"));
  }
  return type;
}

static int np_axis(int axis, int rank) {
  if (axis < -rank || axis >= rank) {
    zxv_throw(np_axis_error(zx_null(), zx_list(axis, rank)));
  }
  return axis < 0 ? axis + rank : axis;
}

static int np_stride(Value shape, int axis) {
  int n = 1;
  for (int i = axis + 1; i < zx_length(shape); i++) {
    n *= np_dim(shape, i);
  }
  return n;
}

static Value np_vector_of(Value data, Value type) {
  return np_make(data, py_tuple_from_array(zx_list(zx_length(data))), type);
}

static Value np_vector(Value data) {
  return np_vector_of(data, zx("float64"));
}

static Value np_flat(Value a) {
  return zx_get(np_as_array(a), "_data");
}

static Value np_splice_shape(Value s, int axis, int count, Value replacement) {
  Value result = zxv_range(s, 0, axis);
  if (zxv_is_array(replacement)) {
    zxv_splice(result, zx_length(result), 0, replacement);
  } else {
    zxv_append(result, replacement);
  }
  zxv_splice(result, zx_length(result), 0,
             zxv_range(s, axis + count, zx_length(s) - axis - count));
  return result;
}

static int np_less(double a, double b) {
  return !isnan(a) && (isnan(b) || a < b);
}

/* The order of two elements, which are numbers or texts. */
static int np_before(Value a, Value b) {
  if (zxv_is_string(a) && zxv_is_string(b)) {
    return !zxv_less_equal(b, a);
  }
  return np_less(zx_number(a), zx_number(b));
}

/* Stable index mergesort, keeping NaNs at the end and equal keys in input order. */
static Value np_order(Value data) {
  int n = zx_length(data);
  Value idx = zx_array(), tmp = zx_array();
  for (int i = 0; i < n; i++) {
    zx_set(idx, i, i);
  }
  for (int width = 1; width < n; width *= 2) {
    for (int start = 0; start < n; start += 2 * width) {
      int a = start, b = start + width, end = b + width;
      if (end > n) {
        end = n;
      }
      for (int j = start; j < end; j++) {
        int right =
            b < end && (a >= start + width || np_before(zx_get(data, np_dim(idx, b)),
                                                        zx_get(data, np_dim(idx, a))));
        int k = right ? b++ : a++;
        zx_set(tmp, j, zx_get(idx, k));
      }
    }
    Value swap = tmp;
    tmp = idx;
    idx = swap;
  }
  return idx;
}
