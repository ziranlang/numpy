/* Python's operators on arrays. */

enum { NP_LEFT, NP_RIGHT, NP_IN_PLACE };

typedef struct {
  const char *name;
  int op, side;
} NpOperator;

#define NP_THREE(name, op)                                                             \
  {"__" name "__", op, NP_LEFT}, {"__r" name "__", op, NP_RIGHT}, {                    \
    "__i" name "__", op, NP_IN_PLACE                                                   \
  }

static const NpOperator np_operators[] = {
    NP_THREE("add", NP_ADD),           NP_THREE("sub", NP_SUBTRACT),
    NP_THREE("mul", NP_MULTIPLY),      NP_THREE("truediv", NP_DIVIDE),
    NP_THREE("pow", NP_POWER),         NP_THREE("floordiv", NP_FLOOR_DIVIDE),
    NP_THREE("mod", NP_MOD),           NP_THREE("and", NP_BITWISE_AND),
    NP_THREE("or", NP_BITWISE_OR),     NP_THREE("xor", NP_BITWISE_XOR),
    NP_THREE("lshift", NP_LEFT_SHIFT), NP_THREE("rshift", NP_RIGHT_SHIFT),
    {"__lt__", NP_LESS, NP_LEFT},      {"__le__", NP_LESS_EQUAL, NP_LEFT},
    {"__gt__", NP_GREATER, NP_LEFT},   {"__ge__", NP_GREATER_EQUAL, NP_LEFT},
    {"__eq__", NP_EQUAL, NP_LEFT},     {"__ne__", NP_NOT_EQUAL, NP_LEFT},
    {"__neg__", NP_NEGATIVE, NP_LEFT}, {"__pos__", NP_POSITIVE, NP_LEFT},
    {"__abs__", NP_ABS, NP_LEFT},      {"__invert__", NP_BITWISE_INVERT, NP_LEFT}};

enum { NP_OPERATORS = sizeof np_operators / sizeof *np_operators };

/* Kinds that can be stored in each other without losing more than precision. */
static int np_same_kind(Value from, Value to) {
  const char *order = "biufc";
  const char *a = strchr(order, np_kind(from)), *b = strchr(order, np_kind(to));
  return !a || !b || a <= b || (np_kind(from) == 'u' && np_kind(to) == 'i');
}

static Value np_operator(Value context, Value args) {
  Value self = zx_get(context, 0), other = zx_get(args, 0);
  const NpOperator *o = np_operators + np_dim(context, 1);
  if (o->op < NP_ADD) {
    return np_elementwise(zx(o->op), zx_list(self));
  }
  if (o->side == NP_RIGHT) {
    return np_elementwise(zx(o->op), zx_list(other, self));
  }
  Value result = np_elementwise(zx(o->op), zx_list(self, other));
  if (o->side == NP_LEFT) {
    return result;
  }
  np_writeable(self);
  Value from = np_is_array(result) ? np_dtype_name(result) : np_pair_type(self, other),
        to = np_dtype_name(self);
  if (!np_same_kind(from, to)) {
    py_throw_val("TypeError", zx_join("Cannot cast ufunc '", np_ufunc_name(o->op),
                                      "' output from dtype('", from, "') to dtype('",
                                      to, "') with casting rule 'same_kind'"));
  }
  if (np_is_array(result) && !np_same_shape(np_dims(result), np_dims(self))) {
    py_throw_val("ValueError", zx_join("non-broadcastable output operand with shape ",
                                       np_shape_tuple(np_dims(self)),
                                       " doesn't match the broadcast shape ",
                                       np_shape_tuple(np_dims(result))));
  }
  Value data = np_is_array(result) ? zx_get(result, "_data") : zx_list(result);
  for (int i = 0; i < zx_length(data); i++) {
    np_put(self, i, zx_get(data, i));
  }
  return self;
}

/* The one element of an array that Python uses as a number or a truth value. */
static Value np_one(Value self, const char *message) {
  Value data = zx_get(self, "_data");
  if (zx_length(data) != 1) {
    py_throw(strstr(message, "truth") ? "ValueError" : "TypeError", message);
  }
  return zx_get(data, 0);
}

static Value np_as_truth(Value self, Value args) {
  (void)args;
  int empty = !zx_length(zx_get(self, "_data"));
  Value v =
      np_one(self, empty ? "The truth value of an empty array is ambiguous. Use "
                           "`array.size > 0` to check that an array is not empty."
                         : "The truth value of an array with more than one element "
                           "is ambiguous. Use a.any() or a.all()");
  return zx_bool(zx_truth(v));
}

static Value np_as_number(Value context, Value args) {
  (void)args;
  Value self = zx_get(context, 0), how = zx_get(context, 1);
  double x = zx_number(
      np_one(self, "only length-1 arrays can be converted to Python scalars"));
  if (zx_equal(how, "float")) {
    return np_scalar(zx("float64"), zx(x));
  }
  if (zx_equal(how, "index") && !strchr("iu", np_kind(np_dtype_name(self)))) {
    py_throw("TypeError", "only integer scalar arrays can be converted to a scalar "
                          "index");
  }
  return zx(trunc(x));
}

static Value np_contains(Value self, Value args) {
  return np_reduce_axis(
      zx("any"), zx_list(np_elementwise(zx(NP_EQUAL), zx_list(self, zx_get(args, 0)))));
}

static Value np_matmul_right(Value self, Value args) {
  return la_product_op(zx(LA_MM), zx_list(zx_get(args, 0), self));
}

static Value np_divide_both(Value context, Value args) {
  Value self = zx_get(context, 0), other = zx_get(args, 0);
  return np_pair(zx("divmod"), zx_truth(zx_get(context, 1)) ? zx_list(other, self)
                                                            : zx_list(self, other));
}

static Value np_shallow(Value self, Value args) {
  (void)args;
  return np_array_query(zx("copy"), zx_list(self));
}

/* Other languages have no operators to call the rest of these. */
static void np_attach_operators(Value a) {
  int python = np_in_python();
  for (int i = 0; i < (python ? NP_OPERATORS : 13); i++) {
    if (python || np_operators[i].side != NP_IN_PLACE) {
      zx_set(a, np_operators[i].name, zxv_bind(np_operator, zx_list(a, i)));
    }
  }
  if (!python) {
    return;
  }
  zx_set(a, "$type", np_array_type());
  zx_set(a, "__hash__", zx_null());
  zx_set(a, "__bool__", zxv_bind(np_as_truth, a));
  zx_set(a, "__int__", zxv_bind(np_as_number, zx_list(a, "int")));
  zx_set(a, "__float__", zxv_bind(np_as_number, zx_list(a, "float")));
  zx_set(a, "__index__", zxv_bind(np_as_number, zx_list(a, "index")));
  zx_set(a, "__contains__", zxv_bind(np_contains, a));
  zx_set(a, "__rmatmul__", zxv_bind(np_matmul_right, a));
  zx_set(a, "__divmod__", zxv_bind(np_divide_both, zx_list(a, 0)));
  zx_set(a, "__rdivmod__", zxv_bind(np_divide_both, zx_list(a, 1)));
  zx_set(a, "__copy__", zxv_bind(np_shallow, a));
  zx_set(a, "__deepcopy__", zxv_bind(np_shallow, a));
}
