#ifndef ZIRAN_NUMPY_LINALG_TENSOR_H
#define ZIRAN_NUMPY_LINALG_TENSOR_H

#include "py_numpy.h"
#include <float.h>
#include <limits.h>
#include <complex.h>

/* Tensor views keep ndarray storage in ZX. Strides are in elements, including
 * zero for broadcast axes. Dense factorizations copy only their matrix core. */
#define LA_DIMS 64
#define LA_LABELS 128
#define LA_OPERANDS 32

typedef struct {
  zx_value data;
  int rank, size;
  int dim[LA_DIMS], step[LA_DIMS];
} LaTensor;

static zx_value la_get(zx_value x, int i) {
  return zxv_get(x, zxv_number(i));
}

static zx_value la_error_type(void);

static zx_value la_message(zx_value message, zx_value args) {
  (void)args;
  return message;
}

static Value la_error_method(Value context, Value args) {
  Value self = zx_get(context, 0), value = zx_get(args, 0);
  if (zx_truth(zx_get(context, 1))) {
    if (zx_length(args) != 1 ||
        (!py_absent(value) && !zx_equal(zx_get(value, "kind"), "traceback"))) {
      py_throw("TypeError", "__traceback__ must be a traceback or None");
    }
    zx_set(self, "__traceback__", value);
    return self;
  }
  if (zx_length(args) != 1 || !zxv_is_string(value)) {
    py_throw("TypeError", "add_note() requires one string argument");
  }
  Value notes = zx_get(self, "__notes__");
  if (py_absent(notes)) {
    notes = zx_array();
    zx_set(self, "__notes__", notes);
  }
  zxv_append(notes, value);
  return zx_null();
}

static zx_value la_error(zx_value context, zx_value args) {
  (void)context;
  zx_value message = zxv_length(args) == 0   ? zxv_string("")
                     : zxv_length(args) == 1 ? zxv_to_string(la_get(args, 0))
                                             : zx("(");
  if (zx_length(args) > 1) {
    for (int i = 0; i < zx_length(args); i++) {
      Value v = la_get(args, i);
      if (i) {
        message = zx_join(message, ", ");
      }
      message = zxv_is_string(v) ? zx_join(message, "'", v, "'")
                                 : zx_join(message, zx_text(v));
    }
    message = zx_join(message, ")");
  }
  Value self = zxv_record("$type", la_error_type(), "kind", zxv_string("LinAlgError"),
                          "args", py_tuple_from_array(args), "message", message,
                          "__str__", zxv_bind(la_message, message));
  zx_set(self, "__traceback__", zx_null());
  zx_set(self, "add_note", zxv_bind(la_error_method, zx_list(self, 0)));
  zx_set(self, "with_traceback", zxv_bind(la_error_method, zx_list(self, 1)));
  return self;
}

static zx_value la_error_type(void) {
  static zx_value type;
  if (!zxv_equal(zxv_typeof(type), zxv_string("function"))) {
    type = zxv_bind(la_error, zxv_undefined());
    zxv_set(type, zxv_string("kind"), zxv_string("LinAlgError"));
    zxv_set(type, zxv_string("__name__"), zxv_string("LinAlgError"));
  }
  return type;
}

static void la_fail(const char *message) {
  zxv_throw(la_error(zxv_undefined(), zxv_list(zxv_string(message))));
}

static void la_set(zx_value x, int i, double y) {
  zxv_set(x, zxv_number(i), zxv_number(y));
}

static double la_at(zx_value x, int i) {
  return zxv_as_number(la_get(x, i));
}

static int la_is_complex(zx_value x) {
  return !np_is_number(x) && !py_absent(x) && !zxv_is_array(x) && !np_is_array(x) &&
         !py_absent(zxv_get(x, zxv_string("imag"))) &&
         !py_absent(zxv_get(x, zxv_string("real")));
}

static double complex la_number(zx_value value) {
  if (!la_is_complex(value)) {
    return zxv_as_number(value);
  }
  return zxv_as_number(zxv_get(value, zxv_string("real"))) +
         I * zxv_as_number(zxv_get(value, zxv_string("imag")));
}

static void la_complex_store(zx_value data, int index, double complex x, int nonreal) {
  if (nonreal) {
    zxv_set(data, zxv_number(index),
            zxv_record("real", zxv_number(creal(x)), "imag", zxv_number(cimag(x))));
  } else {
    la_set(data, index, creal(x));
  }
}

static int la_max(int x, int y) {
  return x > y ? x : y;
}

static int la_min(int x, int y) {
  return x < y ? x : y;
}

static int la_mul(int x, int y) {
  if (x < 0 || y < 0 || (y && x > INT_MAX / y)) {
    py_throw("ValueError", "array is too large or has negative dimensions");
  }
  return x * y;
}

static int la_product(const int *d, int n) {
  int count = 1;
  for (int i = 0; i < n; ++i) {
    count = la_mul(count, d[i]);
  }
  return count;
}

static int la_int(zx_value v) {
  double x = zxv_as_number(v);
  if (!(x > INT_MIN && x <= INT_MAX && floor(x) == x)) {
    py_throw("TypeError", "expected integer");
  }
  return (int)x;
}

static int la_axis(int i, int rank) {
  if (i < 0) {
    i += rank;
  }
  if (i < 0 || i >= rank) {
    py_throw("AxisError", "axis is out of bounds");
  }
  return i;
}

static int la_axes(zx_value x, int rank, int *out) {
  zx_value axes = np_is_number(x) ? zxv_list(np_plain(x)) : py_to_array(x);
  int count = (int)zxv_length(axes);
  if (count > rank) {
    py_throw("ValueError", "too many axes");
  }
  for (int i = 0; i < count; i++) {
    out[i] = la_axis(la_int(la_get(axes, i)), rank);
    for (int j = 0; j < i; j++) {
      if (out[j] == out[i]) {
        py_throw("ValueError", "duplicate axis");
      }
    }
  }
  return count;
}

static void la_rank(int n) {
  if (n < 0 || n > LA_DIMS) {
    py_throw("ValueError", "invalid number of dimensions");
  }
}

/* A rectangular array of primitive numbers already has the representation
 * used by the linear algebra kernels. Flatten it without constructing an
 * intermediate ndarray and installing all its methods. */
static int la_numeric_matrix(LaTensor *t, Value rows) {
  if (!zxv_is_array(rows) || !zx_length(rows) ||
      !py_absent(zx_get(rows, "__array__"))) {
    return 0;
  }
  Value first = la_get(rows, 0);
  if (!zxv_is_array(first)) {
    return 0;
  }
  int m = zx_length(rows), n = zx_length(first);
  Value data = zx_array();
  for (int i = 0; i < m; i++) {
    Value row = la_get(rows, i);
    if (!zxv_is_array(row) || zx_length(row) != n) {
      return 0;
    }
    for (int j = 0; j < n; j++) {
      Value x = la_get(row, j);
      if (!zxv_is_number(x)) {
        return 0;
      }
      zxv_append(data, x);
    }
  }
  t->data = data;
  t->rank = 2;
  t->size = la_mul(m, n);
  t->dim[0] = m;
  t->dim[1] = t->step[0] = n;
  t->step[1] = 1;
  return 1;
}

static void la_read(LaTensor *t, zx_value value) {
  value = np_plain(value);
  if (zxv_is_number(value) || la_is_complex(value)) {
    t->rank = 0;
    t->size = 1;
    t->data = zxv_list(value);
    return;
  }
  if (la_numeric_matrix(t, value)) {
    return;
  }
  zx_value arr = np_as_array(value), shape = zxv_get(arr, zxv_string("shape"));
  t->data = zxv_get(arr, zxv_string("_data"));
  t->rank = (int)zxv_length(shape);
  la_rank(t->rank);
  t->size = 1;
  for (int j = t->rank - 1; j >= 0; j--) {
    t->dim[j] = la_int(la_get(shape, j));
    t->step[j] = t->size;
    t->size = la_mul(t->size, t->dim[j]);
  }
  if (t->size != (int)zxv_length(t->data)) {
    py_throw("ValueError", "array shape and data disagree");
  }
}

static zx_value la_result(zx_value data, int rank, const int *dim) {
  la_rank(rank);
  if (!rank) {
    return np_scalar(zxv_string("float64"), la_get(data, 0));
  }
  zx_value shape = zxv_array();
  for (int i = 0; i < rank; i++) {
    la_set(shape, i, dim[i]);
  }
  return np_make(data, py_tuple_from_array(shape),
                 la_is_complex(la_get(data, 0)) ? zxv_string("complex128")
                                                : zxv_string("float64"));
}

static zx_value la_named_pair(const char *a, zx_value x, const char *b, zx_value y) {
  zx_value pair = py_tuple_from_array(zxv_list(x, y));
  zxv_set(pair, zxv_string(a), x);
  zxv_set(pair, zxv_string(b), y);
  return pair;
}

static int la_offset(int flat, int n, const int *dim, const int *step) {
  int at = 0;
  for (int i = n - 1; i >= 0; i--) {
    at += flat % dim[i] * step[i];
    flat /= dim[i];
  }
  return at;
}

static int la_broadcast(int a, int b) {
  if (a != b && a != 1 && b != 1) {
    py_throw("ValueError", "incompatible dimensions for broadcasting");
  }
  return a == 1 ? b : a;
}

static zx_value la_out(zx_value result, zx_value target) {
  if (py_absent(target)) {
    return result;
  }
  if (!np_is_array(target)) {
    py_throw("TypeError", "output must be an array");
  }
  LaTensor a, b;
  la_read(&a, result);
  la_read(&b, target);
  if (a.rank != b.rank) {
    py_throw("ValueError", "invalid output rank");
  }
  for (int j = 0; j < a.rank; j++) {
    if (a.dim[j] != b.dim[j]) {
      py_throw("ValueError", "invalid output shape");
    }
  }
  for (int j = 0; j < a.size; j++) {
    np_put(target, j, la_get(a.data, j));
  }
  return target;
}

static zx_value np_nested_type(zx_value value, zx_value found);

/* RESULT with the type TYPE of the operands it was made of. */
static zx_value la_typed(zx_value result, zx_value type) {
  if (!np_is_array(result)) {
    return np_scalar(type, np_plain(result));
  }
  return zxv_equal(np_dtype_name(result), type)
             ? result
             : np_make(zxv_get(result, zxv_string("_data")),
                       zxv_get(result, zxv_string("shape")), type);
}

static zx_value la_pair_type(zx_value a, zx_value b) {
  return np_nested_type(b, np_nested_type(a, zxv_null()));
}

/* A label shared by operands is either retained (batch/broadcast) or
 * contracted. Repeated labels in one operand select its diagonal. */
typedef struct {
  LaTensor t;
  int label[LA_DIMS];
} LaTerm;

static void la_extents(LaTerm *terms, int count, int *extent) {
  for (int i = 0; i < LA_LABELS; i++) {
    extent[i] = -1;
  }
  for (int k = 0; k < count; k++) {
    LaTerm *p = terms + k;
    for (int j = 0; j < p->t.rank; j++) {
      int c = p->label[j], d = p->t.dim[j];
      for (int l = 0; l < j; l++) {
        if (p->label[l] == c && p->t.dim[l] != d) {
          py_throw("ValueError", "repeated subscript dimensions differ");
        }
      }
      extent[c] = extent[c] < 0 ? d : la_broadcast(extent[c], d);
    }
  }
}

static zx_value la_contract(LaTerm *terms, int count, const int *output, int rank,
                            int conjugate) {
  int extent[LA_LABELS], axes[LA_LABELS], sizes[LA_LABELS], coord[LA_LABELS];
  la_rank(rank);
  la_extents(terms, count, extent);
  for (int j = 0; j < rank; j++) {
    int c = output[j];
    if (extent[c] < 0) {
      py_throw("ValueError", "invalid or duplicate output subscript");
    }
    axes[j] = c;
    sizes[j] = extent[c];
    extent[c] = -1;
  }
  int n = rank;
  for (int i = 0; i < LA_LABELS; i++) {
    if (extent[i] >= 0) {
      axes[n] = i;
      sizes[n++] = extent[i];
    }
  }
  int total = la_product(sizes, rank), reduced = la_product(sizes + rank, n - rank);
  zx_value data = zxv_array();
  for (int i = 0; i < total; i++) {
    int pos = i;
    for (int j = rank - 1; j >= 0; j--) {
      coord[axes[j]] = pos % sizes[j];
      pos /= sizes[j];
    }
    double sum = 0, imaginary_sum = 0;
    int nonreal = 0;
    for (int r = 0; r < reduced; r++) {
      pos = r;
      for (int j = n - 1; j >= rank; j--) {
        coord[axes[j]] = pos % sizes[j];
        pos /= sizes[j];
      }
      double val = 1, im = 0;
      for (int k = 0; k < count; k++) {
        LaTerm *p = terms + k;
        int at = 0;
        for (int j = 0; j < p->t.rank; j++) {
          if (p->t.dim[j] != 1) {
            at += p->t.step[j] * coord[p->label[j]];
          }
        }
        zx_value element = la_get(p->t.data, at);
        if (la_is_complex(element)) {
          double complex z = la_number(element);
          double x = creal(z), y = k == 0 && conjugate ? -cimag(z) : cimag(z);
          double product = val * x - im * y;
          im = val * y + im * x;
          val = product;
          nonreal = 1;
        } else {
          double real = zxv_as_number(element);
          val *= real;
          im *= real;
        }
      }
      sum += val;
      imaginary_sum += im;
    }
    if (nonreal) {
      la_complex_store(data, i, sum + I * imaginary_sum, 1);
    } else {
      la_set(data, i, sum);
    }
  }
  return la_result(data, rank, sizes);
}

enum {
  LA_DOT,
  LA_INNER,
  LA_OUTER,
  LA_STRICT_OUTER,
  LA_VDOT,
  LA_TENSOR,
  LA_MM,
  LA_MV,
  LA_VM,
  LA_VEC
};

static zx_value la_product_op(zx_value context, zx_value args) {
  int op = (int)zxv_as_number(context);
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTerm terms[2];
  LaTensor *a = &terms[0].t, *b = &terms[1].t;
  la_read(a, py_require_arg(args, argc, 0, kw, op >= LA_MM ? "x1" : "a"));
  la_read(b, py_require_arg(args, argc, 1, kw, op >= LA_MM ? "x2" : "b"));
  int na = a->rank, nb = b->rank, output[LA_LABELS], rank = 0;
  int *u = terms[0].label, *v = terms[1].label;
  if (op == LA_STRICT_OUTER && (na != 1 || nb != 1)) {
    py_throw("ValueError", "outer requires two vectors");
  }
  if (op == LA_OUTER || op == LA_VDOT) {
    na = nb = a->rank = b->rank = 1;
    a->dim[0] = a->size;
    b->dim[0] = b->size;
    a->step[0] = b->step[0] = 1;
  }
  if (op >= LA_MM) {
    int left = op == LA_MV || (op == LA_MM && na > 1),
        right = op == LA_VM || (op == LA_MM && nb > 1);
    if (na < 1 + left || nb < 1 + right) {
      py_throw("ValueError", "not enough dimensions for matrix product");
    }
    int axis =
        op == LA_VEC ? la_int(py_arg(args, argc, 2, kw, "axis", zxv_number(-1))) : -1;
    int ia = la_axis(axis, na), ib = la_axis(axis - right, nb);
    if (a->dim[ia] != b->dim[ib]) {
      py_throw("ValueError", "matrix product core dimension mismatch");
    }
    int ba = na - left - 1, bb = nb - right - 1;
    rank = la_max(ba, bb);
    for (int j = 0; j < rank; j++) {
      output[j] = j;
    }
    for (int j = 0, p = rank - ba; j < na; j++) {
      u[j] = j == ia ? LA_DIMS + 2 : p++;
    }
    for (int j = 0, p = rank - bb; j < nb; j++) {
      v[j] = j == ib ? LA_DIMS + 2 : p++;
    }
    if (left) {
      output[rank++] = u[na - 2] = LA_DIMS;
    }
    if (right) {
      output[rank++] = v[nb - 1] = LA_DIMS + 1;
    }
  } else {
    int ax[LA_DIMS], bx[LA_DIMS], n = 0;
    if (op == LA_TENSOR) {
      zx_value axes = py_arg(args, argc, 2, kw, "axes", zxv_number(2));
      if (np_is_number(axes)) {
        n = la_int(axes);
        if (n < 0 || n > la_min(na, nb)) {
          py_throw("ValueError", "invalid number of contracted axes");
        }
        for (int j = 0; j < n; j++) {
          ax[j] = na - n + j;
          bx[j] = j;
        }
      } else {
        if (zxv_length(axes) != 2) {
          py_throw("ValueError", "expected two axis lists");
        }
        n = la_axes(la_get(axes, 0), na, ax);
        if (n != la_axes(la_get(axes, 1), nb, bx)) {
          py_throw("ValueError", "axis lists differ in length");
        }
      }
    } else if (op != LA_OUTER && op != LA_STRICT_OUTER && na && nb) {
      n = 1;
      ax[0] = na - 1;
      bx[0] = op == LA_DOT && nb > 1 ? nb - 2 : nb - 1;
    }
    for (int j = 0; j < na; j++) {
      u[j] = j;
    }
    for (int j = 0; j < nb; j++) {
      v[j] = na + j;
    }
    for (int j = 0; j < n; j++) {
      if (a->dim[ax[j]] != b->dim[bx[j]]) {
        py_throw("ValueError", "shapes are not aligned");
      }
      v[bx[j]] = ax[j];
    }
    for (int j = 0; j < na; j++) {
      int shared = 0;
      for (int k = 0; k < n; k++) {
        if (ax[k] == j) {
          shared = 1;
        }
      }
      if (!shared) {
        output[rank++] = j;
      }
    }
    for (int j = 0; j < nb; j++) {
      if (v[j] >= na) {
        output[rank++] = v[j];
      }
    }
  }
  zx_value answer =
      la_contract(terms, 2, output, rank, op == LA_VDOT || op == LA_VEC || op == LA_VM);
  answer = la_typed(answer, la_pair_type(la_get(args, 0), la_get(args, 1)));
  return la_out(answer, py_arg(args, argc, op == LA_TENSOR || op == LA_VEC ? 3 : 2, kw,
                               "out", zxv_null()));
}

static zx_value la_kron(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  LaTensor a, b;
  la_read(&a, py_require_arg(args, argc, 0, kw, "a"));
  la_read(&b, py_require_arg(args, argc, 1, kw, "b"));
  int rank = la_max(a.rank, b.rank), dim[LA_DIMS];
  for (int j = 0; j < rank; j++) {
    int x = j + a.rank - rank, y = j + b.rank - rank;
    dim[j] = la_mul(x < 0 ? 1 : a.dim[x], y < 0 ? 1 : b.dim[y]);
  }
  zx_value data = zxv_array();
  int size = la_product(dim, rank);
  for (int i = 0; i < size; i++) {
    int p = i, ai = 0, bi = 0;
    for (int j = rank - 1; j >= 0; j--) {
      int x = j + a.rank - rank, y = j + b.rank - rank, c = p % dim[j],
          q = y < 0 ? 1 : b.dim[y];
      p /= dim[j];
      if (x >= 0) {
        ai += c / q * a.step[x];
      }
      if (y >= 0) {
        bi += c % q * b.step[y];
      }
    }
    zx_value av = la_get(a.data, ai), bv = la_get(b.data, bi);
    la_complex_store(data, i, la_number(av) * la_number(bv),
                     la_is_complex(av) || la_is_complex(bv));
  }
  return la_typed(la_result(data, rank, dim),
                  la_pair_type(la_get(args, 0), la_get(args, 1)));
}

static zx_value la_chain(zx_value values, int count, const int *split, int i, int j) {
  if (i == j) {
    return la_get(values, i);
  }
  int k = split[i * count + j];
  zx_value left = la_chain(values, count, split, i, k),
           right = la_chain(values, count, split, k + 1, j);
  return la_product_op(zxv_number(LA_MM), zxv_list(left, right));
}

/* Matrix-chain order minimizes the number of scalar multiplications. A
 * vector at either boundary has a virtual singleton row or column. */
static zx_value la_multi(zx_value ctx, zx_value args) {
  (void)ctx;
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  zx_value values = py_to_array(py_require_arg(args, n, 0, kw, "arrays"));
  int count = (int)zxv_length(values);
  if (count < 2) {
    py_throw("ValueError", "at least two arrays required");
  }
  zx_value dims = zxv_array();
  for (int i = 0; i < count; i++) {
    LaTensor t;
    la_read(&t, la_get(values, i));
    if (t.rank != 2 && !(t.rank == 1 && (i == 0 || i == count - 1))) {
      la_fail("expected a matrix or boundary vector");
    }
    int rows = t.rank == 1 && !i ? 1 : t.dim[0],
        cols = t.rank == 1 && i ? 1 : t.dim[t.rank - 1];
    if (i && la_at(dims, i) != rows) {
      py_throw("ValueError", "matrices are not aligned");
    }
    la_set(dims, i, rows);
    la_set(dims, i + 1, cols);
  }
  int size = la_mul(count, count);
  double *cost = (double *)calloc((size_t)size, sizeof(double));
  int *split = (int *)calloc((size_t)size, sizeof(int));
  if (!split || !cost) {
    free(split);
    free(cost);
    py_throw("MemoryError", "cannot plan matrix chain");
  }
  for (int width = 1; width < count; width++) {
    for (int i = 0; i < count - width; i++) {
      int j = i + width;
      cost[i * count + j] = INFINITY;
      for (int k = i; k < j; k++) {
        double c = cost[i * count + k] + cost[(k + 1) * count + j] +
                   la_at(dims, i) * la_at(dims, k + 1) * la_at(dims, j + 1);
        if (c < cost[i * count + j]) {
          cost[i * count + j] = c;
          split[i * count + j] = k;
        }
      }
    }
  }
  free(cost);
  zx_value x = la_chain(values, count, split, 0, count - 1);
  free(split);
  return la_out(x, py_arg(args, n, 1, kw, "out", zxv_null()));
}

static zx_value la_cross(zx_value strict, zx_value args) {
  zx_value kw;
  size_t n = py_split_args(args, &kw);
  LaTensor a, b;
  la_read(&a, py_require_arg(args, n, 0, kw, "a"));
  la_read(&b, py_require_arg(args, n, 1, kw, "b"));
  int linalg = zxv_truth(strict);
  zx_value axis = py_arg(args, n, linalg ? 2 : 5, kw, "axis", zxv_null());
  int ia = la_axis(
      la_int(py_absent(axis) ? py_arg(args, n, 2, kw, "axisa", zxv_number(-1)) : axis),
      a.rank);
  int ib = la_axis(
      la_int(py_absent(axis) ? py_arg(args, n, 3, kw, "axisb", zxv_number(-1)) : axis),
      b.rank);
  int da = a.dim[ia], db = b.dim[ib], rank = la_max(a.rank, b.rank);
  if (la_min(da, db) < (linalg ? 3 : 2) || la_max(da, db) > 3) {
    py_throw("ValueError", "incompatible dimensions for cross product");
  }
  int scalar = da == 2 && db == 2,
      ic = scalar ? rank - 1
                  : la_axis(la_int(py_absent(axis)
                                       ? py_arg(args, n, 4, kw, "axisc", zxv_number(-1))
                                       : axis),
                            rank);
  int dims[LA_DIMS], as[LA_DIMS], bs[LA_DIMS];
  for (int j = 0; j < rank; j++) {
    if (j == ic) {
      dims[j] = 3;
      as[j] = bs[j] = 0;
      continue;
    }
    int x = j - (j > ic) + a.rank - rank, y = j - (j > ic) + b.rank - rank;
    if (x >= ia) {
      x++;
    }
    if (y >= ib) {
      y++;
    }
    dims[j] = la_broadcast(x < 0 ? 1 : a.dim[x], y < 0 ? 1 : b.dim[y]);
    as[j] = x < 0 || a.dim[x] == 1 ? 0 : a.step[x];
    bs[j] = y < 0 || b.dim[y] == 1 ? 0 : b.step[y];
  }
  rank -= scalar;
  int count = la_product(dims, rank),
      stride = scalar ? 1 : la_product(dims + ic + 1, rank - ic - 1);
  zx_value out = zxv_array();
  for (int i = 0; i < count; i++) {
    int x = la_offset(i, rank, dims, as), y = la_offset(i, rank, dims, bs),
        k = scalar ? 2 : i / stride % 3;
    int p = (k + 1) % 3, q = (k + 2) % 3;
    zx_value ap = p < da ? la_get(a.data, x + p * a.step[ia]) : zxv_number(0),
             aq = q < da ? la_get(a.data, x + q * a.step[ia]) : zxv_number(0);
    zx_value bp = p < db ? la_get(b.data, y + p * b.step[ib]) : zxv_number(0),
             bq = q < db ? la_get(b.data, y + q * b.step[ib]) : zxv_number(0);
    la_complex_store(out, i,
                     la_number(ap) * la_number(bq) - la_number(aq) * la_number(bp),
                     la_is_complex(ap) || la_is_complex(aq) || la_is_complex(bp) ||
                         la_is_complex(bq));
  }
  return la_typed(la_result(out, rank, dims),
                  la_pair_type(la_get(args, 0), la_get(args, 1)));
}

enum {
  LA_DIAG,
  LA_FLAT,
  LA_DIAGONAL,
  LA_TRACE,
  LA_LDIAGONAL,
  LA_LTRACE,
  LA_TRANSPOSE,
  LA_TRI,
  LA_UPPER,
  LA_LOWER,
  LA_VANDER
};

static zx_value la_layout(zx_value ctx, zx_value args) {
  int op = (int)zxv_as_number(ctx);
  zx_value kw;
  size_t argc = py_split_args(args, &kw);
  zx_value input = py_require_arg(args, argc, 0, kw,
                                  op == LA_TRI                       ? "N"
                                  : op == LA_VANDER                  ? "x"
                                  : op <= LA_FLAT                    ? "v"
                                  : op == LA_UPPER || op == LA_LOWER ? "m"
                                                                     : "a");
  LaTensor a;
  int dims[LA_DIMS], steps[LA_DIMS], rank = 0;
  zx_value out = zxv_array(), type = np_nested_type(input, zxv_null());
  if (op == LA_TRI || op == LA_VANDER) {
    if (op == LA_TRI) {
      dims[0] = la_int(input);
    } else {
      la_read(&a, input);
      if (a.rank != 1) {
        py_throw("ValueError", "x must be one-dimensional");
      }
      dims[0] = a.size;
    }
    zx_value cols = py_arg(args, argc, 1, kw, op == LA_TRI ? "M" : "N", zxv_null());
    dims[1] = py_absent(cols) ? dims[0] : la_int(cols);
    zx_value opt =
        py_arg(args, argc, 2, kw, op == LA_TRI ? "k" : "increasing", zxv_number(0));
    int count = la_product(dims, 2);
    if (op == LA_TRI) {
      int offset = la_int(opt);
      zx_value dtype = py_arg(args, argc, 3, kw, "dtype", zxv_string("float64"));
      int boolean = zxv_equal(dtype, zxv_string("bool"));
      for (int i = 0; i < count; i++) {
        int one = i % dims[1] - i / dims[1] <= offset;
        zxv_set(out, zxv_number(i), boolean ? zxv_boolean(one) : zxv_number(one));
      }
      return np_make(
          out, py_tuple_from_array(zxv_list(zxv_number(dims[0]), zxv_number(dims[1]))),
          dtype);
    }
    int increasing = zxv_truth(opt);
    for (int r = 0; r < dims[0]; r++) {
      zx_value base = la_get(a.data, r);
      double complex x = la_number(base), power = 1;
      for (int c = 0; c < dims[1]; c++) {
        int column = increasing ? c : dims[1] - c - 1;
        la_complex_store(out, r * dims[1] + column, power, la_is_complex(base));
        power *= x;
      }
    }
    return la_typed(la_result(out, 2, dims), type);
  }
  la_read(&a, input);
  int n = a.rank;
  int k = op == LA_TRANSPOSE
              ? 0
              : la_int(py_arg(args, argc, 1, kw,
                              op <= LA_FLAT || op >= LA_UPPER ? "k" : "offset",
                              zxv_number(0)));
  if (op == LA_FLAT || (op == LA_DIAG && n == 1)) {
    int off = k < 0 ? -k : k;
    if (off > INT_MAX - a.size) {
      py_throw("ValueError", "diagonal too large");
    }
    dims[0] = dims[1] = a.size + off;
    int count = la_product(dims, 2);
    for (int i = 0; i < count; i++) {
      int r = i / dims[0], c = i % dims[0];
      zxv_set(out, zxv_number(i),
              c - r == k ? la_get(a.data, la_min(r, c)) : zxv_number(0));
    }
    return la_typed(la_result(out, 2, dims), type);
  }
  if (op == LA_UPPER || op == LA_LOWER) {
    if (!n) {
      py_throw("TypeError", "expected an array");
    }
    int cols = a.dim[n - 1], rows = n > 1 ? a.dim[n - 2] : cols;
    int count = n > 1 ? a.size : la_mul(cols, cols);
    for (int i = 0; i < count; i++) {
      int d = i % cols - i / cols % rows;
      zxv_set(out, zxv_number(i),
              (op == LA_UPPER ? d >= k : d <= k) ? la_get(a.data, i % a.size)
                                                 : zxv_number(0));
    }
    if (n == 1) {
      a.dim[1] = cols;
      n++;
    }
    return la_typed(la_result(out, n, a.dim), type);
  }
  if (n < 2 || (op == LA_DIAG && n != 2)) {
    py_throw("ValueError", "expected a matrix");
  }
  if (op == LA_TRANSPOSE) {
    int rows = a.dim[n - 2], cols = a.dim[n - 1];
    for (int i = 0; i < a.size; i++) {
      int p = i % (rows * cols);
      zxv_set(out, zxv_number(i), la_get(a.data, i - p + p % rows * cols + p / rows));
    }
    a.dim[n - 2] = cols;
    a.dim[n - 1] = rows;
    return la_typed(la_result(out, n, a.dim), type);
  }
  int x = n - 2, y = n - 1;
  if (op == LA_DIAGONAL || op == LA_TRACE) {
    x = la_axis(la_int(py_arg(args, argc, 2, kw, "axis1", zxv_number(0))), n);
    y = la_axis(la_int(py_arg(args, argc, 3, kw, "axis2", zxv_number(1))), n);
    if (x == y) {
      py_throw("ValueError", "axis1 and axis2 cannot be the same");
    }
  }
  for (int i = 0; i < n; i++) {
    if (i != x && i != y) {
      dims[rank] = a.dim[i];
      steps[rank++] = a.step[i];
    }
  }
  int len = la_max(0, la_min(a.dim[x] - la_max(-k, 0), a.dim[y] - la_max(k, 0)));
  int size = la_product(dims, rank), trace = op == LA_TRACE || op == LA_LTRACE;
  if (!trace) {
    la_mul(size, len);
  }
  for (int j = 0; j < size; j++) {
    int base = la_offset(j, rank, dims, steps);
    double complex sum = 0;
    int nonreal = 0;
    for (int i = 0; i < len; i++) {
      zx_value v = la_get(a.data, base + (i + la_max(-k, 0)) * a.step[x] +
                                      (i + la_max(k, 0)) * a.step[y]);
      if (trace) {
        nonreal |= la_is_complex(v);
        sum += la_number(v);
      } else {
        zxv_set(out, zxv_number(j * len + i), v);
      }
    }
    if (trace) {
      la_complex_store(out, j, sum, nonreal);
    }
  }
  if (!trace) {
    dims[rank++] = len;
  }
  if (trace && zxv_equal(type, zxv_string("bool"))) {
    type = zxv_string("int64");
  }
  zx_value result = la_typed(la_result(out, rank, dims), type);
  return op == LA_TRACE ? la_out(result, py_arg(args, argc, 5, kw, "out", zxv_null()))
                        : result;
}
#endif
