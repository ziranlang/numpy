#ifndef ZIRAN_NUMPY_LINALG_EINSUM_H
#define ZIRAN_NUMPY_LINALG_EINSUM_H
#include "numpy_linalg_tensor.h"

/* Reserve the last labels for right-aligned ellipses. */
static int la_letter(int c) {
  if (c >= 'A' && c <= 'Z') {
    return c - 'A';
  }
  if (c >= 'a' && c <= 'z') {
    return c - 'a' + 26;
  }
  py_throw("ValueError", "invalid einsum subscript");
  return 0;
}

static char la_symbol(int id) {
  return (char)(id < 26 ? 'A' + id : id < 52 ? 'a' + id - 26 : '0' + (id - 52) % 10);
}

static int la_subscript(zx_value text, int *pos, int *labels, int rank, int *ellipsis) {
  int n = (int)zxv_length(text), len = 0, dots = -1;
  while (*pos < n) {
    int c = (int)zxv_char_code(text, *pos);
    if (c == ',' || c == '-') {
      break;
    }
    (*pos)++;
    if (c == ' ') {
      continue;
    }
    if (c == '.') {
      if (dots >= 0 || *pos + 2 > n || zxv_char_code(text, *pos) != '.' ||
          zxv_char_code(text, *pos + 1) != '.') {
        py_throw("ValueError", "invalid ellipsis");
      }
      dots = len;
      *pos += 2;
    } else {
      la_rank(len + 1);
      labels[len++] = la_letter(c);
    }
  }
  if (dots >= 0) {
    int extra = rank < 0 ? *ellipsis : rank - len;
    if (extra < 0) {
      py_throw("ValueError", "too many subscripts for operand");
    }
    la_rank(len + extra);
    for (int j = len - 1; j >= dots; j--) {
      labels[j + extra] = labels[j];
    }
    for (int j = 0; j < extra; j++) {
      labels[dots + j] = LA_LABELS - extra + j;
    }
    *ellipsis = la_max(*ellipsis, extra);
    len += extra;
  } else if (rank >= 0 && len != rank) {
    py_throw("ValueError", "operand rank does not match subscripts");
  }
  return len;
}

typedef struct {
  int n, axis[LA_DIMS];
} LaIndices;

static int la_has(const LaIndices *p, int label) {
  for (int j = 0; j < p->n; j++) {
    if (p->axis[j] == label) {
      return 1;
    }
  }
  return 0;
}

static double la_volume(const LaIndices *p, const int *dim) {
  double size = 1;
  for (int i = 0; i < p->n; i++) {
    size *= dim[p->axis[i]];
  }
  return size;
}

static int la_print_indices(char *buffer, const LaIndices *p) {
  for (int j = 0; j < p->n; j++) {
    buffer[j] = la_symbol(p->axis[j]);
  }
  buffer[p->n] = 0;
  return p->n;
}

static int la_equation(char *buffer, const LaIndices *list, int n,
                       const LaIndices *out) {
  int at = 0;
  for (int j = 0; j < n; j++) {
    if (j) {
      buffer[at++] = ',';
    }
    at += la_print_indices(buffer + at, list + j);
  }
  buffer[at++] = '-';
  buffer[at++] = '>';
  return at + la_print_indices(buffer + at, out);
}

/* ZX stdio supports integer and string conversion. Split the three-decimal
 * values into fields so the path report has the same precision on all hosts. */
static void la_cost(char *text, double x, int scientific) {
  if (!isfinite(x)) {
    strcpy(text, "inf");
    return;
  }
  int exponent = 0;
  if (scientific) {
    while (x >= 10) {
      x /= 10;
      exponent++;
    }
  }
  double rounded = nearbyint(x * 1000);
  if (scientific && rounded >= 10000) {
    rounded = 1000;
    exponent++;
  }
  if (scientific) {
    snprintf(text, 32, "%d.%03de+%02d", (int)rounded / 1000, (int)rounded % 1000,
             exponent);
  } else {
    int at = 0;
    double whole = floor(rounded / 1000);
    do {
      text[at++] = (char)('0' + (int)fmod(whole, 10));
      whole = floor(whole / 10);
    } while (whole >= 1 && at < 310);
    for (int i = 0; i < at / 2; i++) {
      char c = text[i];
      text[i] = text[at - 1 - i];
      text[at - 1 - i] = c;
    }
    snprintf(text + at, 6, ".%03d", (int)fmod(rounded, 1000));
  }
}

typedef struct {
  LaIndices indices;
  int shared, scale;
  double cost, volume;
} LaPair;

static void la_pair(const LaIndices *list, int n, const LaIndices *out,
                    const int *extent, int i, int j, LaPair *pair) {
  LaIndices *keep = &pair->indices;
  keep->n = 0;
  pair->shared = pair->scale = 0;
  pair->cost = 1;
  for (int c = 0; c < LA_LABELS; c++) {
    int l = la_has(list + i, c), r = la_has(list + j, c);
    if (!l && !r) {
      continue;
    }
    if (l && r) {
      pair->shared = 1;
    }
    pair->scale++;
    pair->cost *= extent[c];
    int live = la_has(out, c);
    for (int k = 0; k < n && !live; k++) {
      if (k != i && k != j && la_has(list + k, c)) {
        live = 1;
      }
    }
    if (live) {
      la_rank(keep->n + 1);
      int at = keep->n++;
      while (at && extent[keep->axis[at - 1]] > extent[c]) {
        keep->axis[at] = keep->axis[at - 1];
        at--;
      }
      keep->axis[at] = c;
    }
  }
  pair->volume = la_volume(keep, extent);
  if (pair->scale > keep->n) {
    pair->cost *= 2;
  }
}

/* Branch and bound for optimize="optimal". In a tie retain the first pair
 * in lexicographic order, matching the order of the reference search. */
static double la_optimal(const LaIndices *list, int n, const LaIndices *out,
                         const int *extent, double limit, double bound, int *left,
                         int *right) {
  double best = bound;
  LaIndices next[LA_OPERANDS];
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      LaPair pair;
      la_pair(list, n, out, extent, i, j, &pair);
      if (pair.volume > limit || pair.cost >= best) {
        continue;
      }
      double cost = pair.cost;
      if (n > 2) {
        int m = 0;
        for (int k = 0; k < n; k++) {
          if (k != i && k != j) {
            next[m++] = list[k];
          }
        }
        next[m++] = pair.indices;
        int l = -1, r = -1;
        cost += la_optimal(next, m, out, extent, limit, best - cost, &l, &r);
        if (l < 0) {
          continue;
        }
      }
      if (cost < best) {
        best = cost;
        *left = i;
        *right = j;
      }
    }
  }
  return best;
}

/* Prefer the contraction that frees the largest inputs; break ties by work.
 * Recompute live indices after each pair so a shared summation index is not
 * eliminated until its last consumer. */
static zx_value la_path(LaTerm *terms, int n, LaIndices *out, zx_value optimize,
                        int evaluate) {
  int extent[LA_LABELS], uses[LA_LABELS] = {0}, scale = 0, maxscale = 0;
  la_extents(terms, n, extent);
  LaIndices list[LA_OPERANDS];
  double limit = la_volume(out, extent), naive = 1, work = 1, largest = 0;
  for (int i = 0; i < n; i++) {
    list[i].n = terms[i].t.rank;
    for (int j = 0; j < list[i].n; j++) {
      int c = terms[i].label[j];
      int first = 1;
      for (int k = 0; k < j; k++) {
        if (list[i].axis[k] == c) {
          first = 0;
        }
      }
      uses[c] += first;
      list[i].axis[j] = c;
    }
    limit = fmax(limit, la_volume(list + i, extent));
  }
  int inner = 0;
  for (int j = 0; j < LA_LABELS; j++) {
    if (uses[j]) {
      scale++;
      naive *= extent[j];
      if (uses[j] > 1) {
        inner = 1;
      }
    }
  }
  naive *= la_max(1, n - 1) + inner;
  char formula[2304], current[2304], remaining[2304], line[4800];
  la_equation(formula, list, n, out);
  zx_value path = zxv_list(zxv_string("einsum_path")), rows = zxv_array();
  int row = 0;
  if (zxv_is_array(optimize) && zxv_length(optimize) == 2 &&
      zxv_is_number(la_get(optimize, 1))) {
    limit = zxv_as_number(la_get(optimize, 1));
    optimize = la_get(optimize, 0);
  }
  int explicit_path = zxv_is_array(optimize) &&
                      zxv_equal(la_get(optimize, 0), zxv_string("einsum_path"));
  int optimal = zxv_equal(optimize, zxv_string("optimal"));
  if (!explicit_path && !optimal && !zxv_equal(optimize, zxv_string("greedy")) &&
      !zxv_equal(zxv_typeof(optimize), zxv_string("boolean"))) {
    py_throw("TypeError", "invalid contraction path");
  }
  int all = !zxv_truth(optimize) || scale == out->n;
  do {
    int p = 0, q = n - 1, bestScale = scale, found = 0, shared = 0;
    double bestSaving = 0, bestCost = naive;
    LaIndices result = *out;
    if (explicit_path || (!all && n > 2)) {
      int choice = -1, other = -1;
      if (explicit_path) {
        zx_value step = la_get(optimize, row + 1);
        if (py_absent(step)) {
          py_throw("ValueError", "incomplete contraction path");
        }
        int length = (int)zxv_length(step);
        if (length != n && length != 2) {
          py_throw("ValueError", "expected pair or all remaining operands");
        }
        int selected[LA_OPERANDS] = {0};
        for (int i = 0; i < length; i++) {
          int id = la_int(la_get(step, i));
          if (id < 0 || id >= n || selected[id]) {
            py_throw("ValueError", "invalid operand in contraction path");
          }
          selected[id] = 1;
        }
        if (length == 2 && n > 2) {
          for (int i = 0; i < n; i++) {
            if (selected[i]) {
              if (choice < 0) {
                choice = i;
              } else {
                other = i;
              }
            }
          }
        }
      } else if (optimal) {
        la_optimal(list, n, out, extent, limit, INFINITY, &choice, &other);
      } else {
        for (int i = 0; i < n; i++) {
          for (int j = i + 1; j < n; j++) {
            LaPair pair;
            la_pair(list, n, out, extent, i, j, &pair);
            if (pair.volume > limit || pair.cost + work - 1 > naive ||
                pair.shared < shared) {
              continue;
            }
            double saving =
                la_volume(list + i, extent) + la_volume(list + j, extent) - pair.volume;
            if (choice < 0 || pair.shared > shared || saving > bestSaving ||
                (saving == bestSaving && pair.cost < bestCost)) {
              shared = pair.shared;
              bestSaving = saving;
              bestCost = pair.cost;
              choice = i;
              other = j;
            }
          }
        }
      }
      if (choice >= 0) {
        LaPair pair;
        la_pair(list, n, out, extent, choice, other, &pair);
        found = 1;
        bestCost = pair.cost;
        bestScale = pair.scale;
        p = choice;
        q = other;
        result = pair.indices;
      }
    }
    if (evaluate) {
      if (!found) {
        if (explicit_path && (int)zxv_length(optimize) != row + 2) {
          py_throw("ValueError", "too many contraction steps");
        }
        return la_contract(terms, n, out->axis, out->n, 0);
      }
      LaTerm pair[2];
      pair[0] = terms[p];
      pair[1] = terms[q];
      zx_value intermediate = la_contract(pair, 2, result.axis, result.n, 0);
      int at = 0;
      for (int i = 0; i < n; i++) {
        if (i != p && i != q) {
          terms[at] = terms[i];
          list[at] = list[i];
          at++;
        }
      }
      la_read(&terms[at].t, intermediate);
      for (int j = 0; j < result.n; j++) {
        terms[at].label[j] = result.axis[j];
      }
      list[at] = result;
      n = at + 1;
      work += bestCost;
      row++;
      continue;
    }
    zx_value ids = zxv_array();
    int len = 0, m = 0, pos = 0;
    for (int i = 0; i < n; i++) {
      if (!found || i == p || i == q) {
        la_set(ids, len++, i);
      }
    }
    if (!found) {
      bestScale = 0;
      bestCost = 1;
      for (int c = 0; c < LA_LABELS; c++) {
        int live = 0;
        for (int j = 0; j < n; j++) {
          if (la_has(list + j, c)) {
            live = 1;
          }
        }
        if (live) {
          bestScale++;
          bestCost *= extent[c];
        }
      }
      bestCost *= la_max(1, n - 1) + (bestScale > out->n);
    }
    for (int i = n - 1; i >= 0; i--) {
      if (!found || i == p || i == q) {
        if (pos) {
          current[pos++] = ',';
        }
        pos += la_print_indices(current + pos, list + i);
      }
    }
    current[pos++] = '-';
    current[pos++] = '>';
    la_print_indices(current + pos, &result);
    if (found) {
      for (int i = 0; i < n; i++) {
        if (i != p && i != q) {
          list[m++] = list[i];
        }
      }
    }
    list[m++] = result;
    n = m;
    la_equation(remaining, list, n, out);
    work += bestCost;
    largest = fmax(largest, la_volume(&result, extent));
    maxscale = la_max(maxscale, bestScale);
    snprintf(line, sizeof(line), "\n%4d    %24s %40s", bestScale, current, remaining);
    zxv_set(rows, zxv_number(row), py_str_n(line, strlen(line)));
    zxv_set(path, zxv_number(++row), py_tuple_from_array(ids));
  } while (n > 1);
  if (explicit_path && (int)zxv_length(optimize) != row + 1) {
    py_throw("ValueError", "too many contraction steps");
  }
  char initial[32], optimized[32], speedup[320], intermediate[32];
  la_cost(initial, naive, 1);
  la_cost(optimized, work, 1);
  la_cost(speedup, naive / work, 0);
  la_cost(intermediate, largest, 1);
  snprintf(line, sizeof(line),
           "  Complete contraction:  %s\n         Naive scaling:  %d\n     Optimized "
           "scaling:  %d\n      Naive FLOP count:  %s\n  Optimized FLOP count:  %s\n   "
           "Theoretical speedup:  %s\n  Largest intermediate:  %s "
           "elements\n-----------------------------------------------------------------"
           "---------\nscaling                  current                                "
           "remaining\n----------------------------------------------------------------"
           "----------",
           formula, scale, maxscale, initial, optimized, speedup, intermediate);
  return py_tuple_from_array(zxv_list(
      path, zxv_concat(py_str_n(line, strlen(line)), py_join(zxv_string(""), rows))));
}

static zx_value la_einsum(zx_value path, zx_value args) {
  zx_value kw;
  int n = (int)py_split_args(args, &kw);
  zx_value spec = la_get(args, 0);
  int notation = zxv_is_string(spec);
  int count = notation ? n - 1 : n / 2;
  if (count < 1 || count > LA_OPERANDS) {
    py_throw("ValueError", "invalid number of einsum operands");
  }
  LaTerm terms[LA_OPERANDS];
  LaIndices output;
  int pos = 0, ellipsis = 0, uses[LA_LABELS] = {0};
  for (int i = 0; i < count; i++) {
    LaTerm *t = terms + i;
    la_read(&t->t, la_get(args, notation ? i + 1 : 2 * i));
    if (notation) {
      if (i && zxv_char_code(spec, pos++) != ',') {
        py_throw("ValueError", "missing operand subscript");
      }
      la_subscript(spec, &pos, t->label, t->t.rank, &ellipsis);
    } else {
      zx_value labels = la_get(args, i * 2 + 1);
      if (zxv_length(labels) != t->t.rank) {
        py_throw("ValueError", "invalid subscript list");
      }
      for (int j = 0; j < t->t.rank; j++) {
        int id = la_int(la_get(labels, j));
        if (id < 0 || id >= 52) {
          py_throw("ValueError", "invalid subscript");
        }
        t->label[j] = (id + 26) % 52;
      }
    }
    for (int j = 0; j < t->t.rank; j++) {
      uses[t->label[j]]++;
    }
  }
  if (notation && pos < (int)zxv_length(spec)) {
    if (zxv_char_code(spec, pos++) != '-' || zxv_char_code(spec, pos++) != '>') {
      py_throw("ValueError", "invalid output subscripts");
    }
    output.n = la_subscript(spec, &pos, output.axis, -1, &ellipsis);
    if (pos != (int)zxv_length(spec)) {
      py_throw("ValueError", "unexpected subscript");
    }
  } else if (!notation && n % 2) {
    zx_value labels = la_get(args, n - 1);
    output.n = (int)zxv_length(labels);
    la_rank(output.n);
    for (int j = 0; j < output.n; j++) {
      int id = la_int(la_get(labels, j));
      if (id < 0 || id >= 52) {
        py_throw("ValueError", "invalid subscript");
      }
      output.axis[j] = (id + 26) % 52;
    }
  } else {
    output.n = 0;
    for (int j = LA_LABELS - ellipsis; j < LA_LABELS; j++) {
      output.axis[output.n++] = j;
    }
    for (int j = 0; j < 52; j++) {
      if (uses[j] == 1) {
        la_rank(output.n + 1);
        output.axis[output.n++] = j;
      }
    }
  }
  for (int j = 0; j < output.n; j++) {
    int c = output.axis[j];
    if (!uses[c]) {
      py_throw("ValueError", "invalid output subscript");
    }
    uses[c] = 0;
  }
  zx_value optimize = py_arg(args, n, n, kw, "optimize",
                             zxv_truth(path) ? zxv_string("greedy") : zxv_boolean(0));
  if (zxv_truth(path)) {
    return la_path(terms, count, &output, optimize, 0);
  }
  zx_value value = zxv_truth(optimize)
                       ? la_path(terms, count, &output, optimize, 1)
                       : la_contract(terms, count, output.axis, output.n, 0);
  zx_value type = zxv_null();
  for (int i = 0; i < count; i++) {
    type = np_nested_type(la_get(args, notation ? i + 1 : 2 * i), type);
  }
  return la_out(la_typed(value, type), py_arg(args, n, n, kw, "out", zxv_null()));
}
#endif
