#include "../time/gregorian.h"

/* Store calendar dates as proleptic Gregorian ordinals. NumPy's day zero is
 * 1970-01-01, while the Gregorian calendar numbers 0001-01-01 as 1. */
static int np_date_ordinal(Value v) {
  if (zxv_is_number(v)) {
    return 719163 + (int)zx_number(v);
  }
  if (!zxv_is_string(v)) {
    Value day = zx_get(v, "_ordinal");
    if (!py_absent(day)) {
      return zx_number(day);
    }
    py_throw("TypeError", "expected a date");
  }
  if (zx_equal(v, "NaT")) {
    return 0;
  }
  int n = zx_length(v);
  if (n != 4 && n != 7 && n < 10) {
    py_throw("ValueError", "invalid ISO date");
  }
  int y = zx_number(zxv_units(v, 0, 4)), m = n >= 7 ? zx_number(zxv_units(v, 5, 2)) : 1,
      d = n >= 10 ? zx_number(zxv_units(v, 8, 2)) : 1;
  if (y < 1 || y > 9999 || m < 1 || m > 12 || d < 1 || d > ziran_days_in_month(y, m) ||
      (n >= 7 && zx_char_code(v, 4) != '-') || (n >= 10 && zx_char_code(v, 7) != '-')) {
    py_throw("ValueError", "invalid calendar date");
  }
  return ziran_ymd_to_ord(y, m, d);
}

static Value np_date_text(int ordinal) {
  if (!ordinal) {
    return zx("NaT");
  }
  if (ordinal < 1 || ordinal > 3652059) {
    py_throw("ValueError", "ordinal out of range");
  }
  int y, m, d;
  ziran_ord_to_ymd(ordinal, &y, &m, &d);
  char buf[16];
  snprintf(buf, sizeof buf, "%04d-%02d-%02d", y, m, d);
  return zx(buf);
}

static Value np_date_string(Value v, Value args) {
  (void)args;
  return zx_get(v, "_text");
}

static Value np_date_cast(Value v, Value args) {
  Value kind = np_dtype_name(zx_get(args, 0));
  if (np_kind(kind) == 'i') {
    return zx_get(v, "_ticks");
  }
  py_throw("TypeError", "expected integer dtype");
  return zx_null();
}

static Value np_day(int ordinal, Value unit, Value text) {
  Value v = zx_props("_ordinal", ordinal, "_ticks", ordinal - 719163, "_text", text,
                     "dtype", np_descriptor(zx_join("datetime64[", unit, "]")));
  zx_set(v, "__str__", zxv_bind(np_date_string, v));
  zx_set(v, "astype", zxv_bind(np_date_cast, v));
  return v;
}

static Value np_week(Value mask) {
  Value out = zx_array();
  int count = 0;
  const char *const days[] = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"};
  for (int i = 0; i < 7; i++) {
    int on = py_absent(mask) ? i < 5
             : zxv_is_string(mask)
                 ? zx_length(mask) == 7 && zx_char_code(mask, 0) <= '1'
                       ? zx_char_code(mask, i) == '1'
                       : zxv_find(mask, zx(days[i]), 0) >= 0
                 : zx_truth(zx_get(mask, i));
    count += on;
    zx_set(out, i, zx_bool(on));
  }
  if (!count) {
    py_throw("ValueError", "weekmask has no valid days");
  }
  return out;
}

static int np_business(int day, Value week, Value holidays) {
  return day > 0 && zx_truth(zx_get(week, (day - 1) % 7)) &&
         zxv_index(holidays, zx(day), 0) < 0;
}

static Value np_dates(Value op, Value args) {
  Value kw;
  int argc = py_split_args(args, &kw);
  Value x = zx_get(args, 0), y = zx_get(args, 1);
  if (zx_equal(op, "datetime64")) {
    int ordinal = np_date_ordinal(x);
    Value unit = py_absent(y) ? zx(zxv_is_string(x) && zx_length(x) == 4   ? "Y"
                                   : zxv_is_string(x) && zx_length(x) == 7 ? "M"
                                                                           : "D")
                              : y;
    Value text = zxv_is_string(x) ? x : np_date_text(ordinal);
    if (zx_equal(unit, "D")) {
      text = np_date_text(ordinal);
    } else if (zx_equal(unit, "Y")) {
      text = zxv_units(text, 0, 4);
    } else if (zx_equal(unit, "M")) {
      text = zxv_units(text, 0, 7);
    }
    return np_day(ordinal, unit, text);
  }
  if (zx_equal(op, "timedelta64")) {
    Value unit = py_absent(y) ? zx("generic") : y;
    const char *const units[] = {"Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns"},
                      *const names[] = {"years",      "months",       "weeks",
                                        "days",       "hours",        "minutes",
                                        "seconds",    "milliseconds", "microseconds",
                                        "nanoseconds"};
    Value label = unit;
    for (int i = 0; i < 10; i++) {
      if (zx_equal(unit, units[i])) {
        label = zx(names[i]);
      }
    }
    Value result = zx_props("_ticks", x, "_text", zx_join(zx_text(x), " ", label),
                            "dtype", np_descriptor(zx_join("timedelta64[", unit, "]")));
    zx_set(result, "__str__", zxv_bind(np_date_string, result));
    zx_set(result, "astype", zxv_bind(np_date_cast, result));
    return result;
  }
  if (zx_equal(op, "datetime_data")) {
    Value name = np_dtype_name(x);
    int start = (int)zxv_find(name, zx("["), 0);
    Value unit = start < 0 ? zx("generic")
                           : zxv_units(name, start + 1, zx_length(name) - start - 2);
    int amount = 0, j = 0;
    while (j < zx_length(unit) && zx_char_code(unit, j) >= '0' &&
           zx_char_code(unit, j) <= '9') {
      amount = amount * 10 + zx_char_code(unit, j++) - '0';
    }
    return py_tuple_from_array(zx_list(zxv_units_after(unit, j), amount ? amount : 1));
  }
  if (zx_equal(op, "datetime_as_string")) {
    return py_absent(y)
               ? zx_get(x, "_text")
               : zx_get(np_dates(zx("datetime64"), zx_list(zx_get(x, "_text"), y)),
                        "_text");
  }
  if (zx_equal(op, "isnat")) {
    return zx_bool(zx_equal(zx_get(x, "_text"), "NaT"));
  }
  int offset = zx_equal(op, "busday_offset"), count = zx_equal(op, "busday_count"),
      calendar = zx_equal(op, "busdaycalendar"),
      base = calendar ? 0
             : offset ? 3
             : count  ? 2
                      : 1;
  Value cal = py_arg(args, argc, base + 2, kw, "busdaycal", zx_null());
  Value mask = py_arg(args, argc, base, kw, "weekmask", zx_null()),
        h = py_arg(args, argc, base + 1, kw, "holidays", zx_null()),
        week = np_week(mask), holidays = zx_array();
  if (!py_absent(h)) {
    h = np_flat(h);
    for (int i = 0; i < zx_length(h); i++) {
      zxv_append(holidays, zx(np_date_ordinal(zx_get(h, i))));
    }
  }
  if (!py_absent(cal)) {
    week = zx_get(cal, "_week");
    holidays = zx_get(cal, "_holidays");
  }
  if (calendar) {
    Value days = zx_array();
    for (int i = 0; i < zx_length(holidays); i++) {
      int day = np_dim(holidays, i);
      if (day <= 0 || !zx_truth(zx_get(week, (day - 1) % 7))) {
        continue;
      }
      int pos = zx_length(days), epoch = day - 719163;
      while (pos && np_dim(days, pos - 1) > epoch) {
        pos--;
      }
      if (pos && np_dim(days, pos - 1) == epoch) {
        continue;
      }
      for (int j = zx_length(days); j > pos; j--) {
        zx_set(days, j, zx_get(days, j - 1));
      }
      zx_set(days, pos, epoch);
    }
    return zx_props("holidays", np_vector_of(days, zx("datetime64[D]")), "_week", week,
                    "_holidays", holidays, "weekmask",
                    np_make(week, py_tuple_from_array(zx_list(7)), zx("bool")));
  }
  if (zxv_is_array(x)) {
    Value out = zx_array();
    for (int i = 0; i < zx_length(x); i++) {
      Value inputs = py_list_copy(args);
      zx_set(inputs, 0, zx_get(x, i));
      if ((offset || count) && zxv_is_array(y)) {
        zx_set(inputs, 1, zx_get(y, i));
      }
      zx_set(out, i, np_dates(op, inputs));
    }
    return np_vector(out);
  }
  int day = np_date_ordinal(x);
  if (count) {
    int end = np_date_ordinal(y);
    if (!day || !end) {
      py_throw("ValueError", "cannot count with NaT");
    }
    int sign = end >= day ? 1 : -1, n = 0;
    for (int i = day; i != end; i += sign) {
      if (np_business(i, week, holidays)) {
        n += sign;
      }
    }
    return zx(n);
  }
  if (!offset) {
    return zx_bool(np_business(day, week, holidays));
  }
  Value roll = py_arg(args, argc, 2, kw, "roll", zx("raise"));
  if (!day) {
    return np_day(0, zx("D"), zx("NaT"));
  }
  if (!np_business(day, week, holidays)) {
    if (zx_equal(roll, "raise")) {
      py_throw("ValueError", "date is not a business day");
    }
    if (zx_equal(roll, "nat")) {
      return np_day(0, zx("D"), zx("NaT"));
    }
    int dir = zx_equal(roll, "backward") || zx_equal(roll, "preceding") ? -1 : 1;
    while (!np_business(day, week, holidays)) {
      day += dir;
      if (day < 1 || day > 3652059) {
        py_throw("ValueError", "date out of range");
      }
    }
  }
  int steps = zx_number(y), dir = steps < 0 ? -1 : 1;
  while (steps) {
    day += dir;
    if (day < 1 || day > 3652059) {
      py_throw("ValueError", "date out of range");
    }
    if (np_business(day, week, holidays)) {
      steps -= dir;
    }
  }
  return np_day(day, zx("D"), np_date_text(day));
}

static Value np_date_unit(Value v) {
  Value name = zx_get(zx_get(v, "dtype"), "name");
  int i = zxv_find(name, zx("["), 0);
  return i < 0 ? zx("generic") : zxv_units(name, i + 1, zx_length(name) - i - 2);
}

static Value np_date_item(Value v, int delta) {
  Value ticks = zx_get(v, "_ticks"), unit = np_date_unit(v);
  if (zx_equal(zx_get(v, "_text"), "NaT")) {
    return zx_null();
  }
  if (delta) {
    if (zx_equal(unit, "D") || zx_equal(unit, "W")) {
      return zx_call(zxv_import("../python-datetime/datetime.c", "timedelta"),
                     zx_number(ticks) * (zx_equal(unit, "W") ? 7 : 1));
    }
    if (zx_equal(unit, "h") || zx_equal(unit, "m") || zx_equal(unit, "s")) {
      return zx_call(zxv_import("../python-datetime/datetime.c", "timedelta"), 0,
                     zx_number(ticks) * (zx_equal(unit, "h")   ? 3600
                                         : zx_equal(unit, "m") ? 60
                                                               : 1));
    }
    if (zx_equal(unit, "ms") || zx_equal(unit, "us")) {
      return zx_call(zxv_import("../python-datetime/datetime.c", "timedelta"), 0, 0,
                     zx_number(ticks) * (zx_equal(unit, "ms") ? 1000 : 1));
    }
    return ticks;
  }
  if (zx_equal(unit, "ns") || zx_equal(unit, "ps") || zx_equal(unit, "fs") ||
      zx_equal(unit, "as")) {
    return ticks;
  }
  int y, m, d;
  ziran_ord_to_ymd(zx_number(zx_get(v, "_ordinal")), &y, &m, &d);
  return zx_call(zxv_import("../python-datetime/datetime.c", "date"), y, m, d);
}
