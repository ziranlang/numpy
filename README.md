# NumPy compatibility

The `numpy` and `numpy_linalg` entries implement a measured subset of NumPy
2.2.4 in portable C99. Python, TypeScript, JavaScript, Lua, Java and C99 use
the same module bodies. Generated declarations describe registered exports;
they do not establish complete NumPy behavior or binary compatibility.

Arrays retain flat row-major data with shape and dtype metadata. `array`
copies by default; `copy=None` reuses a matching array where possible, and
`copy=False` rejects a required copy. `asarray` reuses a matching array by
default. Explicit dtype conversion uses the same scalar casting code as the
other array constructors. Inferred dtypes include bool, integer, floating,
complex, string and object values. In a Python program 2.0 stays a
float and 2 an integer; the other languages have one type of number, so there a
whole number counts as an integer.

Results take NumPy 2's types: integers stay integers, a Python number takes the
type of the array, and sums of integers are 64 bits wide. Python has all
operators, comparisons, masks, lists of indices, slices and assignment to them.
Slices, `T`, `reshape`, `flip` and `split` are views that share their elements.
`str` and `repr` follow NumPy's rules. Single values come back as Python's own
`int`, `float`, `bool` and `complex`, so `repr` shows `2.0` instead of
`np.float64(2.0)`. Integers above 2**53 lose digits. `numpy.random` is missing.
Python and another language linked into one program share this module; the arrays
then give Python's types to both.

The bound ufunc exports expose `nin`, `nout` and `identity`. An absent upstream
identity is explicit null, and logical ufunc identities retain boolean types.
The callable adapters include unary `vectorize` and `frompyfunc`, plus measured
`fromfunction`, `apply_along_axis` and `apply_over_axes` calls. Their complete
keyword, broadcasting, output and dtype contracts remain open work.

Shared numerical kernels belong to `math`, date conversion to `time`, and
binary floating-point encoding to `bytes`. NumPy owns array shapes, dtype
selection, upstream defaults and exception behavior. See `zx-package.json`
for the exact dependency revisions and packaged headers.

`ndindex` and `ndenumerate` now advance through the shared iterator protocol.
Default `nditer` yields readonly, non-owning zero-dimensional ndarray views;
multiple operands use the existing broadcast offsets. `fromiter` reads only
its requested count, including from unbounded iterators. The 598-case local
comparison includes partial consumption, identity, repeated exhaustion, empty
and scalar shapes, parent writes and yielded dtype/shape on all six frontends
and Python native. The subsequent 624-case comparison also checks writable
views, C/F traversal of contiguous arrays, zero-size opt-in, tracked indexes,
reset/close/context methods and errors. `ndindex` advances coordinates without
forming a total-size product; partial reads from a virtual 10^18-position
shape are included. These checks do not establish all iterator options.

`ndarray.flat` now creates an independent stateful `flatiter` with parent
storage, index/coordinate metadata, indexing, cycling assignment, copy and
array conversion. Slice boundaries use `ziran/math`'s neutral range plan via
the shared Python index adapter. The 661-case comparison retains all prior
cases and adds 37 flat iterator observations across all seven Linux paths;
105 focused observations also match Linux and Chromium using one image.
NumPy scalar wrappers, general strided parents and the full conversion/error
surface remain incomplete.

`nested_iters` links the same stateful cursors and scalar views. Each group
maps coordinates to absolute operand axes; advancing or resetting a parent
repositions its descendants. The first parent yield and parent exhaustion
preserve child state. A retained scalar view keeps its original element.
The 696-case comparison retains all 661 earlier cases and adds 35 nested
iterator cases across six ZX frontends and Python native. The focused Python
fixture also compares 99 observations on Linux ZX and Chromium using one
image, including three levels, writable storage, C/F/A/K traversal on tested
row-major operands, broadcasts, empty groups, zero dimensions and errors.
Complete flags, buffering, dtype conversion, output allocation, general strides,
iterator shape introspection and conversion/error timing remain incomplete.

The 705-case comparison retains those 696 cases and checks the NumPy 2.x
removal descriptors for `ndarray.itemset`, `ndarray.newbyteorder` and
`ndarray.ptp` on all seven paths. Reading these attributes raises the pinned
`AttributeError` diagnostic. The common array constructor also supplies them
to linalg-produced arrays. A separate 67-observation fixture matches Linux
and Chromium, including repeated access and unchanged array contents. The
module-level `np.ptp` remains available. Python builtin attribute handling,
class-level descriptors, assignment and deletion have separate verification
requirements; this result covers instance reads through the measured paths.

The subsequent mutation checks cover readonly assignment and deletion errors
for these three names, preserving array values. The 144-observation Python
fixture matches Linux ZX, native Linux and Chromium. Eighteen equivalent
mutation cases and twenty `s_`/`index_exp` cases pass all seven suite paths.
The helpers preserve key identity, wrap non-tuples according to `maketuple`,
and use the shared Python slice constructor for raw slice bounds. Their focused
checks do not establish ndarray indexing through these keys or general views.

Remaining gaps include complete `nditer` flags, buffering, general strided
layouts, casting, dtype conversion, operand axes, iteration-shape overrides,
remaining lifecycle methods and remaining flat iterator edge cases;
complete complex arithmetic and scalar `.item()` behavior; random
streams; string, masked and record arrays; complete subscript helper behavior; remaining
nested iterator options; and complete inspection, testing and typing namespaces.
Allocation behavior beyond the measured partial-consumption inputs remains
unverified.

The SDK retains a pinned 605-name inventory at
[NumPy coverage](https://ziran-lang.org/coverage/numpy), including unsupported
and untested names. Its `tests/coverage/numpy/RESEARCH.md` records source and
license review, reuse decisions, measured runs and remaining gaps. Linux ZX,
native, browser, CI and package publication are separate verification claims.

### Namespace coverage

The namespace probes exercise selected operations. For example,
`np.random.RandomState(12345).random_sample(4)` produces four samples using
`statistics/mt19937.h` and the scalar seed and binary64 conversion in
`include/numpy_random.h`. `get_include()` returns that SDK-relative C99
include directory. It does not provide CPython's extension ABI. `ctypeslib`
models scalar conversions without foreign pointers. `f2py` covers the
`crackfortran.stripcomma` parser utility only and does not compile Fortran.

`np.ma.array([3, 1, 7], mask=[False, True, False]).compressed()` retains
`[3, 7]`. Masked reductions operate on the whole array. The `char` and
`strings` namespaces share Python string methods. Grid indexing reuses
`arange`, array joins and broadcasting for bounded real slices. `test()` runs
local array construction and reduction checks. It does not run upstream
pytest. `show_runtime()` describes the portable target. Inventory coverage
counts public names exercised, including metadata and error contracts. It
cannot establish support for every signature, dtype, platform or submodule.
