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
complex, string and object values. The runtime currently loses the distinction
between an integral floating literal and an integer, so those inference cases
remain incomplete.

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

Remaining gaps include complete `nditer` flags, buffering, general strided
layouts, casting, dtype conversion, operand axes, iteration-shape overrides,
remaining lifecycle methods and flat iteration;
complete complex arithmetic and scalar `.item()` behavior; random
streams; string, masked and record arrays; subscript helper objects; nested
iterators; and complete inspection, testing and typing namespaces. The existing
flat-iteration probe still compares only its observed values. Allocation
behavior beyond the measured partial-consumption inputs remains unverified.

The SDK retains a pinned 605-name inventory at
[NumPy coverage](https://ziran-lang.org/coverage/numpy), including unsupported
and untested names. Its `tests/coverage/numpy/RESEARCH.md` records source and
license review, reuse decisions, measured runs and remaining gaps. Linux ZX,
native, browser, CI and package publication are separate verification claims.
