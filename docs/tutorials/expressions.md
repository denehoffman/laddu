# Expressions, amplitudes, and models

`laddu` expressions are immutable symbolic graphs. Arithmetic constructs the
graph; a {py:class}`laddu.Model` evaluates it at parameter values, with a dataset
when the expression needs event inputs.

(angular-maps)=
## Rotate an interference pattern

Change **one parameter** and watch where the bright regions move. The
two terms are an isotropic $S$ wave and a $D$ wave with magnetic
projection $m=2$. The maps cover the full sphere. Each line plot cuts
through the equator.

::::{tab-set}
:::{tab-item} Phase 0°
![Angular maxima at azimuths zero and 180 degrees.](figures/angular-map-0.png)

At zero relative phase, the waves add constructively at $\phi=0$.
:::
:::{tab-item} Phase 90°
![The two maxima move to minus 45 and 135 degrees.](figures/angular-map-90.png)

A $90^\circ$ change in phase rotates the pattern by $-45^\circ$.
:::
:::{tab-item} Phase 180°
![Maxima at plus and minus 90 degrees, with a dip at zero.](figures/angular-map-180.png)

The peak at $\phi=0$ has become a dip. Each wave's own intensity is unchanged.
:::
::::

For $Y_2^2\propto\sin^2\theta\,e^{2i\phi}$, the interference in
$|Y_0^0+0.8e^{i\delta}Y_2^2|^2$ is proportional to
$\sin^2\theta\cos(2\phi+\delta)$. This explains the factor of two.
Adding the two intensities separately drops that term, giving the dashed line.

Run `uv run python/examples/angular_maps.py` from the repository root to
write all three maps to `target/angular-maps/`. To draw a map at a phase
of your choice, start by laying out directions uniformly in
$\phi$ and $\mu=\cos\theta$. Each cell then spans the same solid angle.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/angular_maps.py
:language: python
:start-at: phi_edges =
:end-at: angles = ld.Dataset
:dedent: 4
```

Each direction is one row. `ld.scalar` reads a coordinate from that row.
`ld.parameter` names a value shared by every row. `ld.cis(phase)`
constructs the complex phase $e^{i\delta}$.

```{literalinclude} ../../python/examples/angular_maps.py
:language: python
:start-at: cosine =
:end-at: middle =
:dedent: 4
```

The event arrays were flattened with `ravel()`. Reshape the returned
intensities in that same order and pass them to Matplotlib. The Mollweide
projection takes longitude and latitude in radians. Latitude here is
$\arcsin(\mu)$.

```python
angle = np.deg2rad(90)
values = model.evaluate(angles, parameters={"phase": angle}, real=True)
intensity = values.reshape(phi_grid.shape)

fig = plt.figure(figsize=(10, 4), layout="constrained")
sky = fig.add_subplot(121, projection="mollweide")
mesh = sky.pcolormesh(phi_edges, np.arcsin(mu_edges), intensity, vmin=0, vmax=0.35)
fig.colorbar(mesh, ax=sky, orientation="horizontal")
cut = fig.add_subplot(122)
cut.plot(np.rad2deg(azimuth), intensity[middle], label="Coherent")
cut.plot(np.rad2deg(azimuth), baseline[middle], "--", label="Incoherent")
cut.set(xlabel="Azimuth (degrees)", ylabel="Intensity")
cut.legend()
plt.show()
```

**Try it.** Set the phase to $45^\circ$ and rerun only the last block.
The peak moves to $-22.5^\circ$. Check `4 * np.pi * intensity.mean()`.
The integral stays near $1+0.8^2=1.64$ because the two spherical harmonics
are orthogonal. A detector with incomplete angular coverage can change
that cancellation. See {doc}`angular-fit` for how acceptance enters a fit.

## Check values and gradients

Use {py:meth}`laddu.Model.evaluate` for a value and
{py:meth}`laddu.Model.value_and_gradient` for the value and its derivatives
with respect to the real free parameters. Omit the dataset (or pass `None`)
when the expression depends only on parameters and constants. These calls
return a Python scalar; no example event or fit is needed.

The following complete example checks a complex polynomial against known
values and derivatives, selects a scalar component of a matrix solve, and
evaluates an event-dependent expression on a one-event dataset. It can also be
downloaded as {download}`scalar_evaluation.py <../../python/examples/scalar_evaluation.py>`.
From the repository root with the development environment installed, run:

```bash
.venv/bin/python python/examples/scalar_evaluation.py
```

```{literalinclude} ../../python/examples/scalar_evaluation.py
:language: python
:start-at: import laddu
```

### Parameters and result shapes

Omitting `parameters` uses `model.default_parameters`. A partial dictionary
overrides only the named free parameters; other free parameters keep their
defaults. Ordered lists, tuples, and NumPy arrays follow
`model.parameter_names`, which is also the gradient order. Fixed parameters
retain their fixed values and do not occupy gradient entries.

| Dataset argument | Value | Gradient |
| --- | --- | --- |
| Omitted or `None` | Python `complex` | NumPy array `(n_free_parameters,)` |
| Supplied, including one event | NumPy array `(n_events,)` | NumPy array `(n_events, n_free_parameters)` |

With `real=True`, the value is a Python `float` without a dataset. Arrays use
`float64` instead of `complex128`. Both values and derivatives are projected
onto their real components; this does not compute their magnitudes. With no
free parameters, gradients have shape `(0,)` without a dataset or
`(n_events, 0)` with one. A supplied one-event dataset always retains its event
dimension.

To evaluate many parameter vectors, pass an `ld.Ensemble` to
`model.evaluate(..., parameters=ensemble)`. The result has shape
`(n_draws, n_events)` or `(n_draws,)` for a model without event inputs.
Each draw must provide all free parameters by name. Extra columns from
a joint fit are ignored. The dataset is read once, and the result holds
every draw and event in memory. See {doc}`posterior-prediction`.
For a first-order error band on a real observable, use
`model.evaluate_with_uncertainty(points, fit=fit)` as in {doc}`first-fit`.

### Inspect and update parameter definitions

The complete parameter declarations are available as detached
`model.parameter_specs` and `model.fixed_parameters` snapshots, including
parameters folded away by graph optimization:

```python
mass_0 = ld.parameter("mass_0", initial=1.50, bounds=(1.35, 1.65), unit="GeV")
width_0 = ld.parameter("width_0", initial=0.12, bounds=(0.01, 0.30), unit="GeV")
model = ld.Model(mass_0 + width_0)

spec = model.parameter_specs["mass_0"]
print(spec.initial, spec.bounds, spec.unit, spec.description)
print(model.fixed_parameters)
```

Each `ParameterSpec` record is immutable, and changing either returned mapping
does not change the model. Its fields are `name`, `fixed`, `initial`, `bounds`,
`periodic`, `scale`, `unit`, `latex`, and `description`. `initial` is a scalar,
an inclusive `(minimum, maximum)` initialization range, or `None` for the
default zero. `bounds` is an inclusive pair whose endpoints may be `None`, or
`None` when the parameter is unbounded.

To change parameter definitions, pass a batch of `ParameterUpdate` objects to
`with_parameters`. The method returns a new recompiled model and validates the
whole batch before applying any change. Updates affect every occurrence of a
name in the source graph, including occurrences removed by optimization:

```python
configured = model.with_parameters({
    "mass_0": ld.ParameterUpdate(
        fixed=1.50,
        bounds=(1.35, 1.65),
        unit="GeV",
    ),
    "width_0": ld.ParameterUpdate(initial=0.12, scale=0.1),
})

freed = configured.with_parameters({
    "mass_0": ld.ParameterUpdate(fixed=None),
})
```

Omitted update fields preserve their current values. Explicit `None` clears
optional metadata such as `unit`, `latex`, `description`, and `scale`; it
removes bounds when used for `bounds`, resets initialization to the default
zero when used for `initial`, and frees a parameter when used for `fixed`.
Fixing also sets the initial value to the fixed value unless `initial` is
explicitly supplied in the same update. Changing `initial` alone leaves the
fixed/free state unchanged. `periodic` is always a Boolean.
Unknown parameter names and batches that leave
an initial or fixed value outside its bounds raise `laddu.LadduError`, and the
original model remains unchanged.

### Scalar results and event inputs

Only scalar results are supported. Expressions can contain vectors, matrices,
and linear solves internally: select a vector component with `vector[i]` or a
matrix element with `matrix[i, j]` or `matrix.at(i, j)` before constructing the
model. A vector or matrix root raises `laddu.LadduError`; whole-array values
and Jacobians are not returned by these methods.

An expression that reads a scalar column such as `ld.scalar("mass")` or a
four-momentum column needs a dataset containing that input. Calling either
model method without a dataset raises `laddu.LadduError`, identifying the
required input and asking for a dataset. Inputs are never filled with invented
values. Both positional `model.evaluate(dataset, ...)` and keyword
`model.evaluate(dataset=dataset, ...)` calls remain supported, as do the
corresponding `value_and_gradient` calls.

`expr.sqrt()` takes the square root of a real expression. Negative values produce
`NaN` in point evaluation, and interval evaluation reports an unresolved domain
if the input box can include negative values. Use `expr.csqrt()` for the principal
complex square root, for example when continuing a line shape below threshold.
`expr.log()` takes the natural logarithm of a positive real expression. At a point,
a negative input produces `NaN` and zero produces negative infinity. A box
that includes zero or negative values has an unresolved real logarithm. Use
`expr.clog()` to continue the logarithm into the complex plane.
In JSON expressions saved before this split, migrate the `Sqrt` and `Log`
operation tags to `ComplexSqrt` and `ComplexLog`. The `Sqrt` and `Log` tags
now denote the real operations.

### Symbolic linear algebra

```python
A = ld.matrix([[2.0, 1.0j], [-1.0j, 3.0]])
v = ld.stack([ld.parameter("x", initial=1.0), 2.0])
v = v.normalize()

value = ld.Model(A.quadratic_form(v)).evaluate()
adjoint = A.H
first_row = A[0, :]
last_column = A[:, -1]
product = A @ v
```

Use `A.T` or `A.transpose()` for a transpose and `A.H` or `A.dagger()`
for a conjugate transpose. A vector's transpose is the same vector, and
its dagger conjugates its components. `flatten()` and `reshape(shape)`
use row-major order. `matrix_power(0)` returns the identity, and negative
powers use linear solves.

`ld.eye(n)` builds an identity matrix, `ld.diag(v)` builds a diagonal
matrix, and `ld.zeros(shape)` and `ld.ones(shape)` build filled expressions.
An integer shape gives a vector length, a pair gives matrix dimensions,
and an empty tuple gives a scalar.
`ld.stack` adds an axis and `ld.concatenate` joins along an existing axis.
`ld.block` takes a nested sequence of block rows.

For complex vectors, `u @ v` computes $u^T v$, while `u.vdot(v)` computes
$u^\dagger v$. For a unit vector `u`, `u.projector()` is the projector
$uu^\dagger$. These operations give two ways to express the same scalar.

```python
u = ld.vector([0.6, 0.8j])
a = ld.vector([ld.scalar("x"), 1j])
dense = ld.Model(u.projector().quadratic_form(a))
factored = ld.Model(u.vdot(a).norm_sqr())

lo, hi = factored.evaluate_bounded(event_bounds={"scalars": {"x": (-2, 2)}}, real=True)
assert lo == 0 and hi >= 4
```

Here $u^\dagger a=0.6x+0.8$ vanishes inside the interval. The squared norm
gives a nonnegative lower bound directly. Bounded evaluation recognizes
`u.projector().quadratic_form(a)` as the same squared overlap. With a rectangular
factor `B`, `(B @ B.H).quadratic_form(a)` uses the squared vector norm
`(B.H @ a).norm_sqr()`. The opposite orientation `B.H @ B` uses
`(B @ a).norm_sqr()`. A weighted sum of projectors
works in the same way, as in {doc}`polarized-photoproduction`.

When a squared overlap contains the same scalar factor $g$ in every term,
the interval evaluator also encloses $|g|^2 |\sum_j a_j|^2$. Conversely, it
can distribute an explicit squared scale into a weighted sum of squared
overlaps. It intersects the two bounds on each box. For example, a common
resonance can give a tighter bound outside the overlap, while multiplying a
complex phase into the coefficients can sharpen a cancellation inside.
The factor may vanish, since neither calculation divides by it.

For parameter
boxes, dataset results, and domain errors see {doc}`execution`.

### Verify square matrices

Use the same checks object at construction or on a matrix expression.

```python
checks = ld.MatrixChecks(psd=True, trace=1)
rho = ld.matrix([[0.5, 0], [0, 0.5]], verify=checks)
rho = (ld.eye(2) / 2).verify(checks)
```

The available checks are `hermitian`, `psd`, `pd`, `trace`, and `unitary`.
A Boolean flag requests a check when true. Positive definiteness implies
positive semidefiniteness, and both require a Hermitian matrix. A trace
target specifies exact equality. Apply checks to the final matrix after
scaling or editing its entries.

Bounded evaluation and certified generation require each property to hold
throughout the input box. `MatrixVerificationError` reports the property,
optional matrix name, optional dataset row, and whether the check was
`violated` or `inconclusive`. Point evaluation uses the ordinary numerical
expression. See {doc}`polarized-photoproduction` for a verified density matrix.

For a tensor-product matrix `A.kron(B)`, calling
`partial_trace((A.shape[0], B.shape[0]), axes=1)` traces out the second
subsystem. Pass a sequence of axes to trace out several subsystems. The
result keeps the remaining axes in their original order. Tracing out all
subsystems produces a 1-by-1 matrix.

Use integer indices and slices to select entries, rows, columns, or
submatrices. Integer indices remove an axis. Slices keep their axes,
including when they select zero entries. Negative indices, strides, and
`...` follow Python indexing conventions.

`set(index, value)` accepts the same indices and returns a new expression.
Use `numpy.s_` to write slices inside the method call. A scalar fills the
selected region, and array values must match its shape.

```python
import numpy as np

A = ld.zeros((3, 4))
A = A.set((0, 1), ld.Expr(4))
A = A.set(np.s_[1:3, :2], [[1, 2], [3, 4]])
A = A.set(np.s_[:, -1], 5)
corner = A[1:3, :2]

v = ld.zeros(4).set(np.s_[1:3], [2j, 3])
```

### Execution settings

Calls without a dataset use automatic CPU/JIT selection by default. Pass an
existing {py:class}`laddu.Execution` to choose the CPU interpreter or JIT and
supported precision and differentiation settings, for example:

```python
execution = ld.Execution("cpu", precision="f64", autodiff="forward")
value, gradient = model.value_and_gradient(execution=execution)
```

`autodiff` accepts `"auto"`, `"forward"`, or `"reverse"`; `precision` accepts
`"f32"` or `"f64"`. These control computation, while the result types remain
those in the table above. Explicit `"jit"` execution requires a build with JIT
support; inspect `ld.capabilities()["jit"]` when deciding whether to run a
JIT-specific check. Use `f64` and explicit numerical tolerances as a validation
baseline.

Explicit GPU execution is unsupported without a dataset and raises
`laddu.LadduError` instead of falling back to CPU. Constructing a GPU
`Execution` can itself fail when no adapter is available. Dataset execution
keeps its existing backend behavior. See {doc}`execution` for more on execution
configuration.

## Event values and parameters

```python
s = generation_channel.s("X")
mass = s.sqrt()

mass_0 = ld.parameter(
    "mass_0", initial=1.50, bounds=(1.35, 1.65), unit="GeV"
)
width_0 = ld.parameter(
    "width_0", initial=0.12, bounds=(0.01, 0.30), unit="GeV"
)
```

Event expressions vary by row. Parameters vary during fitting. Constants are
lifted into expressions automatically.

For a timelike state, use `s.sqrt()` to obtain a real mass for binning,
histograms, and `dataset.evaluate(..., real=True)`. The general
`generation_channel.mass("X")` uses the principal complex square root so it
can also represent spacelike four-momenta.

## Vectors, frames, and angular functions

Channel and vertex helpers preserve the topology used to define a frame:

```python
production = generation_channel.vertex("production")
decay = generation_channel.vertex("decay")

beam_axis = production.vec3("gamma")
helicity_axis = production.vec3("X")
normal = beam_axis.cross(helicity_axis)

theta = decay.theta("ks1", z_axis=helicity_axis)
phi = decay.phi("ks1", z_axis=helicity_axis, y_hint=normal)

angular = ld.WignerD(ld.J(2), ld.M(0), ld.M(0)).D(
    alpha=phi,
    beta=theta,
).conj()
```

{py:class}`laddu.Vec3` uses Euclidean operations. {py:class}`laddu.Vec4` uses
the $(+---)$ metric and positional order $(E,p_x,p_y,p_z)$:

```python
parent = ld.Vec4.event("ks1") + ld.Vec4.event("ks2")
daughter_in_parent_frame = ld.Vec4.event("ks1").boost(-parent.beta())
energy = daughter_in_parent_frame.e
momentum = daughter_in_parent_frame.momentum
```

`px`, `py`, and `pz` are properties on both vector types. `Expr.real` and
`Expr.imag` are also properties.

An edge's optional `p4` accepts either the legacy event-column name or an
already-built symbolic four-vector. Strings retain their event-column
semantics, while constants and expressions composed from event data use the
same `Vec4` vocabulary:

```python
target = ld.Vec4(0.938, 0.0, 0.0, 0.0)
beam = ld.Vec4.event("beam")
channel = ld.Channel(
    "fixed target",
    edges=[
        ld.Edge("beam", p4=beam),
        ld.Edge("target", p4=target),
        ld.Edge("total", p4=beam + target),
    ],
    vertices=[],
)
```

The expression is retained symbolically when the channel is prepared and in
channel JSON serialization; required event columns are therefore validated at
evaluation time through the normal dataset schema checks.

## Line shapes and coherent amplitudes

Built-in amplitude functions return complex expressions. For an $S$-wave
two-body resonance,

```python
m_k = ld.particles.K_SHORT.mass
line_shape = ld.relativistic_breit_wigner(
    s,
    mass=mass_0,
    width=width_0,
    mass1=m_k,
    mass2=m_k,
    l=0,
)

second_coupling = ld.cparameter(
    "second",
    coordinates="polar",
    initial=(0.3, 0.0),
    bounds=((0.0, 3.0), (-3.141592653589793, 3.141592653589793)),
    periodic=(False, True),
)

reference, second = ld.Tag("reference"), ld.Tag("second")
reference_wave = line_shape.tagged(reference)
second_wave = (second_coupling * angular).tagged(second)

amplitude = reference_wave + second_wave
intensity = amplitude.norm_sqr()
model = ld.Model(intensity)
```

`cparameter` builds a complex coupling from two real fit parameters. Its
default polar suffixes name them `second magnitude` and `second phase`; the
phase is periodic while the magnitude is not.

Amplitudes leading to the same observed quantum state add coherently before
`norm_sqr`. Orthogonal unobserved states contribute separate intensities that
are added incoherently.

Use `Expr.project` to get another expression or `Model.projection` to get
a compiled model. Both select amplitudes **before** squaring. The union
`reference | second` keeps the interference between the waves.

```python
selected_intensity = intensity.project(reference | second)
second_model = model.projection(second)
```

Each term inherits the tags of its enclosing expressions. If a wave
contains several resonances, tag each line shape and then the whole wave.
Use `wave & resonance` to keep one resonance in that wave or
`wave & ~resonance` to keep the rest. See {doc}`tag-projections`.

## Inspect a model before fitting

```python
parameters = model.default_parameters
values = model.evaluate(generated_mc, parameters=parameters, real=True)
```

Check that the intensity is finite and positive over a large generated sample,
that parameter names and bounds match the intended convention, and that tagged
projections behave as expected. The next chapter uses this model as a target
density for pseudo-data generation.
