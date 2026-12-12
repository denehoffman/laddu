# Execution backends, memory, and MPI

Every earlier tutorial can use `laddu`'s default execution. Introduce an explicit
{py:class}`laddu.Execution` only when changing performance, precision, memory,
or distribution. The physics model and likelihood API remain unchanged.

## Local backends

```python
automatic = ld.Execution("auto")
cpu = ld.Execution("cpu", threads=8, precision="f64")
jit = ld.Execution("jit", threads=8, precision="f64")
gpu = ld.Execution("gpu", device=0, precision="f32")
```

- `auto` chooses a local strategy and may compile when profitable.
- `cpu` uses the interpreter and avoids compilation startup cost.
- `jit` forces native CPU kernel compilation.
- `gpu` compiles a WGPU compute kernel.

Pass one execution object when constructing the likelihood; the prepared
objective then reuses it throughout optimization and sampling:

```python
likelihood = ld.Likelihood(
    [ld.NLL(model, data=data, accepted_mc=accepted_mc, name="signal")],
    execution=jit,
)
```

Use `f64` as the numerical validation baseline. Before adopting `f32`, compare
objective values, gradients, fitted parameters, and projections on the real
analysis workload.

## Interval model bounds

Use `Model.evaluate_bounded` to enclose the mathematical source expression over
a box of free parameters. The model builds its interval evaluator on first use
and reuses it across calls.

```python
scale = ld.parameter("scale", bounds=(1.0, 2.0), initial=1.5)
model = ld.Model(scale * ld.scalar("x"))
# Use the declared scale bounds and evaluate over one box of event inputs.
event = {"scalars": {"x": (3.0, 4.0)}}
lo, hi = model.evaluate_bounded(event_bounds=event, real=True)
# (lo, hi) == (3.0, 8.0)

# Select a different scale interval for this call.
lo, hi = model.evaluate_bounded(parameters={"scale": (2.0, 3.0)}, event_bounds=event, real=True)
# (lo, hi) == (6.0, 12.0)
```

Pass `parameters` by free-parameter name or in `model.parameter_names` order.
A number specifies a singleton. A pair replaces the model's interval for that
call, and `None` leaves an endpoint unbounded. Omitted parameters use their
declared bounds and are unbounded wherever no limit was declared. Fixed
parameters use their declared values. Periodic parameters default to the
closed canonical range. To evaluate a wrapped interval, split at the periodic
seam and enclose each part.

An event box can also contain four-momentum components, for example
`{"p4": {"beam": {"e": (4.0, 5.0), "pz": (4.0, 5.0)}}}`. Supply the
components the model reads. To vary parameters over a box for fixed events,
pass a local dataset in place of `event_bounds`. Without a dataset,
`real=True` returns `(lo, hi)` for the real part and the default returns
`((re_lo, re_hi), (im_lo, im_hi))`. With a dataset, real results have shape `(n_events, 2)`. Complex results
have shape `(n_events, 2, 2)` with real bounds followed by imaginary bounds.

The bounds are outward-rounded. Repeated inputs and correlations can widen
them, and subdivision can improve the enclosure. `IntervalDomainError` means
an operation could not be verified over the entire box, for example when a
denominator may vanish or a matrix solve could not be certified. These bounds
cover the source expression after domain-preserving CAS rewrites, using
the real domains for `sqrt` and `log`. Use `csqrt` and `clog` for principal
complex branches. A negative real input then takes its value on the upper rim
of the cut. A box spanning both sides must enclose values on both sides.
Equivalent expressions can give different enclosure widths.

When the model selects a single solve component and the matrix is independent
of the free parameters, the evaluator can reuse a verified inverse row for
matching matrix enclosures. A row that cannot be verified goes through the
general verified solve.

## Memory planning

Memory budgets accept byte counts, strings, or percentages:

```python
execution = ld.Execution(
    "gpu",
    device=0,
    precision="f32",
    memory=ld.MemoryPlan(
        host="2 GiB",
        device="70% available",
    ),
)
```

Dataset readers and generators also accept memory budgets. Automatic planning
uses smaller chunks when the complete working set does not fit. Inspect
`execution.memory_decisions()` and `execution.memory_report()` after preparing
representative work when diagnosing capacity or chunking.

## Automatic differentiation

```python
forward = ld.Execution("jit", precision="f64", autodiff="forward")
reverse = ld.Execution("gpu", precision="f32", autodiff="reverse")
```

Forward mode carries parameter derivatives with intermediate values; reverse
mode records dependencies from the scalar objective. Parameter count is a
useful first guide, but benchmark complete objective-and-gradient evaluations
after compilation rather than isolated toy expressions.

## Distributed execution with MPI

The MPI distribution exposes the same `import laddu as ld` interface. Every
rank constructs the same model and enters collective operations in the same
order; event traversal and reductions are distributed.

```bash
uv add "laddu[mpi]"
mpiexec -n 4 python analysis.py
```

```python
distributed = ld.Execution(
    "jit",
    precision="f64",
    mpi=True,
    partitioning="file_groups",
)

likelihood = ld.Likelihood(
    [ld.NLL(model, data=data, accepted_mc=accepted_mc, name="signal")],
    execution=distributed,
)

fit = likelihood.fit(
    terminators=[ld.ganesh.MaxSteps(500)],
)
```

Partitioning policies match common storage layouts:

- `contiguous` assigns contiguous global event ranges;
- `file_groups` assigns source fragments and suits many similarly sized files;
- `rows` distributes strided rows when a few files are badly imbalanced.

For GPU clusters, one local MPI rank per GPU is a common layout. Map each rank
to its local device rather than allowing every rank to choose adapter zero.
Validate a small distributed `f64` run against the local result, then check
rank-count invariance and file coverage. Reduction order can change final bits
without changing the statistical result.
