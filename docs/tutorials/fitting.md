# Fitting a model to unbinned event data

This example defines its model and datasets in place. The small arrays make the
workflow runnable; replace them with measured data and detector-selected MC
for an analysis.

## Build a likelihood

```python
import laddu as ld
import numpy as np

def events(masses):
    masses = np.asarray(masses, dtype=float)
    return ld.Dataset.from_arrays(
        p4s={}, scalars={"mass": masses}, weights=np.ones(len(masses))
    )

data = events([1.12, 1.24, 1.39, 1.53, 1.67, 1.83])
accepted_mc = events(np.linspace(1.05, 1.95, 20))
generated_mc = events(np.linspace(1.00, 2.00, 25))

mass = ld.scalar("mass")
x = mass - 1.5
linear = ld.parameter("linear", initial=0.2, bounds=(-2.0, 2.0))
curvature = ld.parameter("curvature", initial=0.1, bounds=(-2.0, 2.0))
reference_wave = (1.0 + linear * x).tagged("reference")
second_wave = (curvature * x * x).tagged("second")
model = ld.Model((reference_wave + second_wave).norm_sqr())

term = ld.NLL(model, data=data, accepted_mc=accepted_mc, name="signal")
likelihood = ld.Likelihood([term])
initial = likelihood.sample_parameters(seed=100)
value, gradient = likelihood.value_and_gradient(initial)
```

`NLL` fits the intensity's shape. It minimizes

$$
\mathcal F(\theta)
=2\left[-\sum_{i\in\mathrm{data}}w_i\log I(\Omega_i;\theta)
+D\log A(\theta)\right],
\qquad
D=\sum_i w_i,
\qquad
A(\theta)=\sum_{j\in\mathrm{accepted\ MC}}w_j I(\Omega_j;\theta).
$$

This is the $-2\ln\mathcal L$ convention. Its overall intensity scale cancels. `likelihood.parameter_names` defines the
order of `initial` and `gradient`. Check that the initial objective and every
gradient component are finite before fitting.

## Fit and project waves

```python
fit = likelihood.fit(
    initial=initial,
    terminators=[ld.ganesh.MaxSteps(500)],
)
print(fit.converged, fit.outcome, fit.terminal_message)
print(fit.named_parameters)
print(fit.aic, fit.bic)

projection = likelihood.projection(
    "signal", generated_mc=generated_mc, tags=["reference", "second"]
)
projection_weights = projection.weights(fit.values)
```

The two tagged waves interfere in this projection. `FitResult` exposes stable
fields such as `values`, `parameter_names`, `objective`, `converged`, and
`diagnostics`. `covariance` and `standard_errors` are available when the chosen
optimizer computed them. They include the factor of two appropriate to the
$-2\ln\mathcal L$ Hessian; the unchanged ganesh summary at
`raw` contains ganesh's inverse-Hessian covariance.

`aic` and `bic` use $Q_\mathrm{data} + 2k$ and $Q_\mathrm{data} + k\ln n$,
respectively. Here $Q_\mathrm{data}$ is the data likelihood in $-2\ln\mathcal L$
units at the fitted parameters, $k$ is the number of free parameters, and $n$
counts observed events and independent Gaussian measurements, including one
observation per bin in `GaussianNLL`. Each event row counts once even for
weighted fits. The scores exclude prior and regularization penalties, while
the fitted parameters still reflect them.
`fit.information_criteria` exposes `data_objective`, `n_free_parameters`,
`n_observations`, `aic`, and `bic` on one object. A saved fit artifact preserves
these inputs. The object is `None` when the inputs are unavailable. A fit to
zero observations can still supply the inputs for combining bins, with both
individual scores set to `None`. Compare scores from converged fits to the
same observations with the same weighting and likelihood convention.

### Choose algorithms and callbacks

`fit(config=None)` uses L-BFGS-B by default. Pass a point optimizer configuration
from `ld.ganesh`, or use `ld.BoundedFitConfig` to certify a likelihood over a
finite parameter box.

| Configuration | Algorithm |
| --- | --- |
| `LBFGSBConfig` | L-BFGS-B with native bounds |
| `ConjugateGradientConfig` | Nonlinear conjugate gradient |
| `TrustRegionConfig` | Trust region with a finite-difference Hessian |
| `AdamConfig` | Adam with full-data gradients |
| `NelderMeadConfig` | Nelder-Mead simplex |
| `CMAESConfig` | Covariance matrix adaptation evolution strategy |
| `DifferentialEvolutionConfig` | Differential evolution |
| `SimulatedAnnealingConfig` | Simulated annealing |
| `PSOConfig` | Particle swarm optimization |
| `ld.ganesh.ProjectedGradientConfig` | Projected gradient over declared parameter support |
| `ld.ganesh.LevenbergMarquardtConfig` | Levenberg–Marquardt with analytic residual Jacobians |
| `ld.BoundedFitConfig` | Certified global minimization over a finite box |

Algorithm settings pass through, including custom line searches, simplex
initialization, population sizes, and error estimation modes. `seed` controls
randomized minimizers. Levenberg–Marquardt returns a `LeastSquaresResult`.
Certified fits return a `BoundedFitResult`. The other optimizers return a `FitResult`.
`max_evaluations` caps likelihood calls during the run. Use `fit.stop_reason`
and `fit.completed_steps` to inspect termination. Rank-deficient fits can
still return fitted values, with unresolved directions in `raw`.

Use `fit(config=ld.ganesh.ProjectedGradientConfig())` for projected gradient. For
CMA-ES and differential evolution, `parallel=True` scores candidates concurrently
through ganesh's batch interface. `fit_restarts(..., parallel=True)` runs
independent L-BFGS-B fits with reproducible starts and returns them in restart
order. Parallel restarts accept `ganesh.MaxSteps` for termination.

### Fit Gaussian observations by least squares

`fit(config=ld.ganesh.LevenbergMarquardtConfig())` fits a local CPU likelihood whose terms
all supply residuals. Compatible terms include `GaussianNLL`, Gaussian constraints,
and ridge penalties.
For a measured value \(y_i\) with error \(\sigma_i\), the residual is
\(r_i(\theta)=(f_i(\theta)-y_i)/\sigma_i\). The algorithm linearizes the
residual vector using its Jacobian and solves a damped least-squares problem
for the next parameter step. Ordinary squared loss reports
\(\tfrac{1}{2}\sum_i r_i^2\), which has the same minimizer as the Gaussian
likelihood's \(-2\ln\mathcal L=\sum_i r_i^2\). The solver reports the final
residuals and Jacobian rank. Set `observation_weights` and `huber_delta` on
`LevenbergMarquardtConfig` to change the residual loss. The config also accepts
`initial_damping`, `gradient_tolerance`, `step_tolerance`, and `cost_tolerance`.
Use `max_evaluations` or a `ganesh.MaxSteps` terminator to limit the run.

The residual check names any incompatible term, including unbinned `NLL` and
`ExtendedNLL` terms. The default `fit()` supports likelihoods that combine these
terms with `GaussianNLL`.

### Override bounds for a fit

Pass a named box to `fit(bounds=...)`, `fit_restarts(bounds=...)`, or
`bootstrap_fit(bounds=...)`. Each supplied interval is enforced for that run
and must lie within the parameter's declared support. Omitted names keep their
declared bounds. A singleton interval fixes that free coordinate during the
fit. A supplied initial point must be inside the effective box. With no
initial point, the fitter chooses a feasible start. Call-level bounds use
external parameter coordinates and replace the optimizer's own bounds settings.

### Certify a bounded global fit

`fit(config=ld.BoundedFitConfig(...))` encloses the mathematical likelihood on a finite parameter box.
Every free parameter needs finite bounds within its declared support. A named
mapping can supply or tighten individual bounds while retaining the declared
limits for the remaining parameters. Periodic coordinates use the closure
of their canonical range.

```python
proof = likelihood.fit(
    initial={"linear": 0.0},
    bounds={"linear": (-0.5, 0.5)},
    config=ld.BoundedFitConfig(absolute_tolerance=1e-3, taylor_bounds=True),
    max_evaluations=20_000,
)
print(proof.minimum, proof.gap, proof.stop_reason)
print(proof.parameters, proof.sample_objective, proof.sample_gap)
```

An optional initial point is verified with a singleton enclosure and can improve
the initial upper bound. The search still covers the full box. Enable
`taylor_bounds` to use interval gradients and, on narrower boxes, interval
Hessians. The solver uses the bounds available on each box when a derivative
enclosure is inconclusive. Taylor bounds are off by default.

The global minimum interval and the objective interval at the best sampled
point can differ. Both use outward-rounded interval evaluation, including the
weighted observed-event sum and accepted-MC normalization. `gap` is the width
of the global minimum interval. `sample_gap` bounds how far the sampled point's
objective could be above that minimum. The search supports
`NLL`, `ExtendedNLL`, `GaussianNLL`, Gaussian constraints, ridge, and lasso on
local datasets. An inconclusive domain can leave the lower bound unbounded.
A budget stop returns the gap established so far, and a sample is available
once the search finds a finite singleton enclosure. In Rust, call
`laddu::fit::minimize_bounded` or `minimize_bounded_with_options` for an initial
point or Taylor bounds. You can also prepare the likelihood's interval evaluator
with `Likelihood::prepare_bounds` for use with ganesh directly.

The final result exposes `viable_boxes` in lower-bound order, including
boxes retained on a budget stop. These are regions the proof has yet to
exclude. Pass a box directly to a local fit to look for a better candidate.

```python
local_fits = [likelihood.fit(bounds=box) for box in proof.viable_boxes]
```

Resume from the original result to keep the search frontier and its lower
bounds. You can supply a polished point as the new initial candidate. The
first call of the resumed search verifies the point before using it to
update the upper bound.

```python
best = min(local_fits, key=lambda fit: fit.objective)
continued = likelihood.fit(
    initial=best.named_parameters,
    config=ld.BoundedFitConfig(resume=proof),
    max_evaluations=50_000,
)
```

Resume requires the same likelihood instance and the same search box. The
evaluation budget is additional, and the reported counters are cumulative.
The config inherits the previous tolerance and Taylor setting for any options
you leave unspecified. The default bounds come from the original search box.

If `fit(bounds=...)` is supplied, it takes precedence over the bounds in
`BoundedFitConfig`. `ld.ganesh.CertifiedConfig` is the portable ganesh
configuration for ordered boxes and downstream interval objectives.

### Run the certified amplitude example

Run this command from the laddu checkout with a Rust toolchain installed.

```sh
uv run python/examples/certified_amplitude_fit.py
```

The script declares its dependencies inline and builds laddu from this checkout.
It generates its own pseudo-data, compares L-BFGS-B restarts with a certified
bounded fit, and writes a mass spectrum, likelihood landscape, and JSON summary
under `target/python-certified-amplitude-fit`.

### Configure callbacks and parameter metadata

For point fits, every ganesh Python terminator is accepted with its matching algorithm. These include Adam's
EMA criterion, conjugate-gradient and trust-region gradient tolerances, all
L-BFGS-B and Nelder-Mead criteria, all nine CMA-ES criteria, and simulated
annealing's temperature criterion. `MaxSteps` works with every algorithm.
Incompatible callbacks raise `TypeError` before optimization starts.

Supplied terminators are appended in order to ganesh's defaults. To replace
those defaults, set `default_callbacks=False` and supply a stopping condition:

```python
fit = likelihood.fit(
    config=ld.ganesh.ConjugateGradientConfig(
        line_search=ld.ganesh.HagerZhangLineSearch()
    ),
    default_callbacks=False,
    terminators=[
        ld.ganesh.ConjugateGradientGTerminator(eps_abs=1e-6),
        ld.ganesh.MaxSteps(500),
    ],
)
```

Point optimizers that return `FitResult` accept `ProgressObserver`, `DebugObserver`,
and Python observers when run serially.
Certified fits stop by their evaluation budget and proof tolerance.
Python observers receive `(step, status)` and Python terminators have
the same arguments and return `True` to stop. Callback exceptions propagate
to the caller. `status` is ganesh's immutable `StatusSnapshot`.

By default, `laddu` installs likelihood parameter names, scaling, periodic
transforms, and bounds in the ganesh point optimizer configurations listed
above. Set `use_parameter_metadata=False` to use the supplied ganesh
configuration directly. Initial vectors still use the likelihood's
free-parameter order, and objective evaluations still enforce its parameter
contract. For example:

```python
fit = likelihood.fit(
    config=ld.ganesh.LBFGSBConfig(
        bounds=[(-1.0, 1.0), (-0.5, 0.5)], error_mode="skip"
    ),
    use_parameter_metadata=False,
    terminators=[ld.ganesh.MaxSteps(500)],
)
```

`fit_restarts` and `bootstrap_fit` accept the same configurations, observers,
and callback/metadata controls and forward them to every fit.

### Stochastic Adam and ensemble sampling

Set `batch_fraction` on `fit` to select stochastic Adam. Omitting `config`
in this mode uses Adam's defaults. The fit accepts Adam's terminators and
returns a `FitResult` with the full-data objective at the final parameters.

```python
stochastic = likelihood.fit(
    config=ld.ganesh.AdamConfig(alpha=0.01),
    batch_fraction=0.5,
    seed=123,
    terminators=[ld.ganesh.MaxSteps(500)],
)
```

Value and gradient requests share an event batch at each update. A gradient
consumes the cached evaluation so a subsequent update can sample a new batch
even when parameters do not move. Equal seeds reproduce the batch sequence;
`batch_fraction=1.0` uses full data.

`sample` accepts both `AIESInit`/`AIESConfig` and `ESSInit`/`ESSConfig`. The
initialization type selects the sampler, and omitting the config selects that
sampler's defaults. All move, tuning, and chain-storage options pass through.
Both accept `AutocorrelationTerminator`, `MaxSteps`, Python callbacks,
observers, and the callback/metadata controls:

```python
walkers = likelihood.walker_positions(fit.values, 8, seed=123)
chain = likelihood.sample(
    ld.ganesh.ESSInit(walkers),
    config=ld.ganesh.ESSConfig(
        chain_storage=ld.ganesh.ChainStorage.sampled(2)
    ),
    seed=123,
    terminators=[ld.ganesh.MaxSteps(100)],
)
```

Use `ld.ganesh.SamplingPlan(warmup=20, draws=100, stride=2)` in an AIES, ESS, or
HMC configuration to control retained draws separately from warmup. Pass
`parallel=True` to `sample` for parallel walker updates on local likelihoods.
Parallel walker updates accept `ganesh.MaxSteps` for termination.

A single initial point selects HMC. It uses the analytic likelihood gradient
with a fixed leapfrog step size and number of steps. Pass `ld.ganesh.HMCConfig` to
control the trajectory and retained draws.

```python
chain = likelihood.sample(
    fit.values,
    config=ld.ganesh.HMCConfig(
        step_size=0.1, leapfrog_steps=10,
        sampling_plan=ld.ganesh.SamplingPlan(warmup=20, draws=100),
    ),
    seed=123,
)
```

AIES and ESS apply the sampling transform's log absolute Jacobian. For a
custom transform, supply the target density in external coordinates and
provide the transform's Jacobian determinant. The upgraded sampler can produce
different seeded trajectories. Rust callers can use the ganesh algorithms and
run controls through `laddu::fit::ganesh`, including custom callbacks and
checkpointing.

To change parameter definitions, make a new model and rebuild the likelihood:

```python
fixed_model = model.with_parameters({
    "linear": ld.ParameterUpdate(fixed=0.2),
})
fixed_term = ld.NLL(
    fixed_model, data=data, accepted_mc=accepted_mc, name="signal"
)
fixed_likelihood = ld.Likelihood([fixed_term])
```

## Fit an absolute rate

A shape-only `NLL` cannot determine a cross section. Use `ExtendedNLL` when the
observed event count should constrain the fitted intensity scale:

```python
rate_scale = ld.parameter("rate_scale", initial=0.3, bounds=(0.01, None))
rate_model = ld.Model(rate_scale * (reference_wave + second_wave).norm_sqr())
rate_term = ld.ExtendedNLL(
    rate_model, data=data, accepted_mc=accepted_mc, name="signal"
)
rate_likelihood = ld.Likelihood([rate_term])
rate_fit = rate_likelihood.fit(
    initial=fit.named_parameters,
    terminators=[ld.ganesh.MaxSteps(500)],
)
luminosity = ld.Luminosity(25.0, ld.AreaUnit.PICOBARN)
section = rate_likelihood.cross_section(
    "signal", generated_mc, luminosity, rate_fit.values
)
print(section.total.central, section.rate_closure.accepted_residual)
```

`rate_scale` supplies the free overall intensity scale. The partial initial
mapping `fit.named_parameters` carries the shape fit into the extended fit;
`rate_scale` keeps its declared initial value.

`section.total` is the fitted generated-MC integral divided by `luminosity`.
The closure residual compares its accepted-MC integral with the observed yield.
See {doc}`cross-sections` for joint fits, periods, reaction channels, and
differential projections.

## Save and reuse a fit artifact

A `FitArtifact` stores results without event rows. Reconstruct the likelihood
and datasets, then bind the saved result before evaluating it:

```python
artifact = rate_fit.artifact()
artifact.save("rate-fit.laddu")

restored = ld.FitArtifact.load("rate-fit.laddu")
bound = restored.bind(rate_likelihood)
assert list(bound.values) == list(rate_fit.values)

restored_section = restored.cross_section(
    rate_likelihood,
    "signal",
    generated_mc=generated_mc,
    luminosity=luminosity,
)
```

Binding checks the likelihood structure and parameter names. The artifact can
also evaluate raw yields with `restored.yield_context(rate_likelihood,
"signal", generated_mc=generated_mc)`.

## Group fits in an analysis snapshot

An `AnalysisSnapshot` saves named fit artifacts together. An alias points to
the same artifact without duplicating it in the archive:

```python
snapshot = ld.AnalysisSnapshot()
snapshot.add_fit("fits/shape", fit.artifact())
snapshot.add_fit("fits/rate", artifact)
snapshot.alias_fit("fits/preferred", "fits/rate")
snapshot.save("analysis.laddu")

loaded = ld.AnalysisSnapshot.load("analysis.laddu")
saved_rate = loaded.fit("fits/preferred")
saved_values = saved_rate.bind(rate_likelihood).values
```

A snapshot stores fit results, not optimizer progress. You can start a **new**
fit from its saved parameter values:

```python
new_fit = rate_likelihood.fit(
    initial=saved_values,
    terminators=[ld.ganesh.MaxSteps(500)],
)
```

This restarts the optimizer at the saved point. It does not resume internal
optimizer state or recover an interrupted fit that never produced an artifact.

## Propagate statistical uncertainty

`bootstrap_fit` resamples observed events, refits each replica, and keeps the
parameter draws paired with their data replicas. For a short demonstration:

```python
bootstrap = rate_likelihood.bootstrap_fit(
    5,
    initial=rate_fit.values,
    seed=12345,
    terminators=[ld.ganesh.MaxSteps(500)],
)
artifact_with_draws = artifact.with_ensemble(bootstrap)
section_with_draws = rate_likelihood.cross_section(
    "signal", generated_mc, luminosity, rate_fit.values, ensemble=bootstrap
)
```

Use more replicas in an analysis. Check fit termination, parameter boundaries,
start-to-start stability, and bootstrap behavior before interpreting the
uncertainties.
