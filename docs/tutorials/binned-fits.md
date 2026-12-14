# Fitting models across bins of event data

For a runnable example, {doc}`phase-motion` fits one complex wave in
each mass interval and plots the trajectory with covariance ellipses.
Here we extend that idea to a joint fit with separate parameters in
each bin. Each likelihood term still evaluates individual events.

For measured bin contents with error bars, use a
[Gaussian likelihood over bins](likelihoods.md#combine-event-data-and-bins-with-error-bars).

A mass-independent analysis is a common example. With angular basis functions
$\psi_a(\Omega)$,

$$
I_b(\Omega)=\left|\psi_0(\Omega)
+\sum_{a>0}c_{ab}\psi_a(\Omega)\right|^2,
\qquad c_{ab}=r_{ab}e^{i\phi_{ab}},
$$

and each mass interval $b$ has its own complex coefficients.

## Partition observed and normalization data

```python
mass = generation_channel.s("X").sqrt()
mass_edges = np.linspace(1.0, 2.0, 31, dtype=np.float32)
binning = ld.Bin(mass_edges)

data_bins = data.bin_by(mass, bins=binning)
accepted_bins = accepted_mc.bin_by(mass, bins=binning)
```

Both results contain every interval in order. Decide how to handle empty or
low-statistics bins before looking for structures.

## Construct one event likelihood per interval

Assume `s_wave` and `d_wave` are angular expressions without a mass-dependent
line shape:

```python
terms = []

for observed, normalization in zip(data_bins, accepted_bins, strict=True):
    if len(observed.dataset) == 0 or len(normalization.dataset) == 0:
        continue

    prefix = f"bin_{observed.index:02d}"
    coupling = ld.cparameter(
        f"{prefix}_d",
        coordinates="polar",
        initial=(0.2, 0.0),
        bounds=((0.0, 5.0), (-3.141592653589793, 3.141592653589793)),
        periodic=(False, True),
    )

    amplitude = s_wave + coupling * d_wave
    bin_model = ld.Model(amplitude.norm_sqr())
    terms.append(
        ld.NLL(
            bin_model,
            data=observed.dataset,
            accepted_mc=normalization.dataset,
            name=prefix,
        )
    )

likelihood = ld.Likelihood(terms)
fit = likelihood.fit(
    initial=likelihood.sample_parameters(seed=9),
    terminators=[ld.ganesh.MaxSteps(1000)],
)
```

Unique parameter names make this one block-diagonal optimization problem.
Fitting bins separately is also reasonable when failure isolation or workflow
parallelism matters.

Report each interval's edges, event and effective accepted-MC statistics,
fitted complex coefficients, uncertainty, fit status, and phase convention.
Do not draw a smooth resonance curve through the points as though a resonance
line shape had been fitted.

## Combine information criteria from separate fits

For disjoint observations with independent fitted parameters, add the
`InformationCriteria` objects from the bin fits. This sums the data objectives,
free-parameter counts, and observation counts before calculating the scores.

```python
combined = ld.InformationCriteria(0.0, 0, 0)
for bin_fit in bin_fits:
    criteria = bin_fit.information_criteria
    if criteria is None:
        raise ValueError("A bin fit is missing information criteria inputs")
    combined += criteria

print(combined.data_objective, combined.n_free_parameters, combined.n_observations)
print(combined.aic, combined.bic)
```

With disjoint parameters, AIC is additive. The combined BIC uses the log of the
total observation count for every free parameter. Summing the individual BIC
values would apply each bin's count to its own parameters. For models with
shared parameters or a common auxiliary measurement, use a joint likelihood
that includes each measurement once.

In Rust, combine `fit.information_criteria()` values with `+` or collect them
with `Iterator::sum::<InformationCriteria>()`.
