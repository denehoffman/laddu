# Grouped bootstrap replicas

By default, `Dataset.bootstrap` and `Likelihood.bootstrap_fit` preserve the
existing independent-row Poisson bootstrap. If several rows describe one
physical observation, configure exact integer grouping columns first:

```python
data = ld.Dataset.from_arrays(
    p4s=p4_columns,
    scalars=scalar_columns,
    columns=integer_columns,
    weights=signal_weights,
    bootstrap_groups=["run_number", "physical_event_number"],
)
likelihood = ld.Likelihood([
    ld.ExtendedNLL(model, data=data, accepted_mc=accepted_mc, name="s17")
])
ensemble = likelihood.bootstrap_fit(200, initial=central.values, seed=123)
```

To retain convergence information as well as the parameter draws, pass
`return_fits=True`:

```python
ensemble, fits = likelihood.bootstrap_fit(
    200, initial=central.values, seed=123, return_fits=True,
)
converged = [fit.converged for fit in fits]
```

The fit summaries follow the ensemble's draw order, including nonconverged
results. The default return value remains an `Ensemble`.

To see how repeated rows affect ordinary fit errors, measure
{doc}`interval coverage in simulated experiments <fit-coverage>`.

(paired-cuts)=
## How many events did a tighter cut remove?

Suppose a selection keeps 537 of 600 events. The change is 63 events.
How uncertain is that change? Most events contribute to **both** counts.
Give each of those events the same Poisson multiplier in both selections
and its contribution to the difference cancels exactly.

```{figure} figures/paired-cuts.png
:alt: Paired bootstrap yields cluster along a diagonal. Their difference has a standard deviation of 8.1 events, compared with 34.1 for independent resampling.

Each point represents one of 1,200 replicas. Independent resampling can even
produce a negative loss, where a subset appears larger than its parent.
```

The example uses a simulated absolute residual in units of detector
resolution. Two runs reuse the same event numbers, so we identify an
observation by both integers. Define the groups **before** filtering.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/paired_cuts.py
:language: python
:start-at: DRAWS =
:end-before: def style
```

Use the same sequence of seeds on both selections. The last line checks
every replica against a third calculation that counts the rejected events
directly.

```{literalinclude} ../../python/examples/paired_cuts.py
:language: python
:start-at: loose = observations()
:end-at: np.testing.assert_array_equal
:dedent: 4
```

Here each event has one row of unit weight and bootstrap variance one. The paired
difference has variance $600-537=63$. Resampling the two samples independently
gives variance $600+537=1137$. The observed standard deviations of 8.1
and 34.1 events are close to $\sqrt{63}$ and $\sqrt{1137}$.

We now have one pair of yields per replica, so the inputs to Matplotlib
are ordinary arrays. Use common bin edges to compare the widths.

```python
fig, (joint, loss) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
edges = np.histogram_bin_edges(np.r_[before - paired, before - independent], bins=50)
for label, after in [("Independent", independent), ("Paired", paired)]:
    joint.scatter(before, after, s=5, alpha=0.2)
    loss.hist(before - after, bins=edges, histtype="step", label=label)
joint.set(xlabel="Yield before cut", ylabel="Yield after cut")
loss.axvline(len(rejected), ls="--", color="gray")
loss.set(xlabel="Yield lost", ylabel="Replicas per bin")
loss.legend()
plt.show()
```

```sh
uv run python/examples/paired_cuts.py
```

Try changing `CUT`. As the selections become identical, the paired
difference approaches zero in every draw. For signed or repeated rows,
sum the weights within each physical observation before squaring its
contribution to the variance.

## Group identity and replay

Equal tuples share one Poisson multiplier, applied to the existing signed
weight. Integer columns retain their full precision, including uint64 values
above 2**53. Float expression scalars cannot serve as grouping columns. Use
identical columns and seeds to pair the same observations across selections
and models. An optional `bootstrap_namespace` separates independent samples that
reuse grouping identifiers. It is unnecessary when the grouping tuple already
identifies the observation globally, as run/event keys do in this example.
Grouped terms use the ensemble seed directly, independently of likelihood term
position. Ungrouped terms retain their established seed offsets.

The same keywords are accepted by `Dataset(source, ...)`, `Dataset.from_batches`,
`read_parquet` and `read_root`. Omit `bootstrap_groups` for the default row bootstrap;
a nonempty `bootstrap_namespace` requires explicit groups. Invalid grouping columns
are rejected during construction, before a replica is requested.

The version-one grouping hash uses length-framed UTF-8 namespace and ordered
column names, followed by exact integer values, and is deterministic across
row order, filters and batch boundaries. Group configuration changes only future
resampling. It leaves central weights and accepted/generated MC unchanged.

For a custom optimizer policy, `likelihood.bootstrap(seed=...)` returns a
prepared native replica. Fit it with the ordinary `fit` method and retain the
exact draw ID and failure status in the application ensemble. This does not
require writing replica event files. Grouped likelihood replicas discard
zero-weight observations before checking log intensities; the dataset replica
itself retains its original row layout and explicit zero weights. A change in
requested count describes a new ensemble; this API does not implement incremental
replica reuse.

Grouped draws are a different resampling identity from historical application
hash conventions and independent-row draws. Record the grouping convention,
columns, namespace and seed in application provenance before comparing ensembles.

When a fit artifact contains a native bootstrap ensemble, replay checks the
grouping, row order, event values and weights of the observed and accepted
samples before rebuilding replicas. A different batch size is fine. Grouped
multipliers are stable under reordering, but saved replay requires the
original row order. Older artifacts without the sample checksums can still
supply parameter values through `bind` and parameter draws through
`ensemble.to_ensemble()`.
