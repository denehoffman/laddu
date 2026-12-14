# Choose a proposal for integration or rejection

You tune a generator until all the events have the same weight.
Will unweighting now accept every event? Try both operations on the
same two-body model, and inspect the ceiling that the generator proved.

```{figure} figures/proposal-efficiency.png
:alt: A mixed proposal has a flat weight tail and nearly uniform weights. The uniform proposal accepts the most events with the computed ceilings.

The left panel shows where proposals land. In the middle, read the
weight at a fraction of $0.01$ to find the threshold for the heaviest
one percent of the sample. The last panel compares three different
measures of efficiency.
```

Run `uv run python/examples/proposal_efficiency.py` from the repository root to
write `target/proposal-efficiency.png`.

## Choose where to draw events

Use an 8.5 GeV photon on a stationary proton to produce $\pi^0 p$.
Work in $u=-t\in[0.02,1.22]$ GeV$^2$. The vertex takes **signed**
limits on $t$, so the lower limit is `-1.22`. The helper `density`
returns a normalized density in $u$ for comparing proposals.

```{literalinclude} ../../python/examples/proposal_efficiency.py
:language: python
:start-at: import laddu
:end-before: def clean
```

The recoil proton gives $u=2m_p(E_{\rm recoil}-m_p)$. Write this
once as a laddu expression so the same event column can supply the
model and the plot.

```{literalinclude} ../../python/examples/proposal_efficiency.py
:language: python
:start-at: recoil = ld.Vec4
:end-at: choices =
:dedent: 4
```

Two-body phase space at fixed energy is uniform in $t$. For the toy
intensity $I(u)=e^{-5u}+0.035$, the matching proposal mixes an
exponential with a uniform component. Its uniform **probability** is
the fraction of the integral from the constant term, about 18.9%.
An exponential alone rarely proposes large $u$, where the constant
still contributes.

## Measure both efficiencies

For integration, summarize the weight spread by
$N_{\rm eff}/N=(\sum_i w_i)^2/(N\sum_i w_i^2)$.
This is a diagnostic of the weights. The variance of a particular
observable also depends on where that observable is large.

For rejection sampling with a valid upper bound $B$, the expected
acceptance is $\mathbb{E}_q[w]/B$. Compare a weighted estimate of this
quantity to the observed acceptance. Keep the same proof budget for
all three proposals.

```python
fig, ax = plt.subplots()
for label, slope, fraction in choices:
    source = generator(slope, fraction)
    sample, _ = source.weighted(50_000, model=model, seed=410)
    weights = sample.weights()
    effective = sample.stats().effective_entries / len(sample)
    ranked = np.sort(weights / weights.mean())[::-1]
    ax.loglog(np.arange(1, len(sample) + 1) / len(sample), ranked, label=label)

    events, report = source.unweighted(
        500, model=model, seed=83, proven_envelope=True,
        max_box_evaluations=2049, max_proposals=1_000_000,
    )
    ceiling = report.proven_weight_interval[1]
    print(label, effective, weights.mean() / ceiling, report.acceptance_rate)
ax.set(xlabel="Fraction ranked from heaviest", ylabel="Weight / mean weight")
ax.legend()
plt.show()
```

## Why the rankings change

For this example only, $I/q$ is a ratio of two linear functions
of $e^{-5u}$. Its derivative has a fixed sign or vanishes. Evaluating
both endpoints therefore gives its exact maximum, and
$\int I\,du\,/\,\max(I/q)$ gives the ideal acceptance.

| Proposal | Effective fraction | Ideal acceptance | Observed with proof |
| --- | ---: | ---: | ---: |
| Uniform | 42.8% | 19.73% | 16.66% |
| Exponential | 75.3% | 7.42% | 0.30% |
| Mixture | 100.0% | 100.00% | 3.86% |

The matched mixture has constant weights. In the proof the model
computes $u$ from a generated recoil, while the proposal uses the
transfer at the vertex. Bounding those expressions over a box can
lose their exact cancellation. A conservative ceiling still gives
valid rejection sampling, at the cost of more proposals.

**Try it.** Double the subdivision budget and record the ceiling,
proof time and `report.proposals`. Choose a proposal for the task
you actually plan to run. The largest weight in a finite sample
cannot establish a ceiling for future events. See {doc}`modeled-mc`
for more on the generation report.
