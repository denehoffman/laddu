# Sharing parameters across datasets

A simultaneous fit is a sum of named likelihood terms. Each term owns its
observed and accepted-MC datasets; models share a parameter when they declare
the same name with compatible bounds and metadata.

For independent datasets $d$,

$$
\mathcal F_\mathrm{joint}(\theta)
=\sum_d\mathcal F_d(\theta_d),
$$

where each $\theta_d$ contains shared and dataset-specific coordinates.

Try {doc}`beam-acceptance` to see how a plausible joint result can hide
disagreement between the individual fits. That example uses two normalized
terms. The extended fit below also estimates rates.

## One shape, several data-taking periods

Suppose two periods have different acceptance but share resonance parameters.
Start with the reference and second amplitudes for each period, as in
{doc}`expressions`. Label the same waves in both models and give the two
rate parameters distinct names.

```python
import laddu as ld

reference, second = ld.Tag("reference"), ld.Tag("second")

def shape(reference_wave, second_wave):
    return (reference_wave.tagged(reference) + second_wave.tagged(second)).norm_sqr()

shared_shape_a = shape(reference_a, second_a)
shared_shape_b = shape(reference_b, second_b)
scale_a = ld.parameter("period_a_scale", initial=1.0, bounds=(0.0, None))
scale_b = ld.parameter("period_b_scale", initial=1.0, bounds=(0.0, None))

model_a = ld.Model(scale_a * shared_shape_a)
model_b = ld.Model(scale_b * shared_shape_b)

term_a = ld.ExtendedNLL(
    model_a,
    data=data_a,
    accepted_mc=accepted_mc_a,
    name="period_a",
)
term_b = ld.ExtendedNLL(
    model_b,
    data=data_b,
    accepted_mc=accepted_mc_b,
    name="period_b",
)

joint = ld.Likelihood([term_a, term_b])
```

The expressions `shared_shape_a` and `shared_shape_b` may use different event
columns or frames. Parameters such as `mass_0` and `width_0` are shared because
their declarations use the same names and definitions.

Use `NLL` instead when each period contributes only shape information. Each
normalized term then uses its own observed weighted yield and accepted-MC
normalization.

## Relative exposure

If an extended fit has a known exposure ratio $r$, encode it in the MC weights
or in the model normalization:

```python
global_scale = ld.parameter("global_scale", initial=1.0, bounds=(0.0, None))

model_a = ld.Model(global_scale * shared_shape_a)
model_b = ld.Model(global_scale * exposure_ratio * shared_shape_b)
```

Changing the number of MC events must not change the represented integral.
When an unweighted sample represents a fixed phase-space volume or exposure,
its per-event MC weight scales inversely with the number generated.

## Fit and inspect named terms

```python
fit = joint.fit(
    initial=joint.sample_parameters(seed=12),
    terminators=[ld.ganesh.MaxSteps(1000)],
)

period_a_projection = joint.projection(
    "period_a",
    generated_mc=generated_mc_a,
    tags=reference | second,
)
period_a_weights = period_a_projection.weights(fit.values)
```

`"period_a"` selects the likelihood term. The {doc}`tag selection <tag-projections>`
then keeps both waves coherently, including the factor `scale_a` multiplying
their intensity. Each name in the selection must exist in that period's model.

Validate accepted-MC convergence separately for each term. Compare individual
and joint fits, and test whether shared parameters create tension between
datasets rather than assuming agreement by construction.
