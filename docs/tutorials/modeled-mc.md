# Generating model-weighted Monte Carlo

The generator from {doc}`generating-mc` can evaluate the model from
{doc}`expressions` on every proposal. This produces weighted integration data
or unweighted pseudo-data without changing the underlying phase-space
proposal.

## Weighted model events

Choose a parameter point by name:

```python
truth = {
    "mass_0": 1.50,
    "width_0": 0.12,
    "second magnitude": 0.7,
    "second phase": 0.9,
}

weighted_model_mc, report = generator.weighted(
    100_000,
    model=model,
    parameters=truth,
    seed=20,
)
```

Each event retains the target-to-proposal weight. Weighted samples are usually
the most efficient choice for integration and projection.

## Unweighted pseudo-data

For target-to-proposal weight $w(\Omega)$ and envelope
$W\geq\sup_\Omega w(\Omega)$, accept a proposal with

$$
P_\mathrm{accept}(\Omega)=\frac{w(\Omega)}{W}.
$$

```python
pseudo_data, report = generator.unweighted(
    10_000,
    model,
    parameters=truth,
    seed=21,
    pilot_proposals=50_000,
    safety_factor=2.0,
    grow_envelope=True,
    max_proposals=50_000_000,
)
```

A pilot estimates the ceiling from sampled events. With `grow_envelope=True`,
the sampler can increase the ceiling and thin earlier acceptances when it
encounters a larger weight.

## Certify the rejection ceiling

For a proof over the generator's full proposal domain, fix the model parameters
and call `model_envelope`. For example, take an intensity that varies with the
squared invariant mass of the generated resonance from {doc}`generating-mc`.

```python
s_x = generation_channel.s("X")
slope = ld.parameter("slope", initial=0.25)
mass_model = ld.Model((1.0 + slope * s_x).norm_sqr())
point = {"slope": 0.25}

budget = 2_049
envelope = generator.model_envelope(mass_model, parameters=point, max_box_evaluations=budget)
events, report = generator.unweighted(
    16, model=mass_model, parameters=point, proven_envelope=True,
    max_box_evaluations=budget, max_proposals=100_000, seed=18,
)
assert report.envelope == envelope.maximum_weight
assert report.proven_box_evaluations == envelope.box_evaluations <= budget
```

On each proposal box the proof encloses the generated inputs, the proposal
correction, and the intensity. Their product gives the weight interval.
`maximum_weight` is a certified upper bound and can exceed the true maximum.
The separate `model_envelope` call lets you inspect the bound before sampling.
`unweighted(proven_envelope=True)` performs its own proof and compares the
interval weight with a threshold built from random bits. It reports an error
if it cannot establish nonnegative weights and a finite positive ceiling, or
if a particular acceptance comparison remains unresolved.

The default proof budget is 2,049 box evaluations. The model search counts the
root and both trial children of each coordinate it considers. It keeps the split
with the smallest worst-child upper bound. The budget also applies to
`phase_space_envelope`, where singleton midpoint evaluations count toward the
limit. A finite ceiling covers the full proposal domain at any budget.

For a two-body production and decay chain, the model proof can subdivide the
production transfer, production azimuth, decay polar cosine and decay azimuth
alongside any generated masses and scalar inputs. The transfer coordinate is a
fraction of the allowed physical transfer range at the masses in that box.
Both azimuths are fractions of a full turn in the corresponding proposal frame.

For two-body scattering, the proof bounds the sum of all transfer-density
components on each box, with their configured weights and clipped
normalizations. A pure exponential or pole proposal can certify without a
uniform component. A histogram gap contributes zero for that component. The
proof can discard a transfer box when the entire mixture has zero density
there. A box whose density may be positive but has no verified positive floor
can require further subdivision.

For a generated edge, the proof can carry its sampled mass range into its
invariant mass, including the on-shell
validation tolerance and floating-point rounding. In a K-matrix model, pass
the same pole masses, couplings, and barriers to `ld.k_matrix` and
`ld.p_vector`, then pass both results to `ld.f_vector`. Each builder accepts
its own optional background. The pole-space solve can certify an interval
crossing a bare pole when it verifies the coupled system there. For the angular
and polarization factors of such a model see {doc}`polarized-photoproduction`.

## Generated, accepted, and observed samples

Keep these roles distinct:

- `generated_mc` represents the thrown phase space before detector acceptance;
- `accepted_mc` is generated MC after detector simulation and the same selection applied to data;
- `data` is the observed sample being fitted.

The accepted sample normalizes the likelihood. The generated sample is used
for acceptance corrections, model projections, and cross sections. Different
sample sizes change Monte Carlo precision, not the physical normalization
represented by their weights.
