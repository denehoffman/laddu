# Generating model-independent Monte Carlo

Phase-space Monte Carlo provides integration events before a physical intensity
is chosen. Generation requires the reaction topology from
{doc}`quantum-numbers` plus proposal distributions for initial momenta,
intermediate masses, and vertices.

For a shorter example that starts with a parent at rest, see
{doc}`dalitz-plot`. Here we include the production step so that we can
reuse the generated events for {doc}`polarized-photoproduction`.

## Add generation proposals

For $\gamma p\to Xp$, $X\to K_S^0K_S^0$, the proposal may sample the photon
energy, the intermediate mass, a forward-peaked production transfer, and an
isotropic decay.

The lower mass bound of 1.0 GeV stays above the two-$K_S^0$ threshold.

```python
import laddu as ld

generation_channel = ld.Channel(
    "gamma p -> K_S K_S p",
    edges=[
        ld.Edge(
            "gamma",
            p4="gamma",
            particle=ld.particles.PHOTON,
            output=True,
            initial_momentum=ld.InitialMomentum.uniform_energy(
                low=8.0,
                high=9.0,
                direction=[0.0, 0.0, 1.0],
            ),
        ),
        ld.Edge(
            "target",
            p4="target",
            particle=ld.particles.PROTON,
            output=True,
            initial_momentum=ld.InitialMomentum.momentum([0.0, 0.0, 0.0]),
        ),
        ld.Edge("X", p4="X", output=True, mass_proposal=ld.MassProposal(1.0, high=2.0)),
        ld.Edge(
            "recoil", p4="recoil", particle=ld.particles.PROTON, output=True
        ),
        ld.Edge("ks1", p4="ks1", particle=ld.particles.K_SHORT, output=True),
        ld.Edge("ks2", p4="ks2", particle=ld.particles.K_SHORT, output=True),
    ],
    vertices=[
        ld.Vertex(
            "production",
            incoming=["gamma", "target"],
            outgoing=["X", "recoil"],
            generation=ld.VertexProposal.t_exchange(
                incoming="gamma",
                outgoing="X",
                slope=4.0,
                uniform_fraction=0.2,
            ),
        ),
        ld.Vertex(
            "decay",
            incoming=["X"],
            outgoing=["ks1", "ks2"],
            generation=ld.VertexProposal.isotropic(),
        ),
    ],
)

generation_channel.validate_generation()
generator = ld.Generator(generation_channel)
```

The generated `X` four-momentum is also an output column. This lets a model
that reads `generation_channel.s("X")` use the sampled mass range directly
during envelope certification.

The proposal density $q(\Omega)$ must cover every region where a later model
can be nonzero. It need not resemble the physical distribution. A uniform
mixture in an otherwise forward-peaked proposal protects low-probability
regions from receiving no samples.

In {doc}`proposal-efficiency` you can change the mixture and measure
both the effective sample size and the number of proposals needed
to generate 500 unweighted events.

## Unweighted phase space with a certified envelope

Use `generator.unweighted` with no intensity model to sample phase
space. The generator first draws from the proposal and then uses
rejection sampling to remove its bias. Request a proof of the maximum
event weight with `proven_envelope=True`.

```python
certificate = generator.phase_space_envelope()
unweighted_mc, unweighted_report = generator.unweighted(
    1_000,
    proven_envelope=True,
    seed=18,
    max_proposals=100_000,
)

assert unweighted_report.proven_weight_interval == certificate.weight_interval
assert unweighted_report.maximum_weight <= certificate.maximum_weight
```

`certificate.maximum_weight` bounds every phase-space proposal weight for
this generator, so a completed run cannot violate its rejection envelope.
The separate `phase_space_envelope()` call is for inspecting the certificate;
`unweighted(proven_envelope=True)` performs the proof itself.
The returned events have unit weights. The certificate also reports the
continuous dimensions, piecewise regions, and subdivisions used in the proof;
the generation report records the same bound and the largest weight actually
seen. If `laddu` cannot establish a finite bound for the configured proposal,
the call fails instead of using a guessed maximum.

To include a physical intensity in the weight, follow the model-envelope
example in {doc}`modeled-mc`.

## Add generated event indices

Both `weighted` and `unweighted` can attach an exact unsigned output index:

```python
indexed_mc, report = generator.weighted(
    1_000, seed=18, index_column="event_id", index_dtype="u64", index_start=10_000
)
ids = indexed_mc.column("event_id")  # 10_000, 10_001, ..., 10_999
```

The default dtype is `uint64` and default start is zero. Other unsigned widths
and the dtype descriptors described in {doc}`data-io` are accepted. The full
index range is checked before generation; signed types, negative starts,
colliding names, and overflow fail. A nonzero start requires a column name.
Indices follow final output order after rejection and final envelope thinning.
Changing the start or adding an index leaves RNG, momenta, and weights unchanged.
Later views retain surviving stored values. Choose offsets yourself when calls
must have distinct ranges; independent calls may reuse IDs. Rust generation
configurations expose the same option as `index: Option<GeneratedIndex>`;
configurations are cloned when reused.

With envelope growth, `laddu` retains accepted events for possible rethinning
and assigns indices from a counter when it emits the final rows. Sampling and
final output are planned as separate memory phases: the index column is charged
when allocated, preserving proposal capacity and seeded sampling groups. Final
output batches may be smaller to fit the integer payload within the budget.

## Sample generated scalars

Named scalar sources are sampled alongside the event four-momenta. They can
represent auxiliary quantities such as beam polarization and are available to
models through ordinary scalar expressions:

```python
generator = ld.Generator(
    generation_channel,
    scalars={
        "pol_magnitude": ld.ScalarSource.uniform(0.2, 0.3),
        "pol_angle": ld.ScalarSource.fixed(0.0),
    },
)

pol_magnitude = ld.scalar("pol_magnitude")
pol_angle = ld.scalar("pol_angle")
```

`ScalarSource.histogram(histogram)` supplies a piecewise-constant alternative.
The same sources serialize to tagged JSON and expose JSON Schema metadata for
downstream pipeline configuration formats.

## Produce weighted phase space

Without a model, `weighted` returns the phase-space/proposal weights required
for Monte Carlo integration:

```python
generated_mc, report = generator.weighted(
    200_000,
    seed=17,
)

generated_mc.write_to(ld.ParquetSink("generated.parquet"))
```

Generation is reproducible for fixed inputs and seed. Event chunking and memory
budgets are execution details deferred to {doc}`execution`.

## Validate before modeling

Evaluate the invariants that will enter the model and check their support:

```python
mass_x = generation_channel.s("X").sqrt()

mass_values = generated_mc.evaluate(mass_x, real=True)
```

To see what the generator weights correct, fill the same observable twice.
The raw histogram counts proposals, and the weighted one estimates the
phase-space distribution. Divide each by its total weight to
compare the fractions in equal-width bins.

```python
import matplotlib.pyplot as plt
import numpy as np

edges = np.linspace(1.0, 2.0, 31)
fig, ax = plt.subplots()
for weighted, label in [(False, "Proposals"), (True, "Phase space")]:
    h = generated_mc.histogram(mass_x, bin_edges=edges, event_weights=weighted)
    ax.stairs(np.asarray(h.counts) / sum(h.counts), edges, label=label)
ax.set(xlabel="Pair mass (GeV)", ylabel="Fraction per bin")
ax.legend()
plt.show()
```

Verify thresholds, four-momentum conservation, finite weights, coverage near
analysis boundaries, and adequate effective sample size. A physical model can
reweight a sound proposal; it cannot repair missing phase space.
