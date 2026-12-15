# Project a resonance within a wave

Suppose two D waves both contain the same two resonances. You want the
intensity of one resonance in one wave, its intensity across both waves,
and the interference between the two waves for that resonance. Attach a
{py:class}`laddu.Tag` to each wave and each line shape. The Python blocks
below run in order, from one event through a small fit.

## Start with one event

The four amplitudes below are simple numbers so you can check the result
by hand. In a fit, replace `2` and `3` with the complex production
couplings times the angular terms, and replace `1j` and `2` with line
shapes evaluated at the event mass.

```python
import laddu as ld

d0 = ld.Tag("D+0+")
d2 = ld.Tag("D+2+")
f = ld.Tag("f2(1270)")
g = ld.Tag("f2(1525)")

dynamics = ld.Expr(1j).tagged(f) + ld.Expr(2).tagged(g)
amplitude = (2 * dynamics).tagged(d0) + (3 * dynamics).tagged(d2)
model = ld.Model(amplitude.norm_sqr())

assert model.evaluate() == 125
assert model.projection(d2 & f).evaluate() == 9
assert model.projection(f).evaluate() == 25
assert model.projection(d2).evaluate() == 45
```

Tagging a sum gives each term the tag. Reusing `dynamics` in a second
wave keeps the two occurrences distinct. Here is the complete amplitude
before squaring.

| Wave | `f` | `g` |
| --- | ---: | ---: |
| `d0` | $2i$ | $4$ |
| `d2` | $3i$ | $6$ |

Combining tags creates a {py:class}`laddu.TagSelection`. Read `&` as
“both”, `|` as “either or both” and `~` as “without”.
Use parentheses when mixing operators. Python's `and`, `or` and `not`
try to evaluate a truth value immediately and raise `TypeError` on tags.

| Selection | Amplitude kept | Intensity |
| --- | --- | ---: |
| `d2 & f` | $3i$ | 9 |
| `f` | $2i + 3i$ | 25 |
| `d2` | $3i + 6$ | 45 |
| `d2 & ~f` | $6$ | 36 |
| `d2 \| f` | $2i + 3i + 6$ | 61 |
| `(d0 & f) \| (d2 & g)` | $2i + 6$ | 40 |
| `~d2` | $2i + 4$ | 20 |
| `d0 & d2` | $0$ | 0 |

Pass a single tag, a Boolean selection or a list of **strings** to a
projection. A list means **union**. The overlap contributes once.
Use `&` to select a single cell. A symbol like `"+"` in a name is literal.

```python
assert model.projection([d2.name, f.name]).evaluate() == 61
assert model.projection(d2 | f).evaluate() == 61
assert model.projection((d0 & f) | (d2 & g)).evaluate() == 40
assert model.projection(d2).projection(f).evaluate() == 9
```

## Preserve the interference you intend

Each `norm_sqr()` first selects and sums its amplitudes, then squares
the magnitude. For `f` the intensities in the two waves are 4 and 9.
Their coherent intensity is 25, including 12 from interference.
Use the same fitted parameters and event sample for all three projections.

```python
both = model.projection(f).evaluate()
first = model.projection(d0 & f).evaluate()
second = model.projection(d2 & f).evaluate()
assert both - first - second == 12
```

Separate squared amplitudes stay incoherent. Adding their projections
cannot introduce interference between them. A negative signed
interference contribution is possible even though each squared
amplitude is nonnegative.

For a weighted intensity, each weight multiplies the coherent intensity
of the amplitudes selected for that weight. Swapping the factors gives
the same answer. If both factors are coherent intensities, the selection
must factor into one selection per intensity. A query that would split
either coherent sum into separate intensities raises `LadduError`.

## What carries a tag?

- A tag on a parent applies to all contributions under it. An inner tag
  also matches across every parent that uses that term.
- Addition and subtraction keep alternatives separate and preserve signs.
  Products combine the labels of their factors. An untagged factor such
  as efficiency, a coupling or an angular function stays with its term.
- A standalone untagged summand matches `~f` and fails `f`. Tag an
  entire wave to include its untagged background when selecting that wave.
- Multiple labels on one term all apply. Repeating a label or matching
  both sides of a union counts a contribution once. Writing `a + a`
  still contributes two amplitudes.
- Names are case sensitive. An unknown name, even under `~`, is an error.
  A selection of known names with no matching term gives zero. An empty
  list selects nothing. A second projection can only narrow the first.
  JSON round trips preserve this distinction.

For example, the untagged `3` below belongs to the wave but lies outside
the resonance. The common factor of `2` multiplies either selection.

```python
with_background = (2 * (ld.Expr(1j).tagged(f) + 3)).tagged(d2)
wave_model = ld.Model(with_background.norm_sqr())
assert wave_model.projection(d2 & f).evaluate() == 4
assert wave_model.projection(d2 & ~f).evaluate() == 36
```

Return to the two waves that share the same line shapes. You can write
their amplitude as a product of sums.
Each product carries both a wave and a resonance label. The diagonal
query selects exactly two products.

```python
waves = ld.Expr(2).tagged(d0) + ld.Expr(3).tagged(d2)
factored = waves * dynamics
diagonal = (d0 & f) | (d2 & g)
selected = factored.project(diagonal)
assert ld.Model(selected).evaluate() == 6 + 2j
assert ld.Model(factored.norm_sqr()).projection(diagonal).evaluate() == 40
```

## Where to put the boundary

Use `.tagged(f)` on a complete line shape. A projection that would
separate terms inside a nonlinear operation, such as `exp(a + b)`,
`log(a + b)` or `(a + b) ** 2`, raises `LadduError`. Use `norm_sqr()`
to express a coherent intensity. A denominator is shared by all numerator
terms. Keep the denominator intact and label the numerator contributions
or the full quotient.

The same rule applies to a linear solve. Project terms in the source
vector and keep the system matrix fixed. For a coupled-channel
`f_vector`, tag the production coefficients or P-vector before building
the F-vector, then project the resulting expression. A tag on the
K-matrix is rejected. See {ref}`how to keep rescattering fixed <production-tags>`.

## Reuse a selection after fitting

Use `expr.project(query)` for a symbolic expression and
`model.projection(query)` for a compiled model. A standalone projection
can have fewer parameters. The likelihood methods accept the full fitted
parameter vector and handle the mapping.

For a small counting experiment, keep the amplitudes above constant in
two bins of $x$. Give each bin half the generated weight and assume
perfect acceptance. Dividing by the full intensity of 125 makes `rate`
the expected event count. Fit it to four events.

```python
data = ld.Dataset.from_arrays(scalars={"x": [0.1, 0.4, 0.6, 0.9]})
generated = ld.Dataset.from_arrays(scalars={"x": [0.25, 0.75]}, weights=[0.5, 0.5])
axis = ld.Axis(ld.scalar("x"), edges=[0.0, 0.5, 1.0])
rate = ld.parameter("rate", initial=3.0, bounds=(0.01, None))
rate_model = ld.Model(rate * amplitude.norm_sqr() / 125)
term = ld.ExtendedNLL(rate_model, data=data, accepted_mc=generated, name="signal")
likelihood = ld.Likelihood([term])
fit = likelihood.fit()
assert fit.converged
```

The `d2 & f` component has intensity 9, so its fitted yield is
$4 \times 9/125 = 0.288$. Check the same selection three ways.

```python
import numpy as np

query = d2 & f
events = likelihood.projection("signal", generated_mc=generated, tags=query)
weights = events.weights(fit.values)
integrals = likelihood.intensity_integrals("signal", generated_mc=generated, tags=query)
np.testing.assert_allclose(sum(weights), 0.288, rtol=1e-5)
np.testing.assert_allclose(integrals.generated_integral(fit.values), sum(weights))

components = {"1270 in D2": query, "1270 in both waves": f, "rest of D2": d2 & ~f}
yields = likelihood.yield_context("signal", generated_mc=generated, parameters=fit.values)
spectrum = yields.projection(axis, components=components)
signal = spectrum.components["1270 in D2"]
np.testing.assert_allclose(signal.generated, weights)
```

Here each bin contains one generated row. With more rows, compare the
binned yields with the **sum** of the weights in each bin. Pass the same
`components` to `yields.projection_set({"x": axis}, components=components)`
or to `CrossSection.project` in {doc}`cross-sections`. Each output needs
a nonempty name and a selection that references at least one tag.

The dictionary keys label the outputs. Two components can mention the same
tags and select different terms. On a yield component, `.tags` lists the
names, including exclusions. Use `.selection` to recover the complete
predicate or save it as JSON.

```python
rest = spectrum.components["rest of D2"]
assert signal.tags == rest.tags == query.names
assert signal.selection == query
assert rest.selection == (d2 & ~f)
assert ld.TagSelection.from_json(query.to_json()) == query
```

## Migrating existing projections

You can keep `.tagged("D+2+")` and `.projection(["D+2+"])`. Labels match
by name, so `ld.Tag("D+2+")` also selects that wave. Attach one label at
a time with `.tagged(...)` and combine labels when projecting. Check any
model that relied on an outer tag hiding inner tags, untagged additive
backgrounds remaining in every projection, or misspelled tags silently
giving zero. To select a background together with a signal, tag it and
include it in the union.

In Rust, `Tag::new` creates a label and `!` negates it. Pass a
`&TagSelection` to `project` on an `Expr`, `ExprGraph` or `CompiledModel`.
The string union helpers `Expr::project_tags` and `ExprGraph::project_tags`
now return `Result`. Use `TagSelection` as the value type for component maps.

```rust
use laddu::prelude::*;
use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wave = Tag::new("D+2+");
    let f = Tag::new("f2(1270)");
    let strength = Expr::from(parameter!("strength", initial: 2.0));
    let amplitude = (strength.tagged(&f) + 1.0).tagged(&wave);
    let components: HashMap<String, TagSelection> = HashMap::from([
        ("signal".into(), &wave & &f),
        ("background".into(), &wave & !&f),
    ]);
    let signal = amplitude.project(&components["signal"])?;
    let complete = amplitude.project_tags(["D+2+"])?;
    let model = CompiledModel::from_expr(&complete.norm_sqr())?;
    let background = model.project(&components["background"])?;
    assert_eq!(CompiledModel::from_expr(&signal)?.params().len(), 1);
    assert!(background.params().is_empty());
    Ok(())
}
```
