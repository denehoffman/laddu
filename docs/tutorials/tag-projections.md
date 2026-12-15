# Project a resonance within a wave

Suppose two D waves both contain the same two resonances. You want the
intensity of one resonance in one wave, its intensity across both waves,
and the interference between those contributions. Attach a `Tag` wherever
you assemble a physically meaningful term. Use the same tag object to
select it later.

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

Read `&` as “both”, `|` as “either or both” and `~` as “without”.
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

A list of strings means **union**. The overlap contributes once.
Use `&` to select a single cell. A symbol like `"+"` in a tag name is
literal. There is no query language inside the string.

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

You can factor the wave sum out of the line shapes in this example.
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
K-matrix is rejected. Isolating a production term retains all the
rescattering in that model.

## Reuse a selection after fitting

Use `expr.project(query)` for a symbolic expression and
`model.projection(query)` for a compiled model. A standalone projection
can have fewer parameters. The likelihood methods accept the full fitted
parameter vector and handle the mapping.

For a fitted term named `"signal"` with these tags, a generated sample
`generated` and an `Axis` called `axis`, use the same selection for
event weights, integrals and binned yields.

```python
query = d2 & f
events = likelihood.projection("signal", generated_mc=generated, tags=query)
weights = events.weights(fit.values)
integrals = likelihood.intensity_integrals("signal", generated_mc=generated, tags=query)

components = {"f2 in D2": query, "all f2": f, "rest of D2": d2 & ~f}
yields = likelihood.yield_context("signal", generated_mc=generated, parameters=fit.values)
spectrum = yields.projection(axis, components=components)
assert spectrum.components["f2 in D2"].selection == query
```

Pass the same `components` dictionary to `CrossSection.project`. The
component names label your outputs. Each component must reference at
least one tag. On a yield component, `.tags` lists the referenced names,
including exclusions. `.selection` retains the complete predicate.
Save a compound predicate with `query.to_json()` and restore it with
`ld.TagSelection.from_json(...)`.

## Migrating existing projections

You can keep `.tagged("D+2+")` and `.projection(["D+2+"])`. Check any
model that relied on an outer tag hiding inner tags, untagged additive
backgrounds remaining in every projection, or misspelled tags silently
giving zero. To select a background together with a signal, tag it and
include it in the union.

In Rust, `Tag::new` creates a label and `!` negates it. Both
`Expr::project_tags` and `ExprGraph::project_tags` now return `Result`.
Use `TagSelection` as the value type for component maps.

```rust
use laddu::prelude::*;

let wave = Tag::new("D+2+");
let f = Tag::new("f2(1270)");
let amplitude = (Expr::from(2.0).tagged(&f) + 1.0).tagged(&wave);
let signal = amplitude.project(&(&wave & &f))?;
let background = amplitude.project(&(&wave & !&f))?;
let complete = amplitude.project_tags(["D+2+"])?;
```
