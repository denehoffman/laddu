//! Alternate enclosures for squared coherent sums. A common complex scale can
//! be cheaper to enclose as a squared magnitude, or its phase can sharpen a
//! cancellation inside the sum. Intersect the two enclosures on each box.
use super::{
    BinaryOp, ComplexBounds, EnclosureOps, Interval, IntervalOps, KernelInstruction, KernelValueId,
    ScalarKernelIr, UnaryOp, Value, binary, finite_interval, intersection, limit_by_magnitude,
    multiply, real,
};

type Id = KernelValueId;

#[derive(Clone, Debug)]
struct Overlap {
    terms: Vec<Vec<Id>>,
    divisor: Option<Id>,
    difference: bool,
}

fn factors(kernel: &ScalarKernelIr, id: Id) -> Vec<Id> {
    match &kernel.values()[id.index()].instruction {
        KernelInstruction::Mul(ids) => ids.clone(),
        KernelInstruction::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } => vec![*lhs, *rhs],
        _ => vec![id],
    }
}

fn sum(kernel: &ScalarKernelIr, id: Id) -> Option<Vec<Id>> {
    match &kernel.values()[id.index()].instruction {
        KernelInstruction::Add(ids) if ids.len() > 1 => Some(ids.clone()),
        KernelInstruction::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        } => Some(vec![*lhs, *rhs]),
        _ => None,
    }
}

fn norm_input(kernel: &ScalarKernelIr, id: Id) -> Option<Id> {
    match kernel.values()[id.index()].instruction {
        KernelInstruction::Unary {
            op: UnaryOp::NormSqr,
            input,
        } => Some(input),
        _ => None,
    }
}

impl Overlap {
    fn from_norm(kernel: &ScalarKernelIr, id: Id) -> Option<Self> {
        let input = norm_input(kernel, id)?;
        let (input, divisor) = match kernel.values()[input.index()].instruction {
            KernelInstruction::Binary {
                op: BinaryOp::Div,
                lhs,
                rhs,
            } => (lhs, Some(rhs)),
            _ => (input, None),
        };
        let (terms, difference) = match kernel.values()[input.index()].instruction {
            KernelInstruction::Binary {
                op: BinaryOp::Sub,
                lhs,
                rhs,
            } => (vec![lhs, rhs], true),
            _ => (sum(kernel, input)?, false),
        };
        let terms = terms
            .into_iter()
            .map(|term| factors(kernel, term))
            .collect();
        Some(Self {
            terms,
            divisor,
            difference,
        })
    }

    // Remove one occurrence per term, including for repeated factors. Never
    // divide by the common factor: the identity also holds wherever it is zero.
    fn extract_common(&mut self) -> Vec<Id> {
        let mut common = Vec::new();
        for id in self.terms[0].clone() {
            if self.terms.iter().all(|term| term.contains(&id)) {
                for term in &mut self.terms {
                    let pos = term.iter().position(|&factor| factor == id).unwrap();
                    term.remove(pos);
                }
                common.push(id);
            }
        }
        common
    }

    fn norm(&self, values: &[Option<Value>], scale: Option<ComplexBounds>) -> Option<Interval> {
        let mut sum = ComplexBounds::ZERO;
        for (i, term) in self.terms.iter().enumerate() {
            // Combine point coefficients with the scale before interval-valued
            // factors. A rotation can make a coefficient exactly real or imaginary.
            let mut product = scale.unwrap_or(ComplexBounds::ONE);
            let mut radius = Some(scale.map_or(Interval::ONE, |s| s.abs()));
            for point in [true, false] {
                for &id in term {
                    let operand = Value::at(values, id);
                    let x = operand.scalar();
                    if (x.re.inf() == x.re.sup() && x.im.inf() == x.im.sup()) == point {
                        product = multiply(product, x);
                        radius = radius.zip(operand.magnitude()).map(|(a, b)| a * b);
                    }
                }
            }
            if let Some(r) = radius.filter(|r| finite_interval(*r)) {
                product = limit_by_magnitude(product, r);
            }
            sum = if self.difference && i == 1 {
                sum - product
            } else {
                sum + product
            };
        }
        if let Some(id) = self.divisor {
            sum = binary(BinaryOp::Div, sum, Value::at(values, id).scalar()).ok()?;
        }
        Some(sum.norm_sqr())
    }
}

#[derive(Clone, Debug)]
struct WeightedOverlap {
    weights: Vec<Id>,
    overlap: Overlap,
}

impl WeightedOverlap {
    fn new(kernel: &ScalarKernelIr, id: Id) -> Option<Self> {
        let mut weights = factors(kernel, id);
        let (position, overlap) = weights
            .iter()
            .enumerate()
            .find_map(|(i, &factor)| Some((i, Overlap::from_norm(kernel, factor)?)))?;
        weights.remove(position);
        Some(Self { weights, overlap })
    }
}

#[derive(Clone, Debug)]
enum Alternate {
    Outside {
        common: Vec<Id>,
        overlap: Overlap,
    },
    Inside {
        scales: Vec<Id>,
        weights: Vec<Id>,
        sum: Vec<WeightedOverlap>,
    },
}

impl Alternate {
    fn recognize(kernel: &ScalarKernelIr, id: Id) -> Option<Self> {
        if let Some(mut overlap) = Overlap::from_norm(kernel, id) {
            let common = overlap.extract_common();
            return (!common.is_empty()).then_some(Self::Outside { common, overlap });
        }
        if !matches!(
            kernel.values()[id.index()].instruction,
            KernelInstruction::Mul(_)
                | KernelInstruction::Binary {
                    op: BinaryOp::Mul,
                    ..
                }
        ) {
            return None;
        }
        let product = factors(kernel, id);
        if !product.iter().any(|&f| norm_input(kernel, f).is_some()) {
            return None;
        }
        for (i, &factor) in product.iter().enumerate() {
            let terms = sum(kernel, factor).unwrap_or_else(|| vec![factor]);
            let Some(sum) = terms
                .into_iter()
                .map(|id| WeightedOverlap::new(kernel, id))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let mut scales = Vec::new();
            let mut weights = Vec::new();
            for (j, &f) in product.iter().enumerate() {
                if i != j {
                    if let Some(g) = norm_input(kernel, f) {
                        scales.push(g);
                    } else {
                        weights.push(f);
                    }
                }
            }
            if !scales.is_empty() {
                return Some(Self::Inside {
                    scales,
                    weights,
                    sum,
                });
            }
        }
        None
    }

    fn evaluate(&self, values: &[Option<Value>]) -> Option<ComplexBounds> {
        let product = |ids: &[Id]| {
            ids.iter().fold(ComplexBounds::ONE, |p, &id| {
                multiply(p, Value::at(values, id).scalar())
            })
        };
        match self {
            Self::Outside { common, overlap } => {
                let mut result = overlap.norm(values, None)?;
                for &id in common {
                    let factor = Value::at(values, id);
                    let mut norm = factor.scalar().norm_sqr();
                    if let Some(magnitude) = factor.magnitude() {
                        norm = norm.intersection(magnitude.pown(2));
                    }
                    result *= norm;
                }
                // The original product ordering can separate g from a complex
                // point coefficient. Regrouping them can expose cancellation
                // even when the model was written with g inside.
                if let Some(inside) = overlap.norm(values, Some(product(common))) {
                    let tighter = result.intersection(inside);
                    if !tighter.is_empty() {
                        result = tighter;
                    }
                }
                Some(real(result))
            }
            Self::Inside {
                scales,
                weights,
                sum,
            } => {
                let scale = product(scales);
                let mut result = ComplexBounds::ZERO;
                for term in sum {
                    let norm = term.overlap.norm(values, Some(scale))?;
                    result += multiply(product(&term.weights), real(norm));
                }
                Some(multiply(product(weights), result))
            }
        }
    }
}

/// Sparse in practice: only recognized scalar instructions own a recipe.
#[derive(Clone, Debug)]
pub(super) struct CommonFactors(Vec<Option<Box<Alternate>>>);

impl CommonFactors {
    pub(super) fn new(kernel: &ScalarKernelIr) -> Self {
        Self(
            (0..kernel.values().len())
                .map(|i| Alternate::recognize(kernel, Id::from_index(i)).map(Box::new))
                .collect(),
        )
    }

    pub(super) fn refine(&self, i: usize, value: Value, values: &[Option<Value>]) -> Value {
        // Derivative programs append instructions after the primal kernel.
        let Some(Some(alternate)) = self.0.get(i) else {
            return value;
        };
        let original = value.scalar();
        if original.re.inf() == original.re.sup() && original.im.inf() == original.im.sup() {
            return value;
        }
        if let Some(other) = alternate.evaluate(values) {
            let bounds = intersection(original, other);
            // An unusable alternate must never discard the ordinary enclosure.
            if !bounds.is_empty() {
                return match value.magnitude() {
                    Some(mag) => Value::ScalarWithMagnitude(bounds, mag),
                    None => Value::Scalar(bounds),
                };
            }
        }
        value
    }
}
