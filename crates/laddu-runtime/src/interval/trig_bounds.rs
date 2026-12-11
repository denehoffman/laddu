//! Bounds for trigonometric polynomials in coefficients and a shared real angle.
//!
//! Wigner small-d polynomials and the phases of D elements survive lowering
//! as ordinary scalar instructions. Check those instructions directly so the
//! enclosure also covers the actual binary64 coefficients in the source.

use laddu_expr::{BinaryOp, UnaryOp};
use laddu_kernel::ir::{KernelInstruction, KernelValueId, KernelValueKind, ScalarKernelIr};

use super::{ComplexBounds, EnclosureOps, Interval, IntervalOps, Value, finite_interval, real};

// The grid [-4, 4] covers an entire 2π period with exact dyadic endpoints.
const CELL_COUNT: usize = 256;
const CELLS_PER_RADIAN: f64 = 32.0;
const GRID_LIMIT: f64 = 4.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dependence {
    Other,
    Constant,
    Angle(KernelValueId),
}

impl Dependence {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Constant, other) | (other, Self::Constant) => other,
            (left, right) if left == right => left,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct TrigBounds {
    refinements: Vec<Refinement>,
    phase_slots: Vec<Option<usize>>,
    phase_count: usize,
}

#[derive(Clone, Debug)]
enum Refinement {
    Other,
    Constant(Interval),
    Angle { phase: usize, tree: Vec<Range> },
}

#[derive(Clone, Copy, Debug)]
struct Range {
    value: ComplexBounds,
    magnitude: Interval,
}

impl Range {
    const EMPTY: Self = Self {
        value: ComplexBounds::new(Interval::EMPTY, Interval::EMPTY),
        magnitude: Interval::EMPTY,
    };

    fn hull(self, other: Self) -> Self {
        Self {
            value: ComplexBounds::new(
                self.value.re.convex_hull(other.value.re),
                self.value.im.convex_hull(other.value.im),
            ),
            magnitude: self.magnitude.convex_hull(other.magnitude),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PhaseCells {
    Full,
    Partial([Option<(usize, usize)>; 3]),
}

impl PhaseCells {
    fn for_interval(angle: Interval) -> Self {
        if !finite_interval(angle) || angle.wid() >= Interval::TAU.inf() {
            return Self::Full;
        }
        if angle.inf() >= -GRID_LIMIT && angle.sup() <= GRID_LIMIT {
            return Self::Partial([grid_cells(angle), None, None]);
        }

        // Any integer shift preserves the periodic polynomial. The midpoint
        // picks a useful shift; the subtraction uses outward-rounded 2π.
        let turns = (angle.mid() / std::f64::consts::TAU).round();
        let reduced = angle - Interval::from(turns) * Interval::TAU;
        // The grid and its two adjacent translates cover [-9, 9]. A large
        // argument can make reduction inconclusive, so use the full hull then.
        if reduced.is_empty()
            || reduced.wid() >= Interval::TAU.inf()
            || reduced.inf() < -9.0
            || reduced.sup() > 9.0
        {
            return Self::Full;
        }
        if reduced.inf() >= -GRID_LIMIT && reduced.sup() <= GRID_LIMIT {
            return Self::Partial([grid_cells(reduced), None, None]);
        }
        Self::Partial([
            grid_cells(reduced - Interval::TAU),
            grid_cells(reduced),
            grid_cells(reduced + Interval::TAU),
        ])
    }

    fn hull(self, tree: &[Range]) -> Range {
        let Self::Partial(windows) = self else {
            return tree[1];
        };
        let mut bound = Range::EMPTY;
        for (start, end) in windows.into_iter().flatten() {
            // Accumulate disjoint subtrees of the requested cell range.
            let mut lo = CELL_COUNT + start;
            let mut hi = CELL_COUNT + end;
            while lo < hi {
                if lo % 2 == 1 {
                    bound = bound.hull(tree[lo]);
                    lo += 1;
                }
                if hi % 2 == 1 {
                    hi -= 1;
                    bound = bound.hull(tree[hi]);
                }
                lo /= 2;
                hi /= 2;
            }
        }
        bound
    }
}

fn grid_cells(angle: Interval) -> Option<(usize, usize)> {
    let angle = angle.intersection(Interval::new(-GRID_LIMIT, GRID_LIMIT));
    if angle.is_empty() {
        return None;
    }
    let cells = (angle + GRID_LIMIT) * CELLS_PER_RADIAN;
    let cell_index = |x: f64| (x.floor() as usize).min(CELL_COUNT - 1);
    Some((cell_index(cells.inf()), cell_index(cells.sup()) + 1))
}

impl TrigBounds {
    pub(super) fn new(kernel: &ScalarKernelIr) -> Self {
        let nodes = kernel.values();
        let mut dependence = Vec::with_capacity(nodes.len());
        let mut groups = vec![Vec::new(); nodes.len()];
        let mut workspace = vec![None; nodes.len()];
        let mut refinements = vec![Refinement::Other; nodes.len()];
        let mut phase_slots = vec![None; nodes.len()];
        let mut phase_count = 0;

        for (index, node) in nodes.iter().enumerate() {
            let merged = || {
                let mut kind = Dependence::Constant;
                node.instruction
                    .for_each_operand(|input| kind = kind.merge(dependence[input.index()]));
                kind
            };
            let kind = match &node.instruction {
                KernelInstruction::Unary {
                    op: UnaryOp::Sin | UnaryOp::Cos,
                    input,
                } if dependence[input.index()] == Dependence::Constant => Dependence::Constant,
                KernelInstruction::Unary {
                    op: UnaryOp::Sin | UnaryOp::Cos,
                    input,
                } if nodes[input.index()].kind == KernelValueKind::Real => {
                    Dependence::Angle(*input)
                }
                KernelInstruction::Unary {
                    op: UnaryOp::PowI(power),
                    ..
                } if *power >= 0 => merged(),
                KernelInstruction::Unary {
                    op:
                        UnaryOp::Neg | UnaryOp::Real | UnaryOp::Imag | UnaryOp::Conj | UnaryOp::NormSqr,
                    ..
                }
                | KernelInstruction::Binary {
                    op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
                    ..
                }
                | KernelInstruction::RealConstant(_)
                | KernelInstruction::ComplexConstant(_)
                | KernelInstruction::Add(_)
                | KernelInstruction::Mul(_)
                | KernelInstruction::Complex { .. } => merged(),
                _ => Dependence::Other,
            };
            dependence.push(kind);
            match kind {
                Dependence::Constant => {
                    let value = evaluate(&node.instruction, &workspace, index);
                    refinements[index] = Refinement::Constant(value.scalar().abs());
                    workspace[index] = Some(value);
                }
                Dependence::Angle(input) => groups[input.index()].push(index),
                Dependence::Other => {}
            }
        }

        for (angle, group) in groups
            .into_iter()
            .enumerate()
            .filter(|(_, group)| !group.is_empty())
        {
            let phase_slot = phase_count;
            phase_count += 1;
            phase_slots[angle] = Some(phase_slot);
            let mut trees = vec![vec![Range::EMPTY; 2 * CELL_COUNT]; group.len()];
            for cell in 0..CELL_COUNT {
                let lo = -GRID_LIMIT + cell as f64 / CELLS_PER_RADIAN;
                let phase =
                    Interval::try_new(lo, lo + 1.0 / CELLS_PER_RADIAN).expect("ordered dyadics");
                for (&index, tree) in group.iter().zip(&mut trees) {
                    let instruction = &nodes[index].instruction;
                    let value = match instruction {
                        KernelInstruction::Unary {
                            op: UnaryOp::Sin, ..
                        } => Value::Scalar(real(phase.sin())),
                        KernelInstruction::Unary {
                            op: UnaryOp::Cos, ..
                        } => Value::Scalar(real(phase.cos())),
                        _ => evaluate(instruction, &workspace, index),
                    };
                    let value_bounds = value.scalar();
                    tree[CELL_COUNT + cell] = Range {
                        value: value_bounds,
                        magnitude: value_bounds.abs(),
                    };
                    workspace[index] = Some(value);
                }
            }
            for (index, mut tree) in group.into_iter().zip(trees) {
                for i in (1..CELL_COUNT).rev() {
                    tree[i] = tree[2 * i].hull(tree[2 * i + 1]);
                }
                refinements[index] = Refinement::Angle {
                    phase: phase_slot,
                    tree,
                };
            }
        }
        Self {
            refinements,
            phase_slots,
            phase_count,
        }
    }

    pub(super) fn workspace(&self) -> Vec<PhaseCells> {
        vec![PhaseCells::Full; self.phase_count]
    }

    pub(super) fn refine(
        &self,
        index: usize,
        instruction: &KernelInstruction,
        value: Value,
        values: &[Option<Value>],
        phases: &mut [PhaseCells],
    ) -> Value {
        let Value::Scalar(mut value) = value else {
            return value;
        };
        let magnitude_at = |id| Value::at(values, id).magnitude();
        let mut magnitude = match &self.refinements[index] {
            Refinement::Angle { phase, tree } => {
                let bound = phases[*phase].hull(tree);
                value = intersection(value, bound.value);
                Some(bound.magnitude)
            }
            Refinement::Constant(magnitude) => Some(*magnitude),
            Refinement::Other => None,
        };

        if let KernelInstruction::Unary {
            op: UnaryOp::NormSqr,
            input,
        } = instruction
            && let Some(radius) = magnitude_at(*input)
        {
            value = intersection(value, real(radius.pown(2)));
        }

        // D multiplies the small-d polynomial by phases that can have
        // different arguments. Their separate magnitude bounds still compose.
        if magnitude.is_none() {
            magnitude = match instruction {
                KernelInstruction::Binary {
                    op: BinaryOp::Mul,
                    lhs,
                    rhs,
                } => magnitude_at(*lhs)
                    .zip(magnitude_at(*rhs))
                    .map(|(a, b)| a * b),
                KernelInstruction::Mul(inputs) => {
                    inputs.iter().try_fold(Interval::ONE, |product, &input| {
                        Some(product * magnitude_at(input)?)
                    })
                }
                KernelInstruction::Unary {
                    op: UnaryOp::Conj | UnaryOp::Neg,
                    input,
                } => magnitude_at(*input),
                _ => None,
            };
        }

        let magnitude = magnitude.filter(|x| finite_interval(*x));
        if let Some(radius) = magnitude {
            let limit = radius.sup();
            let coordinate = Interval::try_new(-limit, limit).expect("nonnegative magnitude");
            value = intersection(value, ComplexBounds::new(coordinate, coordinate));
        }
        if let Some(slot) = self.phase_slots[index] {
            phases[slot] = PhaseCells::for_interval(value.re);
        }
        match magnitude {
            Some(radius) => Value::ScalarWithMagnitude(value, radius),
            None => Value::Scalar(value),
        }
    }
}

fn evaluate(instruction: &KernelInstruction, workspace: &[Option<Value>], index: usize) -> Value {
    Value::evaluate(instruction, &[], &[], workspace, None, index)
        .expect("a trigonometric polynomial has no partial operations")
}

fn intersection(a: ComplexBounds, b: ComplexBounds) -> ComplexBounds {
    ComplexBounds::new(a.re.intersection(b.re), a.im.intersection(b.im))
}
