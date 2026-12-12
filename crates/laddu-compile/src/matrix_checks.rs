//! Schedule verification operands alongside the bounded scalar root. The
//! extra outputs keep obligations live even when CAS removes a consumer.

use std::collections::HashMap;

use laddu_expr::{
    BinaryOp, ExprGraph, ExprGraphRebuilder, ExprId, ExprMetadata, ExprNode, ExprSourceKind,
    MatrixChecks, NumberClass, UnaryOp, ValueKind,
};
use laddu_kernel::ir::KernelValueId;

use crate::{
    CompileError, CompileResult, GraphFacts,
    quadratic_forms::{Factors, Form},
};

mod identities;
use identities::Identities;

/// Internal operands of a matrix verification request.
#[doc(hidden)]
#[allow(missing_docs)]
#[derive(Clone, Debug)]
pub struct MatrixProof<I = KernelValueId> {
    pub name: Option<String>,
    pub checks: MatrixChecks,
    pub size: usize,
    pub entries: Vec<I>,
    pub off_diagonal_norms: Vec<I>,
    pub hermitian: Vec<I>,
    pub trace: Option<I>,
    pub unitary: Vec<I>,
    pub nonnegative_weights: Option<Vec<I>>,
}

/// Internal operands of a quadratic-form refinement.
#[doc(hidden)]
#[allow(missing_docs)]
#[derive(Clone, Debug)]
pub struct CheckedQuadratic<I = KernelValueId> {
    pub value: I,
    pub vector_norm: I,
    pub matrix: usize,
}

#[derive(Default)]
pub(super) struct Checks {
    pub matrices: Vec<MatrixProof<ExprId>>,
    pub contractions: Vec<CheckedQuadratic<ExprId>>,
}

impl Checks {
    pub fn bind(
        &self,
        mut map: impl FnMut() -> KernelValueId,
    ) -> (Vec<MatrixProof>, Vec<CheckedQuadratic>) {
        let matrices = self
            .matrices
            .iter()
            .map(|m| MatrixProof {
                name: m.name.clone(),
                checks: m.checks,
                size: m.size,
                entries: m.entries.iter().map(|_| map()).collect(),
                off_diagonal_norms: m.off_diagonal_norms.iter().map(|_| map()).collect(),
                hermitian: m.hermitian.iter().map(|_| map()).collect(),
                trace: m.trace.map(|_| map()),
                unitary: m.unitary.iter().map(|_| map()).collect(),
                nonnegative_weights: m
                    .nonnegative_weights
                    .as_ref()
                    .map(|ws| ws.iter().map(|_| map()).collect()),
            })
            .collect();
        let contractions = self
            .contractions
            .iter()
            .map(|q| CheckedQuadratic {
                vector_norm: map(),
                value: map(),
                matrix: q.matrix,
            })
            .collect();
        (matrices, contractions)
    }
}

type Builder = ExprGraphRebuilder<ExprId>;

fn emit(builder: &mut Builder, node: ExprNode) -> ExprId {
    builder.emit_anonymous(node, ExprMetadata::new(ExprSourceKind::LinearAlgebra))
}

fn unary(builder: &mut Builder, op: UnaryOp, input: ExprId) -> ExprId {
    emit(builder, ExprNode::Unary { op, input })
}

fn binary(builder: &mut Builder, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    emit(builder, ExprNode::Binary { op, lhs, rhs })
}

fn sum(builder: &mut Builder, terms: Vec<ExprId>) -> ExprId {
    if terms.is_empty() {
        emit(builder, ExprNode::RealConst(0.))
    } else {
        emit(builder, ExprNode::NaryAdd { terms })
    }
}

fn norm_sqr(builder: &mut Builder, symbols: &Identities, entry: ExprId) -> ExprId {
    let mut remaining = 64;
    let mut pending = vec![entry];
    let mut squares = Vec::new();
    while let Some(id) = pending.pop() {
        if symbols.unit_magnitude(id) {
            continue;
        }
        if remaining > 0 {
            match &builder.nodes()[id.index()] {
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs,
                    rhs,
                } => {
                    pending.extend([*lhs, *rhs]);
                    remaining -= 1;
                    continue;
                }
                ExprNode::NaryMul { factors } => {
                    pending.extend(factors);
                    remaining -= 1;
                    continue;
                }
                _ => {}
            }
        }
        squares.push(unary(builder, UnaryOp::NormSqr, id));
    }
    match squares.as_slice() {
        [] => emit(builder, ExprNode::RealConst(1.)),
        [only] => *only,
        _ => emit(builder, ExprNode::NaryMul { factors: squares }),
    }
}

fn weight_factors(factors: &Factors<'_>, root: ExprId, facts: &GraphFacts) -> Option<Vec<ExprId>> {
    let mut weights = Vec::new();
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let weight = match factors.forms.get(&id)? {
            Form::Gram { .. } => None,
            Form::Projector { weight, .. } => *weight,
            Form::Scale { matrix, weight } => {
                stack.push(*matrix);
                Some(*weight)
            }
            Form::Sum(a, b) => {
                stack.extend([*a, *b]);
                None
            }
        };
        if let Some(weight) = weight {
            if facts.get(weight)?.number_class != NumberClass::Real {
                return None;
            }
            weights.push(weight);
        }
    }
    Some(weights)
}

pub(super) fn prepare(source: &ExprGraph) -> CompileResult<Option<(ExprGraph, Checks)>> {
    let reachable = source.reachable_post_order([source.root()]);
    if !reachable.iter().any(|&id| {
        source
            .metadata(id)
            .and_then(ExprMetadata::matrix_checks)
            .is_some()
    }) {
        return Ok(None);
    }
    let facts = GraphFacts::analyze(source);
    if !matches!(
        facts.nodes()[source.root().index()].value_kind,
        ValueKind::Real | ValueKind::Complex
    ) {
        return Err(CompileError::InvalidExecutablePlan(
            "matrix checks require a scalar model root".into(),
        ));
    }
    let factors = Factors::analyze(source);
    let mut builder = Builder::with_capacity(source.nodes().len());
    // Keep original identifiers stable while constructing residuals.
    for (i, node) in source.nodes().iter().enumerate() {
        let id = ExprId::from_index(i);
        builder.emit(
            id,
            node.clone(),
            source.metadata(id).expect("aligned metadata").clone(),
        );
    }
    let mut result = Checks::default();
    let mut checked = HashMap::new();
    for &id in &reachable {
        let meta = source.metadata(id).expect("aligned metadata");
        let Some(checks) = meta.matrix_checks() else {
            continue;
        };
        let ValueKind::Matrix { rows, cols } = facts.nodes()[id.index()].value_kind else {
            return Err(CompileError::InvalidExecutablePlan(
                "verification requires a square matrix".into(),
            ));
        };
        if rows != cols
            || checks
                .trace
                .is_some_and(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(CompileError::InvalidExecutablePlan(
                "invalid matrix verification specification".into(),
            ));
        }
        let entries = if let Some(ExprNode::Matrix { elements, .. }) = source.node(id) {
            elements.clone()
        } else {
            (0..rows)
                .flat_map(|row| (0..cols).map(move |col| (row, col)))
                .map(|(row, col)| {
                    emit(
                        &mut builder,
                        ExprNode::MatrixElement {
                            input: id,
                            row,
                            col,
                        },
                    )
                })
                .collect()
        };
        let entry = |i, j| entries[i * rows + j];
        let spectral = checks.psd || checks.pd || checks.hermitian;
        let nonnegative_weights = spectral
            .then(|| weight_factors(&factors, id, &facts))
            .flatten();
        let mut hermitian = Vec::new();
        if spectral && nonnegative_weights.is_none() {
            for i in 0..rows {
                hermitian.push(unary(&mut builder, UnaryOp::Imag, entry(i, i)));
                for j in 0..i {
                    let conj = unary(&mut builder, UnaryOp::Conj, entry(j, i));
                    hermitian.push(binary(&mut builder, BinaryOp::Sub, entry(i, j), conj));
                }
            }
        }
        let trace = checks.trace.map(|target| {
            let sum = sum(&mut builder, (0..rows).map(|i| entry(i, i)).collect());
            let constant = emit(&mut builder, ExprNode::ComplexConst(target));
            binary(&mut builder, BinaryOp::Sub, sum, constant)
        });
        let mut unitary = Vec::new();
        if checks.unitary {
            let one = emit(&mut builder, ExprNode::RealConst(1.));
            for i in 0..rows {
                for j in 0..=i {
                    let mut terms = Vec::with_capacity(rows);
                    for k in 0..rows {
                        let conj = unary(&mut builder, UnaryOp::Conj, entry(k, i));
                        terms.push(binary(&mut builder, BinaryOp::Mul, conj, entry(k, j)));
                    }
                    let sum = emit(&mut builder, ExprNode::NaryAdd { terms });
                    unitary.push(if i == j {
                        binary(&mut builder, BinaryOp::Sub, sum, one)
                    } else {
                        sum
                    });
                }
            }
        }
        checked.insert(id, result.matrices.len());
        result.matrices.push(MatrixProof {
            name: meta.name().map(str::to_owned),
            checks,
            size: rows,
            entries,
            hermitian,
            trace,
            unitary,
            nonnegative_weights,
            off_diagonal_norms: Vec::new(),
        });
    }

    let graph = ExprGraph::from_parts(
        source.root(),
        builder.nodes().to_vec(),
        builder.metadata().to_vec(),
    )?;
    let symbols = Identities::analyze(
        &graph,
        result.matrices.iter().flat_map(|m| {
            m.entries
                .iter()
                .chain(&m.hermitian)
                .chain(&m.trace)
                .chain(&m.unitary)
                .copied()
        }),
    );
    let mut outputs = Vec::new();
    for m in &mut result.matrices {
        m.hermitian.retain(|&id| !symbols.zero(id));
        m.trace = m.trace.filter(|&id| !symbols.zero(id));
        m.unitary.retain(|&id| !symbols.zero(id));
        if m.checks.psd || m.checks.pd || m.checks.hermitian {
            for i in 0..m.size {
                for j in 0..i {
                    m.off_diagonal_norms.push(norm_sqr(
                        &mut builder,
                        &symbols,
                        m.entries[i * m.size + j],
                    ));
                }
            }
        }
        outputs.extend(
            m.entries
                .iter()
                .chain(&m.off_diagonal_norms)
                .chain(&m.hermitian)
                .chain(&m.trace)
                .chain(&m.unitary)
                .chain(m.nonnegative_weights.iter().flatten())
                .copied(),
        );
    }
    for id in reachable {
        let Some(ExprNode::Dot { lhs, rhs }) = source.node(id) else {
            continue;
        };
        let Some(ExprNode::MatVec { matrix, vector }) = source.node(*rhs) else {
            continue;
        };
        let Some(&matrix) = checked.get(matrix) else {
            continue;
        };
        if factors.conjugates.get(lhs) != Some(vector) {
            continue;
        }
        let m = &result.matrices[matrix];
        if !(m.checks.psd || m.checks.pd || m.checks.hermitian) {
            continue;
        }
        let mut terms = Vec::with_capacity(m.size);
        for index in 0..m.size {
            let component = match source.node(*vector) {
                Some(ExprNode::Vector { elements }) => elements[index],
                _ => emit(
                    &mut builder,
                    ExprNode::Component {
                        input: *vector,
                        index,
                    },
                ),
            };
            terms.push(norm_sqr(&mut builder, &symbols, component));
        }
        let vector_norm = sum(&mut builder, terms);
        outputs.extend([vector_norm, id]);
        result.contractions.push(CheckedQuadratic {
            value: id,
            vector_norm,
            matrix,
        });
    }
    outputs.push(source.root());
    let root = emit(&mut builder, ExprNode::Vector { elements: outputs });
    Ok(Some((builder.finish(root)?, result)))
}
