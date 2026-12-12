//! Recover the algebra of conjugate quadratic forms before bounded CAS expands them.
//! Match all entries against the same source operands. Numeric equality at a point
//! (or overlapping interval values) cannot establish a factorization.
use std::{borrow::Cow, collections::HashMap};

use laddu_expr::{
    BinaryOp, ExprGraph, ExprGraphRebuilder, ExprId, ExprMetadata, ExprNode, ExprSourceKind,
    UnaryOp, ValueKind,
};

use crate::{CompileResult, GraphFacts, graph_utils::compact_to_root};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    // Store the conjugated column so the overlap is a plain dot product.
    Projector { bra: ExprId, weight: Option<ExprId> },
    // M = R† R, so a† M a = ||R a||².
    Gram { right: ExprId, rows: usize },
    Scale { matrix: ExprId, weight: ExprId },
    Sum(ExprId, ExprId),
}

pub(super) struct Factors<'a> {
    nodes: &'a [ExprNode],
    facts: GraphFacts,
    pub(super) conjugates: HashMap<ExprId, ExprId>,
    adjoints: HashMap<ExprId, ExprId>,
    pub(super) forms: HashMap<ExprId, Form>,
}

// A constructor is recognized only when every entry identifies the same operands.
fn common<T: Copy + Eq>(
    entries: &[ExprId],
    mut decode: impl FnMut(usize, ExprId) -> Option<T>,
) -> Option<T> {
    let (first, rest) = entries.split_first()?;
    let candidate = decode(0, *first)?;
    rest.iter()
        .enumerate()
        .all(|(i, entry)| decode(i + 1, *entry) == Some(candidate))
        .then_some(candidate)
}

impl<'a> Factors<'a> {
    pub(super) fn analyze(graph: &'a ExprGraph) -> Self {
        let mut result = Self {
            nodes: graph.nodes(),
            facts: GraphFacts::analyze(graph),
            conjugates: HashMap::new(),
            adjoints: HashMap::new(),
            forms: HashMap::new(),
        };
        for (i, node) in graph.nodes().iter().enumerate() {
            let id = ExprId::from_index(i);
            match node {
                ExprNode::Vector { elements } => {
                    let vector = common(elements, |i, entry| {
                        result.component(result.conjugated_input(entry)?, i)
                    });
                    if let Some(v) = vector
                        && result.kind(v)
                            == (ValueKind::Vector {
                                len: elements.len(),
                            })
                    {
                        result.conjugates.insert(id, v);
                    }
                }
                ExprNode::Matrix {
                    rows,
                    cols,
                    elements,
                } if !elements.is_empty() && rows.checked_mul(*cols) == Some(elements.len()) => {
                    let matrix = common(elements, |i, entry| {
                        result.element(result.conjugated_input(entry)?, i % cols, i / cols)
                    });
                    if let Some(m) = matrix
                        && result.kind(m)
                            == (ValueKind::Matrix {
                                rows: *cols,
                                cols: *rows,
                            })
                    {
                        result.adjoints.insert(id, m);
                    }
                    if rows == cols
                        && let Some(form) = common(elements, |i, entry| {
                            result.entry_form(entry, i / cols, i % cols, *rows)
                        })
                    {
                        result.forms.insert(id, form);
                    }
                }
                ExprNode::MatMul { lhs, rhs }
                    if result.adjoints.get(lhs) == Some(rhs)
                        || result.adjoints.get(rhs) == Some(lhs) =>
                {
                    if let ValueKind::Matrix { rows, cols } = result.kind(*rhs)
                        && rows > 0
                        && cols > 0
                    {
                        result.forms.insert(id, Form::Gram { right: *rhs, rows });
                    }
                }
                _ => {}
            }
        }
        result
    }

    fn kind(&self, id: ExprId) -> ValueKind {
        self.facts.nodes()[id.index()].value_kind
    }

    fn conjugated_input(&self, id: ExprId) -> Option<ExprId> {
        match self.nodes[id.index()] {
            ExprNode::Unary {
                op: UnaryOp::Conj,
                input,
            } => Some(input),
            _ => None,
        }
    }

    fn component(&self, id: ExprId, i: usize) -> Option<ExprId> {
        match self.nodes[id.index()] {
            ExprNode::Component { input, index } if i == index => Some(input),
            _ => None,
        }
    }

    fn element(&self, id: ExprId, i: usize, j: usize) -> Option<ExprId> {
        match self.nodes[id.index()] {
            ExprNode::MatrixElement { input, row, col } if (i, j) == (row, col) => Some(input),
            _ => None,
        }
    }

    fn projector_bra(&self, id: ExprId, i: usize, j: usize, size: usize) -> Option<ExprId> {
        let ExprNode::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } = self.nodes[id.index()]
        else {
            return None;
        };
        let ket = self.component(lhs, i)?;
        let bra = self.component(rhs, j)?;
        (self.conjugates.get(&bra) == Some(&ket)
            && self.kind(ket) == (ValueKind::Vector { len: size }))
        .then_some(bra)
    }

    fn entry_form(&self, entry: ExprId, i: usize, j: usize, size: usize) -> Option<Form> {
        if let Some(bra) = self.projector_bra(entry, i, j, size) {
            return Some(Form::Projector { bra, weight: None });
        }
        let factor_matrix = |entry| {
            let matrix = self.element(entry, i, j)?;
            (self.forms.contains_key(&matrix)
                && self.kind(matrix)
                    == (ValueKind::Matrix {
                        rows: size,
                        cols: size,
                    }))
            .then_some(matrix)
        };
        let ExprNode::Binary { op, lhs, rhs } = self.nodes[entry.index()] else {
            return None;
        };
        match op {
            BinaryOp::Add => Some(Form::Sum(factor_matrix(lhs)?, factor_matrix(rhs)?)),
            BinaryOp::Mul => [(lhs, rhs), (rhs, lhs)]
                .into_iter()
                .find_map(|(weight, value)| {
                    if let Some(bra) = self.projector_bra(value, i, j, size) {
                        Some(Form::Projector {
                            bra,
                            weight: Some(weight),
                        })
                    } else {
                        Some(Form::Scale {
                            matrix: factor_matrix(value)?,
                            weight,
                        })
                    }
                }),
            _ => None,
        }
    }

    fn overlap_entries(&self, bra: ExprId, vector: ExprId) -> Option<(&[ExprId], &[ExprId])> {
        let ket = self.conjugates.get(&bra)?;
        match (&self.nodes[ket.index()], &self.nodes[vector.index()]) {
            (ExprNode::Vector { elements: u }, ExprNode::Vector { elements: a })
                if !u.is_empty() && u.len() == a.len() =>
            {
                Some((u, a))
            }
            _ => None,
        }
    }

    fn contraction(&self, node: &ExprNode) -> Option<(ExprId, ExprId)> {
        let ExprNode::Dot { lhs, rhs } = *node else {
            return None;
        };
        let ExprNode::MatVec { matrix, vector } = self.nodes[rhs.index()] else {
            return None;
        };
        (self.conjugates.get(&lhs) == Some(&vector) && self.forms.contains_key(&matrix))
            .then_some((matrix, vector))
    }
}

type Builder = ExprGraphRebuilder<ExprId>;

fn emit(builder: &mut Builder, node: ExprNode) -> ExprId {
    let meta = ExprMetadata::new(match node {
        ExprNode::Unary { .. } => ExprSourceKind::Unary,
        ExprNode::Binary { .. } | ExprNode::NaryAdd { .. } => ExprSourceKind::Binary,
        ExprNode::Component { .. } => ExprSourceKind::Vector,
        _ => ExprSourceKind::LinearAlgebra,
    });
    builder.emit_anonymous(node, meta)
}

fn mapped(builder: &Builder, id: ExprId) -> ExprId {
    builder
        .remapped(&id)
        .expect("operands precede the contraction")
}

fn unary(builder: &mut Builder, op: UnaryOp, input: ExprId) -> ExprId {
    emit(builder, ExprNode::Unary { op, input })
}

fn binary(builder: &mut Builder, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
    emit(builder, ExprNode::Binary { op, lhs, rhs })
}

// Make scalar products visible to the existing trigonometric bounds. Keep a
// column's common normalization outside the overlap: <u/d,a> = <u,a>/conj(d).
// Every component is consumed and a potentially singular divisor is retained.
fn overlap(factors: &Factors, bra: ExprId, vector: ExprId, builder: &mut Builder) -> ExprId {
    let Some((column, amplitudes)) = factors.overlap_entries(bra, vector) else {
        let lhs = mapped(builder, bra);
        let rhs = mapped(builder, vector);
        return emit(builder, ExprNode::Dot { lhs, rhs });
    };
    let division = |id: ExprId| match factors.nodes[id.index()] {
        ExprNode::Binary {
            op: BinaryOp::Div,
            lhs,
            rhs,
        } => Some((lhs, rhs)),
        _ => None,
    };
    let divisor = common(column, |_, id| Some(division(id)?.1));
    let terms = column
        .iter()
        .zip(amplitudes)
        .map(|(&entry, &amplitude)| {
            let entry = if divisor.is_some() {
                division(entry).expect("common divisor").0
            } else {
                entry
            };
            let input = mapped(builder, entry);
            let lhs = unary(builder, UnaryOp::Conj, input);
            let rhs = mapped(builder, amplitude);
            binary(builder, BinaryOp::Mul, lhs, rhs)
        })
        .collect();
    let sum = emit(builder, ExprNode::NaryAdd { terms });
    if let Some(divisor) = divisor {
        let input = mapped(builder, divisor);
        let rhs = unary(builder, UnaryOp::Conj, input);
        binary(builder, BinaryOp::Div, sum, rhs)
    } else {
        sum
    }
}

// Walk only the factors of this matrix, once per shared subexpression.
fn lower(matrix: ExprId, vector: ExprId, factors: &Factors, builder: &mut Builder) -> ExprId {
    let mut stack = vec![matrix];
    let mut values = HashMap::new();
    while let Some(&id) = stack.last() {
        let value = match factors.forms[&id] {
            Form::Projector { bra, weight } => {
                let product = overlap(factors, bra, vector, builder);
                let norm = unary(builder, UnaryOp::NormSqr, product);
                weight.map_or(norm, |w| {
                    binary(builder, BinaryOp::Mul, mapped(builder, w), norm)
                })
            }
            Form::Gram { right, rows } => {
                let matrix = mapped(builder, right);
                let vector = mapped(builder, vector);
                let input = emit(builder, ExprNode::MatVec { matrix, vector });
                let terms = (0..rows)
                    .map(|index| {
                        let component = emit(builder, ExprNode::Component { input, index });
                        unary(builder, UnaryOp::NormSqr, component)
                    })
                    .collect();
                emit(builder, ExprNode::NaryAdd { terms })
            }
            Form::Scale { matrix, weight } => {
                let Some(&value) = values.get(&matrix) else {
                    stack.push(matrix);
                    continue;
                };
                binary(builder, BinaryOp::Mul, mapped(builder, weight), value)
            }
            Form::Sum(left, right) => {
                let Some(&lhs) = values.get(&left) else {
                    stack.push(left);
                    continue;
                };
                let Some(&rhs) = values.get(&right) else {
                    stack.push(right);
                    continue;
                };
                binary(builder, BinaryOp::Add, lhs, rhs)
            }
        };
        values.insert(id, value);
        stack.pop();
    }
    values[&matrix]
}

pub(super) fn rewrite(source: &ExprGraph) -> CompileResult<Cow<'_, ExprGraph>> {
    if !source
        .nodes()
        .iter()
        .any(|node| matches!(node, ExprNode::Dot { .. }))
    {
        return Ok(Cow::Borrowed(source));
    }
    let factors = Factors::analyze(source);
    let literal_overlap = |node: &ExprNode| match *node {
        ExprNode::Dot { lhs, rhs } if factors.overlap_entries(lhs, rhs).is_some() => {
            Some((lhs, rhs))
        }
        _ => None,
    };
    if !source
        .nodes()
        .iter()
        .any(|node| factors.contraction(node).is_some() || literal_overlap(node).is_some())
    {
        return Ok(Cow::Borrowed(source));
    }
    let mut builder = Builder::with_capacity(source.nodes().len());
    for id in source.reachable_post_order([source.root()]) {
        let node = &source.nodes()[id.index()];
        if let Some((matrix, vector)) = factors.contraction(node) {
            let value = lower(matrix, vector, &factors, &mut builder);
            builder.alias(id, value);
        } else if let Some((bra, vector)) = literal_overlap(node) {
            let value = overlap(&factors, bra, vector, &mut builder);
            builder.alias(id, value);
        } else {
            let mapped =
                node.map_children(|child| builder.remapped(&child).expect("post-order child"));
            builder.emit(
                id,
                mapped,
                source
                    .metadata(id)
                    .expect("aligned source metadata")
                    .clone(),
            );
        }
    }
    let root = builder.remapped(&source.root()).expect("root visited");
    let graph = builder.finish(root)?;
    Ok(Cow::Owned(compact_to_root(&graph, root)?))
}
