//! Project the *source* DAG before compilation. Only names mentioned by the
//! query distinguish terms. The first pass computes possible tag sets, not
//! expanded expressions. The second builds just the requested combinations.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    BinaryOp, ExprGraph, ExprGraphError, ExprGraphRebuilder, ExprId, ExprMetadata, ExprNode,
    ExprSourceKind, UnaryOp, ValueKind,
};
use crate::TagSelection;

type Mask = BTreeSet<usize>;
type Support = BTreeSet<Mask>;
type Result<T> = std::result::Result<T, ExprGraphError>;

#[derive(Clone, Eq, Hash, PartialEq)]
struct Request {
    id: ExprId,
    keep: Support,
}

struct Contributions {
    local: Mask,
    possible: Support,
    // Splitting a coherent sum across products can silently erase interference.
    coherent: bool,
}

impl Contributions {
    fn new(node: &ExprNode, local: Mask, terms: &[Self]) -> Self {
        let possible: Support = match node {
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            }
            | ExprNode::MatMul { lhs, rhs }
            | ExprNode::MatVec {
                matrix: lhs,
                vector: rhs,
            }
            | ExprNode::Dot { lhs, rhs } => {
                let mut possible = Support::new();
                for left in &terms[lhs.index()].possible {
                    let prefix = &local | left;
                    for right in &terms[rhs.index()].possible {
                        possible.insert(&prefix | right);
                    }
                }
                possible
            }
            // The right hand side is linear. The system matrix is shared.
            ExprNode::Solve { rhs, .. } => terms[rhs.index()]
                .possible
                .iter()
                .map(|m| m | &local)
                .collect(),
            ExprNode::Binary {
                op: BinaryOp::Div,
                lhs,
                ..
            } => terms[lhs.index()]
                .possible
                .iter()
                .map(|m| m | &local)
                .collect(),
            _ if node.children().len() == 0 => Support::from([local.clone()]),
            _ => node
                .children()
                .flat_map(|id| &terms[id.index()].possible)
                .map(|m| m | &local)
                .collect(),
        };
        let coherent = possible.len() > 1
            && (matches!(
                node,
                ExprNode::Unary {
                    op: UnaryOp::NormSqr,
                    ..
                }
            ) || node.children().any(|id| terms[id.index()].coherent));
        Self {
            local,
            possible,
            coherent,
        }
    }
}

fn ambiguous(op: &str) -> ExprGraphError {
    ExprGraphError::Projection(format!(
        "cannot separate tagged contributions inside {op}. Tag the complete expression instead"
    ))
}

// Graph binary addition takes scalars. Assemble tensor sums entry by entry,
// keeping a single shared product for all of its element accesses.
fn sum_pair(
    out: &mut ExprGraphRebuilder<Request>,
    kind: ValueKind,
    lhs: ExprId,
    rhs: ExprId,
) -> ExprId {
    let add = |out: &mut ExprGraphRebuilder<Request>, lhs, rhs| {
        out.emit_anonymous(
            ExprNode::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            },
            ExprMetadata::new(ExprSourceKind::Binary),
        )
    };
    let (node, source) = match kind {
        ValueKind::Real | ValueKind::Complex => return add(out, lhs, rhs),
        ValueKind::Vector { len } => {
            let elements = (0..len)
                .map(|index| {
                    let mut get = |input| {
                        out.emit_anonymous(
                            ExprNode::Component { input, index },
                            ExprMetadata::new(ExprSourceKind::Vector),
                        )
                    };
                    let (lhs, rhs) = (get(lhs), get(rhs));
                    add(out, lhs, rhs)
                })
                .collect();
            (ExprNode::Vector { elements }, ExprSourceKind::Vector)
        }
        ValueKind::Matrix { rows, cols } => {
            let elements = (0..rows * cols)
                .map(|i| {
                    let mut get = |input| {
                        out.emit_anonymous(
                            ExprNode::MatrixElement {
                                input,
                                row: i / cols,
                                col: i % cols,
                            },
                            ExprMetadata::new(ExprSourceKind::Matrix),
                        )
                    };
                    let (lhs, rhs) = (get(lhs), get(rhs));
                    add(out, lhs, rhs)
                })
                .collect();
            (
                ExprNode::Matrix {
                    rows,
                    cols,
                    elements,
                },
                ExprSourceKind::Matrix,
            )
        }
    };
    out.emit_anonymous(node, ExprMetadata::new(source))
}

struct Planner<'a> {
    graph: &'a ExprGraph,
    terms: Vec<Contributions>,
}

impl Planner<'_> {
    fn full(&self, id: ExprId) -> Request {
        Request {
            id,
            keep: self.terms[id.index()].possible.clone(),
        }
    }

    // A plan is a sum of copies of this node, each with a particular request
    // per operand. In particular, selecting the two diagonals of (a+b)*(c+d)
    // needs two products, while selecting a whole column only needs one.
    fn plan(&self, request: &Request) -> Result<Vec<Vec<Request>>> {
        let i = request.id.index();
        let node = &self.graph.nodes[i];
        let terms = &self.terms[i];
        if request.keep.is_empty() {
            return Ok(Vec::new());
        }
        if request.keep == terms.possible {
            return Ok(vec![node.children().map(|id| self.full(id)).collect()]);
        }
        let narrow = |id: ExprId| Request {
            id,
            keep: self.terms[id.index()]
                .possible
                .iter()
                .filter(|m| request.keep.contains(&(*m | &terms.local)))
                .cloned()
                .collect(),
        };
        match node {
            ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            }
            | ExprNode::MatMul { lhs, rhs }
            | ExprNode::MatVec {
                matrix: lhs,
                vector: rhs,
            }
            | ExprNode::Dot { lhs, rhs } => {
                // Group rows with identical selected columns. If a factor
                // contains a coherent sum, make it the column so each row
                // can select its amplitudes *before* forming the intensity.
                let transpose = self.terms[lhs.index()].coherent;
                let (rows, cols) = if transpose {
                    (*rhs, *lhs)
                } else {
                    (*lhs, *rhs)
                };
                let mut groups = BTreeMap::<Support, Support>::new();
                for row in &self.terms[rows.index()].possible {
                    let prefix = &terms.local | row;
                    let selected: Support = self.terms[cols.index()]
                        .possible
                        .iter()
                        .filter(|m| request.keep.contains(&(&prefix | *m)))
                        .cloned()
                        .collect();
                    if !selected.is_empty() {
                        groups.entry(selected).or_default().insert(row.clone());
                    }
                }
                if groups.len() > 1 && self.terms[rows.index()].coherent {
                    return Err(ambiguous("a product of two coherent intensities"));
                }
                Ok(groups
                    .into_iter()
                    .map(|(columns, rows)| {
                        let (left, right) = if transpose {
                            (columns, rows)
                        } else {
                            (rows, columns)
                        };
                        vec![
                            Request {
                                id: *lhs,
                                keep: left,
                            },
                            Request {
                                id: *rhs,
                                keep: right,
                            },
                        ]
                    })
                    .collect())
            }
            ExprNode::Solve { matrix, rhs } => Ok(vec![vec![self.full(*matrix), narrow(*rhs)]]),
            ExprNode::Binary {
                op: BinaryOp::Div,
                lhs,
                rhs,
            } => Ok(vec![vec![narrow(*lhs), self.full(*rhs)]]),
            // NormSqr narrows its input as a single coherent amplitude,
            // preserving interference. It is never distributed over a sum.
            ExprNode::Unary {
                op:
                    UnaryOp::Neg
                    | UnaryOp::Real
                    | UnaryOp::Imag
                    | UnaryOp::Conj
                    | UnaryOp::NormSqr
                    | UnaryOp::PowI(1),
                ..
            }
            | ExprNode::Binary {
                op: BinaryOp::Add | BinaryOp::Sub,
                ..
            }
            | ExprNode::NaryAdd { .. }
            | ExprNode::NaryMul { .. }
            | ExprNode::Complex { .. }
            | ExprNode::Vector { .. }
            | ExprNode::Matrix { .. }
            | ExprNode::Component { .. }
            | ExprNode::MatrixElement { .. } => Ok(vec![node.children().map(narrow).collect()]),
            ExprNode::Unary { op, .. } => Err(ambiguous(&format!("{op:?}"))),
            ExprNode::Binary {
                op: BinaryOp::Atan2,
                ..
            } => Err(ambiguous("atan2")),
            _ => unreachable!("a leaf has exactly one possible tag set"),
        }
    }

    fn rebuild(&self, root: Request, names: BTreeSet<&str>) -> Result<ExprGraph> {
        let mut semantics = Vec::with_capacity(self.graph.nodes.len());
        for node in &self.graph.nodes {
            semantics.push(node.semantics(&semantics));
        }
        // Memoize by source ID *and* the selection in that occurrence.
        // Keep traversal iterative even for very deep expressions.
        let mut output = ExprGraphRebuilder::with_capacity(self.graph.nodes.len());
        let mut pending = vec![(root.clone(), None)];
        while let Some((key, plan)) = pending.pop() {
            if output.remapped(&key).is_some() {
                continue;
            }
            let Some(plan): Option<Vec<Vec<Request>>> = plan else {
                let plan = self.plan(&key)?;
                let children = plan
                    .iter()
                    .flatten()
                    .cloned()
                    .map(|c| (c, None))
                    .collect::<Vec<_>>();
                pending.push((key, Some(plan)));
                pending.extend(children.into_iter().rev());
                continue;
            };
            let i = key.id.index();
            if plan.is_empty() {
                let zero = output.zero_like(semantics[i].value_kind);
                output.emit(key, zero, ExprMetadata::new(ExprSourceKind::Const));
                continue;
            }
            let split = plan.len() > 1;
            let mut sum = None;
            for operands in plan {
                let mut ids = operands
                    .iter()
                    .map(|child| output.remapped(child).expect("projected child"));
                let node = self.graph.nodes[i].map_children(|_| ids.next().expect("operand"));
                let mut meta = self.graph.metadata[i].clone();
                if split {
                    meta = ExprMetadata::new(meta.source());
                }
                let rhs = output.emit_anonymous(node, meta);
                sum = Some(match sum {
                    Some(lhs) => sum_pair(&mut output, semantics[i].value_kind, lhs, rhs),
                    None => rhs,
                });
            }
            let result = sum.expect("nonempty projection");
            // An annotation on the original product belongs on the sum
            // of selected groups, including any matrix verification request.
            if split {
                let meta = &mut output.metadata[result.index()];
                let source = meta.source;
                meta.clone_from(&self.graph.metadata[i]);
                meta.source = source;
            }
            output.alias(key, result);
        }
        let id = output.remapped(&root).expect("root projected");
        let mut graph = output.finish(id)?;
        graph.metadata[id.index()].projection_names =
            Some(names.into_iter().map(Into::into).collect());
        Ok(graph)
    }
}

impl ExprGraph {
    fn projection_names(&self) -> BTreeSet<&str> {
        self.metadata
            .iter()
            .flat_map(|m| {
                m.tags
                    .iter()
                    .chain(m.projection_names.as_deref().unwrap_or_default())
                    .map(AsRef::as_ref)
            })
            .collect()
    }

    /// Whether the original expression declares this tag, including names
    /// excluded by an earlier projection.
    pub fn has_tag(&self, name: &str) -> bool {
        self.metadata.iter().any(|m| {
            m.has_tag(name)
                || m.projection_names
                    .as_ref()
                    .is_some_and(|names| names.iter().any(|n| n.as_ref() == name))
        })
    }

    /// Apply a selection to amplitude terms before forming their intensities.
    ///
    /// # Errors
    /// Unknown labels and projections through nonlinear operations are errors.
    pub fn project(&self, selection: &TagSelection) -> Result<Self> {
        let names = self.projection_names();
        let requested = selection.names();
        for name in &requested {
            if name.trim().is_empty() || !names.contains(name) {
                let available = names.iter().copied().collect::<Vec<_>>().join(", ");
                return Err(ExprGraphError::Projection(format!(
                    "unknown projection tag {name:?}. Available tags: {available}"
                )));
            }
        }
        // A flat disjunction only needs a single bit, however many labels
        // are present. Other queries distinguish only the names they use.
        let simple = matches!(selection, TagSelection::Any(v) if v.iter().all(|q| matches!(q, TagSelection::Has(_))));
        let indices = requested
            .into_iter()
            .enumerate()
            .map(|(i, name)| (name, if simple { 0 } else { i }))
            .collect::<BTreeMap<_, _>>();
        let graph;
        let source = if self
            .nodes
            .iter()
            .any(|n| matches!(n, ExprNode::NaryMul { factors } if factors.len() > 1))
        {
            graph = self.binary_products()?;
            &graph
        } else {
            self
        };
        let mut terms: Vec<Contributions> = Vec::with_capacity(source.nodes.len());
        for (node, meta) in source.nodes.iter().zip(&source.metadata) {
            let local = meta
                .tags
                .iter()
                .filter_map(|t| indices.get(t.as_ref()).copied())
                .collect();
            let protected = match node {
                ExprNode::Binary {
                    op: BinaryOp::Div,
                    rhs,
                    ..
                } => Some((*rhs, "a denominator")),
                ExprNode::Solve { matrix, .. } => Some((*matrix, "a solve matrix")),
                _ => None,
            };
            if let Some((child, role)) = protected
                && terms[child.index()].possible.iter().any(|m| !m.is_empty())
            {
                return Err(ambiguous(role));
            }
            terms.push(Contributions::new(node, local, &terms));
        }
        let keep = terms[source.root.index()]
            .possible
            .iter()
            .filter(|m| selection.matches(&|name| m.contains(&indices[name])))
            .cloned()
            .collect();
        let planner = Planner {
            graph: source,
            terms,
        };
        planner.rebuild(
            Request {
                id: source.root,
                keep,
            },
            names,
        )
    }

    // Normalized source graphs can contain variadic products. Use the same
    // binary partitioning algorithm for those as for ordinary expressions.
    fn binary_products(&self) -> Result<Self> {
        let mut out = ExprGraphRebuilder::with_capacity(self.nodes.len());
        for (i, node) in self.nodes.iter().enumerate() {
            let mut node = node.map_children(|c| out.remapped(&c).expect("child in source order"));
            if let ExprNode::NaryMul { factors } = &node
                && factors.len() > 1
            {
                let mut lhs = factors[0];
                for &rhs in &factors[1..factors.len() - 1] {
                    lhs = out.emit_anonymous(
                        ExprNode::Binary {
                            op: BinaryOp::Mul,
                            lhs,
                            rhs,
                        },
                        ExprMetadata::new(ExprSourceKind::Binary),
                    );
                }
                node = ExprNode::Binary {
                    op: BinaryOp::Mul,
                    lhs,
                    rhs: *factors.last().expect("product"),
                };
            }
            out.emit(ExprId::from_index(i), node, self.metadata[i].clone());
        }
        let root = out.remapped(&self.root).expect("source root");
        out.finish(root)
    }
}
