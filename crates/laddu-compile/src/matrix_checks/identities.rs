//! Exact polynomial identities for matrix entry checks. The coefficients are
//! binary64 literals interpreted as rationals. Real phases use formal unit
//! complex variables, so a phase times its conjugate cancels algebraically.

use std::collections::{BTreeMap, HashMap};

use laddu_expr::{
    BinaryOp, ExprGraph, ExprId, ExprNode, ExprNodeStructuralKey, NumberClass, UnaryOp,
};
use num::{BigRational, Complex, One, Zero};

use crate::GraphFacts;

type Coeff = Complex<BigRational>;
type Monomial = Vec<(usize, i32)>;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Polynomial(BTreeMap<Monomial, (BigRational, BigRational)>);

const TERM_LIMIT: usize = 64;

impl Polynomial {
    fn add_term(&mut self, key: Monomial, coefficient: Coeff) {
        let pair = self.0.entry(key.clone()).or_default();
        pair.0 += coefficient.re;
        pair.1 += coefficient.im;
        if pair.0.is_zero() && pair.1.is_zero() {
            self.0.remove(&key);
        }
    }

    fn term(key: Monomial, coefficient: Coeff) -> Self {
        let mut result = Self::default();
        result.add_term(key, coefficient);
        result
    }

    fn constant(re: f64, im: f64) -> Option<Self> {
        Some(Self::term(
            Vec::new(),
            Complex::new(BigRational::from_float(re)?, BigRational::from_float(im)?),
        ))
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn is_one(&self) -> bool {
        self == &Self::constant(1., 0.).expect("finite constant")
    }

    fn negated(mut self) -> Self {
        for (re, im) in self.0.values_mut() {
            *re = -re.clone();
            *im = -im.clone();
        }
        self
    }

    fn add(mut self, rhs: &Self) -> Option<Self> {
        for (key, (re, im)) in &rhs.0 {
            self.add_term(key.clone(), Complex::new(re.clone(), im.clone()));
        }
        self.within_budget().then_some(self)
    }

    fn scale(&self, coefficient: &Coeff) -> Self {
        let mut result = Self::default();
        for (key, (re, im)) in &self.0 {
            result.add_term(
                key.clone(),
                Complex::new(re.clone(), im.clone()) * coefficient.clone(),
            );
        }
        result
    }

    fn mul(&self, rhs: &Self, phases: &[bool]) -> Option<Self> {
        if self.0.len().checked_mul(rhs.0.len())? > TERM_LIMIT * 4 {
            return None;
        }
        let mut result = Self::default();
        for (left, (re, im)) in &self.0 {
            for (right, (u, v)) in &rhs.0 {
                let mut key = left.iter().copied().collect::<BTreeMap<_, _>>();
                for &(atom, power) in right {
                    let exponent = key.entry(atom).or_default();
                    *exponent = exponent.checked_add(power)?;
                    if exponent.unsigned_abs() > 1024 {
                        return None;
                    }
                    if *exponent == 0 {
                        debug_assert!(phases[atom]);
                        key.remove(&atom);
                    }
                }
                result.add_term(
                    key.into_iter().collect(),
                    Complex::new(re.clone(), im.clone()) * Complex::new(u.clone(), v.clone()),
                );
            }
        }
        result.within_budget().then_some(result)
    }

    fn conj(&self, phases: &[bool]) -> Self {
        let mut result = Self::default();
        for (key, (re, im)) in &self.0 {
            let key = key
                .iter()
                .map(|&(atom, power)| (atom, if phases[atom] { -power } else { power }))
                .collect();
            result.add_term(key, Complex::new(re.clone(), -im.clone()));
        }
        result
    }

    fn within_budget(&self) -> bool {
        self.0.len() <= TERM_LIMIT
            && self.0.values().all(|(re, im)| {
                [re, im]
                    .into_iter()
                    .all(|r| r.numer().bits().max(r.denom().bits()) <= 4096)
            })
    }

    fn scalar(&self) -> Option<Coeff> {
        if self.is_zero() {
            Some(Coeff::zero())
        } else if self.0.len() == 1 {
            self.0
                .get(&Vec::new())
                .map(|(re, im)| Complex::new(re.clone(), im.clone()))
        } else {
            None
        }
    }
}

pub(super) struct Identities {
    values: Vec<Option<Polynomial>>,
    phases: Vec<bool>,
    angles: HashMap<Polynomial, usize>,
    atoms: HashMap<ExprNodeStructuralKey, (usize, Option<usize>)>,
}

impl Identities {
    pub(super) fn analyze(graph: &ExprGraph, roots: impl IntoIterator<Item = ExprId>) -> Self {
        let facts = GraphFacts::analyze(graph);
        let mut result = Self {
            values: vec![None; graph.nodes().len()],
            phases: Vec::new(),
            angles: HashMap::new(),
            atoms: HashMap::new(),
        };
        for id in graph.reachable_post_order(roots) {
            let Some(node) = graph.node(id) else { continue };
            let real = facts.nodes()[id.index()].number_class == NumberClass::Real;
            let value = result
                .polynomial(node, graph, &facts)
                .unwrap_or_else(|| result.atom(node, real));
            result.values[id.index()] = Some(value);
        }
        result
    }

    fn atom_id(&mut self, phase: bool) -> usize {
        let id = self.phases.len();
        self.phases.push(phase);
        id
    }

    fn atom(&mut self, node: &ExprNode, real: bool) -> Polynomial {
        let key = node.structural_key();
        let (re, im) = if let Some(&atoms) = self.atoms.get(&key) {
            atoms
        } else {
            let atoms = (self.atom_id(false), (!real).then(|| self.atom_id(false)));
            self.atoms.insert(key, atoms);
            atoms
        };
        let mut result = Polynomial::term(vec![(re, 1)], Coeff::one());
        if let Some(im) = im {
            result.add_term(vec![(im, 1)], Coeff::i());
        }
        result
    }

    fn polynomial(
        &mut self,
        node: &ExprNode,
        graph: &ExprGraph,
        facts: &GraphFacts,
    ) -> Option<Polynomial> {
        let at = |id: ExprId| self.values[id.index()].as_ref();
        match *node {
            ExprNode::RealConst(re) => Polynomial::constant(re, 0.),
            ExprNode::ComplexConst(z) => Polynomial::constant(z.re, z.im),
            ExprNode::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (at(lhs)?, at(rhs)?);
                match op {
                    BinaryOp::Add => lhs.clone().add(rhs),
                    BinaryOp::Sub => lhs.clone().add(&rhs.clone().negated()),
                    BinaryOp::Mul => lhs.mul(rhs, &self.phases),
                    BinaryOp::Div => {
                        let scalar = rhs.scalar()?;
                        if scalar.is_zero() {
                            return None;
                        }
                        let product = lhs.scale(&(Coeff::one() / scalar));
                        product.within_budget().then_some(product)
                    }
                    BinaryOp::Atan2 => None,
                }
            }
            ExprNode::NaryAdd { ref terms } => terms
                .iter()
                .try_fold(Polynomial::default(), |sum, &id| sum.add(at(id)?)),
            ExprNode::NaryMul { ref factors } => factors
                .iter()
                .try_fold(Polynomial::constant(1., 0.)?, |product, &id| {
                    product.mul(at(id)?, &self.phases)
                }),
            ExprNode::Unary { op, input } => {
                let value = at(input)?;
                match op {
                    UnaryOp::Neg => Some(value.clone().negated()),
                    UnaryOp::Conj => Some(value.conj(&self.phases)),
                    UnaryOp::Real => Some(
                        value
                            .clone()
                            .add(&value.conj(&self.phases))?
                            .scale(&Polynomial::constant(0.5, 0.)?.scalar()?),
                    ),
                    UnaryOp::Imag => Some(
                        value
                            .clone()
                            .add(&value.conj(&self.phases).negated())?
                            .scale(&Polynomial::constant(0., -0.5)?.scalar()?),
                    ),
                    UnaryOp::NormSqr => value.mul(&value.conj(&self.phases), &self.phases),
                    UnaryOp::PowI(n @ 0..=4) => (0..n)
                        .try_fold(Polynomial::constant(1., 0.)?, |x, _| {
                            x.mul(value, &self.phases)
                        }),
                    UnaryOp::Sin | UnaryOp::Cos
                        if facts.get(input)?.number_class == NumberClass::Real =>
                    {
                        if value.is_zero() {
                            return Polynomial::constant(
                                if op == UnaryOp::Cos { 1. } else { 0. },
                                0.,
                            );
                        }
                        let opposite = value.clone().negated();
                        let flipped = opposite < *value;
                        let key = if flipped { opposite } else { value.clone() };
                        let atom = if let Some(&id) = self.angles.get(&key) {
                            id
                        } else {
                            let id = self.atom_id(true);
                            self.angles.insert(key, id);
                            id
                        };
                        let sign = if flipped { -1. } else { 1. };
                        let (p, q) = if op == UnaryOp::Cos {
                            ((0.5, 0.), (0.5, 0.))
                        } else {
                            ((0., -0.5 * sign), (0., 0.5 * sign))
                        };
                        let mut out = Polynomial::term(
                            vec![(atom, 1)],
                            Polynomial::constant(p.0, p.1)?.scalar()?,
                        );
                        out.add_term(vec![(atom, -1)], Polynomial::constant(q.0, q.1)?.scalar()?);
                        Some(out)
                    }
                    _ => None,
                }
            }
            ExprNode::Complex { re, im }
                if facts.get(re)?.number_class == NumberClass::Real
                    && facts.get(im)?.number_class == NumberClass::Real =>
            {
                at(re)?.clone().add(&at(im)?.scale(&Coeff::i()))
            }
            ExprNode::MatrixElement { input, row, col } => {
                let ExprNode::Matrix { cols, elements, .. } = graph.node(input)? else {
                    return None;
                };
                at(*elements.get(row * cols + col)?).cloned()
            }
            _ => None,
        }
    }

    pub(super) fn zero(&self, id: ExprId) -> bool {
        self.values[id.index()]
            .as_ref()
            .is_some_and(Polynomial::is_zero)
    }

    pub(super) fn unit_magnitude(&self, id: ExprId) -> bool {
        self.values
            .get(id.index())
            .and_then(Option::as_ref)
            .and_then(|value| value.mul(&value.conj(&self.phases), &self.phases))
            .is_some_and(|norm| norm.is_one())
    }
}
