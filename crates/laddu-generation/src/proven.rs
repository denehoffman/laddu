//! Enclosures of the numerical proposal stream and the source-model target.

use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    f64::consts::PI,
};

use laddu_expr::{BinaryOp, ExprGraph, ExprId, ExprNode, P4Component};
use laddu_runtime::interval::{EventInput, IntervalError, IntervalModel};

use super::*;

use laddu_physics::generation::proven_azimuth;

fn unit_interval() -> Interval {
    Interval::new(0.0, 1.0)
}

fn nonnegative() -> Interval {
    Interval::new(0.0, f64::INFINITY)
}

pub(super) struct CertifiedModel {
    model: IntervalModel,
    parameters: Vec<Interval>,
    inputs: Vec<Input>,
}

enum Input {
    Scalar(usize),
    P4(usize, usize),
    MassSquared(usize),
}

impl CertifiedModel {
    pub(super) fn new(
        generator: &ChannelGenerator,
        model: &CompiledModel,
        params: &ParamValues,
    ) -> GenerationResult<Self> {
        if params.layout().specs() != model.params().specs() {
            return Err(GenerationError::Model(
                "parameter layout does not match the model".into(),
            ));
        }
        let parameters = params
            .free_values()
            .into_iter()
            .map(|value| {
                if value.is_finite() {
                    Ok(Interval::from(value))
                } else {
                    Err(GenerationError::Model(
                        "a proven model envelope requires finite fixed parameter values".into(),
                    ))
                }
            })
            .collect::<GenerationResult<_>>()?;
        let (source, mass_inputs) =
            bind_invariant_masses(model.source_graph(), &generator.edge_names)?;
        let model = IntervalModel::prepare_for_source(
            model,
            source.as_ref().unwrap_or(model.source_graph()),
        )
        .map_err(|error| GenerationError::Model(error.to_string()))?;
        let inputs = model.required_event_inputs().iter().map(|input| match input {
            EventInput::Scalar(name) if mass_inputs.contains_key(name) => Ok(Input::MassSquared(mass_inputs[name])),
            EventInput::Scalar(name) => generator.scalar_sources.iter().position(|(column, _)| column == name)
                .map(Input::Scalar).ok_or_else(|| GenerationError::Model(format!("model requires scalar column `{name}`, but the generator has no source for it"))),
            EventInput::P4(name, component) => generator.edge_names.iter().position(|edge| edge == name)
                .map(|edge| Input::P4(edge, p4_index(*component)))
                .ok_or_else(|| GenerationError::Model(format!("model requires four-momentum `{name}`, but the channel has no such edge"))),
        }).collect::<GenerationResult<_>>()?;
        Ok(Self {
            model,
            parameters,
            inputs,
        })
    }

    pub(super) fn envelope(
        &self,
        generator: &ChannelGenerator,
        max_box_evaluations: usize,
    ) -> GenerationResult<ProvenEnvelopeReport> {
        if max_box_evaluations == 0 {
            return Err(GenerationError::InvalidConfiguration(
                "max_box_evaluations must be positive".into(),
            ));
        }
        let plan = ProposalBounds::new(generator)?;
        let mut pending = BinaryHeap::new();
        let mut finished = Interval::EMPTY;
        let mut subdivisions = 0;
        let mut cells = 1;
        let candidate = |domain: Vec<Interval>, ordinal| {
            let bounds = match plan.evaluate(generator, &domain) {
                Ok(Some(event)) => {
                    let inputs = self
                        .inputs
                        .iter()
                        .map(|input| match *input {
                            Input::Scalar(index) => event.scalars[index],
                            Input::P4(index, component) => event.p4s[index][component],
                            Input::MassSquared(index) => event.mass_squared[index],
                        })
                        .collect::<Vec<_>>();
                    self.intensity(&inputs).and_then(|intensity| {
                        let weight = event.weight * intensity;
                        if finite(weight) && weight.inf() >= 0.0 {
                            Ok(weight)
                        } else {
                            Err(GenerationError::Model(format!(
                                "no finite nonnegative target enclosure on a proposal box: {weight}"
                            )))
                        }
                    })
                }
                Ok(None) => Ok(Interval::EMPTY),
                Err(error) => Err(error),
            };
            Cell {
                domain,
                bounds,
                ordinal,
            }
        };
        pending.push(candidate(plan.domain.clone(), 0));
        while let Some(cell) = pending.pop() {
            if cell.bounds.as_ref().is_ok_and(|bounds| bounds.is_empty()) {
                continue;
            }
            if max_box_evaluations - cells < 2 {
                finished = finished.convex_hull(cell.bounds?);
                for remaining in pending {
                    finished = finished.convex_hull(remaining.bounds?);
                }
                break;
            }
            if let Ok(bounds) = &cell.bounds
                && (bounds.wid() <= bounds.sup().abs() * 1.0e-8
                    || (!finished.is_empty() && bounds.subset(finished)))
            {
                finished = finished.convex_hull(*bounds);
                continue;
            }
            // Probe the widest coordinates first. Compare the worse child,
            // then the better one. A verified child always beats an unresolved
            // one. Retain the first (widest) coordinate on a complete tie.
            let mut axes = cell
                .domain
                .iter()
                .zip(&plan.domain)
                .enumerate()
                .filter_map(|(i, (interval, original))| {
                    let mid = interval.mid();
                    (interval.inf() < mid && mid < interval.sup())
                        .then(|| (i, mid, interval.wid() / original.wid()))
                })
                .collect::<Vec<_>>();
            axes.sort_by(|a, b| b.2.total_cmp(&a.2));
            let mut best: Option<([f64; 2], [Cell; 2])> = None;
            for (axis, middle, _) in axes {
                if max_box_evaluations - cells < 2 {
                    break;
                }
                let interval = cell.domain[axis];
                let children = [
                    Interval::new(interval.inf(), middle),
                    Interval::new(middle, interval.sup()),
                ]
                .map(|part| {
                    let mut domain = cell.domain.clone();
                    domain[axis] = part;
                    let mut child = candidate(domain, cells);
                    cells += 1;
                    // A certified parent also bounds every child, even if its
                    // independent evaluation fails to reproduce that proof.
                    if let Ok(parent) = &cell.bounds {
                        child.bounds = Ok(match child.bounds {
                            Ok(bounds) => bounds.intersection(*parent),
                            Err(_) => *parent,
                        });
                    }
                    child
                });
                let mut score = children.each_ref().map(|child| {
                    child.bounds.as_ref().map_or(f64::INFINITY, |bounds| {
                        if bounds.is_empty() {
                            f64::NEG_INFINITY
                        } else {
                            bounds.sup()
                        }
                    })
                });
                score.sort_by(|a, b| b.total_cmp(a));
                if best.as_ref().is_none_or(|(previous, _)| score < *previous) {
                    best = Some((score, children));
                }
            }
            let Some((_, children)) = best else {
                finished = finished.convex_hull(cell.bounds?);
                continue;
            };
            pending.extend(children);
            subdivisions += 1;
        }
        if !finite(finished) || finished.sup() <= 0.0 {
            return Err(GenerationError::Model(
                "no finite positive maximum was certified for the model on the proposal domain"
                    .into(),
            ));
        }
        Ok(ProvenEnvelopeReport {
            weight_interval: finished,
            maximum_weight: finished.sup(),
            continuous_dimensions: plan.domain.len(),
            piecewise_regions: plan.piecewise_regions,
            subdivisions,
            box_evaluations: cells,
        })
    }

    fn intensity(&self, inputs: &[Interval]) -> GenerationResult<Interval> {
        let intensity = self
            .model
            .bounds(&self.parameters, inputs)
            .map_err(|error| match error {
                IntervalError::MatrixVerification(error) => error.into(),
                error => GenerationError::Model(error.to_string()),
            })?
            .re;
        if !finite(intensity) || intensity.inf() < 0.0 {
            return Err(GenerationError::Model(format!(
                "model intensity could not be certified finite and nonnegative on a proposal box: {intensity}"
            )));
        }
        Ok(intensity)
    }

    pub(super) fn accept(
        &self,
        event: &mut GeneratedEvent,
        envelope: Interval,
        seed: u64,
    ) -> GenerationResult<bool> {
        let inputs = self
            .inputs
            .iter()
            .map(|input| match *input {
                Input::Scalar(index) => Interval::from(event.scalars[index]),
                Input::P4(index, component) => point(event.p4s[index])[component],
                Input::MassSquared(index) => invariant_squared(point(event.p4s[index])),
            })
            .collect::<Vec<_>>();
        let intensity = self
            .model
            .bounds(&self.parameters, &inputs)
            .map_err(|error| match error {
                IntervalError::MatrixVerification(error) => error.into(),
                error => GenerationError::Model(format!("proposal {}: {error}", event.index)),
            })?
            .re;
        let weight = (intensity * event.proposal_weight).intersection(envelope);
        if !finite(weight) || weight.inf() < 0.0 {
            return Err(GenerationError::Model(format!(
                "proposal {} has no target enclosure consistent with the proven envelope",
                event.index
            )));
        }
        // Estimates for diagnostics only. The acceptance comparison consumes
        // the full interval, including its outward-rounded endpoints.
        event.target_weight = weight.mid();
        event.model_weight = (event.target_weight / event.proposal_weight).min(f64::MAX);
        let mut rng = ProposalRng::new(derive_seed(seed, 2, event.index, 0));
        rejection_decision(weight, envelope.sup(), &mut rng).ok_or_else(|| {
            GenerationError::Model(format!("proposal {}: binary64 intervals could not resolve the rejection comparison for target {weight}", event.index))
        })
    }
}

// Replace only the exact Lorentz self-product of a named event edge. Keeping
// it as one input through CAS preserves the generator's on-shell correlation.
fn bind_invariant_masses(
    source: &ExprGraph,
    edge_names: &[String],
) -> GenerationResult<(Option<ExprGraph>, HashMap<String, usize>)> {
    let scalar_names = source
        .nodes()
        .iter()
        .filter_map(|node| match node {
            ExprNode::EventScalar(name) => Some(name.as_ref()),
            _ => None,
        })
        .collect::<HashSet<_>>();
    let mut nodes = None;
    let mut inputs = HashMap::new();
    for id in source.reachable_post_order([source.root()]) {
        let Some(name) = invariant_mass_edge(source, id) else {
            continue;
        };
        let Some(edge) = edge_names.iter().position(|edge| edge == name) else {
            continue;
        };
        let mut input = format!("__laddu_proven_s_{edge}");
        while scalar_names.contains(input.as_str()) {
            input.push('_');
        }
        nodes.get_or_insert_with(|| source.nodes().to_vec())[id.index()] =
            ExprNode::EventScalar(input.as_str().into());
        inputs.insert(input, edge);
    }
    let graph = nodes
        .map(|nodes| {
            let metadata = (0..nodes.len())
                .map(|i| {
                    source
                        .metadata(ExprId::from_index(i))
                        .expect("aligned source metadata")
                        .clone()
                })
                .collect();
            ExprGraph::from_parts(source.root(), nodes, metadata)
                .map_err(|error| GenerationError::Model(error.to_string()))
        })
        .transpose()?;
    Ok((graph, inputs))
}

fn invariant_mass_edge(source: &ExprGraph, mut id: ExprId) -> Option<&str> {
    let p4_square = |id, expected| match source.node(id)? {
        ExprNode::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
        } if lhs == rhs => match source.node(*lhs)? {
            ExprNode::EventP4Component { name, component } if *component == expected => {
                Some(name.as_ref())
            }
            _ => None,
        },
        _ => None,
    };
    let mut edge = None;
    for component in [P4Component::Pz, P4Component::Py, P4Component::Px] {
        let ExprNode::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
        } = source.node(id)?
        else {
            return None;
        };
        let name = p4_square(*rhs, component)?;
        if edge.is_some_and(|edge| edge != name) {
            return None;
        }
        edge = Some(name);
        id = *lhs;
    }
    p4_square(id, P4Component::E).filter(|name| Some(*name) == edge)
}

fn rejection_decision(weight: Interval, ceiling: f64, rng: &mut ProposalRng) -> Option<bool> {
    if weight.sup() == 0.0 {
        return Some(false);
    }
    let mut word = rng.next_u64();
    // A closed interval containing the real uniform variate denoted by the
    // random bits. Refine only when the first 52 bits cannot decide the test.
    let width = f64::powi(2.0, -52);
    let mut low = (word >> 12) as f64 * width;
    let mut high = low + width;
    word <<= 52;
    let mut bits = 12;
    loop {
        let threshold = Interval::new(low, high) * ceiling;
        if threshold.sup() <= weight.inf() {
            return Some(true);
        }
        if threshold.inf() > weight.sup() {
            return Some(false);
        }
        let middle = low + (high - low) * 0.5;
        if middle == low || middle == high {
            return None;
        }
        if bits == 0 {
            word = rng.next_u64();
            bits = 64;
        }
        if word >> 63 == 0 {
            high = middle;
        } else {
            low = middle;
        }
        word <<= 1;
        bits -= 1;
    }
}

struct Cell {
    domain: Vec<Interval>,
    bounds: GenerationResult<Interval>,
    ordinal: usize,
}

impl Ord for Cell {
    fn cmp(&self, other: &Self) -> Ordering {
        let upper = |cell: &Self| {
            cell.bounds
                .as_ref()
                .map_or(f64::INFINITY, |bounds| bounds.sup())
        };
        upper(self)
            .total_cmp(&upper(other))
            .then_with(|| other.ordinal.cmp(&self.ordinal))
    }
}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Cell {}

type P4 = [Interval; 4];

struct ProposalBox {
    p4s: Vec<P4>,
    mass_squared: Vec<Interval>,
    scalars: Vec<Interval>,
    weight: Interval,
}

struct ProposalBounds {
    domain: Vec<Interval>,
    initials: Vec<InitialBounds>,
    masses: Vec<Option<usize>>,
    angles: Vec<[usize; 2]>,
    scalars: Vec<ScalarBounds>,
    piecewise_regions: usize,
}

enum InitialBounds {
    Fixed(P4),
    Energy {
        sample: ScalarBounds,
        direction: [f64; 3],
        mass: f64,
    },
}

enum ScalarBounds {
    Constant(f64),
    Uniform {
        low: f64,
        width: f64,
        coordinate: usize,
    },
    Histogram {
        pieces: Vec<(Interval, Interval)>,
        coordinate: usize,
    },
}

impl ScalarBounds {
    fn new(source: &ScalarSource, domain: &mut Vec<Interval>) -> GenerationResult<Self> {
        source.support()?;
        Ok(match source {
            ScalarSource::Constant(value) => Self::Constant(*value),
            ScalarSource::Uniform { low, high } => {
                let width = high - low;
                validate_bound(width)?;
                Self::Uniform {
                    low: *low,
                    width,
                    coordinate: append(domain, unit_interval()),
                }
            }
            ScalarSource::Histogram(histogram) => {
                let edges = histogram.bin_edges();
                let density =
                    PiecewiseDensity::new(Arc::from(edges), Arc::from(histogram.counts()))?;
                let mut pieces = Vec::new();
                let mut support = Interval::EMPTY;
                for (bin, count) in edges.windows(2).zip(histogram.counts()) {
                    if *count > 0.0 {
                        // The generator uses this same density calculation
                        // and each bin's density is constant over its values.
                        let weight = density
                            .density(edges[0], edges[edges.len() - 1], bin[0])
                            .recip();
                        validate_bound(weight)?;
                        let interval = Interval::new(bin[0], bin[1]);
                        support = support.convex_hull(interval);
                        pieces.push((interval, Interval::from(weight)));
                    }
                }
                if !finite(support) || !support.wid().is_finite() {
                    return Err(GenerationError::InvalidConfiguration(
                        "histogram must have finite support and width for model certification"
                            .into(),
                    ));
                }
                Self::Histogram {
                    pieces,
                    coordinate: append(domain, support),
                }
            }
        })
    }

    fn sample(&self, domain: &[Interval]) -> (Interval, Interval) {
        match self {
            Self::Constant(value) => (Interval::from(*value), Interval::ONE),
            Self::Uniform {
                low,
                width,
                coordinate,
            } => (
                Interval::from(*low) + domain[*coordinate] * *width,
                Interval::from(*width),
            ),
            Self::Histogram { pieces, coordinate } => pieces.iter().fold(
                (Interval::EMPTY, Interval::EMPTY),
                |(value, weight), (bin, correction)| {
                    let overlap = domain[*coordinate].intersection(*bin);
                    if overlap.is_empty() {
                        (value, weight)
                    } else {
                        (value.convex_hull(overlap), weight.convex_hull(*correction))
                    }
                },
            ),
        }
    }

    fn regions(&self) -> usize {
        match self {
            Self::Histogram { pieces, .. } => pieces.len(),
            _ => 1,
        }
    }
}

impl ProposalBounds {
    fn new(generator: &ChannelGenerator) -> GenerationResult<Self> {
        let mut domain = Vec::new();
        let mut piecewise_regions = 1_usize;
        let mut initials = Vec::new();
        for &index in &generator.root_indices {
            let edge = &generator.edges[index];
            let (Some(source), EdgeMassPlan::Fixed(mass)) = (&edge.initial, &edge.mass) else {
                return Err(GenerationError::InvalidConfiguration(format!(
                    "initial edge `{}` lacks a fixed mass or momentum source",
                    edge.name
                )));
            };
            initials.push(match source {
                InitialMomentum::P4(value) => InitialBounds::Fixed(point(*value)),
                InitialMomentum::Momentum(value) => {
                    InitialBounds::Fixed(point(value.with_mass(*mass)))
                }
                InitialMomentum::EnergyDirection { energy, direction } => {
                    let sample = ScalarBounds::new(energy, &mut domain)?;
                    piecewise_regions = piecewise_regions.saturating_mul(sample.regions());
                    let direction = direction.unit()?;
                    InitialBounds::Energy {
                        sample,
                        direction: [direction.x, direction.y, direction.z],
                        mass: *mass,
                    }
                }
            });
        }
        let masses = generator
            .edges
            .iter()
            .map(|edge| {
                matches!(
                    edge.mass,
                    EdgeMassPlan::Proposed(MassProposal::Uniform { .. })
                )
                .then(|| append(&mut domain, unit_interval()))
            })
            .collect();
        let mut angles = Vec::new();
        for vertex in &generator.vertices {
            let (_, regions) = vertex.proposal.proven_domain_metadata();
            piecewise_regions = piecewise_regions.saturating_mul(regions);
            angles.push(std::array::from_fn(|_| {
                append(&mut domain, unit_interval())
            }));
        }
        let scalars = generator
            .scalar_sources
            .iter()
            .map(|(_, source)| {
                let sample = ScalarBounds::new(source, &mut domain)?;
                piecewise_regions = piecewise_regions.saturating_mul(sample.regions());
                Ok(sample)
            })
            .collect::<GenerationResult<_>>()?;
        Ok(Self {
            domain,
            initials,
            masses,
            angles,
            scalars,
            piecewise_regions,
        })
    }

    fn evaluate(
        &self,
        generator: &ChannelGenerator,
        domain: &[Interval],
    ) -> GenerationResult<Option<ProposalBox>> {
        let mut p4s = vec![[Interval::ZERO; 4]; generator.edges.len()];
        let mut weight = Interval::ONE;
        for (&index, initial) in generator.root_indices.iter().zip(&self.initials) {
            p4s[index] = match initial {
                InitialBounds::Fixed(p4) => *p4,
                InitialBounds::Energy {
                    sample,
                    direction,
                    mass,
                } => {
                    let (energy, correction) = sample.sample(domain);
                    weight *= correction;
                    let energy = energy.intersection(Interval::new(*mass, f64::INFINITY));
                    if energy.is_empty() {
                        return Ok(None);
                    }
                    let magnitude = (energy.sqr() - mass * mass).sqrt();
                    [
                        energy,
                        magnitude * direction[0],
                        magnitude * direction[1],
                        magnitude * direction[2],
                    ]
                }
            };
        }
        let total = sum_p4(generator.root_indices.iter().map(|&index| p4s[index]));
        let maximum_mass = invariant_squared(total).sqrt();
        if maximum_mass.is_empty() {
            return Ok(None);
        }
        let mut masses = Vec::with_capacity(generator.edges.len());
        for (edge, coordinate) in generator.edges.iter().zip(&self.masses) {
            let mass = match edge.mass {
                EdgeMassPlan::Fixed(mass)
                | EdgeMassPlan::Proposed(MassProposal::Fixed { mass }) => Interval::from(mass),
                EdgeMassPlan::Proposed(MassProposal::Uniform { low, high }) => {
                    let low = low.max(0.0);
                    let width = (maximum_mass.min(high.into()) - low).intersection(nonnegative());
                    if width.is_empty() || width.sup() <= 0.0 {
                        return Ok(None);
                    }
                    weight *= width;
                    Interval::from(low)
                        + domain[coordinate.expect("uniform mass has a coordinate")] * width
                }
            };
            masses.push(mass);
        }
        for (vertex, &[polar, azimuth]) in generator.vertices.iter().zip(&self.angles) {
            let (sin_phi, cos_phi) = proven_azimuth(domain[azimuth]);
            let correction = match &vertex.proposal {
                VertexProposal::TwoBodyDecay => {
                    let parent = vertex.incoming[0];
                    let [a, b] = [vertex.outgoing[0], vertex.outgoing[1]];
                    let mass = checked_mass(p4s[parent], masses[parent]);
                    let momentum = decay_momentum(mass, masses[a], masses[b]);
                    let correction = momentum / ((4.0 * PI) * mass);
                    if correction.is_empty() || correction.sup() <= 0.0 {
                        return Ok(None);
                    }
                    let cos_theta = 2.0 * domain[polar] - 1.0;
                    let transverse = (Interval::ONE - cos_theta.sqr()).sqrt();
                    let direction = [transverse * cos_phi, transverse * sin_phi, cos_theta];
                    let parent = p4s[parent];
                    for (out, sign) in [(a, 1.0), (b, -1.0)] {
                        let boosted = boost_decay(
                            parent,
                            direction.map(|p| p * sign * momentum),
                            masses[out],
                        );
                        let validated = validated_output(parent[0], masses[out]);
                        p4s[out] = std::array::from_fn(|i| boosted[i].intersection(validated[i]));
                    }
                    correction
                }
                VertexProposal::TwoBodyScattering { proposal } => {
                    let [a, b] = [vertex.incoming[0], vertex.incoming[1]];
                    let incoming = sum_p4([p4s[a], p4s[b]]);
                    let root = invariant_squared(incoming).sqrt();
                    let scattering = proposal.proven_scattering(
                        root,
                        [a, b].map(|edge| {
                            (
                                generator.edges[edge].name.as_str(),
                                checked_mass(p4s[edge], masses[edge]),
                            )
                        }),
                        [vertex.outgoing[0], vertex.outgoing[1]]
                            .map(|edge| (generator.edges[edge].name.as_str(), masses[edge])),
                        domain[polar],
                    )?;
                    let correction = scattering.weight;
                    if correction.is_empty() || correction.sup() <= 0.0 {
                        return Ok(None);
                    }
                    let paired = vertex.incoming[scattering.paired_in];
                    let beta = velocity(incoming);
                    let [_, x, y, z] = boost(p4s[paired], beta.map(|v| -v));
                    let direction =
                        scattering_direction([x, y, z], scattering.cos_theta, sin_phi, cos_phi);
                    for (i, &out) in vertex.outgoing.iter().enumerate() {
                        let validated = validated_output(incoming[0], masses[out]);
                        p4s[out] = match direction {
                            Some(direction) => {
                                let sign = if i == scattering.paired_out { 1. } else { -1. };
                                let boosted = boost_decay(
                                    incoming,
                                    direction.map(|p| p * sign * scattering.momentum),
                                    masses[out],
                                );
                                std::array::from_fn(|j| boosted[j].intersection(validated[j]))
                            }
                            None => validated,
                        };
                    }
                    correction
                }
            };
            weight *= correction.intersection(nonnegative());
        }
        let mut scalars = Vec::with_capacity(self.scalars.len());
        for source in &self.scalars {
            let (value, correction) = source.sample(domain);
            if value.is_empty() {
                return Ok(None);
            }
            scalars.push(value);
            weight *= correction;
        }
        if weight.is_empty() {
            return Ok(None);
        }
        if !finite(weight) {
            return Err(GenerationError::InvalidConfiguration(format!(
                "no finite proposal-weight enclosure on a proposal box: {weight}"
            )));
        }
        let mass_squared = p4s
            .iter()
            .zip(masses)
            .map(|(&p4, mass)| on_shell_squared(p4, mass))
            .collect::<Vec<_>>();
        if mass_squared.iter().copied().any(Interval::is_empty) {
            return Ok(None);
        }
        Ok(Some(ProposalBox {
            p4s,
            mass_squared,
            scalars,
            weight,
        }))
    }
}

fn p4_index(component: P4Component) -> usize {
    match component {
        P4Component::E => 0,
        P4Component::Px => 1,
        P4Component::Py => 2,
        P4Component::Pz => 3,
    }
}

fn point(p4: RealVec4) -> P4 {
    [p4.e, p4.px, p4.py, p4.pz].map(Interval::from)
}

fn append(domain: &mut Vec<Interval>, value: Interval) -> usize {
    let index = domain.len();
    domain.push(value);
    index
}

fn finite(value: Interval) -> bool {
    !value.is_empty() && value.inf().is_finite() && value.sup().is_finite()
}

fn sum_p4(values: impl IntoIterator<Item = P4>) -> P4 {
    values.into_iter().fold([Interval::ZERO; 4], |sum, p4| {
        std::array::from_fn(|i| sum[i] + p4[i])
    })
}

fn spatial_squared(p: [Interval; 3]) -> Interval {
    p[0].sqr() + p[1].sqr() + p[2].sqr()
}

fn invariant_squared([e, x, y, z]: P4) -> Interval {
    e.sqr() - spatial_squared([x, y, z])
}

fn shell_tolerance(energy: Interval, mass: Interval) -> f64 {
    (KINEMATIC_TOLERANCE * (Interval::ONE + mass.sqr() + energy.sqr()))
        .sup()
        .next_up()
}

fn on_shell_squared(p4: P4, mass: Interval) -> Interval {
    let cartesian = invariant_squared(p4);
    let scale = p4
        .into_iter()
        .fold(Interval::ONE + mass.sqr(), |sum, p| sum + p.sqr());
    if !(2.0 * scale.sup()).is_finite() {
        return cartesian;
    }
    // Validation uses four rounded component squares, two spatial sums, a
    // subtraction and a rounded nominal mass square. Their magnitudes are
    // bounded by twice the sum above. Each operation contributes at most
    // EPSILON times that bound, including subnormals because scale >= 1.
    // One successor covers inversion of the rounded validation residual.
    let tolerance = (Interval::from(shell_tolerance(p4[0], mass).next_up())
        + (16.0 * f64::EPSILON) * scale)
        .sup();
    cartesian.intersection(mass.sqr() + Interval::new(-tolerance, tolerance))
}

fn checked_mass(p4: P4, mass: Interval) -> Interval {
    let tolerance = shell_tolerance(p4[0], mass);
    let allowed = mass.sqr() + Interval::new(-tolerance, tolerance);
    invariant_squared(p4).intersection(allowed).sqrt()
}

fn decay_momentum(parent: Interval, a: Interval, b: Interval) -> Interval {
    let squared = parent.sqr();
    let radicand = (squared - (a + b).sqr()) * (squared - (a - b).sqr());
    radicand.max(Interval::ZERO).sqrt() / (2.0 * parent)
}

fn dot(a: [Interval; 3], b: [Interval; 3]) -> Interval {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [Interval; 3], b: [Interval; 3]) -> [Interval; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalized(p: [Interval; 3]) -> Option<[Interval; 3]> {
    let norm = spatial_squared(p).sqrt();
    (finite(norm) && norm.inf() > 0.).then(|| p.map(|v| v / norm))
}

fn scattering_direction(
    axis: [Interval; 3],
    cos_theta: Interval,
    sin_phi: Interval,
    cos_phi: Interval,
) -> Option<[Interval; 3]> {
    let z = normalized(axis)?;
    let sin_theta = (Interval::ONE - cos_theta.sqr()).max(Interval::ZERO).sqrt();
    let direction = |seed| {
        let x = normalized(cross(seed, z))?;
        let y = cross(z, x);
        Some(std::array::from_fn::<_, 3, _>(|i| {
            z[i] * cos_theta + x[i] * (sin_theta * cos_phi) + y[i] * (sin_theta * sin_phi)
        }))
    };
    let [zero, one] = [Interval::ZERO, Interval::ONE];
    let mut result = [Interval::EMPTY; 3];
    // At a seed switch both bases can occur on the same box.
    if z[2].abs().inf() < 0.9 {
        result = direction([zero, zero, one])?;
    }
    if z[2].abs().sup() >= 0.9 {
        let other = direction([one, zero, zero])?;
        result = std::array::from_fn(|i| result[i].convex_hull(other[i]));
    }
    Some(result)
}

fn velocity([e, x, y, z]: P4) -> [Interval; 3] {
    [x, y, z].map(|p| p / e)
}

fn boost_decay(parent: P4, p: [Interval; 3], mass: Interval) -> P4 {
    let energy = (mass.sqr() + spatial_squared(p)).sqrt();
    boost([energy, p[0], p[1], p[2]], velocity(parent))
}

fn boost([energy, x, y, z]: P4, beta: [Interval; 3]) -> P4 {
    let p = [x, y, z];
    let beta_squared = spatial_squared(beta);
    if beta_squared.sup() == 0.0 {
        return [energy, p[0], p[1], p[2]];
    }
    let gamma = (Interval::ONE - beta_squared).sqrt().recip();
    let factor = gamma.sqr() / (gamma + 1.0);
    let beta_p = dot(beta, p);
    let spatial =
        std::array::from_fn::<_, 3, _>(|i| p[i] + beta[i] * (factor * beta_p + gamma * energy));
    let boosted = [
        gamma * (energy + beta_p),
        spatial[0],
        spatial[1],
        spatial[2],
    ];
    if beta_squared.contains(0.0) {
        let rest = [energy, p[0], p[1], p[2]];
        return std::array::from_fn(|i| boosted[i].convex_hull(rest[i]));
    }
    boosted
}

fn validated_output(incoming_energy: Interval, mass: Interval) -> P4 {
    // Conservation checks a rounded energy residual. One successor encloses
    // the exact difference that rounded into the admitted tolerance. Every
    // outgoing energy is positive and at most the rounded outgoing sum.
    let residual = (incoming_energy.max(Interval::ONE) * KINEMATIC_TOLERANCE)
        .sup()
        .next_up();
    let energy = Interval::new(0.0, (incoming_energy + residual).sup());
    // Invert the rounded mass-shell comparison and the rounded subtraction
    // E² - |p|². Each squared component is at most the rounded spatial sum.
    let tolerance = shell_tolerance(energy, mass).next_up();
    let squared = (energy.sqr() + tolerance).sup().next_up();
    let spatial = Interval::new(0.0, squared).sqrt().sup();
    let component = Interval::new(-spatial, spatial);
    [energy, component, component, component]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_mass_replaces_only_the_same_edges_lorentz_square() {
        let x = laddu_physics::vectors::Vec4::event("X");
        let y = laddu_physics::vectors::Vec4::event("Y");
        let scalar = laddu_expr::event_scalar("__laddu_proven_s_0");
        let source = (x.m2() + x.dot(&y) + scalar).to_graph();
        let (graph, inputs) = bind_invariant_masses(&source, &["X".into(), "Y".into()]).unwrap();
        assert_eq!(inputs, HashMap::from([("__laddu_proven_s_0_".into(), 0)]));
        let graph = graph.unwrap();
        let remaining = graph.reachable_post_order([graph.root()]);
        assert!(remaining.iter().any(|&id| matches!(graph.node(id), Some(ExprNode::EventScalar(name)) if name.as_ref() == "__laddu_proven_s_0")));
        assert!(remaining.iter().any(|&id| matches!(graph.node(id), Some(ExprNode::EventP4Component { name, .. }) if name.as_ref() == "Y")));
    }

    #[test]
    fn generated_mass_bounds_cover_a_validated_boosted_event() {
        let mass = 1.2_f64;
        let energy = 9.0_f64;
        let shell_offset = 0.9 * KINEMATIC_TOLERANCE * (1.0 + mass.powi(2) + energy.powi(2));
        let p4 = RealVec4::new(
            energy,
            (energy * energy - mass * mass - shell_offset).sqrt(),
            0.0,
            0.0,
        );
        validate_p4("X", p4, mass, 0).unwrap();
        let bounds = on_shell_squared(
            [
                Interval::new(0.0, 10.0),
                Interval::new(-10.0, 10.0),
                Interval::new(-10.0, 10.0),
                Interval::new(-10.0, 10.0),
            ],
            Interval::new(1.16, 1.23),
        );
        assert!(invariant_squared(point(p4)).subset(bounds));
        assert!(!bounds.contains(1.08_f64.powi(2)));
        assert!(!bounds.contains(1.36_f64.powi(2)));
    }

    #[test]
    fn seven_coordinate_boxes_enclose_replayed_scattering_and_decay() {
        use laddu_physics::quantum::ParticleProperties;
        for beam in [RealVec4::new(3., 0., 0., 3.), RealVec4::new(3., 3., 0., 0.)] {
            let particle = |m| ParticleProperties::unknown().with_mass(m);
            let mut channel = Channel::new("replayed cascade");
            channel
                .edge("beam")
                .properties(&particle(0.))
                .initial_p4(beam);
            channel
                .edge("target")
                .properties(&particle(1.))
                .initial_p4(RealVec4::new(1., 0., 0., 0.));
            channel
                .edge("X")
                .mass_proposal(MassProposal::uniform(1., 1.3));
            for (edge, m) in [("recoil", 1.), ("a", 0.2), ("b", 0.3)] {
                channel.edge(edge).properties(&particle(m));
            }
            channel
                .vertex("production")
                .incoming(["target", "beam"])
                .outgoing(["recoil", "X"])
                .generation(VertexProposal::t_exchange(
                    ("beam", "X"),
                    TDistribution::mixture([
                        (0.2, TComponent::Uniform),
                        (0.8, TComponent::Exponential { slope: 4.0 }),
                    ])
                    .with_limits(Some(-1.), Some(-0.7))
                    .unwrap(),
                ));
            channel.vertex("decay").incoming(["X"]).outgoing(["a", "b"]);
            let generator = ChannelGenerator::new(channel)
                .unwrap()
                .with_scalar("P", ScalarSource::uniform(0.2, 0.8))
                .unwrap()
                .with_scalar("angle", ScalarSource::uniform(0., PI))
                .unwrap();
            let plan = ProposalBounds::new(&generator).unwrap();
            assert_eq!(plan.domain.len(), 7);
            let edge = generator.edge_names.iter().position(|e| e == "X").unwrap();
            for index in 0..64 {
                let rng = |object| ProposalRng::new(derive_seed(17, 0, index, object));
                let near = |u: f64| Interval::new((u - 1e-9).max(0.), (u + 1e-9).min(1.));
                let mut domain = plan.domain.clone();
                domain[plan.masses[edge].unwrap()] = near(rng(1 + edge as u64).uniform());
                let mut scatter = rng(10000);
                let uniform = scatter.uniform() < 0.2;
                let u = scatter.uniform();
                // Here the configured [-1, -0.7] lies inside the physical support.
                // Replay the sampled transfer as a fraction of that interval.
                let slope_width = 4.0_f64 * 0.3;
                let fraction = if uniform {
                    u
                } else {
                    (u * slope_width.exp_m1()).ln_1p() / slope_width
                };
                domain[plan.angles[0][0]] = near(fraction);
                domain[plan.angles[0][1]] = near(scatter.uniform());
                let mut decay = rng(10001);
                domain[plan.angles[1][0]] = near(decay.uniform());
                domain[plan.angles[1][1]] = near(decay.uniform());
                for (i, scalar) in plan.scalars.iter().enumerate() {
                    let ScalarBounds::Uniform { coordinate, .. } = scalar else {
                        unreachable!()
                    };
                    domain[*coordinate] = near(rng(20000 + i as u64).uniform());
                }
                let event = generator.propose(index, 17, 0, None).unwrap();
                let bounds = plan.evaluate(&generator, &domain).unwrap().unwrap();
                assert!(bounds.weight.contains(event.proposal_weight));
                for (i, &p4) in event.p4s.iter().enumerate() {
                    for (actual, enclosure) in point(p4).into_iter().zip(bounds.p4s[i]) {
                        assert!(
                            actual.subset(enclosure),
                            "{}: {actual} outside {enclosure}",
                            generator.edge_names[i]
                        );
                        assert!(
                            enclosure.wid() < 1e-4,
                            "{}: {enclosure}",
                            generator.edge_names[i]
                        );
                    }
                }
                for (bound, value) in bounds.scalars.iter().zip(event.scalars) {
                    assert!(bound.contains(value));
                }
            }
        }
    }

    #[test]
    fn scattering_box_straddling_the_basis_switch_covers_both_frames() {
        use laddu_physics::vectors::RealVec3;
        let pz = Interval::new(0.8999, 0.9001);
        let px = (Interval::ONE - pz.sqr()).sqrt();
        // At theta=pi/2 and phi=0 the outgoing direction is the frame's x axis.
        let bounds = scattering_direction(
            [px, Interval::ZERO, pz],
            Interval::ZERO,
            Interval::ZERO,
            Interval::ONE,
        )
        .unwrap();
        for z_value in [pz.inf(), pz.sup()] {
            let z = RealVec3::new((1. - z_value * z_value).sqrt(), 0., z_value)
                .unit()
                .unwrap();
            let seed = if z.z.abs() < 0.9 {
                RealVec3::new(0., 0., 1.)
            } else {
                RealVec3::new(1., 0., 0.)
            };
            let x = seed.cross(&z).unit().unwrap();
            for (bound, component) in bounds.iter().zip([x.x, x.y, x.z]) {
                assert!(bound.contains(component));
            }
        }
    }

    #[test]
    fn rejection_decisions_use_the_enclosure_and_handle_ambiguity() {
        let mut rng = ProposalRng::new(17);
        assert_eq!(
            rejection_decision(Interval::ZERO, 1.0, &mut rng),
            Some(false)
        );
        assert_eq!(rejection_decision(Interval::ONE, 1.0, &mut rng), Some(true));
        assert_eq!(rejection_decision(unit_interval(), 1.0, &mut rng), None);
    }
}
