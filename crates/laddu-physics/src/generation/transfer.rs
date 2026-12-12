// Momentum-transfer proposal families.

#[derive(Clone, Debug, Serialize, Deserialize)]
/// A normalized component of a momentum-transfer proposal.
pub enum TComponent {
    /// Uniform density in `t`.
    Uniform,
    /// Density proportional to `exp(slope * t)`.
    Exponential {
        /// Exponential slope.
        slope: f64,
    },
    /// Pole-like density proportional to
    /// $`(\mathit{exchange\_mass}^2 - t)^{-\mathit{power}}`$.
    Pole {
        /// Mass of the exchanged pole.
        exchange_mass: f64,
        /// Power of the pole denominator.
        power: f64,
    },
    /// Piecewise-constant density supplied by a histogram.
    Histogram {
        /// Histogram defining the piecewise density.
        histogram: Histogram,
    },
}

impl TComponent {
    fn sample(&self, low: f64, high: f64, u: f64) -> LadduPhysicsResult<f64> {
        match *self {
            Self::Uniform => Ok(low + u * (high - low)),
            Self::Exponential { slope } => {
                if !slope.is_finite() {
                    return Err(LadduPhysicsError::invalid_value(
                        "exponential t slope",
                        "finite",
                        slope,
                    ));
                }
                if slope.abs() < 1e-10 {
                    return Ok(low + u * (high - low));
                }
                let width = high - low;
                Ok(low + (1.0 + u * (slope * width).exp_m1()).ln() / slope)
            }
            Self::Pole {
                exchange_mass,
                power,
            } => {
                if !exchange_mass.is_finite()
                    || exchange_mass < 0.0
                    || !power.is_finite()
                    || power <= 0.0
                {
                    return Err(LadduPhysicsError::invalid_relation(format!(
                        "pole mass and power must be finite, with nonnegative mass and positive power; got exchange_mass={exchange_mass}, power={power}"
                    )));
                }
                let a = exchange_mass * exchange_mass - high;
                let b = exchange_mass * exchange_mass - low;
                if a <= 0.0 {
                    return Err(LadduPhysicsError::invalid_relation(format!(
                        "pole singularity at {} lies in the physical t interval [{low}, {high}]",
                        exchange_mass * exchange_mass
                    )));
                }
                let x = if (power - 1.0).abs() < 1e-10 {
                    a * (b / a).powf(u)
                } else {
                    let k = 1.0 - power;
                    (a.powf(k) + u * (b.powf(k) - a.powf(k))).powf(1.0 / k)
                };
                Ok(exchange_mass * exchange_mass - x)
            }
            Self::Histogram { ref histogram } => {
                let density = Self::histogram_density(histogram)?;
                density.sample_with_unit(low, high, u).ok_or_else(|| {
                    LadduPhysicsError::invalid_relation(format!(
                        "histogram support does not overlap the physical t interval [{low}, {high}]"
                    ))
                })
            }
        }
    }

    fn density(&self, low: f64, high: f64, t: f64) -> LadduPhysicsResult<f64> {
        match *self {
            Self::Uniform => Ok(1.0 / (high - low)),
            Self::Exponential { slope } => {
                if !slope.is_finite() {
                    return Err(LadduPhysicsError::invalid_value(
                        "exponential t slope",
                        "finite",
                        slope,
                    ));
                }
                Ok(transfer_density::exponential_density(
                    slope,
                    high - low,
                    t - low,
                ))
            }
            Self::Pole {
                exchange_mass,
                power,
            } => {
                let a = exchange_mass * exchange_mass - high;
                let b = exchange_mass * exchange_mass - low;
                let x = exchange_mass * exchange_mass - t;
                if a <= 0.0 || power <= 0.0 {
                    return Err(LadduPhysicsError::invalid_relation(format!(
                        "invalid pole component for t interval [{low}, {high}]: exchange_mass={exchange_mass}, power={power}"
                    )));
                }
                Ok(transfer_density::pole_density(power, a, b, x))
            }
            Self::Histogram { ref histogram } => {
                let density = Self::histogram_density(histogram)?;
                if density.truncated_total(low, high) <= 0.0 {
                    return Err(LadduPhysicsError::invalid_relation(format!(
                        "histogram support does not overlap the physical t interval [{low}, {high}]"
                    )));
                }
                Ok(density.density_inclusive(low, high, t))
            }
        }
    }

    fn histogram_density(histogram: &Histogram) -> LadduPhysicsResult<PiecewiseDensity> {
        if histogram
            .counts()
            .iter()
            .any(|count| !count.is_finite() || *count < 0.0)
            || !histogram.total_weight().is_finite()
            || histogram.total_weight() <= 0.0
        {
            return Err(LadduPhysicsError::invalid_value(
                "histogram t-proposal counts",
                "finite and nonnegative with positive finite total weight",
                format!("{:?}", histogram.counts()),
            ));
        }
        PiecewiseDensity::from_histogram(histogram).map_err(|_| {
            LadduPhysicsError::invalid_value(
                "histogram t-proposal counts",
                "finite and nonnegative with positive finite total weight",
                format!("{:?}", histogram.counts()),
            )
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Mixture distribution for Mandelstam `t`.
pub struct TDistribution {
    components: Vec<(f64, TComponent)>,
    #[serde(default)]
    t_min: Option<f64>,
    #[serde(default)]
    t_max: Option<f64>,
}

impl TDistribution {
    /// Construct a uniform distribution in `t`.
    pub fn uniform() -> Self {
        Self::mixture([(1.0, TComponent::Uniform)])
    }

    /// Construct an exponential distribution in `t`.
    pub fn exponential(slope: f64) -> Self {
        Self::mixture([(1.0, TComponent::Exponential { slope })])
    }

    /// Construct a pole-like distribution in `t`.
    pub fn pole(exchange_mass: f64, power: f64) -> Self {
        Self::mixture([(
            1.0,
            TComponent::Pole {
                exchange_mass,
                power,
            },
        )])
    }

    /// Construct a histogram-backed distribution in `t`.
    pub fn histogram(histogram: Histogram) -> Self {
        Self::mixture([(1.0, TComponent::Histogram { histogram })])
    }

    /// Construct a weighted mixture of transfer-density components.
    pub fn mixture(components: impl IntoIterator<Item = (f64, TComponent)>) -> Self {
        Self {
            components: components.into_iter().collect(),
            t_min: None,
            t_max: None,
        }
    }

    /// Restrict this proposal to the intersection of these limits and the
    /// event-by-event physical t interval.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when a specified limit is non-finite or
    /// `t_min` is not less than `t_max`.
    ///
    /// # Panics
    ///
    /// Panics only if an option tested as present unexpectedly contains no
    /// value.
    pub fn with_limits(
        mut self,
        t_min: Option<f64>,
        t_max: Option<f64>,
    ) -> LadduPhysicsResult<Self> {
        if t_min.is_some_and(|value| !value.is_finite()) {
            return Err(LadduPhysicsError::invalid_value(
                "t_min",
                "finite when specified",
                t_min.unwrap(),
            ));
        }
        if t_max.is_some_and(|value| !value.is_finite()) {
            return Err(LadduPhysicsError::invalid_value(
                "t_max",
                "finite when specified",
                t_max.unwrap(),
            ));
        }
        if let (Some(t_min), Some(t_max)) = (t_min, t_max)
            && t_max <= t_min
        {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "t limits require t_min < t_max, got [{t_min}, {t_max}]"
            )));
        }
        self.t_min = t_min;
        self.t_max = t_max;
        Ok(self)
    }

    fn normalization(&self) -> LadduPhysicsResult<f64> {
        if self.components.is_empty() {
            return Err(LadduPhysicsError::invalid_length(
                "t-distribution components",
                "at least one",
                0,
            ));
        }
        if self
            .components
            .iter()
            .any(|(weight, _)| !weight.is_finite() || *weight <= 0.0)
        {
            return Err(LadduPhysicsError::invalid_value(
                "t-distribution mixture weights",
                "finite and positive",
                format!(
                    "{:?}",
                    self.components
                        .iter()
                        .map(|(weight, _)| weight)
                        .collect::<Vec<_>>()
                ),
            ));
        }
        let sum: f64 = self.components.iter().map(|(weight, _)| weight).sum();
        if !sum.is_finite() {
            return Err(LadduPhysicsError::invalid_relation(
                "transfer mixture weight sum must be finite",
            ));
        }
        Ok(sum)
    }

    fn sample(&self, low: f64, high: f64, rng: &mut ProposalRng) -> LadduPhysicsResult<(f64, f64)> {
        if !low.is_finite() || !high.is_finite() || high <= low {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "physical t interval must have finite bounds with low < high, got [{low}, {high}]"
            )));
        }
        let physical_low = low;
        let physical_high = high;
        let low = self.t_min.map_or(low, |t_min| low.max(t_min));
        let high = self.t_max.map_or(high, |t_max| high.min(t_max));
        if high <= low {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "configured t limits do not overlap the physical interval [{physical_low}, {physical_high}]"
            )));
        }
        let normalization = self.normalization()?;
        let choice = rng.uniform();
        let mut cumulative = 0.0;
        let mut selected = self.components.len() - 1;
        for (index, (weight, _)) in self.components.iter().enumerate() {
            cumulative += weight / normalization;
            if choice < cumulative {
                selected = index;
                break;
            }
        }
        let t = self.components[selected]
            .1
            .sample(low, high, rng.uniform())?;
        if !t.is_finite() {
            return Err(LadduPhysicsError::invalid_value(
                "sampled transfer",
                "finite",
                t,
            ));
        }
        // Inverse-CDF roundoff at either endpoint must respect the same
        // clipped support the proof partitions.
        let t = t.clamp(low, high);
        let mut density = 0.0;
        for (weight, component) in &self.components {
            let component_density = component.density(low, high, t)?;
            if !component_density.is_finite() || component_density < 0.0 {
                return Err(LadduPhysicsError::invalid_value(
                    "t-proposal component density",
                    "finite and nonnegative",
                    component_density,
                ));
            }
            density += weight / normalization * component_density;
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "t-proposal density",
                "finite and positive",
                density,
            ));
        }
        Ok((t, density))
    }

    fn proven_piecewise_regions(&self) -> usize {
        self.components
            .iter()
            .map(|(_, component)| match component {
                TComponent::Histogram { histogram } => histogram
                    .counts()
                    .iter()
                    .filter(|count| **count > 0.0)
                    .count(),
                _ => 1,
            })
            .sum::<usize>()
            .max(1)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Two-to-two scattering proposal based on a selected incoming/outgoing
/// momentum-transfer pairing.
pub struct TwoBodyScattering {
    incoming_edge: String,
    outgoing_edge: String,
    distribution: TDistribution,
}

/// Scattering kinematics and proposal correction on a transfer subdomain.
#[doc(hidden)]
pub struct ProvenScattering {
    /// Incoming edge that defines the CM polar axis.
    pub paired_in: usize,
    /// Outgoing edge whose angle is specified by the transfer.
    pub paired_out: usize,
    /// Outgoing CM momentum magnitude.
    pub momentum: Interval,
    /// Cosine of the scattering angle in the CM frame.
    pub cos_theta: Interval,
    /// Correction for the sampled transfer density.
    pub weight: Interval,
}

impl TwoBodyScattering {
    /// Checks whether the proposal has a uniform density contribution for certification.
    #[doc(hidden)]
    pub fn has_proven_uniform_floor(&self) -> bool {
        self.distribution
            .components
            .iter()
            .any(|(_, component)| matches!(component, TComponent::Uniform))
    }

    /// Enclose the scattering weight over the entire transfer support,
    /// including every component of the proposal mixture.
    #[doc(hidden)]
    pub fn proven_weight_from_uniform_floor(
        &self,
        root: Interval,
        incoming: [(&str, Interval); 2],
        outgoing: [(&str, Interval); 2],
    ) -> LadduPhysicsResult<Interval> {
        Ok(self
            .proven_scattering(root, incoming, outgoing, Interval::new(0., 1.))?
            .weight)
    }

    /// Enclose a fraction of the clipped physical transfer support, independent
    /// of which mixture component produced the sample.
    #[doc(hidden)]
    pub fn proven_scattering(
        &self,
        root: Interval,
        incoming: [(&str, Interval); 2],
        outgoing: [(&str, Interval); 2],
        fraction: Interval,
    ) -> LadduPhysicsResult<ProvenScattering> {
        let paired = |edges: [(&str, Interval); 2], name: &str| {
            edges
                .iter()
                .position(|(edge, _)| *edge == name)
                .ok_or_else(|| {
                    LadduPhysicsError::invalid_relation(format!("unknown t-pairing edge `{name}`"))
                })
        };
        let paired_in = paired(incoming, &self.incoming_edge)?;
        let paired_out = paired(outgoing, &self.outgoing_edge)?;
        let m1 = incoming[paired_in].1;
        let m3 = outgoing[paired_out].1;
        let p_in = proven_two_body_momentum(root, incoming[0].1, incoming[1].1);
        let p_out = proven_two_body_momentum(root, outgoing[0].1, outgoing[1].1);
        let e1 = (m1.sqr() + p_in.sqr()).sqrt();
        let e3 = (m3.sqr() + p_out.sqr()).sqrt();
        let center = m1.sqr() + m3.sqr() - 2.0 * e1 * e3;
        let span = 2.0 * p_in * p_out;
        let low = center - span;
        let high = center + span;
        let low = self
            .distribution
            .t_min
            .map_or(low, |limit| low.max(limit.into()));
        let high = self
            .distribution
            .t_max
            .map_or(high, |limit| high.min(limit.into()));
        let width = (high - low).intersection(Interval::new(0.0, f64::INFINITY));
        if width.is_empty() || width.sup() <= 0.0 {
            return Ok(ProvenScattering {
                paired_in,
                paired_out,
                momentum: p_out,
                cos_theta: Interval::EMPTY,
                weight: Interval::EMPTY,
            });
        }
        let t = (low + fraction * width).intersection(Interval::new(low.inf(), high.sup()));
        let cos_theta = if span.contains(0.0) {
            Interval::new(-1.0, 1.0)
        } else {
            ((t - center) / span).max((-1.0).into()).min(Interval::ONE)
        };
        let density = self.distribution.density_on_box(low, high, fraction, t)?;
        if density.inf() <= 0.0 && density.sup() > 0.0 {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "no positive transfer-mixture density floor for t in {t} on this box"
            )));
        }
        let weight = if density.sup() == 0. {
            Interval::EMPTY
        } else {
            Interval::ONE / ((16.0 * PI) * root * p_in * density)
        };
        Ok(ProvenScattering {
            paired_in,
            paired_out,
            momentum: p_out,
            cos_theta,
            weight,
        })
    }

    /// Construct a `t`-exchange proposal for the named edge pairing.
    pub fn t_exchange(
        pairing: (impl Into<String>, impl Into<String>),
        distribution: TDistribution,
    ) -> Self {
        Self {
            incoming_edge: pairing.0.into(),
            outgoing_edge: pairing.1.into(),
            distribution,
        }
    }
}

impl From<TwoBodyScattering> for VertexProposal {
    fn from(proposal: TwoBodyScattering) -> Self {
        Self::TwoBodyScattering { proposal }
    }
}

impl TwoBodyScattering {
    /// Propose outgoing two-body scattering kinematics.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the topology or configured edge
    /// pairing is invalid, the event is outside physical phase space, or the
    /// transfer distribution cannot be sampled.
    pub fn propose(
        &self,
        incoming: &[NamedMomentum<'_>],
        outgoing: &[NamedMass<'_>],
        rng: &mut ProposalRng,
    ) -> LadduPhysicsResult<ProposalResult> {
        if incoming.len() != 2 || outgoing.len() != 2 {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "two-body scattering requires two incoming and two outgoing edges, got {} incoming and {} outgoing",
                incoming.len(),
                outgoing.len()
            )));
        }
        let paired_in = incoming
            .iter()
            .position(|edge| edge.name == self.incoming_edge)
            .ok_or_else(|| {
                LadduPhysicsError::invalid_relation(format!(
                    "unknown incoming t-pairing edge `{}`",
                    self.incoming_edge
                ))
            })?;
        let paired_out = outgoing
            .iter()
            .position(|edge| edge.name == self.outgoing_edge)
            .ok_or_else(|| {
                LadduPhysicsError::invalid_relation(format!(
                    "unknown outgoing t-pairing edge `{}`",
                    self.outgoing_edge
                ))
            })?;
        let total = incoming[0].p4 + incoming[1].p4;
        let root_s = total.m()?;
        let beta = total.beta()?;
        let incoming_com = incoming[paired_in].p4.boost(&(-beta));
        // Invariant masses are best evaluated before the boost. In particular,
        // boosting a massless four-vector can leave a tiny negative m^2 from
        // floating-point cancellation.
        let m1 = incoming[paired_in].p4.m()?;
        let m2 = incoming[1 - paired_in].p4.m()?;
        let m3 = outgoing[paired_out].mass;
        let m4 = outgoing[1 - paired_out].mass;
        let p_in = two_body_momentum(root_s, m1, m2)?;
        let p_out = two_body_momentum(root_s, m3, m4)?;
        if p_in <= 0.0 {
            return Err(LadduPhysicsError::invalid_relation(
                "t exchange is undefined at the incoming threshold",
            ));
        }
        let e1 = (m1 * m1 + p_in * p_in).sqrt();
        let e3 = (m3 * m3 + p_out * p_out).sqrt();
        let center = m1 * m1 + m3 * m3 - 2.0 * e1 * e3;
        let span = 2.0 * p_in * p_out;
        let (t, q_t) = self
            .distribution
            .sample(center - span, center + span, rng)?;
        let cos_theta = ((t - center) / span).clamp(-1.0, 1.0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let (sin_phi, cos_phi) = azimuth::at(rng.uniform());
        let z = incoming_com.vec3().unit()?;
        let seed = if z.z.abs() < 0.9 {
            RealVec3::new(0.0, 0.0, 1.0)
        } else {
            RealVec3::new(1.0, 0.0, 0.0)
        };
        let x = seed.cross(&z).unit()?;
        let y = z.cross(&x);
        let direction = z * cos_theta + x * (sin_theta * cos_phi) + y * (sin_theta * sin_phi);
        let paired = on_shell(direction, p_out, m3).boost(&beta);
        let other = on_shell(-direction, p_out, m4).boost(&beta);
        let mut result = vec![RealVec4::new(0.0, 0.0, 0.0, 0.0); 2];
        result[paired_out] = paired;
        result[1 - paired_out] = other;
        Ok(ProposalResult {
            outgoing: result,
            weight: 1.0 / (16.0 * PI * root_s * p_in * q_t),
        })
    }

    /// Enclose the proposal correction for every two-body scattering point in
    /// the supplied mass box.
    #[doc(hidden)]
    pub fn proven_weight_bound(
        &self,
        root_s: Interval,
        incoming: [(&str, Interval); 2],
        outgoing: [(&str, Interval); 2],
    ) -> LadduPhysicsResult<Interval> {
        self.proven_weight_bound_for_transfer(root_s, incoming, outgoing, Interval::new(0.0, 1.0))
    }

    /// Enclose the proposal correction over a normalized transfer subdomain.
    ///
    /// `transfer` is expressed as a fraction of the configured physical
    /// transfer support, so `[0, 1]` reproduces the global bound. Restricting
    /// this fraction lets a branch-and-bound caller refine the transfer
    /// variable while retaining the exact angular enclosure.
    #[doc(hidden)]
    pub fn proven_weight_bound_for_transfer(
        &self,
        root_s: Interval,
        incoming: [(&str, Interval); 2],
        outgoing: [(&str, Interval); 2],
        transfer: Interval,
    ) -> LadduPhysicsResult<Interval> {
        let weight = self
            .proven_scattering(root_s, incoming, outgoing, transfer)?
            .weight;
        Ok(if weight.is_empty() {
            weight
        } else {
            Interval::new(0.0, weight.sup())
        })
    }

    #[doc(hidden)]
    pub fn proven_domain_metadata(&self) -> (usize, usize) {
        (2, self.distribution.proven_piecewise_regions())
    }
}

fn proven_two_body_momentum(parent: Interval, first: Interval, second: Interval) -> Interval {
    let parent_squared = parent.sqr();
    let radicand =
        (parent_squared - (first + second).sqr()) * (parent_squared - (first - second).sqr());
    radicand.max(Interval::ZERO).sqrt() / (2.0 * parent)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::generation::{AdaptiveTwoBodyDecay, MassProposal, ScalarSource};

    #[test]
    fn proposal_rng_sequence_is_stable() {
        let mut rng = ProposalRng::new(7);
        assert_eq!(
            (0..5).map(|_| rng.next_u64()).collect::<Vec<_>>(),
            [
                7_191_089_600_892_374_487,
                309_689_372_594_955_804,
                16_616_101_746_815_609_346,
                10_753_165_928_301_472_203,
                8_346_079_845_500_723_674,
            ]
        );
    }

    #[test]
    fn isotropic_decay_conserves_momentum_and_mass() {
        let proposal = VertexProposal::isotropic_decay();
        let incoming = [NamedMomentum {
            name: "x",
            p4: RealVec4::new(2.0, 0.3, -0.2, 1.0),
        }];
        let outgoing = [
            NamedMass {
                name: "a",
                mass: 0.2,
            },
            NamedMass {
                name: "b",
                mass: 0.4,
            },
        ];
        let result = proposal
            .propose(&incoming, &outgoing, &mut ProposalRng::new(7))
            .unwrap();
        let sum = result.outgoing[0] + result.outgoing[1];
        for (a, b) in [sum.e, sum.px, sum.py, sum.pz]
            .into_iter()
            .zip([2.0, 0.3, -0.2, 1.0])
        {
            assert!((a - b).abs() < 1e-12);
        }
        assert!((result.outgoing[0].m().unwrap() - 0.2).abs() < 1e-12);
        assert!((result.outgoing[1].m().unwrap() - 0.4).abs() < 1e-12);
        assert!(result.weight > 0.0);
    }

    #[test]
    fn t_mixture_samples_inside_physical_range() {
        let distribution = TDistribution::mixture([
            (1.0, TComponent::Uniform),
            (2.0, TComponent::Exponential { slope: 3.0 }),
            (
                1.0,
                TComponent::Pole {
                    exchange_mass: 1.0,
                    power: 2.0,
                },
            ),
        ]);
        let mut rng = ProposalRng::new(11);
        for _ in 0..100 {
            let (t, density) = distribution.sample(-2.0, -0.1, &mut rng).unwrap();
            assert!((-2.0..=-0.1).contains(&t));
            assert!(density.is_finite() && density > 0.0);
        }
    }

    #[test]
    fn t_distribution_limits_truncate_the_physical_interval() {
        let distribution = TDistribution::uniform()
            .with_limits(Some(-1.25), Some(-0.5))
            .unwrap();
        let mut rng = ProposalRng::new(13);
        for _ in 0..100 {
            let (t, density) = distribution.sample(-2.0, -0.1, &mut rng).unwrap();
            assert!((-1.25..=-0.5).contains(&t));
            assert!((density - 1.0 / 0.75).abs() < 1e-12);
        }
        assert!(
            TDistribution::uniform()
                .with_limits(Some(-0.5), Some(-1.0))
                .is_err()
        );
        assert!(
            distribution
                .sample(-3.0, -2.0, &mut ProposalRng::new(17))
                .is_err()
        );
    }

    #[test]
    fn t_exchange_conserves_momentum_and_is_on_shell() {
        let proposal =
            TwoBodyScattering::t_exchange(("beam", "x"), TDistribution::exponential(2.0));
        let incoming = [
            NamedMomentum {
                name: "beam",
                p4: RealVec4::new(1.5, 0.0, 0.0, 1.0),
            },
            NamedMomentum {
                name: "target",
                p4: RealVec4::new(1.5, 0.0, 0.0, -1.0),
            },
        ];
        let outgoing = [
            NamedMass {
                name: "x",
                mass: 0.5,
            },
            NamedMass {
                name: "r",
                mass: 0.7,
            },
        ];
        let result = proposal
            .propose(&incoming, &outgoing, &mut ProposalRng::new(19))
            .unwrap();
        let before = incoming[0].p4 + incoming[1].p4;
        let after = result.outgoing[0] + result.outgoing[1];
        assert!((before.e - after.e).abs() < 1e-12);
        assert!((before.px - after.px).abs() < 1e-12);
        assert!((before.py - after.py).abs() < 1e-12);
        assert!((before.pz - after.pz).abs() < 1e-12);
        assert!((result.outgoing[0].m().unwrap() - 0.5).abs() < 1e-12);
        assert!((result.outgoing[1].m().unwrap() - 0.7).abs() < 1e-12);
    }

    #[test]
    fn proven_scattering_bounds_cover_every_builtin_transfer_family() {
        let histogram =
            Histogram::new(vec![1.0, 0.0, 3.0, 2.0], vec![-8.0, -4.0, -2.0, -0.5, 0.0]).unwrap();
        let distributions = [
            TDistribution::uniform(),
            TDistribution::exponential(3.0),
            TDistribution::pole(1.0, 2.0),
            TDistribution::histogram(histogram.clone()),
            TDistribution::mixture([
                (0.2, TComponent::Uniform),
                (0.3, TComponent::Exponential { slope: 3.0 }),
                (
                    0.2,
                    TComponent::Pole {
                        exchange_mass: 1.0,
                        power: 2.0,
                    },
                ),
                (0.3, TComponent::Histogram { histogram }),
            ]),
        ];
        let incoming = [
            NamedMomentum {
                name: "beam",
                p4: RealVec4::new(1.5, 0.0, 0.0, 1.5),
            },
            NamedMomentum {
                name: "target",
                p4: RealVec4::new(1.5, 0.0, 0.0, -1.5),
            },
        ];
        let outgoing = [
            NamedMass {
                name: "x",
                mass: 0.5,
            },
            NamedMass {
                name: "r",
                mass: 0.7,
            },
        ];
        for (index, distribution) in distributions.into_iter().enumerate() {
            let proposal = TwoBodyScattering::t_exchange(("beam", "x"), distribution);
            let bound = proposal
                .proven_weight_bound(
                    Interval::from(3.0),
                    [
                        ("beam", Interval::from(0.0)),
                        ("target", Interval::from(0.0)),
                    ],
                    [("x", Interval::from(0.5)), ("r", Interval::from(0.7))],
                )
                .unwrap();
            let mut rng = ProposalRng::new(100 + index as u64);
            for _ in 0..2_000 {
                let sampled = proposal.propose(&incoming, &outgoing, &mut rng).unwrap();
                assert!(
                    bound.contains(sampled.weight),
                    "{bound} missed {}",
                    sampled.weight
                );
            }
        }
    }

    #[test]
    fn local_exponential_transfer_bound_tightens_on_high_t_branch() {
        let proposal =
            TwoBodyScattering::t_exchange(("beam", "x"), TDistribution::exponential(3.0));
        let incoming = [
            ("beam", Interval::from(0.0)),
            ("target", Interval::from(0.0)),
        ];
        let outgoing = [("x", Interval::from(0.5)), ("r", Interval::from(0.7))];
        let root_s = Interval::from(3.0);
        let global = proposal
            .proven_weight_bound_for_transfer(root_s, incoming, outgoing, Interval::new(0.0, 1.0))
            .unwrap();
        let high_t = proposal
            .proven_weight_bound_for_transfer(root_s, incoming, outgoing, Interval::new(0.5, 1.0))
            .unwrap();
        assert!(
            high_t.sup() < global.sup(),
            "{high_t} was not tighter than {global}"
        );
    }

    #[test]
    fn local_histogram_density_distinguishes_gaps_and_positive_bins() {
        let histogram =
            Histogram::new(vec![1.0, 0.0, 3.0, 2.0], vec![-8.0, -4.0, -2.0, -0.5, 0.0]).unwrap();
        let local_density = |distribution: TDistribution, lo, hi| {
            let t = Interval::new(lo, hi);
            distribution
                .density_on_box((-8.).into(), 0.0.into(), (t + 8.) / 8., t)
                .unwrap()
        };
        assert_eq!(
            local_density(TDistribution::histogram(histogram.clone()), -3.9, -2.1),
            Interval::ZERO
        );
        let positive = local_density(TDistribution::histogram(histogram.clone()), -1.9, -0.6);
        assert!(positive.inf() > 0.0);
        let mixture = TDistribution::mixture([
            (0.5, TComponent::Uniform),
            (0.5, TComponent::Histogram { histogram }),
        ]);
        let gap = local_density(mixture.clone(), -3.9, -2.1);
        assert!(gap.contains(0.5 / 8.));
        assert!(local_density(mixture, -1.9, -0.6).inf() > gap.sup());
        let left = Histogram::new(vec![1.0, 0.0], vec![-4.0, -2.0, 0.0]).unwrap();
        let right = Histogram::new(vec![0.0, 1.0], vec![-4.0, -2.0, 0.0]).unwrap();
        let complementary = TDistribution::mixture([
            (0.5, TComponent::Histogram { histogram: left }),
            (0.5, TComponent::Histogram { histogram: right }),
        ]);
        let both = local_density(complementary, -3.9, -0.1);
        assert!(both.inf() > 0. && both.contains(0.25));
    }

    #[test]
    fn local_mixture_bounds_enclose_sampled_densities_on_moving_support() {
        let hist = Histogram::new(vec![1., 0., 2.], vec![-4., -2., -1., 0.]).unwrap();
        for slope in [-4., -1e-10, 0., 1e-10, 4.] {
            for power in [0.7, 1., 1. + 2e-10, 2.] {
                let mixture = TDistribution::mixture([
                    (1., TComponent::Uniform),
                    (3., TComponent::Exponential { slope }),
                    (
                        2.,
                        TComponent::Pole {
                            exchange_mass: 0.4,
                            power,
                        },
                    ),
                    (
                        4.,
                        TComponent::Histogram {
                            histogram: hist.clone(),
                        },
                    ),
                ]);
                let mut rng = ProposalRng::new(61);
                for _ in 0..128 {
                    let lo = -3.9 + rng.uniform();
                    let hi = -0.7 + 0.6 * rng.uniform();
                    let (t, q) = mixture.sample(lo, hi, &mut rng).unwrap();
                    let fraction = (Interval::from(t) - lo) / (Interval::from(hi) - lo);
                    for delta in [0., 0.03] {
                        let low = Interval::new(lo - delta, lo + delta);
                        let high = Interval::new(hi - delta, hi + delta);
                        let local = low + fraction * (high - low);
                        let enclosure = mixture.density_on_box(low, high, fraction, local).unwrap();
                        assert!(
                            enclosure.contains(q),
                            "{q} outside {enclosure}, t={t}, slope={slope}, power={power}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_mixture_matches_the_normalized_exponential_and_pole_densities() {
        // Support [-2,0], a unit-mass pole, p=2: integral of (1-t)^-2 is 2/3.
        let mixture = TDistribution::mixture([
            (2., TComponent::Exponential { slope: 2. }),
            (
                3.,
                TComponent::Pole {
                    exchange_mass: 1.,
                    power: 2.,
                },
            ),
        ]);
        for t in [-2.0_f64, -1.0, -0.5, 0.0] {
            let expected = 0.4 * 2.0 * (2.0 * (t + 2.0)).exp() / 4.0_f64.exp_m1()
                + 0.6 * 1.5 / (1.0 - t).powi(2);
            let q = mixture
                .density_on_box((-2.).into(), 0.0.into(), ((t + 2.) / 2.).into(), t.into())
                .unwrap();
            assert!(q.contains(expected) && q.wid() < 1e-12);
        }
    }

    #[test]
    fn proven_massless_pole_rejects_a_domain_touching_the_singularity() {
        let proposal = TwoBodyScattering::t_exchange(("beam", "x"), TDistribution::pole(0.0, 1.0));
        assert!(
            proposal
                .proven_weight_bound(
                    Interval::from(3.0),
                    [
                        ("beam", Interval::from(0.0)),
                        ("target", Interval::from(0.0)),
                    ],
                    [("x", Interval::from(0.0)), ("r", Interval::from(0.0)),],
                )
                .is_err()
        );
    }

    #[test]
    fn adaptive_decay_preserves_the_phase_space_integral() {
        let incoming = [NamedMomentum {
            name: "parent",
            p4: RealVec4::new(2.0, 0.0, 0.0, 0.0),
        }];
        let outgoing = [
            NamedMass {
                name: "a",
                mass: 0.2,
            },
            NamedMass {
                name: "b",
                mass: 0.4,
            },
        ];
        let adaptive =
            AdaptiveTwoBodyDecay::new(Arc::from([1.0, 2.0, 8.0, 20.0, 8.0, 2.0, 1.0]), 0.2)
                .unwrap();
        let baseline = VertexProposal::isotropic_decay()
            .propose(&incoming, &outgoing, &mut ProposalRng::new(1))
            .unwrap()
            .weight;
        let mut rng = ProposalRng::new(2);
        let samples = 100_000;
        let mean = (0..samples)
            .map(|_| {
                adaptive
                    .propose(&incoming, &outgoing, &mut rng)
                    .unwrap()
                    .weight
            })
            .sum::<f64>()
            / samples as f64;
        assert!((mean / baseline - 1.0).abs() < 0.01);
    }

    #[test]
    fn proposal_failures_use_structured_physics_errors() {
        let empty = TDistribution::mixture([]);
        assert!(matches!(
            empty.normalization(),
            Err(LadduPhysicsError::InvalidLength { .. })
        ));

        assert!(matches!(
            MassProposal::fixed(2.0).propose(0.0, 1.0, &mut ProposalRng::new(0)),
            Err(LadduPhysicsError::InvalidValue { .. })
        ));

        assert!(matches!(
            VertexProposal::isotropic_decay().propose(&[], &[], &mut ProposalRng::new(0)),
            Err(LadduPhysicsError::InvalidRelation { .. })
        ));
    }

    #[test]
    fn histogram_t_component_truncates_to_the_physical_interval() {
        let histogram = Histogram::new(vec![1.0, 3.0], vec![-2.0, -1.0, 0.0]).unwrap();
        let distribution = TDistribution::histogram(histogram);
        let mut rng = ProposalRng::new(31);
        for _ in 0..100 {
            let (t, density) = distribution.sample(-1.5, -0.5, &mut rng).unwrap();
            assert!((-1.5..=-0.5).contains(&t));
            assert!(density.is_finite() && density > 0.0);
        }
    }

    #[test]
    fn scalar_sources_return_values_and_proposal_corrections() {
        let mut rng = ProposalRng::new(37);
        let constant = ScalarSource::constant(3.0).sample(&mut rng).unwrap();
        assert_eq!(constant.value, 3.0);
        assert_eq!(constant.weight, 1.0);

        let uniform = ScalarSource::uniform(-2.0, 4.0).sample(&mut rng).unwrap();
        assert!((-2.0..4.0).contains(&uniform.value));
        assert_eq!(uniform.weight, 6.0);

        let histogram = Histogram::new(vec![1.0, 2.0], vec![0.0, 1.0, 3.0]).unwrap();
        let sampled = ScalarSource::histogram(histogram).sample(&mut rng).unwrap();
        assert!((0.0..3.0).contains(&sampled.value));
        assert!(sampled.weight.is_finite() && sampled.weight > 0.0);
    }

    #[test]
    fn uniform_mass_truncates_to_the_allowed_interval() {
        let proposal = MassProposal::uniform(1.0, 2.0);
        let mut rng = ProposalRng::new(41);
        for _ in 0..100 {
            let result = proposal.propose(1.25, 1.75, &mut rng).unwrap();
            assert!((1.25..1.75).contains(&result.mass));
            assert_eq!(result.weight, 0.5);
        }
    }

    #[test]
    fn continuous_proposals_return_reciprocal_density_weights() {
        let mass = MassProposal::uniform(-1.0, 5.0);
        let mut rng = ProposalRng::new(43);
        for _ in 0..100 {
            let sampled = mass.propose(1.0, 3.0, &mut rng).unwrap();
            let density = mass.density(1.0, 3.0, sampled.mass).unwrap().unwrap();
            assert!((sampled.weight * density - 1.0).abs() < 1e-12);
        }

        let histogram = Histogram::new(vec![1.0, 3.0], vec![0.0, 1.0, 3.0]).unwrap();
        let source = ScalarSource::histogram(histogram.clone());
        for _ in 0..100 {
            let sampled = source.sample(&mut rng).unwrap();
            let density = PiecewiseDensity::from_histogram(&histogram)
                .unwrap()
                .density(0.0, 3.0, sampled.value);
            assert!((sampled.weight * density - 1.0).abs() < 1e-12);
        }
    }
}
