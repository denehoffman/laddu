//! Numerical transfer densities shared by scattering proposals and their proofs.
use std::ops::{Div, Mul};

use maryada::{EnclosureOps, Interval, IntervalOps};

use super::{LadduPhysicsError, LadduPhysicsResult, TComponent, TDistribution};

pub(super) trait DensityNumber:
    Copy + From<f64> + Mul<Output = Self> + Div<Output = Self>
{
    fn exponential(self) -> Self;
    fn exponential_minus_one(self) -> Self;
    fn log_normalization_ratio(self) -> Self;
    fn logarithm(self) -> Self;
}

// TODO: Use maryada's scalar exp, expm1, and log with enclosures of their rounded
// results when available. This replaces the direct libm calls and endpoint padding.
// See docs/point-function-enclosures.md in maryada.
impl DensityNumber for f64 {
    fn exponential(self) -> Self {
        libm::exp(self)
    }
    fn exponential_minus_one(self) -> Self {
        libm::expm1(self)
    }
    fn log_normalization_ratio(self) -> Self {
        self.logarithm()
    }
    fn logarithm(self) -> Self {
        libm::log(self)
    }
}

// The portable fdlibm exp, expm1 and log used above have error below one ulp.
// Allow two representable steps on each side to cover a change of spacing at
// a power of two. Arithmetic between these operations is outward rounded.
// See e_exp.c, s_expm1.c and e_log.c in https://netlib.org/fdlibm/.
fn include_point_rounding(value: Interval) -> Interval {
    if value.is_empty() {
        return value;
    }
    Interval::new(
        value.inf().next_down().next_down(),
        value.sup().next_up().next_up(),
    )
}

impl DensityNumber for Interval {
    fn exponential(self) -> Self {
        include_point_rounding(self.exp()).max(Interval::ZERO)
    }
    fn exponential_minus_one(self) -> Self {
        let result = include_point_rounding(maryada::expm1(self));
        // The numerical expm1 preserves the sign, including underflow to
        // signed zero. Retain that fact when the width bound reaches zero.
        if self.inf() >= 0.0 {
            result.max(Interval::ZERO)
        } else if self.sup() <= 0.0 {
            result.min(Interval::ZERO)
        } else {
            result
        }
    }
    fn log_normalization_ratio(self) -> Self {
        // Clipping gives b >= a. The rounded ratio b/a is at least one.
        self.logarithm().max(Interval::ZERO)
    }
    fn logarithm(self) -> Self {
        include_point_rounding(self.log())
    }
}

pub(super) fn exponential_density<T: DensityNumber>(slope: f64, width: T, offset: T) -> T {
    if slope.abs() < 1e-10 {
        return T::from(1.) / width;
    }
    let slope = T::from(slope);
    slope * (slope * offset).exponential() / (slope * width).exponential_minus_one()
}

pub(super) fn pole_density<T: DensityNumber>(power: f64, a: T, b: T, x: T) -> T {
    let log_ratio = (b / a).log_normalization_ratio();
    let k = 1. - power;
    if k.abs() < 1e-10 {
        return (T::from(-power) * x.logarithm()).exponential() / log_ratio;
    }
    // Scale the integral by a^(1-p) to avoid subtracting two nearby powers.
    let k = T::from(k);
    (T::from(power) * (a / x).logarithm()).exponential()
        / (a * ((k * log_ratio).exponential_minus_one() / k))
}

impl TDistribution {
    /// Range on successful samples. A zero upper endpoint proves a gap.
    pub(super) fn density_on_box(
        &self,
        low: Interval,
        high: Interval,
        fraction: Interval,
        t: Interval,
    ) -> LadduPhysicsResult<Interval> {
        let total = self.normalization()?;
        let width = (high - low).max(Interval::ZERO);
        // The coordinate is the fraction of the physical clipped support.
        // Both expressions enclose the rounded offset passed to density().
        let offset = (t - low).intersection(fraction * width);
        let mut sum = Interval::ZERO;
        let mut least_positive = f64::INFINITY;
        for (weight, component) in &self.components {
            let (range, positive_floor) = match component {
                TComponent::Uniform => {
                    let q = width.recip();
                    (q, q.inf())
                }
                TComponent::Exponential { slope } => {
                    if !slope.is_finite() {
                        return Err(LadduPhysicsError::invalid_relation(
                            "nonfinite exponential slope",
                        ));
                    }
                    let q = exponential_density(*slope, width, offset);
                    (q, q.inf())
                }
                TComponent::Pole {
                    exchange_mass,
                    power,
                } => {
                    if !exchange_mass.is_finite()
                        || *exchange_mass < 0.
                        || !power.is_finite()
                        || *power <= 0.
                    {
                        return Err(LadduPhysicsError::invalid_relation(
                            "invalid mass or power in pole transfer density",
                        ));
                    }
                    let pole = Interval::from(exchange_mass * exchange_mass);
                    let a = pole - high;
                    if a.sup() <= 0.0 {
                        return Err(LadduPhysicsError::invalid_relation(
                            "pole singularity in the transfer support",
                        ));
                    }
                    // Successful samples have a finite nonnegative density.
                    // Other components can still establish a floor while a
                    // wide mass box leaves the pole normalization unresolved.
                    let q = if a.inf() > 0.0 {
                        pole_density(*power, a, pole - low, pole - t)
                    } else {
                        Interval::new(0.0, f64::INFINITY)
                    };
                    (q, q.inf())
                }
                TComponent::Histogram { histogram } => {
                    TComponent::histogram_density(histogram)?.inclusive_density_bounds(low, high, t)
                }
            };
            if range.is_empty() {
                return Err(LadduPhysicsError::invalid_relation(
                    "unresolved transfer density on proposal box",
                ));
            }
            let probability = *weight / total;
            let contribution = probability * range.max(Interval::ZERO);
            sum += contribution;
            if contribution.sup() > 0. {
                least_positive = least_positive
                    .min((probability * Interval::from(positive_floor.max(0.))).inf());
            }
        }
        // At least one term contributed on every successful sample. This
        // retains a positive floor even across gaps in disjoint histograms.
        if sum.sup() > 0. {
            sum = sum.max(Interval::from(least_positive));
        }
        Ok(sum)
    }
}
