//! Azimuths in turns. The numerical proposal and its proof use the same
//! reduced polynomial so the proof includes floating-point evaluation error.
use std::ops::{Add, Mul, Neg, Sub};

use maryada::{EnclosureOps, Interval, IntervalOps};

// TODO: Use maryada's paired point and interval sine/cosine in turns when available.
// Both paths can then share its quadrant reduction and polynomial kernels.
// See docs/azimuth-in-turns.md in maryada.
fn sin_cos<T>(turn: T, quadrant: usize) -> (T, T)
where
    T: Copy + From<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
    let r = (turn - T::from(quadrant as f64 * 0.25)) * T::from(std::f64::consts::TAU);
    let square = r * r;
    // Taylor series through degrees 17 and 18 on |r| <= pi/4.
    let horner = |coefficients: &[f64]| {
        coefficients
            .iter()
            .rev()
            .fold(T::from(0.0), |y, &a| T::from(a) + square * y)
    };
    let sin = r * horner(&[
        1.,
        -1. / 6.,
        1. / 120.,
        -1. / 5040.,
        1. / 362880.,
        -1. / 39916800.,
        1. / 6227020800.,
        -1. / 1307674368000.,
        1. / 355687428096000.,
    ]);
    let cos = horner(&[
        1.,
        -1. / 2.,
        1. / 24.,
        -1. / 720.,
        1. / 40320.,
        -1. / 3628800.,
        1. / 479001600.,
        -1. / 87178291200.,
        1. / 20922789888000.,
        -1. / 6402373705728000.,
    ]);
    match quadrant % 4 {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}

const CUTS: [f64; 6] = [0., 0.125, 0.375, 0.625, 0.875, 1.];

pub(super) fn at(turn: f64) -> (f64, f64) {
    let quadrant = CUTS[1..5].partition_point(|&cut| turn >= cut);
    let (s, c) = sin_cos(turn, quadrant);
    (s.clamp(-1., 1.), c.clamp(-1., 1.))
}

/// Enclose the numerical proposal sine and cosine over an azimuth in turns.
#[doc(hidden)]
pub fn proven_azimuth(turn: Interval) -> (Interval, Interval) {
    let range = Interval::new(-1., 1.);
    if turn.inf() == 0. && turn.sup() == 1. {
        return (range, range);
    }
    let mut sin = Interval::EMPTY;
    let mut cos = Interval::EMPTY;
    for (q, cuts) in CUTS.windows(2).enumerate() {
        let part = turn.intersection(Interval::new(cuts[0], cuts[1]));
        if !part.is_empty() {
            let (s, c) = sin_cos(part, q);
            sin = sin.convex_hull(s);
            cos = cos.convex_hull(c);
        }
    }
    let clamp = |x: Interval| x.max((-1.).into()).min(Interval::ONE);
    (clamp(sin), clamp(cos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn azimuth_boxes_cover_the_numerical_map_across_quadrants() {
        for i in 0..=256 {
            let turn = f64::from(i) / 256.;
            let (s, c) = at(turn);
            let phi = std::f64::consts::TAU * turn;
            assert!((s - phi.sin()).abs() <= 1e-15 && (c - phi.cos()).abs() <= 1e-15);
            let (sin_box, cos_box) =
                proven_azimuth(Interval::new((turn - 1e-8).max(0.), (turn + 1e-8).min(1.)));
            assert!(sin_box.contains(s) && cos_box.contains(c));
            assert!(sin_box.wid() < 2e-7 && cos_box.wid() < 2e-7);
        }
    }
}
