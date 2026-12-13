//! Proposal azimuths are fractions of a turn in [0, 1].
use maryada::{EnclosureOps, Interval, point};

pub(super) fn at(turn: f64) -> (f64, f64) {
    // Doubling is exact on this domain. Evaluating in half-turns keeps
    // quarter-turn axes exact, including zero components.
    point::sinpi_cospi(2.0 * turn)
}

/// Enclose the numerical proposal sine and cosine over an azimuth in turns.
#[doc(hidden)]
pub fn proven_azimuth(turn: Interval) -> (Interval, Interval) {
    let angle = turn * Interval::TAU;
    (angle.sin(), angle.cos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use maryada::IntervalOps;

    #[test]
    fn quarter_turns_have_exact_axes() {
        for (turn, expected) in [
            (0.0, (0.0, 1.0)),
            (0.25, (1.0, 0.0)),
            (0.5, (0.0, -1.0)),
            (0.75, (-1.0, 0.0)),
            (1.0, (0.0, 1.0)),
        ] {
            assert_eq!(at(turn), expected);
            for u in [turn.next_down(), turn, turn.next_up()] {
                if (0.0..=1.0).contains(&u) {
                    let (s, c) = at(u);
                    let (a, b) = proven_azimuth(Interval::from(u));
                    assert!(a.contains(s) && b.contains(c));
                }
            }
        }
    }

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
