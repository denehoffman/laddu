use std::f64::consts::PI;

use laddu_expr::{Expr, ExprNode, ExprShape, atan2, complex};
use num::complex::Complex64;
use serde::{Deserialize, Serialize};

use super::is_real_scalar;
use crate::{
    LadduPhysicsError, LadduPhysicsResult,
    quantum::{L, M},
};

#[inline]
fn validate_finite_real(name: &str, value: f64) -> LadduPhysicsResult<()> {
    if !value.is_finite() {
        return Err(LadduPhysicsError::invalid_value(name, "finite", value));
    }
    Ok(())
}

#[inline]
fn validate_spherical_harmonic_quantum_numbers(l: L, m: M) -> LadduPhysicsResult<usize> {
    if !m.is_integer() {
        return Err(LadduPhysicsError::invalid_relation(format!(
            "m must be an integer, got {m}"
        )));
    }
    let abs_m = (m.doubled() / 2).unsigned_abs();

    if abs_m > l.value() {
        return Err(LadduPhysicsError::invalid_relation(format!(
            "|m| <= l, got l = {l}, m = {m}"
        )));
    }

    if l.value().checked_add(abs_m).is_none() {
        return Err(LadduPhysicsError::numeric_overflow(format!(
            "l + |m| for l = {l}, m = {m}"
        )));
    }

    Ok(abs_m as usize)
}

#[inline]
fn validate_blatt_weisskopf_l(l: L) -> LadduPhysicsResult<()> {
    if l.value() as usize > BLATT_WEISSKOPF_MAX_L {
        return Err(LadduPhysicsError::unsupported_value(
            "l",
            format!("l <= {BLATT_WEISSKOPF_MAX_L}"),
            l,
        ));
    }

    Ok(())
}

#[inline]
fn validate_q_r(q_r: &Expr) -> LadduPhysicsResult<()> {
    let shape = q_r.shape().map_err(|error| {
        LadduPhysicsError::custom(format!("q_r must be a scalar expression: {error}"))
    })?;
    if shape != ExprShape::Scalar {
        return Err(LadduPhysicsError::custom(format!(
            "q_r must be a scalar expression, got {shape}"
        )));
    }

    let graph = q_r.to_graph();
    if let Some(value) = graph.node(graph.root()).and_then(ExprNode::const_value) {
        if value.im != 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "q_r",
                "positive finite real",
                value,
            ));
        }
        validate_finite_real("q_r", value.re)?;
        if value.re <= 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "q_r", "positive", value.re,
            ));
        }
    }

    Ok(())
}

#[inline]
fn normalized_legendre_pos_m(l: usize, m: usize, x: Expr) -> Expr {
    // Carry the spherical harmonic normalization through the recurrence.
    let diagonal = (1..=m).fold((4.0 * PI).sqrt().recip(), |value, order| {
        let twice_order = 2.0 * order as f64;
        -value * ((twice_order + 1.0) / twice_order).sqrt()
    });
    let mut p_min_2 = if m == 0 {
        diagonal.into()
    } else {
        diagonal * (1.0 - x.powi(2)).csqrt().powi(m as i32)
    };
    if l == m {
        return p_min_2;
    }

    let mut p_min_1 = (2.0 * m as f64 + 3.0).sqrt() * &x * &p_min_2;
    let order = m as f64;

    for degree in (m + 2)..=l {
        let degree = degree as f64;
        let previous = degree - 1.0;
        let a = ((4.0 * degree * degree - 1.0) / ((degree - order) * (degree + order))).sqrt();
        let b =
            (((previous - order) * (previous + order)) / (4.0 * previous * previous - 1.0)).sqrt();
        let next = a * (&x * &p_min_1 - b * &p_min_2);
        p_min_2 = p_min_1;
        p_min_1 = next;
    }

    p_min_1
}

/// Construct the complex spherical harmonic $`Y_\ell^m(\theta,\phi)`$.
///
/// # Errors
///
/// Returns [`LadduPhysicsError`] when `l` or `m` cannot be converted to the
/// required quantum-number type, or when `m` is not an integer projection with
/// `|m| <= l`.
pub fn spherical_harmonic(
    l: impl TryInto<L>,
    m: impl TryInto<M>,
    costheta: impl Into<Expr>,
    phi: impl Into<Expr>,
) -> LadduPhysicsResult<Expr> {
    let l = l
        .try_into()
        .map_err(|_| LadduPhysicsError::ConversionError("L"))?;
    let m = m
        .try_into()
        .map_err(|_| LadduPhysicsError::ConversionError("M"))?;
    validate_spherical_harmonic_quantum_numbers(l, m)?;

    Ok(spherical_harmonic_expr(
        l.value() as usize,
        m.doubled() as isize / 2,
        costheta.into(),
        phi.into(),
    ))
}

#[inline(always)]
fn spherical_harmonic_expr(l: usize, m: isize, costheta: Expr, phi: Expr) -> Expr {
    let abs_m = m.unsigned_abs();

    let mut res = normalized_legendre_pos_m(l, abs_m, costheta);

    if m < 0 && !abs_m.is_multiple_of(2) {
        res = -res;
    }

    &res * (m as f64 * &phi).cos() + Complex64::I * res * (m as f64 * phi).sin()
}

/// Selects the Riemann sheet used for analytic continuation of two-body kinematic functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sheet {
    /// The physical sheet of the complex energy plane.
    Physical,
    /// The unphysical sheet obtained by flipping the sign of the channel momentum.
    Unphysical,
}

/// Construct the analytic two-body breakup momentum on a selected Riemann sheet.
pub fn q(s: impl Into<Expr>, mass1: impl Into<Expr>, mass2: impl Into<Expr>, sheet: Sheet) -> Expr {
    let s = s.into();
    let m1 = mass1.into();
    let m2 = mass2.into();
    let sp = (&m1 + &m2).powi(2);
    let sm = (m1 - m2).powi(2);
    let q_phys = ((&s - sp) * (&s - sm)).csqrt() / (2.0 * s.csqrt());

    match sheet {
        Sheet::Physical => q_phys,
        Sheet::Unphysical => -q_phys,
    }
}

/// Construct the two-body phase-space factor $`\rho(s) = 2q/\sqrt{s}`$.
pub fn rho(
    s: impl Into<Expr>,
    mass1: impl Into<Expr>,
    mass2: impl Into<Expr>,
    sheet: Sheet,
) -> Expr {
    let s = s.into();
    2.0 * q(s.clone(), mass1, mass2, sheet) / s.csqrt()
}

/// Construct the Chew-Mandelstam function for a two-body channel.
///
/// Real-valued invariant-mass-squared expressions use the upper rim $`s + i0`$.
pub fn chew_mandelstam(s: impl Into<Expr>, mass1: impl Into<Expr>, mass2: impl Into<Expr>) -> Expr {
    let s = s.into();
    let mass1 = mass1.into();
    let mass2 = mass2.into();
    let above_threshold = &s - (&mass1 + &mass2).powi(2);
    let above_pseudothreshold = &s - (&mass1 - &mass2).powi(2);
    let chi_plus = &above_threshold / &s;
    let a = above_threshold.csqrt();
    let b = above_pseudothreshold.csqrt();
    // With the two physical-sheet roots the log argument is (a + b)/(a - b),
    // or -(a + b)^2/(4 m1 m2). Evaluate its log without forming a negative
    // real argument whose signed zero can change during expression lowering.
    let cut_angle = if is_real_scalar(&s) {
        Expr::from(PI)
    } else {
        let im_s = s.imag();
        atan2(&im_s, -1.0) + atan2(&im_s, 1.0)
    };
    let log_ratio =
        2.0 * (&a + &b).clog() - (4.0 * &mass1 * &mass2).clog() - complex(0.0, cut_angle);
    let rho = &a * &b / s;
    (rho * log_ratio
        - &chi_plus * ((&mass2 - &mass1) / (&mass1 + &mass2)) * (&mass2 / mass1).clog())
        / PI
}

/// Selects which form of the Blatt-Weisskopf barrier factor is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BarrierKind {
    /// The full barrier factor, including threshold powers of $`q`$.
    Full,
    /// The tensor barrier factor, with the explicit $`q^\ell`$ dependence removed.
    Tensor,
}

/// Highest orbital angular momentum implemented by the Blatt-Weisskopf factors.
pub const BLATT_WEISSKOPF_MAX_L: usize = 8;

/// Default Blatt-Weisskopf radius parameter $`q_R`$ in GeV.
pub const QR_DEFAULT: f64 = 0.1973;

/// Construct a Blatt-Weisskopf factor with an explicit radius parameter.
///
/// # Errors
///
/// Returns [`LadduPhysicsError`] when `l` cannot be converted, exceeds
/// [`BLATT_WEISSKOPF_MAX_L`], `q_r` is not scalar, or a literal `q_r` is not
/// positive, finite, and real. For other expressions, the caller must keep
/// their values positive, finite, and real during evaluation.
pub fn blatt_weisskopf_custom(
    q: impl Into<Expr>,
    l: impl TryInto<L>,
    kind: BarrierKind,
    q_r: impl Into<Expr>,
) -> LadduPhysicsResult<Expr> {
    let q = q.into();
    let q_r = q_r.into();
    let l = l
        .try_into()
        .map_err(|_| LadduPhysicsError::ConversionError("L"))?;
    validate_blatt_weisskopf_l(l)?;
    validate_q_r(&q_r)?;
    let z = q.powi(2) / q_r.powi(2);
    let full = blatt_weisskopf_polynomial_expr(z, l);
    Ok(match kind {
        BarrierKind::Full => full,
        BarrierKind::Tensor => full / q.powi(l.value() as i32),
    })
}

/// Construct a Blatt-Weisskopf factor using [`QR_DEFAULT`].
///
/// # Errors
///
/// Returns [`LadduPhysicsError`] when `l` cannot be converted or exceeds
/// [`BLATT_WEISSKOPF_MAX_L`].
pub fn blatt_weisskopf(
    q: impl Into<Expr>,
    l: impl TryInto<L>,
    kind: BarrierKind,
) -> LadduPhysicsResult<Expr> {
    let q = q.into();
    let l = l
        .try_into()
        .map_err(|_| LadduPhysicsError::ConversionError("L"))?;
    validate_blatt_weisskopf_l(l)?;
    let q_r = Expr::from(QR_DEFAULT);
    validate_q_r(&q_r)?;
    let z = q.powi(2) / q_r.powi(2);
    let full = blatt_weisskopf_polynomial_expr(z, l);
    Ok(match kind {
        BarrierKind::Full => full,
        BarrierKind::Tensor => full / q.powi(l.value() as i32),
    })
}

#[inline(always)]
fn blatt_weisskopf_polynomial_expr(z: Expr, l: L) -> Expr {
    let value = match l.value() {
        0 => Complex64::new(1.0, 0.0).into(),
        1 => (2.0 * &z) / (z + 1.0),
        2 => (13.0 * z.powi(2)) / ((&z - 3.0).powi(2) + 9.0 * z),
        3 => (277.0 * z.powi(3)) / (z.powi(3) + 6.0 * z.powi(2) + 45.0 * z + 225.0),
        4 => {
            (12746.0 * z.powi(4))
                / (z.powi(4) + 10.0 * z.powi(3) + 135.0 * z.powi(2) + 1575.0 * z + 11025.0)
        }
        5 => {
            (998881.0 * z.powi(5))
                / (z.powi(5)
                    + 15.0 * z.powi(4)
                    + 315.0 * z.powi(3)
                    + 6300.0 * z.powi(2)
                    + 99225.0 * z
                    + 893025.0)
        }
        6 => {
            (118394977.0 * z.powi(6))
                / (z.powi(6)
                    + 21.0 * z.powi(5)
                    + 630.0 * z.powi(4)
                    + 18900.0 * z.powi(3)
                    + 496125.0 * z.powi(2)
                    + 9823275.0 * z
                    + 18261468225.0)
        }
        7 => {
            (19727003738.0 * z.powi(7))
                / (z.powi(7)
                    + 28.0 * z.powi(6)
                    + 1134.0 * z.powi(5)
                    + 47250.0 * z.powi(4)
                    + 1819125.0 * z.powi(3)
                    + 58939650.0 * z.powi(2)
                    + 1404728325.0 * z
                    + 18261468225.0)
        }
        8 => {
            (4392846440677.0 * z.powi(8))
                / (z.powi(8)
                    + 36.0 * z.powi(7)
                    + 1890.0 * z.powi(6)
                    + 103950.0 * z.powi(5)
                    + 5457375.0 * z.powi(4)
                    + 255405150.0 * z.powi(3)
                    + 9833098275.0 * z.powi(2)
                    + 273922023375.0 * z
                    + 4108830350625.0)
        }
        _ => {
            unreachable!("l must be validated before calling blatt_weisskopf_polynomial_expr")
        }
    };

    value.csqrt()
}

#[cfg(test)]
mod test {
    use std::f64::consts::PI;

    use approx::assert_relative_eq;
    use laddu_compile::{CompileOptions, CompiledModel};
    use laddu_expr::{parameters::Parameter, vector};
    use laddu_runtime::{
        CpuBackend,
        interval::{EnclosureOps, Interval, IntervalModel, IntervalOps},
    };
    use num::complex::Complex64;

    use super::*;
    use crate::{
        channel::Channel,
        l, m,
        vectors::{RealVec4, Vec3},
    };

    const EPS: f64 = 1.0e-12;
    const LOOSE_EPS: f64 = 1.0e-8;

    fn evaluate(expr: Expr) -> Complex64 {
        let model =
            CompiledModel::from_expr_with_options(&expr, &CompileOptions::without_optimizations())
                .unwrap();
        let params = model.params().default_values();
        CpuBackend.prepare(&model).evaluate(&params).unwrap()
    }

    fn assert_complex_relative_eq(actual: Complex64, expected: Complex64, epsilon: f64) {
        assert_relative_eq!(actual.re, expected.re, epsilon = epsilon);
        assert_relative_eq!(actual.im, expected.im, epsilon = epsilon);
    }

    #[test]
    fn chew_mandelstam_is_finite_through_the_two_body_threshold() {
        let threshold = 1.0;
        let s = laddu_expr::event_scalar("s");
        let expression = chew_mandelstam(s, 0.5, 0.5);
        let model = CompiledModel::from_expr(&expression).unwrap();
        let plan = CpuBackend.prepare(&model);
        let parameters = model.params().default_values();
        for s in [0.75, threshold, 1.25] {
            let x: f64 = 1.0 - threshold / s;
            let expected = if x >= 0.0 {
                let rho = x.sqrt();
                Complex64::new(rho * ((1.0 + rho) / (1.0 - rho)).ln() / PI, -rho)
            } else {
                let eta = (-x).sqrt();
                Complex64::from(eta * (1.0 - 2.0 * eta.atan() / PI))
            };
            let event = std::collections::HashMap::from([("s".to_owned(), s)]);
            assert_complex_relative_eq(
                plan.evaluate_with_event(&parameters, &event).unwrap(),
                expected,
                EPS,
            );
        }
        for imaginary in [-0.01, 0.01] {
            let s = Complex64::new(1.25, imaginary);
            let rho = (Complex64::ONE - 1.0 / s).sqrt();
            let expected = rho * ((rho + 1.0) / (rho - 1.0)).ln() / PI;
            assert_complex_relative_eq(evaluate(chew_mandelstam(s, 0.5, 0.5)), expected, EPS);
        }
    }

    #[test]
    fn chew_mandelstam_bounds_select_the_upper_rim_for_real_s() {
        let s = laddu_expr::event_scalar("s");
        let expression = chew_mandelstam(s, 0.585, 0.61);
        let model = CompiledModel::from_expr(&expression).unwrap();
        let bounds = IntervalModel::prepare(&model)
            .unwrap()
            .bounds(&[], &[Interval::new(1.44, 1.45)])
            .unwrap();
        assert!(bounds.im.sup() < 0.0, "{}", bounds.im);
    }

    fn p4(px: f64, py: f64, pz: f64, e: f64) -> crate::vectors::Vec4 {
        RealVec4::new(e, px, py, pz).into()
    }

    fn expected_spherical_harmonic(l: usize, m: isize, costheta: f64, phi: f64) -> Complex64 {
        match (l, m) {
            (0, 0) => Complex64::from(f64::sqrt(1.0 / (4.0 * PI))),
            (1, -1) => Complex64::from_polar(
                f64::sqrt(3.0 / (8.0 * PI)) * f64::sin(f64::acos(costheta)),
                -phi,
            ),
            (1, 0) => Complex64::from(f64::sqrt(3.0 / (4.0 * PI)) * costheta),
            (1, 1) => Complex64::from_polar(
                -f64::sqrt(3.0 / (8.0 * PI)) * f64::sin(f64::acos(costheta)),
                phi,
            ),
            (2, -2) => Complex64::from_polar(
                f64::sqrt(15.0 / (32.0 * PI)) * f64::sin(f64::acos(costheta)).powi(2),
                -2.0 * phi,
            ),
            (2, -1) => Complex64::from_polar(
                f64::sqrt(15.0 / (8.0 * PI)) * f64::sin(f64::acos(costheta)) * costheta,
                -phi,
            ),
            (2, 0) => {
                Complex64::from(f64::sqrt(5.0 / (16.0 * PI)) * (3.0 * costheta.powi(2) - 1.0))
            }
            (2, 1) => Complex64::from_polar(
                -f64::sqrt(15.0 / (8.0 * PI)) * f64::sin(f64::acos(costheta)) * costheta,
                phi,
            ),
            (2, 2) => Complex64::from_polar(
                f64::sqrt(15.0 / (32.0 * PI)) * f64::sin(f64::acos(costheta)).powi(2),
                2.0 * phi,
            ),
            _ => unreachable!("test only covers l <= 2"),
        }
    }

    #[test]
    fn spherical_harmonics_remain_normalized_at_high_order() {
        // Equatorial Y_l^l from DLMF 14.30.3, using the exact central binomial coefficient.
        for (degree, expected) in [(90, 0.924_878_466_407_883_5), (200, 1.127_941_485_749_501)] {
            let harmonic = spherical_harmonic(degree, degree, 0.0, 0.0).unwrap();
            assert_complex_relative_eq(evaluate(harmonic), Complex64::from(expected), EPS);
        }

        // Independent value from differentiating the exact Legendre polynomial.
        let harmonic = spherical_harmonic(100, 90, 1.0 / 3.0, 0.0).unwrap();
        assert_complex_relative_eq(
            evaluate(harmonic),
            Complex64::from(-0.157_069_893_477_732_06),
            EPS,
        );
    }

    #[test]
    fn spherical_harmonics_match_known_values() {
        let modes = [
            (l!(0), m!(0)),
            (l!(1), m!(-1)),
            (l!(1), m!(0)),
            (l!(1), m!(1)),
            (l!(2), m!(-2)),
            (l!(2), m!(-1)),
            (l!(2), m!(0)),
            (l!(2), m!(1)),
            (l!(2), m!(2)),
        ];
        let costhetas = [-1.0, -0.8, -0.3, 0.0, 0.3, 0.8, 1.0];
        let phis = [0.0, 0.3, 0.5, 0.8, 1.0].map(|v| v * 2.0 * PI);

        for (l, m) in modes {
            for costheta in costhetas {
                for phi in phis {
                    let expected = expected_spherical_harmonic(
                        l.value() as usize,
                        m.doubled() as isize / 2,
                        costheta,
                        phi,
                    );

                    assert_complex_relative_eq(
                        evaluate(spherical_harmonic(l, m, costheta, phi).unwrap()),
                        expected,
                        EPS,
                    );
                }
            }
        }
    }

    #[test]
    fn spherical_harmonic_accepts_vertex_angle_expressions() {
        let mut channel = Channel::new("decay");
        channel.edge("x").p4(p4(0.0, 0.0, 0.0, 2.0));
        channel.edge("a").p4(p4(1.0, 0.0, 0.0, 1.0));
        channel.edge("b").p4(p4(-1.0, 0.0, 0.0, 1.0));
        channel
            .vertex("x_decay")
            .incoming(["x"])
            .outgoing(["a", "b"])
            .validate()
            .unwrap();
        let vertex = channel.get_vertex("x_decay").unwrap();
        let costheta = vertex.costheta("a", Vec3::z(), Vec3::y()).unwrap();
        let phi = vertex.phi("a", Vec3::z(), Vec3::y()).unwrap();

        assert_complex_relative_eq(
            evaluate(spherical_harmonic(l!(1), m!(1), costheta, phi).unwrap()),
            evaluate(spherical_harmonic(l!(1), m!(1), 0.0, 0.0).unwrap()),
            EPS,
        );
    }

    #[test]
    fn two_body_kinematics_match_known_values() {
        let m1 = 0.51;
        let m2 = 0.62;
        let s = 1.3;
        let m = f64::sqrt(s);

        assert_complex_relative_eq(evaluate(Expr::from(m1) + m2), 1.13.into(), EPS);
        assert_complex_relative_eq(evaluate((&Expr::from(m1) + m2).powi(2)), 1.2769.into(), EPS);
        assert_complex_relative_eq(
            evaluate((&Expr::from(m1) - m2).powi(2).sqrt()),
            0.11.into(),
            EPS,
        );
        assert_complex_relative_eq(evaluate((&Expr::from(m1) - m2).powi(2)), 0.0121.into(), EPS);
        assert_complex_relative_eq(
            evaluate(1.0 - (&Expr::from(m1) + m2).powi(2) / s),
            0.01776923076923098.into(),
            EPS,
        );
        assert_complex_relative_eq(
            evaluate(1.0 - (&Expr::from(m1) - m2).powi(2) / s),
            0.9906923076923076.into(),
            EPS,
        );

        let rho_expected = Complex64::new(0.13267946426138, 0.0);
        assert_complex_relative_eq(
            evaluate(rho(Complex64::from(s), m1, m2, Sheet::Physical)),
            rho_expected,
            EPS,
        );

        let q_expected = Complex64::new(0.3954823004889093, 0.0);
        assert_complex_relative_eq(
            evaluate(q(Complex64::from(1.44), 0.4, 0.5, Sheet::Physical)),
            q_expected,
            EPS,
        );
        assert_complex_relative_eq(
            evaluate(q(1.44, 0.4, 0.5, Sheet::Unphysical)),
            -q_expected,
            EPS,
        );

        assert_complex_relative_eq(
            evaluate(rho(m.powi(2), 1.23, 0.62, Sheet::Physical)),
            Complex64::new(0.0, 1.0795209736472833),
            EPS,
        );
        assert_complex_relative_eq(
            evaluate(q(1.44, 1.4, 1.5, Sheet::Physical)),
            Complex64::new(0.0, 1.3154464282347478),
            EPS,
        );
    }

    #[test]
    fn blatt_weisskopf_matches_known_values() {
        let above_expected = [
            (l!(0), 1.0),
            (l!(1), 1.2654752018685698),
            (l!(2), 2.375285855793918),
            (l!(3), 5.62658768678507),
            (l!(4), 12.747554064467208),
        ];

        let below_expected = [
            (l!(0), 1.0),
            (l!(1), 1.430394249144933),
            (l!(2), 3.724659004227952),
            (l!(3), 17.689297320491015),
            (l!(4), 124.05258418258987),
            (l!(5), 1138.5868292398761),
            (l!(6), 6211.480561374802),
            (l!(7), 172727.17381791578),
            (l!(8), 2630882.804294494),
        ];

        for (l, expected_re) in above_expected {
            assert_complex_relative_eq(
                evaluate(
                    blatt_weisskopf(q(1.44, 0.4, 0.5, Sheet::Physical), l, BarrierKind::Full)
                        .unwrap(),
                ),
                Complex64::new(expected_re, 0.0),
                LOOSE_EPS,
            );
            assert_complex_relative_eq(
                evaluate(
                    blatt_weisskopf_custom(
                        q(1.44, 0.4, 0.5, Sheet::Physical),
                        l,
                        BarrierKind::Full,
                        QR_DEFAULT,
                    )
                    .unwrap(),
                ),
                Complex64::new(expected_re, 0.0),
                LOOSE_EPS,
            );
        }

        for (l, expected_re) in below_expected {
            assert_complex_relative_eq(
                evaluate(
                    blatt_weisskopf(q(1.44, 1.4, 1.5, Sheet::Physical), l, BarrierKind::Full)
                        .unwrap(),
                ),
                Complex64::new(expected_re, 0.0),
                LOOSE_EPS,
            );
        }
    }

    #[test]
    fn tensor_barrier_is_full_barrier_with_explicit_q_power_removed() {
        let q = Complex64::new(0.3, 0.2);

        for l_raw in 0..=BLATT_WEISSKOPF_MAX_L {
            let l = L::try_from(l_raw).unwrap();
            let full = blatt_weisskopf(q, l, BarrierKind::Full).unwrap();
            let tensor = blatt_weisskopf(q, l, BarrierKind::Tensor).unwrap();

            assert_complex_relative_eq(
                evaluate(tensor) * q.powu(l_raw as u32),
                evaluate(full),
                LOOSE_EPS,
            );
        }

        let tensor_l0_at_threshold =
            blatt_weisskopf(Complex64::new(0.0, 0.0), l!(0), BarrierKind::Tensor).unwrap();
        assert_complex_relative_eq(
            evaluate(tensor_l0_at_threshold),
            Complex64::new(1.0, 0.0),
            EPS,
        );
    }

    #[test]
    fn blatt_weisskopf_accepts_parameter_q_r_and_propagates_gradient() {
        let q_value = 0.3;
        let q_r_value = 0.4;
        let q_r = Parameter::free("q_r").with_initial(q_r_value);
        let expression = blatt_weisskopf_custom(q_value, l!(1), BarrierKind::Full, q_r).unwrap();
        let model = CompiledModel::from_expr(&expression).unwrap();
        let params = model.params().default_values();
        let result = CpuBackend
            .prepare(&model)
            .evaluate_with_gradient(&params)
            .unwrap();

        let z = q_value.powi(2) / q_r_value.powi(2);
        let expected_value = (2.0 * z / (1.0 + z)).sqrt();
        let expected_gradient = -expected_value / (q_r_value * (1.0 + z));
        assert_relative_eq!(result.value().re, expected_value, epsilon = EPS);
        assert_relative_eq!(result.value().im, 0.0, epsilon = EPS);
        assert_relative_eq!(result.gradient()[0].re, expected_gradient, epsilon = EPS);
        assert_relative_eq!(result.gradient()[0].im, 0.0, epsilon = EPS);
    }

    #[test]
    fn constructors_reject_invalid_static_configuration() {
        assert!(spherical_harmonic(l!(1), m!(2), 0.0, 0.0).is_err());
        assert!(spherical_harmonic(l!(1), m!(1 / 2), 0.0, 0.0).is_err());
        assert!(blatt_weisskopf(1.0, BLATT_WEISSKOPF_MAX_L + 1, BarrierKind::Full).is_err());
        assert!(blatt_weisskopf_custom(1.0, l!(0), BarrierKind::Full, 0.0).is_err());
        assert!(blatt_weisskopf_custom(1.0, l!(0), BarrierKind::Full, f64::NAN).is_err());
        let non_scalar_error = blatt_weisskopf_custom(1.0, l!(0), BarrierKind::Full, vector([1.0]))
            .unwrap_err()
            .to_string();
        assert!(non_scalar_error.contains("q_r must be a scalar expression"));
        assert!(
            blatt_weisskopf_custom(1.0, l!(0), BarrierKind::Full, Complex64::new(1.0, 0.1),)
                .is_err()
        );
    }
}
