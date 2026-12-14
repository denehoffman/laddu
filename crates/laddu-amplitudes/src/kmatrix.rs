use std::collections::HashSet;

use crate::{KMatrixError, KMatrixResult};
use laddu_expr::{
    Expr, ExprId, ExprNode, ExprShape, block, concatenate, diag, eye, matmul, matrix_from_flat,
    matvec, solve, vector, zeros,
};
use laddu_physics::{
    LadduPhysicsError,
    math::{BarrierKind, Sheet, blatt_weisskopf_custom, q},
    quantum::L,
};

/// Constructs channel-by-pole Blatt-Weisskopf barrier ratios.
///
/// # Errors
///
/// Returns [`KMatrixError`] when inputs have incompatible shapes, contain no
/// channels or poles, `l` is invalid, `q_r` is not scalar, or a literal
/// `q_r` is not positive, finite, and real. For other expressions, the caller
/// must keep their values positive, finite, and real during evaluation.
pub fn blatt_weisskopf_barriers(
    s: impl Into<Expr>,
    channel_mass_1: impl Into<Expr>,
    channel_mass_2: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    l: impl TryInto<L>,
    q_r: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    let s = s.into();
    let channel_mass_1 = channel_mass_1.into();
    let channel_mass_2 = channel_mass_2.into();
    let pole_masses = pole_masses.into();
    let q_r = q_r.into();
    let l = l
        .try_into()
        .map_err(|_| LadduPhysicsError::ConversionError("L"))?;

    if q_r.shape()? != ExprShape::Scalar {
        return Err(KMatrixError::InvalidShape(format!(
            "q_r must be scalar, got {}",
            q_r.shape()?
        )));
    }

    if s.shape()? != ExprShape::Scalar {
        return Err(KMatrixError::InvalidShape(format!(
            "s must be scalar, got {}",
            s.shape()?
        )));
    }
    let ExprShape::Vector { len: channels } = channel_mass_1.shape()? else {
        return Err(KMatrixError::InvalidShape(format!(
            "channel_mass_1 must be a vector, got {}",
            channel_mass_1.shape()?
        )));
    };
    if channel_mass_2.shape()? != (ExprShape::Vector { len: channels }) {
        return Err(KMatrixError::InvalidShape(format!(
            "channel_mass_2 must be vector[{channels}], got {}",
            channel_mass_2.shape()?
        )));
    }
    let ExprShape::Vector { len: poles } = pole_masses.shape()? else {
        return Err(KMatrixError::InvalidShape(format!(
            "pole_masses must be a vector, got {}",
            pole_masses.shape()?
        )));
    };
    if channels == 0 || poles == 0 {
        return Err(KMatrixError::InvalidShape(
            "barrier matrices require at least one channel and one pole".into(),
        ));
    }

    let mut elements = Vec::with_capacity(channels * poles);
    for channel in 0..channels {
        let mass_1 = channel_mass_1.component(channel);
        let mass_2 = channel_mass_2.component(channel);
        let q_s = q(&s, &mass_1, &mass_2, Sheet::Physical);
        let numerator = blatt_weisskopf_custom(q_s, l, BarrierKind::Full, &q_r)?;
        for pole in 0..poles {
            let pole_mass = pole_masses.component(pole);
            let q_pole = q(pole_mass.powi(2), &mass_1, &mass_2, Sheet::Physical);
            let denominator = blatt_weisskopf_custom(q_pole, l, BarrierKind::Full, &q_r)?;
            elements.push(&numerator / denominator);
        }
    }
    Ok(matrix_from_flat(channels, poles, elements)?)
}

/// Constructs the pole contribution to a coupled-channel K matrix.
///
/// # Errors
///
/// Returns [`KMatrixError`] when scalar, vector, or matrix input shapes are
/// inconsistent or contain no channels or poles.
pub fn k_matrix(
    s: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    couplings: impl Into<Expr>,
    barriers: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    pole_expression(
        s.into(),
        pole_masses.into(),
        couplings.into(),
        barriers.into(),
        None,
        None,
    )
}

/// Constructs a coupled-channel K matrix with a non-pole background.
///
/// # Errors
///
/// Returns [`KMatrixError`] when input shapes are inconsistent, contain no
/// channels or poles, or `background` is not channel-by-channel.
pub fn k_matrix_with_background(
    s: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    couplings: impl Into<Expr>,
    barriers: impl Into<Expr>,
    background: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    pole_expression(
        s.into(),
        pole_masses.into(),
        couplings.into(),
        barriers.into(),
        Some(background.into()),
        None,
    )
}

/// Constructs a coupled-channel production vector from pole terms.
///
/// # Errors
///
/// Returns [`KMatrixError`] when input shapes are inconsistent or contain no
/// channels or poles.
pub fn p_vector(
    s: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    production: impl Into<Expr>,
    couplings: impl Into<Expr>,
    barriers: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    pole_expression(
        s.into(),
        pole_masses.into(),
        couplings.into(),
        barriers.into(),
        None,
        Some(production.into()),
    )
}

/// Constructs a production vector with a non-pole background.
///
/// # Errors
///
/// Returns [`KMatrixError`] when input shapes are inconsistent, contain no
/// channels or poles, or `background` has the wrong channel length.
pub fn p_vector_with_background(
    s: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    production: impl Into<Expr>,
    couplings: impl Into<Expr>,
    barriers: impl Into<Expr>,
    background: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    pole_expression(
        s.into(),
        pole_masses.into(),
        couplings.into(),
        barriers.into(),
        Some(background.into()),
        Some(production.into()),
    )
}

struct PoleFactors {
    s: Expr,
    pole_masses: Expr,
    g: Expr,
    background: Option<Expr>,
    production: Option<Expr>,
}

// Keep K and P evaluable as ordinary expressions. The finite pole factors
// are separate from the reciprocals used by those standalone expressions.
fn pole_expression(
    s: Expr,
    pole_masses: Expr,
    couplings: Expr,
    barriers: Expr,
    background: Option<Expr>,
    production: Option<Expr>,
) -> KMatrixResult<Expr> {
    let (channels, poles) = validate_pole_inputs(&s, &pole_masses, &couplings, &barriers)?;
    if let Some(production) = &production {
        validate_shape(production, ExprShape::Vector { len: poles }, "production")?;
    }
    if let Some(background) = &background {
        if production.is_some() {
            validate_shape(
                background,
                ExprShape::Vector { len: channels },
                "P background",
            )?;
        } else {
            validate_shape(background, channel_matrix(channels), "K background")?;
        }
    }

    let g = matrix_from_flat(
        channels,
        poles,
        (0..channels).flat_map(|channel| {
            let (couplings, barriers) = (&couplings, &barriers);
            (0..poles).map(move |pole| {
                couplings.matrix_element(channel, pole) * barriers.matrix_element(channel, pole)
            })
        }),
    )?;
    let inverse_d =
        diag(&vector((0..poles).map(|pole| {
            1.0 / (pole_masses.component(pole).powi(2) - &s)
        })))?;
    let expression = if let Some(production) = &production {
        let resonant = matvec(&g, matvec(inverse_d, production));
        match &background {
            Some(background) => vector(
                (0..channels)
                    .map(|channel| resonant.component(channel) + background.component(channel)),
            ),
            None => resonant,
        }
    } else {
        let resonant = matmul(&g, matmul(inverse_d, g.transpose()?));
        match &background {
            Some(background) => add_square_matrices(&resonant, background, channels)?,
            None => resonant,
        }
    };
    Ok(expression.with_constructor_data(PoleFactors {
        s,
        pole_masses,
        g,
        background,
        production,
    }))
}

/// Constructs the final-state channel amplitudes in the `I + K C` convention.
///
/// With detunings `D[α, α] = pole_masses[α]² - s`, barrier-weighted couplings
/// `G`, and channel phase space `C`, the system with no K background is
/// `(D + Gᵀ C G) u = production - Gᵀ C P_bg`, with `F = P_bg + G u`.
/// A K background uses a block solve for `F` and `u` together. Missing
/// backgrounds are zero. At a bare pole the solve gives the continuous
/// amplitude whenever its system is invertible.
///
/// Build `k` and `p` with the K-matrix and production-vector constructors,
/// using the same `s`, pole masses, couplings, and barriers. Pass backgrounds
/// to those constructors. The individual K and P expressions contain bare
/// poles when evaluated on their own. This solve uses their finite factors.
///
/// Both inputs may be named. A tag on P selects its complete production
/// contribution, including its background. Tag individual production
/// coefficients to project them separately. A tag on K would switch off
/// rescattering and expose bare poles, so it is rejected.
///
/// # Errors
///
/// Returns [`KMatrixError`] for incompatible shapes, unfactored expressions, or
/// mismatched pole inputs. Rebuild K and P from their inputs after serialization.
pub fn f_vector(
    s: impl Into<Expr>,
    pole_masses: impl Into<Expr>,
    k: impl Into<Expr>,
    p: impl Into<Expr>,
    phase_space: impl Into<Expr>,
) -> KMatrixResult<Expr> {
    let (s, pole_masses, k_expr, p_expr, phase_space) = (
        s.into(),
        pole_masses.into(),
        k.into(),
        p.into(),
        phase_space.into(),
    );
    let k = k_expr
        .constructor_data::<PoleFactors>()
        .filter(|k| k.production.is_none())
        .ok_or(KMatrixError::InvalidPoleInputs(
            "build k with k_matrix and pass it directly, without arithmetic or serialization",
        ))?;
    if !k_expr.root_metadata().tags().is_empty() {
        return Err(KMatrixError::InvalidPoleInputs(
            "a tagged K matrix would switch off rescattering when excluded. Tag the production vector, production coefficients or final amplitude instead",
        ));
    }
    let Some(
        p @ PoleFactors {
            production: Some(production),
            ..
        },
    ) = p_expr.constructor_data()
    else {
        return Err(KMatrixError::InvalidPoleInputs(
            "build p with p_vector and pass it directly, without arithmetic or serialization",
        ));
    };

    if !same_source(&k.s, &s) || !same_source(&p.s, &s) {
        return Err(KMatrixError::InvalidPoleInputs(
            "s must match the values supplied to k_matrix and p_vector",
        ));
    }
    if !same_source(&k.pole_masses, &pole_masses) || !same_source(&p.pole_masses, &pole_masses) {
        return Err(KMatrixError::InvalidPoleInputs(
            "pole_masses must match the values supplied to k_matrix and p_vector",
        ));
    }
    if !same_source(&k.g, &p.g) {
        return Err(KMatrixError::InvalidPoleInputs(
            "k_matrix and p_vector must use matching couplings and barriers",
        ));
    }
    let g = &k.g;
    let ExprShape::Matrix {
        rows: channels,
        cols: poles,
    } = g.shape()?
    else {
        unreachable!("pole constructors build a channel-by-pole matrix");
    };
    validate_shape(&phase_space, channel_matrix(channels), "phase_space")?;
    // The solve consumes the factors, so the P root itself is absent from F.
    // Wrap each production input to keep its own tags nested under the P tags
    // and leave the shared scattering factors untouched.
    let tags = p_expr.root_metadata().tags();
    let production_input = |input: &Expr, len: usize| {
        if tags.is_empty() {
            input.clone()
        } else {
            vector((0..len).map(|i| input.component(i))).tagged_with(tags.iter().cloned())
        }
    };
    let production = production_input(production, poles);
    let k_background = k.background.as_ref();
    let p_background = p
        .background
        .as_ref()
        .map(|bg| production_input(bg, channels));
    let detunings = vector((0..poles).map(|pole| pole_masses.component(pole).powi(2) - &s));
    let d = diag(&detunings)?;
    let gt_c = matmul(g.transpose()?, &phase_space);
    if let Some(k_background) = k_background {
        // (I + K_bg C) F - G u = P_bg, and Gᵀ C F + D u = production.
        let k_background_c = matmul(k_background, phase_space);
        let channel_system = add_square_matrices(&eye(channels)?, &k_background_c, channels)?;
        let system = block(&[vec![channel_system, -1.0 * g], vec![gt_c, d]])?;
        let p_background = match p_background {
            Some(p_background) => p_background,
            None => zeros(ExprShape::Vector { len: channels })?,
        };
        let solution = solve(system, concatenate(&[p_background, production], 0)?);
        return Ok(vector(
            (0..channels).map(|channel| solution.component(channel)),
        ));
    }

    // With no K background, substitute F = P_bg + G u and solve in pole space.
    let system = add_square_matrices(&d, &matmul(&gt_c, g), poles)?;
    Ok(match p_background {
        Some(p_background) => {
            let background_in_pole_space = matvec(gt_c, &p_background);
            let rhs =
                vector((0..poles).map(|pole| {
                    production.component(pole) - background_in_pole_space.component(pole)
                }));
            let resonant = matvec(g, solve(system, rhs));
            vector(
                (0..channels)
                    .map(|channel| p_background.component(channel) + resonant.component(channel)),
            )
        }
        None => matvec(g, solve(system, production)),
    })
}

// Compare exact source structure, even if callers built equivalent factors
// separately or shared different subexpressions.
fn same_source(left: &Expr, right: &Expr) -> bool {
    let (left, right) = (left.to_graph(), right.to_graph());
    let mut pending = vec![(left.root(), right.root())];
    let mut seen = HashSet::new();
    let local_key = |node: &ExprNode| {
        node.map_children(|_| ExprId::from_index(0))
            .structural_key()
    };
    while let Some((a, b)) = pending.pop() {
        if !seen.insert((a, b)) {
            continue;
        }
        if left.metadata(a) != right.metadata(b) {
            return false;
        }
        let (a, b) = (&left.nodes()[a.index()], &right.nodes()[b.index()]);
        if local_key(a) != local_key(b) {
            return false;
        }
        pending.extend(a.children().zip(b.children()));
    }
    true
}

fn add_square_matrices(lhs: &Expr, rhs: &Expr, size: usize) -> KMatrixResult<Expr> {
    let elements = (0..size).flat_map(|row| {
        (0..size).map(move |col| lhs.matrix_element(row, col) + rhs.matrix_element(row, col))
    });
    Ok(matrix_from_flat(size, size, elements)?)
}

fn channel_matrix(channels: usize) -> ExprShape {
    ExprShape::Matrix {
        rows: channels,
        cols: channels,
    }
}

fn validate_shape(expr: &Expr, expected: ExprShape, name: &str) -> KMatrixResult<()> {
    let actual = expr.shape()?;
    if actual != expected {
        return Err(KMatrixError::InvalidShape(format!(
            "{name} must be {expected}, got {actual}"
        )));
    }
    Ok(())
}

fn validate_pole_inputs(
    s: &Expr,
    pole_masses: &Expr,
    couplings: &Expr,
    barriers: &Expr,
) -> KMatrixResult<(usize, usize)> {
    if s.shape()? != ExprShape::Scalar {
        return Err(KMatrixError::InvalidShape(format!(
            "s must be scalar, got {}",
            s.shape()?
        )));
    }
    let ExprShape::Vector { len: poles } = pole_masses.shape()? else {
        return Err(KMatrixError::InvalidShape(format!(
            "pole_masses must be a vector, got {}",
            pole_masses.shape()?
        )));
    };
    let ExprShape::Matrix {
        rows: channels,
        cols,
    } = couplings.shape()?
    else {
        return Err(KMatrixError::InvalidShape(format!(
            "couplings must be a matrix, got {}",
            couplings.shape()?
        )));
    };
    if cols != poles {
        return Err(KMatrixError::InvalidShape(format!(
            "couplings has {cols} pole columns but pole_masses has length {poles}"
        )));
    }
    let expected_barriers = ExprShape::Matrix {
        rows: channels,
        cols: poles,
    };
    if barriers.shape()? != expected_barriers {
        return Err(KMatrixError::InvalidShape(format!(
            "barriers must be {expected_barriers}, got {}",
            barriers.shape()?
        )));
    }
    if channels == 0 || poles == 0 {
        return Err(KMatrixError::InvalidShape(
            "K-matrix expressions require at least one channel and one pole".into(),
        ));
    }
    Ok((channels, poles))
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use laddu_compile::{CompileOptions, CompiledModel};
    use laddu_expr::{BinaryOp, complex, matrix, parameters::Parameter};
    use laddu_runtime::CpuBackend;
    use nalgebra::{Matrix2, Vector2};
    use num::complex::Complex64;

    use super::*;

    fn evaluate(expr: Expr) -> Complex64 {
        let model =
            CompiledModel::from_expr_with_options(&expr, &CompileOptions::without_optimizations())
                .unwrap();
        let params = model.params().default_values();
        CpuBackend.prepare(&model).evaluate(&params).unwrap()
    }

    #[test]
    fn barrier_matrix_preserves_reference_momentum_expression_gradients() {
        let radius = 0.2;
        let q_r = 2.0 * Expr::from(Parameter::free("radius").with_initial(radius));
        let barriers = blatt_weisskopf_barriers(
            1.1,
            vector([0.2, 0.3]),
            vector([0.3, 0.4]),
            vector([1.3, 1.5]),
            1,
            q_r,
        )
        .unwrap();
        let step = 1.0e-6;
        for row in 0..2 {
            for col in 0..2 {
                let model = CompiledModel::from_expr_with_options(
                    &barriers.matrix_element(row, col),
                    &CompileOptions::without_optimizations(),
                )
                .unwrap();
                let result = CpuBackend
                    .prepare(&model)
                    .evaluate_with_gradient(&model.params().default_values())
                    .unwrap();
                let values = [radius, radius + step, radius - step].map(|value| {
                    let numeric = blatt_weisskopf_barriers(
                        1.1,
                        vector([0.2, 0.3]),
                        vector([0.3, 0.4]),
                        vector([1.3, 1.5]),
                        1,
                        2.0 * value,
                    )
                    .unwrap();
                    evaluate(numeric.matrix_element(row, col))
                });
                let finite_difference = (values[1] - values[2]) / (2.0 * step);
                assert_relative_eq!(result.value().re, values[0].re, epsilon = 1.0e-12);
                assert_relative_eq!(
                    result.gradient()[0].re,
                    finite_difference.re,
                    epsilon = 1.0e-8
                );
                assert_relative_eq!(
                    result.gradient()[0].im,
                    finite_difference.im,
                    epsilon = 1.0e-8
                );
                assert!(result.gradient()[0].norm() > 1.0e-5);
            }
        }
    }

    #[test]
    fn one_channel_f_handles_a_singular_background_system() {
        let s = 1.5;
        let d = 4.0 - s;
        let coupling = 3.0;
        let beta = Complex64::new(0.5, 0.25);
        let p_background = Complex64::new(0.1, -0.05);
        let c = -1.0;
        let k_background = 1.0; // I + K_bg C = 0, while the joint block is invertible.
        let masses = vector([2.0]);
        let couplings = matrix([[coupling]]);
        let barriers = matrix([[1.0]]);
        let k =
            k_matrix_with_background(s, &masses, &couplings, &barriers, matrix([[k_background]]))
                .unwrap();
        let p = p_vector_with_background(
            s,
            &masses,
            vector([beta]),
            &couplings,
            &barriers,
            vector([p_background]),
        )
        .unwrap();
        let f = f_vector(s, masses, k, p, matrix([[c]])).unwrap();

        let expected = (p_background + beta * coupling / d)
            / (1.0 + (k_background + coupling.powi(2) / d) * c);
        let actual = evaluate(f.component(0));
        assert_relative_eq!(actual.re, expected.re, epsilon = 1.0e-12);
        assert_relative_eq!(actual.im, expected.im, epsilon = 1.0e-12);
    }

    #[test]
    fn one_channel_f_gradient_matches_closed_scalar_equation() {
        let s = 1.5;
        let mass = 2.0_f64;
        let coupling = 3.0;
        let background = 0.2;
        let phase_space = Complex64::new(0.0, -0.4);
        let beta = complex(
            Parameter::free("beta_re").with_initial(0.5),
            Parameter::free("beta_im").with_initial(0.25),
        );
        let masses = vector([mass]);
        let couplings = matrix([[coupling]]);
        let barriers = matrix([[1.0]]);
        let k = k_matrix_with_background(s, &masses, &couplings, &barriers, matrix([[background]]))
            .unwrap();
        let p = p_vector(s, &masses, vector([beta]), &couplings, &barriers).unwrap();
        let expression = f_vector(s, masses, k, p, matrix([[phase_space]]))
            .unwrap()
            .component(0);
        let model = CompiledModel::from_expr(&expression).unwrap();
        let params = model.params().default_values();
        let result = CpuBackend
            .prepare(&model)
            .evaluate_with_gradient(&params)
            .unwrap();

        let pole = mass.powi(2) - s;
        let denominator = pole + (coupling.powi(2) + background * pole) * phase_space;
        let expected_value = Complex64::new(0.5, 0.25) * coupling / denominator;
        let expected_beta_re = Complex64::from(coupling) / denominator;
        assert_relative_eq!(result.value().re, expected_value.re, epsilon = 1.0e-12);
        assert_relative_eq!(result.value().im, expected_value.im, epsilon = 1.0e-12);
        assert_relative_eq!(
            result.gradient()[0].re,
            expected_beta_re.re,
            epsilon = 1.0e-12
        );
        assert_relative_eq!(
            result.gradient()[0].im,
            expected_beta_re.im,
            epsilon = 1.0e-12
        );
        assert_relative_eq!(
            result.gradient()[1].re,
            -expected_beta_re.im,
            epsilon = 1.0e-12
        );
        assert_relative_eq!(
            result.gradient()[1].im,
            expected_beta_re.re,
            epsilon = 1.0e-12
        );
    }

    #[test]
    fn pole_space_solve_contains_no_division_nodes() {
        let s = 1.2;
        let masses = vector([1.0, 2.0]);
        let couplings = matrix([[0.3, 0.4], [0.5, 0.6]]);
        let barriers = matrix([[1.0, 1.0], [1.0, 1.0]]);
        let k = k_matrix(s, &masses, &couplings, &barriers).unwrap();
        let p = p_vector(s, &masses, vector([0.8, -0.6]), &couplings, &barriers).unwrap();
        let f = f_vector(s, masses, k, p, matrix([[0.4, 0.0], [0.0, 0.7]])).unwrap();
        assert!(!f.to_graph().nodes().iter().any(|node| {
            matches!(
                node,
                ExprNode::Binary {
                    op: BinaryOp::Div,
                    ..
                }
            )
        }));
    }

    #[test]
    fn mismatched_shapes_are_rejected_before_compilation() {
        let error = k_matrix(
            1.0,
            vector([1.2, 1.4]),
            matrix([[0.1], [0.2]]),
            matrix([[1.0], [1.0]]),
        )
        .unwrap_err();
        assert!(error.to_string().contains("pole columns"));
    }

    #[test]
    fn two_channel_f_vector_matches_direct_non_diagonal_solve() {
        let s = 1.3;
        let pole_masses = [1.5_f64, 2.0];
        let couplings = [[0.2, 0.4], [0.3, 0.5]];
        let barriers = [[1.0, 0.8], [0.9, 1.1]];
        let production = [Complex64::new(0.6, 0.1), Complex64::new(-0.2, 0.3)];
        let k_background = [[0.1, -0.02], [-0.02, 0.05]];
        let p_background = [Complex64::new(0.03, 0.01), Complex64::new(-0.04, 0.02)];
        let phase_space = [
            Complex64::new(0.1, -0.3),
            Complex64::new(0.02, 0.01),
            Complex64::new(-0.01, 0.03),
            Complex64::new(0.2, -0.25),
        ];
        let masses = vector(pole_masses);
        let coupling_expr = matrix(couplings);
        let barrier_expr = matrix(barriers);
        let k_expr = k_matrix_with_background(
            s,
            &masses,
            &coupling_expr,
            &barrier_expr,
            matrix(k_background),
        )
        .unwrap();
        let p_expr = p_vector_with_background(
            s,
            &masses,
            vector(production),
            &coupling_expr,
            &barrier_expr,
            vector(p_background),
        )
        .unwrap();
        let f = f_vector(
            s,
            masses,
            &k_expr,
            &p_expr,
            matrix_from_flat(2, 2, phase_space).unwrap(),
        )
        .unwrap();

        let g = Matrix2::from_fn(|channel, pole| {
            Complex64::from(couplings[channel][pole] * barriers[channel][pole])
        });
        let d_inv = Matrix2::from_diagonal(&Vector2::from(
            pole_masses.map(|mass| Complex64::from((mass.powi(2) - s).recip())),
        ));
        let c = Matrix2::from_row_slice(&phase_space);
        let k = g * d_inv * g.transpose()
            + Matrix2::from_fn(|row, col| Complex64::from(k_background[row][col]));
        let p = g * d_inv * Vector2::from(production) + Vector2::from(p_background);
        let expected = (Matrix2::identity() + k * c).lu().solve(&p).unwrap();

        for channel in 0..2 {
            let standalone_p = evaluate(p_expr.component(channel));
            assert_relative_eq!(standalone_p.re, p[channel].re, epsilon = 1.0e-12);
            assert_relative_eq!(standalone_p.im, p[channel].im, epsilon = 1.0e-12);
            for col in 0..2 {
                let standalone_k = evaluate(k_expr.matrix_element(channel, col));
                assert_relative_eq!(standalone_k.re, k[(channel, col)].re, epsilon = 1.0e-12);
                assert_relative_eq!(standalone_k.im, k[(channel, col)].im, epsilon = 1.0e-12);
            }
            let actual = evaluate(f.component(channel));
            assert_relative_eq!(actual.re, expected[channel].re, epsilon = 1.0e-12);
            assert_relative_eq!(actual.im, expected[channel].im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn pole_space_solve_evaluates_at_a_multichannel_bare_pole() {
        let mass = 1.25_f64;
        let s = mass.powi(2);
        let beta = Complex64::new(0.7, -0.2);
        let c = Complex64::new(0.0, -0.4);
        let masses = vector([mass]);
        let couplings = matrix([[0.4], [0.2]]);
        let k = k_matrix(s, &masses, &couplings, matrix([[1.0], [1.0]])).unwrap();
        let barrier = Expr::from(1.0);
        let p = p_vector(
            s,
            vector([mass]),
            vector([beta]),
            matrix([[0.4], [0.2]]),
            matrix([[barrier.clone()], [barrier]]),
        )
        .unwrap();
        let f = f_vector(
            s,
            masses,
            k,
            p,
            matrix([[c, Complex64::ZERO], [Complex64::ZERO, c]]),
        )
        .unwrap();
        let expected = 0.4 * beta / ((0.4_f64.powi(2) + 0.2_f64.powi(2)) * c);
        let actual = evaluate(f.component(0));
        assert_relative_eq!(actual.re, expected.re, epsilon = 1.0e-12);
        assert_relative_eq!(actual.im, expected.im, epsilon = 1.0e-12);
    }
}
