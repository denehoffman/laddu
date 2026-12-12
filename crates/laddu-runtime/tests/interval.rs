//! Integration coverage for source-kernel interval evaluation.

use std::sync::Arc;

use laddu_compile::{CompileOptions, CompiledModel};
use laddu_data::{
    RealVec4,
    data::{Dataset, EventBatch, OwnedEvent},
    schema::Schema,
};
use laddu_expr::{
    Expr, ExprGraph, ExprId, ExprMetadata, ExprNode, ExprSourceKind, P4Component, atan2, complex,
    dot, event_p4_component, event_scalar, matmul, matrix, matvec, parameter, solve, vector,
};
use laddu_runtime::{
    CpuBackend,
    interval::{
        ComplexBounds, EnclosureOps, EventInput, Interval, IntervalError, IntervalModel,
        IntervalOps, PreparedIntervalDataset,
    },
};
use num::complex::Complex64;

fn prepare(expression: &Expr) -> IntervalModel {
    IntervalModel::prepare(&CompiledModel::from_expr(expression).unwrap()).unwrap()
}

fn assert_contains(bounds: ComplexBounds, re: f64, im: f64) {
    assert!(bounds.re.contains(re), "{} must enclose {re}", bounds.re);
    assert!(bounds.im.contains(im), "{} must enclose {im}", bounds.im);
}

#[test]
fn scalar_operations_enclose_analytic_values() {
    let x = Expr::from(parameter!("x"));
    let z = complex(&x, 2.0);
    let i = Complex64::new(0.0, 1.0);
    for (expr, input, re, im) in [
        (-&z, 1.0, -1.0, -2.0),
        (z.real(), 1.0, 1.0, 0.0),
        (z.imag(), 1.0, 2.0, 0.0),
        (z.conj(), 1.0, 1.0, -2.0),
        ((&z + 2.0 * i).norm_sqr(), 3.0, 25.0, 0.0),
        (x.sqrt(), 4.0, 2.0, 0.0),
        (x.exp(), 1.0, std::f64::consts::E, 0.0),
        (x.sin(), 0.0, 0.0, 0.0),
        (x.cos(), 0.0, 1.0, 0.0),
        (x.log(), 2.0, std::f64::consts::LN_2, 0.0),
        (x.powi(-2), 2.0, 0.25, 0.0),
        (z.powi(2), 1.0, -3.0, 4.0),
        (&z - i, 1.0, 1.0, 1.0),
        (&z * i, 1.0, -2.0, 1.0),
        (&z / i, 1.0, 2.0, -1.0),
        (atan2(&x, -1.0), 1.0, std::f64::consts::FRAC_PI_4 * 3.0, 0.0),
        (
            complex(0.0, &x).exp(),
            1.0,
            0.5403023058681398,
            0.8414709848078965,
        ),
        (complex(0.0, &x).sin(), 1.0, 0.0, 1.1752011936438014),
        (complex(0.0, &x).cos(), 1.0, 1.5430806348152437, 0.0),
    ] {
        let value = prepare(&expr)
            .bounds(&[Interval::from(input)], &[])
            .unwrap();
        assert_contains(value, re, im);
    }
    for expr in [x.sin(), x.cos()] {
        let value = prepare(&expr)
            .bounds(&[Interval::new(-1.0, 2.0)], &[])
            .unwrap();
        assert!(value.re.contains(1.0));
        assert_eq!(value.im.bounds(), (0.0, 0.0));
    }
    let wide = prepare(&x.exp())
        .bounds(&[Interval::new(0.0, 1000.0)], &[])
        .unwrap();
    assert_eq!(wide.re.bounds(), (1.0, f64::INFINITY));
}

#[test]
fn atan2_bounds_enclose_signed_zero_point_values() {
    let expression = atan2(event_scalar("y"), event_scalar("x"));
    let model = CompiledModel::from_expr(&expression).unwrap();
    let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["y", "x"], false).unwrap());
    let pi = std::f64::consts::PI;
    let rows = [
        ([0.0, -1.0], pi),
        ([-0.0, -1.0], -pi),
        ([0.0, -0.0], pi),
        ([-0.0, -0.0], -pi),
        ([0.0, 0.0], 0.0),
        ([-0.0, 0.0], -0.0),
        ([-0.0, 1.0], -0.0),
    ];
    let batch = EventBatch::from_events(
        schema,
        rows.map(|(scalars, _)| OwnedEvent::new(vec![], scalars.to_vec())),
    )
    .unwrap();
    let points = CpuBackend
        .prepare(&model)
        .evaluate_batch(&model.params().default_values(), &batch)
        .unwrap();
    let bounds = IntervalModel::prepare(&model)
        .unwrap()
        .bounds_batch(&[], &batch)
        .unwrap();
    for ((point, bound), (_, expected)) in points.into_iter().zip(bounds).zip(rows) {
        assert_eq!(point.re.to_bits(), expected.to_bits());
        assert_contains(bound, expected, 0.0);
    }
}

#[test]
fn prepared_overlaps_use_row_coefficients_and_preserve_derivatives() {
    let x = Expr::from(parameter!("x"));
    let y = Expr::from(parameter!("y"));
    let g = complex(1.0, event_scalar("z"));
    let a = Complex64::new(1.0, 1.0);
    let b = a.conj();
    let expr = g.norm_sqr() * (&x * a + &y * b).norm_sqr();
    let model = Arc::new(prepare(&expr));
    let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["z"], false).unwrap());
    let batch = EventBatch::from_events(
        schema,
        [1.0, -1.0].map(|z| OwnedEvent::new(vec![], vec![z])),
    )
    .unwrap();
    let prepared = PreparedIntervalDataset::prepare(model, &Dataset::from_batch(batch)).unwrap();
    let rows = prepared
        .bounds_with_hessian(&[Interval::new(-1.0, 1.0); 2])
        .unwrap();
    for row in rows {
        // Both rows have intensity 4(x²+y²) and Hessian 8I.
        assert_eq!(row.value.re.bounds(), (0.0, 8.0));
        for d in row.real_gradient.unwrap() {
            assert!(d.contains(-8.0) && d.contains(8.0));
        }
        for (entry, expected) in row.real_hessian.unwrap().iter().zip([8.0, 0.0, 8.0]) {
            assert!(entry.contains(expected));
        }
    }
}

#[test]
fn atan2_bounds_widen_only_when_the_signed_zero_branch_is_possible() {
    let expression = atan2(event_scalar("y"), event_scalar("x"));
    let model = prepare(&expression);
    let pi = std::f64::consts::PI;
    for (y, x) in [
        (Interval::ZERO, Interval::new(-2.0, -1.0)),
        (Interval::new(0.0, 1.0), Interval::new(-2.0, -1.0)),
        (Interval::new(0.0, 1.0), Interval::new(0.0, 1.0)),
    ] {
        let angle = model.bounds(&[], &[y, x]).unwrap();
        assert_eq!(angle.re.bounds(), (-pi.next_up(), pi.next_up()));
        assert_eq!(angle.im.bounds(), (0.0, 0.0));
    }
    for (y, x) in [
        (Interval::ZERO, Interval::new(1.0, 2.0)),
        (Interval::new(1.0, 2.0), Interval::ZERO),
        (Interval::new(-2.0, -1.0), Interval::new(-2.0, -1.0)),
    ] {
        let angle = model.bounds(&[], &[y, x]).unwrap();
        assert_eq!(angle.re.bounds(), y.atan2(x).bounds());
    }
}

#[test]
fn atan2_primal_encloses_the_origin_without_certifying_derivatives_there() {
    let expression = atan2(event_scalar("y"), parameter!("x"));
    let model = Arc::new(prepare(&expression));
    let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["y"], false).unwrap());
    let batch = EventBatch::from_events(schema, [OwnedEvent::new(vec![], vec![0.0])]).unwrap();
    let prepared = PreparedIntervalDataset::prepare(model, &Dataset::from_batch(batch)).unwrap();

    for x in [Interval::new(-2.0, -1.0), Interval::new(0.0, 2.0)] {
        let rows = prepared.bounds_with_hessian(&[x]).unwrap();
        assert_contains(rows[0].value, std::f64::consts::PI, 0.0);
        assert_contains(rows[0].value, -std::f64::consts::PI, 0.0);
        assert!(rows[0].real_gradient.is_none());
        assert!(rows[0].real_hessian.is_none());
    }

    let rows = prepared
        .bounds_with_hessian(&[Interval::new(1.0, 2.0)])
        .unwrap();
    assert_eq!(rows[0].value.re.bounds(), (0.0, 0.0));
    assert_eq!(
        rows[0].real_gradient.as_ref().unwrap()[0].bounds(),
        (0.0, 0.0)
    );
    assert_eq!(
        rows[0].real_hessian.as_ref().unwrap()[0].bounds(),
        (0.0, 0.0)
    );
}

#[test]
fn variadic_arithmetic_in_a_source_graph() {
    let id = ExprId::from_index;
    let nodes = vec![
        ExprNode::RealConst(2.0),
        ExprNode::RealConst(3.0),
        ExprNode::RealConst(4.0),
        ExprNode::NaryAdd {
            terms: vec![id(0), id(1), id(2)],
        },
        ExprNode::NaryMul {
            factors: vec![id(1), id(2), id(3)],
        },
    ];
    let metadata = [ExprSourceKind::Const; 3]
        .into_iter()
        .chain([ExprSourceKind::Binary; 2])
        .map(ExprMetadata::new)
        .collect();
    let model =
        CompiledModel::from_graph(ExprGraph::from_parts(id(4), nodes, metadata).unwrap()).unwrap();
    let result = IntervalModel::prepare(&model)
        .unwrap()
        .bounds(&[], &[])
        .unwrap();
    assert_eq!(result.re.bounds(), (108.0, 108.0));
}

#[test]
fn principal_functions_enclose_the_cut_and_zero() {
    let x = Expr::from(parameter!("x"));
    let y = Expr::from(parameter!("y"));
    let value = prepare(&x.csqrt())
        .bounds(&[Interval::new(-4.0, 9.0)], &[])
        .unwrap();
    assert_eq!(value.re.bounds(), (0.0, 3.0));
    assert_eq!(value.im.bounds(), (0.0, 2.0));
    let value = prepare(&x.clog())
        .bounds(&[Interval::from(-2.0)], &[])
        .unwrap();
    assert_contains(value, std::f64::consts::LN_2, std::f64::consts::PI);

    let z = complex(&x, &y);
    let mut inputs = [Interval::from(-4.0), Interval::new(-0.125, 0.0)];
    let value = prepare(&z.csqrt()).bounds(&inputs, &[]).unwrap();
    assert_contains(value, 0.0, 2.0);
    assert!(value.im.contains(-2.0));
    let value = prepare(&z.clog()).bounds(&inputs, &[]).unwrap();
    assert!(value.im.contains(std::f64::consts::PI));
    assert!(value.im.contains(-std::f64::consts::PI));
    inputs[0] = Interval::new(-1.0, 1.0);
    let value = prepare(&z.csqrt()).bounds(&inputs, &[]).unwrap();
    assert_contains(value, 0.0, 0.0);
    assert_contains(value, 1.0, 0.0);
}

#[test]
fn detects_unresolved_domains_before_source_operations_can_be_cancelled() {
    let x = Expr::from(parameter!("x"));
    let reciprocal = 1.0 / &x;
    let cancelled = &reciprocal - &reciprocal;
    let model = CompiledModel::from_expr(&cancelled).unwrap();
    assert_eq!(
        CpuBackend
            .prepare(&model)
            .evaluate(&model.params().default_values())
            .unwrap(),
        Complex64::ZERO
    );
    let interval_model = IntervalModel::prepare(&model).unwrap();
    assert!(matches!(
        interval_model.bounds(&[Interval::new(-1.0, 1.0)], &[]),
        Err(IntervalError::Unresolved {
            operation: "Div",
            row: None,
            ..
        })
    ));
    assert_contains(
        interval_model
            .bounds(&[Interval::new(1.0, 2.0)], &[])
            .unwrap(),
        0.0,
        0.0,
    );

    for (expression, expected_operation) in
        [(x.log(), "Log"), (x.clog(), "Clog"), (x.powi(-1), "PowI")]
    {
        assert!(
            matches!(prepare(&expression).bounds(&[Interval::new(-1.0, 1.0)], &[]),
            Err(IntervalError::Unresolved { operation, .. }) if operation == expected_operation)
        );
    }
}

#[test]
fn encloses_aggregate_operations_and_verifies_complex_solves() {
    let x = Expr::from(parameter!("x"));
    let a = matrix([
        [Expr::from(1.0), complex(0.0, 1.0)],
        [3.0.into(), 4.0.into()],
    ]);
    let product = matmul(a, matrix([[2.0, 0.0], [1.0, 1.0]]));
    let applied = matvec(&product, vector([x.clone(), 2.0.into()]));
    let expression =
        dot(vector([complex(0.0, 1.0), 1.0.into()]), applied) + product.matrix_element(1, 0);
    assert_contains(
        prepare(&expression)
            .bounds(&[Interval::from(1.5)], &[])
            .unwrap(),
        29.5,
        3.0,
    );

    let expression = solve(matrix([[complex(&x, 2.0)]]), vector([1.0])).component(0);
    let bounds = prepare(&expression)
        .bounds(&[Interval::new(0.9, 1.1)], &[])
        .unwrap();
    assert_contains(bounds, 0.2, -0.4);
    assert!(bounds.re.inf() > 0.0 && bounds.im.sup() < 0.0);

    let singular = solve(matrix([[x]]), vector([1.0])).component(0);
    assert!(matches!(
        prepare(&singular).bounds(&[Interval::new(-1.0, 1.0)], &[]),
        Err(IntervalError::Unresolved {
            operation: "Solve",
            ..
        })
    ));
}

#[test]
fn preserves_real_part_semantics_for_scalar_operands() {
    let x = Expr::from(parameter!("x"));
    let extracted = vector([x]).component(0);
    let expression = complex(&extracted, complex(2.0, 3.0));
    let bounds = prepare(&expression)
        .bounds(&[Interval::new(1.0, 2.0)], &[])
        .unwrap();
    assert_eq!(bounds.re.bounds(), (1.0, 2.0));
    assert_eq!(bounds.im.bounds(), (2.0, 2.0));
    let angle = prepare(&atan2(complex(1.0, 4.0), extracted));
    assert_contains(
        angle.bounds(&[Interval::from(1.0)], &[]).unwrap(),
        std::f64::consts::FRAC_PI_4,
        0.0,
    );
}

#[test]
fn binds_parameter_support_and_typed_event_inputs() {
    let phi = Expr::from(parameter!("phi", bounds: (-2.0, 2.0), periodic));
    let fixed = Expr::from(parameter!("fixed", 3.0));
    let energy = event_p4_component("p", P4Component::E);
    let scalar = event_scalar("x");
    let model = prepare(&(&phi + &fixed + &energy * &scalar + &scalar));
    let support = model.parameter_domain().unwrap();
    assert_eq!(support[0].bounds(), (-2.0, 2.0));
    assert_eq!(
        model.required_event_inputs(),
        &[
            EventInput::P4("p".into(), P4Component::E),
            EventInput::Scalar("x".into())
        ]
    );
    let event_box = [Interval::new(1.0, 2.0), Interval::new(3.0, 4.0)];
    let bounds = model.bounds(&support, &event_box).unwrap();
    assert_eq!(bounds.re.bounds(), (7.0, 17.0));
    let overridden = model
        .bounds(&[Interval::new(-3.0, 2.0)], &event_box)
        .unwrap();
    assert_eq!(overridden.re.bounds(), (6.0, 17.0));
    let unbounded = model.bounds(&[Interval::ENTIRE], &event_box).unwrap();
    assert_eq!(unbounded.re.bounds(), (f64::NEG_INFINITY, f64::INFINITY));
    assert!(matches!(
        model.bounds(&[Interval::EMPTY], &event_box),
        Err(IntervalError::Input(_))
    ));
    assert!(matches!(
        model.bounds(&support, &[]),
        Err(IntervalError::Input(_))
    ));

    let schema = Arc::new(Schema::new(["p"], ["x"], false).unwrap());
    let batch = EventBatch::from_events(
        schema,
        [
            OwnedEvent::weighted(vec![RealVec4::new(5.0, 0.0, 0.0, 0.0)], vec![2.0], 1.0),
            OwnedEvent::weighted(vec![RealVec4::new(7.0, 0.0, 0.0, 0.0)], vec![0.0], 1.0),
        ],
    )
    .unwrap();
    let batch_bounds = model.bounds_batch(&[Interval::from(2.0)], &batch).unwrap();
    assert_eq!(batch_bounds[0].re.bounds(), (17.0, 17.0));
    assert_eq!(batch_bounds[1].re.bounds(), (5.0, 5.0));
    let dataset = Dataset::from_batch(batch).chunked(1).unwrap();
    let reciprocal = prepare(&(1.0 / scalar));
    assert!(matches!(
        reciprocal.bounds_dataset(&[], &dataset),
        Err(IntervalError::Unresolved {
            operation: "Div",
            row: Some(1),
            ..
        })
    ));
    assert!(matches!(
        prepare(&event_scalar("missing")).bounds_dataset(&[], &dataset),
        Err(IntervalError::Input(_))
    ));
}

#[test]
fn propagates_unbounded_parameter_defaults() {
    let x = Expr::from(parameter!("x"));
    let y = Expr::from(parameter!("y", bounds: (0.0, None)));
    let model = prepare(&(&x.sin() + &y.exp()));
    let defaults = model.parameter_domain().unwrap();
    assert_eq!(defaults[0].bounds(), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!(defaults[1].bounds(), (0.0, f64::INFINITY));
    assert_eq!(
        model.bounds(&defaults, &[]).unwrap().re.bounds(),
        (0.0, f64::INFINITY)
    );
    let reciprocal = prepare(&(1.0 / &x));
    assert!(matches!(
        reciprocal.bounds(&[Interval::ENTIRE], &[]),
        Err(IntervalError::Unresolved {
            operation: "Div",
            ..
        })
    ));
}

#[test]
fn trigonometric_polynomials_use_the_actual_phase_interval() {
    let x = Expr::from(parameter!("x"));
    let model = prepare(&(x.sin() * x.cos()));
    let narrow = |lo, hi| model.bounds(&[Interval::new(lo, hi)], &[]).unwrap().re;
    let tau = std::f64::consts::TAU;

    let full = narrow(-4.0, 4.0);
    assert!(full.contains(-0.5) && full.contains(0.5));
    for turns in [-1000.0, -1.0, 0.0, 1.0, 1000.0] {
        let shift = turns * tau;
        let bound = narrow(0.98 + shift, 1.2 + shift);
        assert!(bound.inf() > 0.30 && bound.sup() < 0.49, "{bound}");
        for offset in [0.98, 1.05, 1.2] {
            let phase = offset + shift;
            assert!(bound.contains(phase.sin() * phase.cos()), "{bound}");
        }
    }

    // A single translation cannot fit this phase interval inside the grid.
    let wrapped = narrow(2.0, 6.0);
    for phase in [2.0_f64, 2.75, 3.75, 4.75, 5.75, 6.0] {
        assert!(wrapped.contains(phase.sin() * phase.cos()), "{wrapped}");
    }
}

#[test]
fn rank_one_gram_uses_the_same_box_as_the_explicit_norm() {
    let x = Expr::from(parameter!("x"));
    let b = matrix([[1.0], [-1.0]]);
    let a = vector([x, 1.0.into()]);
    let rho = matmul(&b, b.dagger().unwrap());
    let expression = rho.quadratic_form(&a).unwrap();
    let domain = [Interval::new(-1.0, 1.0)];
    let bounded = prepare(&expression).bounds(&domain, &[]).unwrap();
    assert_eq!(bounded.re.bounds(), (0.0, 4.0));
    let raw = CompiledModel::from_expr_with_options(
        &expression,
        &CompileOptions::without_optimizations(),
    )
    .unwrap();
    let dense = IntervalModel::prepare(&raw)
        .unwrap()
        .bounds(&domain, &[])
        .unwrap();
    assert!(dense.re.inf() < 0.0);
}

#[test]
fn bounded_cas_tightens_total_expressions_and_keeps_partial_operations() {
    let x = Expr::from(parameter!("x"));
    let trig_identity = |argument: &Expr| argument.sin().powi(2) + argument.cos().powi(2);
    let expression = trig_identity(&x);
    let domain = [Interval::ENTIRE];
    let bounded = prepare(&expression).bounds(&domain, &[]).unwrap();
    assert_eq!(bounded.re.bounds(), (1.0, 1.0));

    let raw = CompiledModel::from_expr_with_options(
        &expression,
        &CompileOptions::without_optimizations(),
    )
    .unwrap();
    let raw = IntervalModel::prepare(&raw)
        .unwrap()
        .bounds(&domain, &[])
        .unwrap();
    assert_eq!(raw.re.bounds(), (0.0, 2.0));

    let partial = prepare(&trig_identity(&x.log()));
    assert!(matches!(
        partial.bounds(&domain, &[]),
        Err(IntervalError::Unresolved {
            operation: "Log",
            ..
        })
    ));

    let quotient = prepare(&(Expr::from(1.0) / 3.0)).bounds(&[], &[]).unwrap();
    assert!(quotient.re.inf() < quotient.re.sup());
    assert!(quotient.re.contains(1.0 / 3.0));

    let event = event_scalar("x");
    let cancelled = prepare(&(&event - &event));
    assert_eq!(
        cancelled.required_event_inputs(),
        &[EventInput::Scalar("x".into())]
    );
    assert_eq!(
        cancelled
            .bounds(&[], &[Interval::new(-1.0, 1.0)])
            .unwrap()
            .re
            .bounds(),
        (0.0, 0.0)
    );
}

#[test]
fn matrix_checks_preserve_prepared_derivatives_and_raw_compilation() {
    use laddu_expr::MatrixChecks;

    let x = Expr::from(parameter!("x"));
    let y = event_scalar("y");
    let rho = matrix([[1.0, 0.0], [0.0, 0.0]])
        .verify(MatrixChecks {
            psd: true,
            trace: Some(Complex64::ONE),
            ..Default::default()
        })
        .unwrap();
    let expr = 2.0 * rho.quadratic_form(&vector([&x + &y, x.clone()])).unwrap();
    let domain = [Interval::new(-2.0, 2.0)];
    let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["y"], false).unwrap());
    let batch =
        EventBatch::from_events(schema, [0.0, 1.0].map(|y| OwnedEvent::new(vec![], vec![y])))
            .unwrap();
    for options in [
        CompileOptions::default(),
        CompileOptions::without_optimizations(),
    ] {
        let model = CompiledModel::from_expr_with_options(&expr, &options).unwrap();
        let prepared = PreparedIntervalDataset::prepare(
            Arc::new(IntervalModel::prepare(&model).unwrap()),
            &Dataset::from_batch(batch.clone()),
        )
        .unwrap();
        let rows = prepared.bounds_with_hessian(&domain).unwrap();
        for (row, upper) in rows.into_iter().zip([8.0, 18.0]) {
            assert_eq!(row.value.re.bounds(), (0.0, upper));
            assert_eq!(row.real_hessian.unwrap()[0].bounds(), (4.0, 4.0));
        }
    }
}
