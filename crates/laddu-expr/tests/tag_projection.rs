//! Structural checks for Boolean projections of the source graph.

use laddu_expr::{
    BinaryOp, Expr, ExprGraph, ExprId, ExprMetadata, ExprNode, ExprSourceKind, Tag, TagSelection,
    event_scalar,
};

#[test]
fn literal_tags_and_selections_survive_serialization() {
    let wave = Tag::new("D+2+");
    let resonance = Tag::new("f2(1270)");
    let query = &wave & !&resonance;
    assert_eq!(query, !&resonance & &wave);
    assert_eq!(query, &query & &query);
    let restored: TagSelection =
        serde_json::from_str(&serde_json::to_string(&query).unwrap()).unwrap();
    assert_eq!(query, restored);
    assert!(restored.matches(&|name| name == wave.name()));
    assert!(!restored.matches(&|_| true));
    let expr = (event_scalar("mass").tagged(&resonance) + 1.0).tagged(&wave);
    let selected = expr.project(&query).unwrap();
    let graph: ExprGraph =
        serde_json::from_str(&serde_json::to_string(&selected.to_graph()).unwrap()).unwrap();
    assert!(graph.has_tag(resonance.name()));
    assert!(
        !graph
            .nodes()
            .iter()
            .any(|n| matches!(n, ExprNode::EventScalar(_)))
    );
    let empty = graph.project(&resonance.into()).unwrap();
    assert!(matches!(empty.nodes(), [ExprNode::RealConst(0.0)]));
    let err = expr.project(&!Tag::new("D+2-")).unwrap_err().to_string();
    assert!(err.contains("D+2-") && err.contains("D+2+"));
}

fn product_count(graph: &ExprGraph) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(
                n,
                ExprNode::Binary {
                    op: BinaryOp::Mul,
                    ..
                }
            )
        })
        .count()
}

#[test]
fn large_factored_products_only_build_the_requested_groups() {
    let axis = |prefix: &str| {
        (0..100)
            .map(|i| {
                let label = format!("{prefix}{i}");
                event_scalar(label.clone()).tagged(label)
            })
            .reduce(|a, b| a + b)
            .unwrap()
    };
    let product = (axis("w") * axis("r")).to_graph();
    let w = Tag::new("w3");
    let r = Tag::new("r8");
    let column = product.project(&(&w & !&r)).unwrap();
    assert_eq!(product_count(&column), 1);
    let diagonal = (&w & &r) | (Tag::new("w4") & Tag::new("r9"));
    let selected = product.project(&diagonal).unwrap();
    assert_eq!(product_count(&selected), 2);
    assert_eq!(
        selected
            .nodes()
            .iter()
            .filter(|n| matches!(n, ExprNode::EventScalar(_)))
            .count(),
        4
    );
    let everything = TagSelection::any((0..100).map(|i| format!("w{i}")));
    assert_eq!(product_count(&product.project(&everything).unwrap()), 1);
}

#[test]
fn variadic_products_retain_factors_and_shared_occurrences() {
    let id = ExprId::from_index;
    let label = |name| Expr::from(1.0).tagged(name).root_metadata().clone();
    let graph = ExprGraph::from_parts(
        id(4),
        vec![
            ExprNode::RealConst(1.0),
            ExprNode::RealConst(2.0),
            ExprNode::NaryAdd {
                terms: vec![id(0), id(1)],
            },
            ExprNode::RealConst(3.0),
            ExprNode::NaryMul {
                factors: vec![id(2), id(2), id(3)],
            },
        ],
        vec![
            label("a"),
            label("b"),
            ExprMetadata::new(ExprSourceKind::Binary),
            ExprMetadata::new(ExprSourceKind::Const),
            label("scale"),
        ],
    )
    .unwrap();
    // The cross terms a*b and b*a both contribute, with the common scale.
    let selected = graph
        .project(&(Tag::new("a") & Tag::new("b") & Tag::new("scale")))
        .unwrap();
    assert_eq!(product_count(&selected), 3);
    assert_eq!(
        selected
            .nodes()
            .iter()
            .filter(|n| matches!(n, ExprNode::RealConst(3.0)))
            .count(),
        1
    );
    let none = graph.project_tags([]).unwrap();
    assert!(matches!(none.nodes(), [ExprNode::RealConst(0.0)]));
}
