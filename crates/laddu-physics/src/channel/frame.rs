use laddu_expr::Expr;

use super::{
    Channel,
    topology::{FramePath, TopologyIndex},
};
use crate::{
    LadduPhysicsError, LadduPhysicsResult,
    vectors::{Vec3, Vec4},
};

struct RestBoost {
    momentum: Vec3,
    energy: Expr,
    mass: Expr,
}

impl RestBoost {
    fn apply(&self, p4: &Vec4) -> Vec4 {
        let momentum = p4.vec3();
        let energy = p4.e();
        let dot = momentum.dot(&self.momentum);
        let boosted_energy = (&self.energy * &energy - &dot) / &self.mass;
        let longitudinal = (dot / (&self.energy + &self.mass) - energy) / &self.mass;
        let spatial = momentum + &self.momentum * longitudinal;
        spatial.with_energy(boosted_energy)
    }
}

impl Channel {
    pub(super) fn p4_in_frame(&self, vertex: &str, edge: &str) -> LadduPhysicsResult<Vec4> {
        let frame_path = self.frame_path_to_vertex(vertex)?;
        let overall = self.vertex_incoming_p4(&frame_path.root)?;
        let overall_boost = RestBoost {
            momentum: overall.vec3(),
            energy: overall.e(),
            mass: overall.m2().sqrt(),
        };
        let mut p4 = overall_boost.apply(&self.p4(edge)?);
        let mut boosts = vec![overall_boost];

        for frame_edge in frame_path.edges {
            let mut frame_p4 = self.p4(&frame_edge)?;
            // Build the invariant from the original event input, where the
            // proposal can supply its mass directly.
            let mass = frame_p4.m2().sqrt();
            for boost in &boosts {
                frame_p4 = boost.apply(&frame_p4);
            }
            let momentum = frame_p4.vec3();
            // For a future-directed frame, E + M is at least 2M. Reconstruct
            // E on shell so this stays true of the interval enclosure too.
            let energy = (&mass.powi(2) + momentum.mag2()).sqrt();
            let boost = RestBoost {
                momentum,
                energy,
                mass,
            };
            p4 = boost.apply(&p4);
            boosts.push(boost);
        }

        Ok(p4)
    }

    pub(super) fn frame_path_to_vertex(&self, target: &str) -> LadduPhysicsResult<FramePath> {
        let topology = TopologyIndex::new(self);
        topology
            .frame_path(target)
            .map_err(|failure| LadduPhysicsError::invalid_relation(failure.to_string()))
    }

    pub(super) fn vertex_incoming_p4(&self, vertex: &str) -> LadduPhysicsResult<Vec4> {
        let vertex = self.require_vertex(vertex)?;
        if vertex.incoming.is_empty() {
            return Err(LadduPhysicsError::invalid_relation(format!(
                "vertex `{}` has no incoming edges",
                vertex.name()
            )));
        }
        let topology = TopologyIndex::new(self);
        self.sum_known_except(&topology, &vertex.incoming, "", &mut Vec::new())
            .map_err(super::resolution::ResolveFailure::into_public)
    }
}
