//! Kinematic proposal primitives used by Monte Carlo generators.

use std::{f64::consts::PI, sync::Arc};

use maryada::{Interval, IntervalOps};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    LadduPhysicsError, LadduPhysicsResult,
    histogram::Histogram,
    quantum::ParticleProperties,
    vectors::{RealVec3, RealVec4},
};

mod azimuth;
mod density;
mod transfer_density;

#[doc(hidden)]
pub use azimuth::proven_azimuth;

#[doc(hidden)]
pub use density::PiecewiseDensity;

include!("rng.rs");
include!("mass.rs");
include!("scalar.rs");
include!("initial.rs");
include!("two_body.rs");
include!("transfer.rs");
