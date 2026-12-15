//! Symbolic expression graphs and parameter definitions used throughout `laddu`.
//!
//! This crate provides shareable expression DAGs, parameter layouts and values,
//! and optional graph visualization support.

mod error;
mod expr_index;
mod expression;
mod linear_algebra;
/// Parameter definitions, layouts, registries, and concrete values.
pub mod parameters;
mod tags;
mod visualization;
pub use tags::{Tag, TagSelection};

pub use error::{ExprError, ExprGraphError, ExprResult, ExprShapeError, ParamError, ParamResult};
pub use expr_index::ExprIndex;
pub use expression::*;
pub use linear_algebra::{block, concatenate, diag, eye, ones, stack, zeros};
pub use visualization::*;
