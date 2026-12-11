use std::{
    fmt::Display,
    ops::{Add, Div, Mul, Sub},
};

use approx::{AbsDiffEq, RelativeEq};
use auto_ops::{impl_op_ex, impl_op_ex_commutative};
use laddu_expr::{Expr, P4Component, ValueKind, atan2, event_p4_component, vector};
use nalgebra::{Vector3, Vector4};
use serde::{Deserialize, Serialize};

use crate::{LadduPhysicsError, LadduPhysicsResult};

fn dot3<'a, T>(lhs: [&'a T; 3], rhs: [&'a T; 3]) -> T
where
    &'a T: Mul<&'a T, Output = T>,
    T: Add<T, Output = T>,
{
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
}

fn cross3<'a, T>(lhs: [&'a T; 3], rhs: [&'a T; 3]) -> [T; 3]
where
    &'a T: Mul<&'a T, Output = T>,
    T: Sub<T, Output = T>,
{
    [
        lhs[1] * rhs[2] - rhs[1] * lhs[2],
        lhs[2] * rhs[0] - rhs[2] * lhs[0],
        lhs[0] * rhs[1] - rhs[0] * lhs[1],
    ]
}

fn lorentz_dot4<'a, T>(lhs: [&'a T; 4], rhs: [&'a T; 4]) -> T
where
    &'a T: Mul<&'a T, Output = T>,
    T: Sub<T, Output = T>,
{
    lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] - lhs[3] * rhs[3]
}

fn boost_factor<'a, T>(gamma: &'a T, square: impl FnOnce(&T) -> T) -> T
where
    &'a T: Add<f64, Output = T>,
    T: Div<T, Output = T>,
{
    square(gamma) / (gamma + 1.0)
}

/// A vector with three components.
///
/// # Examples
/// ```rust
/// use laddu_physics::vectors::RealVec3;
///
/// let cross = RealVec3::x().cross(&RealVec3::y());
/// assert_eq!(cross, RealVec3::z());
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealVec3 {
    /// The x-component of the vector
    pub x: f64,
    /// The y-component of the vector
    pub y: f64,
    /// The z-component of the vector
    pub z: f64,
}

impl Display for RealVec3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:6.3}, {:6.3}, {:6.3}]", self.x, self.y, self.z)
    }
}

impl AbsDiffEq for RealVec3 {
    type Epsilon = <f64 as approx::AbsDiffEq>::Epsilon;

    fn default_epsilon() -> Self::Epsilon {
        f64::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        f64::abs_diff_eq(&self.x, &other.x, epsilon)
            && f64::abs_diff_eq(&self.y, &other.y, epsilon)
            && f64::abs_diff_eq(&self.z, &other.z, epsilon)
    }
}
impl RelativeEq for RealVec3 {
    fn default_max_relative() -> Self::Epsilon {
        f64::default_max_relative()
    }

    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        f64::relative_eq(&self.x, &other.x, epsilon, max_relative)
            && f64::relative_eq(&self.y, &other.y, epsilon, max_relative)
            && f64::relative_eq(&self.z, &other.z, epsilon, max_relative)
    }
}

impl From<RealVec3> for Vector3<f64> {
    fn from(value: RealVec3) -> Self {
        Vector3::new(value.x, value.y, value.z)
    }
}

impl From<Vector3<f64>> for RealVec3 {
    fn from(value: Vector3<f64>) -> Self {
        RealVec3::new(value.x, value.y, value.z)
    }
}

impl TryFrom<Vec<f64>> for RealVec3 {
    type Error = LadduPhysicsError;

    fn try_from(value: Vec<f64>) -> Result<Self, Self::Error> {
        if value.len() != 3 {
            return Err(LadduPhysicsError::custom(
                "Attempted to convert Vec<f64> to RealVec3 for Vec with len != 3",
            ));
        }
        Ok(Self {
            x: value[0],
            y: value[1],
            z: value[2],
        })
    }
}

impl From<RealVec3> for Vec<f64> {
    fn from(value: RealVec3) -> Self {
        vec![value.x, value.y, value.z]
    }
}

impl From<[f64; 3]> for RealVec3 {
    fn from(value: [f64; 3]) -> Self {
        Self {
            x: value[0],
            y: value[1],
            z: value[2],
        }
    }
}

impl From<RealVec3> for [f64; 3] {
    fn from(value: RealVec3) -> Self {
        [value.x, value.y, value.z]
    }
}

impl Default for RealVec3 {
    fn default() -> Self {
        RealVec3::zero()
    }
}

impl RealVec3 {
    /// Create a new 3-vector from its components
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        RealVec3 { x, y, z }
    }

    /// Create a zero vector
    pub const fn zero() -> Self {
        RealVec3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// Create a unit vector pointing in the x-direction
    pub const fn x() -> Self {
        RealVec3 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// Create a unit vector pointing in the y-direction
    pub const fn y() -> Self {
        RealVec3 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
        }
    }

    /// Create a unit vector pointing in the z-direction
    pub const fn z() -> Self {
        RealVec3 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        }
    }

    /// Momentum in the x-direction
    pub fn px(&self) -> f64 {
        self.x
    }

    /// Momentum in the y-direction
    pub fn py(&self) -> f64 {
        self.y
    }

    /// Momentum in the z-direction
    pub fn pz(&self) -> f64 {
        self.z
    }

    /// Create a [`RealVec4`] with this vector as the 3-momentum and the given mass
    pub fn with_mass(&self, mass: f64) -> RealVec4 {
        let e = f64::sqrt(mass * mass + self.mag2());
        RealVec4::new(e, self.px(), self.py(), self.pz())
    }

    /// Create a [`RealVec4`] with this vector as the 3-momentum and the given energy
    pub fn with_energy(&self, energy: f64) -> RealVec4 {
        RealVec4::new(energy, self.px(), self.py(), self.pz())
    }

    /// Compute the dot product of this [`RealVec3`] and another
    pub fn dot(&self, other: &RealVec3) -> f64 {
        dot3([&self.x, &self.y, &self.z], [&other.x, &other.y, &other.z])
    }

    /// Compute the cross product of this [`RealVec3`] and another
    pub fn cross(&self, other: &RealVec3) -> RealVec3 {
        cross3([&self.x, &self.y, &self.z], [&other.x, &other.y, &other.z]).into()
    }

    /// The magnitude of the vector
    pub fn mag(&self) -> f64 {
        f64::sqrt(self.mag2())
    }

    /// The squared magnitude of the vector
    pub fn mag2(&self) -> f64 {
        self.dot(self)
    }

    /// The cosine of the polar angle $`\theta`$
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the vector has zero or invalid
    /// magnitude.
    pub fn costheta(&self) -> LadduPhysicsResult<f64> {
        let mag = self.mag();
        if mag <= 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "vector magnitude",
                "positive when calculating cos(theta)",
                mag,
            ));
        }
        Ok(self.z / self.mag())
    }

    /// The polar angle $`\theta`$
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the vector has zero or invalid
    /// magnitude.
    pub fn theta(&self) -> LadduPhysicsResult<f64> {
        Ok(f64::acos(self.costheta()?))
    }

    /// The azimuthal angle $`\phi`$
    pub fn phi(&self) -> f64 {
        f64::atan2(self.y, self.x)
    }

    /// Create a unit vector in the same direction as this [`RealVec3`]
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the vector has zero or invalid
    /// magnitude.
    pub fn unit(&self) -> LadduPhysicsResult<RealVec3> {
        let mag = self.mag();
        if mag <= 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "vector magnitude",
                "positive when constructing unit vector",
                mag,
            ));
        }
        Ok(RealVec3::new(self.x / mag, self.y / mag, self.z / mag))
    }
}

impl<'a> std::iter::Sum<&'a RealVec3> for RealVec3 {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}
impl std::iter::Sum<RealVec3> for RealVec3 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}

impl_op_ex!(+ |a: &RealVec3, b: &RealVec3| -> RealVec3 { RealVec3::new(a.x + b.x, a.y + b.y, a.z + b.z) });
impl_op_ex!(-|a: &RealVec3, b: &RealVec3| -> RealVec3 {
    RealVec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
});
impl_op_ex!(-|a: &RealVec3| -> RealVec3 { RealVec3::new(-a.x, -a.y, -a.z) });
impl_op_ex_commutative!(+ |a: &RealVec3, b: &f64| -> RealVec3 { RealVec3::new(a.x + b, a.y + b, a.z + b) });
impl_op_ex_commutative!(-|a: &RealVec3, b: &f64| -> RealVec3 {
    RealVec3::new(a.x - b, a.y - b, a.z - b)
});
impl_op_ex_commutative!(*|a: &RealVec3, b: &f64| -> RealVec3 {
    RealVec3::new(a.x * b, a.y * b, a.z * b)
});
impl_op_ex!(/ |a: &RealVec3, b: &f64| -> RealVec3 { RealVec3::new(a.x / b, a.y / b, a.z / b) });

/// A four-vector (Lorentz vector) stored in `(E, p_x, p_y, p_z)` order.
///
/// # Examples
/// ```rust
/// use laddu_physics::vectors::{RealVec3, RealVec4};
///
/// let momentum = RealVec3::new(1.0, 0.0, 0.0);
/// let four_vector = momentum.with_mass(2.0);
/// assert!((four_vector.m2() - 4.0).abs() < 1e-12);
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealVec4 {
    /// Energy component.
    pub e: f64,
    /// Momentum in the x direction.
    pub px: f64,
    /// Momentum in the y direction.
    pub py: f64,
    /// Momentum in the z direction.
    pub pz: f64,
}

impl Display for RealVec4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{:6.3}; {:6.3}, {:6.3}, {:6.3}]",
            self.e, self.px, self.py, self.pz
        )
    }
}

impl AbsDiffEq for RealVec4 {
    type Epsilon = <f64 as approx::AbsDiffEq>::Epsilon;

    fn default_epsilon() -> Self::Epsilon {
        f64::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        f64::abs_diff_eq(&self.e, &other.e, epsilon)
            && f64::abs_diff_eq(&self.px, &other.px, epsilon)
            && f64::abs_diff_eq(&self.py, &other.py, epsilon)
            && f64::abs_diff_eq(&self.pz, &other.pz, epsilon)
    }
}
impl RelativeEq for RealVec4 {
    fn default_max_relative() -> Self::Epsilon {
        f64::default_max_relative()
    }

    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        f64::relative_eq(&self.e, &other.e, epsilon, max_relative)
            && f64::relative_eq(&self.px, &other.px, epsilon, max_relative)
            && f64::relative_eq(&self.py, &other.py, epsilon, max_relative)
            && f64::relative_eq(&self.pz, &other.pz, epsilon, max_relative)
    }
}

impl From<RealVec4> for Vector4<f64> {
    fn from(value: RealVec4) -> Self {
        let [e, px, py, pz] = value.components();
        Vector4::new(e, px, py, pz)
    }
}

impl From<Vector4<f64>> for RealVec4 {
    fn from(value: Vector4<f64>) -> Self {
        RealVec4::new(value.x, value.y, value.z, value.w)
    }
}

impl TryFrom<Vec<f64>> for RealVec4 {
    type Error = LadduPhysicsError;

    fn try_from(value: Vec<f64>) -> Result<Self, Self::Error> {
        if value.len() != 4 {
            return Err(LadduPhysicsError::custom(
                "Attempted to convert Vec<f64> to RealVec4 for Vec with len != 4",
            ));
        }
        Ok(Self {
            e: value[0],
            px: value[1],
            py: value[2],
            pz: value[3],
        })
    }
}

impl From<RealVec4> for Vec<f64> {
    fn from(value: RealVec4) -> Self {
        Vec::from(value.components())
    }
}

impl From<[f64; 4]> for RealVec4 {
    fn from(value: [f64; 4]) -> Self {
        Self {
            e: value[0],
            px: value[1],
            py: value[2],
            pz: value[3],
        }
    }
}

impl From<RealVec4> for [f64; 4] {
    fn from(value: RealVec4) -> Self {
        value.components()
    }
}

impl RealVec4 {
    /// Create a four-vector in metric order `(E, p_x, p_y, p_z)`.
    pub fn new(e: f64, px: f64, py: f64, pz: f64) -> Self {
        RealVec4 { e, px, py, pz }
    }

    /// Return components in the canonical storage order `(E, p_x, p_y, p_z)`.
    ///
    /// The returned array can be iterated directly when encoding external
    /// columns without duplicating the component-order policy.
    pub const fn components(&self) -> [f64; 4] {
        [self.e, self.px, self.py, self.pz]
    }

    /// Momentum in the x-direction
    pub fn px(&self) -> f64 {
        self.px
    }

    /// Momentum in the y-direction
    pub fn py(&self) -> f64 {
        self.py
    }

    /// Momentum in the z-direction
    pub fn pz(&self) -> f64 {
        self.pz
    }

    /// The energy of the 4-vector
    pub fn e(&self) -> f64 {
        self.e
    }

    /// The 3-momentum
    pub fn momentum(&self) -> RealVec3 {
        self.vec3()
    }

    /// The $`\gamma`$ factor $`\frac{1}{\sqrt{1 - \beta^2}}`$.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the energy is not positive or the
    /// resulting velocity is not subluminal.
    pub fn gamma(&self) -> LadduPhysicsResult<f64> {
        let beta = self.beta()?;
        let b2 = beta.dot(&beta);
        if b2 >= 1.0 {
            return Err(LadduPhysicsError::invalid_value("|beta|^2", "< 1", b2));
        }
        Ok(1.0 / f64::sqrt(1.0 - b2))
    }

    /// The $`\vec{\beta}`$ vector $`\frac{\vec{p}}{E}`$.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the four-momentum energy is not
    /// positive.
    pub fn beta(&self) -> LadduPhysicsResult<RealVec3> {
        let e = self.e();
        if e <= 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "four-momentum energy",
                "positive",
                e,
            ));
        }
        Ok(self.momentum() / e)
    }

    /// The invariant mass corresponding to this 4-momentum
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the invariant mass squared is
    /// non-finite or negative.
    pub fn m(&self) -> LadduPhysicsResult<f64> {
        self.mag()
    }

    #[inline(always)]
    /// Return the invariant mass without checking for a spacelike vector.
    pub fn m_unchecked(&self) -> f64 {
        self.m2().sqrt()
    }

    /// Return the signed invariant mass.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the invariant mass squared is
    /// non-finite.
    pub fn signed_m(&self) -> LadduPhysicsResult<f64> {
        self.signed_mag()
    }

    #[inline(always)]
    /// Return the signed invariant mass without checking for finite components.
    pub fn signed_m_unchecked(&self) -> f64 {
        self.signed_mag_unchecked()
    }

    /// The squared invariant mass corresponding to this 4-momentum
    pub fn m2(&self) -> f64 {
        self.mag2()
    }

    /// Compute the Lorentz inner product with another four-vector.
    pub fn dot(&self, other: &Self) -> f64 {
        lorentz_dot4(
            [&self.e, &self.px, &self.py, &self.pz],
            [&other.e, &other.px, &other.py, &other.pz],
        )
    }

    /// Pretty-prints the four-momentum.
    pub fn to_p4_string(&self) -> String {
        let mass = self
            .m()
            .map(|m| format!("{m:.5}"))
            .unwrap_or_else(|_| format!("{:.5}i", (-self.m2()).sqrt()));
        format!(
            "[e = {:.5}; p = ({:.5}, {:.5}, {:.5}); m = {}]",
            self.e(),
            self.px(),
            self.py(),
            self.pz(),
            mass
        )
    }

    /// Alias for [`Self::m`] using the $`+---`$ metric.
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] for non-finite or spacelike four-vectors,
    /// where `m2 < 0`.
    pub fn mag(&self) -> LadduPhysicsResult<f64> {
        let mag2 = self.mag2();

        if !mag2.is_finite() {
            return Err(LadduPhysicsError::invalid_value(
                "magnitude squared",
                "finite",
                mag2,
            ));
        }

        if mag2 < 0.0 {
            return Err(LadduPhysicsError::invalid_value(
                "magnitude squared",
                "nonnegative",
                mag2,
            ));
        }

        Ok(mag2.sqrt())
    }

    /// Signed invariant mass useful for diagnostics:
    ///
    /// - `sqrt(mag2)` for timelike/null vectors
    /// - `-sqrt(-mag2)` for spacelike vectors
    ///
    /// # Errors
    ///
    /// Returns [`LadduPhysicsError`] when the invariant magnitude squared is
    /// non-finite.
    pub fn signed_mag(&self) -> LadduPhysicsResult<f64> {
        let mag2 = self.mag2();

        if !mag2.is_finite() {
            return Err(LadduPhysicsError::invalid_value(
                "magnitude squared",
                "finite",
                mag2,
            ));
        }

        if mag2 >= 0.0 {
            Ok(mag2.sqrt())
        } else {
            Ok(-(-mag2).sqrt())
        }
    }

    #[inline(always)]
    /// Return the signed magnitude without checking for finite components.
    pub fn signed_mag_unchecked(&self) -> f64 {
        let mag2 = self.mag2();
        if mag2 >= 0.0 {
            mag2.sqrt()
        } else {
            -(-mag2).sqrt()
        }
    }

    /// Alias for [`Self::m2`], the squared invariant mass in the $`+---`$ metric.
    pub fn mag2(&self) -> f64 {
        self.e * self.e - (self.px * self.px + self.py * self.py + self.pz * self.pz)
    }

    /// Gives the vector boosted along a $`\vec{\beta}`$ vector.
    pub fn boost(&self, beta: &RealVec3) -> Self {
        let b2 = beta.dot(beta);
        if b2 == 0.0 {
            return *self;
        }
        let gamma = 1.0 / f64::sqrt(1.0 - b2);
        let factor = boost_factor(&gamma, |gamma| gamma * gamma);
        let p3 = self.vec3() + beta * (factor * self.vec3().dot(beta) + gamma * self.e);
        RealVec4::new(gamma * (self.e + beta.dot(&self.vec3())), p3.x, p3.y, p3.z)
    }

    /// The 3-vector contained in this 4-vector
    pub fn vec3(&self) -> RealVec3 {
        RealVec3 {
            x: self.px,
            y: self.py,
            z: self.pz,
        }
    }
}

impl_op_ex!(+ |a: &RealVec4, b: &RealVec4| -> RealVec4 { RealVec4::new(a.e + b.e, a.px + b.px, a.py + b.py, a.pz + b.pz) });
impl_op_ex!(-|a: &RealVec4, b: &RealVec4| -> RealVec4 {
    RealVec4::new(a.e - b.e, a.px - b.px, a.py - b.py, a.pz - b.pz)
});
impl_op_ex!(-|a: &RealVec4| -> RealVec4 { RealVec4::new(a.e, -a.px, -a.py, -a.pz) });

impl<'a> std::iter::Sum<&'a RealVec4> for RealVec4 {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::new(0.0, 0.0, 0.0, 0.0), |a, b| a + b)
    }
}

impl std::iter::Sum<RealVec4> for RealVec4 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::new(0.0, 0.0, 0.0, 0.0), |a, b| a + b)
    }
}

/// Expression-valued vector with three spatial components.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vec3 {
    /// Symbolic x component.
    pub x: Expr,
    /// Symbolic y component.
    pub y: Expr,
    /// Symbolic z component.
    pub z: Expr,
}

impl Vec3 {
    /// Construct a symbolic Cartesian three-vector.
    pub fn new(x: impl Into<Expr>, y: impl Into<Expr>, z: impl Into<Expr>) -> Self {
        Self {
            x: x.into(),
            y: y.into(),
            z: z.into(),
        }
    }

    /// Return the symbolic zero vector.
    pub fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    /// Return the positive x-axis unit vector.
    pub fn x() -> Self {
        Self::new(1.0, 0.0, 0.0)
    }

    /// Return the positive y-axis unit vector.
    pub fn y() -> Self {
        Self::new(0.0, 1.0, 0.0)
    }

    /// Return the positive z-axis unit vector.
    pub fn z() -> Self {
        Self::new(0.0, 0.0, 1.0)
    }

    /// Read the spatial components of a named event four-vector.
    pub fn event(prefix: &str) -> Self {
        Self::new(
            event_p4_component(prefix, P4Component::Px),
            event_p4_component(prefix, P4Component::Py),
            event_p4_component(prefix, P4Component::Pz),
        )
    }

    /// Return the x momentum component.
    pub fn px(&self) -> Expr {
        self.x.clone()
    }

    /// Return the y momentum component.
    pub fn py(&self) -> Expr {
        self.y.clone()
    }

    /// Return the z momentum component.
    pub fn pz(&self) -> Expr {
        self.z.clone()
    }

    /// Compute the Euclidean inner product.
    pub fn dot(&self, other: &Self) -> Expr {
        dot3([&self.x, &self.y, &self.z], [&other.x, &other.y, &other.z])
    }

    /// Compute the Cartesian cross product.
    pub fn cross(&self, other: &Self) -> Self {
        let [x, y, z] = cross3([&self.x, &self.y, &self.z], [&other.x, &other.y, &other.z]);
        Self::new(x, y, z)
    }

    /// Return the squared Euclidean magnitude.
    pub fn mag2(&self) -> Expr {
        self.x.powi(2) + self.y.powi(2) + self.z.powi(2)
    }

    /// Return the Euclidean magnitude.
    pub fn mag(&self) -> Expr {
        kinematic_sqrt(self.mag2())
    }

    /// Return the cosine of the polar angle.
    pub fn costheta(&self) -> Expr {
        &self.z / self.mag()
    }

    /// Return a vector normalized to unit magnitude.
    pub fn unit(&self) -> Self {
        self / &self.mag()
    }

    /// Return the azimuthal angle.
    pub fn phi(&self) -> Expr {
        atan2(self.py(), self.px())
    }

    /// Promote this momentum to a four-vector with the given invariant mass.
    pub fn with_mass(&self, mass: impl Into<Expr>) -> Vec4 {
        let mass = mass.into();
        Vec4::new(
            kinematic_sqrt(mass.powi(2) + self.mag2()),
            self.px(),
            self.py(),
            self.pz(),
        )
    }

    /// Promote this momentum to a four-vector with the given energy.
    pub fn with_energy(&self, energy: impl Into<Expr>) -> Vec4 {
        Vec4::new(energy, self.px(), self.py(), self.pz())
    }

    /// Convert this vector to a vector-valued expression.
    pub fn as_expr(&self) -> Expr {
        vector([self.x.clone(), self.y.clone(), self.z.clone()])
    }

    fn scale(&self, scalar: impl Into<Expr>) -> Self {
        let scalar = scalar.into();
        Self::new(&self.x * &scalar, &self.y * &scalar, &self.z * scalar)
    }
}

impl From<RealVec3> for Vec3 {
    fn from(value: RealVec3) -> Self {
        Self::new(value.x, value.y, value.z)
    }
}

impl Default for Vec3 {
    fn default() -> Self {
        Self::zero()
    }
}

impl_op_ex!(+ |a: &Vec3, b: &Vec3| -> Vec3 { Vec3::new(&a.x + &b.x, &a.y + &b.y, &a.z + &b.z) });
impl_op_ex!(-|a: &Vec3, b: &Vec3| -> Vec3 { Vec3::new(&a.x - &b.x, &a.y - &b.y, &a.z - &b.z) });
impl_op_ex!(-|a: &Vec3| -> Vec3 { Vec3::new(-&a.x, -&a.y, -&a.z) });
impl_op_ex!(*|a: &Vec3, b: &Expr| -> Vec3 { a.scale(b) });
impl_op_ex!(*|a: &Expr, b: &Vec3| -> Vec3 { b.scale(a) });
impl_op_ex!(*|a: &Vec3, b: &f64| -> Vec3 { a.scale(b) });
impl_op_ex!(*|a: &f64, b: &Vec3| -> Vec3 { b.scale(a) });
impl_op_ex!(/ |a: &Vec3, b: &Expr| -> Vec3 {
    Vec3::new(&a.x / b, &a.y / b, &a.z / b)
});
impl_op_ex!(/ |a: &Vec3, b: &f64| -> Vec3 {
    Vec3::new(&a.x / b, &a.y / b, &a.z / b)
});

/// Expression-valued four-vector in `(E, p_x, p_y, p_z)` order with a `+---` metric.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vec4 {
    /// Energy component.
    pub e: Expr,
    /// Momentum in the x direction.
    pub px: Expr,
    /// Momentum in the y direction.
    pub py: Expr,
    /// Momentum in the z direction.
    pub pz: Expr,
}

impl Vec4 {
    /// Create a symbolic four-vector in metric order `(E, p_x, p_y, p_z)`.
    pub fn new(
        e: impl Into<Expr>,
        px: impl Into<Expr>,
        py: impl Into<Expr>,
        pz: impl Into<Expr>,
    ) -> Self {
        Self {
            e: e.into(),
            px: px.into(),
            py: py.into(),
            pz: pz.into(),
        }
    }

    /// Read a named event four-vector.
    pub fn event(prefix: &str) -> Self {
        Self::new(
            event_p4_component(prefix, P4Component::E),
            event_p4_component(prefix, P4Component::Px),
            event_p4_component(prefix, P4Component::Py),
            event_p4_component(prefix, P4Component::Pz),
        )
    }

    /// Return the x momentum expression.
    pub fn px(&self) -> Expr {
        self.px.clone()
    }

    /// Return the y momentum expression.
    pub fn py(&self) -> Expr {
        self.py.clone()
    }

    /// Return the z momentum expression.
    pub fn pz(&self) -> Expr {
        self.pz.clone()
    }

    /// Return the energy expression.
    pub fn e(&self) -> Expr {
        self.e.clone()
    }

    /// Return the spatial momentum.
    pub fn momentum(&self) -> Vec3 {
        self.vec3()
    }

    /// Return the spatial three-vector.
    pub fn vec3(&self) -> Vec3 {
        Vec3::new(self.px(), self.py(), self.pz())
    }

    /// Return the three-velocity `p / E`.
    pub fn beta(&self) -> Vec3 {
        self.momentum() / self.e()
    }

    /// Return the Lorentz factor.
    pub fn gamma(&self) -> Expr {
        lorentz_gamma(&self.beta())
    }

    /// Return the squared invariant mass.
    pub fn m2(&self) -> Expr {
        self.mag2()
    }

    /// Return the invariant mass.
    pub fn m(&self) -> Expr {
        self.mag()
    }

    /// Compute the Lorentz inner product with another symbolic four-vector.
    pub fn dot(&self, other: &Self) -> Expr {
        lorentz_dot4(
            [&self.e, &self.px, &self.py, &self.pz],
            [&other.e, &other.px, &other.py, &other.pz],
        )
    }

    /// Alias for [`Self::m2`], the squared invariant mass.
    pub fn mag2(&self) -> Expr {
        self.dot(self)
    }

    /// Alias for [`Self::m`], the invariant mass, continued to the complex plane for spacelike vectors.
    pub fn mag(&self) -> Expr {
        self.mag2().csqrt()
    }

    /// Apply a Lorentz boost by a three-velocity.
    pub fn boost(&self, beta: &Vec3) -> Self {
        let gamma = lorentz_gamma(beta);
        let factor = boost_factor(&gamma, |gamma| gamma.powi(2));
        let p3 = self.vec3() + beta * ((factor * self.vec3().dot(beta)) + &gamma * &self.e);
        Self::new(gamma * (&self.e + beta.dot(&self.vec3())), p3.x, p3.y, p3.z)
    }

    /// Convert this four-vector to a vector-valued expression.
    pub fn as_expr(&self) -> Expr {
        vector([
            self.e.clone(),
            self.px.clone(),
            self.py.clone(),
            self.pz.clone(),
        ])
    }
}

fn lorentz_gamma(beta: &Vec3) -> Expr {
    1.0 / kinematic_sqrt(1.0 - beta.mag2())
}

fn kinematic_sqrt(value: Expr) -> Expr {
    let graph = value.to_graph();
    let mut semantics = Vec::with_capacity(graph.nodes().len());
    for node in graph.nodes() {
        semantics.push(node.semantics(&semantics));
    }
    if semantics[graph.root().index()].value_kind == ValueKind::Real {
        value.sqrt()
    } else {
        value.csqrt()
    }
}

impl From<RealVec4> for Vec4 {
    fn from(value: RealVec4) -> Self {
        Self::new(value.e, value.px, value.py, value.pz)
    }
}

impl_op_ex!(+ |a: &Vec4, b: &Vec4| -> Vec4 {
    Vec4::new(&a.e + &b.e, &a.px + &b.px, &a.py + &b.py, &a.pz + &b.pz)
});
impl_op_ex!(-|a: &Vec4, b: &Vec4| -> Vec4 {
    Vec4::new(&a.e - &b.e, &a.px - &b.px, &a.py - &b.py, &a.pz - &b.pz)
});
impl_op_ex!(-|a: &Vec4| -> Vec4 { Vec4::new(-&a.e, -&a.px, -&a.py, -&a.pz) });

#[cfg(test)]
mod tests {
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use fastrand::Rng;
    use laddu_compile::{CompileOptions, CompiledModel};
    use laddu_runtime::CpuBackend;
    use nalgebra::{Vector3, Vector4};
    use num::complex::Complex64;

    use super::*;

    fn evaluate(expr: laddu_expr::Expr) -> Complex64 {
        // The fixtures check vector algebra against direct numerical formulae,
        // independent of the compiler's separately tested optimization passes.
        let model =
            CompiledModel::from_expr_with_options(&expr, &CompileOptions::without_optimizations())
                .unwrap();
        let params = model.params().default_values();
        CpuBackend.prepare(&model).evaluate(&params).unwrap()
    }

    fn evaluate_real(expr: Expr) -> f64 {
        evaluate(expr).re
    }

    fn assert_symbolic_vec4_eq(symbolic: Vec4, real: RealVec4, epsilon: f64) {
        assert_relative_eq!(evaluate_real(symbolic.e), real.e, epsilon = epsilon);
        assert_relative_eq!(evaluate_real(symbolic.px), real.px, epsilon = epsilon);
        assert_relative_eq!(evaluate_real(symbolic.py), real.py, epsilon = epsilon);
        assert_relative_eq!(evaluate_real(symbolic.pz), real.pz, epsilon = epsilon);
    }

    #[test]
    fn test_display() {
        let v3 = RealVec3::new(1.2341, -2.3452, 3.4563);
        assert_eq!(format!("{}", v3), "[ 1.234, -2.345,  3.456]");
        let v4 = RealVec4::new(4.5674, 1.2341, -2.3452, 3.4563);
        assert_eq!(format!("{}", v4), "[ 4.567;  1.234, -2.345,  3.456]");
    }

    #[test]
    fn test_vec_vector_conversion() {
        let v = RealVec3::new(1.0, 2.0, 3.0);
        let vector3: Vec<f64> = v.into();
        assert_eq!(vector3[0], 1.0);
        assert_eq!(vector3[1], 2.0);
        assert_eq!(vector3[2], 3.0);

        let v_from_vec: RealVec3 = vector3.try_into().unwrap();
        assert_eq!(v_from_vec, v);

        let v = RealVec4::new(1.0, 2.0, 3.0, 4.0);
        let vector4: Vec<f64> = v.into();
        assert_eq!(vector4[0], 1.0);
        assert_eq!(vector4[1], 2.0);
        assert_eq!(vector4[2], 3.0);
        assert_eq!(vector4[3], 4.0);

        let v_from_vec: RealVec4 = vector4.try_into().unwrap();
        assert_eq!(v_from_vec, v);
    }

    #[test]
    fn test_vec_array_conversion() {
        let arr = [1.0, 2.0, 3.0];
        let v: RealVec3 = arr.into();
        assert_eq!(v, RealVec3::new(1.0, 2.0, 3.0));

        let back_to_array: [f64; 3] = v.into();
        assert_eq!(back_to_array, arr);

        let arr = [1.0, 2.0, 3.0, 4.0];
        let v: RealVec4 = arr.into();
        assert_eq!(v, RealVec4::new(1.0, 2.0, 3.0, 4.0));

        let back_to_array: [f64; 4] = v.into();
        assert_eq!(back_to_array, arr);
        assert_eq!(v.components(), arr);
    }

    #[test]
    fn test_vec_nalgebra_conversion() {
        let v = RealVec3::new(1.0, 2.0, 3.0);
        let vector3: Vector3<f64> = v.into();
        assert_eq!(vector3.x, 1.0);
        assert_eq!(vector3.y, 2.0);
        assert_eq!(vector3.z, 3.0);

        let v_from_vec: RealVec3 = vector3.into();
        assert_eq!(v_from_vec, v);

        let v = RealVec4::new(1.0, 2.0, 3.0, 4.0);
        let vector4: Vector4<f64> = v.into();
        assert_eq!(vector4.x, 1.0);
        assert_eq!(vector4.y, 2.0);
        assert_eq!(vector4.z, 3.0);
        assert_eq!(vector4.w, 4.0);

        let v_from_vec: RealVec4 = vector4.into();
        assert_eq!(v_from_vec, v);
    }

    #[test]
    fn test_vec_sums() {
        let vectors = [RealVec3::new(1.0, 2.0, 3.0), RealVec3::new(4.0, 5.0, 6.0)];
        let sum: RealVec3 = vectors.iter().sum();
        assert_eq!(sum, RealVec3::new(5.0, 7.0, 9.0));
        let sum: RealVec3 = vectors.into_iter().sum();
        assert_eq!(sum, RealVec3::new(5.0, 7.0, 9.0));

        let vectors = [
            RealVec4::new(1.0, 2.0, 3.0, 4.0),
            RealVec4::new(4.0, 5.0, 6.0, 7.0),
        ];
        let sum: RealVec4 = vectors.iter().sum();
        assert_eq!(sum, RealVec4::new(5.0, 7.0, 9.0, 11.0));
        let sum: RealVec4 = vectors.into_iter().sum();
        assert_eq!(sum, RealVec4::new(5.0, 7.0, 9.0, 11.0));
    }

    #[test]
    fn test_three_to_four_momentum_conversion() {
        let p3 = RealVec3::new(1.0, 2.0, 3.0);
        let target_p4 = RealVec4::new(10.0, 1.0, 2.0, 3.0);
        let p4_from_mass = p3.with_mass(target_p4.m().unwrap());
        assert_eq!(target_p4.e(), p4_from_mass.e());
        assert_eq!(target_p4.px(), p4_from_mass.px());
        assert_eq!(target_p4.py(), p4_from_mass.py());
        assert_eq!(target_p4.pz(), p4_from_mass.pz());
        let p4_from_energy = p3.with_energy(target_p4.e());
        assert_eq!(target_p4.e(), p4_from_energy.e());
        assert_eq!(target_p4.px(), p4_from_energy.px());
        assert_eq!(target_p4.py(), p4_from_energy.py());
        assert_eq!(target_p4.pz(), p4_from_energy.pz());
    }

    #[test]
    fn test_four_momentum_basics() {
        let p = RealVec4::new(10.0, 3.0, 4.0, 5.0);
        assert_eq!(p.e(), 10.0);
        assert_eq!(p.px(), 3.0);
        assert_eq!(p.py(), 4.0);
        assert_eq!(p.pz(), 5.0);
        assert_eq!(p.momentum().px(), 3.0);
        assert_eq!(p.momentum().py(), 4.0);
        assert_eq!(p.momentum().pz(), 5.0);
        assert_relative_eq!(p.beta().unwrap().x, 0.3);
        assert_relative_eq!(p.beta().unwrap().y, 0.4);
        assert_relative_eq!(p.beta().unwrap().z, 0.5);
        assert_relative_eq!(p.m2(), 50.0);
        assert_relative_eq!(p.m().unwrap(), f64::sqrt(50.0));
        assert_eq!(
            p.to_p4_string().to_string(),
            "[e = 10.00000; p = (3.00000, 4.00000, 5.00000); m = 7.07107]"
        );
        assert_relative_eq!(RealVec3::x().x, 1.0);
        assert_relative_eq!(RealVec3::x().y, 0.0);
        assert_relative_eq!(RealVec3::x().z, 0.0);
        assert_relative_eq!(RealVec3::y().x, 0.0);
        assert_relative_eq!(RealVec3::y().y, 1.0);
        assert_relative_eq!(RealVec3::y().z, 0.0);
        assert_relative_eq!(RealVec3::z().x, 0.0);
        assert_relative_eq!(RealVec3::z().y, 0.0);
        assert_relative_eq!(RealVec3::z().z, 1.0);
        assert_relative_eq!(RealVec3::default().x, 0.0);
        assert_relative_eq!(RealVec3::default().y, 0.0);
        assert_relative_eq!(RealVec3::default().z, 0.0);
    }

    #[test]
    fn test_three_momentum_basics() {
        let p = RealVec4::new(10.0, 3.0, 4.0, 5.0);
        let q = RealVec4::new(0.0, 1.2, -3.4, 7.6);
        let p3_view = p.momentum();
        let q3_view = q.momentum();
        assert_eq!(p3_view.px(), 3.0);
        assert_eq!(p3_view.py(), 4.0);
        assert_eq!(p3_view.pz(), 5.0);
        assert_relative_eq!(p3_view.mag2(), 50.0);
        assert_relative_eq!(p3_view.mag(), f64::sqrt(50.0));
        assert_relative_eq!(p3_view.costheta().unwrap(), 5.0 / f64::sqrt(50.0));
        assert_relative_eq!(p3_view.theta().unwrap(), f64::acos(5.0 / f64::sqrt(50.0)));
        assert_relative_eq!(p3_view.phi(), f64::atan2(4.0, 3.0));
        assert_relative_eq!(
            p3_view.unit().unwrap(),
            RealVec3::new(
                3.0 / f64::sqrt(50.0),
                4.0 / f64::sqrt(50.0),
                5.0 / f64::sqrt(50.0)
            )
        );
        assert_relative_eq!(p3_view.cross(&q3_view), RealVec3::new(47.4, -16.8, -15.0));
    }

    #[test]
    fn test_vec_equality() {
        let p = RealVec3::new(1.1, 2.2, 3.3);
        let p2 = RealVec3::new(1.1 * 2.0, 2.2 * 2.0, 3.3 * 2.0);
        assert_abs_diff_eq!(p * 2.0, p2);
        assert_relative_eq!(p * 2.0, p2);
    }

    #[test]
    fn test_boost_com() {
        let p = RealVec4::new(10.0, 3.0, 4.0, 5.0);
        let zero = p.boost(&-p.beta().unwrap()).momentum();
        assert_relative_eq!(zero, RealVec3::zero());
    }

    #[test]
    fn test_boost() {
        let p0 = RealVec4::new(1.0, 0.0, 0.0, 0.0);
        assert_relative_eq!(p0.gamma().unwrap(), 1.0);
        let p0 = RealVec4::new(1.0, f64::sqrt(3.0) / 2.0, 0.0, 0.0);
        assert_relative_eq!(p0.gamma().unwrap(), 2.0);
        let p1 = RealVec4::new(10.0, 3.0, 4.0, 5.0);
        let p2 = RealVec4::new(9.0, 3.4, 2.3, 1.2);
        let p1_boosted = p1.boost(&-p2.beta().unwrap());
        assert_relative_eq!(p1_boosted.e(), 8.157632144622882);
        assert_relative_eq!(p1_boosted.px(), -0.6489200627053444);
        assert_relative_eq!(p1_boosted.py(), 1.5316128987581492);
        assert_relative_eq!(p1_boosted.pz(), 3.712145860221643);
    }

    #[test]
    fn real_and_symbolic_vector_formulas_agree_on_finite_inputs() {
        let mut rng = Rng::with_seed(0x5645_4354_4f52);

        for _ in 0..32 {
            let a3 = RealVec3::new(
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
            );
            let b3 = RealVec3::new(
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
            );
            let a = Vec3::from(a3);
            let b = Vec3::from(b3);
            assert_relative_eq!(evaluate_real(a.dot(&b)), a3.dot(&b3), epsilon = 1e-11);
            let symbolic_cross = a.cross(&b);
            let real_cross = a3.cross(&b3);
            assert_relative_eq!(
                evaluate_real(symbolic_cross.x),
                real_cross.x,
                epsilon = 1e-11
            );
            assert_relative_eq!(
                evaluate_real(symbolic_cross.y),
                real_cross.y,
                epsilon = 1e-11
            );
            assert_relative_eq!(
                evaluate_real(symbolic_cross.z),
                real_cross.z,
                epsilon = 1e-11
            );

            let p = RealVec4::new(
                rng.f64() * 9.0 + 1.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
            );
            let q = RealVec4::new(
                rng.f64() * 9.0 + 1.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
                rng.f64() * 10.0 - 5.0,
            );
            let symbolic_p = Vec4::from(p);
            let symbolic_q = Vec4::from(q);
            assert_relative_eq!(
                evaluate_real(symbolic_p.dot(&symbolic_q)),
                p.dot(&q),
                epsilon = 1e-11
            );
            assert_relative_eq!(evaluate_real(symbolic_p.m2()), p.m2(), epsilon = 1e-11);

            let beta = RealVec3::new(
                rng.f64() * 0.6 - 0.3,
                rng.f64() * 0.6 - 0.3,
                rng.f64() * 0.6 - 0.3,
            );
            assert_symbolic_vec4_eq(
                Vec4::from(p).boost(&Vec3::from(beta)),
                p.boost(&beta),
                1e-10,
            );
        }
    }

    #[test]
    fn vector_formula_boundaries_remain_well_defined() {
        let p = RealVec4::new(2.0, 0.25, -0.5, 1.0);
        assert_eq!(p.boost(&RealVec3::zero()), p);
        assert_symbolic_vec4_eq(Vec4::from(p).boost(&Vec3::zero()), p, 1e-12);

        let near_zero = RealVec3::new(1e-12, -1e-12, 1e-12);
        assert_symbolic_vec4_eq(
            Vec4::from(p).boost(&Vec3::from(near_zero)),
            p.boost(&near_zero),
            1e-12,
        );

        let near_lightlike = RealVec4::new(1.0, 1.0 - 1e-12, 0.0, 0.0);
        assert_relative_eq!(
            evaluate_real(Vec4::from(near_lightlike).m2()),
            near_lightlike.m2(),
            epsilon = 1e-15
        );

        let near_light_speed = RealVec3::new(1.0 - 1e-12, 0.0, 0.0);
        assert_symbolic_vec4_eq(
            Vec4::from(p).boost(&Vec3::from(near_light_speed)),
            p.boost(&near_light_speed),
            1e-6,
        );
    }

    #[test]
    fn collinear_frame_composition_matches_combined_boost() {
        let p = RealVec4::new(5.0, 0.4, -0.2, 1.5);
        let first = 0.2;
        let second = -0.35;
        let combined = (first + second) / (1.0 + first * second);

        let sequential = p
            .boost(&RealVec3::new(first, 0.0, 0.0))
            .boost(&RealVec3::new(second, 0.0, 0.0));
        let direct = p.boost(&RealVec3::new(combined, 0.0, 0.0));
        assert_relative_eq!(sequential, direct, epsilon = 1e-12);
        assert_symbolic_vec4_eq(
            Vec4::from(p)
                .boost(&Vec3::new(first, 0.0, 0.0))
                .boost(&Vec3::new(second, 0.0, 0.0)),
            sequential,
            1e-12,
        );
    }

    #[test]
    fn expression_vectors_build_and_evaluate_scalar_observables() {
        let p = Vec4::new(10.0, 3.0, 4.0, 5.0);
        assert_eq!(evaluate(p.m2()), Complex64::from(50.0));
        assert_eq!(evaluate(p.momentum().mag2()), Complex64::from(50.0));

        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(evaluate(a.dot(&b)), Complex64::from(32.0));
        assert_eq!(evaluate(a.cross(&b).z), Complex64::from(-3.0));
    }
}
