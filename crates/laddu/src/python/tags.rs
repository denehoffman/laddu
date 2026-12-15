use std::collections::HashMap;

use laddu_expr::{Tag, TagSelection};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

/// A literal, case-sensitive contribution label.
///
/// Attach a tag with ``amplitude.tagged(tag)``. All contributions inside
/// the amplitude inherit it and keep their own labels. Tags with the
/// same name compare equal. Blank names raise ``ValueError``.
///
/// Combine tags with ``&``, ``|`` and ``~`` to build a :class:`TagSelection`.
#[pyclass(name = "Tag", module = "laddu", frozen, eq, hash, from_py_object)]
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct PyTag {
    inner: Tag,
}

#[pymethods]
impl PyTag {
    #[new]
    fn new(name: String) -> PyResult<Self> {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("a tag must have a nonempty name"));
        }
        Ok(Self {
            inner: Tag::new(name),
        })
    }

    #[getter]
    /// Literal name stored on the expression.
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn __repr__(&self) -> String {
        format!("Tag({:?})", self.name())
    }

    /// Serialize the tag to JSON.
    fn to_json(&self) -> PyResult<String> {
        super::to_json(&self.inner)
    }

    /// Restore a tag from JSON.
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        Self::new(super::from_json(json)?)
    }
}

/// An immutable Boolean expression built from :class:`Tag` objects.
///
/// A term is kept if its own and inherited tags satisfy this expression.
/// Use ``wave & resonance`` for the intersection, ``wave | resonance`` for
/// the union and ``wave & ~resonance`` for the rest of the wave. Python's
/// ``and``, ``or`` and ``not`` raise ``TypeError`` on tags and selections.
///
/// Every referenced label must exist in the model, including labels
/// under ``~``. A valid selection with no matching contributions gives zero.
#[pyclass(
    name = "TagSelection",
    module = "laddu",
    frozen,
    eq,
    hash,
    from_py_object
)]
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct PyTagSelection {
    pub(crate) inner: TagSelection,
}

impl_json_methods!(PyTagSelection);

#[pymethods]
impl PyTagSelection {
    fn __repr__(&self) -> String {
        self.inner.to_string()
    }

    #[getter]
    /// Sorted names mentioned by this selector, including exclusions.
    fn names(&self) -> Vec<String> {
        self.inner.names().into_iter().map(str::to_owned).collect()
    }
}

#[derive(FromPyObject)]
pub(crate) enum Condition {
    Atom(PyTag),
    Compound(PyTagSelection),
}

impl Condition {
    fn into_selection(self) -> TagSelection {
        match self {
            Self::Atom(tag) => tag.inner.into(),
            Self::Compound(query) => query.inner,
        }
    }
}

macro_rules! operators {
    ($ty:ty) => {
        #[pymethods]
        impl $ty {
            fn __and__(&self, other: Condition) -> PyTagSelection {
                PyTagSelection {
                    inner: &self.inner & other.into_selection(),
                }
            }
            fn __or__(&self, other: Condition) -> PyTagSelection {
                PyTagSelection {
                    inner: &self.inner | other.into_selection(),
                }
            }
            fn __invert__(&self) -> PyTagSelection {
                PyTagSelection {
                    inner: !&self.inner,
                }
            }
            fn __bool__(&self) -> PyResult<bool> {
                Err(PyTypeError::new_err(
                    "use &, | and ~ to combine tags instead of and, or and not",
                ))
            }
        }
    };
}
operators!(PyTag);
operators!(PyTagSelection);

#[derive(FromPyObject)]
pub(crate) enum Label {
    Tag(PyTag),
    Name(String),
}

impl Label {
    pub(crate) fn into_tag(self) -> PyResult<Tag> {
        match self {
            Self::Tag(t) => Ok(t.inner),
            Self::Name(name) => Ok(PyTag::new(name)?.inner),
        }
    }
}

#[derive(FromPyObject)]
pub(crate) enum Selection {
    Query(Condition),
    Names(Vec<String>),
}

impl Selection {
    pub(crate) fn into_selection(self) -> TagSelection {
        match self {
            Self::Query(q) => q.into_selection(),
            Self::Names(v) => v.into(),
        }
    }
}

pub(crate) fn components(
    values: Option<HashMap<String, Selection>>,
) -> HashMap<String, TagSelection> {
    values
        .unwrap_or_default()
        .into_iter()
        .map(|(key, selector)| (key, selector.into_selection()))
        .collect()
}
