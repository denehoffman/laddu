//! Boolean queries on the tags of amplitude contributions.

use std::{
    collections::BTreeSet,
    fmt,
    ops::{BitAnd, BitOr, Not},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

/// A label that can be attached to an expression or used in a projection.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Tag(Arc<str>);

impl Tag {
    /// Create a tag. Names are literal and case sensitive.
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self(name.into())
    }

    /// The name as stored in expression metadata.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl From<Tag> for Arc<str> {
    fn from(tag: Tag) -> Self {
        tag.0
    }
}

impl From<&Tag> for Arc<str> {
    fn from(tag: &Tag) -> Self {
        Arc::clone(&tag.0)
    }
}

/// An immutable predicate on a single contribution's set of labels.
/// Use `&`, `|` and `!` to combine predicates.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum TagSelection {
    /// Matches the named tag.
    Has(Tag),
    /// Matches any operand (false for no operands).
    Any(Vec<Self>),
    /// Matches all operands (true for no operands).
    All(Vec<Self>),
    /// Matches the complement.
    Not(Box<Self>),
}

impl TagSelection {
    /// Select terms carrying at least one given name. An empty list selects nothing.
    pub fn any(names: impl IntoIterator<Item = impl Into<Arc<str>>>) -> Self {
        Self::combine(
            false,
            names.into_iter().map(|name| Self::Has(Tag::new(name))),
        )
    }

    fn combine(and: bool, items: impl IntoIterator<Item = Self>) -> Self {
        let mut terms = Vec::new();
        for item in items {
            match item {
                Self::All(v) if and => terms.extend(v),
                Self::Any(v) if !and => terms.extend(v),
                term => terms.push(term),
            }
        }
        terms.sort_unstable();
        terms.dedup();
        if terms.len() == 1 {
            terms.remove(0)
        } else if and {
            Self::All(terms)
        } else {
            Self::Any(terms)
        }
    }

    /// All referenced names, including those under negation.
    pub fn names(&self) -> BTreeSet<&str> {
        fn visit<'a>(query: &'a TagSelection, names: &mut BTreeSet<&'a str>) {
            match query {
                TagSelection::Has(tag) => {
                    names.insert(tag.name());
                }
                TagSelection::Not(q) => visit(q, names),
                TagSelection::All(v) | TagSelection::Any(v) => {
                    for q in v {
                        visit(q, names);
                    }
                }
            }
        }
        let mut names = BTreeSet::new();
        visit(self, &mut names);
        names
    }

    /// Evaluate the whole predicate on one contribution.
    pub fn matches(&self, has: &impl Fn(&str) -> bool) -> bool {
        match self {
            Self::Has(tag) => has(tag.name()),
            Self::Not(q) => !q.matches(has),
            Self::All(v) => v.iter().all(|q| q.matches(has)),
            Self::Any(v) => v.iter().any(|q| q.matches(has)),
        }
    }
}

impl fmt::Display for TagSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Has(tag) => write!(f, "Tag({:?})", tag.name()),
            Self::Not(q) => write!(f, "~{q}"),
            Self::All(v) | Self::Any(v) => {
                let join = if matches!(self, Self::All(_)) {
                    " & "
                } else {
                    " | "
                };
                write!(
                    f,
                    "({})",
                    v.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(join)
                )
            }
        }
    }
}

impl From<Tag> for TagSelection {
    fn from(tag: Tag) -> Self {
        Self::Has(tag)
    }
}

impl From<&Tag> for TagSelection {
    fn from(tag: &Tag) -> Self {
        Self::Has(tag.clone())
    }
}

impl From<&TagSelection> for TagSelection {
    fn from(value: &TagSelection) -> Self {
        value.clone()
    }
}

impl<const N: usize> From<[&str; N]> for TagSelection {
    fn from(tags: [&str; N]) -> Self {
        Self::any(tags)
    }
}

impl From<Vec<String>> for TagSelection {
    fn from(tags: Vec<String>) -> Self {
        Self::any(tags)
    }
}

macro_rules! tag_ops {
    ($t:ty) => {
        impl<R: Into<TagSelection>> BitAnd<R> for $t {
            type Output = TagSelection;
            fn bitand(self, rhs: R) -> Self::Output {
                TagSelection::combine(true, [self.into(), rhs.into()])
            }
        }
        impl<R: Into<TagSelection>> BitOr<R> for $t {
            type Output = TagSelection;
            fn bitor(self, rhs: R) -> Self::Output {
                TagSelection::combine(false, [self.into(), rhs.into()])
            }
        }
        impl Not for $t {
            type Output = TagSelection;
            fn not(self) -> Self::Output {
                TagSelection::Not(Box::new(self.into()))
            }
        }
    };
}

tag_ops!(Tag);
tag_ops!(&Tag);
tag_ops!(TagSelection);
tag_ops!(&TagSelection);
