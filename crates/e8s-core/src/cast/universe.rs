//! universe --- what a selector resolves against: a source's spot IDs, cast tables and forms
//!
//! A universe numbers its spot IDs in source order; IDs that only a form names come after them,
//! numbered as they first appear. Every word resolves to such numbers.
//!
//! Contains:
//!     SpotRow: one spot of a cast: its ID, group, tags and shape kind
//!     NamedIds: named lists of IDs in their stored order
//!     CastTable: the groups, spots and named selections of a cast, in their stored order
//!     Universe: the spot IDs, cast tables and forms one source holds, indexed for lookups
//!     Universe::new(): indexes a source's IDs, cast and forms
//!     Universe::name(): returns the ID a number stands for
//!     Universe::resolve_word(): resolves one word to spot numbers, in the word's own order
//!     Universe::check_ids(): checks that every listed ID is in the universe

use std::collections::{HashMap, HashSet};

use super::grammar::{Expression, Token, bad_token};
use super::normalize::{ALL_WORD, KIND_SEPARATOR};
use crate::base::error::{CoreError, CoreResult};
use crate::base::error_codes::{ErrorCode, ErrorKind};
use crate::base::ranges::{parse_range, split_id};
use crate::base::similar::close_matches;
use crate::base::text::{TextHost, str_repr};
use crate::base::text_bytes::{code_points, lossy};

const PREFIX_MARK: u8 = b'*';
const RANGE_DASH: u8 = b'-';
const SHAPE_KINDS: [&[u8]; 2] = [b"circle", b"rectangle"];
const SPOT_KINDS: [&[u8]; 4] = [b"group", b"tag", b"shape", b"sel"];
const FORM_KIND: &[u8] = b"form";

/// Holds one spot of a cast.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpotRow {
    /// The spot's ID.
    pub id: Vec<u8>,
    /// The key of the spot's group.
    pub group: Vec<u8>,
    /// The spot's tags, in their stored order.
    pub tags: Vec<Vec<u8>>,
    /// The kind of the spot's shape, `circle` or `rectangle`.
    pub shape: Vec<u8>,
}

/// Holds the groups, spots and named selections of a cast, in their stored order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CastTable {
    /// The group keys.
    pub groups: Vec<Vec<u8>>,
    /// The spots, in creation order.
    pub spots: Vec<SpotRow>,
    /// Each named selection and the IDs it holds.
    pub selections: NamedIds,
}

/// Holds named lists of IDs in their stored order: forms and their members, or selections.
pub type NamedIds = Vec<(Vec<u8>, Vec<Vec<u8>>)>;

/// Holds a table of named lists of spot numbers, with its names in their stored order.
#[derive(Debug, Default)]
struct Named {
    names: Vec<Vec<u8>>,
    lists: HashMap<Vec<u8>, Vec<usize>>,
}

impl Named {
    fn known(&self) -> Vec<&[u8]> {
        self.names.iter().map(Vec::as_slice).collect()
    }
}

/// Holds a cast's tables as spot numbers.
#[derive(Debug, Default)]
struct CastIndex {
    groups: Named,
    tags: HashMap<Vec<u8>, Vec<usize>>,
    shapes: HashMap<Vec<u8>, Vec<usize>>,
    selections: Named,
}

/// Holds the spot IDs, cast tables and forms one source holds, indexed for lookups.
#[derive(Debug, Default)]
pub struct Universe {
    source: String,
    ids: Vec<Vec<u8>>,
    extras: Vec<Vec<u8>>,
    positions: HashMap<Vec<u8>, usize>,
    all: Vec<usize>,
    cast: Option<CastIndex>,
    forms: Option<Named>,
}

impl Universe {
    /// Indexes a source's spot IDs, its cast tables and its forms.
    ///
    /// `source` names the source in errors (`cast`, `set` or `show`). A repeated ID keeps the
    /// number of its last place, as a mapping built in order keeps it.
    #[must_use]
    pub fn new(
        source: String,
        ids: Vec<Vec<u8>>,
        cast: Option<&CastTable>,
        forms: Option<NamedIds>,
    ) -> Self {
        let mut universe = Self {
            source,
            positions: ids
                .iter()
                .enumerate()
                .map(|(index, id)| (id.clone(), index))
                .collect(),
            ids,
            ..Self::default()
        };
        universe.all = (universe.ids.iter().enumerate())
            .map(|(index, id)| universe.positions.get(id).copied().unwrap_or(index))
            .collect();
        universe.cast = cast.map(|table| universe.index_cast(table));
        universe.forms = forms.map(|forms| {
            let mut named = Named::default();
            for (name, members) in forms {
                let numbers = members.iter().map(|id| universe.number(id)).collect();
                named.lists.insert(name.clone(), numbers);
                named.names.push(name);
            }
            named
        });
        universe
    }

    /// Returns an ID's number, numbering an ID outside the universe after every known one.
    fn number(&mut self, id: &[u8]) -> usize {
        if let Some(&index) = self.positions.get(id) {
            return index;
        }
        let index = self.ids.len() + self.extras.len();
        self.extras.push(id.to_vec());
        self.positions.insert(id.to_vec(), index);
        index
    }

    fn index_cast(&mut self, table: &CastTable) -> CastIndex {
        let mut index = CastIndex::default();
        for key in &table.groups {
            index.groups.names.push(key.clone());
            index.groups.lists.entry(key.clone()).or_default();
        }
        let mut numbers = Vec::with_capacity(table.spots.len());
        for spot in &table.spots {
            let number = self.number(&spot.id);
            numbers.push(number);
            if let Some(list) = index.groups.lists.get_mut(&spot.group) {
                list.push(number);
            }
            for tag in &spot.tags {
                let list = index.tags.entry(tag.clone()).or_default();
                if list.last() != Some(&number) {
                    list.push(number);
                }
            }
            index
                .shapes
                .entry(spot.shape.clone())
                .or_default()
                .push(number);
        }
        for (name, members) in &table.selections {
            let held: HashSet<&[u8]> = members.iter().map(Vec::as_slice).collect();
            let picked = table
                .spots
                .iter()
                .zip(&numbers)
                .filter(|(spot, _)| held.contains(spot.id.as_slice()))
                .map(|(_, &number)| number)
                .collect();
            index.selections.names.push(name.clone());
            index.selections.lists.insert(name.clone(), picked);
        }
        index
    }

    /// Returns how many numbers the universe gives out: its IDs, then the IDs only forms name.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len() + self.extras.len()
    }

    /// Tells whether the universe holds no ID at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the ID a number stands for.
    #[must_use]
    pub fn name(&self, number: usize) -> Option<&[u8]> {
        self.ids
            .get(number)
            .or_else(|| self.extras.get(number.checked_sub(self.ids.len())?))
            .map(Vec::as_slice)
    }

    /// Returns the number of IDs the source itself holds, before the IDs only forms name.
    #[must_use]
    pub fn source_len(&self) -> usize {
        self.ids.len()
    }

    fn source_ids(&self) -> Vec<&[u8]> {
        self.ids.iter().map(Vec::as_slice).collect()
    }

    /// Returns a number for each ID in `ids`, the IDs of the universe's own source.
    ///
    /// # Errors
    ///
    /// Returns an UnknownRefError naming the first ID the source does not hold, with close
    /// matches in its hint.
    pub fn check_ids(&self, host: &dyn TextHost, ids: &[&[u8]]) -> CoreResult<Vec<usize>> {
        let mut numbers = Vec::with_capacity(ids.len());
        for &id in ids {
            match self.positions.get(id) {
                Some(&number) if number < self.ids.len() => numbers.push(number),
                _ => return Err(self.unknown_listed(host, id)?),
            }
        }
        Ok(numbers)
    }

    fn unknown_listed(&self, host: &dyn TextHost, id: &[u8]) -> CoreResult<CoreError> {
        let close = suggestions(id, &self.source_ids());
        let hint = if close.is_empty() {
            "check the spot ids".to_owned()
        } else {
            format!("did you mean {}?", close.join(", "))
        };
        Ok(CoreError::new(
            ErrorKind::UnknownRef,
            ErrorCode::UnknownRef,
            format!(
                "unknown spot {} in the {}",
                str_repr(host, &lossy(id))?,
                self.source
            ),
            hint,
        )
        .with_context("spot", lossy(id).into_owned()))
    }

    /// Resolves one word to spot numbers, in the word's own order.
    ///
    /// `all` names every ID; `kind:name` a form, group, tag, shape or named selection; `T*`
    /// every ID whose label prefix is exactly `T`; an ID itself; and a range its IDs in range
    /// order, skipping missing middle labels.
    ///
    /// # Errors
    ///
    /// Returns an UnknownRefError for a word that names nothing in the universe, and a
    /// SchemaError for an unknown kind, a kind the source cannot answer, an unknown shape or a
    /// malformed range.
    pub fn resolve_word(
        &self,
        host: &dyn TextHost,
        expr: &Expression<'_>,
        token: &Token,
    ) -> CoreResult<Vec<usize>> {
        let text = expr.slice(token.start, token.end);
        if text == ALL_WORD {
            return Ok(self.all.clone());
        }
        if let Some(at) = text.iter().position(|&byte| byte == KIND_SEPARATOR) {
            return self.resolve_kind(host, expr, token, &text[..at], &text[at + 1..]);
        }
        if let Some(prefix) = text.strip_suffix(&[PREFIX_MARK]) {
            return self.resolve_prefix(host, token, prefix);
        }
        if let Some(&number) = self.positions.get(text)
            && number < self.ids.len()
        {
            return Ok(vec![number]);
        }
        if reads_as_range(text) {
            return self.resolve_range(host, token, text);
        }
        Err(unknown(host, "spot", text, &self.source_ids(), token)?)
    }

    fn resolve_prefix(
        &self,
        host: &dyn TextHost,
        token: &Token,
        prefix: &[u8],
    ) -> CoreResult<Vec<usize>> {
        let mut prefixes = Vec::with_capacity(self.ids.len());
        for id in &self.ids {
            let parts = split_id(host, id)?;
            prefixes.push(parts.digits.map(|_| parts.prefix));
        }
        let found: Vec<usize> = (0..self.ids.len())
            .filter(|&index| prefixes[index] == Some(prefix))
            .map(|index| self.all[index])
            .collect();
        if !found.is_empty() {
            return Ok(found);
        }
        let mut known: Vec<&[u8]> = prefixes.into_iter().flatten().collect();
        known.sort_unstable();
        known.dedup();
        Err(unknown(host, "prefix", prefix, &known, token)?)
    }

    fn resolve_range(
        &self,
        host: &dyn TextHost,
        token: &Token,
        text: &[u8],
    ) -> CoreResult<Vec<usize>> {
        let expanded = parse_range(host, text)?;
        let mut named = Vec::new();
        expanded.for_each_id(|id| {
            named.push(id.to_vec());
            Ok::<(), CoreError>(())
        })?;
        let (Some(first), Some(last)) = (named.first(), named.last()) else {
            return Ok(Vec::new());
        };
        for endpoint in [first, last] {
            if !self.holds(endpoint) {
                return Err(unknown(host, "spot", endpoint, &self.source_ids(), token)?);
            }
        }
        Ok(named
            .iter()
            .filter_map(|id| self.positions.get(id.as_slice()))
            .copied()
            .filter(|&number| number < self.ids.len())
            .collect())
    }

    fn holds(&self, id: &[u8]) -> bool {
        self.positions
            .get(id)
            .is_some_and(|&number| number < self.ids.len())
    }

    fn resolve_kind(
        &self,
        host: &dyn TextHost,
        expr: &Expression<'_>,
        token: &Token,
        kind: &[u8],
        name: &[u8],
    ) -> CoreResult<Vec<usize>> {
        if kind == FORM_KIND {
            return self.resolve_form(host, token, name);
        }
        if !SPOT_KINDS.contains(&kind) {
            return Err(bad_token(
                format!("unknown selector kind {}", str_repr(host, &lossy(kind))?),
                token.start,
                expr,
            ));
        }
        let shown_kind = lossy(kind);
        let Some(cast) = &self.cast else {
            return Err(CoreError::new(
                ErrorKind::Schema,
                ErrorCode::Schema,
                format!("{shown_kind}: needs the cast, which a Set does not hold"),
                "pass the Show or its Cast to select by group, tag, shape or sel",
            )
            .with_context("position", position_value(token)));
        };
        match kind {
            b"group" => match cast.groups.lists.get(name) {
                Some(list) => Ok(list.clone()),
                None => Err(unknown(host, "group", name, &cast.groups.known(), token)?),
            },
            b"tag" => match cast.tags.get(name) {
                Some(list) => Ok(list.clone()),
                None => {
                    let mut known: Vec<&[u8]> = cast.tags.keys().map(Vec::as_slice).collect();
                    known.sort_unstable();
                    Err(unknown(host, "tag", name, &known, token)?)
                }
            },
            b"shape" => self.resolve_shape(host, cast, token, name),
            _ => match cast.selections.lists.get(name) {
                Some(list) => Ok(list.clone()),
                None => Err(unknown(
                    host,
                    "selection",
                    name,
                    &cast.selections.known(),
                    token,
                )?),
            },
        }
    }

    fn resolve_shape(
        &self,
        host: &dyn TextHost,
        cast: &CastIndex,
        token: &Token,
        name: &[u8],
    ) -> CoreResult<Vec<usize>> {
        if !SHAPE_KINDS.contains(&name) {
            return Err(CoreError::new(
                ErrorKind::Schema,
                ErrorCode::Schema,
                format!("unknown shape {}", str_repr(host, &lossy(name))?),
                "use shape:circle or shape:rectangle",
            )
            .with_context("position", position_value(token)));
        }
        Ok(cast.shapes.get(name).cloned().unwrap_or_default())
    }

    fn resolve_form(
        &self,
        host: &dyn TextHost,
        token: &Token,
        name: &[u8],
    ) -> CoreResult<Vec<usize>> {
        let Some(forms) = &self.forms else {
            return Err(CoreError::new(
                ErrorKind::Schema,
                ErrorCode::Schema,
                "form: needs a Show or Set",
                "pass the Show (form member order) or a Set (placement order)",
            )
            .with_context("position", position_value(token)));
        };
        match forms.lists.get(name) {
            Some(list) => Ok(list.clone()),
            None => Err(unknown(host, "form", name, &forms.known(), token)?),
        }
    }
}

fn position_value(token: &Token) -> i64 {
    i64::try_from(token.start).unwrap_or(i64::MAX)
}

/// Tells whether a word reads as a range: it ends in an ASCII digit and holds a digit right
/// before a `-`.
fn reads_as_range(text: &[u8]) -> bool {
    text.last().is_some_and(u8::is_ascii_digit)
        && text
            .windows(2)
            .any(|pair| pair[0].is_ascii_digit() && pair[1] == RANGE_DASH)
}

/// Picks the known names close to `name`, best first, as close_matches picks them.
fn suggestions(name: &[u8], known: &[&[u8]]) -> Vec<String> {
    let pool: Vec<Vec<u32>> = known.iter().map(|text| code_points(text)).collect();
    close_matches(&code_points(name), &pool)
        .into_iter()
        .map(|index| lossy(known[index]).into_owned())
        .collect()
}

/// Builds the UnknownRefError of a word naming nothing: `unknown <kind> '<name>'`, close
/// matches or a check hint, and the word's position and name.
fn unknown(
    host: &dyn TextHost,
    kind: &'static str,
    name: &[u8],
    known: &[&[u8]],
    token: &Token,
) -> CoreResult<CoreError> {
    let close = suggestions(name, known);
    let hint = if close.is_empty() {
        format!("check the {kind} name")
    } else {
        format!("did you mean {}?", close.join(", "))
    };
    Ok(CoreError::new(
        ErrorKind::UnknownRef,
        ErrorCode::UnknownRef,
        format!("unknown {kind} {}", str_repr(host, &lossy(name))?),
        hint,
    )
    .with_context("position", position_value(token))
    .with_context(kind, lossy(name).into_owned()))
}
