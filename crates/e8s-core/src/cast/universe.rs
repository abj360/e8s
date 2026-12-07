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
//!     Universe::new(): indexes a source's IDs, cast and forms, reserving every table fallibly
//!     Universe::name(): returns the ID a number stands for
//!     Universe::resolve_word(): resolves one word to spot numbers, in the word's own order
//!     Universe::check_ids(): checks that every listed ID is in the universe

use std::collections::{HashMap, HashSet};

use super::grammar::{Expression, Token, bad_token};
use super::normalize::{ALL_WORD, KIND_SEPARATOR};
use super::refusals::{position_value, suggestions, unknown};
use super::reserve::{copied, reserve_rows, row};
use crate::base::error::{CoreError, CoreResult};
use crate::base::error_codes::{ErrorCode, ErrorKind};
use crate::base::ranges::{parse_range, split_id};
use crate::base::text::{TextHost, str_repr};
use crate::base::text_bytes::lossy;
use crate::geo::alloc::{push, vec_for};

const PREFIX_MARK: u8 = b'*';
const RANGE_DASH: u8 = b'-';
const SHAPE_KINDS: [&[u8]; 2] = [b"circle", b"rectangle"];
const SPOT_KINDS: [&[u8]; 4] = [b"group", b"tag", b"shape", b"sel"];
const FORM_KIND: &[u8] = b"form";
const SPOT_IDS: &str = "universe spot IDs";
const CAST_ROWS: &str = "cast table rows";
const FORM_ROWS: &str = "form table rows";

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
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the tables cannot be held.
    pub fn new(
        source: String,
        ids: Vec<Vec<u8>>,
        cast: Option<&CastTable>,
        forms: Option<NamedIds>,
    ) -> CoreResult<Self> {
        let mut positions = HashMap::new();
        reserve_rows(&mut positions, ids.len(), SPOT_IDS)?;
        for (index, id) in ids.iter().enumerate() {
            positions.insert(copied(id, SPOT_IDS)?, index);
        }
        let mut universe = Self {
            source,
            positions,
            ids,
            ..Self::default()
        };
        universe.all = vec_for(universe.ids.len(), SPOT_IDS)?;
        for (index, id) in universe.ids.iter().enumerate() {
            let number = universe.positions.get(id).copied().unwrap_or(index);
            push(&mut universe.all, number, SPOT_IDS)?;
        }
        if let Some(table) = cast {
            universe.cast = Some(universe.index_cast(table)?);
        }
        if let Some(forms) = forms {
            universe.forms = Some(universe.index_forms(forms)?);
        }
        Ok(universe)
    }

    fn index_forms(&mut self, forms: NamedIds) -> CoreResult<Named> {
        let mut named = Named::default();
        reserve_rows(&mut named.lists, forms.len(), FORM_ROWS)?;
        for (name, members) in forms {
            let mut numbers = vec_for(members.len(), FORM_ROWS)?;
            for id in &members {
                push(&mut numbers, self.number(id)?, FORM_ROWS)?;
            }
            named.lists.insert(copied(&name, FORM_ROWS)?, numbers);
            push(&mut named.names, name, FORM_ROWS)?;
        }
        Ok(named)
    }

    /// Returns an ID's number, numbering an ID outside the universe after every known one.
    fn number(&mut self, id: &[u8]) -> CoreResult<usize> {
        if let Some(&index) = self.positions.get(id) {
            return Ok(index);
        }
        let index = self.ids.len() + self.extras.len();
        push(&mut self.extras, copied(id, SPOT_IDS)?, SPOT_IDS)?;
        reserve_rows(&mut self.positions, 1, SPOT_IDS)?;
        self.positions.insert(copied(id, SPOT_IDS)?, index);
        Ok(index)
    }

    fn index_cast(&mut self, table: &CastTable) -> CoreResult<CastIndex> {
        let mut index = CastIndex::default();
        for key in &table.groups {
            push(&mut index.groups.names, copied(key, CAST_ROWS)?, CAST_ROWS)?;
            row(&mut index.groups.lists, key, CAST_ROWS)?;
        }
        let mut numbers = vec_for(table.spots.len(), CAST_ROWS)?;
        for spot in &table.spots {
            let number = self.number(&spot.id)?;
            push(&mut numbers, number, CAST_ROWS)?;
            if let Some(list) = index.groups.lists.get_mut(&spot.group) {
                push(list, number, CAST_ROWS)?;
            }
            for tag in &spot.tags {
                let list = row(&mut index.tags, tag, CAST_ROWS)?;
                if list.last() != Some(&number) {
                    push(list, number, CAST_ROWS)?;
                }
            }
            push(
                row(&mut index.shapes, &spot.shape, CAST_ROWS)?,
                number,
                CAST_ROWS,
            )?;
        }
        for (name, members) in &table.selections {
            let mut held: HashSet<&[u8]> = HashSet::new();
            held.try_reserve(members.len()).map_err(|err| {
                CoreError::out_of_memory(format!("cannot allocate {CAST_ROWS}: {err}"))
            })?;
            held.extend(members.iter().map(Vec::as_slice));
            let mut picked = vec_for(held.len().min(numbers.len()), CAST_ROWS)?;
            for (spot, &number) in table.spots.iter().zip(&numbers) {
                if held.contains(spot.id.as_slice()) {
                    push(&mut picked, number, CAST_ROWS)?;
                }
            }
            push(
                &mut index.selections.names,
                copied(name, CAST_ROWS)?,
                CAST_ROWS,
            )?;
            reserve_rows(&mut index.selections.lists, 1, CAST_ROWS)?;
            index
                .selections
                .lists
                .insert(copied(name, CAST_ROWS)?, picked);
        }
        Ok(index)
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

/// Tells whether a word reads as a range: it ends in an ASCII digit and holds a digit right
/// before a `-`.
fn reads_as_range(text: &[u8]) -> bool {
    text.last().is_some_and(u8::is_ascii_digit)
        && text
            .windows(2)
            .any(|pair| pair[0].is_ascii_digit() && pair[1] == RANGE_DASH)
}
