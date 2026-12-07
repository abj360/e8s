//! reserve --- fallible copies and table rows for building a universe
//!
//! A universe copies every ID, name and member number of its source once. These helpers make
//! each copy and each new table row reserve its room first, so a source the allocator cannot
//! hold raises the out-of-memory error instead of aborting the process.
//!
//! Contains:
//!     copied(): copies bytes into a vector reserved for them
//!     reserve_rows(): makes room for more rows in a table
//!     row(): returns a table's row for a key, adding an empty one first if it is new

use std::collections::HashMap;
use std::hash::Hash;

use crate::base::{CoreError, CoreResult};
use crate::geo::alloc::{extend, vec_for};

/// Copies `bytes` of `what` into a vector reserved for exactly their length.
///
/// # Errors
///
/// Returns the out-of-memory error when the copy cannot be reserved.
pub fn copied(bytes: &[u8], what: &str) -> CoreResult<Vec<u8>> {
    let mut copy = vec_for(bytes.len(), what)?;
    extend(&mut copy, bytes.iter().copied(), what)?;
    Ok(copy)
}

/// Makes room for `additional` more rows of `what` in `table`.
///
/// # Errors
///
/// Returns the out-of-memory error when the table cannot grow.
pub fn reserve_rows<K: Eq + Hash, V>(
    table: &mut HashMap<K, V>,
    additional: usize,
    what: &str,
) -> CoreResult<()> {
    table.try_reserve(additional).map_err(|err| {
        CoreError::out_of_memory(format!("cannot allocate {additional} more {what}: {err}"))
    })
}

/// Returns the row of `table` for `key`, adding an empty row under a copy of the key first when
/// the key is new.
///
/// # Errors
///
/// Returns the out-of-memory error when the key or the row cannot be held.
pub fn row<'a>(
    table: &'a mut HashMap<Vec<u8>, Vec<usize>>,
    key: &[u8],
    what: &str,
) -> CoreResult<&'a mut Vec<usize>> {
    if !table.contains_key(key) {
        reserve_rows(table, 1, what)?;
        table.insert(copied(key, what)?, Vec::new());
    }
    table
        .get_mut(key)
        .ok_or_else(|| CoreError::out_of_memory(format!("cannot hold the {what} row")))
}
