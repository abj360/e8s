//! alloc --- reserves the vectors whose size comes from input, refusing what does not fit
//!
//! A vector sized by input is reserved with `try_reserve` before it is filled, so a size the
//! allocator refuses, or one past `isize::MAX` bytes, becomes an out-of-memory error, which the
//! binding raises as MemoryError, instead of aborting the process.
//!
//! Contains:
//!     vec_for(): returns an empty vector with room for `len` items
//!     reserve(): makes room for `additional` more items, exactly
//!     push(): appends one item, growing the vector as `Vec::push` does but fallibly
//!     collect(): collects an exact-size iterator into a vector reserved for its length
//!     try_collect(): collects an exact-size iterator of results, stopping at the first error

use std::collections::TryReserveError;

use crate::base::{CoreError, CoreResult};

fn refused(what: &str, additional: usize, err: &TryReserveError) -> CoreError {
    CoreError::out_of_memory(format!("cannot allocate {additional} more {what}: {err}"))
}

/// Returns an empty vector with room for `len` items of `what`, reserved fallibly.
///
/// # Errors
///
/// Returns the out-of-memory error when the allocator refuses the room or its size in bytes
/// passes `isize::MAX`.
pub fn vec_for<T>(len: usize, what: &str) -> CoreResult<Vec<T>> {
    let mut items = Vec::new();
    reserve(&mut items, len, what)?;
    Ok(items)
}

/// Makes room for exactly `additional` more items of `what` in `items`, fallibly.
///
/// # Errors
///
/// Returns the out-of-memory error when the allocator refuses the room or its size in bytes
/// passes `isize::MAX`.
pub fn reserve<T>(items: &mut Vec<T>, additional: usize, what: &str) -> CoreResult<()> {
    items
        .try_reserve_exact(additional)
        .map_err(|err| refused(what, additional, &err))
}

/// Appends `item` to `items`, growing the vector as `Vec::push` does, but fallibly.
///
/// # Errors
///
/// Returns the out-of-memory error when the vector cannot grow.
pub fn push<T>(items: &mut Vec<T>, item: T, what: &str) -> CoreResult<()> {
    if items.len() == items.capacity() {
        items.try_reserve(1).map_err(|err| refused(what, 1, &err))?;
    }
    items.push(item);
    Ok(())
}

/// Collects an exact-size iterator of `what` into a vector reserved for its length.
///
/// # Errors
///
/// Returns the out-of-memory error when the vector cannot be reserved.
pub fn collect<T>(items: impl ExactSizeIterator<Item = T>, what: &str) -> CoreResult<Vec<T>> {
    let mut collected = vec_for(items.len(), what)?;
    for item in items {
        push(&mut collected, item, what)?;
    }
    Ok(collected)
}

/// Collects an exact-size iterator of results into a vector reserved for its length, stopping
/// at the first error.
///
/// # Errors
///
/// Returns the first item's error, or the out-of-memory error when the vector cannot be
/// reserved.
pub fn try_collect<T>(
    items: impl ExactSizeIterator<Item = CoreResult<T>>,
    what: &str,
) -> CoreResult<Vec<T>> {
    let mut collected = vec_for(items.len(), what)?;
    for item in items {
        push(&mut collected, item?, what)?;
    }
    Ok(collected)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// More items of 8 bytes than `isize::MAX` bytes hold: reserving them overflows the
    /// capacity on every platform, before the allocator is asked.
    const PAST_ISIZE_MAX: usize = (isize::MAX as usize) / 8 + 1;

    #[test]
    fn vec_for_refuses_a_size_past_isize_max_as_out_of_memory() {
        let Err(err) = vec_for::<f64>(PAST_ISIZE_MAX, "points") else {
            unreachable!("a vector past isize::MAX bytes was reserved");
        };
        assert!(err.is_out_of_memory());
        assert!(
            err.message()
                .starts_with(&format!("cannot allocate {PAST_ISIZE_MAX} more points"))
        );
    }

    #[test]
    fn reserve_refuses_growth_past_isize_max() {
        let mut items = vec![0.0_f64; 4];
        let Err(err) = reserve(&mut items, PAST_ISIZE_MAX, "values") else {
            unreachable!("growth past isize::MAX bytes was reserved");
        };
        assert!(err.is_out_of_memory());
        assert_eq!(items.len(), 4);
    }

    #[test]
    fn vec_for_reserves_exactly_and_push_fills_it_without_growing() {
        let mut items = vec_for::<u8>(3, "bytes").unwrap_or_default();
        assert_eq!(items.capacity(), 3);
        for byte in [1, 2, 3] {
            assert_eq!(push(&mut items, byte, "bytes"), Ok(()));
        }
        assert_eq!(
            (items.as_slice(), items.capacity()),
            ([1, 2, 3].as_slice(), 3)
        );
        assert_eq!(push(&mut items, 4, "bytes"), Ok(()));
        assert_eq!(items, [1, 2, 3, 4]);
    }

    #[test]
    fn collect_keeps_the_order_and_try_collect_stops_at_the_first_error() {
        assert_eq!(collect([1, 2].into_iter(), "items"), Ok(vec![1, 2]));
        let failed = CoreError::out_of_memory("first");
        let items = [
            Ok(1),
            Err(failed.clone()),
            Err(CoreError::out_of_memory("second")),
        ];
        assert_eq!(try_collect(items.into_iter(), "items"), Err(failed));
    }

    #[test]
    fn push_refuses_growth_past_the_largest_capacity() {
        let mut full = vec![(); usize::MAX];
        let Err(err) = push(&mut full, (), "markers") else {
            unreachable!("a vector grew past usize::MAX items");
        };
        assert!(err.is_out_of_memory());
        assert_eq!(full.len(), usize::MAX);
    }

    #[test]
    fn try_collect_refuses_an_iterator_claiming_more_than_isize_max_bytes() {
        let items = (0..PAST_ISIZE_MAX).map(|_| Ok(0.0_f64));
        let Err(err) = try_collect(items, "values") else {
            unreachable!("an iterator past isize::MAX bytes was collected");
        };
        assert!(err.is_out_of_memory());
    }

    #[test]
    fn collect_refuses_an_iterator_claiming_more_than_isize_max_bytes() {
        let Err(err) = collect((0..PAST_ISIZE_MAX).map(|_| 0.0_f64), "values") else {
            unreachable!("an iterator past isize::MAX bytes was collected");
        };
        assert!(err.is_out_of_memory());
    }
}
