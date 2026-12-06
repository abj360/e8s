//! box_grid --- finds, for each box, the boxes that may hold it, through a grid of cells
//!
//! The span of the boxes is cut into cells about as wide and tall as an average box, at most
//! `MAX_CELLS_PER_BOX` cells per box, and each box is listed in every cell it covers. A box
//! that holds another covers that box's low corner, so it is listed in the corner's cell: only
//! that cell's boxes need testing. A layout whose boxes would fill more than
//! `MAX_ENTRIES_PER_BOX` cell entries per box halves the cells of its longer axis until they
//! fit, so the grid stays linear in memory.
//!
//! Contains:
//!     MAX_CELLS_PER_BOX: bounds the cells of the grid per box
//!     MAX_ENTRIES_PER_BOX: bounds the cell entries of the grid per box
//!     BoxGrid: boxes listed by the grid cells they cover
//!     BoxGrid::new(): lists boxes by cell
//!     BoxGrid::holders_of(): returns the boxes listed in the cell of a box's low corner

use crate::base::CoreResult;

use super::alloc::vec_for;
use super::rings::Envelope;

/// Bounds the cells of the grid per box.
pub const MAX_CELLS_PER_BOX: usize = 4;
/// Bounds the cell entries of the grid per box.
pub const MAX_ENTRIES_PER_BOX: usize = 8;
const CELLS: &str = "box grid cells";

/// The cuts of one axis into equal cells.
#[derive(Clone, Copy, Debug)]
struct Axis {
    low: f64,
    scale: f64,
    count: usize,
}

impl Axis {
    fn new(low: f64, high: f64, count: usize) -> Self {
        let count = count.max(1);
        let span = high - low;
        let scale = f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / span;
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            0.0
        };
        Self { low, scale, count }
    }

    /// Returns the cell that holds `value`; the map rises with `value`.
    fn cell(&self, value: f64) -> usize {
        let at = ((value - self.low) * self.scale).floor();
        if at.is_nan() || at <= 0.0 {
            return 0;
        }
        (at as usize).min(self.count - 1)
    }

    /// Returns the first and last cell a span from `low` to `high` reaches.
    fn reach(&self, low: f64, high: f64) -> (usize, usize) {
        (self.cell(low), self.cell(high))
    }
}

/// Returns how many cells of `width` fit the span from `low` to `high`, at least 1.
fn cells_across(low: f64, high: f64, width: f64) -> usize {
    let cells = ((high - low) / width).ceil();
    if cells.is_finite() && cells >= 1.0 {
        cells.min(f64::from(u32::MAX)) as usize
    } else {
        1
    }
}

/// Boxes listed by the grid cells they cover.
#[derive(Debug)]
pub struct BoxGrid {
    x: Axis,
    y: Axis,
    starts: Vec<usize>,
    members: Vec<usize>,
}

impl BoxGrid {
    /// Lists every box in each cell it covers.
    ///
    /// # Errors
    ///
    /// Returns the out-of-memory error when the cells or their lists cannot be held.
    pub fn new(boxes: &[Envelope]) -> CoreResult<Self> {
        let n = boxes.len().max(1);
        let all = boxes.iter().fold(Envelope::EMPTY, |acc, b| acc.union(*b));
        let count = f64::from(u32::try_from(n).unwrap_or(u32::MAX));
        let (wide, tall) = boxes.iter().fold((0.0, 0.0), |(w, t), b| {
            (w + (b.max_x - b.min_x), t + (b.max_y - b.min_y))
        });
        let mut gx = cells_across(all.min_x, all.max_x, wide / count);
        let mut gy = cells_across(all.min_y, all.max_y, tall / count);
        let limit = n.saturating_mul(MAX_CELLS_PER_BOX);
        while gx.saturating_mul(gy) > limit {
            if gx >= gy {
                gx = gx.div_ceil(2);
            } else {
                gy = gy.div_ceil(2);
            }
        }
        let entries_limit = n.saturating_mul(MAX_ENTRIES_PER_BOX);
        let (x, y, entries) = loop {
            let (x, y) = (
                Axis::new(all.min_x, all.max_x, gx),
                Axis::new(all.min_y, all.max_y, gy),
            );
            let entries: usize = boxes
                .iter()
                .map(|b| {
                    let ((x0, x1), (y0, y1)) =
                        (x.reach(b.min_x, b.max_x), y.reach(b.min_y, b.max_y));
                    (x1 - x0 + 1).saturating_mul(y1 - y0 + 1)
                })
                .fold(0_usize, usize::saturating_add);
            if entries <= entries_limit || (gx == 1 && gy == 1) {
                break (x, y, entries);
            }
            if gx >= gy {
                gx = gx.div_ceil(2);
            } else {
                gy = gy.div_ceil(2);
            }
        };
        let mut grid = Self {
            x,
            y,
            starts: Vec::new(),
            members: Vec::new(),
        };
        grid.fill(boxes, entries)?;
        Ok(grid)
    }

    fn cell_index(&self, cx: usize, cy: usize) -> usize {
        cy * self.x.count + cx
    }

    /// Lists each box in every cell it covers, cell by cell.
    fn fill(&mut self, boxes: &[Envelope], entries: usize) -> CoreResult<()> {
        let cells = self.x.count * self.y.count;
        let mut starts = vec_for(cells + 1, CELLS)?;
        starts.resize(cells + 1, 0);
        let covered = |b: &Envelope| {
            (
                self.x.reach(b.min_x, b.max_x),
                self.y.reach(b.min_y, b.max_y),
            )
        };
        for b in boxes {
            let ((x0, x1), (y0, y1)) = covered(b);
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    if let Some(slot) = starts.get_mut(self.cell_index(cx, cy) + 1) {
                        *slot += 1;
                    }
                }
            }
        }
        for cell in 0..cells {
            let before = starts.get(cell).copied().unwrap_or(0);
            if let Some(slot) = starts.get_mut(cell + 1) {
                *slot += before;
            }
        }
        let mut next = vec_for(cells, CELLS)?;
        next.extend(starts.iter().take(cells).copied());
        let mut members = vec_for(entries, CELLS)?;
        members.resize(entries, 0);
        for (index, b) in boxes.iter().enumerate() {
            let ((x0, x1), (y0, y1)) = covered(b);
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    if let Some(at) = next.get_mut(self.cell_index(cx, cy)) {
                        if let Some(slot) = members.get_mut(*at) {
                            *slot = index;
                        }
                        *at += 1;
                    }
                }
            }
        }
        self.starts = starts;
        self.members = members;
        Ok(())
    }

    /// Returns the boxes listed in the cell of `inner`'s low corner: every box that holds
    /// `inner` is among them, `inner` itself included when it is one of the listed boxes.
    #[must_use]
    pub fn holders_of(&self, inner: &Envelope) -> &[usize] {
        let cell = self.cell_index(self.x.cell(inner.min_x), self.y.cell(inner.min_y));
        let (from, to) = (
            self.starts.get(cell).copied().unwrap_or(0),
            self.starts.get(cell + 1).copied().unwrap_or(0),
        );
        self.members.get(from..to).unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64, y: f64, side: f64) -> Envelope {
        Envelope::of_segment([x, y], [x + side, y + side])
    }

    #[test]
    fn every_holder_is_listed_in_the_corner_cell() -> CoreResult<()> {
        let mut boxes: Vec<Envelope> = (0..400_u32)
            .map(|i| square(f64::from(i % 20) * 2.0, f64::from(i / 20) * 2.0, 0.5))
            .collect();
        boxes.push(square(10.2, 10.2, 5.0));
        boxes.push(square(-1.0, -1.0, 50.0));
        let grid = BoxGrid::new(&boxes)?;
        for (a, inner) in boxes.iter().enumerate() {
            let listed = grid.holders_of(inner);
            for (b, outer) in boxes.iter().enumerate() {
                if a != b && outer.covers(inner) {
                    assert!(listed.contains(&b), "{b} holds {a}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_column_of_boxes_lists_few_per_cell() -> CoreResult<()> {
        let boxes: Vec<Envelope> = (0..2_000_u32)
            .map(|i| square(1.0, f64::from(i) * 2.0, 0.5))
            .collect();
        let grid = BoxGrid::new(&boxes)?;
        let most = boxes.iter().map(|b| grid.holders_of(b).len()).max();
        assert!(most.unwrap_or(0) <= 2);
        assert!(grid.members.len() <= boxes.len() * MAX_ENTRIES_PER_BOX);
        Ok(())
    }
}
