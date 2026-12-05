//! pieces --- the ramp and steady pieces a clock is cut into, and the seconds each one takes
//!
//! Every expression keeps the evaluation order of the Python clock this was ported from: no
//! multiply and add are fused, and the logarithms and exponentials come from `libm`, so a
//! result is the same on every target.
//!
//! Contains:
//!     SECONDS_PER_MINUTE: the seconds of one minute
//!     LOG1P_RATIO: below this relative tempo change a ramp's logarithm goes through log1p
//!     py_min(): returns the smaller of two numbers as Python's `min` picks it
//!     Piece: covers counts [start, end); a ramp goes linearly from `tempo` to `end_tempo`
//!     section_pieces(): cuts one valid tempo section into its ramp and steady pieces
//!     split_at(): cuts pieces at hold counts, each count inside a piece making two

use std::cmp::Ordering;

use super::timeline::TempoSection;

/// The seconds of one minute.
pub const SECONDS_PER_MINUTE: f64 = 60.0;
/// Below this share of the start tempo, a ramp's ln(b / a) is computed as log1p((b - a) / a).
pub const LOG1P_RATIO: f64 = 0.5;

/// Returns the smaller of two numbers as Python's `min(a, b)` picks it: `a` unless `b < a`.
#[must_use]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Mixes two positive tempos; the weighted sum stays positive, unlike a + (b - a) · u.
fn lerp(a: f64, b: f64, u: f64) -> f64 {
    a * (1.0 - u) + b * u
}

/// Returns ln(b / a) for positive tempos, through log1p when they are close.
fn log_ratio(a: f64, b: f64) -> f64 {
    if (b - a).abs() < LOG1P_RATIO * a {
        return libm::log1p((b - a) / a);
    }
    let ratio = b / a;
    if 0.0 < ratio && ratio < f64::INFINITY {
        return libm::log(ratio);
    }
    libm::log(b) - libm::log(a)
}

/// Returns (b - a) / ln(b / a), the mean tempo of a linear ramp from `a` to `b`.
fn log_mean(a: f64, b: f64) -> f64 {
    if a == b { a } else { (b - a) / log_ratio(a, b) }
}

/// Covers counts [start, end); a ramp goes linearly from `tempo` to `end_tempo` in `length`.
///
/// A ramp's `length` is its stored count length, not `end - start`, which rounds in float.
/// Every ramp formula clamps to it, so the ramp ends exactly at `end_tempo` and its own seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// First count of the piece.
    pub start: f64,
    /// Count where the next piece starts; infinity for the last.
    pub end: f64,
    /// Tempo at `start`.
    pub tempo: f64,
    /// Tempo at the end of the ramp; equal to `tempo` for a steady piece.
    pub end_tempo: f64,
    /// Counts the ramp lasts.
    pub length: f64,
}

impl Piece {
    /// Tells whether the tempo changes across the piece.
    #[must_use]
    pub fn is_ramp(&self) -> bool {
        self.tempo != self.end_tempo
    }

    fn fraction(&self, c: f64) -> f64 {
        py_min(1.0, (c - self.start) / self.length)
    }

    /// Returns the tempo at count `c` of the piece.
    #[must_use]
    pub fn tempo_in(&self, c: f64) -> f64 {
        if !self.is_ramp() {
            return self.tempo;
        }
        lerp(self.tempo, self.end_tempo, self.fraction(c))
    }

    /// Integrates 60 / tempo(c) from the piece start: counts over the ramp's mean tempo.
    #[must_use]
    pub fn seconds_to(&self, c: f64) -> f64 {
        let span = c - self.start;
        if !self.is_ramp() {
            return SECONDS_PER_MINUTE * span / self.tempo;
        }
        SECONDS_PER_MINUTE * py_min(span, self.length) / log_mean(self.tempo, self.tempo_in(c))
    }

    /// Inverts seconds_to(): `s` seconds into a ramp, its tempo has grown by exp(growth).
    #[must_use]
    pub fn count_after(&self, s: f64) -> f64 {
        if !self.is_ramp() {
            return py_min(self.end, self.start + s * self.tempo / SECONDS_PER_MINUTE);
        }
        let (a, b) = (self.tempo, self.end_tempo);
        if s >= SECONDS_PER_MINUTE * self.length / log_mean(a, b) {
            return self.end;
        }
        let growth = (b - a) * (s / (SECONDS_PER_MINUTE * self.length));
        py_min(
            self.end,
            self.start + self.length * self.ramp_fraction(growth),
        )
    }

    /// Returns the share of the ramp's counts done at `growth`: expm1(growth) / expm1(λ).
    ///
    /// λ = ln(end_tempo / tempo). A speeding ramp rescales by exp(growth - λ), the same value,
    /// so a tempo ratio past e**709 never overflows.
    fn ramp_fraction(&self, growth: f64) -> f64 {
        let (a, b) = (self.tempo, self.end_tempo);
        if b < a {
            return libm::expm1(growth) / ((b - a) / a);
        }
        let rescale = libm::exp(growth - log_ratio(a, b));
        rescale * libm::expm1(-growth) / ((a - b) / b)
    }
}

/// Cuts one tempo section, already checked, into its pieces up to `next_start`.
///
/// A steady section is one piece. A ramp that the next section cuts short is one piece that
/// ends at the tempo it reached; a ramp that ends before the next section is a ramp piece and a
/// steady piece at its target tempo.
#[must_use]
pub fn section_pieces(section: &TempoSection, next_start: f64) -> Vec<Piece> {
    let (start, tempo) = (section.at_count, section.counts_per_minute);
    let (Some(ramp_to), Some(ramp_counts)) = (section.ramp_to, section.ramp_counts) else {
        return vec![Piece {
            start,
            end: next_start,
            tempo,
            end_tempo: tempo,
            length: next_start - start,
        }];
    };
    let ramp_end = start + ramp_counts;
    if ramp_end >= next_start {
        let length = py_min(next_start - start, ramp_counts);
        let reached = lerp(tempo, ramp_to, length / ramp_counts);
        return vec![Piece {
            start,
            end: next_start,
            tempo,
            end_tempo: reached,
            length,
        }];
    }
    vec![
        Piece {
            start,
            end: ramp_end,
            tempo,
            end_tempo: ramp_to,
            length: ramp_counts,
        },
        Piece {
            start: ramp_end,
            end: next_start,
            tempo: ramp_to,
            end_tempo: ramp_to,
            length: next_start - ramp_end,
        },
    ]
}

/// Cuts contiguous pieces at ascending hold counts; a count strictly inside a piece makes two.
///
/// One pass gives what cutting the whole list at each count in turn gives: the counts ascend,
/// so each one can only fall inside the piece the previous cut left last.
#[must_use]
pub fn split_at(pieces: &[Piece], ascending: &[f64]) -> Vec<Piece> {
    let mut result = Vec::with_capacity(pieces.len() + ascending.len());
    let mut cuts = ascending.iter().copied().peekable();
    for &original in pieces {
        let mut piece = original;
        while let Some(&at) = cuts.peek() {
            if at.partial_cmp(&piece.end) != Some(Ordering::Less) {
                break;
            }
            cuts.next();
            if piece.start < at {
                let before = py_min(at - piece.start, piece.length);
                let reached = piece.tempo_in(at);
                result.push(Piece {
                    start: piece.start,
                    end: at,
                    tempo: piece.tempo,
                    end_tempo: reached,
                    length: before,
                });
                piece = Piece {
                    start: at,
                    end: piece.end,
                    tempo: reached,
                    end_tempo: piece.end_tempo,
                    length: piece.length - before,
                };
            }
        }
        result.push(piece);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn steady(start: f64, end: f64, tempo: f64) -> Piece {
        Piece {
            start,
            end,
            tempo,
            end_tempo: tempo,
            length: end - start,
        }
    }

    /// Cuts the whole list at each count in turn, as the Python clock does.
    fn split_one_at_a_time(pieces: &[Piece], ascending: &[f64]) -> Vec<Piece> {
        let mut current = pieces.to_vec();
        for &at in ascending {
            current = split_at(&current, &[at]);
        }
        current
    }

    #[test]
    fn split_in_one_pass_matches_splitting_count_by_count() {
        let ramp = Piece {
            start: 4.0,
            end: 12.0,
            tempo: 60.0,
            end_tempo: 120.0,
            length: 8.0,
        };
        let pieces = [
            steady(0.0, 4.0, 120.0),
            ramp,
            steady(12.0, f64::INFINITY, 120.0),
        ];
        let cuts = [0.0, 2.0, 4.0, 5.0, 7.5, 12.0, 20.0, 1e300];
        assert_eq!(
            split_at(&pieces, &cuts),
            split_one_at_a_time(&pieces, &cuts)
        );
        assert_eq!(split_at(&pieces, &cuts).len(), pieces.len() + 5);
    }

    #[test]
    fn split_skips_counts_on_boundaries_and_empty_pieces() {
        let empty = steady(4.0, 4.0, 90.0);
        let pieces = [
            steady(0.0, 4.0, 120.0),
            empty,
            steady(4.0, f64::INFINITY, 60.0),
        ];
        assert_eq!(split_at(&pieces, &[-0.0, 4.0]), pieces.to_vec());
    }

    #[test]
    fn ramp_seconds_follow_the_logarithmic_mean() {
        let ramp = Piece {
            start: 0.0,
            end: f64::INFINITY,
            tempo: 60.0,
            end_tempo: 120.0,
            length: 60.0,
        };
        let expected = 60.0 * 60.0 / (60.0 / core::f64::consts::LN_2);
        assert!((ramp.seconds_to(60.0) - expected).abs() < 1e-9);
        assert!((ramp.count_after(ramp.seconds_to(30.0)) - 30.0).abs() < 1e-9);
        assert_eq!(ramp.tempo_in(15.0), 75.0);
    }

    #[test]
    fn python_min_keeps_the_first_unless_the_second_is_smaller() {
        assert_eq!(py_min(1.0, f64::NAN), 1.0);
        assert!(py_min(f64::NAN, 1.0).is_nan());
        assert!(py_min(0.0, -0.0).is_sign_positive());
    }
}
