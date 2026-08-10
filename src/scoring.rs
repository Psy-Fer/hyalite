//! Scoring scheme: substitution matrix + affine gap penalties, validated at construction.
//!
//! # Gap penalty convention
//!
//! `hyalite` follows Opal: a gap of length `n` costs
//!
//! ```text
//! gap_open + (n - 1) * gap_ext
//! ```
//!
//! i.e. the first gap base is charged `gap_open` and each subsequent base `gap_ext`. This
//! differs from the ksw2/parasail `gap_open + n * gap_ext` convention by one `gap_ext` per gap.
//! Following Opal lets test vectors be lifted directly from Opal and STAR's `ClipMate`.
//!
//! Penalties are supplied as **non-negative magnitudes** that are subtracted during alignment.
//!
//! # Symmetric and asymmetric gaps
//!
//! [`Scoring::new`] builds a **symmetric** scheme: one gap pair (`gap_open`, `gap_ext`) applied to
//! gaps in either sequence. [`Scoring::new_asymmetric`] builds a scheme with a **distinct pair per
//! direction** — deletions (a gap in the query, the horizontal `E` state) and insertions (a gap in
//! the target, the vertical `F` state) — as in bwa's `-O del,ins -E del,ins` (`ksw_extend2`). The
//! recurrence is otherwise unchanged: the `E` chain charges the deletion pair and the `F` chain the
//! insertion pair, so nothing about the [tie-break or determinism contract](crate) differs, and a
//! symmetric scheme is exactly the `del == ins` case. Read the pairs back with [`Scoring::gaps_del`]
//! and [`Scoring::gaps_ins`].
//!
//! When translating penalties from bwa (which uses ksw's `o + n * e` convention, applied per
//! direction) into hyalite's Opal `open + (n - 1) * ext`, pass `open = o + e` and `ext = e`. bwa's
//! first value is the deletion, the second the insertion (`-O 6,7` ⇒ `open_del = 6`, `open_ins = 7`).

use crate::error::{Error, Result};
use crate::mode::Mode;
use crate::width::{self, ScoreWidth};

/// Affine gap penalties for a single gap direction.
///
/// `open` is the magnitude charged to the first base of a gap and `ext` the magnitude charged to
/// each subsequent base, so a gap of length `n` costs `open + (n - 1) * ext` (Opal's convention;
/// see [`Scoring::new`]). Both are non-negative and satisfy `open >= ext` (Opal issue #28);
/// [`Scoring`] enforces that at construction, so a `GapPenalties` read back from a built `Scoring`
/// is always valid.
///
/// A `Scoring` holds one of these per direction — [`Scoring::gaps_del`] for deletions (gaps in the
/// query) and [`Scoring::gaps_ins`] for insertions (gaps in the target). The symmetric
/// [`Scoring::new`] constructor sets both equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GapPenalties {
    /// Penalty magnitude for opening a gap (charged to its first base).
    pub open: i32,
    /// Penalty magnitude for extending a gap (charged to each base after the first).
    pub ext: i32,
}

/// Which gap direction a penalty refers to: a **deletion** (a gap in the query, scored by the
/// horizontal `E` state) or an **insertion** (a gap in the target, scored by the vertical `F`
/// state). Carried by the penalty-validation errors so an asymmetric scheme reports *which*
/// direction's pair was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapKind {
    /// Deletions — gaps in the query.
    Deletion,
    /// Insertions — gaps in the target.
    Insertion,
}

impl core::fmt::Display for GapKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            GapKind::Deletion => "deletion",
            GapKind::Insertion => "insertion",
        })
    }
}

/// Validate one direction's gap pair: non-negative magnitudes with `open >= ext` (Opal issue #28).
/// Checked strictly within the direction — the two directions are never compared against each other.
fn validate_gaps(kind: GapKind, open: i32, ext: i32) -> Result<()> {
    if open < 0 || ext < 0 {
        return Err(Error::NegativeGapPenalty {
            kind,
            gap_open: open,
            gap_ext: ext,
        });
    }
    if open < ext {
        return Err(Error::GapOpenLessThanExtend {
            kind,
            gap_open: open,
            gap_ext: ext,
        });
    }
    Ok(())
}

/// A validated substitution-matrix-plus-affine-gap scoring scheme.
///
/// Construct with [`Scoring::new`], which enforces every invariant the kernel relies on:
/// non-empty alphabet, correctly shaped matrix, non-negative penalties, and `gap_open >=
/// gap_ext` (Opal issue #28). Once built, a `Scoring` is guaranteed valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scoring {
    alphabet_len: usize,
    matrix: Vec<i32>,
    del: GapPenalties,
    ins: GapPenalties,
    min_entry: i32,
    max_entry: i32,
}

impl Scoring {
    /// Build a scoring scheme from a row-major `alphabet_len × alphabet_len` substitution
    /// matrix and affine gap penalties.
    ///
    /// `matrix[q * alphabet_len + t]` is the score for aligning query symbol `q` with target
    /// symbol `t` (both are pre-encoded alphabet indices in `0..alphabet_len`). `gap_open` and
    /// `gap_ext` are non-negative penalty magnitudes; a gap of length `n` costs
    /// `gap_open + (n - 1) * gap_ext` (Opal's convention).
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyAlphabet`] if `alphabet_len == 0`.
    /// - [`Error::MatrixShape`] if `matrix.len() != alphabet_len * alphabet_len`.
    /// - [`Error::NegativeGapPenalty`] if either penalty is negative.
    /// - [`Error::GapOpenLessThanExtend`] if `gap_open < gap_ext`.
    pub fn new(alphabet_len: usize, matrix: Vec<i32>, gap_open: i32, gap_ext: i32) -> Result<Self> {
        // Symmetric shorthand: deletions and insertions share the one gap pair. A gap-penalty
        // failure is reported against [`GapKind::Deletion`] (both directions carry the same value).
        Self::new_asymmetric(alphabet_len, matrix, gap_open, gap_ext, gap_open, gap_ext)
    }

    /// Build an **asymmetric** scheme: distinct gap penalties for deletions (a gap in the query,
    /// the horizontal `E` state) and insertions (a gap in the target, the vertical `F` state). Each
    /// pair costs `open + (n - 1) * ext` for a gap of length `n`, exactly as [`new`](Self::new).
    ///
    /// This maps onto bwa's `-O del,ins -E del,ins` (`ksw_extend2`): the `E` chain charges
    /// `(open_del, ext_del)`, the `F` chain `(open_ins, ext_ins)`. [`new`](Self::new) is the
    /// symmetric shorthand (both directions equal). The tie-break and determinism contract are
    /// unchanged — every backend returns bit-identical results for an asymmetric scheme too.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), but a gap-penalty error carries the [`GapKind`] of the offending
    /// direction. `open >= ext >= 0` is enforced **per direction** and never across directions.
    pub fn new_asymmetric(
        alphabet_len: usize,
        matrix: Vec<i32>,
        open_del: i32,
        ext_del: i32,
        open_ins: i32,
        ext_ins: i32,
    ) -> Result<Self> {
        if alphabet_len == 0 {
            return Err(Error::EmptyAlphabet);
        }

        // `checked_mul` guards absurd alphabet sizes whose square overflows `usize`; such a
        // matrix could never be supplied, so it is reported as a shape mismatch.
        let expected = alphabet_len.checked_mul(alphabet_len);
        if expected != Some(matrix.len()) {
            return Err(Error::MatrixShape {
                alphabet_len,
                expected: expected.unwrap_or(usize::MAX),
                got: matrix.len(),
            });
        }

        validate_gaps(GapKind::Deletion, open_del, ext_del)?;
        validate_gaps(GapKind::Insertion, open_ins, ext_ins)?;

        // Safe: alphabet_len >= 1 implies the matrix is non-empty.
        let min_entry = *matrix.iter().min().expect("non-empty matrix");
        let max_entry = *matrix.iter().max().expect("non-empty matrix");

        Ok(Self {
            alphabet_len,
            matrix,
            del: GapPenalties {
                open: open_del,
                ext: ext_del,
            },
            ins: GapPenalties {
                open: open_ins,
                ext: ext_ins,
            },
            min_entry,
            max_entry,
        })
    }

    /// The alphabet length (number of distinct symbols).
    #[must_use]
    pub fn alphabet_len(&self) -> usize {
        self.alphabet_len
    }

    /// The gap penalties charged to **deletions** — gaps in the query, the horizontal `E` state.
    ///
    /// Equal to [`gaps_ins`](Self::gaps_ins) for a symmetric scheme built with [`Scoring::new`].
    #[must_use]
    pub fn gaps_del(&self) -> GapPenalties {
        self.del
    }

    /// The gap penalties charged to **insertions** — gaps in the target, the vertical `F` state.
    ///
    /// Equal to [`gaps_del`](Self::gaps_del) for a symmetric scheme built with [`Scoring::new`].
    #[must_use]
    pub fn gaps_ins(&self) -> GapPenalties {
        self.ins
    }

    /// The most negative and most positive substitution-matrix entries, respectively.
    #[must_use]
    pub fn entry_bounds(&self) -> (i32, i32) {
        (self.min_entry, self.max_entry)
    }

    /// The substitution score for query symbol `q` against target symbol `t` (both encoded
    /// indices in `0..alphabet_len`).
    ///
    /// # Panics
    ///
    /// Panics if `q` or `t` is `>= alphabet_len`. Callers in the hot path pass pre-validated
    /// encoded indices, so this bound is a debug guard rather than a runtime cost there.
    #[inline]
    #[must_use]
    pub fn score(&self, q: usize, t: usize) -> i32 {
        assert!(
            q < self.alphabet_len && t < self.alphabet_len,
            "symbol index out of range: q={q}, t={t}, alphabet_len={}",
            self.alphabet_len
        );
        self.matrix[q * self.alphabet_len + t]
    }

    /// The substitution-score row for query symbol `q`: `self.matrix[q * al .. (q + 1) * al]`,
    /// indexable by target symbol. Hoisting this out of a DP's inner column loop moves the query
    /// bound check from per-cell to per-row (the target symbol is still bound-checked per access).
    ///
    /// # Panics
    ///
    /// Panics if `q >= alphabet_len`.
    #[inline]
    #[must_use]
    pub(crate) fn score_row(&self, q: usize) -> &[i32] {
        let al = self.alphabet_len;
        &self.matrix[q * al..q * al + al]
    }

    /// Prove the narrowest [`ScoreWidth`] whose range cannot overflow for `mode` over sequences
    /// bounded by `max_query_len` and `max_target_len`. See [`ScoreWidth`].
    ///
    /// # Errors
    ///
    /// [`Error::ScoreRangeTooWide`] if the reachable score magnitude exceeds the `i32` range.
    pub fn required_width(
        &self,
        mode: Mode,
        max_query_len: usize,
        max_target_len: usize,
    ) -> Result<ScoreWidth> {
        // The negative-reach bound is monotonically non-decreasing in gap_open/gap_ext, so proving
        // the width against the per-direction maxima covers both deletions and insertions at once.
        // For an asymmetric scheme this can only over-provision the width, never under-prove it;
        // for a symmetric scheme (`del == ins`) it is exactly the single pair.
        let gap_open = self.del.open.max(self.ins.open);
        let gap_ext = self.del.ext.max(self.ins.ext);
        width::required_width(
            mode,
            self.min_entry,
            self.max_entry,
            gap_open,
            gap_ext,
            max_query_len,
            max_target_len,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A simple DNA-ish match/mismatch matrix over an `n`-symbol alphabet.
    fn match_mismatch(n: usize, m: i32, x: i32) -> Vec<i32> {
        let mut v = vec![x; n * n];
        for i in 0..n {
            v[i * n + i] = m;
        }
        v
    }

    #[test]
    fn valid_scheme_round_trips_all_accessors() {
        let s = Scoring::new(4, match_mismatch(4, 2, -1), 3, 1).unwrap();
        assert_eq!(s.alphabet_len(), 4);
        // `new` is symmetric: both directions carry the same pair.
        assert_eq!(s.gaps_del(), GapPenalties { open: 3, ext: 1 });
        assert_eq!(s.gaps_ins(), GapPenalties { open: 3, ext: 1 });
        assert_eq!(s.gaps_del(), s.gaps_ins());
        assert_eq!(s.entry_bounds(), (-1, 2));
        assert_eq!(s.score(0, 0), 2);
        assert_eq!(s.score(0, 1), -1);
        assert_eq!(s.score(3, 3), 2);
    }

    #[test]
    fn accepts_gap_open_equal_to_gap_ext_boundary() {
        // The #28 guard is `>=`, so equal penalties (linear gaps) must be accepted.
        assert!(Scoring::new(2, match_mismatch(2, 1, -1), 5, 5).is_ok());
    }

    #[test]
    fn rejects_gap_open_below_gap_ext_by_one() {
        // Just across the boundary in the other direction.
        let err = Scoring::new(2, match_mismatch(2, 1, -1), 4, 5).unwrap_err();
        assert_eq!(
            err,
            Error::GapOpenLessThanExtend {
                kind: GapKind::Deletion,
                gap_open: 4,
                gap_ext: 5
            }
        );
    }

    #[test]
    fn rejects_empty_alphabet() {
        assert_eq!(
            Scoring::new(0, vec![], 1, 1).unwrap_err(),
            Error::EmptyAlphabet
        );
        // Even if a caller passes a stray matrix, alphabet emptiness is reported first.
        assert_eq!(
            Scoring::new(0, vec![1, 2, 3], 1, 1).unwrap_err(),
            Error::EmptyAlphabet
        );
    }

    #[test]
    fn rejects_every_wrong_matrix_shape() {
        // Too short, too long, and off-by-one on both sides of the exact size.
        for (n, len) in [(3usize, 8usize), (3, 10), (2, 3), (2, 5), (4, 0)] {
            let err = Scoring::new(n, vec![0; len], 1, 1).unwrap_err();
            assert_eq!(
                err,
                Error::MatrixShape {
                    alphabet_len: n,
                    expected: n * n,
                    got: len
                },
                "n={n}, len={len}"
            );
        }
        // Exactly right sizes must pass for a range of alphabet lengths.
        for n in 1..=6 {
            assert!(
                Scoring::new(n, vec![0; n * n], 1, 1).is_ok(),
                "n={n} exact size"
            );
        }
    }

    #[test]
    fn rejects_negative_penalties_from_either_field() {
        for (go, ge) in [(-1, 0), (0, -1), (-5, -5), (2, -3)] {
            let err = Scoring::new(2, match_mismatch(2, 1, -1), go, ge).unwrap_err();
            assert_eq!(
                err,
                Error::NegativeGapPenalty {
                    kind: GapKind::Deletion,
                    gap_open: go,
                    gap_ext: ge
                },
                "go={go}, ge={ge}"
            );
        }
    }

    #[test]
    fn negative_penalty_is_checked_before_the_ordering_invariant() {
        // gap_open=-1 < gap_ext=0 would also trip #28, but the negative check must win so the
        // caller sees the more specific error.
        let err = Scoring::new(2, match_mismatch(2, 1, -1), -1, 0).unwrap_err();
        assert_eq!(
            err,
            Error::NegativeGapPenalty {
                kind: GapKind::Deletion,
                gap_open: -1,
                gap_ext: 0
            }
        );
    }

    #[test]
    fn asymmetric_scheme_stores_each_direction_independently() {
        // del = (open 6, ext 2), ins = (open 3, ext 1): both pairs survive intact and distinct.
        let s = Scoring::new_asymmetric(2, match_mismatch(2, 1, -1), 6, 2, 3, 1).unwrap();
        assert_eq!(s.gaps_del(), GapPenalties { open: 6, ext: 2 });
        assert_eq!(s.gaps_ins(), GapPenalties { open: 3, ext: 1 });
        assert_ne!(s.gaps_del(), s.gaps_ins());
    }

    #[test]
    fn symmetric_new_equals_new_asymmetric_with_equal_pairs() {
        // `new` is defined as the equal-pairs shorthand, so the two must build identical schemes.
        let sym = Scoring::new(3, match_mismatch(3, 2, -1), 5, 2).unwrap();
        let asym = Scoring::new_asymmetric(3, match_mismatch(3, 2, -1), 5, 2, 5, 2).unwrap();
        assert_eq!(sym, asym);
    }

    #[test]
    fn per_direction_gap_validation_reports_the_offending_direction() {
        let mat = match_mismatch(2, 1, -1);
        // Deletion pair inverted (open < ext); insertion pair fine → Deletion error.
        assert_eq!(
            Scoring::new_asymmetric(2, mat.clone(), 1, 2, 5, 1).unwrap_err(),
            Error::GapOpenLessThanExtend {
                kind: GapKind::Deletion,
                gap_open: 1,
                gap_ext: 2
            }
        );
        // Deletion pair fine; insertion pair inverted → Insertion error (never cross-compared).
        assert_eq!(
            Scoring::new_asymmetric(2, mat.clone(), 5, 1, 1, 2).unwrap_err(),
            Error::GapOpenLessThanExtend {
                kind: GapKind::Insertion,
                gap_open: 1,
                gap_ext: 2
            }
        );
        // A negative insertion penalty (deletion pair valid) → Insertion NegativeGapPenalty.
        assert_eq!(
            Scoring::new_asymmetric(2, mat.clone(), 5, 1, -1, 0).unwrap_err(),
            Error::NegativeGapPenalty {
                kind: GapKind::Insertion,
                gap_open: -1,
                gap_ext: 0
            }
        );
        // Cross-direction ordering must NOT be flagged: del.open (2) < ins.ext (3) is fine as long
        // as each pair is internally valid.
        assert!(Scoring::new_asymmetric(2, mat, 2, 2, 5, 3).is_ok());
    }

    #[test]
    fn score_lookup_is_asymmetric_when_matrix_is() {
        // Guard against a q/t transposition bug: use a deliberately asymmetric matrix.
        let matrix = vec![
            0, 1, 2, //
            3, 4, 5, //
            6, 7, 8,
        ];
        let s = Scoring::new(3, matrix, 1, 1).unwrap();
        assert_eq!(s.score(0, 2), 2, "row 0, col 2");
        assert_eq!(s.score(2, 0), 6, "row 2, col 0");
        assert_eq!(s.score(1, 2), 5);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn score_out_of_range_panics() {
        let s = Scoring::new(2, match_mismatch(2, 1, -1), 1, 1).unwrap();
        let _ = s.score(2, 0);
    }

    #[test]
    fn entry_bounds_reflect_extremes_for_varied_matrices() {
        for (n, m, x) in [(2, 1, -1), (4, 5, -4), (5, 100, -100), (3, 0, 0)] {
            let s = Scoring::new(n, match_mismatch(n, m, x), 1, 1).unwrap();
            assert_eq!(
                s.entry_bounds(),
                (m.min(x), m.max(x)),
                "n={n}, m={m}, x={x}"
            );
        }
    }

    #[test]
    fn required_width_delegates_and_reflects_penalties() {
        let s = Scoring::new(4, match_mismatch(4, 2, -1), 3, 1).unwrap();
        // Small local search fits i8.
        assert_eq!(s.required_width(Mode::Sw, 20, 20).unwrap(), ScoreWidth::I8);
        // Global over long sequences escalates.
        assert_eq!(
            s.required_width(Mode::Nw, 40_000, 40_000).unwrap(),
            ScoreWidth::I32
        );
    }
}
