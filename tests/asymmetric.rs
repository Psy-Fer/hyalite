//! Public-API integration coverage for asymmetric gap penalties (`Scoring::new_asymmetric`).
//!
//! The kernels are pinned in depth by the in-crate differential/oracle tests; this file exercises
//! the feature the way a *consumer* sees it — through the exported surface only — so the public
//! API (construction, accessors, validation errors, and every entry point) is known to work
//! end-to-end. The recurring discriminator is the interior-gap pair from the unit tests: with
//! `del.open = 5`, `ins.open = 3` (ext 1) and match +1 / mismatch -10, a query-longer pair takes an
//! insertion (score -1) and its transpose a deletion (score -3); a symmetric scheme ties them.

mod common;

use hyalite::{
    Backend, BackendChoice, Database, Error, GapKind, GapPenalties, Mode, Scoring, Scratch,
    SearchType, align, align_pair, align_pair_span,
};

/// The interior-gap discriminator scheme (2-symbol; del != ins).
fn asym() -> Scoring {
    Scoring::new_asymmetric(2, vec![1, -10, -10, 1], 5, 1, 3, 1).unwrap()
}

#[test]
fn construction_accessors_and_symmetry() {
    let s = asym();
    assert_eq!(s.gaps_del(), GapPenalties { open: 5, ext: 1 });
    assert_eq!(s.gaps_ins(), GapPenalties { open: 3, ext: 1 });
    assert_ne!(s.gaps_del(), s.gaps_ins());

    // `new` is the symmetric shorthand: both directions equal.
    let sym = Scoring::new(2, vec![1, -10, -10, 1], 4, 2).unwrap();
    assert_eq!(sym.gaps_del(), sym.gaps_ins());
    assert_eq!(sym.gaps_del(), GapPenalties { open: 4, ext: 2 });
}

#[test]
fn per_direction_validation_is_public() {
    let matrix = vec![1, -10, -10, 1];
    // A bad insertion pair (open < ext) is rejected and names the insertion direction.
    assert_eq!(
        Scoring::new_asymmetric(2, matrix.clone(), 5, 1, 1, 2).unwrap_err(),
        Error::GapOpenLessThanExtend {
            kind: GapKind::Insertion,
            gap_open: 1,
            gap_ext: 2,
        }
    );
    // Cross-direction ordering is never compared: del.open 2 < ins.ext 3 is fine.
    assert!(Scoring::new_asymmetric(2, matrix, 2, 2, 5, 3).is_ok());
}

#[test]
fn align_pair_honours_direction_both_search_types() {
    let s = asym();
    for st in [SearchType::Score, SearchType::ScoreEnd] {
        // Query longer ⇒ interior insertion (ins.open 3): 1 - 3 + 1 = -1.
        assert_eq!(
            align_pair(&[0, 1, 0], &[0, 0], &s, Mode::Nw, st)
                .unwrap()
                .score,
            -1,
            "insertion path, {st:?}"
        );
        // Target longer ⇒ interior deletion (del.open 5): 1 - 5 + 1 = -3.
        assert_eq!(
            align_pair(&[0, 0], &[0, 1, 0], &s, Mode::Nw, st)
                .unwrap()
                .score,
            -3,
            "deletion path, {st:?}"
        );
    }
}

#[test]
fn align_traceback_cigar_reflects_direction() {
    let s = asym();
    let ins = align(&[0, 1, 0], &[0, 0], &s, Mode::Nw, usize::MAX).unwrap();
    assert_eq!(ins.score, -1);
    assert_eq!(ins.cigar(), "1M1I1M");

    let del = align(&[0, 0], &[0, 1, 0], &s, Mode::Nw, usize::MAX).unwrap();
    assert_eq!(del.score, -3);
    assert_eq!(del.cigar(), "1M1D1M");
}

#[test]
fn align_pair_span_is_self_consistent_under_asymmetry() {
    // A local span whose interior needs an insertion; the reported span must re-score to `score`
    // via a global alignment of the aligned substrings (the `LocalSpan` self-consistency contract).
    let s = Scoring::new_asymmetric(
        4,
        {
            let mut m = vec![-3; 16];
            for i in 0..4 {
                m[i * 4 + i] = 2;
            }
            m
        },
        6,
        1,
        2,
        1,
    )
    .unwrap();
    let q = [0u8, 1, 2, 1, 3, 0];
    let t = [0u8, 1, 3, 0];
    let span = align_pair_span(&q, &t, &s).unwrap();
    if span.score > 0 {
        let qsub = &q[span.query_start..span.query_end];
        let tsub = &t[span.target_start..span.target_end];
        let nw = align_pair(qsub, tsub, &s, Mode::Nw, SearchType::Score).unwrap();
        assert_eq!(nw.score, span.score, "span not self-consistent");
    }
}

#[test]
fn matches_independent_brute_force_oracle() {
    // Exhaustive tiny asymmetric cases vs a path-enumeration brute force that charges query-gaps
    // (deletions) and target-gaps (insertions) from separate counters. This oracle is structurally
    // unlike the library's Gotoh DP, so it catches a bug the differential (which shares the DP)
    // cannot. Adopted from PR #3's generalized brute force.
    // (al, matrix, open_del, ext_del, open_ins, ext_ins, max_len)
    type Case = (usize, Vec<i32>, i32, i32, i32, i32, usize);
    let schemes: &[Case] = &[
        (2, vec![1, -2, -2, 1], 5, 1, 2, 1, 5),
        (2, vec![2, -1, -3, 2], 4, 2, 6, 1, 5), // non-symmetric matrix + distinct pairs
        (3, vec![2, -1, -3, 0, 2, -2, -4, 1, 2], 5, 1, 3, 2, 3),
    ];
    for (al, matrix, od, ed, oi, ei, max_len) in schemes {
        let (al, od, ed, oi, ei) = (*al, *od, *ed, *oi, *ei);
        let s = Scoring::new_asymmetric(al, matrix.clone(), od, ed, oi, ei).unwrap();
        let seqs = common::all_sequences(al as u8, *max_len);
        for q in &seqs {
            for t in &seqs {
                for mode in common::ALL_MODES {
                    let got = align_pair(q, t, &s, mode, SearchType::Score).unwrap().score;
                    let want = common::brute_asym(mode, q, t, matrix, al, od, ed, oi, ei);
                    assert_eq!(got, want, "{mode} q={q:?} t={t:?} al={al}");
                }
            }
        }
    }
}

#[test]
fn transposition_invariant() {
    // Swapping query<->target, transposing the substitution matrix, AND exchanging the deletion and
    // insertion pairs must yield the identical score — with HW<->SHW swapped (NW/SW/OV self-
    // transpose). A direction mix-up in *any* kernel breaks this, and no symmetric scheme can
    // expose it. This is oracle-free: it checks the machinery against its own transpose. (Adopted
    // from the property in the independent PR #3.) Exercises the striped (`align_pair`) and
    // traceback (`align`) paths; the inter DB kernels are cross-checked in the test below.
    fn transpose(al: usize, m: &[i32]) -> Vec<i32> {
        let mut out = vec![0; al * al];
        for q in 0..al {
            for t in 0..al {
                out[t * al + q] = m[q * al + t];
            }
        }
        out
    }
    let al = 3;
    // Deliberately non-symmetric substitution matrix, and distinct del/ins pairs.
    let matrix = vec![2, -1, -3, 0, 2, -2, -4, 1, 2];
    let (od, ed, oi, ei) = (5, 1, 2, 1);
    let fwd = Scoring::new_asymmetric(al, matrix.clone(), od, ed, oi, ei).unwrap();
    // Reverse orientation: transpose the matrix and exchange the two gap pairs.
    let rev = Scoring::new_asymmetric(al, transpose(al, &matrix), oi, ei, od, ed).unwrap();

    let pairs = [
        (vec![0u8, 1, 2, 1, 0], vec![2u8, 1, 0, 2]),
        (vec![1u8, 1, 2], vec![0u8, 2, 1, 1, 0, 2]),
        (vec![2u8, 0, 1, 2, 2, 1, 0], vec![1u8, 2, 0, 1]),
        (vec![], vec![0u8, 1, 2]),
        (vec![0u8, 1], vec![]),
    ];
    let tmode = |m: Mode| match m {
        Mode::Hw => Mode::Shw,
        Mode::Shw => Mode::Hw,
        other => other,
    };
    for (q, t) in &pairs {
        for mode in [Mode::Sw, Mode::Nw, Mode::Hw, Mode::Ov, Mode::Shw] {
            let fwd_pair = align_pair(q, t, &fwd, mode, SearchType::Score)
                .unwrap()
                .score;
            let rev_pair = align_pair(t, q, &rev, tmode(mode), SearchType::Score)
                .unwrap()
                .score;
            assert_eq!(
                fwd_pair, rev_pair,
                "align_pair transpose: {mode} q={q:?} t={t:?}"
            );

            let fwd_tb = align(q, t, &fwd, mode, usize::MAX).unwrap().score;
            let rev_tb = align(t, q, &rev, tmode(mode), usize::MAX).unwrap().score;
            assert_eq!(fwd_tb, rev_tb, "align transpose: {mode} q={q:?} t={t:?}");
        }
    }
}

#[test]
fn database_scan_is_bit_identical_across_backends() {
    // The public cross-backend guarantee, for an asymmetric scheme: every available SIMD backend
    // returns the exact same per-target results as the scalar oracle.
    let s = asym();
    let seqs = vec![
        vec![0u8, 1, 0, 0],
        vec![0u8, 0, 1, 0, 0],
        vec![1u8, 1, 0],
        vec![0u8, 0, 0],
    ];
    let query = [0u8, 1, 0, 0];

    let build = |backend: Backend, mode: Mode, st: SearchType| {
        Database::builder()
            .sequences(&seqs)
            .scoring(s.clone())
            .mode(mode)
            .search_type(st)
            .max_query_len(query.len())
            .backend(BackendChoice::Force(backend))
            .build()
            .ok()
    };

    let simd: Vec<Backend> = [Backend::Sse41, Backend::Avx2, Backend::Neon]
        .into_iter()
        .filter(|b| b.is_available())
        .collect();

    for mode in [Mode::Sw, Mode::Nw, Mode::Hw, Mode::Ov, Mode::Shw] {
        for st in [SearchType::Score, SearchType::ScoreEnd] {
            let Some(oracle) = build(Backend::Scalar, mode, st) else {
                continue;
            };
            let mut os = Scratch::new(&oracle);
            let mut want = Vec::new();
            oracle.scan_all(&mut os, &query, &mut want);

            for &b in &simd {
                let Some(db) = build(b, mode, st) else {
                    continue;
                };
                let mut sc = Scratch::new(&db);
                let mut got = Vec::new();
                db.scan_all(&mut sc, &query, &mut got);
                assert_eq!(got, want, "{b} scan_all vs scalar, {mode} {st:?}");
            }
        }
    }
}
