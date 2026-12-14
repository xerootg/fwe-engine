//! Zero-allocation prompt/output n-gram suffix lookup drafter for multi-token speculative decode.
//!
//! Matches the most recent occurrence of the trailing `ngram_n` tokens inside `history` and
//! drafts up to `out.len()` following tokens for K-column (`2..=MAX_DECODE_COLUMNS`) trunk
//! verification. Particularly effective on code edits, repeated identifiers, JSON schemas,
//! and file reprints where K-column decode-once AVX2+CUDA verification amortizes weight reads.

/// Searches `history` from right to left for the most recent occurrence of its trailing
/// `ngram_n`-token suffix that has at least one following token, copying up to `out.len()`
/// subsequent tokens into `out` and returning the count drafted (`0..=out.len()`).
///
/// Returns `0` if `ngram_n == 0`, `out.is_empty()`, or `history.len() <= ngram_n`.
#[must_use]
pub fn draft_ngram_from_history(history: &[u32], ngram_n: usize, out: &mut [u32]) -> usize {
    if ngram_n == 0 || out.is_empty() || history.len() <= ngram_n {
        return 0;
    }
    let suffix_start = history.len() - ngram_n;
    let suffix = &history[suffix_start..];
    // Candidate match starts strictly before `suffix_start` so at least one token follows.
    for start in (0..suffix_start).rev() {
        if &history[start..start + ngram_n] == suffix {
            let follow_start = start + ngram_n;
            let avail = history.len() - follow_start;
            let count = avail.min(out.len());
            out[..count].copy_from_slice(&history[follow_start..follow_start + count]);
            return count;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_most_recent_ngram_match_and_clamps_to_output_len() {
        let history = [1, 2, 3, 10, 11, 12, 1, 2, 3, 20, 21, 22, 23, 1, 2, 3];
        let mut out = [0u32; 3];
        let n = draft_ngram_from_history(&history, 3, &mut out);
        assert_eq!(n, 3);
        assert_eq!(out, [20, 21, 22]);

        let mut larger = [0u32; 6];
        let n2 = draft_ngram_from_history(&history, 3, &mut larger);
        assert_eq!(n2, 6);
        assert_eq!(larger, [20, 21, 22, 23, 1, 2]);
    }

    #[test]
    fn handles_no_match_short_history_and_zero_args() {
        let mut out = [0u32; 4];
        assert_eq!(draft_ngram_from_history(&[1, 2, 3], 3, &mut out), 0);
        assert_eq!(draft_ngram_from_history(&[1, 2, 3, 4], 0, &mut out), 0);
        assert_eq!(draft_ngram_from_history(&[1, 2, 3, 4], 2, &mut []), 0);
        assert_eq!(draft_ngram_from_history(&[1, 2, 3, 4, 5], 2, &mut out), 0);
    }

    #[test]
    fn overlapping_suffix_match_yields_periodic_continuation() {
        let history = [7, 7, 7, 7];
        let mut out = [0u32; 3];
        let n = draft_ngram_from_history(&history, 2, &mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0], 7);
    }
}
