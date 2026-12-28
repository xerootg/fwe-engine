//! Reasoning budget: a token-budget state machine that limits generation inside a
//! reasoning block (for example between `THINK_OPEN` and `THINK_CLOSE` control tokens).
//!
//! The state machine, the token matcher, and the UTF-8 boundary detection port the
//! reference reasoning-budget sampler, with the same deliberate differences as the rest
//! of this crate: the vocabulary view is [`GrammarVocab`] (raw byte pieces, shared
//! through an `Arc`), and every entry point is panic-free. The budget does not mask
//! logits itself: a sampler reads [`ReasoningBudgetSampler::forced_token`] and, when it
//! returns `Some`, constrains the draw to that single token.

use std::sync::Arc;

use crate::grammar::GrammarVocab;

/// State of the reasoning budget state machine:
/// `Idle -> Counting -> WaitingUtf8 -> Forcing -> Done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningBudgetState {
    /// Passthrough, watching for the start sequence.
    Idle,
    /// Counting down tokens, watching for the natural end sequence.
    Counting,
    /// Budget exhausted, allowing tokens to complete a UTF-8 sequence.
    WaitingUtf8,
    /// Forcing the forced token sequence token by token.
    Forcing,
    /// Passthrough forever.
    Done,
}

/// Whether `bytes` ends on a code-point boundary: every multi-byte UTF-8 sequence is
/// either fully present or fully absent at the tail. The empty slice is complete.
#[must_use]
pub fn utf8_is_complete(bytes: &[u8]) -> bool {
    let len = bytes.len();
    if len == 0 {
        return true;
    }
    // Scan back over up to four bytes looking for the first byte that does not look
    // like a continuation byte; the distance to it must cover that sequence's length.
    for i in 1..=len.min(4) {
        let c = bytes[len - i];
        if (c & 0xC0) != 0x80 {
            let expected = if c >= 0xF0 {
                4
            } else if c >= 0xE0 {
                3
            } else if c >= 0xC0 {
                2
            } else {
                1
            };
            return i >= expected;
        }
    }
    // Four continuation bytes in a row: an unfinished (or invalid) sequence.
    false
}

/// A token sequence matcher: advances position by position and reports a full match,
/// resynchronising on a prefix restart, exactly as the reference matcher does.
#[derive(Debug)]
struct TokenMatcher {
    tokens: Vec<u32>,
    pos: usize,
}

impl TokenMatcher {
    fn new(tokens: Vec<u32>) -> Self {
        Self { tokens, pos: 0 }
    }

    /// Feeds one token; `true` when the sequence completed and the matcher re-armed.
    fn advance(&mut self, token: u32) -> bool {
        if self.tokens.is_empty() {
            return false;
        }
        if token == self.tokens[self.pos] {
            self.pos += 1;
            if self.pos >= self.tokens.len() {
                self.pos = 0;
                return true;
            }
        } else {
            self.pos = 0;
            if token == self.tokens[0] {
                self.pos = 1;
            }
        }
        false
    }

    fn reset(&mut self) {
        self.pos = 0;
    }
}

/// The reasoning budget state machine for one generation.
///
/// Construction decides the initial state (from an explicit state or from the prompt's
/// prefill tokens); every accepted token advances it. While the state is
/// [`ReasoningBudgetState::Forcing`], [`Self::forced_token`] names the one token that may
/// be sampled next.
#[derive(Debug)]
pub struct ReasoningBudgetSampler {
    /// The vocabulary used for UTF-8 boundary detection; `None` treats every token as
    /// UTF-8 complete, as the reference's `vocab == nullptr` does.
    vocab: Option<Arc<GrammarVocab>>,
    start_matcher: TokenMatcher,
    end_matcher: TokenMatcher,
    forced_tokens: Vec<u32>,
    budget: i32,
    remaining: i32,
    state: ReasoningBudgetState,
    /// Next position in `forced_tokens` while forcing.
    force_pos: usize,
}

impl ReasoningBudgetSampler {
    /// Builds the sampler from an explicit initial state.
    ///
    /// A `Counting` start with `budget <= 0` promotes to `Forcing`; entering `Forcing`
    /// with an empty forced sequence goes straight to `Done`, so `forced_token` never
    /// stalls the sampler with a token that does not exist.
    pub fn new_with_state(
        vocab: Option<Arc<GrammarVocab>>,
        start_tokens: Vec<u32>,
        end_tokens: Vec<u32>,
        forced_tokens: Vec<u32>,
        budget: i32,
        initial_state: ReasoningBudgetState,
    ) -> Self {
        let mut state = initial_state;
        if state == ReasoningBudgetState::Counting && budget <= 0 {
            state = ReasoningBudgetState::Forcing;
        }
        if state == ReasoningBudgetState::Forcing && forced_tokens.is_empty() {
            state = ReasoningBudgetState::Done;
        }
        Self {
            vocab,
            start_matcher: TokenMatcher::new(start_tokens),
            end_matcher: TokenMatcher::new(end_tokens),
            forced_tokens,
            budget,
            remaining: budget,
            state,
            force_pos: 0,
        }
    }

    /// Builds the sampler, deriving the initial state from the template's generation-prompt
    /// suffix (`prefill_tokens`, matching the reference's `params.generation_prompt`):
    /// `Counting` when `prefill_tokens` starts with `start_tokens` and does not end with
    /// `end_tokens`, `Idle` otherwise (including when the block opens and closes inside the
    /// generation prompt itself).
    pub fn new_from_prefill(
        vocab: Option<Arc<GrammarVocab>>,
        start_tokens: &[u32],
        end_tokens: &[u32],
        forced_tokens: Vec<u32>,
        budget: i32,
        prefill_tokens: &[u32],
    ) -> Self {
        let mut initial_state = ReasoningBudgetState::Idle;
        if !prefill_tokens.is_empty()
            && !start_tokens.is_empty()
            && prefill_tokens.len() >= start_tokens.len()
            && prefill_tokens[..start_tokens.len()] == *start_tokens
        {
            initial_state = ReasoningBudgetState::Counting;
            if !end_tokens.is_empty()
                && prefill_tokens.len() >= start_tokens.len() + end_tokens.len()
            {
                let end_start = prefill_tokens.len() - end_tokens.len();
                if end_start >= start_tokens.len() && prefill_tokens[end_start..] == *end_tokens {
                    initial_state = ReasoningBudgetState::Idle;
                }
            }
        }
        Self::new_with_state(
            vocab,
            start_tokens.to_vec(),
            end_tokens.to_vec(),
            forced_tokens,
            budget,
            initial_state,
        )
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> ReasoningBudgetState {
        self.state
    }

    /// The token that must be sampled next while forcing, `None` otherwise (and `None`
    /// when the forced sequence ran out, which the state machine already turned into
    /// [`ReasoningBudgetState::Done`]).
    #[must_use]
    pub fn forced_token(&self) -> Option<u32> {
        if self.state == ReasoningBudgetState::Forcing {
            self.forced_tokens.get(self.force_pos).copied()
        } else {
            None
        }
    }

    /// Whether the budget is suppressing an active reasoning block: the states a lazy
    /// grammar defers to (`Idle` and `Done` leave the grammar free to trigger).
    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(
            self.state,
            ReasoningBudgetState::Counting
                | ReasoningBudgetState::WaitingUtf8
                | ReasoningBudgetState::Forcing
        )
    }

    /// Advances the state machine by one accepted token.
    pub fn accept(&mut self, token: u32) {
        match self.state {
            ReasoningBudgetState::Idle => {
                if self.start_matcher.advance(token) {
                    self.remaining = self.budget;
                    self.state = if self.remaining <= 0 {
                        self.begin_forcing()
                    } else {
                        ReasoningBudgetState::Counting
                    };
                }
            }
            ReasoningBudgetState::Counting | ReasoningBudgetState::WaitingUtf8 => {
                if self.end_matcher.advance(token) {
                    self.state = ReasoningBudgetState::Done;
                } else {
                    let utf8_complete = match &self.vocab {
                        None => true,
                        Some(vocab) => utf8_is_complete(vocab.piece(token)),
                    };
                    if self.state == ReasoningBudgetState::WaitingUtf8 {
                        if utf8_complete {
                            self.state = self.begin_forcing();
                        }
                    } else {
                        self.remaining -= 1;
                        if self.remaining <= 0 {
                            self.state = if utf8_complete {
                                self.begin_forcing()
                            } else {
                                self.end_matcher.reset();
                                ReasoningBudgetState::WaitingUtf8
                            };
                        }
                    }
                }
            }
            ReasoningBudgetState::Forcing => {
                self.force_pos += 1;
                if self.force_pos >= self.forced_tokens.len() {
                    self.state = ReasoningBudgetState::Done;
                }
            }
            ReasoningBudgetState::Done => {
                // Re-arm on a new start tag: a response may open several reasoning
                // blocks, and each gets a fresh budget window.
                if self.start_matcher.advance(token) {
                    self.remaining = self.budget;
                    self.end_matcher.reset();
                    self.state = if self.remaining <= 0 {
                        self.begin_forcing()
                    } else {
                        ReasoningBudgetState::Counting
                    };
                }
            }
        }
    }

    /// Enters the forcing state, or goes straight to `Done` when there is nothing to
    /// force.
    fn begin_forcing(&mut self) -> ReasoningBudgetState {
        if self.forced_tokens.is_empty() {
            return ReasoningBudgetState::Done;
        }
        self.force_pos = 0;
        self.end_matcher.reset();
        ReasoningBudgetState::Forcing
    }

    /// Resets to the initial passthrough state.
    pub fn reset(&mut self) {
        self.state = ReasoningBudgetState::Idle;
        self.remaining = self.budget;
        self.start_matcher.reset();
        self.end_matcher.reset();
        self.force_pos = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(
        start: &[u32],
        end: &[u32],
        forced: &[u32],
        budget: i32,
        state: ReasoningBudgetState,
    ) -> ReasoningBudgetSampler {
        ReasoningBudgetSampler::new_with_state(
            None,
            start.to_vec(),
            end.to_vec(),
            forced.to_vec(),
            budget,
            state,
        )
    }

    /// Feeds `sequence` to a fresh sampler, returning `(force_start, force_end)` — the
    /// first and last index where `forced_token()` was `Some`, `None` when it never was
    /// (the reference test helper's forcing-window observation, minus its logits probe:
    /// the forcing window is what the sampler exposes).
    fn forcing_window(
        start: &[u32],
        end: &[u32],
        forced: &[u32],
        budget: i32,
        state: ReasoningBudgetState,
        sequence: &[u32],
    ) -> (Option<usize>, Option<usize>) {
        let mut s = sampler(start, end, forced, budget, state);
        let mut first = None;
        let mut last = None;
        for (i, &tok) in sequence.iter().enumerate() {
            if s.forced_token().is_some() {
                if first.is_none() {
                    first = Some(i);
                }
                last = Some(i);
            }
            s.accept(tok);
        }
        (first, last)
    }

    fn expect_window(
        name: &str,
        shape: (&[u32], &[u32], &[u32], i32, ReasoningBudgetState),
        sequence: &[u32],
        want: (Option<usize>, Option<usize>),
    ) {
        let got = forcing_window(shape.0, shape.1, shape.2, shape.3, shape.4, sequence);
        assert_eq!(got, want, "{name}");
    }

    #[test]
    fn ports_the_reference_state_machine_vectors() {
        // Test 1: natural end before the budget is exhausted — no forcing.
        expect_window(
            "natural end before budget exhausted",
            (&[100], &[101], &[102], 5, ReasoningBudgetState::Idle),
            &[100, 50, 51, 101, 52],
            (None, None),
        );
        // Test 2: budget exhausted mid-block; forcing covers the forced sequence.
        expect_window(
            "budget exhausted forcing",
            (&[100], &[101], &[102, 101], 2, ReasoningBudgetState::Idle),
            &[100, 50, 51, 52, 53],
            (Some(3), Some(4)),
        );
        // Test 3: budget 0 with a Counting start forces immediately.
        expect_window(
            "activate immediately budget=0",
            (
                &[100],
                &[101],
                &[102, 101],
                0,
                ReasoningBudgetState::Counting,
            ),
            &[100, 50, 51, 52],
            (Some(0), Some(1)),
        );
        // Test 4: no start/end configured — passthrough, no forcing.
        expect_window(
            "no start/end configured",
            (&[], &[], &[102], 2, ReasoningBudgetState::Idle),
            &[50, 51, 52, 53],
            (None, None),
        );
        // Test 5: a Counting start with budget 2 counts down and then forces.
        expect_window(
            "activate immediately with budget",
            (
                &[100],
                &[101],
                &[102, 101],
                2,
                ReasoningBudgetState::Counting,
            ),
            &[50, 51, 52, 53],
            (Some(2), Some(3)),
        );
        // Test 6: a second start tag after Done re-arms a fresh budget window.
        expect_window(
            "multi-block re-arms budget after done",
            (&[100], &[101], &[102, 101], 2, ReasoningBudgetState::Idle),
            &[100, 50, 101, 100, 60, 61, 62, 63],
            (Some(6), Some(7)),
        );
    }

    #[test]
    fn ports_the_utf8_boundary_vectors() {
        // Complete sequences.
        assert!(utf8_is_complete(b"hello"));
        assert!(utf8_is_complete(b""));
        assert!(utf8_is_complete(&[0xC2, 0xA0]));
        assert!(utf8_is_complete(&[0xE2, 0x80, 0x9C]));
        assert!(utf8_is_complete(&[0xF0, 0x9F, 0x98, 0x80]));
        assert!(utf8_is_complete(b"abc\xC3\xA9"));
        // Incomplete sequences.
        assert!(!utf8_is_complete(&[0xC2]));
        assert!(!utf8_is_complete(&[0xE2, 0x80]));
        assert!(!utf8_is_complete(&[0xE2]));
        assert!(!utf8_is_complete(&[0xF0, 0x9F, 0x98]));
        assert!(!utf8_is_complete(&[0xF0, 0x9F]));
        assert!(!utf8_is_complete(&[0xF0]));
        assert!(!utf8_is_complete(&[0x80]));
        // Mixed: ASCII followed by a partial multi-byte sequence.
        assert!(!utf8_is_complete(b"hello\xC3"));
        assert!(utf8_is_complete(b"hello\xC3\xA9"));
    }

    #[test]
    fn partial_utf8_waits_across_tokens_before_forcing() -> Result<(), Box<dyn std::error::Error>> {
        // Vocabulary with one piece ending mid-UTF-8 and one completing it, plus the
        // start / end / forced control pieces.
        let vocab = Arc::new(GrammarVocab::new(
            vec![
                b"\xE2\x80".to_vec(), // 0: partial 3-byte sequence
                b"\x9C".to_vec(),     // 1: completes it
                b"\x41".to_vec(),     // 2: ASCII
                b"<t>".to_vec(),      // 3: start
                b"</t>".to_vec(),     // 4: end
                b"!".to_vec(),        // 5: forced message
            ],
            &[],
        )?);
        let mut s = ReasoningBudgetSampler::new_with_state(
            Some(Arc::clone(&vocab)),
            vec![3],
            vec![4],
            vec![5, 4],
            1,
            ReasoningBudgetState::Idle,
        );
        s.accept(3); // start tag -> Counting, remaining 1
        s.accept(0); // remaining 0, but the piece is an incomplete UTF-8 sequence -> WaitingUtf8
        assert_eq!(s.state(), ReasoningBudgetState::WaitingUtf8);
        assert!(s.forced_token().is_none(), "forcing waits for UTF-8");
        s.accept(2); // still incomplete (the token's own piece is complete ASCII, but the
        // budget's byte view is per-token: complete, so forcing begins)
        assert_eq!(s.state(), ReasoningBudgetState::Forcing);
        assert_eq!(s.forced_token(), Some(5));
        s.accept(5); // forced message consumed
        assert_eq!(s.forced_token(), Some(4));
        s.accept(4); // forced end consumed
        assert_eq!(s.state(), ReasoningBudgetState::Done);
        Ok(())
    }

    #[test]
    fn a_partial_piece_keeps_the_budget_waiting_then_forces_on_the_completing_token()
    -> Result<(), Box<dyn std::error::Error>> {
        // The waiting token itself ends mid-sequence and the next one completes it.
        let vocab = Arc::new(GrammarVocab::new(
            vec![
                b"<t>".to_vec(),
                b"</t>".to_vec(),
                b"\xF0\x9F".to_vec(), // 2: 2 continuation bytes still expected
                b"\x98\x80".to_vec(), // 3: two continuation bytes (still no lead byte)
                b"x".to_vec(),        // 4: complete ASCII piece
                b"!".to_vec(),        // 5: forced message
            ],
            &[],
        )?);
        let mut s = ReasoningBudgetSampler::new_with_state(
            Some(Arc::clone(&vocab)),
            vec![0],
            vec![1],
            vec![5, 1],
            1,
            ReasoningBudgetState::Idle,
        );
        s.accept(0); // Counting, remaining 1
        s.accept(2); // remaining 0, piece incomplete -> WaitingUtf8
        assert_eq!(s.state(), ReasoningBudgetState::WaitingUtf8);
        s.accept(3); // the piece view is per token: no lead byte, still incomplete
        assert_eq!(s.state(), ReasoningBudgetState::WaitingUtf8);
        s.accept(4); // a complete piece -> Forcing
        assert_eq!(s.state(), ReasoningBudgetState::Forcing);
        assert_eq!(s.forced_token(), Some(5));
        Ok(())
    }

    #[test]
    fn empty_forced_tokens_go_straight_to_done() {
        // A promoted Counting start with nothing to force is Done, never stuck forcing.
        let s = sampler(&[100], &[101], &[], 0, ReasoningBudgetState::Counting);
        assert_eq!(s.state(), ReasoningBudgetState::Done);
        assert!(s.forced_token().is_none());
        // The same promotion happens when the budget runs out during decode.
        let mut s = sampler(&[100], &[101], &[], 1, ReasoningBudgetState::Idle);
        s.accept(100);
        assert_eq!(s.state(), ReasoningBudgetState::Counting);
        s.accept(50); // remaining 0 -> would force, but nothing to force -> Done
        assert_eq!(s.state(), ReasoningBudgetState::Done);
        assert!(s.forced_token().is_none());
        // And a Done state accepts further tokens freely.
        s.accept(101);
        assert_eq!(s.state(), ReasoningBudgetState::Done);
    }

    #[test]
    fn prefill_derives_the_initial_state() {
        let start = [100u32, 101];
        let end = [102u32, 103];
        // Prefill opens a block: Counting.
        let s = ReasoningBudgetSampler::new_from_prefill(
            None,
            &start,
            &end,
            vec![7],
            4,
            &[100, 101, 50],
        );
        assert_eq!(s.state(), ReasoningBudgetState::Counting);
        // Prefill opens and closes the block: Idle.
        let s = ReasoningBudgetSampler::new_from_prefill(
            None,
            &start,
            &end,
            vec![7],
            4,
            &[100, 101, 102, 103],
        );
        assert_eq!(s.state(), ReasoningBudgetState::Idle);
        // Prefill opens and closes then opens again: Counting (only the tail end matters).
        let s = ReasoningBudgetSampler::new_from_prefill(
            None,
            &start,
            &end,
            vec![7],
            4,
            &[100, 101, 102, 103, 100, 101],
        );
        assert_eq!(s.state(), ReasoningBudgetState::Counting);
        // Prefill does not open the block: Idle.
        let s =
            ReasoningBudgetSampler::new_from_prefill(None, &start, &end, vec![7], 4, &[100, 50]);
        assert_eq!(s.state(), ReasoningBudgetState::Idle);
        // Empty prefill: Idle.
        let s = ReasoningBudgetSampler::new_from_prefill(None, &start, &end, vec![7], 4, &[]);
        assert_eq!(s.state(), ReasoningBudgetState::Idle);
        // Counting from prefill with budget 0 promotes to Forcing.
        let s =
            ReasoningBudgetSampler::new_from_prefill(None, &start, &end, vec![7], 0, &[100, 101]);
        assert_eq!(s.state(), ReasoningBudgetState::Forcing);
        assert_eq!(s.forced_token(), Some(7));
    }

    #[test]
    fn reset_returns_to_idle_with_the_budget_restored() {
        let mut s = sampler(&[100], &[101], &[102], 3, ReasoningBudgetState::Idle);
        s.accept(100);
        s.accept(50);
        s.reset();
        assert_eq!(s.state(), ReasoningBudgetState::Idle);
        s.accept(100);
        assert_eq!(s.state(), ReasoningBudgetState::Counting);
        s.accept(101);
        assert_eq!(s.state(), ReasoningBudgetState::Done);
    }
}
