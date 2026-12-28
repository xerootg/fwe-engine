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

/// Advances a token-sequence matcher by one token, resynchronising on a prefix restart
/// and returning `true` when the full sequence completed and re-armed.
fn advance_matcher(tokens: &[u32], pos: &mut usize, token: u32) -> bool {
    if tokens.is_empty() {
        return false;
    }
    if token == tokens[*pos] {
        *pos += 1;
        if *pos >= tokens.len() {
            *pos = 0;
            return true;
        }
    } else {
        *pos = 0;
        if token == tokens[0] {
            *pos = 1;
        }
    }
    false
}

/// Scalar state registers of [`ReasoningBudgetSampler`], kept separate from its
/// immutable token slices so [`ReasoningBudgetCursor`] can simulate draft sequences on
/// the stack without allocating.
#[derive(Debug, Clone, Copy)]
struct BudgetRegisters {
    remaining: i32,
    state: ReasoningBudgetState,
    start_pos: usize,
    end_pos: usize,
    force_pos: usize,
}

/// Stack-allocated simulation cursor over an immutable [`ReasoningBudgetSampler`].
#[derive(Debug, Clone, Copy)]
pub struct ReasoningBudgetCursor<'a> {
    sampler: &'a ReasoningBudgetSampler,
    regs: BudgetRegisters,
}

impl ReasoningBudgetCursor<'_> {
    /// Whether the simulated budget state is suppressing an active reasoning block.
    #[must_use]
    pub fn is_active(&self) -> bool {
        ReasoningBudgetSampler::state_is_active(self.regs.state)
    }

    /// Advances the simulated state by one token without mutating the underlying sampler.
    pub fn accept(&mut self, token: u32) {
        self.sampler.step_registers(&mut self.regs, token);
    }
}

/// The reasoning budget state machine for one generation.
///
/// Construction decides the initial state (from an explicit state or from the prompt's
/// prefill tokens); every accepted token advances it. While the state is
/// [`ReasoningBudgetState::Forcing`], [`Self::forced_token`] names the one token that may
/// be sampled next.
#[derive(Debug, Clone)]
pub struct ReasoningBudgetSampler {
    /// The vocabulary used for UTF-8 boundary detection; `None` treats every token as
    /// UTF-8 complete, as the reference's `vocab == nullptr` does.
    vocab: Option<Arc<GrammarVocab>>,
    start_tokens: Vec<u32>,
    end_tokens: Vec<u32>,
    forced_tokens: Vec<u32>,
    budget: i32,
    regs: BudgetRegisters,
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
            start_tokens,
            end_tokens,
            forced_tokens,
            budget,
            regs: BudgetRegisters {
                remaining: budget,
                state,
                start_pos: 0,
                end_pos: 0,
                force_pos: 0,
            },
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
        self.regs.state
    }

    /// The token that must be sampled next while forcing, `None` otherwise (and `None`
    /// when the forced sequence ran out, which the state machine already turned into
    /// [`ReasoningBudgetState::Done`]).
    #[must_use]
    pub fn forced_token(&self) -> Option<u32> {
        if self.regs.state == ReasoningBudgetState::Forcing {
            self.forced_tokens.get(self.regs.force_pos).copied()
        } else {
            None
        }
    }

    /// Whether the budget is suppressing an active reasoning block: the states a lazy
    /// grammar defers to (`Idle` and `Done` leave the grammar free to trigger).
    #[must_use]
    pub fn is_active(&self) -> bool {
        Self::state_is_active(self.regs.state)
    }

    const fn state_is_active(state: ReasoningBudgetState) -> bool {
        matches!(
            state,
            ReasoningBudgetState::Counting
                | ReasoningBudgetState::WaitingUtf8
                | ReasoningBudgetState::Forcing
        )
    }

    /// Returns a zero-allocation stack cursor starting at `self`'s current state.
    #[must_use]
    pub fn cursor(&self) -> ReasoningBudgetCursor<'_> {
        ReasoningBudgetCursor {
            sampler: self,
            regs: self.regs,
        }
    }

    /// Conservative safe count (capped at `cap`) of consecutive tokens guaranteed to be
    /// drawn from the current state without [`Self::forced_token`] returning `Some`.
    ///
    /// Returns `0` while in `WaitingUtf8` or `Forcing`, or whenever `start_tokens` is
    /// non-empty and `budget < cap` so a reasoning block reopening mid-batch could
    /// exhaust its budget within `cap` tokens.
    #[must_use]
    pub fn unconstrained_horizon(&self, cap: usize) -> usize {
        let cap_i32 = i32::try_from(cap).unwrap_or(i32::MAX);
        let safe_reopen = self.start_tokens.is_empty() || self.budget >= cap_i32;
        match self.regs.state {
            ReasoningBudgetState::Forcing | ReasoningBudgetState::WaitingUtf8 => 0,
            ReasoningBudgetState::Counting => {
                if !safe_reopen {
                    0
                } else {
                    usize::try_from(self.regs.remaining).unwrap_or(0).min(cap)
                }
            }
            ReasoningBudgetState::Idle | ReasoningBudgetState::Done => {
                if safe_reopen {
                    cap
                } else {
                    0
                }
            }
        }
    }

    /// Advances the state machine by one accepted token.
    pub fn accept(&mut self, token: u32) {
        let mut regs = self.regs;
        self.step_registers(&mut regs, token);
        self.regs = regs;
    }

    fn step_registers(&self, regs: &mut BudgetRegisters, token: u32) {
        match regs.state {
            ReasoningBudgetState::Idle => {
                if advance_matcher(&self.start_tokens, &mut regs.start_pos, token) {
                    regs.remaining = self.budget;
                    regs.state = if regs.remaining <= 0 {
                        self.begin_forcing_regs(regs)
                    } else {
                        ReasoningBudgetState::Counting
                    };
                }
            }
            ReasoningBudgetState::Counting | ReasoningBudgetState::WaitingUtf8 => {
                if advance_matcher(&self.end_tokens, &mut regs.end_pos, token) {
                    regs.state = ReasoningBudgetState::Done;
                } else {
                    let utf8_complete = match &self.vocab {
                        None => true,
                        Some(vocab) => utf8_is_complete(vocab.piece(token)),
                    };
                    if regs.state == ReasoningBudgetState::WaitingUtf8 {
                        if utf8_complete {
                            regs.state = self.begin_forcing_regs(regs);
                        }
                    } else {
                        regs.remaining -= 1;
                        if regs.remaining <= 0 {
                            regs.state = if utf8_complete {
                                self.begin_forcing_regs(regs)
                            } else {
                                regs.end_pos = 0;
                                ReasoningBudgetState::WaitingUtf8
                            };
                        }
                    }
                }
            }
            ReasoningBudgetState::Forcing => {
                regs.force_pos += 1;
                if regs.force_pos >= self.forced_tokens.len() {
                    regs.state = ReasoningBudgetState::Done;
                }
            }
            ReasoningBudgetState::Done => {
                // Re-arm on a new start tag: a response may open several reasoning
                // blocks, and each gets a fresh budget window.
                if advance_matcher(&self.start_tokens, &mut regs.start_pos, token) {
                    regs.remaining = self.budget;
                    regs.end_pos = 0;
                    regs.state = if regs.remaining <= 0 {
                        self.begin_forcing_regs(regs)
                    } else {
                        ReasoningBudgetState::Counting
                    };
                }
            }
        }
    }

    /// Enters the forcing state, or goes straight to `Done` when there is nothing to
    /// force.
    fn begin_forcing_regs(&self, regs: &mut BudgetRegisters) -> ReasoningBudgetState {
        if self.forced_tokens.is_empty() {
            return ReasoningBudgetState::Done;
        }
        regs.force_pos = 0;
        regs.end_pos = 0;
        ReasoningBudgetState::Forcing
    }

    /// Resets to the initial passthrough state.
    pub fn reset(&mut self) {
        self.regs = BudgetRegisters {
            remaining: self.budget,
            state: ReasoningBudgetState::Idle,
            start_pos: 0,
            end_pos: 0,
            force_pos: 0,
        };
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
        s.accept(2); // complete ASCII piece: the per-token UTF-8 check passes, so forcing begins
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

    #[test]
    fn matcher_resyncs_on_overlapping_prefix_and_idle_zero_budget_forces_immediately() {
        // Overlapping start prefix `[100, 100, 101]` against `start = [100, 101]` must
        // resync at the second `100` and activate on `101`.
        expect_window(
            "start matcher prefix resync",
            (
                &[100, 101],
                &[200],
                &[300, 200],
                1,
                ReasoningBudgetState::Idle,
            ),
            &[100, 100, 101, 50, 300, 200],
            (Some(4), Some(5)),
        );
        // Idle start with `budget == 0` transitions directly into `Forcing` on the start tag.
        expect_window(
            "idle zero budget forces right after start tag",
            (&[100], &[101], &[102, 101], 0, ReasoningBudgetState::Idle),
            &[100, 102, 101, 50],
            (Some(1), Some(2)),
        );
    }

    #[test]
    fn entering_waiting_utf8_resets_end_matcher_and_is_active_tracks_all_states()
    -> Result<(), Box<dyn std::error::Error>> {
        // Piece 0 (`[0xE2]`) is incomplete UTF-8 and ALSO the first token of `end = [0, 1]`;
        // piece 1 (`[0x80]`) is ALSO incomplete UTF-8 and the second token of `end`.
        // When `budget = 1` expires on token `0`, entering `WaitingUtf8` resets
        // `end_matcher`, so feeding token `1` next must NOT complete `end` into `Done` —
        // it stays in `WaitingUtf8` until complete ASCII token `2` triggers `Forcing`.
        let vocab = Arc::new(GrammarVocab::new(
            vec![
                b"\xE2".to_vec(), // 0: incomplete UTF-8 lead, end[0]
                b"\x80".to_vec(), // 1: incomplete UTF-8 cont, end[1]
                b"x".to_vec(),    // 2: complete ASCII
                b"<t>".to_vec(),  // 3: start
                b"!".to_vec(),    // 4: forced
            ],
            &[],
        )?);
        let mut s = ReasoningBudgetSampler::new_with_state(
            Some(Arc::clone(&vocab)),
            vec![3],
            vec![0, 1],
            vec![4],
            1,
            ReasoningBudgetState::Idle,
        );
        assert!(!s.is_active(), "Idle is not active");
        assert_eq!(
            s.unconstrained_horizon(8),
            0,
            "small budget blocks speculation"
        );
        s.accept(3);
        assert_eq!(s.state(), ReasoningBudgetState::Counting);
        assert!(s.is_active(), "Counting is active");
        s.accept(0); // remaining -> 0 on incomplete UTF-8; end_matcher must reset
        assert_eq!(s.state(), ReasoningBudgetState::WaitingUtf8);
        assert!(s.is_active(), "WaitingUtf8 is active");
        assert_eq!(s.unconstrained_horizon(8), 0);
        s.accept(1); // would complete `end = [0, 1]` if `end_matcher` had not been reset
        assert_eq!(s.state(), ReasoningBudgetState::WaitingUtf8);
        s.accept(2); // complete ASCII -> Forcing
        assert_eq!(s.state(), ReasoningBudgetState::Forcing);
        assert!(s.is_active(), "Forcing is active");
        assert_eq!(s.unconstrained_horizon(8), 0);
        s.accept(4); // forced token consumed -> Done
        assert_eq!(s.state(), ReasoningBudgetState::Done);
        assert!(!s.is_active(), "Done is not active");

        // Large budget reports exact remaining horizon while Counting and full cap when Idle/Done.
        let mut big = sampler(&[10], &[11], &[12], 100, ReasoningBudgetState::Idle);
        assert_eq!(big.unconstrained_horizon(8), 8);
        big.accept(10);
        assert_eq!(big.unconstrained_horizon(8), 8);
        let mut near = sampler(&[10], &[11], &[12], 100, ReasoningBudgetState::Counting);
        for _ in 0..97 {
            near.accept(50);
        }
        assert_eq!(near.unconstrained_horizon(8), 3);
        Ok(())
    }
}
