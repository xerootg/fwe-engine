//! Deterministic, zero-hot-path-allocation token sampling (greedy, repeat / frequency /
//! presence penalties, top-k, min-p, nucleus top-p, temperature scaling, logit biases,
//! grammar masking, and reasoning-budget forcing) for `Qwen35Runner`.

use fwe_core::ops::MathError;
use fwe_core::splitmix64::SplitMix64;

use crate::grammar::{GrammarError, GrammarSampler};
use crate::model::{ModelError, argmax_token};
use crate::reasoning_budget::ReasoningBudgetSampler;

/// Upper bound on `repeat_penalty` so repeated negative logits remain finite and well-ordered.
pub const MAX_REPEAT_PENALTY: f32 = 100.0;

/// One per-token logit adjustment: `bias` is a finite additive term, or
/// [`f32::NEG_INFINITY`] to ban the token outright.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitBias {
    pub token_id: u32,
    pub bias: f32,
}

/// Sampling hyperparameters for a single generation request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = exact deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus cumulative probability cutoff in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-k candidate cap (`0` = disabled, consider full vocabulary).
    pub top_k: usize,
    /// Min-probability cutoff: keep candidates with `p_i >= min_p * p_max`
    /// (`0.0` = disabled).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = disabled, `> 1.0` penalizes recently seen tokens).
    pub repeat_penalty: f32,
    /// Number of trailing history tokens considered by the repetition penalties
    /// (`0` = disabled).
    pub repeat_last_n: usize,
    /// Frequency penalty: subtracted once per prior occurrence in the window
    /// (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Presence penalty: subtracted once when the token appears in the window
    /// (`0.0` = disabled).
    pub presence_penalty: f32,
    /// Deterministic PRNG seed for stochastic draws.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 0,
        }
    }
}

impl SamplingParams {
    /// Validates all sampling hyperparameters before inference begins.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and >= 0.0");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("top_p must be finite and in (0.0, 1.0]");
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err("min_p must be finite and in [0.0, 1.0]");
        }
        if !self.repeat_penalty.is_finite()
            || self.repeat_penalty < 1.0
            || self.repeat_penalty > MAX_REPEAT_PENALTY
        {
            return Err("repeat_penalty must be finite and in [1.0, 100.0]");
        }
        if !self.frequency_penalty.is_finite()
            || self.frequency_penalty < -2.0
            || self.frequency_penalty > 2.0
        {
            return Err("frequency_penalty must be finite and in [-2.0, 2.0]");
        }
        if !self.presence_penalty.is_finite()
            || self.presence_penalty < -2.0
            || self.presence_penalty > 2.0
        {
            return Err("presence_penalty must be finite and in [-2.0, 2.0]");
        }
        Ok(())
    }

    /// Returns `true` when sampling reduces to pure deterministic argmax (eligible for lossless
    /// multi-token speculative decoding).
    #[must_use]
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature == 0.0
            && self.repeat_penalty == 1.0
            && self.frequency_penalty == 0.0
            && self.presence_penalty == 0.0
    }
}

/// Reusable, pre-allocated token sampler with deterministic SplitMix64 PRNG.
#[derive(Debug)]
pub struct TokenSampler {
    rng: SplitMix64,
    candidates: Vec<(u32, f64)>,
    /// `(token, occurrences)` over the trailing penalty window, ascending by token.
    window_counts: Vec<(u32, u32)>,
    /// Sorted `(token, summed bias)` scratch for the current draw's logit biases.
    bias_scratch: Vec<(u32, f64)>,
}

impl TokenSampler {
    /// Pre-allocates candidate scratch for a vocabulary of `vocab_size` tokens.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            rng: SplitMix64::new(0),
            candidates: Vec::with_capacity(vocab_size),
            window_counts: Vec::with_capacity(64),
            bias_scratch: Vec::new(),
        }
    }

    /// Reseeds the deterministic PRNG for a new request.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = SplitMix64::new(seed);
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.rng.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Samples the next token ID from `logits` without mutating `logits` or allocating on the
    /// hot path (once sized to `logits.len()`).
    pub fn sample(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        grammar: Option<&mut GrammarSampler>,
    ) -> Result<u32, ModelError> {
        self.sample_with_constraints(logits, history, params, &[], None, grammar)
    }

    /// Samples the next token ID under every constraint: logit biases, the repetition
    /// penalties, top-k / min-p / top-p / temperature, a grammar, and a reasoning budget.
    ///
    /// Execution order follows the reference sampler: the reasoning budget's forced token
    /// wins first (returning it, grammar-checked when a grammar applies), then the
    /// pure-greedy fast path, then a rejection-first draw — the unconstrained candidate is
    /// kept when the grammar allows it, and only otherwise is the whole vocabulary masked
    /// with [`GrammarSampler::apply`] before drawing again. A lazy grammar defers to an
    /// active reasoning budget (inside a reasoning block the grammar neither masks nor
    /// accepts), matching `grammar_should_apply`. Whichever token is returned, both the
    /// grammar and the budget have been advanced by it. A grammar error (no viable token,
    /// or the chosen token left no live parse) is returned as [`ModelError::Grammar`].
    pub fn sample_with_constraints(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        logit_bias: &[LogitBias],
        mut reasoning_budget: Option<&mut ReasoningBudgetSampler>,
        mut grammar: Option<&mut GrammarSampler>,
    ) -> Result<u32, ModelError> {
        if logits.is_empty() {
            return Err(ModelError::EmptyLogits);
        }
        if params.validate().is_err() {
            return Err(ModelError::Math(MathError::NonFiniteValue));
        }

        // A lazy grammar applies only while the reasoning budget is idle or done: inside
        // an active reasoning block the budget suppresses the grammar's triggers.
        let apply_grammar = grammar.is_some()
            && !(grammar.as_ref().is_some_and(|g| g.is_lazy())
                && reasoning_budget.as_ref().is_some_and(|rb| rb.is_active()));

        // Budget forcing: the forced token survives alone, ahead of grammar and bias.
        if let Some(forced) = reasoning_budget.as_ref().and_then(|rb| rb.forced_token()) {
            if forced as usize >= logits.len() {
                return Err(ModelError::CapacityOverflow);
            }
            if apply_grammar {
                let grammar = grammar.take().ok_or(ModelError::InternalInvariant)?;
                if !grammar.allows(forced) {
                    return Err(ModelError::Grammar(GrammarError::NoViableToken));
                }
                grammar.accept(forced)?;
            }
            if let Some(rb) = reasoning_budget.take() {
                rb.accept(forced);
            }
            return Ok(forced);
        }

        // Fast path: plain deterministic argmax with nothing to consult.
        if !apply_grammar && params.is_pure_greedy() && logit_bias.is_empty() {
            let tok = argmax_token(logits)?;
            if let Some(rb) = reasoning_budget.take() {
                rb.accept(tok);
            }
            return Ok(tok);
        }

        // Rejection-first draw: the unconstrained candidate usually fits the grammar, so
        // the full-vocabulary mask is paid only on the rare rejected draw.
        if apply_grammar {
            let grammar = grammar.take().ok_or(ModelError::InternalInvariant)?;
            let candidate = self.draw_prepared(logits, history, params, logit_bias)?;
            if grammar.allows(candidate) {
                if let Some(rb) = reasoning_budget.take() {
                    rb.accept(candidate);
                }
                grammar.accept(candidate)?;
                return Ok(candidate);
            }

            // Fallback: mask the whole vocabulary, then penalize and draw among the allowed.
            self.build_candidates(logits, logit_bias)?;
            grammar.apply(&mut self.candidates)?;
            let chosen = self.draw_from_candidates(history, params)?;
            if let Some(rb) = reasoning_budget.take() {
                rb.accept(chosen);
            }
            grammar.accept(chosen)?;
            return Ok(chosen);
        }

        let chosen = self.draw_prepared(logits, history, params, logit_bias)?;
        if let Some(rb) = reasoning_budget.take() {
            rb.accept(chosen);
        }
        Ok(chosen)
    }

    /// Builds the candidate list from `logits` with `logit_bias` applied and draws through
    /// the penalties and the greedy / top-k / min-p / top-p / temperature path.
    fn draw_prepared(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        logit_bias: &[LogitBias],
    ) -> Result<u32, ModelError> {
        self.build_candidates(logits, logit_bias)?;
        self.draw_from_candidates(history, params)
    }

    /// Fills `self.candidates` from `logits` with the logit biases applied: each biased
    /// token's score is its raw logit plus the sum of its finite biases, and a banned
    /// token (a `NEG_INFINITY` bias) is dropped before any penalty math so `-inf` never
    /// reaches a multiplication.
    fn build_candidates(
        &mut self,
        logits: &[f32],
        logit_bias: &[LogitBias],
    ) -> Result<(), ModelError> {
        self.prepare_bias_scratch(logit_bias)?;
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &raw) in logits.iter().enumerate() {
            if !raw.is_finite() {
                return Err(ModelError::Math(MathError::NonFiniteValue));
            }
            let tok_id = u32::try_from(idx).map_err(|_| ModelError::CapacityOverflow)?;
            let mut score = f64::from(raw);
            if !self.bias_scratch.is_empty()
                && let Ok(pos) = self
                    .bias_scratch
                    .binary_search_by_key(&tok_id, |&(tok, _)| tok)
            {
                score += self.bias_scratch[pos].1;
                if score == f64::NEG_INFINITY {
                    continue;
                }
            }
            self.candidates.push((tok_id, score));
        }
        if self.candidates.is_empty() {
            return Err(ModelError::EmptyLogits);
        }
        Ok(())
    }

    /// Sorts and merges `logit_bias` into `self.bias_scratch` (`(token, summed bias)`
    /// ascending by token, a ban summed to `NEG_INFINITY`), rejecting `NaN` and `+inf`.
    fn prepare_bias_scratch(&mut self, logit_bias: &[LogitBias]) -> Result<(), ModelError> {
        self.bias_scratch.clear();
        for lb in logit_bias {
            if !lb.bias.is_finite() && lb.bias != f32::NEG_INFINITY {
                return Err(ModelError::Math(MathError::NonFiniteValue));
            }
            self.bias_scratch.push((lb.token_id, f64::from(lb.bias)));
        }
        if self.bias_scratch.len() > 1 {
            self.bias_scratch.sort_unstable_by_key(|&(tok, _)| tok);
            let mut write = 0usize;
            for read in 1..self.bias_scratch.len() {
                if self.bias_scratch[write].0 == self.bias_scratch[read].0 {
                    self.bias_scratch[write].1 += self.bias_scratch[read].1;
                } else {
                    write += 1;
                    self.bias_scratch[write] = self.bias_scratch[read];
                }
            }
            self.bias_scratch.truncate(write + 1);
        }
        Ok(())
    }

    /// Penalizes and draws from `self.candidates` (already built, in ascending token order).
    fn draw_from_candidates(
        &mut self,
        history: &[u32],
        params: &SamplingParams,
    ) -> Result<u32, ModelError> {
        self.apply_penalties(history, params)?;

        if params.temperature == 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f64::NEG_INFINITY;
            for &(tok_id, val) in &self.candidates {
                if val > best_val {
                    best_val = val;
                    best_id = tok_id;
                }
            }
            return Ok(best_id);
        }

        let cmp_desc =
            |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

        if params.top_k > 0 && params.top_k < self.candidates.len() {
            let k = params.top_k;
            self.candidates.select_nth_unstable_by(k - 1, cmp_desc);
            self.candidates.truncate(k);
            self.candidates.sort_unstable_by(cmp_desc);
        } else {
            // Find max logit first, then prune entries whose scaled exponent underflows past
            // `exp(-30.0) < 1e-13` so full-vocab sorting stays fast when `top_k == 0`.
            let max_logit = self
                .candidates
                .iter()
                .map(|&(_, v)| v)
                .fold(f64::NEG_INFINITY, f64::max);
            let cutoff = max_logit - 30.0 * f64::from(params.temperature);
            self.candidates.retain(|&(_, v)| v >= cutoff);
            self.candidates.sort_unstable_by(cmp_desc);
        }

        let Some(&(first_tok, max_logit)) = self.candidates.first() else {
            return Err(ModelError::EmptyLogits);
        };

        // Min-probability cutoff on the sorted logit scores: keep candidates with
        // `p_i >= min_p * p_max`, i.e. `logit >= max_logit + ln(min_p)` (always keeping
        // the top-1). Computed before the scores become exp weights.
        let min_p_len = if params.min_p > 0.0 {
            let threshold = max_logit + f64::from(params.min_p).ln();
            self.candidates
                .iter()
                .take_while(|&(_, score)| *score >= threshold)
                .count()
                .max(1)
        } else {
            self.candidates.len()
        };

        let inv_temp = 1.0 / f64::from(params.temperature);
        let mut total_weight = 0.0_f64;
        for &mut (_, ref mut score) in &mut self.candidates {
            let w = ((*score - max_logit) * inv_temp).exp();
            *score = w;
            total_weight += w;
        }
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Ok(first_tok);
        }

        // Apply nucleus top-p truncation (always keeping at least the top-1 candidate).
        let mut kept_len = self.candidates.len();
        let mut kept_weight = total_weight;
        if params.top_p < 1.0 {
            let target = total_weight * f64::from(params.top_p);
            let mut acc = 0.0_f64;
            kept_len = 0;
            for &(_, w) in &self.candidates {
                acc += w;
                kept_len += 1;
                if acc >= target {
                    break;
                }
            }
            kept_weight = acc;
        }
        // A tighter min-p cutoff narrows the top-p keep set; the weights need re-summing
        // over the narrowed prefix.
        if min_p_len < kept_len {
            kept_len = min_p_len;
            kept_weight = self.candidates[..kept_len].iter().map(|&(_, w)| w).sum();
            if !kept_weight.is_finite() || kept_weight <= 0.0 {
                return Ok(first_tok);
            }
        }

        let draw = self.next_unit_f64() * kept_weight;
        let mut cum = 0.0_f64;
        let mut chosen = self
            .candidates
            .get(kept_len.saturating_sub(1))
            .map_or(first_tok, |&(tok_id, _)| tok_id);
        for &(tok_id, w) in self.candidates.iter().take(kept_len) {
            cum += w;
            if draw < cum {
                chosen = tok_id;
                break;
            }
        }
        Ok(chosen)
    }

    /// Applies the repetition penalties over the trailing `repeat_last_n` history tokens:
    /// the repeat penalty scales each seen token's logit (dividing positive logits,
    /// multiplying non-positive ones), then the frequency and presence penalties subtract
    /// per occurrence. Candidates stay sorted by token id after grammar masking, so each
    /// penalized token is one binary search away.
    fn apply_penalties(
        &mut self,
        history: &[u32],
        params: &SamplingParams,
    ) -> Result<(), ModelError> {
        if params.repeat_last_n == 0
            || (params.repeat_penalty == 1.0
                && params.frequency_penalty == 0.0
                && params.presence_penalty == 0.0)
        {
            return Ok(());
        }
        let start = history.len().saturating_sub(params.repeat_last_n);
        self.window_counts.clear();
        self.window_counts
            .extend(history[start..].iter().map(|&tok| (tok, 1u32)));
        self.window_counts.sort_unstable_by_key(|&(tok, _)| tok);
        let mut write = 0usize;
        for read in 1..self.window_counts.len() {
            if self.window_counts[write].0 == self.window_counts[read].0 {
                self.window_counts[write].1 += 1;
            } else {
                write += 1;
                self.window_counts[write] = self.window_counts[read];
            }
        }
        self.window_counts.truncate(write + 1);

        let repeat = f64::from(params.repeat_penalty);
        for &(tok_id, count) in &self.window_counts {
            if let Ok(pos) = self
                .candidates
                .binary_search_by_key(&tok_id, |&(candidate, _)| candidate)
            {
                let entry = &mut self.candidates[pos].1;
                let adjusted = if *entry > 0.0 {
                    *entry / repeat
                } else {
                    *entry * repeat
                };
                let adjusted = adjusted
                    - f64::from(count) * f64::from(params.frequency_penalty)
                    - f64::from(params.presence_penalty);
                if !adjusted.is_finite() {
                    return Err(ModelError::Math(MathError::NonFiniteValue));
                }
                *entry = adjusted;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{Grammar, GrammarVocab};
    use crate::reasoning_budget::ReasoningBudgetState;

    /// A multi-byte tool-open piece for trigger tests (never the real dialect's tag:
    /// tests build their own vocabularies).
    const TOOL_TRIGGER_PIECE: &[u8] = "\u{27EE}".as_bytes();

    #[test]
    fn greedy_and_repeat_penalty_select_expected_tokens() -> Result<(), ModelError> {
        let mut sampler = TokenSampler::new(2); // intentionally smaller than logits.len() to test reserve
        let logits = [0.5_f32, 2.0, 1.8, -1.0];
        let greedy = SamplingParams::default();
        assert!(greedy.is_pure_greedy());
        assert_eq!(sampler.sample(&logits, &[1], &greedy, None)?, 1);

        let penalized = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.5,
            repeat_last_n: 4,
            ..SamplingParams::default()
        };
        // Token 1 is penalized: 2.0 / 1.5 = 1.333 < 1.8 -> picks token 2.
        assert_eq!(sampler.sample(&logits, &[1, 1, 1], &penalized, None)?, 2);
        // Outside repeat window -> token 1 still wins.
        assert_eq!(
            sampler.sample(&logits, &[1, 3, 3, 3, 3], &penalized, None)?,
            1
        );
        Ok(())
    }

    #[test]
    fn grammar_masks_greedy_and_stochastic_draws() -> Result<(), ModelError> {
        use crate::grammar::{Grammar, GrammarVocab};

        // Vocab: 0 => "a", 1 => "b", 2 => "c".
        let vocab = std::sync::Arc::new(
            GrammarVocab::new(vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()], &[])
                .map_err(ModelError::Grammar)?,
        );
        let grammar = std::sync::Arc::new(
            Grammar::compile("\nroot ::= \"a\" \"b\"", "root", None)
                .map_err(ModelError::Grammar)?,
        );

        let logits = [0.0_f32, 5.0, 9.0];
        let greedy = SamplingParams::default();
        let mut sampler = TokenSampler::new(logits.len());
        let mut grammar_sampler = GrammarSampler::new(
            std::sync::Arc::clone(&grammar),
            std::sync::Arc::clone(&vocab),
        );
        // Greedy would pick token 2 ("c"); the grammar allows only the "a" prefix.
        assert_eq!(
            sampler.sample(&logits, &[], &greedy, Some(&mut grammar_sampler))?,
            0
        );
        // The grammar advanced by "a": now only "b" is viable, still against greedy's
        // preference for "c".
        assert_eq!(
            sampler.sample(&logits, &[], &greedy, Some(&mut grammar_sampler))?,
            1
        );
        // The grammar completed: only an end-of-generation token would pass, and this
        // vocabulary has none, so masking leaves nothing.
        assert!(matches!(
            sampler.sample(&logits, &[], &greedy, Some(&mut grammar_sampler)),
            Err(ModelError::Grammar(_))
        ));

        // Stochastic draws respect the mask too.
        let hot = SamplingParams {
            temperature: 1.0,
            repeat_last_n: 0,
            seed: 3,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        let mut fresh = GrammarSampler::new(grammar, vocab);
        let tok = sampler.sample(&logits, &[], &hot, Some(&mut fresh))?;
        assert_eq!(
            tok, 0,
            "first step of root ::= \"a\" \"b\" allows only \"a\""
        );
        Ok(())
    }

    #[test]
    fn rejection_first_draw_advances_the_grammar() -> Result<(), ModelError> {
        use crate::grammar::{Grammar, GrammarVocab};

        // Vocab: 0 => "a", 1 => "b", 2 => "c". The unconstrained argmax is token 0
        // (first of the tied maxima) and the grammar allows it, so the fast path draws
        // it — and must still accept it, so the next step is constrained to "b".
        let vocab = std::sync::Arc::new(
            GrammarVocab::new(vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()], &[])
                .map_err(ModelError::Grammar)?,
        );
        let grammar = std::sync::Arc::new(
            Grammar::compile("\nroot ::= \"a\" \"b\"", "root", None)
                .map_err(ModelError::Grammar)?,
        );
        let logits = [9.0_f32, 5.0, 9.0];
        let greedy = SamplingParams::default();
        let mut sampler = TokenSampler::new(logits.len());
        let mut grammar_sampler = GrammarSampler::new(grammar, vocab);
        assert_eq!(
            sampler.sample(&logits, &[], &greedy, Some(&mut grammar_sampler))?,
            0
        );
        // The unconstrained argmax is still token 0, but the grammar now needs "b": the
        // masked fallback must pick it.
        assert_eq!(
            sampler.sample(&logits, &[], &greedy, Some(&mut grammar_sampler))?,
            1
        );
        Ok(())
    }

    #[test]
    fn repeat_penalty_applies_on_the_grammar_masked_fallback() -> Result<(), ModelError> {
        use crate::grammar::{Grammar, GrammarVocab};

        // Vocab: 0 => "a", 1 => "b", 2 => "c"; grammar allows "b" | "c". The
        // unconstrained draw picks "a", so the fallback masks to [b, c] — and there the
        // penalty on the recently drawn "b" must flip the choice to "c". A penalty
        // applied by list position instead of token id would land on "c" and pick "b".
        let vocab = std::sync::Arc::new(
            GrammarVocab::new(vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()], &[])
                .map_err(ModelError::Grammar)?,
        );
        let grammar = std::sync::Arc::new(
            Grammar::compile("\nroot ::= \"b\" | \"c\"", "root", None)
                .map_err(ModelError::Grammar)?,
        );
        let logits = [9.0_f32, 5.0, 4.5];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 4,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        let mut grammar_sampler = GrammarSampler::new(grammar, vocab);
        assert_eq!(
            sampler.sample(&logits, &[1], &params, Some(&mut grammar_sampler))?,
            2
        );
        Ok(())
    }

    #[test]
    fn stochastic_top_k_top_p_is_deterministic_and_respects_support() -> Result<(), ModelError> {
        let logits = [-10.0_f32, 1.0, 1.0, -10.0, 1.0, -10.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.65,
            top_k: 2,
            repeat_last_n: 0,
            seed: 42,
            ..SamplingParams::default()
        };
        let mut s1 = TokenSampler::new(logits.len());
        let mut s2 = TokenSampler::new(logits.len());
        s1.reseed(params.seed);
        s2.reseed(params.seed);

        let mut seen = [false; 6];
        for _ in 0..64 {
            let a = s1.sample(&logits, &[], &params, None)?;
            let b = s2.sample(&logits, &[], &params, None)?;
            assert_eq!(a, b);
            // top_k = 2 with tie-break by token id keeps only tokens 1 and 2.
            assert!(a == 1 || a == 2, "unexpected token {a}");
            seen[a as usize] = true;
        }
        assert!(seen[1] && seen[2]);
        Ok(())
    }

    #[test]
    fn rejects_non_finite_logits_and_invalid_params() {
        let mut sampler = TokenSampler::new(4);
        assert!(matches!(
            sampler.sample(&[1.0, f32::NAN], &[], &SamplingParams::default(), None),
            Err(ModelError::Math(MathError::NonFiniteValue))
        ));
        assert!(
            SamplingParams {
                temperature: -0.1,
                ..SamplingParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingParams {
                top_p: 0.0,
                ..SamplingParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingParams {
                repeat_penalty: 1e38,
                ..SamplingParams::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn min_p_filters_the_tail_but_keeps_the_top() -> Result<(), ModelError> {
        // Logits: token 3 dominates (6.0); tokens 1/2 sit 2.0 below it, tokens 0/4 far below.
        let logits = [-10.0_f32, 4.0, 4.0, 6.0, -10.0];
        // min_p 0.5: threshold = 6.0 + ln(0.5) = 5.31 — only token 3 survives, so every
        // draw returns it.
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.5,
            repeat_last_n: 0,
            seed: 7,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        for _ in 0..32 {
            assert_eq!(sampler.sample(&logits, &[], &params, None)?, 3);
        }

        // min_p 0.1: threshold = 6.0 + ln(0.1) = 3.70 — tokens 1/2 join; token 3 still
        // wins every draw at temperature 1 (weights 1 : 0.135 : 0.135).
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.1,
            repeat_last_n: 0,
            seed: 7,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        for _ in 0..32 {
            let tok = sampler.sample(&logits, &[], &params, None)?;
            assert!(tok == 1 || tok == 2 || tok == 3, "unexpected token {tok}");
        }
        assert_eq!(sampler.sample(&logits, &[], &params, None)?, 3);
        Ok(())
    }

    #[test]
    fn min_p_one_keeps_only_the_top_and_ties() -> Result<(), ModelError> {
        // min_p 1.0: threshold = max + ln(1) = max — only the maxima survive (ties keep
        // their token-id order), so the draw is uniform over {0, 2}.
        let logits = [3.0_f32, -1.0, 3.0];
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 1.0,
            repeat_last_n: 0,
            seed: 11,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        let mut seen = [false; 3];
        for _ in 0..64 {
            let tok = sampler.sample(&logits, &[], &params, None)?;
            assert!(tok == 0 || tok == 2, "unexpected token {tok}");
            seen[tok as usize] = true;
        }
        assert!(seen[0] && seen[2]);
        Ok(())
    }

    #[test]
    fn min_p_clamps_a_looser_top_p() -> Result<(), ModelError> {
        // top_p 1.0 with min_p 0.5: threshold = 5.3 + ln(0.5) = 4.61, so token 0 (4.5)
        // drops and the min-p cutoff alone limits the draw to the top.
        let logits = [4.5_f32, 5.3, -1.0];
        let params = SamplingParams {
            temperature: 2.0,
            min_p: 0.5,
            repeat_last_n: 0,
            seed: 5,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        for _ in 0..32 {
            assert_eq!(sampler.sample(&logits, &[], &params, None)?, 1);
        }
        Ok(())
    }

    #[test]
    fn invalid_min_p_is_rejected() {
        for min_p in [-0.1_f32, 1.01, f32::NAN] {
            assert!(
                SamplingParams {
                    min_p,
                    ..SamplingParams::default()
                }
                .validate()
                .is_err(),
                "min_p {min_p} must be rejected"
            );
        }
        assert!(
            SamplingParams {
                min_p: 1.0,
                ..SamplingParams::default()
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn frequency_and_presence_penalties_shrink_and_grow_choices() -> Result<(), ModelError> {
        let logits = [2.0_f32, 1.0, 0.5];
        // Token 0 seen three times: frequency penalty subtracts 3 * 0.2, presence 0.1 —
        // 2.0 - 0.7 = 1.3 still wins; a count of 3 must bite harder than a count of 1.
        let params = SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.2,
            presence_penalty: 0.1,
            repeat_last_n: 8,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        assert_eq!(sampler.sample(&logits, &[0, 0, 0], &params, None)?, 0);
        // With a stronger frequency penalty the triple occurrence drops token 0 below
        // token 1 (2.0 - 3*0.4 - 0.1 = 0.7 < 1.0).
        let params = SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.4,
            presence_penalty: 0.1,
            repeat_last_n: 8,
            ..SamplingParams::default()
        };
        assert_eq!(sampler.sample(&logits, &[0, 0, 0], &params, None)?, 1);
        // A single occurrence is not enough for the same penalty: 2.0 - 0.4 - 0.1 = 1.5.
        assert_eq!(sampler.sample(&logits, &[0], &params, None)?, 0);

        // Negative penalties encourage repetition: the seen token gains mass.
        let encourage = SamplingParams {
            temperature: 0.0,
            frequency_penalty: -0.5,
            repeat_last_n: 8,
            ..SamplingParams::default()
        };
        // Token 1 seen once: 1.0 + 0.5 = 1.5 < 2.0 — token 0 still wins...
        assert_eq!(sampler.sample(&logits, &[1], &encourage, None)?, 0);
        // ...but a repeat_penalty-like nudge on a closer race flips it.
        let logits2 = [1.4_f32, 1.0, 0.5];
        assert_eq!(sampler.sample(&logits2, &[1], &encourage, None)?, 1);
        Ok(())
    }

    #[test]
    fn repeat_last_n_zero_disables_every_penalty() -> Result<(), ModelError> {
        let logits = [2.0_f32, 1.0];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 100.0,
            frequency_penalty: 2.0,
            presence_penalty: 2.0,
            repeat_last_n: 0,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        assert_eq!(sampler.sample(&logits, &[0, 0, 0], &params, None)?, 0);
        Ok(())
    }

    #[test]
    fn penalties_interact_with_repeat_penalty_on_both_signs() -> Result<(), ModelError> {
        // Positive logit: repeat penalty divides; the frequency penalty then subtracts.
        let logits = [2.0_f32, 1.0];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            frequency_penalty: 0.3,
            repeat_last_n: 4,
            ..SamplingParams::default()
        };
        let mut sampler = TokenSampler::new(logits.len());
        // Token 0 seen once: 2.0 / 2.0 - 0.3 = 0.7 < 1.0 -> token 1.
        assert_eq!(sampler.sample(&logits, &[0], &params, None)?, 1);
        // Negative logit: repeat penalty multiplies (more negative); token 1 seen once:
        // 1.0 stays above -2.0 * 2.0 - 0.3.
        let logits = [2.0_f32, -2.0];
        assert_eq!(sampler.sample(&logits, &[1], &params, None)?, 0);
        // Non-positive seen token: -2.0 * 2.0 - 0.3 = -4.3 still loses to 2.0.
        let logits = [-2.0_f32, -2.5];
        assert_eq!(sampler.sample(&logits, &[1], &params, None)?, 0);
        Ok(())
    }

    #[test]
    fn logit_bias_flips_and_bans() -> Result<(), ModelError> {
        let logits = [2.0_f32, 1.0, 0.0];
        let greedy = SamplingParams::default();
        let mut sampler = TokenSampler::new(logits.len());

        // Positive bias flips the greedy argmax.
        let bias = [LogitBias {
            token_id: 2,
            bias: 5.0,
        }];
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &bias, None, None)?,
            2
        );
        // Negative bias suppresses without banning.
        let bias = [LogitBias {
            token_id: 0,
            bias: -3.0,
        }];
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &bias, None, None)?,
            1
        );
        // A ban on the winner moves the choice, with a repeat penalty active and no
        // non-finite math error.
        let penalized = SamplingParams {
            repeat_penalty: 2.0,
            ..SamplingParams::default()
        };
        let bias = [LogitBias {
            token_id: 0,
            bias: f32::NEG_INFINITY,
        }];
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[0], &penalized, &bias, None, None)?,
            1
        );
        Ok(())
    }

    #[test]
    fn banning_every_candidate_is_a_clean_error() -> Result<(), ModelError> {
        let logits = [2.0_f32, 1.0];
        let banned = [
            LogitBias {
                token_id: 0,
                bias: f32::NEG_INFINITY,
            },
            LogitBias {
                token_id: 1,
                bias: f32::NEG_INFINITY,
            },
        ];
        let mut sampler = TokenSampler::new(logits.len());
        assert!(matches!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &SamplingParams::default(),
                &banned,
                None,
                None
            ),
            Err(ModelError::EmptyLogits)
        ));
        // NaN and +inf biases are rejected at apply time.
        for bad in [f32::NAN, f32::INFINITY] {
            let bias = [LogitBias {
                token_id: 0,
                bias: bad,
            }];
            assert!(matches!(
                sampler.sample_with_constraints(
                    &logits,
                    &[],
                    &SamplingParams::default(),
                    &bias,
                    None,
                    None
                ),
                Err(ModelError::Math(MathError::NonFiniteValue))
            ));
        }
        Ok(())
    }

    #[test]
    fn reasoning_budget_forcing_overrides_everything() -> Result<(), ModelError> {
        let logits = [9.0_f32, 1.0, 5.0];
        let mut rb = ReasoningBudgetSampler::new_with_state(
            None,
            vec![10],
            vec![11],
            vec![2, 1],
            0,
            ReasoningBudgetState::Counting,
        );
        let mut sampler = TokenSampler::new(logits.len());
        let greedy = SamplingParams::default();
        // Forcing picks the forced token over the argmax and advances the budget.
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &[], Some(&mut rb), None)?,
            2
        );
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &[], Some(&mut rb), None)?,
            1
        );
        assert_eq!(rb.state(), ReasoningBudgetState::Done);
        // After Done the draw is unconstrained again.
        assert_eq!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &[], Some(&mut rb), None)?,
            0
        );

        // A forced token outside the logits is a capacity error.
        let mut rb = ReasoningBudgetSampler::new_with_state(
            None,
            vec![],
            vec![],
            vec![7],
            0,
            ReasoningBudgetState::Counting,
        );
        assert!(matches!(
            sampler.sample_with_constraints(&logits, &[], &greedy, &[], Some(&mut rb), None),
            Err(ModelError::CapacityOverflow)
        ));
        Ok(())
    }

    #[test]
    fn a_lazy_grammar_defers_to_an_active_reasoning_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        // Vocab: 0 => "a", 1 => "b", 2 => the tool-open trigger, 3 => "c". The grammar
        // allows only a tool call: the trigger piece then one or more "b"s.
        let vocab = std::sync::Arc::new(GrammarVocab::new(
            vec![
                b"a".to_vec(),
                b"b".to_vec(),
                TOOL_TRIGGER_PIECE.to_vec(),
                b"c".to_vec(),
            ],
            &[],
        )?);
        let grammar = std::sync::Arc::new(
            Grammar::compile("\nroot ::= <[2]> \"b\"+\n", "root", Some(&vocab))
                .map_err(ModelError::Grammar)?,
        );
        let mut lazy = GrammarSampler::new_lazy(grammar, vocab, &[2], &[]);
        assert!(lazy.is_lazy());

        let logits = [5.0_f32, 1.0, 4.0, 0.0];
        let greedy = SamplingParams::default();
        let mut sampler = TokenSampler::new(logits.len());
        // The budget starts mid-reasoning (as a prompt that opened a reasoning block
        // leaves it) with a budget of 1.
        let mut rb = ReasoningBudgetSampler::new_with_state(
            None,
            vec![10],
            vec![11],
            vec![1],
            1,
            ReasoningBudgetState::Counting,
        );

        // Active budget: the lazy grammar applies to nothing, so the draw is the
        // unconstrained argmax (token 0) even though a fired grammar would demand "b".
        assert_eq!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            0
        );
        // The draw consumed the last budget token: the budget now forces its sequence,
        // and the forced token (1) wins over the argmax without consulting the grammar.
        assert_eq!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            1
        );
        assert_eq!(rb.state(), ReasoningBudgetState::Done);

        // Budget done: the lazy grammar is free again. The unconstrained argmax passes
        // (the grammar is still awaiting its trigger, so everything is allowed).
        assert_eq!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            0
        );
        // Now the trigger token wins the unconstrained draw; the grammar fires on it and
        // consumes the tool-open piece.
        let trigger_logits = [0.0_f32, 1.0, 9.0, 0.0];
        assert_eq!(
            sampler.sample_with_constraints(
                &trigger_logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            2
        );
        assert!(!lazy.is_awaiting_trigger());

        // A new reasoning block re-arms the budget (Done re-arms on a start tag): while
        // it is active the fired grammar is suppressed and the unconstrained argmax
        // (token 0, not the grammar's "b") is returned.
        rb.accept(10);
        assert_eq!(rb.state(), ReasoningBudgetState::Counting);
        assert_eq!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            0
        );
        // Budget spent and forced sequence done: the grammar constrains again and the
        // fallback draw picks the only viable "b".
        assert_eq!(
            sampler.sample_with_constraints(
                &logits,
                &[],
                &greedy,
                &[],
                Some(&mut rb),
                Some(&mut lazy)
            )?,
            1
        );
        Ok(())
    }

    #[test]
    fn presence_penalty_duplicate_biases_pure_greedy_and_bounds_are_enforced()
    -> Result<(), ModelError> {
        let mut sampler = TokenSampler::new(4);

        // Presence penalty subtracts once regardless of occurrence count (not multiplied by count).
        let presence_only = SamplingParams {
            temperature: 0.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.0,
            repeat_last_n: 8,
            ..SamplingParams::default()
        };
        assert!(!presence_only.is_pure_greedy());
        // Token 0 seen 3 times: `5.0 - 1.0 = 4.0 > 3.5` (token 0 still wins; `count * 1.0` would drop to 2.0).
        assert_eq!(
            sampler.sample(&[5.0, 3.5], &[0, 0, 0], &presence_only, None)?,
            0
        );
        // And `presence_penalty` bypasses the pure-greedy argmax fast path when it flips the top token.
        assert_eq!(sampler.sample(&[1.5, 2.0], &[1], &presence_only, None)?, 0);

        // Frequency penalty also disables `is_pure_greedy` and scales by occurrence count.
        let freq_only = SamplingParams {
            temperature: 0.0,
            frequency_penalty: 1.0,
            repeat_last_n: 8,
            ..SamplingParams::default()
        };
        assert!(!freq_only.is_pure_greedy());
        assert_eq!(sampler.sample(&[3.5, 5.0], &[1, 1], &freq_only, None)?, 0);

        // Duplicate `LogitBias` entries for the same token sum their offsets instead of overwriting.
        let greedy = SamplingParams::default();
        let summed = [
            LogitBias {
                token_id: 0,
                bias: 1.5,
            },
            LogitBias {
                token_id: 0,
                bias: 1.5,
            },
        ];
        assert_eq!(
            sampler.sample_with_constraints(&[0.0, 2.5], &[], &greedy, &summed, None, None)?,
            0
        );

        // Exact parameter validation bounds on `min_p`, `frequency_penalty`, and `presence_penalty`.
        for bad in [
            SamplingParams {
                min_p: -0.01,
                ..greedy
            },
            SamplingParams {
                min_p: 1.01,
                ..greedy
            },
            SamplingParams {
                frequency_penalty: 2.01,
                ..greedy
            },
            SamplingParams {
                frequency_penalty: -2.01,
                ..greedy
            },
            SamplingParams {
                presence_penalty: 2.01,
                ..greedy
            },
            SamplingParams {
                presence_penalty: -2.01,
                ..greedy
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?} must fail validation");
        }
        Ok(())
    }

    #[test]
    fn lazy_triggers_fire_in_idle_suppress_in_forcing_and_eager_forcing_advances_grammar()
    -> Result<(), Box<dyn std::error::Error>> {
        let vocab = std::sync::Arc::new(GrammarVocab::new(
            vec![
                b"a".to_vec(),               // 0
                b"b".to_vec(),               // 1
                b"c".to_vec(),               // 2
                TOOL_TRIGGER_PIECE.to_vec(), // 3: lazy trigger
            ],
            &[],
        )?);
        let lazy_g = std::sync::Arc::new(Grammar::compile(
            &format!(
                "root ::= \"{}\" \"b\"",
                std::str::from_utf8(TOOL_TRIGGER_PIECE)?
            ),
            "root",
            None,
        )?);
        let greedy = SamplingParams::default();
        let mut sampler = TokenSampler::new(4);

        // 1. While the budget is `Idle`, a lazy grammar IS active (not suppressed): drawing
        //    the trigger token fires the grammar so the next step masks to `"b"`.
        let mut lazy = GrammarSampler::new_lazy(
            std::sync::Arc::clone(&lazy_g),
            std::sync::Arc::clone(&vocab),
            &[3],
            &[],
        );
        let mut idle_rb = ReasoningBudgetSampler::new_with_state(
            Some(std::sync::Arc::clone(&vocab)),
            vec![99],
            vec![98],
            vec![1],
            5,
            ReasoningBudgetState::Idle,
        );
        assert_eq!(
            sampler.sample_with_constraints(
                &[0.0, 0.0, 0.0, 9.0],
                &[],
                &greedy,
                &[],
                Some(&mut idle_rb),
                Some(&mut lazy),
            )?,
            3
        );
        assert!(
            !lazy.is_awaiting_trigger(),
            "Idle budget must not suppress lazy trigger"
        );
        assert_eq!(
            sampler.sample_with_constraints(
                &[9.0, 1.0, 8.0, 0.0],
                &[],
                &greedy,
                &[],
                Some(&mut idle_rb),
                Some(&mut lazy),
            )?,
            1
        );

        // 2. While the budget is `Forcing`, `is_active()` is true, so even if the forced
        //    sequence emits token 3 (the lazy trigger), the lazy grammar stays suppressed!
        let mut lazy_in_forcing = GrammarSampler::new_lazy(
            std::sync::Arc::clone(&lazy_g),
            std::sync::Arc::clone(&vocab),
            &[3],
            &[],
        );
        let mut forcing_rb = ReasoningBudgetSampler::new_with_state(
            Some(std::sync::Arc::clone(&vocab)),
            vec![99],
            vec![98],
            vec![3, 0],
            0,
            ReasoningBudgetState::Counting,
        );
        assert_eq!(forcing_rb.state(), ReasoningBudgetState::Forcing);
        assert_eq!(
            sampler.sample_with_constraints(
                &[9.0, 0.0, 0.0, 0.0],
                &[],
                &greedy,
                &[],
                Some(&mut forcing_rb),
                Some(&mut lazy_in_forcing),
            )?,
            3
        );
        assert!(
            lazy_in_forcing.is_awaiting_trigger(),
            "Forcing state must suppress lazy grammar triggers"
        );

        // 3. With an EAGER grammar (`root ::= "a" "b" "c"`):
        //    - Step 0 (`Counting`, `budget = 1`, logits prefer `"a"`): takes the
        //      rejection-first fast accept AND decrements the budget into `Forcing`.
        //    - Step 1 (`Forcing` token `"b"`): checks `grammar.allows(1)` AND calls
        //      `grammar.accept(1)`, advancing the grammar to `"c"` so step 2 masks `"a"`/`"b"`
        //      and picks `"c"`.
        //    - Forcing a token the eager grammar rejects (`"c"` when `"a"` is required)
        //      returns `ModelError::Grammar(GrammarError::NoViableToken)`.
        let eager_g = std::sync::Arc::new(Grammar::compile(
            "root ::= \"a\" \"b\" \"c\"",
            "root",
            None,
        )?);
        let mut eager = GrammarSampler::new(
            std::sync::Arc::clone(&eager_g),
            std::sync::Arc::clone(&vocab),
        );
        let mut count_rb = ReasoningBudgetSampler::new_with_state(
            Some(std::sync::Arc::clone(&vocab)),
            vec![99],
            vec![98],
            vec![1],
            1,
            ReasoningBudgetState::Counting,
        );
        // Step 0: rejection-first accept of token 0 (`"a"`) must advance `count_rb` to `Forcing`.
        assert_eq!(
            sampler.sample_with_constraints(
                &[9.0, 0.0, 0.0, 0.0],
                &[],
                &greedy,
                &[],
                Some(&mut count_rb),
                Some(&mut eager),
            )?,
            0
        );
        assert_eq!(count_rb.state(), ReasoningBudgetState::Forcing);
        // Step 1: forced token 1 (`"b"`) wins over argmax `"c"` and advances `eager` to `"c"`.
        assert_eq!(
            sampler.sample_with_constraints(
                &[0.0, 0.0, 9.0, 0.0],
                &[],
                &greedy,
                &[],
                Some(&mut count_rb),
                Some(&mut eager),
            )?,
            1
        );
        assert_eq!(count_rb.state(), ReasoningBudgetState::Done);
        // Step 2: `eager` was advanced past `"b"`, so only `"c"` (token 2) is viable now.
        assert_eq!(
            sampler.sample_with_constraints(
                &[9.0, 8.0, 1.0, 0.0],
                &[],
                &greedy,
                &[],
                Some(&mut count_rb),
                Some(&mut eager),
            )?,
            2
        );

        // Incompatible forced token against an eager grammar errors cleanly.
        let mut bad_eager = GrammarSampler::new(eager_g, std::sync::Arc::clone(&vocab));
        let mut bad_rb = ReasoningBudgetSampler::new_with_state(
            Some(vocab),
            vec![99],
            vec![98],
            vec![2], // `"c"` where `"a"` is required
            0,
            ReasoningBudgetState::Counting,
        );
        let res = sampler.sample_with_constraints(
            &[9.0, 0.0, 0.0, 0.0],
            &[],
            &greedy,
            &[],
            Some(&mut bad_rb),
            Some(&mut bad_eager),
        );
        assert_eq!(res, Err(ModelError::Grammar(GrammarError::NoViableToken)));
        Ok(())
    }
}
