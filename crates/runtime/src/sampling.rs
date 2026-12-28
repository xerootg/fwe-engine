//! Deterministic, zero-hot-path-allocation token sampling (greedy, repeat penalty, top-k,
//! nucleus top-p, temperature scaling, and grammar masking) for `Qwen35Runner`.

use fwe_core::ops::MathError;
use fwe_core::splitmix64::SplitMix64;

use crate::grammar::GrammarSampler;
use crate::model::{ModelError, argmax_token};

/// Upper bound on `repeat_penalty` so repeated negative logits remain finite and well-ordered.
pub const MAX_REPEAT_PENALTY: f32 = 100.0;

/// Sampling hyperparameters for a single generation request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = exact deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus cumulative probability cutoff in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-k candidate cap (`0` = disabled, consider full vocabulary).
    pub top_k: usize,
    /// Repetition penalty (`1.0` = disabled, `> 1.0` penalizes recently seen tokens).
    pub repeat_penalty: f32,
    /// Number of trailing history tokens considered by `repeat_penalty`.
    pub repeat_last_n: usize,
    /// Deterministic PRNG seed for stochastic draws.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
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
        if !self.repeat_penalty.is_finite()
            || self.repeat_penalty < 1.0
            || self.repeat_penalty > MAX_REPEAT_PENALTY
        {
            return Err("repeat_penalty must be finite and in [1.0, 100.0]");
        }
        Ok(())
    }

    /// Returns `true` when sampling reduces to pure deterministic argmax (eligible for lossless
    /// multi-token speculative decoding).
    #[must_use]
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature == 0.0 && self.repeat_penalty == 1.0
    }
}

/// Reusable, pre-allocated token sampler with deterministic SplitMix64 PRNG.
#[derive(Debug)]
pub struct TokenSampler {
    rng: SplitMix64,
    candidates: Vec<(u32, f64)>,
    unique_window: Vec<u32>,
}

impl TokenSampler {
    /// Pre-allocates candidate scratch for a vocabulary of `vocab_size` tokens.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            rng: SplitMix64::new(0),
            candidates: Vec::with_capacity(vocab_size),
            unique_window: Vec::with_capacity(64),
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

    /// Populates `self.unique_window` with deduplicated token IDs from the trailing repeat window.
    fn build_unique_window(&mut self, history: &[u32], params: &SamplingParams) {
        self.unique_window.clear();
        if params.repeat_penalty <= 1.0 || params.repeat_last_n == 0 || history.is_empty() {
            return;
        }
        let start = history.len().saturating_sub(params.repeat_last_n);
        self.unique_window.extend_from_slice(&history[start..]);
        self.unique_window.sort_unstable();
        self.unique_window.dedup();
    }

    /// Samples the next token ID from `logits` without mutating `logits` or allocating on the
    /// hot path (once sized to `logits.len()`).
    ///
    /// When `grammar` is `Some`, sampling is rejection-first, as the reference sampler does
    /// it: the token is drawn through the unconstrained path (greedy argmax, or the
    /// repeat-penalty / top-k / top-p / temperature draw), kept as-is when the grammar
    /// allows it, and only otherwise is the whole vocabulary masked with
    /// [`GrammarSampler::apply`] before penalizing and drawing again — including the
    /// pure-greedy path, which is otherwise bypassed. Whichever token is returned, the
    /// grammar has been advanced by it, so the sampler both constrains and accepts. A
    /// grammar error (no viable token, or the chosen token left no live parse) is returned
    /// as [`ModelError::Grammar`].
    pub fn sample(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        grammar: Option<&mut GrammarSampler>,
    ) -> Result<u32, ModelError> {
        if logits.is_empty() {
            return Err(ModelError::EmptyLogits);
        }
        if params.validate().is_err() {
            return Err(ModelError::Math(MathError::NonFiniteValue));
        }

        if grammar.is_none() && params.is_pure_greedy() {
            return argmax_token(logits);
        }
        let Some(grammar) = grammar else {
            return self.draw_from_logits(logits, history, params);
        };

        // Rejection-first draw: the unconstrained candidate usually fits the grammar, so
        // the full-vocabulary mask is paid only on the rare rejected draw.
        let candidate = if params.is_pure_greedy() {
            argmax_token(logits)?
        } else {
            self.draw_from_logits(logits, history, params)?
        };
        if grammar.allows(candidate) {
            grammar.accept(candidate)?;
            return Ok(candidate);
        }

        // Fallback: mask the whole vocabulary, then penalize and draw among the allowed.
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &raw) in logits.iter().enumerate() {
            if !raw.is_finite() {
                return Err(ModelError::Math(MathError::NonFiniteValue));
            }
            let tok_id = u32::try_from(idx).map_err(|_| ModelError::CapacityOverflow)?;
            self.candidates.push((tok_id, f64::from(raw)));
        }
        grammar.apply(&mut self.candidates)?;
        let chosen = self.draw_from_candidates(history, params)?;
        grammar.accept(chosen)?;
        Ok(chosen)
    }

    /// Builds the full-vocabulary candidate list from `logits` and draws through the
    /// repeat penalty and the greedy / top-k / top-p / temperature path.
    fn draw_from_logits(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
    ) -> Result<u32, ModelError> {
        // Greedy with repeat penalty: O(V + W log W) via binary search only when needed,
        // or direct candidate fill. Using `candidates` with O(W) patch keeps both greedy and
        // stochastic O(V + W) instead of O(V * W).
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &raw) in logits.iter().enumerate() {
            if !raw.is_finite() {
                return Err(ModelError::Math(MathError::NonFiniteValue));
            }
            let tok_id = u32::try_from(idx).map_err(|_| ModelError::CapacityOverflow)?;
            self.candidates.push((tok_id, f64::from(raw)));
        }
        self.draw_from_candidates(history, params)
    }

    /// Penalizes and draws from `self.candidates` (already built, in ascending token order).
    fn draw_from_candidates(
        &mut self,
        history: &[u32],
        params: &SamplingParams,
    ) -> Result<u32, ModelError> {
        self.build_unique_window(history, params);
        let penalty = f64::from(params.repeat_penalty);
        for &tok_id in &self.unique_window {
            // Candidates stay sorted by token id after masking (masking compacts in
            // order), so the penalized token is one binary search away.
            if let Ok(pos) = self
                .candidates
                .binary_search_by_key(&tok_id, |&(candidate, _)| candidate)
            {
                let entry = &mut self.candidates[pos].1;
                let adjusted = if *entry > 0.0 {
                    *entry / penalty
                } else {
                    *entry * penalty
                };
                if !adjusted.is_finite() {
                    return Err(ModelError::Math(MathError::NonFiniteValue));
                }
                *entry = adjusted;
            }
        }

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
}

#[cfg(test)]
mod tests {
    use super::*;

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
            top_p: 1.0,
            top_k: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 3,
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
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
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
}
