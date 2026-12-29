//! Grammar-constrained sampling: a GBNF parser, rule validation, and the pushdown-automaton
//! token masker behind `grammar`-constrained completions.
//!
//! The parser, the left-recursion detection, the partial-UTF-8 stack advancement, and the
//! token masking follow the reference GBNF implementation, with four deliberate
//! differences:
//!
//! 1. a `<piece>` token element resolves by exact vocabulary piece (lowest token id wins on
//!    duplicates), where the reference BPE-tokenizes the text and requires exactly one token;
//! 2. a lazy grammar's `trigger_patterns` are literal byte substrings, matched at the
//!    earliest offset across patterns, where the reference matches regexes and takes the
//!    first matching pattern in list order;
//! 3. a server builds the end-of-generation set from its own stop-token configuration, not
//!    from the model's end-of-generation flags alone (see `fwe serve`'s slot);
//! 4. parser group nesting is bounded at [`MAX_NESTING_DEPTH`], inverted `{m,n}` ranges are
//!    rejected, and left-recursion detection runs iteratively and also rejects
//!    stack-growing cycles through transitively nullable rules so untrusted HTTP grammars
//!    cannot underflow, overflow a worker thread stack, or loop during stack expansion
//!    while still allowing tail repetitions over nullable groups such as `( [x]* )*`.
//!
//! The stack automaton stores `(rule index, element index)` pairs instead of element
//! pointers: rules are immutable once compiled, so indices are stable and no pointer
//! re-binding pass is needed.
//!
//! Layering: this module depends on `fwe-core` only. [`GrammarVocab`] is the grammar's view of
//! a tokenizer's vocabulary — raw byte pieces, end-of-generation flags, and pre-decoded code
//! points — built once by the server at startup and shared through an `Arc`, so no per-step
//! vocabulary work remains.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::sync::Arc;

/// Upper bound on repetition expansion: `S{m,n}` rewrites to generated rules whose count
/// times the enclosing repetition count must stay below this, so a small grammar cannot
/// expand into millions of rules.
pub const MAX_REPETITION_THRESHOLD: u64 = 2000;

/// Upper bound on `(...)` group nesting in a grammar, so a deeply nested grammar cannot
/// overflow the parser's call stack (an overflow aborts the process and every in-flight
/// request with it).
pub const MAX_NESTING_DEPTH: usize = 256;

/// A GBNF element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gretype {
    /// End of a rule definition or of a sequence.
    End,
    /// Alternation separator (`|`).
    Alt,
    /// Reference to another rule; `value` is the rule index.
    RuleRef,
    /// Literal code point.
    Char,
    /// Negated literal code point (`[^c]`).
    CharNot,
    /// Inclusive range upper bound; `value` is the upper code point.
    CharRngUpper,
    /// Alternation inside a character class.
    CharAlt,
    /// Any character (`.`).
    CharAny,
    /// A whole vocabulary token; `value` is the token id.
    Token,
    /// Any vocabulary token except `value`'s.
    TokenNot,
}

/// One grammar element: a `type` and a code point, rule index, or token id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Element {
    pub typ: Gretype,
    pub value: u32,
}

impl Element {
    #[must_use]
    pub const fn end() -> Self {
        Self {
            typ: Gretype::End,
            value: 0,
        }
    }

    #[must_use]
    pub const fn alt() -> Self {
        Self {
            typ: Gretype::Alt,
            value: 0,
        }
    }
}

/// A partially consumed UTF-8 sequence carried across token boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PartialUtf8 {
    /// The code point bits accumulated so far.
    pub value: u32,
    /// Continuation bytes still expected; negative marks an invalid sequence.
    pub n_remain: i32,
}

/// Everything that can go wrong building or driving a grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    /// The grammar text does not parse; the message names the expectation and location.
    Syntax { message: String },
    /// A referenced rule is never defined.
    UndefinedRule { name: String },
    /// A rule can derive itself as a prefix; the automaton would not terminate.
    LeftRecursion { rule: String },
    /// A repetition would expand past [`MAX_REPETITION_THRESHOLD`].
    RepetitionLimit,
    /// The requested root rule is not in the grammar.
    UnknownRoot { root: String },
    /// The grammar text produced no rules.
    EmptyGrammar,
    /// The vocabulary has no tokens.
    EmptyVocab,
    /// A `<token>` element names a piece that is not a single vocabulary token.
    UnknownToken { token: String },
    /// A token id is outside the vocabulary.
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    /// The vocabulary's pre-decoded code-point table exceeds the offset range.
    VocabTooLarge { vocab_size: usize },
    /// Every candidate is masked: the grammar can never advance.
    NoViableToken,
    /// An end-of-generation token arrived with no completed stack.
    EogWithoutCompletion,
    /// A token left no live parse; the grammar and the output diverged.
    StuckAfterAccept { token: u32 },
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { message } => write!(f, "{message}"),
            Self::UndefinedRule { name } if name.is_empty() => write!(f, "undefined rule"),
            Self::UndefinedRule { name } => write!(f, "undefined rule identifier '{name}'"),
            Self::LeftRecursion { rule } => {
                write!(
                    f,
                    "unsupported grammar, left recursion detected for rule '{rule}'"
                )
            }
            Self::RepetitionLimit => write!(
                f,
                "number of rules multiplied by the repetition exceeds the limit ({MAX_REPETITION_THRESHOLD}), \
                 reduce the repetitions or rule complexity"
            ),
            Self::UnknownRoot { root } => write!(f, "grammar does not contain a '{root}' symbol"),
            Self::EmptyGrammar => write!(f, "grammar produced no rules"),
            Self::EmptyVocab => write!(f, "grammar vocabulary has no tokens"),
            Self::UnknownToken { token } => write!(f, "invalid token '{token}'"),
            Self::TokenOutOfRange {
                token_id,
                vocab_size,
            } => {
                write!(f, "token_id {token_id} out of vocab range ({vocab_size})")
            }
            Self::VocabTooLarge { vocab_size } => write!(
                f,
                "vocabulary of {vocab_size} tokens exceeds the pre-decoded code-point \
                 offset range"
            ),
            Self::NoViableToken => {
                write!(f, "grammar allows no token: the constraint cannot advance")
            }
            Self::EogWithoutCompletion => {
                write!(
                    f,
                    "end-of-generation token accepted with an unfinished grammar"
                )
            }
            Self::StuckAfterAccept { token } => {
                write!(f, "no grammar stack left after accepting token {token}")
            }
        }
    }
}

impl std::error::Error for GrammarError {}

/// Decodes the next full code point of `src`, returning it with its UTF-8 byte length.
fn decode_one(src: &[u8]) -> Option<(u32, usize)> {
    let max = src.len().min(4);
    for len in 1..=max {
        if let Ok(s) = std::str::from_utf8(&src[..len])
            && let Some(c) = s.chars().next()
        {
            return Some((u32::from(c), len));
        }
    }
    None
}

/// Appends the code points of `src` to `out`, continuing `partial_start` across a token
/// boundary, and returns the new partial state. `out` gains the code points followed by a
/// terminating `0`, exactly as the reference decoder does.
fn decode_utf8_into(src: &[u8], partial_start: PartialUtf8, out: &mut Vec<u32>) -> PartialUtf8 {
    // The reference iterates a C string, so an embedded NUL terminates the piece.
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    // ASCII fast path: with no carry-in and no embedded NUL, every byte is its own code
    // point and the carry-out is empty — the shape of most vocabulary pieces.
    if partial_start.n_remain == 0 && end == src.len() && src.iter().all(|&b| b < 0x80) {
        match src.last() {
            Some(&last) => {
                out.extend(src.iter().map(|&b| u32::from(b)));
                out.push(0);
                return PartialUtf8 {
                    value: u32::from(last),
                    n_remain: 0,
                };
            }
            None => {
                out.push(0);
                return partial_start;
            }
        }
    }
    let start_len = out.len();
    const LOOKUP: [i32; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4];
    let mut value = partial_start.value;
    let mut n_remain = partial_start.n_remain;
    let mut pos = 0usize;

    // Continue the previous decode, if applicable.
    while pos < end && n_remain > 0 {
        let next_byte = src[pos];
        if next_byte >> 6 != 2 {
            // Invalid continuation: abort the whole sequence.
            out.truncate(start_len);
            out.push(0);
            return PartialUtf8 {
                value: 0,
                n_remain: -1,
            };
        }
        value = (value << 6) + u32::from(next_byte & 0x3F);
        pos += 1;
        n_remain -= 1;
    }
    if partial_start.n_remain > 0 && n_remain == 0 {
        out.push(value);
    }

    // Decode any subsequent sequences, which may end in an incomplete one.
    while pos < end {
        let first_byte = src[pos];
        n_remain = LOOKUP[(first_byte >> 4) as usize] - 1;
        if n_remain < 0 {
            out.truncate(start_len);
            out.push(0);
            return PartialUtf8 { value: 0, n_remain };
        }
        let mask = (1u32 << (7 - n_remain)) - 1;
        value = u32::from(first_byte) & mask;
        pos += 1;
        while pos < end && n_remain > 0 {
            value = (value << 6) + u32::from(src[pos] & 0x3F);
            pos += 1;
            n_remain -= 1;
        }
        if n_remain == 0 {
            out.push(value);
        }
    }
    out.push(0);
    PartialUtf8 { value, n_remain }
}

/// The grammar matcher's view of a vocabulary: every token's raw byte piece, the
/// end-of-generation flags, an exact piece-to-id index for `<token>` elements, and the
/// pre-decoded code points each piece starts with.
///
/// Built once per model at startup and shared through an `Arc`; a sampling step performs no
/// vocabulary construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarVocab {
    pieces: Vec<Vec<u8>>,
    eog: Vec<bool>,
    token_ids: HashMap<Vec<u8>, u32>,
    /// Pre-decoded code points for a decode with no partial-UTF-8 carry (`n_remain == 0`):
    /// every token's run in one flat table, each run terminated by `0`, with the per-token
    /// run offset and the partial state the piece itself leaves. Invariant for the
    /// vocabulary's lifetime, so a masking step with no carry never re-decodes pieces.
    cp_table: Box<[u32]>,
    cp_runs: Box<[(u32, PartialUtf8)]>,
}

impl GrammarVocab {
    /// Builds the vocabulary view from raw token pieces and the end-of-generation token ids.
    /// Duplicate pieces index to their lowest token id.
    pub fn new(pieces: Vec<Vec<u8>>, eog_token_ids: &[u32]) -> Result<Self, GrammarError> {
        if pieces.is_empty() {
            return Err(GrammarError::EmptyVocab);
        }
        let vocab_size = pieces.len();
        let mut token_ids = HashMap::with_capacity(vocab_size);
        for (id, piece) in pieces.iter().enumerate() {
            let Ok(id) = u32::try_from(id) else {
                return Err(GrammarError::TokenOutOfRange {
                    token_id: u32::MAX,
                    vocab_size,
                });
            };
            token_ids.entry(piece.clone()).or_insert(id);
        }
        let mut eog = vec![false; vocab_size];
        for &id in eog_token_ids {
            let idx = id as usize;
            if idx >= vocab_size {
                return Err(GrammarError::TokenOutOfRange {
                    token_id: id,
                    vocab_size,
                });
            }
            eog[idx] = true;
        }
        let mut cp_table = Vec::new();
        let mut cp_runs = Vec::with_capacity(vocab_size);
        for piece in &pieces {
            let start = u32::try_from(cp_table.len())
                .map_err(|_| GrammarError::VocabTooLarge { vocab_size })?;
            let partial = decode_utf8_into(piece, PartialUtf8::default(), &mut cp_table);
            cp_runs.push((start, partial));
        }
        Ok(Self {
            pieces,
            eog,
            token_ids,
            cp_table: cp_table.into(),
            cp_runs: cp_runs.into(),
        })
    }

    /// The pre-decoded run of `token` (offset into [`Self::cp_table`] and the partial state
    /// the piece leaves), or `None` when the id is out of range.
    #[must_use]
    pub fn predecoded_run(&self, token: u32) -> Option<(usize, PartialUtf8)> {
        let (start, partial) = *self.cp_runs.get(token as usize)?;
        Some((start as usize, partial))
    }

    /// Number of tokens in the vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Raw byte piece of `token`; empty when the id is out of range or the piece is unused.
    #[must_use]
    pub fn piece(&self, token: u32) -> &[u8] {
        self.pieces.get(token as usize).map_or(&[], Vec::as_slice)
    }

    /// Whether `token` ends a generation.
    #[must_use]
    pub fn is_eog(&self, token: u32) -> bool {
        self.eog.get(token as usize).copied().unwrap_or(false)
    }

    /// The token whose piece is exactly `piece`, if any.
    #[must_use]
    pub fn token_id(&self, piece: &[u8]) -> Option<u32> {
        self.token_ids.get(piece).copied()
    }
}

/// The result of parsing a grammar: its symbol table and rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedGrammar {
    /// Symbol name to rule index.
    pub symbol_ids: BTreeMap<String, u32>,
    /// Rule index to symbol name.
    pub symbol_names: Vec<String>,
    /// Rules; each ends with a [`Gretype::End`] element.
    pub rules: Vec<Vec<Element>>,
}

struct GrammarParser<'v> {
    symbol_ids: BTreeMap<String, u32>,
    symbol_names: Vec<String>,
    rules: Vec<Vec<Element>>,
    vocab: Option<&'v GrammarVocab>,
    /// Current `(...)` nesting depth, capped at [`MAX_NESTING_DEPTH`].
    nesting_depth: usize,
}

impl<'v> GrammarParser<'v> {
    fn new(vocab: Option<&'v GrammarVocab>) -> Self {
        Self {
            symbol_ids: BTreeMap::new(),
            symbol_names: Vec::new(),
            rules: Vec::new(),
            vocab,
            nesting_depth: 0,
        }
    }

    fn finish(self) -> ParsedGrammar {
        ParsedGrammar {
            symbol_ids: self.symbol_ids,
            symbol_names: self.symbol_names,
            rules: self.rules,
        }
    }

    fn get_symbol_id(&mut self, name: &str) -> u32 {
        let next_id = self.symbol_ids.len() as u32;
        match self.symbol_ids.entry(name.to_owned()) {
            std::collections::btree_map::Entry::Occupied(occupied) => *occupied.get(),
            std::collections::btree_map::Entry::Vacant(vacant) => {
                vacant.insert(next_id);
                self.symbol_names.push(name.to_owned());
                next_id
            }
        }
    }

    fn generate_symbol_id(&mut self, base_name: &str) -> u32 {
        let next_id = self.symbol_ids.len() as u32;
        let name = format!("{base_name}_{next_id}");
        self.symbol_names.push(name.clone());
        self.symbol_ids.insert(name, next_id);
        next_id
    }

    fn add_rule(&mut self, rule_id: u32, rule: Vec<Element>) {
        let idx = rule_id as usize;
        if self.rules.len() <= idx {
            self.rules.resize(idx + 1, Vec::new());
        }
        self.rules[idx] = rule;
    }

    fn parse_alternates(
        &mut self,
        src: &[u8],
        mut pos: usize,
        rule_name: &str,
        rule_id: u32,
        is_nested: bool,
    ) -> Result<usize, GrammarError> {
        let mut rule = Vec::new();
        pos = self.parse_sequence(src, pos, rule_name, &mut rule, is_nested)?;
        while src.get(pos) == Some(&b'|') {
            rule.push(Element::alt());
            pos = parse_space(src, pos + 1, true)?;
            pos = self.parse_sequence(src, pos, rule_name, &mut rule, is_nested)?;
        }
        rule.push(Element::end());
        self.add_rule(rule_id, rule);
        Ok(pos)
    }

    fn parse_sequence(
        &mut self,
        src: &[u8],
        mut pos: usize,
        rule_name: &str,
        rule: &mut Vec<Element>,
        is_nested: bool,
    ) -> Result<usize, GrammarError> {
        let mut last_sym_start = rule.len();
        let mut n_prev_rules: u64 = 1;

        while let Some(&c) = src.get(pos) {
            if c == b'"' {
                // Literal string.
                pos += 1;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while src.get(pos) != Some(&b'"') {
                    let Some(&b) = src.get(pos) else {
                        return Err(GrammarError::Syntax {
                            message: "unexpected end of input".into(),
                        });
                    };
                    let (cpt, len) = parse_char(&src[pos..], b)?;
                    pos += len;
                    rule.push(Element {
                        typ: Gretype::Char,
                        value: cpt,
                    });
                }
                pos = parse_space(src, pos + 1, is_nested)?;
            } else if c == b'[' {
                // Character class(es).
                pos += 1;
                let mut start_type = Gretype::Char;
                if src.get(pos) == Some(&b'^') {
                    pos += 1;
                    start_type = Gretype::CharNot;
                }
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while src.get(pos) != Some(&b']') {
                    let Some(&b) = src.get(pos) else {
                        return Err(GrammarError::Syntax {
                            message: "unexpected end of input".into(),
                        });
                    };
                    let (cpt, len) = parse_char(&src[pos..], b)?;
                    pos += len;
                    let typ = if last_sym_start < rule.len() {
                        Gretype::CharAlt
                    } else {
                        start_type
                    };
                    rule.push(Element { typ, value: cpt });
                    if src.get(pos) == Some(&b'-') && src.get(pos + 1) != Some(&b']') {
                        let Some(&range) = src.get(pos + 1) else {
                            return Err(GrammarError::Syntax {
                                message: "unexpected end of input".into(),
                            });
                        };
                        let (upper, len) = parse_char(&src[pos + 1..], range)?;
                        pos += 1 + len;
                        rule.push(Element {
                            typ: Gretype::CharRngUpper,
                            value: upper,
                        });
                    }
                }
                pos = parse_space(src, pos + 1, is_nested)?;
            } else if c == b'<' || c == b'!' {
                // Vocabulary token, optionally negated.
                let mut typ = Gretype::Token;
                if c == b'!' {
                    typ = Gretype::TokenNot;
                    pos += 1;
                }
                let (token_id, token_end) = self.parse_token(src, pos)?;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(Element {
                    typ,
                    value: token_id,
                });
                pos = parse_space(src, token_end, is_nested)?;
            } else if is_word_char(c) {
                // Rule reference.
                let name_end = parse_name(src, pos)?;
                let name = std::str::from_utf8(&src[pos..name_end])
                    .map_err(|_| GrammarError::Syntax {
                        message: "invalid rule name".into(),
                    })?
                    .to_owned();
                let ref_rule_id = self.get_symbol_id(&name);
                pos = parse_space(src, name_end, is_nested)?;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(Element {
                    typ: Gretype::RuleRef,
                    value: ref_rule_id,
                });
            } else if c == b'(' {
                // Grouping: parse the nested alternates into a synthesized rule. The
                // nesting depth is capped because the parser recurses once per group and
                // a stack overflow would abort the whole process.
                if self.nesting_depth >= MAX_NESTING_DEPTH {
                    return Err(GrammarError::Syntax {
                        message: format!(
                            "grammar nests groups deeper than {MAX_NESTING_DEPTH} levels"
                        ),
                    });
                }
                self.nesting_depth += 1;
                pos = parse_space(src, pos + 1, true)?;
                let n_rules_before = self.symbol_ids.len() as u32;
                let sub_rule_id = self.generate_symbol_id(rule_name);
                pos = self.parse_alternates(src, pos, rule_name, sub_rule_id, true)?;
                self.nesting_depth -= 1;
                n_prev_rules = u64::from(self.symbol_ids.len() as u32 - n_rules_before).max(1);
                last_sym_start = rule.len();
                rule.push(Element {
                    typ: Gretype::RuleRef,
                    value: sub_rule_id,
                });
                if src.get(pos) != Some(&b')') {
                    return Err(GrammarError::Syntax {
                        message: format!("expecting ')' at {}", rest_str(src, pos)),
                    });
                }
                pos = parse_space(src, pos + 1, is_nested)?;
            } else if c == b'.' {
                // Any character.
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(Element {
                    typ: Gretype::CharAny,
                    value: 0,
                });
                pos = parse_space(src, pos + 1, is_nested)?;
            } else if c == b'*' {
                pos = parse_space(src, pos + 1, is_nested)?;
                self.handle_repetitions(
                    src,
                    rule,
                    rule_name,
                    last_sym_start,
                    pos,
                    0,
                    u64::MAX,
                    &mut n_prev_rules,
                )?;
            } else if c == b'+' {
                pos = parse_space(src, pos + 1, is_nested)?;
                self.handle_repetitions(
                    src,
                    rule,
                    rule_name,
                    last_sym_start,
                    pos,
                    1,
                    u64::MAX,
                    &mut n_prev_rules,
                )?;
            } else if c == b'?' {
                pos = parse_space(src, pos + 1, is_nested)?;
                self.handle_repetitions(
                    src,
                    rule,
                    rule_name,
                    last_sym_start,
                    pos,
                    0,
                    1,
                    &mut n_prev_rules,
                )?;
            } else if c == b'{' {
                pos = parse_space(src, pos + 1, is_nested)?;
                let Some(&d) = src.get(pos) else {
                    return Err(GrammarError::Syntax {
                        message: "unexpected end of input".into(),
                    });
                };
                if !is_digit_char(d) {
                    return Err(GrammarError::Syntax {
                        message: format!("expecting an int at {}", rest_str(src, pos)),
                    });
                }
                let int_end = parse_int(src, pos)?;
                let min_times = parse_u64(&src[pos..int_end])?;
                pos = parse_space(src, int_end, is_nested)?;

                let mut max_times = u64::MAX; // default: no max limit
                match src.get(pos) {
                    Some(&b'}') => {
                        max_times = min_times;
                        pos = parse_space(src, pos + 1, is_nested)?;
                    }
                    Some(&b',') => {
                        pos = parse_space(src, pos + 1, is_nested)?;
                        if src.get(pos).is_some_and(|&b| is_digit_char(b)) {
                            let int_end = parse_int(src, pos)?;
                            max_times = parse_u64(&src[pos..int_end])?;
                            pos = parse_space(src, int_end, is_nested)?;
                        }
                        if src.get(pos) != Some(&b'}') {
                            return Err(GrammarError::Syntax {
                                message: format!("expecting '}}' at {}", rest_str(src, pos)),
                            });
                        }
                        pos = parse_space(src, pos + 1, is_nested)?;
                    }
                    _ => {
                        return Err(GrammarError::Syntax {
                            message: format!("expecting ',' at {}", rest_str(src, pos)),
                        });
                    }
                }
                let has_max = max_times != u64::MAX;
                if has_max && max_times < min_times {
                    return Err(GrammarError::Syntax {
                        message: format!(
                            "repetition upper bound {max_times} is below its lower bound \
                             {min_times}"
                        ),
                    });
                }
                if min_times > MAX_REPETITION_THRESHOLD
                    || (has_max && max_times > MAX_REPETITION_THRESHOLD)
                {
                    return Err(GrammarError::RepetitionLimit);
                }
                self.handle_repetitions(
                    src,
                    rule,
                    rule_name,
                    last_sym_start,
                    pos,
                    min_times,
                    max_times,
                    &mut n_prev_rules,
                )?;
            } else {
                break;
            }
        }
        Ok(pos)
    }

    /// Rewrites the preceding item (`last_sym_start..`) for `*`, `+`, `?`, and `{m,n}`:
    /// `S{m,n}` becomes `m` copies of `S` followed by generated recursive rules covering the
    /// optional tail, exactly as the reference rewriter does.
    #[allow(clippy::too_many_arguments)]
    fn handle_repetitions(
        &mut self,
        src: &[u8],
        rule: &mut Vec<Element>,
        rule_name: &str,
        last_sym_start: usize,
        pos: usize,
        min_times: u64,
        max_times: u64,
        n_prev_rules: &mut u64,
    ) -> Result<(), GrammarError> {
        let no_max = max_times == u64::MAX;
        if last_sym_start == rule.len() {
            return Err(GrammarError::Syntax {
                message: format!(
                    "expecting preceding item to */+/?/{{ at {}",
                    rest_str(src, pos)
                ),
            });
        }

        let prev_rule = rule[last_sym_start..].to_vec();
        let total_rules = if !no_max && max_times > 0 {
            max_times
        } else if min_times > 0 {
            min_times
        } else {
            1
        };
        if *n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD {
            return Err(GrammarError::RepetitionLimit);
        }

        if min_times == 0 {
            rule.truncate(last_sym_start);
        } else {
            for _ in 1..min_times {
                rule.extend_from_slice(&prev_rule);
            }
        }

        let mut last_rec_rule_id = 0u32;
        let n_opt = if no_max {
            1
        } else {
            max_times
                .checked_sub(min_times)
                .ok_or_else(|| GrammarError::Syntax {
                    message: "repetition upper bound is below its lower bound".into(),
                })?
        };
        let mut rec_rule = prev_rule.clone();
        for i in 0..n_opt {
            rec_rule.truncate(prev_rule.len());
            let rec_rule_id = self.generate_symbol_id(rule_name);
            if i > 0 || no_max {
                let ref_id = if no_max {
                    rec_rule_id
                } else {
                    last_rec_rule_id
                };
                rec_rule.push(Element {
                    typ: Gretype::RuleRef,
                    value: ref_id,
                });
            }
            rec_rule.push(Element::alt());
            rec_rule.push(Element::end());
            self.add_rule(rec_rule_id, rec_rule.clone());
            last_rec_rule_id = rec_rule_id;
        }
        if n_opt > 0 {
            rule.push(Element {
                typ: Gretype::RuleRef,
                value: last_rec_rule_id,
            });
        }
        *n_prev_rules = n_prev_rules.saturating_mul(total_rules);
        Ok(())
    }

    /// Parses `<[id]>` or `<piece>` (resolved through the exact-piece vocabulary index).
    fn parse_token(&self, src: &[u8], pos: usize) -> Result<(u32, usize), GrammarError> {
        if src.get(pos) != Some(&b'<') {
            return Err(GrammarError::Syntax {
                message: format!("expecting '<' at {}", rest_str(src, pos)),
            });
        }
        let self_open = pos;
        let mut pos = pos + 1;

        // Parse <[id]>.
        if src.get(pos) == Some(&b'[') {
            pos += 1;
            let int_end = parse_int(src, pos)?;
            let token_id = parse_u64(&src[pos..int_end])? as u32;
            pos = int_end;
            if src.get(pos) != Some(&b']') {
                return Err(GrammarError::Syntax {
                    message: format!("expecting ']' at {}", rest_str(src, pos)),
                });
            }
            pos += 1;
            if src.get(pos) != Some(&b'>') {
                return Err(GrammarError::Syntax {
                    message: format!("expecting '>' at {}", rest_str(src, pos)),
                });
            }
            return Ok((token_id, pos + 1));
        }

        let Some(vocab) = self.vocab else {
            return Err(GrammarError::Syntax {
                message: format!("no vocab to parse token at {}", rest_str(src, pos)),
            });
        };

        // Parse <piece> and resolve it to exactly one vocabulary token.
        while src.get(pos).is_some_and(|&b| b != b'>') {
            pos += 1;
        }
        if src.get(pos) != Some(&b'>') {
            return Err(GrammarError::Syntax {
                message: format!("expecting '>' at {}", rest_str(src, pos)),
            });
        }
        // The token text runs from the opening `<` the caller pointed at (pieces may
        // contain `<` themselves, so the text cannot be found by scanning backwards).
        let text = &src[self_open..pos + 1];
        let id = vocab
            .token_id(text)
            .ok_or_else(|| GrammarError::UnknownToken {
                token: String::from_utf8_lossy(text).into_owned(),
            })?;
        Ok((id, pos + 1))
    }

    fn parse_rule(&mut self, src: &[u8], pos: usize) -> Result<usize, GrammarError> {
        let name_end = parse_name(src, pos)?;
        let name = std::str::from_utf8(&src[pos..name_end])
            .map_err(|_| GrammarError::Syntax {
                message: "invalid rule name".into(),
            })?
            .to_owned();
        let mut pos = parse_space(src, name_end, false)?;
        let rule_id = self.get_symbol_id(&name);

        if src.get(pos) != Some(&b':')
            || src.get(pos + 1) != Some(&b':')
            || src.get(pos + 2) != Some(&b'=')
        {
            return Err(GrammarError::Syntax {
                message: format!("expecting ::= at {}", rest_str(src, pos)),
            });
        }
        pos = parse_space(src, pos + 3, true)?;
        pos = self.parse_alternates(src, pos, &name, rule_id, false)?;

        match src.get(pos) {
            Some(&b'\r') => {
                pos += if src.get(pos + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
            }
            Some(&b'\n') => pos += 1,
            Some(_) => {
                return Err(GrammarError::Syntax {
                    message: format!("expecting newline or end at {}", rest_str(src, pos)),
                });
            }
            None => {}
        }
        parse_space(src, pos, true)
    }

    /// Parses the whole grammar, validating that every referenced rule is defined.
    fn parse(&mut self, src: &[u8]) -> Result<(), GrammarError> {
        let mut pos = parse_space(src, 0, true)?;
        while pos < src.len() {
            pos = self.parse_rule(src, pos)?;
        }
        for rule in &self.rules {
            if rule.is_empty() {
                return Err(GrammarError::UndefinedRule {
                    name: String::new(),
                });
            }
            for elem in rule {
                if elem.typ == Gretype::RuleRef
                    && (elem.value as usize >= self.rules.len()
                        || self.rules[elem.value as usize].is_empty())
                {
                    let name = self
                        .symbol_names
                        .get(elem.value as usize)
                        .cloned()
                        .unwrap_or_default();
                    return Err(GrammarError::UndefinedRule { name });
                }
            }
        }
        Ok(())
    }
}

/// The remaining input from `pos`, for error messages.
fn rest_str(src: &[u8], pos: usize) -> String {
    String::from_utf8_lossy(src.get(pos..).unwrap_or(&[])).into_owned()
}

fn is_digit_char(c: u8) -> bool {
    c.is_ascii_digit()
}

fn is_word_char(c: u8) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_uppercase() || c == b'-' || is_digit_char(c)
}

fn parse_u64(digits: &[u8]) -> Result<u64, GrammarError> {
    std::str::from_utf8(digits)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| GrammarError::Syntax {
            message: "integer out of range".into(),
        })
}

fn parse_space(src: &[u8], mut pos: usize, newline_ok: bool) -> Result<usize, GrammarError> {
    while let Some(&c) = src.get(pos) {
        if c == b'#' {
            while src.get(pos).is_some_and(|&b| b != b'\r' && b != b'\n') {
                pos += 1;
            }
        } else if c == b' ' || c == b'\t' || (newline_ok && (c == b'\r' || c == b'\n')) {
            pos += 1;
        } else {
            break;
        }
    }
    Ok(pos)
}

fn parse_name(src: &[u8], pos: usize) -> Result<usize, GrammarError> {
    let mut end = pos;
    while src.get(end).is_some_and(|&b| is_word_char(b)) {
        end += 1;
    }
    if end == pos {
        return Err(GrammarError::Syntax {
            message: format!("expecting name at {}", rest_str(src, pos)),
        });
    }
    Ok(end)
}

fn parse_int(src: &[u8], pos: usize) -> Result<usize, GrammarError> {
    let mut end = pos;
    while src.get(end).is_some_and(|&b| is_digit_char(b)) {
        end += 1;
    }
    if end == pos {
        return Err(GrammarError::Syntax {
            message: format!("expecting integer at {}", rest_str(src, pos)),
        });
    }
    Ok(end)
}

/// Parses one character (escape, hex escape, or raw UTF-8), returning its code point and
/// consumed length.
fn parse_char(src: &[u8], c: u8) -> Result<(u32, usize), GrammarError> {
    if c == b'\\' {
        let Some(&esc) = src.get(1) else {
            return Err(GrammarError::Syntax {
                message: "unknown escape at \\".into(),
            });
        };
        return match esc {
            b'x' => parse_hex(&src[2..], 2),
            b'u' => parse_hex(&src[2..], 4),
            b'U' => parse_hex(&src[2..], 8),
            b't' => Ok((u32::from(b'\t'), 2)),
            b'r' => Ok((u32::from(b'\r'), 2)),
            b'n' => Ok((u32::from(b'\n'), 2)),
            b'\\' | b'"' | b'[' | b']' => Ok((u32::from(esc), 2)),
            _ => Err(GrammarError::Syntax {
                message: format!("unknown escape at \\{}", esc as char),
            }),
        };
    }
    decode_one(src).ok_or_else(|| GrammarError::Syntax {
        message: "unexpected end of input or invalid utf-8".into(),
    })
}

fn parse_hex(src: &[u8], size: usize) -> Result<(u32, usize), GrammarError> {
    let mut value = 0u32;
    let mut i = 0usize;
    while i < size {
        let Some(&c) = src.get(i) else {
            break;
        };
        if c == 0 {
            break;
        }
        let digit = match c {
            b'a'..=b'f' => u32::from(c - b'a' + 10),
            b'A'..=b'F' => u32::from(c - b'A' + 10),
            b'0'..=b'9' => u32::from(c - b'0'),
            _ => break,
        };
        value = (value << 4) + digit;
        i += 1;
    }
    if i != size {
        return Err(GrammarError::Syntax {
            message: format!("expecting {size} hex chars at {}", rest_str(src, i)),
        });
    }
    Ok((value, i))
}

/// Whether the element ends a sequence (end of rule or alternation separator).
fn is_end_of_sequence(elem: &Element) -> bool {
    matches!(elem.typ, Gretype::End | Gretype::Alt)
}

/// The first offset where `needle` appears in `haystack` as a contiguous subslice; an empty
/// needle matches at the start, as the reference's pattern search does.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn is_end_at(rules: &[Box<[Element]>], pos: (u32, u32)) -> bool {
    rules
        .get(pos.0 as usize)
        .and_then(|rule| rule.get(pos.1 as usize))
        .is_some_and(is_end_of_sequence)
}

/// A parse stack: the pending elements as `(rule index, element index)` pairs, innermost last.
type GrammarStack = Vec<(u32, u32)>;

/// A compiled grammar: immutable rules and the root rule index, shareable through an `Arc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    rules: Box<[Box<[Element]>]>,
    root: u32,
}

impl Grammar {
    /// Parses and validates `text`, requiring the `root` rule to exist. `vocab` is needed only
    /// by grammars that reference tokens by piece text (`<piece>`); `<[id]>` works without.
    pub fn compile(
        text: &str,
        root: &str,
        vocab: Option<&GrammarVocab>,
    ) -> Result<Self, GrammarError> {
        let mut parser = GrammarParser::new(vocab);
        parser.parse(text.as_bytes())?;
        let parsed = parser.finish();
        if parsed.rules.is_empty() {
            return Err(GrammarError::EmptyGrammar);
        }
        let root_id = *parsed
            .symbol_ids
            .get(root)
            .ok_or_else(|| GrammarError::UnknownRoot {
                root: root.to_owned(),
            })?;
        let names = parsed.symbol_names.clone();
        let rules: Vec<Box<[Element]>> = parsed.rules.into_iter().map(Into::into).collect();
        let n = rules.len();
        let mut visited = vec![false; n];
        let mut in_progress = vec![false; n];
        let mut may_be_empty = vec![false; n];
        for i in 0..n {
            if visited[i] {
                continue;
            }
            if detect_left_recursion(&rules, i, &mut visited, &mut in_progress, &mut may_be_empty) {
                return Err(GrammarError::LeftRecursion {
                    rule: names.get(i).cloned().unwrap_or_default(),
                });
            }
        }
        if let Some(bad) = detect_stack_growing_left_recursion(&rules) {
            return Err(GrammarError::LeftRecursion {
                rule: names.get(bad).cloned().unwrap_or_default(),
            });
        }
        Ok(Self {
            rules: rules.into(),
            root: root_id,
        })
    }

    /// The root rule index.
    #[must_use]
    pub fn root(&self) -> u32 {
        self.root
    }

    /// The compiled rules; each ends with a [`Gretype::End`] element.
    #[must_use]
    pub fn rules(&self) -> &[Box<[Element]>] {
        &self.rules
    }
}

/// One rule on the left-recursion DFS work-stack: its scan position, whether the next rule
/// reference is still worth descending into, and the reference whose may-be-empty result
/// the resumed scan must consult.
struct LeftRecursionFrame {
    rule_index: usize,
    pos: usize,
    may_be_empty_done: bool,
    recurse_into: bool,
    pending_child: Option<usize>,
}

/// Detects left recursion: a rule that can derive itself as a prefix, directly or through
/// rules that may produce the empty string.
///
/// An explicit work-stack replaces the reference's call recursion, so a rule chain of any
/// length checks without overflowing the call stack (an overflow would abort the process).
fn detect_left_recursion(
    rules: &[Box<[Element]>],
    start: usize,
    visited: &mut [bool],
    in_progress: &mut [bool],
    may_be_empty: &mut [bool],
) -> bool {
    in_progress[start] = true;
    let mut stack: Vec<LeftRecursionFrame> = vec![LeftRecursionFrame {
        rule_index: start,
        pos: 0,
        may_be_empty_done: false,
        recurse_into: true,
        pending_child: None,
    }];
    while let Some(frame) = stack.last_mut() {
        let rule = &rules[frame.rule_index];
        if !frame.may_be_empty_done {
            // First visit: check if the rule might produce the empty string.
            let mut at_rule_start = true;
            for elem in rule.iter() {
                if is_end_of_sequence(elem) {
                    if at_rule_start {
                        may_be_empty[frame.rule_index] = true;
                        break;
                    }
                    at_rule_start = true;
                } else {
                    at_rule_start = false;
                }
            }
            frame.may_be_empty_done = true;
        }
        // Resuming after a completed child: whether that child may be empty decides if
        // the scan keeps descending into rule references.
        if let Some(child) = frame.pending_child.take()
            && !may_be_empty[child]
        {
            frame.recurse_into = false;
        }

        let mut child_to_visit: Option<usize> = None;
        while frame.pos < rule.len() {
            let elem = &rule[frame.pos];
            frame.pos += 1;
            if elem.typ == Gretype::RuleRef && frame.recurse_into {
                let ref_id = elem.value as usize;
                if in_progress[ref_id] {
                    return true;
                }
                if visited[ref_id] {
                    // The finished child's result is already in `may_be_empty`.
                    if !may_be_empty[ref_id] {
                        frame.recurse_into = false;
                    }
                } else {
                    child_to_visit = Some(ref_id);
                    break;
                }
            } else {
                frame.recurse_into = is_end_of_sequence(elem);
            }
        }
        match child_to_visit {
            Some(ref_id) => {
                frame.pending_child = Some(ref_id);
                in_progress[ref_id] = true;
                stack.push(LeftRecursionFrame {
                    rule_index: ref_id,
                    pos: 0,
                    may_be_empty_done: false,
                    recurse_into: true,
                    pending_child: None,
                });
            }
            None => {
                in_progress[frame.rule_index] = false;
                visited[frame.rule_index] = true;
                stack.pop();
            }
        }
    }
    false
}

/// Computes exact transitive nullability across `rules` in linear time: a rule is nullable
/// iff some alternate contains no terminals and every referenced rule in it is nullable.
fn compute_transitive_nullability(rules: &[Box<[Element]>]) -> Vec<bool> {
    let n = rules.len();
    let mut nullable = vec![false; n];
    let mut queue = VecDeque::new();
    let mut alt_target: Vec<usize> = Vec::new();
    let mut alt_remaining: Vec<usize> = Vec::new();
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut refs_in_alt: Vec<usize> = Vec::new();

    for (r, rule) in rules.iter().enumerate() {
        refs_in_alt.clear();
        let mut has_terminal = false;
        for elem in rule.iter() {
            if is_end_of_sequence(elem) {
                if !has_terminal {
                    if refs_in_alt.is_empty() {
                        if !nullable[r] {
                            nullable[r] = true;
                            queue.push_back(r);
                        }
                    } else {
                        let alt_id = alt_target.len();
                        alt_target.push(r);
                        alt_remaining.push(refs_in_alt.len());
                        for &dep in &refs_in_alt {
                            if dep < n {
                                dependents[dep].push(alt_id);
                            }
                        }
                    }
                }
                refs_in_alt.clear();
                has_terminal = false;
                if elem.typ == Gretype::End {
                    break;
                }
            } else if elem.typ == Gretype::RuleRef {
                if !has_terminal {
                    refs_in_alt.push(elem.value as usize);
                }
            } else {
                has_terminal = true;
                refs_in_alt.clear();
            }
        }
    }

    while let Some(u) = queue.pop_front() {
        for &alt_id in &dependents[u] {
            alt_remaining[alt_id] -= 1;
            if alt_remaining[alt_id] == 0 {
                let target = alt_target[alt_id];
                if !nullable[target] {
                    nullable[target] = true;
                    queue.push_back(target);
                }
            }
        }
    }
    nullable
}

/// Detects any left-corner cycle (allowing multi-hop nullable prefixes) that pushes a
/// continuation element onto the parse stack (`!is_end_of_sequence` after a cycle edge).
///
/// The reference `detect_left_recursion` marks `may_be_empty` only for rules with a direct
/// empty alternate so tail-recursive repetitions over nullable groups (`( [x]* )*`) remain
/// valid. A non-tail cycle through multi-hop nullable rules (`root ::= b root "x"` with
/// `b -> c -> ""`) slips past that direct-only check and would grow stacks without bound in
/// [`advance_stack`]; such a cycle exists iff a pushing left-corner edge connects two rules
/// in the same strongly connected component.
fn detect_stack_growing_left_recursion(rules: &[Box<[Element]>]) -> Option<usize> {
    struct SccFrame {
        u: usize,
        edge_idx: usize,
        resumed_child: Option<usize>,
    }

    let n = rules.len();
    if n == 0 {
        return None;
    }
    let nullable = compute_transitive_nullability(rules);
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
    for (u, rule) in rules.iter().enumerate() {
        let mut prefix_nullable = true;
        for (idx, elem) in rule.iter().enumerate() {
            if is_end_of_sequence(elem) {
                prefix_nullable = true;
                if elem.typ == Gretype::End {
                    break;
                }
            } else if elem.typ == Gretype::RuleRef && prefix_nullable {
                let v = elem.value as usize;
                let pushing = !rule.get(idx + 1).is_some_and(is_end_of_sequence);
                if v < n {
                    adj[u].push((v, pushing));
                }
                if v >= n || !nullable[v] {
                    prefix_nullable = false;
                }
            } else {
                prefix_nullable = false;
            }
        }
    }

    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut scc = vec![u32::MAX; n];
    let mut next_index: u32 = 0;
    let mut next_scc: u32 = 0;
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut dfs: Vec<SccFrame> = Vec::new();

    for start in 0..n {
        if index[start] != u32::MAX {
            continue;
        }
        index[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        on_stack[start] = true;
        tarjan_stack.push(start);
        dfs.push(SccFrame {
            u: start,
            edge_idx: 0,
            resumed_child: None,
        });

        while let Some(frame) = dfs.last_mut() {
            if let Some(v) = frame.resumed_child.take() {
                lowlink[frame.u] = lowlink[frame.u].min(lowlink[v]);
            }
            let edges = &adj[frame.u];
            let mut push_child: Option<usize> = None;
            while frame.edge_idx < edges.len() {
                let (v, _) = edges[frame.edge_idx];
                frame.edge_idx += 1;
                if index[v] == u32::MAX {
                    push_child = Some(v);
                    break;
                } else if on_stack[v] {
                    lowlink[frame.u] = lowlink[frame.u].min(index[v]);
                }
            }
            if let Some(v) = push_child {
                frame.resumed_child = Some(v);
                index[v] = next_index;
                lowlink[v] = next_index;
                next_index += 1;
                on_stack[v] = true;
                tarjan_stack.push(v);
                dfs.push(SccFrame {
                    u: v,
                    edge_idx: 0,
                    resumed_child: None,
                });
            } else {
                let u = frame.u;
                dfs.pop();
                if lowlink[u] == index[u] {
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc[w] = next_scc;
                        if w == u {
                            break;
                        }
                    }
                    next_scc += 1;
                }
            }
        }
    }

    for (u, edges) in adj.iter().enumerate() {
        for &(v, pushing) in edges {
            if pushing && scc[u] == scc[v] {
                return Some(u);
            }
        }
    }
    None
}

/// Expands a pushdown stack into every stack that ends at a terminal element, deduplicating
/// through `seen` and appending new stacks to `new_stacks`.
fn advance_stack(
    rules: &[Box<[Element]>],
    stack: GrammarStack,
    new_stacks: &mut Vec<GrammarStack>,
    seen: &mut BTreeSet<GrammarStack>,
) {
    let mut todo = vec![stack];
    while let Some(curr) = todo.pop() {
        if !seen.insert(curr.clone()) {
            continue;
        }
        if curr.is_empty() {
            if !new_stacks.contains(&curr) {
                new_stacks.push(curr);
            }
            continue;
        }
        let (r, e) = curr[curr.len() - 1];
        match rules[r as usize][e as usize].typ {
            Gretype::RuleRef => {
                // The referenced rule id lives in the element's value, not in the
                // containing rule.
                let ref_id = rules[r as usize][e as usize].value;
                let mut sub = (ref_id, 0u32);
                loop {
                    let mut next: GrammarStack = curr[..curr.len() - 1].to_vec();
                    let after = (r, e + 1);
                    if !is_end_at(rules, after) {
                        next.push(after);
                    }
                    if !is_end_at(rules, sub) {
                        next.push(sub);
                    }
                    todo.push(next);
                    while !is_end_at(rules, sub) {
                        sub.1 += 1;
                    }
                    if rules[sub.0 as usize][sub.1 as usize].typ == Gretype::Alt {
                        sub.1 += 1;
                    } else {
                        break;
                    }
                }
            }
            Gretype::Char
            | Gretype::CharNot
            | Gretype::CharAny
            | Gretype::Token
            | Gretype::TokenNot => {
                if !new_stacks.contains(&curr) {
                    new_stacks.push(curr);
                }
            }
            // A stack is never left on END, ALT, CHAR_ALT or CHAR_RNG_UPPER by construction.
            Gretype::End | Gretype::Alt | Gretype::CharAlt | Gretype::CharRngUpper => {}
        }
    }
}

/// Builds the initial stacks: one per alternate of the root rule.
fn initial_stacks(rules: &[Box<[Element]>], root: u32) -> Vec<GrammarStack> {
    let mut stacks = Vec::new();
    let mut seen = BTreeSet::new();
    let mut pos = (root, 0u32);
    loop {
        let mut stack = GrammarStack::new();
        if !is_end_at(rules, pos) {
            stack.push(pos);
        }
        advance_stack(rules, stack, &mut stacks, &mut seen);
        while !is_end_at(rules, pos) {
            pos.1 += 1;
        }
        if rules[pos.0 as usize][pos.1 as usize].typ == Gretype::Alt {
            pos.1 += 1;
        } else {
            break;
        }
    }
    stacks
}

/// Whether `chr` satisfies the char range at `pos`, and the position after the range group.
fn match_char(rules: &[Box<[Element]>], pos: (u32, u32), chr: u32) -> (bool, (u32, u32)) {
    let elems = &rules[pos.0 as usize];
    let mut i = pos.1 as usize;
    let is_positive = matches!(elems[i].typ, Gretype::Char | Gretype::CharAny);
    let mut found = false;
    loop {
        if elems[i + 1].typ == Gretype::CharRngUpper {
            // Inclusive range, e.g. [a-z].
            found = found || (elems[i].value <= chr && chr <= elems[i + 1].value);
            i += 2;
        } else if elems[i].typ == Gretype::CharAny {
            found = true;
            i += 1;
        } else {
            // Exact char match, e.g. [a] or "a".
            found = found || elems[i].value == chr;
            i += 1;
        }
        if elems[i].typ != Gretype::CharAlt {
            break;
        }
    }
    (found == is_positive, (pos.0, i as u32))
}

/// Whether some continuation of a partial UTF-8 sequence could satisfy the char range at `pos`.
fn match_partial_char(rules: &[Box<[Element]>], pos: (u32, u32), partial: PartialUtf8) -> bool {
    let elems = &rules[pos.0 as usize];
    let mut i = pos.1 as usize;
    let is_positive = matches!(elems[i].typ, Gretype::Char | Gretype::CharAny);

    let n_remain = partial.n_remain;
    // Invalid sequence, or a 7-bit char split across 2 bytes (overlong).
    if n_remain < 0 || (n_remain == 1 && partial.value < 2) {
        return false;
    }
    let shift = (n_remain * 6) as u32;
    let mut low = partial.value << shift;
    let high = low | ((1u32 << shift) - 1);
    if low == 0 {
        if n_remain == 2 {
            low = 1 << 11;
        } else if n_remain == 3 {
            low = 1 << 16;
        }
    }

    loop {
        if elems[i + 1].typ == Gretype::CharRngUpper {
            if elems[i].value <= high && low <= elems[i + 1].value {
                return is_positive;
            }
            i += 2;
        } else if elems[i].typ == Gretype::CharAny {
            return true;
        } else {
            if low <= elems[i].value && elems[i].value <= high {
                return is_positive;
            }
            i += 1;
        }
        if elems[i].typ != Gretype::CharAlt {
            break;
        }
    }
    !is_positive
}

/// Whether `token` matches the token element (`<[id]>` or `!<[id]>`).
fn match_token(elem: &Element, token: u32) -> bool {
    match elem.typ {
        Gretype::Token => elem.value == token,
        Gretype::TokenNot => elem.value != token,
        _ => false,
    }
}

/// One candidate under test: where its code points live in the shared decode arena, how far
/// the automaton has consumed them, and the partial UTF-8 state after them.
#[derive(Debug, Clone, Copy)]
struct Cand {
    /// Position in the caller's candidate list.
    index: usize,
    /// Offset of this candidate's code points in the decode arena.
    start: usize,
    /// Code point offset already matched.
    off: usize,
    partial: PartialUtf8,
    id: u32,
}

/// Reusable scratch for one reject fold: every level clears the buffers it needs, so
/// steady-state masking performs no per-candidate allocation.
#[derive(Debug, Default)]
struct RejectScratch {
    /// Candidates that survived the current stack's char match and continue on the
    /// stack tails.
    advanced: Vec<Cand>,
    /// Stack tails the advanced candidates continue on.
    stacks: Vec<GrammarStack>,
    /// Dedup set for [`advance_stack`].
    seen: BTreeSet<GrammarStack>,
    /// The current fold level's rejects.
    rejected: Vec<Cand>,
}

/// Grammar state for one generation: the compiled rules, the live parse stacks, the partial
/// UTF-8 carry, and the lazy-trigger state.
///
/// `apply` masks the candidate list a sampler built; `allows` checks one token cheaply for
/// the rejection-first draw; `accept` advances the state by the sampled token. Scratch
/// buffers are reused across steps, so steady-state sampling performs no per-step allocation
/// beyond arena growth.
#[derive(Debug)]
pub struct GrammarSampler {
    grammar: Arc<Grammar>,
    vocab: Arc<GrammarVocab>,
    stacks: Vec<GrammarStack>,
    partial_utf8: PartialUtf8,
    /// Whether the grammar was built lazy (see [`Self::is_lazy`]).
    lazy: bool,
    awaiting_trigger: bool,
    trigger_tokens: Vec<u32>,
    /// Literal byte patterns a lazy grammar also triggers on; empty with token-only
    /// triggers.
    trigger_patterns: Vec<Vec<u8>>,
    /// Bytes accepted while waiting for a pattern trigger, with the `(token, start, end)`
    /// of every piece in the buffer. Unused with token-only triggers.
    trigger_buffer: Vec<u8>,
    trigger_buffer_positions: Vec<(u32, usize, usize)>,
    /// Code point arena shared by every candidate of the current `apply` call.
    cp_arena: Vec<u32>,
    /// Whether the current `apply` call reads pre-decoded runs from the vocabulary instead
    /// of the arena (the no-carry case).
    from_predecoded: bool,
    candidates: Vec<Cand>,
    rejected: Vec<bool>,
    /// Single-token scratch for [`Self::allows`].
    check_buf: Vec<(u32, f64)>,
    scratch: RejectScratch,
}

impl GrammarSampler {
    /// Builds the sampler for `grammar`, starting from the root rule's alternates.
    #[must_use]
    pub fn new(grammar: Arc<Grammar>, vocab: Arc<GrammarVocab>) -> Self {
        Self::build(grammar, vocab, false, Vec::new(), Vec::new())
    }

    /// Builds a lazy sampler: sampling is unconstrained until one of `trigger_tokens` is
    /// accepted or one of the literal `trigger_patterns` appears in the accepted bytes,
    /// after which the grammar constrains every further token. Bytes accepted before a
    /// pattern trigger are buffered and the tokens overlapping the match are replayed into
    /// the grammar.
    #[must_use]
    pub fn new_lazy(
        grammar: Arc<Grammar>,
        vocab: Arc<GrammarVocab>,
        trigger_tokens: &[u32],
        trigger_patterns: &[Vec<u8>],
    ) -> Self {
        Self::build(
            grammar,
            vocab,
            true,
            trigger_tokens.to_vec(),
            trigger_patterns.to_vec(),
        )
    }

    fn build(
        grammar: Arc<Grammar>,
        vocab: Arc<GrammarVocab>,
        lazy: bool,
        trigger_tokens: Vec<u32>,
        trigger_patterns: Vec<Vec<u8>>,
    ) -> Self {
        let stacks = initial_stacks(grammar.rules(), grammar.root());
        let vocab_size = vocab.vocab_size();
        Self {
            grammar,
            vocab,
            stacks,
            partial_utf8: PartialUtf8::default(),
            lazy,
            awaiting_trigger: lazy,
            trigger_tokens,
            trigger_patterns,
            trigger_buffer: Vec::new(),
            trigger_buffer_positions: Vec::new(),
            cp_arena: Vec::with_capacity(64),
            from_predecoded: false,
            candidates: Vec::with_capacity(vocab_size.min(1024)),
            rejected: Vec::with_capacity(vocab_size.min(1024)),
            check_buf: Vec::with_capacity(4),
            scratch: RejectScratch::default(),
        }
    }

    /// Whether the grammar is still waiting for its lazy trigger.
    #[must_use]
    pub fn is_awaiting_trigger(&self) -> bool {
        self.awaiting_trigger
    }

    /// Whether this sampler was built lazy: a lazy grammar defers to an active reasoning
    /// budget, so its triggers stay suppressed inside a reasoning block.
    #[must_use]
    pub fn is_lazy(&self) -> bool {
        self.lazy
    }

    /// Returns the earliest index in `drafts` whose acceptance would fire this lazy
    /// grammar's trigger (accounting for `reasoning_budget` suppression across `drafts`),
    /// or `None` when the grammar is already active or none of `drafts` triggers it.
    ///
    /// Simulates the budget on the stack through [`ReasoningBudgetSampler::cursor`] and
    /// inspects only the trailing overlap of `trigger_buffer` that can span a boundary
    /// into `drafts`, keeping per-step work independent of prior prose length.
    #[must_use]
    pub fn first_trigger_step(
        &self,
        reasoning_budget: Option<&crate::reasoning_budget::ReasoningBudgetSampler>,
        drafts: &[u32],
    ) -> Option<usize> {
        if !self.awaiting_trigger {
            return None;
        }
        let mut rb = reasoning_budget.map(crate::reasoning_budget::ReasoningBudgetSampler::cursor);
        let tail = if self.trigger_patterns.is_empty() {
            &[][..]
        } else {
            let max_overlap = self
                .trigger_patterns
                .iter()
                .map(|p| p.len().saturating_sub(1))
                .max()
                .unwrap_or(0);
            let tail_start = self.trigger_buffer.len().saturating_sub(max_overlap);
            &self.trigger_buffer[tail_start..]
        };
        let draft_bytes: usize = if self.trigger_patterns.is_empty() {
            0
        } else {
            drafts.iter().map(|&t| self.vocab.piece(t).len()).sum()
        };
        let mut stack_buf = [0u8; 256];
        let mut heap_buf = Vec::new();
        let needed = tail.len().saturating_add(draft_bytes);
        let use_stack = needed <= stack_buf.len();
        let mut len = tail.len();
        if !self.trigger_patterns.is_empty() {
            if use_stack {
                stack_buf[..len].copy_from_slice(tail);
            } else {
                heap_buf.reserve_exact(needed);
                heap_buf.extend_from_slice(tail);
            }
        }
        for (i, &tok) in drafts.iter().enumerate() {
            let apply_grammar = !(self.lazy
                && rb
                    .as_ref()
                    .is_some_and(crate::reasoning_budget::ReasoningBudgetCursor::is_active));
            if let Some(rb) = rb.as_mut() {
                rb.accept(tok);
            }
            if !apply_grammar {
                continue;
            }
            if self.trigger_tokens.contains(&tok) {
                return Some(i);
            }
            if !self.trigger_patterns.is_empty() {
                let piece = self.vocab.piece(tok);
                let window = if use_stack {
                    stack_buf[len..len + piece.len()].copy_from_slice(piece);
                    len += piece.len();
                    &stack_buf[..len]
                } else {
                    heap_buf.extend_from_slice(piece);
                    heap_buf.as_slice()
                };
                if self
                    .trigger_patterns
                    .iter()
                    .any(|pattern| find_subslice(window, pattern).is_some())
                {
                    return Some(i);
                }
            }
        }
        None
    }

    /// Whether `token` is currently viable: `true` while awaiting a lazy trigger, otherwise
    /// the single-token check through [`Self::apply`] — no full-vocabulary scan.
    pub fn allows(&mut self, token: u32) -> bool {
        if self.awaiting_trigger {
            return true;
        }
        let mut buf = std::mem::take(&mut self.check_buf);
        buf.clear();
        buf.push((token, 1.0));
        let allowed = self.apply(&mut buf).is_ok();
        self.check_buf = buf;
        allowed
    }

    /// Masks `candidates` down to the tokens the grammar allows, in place, keeping each
    /// candidate's `(token, weight)` pair. Returns an error when nothing is allowed.
    ///
    /// End-of-generation tokens pass whenever some stack has completed; otherwise they are
    /// masked, as are tokens with empty pieces and tokens the automaton rejects. With no
    /// partial-UTF-8 carry the candidates' code points come from the vocabulary's
    /// pre-decoded table instead of re-decoding every piece.
    pub fn apply(&mut self, candidates: &mut Vec<(u32, f64)>) -> Result<(), GrammarError> {
        if self.awaiting_trigger {
            return Ok(());
        }
        let allow_eog = self.stacks.iter().any(GrammarStack::is_empty);
        self.from_predecoded = self.partial_utf8.n_remain == 0;

        self.cp_arena.clear();
        self.candidates.clear();
        self.rejected.clear();
        self.rejected.resize(candidates.len(), false);

        for (i, (tok, _)) in candidates.iter().enumerate() {
            let tok = *tok;
            if self.vocab.is_eog(tok) {
                self.rejected[i] = !allow_eog;
            } else {
                let piece = self.vocab.piece(tok);
                if piece.is_empty() || piece[0] == 0 {
                    self.rejected[i] = true;
                } else if self.from_predecoded {
                    let Some((start, partial)) = self.vocab.predecoded_run(tok) else {
                        self.rejected[i] = true;
                        continue;
                    };
                    self.candidates.push(Cand {
                        index: i,
                        start,
                        off: 0,
                        partial,
                        id: tok,
                    });
                } else {
                    let start = self.cp_arena.len();
                    let partial = decode_utf8_into(piece, self.partial_utf8, &mut self.cp_arena);
                    self.candidates.push(Cand {
                        index: i,
                        start,
                        off: 0,
                        partial,
                        id: tok,
                    });
                }
            }
        }

        let taken = std::mem::take(&mut self.candidates);
        let mut scratch = std::mem::take(&mut self.scratch);
        let rejects = self.reject_candidates(&self.stacks, taken, &mut scratch);
        self.scratch = scratch;
        for cand in &rejects {
            self.rejected[cand.index] = true;
        }
        self.candidates = rejects;

        let mut keep = 0usize;
        for i in 0..candidates.len() {
            if self.rejected[i] {
                continue;
            }
            candidates[keep] = candidates[i];
            keep += 1;
        }
        candidates.truncate(keep);
        if candidates.is_empty() {
            return Err(GrammarError::NoViableToken);
        }
        Ok(())
    }

    /// Folds `cands` through every stack in `stacks`, keeping only candidates every stack
    /// rejects (the reference folds each stack's rejects into the next stack's check, so a
    /// candidate survives when any stack accepts it).
    fn reject_candidates(
        &self,
        stacks: &[GrammarStack],
        cands: Vec<Cand>,
        scratch: &mut RejectScratch,
    ) -> Vec<Cand> {
        let mut cur = cands;
        for stack in stacks {
            if cur.is_empty() {
                break;
            }
            let mut rejected = std::mem::take(&mut scratch.rejected);
            rejected.clear();
            self.reject_candidates_for_stack(stack, &cur, &mut rejected, scratch);
            // Recycle the drained candidate buffer as the next level's rejects scratch, so
            // the big per-level buffers keep their capacity across levels and steps.
            let drained = std::mem::take(&mut cur);
            cur = rejected;
            scratch.rejected = drained;
        }
        cur
    }

    fn reject_candidates_for_stack(
        &self,
        stack: &[(u32, u32)],
        cands: &[Cand],
        rejects: &mut Vec<Cand>,
        scratch: &mut RejectScratch,
    ) {
        if stack.is_empty() {
            for cand in cands {
                if self.cp(cand, cand.off) != 0 || cand.partial.n_remain != 0 {
                    rejects.push(*cand);
                }
            }
            return;
        }
        let Some(&top) = stack.last() else {
            return;
        };
        let top_elem = self.grammar.rules[top.0 as usize][top.1 as usize];
        if matches!(top_elem.typ, Gretype::Token | Gretype::TokenNot) {
            for cand in cands {
                if self.cp(cand, cand.off) == 0 {
                    // End of code points consumed by char rules: reject iff the token ended
                    // in a partial sequence.
                    if cand.partial.n_remain != 0 {
                        rejects.push(*cand);
                    }
                } else if !match_token(&top_elem, cand.id) {
                    rejects.push(*cand);
                }
            }
            return;
        }

        scratch.advanced.clear();
        scratch.advanced.reserve(cands.len());
        for cand in cands {
            let cp = self.cp(cand, cand.off);
            if cp == 0 {
                if cand.partial.n_remain != 0
                    && !match_partial_char(&self.grammar.rules, top, cand.partial)
                {
                    rejects.push(*cand);
                }
            } else if match_char(&self.grammar.rules, top, cp).0 {
                scratch.advanced.push(Cand {
                    off: cand.off + 1,
                    ..*cand
                });
            } else {
                rejects.push(*cand);
            }
        }

        let (_, after) = match_char(&self.grammar.rules, top, 0);
        let mut stack_after: GrammarStack = stack[..stack.len() - 1].to_vec();
        if !is_end_at(&self.grammar.rules, after) {
            stack_after.push(after);
        }
        scratch.stacks.clear();
        scratch.seen.clear();
        advance_stack(
            &self.grammar.rules,
            stack_after,
            &mut scratch.stacks,
            &mut scratch.seen,
        );
        // The continuation stacks reject the advanced candidates; a rejected candidate's
        // consumed code point is restored (the reference rewinds `code_points` by one).
        let advanced = std::mem::take(&mut scratch.advanced);
        let next_stacks = std::mem::take(&mut scratch.stacks);
        let mut continued_rejects = self.reject_candidates(&next_stacks, advanced, scratch);
        for cand in continued_rejects.drain(..) {
            rejects.push(Cand {
                off: cand.off - 1,
                ..cand
            });
        }
        // The drained reject buffer becomes the next level's advanced scratch, keeping its
        // capacity in play.
        scratch.advanced = continued_rejects;
    }

    /// Code point `off` of `cand` from the current decode source: the vocabulary's
    /// pre-decoded table when the step carries no partial UTF-8, the arena otherwise.
    fn cp(&self, cand: &Cand, off: usize) -> u32 {
        if self.from_predecoded {
            self.vocab.cp_table[cand.start + off]
        } else {
            self.cp_arena[cand.start + off]
        }
    }

    /// Advances the grammar state by `token`'s piece from the vocabulary.
    pub fn accept(&mut self, token: u32) -> Result<(), GrammarError> {
        let vocab = Arc::clone(&self.vocab);
        let piece = vocab.piece(token).to_vec();
        self.accept_piece(token, &piece)
    }

    /// Advances the grammar state by `token` with an explicit piece (the reference's
    /// accept-token entry point, used by tests that feed synthetic pieces).
    pub fn accept_piece(&mut self, token: u32, piece: &[u8]) -> Result<(), GrammarError> {
        if self.awaiting_trigger {
            if self.trigger_tokens.contains(&token) {
                self.awaiting_trigger = false;
                self.trigger_buffer.clear();
                self.trigger_buffer_positions.clear();
                return self.accept_token(token, piece);
            }
            if self.trigger_patterns.is_empty() {
                // Token-only triggers buffer nothing: the pre-trigger tokens are dropped,
                // as the reference drops its buffer on the trigger token.
                return Ok(());
            }
            let start = self.trigger_buffer.len();
            let end = start + piece.len();
            self.trigger_buffer_positions.push((token, start, end));
            self.trigger_buffer.extend_from_slice(piece);
            // The earliest pattern match in the buffer fires the trigger.
            let matched = self
                .trigger_patterns
                .iter()
                .filter_map(|pattern| find_subslice(&self.trigger_buffer, pattern))
                .min();
            let Some(match_start) = matched else {
                return Ok(());
            };
            self.awaiting_trigger = false;
            // Replay the tokens overlapping the match, slicing partial pieces at the
            // match start, then drop the buffer.
            let positions = std::mem::take(&mut self.trigger_buffer_positions);
            let buffer = std::mem::take(&mut self.trigger_buffer);
            for (tok, tok_start, tok_end) in &positions {
                if *tok_end <= match_start {
                    continue;
                }
                let piece_start = (*tok_start).max(match_start);
                let tok_piece = &buffer[piece_start..*tok_end];
                self.accept_token(*tok, tok_piece)?;
            }
            return Ok(());
        }

        if self.vocab.is_eog(token) {
            if self.stacks.iter().any(GrammarStack::is_empty) {
                // The grammar is complete; further end-of-generation tokens keep it complete.
                return Ok(());
            }
            return Err(GrammarError::EogWithoutCompletion);
        }
        self.accept_token(token, piece)
    }

    fn accept_token(&mut self, token: u32, piece: &[u8]) -> Result<(), GrammarError> {
        let mut code_points = Vec::with_capacity(piece.len() + 1);
        let partial = decode_utf8_into(piece, self.partial_utf8, &mut code_points);

        let mut stacks_new: Vec<GrammarStack> = Vec::with_capacity(self.stacks.len());
        for stack in std::mem::take(&mut self.stacks) {
            if stack.is_empty() {
                continue;
            }
            let (r, e) = stack[stack.len() - 1];
            let top_elem = self.grammar.rules[r as usize][e as usize];
            if matches!(top_elem.typ, Gretype::Token | Gretype::TokenNot) {
                if match_token(&top_elem, token) {
                    let mut new_stack: GrammarStack = stack[..stack.len() - 1].to_vec();
                    let after = (r, e + 1);
                    if !is_end_at(&self.grammar.rules, after) {
                        new_stack.push(after);
                    }
                    let mut seen = BTreeSet::new();
                    advance_stack(&self.grammar.rules, new_stack, &mut stacks_new, &mut seen);
                }
            } else {
                let mut current_stacks: Vec<GrammarStack> = vec![stack];
                for &cp in &code_points[..code_points.len() - 1] {
                    let mut next_stacks: Vec<GrammarStack> = Vec::new();
                    for cur in &current_stacks {
                        self.accept_chr(cur, cp, &mut next_stacks);
                    }
                    current_stacks = next_stacks;
                    if current_stacks.is_empty() {
                        break;
                    }
                }
                for surviving in current_stacks {
                    if !stacks_new.contains(&surviving) {
                        stacks_new.push(surviving);
                    }
                }
            }
        }

        self.stacks = stacks_new;
        self.partial_utf8 = partial;
        if self.stacks.is_empty() {
            return Err(GrammarError::StuckAfterAccept { token });
        }
        Ok(())
    }

    /// Advances one stack by one code point, appending every resulting stack.
    fn accept_chr(&self, stack: &[(u32, u32)], chr: u32, new_stacks: &mut Vec<GrammarStack>) {
        let Some(&(r, e)) = stack.last() else {
            return;
        };
        let top = self.grammar.rules[r as usize][e as usize];
        // Ignore if this turns into a token.
        if matches!(top.typ, Gretype::Token | Gretype::TokenNot) {
            return;
        }
        let (matched, after) = match_char(&self.grammar.rules, (r, e), chr);
        if matched {
            let mut new_stack: GrammarStack = stack[..stack.len() - 1].to_vec();
            if !is_end_at(&self.grammar.rules, after) {
                new_stack.push(after);
            }
            let mut seen = BTreeSet::new();
            advance_stack(&self.grammar.rules, new_stack, new_stacks, &mut seen);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile(text: &str) -> Result<Grammar, GrammarError> {
        Grammar::compile(text, "root", None)
    }

    fn elem(typ: Gretype, value: u32) -> Element {
        Element { typ, value }
    }

    fn parse(text: &str) -> Result<ParsedGrammar, GrammarError> {
        let mut parser = GrammarParser::new(None);
        parser.parse(text.as_bytes())?;
        Ok(parser.finish())
    }

    /// Feeds `input` through a fresh sampler, returning whether the whole input matched the
    /// grammar. Token references are encoded as `0xFF` + a big-endian token id and accepted
    /// as synthetic pieces; every other byte run is accepted as one code point per token
    /// (the reference integration test's mock-vocab convention).
    fn match_string(grammar_text: &str, input: &[u8]) -> Result<bool, GrammarError> {
        let grammar = Arc::new(compile(grammar_text)?);
        let vocab = Arc::new(GrammarVocab::new(vec![b" ".to_vec()], &[])?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut offset = 0usize;
        while offset < input.len() {
            let (token, piece, consumed): (u32, Vec<u8>, usize) = if input[offset] == 0xFF {
                if offset + 5 > input.len() {
                    return Err(GrammarError::Syntax {
                        message: "not enough bytes for token id".into(),
                    });
                }
                let id = u32::from_be_bytes([
                    input[offset + 1],
                    input[offset + 2],
                    input[offset + 3],
                    input[offset + 4],
                ]);
                (id, format!("<[{id}]>").into_bytes(), 5)
            } else {
                let (cpt, len) = decode_one(&input[offset..]).ok_or(GrammarError::Syntax {
                    message: "invalid utf-8 in test input".into(),
                })?;
                let mut buf = [0u8; 4];
                let piece = char::from_u32(cpt)
                    .unwrap_or('\u{FFFD}')
                    .encode_utf8(&mut buf)
                    .as_bytes()
                    .to_vec();
                (0, piece, len)
            };
            offset += consumed;
            if sampler.accept_piece(token, &piece).is_err() {
                return Ok(false);
            }
            if sampler.stacks.is_empty() {
                return Ok(false);
            }
        }
        Ok(sampler.stacks.iter().any(GrammarStack::is_empty))
    }

    fn token_bytes(id: u32) -> Vec<u8> {
        let mut out = vec![0xFFu8];
        out.extend_from_slice(&id.to_be_bytes());
        out
    }

    fn concat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    // ---- parser vectors (ported from the reference parser test) ----

    #[test]
    fn parses_a_literal_root() -> Result<(), GrammarError> {
        let parsed = parse("\nroot  ::= \"a\"\n")?;
        assert_eq!(parsed.symbol_ids, BTreeMap::from([("root".into(), 0)]));
        assert_eq!(
            parsed.rules,
            vec![vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::End, 0)
            ]]
        );
        Ok(())
    }

    #[test]
    fn parses_alternates_and_ranges() -> Result<(), GrammarError> {
        let parsed = parse("\nroot  ::= \"a\" | [bdx-z] | [^1-3]\n")?;
        assert_eq!(parsed.symbol_ids, BTreeMap::from([("root".into(), 0)]));
        assert_eq!(
            parsed.rules,
            vec![vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Alt, 0),
                elem(Gretype::Char, b'b' as u32),
                elem(Gretype::CharAlt, b'd' as u32),
                elem(Gretype::CharAlt, b'x' as u32),
                elem(Gretype::CharRngUpper, b'z' as u32),
                elem(Gretype::Alt, 0),
                elem(Gretype::CharNot, b'1' as u32),
                elem(Gretype::CharRngUpper, b'3' as u32),
                elem(Gretype::End, 0),
            ]]
        );
        Ok(())
    }

    #[test]
    fn parses_repetitions_of_rule_refs_and_literals() -> Result<(), GrammarError> {
        let plus_ref = parse("\nroot  ::= a+\na     ::= \"a\"\n")?;
        assert_eq!(
            plus_ref.symbol_ids,
            BTreeMap::from([("a".into(), 1), ("root".into(), 0), ("root_2".into(), 2)])
        );
        assert_eq!(
            plus_ref.rules,
            vec![
                vec![
                    elem(Gretype::RuleRef, 1),
                    elem(Gretype::RuleRef, 2),
                    elem(Gretype::End, 0),
                ],
                vec![elem(Gretype::Char, b'a' as u32), elem(Gretype::End, 0)],
                vec![
                    elem(Gretype::RuleRef, 1),
                    elem(Gretype::RuleRef, 2),
                    elem(Gretype::Alt, 0),
                    elem(Gretype::End, 0),
                ],
            ]
        );

        let plus_lit = parse("\nroot  ::= \"a\"+\n")?;
        assert_eq!(plus_lit.symbol_ids.len(), 2);
        assert_eq!(
            plus_lit.rules[0],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::End, 0),
            ]
        );
        assert_eq!(
            plus_lit.rules[1],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );

        let opt_ref = parse("\nroot  ::= a?\na     ::= \"a\"\n")?;
        assert_eq!(
            opt_ref.rules[0],
            vec![elem(Gretype::RuleRef, 2), elem(Gretype::End, 0)]
        );
        assert_eq!(
            opt_ref.rules[2],
            vec![
                elem(Gretype::RuleRef, 1),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );

        let star_ref = parse("\nroot  ::= a*\na     ::= \"a\"\n")?;
        assert_eq!(
            star_ref.rules[0],
            vec![elem(Gretype::RuleRef, 2), elem(Gretype::End, 0)]
        );
        assert_eq!(
            star_ref.rules[2],
            vec![
                elem(Gretype::RuleRef, 1),
                elem(Gretype::RuleRef, 2),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );

        let star_lit = parse("\nroot  ::= \"a\"*\n")?;
        assert_eq!(star_lit.symbol_ids.len(), 2);
        assert_eq!(
            star_lit.rules[0],
            vec![elem(Gretype::RuleRef, 1), elem(Gretype::End, 0)]
        );
        assert_eq!(
            star_lit.rules[1],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );
        Ok(())
    }

    #[test]
    fn parses_counted_repetitions() -> Result<(), GrammarError> {
        let exact = parse("\nroot  ::= \"a\"{2}\n")?;
        assert_eq!(exact.symbol_ids.len(), 1);
        assert_eq!(
            exact.rules[0],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::End, 0),
            ]
        );

        let min = parse("\nroot  ::= \"a\"{2,}\n")?;
        assert_eq!(
            min.rules[0],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::End, 0),
            ]
        );
        assert_eq!(
            min.rules[1],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );

        let spaced = parse("\nroot  ::= \"a\"{ 4}\n")?;
        assert_eq!(spaced.symbol_ids.len(), 1);
        assert_eq!(
            spaced.rules[0],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::End, 0),
            ]
        );

        let min_max = parse("\nroot  ::= \"a\"{2,4}\n")?;
        assert_eq!(
            min_max.rules[0],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 2),
                elem(Gretype::End, 0),
            ]
        );
        assert_eq!(
            min_max.rules[1],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );
        assert_eq!(
            min_max.rules[2],
            vec![
                elem(Gretype::Char, b'a' as u32),
                elem(Gretype::RuleRef, 1),
                elem(Gretype::Alt, 0),
                elem(Gretype::End, 0),
            ]
        );
        Ok(())
    }

    #[test]
    fn parses_the_calculator_grammar() -> Result<(), GrammarError> {
        let parsed = parse(
            "\nroot  ::= (expr \"=\" term \"\\n\")+\nexpr  ::= term ([-+*/] term)*\nterm  ::= [0-9]+\n",
        )?;
        assert_eq!(
            parsed.symbol_ids,
            BTreeMap::from([
                ("expr".into(), 2),
                ("expr_5".into(), 5),
                ("expr_6".into(), 6),
                ("root".into(), 0),
                ("root_1".into(), 1),
                ("root_4".into(), 4),
                ("term".into(), 3),
                ("term_7".into(), 7),
            ])
        );
        let g = |t: Gretype, v: u32| elem(t, v);
        assert_eq!(
            parsed.rules,
            vec![
                vec![
                    g(Gretype::RuleRef, 1),
                    g(Gretype::RuleRef, 4),
                    g(Gretype::End, 0)
                ],
                vec![
                    g(Gretype::RuleRef, 2),
                    g(Gretype::Char, b'=' as u32),
                    g(Gretype::RuleRef, 3),
                    g(Gretype::Char, b'\n' as u32),
                    g(Gretype::End, 0),
                ],
                vec![
                    g(Gretype::RuleRef, 3),
                    g(Gretype::RuleRef, 6),
                    g(Gretype::End, 0)
                ],
                vec![
                    g(Gretype::Char, b'0' as u32),
                    g(Gretype::CharRngUpper, b'9' as u32),
                    g(Gretype::RuleRef, 7),
                    g(Gretype::End, 0),
                ],
                vec![
                    g(Gretype::RuleRef, 1),
                    g(Gretype::RuleRef, 4),
                    g(Gretype::Alt, 0),
                    g(Gretype::End, 0),
                ],
                vec![
                    g(Gretype::Char, b'-' as u32),
                    g(Gretype::CharAlt, b'+' as u32),
                    g(Gretype::CharAlt, b'*' as u32),
                    g(Gretype::CharAlt, b'/' as u32),
                    g(Gretype::RuleRef, 3),
                    g(Gretype::End, 0),
                ],
                vec![
                    g(Gretype::RuleRef, 5),
                    g(Gretype::RuleRef, 6),
                    g(Gretype::Alt, 0),
                    g(Gretype::End, 0),
                ],
                vec![
                    g(Gretype::Char, b'0' as u32),
                    g(Gretype::CharRngUpper, b'9' as u32),
                    g(Gretype::RuleRef, 7),
                    g(Gretype::Alt, 0),
                    g(Gretype::End, 0),
                ],
            ]
        );
        Ok(())
    }

    #[test]
    fn parses_the_full_expression_grammar() -> Result<(), GrammarError> {
        let parsed = parse(
            "\nroot  ::= (expr \"=\" ws term \"\\n\")+\nexpr  ::= term ([-+*/] term)*\n\
             term  ::= ident | num | \"(\" ws expr \")\" ws\nident ::= [a-z] [a-z0-9_]* ws\n\
             num   ::= [0-9]+ ws\nws    ::= [ \\t\\n]*\n",
        )?;
        assert_eq!(
            parsed.symbol_ids,
            BTreeMap::from([
                ("expr".into(), 2),
                ("expr_6".into(), 6),
                ("expr_7".into(), 7),
                ("ident".into(), 8),
                ("ident_10".into(), 10),
                ("num".into(), 9),
                ("num_11".into(), 11),
                ("root".into(), 0),
                ("root_1".into(), 1),
                ("root_5".into(), 5),
                ("term".into(), 4),
                ("ws".into(), 3),
                ("ws_12".into(), 12),
            ])
        );
        let g = |t: Gretype, v: u32| elem(t, v);
        assert_eq!(
            parsed.rules[0],
            vec![
                g(Gretype::RuleRef, 1),
                g(Gretype::RuleRef, 5),
                g(Gretype::End, 0)
            ]
        );
        assert_eq!(
            parsed.rules[1],
            vec![
                g(Gretype::RuleRef, 2),
                g(Gretype::Char, b'=' as u32),
                g(Gretype::RuleRef, 3),
                g(Gretype::RuleRef, 4),
                g(Gretype::Char, b'\n' as u32),
                g(Gretype::End, 0),
            ]
        );
        assert_eq!(
            parsed.rules[4],
            vec![
                g(Gretype::RuleRef, 8),
                g(Gretype::Alt, 0),
                g(Gretype::RuleRef, 9),
                g(Gretype::Alt, 0),
                g(Gretype::Char, b'(' as u32),
                g(Gretype::RuleRef, 3),
                g(Gretype::RuleRef, 2),
                g(Gretype::Char, b')' as u32),
                g(Gretype::RuleRef, 3),
                g(Gretype::End, 0),
            ]
        );
        assert_eq!(
            parsed.rules[8],
            vec![
                g(Gretype::Char, b'a' as u32),
                g(Gretype::CharRngUpper, b'z' as u32),
                g(Gretype::RuleRef, 10),
                g(Gretype::RuleRef, 3),
                g(Gretype::End, 0),
            ]
        );
        assert_eq!(
            parsed.rules[10],
            vec![
                g(Gretype::Char, b'a' as u32),
                g(Gretype::CharRngUpper, b'z' as u32),
                g(Gretype::CharAlt, b'0' as u32),
                g(Gretype::CharRngUpper, b'9' as u32),
                g(Gretype::CharAlt, b'_' as u32),
                g(Gretype::RuleRef, 10),
                g(Gretype::Alt, 0),
                g(Gretype::End, 0),
            ]
        );
        assert_eq!(
            parsed.rules[12],
            vec![
                g(Gretype::Char, b' ' as u32),
                g(Gretype::CharAlt, b'\t' as u32),
                g(Gretype::CharAlt, b'\n' as u32),
                g(Gretype::RuleRef, 12),
                g(Gretype::Alt, 0),
                g(Gretype::End, 0),
            ]
        );
        Ok(())
    }

    #[test]
    fn parses_token_elements() -> Result<(), GrammarError> {
        let parsed = parse("\nroot  ::= <[1000]> !<[1001]> <[1001]>\n")?;
        assert_eq!(parsed.symbol_ids, BTreeMap::from([("root".into(), 0)]));
        assert_eq!(
            parsed.rules,
            vec![vec![
                elem(Gretype::Token, 1000),
                elem(Gretype::TokenNot, 1001),
                elem(Gretype::Token, 1001),
                elem(Gretype::End, 0),
            ]]
        );
        Ok(())
    }

    #[test]
    fn rejects_malformed_repetitions_and_explosions() {
        for text in [
            "\nroot ::= \"a\"{,}\"\n",
            "\nroot ::= (((((([^x]*){0,99}){0,99}){0,99}){0,99}){0,99}){0,99}\n",
            "\nroot ::= \"a\"{,10}\"\n",
        ] {
            assert!(parse(text).is_err(), "expected failure for {text}");
        }
    }

    // ---- matcher vectors (ported from the reference integration test) ----

    const SIMPLE_GRAMMAR: &str =
        "\nroot ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= number\nnumber ::= [0-9]+";

    #[test]
    fn simple_grammar_matches_arithmetic() -> Result<(), GrammarError> {
        for ok in ["42", "1+2+3+4+5", "123+456"] {
            assert!(
                match_string(SIMPLE_GRAMMAR, ok.as_bytes())?,
                "should match {ok}"
            );
        }
        for bad in ["+", "/ 3", "1+2+3+4+5+", "12a45"] {
            assert!(
                !match_string(SIMPLE_GRAMMAR, bad.as_bytes())?,
                "should reject {bad}"
            );
        }
        Ok(())
    }

    #[test]
    fn simple_grammar_with_tokens_matches_mixed_content() -> Result<(), GrammarError> {
        let g = "\nroot ::= <[10]> content <[11]>\ncontent ::= (!<[11]>)*";
        let t = |id: u32| token_bytes(id);
        let ok = vec![
            concat(&[&t(10), b"hello world", &t(11)]),
            concat(&[
                &t(10),
                b"text with ",
                &t(12),
                b" other tokens ",
                &t(13),
                b" mixed in",
                &t(11),
            ]),
            concat(&[&t(10), &t(11)]),
            concat(&[&t(10), &t(12), &t(13), &t(14), &t(15), &t(11)]),
            concat(&[&t(10), b"a", &t(11)]),
        ];
        for input in &ok {
            assert!(match_string(g, input)?, "should match");
        }
        let bad = vec![
            concat(&[&t(10), b"missing end token"]),
            t(10),
            concat(&[b"missing start token", &t(11)]),
            concat(&[&t(10), &t(11), &t(11)]),
            concat(&[&t(11), b"wrong order", &t(10)]),
        ];
        for input in &bad {
            assert!(!match_string(g, input)?, "should reject");
        }
        Ok(())
    }

    const MEDIUM_GRAMMAR: &str = "\nroot ::= expression\nexpression ::= term ws ((\"+\"|\"-\") ws term)*\n\
        term ::= factor ws ((\"*\"|\"/\") ws factor)*\n\
        factor ::= number | variable | \"(\" expression \")\" | function-call\n\
        number ::= [0-9]+\nvariable ::= [a-zA-Z_][a-zA-Z0-9_]*\n\
        function-call ::= variable ws \"(\" (expression (\",\" ws expression)*)? \")\"\nws ::= [ \\t\\n\\r]?";

    #[test]
    fn medium_grammar_matches_expressions() -> Result<(), GrammarError> {
        for ok in [
            "42",
            "1*2*3*4*5",
            "x",
            "x+10",
            "x1+y2",
            "(a+b)*(c-d)",
            "func()",
            "func(x,y+2)",
            "a*(b+c)-d/e",
            "f(g(x),h(y,z))",
            "x + 10",
            "x1 + y2",
            "(a + b) * (c - d)",
            "func(x, y + 2)",
            "a * (b + c) - d / e",
            "f(g(x), h(y, z))",
            "123+456",
            "123*456*789-123/456+789*123",
        ] {
            assert!(
                match_string(MEDIUM_GRAMMAR, ok.as_bytes())?,
                "should match {ok}"
            );
        }
        for bad in [
            "+",
            "/ 3x",
            "x + + y",
            "a * / b",
            "func(,)",
            "func(x y)",
            "(a + b",
            "x + y)",
            "a + b * (c - d",
            "42 +",
            "x +",
            "x + 10 +",
            "(a + b) * (c - d",
            "func(",
            "func(x, y + 2",
            "a * (b + c) - d /",
            "f(g(x), h(y, z)",
        ] {
            assert!(
                !match_string(MEDIUM_GRAMMAR, bad.as_bytes())?,
                "should reject {bad}"
            );
        }
        Ok(())
    }

    const TOKEN_STRUCTURE_GRAMMAR: &str = "\nroot ::= reasoning+ content tool-call*\n\
        reasoning ::= <[10]> (!<[11]>)* <[11]>\ncontent ::= <[20]> (!<[21]>)* <[21]>\n\
        tool-call ::= <[12]> name <[13]> args <[14]>\nname ::= (!<[13]>)+\nargs ::= (!<[14]>)*";

    #[test]
    fn token_structure_grammar_matches_reasoning_and_tool_calls() -> Result<(), GrammarError> {
        let t = |id: u32| token_bytes(id);
        let ok = vec![
            concat(&[
                &t(10),
                b"I am thinking",
                &t(11),
                &t(20),
                b"hello world!",
                &t(21),
                &t(12),
                b"search",
                &t(13),
                b"query=test",
                &t(14),
            ]),
            concat(&[
                &t(10),
                b"reasoning 1",
                &t(11),
                &t(10),
                b"reasoning 2",
                &t(11),
                &t(20),
                &t(21),
                &t(12),
                b"tool",
                &t(13),
                &t(14),
            ]),
            concat(&[&t(10), &t(11), &t(20), b"content", &t(21)]),
            concat(&[
                &t(10),
                b"think",
                &t(12),
                b" nested",
                &t(11),
                &t(20),
                &t(10),
                b"more content",
                &t(21),
                &t(12),
                b"fn",
                &t(13),
                b"x=1,y=2",
                &t(14),
                &t(12),
                b"fn2",
                &t(13),
                &t(14),
            ]),
            concat(&[
                &t(10),
                b"reasoning",
                &t(11),
                &t(10),
                b"more",
                &t(11),
                &t(10),
                b"even more",
                &t(11),
                &t(20),
                b"text",
                &t(21),
                &t(12),
                b"a",
                &t(13),
                b"b",
                &t(14),
                &t(12),
                b"c",
                &t(13),
                b"d",
                &t(14),
            ]),
        ];
        for input in &ok {
            assert!(
                match_string(TOKEN_STRUCTURE_GRAMMAR, input)?,
                "should match"
            );
        }
        let bad = vec![
            concat(&[&t(20), b"content only", &t(21)]),
            concat(&[&t(10), b"no closing reasoning"]),
            concat(&[&t(10), &t(11), &t(20), b"no closing content"]),
            concat(&[&t(10), &t(11), &t(20), &t(21), &t(12), b"incomplete tool"]),
            concat(&[&t(10), &t(11), &t(11), &t(20), &t(21)]),
        ];
        for input in &bad {
            assert!(
                !match_string(TOKEN_STRUCTURE_GRAMMAR, input)?,
                "should reject"
            );
        }
        Ok(())
    }

    #[test]
    fn dot_and_multibyte_characters_match_as_single_chars() -> Result<(), GrammarError> {
        let g = "\nroot ::= ... \"abc\" ...\n";
        for ok in [
            "abcabcabc",
            "aaaabcccc",
            "\u{1F535}\u{1F7E0}\u{2705}abc\u{274C}\u{1F7E0}\u{1F535}",
        ] {
            assert!(match_string(g, ok.as_bytes())?, "should match {ok}");
        }
        for bad in [
            "aaabcccc",
            "aaaaabcccc",
            "aaaabccc",
            "aaaabccccc",
            "\u{1F535}\u{1F7E0}\u{2705}\u{274C}abc\u{274C}\u{2705}\u{1F7E0}\u{1F535}",
            "\u{1F535}\u{1F7E0}abc\u{1F7E0}\u{1F535}",
        ] {
            assert!(!match_string(g, bad.as_bytes())?, "should reject {bad}");
        }
        Ok(())
    }

    #[test]
    fn quantifiers_match_their_counts() -> Result<(), GrammarError> {
        let star = "\nroot ::= \"a\"*";
        assert!(match_string(star, b"")?);
        assert!(match_string(star, b"a")?);
        assert!(match_string(star, b"aaaaa")?);
        assert!(!match_string(star, b"b")?);
        assert!(!match_string(star, b"aab")?);

        let plus = "\nroot ::= \"a\"+";
        assert!(match_string(plus, b"a")?);
        assert!(!match_string(plus, b"")?);
        assert!(!match_string(plus, b"ba")?);

        let opt = "\nroot ::= \"a\"?";
        assert!(match_string(opt, b"")?);
        assert!(match_string(opt, b"a")?);
        assert!(!match_string(opt, b"aa")?);

        let mixed = "\nroot ::= cons+ vowel* cons? (vowel cons)*\nvowel ::= [aeiouy]\ncons ::= [bcdfghjklmnpqrstvwxyz]\n";
        for ok in ["yes", "no", "noyes", "crwth", "four", "bryyyy"] {
            assert!(match_string(mixed, ok.as_bytes())?, "should match {ok}");
        }
        for bad in ["yess", "yesno", "forty", "catyyy"] {
            assert!(!match_string(mixed, bad.as_bytes())?, "should reject {bad}");
        }
        Ok(())
    }

    #[test]
    fn counted_char_class_repetitions_match() -> Result<(), GrammarError> {
        let exact = "\nroot ::= [ab]{4}\n";
        for ok in ["aaaa", "bbbb", "abab"] {
            assert!(match_string(exact, ok.as_bytes())?);
        }
        for bad in ["a", "b", "aaaaa"] {
            assert!(!match_string(exact, bad.as_bytes())?);
        }

        let min = "\nroot ::= [ab]{4,}\n";
        for ok in ["aaaa", "aaaaab", "bbbb", "ababab"] {
            assert!(match_string(min, ok.as_bytes())?);
        }
        assert!(!match_string(min, b"aba")?);

        let max = "\nroot ::= [ab]{0,4}\n";
        for ok in ["", "a", "aa", "aaa", "aaab"] {
            assert!(match_string(max, ok.as_bytes())?);
        }
        assert!(!match_string(max, b"aaaaa")?);

        let hex = "\nroot ::= (\"0x\" [A-F0-9]{2} \" \"?){3,5}\n";
        assert!(match_string(hex, b"0xFF 0x12 0xAB")?);
        assert!(match_string(hex, b"0xFF 0x12 0xAB 0x00 0x00")?);
        for bad in ["", "0xFF", "0xFF 0x12", "0xFF 0x12 0xAB 0x00 0x00 0x00"] {
            assert!(!match_string(hex, bad.as_bytes())?, "should reject {bad}");
        }
        Ok(())
    }

    #[test]
    fn nested_star_groups_do_not_explode() -> Result<(), GrammarError> {
        let g = "\nroot ::= ( [x]* )*\n";
        for ok in ["", "x", "xx"] {
            assert!(match_string(g, ok.as_bytes())?);
        }
        assert!(!match_string(g, b"y")?);
        assert!(!match_string(g, b"yy")?);
        Ok(())
    }

    #[test]
    fn missing_root_rule_parses_but_has_no_root_symbol() -> Result<(), GrammarError> {
        let parsed = parse(
            "\nrot ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= number\nnumber ::= [0-9]+",
        )?;
        assert!(!parsed.rules.is_empty());
        assert!(!parsed.symbol_ids.contains_key("root"));
        Ok(())
    }

    #[test]
    fn missing_reference_fails_to_parse() {
        let text = "root ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= numero\nnumber ::= [0-9]+";
        assert!(parse(text).is_err());
    }

    #[test]
    fn left_recursion_is_rejected() {
        for text in [
            "root ::= \"a\" | root \"a\"",
            "\nroot ::= asdf\nasdf ::= \"a\" | asdf \"a\"\n",
            "\nroot ::= asdf\nasdf ::= \"a\" | foo \"b\"\nfoo ::= \"c\" | asdf \"d\" | \"e\"",
            "\nroot ::= asdf\nasdf ::= \"a\" | foo \"b\"\nfoo ::= \"c\" | empty asdf \"d\" | \"e\"\nempty ::= \"blah\" | ",
        ] {
            assert!(
                matches!(compile(text), Err(GrammarError::LeftRecursion { .. })),
                "expected left recursion for {text}"
            );
        }
    }

    #[test]
    fn root_symbol_lookup_is_enforced() {
        assert!(matches!(
            Grammar::compile("\nroot ::= \"foobar\"\n", "nonexistent", None),
            Err(GrammarError::UnknownRoot { .. })
        ));
        assert!(
            Grammar::compile("\nfoobar ::= \"foobar\"\n", "root", None).is_err(),
            "missing root rule is rejected"
        );
        assert!(Grammar::compile("\nfoobar ::= \"foobar\"\n", "foobar", None).is_ok());
    }

    // ---- UTF-8 partials, EOG masking, lazy triggers ----

    fn byte_vocab(pieces: &[&[u8]], eog: &[u32]) -> Result<Arc<GrammarVocab>, GrammarError> {
        Ok(Arc::new(GrammarVocab::new(
            pieces.iter().map(|p| p.to_vec()).collect(),
            eog,
        )?))
    }

    #[test]
    fn multibyte_characters_survive_token_boundaries() -> Result<(), GrammarError> {
        // One emoji split across four single-byte tokens.
        let emoji = "\u{1F535}".as_bytes();
        let vocab = byte_vocab(
            &[&emoji[..1], &emoji[1..2], &emoji[2..3], &emoji[3..], b"x"],
            &[],
        )?;
        let grammar = Arc::new(compile("\nroot ::= \"\u{1F535}\" \"x\"")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates,
            vec![(0, 1.0)],
            "only the first byte continues the emoji"
        );
        sampler.accept(0)?;

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(1, 1.0)]);
        sampler.accept(1)?;

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(2, 1.0)]);
        sampler.accept(2)?;

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(3, 1.0)]);
        sampler.accept(3)?;

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(4, 1.0)], "only 'x' after the emoji");
        Ok(())
    }

    #[test]
    fn eog_tokens_are_masked_until_a_stack_completes() -> Result<(), GrammarError> {
        // Vocab: 0 => "a", 1 => "b", 2 => eog.
        let vocab = byte_vocab(&[b"a", b"b", b"<eog>"], &[2])?;
        let grammar = Arc::new(compile("\nroot ::= \"a\"")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);

        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates,
            vec![(0, 1.0)],
            "only 'a' before completion; eog masked"
        );

        sampler.accept(0)?;
        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates,
            vec![(2, 1.0)],
            "after completion only eog passes"
        );
        sampler.accept(2)?;

        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(2, 1.0)], "completion is sticky");
        Ok(())
    }

    #[test]
    fn apply_reports_when_nothing_is_allowed() -> Result<(), GrammarError> {
        let vocab = byte_vocab(&[b"b"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= \"a\"")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates = vec![(0u32, 1.0_f64)];
        assert!(matches!(
            sampler.apply(&mut candidates),
            Err(GrammarError::NoViableToken)
        ));
        Ok(())
    }

    #[test]
    fn lazy_grammars_wait_for_their_trigger_token() -> Result<(), GrammarError> {
        let vocab = byte_vocab(&[b"a", b"b", b"c", b"<t>"], &[3])?;
        // The trigger token's piece must itself be a grammar prefix: on the trigger the
        // buffered tokens are discarded and the trigger token is accepted into the grammar.
        let grammar = Arc::new(compile("\nroot ::= \"<t>\" \"a\" \"b\"")?);
        let mut sampler = GrammarSampler::new_lazy(grammar, Arc::clone(&vocab), &[3], &[]);
        assert!(sampler.is_awaiting_trigger());

        let mut candidates: Vec<(u32, f64)> = (0..4u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates.len(),
            4,
            "unconstrained while awaiting the trigger"
        );

        sampler.accept(1)?;
        assert!(sampler.is_awaiting_trigger(), "non-trigger tokens buffer");
        assert!(
            sampler.trigger_buffer.is_empty(),
            "token-only triggers buffer nothing"
        );
        sampler.accept(3)?;
        assert!(
            !sampler.is_awaiting_trigger(),
            "the trigger token activates"
        );

        let mut candidates: Vec<(u32, f64)> = (0..4u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(0, 1.0)], "constrained after the trigger");
        sampler.accept(0)?;
        let mut candidates: Vec<(u32, f64)> = (0..4u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(1, 1.0)]);
        Ok(())
    }

    #[test]
    fn pattern_triggers_replay_the_overlapping_tokens() -> Result<(), GrammarError> {
        // Vocab: 0 => "x", 1 => "<tool", 2 => "_call>", 3 => "a", 4 => eog.
        let vocab = byte_vocab(&[b"x", b"<tool", b"_call>", b"a", b"<eog>"], &[4])?;
        let grammar = Arc::new(compile("\nroot ::= \"<tool_call>\" \"a\"")?);
        let mut sampler =
            GrammarSampler::new_lazy(grammar, Arc::clone(&vocab), &[], &[b"<tool_call>".to_vec()]);
        assert!(sampler.is_awaiting_trigger());

        // Pre-trigger tokens are unconstrained and buffered.
        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates.len(), 5, "unconstrained while awaiting");
        sampler.accept(0)?;
        sampler.accept(1)?;
        assert!(
            sampler.is_awaiting_trigger(),
            "the pattern is not complete yet"
        );

        // The pattern completes across the token boundary; the "x" before the match is
        // dropped, the two tokens forming the pattern are replayed whole.
        sampler.accept(2)?;
        assert!(!sampler.is_awaiting_trigger(), "the pattern fired");
        assert!(sampler.trigger_buffer.is_empty(), "the buffer is dropped");

        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates,
            vec![(3, 1.0)],
            "only the grammar's continuation is viable"
        );
        sampler.accept(3)?;

        // The completed grammar allows only end-of-generation.
        let mut candidates: Vec<(u32, f64)> = (0..5u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(4, 1.0)]);
        Ok(())
    }

    #[test]
    fn pattern_triggers_slice_a_partially_matched_token() -> Result<(), GrammarError> {
        // The pattern starts inside a token: vocab 0 => "x", 1 => "a<tool", 2 => "b".
        // The match begins at the second byte of token 1, so only the suffix "<tool" is
        // replayed into the grammar.
        let vocab = byte_vocab(&[b"x", b"a<tool", b"b"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= \"<tool\" \"b\"")?);
        let mut sampler =
            GrammarSampler::new_lazy(grammar, Arc::clone(&vocab), &[], &[b"<tool".to_vec()]);
        sampler.accept(0)?;
        sampler.accept(1)?;
        assert!(
            !sampler.is_awaiting_trigger(),
            "the pattern inside the token fired"
        );
        // The replayed suffix consumed "<tool"; "b" continues the grammar.
        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(2, 1.0)]);
        Ok(())
    }

    /// Measures the per-token grammar cost in the three shapes that matter: the
    /// rejection-first fast path (the unconstrained draw already fits the grammar, so a
    /// step costs one single-token check), the full-vocabulary fallback mask when the
    /// grammar's first character most of the vocabulary rejects, and the worst case where
    /// every token's piece keeps matching and flows deep into the automaton (the
    /// JSON-string shape). Release builds assert budgets sized from the measured release
    /// cost on a laptop-class CPU — the fast path must stay far under 1% of even a
    /// conservative 100 ms decode step, and both masking shapes must stay well under the
    /// step itself; the production sampling budget is the hardware gate's call. Debug
    /// builds run unoptimized, so they only assert generous bounds that still catch
    /// algorithmic blowups.
    #[test]
    fn grammar_masking_cost_stays_within_budgets() -> Result<(), GrammarError> {
        use crate::model::ModelError;
        use std::time::Instant;

        const VOCAB: usize = 128_256;
        // Distinct alphanumeric pieces spread over a 26-letter first character, like a
        // natural vocabulary's token pieces.
        let mut pieces = Vec::with_capacity(VOCAB);
        for id in 0..VOCAB {
            pieces.push(format!("{}{:06}", char::from(b'a' + (id % 26) as u8), id).into_bytes());
        }
        let vocab = Arc::new(GrammarVocab::new(pieces, &[(VOCAB - 1) as u32])?);
        let logits: Vec<f32> = (0..VOCAB).map(|i| ((i % 97) as f32) / 97.0).collect();
        let iterations = 8;

        let measure = |grammar_text: &str| -> Result<f64, GrammarError> {
            let grammar = Arc::new(compile(grammar_text)?);
            let mut sampler = GrammarSampler::new(Arc::clone(&grammar), Arc::clone(&vocab));
            let start = Instant::now();
            for _ in 0..iterations {
                let mut candidates: Vec<(u32, f64)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| (i as u32, f64::from(l)))
                    .collect();
                sampler.apply(&mut candidates)?;
                let _ = std::hint::black_box(&candidates);
            }
            Ok(start.elapsed().as_secs_f64() / f64::from(iterations as u32))
        };

        // Fast path: the greedy draw is the one token whose whole piece keeps matching
        // the grammar, so every step pays only the single-token check.
        let fast_path = {
            // The rule keeps matching the token's whole piece, so the same greedy draw
            // stays viable forever — the JSON-string shape through the fast path.
            let grammar = Arc::new(compile("\nroot ::= [a-z0-9]+\n")?);
            let mut sampler = GrammarSampler::new(Arc::clone(&grammar), Arc::clone(&vocab));
            let mut token_sampler = crate::sampling::TokenSampler::new(VOCAB);
            let mut peaked = logits.clone();
            peaked[12] = 100.0; // piece "m000012"
            let params = crate::sampling::SamplingParams::default();
            let start = Instant::now();
            for _ in 0..iterations {
                let tok = token_sampler
                    .sample(&peaked, &[], &params, Some(&mut sampler))
                    .map_err(|err| match err {
                        ModelError::Grammar(err) => err,
                        other => GrammarError::Syntax {
                            message: format!("sampler error: {other}"),
                        },
                    })?;
                let _ = std::hint::black_box(tok);
            }
            start.elapsed().as_secs_f64() / f64::from(iterations as u32)
        };

        let selective = measure("\nroot ::= \"m\" [0-9]+ \" \"\n")?;
        let shared_prefix = measure("\nroot ::= [a-z0-9]+ \" \"\n")?;
        eprintln!(
            "grammar cost: fast path {fast_path:?}/token, full mask selective \
             {selective:?}/token, shared prefix {shared_prefix:?}/token"
        );

        // Wall-clock bounds, kept generous so a loaded CI runner does not flake; the
        // production sampling budget is the hardware gate's call.
        if cfg!(debug_assertions) {
            assert!(
                fast_path < 1.0 && selective < 1.0 && shared_prefix < 1.0,
                "grammar-masked sampling blew past even a generous debug bound, got fast \
                 path {fast_path:?}, selective {selective:?}, shared prefix \
                 {shared_prefix:?}"
            );
        } else {
            assert!(
                fast_path < 0.002,
                "the rejection-first fast path must stay in the microseconds, got \
                 {fast_path:?}"
            );
            assert!(
                selective < 0.025,
                "the full-vocabulary mask with a rejecting grammar must stay a small \
                 fraction of the decode step, got {selective:?}"
            );
            assert!(
                shared_prefix < 0.15,
                "the worst-case full-vocabulary mask where every candidate flows deep \
                 into the automaton must stay under the decode step, got {shared_prefix:?}"
            );
        }
        Ok(())
    }
    // ---- parser guards (bounded recursion, bounded repetitions) ----

    #[test]
    fn inverted_repetition_bounds_are_rejected() {
        assert!(matches!(
            parse("\nroot ::= \"a\"{3,1}\n"),
            Err(GrammarError::Syntax { .. })
        ));
    }

    #[test]
    fn repetition_threshold_boundary_is_rejected_at_the_limit() -> Result<(), GrammarError> {
        assert!(matches!(
            parse("\nroot ::= \"a\"{2000}\n"),
            Err(GrammarError::RepetitionLimit)
        ));
        parse("\nroot ::= \"a\"{1999}\n")?;
        Ok(())
    }

    #[test]
    fn short_hex_escapes_are_rejected() {
        for text in [
            "\nroot ::= \"\\x4\"\n",
            "\nroot ::= \"\\u004\"\n",
            "\nroot ::= \"\\U0000004\"\n",
        ] {
            assert!(
                matches!(parse(text), Err(GrammarError::Syntax { .. })),
                "expected a syntax error for {text}"
            );
        }
    }

    #[test]
    fn deep_group_nesting_is_rejected_not_a_stack_overflow()
    -> Result<(), Box<dyn std::error::Error>> {
        // The parser recurses once per group; run on a 2 MiB stack (the server's
        // connection-thread size) to prove the exact MAX_NESTING_DEPTH boundary, sibling
        // depth resets, and a 5,000-deep grammar all behave without overflowing.
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| -> Result<(), GrammarError> {
                let nested = |depth: usize| -> String {
                    let mut text = String::from("\nroot ::= ");
                    text.push_str(&"(".repeat(depth));
                    text.push_str("\"a\"");
                    text.push_str(&")".repeat(depth));
                    text.push('\n');
                    text
                };
                parse(&nested(MAX_NESTING_DEPTH))?;
                for bad_depth in [MAX_NESTING_DEPTH + 1, 5000] {
                    assert!(
                        matches!(parse(&nested(bad_depth)), Err(GrammarError::Syntax { .. })),
                        "depth {bad_depth} must be a syntax error"
                    );
                }

                // Many sequential sibling groups have depth 1, so closing a group must
                // decrement nesting_depth rather than accumulating across siblings.
                let mut siblings = String::from("\nroot ::=");
                for _ in 0..(MAX_NESTING_DEPTH + 64) {
                    siblings.push_str(" (\"a\")");
                }
                siblings.push('\n');
                parse(&siblings)?;
                Ok(())
            })?;
        handle
            .join()
            .map_err(|_| -> Box<dyn std::error::Error> { "test thread panicked".into() })??;
        Ok(())
    }

    #[test]
    fn deep_rule_chains_check_iteratively_on_a_small_stack()
    -> Result<(), Box<dyn std::error::Error>> {
        const RULES: usize = 50_000;
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(move || -> Result<(), GrammarError> {
                let build = |closed: bool| -> String {
                    let mut text = String::with_capacity(12 * (RULES + 2));
                    text.push_str("\nroot ::= r0\n");
                    for i in 0..RULES - 1 {
                        text.push('r');
                        text.push_str(&i.to_string());
                        text.push_str(" ::= r");
                        text.push_str(&(i + 1).to_string());
                        text.push('\n');
                    }
                    text.push('r');
                    text.push_str(&(RULES - 1).to_string());
                    if closed {
                        text.push_str(" ::= r0\n");
                    } else {
                        text.push_str(" ::= \"a\"\n");
                    }
                    text
                };
                // A long non-cyclic chain validates, and the same chain closed into a
                // cycle is left-recursive — both without overflowing the 2 MiB stack.
                compile(&build(false))?;
                assert!(matches!(
                    compile(&build(true)),
                    Err(GrammarError::LeftRecursion { .. })
                ));
                Ok(())
            })?;
        handle
            .join()
            .map_err(|_| -> Box<dyn std::error::Error> { "test thread panicked".into() })??;
        Ok(())
    }

    // ---- token elements and masking corners ----

    #[test]
    fn token_pieces_containing_angle_brackets_resolve_from_the_opening_bracket()
    -> Result<(), GrammarError> {
        // Vocab: 0 => "<a<b>", 1 => "<b>". The piece text starts at the grammar's own
        // opening `<`, so the element names token 0, not the suffix piece `<b>`.
        let vocab = byte_vocab(&[b"<a<b>", b"<b>"], &[])?;
        let grammar = Arc::new(Grammar::compile(
            "\nroot ::= <a<b>\n",
            "root",
            Some(&vocab),
        )?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates: Vec<(u32, f64)> = (0..2u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(0, 1.0)]);
        Ok(())
    }

    #[test]
    fn shared_prefix_alternates_survive_via_the_code_point_rewind() -> Result<(), GrammarError> {
        // Multi-character pieces force `reject_candidates_for_stack` to consume `'a'` on
        // the first alternate (`"ab"`), reject `"ac"` and `"ad"` on `'b'`, and rewind the
        // consumed code point (`off - 1`) before the second alternate (`"ac"`) runs — so
        // both `"ab"` (token 0) and `"ac"` (token 1) survive while `"ad"` (token 2) is
        // rejected.
        let vocab = byte_vocab(&[b"ab", b"ac", b"ad"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= \"ab\" | \"ac\"\n")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(
            candidates,
            vec![(0, 1.0), (1, 1.0)],
            "both shared-prefix multi-character pieces survive via the code-point rewind"
        );
        Ok(())
    }

    #[test]
    fn empty_and_nul_led_pieces_are_masked() -> Result<(), GrammarError> {
        let vocab = byte_vocab(&[b"", b"\0abc", b"x"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= \"x\"\n")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates: Vec<(u32, f64)> = (0..3u32).map(|t| (t, 1.0)).collect();
        sampler.apply(&mut candidates)?;
        assert_eq!(candidates, vec![(2, 1.0)]);
        Ok(())
    }

    #[test]
    fn an_eog_token_before_completion_is_an_error_on_accept() -> Result<(), GrammarError> {
        let vocab = byte_vocab(&[b"a", b"<e>"], &[1])?;
        let grammar = Arc::new(compile("\nroot ::= \"a\"\n")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        assert!(matches!(
            sampler.accept(1),
            Err(GrammarError::EogWithoutCompletion)
        ));
        Ok(())
    }

    #[test]
    fn a_candidate_ending_in_partial_utf8_is_rejected_at_a_token_element()
    -> Result<(), GrammarError> {
        // The grammar consumes one char and then requires a specific token; a candidate
        // whose piece ends in a partial multi-byte sequence after that char can never be
        // that token.
        let vocab = byte_vocab(&[b"a\xF0"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= \"a\" <[7]>\n")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates = vec![(0u32, 1.0_f64)];
        assert!(matches!(
            sampler.apply(&mut candidates),
            Err(GrammarError::NoViableToken)
        ));
        Ok(())
    }

    #[test]
    fn an_overlong_two_byte_lead_is_rejected_while_partial() -> Result<(), GrammarError> {
        // 0xC0 can only complete to a code point under 0x80 (overlong), so while the
        // sequence is incomplete it must not count as a match for a range it can never
        // finish validly inside.
        let vocab = byte_vocab(&[b"\xC0"], &[])?;
        let grammar = Arc::new(compile("\nroot ::= [\\x00-\\x7f]\n")?);
        let mut sampler = GrammarSampler::new(grammar, vocab);
        let mut candidates = vec![(0u32, 1.0_f64)];
        assert!(matches!(
            sampler.apply(&mut candidates),
            Err(GrammarError::NoViableToken)
        ));
        Ok(())
    }

    #[test]
    fn indirect_nullable_left_recursion_is_rejected() -> Result<(), GrammarError> {
        // `b` produces the empty string transitively through `c`, making `root ::= b root "x"`
        // push a continuation frame on every cycle; rejecting it at compile time prevents
        // unbounded stack growth, while tail repetitions over nullable groups still compile.
        for bad in [
            "root ::= b root \"x\"\nb ::= c\nc ::= \"\"\n",
            "root ::= sub\nsub ::= b root \"x\"\nb ::= c\nc ::= \"\"\n",
            "root ::= ( root? \"x\" )*\n",
        ] {
            assert!(
                matches!(compile(bad), Err(GrammarError::LeftRecursion { .. })),
                "expected left recursion for {bad}"
            );
        }
        let nested_tail = "\nroot ::= ( ( [x]* )* \"y\"? )*\n";
        for ok in ["", "x", "xy", "xxyy"] {
            assert!(match_string(nested_tail, ok.as_bytes())?);
        }
        assert!(!match_string(nested_tail, b"z")?);
        Ok(())
    }

    #[test]
    fn first_trigger_step_handles_split_buffers_budget_transitions_and_token_triggers()
    -> Result<(), GrammarError> {
        use crate::reasoning_budget::{ReasoningBudgetSampler, ReasoningBudgetState};

        let open_call = concat!("<", "tool_call", ">").as_bytes();
        let close_think = concat!("</", "think", ">").as_bytes();
        let vocab = byte_vocab(
            &[
                b"prose ",
                b"<tool",
                b"_ca",
                b"ll>",
                open_call,
                close_think,
                b"ok",
            ],
            &[],
        )?;
        let grammar = Arc::new(compile(&format!(
            "root ::= \"{}\" \"ok\"",
            concat!("<", "tool_call", ">")
        ))?);

        // Multi-token pattern split across pre-existing `trigger_buffer` bytes and
        // incoming drafts, after long buffered prose: only the trailing overlap is
        // needed, and scanning drafts leaves `sampler` unmutated.
        let mut sampler = GrammarSampler::new_lazy(
            Arc::clone(&grammar),
            Arc::clone(&vocab),
            &[],
            &[open_call.to_vec()],
        );
        for _ in 0..100 {
            sampler.accept(0)?;
        }
        sampler.accept(1)?;
        assert!(sampler.is_awaiting_trigger());
        assert_eq!(sampler.first_trigger_step(None, &[2, 3, 6]), Some(1));
        assert!(sampler.is_awaiting_trigger());
        assert_eq!(sampler.first_trigger_step(None, &[2, 0]), None);

        // Reasoning-budget suppression and mid-batch natural close: draft 0 (`<tool_call>`)
        // lands while `Counting` and stays suppressed, draft 1 (`</think>`) closes the
        // reasoning block into `Done`, and draft 3 (`<tool_call>`) fires at index 3
        // without mutating the underlying `ReasoningBudgetSampler`.
        let fresh_sampler = GrammarSampler::new_lazy(
            Arc::clone(&grammar),
            Arc::clone(&vocab),
            &[],
            &[open_call.to_vec()],
        );
        let budget = ReasoningBudgetSampler::new_with_state(
            Some(Arc::clone(&vocab)),
            Vec::new(),
            vec![5],
            vec![5],
            10,
            ReasoningBudgetState::Counting,
        );
        assert_eq!(
            fresh_sampler.first_trigger_step(Some(&budget), &[4, 5, 0, 4]),
            Some(3)
        );
        assert_eq!(budget.state(), ReasoningBudgetState::Counting);
        assert_eq!(budget.unconstrained_horizon(8), 8);

        // Token-only triggers obey budget suppression and report the matching draft index
        // once outside reasoning.
        let tok_sampler =
            GrammarSampler::new_lazy(Arc::clone(&grammar), Arc::clone(&vocab), &[4], &[]);
        assert_eq!(tok_sampler.first_trigger_step(Some(&budget), &[4, 0]), None);
        assert_eq!(
            tok_sampler.first_trigger_step(Some(&budget), &[4, 5, 0, 4]),
            Some(3)
        );
        assert_eq!(tok_sampler.first_trigger_step(None, &[0, 4]), Some(1));

        // Exact `pattern.len() - 1` overlap boundary (10 of 11 `<tool_call>` bytes
        // already buffered before a 1-byte `>` draft) and the `> 256`-byte heap fallback
        // (1 buffered `<` byte completed by `tool_call>` ahead of a 300-byte draft).
        let long_piece = [b'x'; 300];
        let edge_vocab = byte_vocab(
            &[
                &open_call[..open_call.len() - 1],
                b">",
                b"<",
                &open_call[1..],
                &long_piece,
            ],
            &[],
        )?;
        let mut exact_overlap = GrammarSampler::new_lazy(
            Arc::clone(&grammar),
            Arc::clone(&edge_vocab),
            &[],
            &[open_call.to_vec()],
        );
        exact_overlap.accept(0)?;
        assert!(exact_overlap.is_awaiting_trigger());
        assert_eq!(exact_overlap.first_trigger_step(None, &[1]), Some(0));

        let mut heap_overlap =
            GrammarSampler::new_lazy(grammar, edge_vocab, &[], &[open_call.to_vec()]);
        heap_overlap.accept(2)?;
        assert!(heap_overlap.is_awaiting_trigger());
        assert_eq!(heap_overlap.first_trigger_step(None, &[3, 4]), Some(0));
        Ok(())
    }
}
