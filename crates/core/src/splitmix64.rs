//! SplitMix64: tiny, seedable and the same on every platform.
//!
//! The deterministic PRNG behind the runtime token sampler, the glm5 fixture generator, the
//! expert store's synthetic routings, and the PLE reference multipliers, so every
//! digest-producing stream stays identical across crates and platforms.

/// The golden-ratio increment (`2^64 / φ`) advanced between draws.
pub const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64: tiny, seedable and the same on every platform.
///
/// A golden-ratio counter: every draw advances the state by [`GAMMA`] and runs it through
/// [`mix`], so two streams differ from their first word whenever their seeds do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64(u64);

/// The SplitMix64 finalizer: scrambles one word of state into a uniform draw.
#[must_use]
#[inline]
pub const fn mix(z: u64) -> u64 {
    let mut z = z;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl SplitMix64 {
    /// Creates the stream from any seed, including zero.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Draws the next uniform 64-bit word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GAMMA);
        mix(self.0)
    }

    /// Draws a uniform value in `0..n`, which must not be zero.
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        debug_assert_ne!(n, 0, "an empty range has no value below it");
        // Lemire's multiply-shift: the high half of the 64-bit product, unbiased up to a bias
        // far below what 32 bits resolve.
        let product = u128::from(self.next_u64()) * u128::from(n);
        u32::try_from(product >> 64).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_mix64_pins_the_reference_outputs() {
        // SplitMix64 started from zero: its first four words.
        let mut rng = SplitMix64::new(0);
        assert_eq!(
            [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            ],
            [
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC,
            ]
        );
    }

    #[test]
    fn mix_is_the_finalizer_behind_next_u64() {
        let mut rng = SplitMix64::new(0);
        let first = rng.next_u64();
        assert_eq!(mix(GAMMA), first);
    }
}
