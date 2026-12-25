//! Seeded randomness for driving a bank when no routing trace is at hand.

use fwe_core::expert_bank::Routing;

pub use fwe_core::splitmix64::SplitMix64;

use crate::error::Error;

/// A seeded stream of decode routings with a working set: the layers in order, wrapping, and
/// four ids in five drawn from the first quarter of the experts, so that a bank has something
/// to hit.
#[derive(Debug, Clone)]
pub struct SyntheticRoutings {
    rng: SplitMix64,
    layers: Vec<u32>,
    n_expert: u32,
    n_used: u32,
    hot: u32,
    taken: Vec<bool>,
    step: usize,
}

impl SyntheticRoutings {
    /// A stream over `layers`, each selecting `n_used` distinct experts among `n_expert`.
    pub fn new(seed: u64, layers: &[u32], n_expert: u32, n_used: u32) -> Result<Self, Error> {
        let n_layer = layers
            .iter()
            .copied()
            .max()
            .map_or(0, |top| top.saturating_add(1));
        Routing::new(n_layer, n_expert, n_used)?;
        Ok(Self {
            rng: SplitMix64::new(seed),
            layers: layers.to_vec(),
            n_expert,
            n_used,
            hot: (n_expert / 4).max(n_used),
            taken: vec![false; n_expert as usize],
            step: 0,
        })
    }

    /// Appends the next routing to `ids` and returns its layer.
    pub fn next(&mut self, ids: &mut Vec<u32>) -> u32 {
        let layer = self.layers[self.step % self.layers.len()];
        self.step += 1;
        let mut left = self.n_used;
        while left > 0 {
            let expert = if self.rng.below(5) < 4 {
                self.rng.below(self.hot)
            } else {
                self.rng.below(self.n_expert)
            };
            if std::mem::replace(&mut self.taken[expert as usize], true) {
                continue;
            }
            ids.push(expert);
            left -= 1;
        }
        for &expert in ids.iter() {
            self.taken[expert as usize] = false;
        }
        layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Error>;

    #[test]
    fn split_mix64_pins_the_reference_outputs() -> TestResult {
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
        Ok(())
    }

    #[test]
    fn a_seeded_stream_repeats_itself_and_stays_in_range() -> TestResult {
        let mut same = SplitMix64::new(7);
        let mut again = SplitMix64::new(7);
        let mut other = SplitMix64::new(8);
        let mut seen = [false; 192];
        for _ in 0..10_000 {
            let (value, repeated, different) =
                (same.below(192), again.below(192), other.below(192));
            assert_eq!(value, repeated);
            assert!(value < 192 && different < 192);
            seen[value as usize] = true;
        }
        assert!(seen.iter().all(|&hit| hit), "some expert is never drawn");
        assert_ne!(same, other);

        let layers = [3, 7, 11];
        let mut routings = SyntheticRoutings::new(1, &layers, 192, 8)?;
        let mut ids = Vec::new();
        for step in 0..90 {
            ids.clear();
            assert_eq!(routings.next(&mut ids), layers[step % layers.len()]);
            assert_eq!(ids.len(), 8);
            let mut distinct = ids.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), 8, "a routing selects distinct experts");
            assert!(ids.iter().all(|&id| id < 192));
        }
        // No layers: not a routing.
        assert!(matches!(
            SyntheticRoutings::new(1, &[], 16, 8),
            Err(Error::Bank(_))
        ));
        Ok(())
    }
}
