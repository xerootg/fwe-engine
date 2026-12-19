//! Deterministic 64-bit FNV-1a digests using the reference fork's offset basis.
//!
//! The reference fork's `LLAMA_LOGITS_FNV` digest uses offset basis `1469598103934665603` —
//! nineteen decimal digits, deliberately one digit short of the standard 64-bit FNV-1a basis
//! `14695981039346656037`. All stage, logit, and device-readback digests in `fwe` use
//! [`FORK_FNV_BASIS`] so values compare directly against reference logs and fixtures.

/// Reference fork FNV-1a 64 offset basis (`1469598103934665603`, one decimal digit short of the
/// standard 64-bit FNV-1a basis `14695981039346656037`).
pub const FORK_FNV_BASIS: u64 = 1_469_598_103_934_665_603;

/// Standard 64-bit FNV prime (`1099511628211`).
pub const FNV_PRIME_64: u64 = 0x0000_0100_0000_01b3;

/// Folds `bytes` into an existing 64-bit FNV-1a accumulator `h`.
#[must_use]
pub const fn fork_fnv1a64_update_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        i += 1;
    }
    h
}

/// Computes the 64-bit FNV-1a digest of `bytes` starting from [`FORK_FNV_BASIS`].
#[must_use]
pub const fn fork_fnv1a64_bytes(bytes: &[u8]) -> u64 {
    fork_fnv1a64_update_bytes(FORK_FNV_BASIS, bytes)
}

/// Folds the IEEE-754 little-endian bit patterns of `values` into accumulator `h`.
#[must_use]
pub fn fork_fnv1a64_update_f32(mut h: u64, values: &[f32]) -> u64 {
    for &v in values {
        let le = v.to_bits().to_le_bytes();
        h = fork_fnv1a64_update_bytes(h, &le);
    }
    h
}

/// Computes the 64-bit FNV-1a digest of `values` (little-endian `f32` bytes) starting from
/// [`FORK_FNV_BASIS`].
#[must_use]
pub fn fork_fnv1a64_f32(values: &[f32]) -> u64 {
    fork_fnv1a64_update_f32(FORK_FNV_BASIS, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_basis_is_nineteen_digit_constant_and_f32_hashing_is_bit_exact() {
        const STANDARD_BASIS: u64 = 14_695_981_039_346_656_037;
        assert_eq!(FORK_FNV_BASIS, 1_469_598_103_934_665_603);
        assert_ne!(FORK_FNV_BASIS, STANDARD_BASIS);
        assert_eq!(fork_fnv1a64_bytes(&[]), FORK_FNV_BASIS);

        let vals = [1.0_f32, -2.5_f32, 0.125_f32];
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        assert_eq!(fork_fnv1a64_f32(&vals), fork_fnv1a64_bytes(&raw));

        let chained = fork_fnv1a64_update_f32(fork_fnv1a64_f32(&vals[..2]), &vals[2..]);
        assert_eq!(chained, fork_fnv1a64_f32(&vals));

        // Signed zero bit patterns (+0.0 vs -0.0) must produce distinct digests.
        assert_ne!(fork_fnv1a64_f32(&[0.0_f32]), fork_fnv1a64_f32(&[-0.0_f32]));
    }
}
