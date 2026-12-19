//! The built inputs of the rig's programs that do not read the tiny GGUF's activations.

/// The built values of clampdump.cpp and fattndump.cpp: quantdump.cpp's libm-free activation
/// `h(c)` in `[-1, 1)`.
pub fn h(c: u32) -> f32 {
    let mut x = c.wrapping_mul(0x9E37_79B1);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    ((x >> 8) as i32 - 0x80_0000) as f32 / 8_388_608.0
}
