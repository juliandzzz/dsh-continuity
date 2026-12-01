//! Vector arithmetic and SIMD accelerated dot product operations for f16 embeddings.

/// Cosine similarity between two L2-normalized f16 vectors.
///
/// Because document and query embeddings are normalized upon creation (`||v|| == 1.0`),
/// cosine similarity reduces to dot product:
/// `dot(a, b) / (||a|| * ||b||) == dot(a, b) / (1.0 * 1.0) == dot(a, b)`.
///
/// On ARM64 CPUs with ARMv8.2 FP16 support (e.g. Apple Silicon), this uses hardware
/// NEON SIMD with FP32 accumulation ([`dot_neon_f16_accum_f32`]), providing fast evaluation
/// over 512-d vectors while preserving exact scalar ranking equivalence.
/// On other architectures or ARM64 CPUs without FP16, it falls back to scalar FP32 accumulation.
#[inline(always)]
pub fn cosine_similarity_f16(a: &[u16], b: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { dot_neon_f16_accum_f32(a, b) };
        }
    }
    cosine_similarity_f16_scalar(a, b)
}

/// Native ARM64 NEON FP16 dot product (pure f16 in hardware, 8 floats per cycle using fmla.8h).
///
/// # Safety
///
/// On `aarch64`, falls back to scalar if the CPU does not report `fp16` support.
#[inline(always)]
pub unsafe fn dot_neon_f16_native(a: &[u16], b: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return cosine_similarity_f16_scalar(a, b);
        }
        let len = a.len().min(b.len());
        if len < 16 {
            return cosine_similarity_f16_scalar(&a[..len], &b[..len]);
        }

        let mut acc0 = std::arch::aarch64::vdupq_n_u16(0);
        let mut acc1 = std::arch::aarch64::vdupq_n_u16(0);
        let mut i = 0;

        while i + 16 <= len {
            let va0 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i));
            let vb0 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i));
            let va1 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i + 8));
            let vb1 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i + 8));

            std::arch::asm!(
                "fmla {acc0:v}.8h, {va0:v}.8h, {vb0:v}.8h",
                "fmla {acc1:v}.8h, {va1:v}.8h, {vb1:v}.8h",
                acc0 = inout(vreg) acc0,
                acc1 = inout(vreg) acc1,
                va0 = in(vreg) va0,
                vb0 = in(vreg) vb0,
                va1 = in(vreg) va1,
                vb1 = in(vreg) vb1,
                options(pure, nomem, nostack)
            );
            i += 16;
        }

        let mut sum = 0.0f32;

        let hsum: std::arch::aarch64::uint16x8_t;
        std::arch::asm!(
            "fadd {h:v}.8h, {a0:v}.8h, {a1:v}.8h",
            "faddp {h:v}.8h, {h:v}.8h, {h:v}.8h",
            "faddp {h:v}.8h, {h:v}.8h, {h:v}.8h",
            "faddp {h:v}.8h, {h:v}.8h, {h:v}.8h",
            h = out(vreg) hsum,
            a0 = in(vreg) acc0,
            a1 = in(vreg) acc1,
            options(pure, nomem, nostack)
        );
        let low_lane = std::arch::aarch64::vgetq_lane_u16::<0>(hsum);
        sum += f16_to_f32(low_lane);

        while i < len {
            sum += f16_to_f32(a[i]) * f16_to_f32(b[i]);
            i += 1;
        }

        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        cosine_similarity_f16_scalar(a, b)
    }
}

/// ARM64 NEON FP16 dot product with FP32 accumulation (unrolled 32 elements).
///
/// # Safety
///
/// On `aarch64`, falls back to scalar if the CPU does not report `fp16` support.
#[inline(always)]
pub unsafe fn dot_neon_f16_accum_f32(a: &[u16], b: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return cosine_similarity_f16_scalar(a, b);
        }
        let len = a.len().min(b.len());
        if len < 32 {
            return cosine_similarity_f16_scalar(&a[..len], &b[..len]);
        }

        let mut acc0 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc1 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc2 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc3 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc4 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc5 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc6 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut acc7 = std::arch::aarch64::vdupq_n_f32(0.0);
        let mut i = 0;

        while i + 32 <= len {
            let va0 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i));
            let vb0 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i));
            let va1 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i + 8));
            let vb1 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i + 8));
            let va2 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i + 16));
            let vb2 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i + 16));
            let va3 = std::arch::aarch64::vld1q_u16(a.as_ptr().add(i + 24));
            let vb3 = std::arch::aarch64::vld1q_u16(b.as_ptr().add(i + 24));

            std::arch::asm!(
                "fcvtl {va_lo:v}.4s, {va0:v}.4h",
                "fcvtl2 {va_hi:v}.4s, {va0:v}.8h",
                "fcvtl {vb_lo:v}.4s, {vb0:v}.4h",
                "fcvtl2 {vb_hi:v}.4s, {vb0:v}.8h",
                "fmla {acc0:v}.4s, {va_lo:v}.4s, {vb_lo:v}.4s",
                "fmla {acc1:v}.4s, {va_hi:v}.4s, {vb_hi:v}.4s",

                "fcvtl {va_lo:v}.4s, {va1:v}.4h",
                "fcvtl2 {va_hi:v}.4s, {va1:v}.8h",
                "fcvtl {vb_lo:v}.4s, {vb1:v}.4h",
                "fcvtl2 {vb_hi:v}.4s, {vb1:v}.8h",
                "fmla {acc2:v}.4s, {va_lo:v}.4s, {vb_lo:v}.4s",
                "fmla {acc3:v}.4s, {va_hi:v}.4s, {vb_hi:v}.4s",

                "fcvtl {va_lo:v}.4s, {va2:v}.4h",
                "fcvtl2 {va_hi:v}.4s, {va2:v}.8h",
                "fcvtl {vb_lo:v}.4s, {vb2:v}.4h",
                "fcvtl2 {vb_hi:v}.4s, {vb2:v}.8h",
                "fmla {acc4:v}.4s, {va_lo:v}.4s, {vb_lo:v}.4s",
                "fmla {acc5:v}.4s, {va_hi:v}.4s, {vb_hi:v}.4s",

                "fcvtl {va_lo:v}.4s, {va3:v}.4h",
                "fcvtl2 {va_hi:v}.4s, {va3:v}.8h",
                "fcvtl {vb_lo:v}.4s, {vb3:v}.4h",
                "fcvtl2 {vb_hi:v}.4s, {vb3:v}.8h",
                "fmla {acc6:v}.4s, {va_lo:v}.4s, {vb_lo:v}.4s",
                "fmla {acc7:v}.4s, {va_hi:v}.4s, {vb_hi:v}.4s",

                acc0 = inout(vreg) acc0,
                acc1 = inout(vreg) acc1,
                acc2 = inout(vreg) acc2,
                acc3 = inout(vreg) acc3,
                acc4 = inout(vreg) acc4,
                acc5 = inout(vreg) acc5,
                acc6 = inout(vreg) acc6,
                acc7 = inout(vreg) acc7,
                va0 = in(vreg) va0,
                vb0 = in(vreg) vb0,
                va1 = in(vreg) va1,
                vb1 = in(vreg) vb1,
                va2 = in(vreg) va2,
                vb2 = in(vreg) vb2,
                va3 = in(vreg) va3,
                vb3 = in(vreg) vb3,
                va_lo = out(vreg) _,
                va_hi = out(vreg) _,
                vb_lo = out(vreg) _,
                vb_hi = out(vreg) _,
                options(pure, nomem, nostack)
            );
            i += 32;
        }

        let mut sum = 0.0f32;
        let hsum: std::arch::aarch64::float32x4_t;
        std::arch::asm!(
            "fadd {a0:v}.4s, {a0:v}.4s, {a1:v}.4s",
            "fadd {a2:v}.4s, {a2:v}.4s, {a3:v}.4s",
            "fadd {a4:v}.4s, {a4:v}.4s, {a5:v}.4s",
            "fadd {a6:v}.4s, {a6:v}.4s, {a7:v}.4s",
            "fadd {a0:v}.4s, {a0:v}.4s, {a2:v}.4s",
            "fadd {a4:v}.4s, {a4:v}.4s, {a6:v}.4s",
            "fadd {h:v}.4s, {a0:v}.4s, {a4:v}.4s",
            "faddp {h:v}.4s, {h:v}.4s, {h:v}.4s",
            "faddp {h:v}.4s, {h:v}.4s, {h:v}.4s",
            h = out(vreg) hsum,
            a0 = inout(vreg) acc0 => _,
            a1 = in(vreg) acc1,
            a2 = in(vreg) acc2,
            a3 = in(vreg) acc3,
            a4 = inout(vreg) acc4 => _,
            a5 = in(vreg) acc5,
            a6 = in(vreg) acc6,
            a7 = in(vreg) acc7,
            options(pure, nomem, nostack)
        );
        sum += std::arch::aarch64::vgetq_lane_f32::<0>(hsum);

        while i < len {
            sum += f16_to_f32(a[i]) * f16_to_f32(b[i]);
            i += 1;
        }

        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        cosine_similarity_f16_scalar(a, b)
    }
}

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe {
                let out: f32;
                std::arch::asm!(
                    "fmov {tmp:h}, {bits:w}",
                    "fcvt {out:s}, {tmp:h}",
                    bits = in(reg) bits as u32,
                    tmp = out(vreg) _,
                    out = out(vreg) out,
                    options(pure, nomem, nostack)
                );
                out
            };
        }
    }
    f16_to_f32_scalar(bits)
}

#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe {
                let out: u32;
                std::arch::asm!(
                    "fcvt {tmp:h}, {val:s}",
                    "fmov {out:w}, {tmp:h}",
                    val = in(vreg) val,
                    tmp = out(vreg) _,
                    out = out(reg) out,
                    options(pure, nomem, nostack)
                );
                out as u16
            };
        }
    }
    f32_to_f16_scalar(val)
}

#[inline]
fn cosine_similarity_f16_scalar(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f16_to_f32(x) * f16_to_f32(y))
        .sum()
}

#[inline]
fn f16_to_f32_scalar(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = (bits & 0x03ff) as u32;
    let value = if exponent == 0 {
        if fraction == 0 {
            sign
        } else {
            let mut fraction = fraction;
            let mut exponent = -14i32;
            while fraction & 0x400 == 0 {
                fraction <<= 1;
                exponent -= 1;
            }
            sign | (((exponent + 127) as u32) << 23) | ((fraction & 0x3ff) << 13)
        }
    } else if exponent == 0x1f {
        sign | 0x7f800000 | (fraction << 13)
    } else {
        sign | (((exponent as i32 - 15 + 127) as u32) << 23) | (fraction << 13)
    };
    f32::from_bits(value)
}

#[inline]
fn f32_to_f16_scalar(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3ff;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        (sign | 0x7c00) as u16
    } else {
        (sign | ((exp as u32) << 10) | mant) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_sim_ref(a: &[u16], b: &[u16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f16_to_f32(x) * f16_to_f32(y))
            .sum()
    }

    struct XorShift64(u64);
    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(if seed == 0 {
                0x5a17_b33f_cafe_babe
            } else {
                seed
            })
        }
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u64() as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32
        }
        fn gen_normalized_f16(&mut self, dim: usize) -> Vec<u16> {
            let floats: Vec<f32> = (0..dim).map(|_| self.next_f32()).collect();
            let norm = floats.iter().map(|&x| x * x).sum::<f32>().sqrt();
            let inv_norm = if norm > 0.0 { 1.0 / norm } else { 0.0 };
            floats.iter().map(|&x| f32_to_f16(x * inv_norm)).collect()
        }
    }

    #[test]
    fn test_neon_f16_identical_and_opposite_vectors() {
        let mut rng = XorShift64::new(42);
        for _ in 0..10 {
            let v = rng.gen_normalized_f16(512);
            let scalar_self = scalar_sim_ref(&v, &v);
            let neon_self = unsafe { dot_neon_f16_native(&v, &v) };
            assert!(
                (scalar_self - neon_self).abs() < 1e-3,
                "Identical vector similarity mismatch: scalar={}, neon={}",
                scalar_self,
                neon_self
            );
            assert!(
                (neon_self - 1.0).abs() < 5e-3,
                "Self similarity should be ~1.0: got {}",
                neon_self
            );

            // Opposite vector: negate components
            let neg_v: Vec<u16> = v.iter().map(|&x| f32_to_f16(-f16_to_f32(x))).collect();
            let scalar_opp = scalar_sim_ref(&v, &neg_v);
            let neon_opp = unsafe { dot_neon_f16_native(&v, &neg_v) };
            assert!(
                (scalar_opp - neon_opp).abs() < 1e-3,
                "Opposite vector similarity mismatch: scalar={}, neon={}",
                scalar_opp,
                neon_opp
            );
            assert!(
                (neon_opp - (-1.0)).abs() < 5e-3,
                "Opposite similarity should be ~-1.0: got {}",
                neon_opp
            );
        }
    }

    #[test]
    fn test_neon_f16_orthogonal_and_zero_vectors() {
        let zeros = vec![0u16; 512];
        let mut rng = XorShift64::new(123);
        let v = rng.gen_normalized_f16(512);

        let scalar_zz = scalar_sim_ref(&zeros, &zeros);
        let neon_zz = unsafe { dot_neon_f16_native(&zeros, &zeros) };
        assert_eq!(scalar_zz, 0.0);
        assert_eq!(neon_zz, 0.0);

        let scalar_zv = scalar_sim_ref(&zeros, &v);
        let neon_zv = unsafe { dot_neon_f16_native(&zeros, &v) };
        assert_eq!(scalar_zv, 0.0);
        assert_eq!(neon_zv, 0.0);

        let mut v1 = vec![0u16; 512];
        let mut v2 = vec![0u16; 512];
        let rand_part = rng.gen_normalized_f16(256);
        v1[..256].copy_from_slice(&rand_part);
        v2[256..].copy_from_slice(&rand_part);

        let scalar_ortho = scalar_sim_ref(&v1, &v2);
        let neon_ortho = unsafe { dot_neon_f16_native(&v1, &v2) };
        assert_eq!(scalar_ortho, 0.0);
        assert_eq!(neon_ortho, 0.0);
    }

    #[test]
    fn test_neon_f16_vs_scalar_random_vectors() {
        let mut rng = XorShift64::new(999);
        let dim = 512;
        let mut max_err_native = 0.0f32;
        let mut max_err_accum = 0.0f32;

        for _ in 0..100 {
            let a = rng.gen_normalized_f16(dim);
            let b = rng.gen_normalized_f16(dim);

            let s = scalar_sim_ref(&a, &b);
            let n_native = unsafe { dot_neon_f16_native(&a, &b) };
            let n_accum = unsafe { dot_neon_f16_accum_f32(&a, &b) };

            let err_native = (s - n_native).abs();
            let err_accum = (s - n_accum).abs();

            if err_native > max_err_native {
                max_err_native = err_native;
            }
            if err_accum > max_err_accum {
                max_err_accum = err_accum;
            }

            assert!(
                err_native < 2e-3,
                "NEON native error too high: scalar={}, neon={}, diff={}",
                s,
                n_native,
                err_native
            );
            assert!(
                err_accum < 1e-4,
                "NEON accum error too high: scalar={}, accum={}, diff={}",
                s,
                n_accum,
                err_accum
            );
        }
    }

    #[test]
    fn test_neon_f16_accum_f32_precision() {
        let mut rng = XorShift64::new(777);
        let dim = 512;
        let mut max_diff = 0.0f32;

        for _ in 0..200 {
            let a = rng.gen_normalized_f16(dim);
            let b = rng.gen_normalized_f16(dim);

            let scalar = scalar_sim_ref(&a, &b);
            let accum = unsafe { dot_neon_f16_accum_f32(&a, &b) };

            let diff = (scalar - accum).abs();
            if diff > max_diff {
                max_diff = diff;
            }

            assert!(
                diff < 5e-5,
                "FP32 accumulation diverged from scalar: scalar={}, accum={}, diff={}",
                scalar,
                accum,
                diff
            );
        }
    }

    #[test]
    fn test_neon_f16_ranking_preservation_over_candidates() {
        let mut rng = XorShift64::new(2024);
        let dim = 512;
        let n_docs = 1000;

        let query = rng.gen_normalized_f16(dim);
        let docs: Vec<(usize, Vec<u16>)> = (0..n_docs)
            .map(|i| (i, rng.gen_normalized_f16(dim)))
            .collect();

        let mut scalar_scores: Vec<(usize, f32)> = docs
            .iter()
            .map(|(id, vec)| (*id, scalar_sim_ref(&query, vec)))
            .collect();
        let mut neon_scores: Vec<(usize, f32)> = docs
            .iter()
            .map(|(id, vec)| (*id, unsafe { dot_neon_f16_accum_f32(&query, vec) }))
            .collect();

        scalar_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        neon_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let k = 30;
        let scalar_top_ids: Vec<usize> = scalar_scores.iter().take(k).map(|(id, _)| *id).collect();
        let neon_top_ids: Vec<usize> = neon_scores.iter().take(k).map(|(id, _)| *id).collect();

        assert_eq!(
            scalar_top_ids, neon_top_ids,
            "Top-30 ranking IDs must match identically between scalar and FP32-accum NEON"
        );
    }
}
