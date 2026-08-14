//! Regression test: `simd_to_exp` (and therefore `simd_signum`) must not
//! produce NaN on lanes holding zero when other lanes are nonzero. The old
//! default used a whole-vector `is_zero` test, so mixed inputs divided 0/0.

use num_complex::Complex;
use simba::simd::{SimdComplexField, WideF32x4};

#[test]
fn simd_to_exp_mixed_zero_lanes_produces_no_nan() {
    let re = WideF32x4::from_arr([0.0, 3.0, 0.0, -4.0]);
    let im = WideF32x4::from_arr([0.0, 4.0, 0.0, 3.0]);
    let z = Complex::new(re, im);

    let (m, e) = z.simd_to_exp();

    let m = m.into_arr();
    let e_re = e.re.into_arr();
    let e_im = e.im.into_arr();

    // No NaNs anywhere.
    for v in m.iter().chain(e_re.iter()).chain(e_im.iter()) {
        assert!(!v.is_nan(), "NaN leaked out of simd_to_exp: {m:?} {e_re:?} {e_im:?}");
    }

    // Zero lanes: modulus 0, identity exponential part.
    assert_eq!(m[0], 0.0);
    assert_eq!((e_re[0], e_im[0]), (1.0, 0.0));
    assert_eq!(m[2], 0.0);
    assert_eq!((e_re[2], e_im[2]), (1.0, 0.0));

    // Nonzero lanes: |3+4i| = 5, direction (0.6, 0.8).
    assert!((m[1] - 5.0).abs() < 1e-5);
    assert!((e_re[1] - 0.6).abs() < 1e-5);
    assert!((e_im[1] - 0.8).abs() < 1e-5);
    assert!((m[3] - 5.0).abs() < 1e-5);
    assert!((e_re[3] - (-0.8)).abs() < 1e-5);
    assert!((e_im[3] - 0.6).abs() < 1e-5);
}

#[test]
fn simd_signum_of_zero_is_one() {
    let z: Complex<WideF32x4> = Complex::new(WideF32x4::ZERO, WideF32x4::ZERO);
    let s = z.simd_signum();
    assert_eq!(s.re.into_arr(), [1.0; 4]);
    assert_eq!(s.im.into_arr(), [0.0; 4]);
}
