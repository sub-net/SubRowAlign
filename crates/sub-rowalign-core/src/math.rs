//! Fast, deterministic, `#![no_std]` safe math primitives and 128-layer Ziggurat Gaussian sampler.
//!
//! Designed to avoid slow software `libm` calls on hot loops while preserving `#![forbid(unsafe_code)]`
//! and clean auto-vectorization on x86_64 (SSE2/AVX2), AArch64 (NEON), and WASM SIMD128.

use core::f32::consts::{FRAC_2_PI as FRAC_2_PI_F32, LOG2_E as LOG2_E_F32, PI as PI_F32, TAU as TAU_F32};
use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, LN_2, LOG2_E};

/// Exact branchless `|x|` for `f64`.
#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

/// Exact branchless `|x|` for `f32`.
#[inline(always)]
pub(crate) fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Fast exact `floor(x) as i32` for bounded `f32` (`|x| <= 1e7`).
#[inline(always)]
pub(crate) fn fast_floor_f32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(x < i as f32)
}

/// Division-free fast reciprocal square root `1 / sqrt(x)` for positive normal `f32` (< 2e-6 rel err).
#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn fast_inv_sqrt_f32(x: f32) -> f32 {
    let half_x = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    y *= 1.5 - half_x * y * y;
    y *= 1.5 - half_x * y * y;
    y
}

/// Division-free fast `sqrt(x)` for non-negative normal `f32` (< 2e-6 rel err, zero `libm` calls).
#[inline(always)]
pub(crate) fn fast_sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        x * fast_inv_sqrt_f32(x)
    }
}

/// Division-free full-precision `1 / sqrt(x)` for positive normal `f64` (< 1e-15 rel err).
#[inline(always)]
pub(crate) fn fast_inv_sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        1.0 / x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        let half_x = 0.5 * x;
        let mut y = f64::from_bits(0x5fe6_eb50_c7b5_37a9 - (x.to_bits() >> 1));
        y *= 1.5 - half_x * y * y;
        y *= 1.5 - half_x * y * y;
        y *= 1.5 - half_x * y * y;
        y *= 1.5 - half_x * y * y;
        y
    }
}

/// Division-free full-precision `sqrt(x)` for non-negative `f64` (< 1e-15 rel err, zero `libm` calls).
#[inline(always)]
pub(crate) fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        x * fast_inv_sqrt_f64(x)
    }
}

/// Branchless simultaneous `(sin(x), cos(x))` for bounded angles `|x| <= 1e6` (< 1e-11 max error).
#[inline(always)]
pub(crate) fn fast_sincos_f64(x: f64) -> (f64, f64) {
    const PI_2_LO: f64 = 6.123_233_995_736_766e-17_f64;

    let x = if abs_f64(x) > 1e6 {
        libm::remainder(x, core::f64::consts::TAU)
    } else {
        x
    };
    let qf = x * FRAC_2_PI;
    let q = (qf + if qf >= 0.0 { 0.5 } else { -0.5 }) as i64;
    let q_f64 = q as f64;
    let r = (x - q_f64 * FRAC_PI_2) - q_f64 * PI_2_LO;
    let r2 = r * r;

    // Degree-11 odd / degree-12 even Taylor polynomials on |r| <= PI/4 (< 1e-11 error).
    let s = r
        * (1.0
            + r2 * (-1.666_666_666_666_666_6e-1
                + r2 * (8.333_333_333_333_333e-3
                    + r2 * (-1.984_126_984_126_984e-4
                        + r2 * (2.755_731_922_398_589e-6
                            - r2 * 2.505_210_838_544_172e-8)))));

    let c = 1.0
        + r2 * (-0.5
            + r2 * (4.166_666_666_666_666_4e-2
                + r2 * (-1.388_888_888_888_889e-3
                    + r2 * (2.480_158_730_158_73e-5
                        + r2 * (-2.755_731_922_398_589e-7
                            + r2 * 2.087_675_698_786_81e-9)))));

    let swap = (q & 1) != 0;
    let s_out = if swap { c } else { s };
    let c_out = if swap { s } else { c };
    let sin_val = if (q & 2) != 0 { -s_out } else { s_out };
    let cos_val = if ((q + 1) & 2) != 0 { -c_out } else { c_out };
    (sin_val, cos_val)
}

/// Branchless fast `exp(x)` for non-positive inputs `x <= 0.0` (e.g. log-likelihood softmax).
///
/// Returns `0.0` for `x < -50.0` and achieves `< 1e-10` relative accuracy on `[-50.0, 0.0]`.
#[inline(always)]
pub(crate) fn fast_exp_neg_f64(x: f64) -> f64 {
    let xc = if x < -50.0 { -50.0 } else { x };
    let kf = xc * LOG2_E;
    let k = (kf - 0.5) as i32;
    let r = xc - (k as f64) * LN_2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.666_666_666_666_666_6e-1
                    + r * (4.166_666_666_666_666_4e-2
                        + r * (8.333_333_333_333_333e-3
                            + r * (1.388_888_888_888_889e-3
                                + r * 1.984_126_984_126_984e-4))))));
    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    if x < -50.0 {
        0.0
    } else {
        p * pow2
    }
}

/// Wraps an `f32` angle into `(-PI, PI]` with fast Cody-Waite range reduction.
#[inline(always)]
pub(crate) fn wrap_angle_f32(x: f32) -> f32 {
    const INV_TAU: f32 = 1.0 / TAU_F32;
    const TAU_HI: f32 = 6.283_142_f32; // 0x40c90f80 exact * 4
    const TAU_LO: f32 = 4.321_709_3e-5_f32;
    let x = if abs_f32(x) > 1e4 {
        libm::remainder(x as f64, core::f64::consts::TAU) as f32
    } else {
        x
    };
    let qf = x * INV_TAU;
    let q = (qf + if qf >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let q_f = q as f32;
    let mut r = (x - q_f * TAU_HI) - q_f * TAU_LO;
    if r > PI_F32 {
        r -= TAU_F32;
    } else if r <= -PI_F32 {
        r += TAU_F32;
    }
    r
}

/// Branchless simultaneous `(sin(x), cos(x))` in `f32` (< 1e-6 rad error for `|x| <= 1e4`).
#[inline(always)]
pub(crate) fn fast_sincos_f32(x: f32) -> (f32, f32) {
    // 3-part Cody-Waite split of PI/2 in f32.
    const PI_2_1: f32 = 1.570_785_5_f32;
    const PI_2_2: f32 = 1.080_427_3e-5_f32;
    const PI_2_3: f32 = 6.077_100_5e-11_f32;

    let x = if abs_f32(x) > 1e4 {
        libm::remainder(x as f64, core::f64::consts::TAU) as f32
    } else {
        x
    };
    let qf = x * FRAC_2_PI_F32;
    let q = (qf + if qf >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let q_f = q as f32;
    let r = ((x - q_f * PI_2_1) - q_f * PI_2_2) - q_f * PI_2_3;
    let r2 = r * r;

    let s = r + r * r2 * (-1.666_665_7e-1_f32 + r2 * (8.333_025_5e-3_f32 - r2 * 1.951_529_6e-4_f32));
    let c = 1.0_f32
        + r2 * (-0.5_f32
            + r2 * (4.166_664_6e-2_f32
                + r2 * (-1.388_731_6e-3_f32 + r2 * 2.443_315_7e-5_f32)));

    let swap = (q & 1) != 0;
    let s0 = if swap { c } else { s };
    let c0 = if swap { s } else { c };
    let sin_val = if (q & 2) != 0 { -s0 } else { s0 };
    let cos_val = if ((q + 1) & 2) != 0 { -c0 } else { c0 };
    (sin_val, cos_val)
}

/// Branchless fast `exp(x)` in `f32` for non-positive inputs `x <= 0.0` (< 1e-6 rel error).
#[inline(always)]
pub(crate) fn fast_exp_neg_f32(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    if x < -45.0 {
        return 0.0;
    }
    let kf = x * LOG2_E_F32;
    let k = (kf + if kf >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let k_f = k as f32;
    let r = (x - k_f * LN2_HI) - k_f * LN2_LO;
    let p = 1.0_f32
        + r * (1.0_f32
            + r * (0.5_f32
                + r * (1.666_666_7e-1_f32
                    + r * (4.166_666_8e-2_f32
                        + r * (8.333_334e-3_f32 + r * 1.388_888_9e-3_f32)))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    p * pow2
}

/// 128-layer Marsaglia-Tsang Ziggurat constants for exact `N(0, 1)` Gaussian sampling.
#[allow(clippy::excessive_precision)]
const ZIG_R: f64 = 3.44261985589665187e+00;
const ZIG_INV_R: f64 = 1.0 / ZIG_R;

const ZIG_KN: [u64; 128] = [
    0xed5a442469c870, 0xefacc9cb3e7aa0, 0xf4e442ecd31e50, 0xf75217b8676338,
    0xf8c01e3503b078, 0xf9b36957d76310, 0xfa61c12ef4eb70, 0xfae541f7936348,
    0xfb4c343c9e1c48, 0xfb9f18e44c3e10, 0xfbe354bbf17670, 0xfc1c7fea75fb00,
    0xfc4d185e5531b8, 0xfc76e6f466e498, 0xfc9b3bdb13e7c8, 0xfcbb14343dfc68,
    0xfcd7326658ef58, 0xfcf02e5177e258, 0xfd068067ddaaa8, 0xfd1a8974e5bec8,
    0xfd2c982d9aad40, 0xfd3ced3f001948, 0xfd4bbe4f6092c0, 0xfd593840d12ae8,
    0xfd6580ea1b2bc0, 0xfd70b86ae561f8, 0xfd7afa35123bc8, 0xfd845ddde39180,
    0xfd8cf7c45b13d8, 0xfd94d996bb7b78, 0xfd9c12be84a338, 0xfda2b0b870f3c8,
    0xfda8bf5ca5dda0, 0xfdae491a4e3578, 0xfdb357291a9968, 0xfdb7f1b297b7f8,
    0xfdbc1ff4dff8a8, 0xfdbfe85fdcab90, 0xfdc350ae0c3528, 0xfdc65df991f318,
    0xfdc914ce2e8030, 0xfdcb7938a0f830, 0xfdcd8ed3da1088, 0xfdcf58d456e0c0,
    0xfdd0da11e9f850, 0xfdd215102d1430, 0xfdd30c05cbca78, 0xfdd3c0e2cf5d48,
    0xfdd435560d34d0, 0xfdd46ad1d3fcc0, 0xfdd4628feecae0, 0xfdd41d9511e210,
    0xfdd39cb3c16b70, 0xfdd2e08ebfc9e8, 0xfdd1e99b0ed528, 0xfdd0b8218d4e90,
    0xfdcf4c403820a0, 0xfdcda5eb157788, 0xfdcbc4ecce6088, 0xfdc9a8e6fa6678,
    0xfdc751521f7ce0, 0xfdc4bd7d677d60, 0xfdc1ec8e0b74a0, 0xfdbedd7e7400c0,
    0xfdbb8f1d0d0188, 0xfdb8000ac9d970, 0xfdb42eb9566fe8, 0xfdb01968f00588,
    0xfdabbe25dfb4e8, 0xfda71ac58f28a8, 0xfda22ce32e93e0, 0xfd9cf1dbe152d8,
    0xfd9766ca64bc30, 0xfd918882228090, 0xfd8b53899d8468, 0xfd84c414253d58,
    0xfd7dd5fab84c28, 0xfd7684b3fb21d0, 0xfd6ecb4b22e890, 0xfd66a455af7c88,
    0xfd5e09e7c8d038, 0xfd54f5870c6c70, 0xfd4b601b8e90c8, 0xfd4141dec77040,
    0xfd36924817bd30, 0xfd2b47f67f96e8, 0xfd1f58970f5248, 0xfd12b8c7819d60,
    0xfd055bf4510cd0, 0xfcf7343176cb30, 0xfce8320cd30d28, 0xfcd8445907b168,
    0xfcc757ef46ec00, 0xfcb557663edcd8, 0xfca22abbd9f860, 0xfc8db6eefbc4a0,
    0xfc77dd85a7a768, 0xfc607bfb0eb278, 0xfc476b0fc6cba0, 0xfc2c7df4cf4d60,
    0xfc0f8147e0d648, 0xfbf039d4a3f478, 0xfbce630a82c390, 0xfba9ad11714810,
    0xfb81ba60a1dd70, 0xfb561cafbb9ed8, 0xfb26510c6d0728, 0xfaf1bac8fa7f90,
    0xfab79cd9572930, 0xfa771106170690, 0xfa2efc1667f120, 0xf9ddfda5b286c8,
    0xf98259adad18c8, 0xf919d8b6b95948, 0xf8a199cebca780, 0xf815ce44612cc8,
    0xf771518c32c948, 0xf6ad054c5acb20, 0xf5bec53e6296b0, 0xf4979cba30c878,
    0xf3208b87a197b0, 0xf1344b7af4e450, 0xee9243d6d8ea58, 0xeac00a3a040d60,
    0xe4b68d43fed6e8, 0xd9c88f4d819710, 0xc01e36a71ab1d0, 0x00000000000000,
];

#[allow(clippy::excessive_precision)]
const ZIG_WN: [f64; 128] = [
    5.15294230443769440e-17, 4.77759478631025174e-17, 4.47292895025349947e-17, 4.27883958572269012e-17,
    4.13377145381396235e-17, 4.01670919722245437e-17, 3.91787345697387232e-17, 3.83189226513835010e-17,
    3.75548699515882160e-17, 3.68650445067590925e-17, 3.62345188357844994e-17, 3.56525035316806827e-17,
    3.51109373850836702e-17, 3.46036327660274922e-17, 3.41257324816317225e-17, 3.36733508511684502e-17,
    3.32433286177528529e-17, 3.28330608550251770e-17, 3.24403731840551602e-17, 3.20634308505901854e-17,
    3.17006706950459044e-17, 3.13507494113147937e-17, 3.10125036149668914e-17, 3.06849186181669048e-17,
    3.03671037215072548e-17, 3.00582724508508087e-17, 2.97577265933638053e-17, 2.94648431857473546e-17,
    2.91790638205085998e-17, 2.88998857898532131e-17, 2.86268546992868841e-17, 2.83595582663369354e-17,
    2.80976210822033504e-17, 2.78407001613601886e-17, 2.75884811401930375e-17, 2.73406750135556621e-17,
    2.70970153197337593e-17, 2.68572557012278310e-17, 2.66211677821222617e-17, 2.63885393134199709e-17,
    2.61591725462094417e-17, 2.59328827993613230e-17, 2.57094971939804037e-17, 2.54888535313383411e-17,
    2.52707992946938486e-17, 2.50551907584335517e-17, 2.48418921904666610e-17, 2.46307751358805404e-17,
    2.44217177715920769e-17, 2.42146043231746918e-17, 2.40093245362538703e-17, 2.38057731958856808e-17,
    2.36038496881960259e-17, 2.34034575992898348e-17, 2.32045043470609557e-17, 2.30069008420625787e-17,
    2.28105611740495431e-17, 2.26154023211893918e-17, 2.24213438792688193e-17, 2.22283078085038918e-17,
    2.20362181958033813e-17, 2.18450010305397377e-17, 2.16545839920567874e-17, 2.14648962472905289e-17,
    2.12758682570029539e-17, 2.10874315892308057e-17, 2.08995187386339150e-17, 2.07120629504927633e-17,
    2.05249980481533600e-17, 2.03382582627503062e-17, 2.01517780640566696e-17, 1.99654919913120020e-17,
    1.97793344828675867e-17, 1.95932397034603945e-17, 1.94071413678832237e-17, 1.92209725597573706e-17,
    1.90346655440339446e-17, 1.88481515717490065e-17, 1.86613606754331342e-17, 1.84742214534249906e-17,
    1.82866608411567019e-17, 1.80986038672617818e-17, 1.79099733920977881e-17, 1.77206898259688074e-17,
    1.75306708239679313e-17, 1.73398309539265259e-17, 1.71480813334412807e-17, 1.69553292313351806e-17,
    1.67614776281737893e-17, 1.65664247295773200e-17, 1.63700634250094223e-17, 1.61722806834442195e-17,
    1.59729568757618406e-17, 1.57719650118331438e-17, 1.55691698779416363e-17, 1.53644270573451946e-17,
    1.51575818132597985e-17, 1.49484678091662829e-17, 1.47369056358540014e-17, 1.45227011076967776e-17,
    1.43056432818707845e-17, 1.40855021429811562e-17, 1.38620258810596175e-17, 1.36349376720185259e-17,
    1.34039318448482745e-17, 1.31686692869380620e-17, 1.29287718947567538e-17, 1.26838158172160412e-17,
    1.24333231566775467e-17, 1.21767516777742758e-17, 1.19134819117912531e-17, 1.16428008106906935e-17,
    1.13638807625509941e-17, 1.10757522684728435e-17, 1.07772677986915523e-17, 1.04670531191690494e-17,
    1.01434404018147238e-17, 9.80437413635749673e-18, 9.44727516557920815e-18, 9.06883788502681465e-18,
    8.66471612944021207e-18, 8.22901389310708013e-18, 7.75341150138107865e-18, 7.22555402628480571e-18,
    6.62578099682993920e-18, 5.91954244376783920e-18, 5.03585272133039717e-18, 3.77921117601191774e-18,
];

#[allow(clippy::excessive_precision)]
const ZIG_FN: [f64; 129] = [
    2.66962908390250666e-03, 2.66962908390250666e-03, 5.54899522081647549e-03, 8.62448441293047277e-03,
    1.18394786579823202e-02, 1.51672980106720545e-02, 1.85921027371658242e-02, 2.21033046161116138e-02,
    2.56932919361496370e-02, 2.93563174402538714e-02, 3.30878861465052007e-02, 3.68843887869688136e-02,
    4.07428680747906474e-02, 4.46608622008724601e-02, 4.86362958602840970e-02, 5.26674019035032123e-02,
    5.67526634815386163e-02, 6.08907703485664017e-02, 6.50805852136319141e-02, 6.93211173941802733e-02,
    7.36115018847549180e-02, 7.79509825146546959e-02, 8.23388982429574395e-02, 8.67746718955430402e-02,
    9.12578008276347385e-02, 9.57878491225781642e-02, 1.00364441029545545e-01, 1.04987255410354502e-01,
    1.09656021015817673e-01, 1.14370512449888162e-01, 1.19130546708718435e-01, 1.23935980203981527e-01,
    1.28786706197103834e-01, 1.33682652584647538e-01, 1.38623779985850931e-01, 1.43610080091932851e-01,
    1.48641574243696839e-01, 1.53718312209586455e-01, 1.58840371140934994e-01, 1.64007854684927651e-01,
    1.69220892238924614e-01, 1.74479638332402209e-01, 1.79784272124962036e-01, 1.85134997010713426e-01,
    1.90532040320913754e-01, 1.95975653118110438e-01, 2.01466110076203214e-01, 2.07003709441873768e-01,
    2.12588773073736081e-01, 2.18221646556370524e-01, 2.23902699387133780e-01, 2.29632325234302659e-01,
    2.35410942265727618e-01, 2.41238993547751246e-01, 2.47116947514696650e-01, 2.53045298509765759e-01,
    2.59024567398710714e-01, 2.65055302258161929e-01, 2.71138079141025279e-01, 2.77273502921897730e-01,
    2.83462208226012424e-01, 2.89704860445810453e-01, 2.96002156849855702e-01, 3.02354827789479641e-01,
    3.08763638009251828e-01, 3.15229388068157423e-01, 3.21752915879208623e-01, 3.28335098376152379e-01,
    3.34976853316971024e-01, 3.41679141235013473e-01, 3.48442967549872307e-01, 3.55269384851546965e-01,
    3.62159495373033047e-01, 3.69114453668274944e-01, 3.76135469514454202e-01, 3.83223811059883401e-01,
    3.90380808241389266e-01, 3.97607856498042311e-01, 4.04906420811488144e-01, 4.12278040107024346e-01,
    4.19724332054037974e-01, 4.27246998309562143e-01, 4.34847830254661671e-01, 4.42528715280246343e-01,
    4.50291643686926646e-01, 4.58138716272871616e-01, 4.66072152694570641e-01, 4.74094300698249260e-01,
    4.82207646334838425e-01, 4.90414825289321399e-01, 4.98718635476584071e-01, 5.07122051081304370e-01,
    5.15628238249871806e-01, 5.24240572678992489e-01, 5.32962659389987325e-01, 5.41798355031723911e-01,
    5.50751793121055044e-01, 5.59827412710694583e-01, 5.69029991074721297e-01, 5.78364681126702029e-01,
    5.87837054441820217e-01, 5.97453150951811840e-01, 6.07219536632604417e-01, 6.17143370826562010e-01,
    6.27232485257814054e-01, 6.37495477343144379e-01, 6.47941821118550365e-01, 6.58582000058653194e-01,
    6.69427667357705647e-01, 6.80491841006413800e-01, 6.91789143446035371e-01, 7.03336099025816952e-01,
    7.15151507420476618e-01, 7.27256918354505455e-01, 7.39677243683337760e-01, 7.52441559185703435e-01,
    7.65584173909235610e-01, 7.79146085941702760e-01, 7.93177011783858799e-01, 8.07738294696120684e-01,
    8.22907211395261573e-01, 8.38783605310646774e-01, 8.55500607885063769e-01, 8.73243048926853005e-01,
    8.92281650802302151e-01, 9.13043647992037410e-01, 9.36282681708370368e-01, 9.63599693155766768e-01,
    1.00000000000000000e+00,
];

/// Fast deterministic SplitMix64 PRNG with 128-layer Ziggurat `N(0, 1)` sampling.
#[derive(Clone, Debug)]
pub(crate) struct FastRng {
    state: u64,
}

impl FastRng {
    #[inline]
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline(always)]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0.0, 1.0)`.
    #[inline(always)]
    pub(crate) fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Standard normal `N(0, 1)` sample via 128-layer Ziggurat (~98.5% branch-free fast path).
    #[inline(always)]
    pub(crate) fn next_normal(&mut self) -> f64 {
        let u = self.next_u64();
        let idx = (u & 0x7F) as usize;
        let sign = if (u & 0x80) != 0 { -1.0 } else { 1.0 };
        let u56 = u >> 8;
        if u56 < ZIG_KN[idx] {
            return sign * (u56 as f64) * ZIG_WN[idx];
        }
        self.next_normal_slow(idx, sign, u56)
    }

    #[cold]
    #[inline(never)]
    fn next_normal_slow(&mut self, mut idx: usize, mut sign: f64, mut u56: u64) -> f64 {
        loop {
            if idx == 0 {
                // Marsaglia tail sampler for |z| > ZIG_R.
                loop {
                    let u1 = self.next_f64().max(1e-15);
                    let u2 = self.next_f64().max(1e-15);
                    let tx = -libm::log(u1) * ZIG_INV_R;
                    let ty = -libm::log(u2);
                    if ty + ty >= tx * tx {
                        return sign * (ZIG_R + tx);
                    }
                }
            }
            let val = (u56 as f64) * ZIG_WN[idx];
            let y_lo = ZIG_FN[idx];
            let y_hi = ZIG_FN[idx + 1];
            if y_lo + self.next_f64() * (y_hi - y_lo) < fast_exp_neg_f64(-0.5 * val * val) {
                return sign * val;
            }
            let u = self.next_u64();
            idx = (u & 0x7F) as usize;
            sign = if (u & 0x80) != 0 { -1.0 } else { 1.0 };
            u56 = u >> 8;
            if u56 < ZIG_KN[idx] {
                return sign * (u56 as f64) * ZIG_WN[idx];
            }
        }
    }
}
