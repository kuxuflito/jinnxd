//! Pixel and coefficient kernels without decoder state.

pub(crate) mod block;
pub(crate) mod convolve;
pub(crate) mod intra_pred;
pub(crate) mod inv_txfm;
pub(crate) mod loop_filter;
mod pixel;
pub(crate) mod reader;
#[cfg(test)]
mod reference;

/// The vector instructions the kernels use, detected once per decoder. Each
/// level implies the ones before it: SSE4.1 kernels also run at `Avx2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    all(not(target_arch = "x86_64"), not(test)),
    expect(dead_code, reason = "only x86-64 hosts detect the vector levels")
)]
pub(crate) enum Simd {
    Portable,
    Sse41,
    Avx2,
}

impl Simd {
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let sse41 = std::is_x86_feature_detected!("sse4.1");
            if sse41 && std::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
            if sse41 {
                return Self::Sse41;
            }
        }
        Self::Portable
    }
}
