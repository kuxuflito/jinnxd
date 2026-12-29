#[derive(Clone, Copy)]
pub(super) struct Features {
    pub aes: bool,
    pub sha: bool,
    pub pclmul: bool,
    pub ssse3: bool,
    pub sse41: bool,
    pub sse42: bool,
    pub avx: bool,
    pub gfni: bool,
    pub ternary: bool,
}
impl Features {
    pub fn host() -> Self {
        #[cfg(test)]
        if let Some(features) = OVERRIDE.get() {
            return features;
        }
        Self {
            aes: std::is_x86_feature_detected!("aes"),
            sha: std::is_x86_feature_detected!("sha"),
            pclmul: std::is_x86_feature_detected!("pclmulqdq"),
            ssse3: std::is_x86_feature_detected!("ssse3"),
            sse41: std::is_x86_feature_detected!("sse4.1"),
            sse42: std::is_x86_feature_detected!("sse4.2"),
            avx: std::is_x86_feature_detected!("avx"),
            gfni: std::is_x86_feature_detected!("gfni"),
            ternary: std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vl"),
        }
    }
    #[cfg(test)]
    pub const SSE2: Self = Self {
        aes: false,
        sha: false,
        pclmul: false,
        ssse3: false,
        sse41: false,
        sse42: false,
        avx: false,
        gfni: false,
        ternary: false,
    };
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<Features>> = const { std::cell::Cell::new(None) };
}
#[cfg(test)]
pub(super) fn with_features<T>(features: Features, action: impl FnOnce() -> T) -> T {
    struct Reset(Option<Features>);
    impl Drop for Reset {
        fn drop(&mut self) {
            OVERRIDE.set(self.0);
        }
    }
    let _reset = Reset(OVERRIDE.replace(Some(features)));
    action()
}
