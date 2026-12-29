//! Embeds the application icon in the Windows executable. The icon group is
//! a compiled resource file that `tools/brand/generate.py` writes; the MSVC
//! toolchain's linkers, link.exe and lld-link, take `.res` files as input.

use std::{env, path::Path};

fn main() {
    let resource = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/brand/jinnxd.res");
    println!("cargo:rerun-if-changed={}", resource.display());
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bin=jinnxd={}", resource.display());
    }
}
