//! Compiles the vendored RmlUi, FreeType, LunaSVG and PlutoVG sources with the
//! options of their upstream CMake Release builds, and the bridge, using the
//! target's C and C++ compilers. The sources and their pins are described in
//! third-party/NATIVE-UI.md.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

// Relative paths: clang-cl reads an absolute input path such as /workspace/...
// as an option when it starts with /wo or /wd.
const RMLUI: &str = "../../vendor/rmlui";
const FREETYPE: &str = "../../vendor/freetype";
const LUNASVG: &str = "../../vendor/lunasvg";
const PLUTOVG: &str = "../../vendor/plutovg";
const BRIDGE: &str = "native";

/// The version RmlUi's CMake build defines for the vendored commit.
const RMLUI_VERSION: &str = "\"6.4-dev\"";

/// The platform-independent sources FreeType's CMake build compiles for the
/// default module set.
const FREETYPE_SOURCES: [&str; 40] = [
    "src/autofit/autofit.c",
    "src/base/ftbase.c",
    "src/base/ftbbox.c",
    "src/base/ftbdf.c",
    "src/base/ftbitmap.c",
    "src/base/ftcid.c",
    "src/base/ftfstype.c",
    "src/base/ftgasp.c",
    "src/base/ftglyph.c",
    "src/base/ftgxval.c",
    "src/base/ftinit.c",
    "src/base/ftmm.c",
    "src/base/ftotval.c",
    "src/base/ftpatent.c",
    "src/base/ftpfr.c",
    "src/base/ftstroke.c",
    "src/base/ftsynth.c",
    "src/base/fttype1.c",
    "src/base/ftwinfnt.c",
    "src/bdf/bdf.c",
    "src/bzip2/ftbzip2.c",
    "src/cache/ftcache.c",
    "src/cff/cff.c",
    "src/cid/type1cid.c",
    "src/gzip/ftgzip.c",
    "src/lzw/ftlzw.c",
    "src/pcf/pcf.c",
    "src/pfr/pfr.c",
    "src/psaux/psaux.c",
    "src/pshinter/pshinter.c",
    "src/psnames/psnames.c",
    "src/raster/raster.c",
    "src/sdf/sdf.c",
    "src/sfnt/sfnt.c",
    "src/smooth/smooth.c",
    "src/svg/svg.c",
    "src/truetype/truetype.c",
    "src/type1/type1.c",
    "src/type42/type42.c",
    "src/winfonts/winfnt.c",
];

fn main() {
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }
    let target = env::var("TARGET").expect("Cargo sets TARGET for build scripts");
    assert!(
        matches!(
            target.as_str(),
            "x86_64-unknown-linux-gnu" | "x86_64-pc-windows-msvc"
        ),
        "jinnxd-rmlui supports Linux x86-64 GNU and Windows x86-64 MSVC"
    );
    let msvc = target == "x86_64-pc-windows-msvc";
    if msvc {
        assert!(
            env::var("CARGO_CFG_TARGET_FEATURE")
                .unwrap_or_default()
                .split(',')
                .any(|feature| feature == "crt-static"),
            "MSVC native UI requires RUSTFLAGS=-Ctarget-feature=+crt-static to match its static CRT"
        );
    }
    for directory in [BRIDGE, RMLUI, FREETYPE, LUNASVG, PLUTOVG] {
        println!("cargo:rerun-if-changed={directory}");
    }
    // Static archives are listed before the archives they use.
    let bridge = bridge(msvc);
    bridge.compile("jinnxd_rmlui_bridge");
    rmlui(msvc).compile("rmlui");
    lunasvg(msvc).compile("lunasvg");
    plutovg(msvc).compile("plutovg");
    freetype(msvc).compile("freetype");
    if msvc {
        // The static CRT that +crt-static selects serves the C++ code too.
        println!("cargo:rustc-link-lib=user32");
    } else {
        link_static_cpp_runtime(&bridge);
        println!("cargo:rustc-link-lib=m");
    }
}

/// Options every native build shares: no debug information, the C++ runtime
/// linked by `link_static_cpp_runtime`, and code generation independent of
/// RUSTFLAGS so that every build of the libraries computes the same pixels.
fn native() -> cc::Build {
    let mut build = cc::Build::new();
    build
        .debug(false)
        .inherit_rustflags(false)
        .cpp_link_stdlib(None);
    build
}

/// A dependency built as its upstream CMake Release configuration builds it,
/// with its warnings silenced.
fn release(msvc: bool) -> cc::Build {
    let mut build = native();
    build
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(false)
        .cargo_warnings(false);
    if msvc {
        build.define("WIN32", None).define("_WINDOWS", None);
    }
    build
}

fn bridge(msvc: bool) -> cc::Build {
    let mut build = native();
    build
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        .define("RMLUI_STATIC_LIB", None)
        .define("LUNASVG_BUILD_STATIC", None)
        .include(format!("{RMLUI}/Include"))
        .include(format!("{LUNASVG}/include"))
        .file(format!("{BRIDGE}/bridge.cpp"));
    if msvc {
        build.flag("-EHsc").flag("-utf-8");
    } else {
        build
            .flag("-finput-charset=UTF-8")
            .flag("-fexec-charset=UTF-8");
    }
    if env::var_os("CARGO_FEATURE_INSPECT").is_some() {
        build.define("JR_INSPECT", None);
    }
    build
}

fn rmlui(msvc: bool) -> cc::Build {
    let mut build = release(msvc);
    build
        .cpp(true)
        .std("c++17")
        .define("LUNASVG_BUILD_STATIC", None)
        .define("RMLUI_FONT_ENGINE_FREETYPE", None)
        .define("RMLUI_STATIC_LIB", None)
        .define("RMLUI_SVG_PLUGIN", None)
        .define("RMLUI_VERSION", RMLUI_VERSION)
        .include(format!("{RMLUI}/Include"))
        .include(format!("{FREETYPE}/include"))
        .include(format!("{LUNASVG}/include"))
        .files(sources(Path::new(RMLUI).join("Source/Core"), "cpp"))
        .files(sources(Path::new(RMLUI).join("Source/SVG"), "cpp"));
    if msvc {
        build
            .flag("-EHsc")
            .flag("-permissive-")
            .define("_CRT_SECURE_NO_WARNINGS", None);
    }
    build
}

fn lunasvg(msvc: bool) -> cc::Build {
    let mut build = release(msvc);
    build
        .cpp(true)
        .define("LUNASVG_BUILD", None)
        .define("LUNASVG_BUILD_STATIC", None)
        .define("PLUTOVG_BUILD_STATIC", None)
        .include(format!("{LUNASVG}/include"))
        .include(format!("{LUNASVG}/source"))
        .include(format!("{PLUTOVG}/include"))
        .files(sources(Path::new(LUNASVG).join("source"), "cpp"));
    if msvc {
        build.std("c++17").flag("-EHsc");
    } else {
        build.std("gnu++17").flag("-fvisibility=hidden");
    }
    build
}

fn plutovg(msvc: bool) -> cc::Build {
    let mut build = release(msvc);
    build
        .define("PLUTOVG_BUILD", None)
        .define("PLUTOVG_BUILD_STATIC", None)
        .include(format!("{PLUTOVG}/include"))
        .include(format!("{PLUTOVG}/source"))
        .files(sources(Path::new(PLUTOVG).join("source"), "c"));
    if !msvc {
        build.std("gnu99").flag("-fvisibility=hidden");
    }
    build
}

/// FreeType with its default modules and options: no zlib, bzip2, PNG,
/// HarfBuzz or Brotli libraries; gzip streams use its own zlib copy.
fn freetype(msvc: bool) -> cc::Build {
    let mut build = release(msvc);
    build
        .define("FT2_BUILD_LIBRARY", None)
        .include(format!("{FREETYPE}/include"))
        .files(FREETYPE_SOURCES.map(|source| format!("{FREETYPE}/{source}")));
    if msvc {
        build
            .define("_CRT_NONSTDC_NO_WARNINGS", None)
            .define("_CRT_SECURE_NO_WARNINGS", None)
            .file(format!("{FREETYPE}/builds/windows/ftsystem.c"))
            .file(format!("{FREETYPE}/builds/windows/ftdebug.c"));
    } else {
        // FreeType's CMake build writes these two into the Unix ftconfig.h.
        build
            .define("HAVE_UNISTD_H", "1")
            .define("HAVE_FCNTL_H", "1")
            .flag("-fvisibility=hidden")
            .file(format!("{FREETYPE}/builds/unix/ftsystem.c"))
            .file(format!("{FREETYPE}/src/base/ftdebug.c"));
    }
    build
}

/// The files with `extension` below `directory`, sorted so that archives do
/// not depend on directory order.
fn sources(directory: PathBuf, extension: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![directory];
    while let Some(directory) = pending.pop() {
        let entries = fs::read_dir(&directory)
            .unwrap_or_else(|error| panic!("cannot list {}: {error}", directory.display()));
        for entry in entries {
            let path = entry
                .unwrap_or_else(|error| panic!("cannot list {}: {error}", directory.display()))
                .path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|found| found == extension) {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// Links GCC's C++ runtime and exception support statically from the
/// compiler that built the C++ code; the binary then needs no libstdc++.
fn link_static_cpp_runtime(build: &cc::Build) {
    let tool = build.get_compiler();
    let compiler = tool.path();
    for name in ["stdc++", "gcc_eh"] {
        let filename = format!("lib{name}.a");
        let result = Command::new(compiler)
            .arg(format!("-print-file-name={filename}"))
            .output()
            .unwrap_or_else(|error| panic!("cannot run {}: {error}", compiler.display()));
        assert!(
            result.status.success(),
            "{} could not locate {filename}",
            compiler.display()
        );
        let output = String::from_utf8(result.stdout).unwrap_or_else(|error| {
            panic!("{} printed a non-UTF-8 path: {error}", compiler.display())
        });
        let path = PathBuf::from(output.trim());
        assert!(
            path.is_file(),
            "{} has no static {filename}; install its static C++ runtime",
            compiler.display()
        );
        println!(
            "cargo:rustc-link-search=native={}",
            path.parent()
                .expect("an existing file has a parent directory")
                .display()
        );
        println!("cargo:rustc-link-lib=static={name}");
    }
}
