use std::env;
use std::path::PathBuf;

#[path = "kernel_gen.rs"]
mod kernel_gen;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // Self-contained: MSL and bindgen layout headers are vendored in this crate.
    let src = manifest.join("include");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shader = manifest.join("shaders").join("rvs_kernels.metal");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernel_gen.rs");
    for name in [
        "rvs_common.h",
        "rvs_gen.h",
        "rvs_gen_internal.h",
        "rvs_dec.h",
        "rvs_dec_internal.h",
        "rvs_metal.h",
        "rvs_util.h",
        "rvs_rust_bindings.h",
    ] {
        println!("cargo:rerun-if-changed={}", src.join(name).display());
    }
    println!("cargo:rerun-if-changed={}", shader.display());

    // The Rust binary's default shader has the simple elementwise kernels
    // replaced by Rust-generated MSL; the tensor-core kernels stay in MSL.
    let source = std::fs::read_to_string(&shader).expect("read kernels");
    let repls = kernel_gen::replacements();
    let (generated, _replaced) = kernel_gen::splice(&source, &repls);
    let gen_shader = out.join("rvs_kernels_rust.metal");
    std::fs::write(&gen_shader, generated).expect("write generated shader");
    let shader = gen_shader;

    // Apple VideoToolbox HQ4/FRC lives in the standalone hq4-mac crate;
    // relayvsr-mac forwards `--native` there instead of duplicating it.

    for framework in [
        "Foundation",
        "Metal",
        "CoreGraphics",
        "ImageIO",
        "CoreFoundation",
        "CoreVideo",
        "CoreMedia",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-link-lib=dylib=pthread");

    // Keep the shader path visible to Rust for diagnostics and explicit overrides.
    println!("cargo:rustc-env=RVS_COMPILED_SHADER={}", shader.display());

    let bindings = bindgen::Builder::default()
        .header(src.join("rvs_rust_bindings.h").to_str().unwrap())
        .clang_arg(format!("-I{}", src.display()))
        .clang_arg("-std=c11")
        .allowlist_type("rvs_.*")
        .allowlist_var("RVS_.*")
        .derive_debug(false)
        .derive_default(true)
        .layout_tests(false)
        .generate()
        .expect("failed to generate Rust bindings");
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("write bindings");
}
