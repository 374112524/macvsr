use std::env;
use std::path::PathBuf;
use std::process::Command;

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

    // Native Apple post-processing bridge (HQ 4x super resolution + FRC
    // interpolation). Compile it per-crate so the rest of the engine stays pure
    // Rust; VideoToolbox is weak-linked so older macOS still launches.
    let vt_src = manifest.join("native").join("vt_native.m");
    println!("cargo:rerun-if-changed={}", vt_src.display());
    let vt_obj = out.join("vt_native.o");
    let status = Command::new("clang")
        .args([
            "-O2",
            "-fobjc-arc",
            "-mmacosx-version-min=11.0",
            "-Wno-unguarded-availability",
            "-Wno-unguarded-availability-new",
            "-c",
        ])
        .arg(&vt_src)
        .arg("-o")
        .arg(&vt_obj)
        .status()
        .expect("failed to run clang for vt_native.m");
    assert!(status.success(), "clang failed compiling vt_native.m");
    let vt_lib = out.join("librvs_vt.a");
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&vt_lib)
        .arg(&vt_obj)
        .status()
        .expect("failed to run ar for librvs_vt.a");
    assert!(status.success(), "ar failed building librvs_vt.a");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=rvs_vt");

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
    println!("cargo:rustc-link-arg=-Wl,-weak_framework,VideoToolbox");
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
