use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Single source of truth for the Apple VideoToolbox bridge shared with relayvsr-mac.
    let vt_src = manifest
        .parent()
        .unwrap()
        .join("relayvsr-rust")
        .join("native")
        .join("vt_native.m");
    println!("cargo:rerun-if-changed=build.rs");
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
    for framework in ["Foundation", "CoreVideo", "CoreMedia"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
    println!("cargo:rustc-link-arg=-Wl,-weak_framework,VideoToolbox");
    println!("cargo:rustc-link-lib=dylib=m");
}
