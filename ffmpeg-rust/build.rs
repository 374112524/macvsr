fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let archive = std::path::PathBuf::from(manifest)
        .join("..")
        .join("vendor")
        .join("ffmpeg-darwin-arm64.tar.gz");
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rerun-if-changed=build.rs");
}
