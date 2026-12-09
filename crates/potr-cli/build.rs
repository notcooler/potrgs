// Release builds set POTR_VERSION (from the git tag) so `potr --version` reports it.
// Without it, the version from Cargo.toml is used.
fn main() {
    println!("cargo:rerun-if-env-changed=POTR_VERSION");
    let v = std::env::var("POTR_VERSION")
        .ok()
        .map(|v| v.trim().trim_start_matches('v').to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| std::env::var("CARGO_PKG_VERSION").unwrap());
    println!("cargo:rustc-env=POTR_BUILD_VERSION={v}");
}
