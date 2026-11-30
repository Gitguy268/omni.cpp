// omni-sys reports where it found libomni (links = "omni", key lib_dir); put that folder on the
// rpath of this crate's tests and examples. Programs that depend on omni do the same in their
// own build.rs, or install libomni where the loader looks (/usr/local/lib, Homebrew).
fn main() {
    println!("cargo:rerun-if-env-changed=DEP_OMNI_LIB_DIR");
    if let Ok(dir) = std::env::var("DEP_OMNI_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
