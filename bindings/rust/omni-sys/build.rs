// Links libomni (the shared library built with -DOMNI_SHARED=ON). Where it is looked for:
// OMNI_LIB_DIR, then the checkout's build/ folder, then Homebrew and the system lib folders.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OMNI_LIB_DIR");
    let name = if cfg!(target_os = "macos") { "libomni.dylib" } else { "libomni.so" };
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(d) = env::var("OMNI_LIB_DIR") {
        dirs.push(PathBuf::from(d));
    }
    dirs.push(manifest.join("../../../build"));
    for p in ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib"] {
        dirs.push(PathBuf::from(p));
    }
    let found = dirs.iter().find(|d| d.join(name).exists());
    match found {
        Some(d) => {
            let d = d.canonicalize().unwrap_or(d.clone());
            println!("cargo:rustc-link-search=native={}", d.display());
            // So binaries and tests find the library without DYLD_LIBRARY_PATH.
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
            println!("cargo:lib_dir={}", d.display());
        }
        None => println!(
            "cargo:warning=libomni not found; build it with cmake -DOMNI_SHARED=ON or set OMNI_LIB_DIR"
        ),
    }
    println!("cargo:rustc-link-lib=dylib=omni");
}
