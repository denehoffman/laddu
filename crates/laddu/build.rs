//! Expose one set of type stubs to all three maturin projects via Cargo's OUT_DIR.
use std::{env, fs, io, path::PathBuf};

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    if cfg!(feature = "python") {
        println!("cargo:rerun-if-changed=stubs");
        let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
        // Cargo reuses OUT_DIR, including after a module is removed.
        for path in fs::read_dir(&out)? {
            let path = path?.path();
            if path.extension().is_some_and(|ext| ext == "pyi") {
                fs::remove_file(path)?;
            }
        }
        let stubs = PathBuf::from("stubs");
        if stubs.is_dir() {
            for entry in fs::read_dir(stubs)? {
                let entry = entry?;
                let name = entry.file_name();
                if name == "py.typed" || entry.path().extension().is_some_and(|ext| ext == "pyi") {
                    fs::copy(entry.path(), out.join(name))?;
                }
            }
        }
    }
    Ok(())
}
