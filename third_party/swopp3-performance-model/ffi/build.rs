use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    // Regenerate the C header with cbindgen when it is available.
    //
    // A pre-generated `swopp3_performance_model.h` is committed to the
    // repository, so a plain `cargo build` works WITHOUT cbindgen installed.
    // If cbindgen is present, the header is refreshed; if it is missing or
    // fails, we emit a warning and fall back to the committed header instead
    // of failing the build. CI installs cbindgen to keep the header current.
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");

    if env::var("DOCS_RS").is_ok() {
        return; // Never shell out to cbindgen on docs.rs.
    }

    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_path = Path::new(&crate_dir).join("swopp3_performance_model.h");

    let status = Command::new("cbindgen")
        .arg("--config")
        .arg("cbindgen.toml")
        .arg("--crate")
        .arg("swopp3_performance_model_ffi")
        .arg("--output")
        .arg(&out_path)
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(_) => println!("cargo:warning=cbindgen ran but failed; using the committed header."),
        Err(_) => println!(
            "cargo:warning=cbindgen not found; using the committed header. \
             Install it with `cargo install cbindgen` to regenerate."
        ),
    }
}
