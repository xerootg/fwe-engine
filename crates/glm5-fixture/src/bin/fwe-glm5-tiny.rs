//! Writes the tiny GLM-5.3-Flash GGUF (or, with `--tokenizer`, the compact `glm4` tokenizer
//! fixture GGUF, or, with `--mmproj`, the tiny `glm5v` multimodal projector GGUF) to the given
//! output path.

use std::ffi::OsString;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (flag, path) = match args.as_slice() {
        [out] => (None, out),
        [flag, out] => (flag.to_str(), out),
        _ => {
            eprintln!("usage: fwe-glm5-tiny [--tokenizer | --mmproj] OUT.gguf");
            return ExitCode::from(2);
        }
    };
    let generated = match flag {
        None => fwe_glm5_fixture::tiny_glm5_gguf(),
        Some("--tokenizer") => fwe_glm5_fixture::glm4_tokenizer_gguf(),
        Some("--mmproj") => fwe_glm5_fixture::mmproj::tiny_glm5v_mmproj_gguf(),
        Some(_) => {
            eprintln!("usage: fwe-glm5-tiny [--tokenizer | --mmproj] OUT.gguf");
            return ExitCode::from(2);
        }
    };
    match generated.map(|bytes| std::fs::write(path, &bytes).map(|()| bytes)) {
        Ok(Ok(bytes)) => {
            println!(
                "{} bytes, fork fnv {:016x}",
                bytes.len(),
                fwe_glm5_fixture::fnv1a64(&bytes)
            );
            ExitCode::SUCCESS
        }
        Ok(Err(e)) => {
            eprintln!("write failed: {e}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("generation failed: {e}");
            ExitCode::FAILURE
        }
    }
}
