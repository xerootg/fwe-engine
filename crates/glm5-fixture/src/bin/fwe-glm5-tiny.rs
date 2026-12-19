//! Writes the tiny GLM-5.3-Flash GGUF (or, with `--tokenizer`, the compact `glm4` tokenizer
//! fixture GGUF) to the given output path.

use std::ffi::OsString;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (tokenizer_only, path) = match args.as_slice() {
        [out] => (false, out),
        [flag, out] if flag.to_str() == Some("--tokenizer") => (true, out),
        _ => {
            eprintln!("usage: fwe-glm5-tiny [--tokenizer] OUT.gguf");
            return ExitCode::from(2);
        }
    };
    let generated = if tokenizer_only {
        fwe_glm5_fixture::glm4_tokenizer_gguf()
    } else {
        fwe_glm5_fixture::tiny_glm5_gguf()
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
