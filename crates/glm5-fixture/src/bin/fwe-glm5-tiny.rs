//! Writes the tiny GLM-5.3-Flash GGUF to the path given as the only argument.

use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(path) = std::env::args_os().nth(1) else {
        eprintln!("usage: fwe-glm5-tiny OUT.gguf");
        return ExitCode::from(2);
    };
    match fwe_glm5_fixture::tiny_glm5_gguf()
        .map(|bytes| std::fs::write(&path, &bytes).map(|()| bytes))
    {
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
