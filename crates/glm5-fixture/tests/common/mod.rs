//! Readers shared by the component tests: the fork's op dumps (`tools/glm5-ref/dump_ops.sh`).

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

/// The fork's dumps: file name to (element type, dims).
pub struct Dumps {
    dir: PathBuf,
    dims: HashMap<String, (String, [usize; 4])>,
}

/// An element type a dump can hold, by its manifest name: f32 (F16 is widened by the dumper)
/// or i32 (expert ids).
pub trait DumpValue: Sized {
    /// The type column of the manifest.
    const TYPE: &'static str;
    /// The value whose little-endian bytes are `word`'s.
    fn from_word(word: u32) -> Self;
}

impl DumpValue for f32 {
    const TYPE: &'static str = "f32";
    fn from_word(word: u32) -> Self {
        f32::from_bits(word)
    }
}

impl DumpValue for i32 {
    const TYPE: &'static str = "i32";
    fn from_word(word: u32) -> Self {
        word as i32
    }
}

impl Dumps {
    /// The dumps in `data/<component>`.
    pub fn open(component: &str) -> Result<Self, Box<dyn Error>> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("data")
            .join(component);
        let manifest = std::fs::read_to_string(dir.join("manifest.tsv"))?;
        let mut dims = HashMap::new();
        for line in manifest.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let [file, _, ty, a, b, c, d] = f[..] else {
                return Err(format!("bad manifest line {line}").into());
            };
            dims.insert(
                file.to_owned(),
                (
                    ty.to_owned(),
                    [a.parse()?, b.parse()?, c.parse()?, d.parse()?],
                ),
            );
        }
        Ok(Self { dir, dims })
    }

    /// Directory backing `data/<component>`.
    #[allow(dead_code)]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Tensor `name` (occurrence `k` within the evaluation) of prompt 0, decode step `step`.
    #[allow(dead_code)]
    pub fn get<T: DumpValue>(
        &self,
        step: usize,
        name: &str,
        k: usize,
    ) -> Result<(Vec<T>, [usize; 4]), Box<dyn Error>> {
        self.get_prompt(0, step, name, k)
    }

    /// Tensor `name` (occurrence `k` within the evaluation) of `prompt`, decode step `step`.
    #[allow(dead_code)]
    pub fn get_prompt<T: DumpValue>(
        &self,
        prompt: usize,
        step: usize,
        name: &str,
        k: usize,
    ) -> Result<(Vec<T>, [usize; 4]), Box<dyn Error>> {
        let file = if k == 0 {
            format!("p{prompt}-s{step}-{name}.bin")
        } else {
            format!("p{prompt}-s{step}-{name}.{k}.bin")
        };
        let (ty, dims) = self
            .dims
            .get(&file)
            .ok_or_else(|| format!("no dump {file}"))?;
        // The dumper widens F16 tensors to f32.
        let stored = if ty == "f16" { "f32" } else { ty.as_str() };
        if stored != T::TYPE {
            return Err(format!("{file} holds {ty}, not {}", T::TYPE).into());
        }
        let bytes = std::fs::read(self.dir.join(&file))?;
        let values: Vec<T> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| T::from_word(u32::from_le_bytes(*b)))
            .collect();
        assert_eq!(values.len(), dims.iter().product::<usize>(), "{file}");
        Ok((values, *dims))
    }
}

/// The bit patterns of `v`, so a failed comparison shows the exact values.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
