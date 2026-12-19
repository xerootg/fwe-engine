//! Readers shared by the component tests: the fork's op dumps (`tools/glm5-ref/dump_ops.sh`).

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

/// The fork's dumps: file name to (element type, dims).
pub struct Dumps {
    dir: PathBuf,
    dims: HashMap<String, (Element, [usize; 4])>,
}

/// The element type of a dump: f32 (F16 is widened by the dumper) or i32 (ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Element {
    F32,
    I32,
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
            let element = match ty {
                "f32" => Element::F32,
                "i32" => Element::I32,
                _ => return Err(format!("unsupported dump type in {line}").into()),
            };
            dims.insert(
                file.to_owned(),
                (element, [a.parse()?, b.parse()?, c.parse()?, d.parse()?]),
            );
        }
        Ok(Self { dir, dims })
    }

    /// Tensor `name` (occurrence `k` within the evaluation) of decode step `step`.
    pub fn get(
        &self,
        step: usize,
        name: &str,
        k: usize,
    ) -> Result<(Vec<f32>, [usize; 4]), Box<dyn Error>> {
        let (words, dims) = self.words(step, name, k, Element::F32)?;
        Ok((words.into_iter().map(f32::from_bits).collect(), dims))
    }

    /// An i32 tensor (expert ids), like [`Self::get`].
    pub fn get_i32(
        &self,
        step: usize,
        name: &str,
        k: usize,
    ) -> Result<(Vec<i32>, [usize; 4]), Box<dyn Error>> {
        let (words, dims) = self.words(step, name, k, Element::I32)?;
        Ok((words.into_iter().map(|w| w as i32).collect(), dims))
    }

    fn words(
        &self,
        step: usize,
        name: &str,
        k: usize,
        want: Element,
    ) -> Result<(Vec<u32>, [usize; 4]), Box<dyn Error>> {
        let file = if k == 0 {
            format!("p0-s{step}-{name}.bin")
        } else {
            format!("p0-s{step}-{name}.{k}.bin")
        };
        let &(element, dims) = self
            .dims
            .get(&file)
            .ok_or_else(|| format!("no dump {file}"))?;
        if element != want {
            return Err(format!("{file} holds {element:?}, not {want:?}").into());
        }
        let bytes = std::fs::read(self.dir.join(&file))?;
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(words.len(), dims.iter().product::<usize>(), "{file}");
        Ok((words, dims))
    }
}

/// The bit patterns of `v`, so a failed comparison shows the exact values.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
