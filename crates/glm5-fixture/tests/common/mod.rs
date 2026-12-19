//! Readers shared by the component tests: the fork's op dumps (`tools/glm5-ref/dump_ops.sh`).

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};

/// The fork's dumps: file name to (dims, values).
pub struct Dumps {
    dir: PathBuf,
    dims: HashMap<String, [usize; 4]>,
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
            let [file, _, "f32", a, b, c, d] = f[..] else {
                return Err(format!("bad manifest line {line}").into());
            };
            dims.insert(
                file.to_owned(),
                [a.parse()?, b.parse()?, c.parse()?, d.parse()?],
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
        let file = if k == 0 {
            format!("p0-s{step}-{name}.bin")
        } else {
            format!("p0-s{step}-{name}.{k}.bin")
        };
        let dims = *self
            .dims
            .get(&file)
            .ok_or_else(|| format!("no dump {file}"))?;
        let bytes = std::fs::read(self.dir.join(&file))?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(values.len(), dims.iter().product::<usize>(), "{file}");
        Ok((values, dims))
    }
}

/// The bit patterns of `v`, so a failed comparison shows the exact values.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
