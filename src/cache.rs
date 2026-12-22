//! Prefix pages carry the entire preceding token history in their key.
use anyhow::Result;
use blake3::{Hash, Hasher};
use serde::Serialize;
use std::{
    collections::VecDeque,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
pub const PAGE: usize = 32;

#[derive(Default, Serialize, Clone, Copy, Debug, PartialEq)]
pub struct Hits {
    pub ram: usize,
    pub disk: usize,
}
impl Hits {
    pub fn total(&self) -> usize {
        self.ram + self.disk
    }
}
pub struct Pages {
    root: PathBuf,
    ram: VecDeque<(Hash, Vec<u8>)>,
    limit: usize,
    quota: u64,
    bytes: usize,
    seed: Hasher,
}
/// Pages derive from private prompts. Keep other accounts out.
fn private_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}
impl Pages {
    pub fn new(
        root: PathBuf,
        ram: usize,
        disk: u64,
        stride: usize,
        model: Hash,
        backend: &str,
    ) -> Result<Self> {
        let mut seed = Hasher::new();
        seed.update(model.as_bytes()).update(backend.as_bytes());
        let bytes = stride * PAGE;
        if disk > 0 {
            private_dir(&root)?;
        }
        let cache = Self {
            root,
            ram: VecDeque::new(),
            limit: ram / bytes,
            quota: disk,
            bytes,
            seed,
        };
        if disk > 0 {
            cache.trim()?;
        }
        Ok(cache)
    }
    fn keys<'a>(&self, tokens: &'a [u32]) -> impl Iterator<Item = Hash> + use<'a> {
        let mut state = self.seed.clone();
        tokens.chunks(PAGE).map(move |block| {
            for id in block {
                state.update(&id.to_le_bytes());
            }
            state.finalize()
        })
    }
    fn remember(&mut self, key: Hash, data: &[u8]) {
        if self.limit == 0 {
            return;
        }
        if let Some(i) = self.ram.iter().position(|(k, _)| *k == key) {
            self.ram.remove(i);
        }
        self.ram.push_front((key, data.to_owned()));
        self.ram.truncate(self.limit);
    }
    fn path(&self, key: Hash) -> PathBuf {
        self.root.join(format!("{}.kv", key.to_hex()))
    }
    fn disk_read(&self, key: Hash, dst: &mut [u8]) -> Option<()> {
        if self.quota == 0 {
            return None;
        }
        let mut file = fs::File::open(self.path(key)).ok()?;
        if file.metadata().ok()?.len() != (dst.len() + 32) as u64 {
            return None;
        }
        let mut expected = [0; 32];
        file.read_exact(&mut expected).ok()?;
        file.read_exact(dst).ok()?;
        (blake3::keyed_hash(key.as_bytes(), dst).as_bytes() == &expected).then_some(())
    }
    pub fn restore(&mut self, prompt: &[u32], kv: &mut [u8]) -> Hits {
        let mut hits = Hits::default();
        if self.limit == 0 && self.quota == 0 {
            return hits;
        }
        // Always recompute at least the last token to recover its logits.
        let prefix = &prompt[..prompt.len().saturating_sub(1)];
        let stride = self.bytes / PAGE;
        for (i, (key, dst)) in self
            .keys(prefix)
            .zip(kv[..prefix.len() * stride].chunks_mut(self.bytes))
            .enumerate()
        {
            let count = dst.len() / stride;
            if let Some(i) = self.ram.iter().position(|(k, _)| *k == key) {
                let entry = self.ram.remove(i).unwrap();
                dst.copy_from_slice(&entry.1);
                self.ram.push_front(entry);
                hits.ram += count;
            } else if self.disk_read(key, dst).is_some() {
                if i < self.limit {
                    self.remember(key, dst);
                }
                hits.disk += count;
            } else {
                break;
            }
        }
        hits
    }
    fn insert(&mut self, index: usize, key: Hash, data: &[u8]) -> Result<bool> {
        if index < self.limit {
            self.remember(key, data);
        }
        if index as u64 * (self.bytes as u64 + 32) + (data.len() as u64 + 32) > self.quota {
            return Ok(false);
        }
        let mut file = tempfile::NamedTempFile::new_in(&self.root)?;
        file.write_all(blake3::keyed_hash(key.as_bytes(), data).as_bytes())?;
        file.write_all(data)?;
        file.persist(self.path(key))?;
        Ok(true)
    }
    pub fn save(
        &mut self,
        tokens: &[u32],
        kv: &[u8],
        skip: usize,
        prompt_len: usize,
    ) -> Result<()> {
        if self.limit == 0 && self.quota == 0 {
            return Ok(());
        }
        let mut changed = false;
        let edge = prompt_len.saturating_sub(1);
        let full = tokens.len() / PAGE * PAGE;
        for (i, (key, data)) in self
            .keys(&tokens[..full])
            .zip(kv.chunks_exact(self.bytes))
            .enumerate()
            .skip(skip / PAGE)
        {
            changed |= self.insert(i, key, data)?;
        }
        // Keep the prompt boundary even if generation later filled the same page.
        // On a repeat request we can run just one token to recover fresh logits.
        if edge > skip && !edge.is_multiple_of(PAGE) {
            let i = edge / PAGE;
            let key = self.keys(&tokens[..edge]).last().unwrap();
            changed |= self.insert(i, key, &kv[i * self.bytes..edge * (self.bytes / PAGE)])?;
        }
        if changed {
            self.trim()?;
        }
        Ok(())
    }
    fn trim(&self) -> Result<()> {
        let mut files = vec![];
        let mut total = 0;
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_none_or(|x| x != "kv") || !entry.file_type()?.is_file() {
                continue;
            }
            let meta = entry.metadata()?;
            total += meta.len();
            files.push((meta.modified()?, meta.len(), path));
        }
        files.sort();
        for (_, bytes, path) in files {
            if total <= self.quota {
                break;
            }
            if fs::remove_file(path).is_ok() {
                total -= bytes;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn divergence_restart_and_corruption() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache =
            |model| Pages::new(dir.path().into(), 1024, 1024, 2, blake3::hash(model), "cpu");
        let mut a = cache(b"a")?;
        let data = [11; 192];
        let mut ids = [9; 97];
        a.save(&ids, &data, 0, 97)?;
        let mut dst = [0; 192];
        assert_eq!(a.restore(&ids, &mut dst).ram, 96);
        assert_eq!(dst, data);
        assert_eq!(cache(b"b")?.restore(&ids, &mut dst).total(), 0);
        ids[45] = 2;
        assert_eq!(cache(b"a")?.restore(&ids, &mut dst).disk, 32);
        assert_eq!(a.restore(&ids[..32], &mut dst).total(), 0);
        fs::write(a.path(a.keys(&ids).next().unwrap()), [4; 96])?;
        assert_eq!(cache(b"a")?.restore(&ids, &mut dst).total(), 0);
        Ok(())
    }
    #[test]
    fn partial_prompt_survives_generated_page_and_restart() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = || {
            Pages::new(
                dir.path().into(),
                1024,
                1024,
                1,
                blake3::hash(b"m"),
                "metal",
            )
        };
        let mut c = cache()?;
        let mut tokens = [1; 96];
        let data = std::array::from_fn::<u8, 96, _>(|i| i as u8);
        c.save(&tokens, &data, 0, 46)?;
        let mut dst = [255; 96];
        assert_eq!(c.restore(&tokens[..46], &mut dst).ram, 45);
        assert_eq!(dst[..45], data[..45]);
        assert_eq!(dst[45], 255);
        assert_eq!(cache()?.restore(&tokens[..46], &mut dst).disk, 45);
        tokens[43] = 2;
        assert_eq!(c.restore(&tokens[..46], &mut dst).total(), 32);
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn pages_are_private() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("prefix");
        let mut c = Pages::new(root.clone(), 0, 64, 1, blake3::hash(b"m"), "metal")?;
        c.save(&[1; 65], &[0; 64], 0, 65)?;
        let mode = |path: &Path| fs::metadata(path).map(|m| m.permissions().mode() & 0o777);
        assert_eq!(mode(&root)?, 0o700);
        for page in fs::read_dir(&root)? {
            assert_eq!(mode(&page?.path())?, 0o600);
        }
        Ok(())
    }
    #[test]
    fn disk_bound() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = Pages::new(dir.path().into(), 0, 64, 1, blake3::hash(b"m"), "metal")?;
        c.save(&[1; 65], &[0; 64], 0, 65)?;
        c.save(&[2; 65], &[0; 64], 0, 65)?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
}
