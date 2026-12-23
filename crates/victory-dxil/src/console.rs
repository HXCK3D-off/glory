//! The title's console programs, translated ahead of time.
//!
//! A container from this title carries no bitcode: its `DXIL` chunk holds an
//! `XDAT` table whose tag-13 part is an `XBCH` container that inflates to an
//! `FSSM` image, and inside that is AMD RDNA 2 machine code (see
//! `docs/bringup-state.md` §25). Decoding and lifting that needs a translator
//! that cannot run on the device — it is Python, and it costs a quarter of a
//! second per shader — so the modules are baked on a host machine and dropped
//! beside the title, keyed by the container's own hash.
//!
//! This module is the device end of that bargain: it finds the module whose key
//! matches the container the title just bound and hands back the same
//! [`Translation`] the DXIL path produces, so nothing above it has to know which
//! road the module came by.
//!
//! Inert without a cache: a missing file is an ordinary error, and the caller
//! falls through to the DXIL path and then to a stand-in.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::{Stage, Translation};

/// The key a baked module is filed under: blake3 of the container's bytes.
///
/// The container, not the code: the bake is keyed by exactly the bytes the title
/// binds, so a container that differs by one byte in its metadata is a different
/// key and cannot silently pick up another program's module.
pub fn key(container: &[u8]) -> String {
    // The device's subgroup stage mask is part of the key. A module translated on a device without
    // vertex subgroups carries a substituted lane index, and serving it to a device that has them
    // would be a silent wrong answer -- the class of defect that has cost this crew the night.
    let mut hasher = blake3::Hasher::new();
    hasher.update(container);
    hasher.update(&crate::subgroup::subgroup_stages().to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

/// The baked module for this container, if the cache holds one.
pub fn module(container: &[u8], cache: &Path) -> Result<Translation> {
    let key = key(container);
    // Once, so the log says what this device looked up and under which mask: a key without the mask
    // beside it cannot be joined to the bake that wrote it.
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(
            key = %key,
            subgroup_stages = format_args!("0x{:08x}", crate::subgroup::subgroup_stages()),
            cache = %cache.display(),
            "baked-module: the key this device looks up, and the subgroup stage mask the key carries"
        );
    }
    module_named(&key, cache)
}

/// The baked module filed under one name, if the cache holds one.
///
/// A container is filed under its own hash. A program slice of a cached
/// pipeline record is not a container, and the title has no bytes for the bake
/// to hash: the slice begins with the 24 bytes that end the `FSSM` header of the
/// container it was built from, and that block names exactly one container in
/// the title's shader database. So the bake files the container's module under
/// the block's hex instead, and the slice selects its module by the block alone.
pub fn module_named(name: &str, cache: &Path) -> Result<Translation> {
    let path = cache.join(format!("{name}.spv"));
    let bytes = std::fs::read(&path).with_context(|| {
        format!("no baked module for {name} at {}", path.display())
    })?;
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        bail!(
            "{} is {} bytes, which is no SPIR-V module",
            path.display(),
            bytes.len()
        );
    }
    let mut words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|quad| u32::from_le_bytes(quad.try_into().expect("four bytes")))
        .collect();
    if words[0] != 0x0723_0203 {
        bail!(
            "{} starts {:08x}, not the SPIR-V magic",
            path.display(),
            words[0]
        );
    }
    // A baked module was written by the same converter, so it carries the same typed aliasing a
    // descriptor register can name: the pass runs on both roads to the driver.
    let _ = crate::unify_typed_aliases(&mut words);
    let stage = stage_of(&words)
        .with_context(|| format!("reading the stage out of {}", path.display()))?;
    let entry = crate::entry_point_name(&words)
        .with_context(|| format!("reading the entry point out of {}", path.display()))?;
    Ok(Translation {
        stage,
        entry,
        words,
    })
}

/// The stage a module names, from the execution model of its first entry point.
///
/// The bake writes one entry point per module, so the first is the only one the
/// pipeline can use; a module with none is not a program this host can bind.
fn stage_of(words: &[u32]) -> Result<Stage> {
    const OP_ENTRY_POINT: u32 = 15;
    const HEADER: usize = 5;
    let mut at = HEADER;
    while at < words.len() {
        let opcode = words[at] & 0xFFFF;
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        if opcode == OP_ENTRY_POINT && length >= 3 {
            return match words[at + 1] {
                0 => Ok(Stage::Vertex),
                1 => Ok(Stage::Hull),
                2 => Ok(Stage::Domain),
                3 => Ok(Stage::Geometry),
                4 => Ok(Stage::Pixel),
                5 => Ok(Stage::Compute),
                5267 => Ok(Stage::Amplification),
                5268 => Ok(Stage::Mesh),
                other => bail!("its entry point runs in execution model {other}"),
            };
        }
        at += length;
    }
    bail!("it names no entry point")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache_with(module: &[u32]) -> (tempfile::TempDir, Vec<u8>) {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let container = b"DXBC a container this host will look up".to_vec();
        let path = dir.path().join(format!("{}.spv", key(&container)));
        let bytes: Vec<u8> = module.iter().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("writing the baked module");
        (dir, container)
    }

    #[test]
    fn a_baked_module_is_found_by_the_container_it_was_baked_from() {
        let translation = crate::stand_in(Stage::Pixel, [0.1, 0.2, 0.3]).expect("a stand-in");
        let (dir, container) = cache_with(&translation.words);
        let found = module(&container, dir.path()).expect("the baked module");
        assert_eq!(found.stage, Stage::Pixel);
        assert_eq!(found.entry, translation.entry);
        assert_eq!(found.words, translation.words);
    }

    #[test]
    fn another_container_does_not_borrow_it() {
        let translation = crate::stand_in(Stage::Vertex, [0.4, 0.5, 0.6]).expect("a stand-in");
        let (dir, _) = cache_with(&translation.words);
        let error = module(b"DXBC a different container", dir.path()).expect_err("a miss");
        assert!(format!("{error:#}").contains("no baked module"));
    }

    #[test]
    fn a_file_that_is_not_a_module_is_refused_rather_than_read_as_words() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let container = b"DXBC whatever";
        std::fs::write(dir.path().join(format!("{}.spv", key(container))), b"nope")
            .expect("writing the file");
        let error = module(container, dir.path()).expect_err("refused");
        assert!(format!("{error:#}").contains("no SPIR-V module"));
    }
}
