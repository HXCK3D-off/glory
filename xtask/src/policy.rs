//! Rule #1, statically: the repository only ever contains small text files
//! that we wrote. See docs/asset-policy.md.
//!
//! This is an allowlist, not a blocklist: a file passes only if its name is
//! on the list, it is not too big, it is text, and it does not smuggle data
//! inside text (long hex/base64 runs).

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

// (The translator's one file is 570 KiB of source.)
const MAX_FILE_SIZE: usize = 640 * 1024;
const MAX_ENCODED_RUN: usize = 512;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "txt", "lock", "yml", "yaml", "json", "hlsl", "hlsli", "ps1", "cmd", "sh",
    // The Android host's Gradle project: build scripts and their configuration
    // are source we wrote, and the manifest and resources are text.
    "kts", "properties", "xml", "bat",
    // Icons: our own vector artwork for the app and the README. Text, under the
    // same detectors as everything else (no binaries, no long encoded runs), and
    // the one thing GitHub renders inline without a bitmap in the tree.
    "svg",
    // Tools we wrote for the bring-up: the state document's generator, and the
    // launcher's acceptance script keeps its own helpers beside it.
    "py",
    // The launcher is ordinary Java source, and the NDK build takes a CMake
    // toolchain file; both are text we wrote.
    "java", "cmake",
    // The loader is C++ we wrote, and its two measurement tools are C: the
    // `Probe/` target of the FEX fork, in the tree since 2026-12-22 so a change
    // to it is a diff rather than an untracked file in a scratch worktree.
    "cpp", "c", "h",
];
const ALLOWED_NAMES: &[&str] = &[
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".victory-root",
    "pre-commit",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    // Gradle's own launcher script, which has no extension, and the placeholders
    // that keep empty directories in the tree.
    "gradlew",
    ".gitkeep",
];

/// Paths explicitly exempted, with a reason. Keep this list as short as
/// possible: every entry is a promise that the file holds no game data.
const EXCEPTIONS: &[(&str, &str)] = &[
    (
        "crates/victory-formats/src/bcpack-tables.bin",
        "the BCPack format's constant tables: nothing decodes without them and they cannot be derived (owner's decision, 2026-11-23; docs/asset-policy.md)",
    ),
    (
        "crates/victory-dxil/shaders/tri_vs.dxil",
        "our own shader, compiled from `crates/victory-dxil/shaders/tri.hlsl` beside it with `dxc -T vs_6_0 -E vs_main`; it is the fixture the translator is tested with and the pair the Android host draws, and it holds no game data (docs/asset-policy.md)",
    ),
    (
        "crates/victory-dxil/shaders/tri_ps.dxil",
        "our own shader, compiled from `crates/victory-dxil/shaders/tri.hlsl` beside it with `dxc -T ps_6_0 -E ps_main`; it is the fixture the translator is tested with and the pair the Android host draws, and it holds no game data (docs/asset-policy.md)",
    ),
    (
        "android/gradle/wrapper/gradle-wrapper.jar",
        "Gradle's own bootstrap jar (43 KiB, SHA-256 recorded in docs/asset-policy.md), so `./gradlew` builds the APK without a system Gradle; it is third-party tooling, not data, and nothing else in the tree is a jar",
    ),
];

/// Paths over the source-size limit, with a reason. An entry here forgives `MAX_FILE_SIZE` and
/// **nothing else**: every other check still runs, because a file exempted for its length is still
/// a file that must hold no game data.
const SIZE_EXCEPTIONS: &[(&str, &str)] = &[
    (
        "docs/bringup-state.md",
        "the bring-up record, written by this crew: prose we wrote, no game data, and already 829 KiB at the base commit e9a7a4d, so the size check predates it. It is not to be split -- the record is the point, and a document assembled from fragments stops being one (owner's decision, 2026-12-15; docs/asset-policy.md)",
    ),
    (
        "crates/victory-gpu/src/vulkan/frame.rs",
        "the Vulkan host's frame source: Rust we wrote, no game data -- the 688-byte captured state stream this check found was removed on 2026-12-15 and its test now builds its own. THIS ENTRY IS TEMPORARY: the file is 862 KiB, and the split into submodules (frame loop and present, descriptors, the draw path, the censuses, the lowering hooks) is the next commit, which removes this entry (owner's decision, 2026-12-15; docs/asset-policy.md)",
    ),
    (
        "loader/loader.cpp",
        "the loader: C++ we wrote, one translation unit on purpose (PE mapping, the import stubs, the HLE arms, the content path, the frame handoff), 1.6 MiB and no game data. It is not to be split: the arms are one dispatch table and the file is read as one document. It was untracked in a scratch worktree until 2026-12-22, which is why work on it kept being lost (owner's decision, 2026-12-22; docs/asset-policy.md)",
    ),
];

/// Signatures of formats that must never be committed.
const FORBIDDEN_MAGIC: &[(&[u8], &str)] = &[
    (b"MZ", "PE executable"),
    (b"DXBC", "shader container"),
    (b"DDS ", "DDS texture"),
    (b"RIFF", "RIFF (audio/video)"),
    (b"BC\xC0\xDE", "LLVM bitcode"),
    (b"Microsoft C/C++ MSF", "PDB"),
    (b"!<arch>", "library archive"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xBC\xAF", "7-zip"),
    (b"MSCF", "cabinet"),
    (b"\xD0\xCF\x11\xE0", "MSI/OLE"),
];

pub fn run(root: &Path, staged: bool) -> Result<()> {
    let files = list_files(root, staged)?;
    // An exception whose file is not in the tree is not an exception: it means
    // the file was ignored or deleted, and the failure would only show up in a
    // fresh clone. `--staged` sees a partial set, so only the whole tree is
    // checked.
    if !staged {
        for (path, _) in EXCEPTIONS.iter().chain(SIZE_EXCEPTIONS.iter()) {
            if !files.iter().any(|file| file == path) {
                bail!("{path} is a documented exception, but it is not in the tree");
            }
        }
    }
    let mut violations = Vec::new();
    for path in &files {
        let content = if staged {
            let out = Command::new("git")
                .args(["show", &format!(":{path}")])
                .current_dir(root)
                .output()?;
            if !out.status.success() {
                continue; // deleted in the index
            }
            out.stdout
        } else {
            match std::fs::read(root.join(path)) {
                Ok(c) => c,
                Err(_) => continue,
            }
        };
        for problem in check(path, &content) {
            if forgiven(path, content.len(), &problem) {
                continue;
            }
            violations.push(format!("{path}: {problem}"));
        }
    }
    if violations.is_empty() {
        println!("asset policy: {} files ok", files.len());
        return Ok(());
    }
    for v in &violations {
        eprintln!("POLICY: {v}");
    }
    bail!(
        "{} asset-policy violation(s). Nothing from the game may be committed; \
         see docs/asset-policy.md",
        violations.len()
    )
}

fn list_files(root: &Path, staged: bool) -> Result<Vec<String>> {
    let git = |args: &[&str]| -> Result<Option<Vec<String>>> {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .context("running git")?;
        if !out.status.success() {
            return Ok(None);
        }
        Ok(Some(
            out.stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
                .collect(),
        ))
    };
    if staged {
        return git(&[
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMR",
            "-z",
        ])?
        .context("--staged needs a git repository");
    }
    if let Some(mut tracked) = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])? {
        tracked.sort();
        tracked.dedup();
        return Ok(tracked);
    }
    // Not a git repository: walk everything except build output.
    Ok(walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| !matches!(e.file_name().to_str(), Some("target" | ".git")))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            e.path()
                .strip_prefix(root)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
        })
        .collect())
}

/// All problems with one file. Pure, for testing.
/// The one problem an entry in `EXCEPTIONS` forgives.
fn size_problem(bytes: usize) -> String {
    format!("{bytes} bytes exceeds the {MAX_FILE_SIZE}-byte limit")
}

/// Whether this problem is forgiven for this path.
///
/// An entry in `EXCEPTIONS` forgives the **size limit and nothing else**: the hex/base64 run, the
/// literal-run check, the magic-signature check and the NUL check are what this policy exists for,
/// and a file exempted for its length still has to pass them. Letting an entry switch those off
/// would have disabled, for the repository's largest file, the detector that found the 688 bytes of
/// the title's pipeline-state stream.
fn forgiven(path: &str, bytes: usize, problem: &str) -> bool {
    if EXCEPTIONS.iter().any(|(exempt, _)| *exempt == path) {
        return true;
    }
    problem == size_problem(bytes) && SIZE_EXCEPTIONS.iter().any(|(exempt, _)| *exempt == path)
}

pub fn check(path: &str, content: &[u8]) -> Vec<String> {
    let mut problems = Vec::new();
    let name = path.rsplit('/').next().unwrap_or(path);
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    let allowed = ALLOWED_NAMES.contains(&name)
        || ext
            .as_deref()
            .is_some_and(|e| ALLOWED_EXTENSIONS.contains(&e));
    if !allowed {
        problems.push("file type not on the allowlist".to_owned());
    }
    if content.len() > MAX_FILE_SIZE {
        problems.push(size_problem(content.len()));
    }
    for (magic, what) in FORBIDDEN_MAGIC {
        if content.starts_with(magic) {
            problems.push(format!("looks like a {what}"));
        }
    }
    if content.contains(&0) {
        problems.push("binary content (NUL bytes)".to_owned());
    } else if let Some(run) = longest_encoded_run(content)
        && run > MAX_ENCODED_RUN
    {
        problems.push(format!("{run}-character hex/base64 run (embedded data?)"));
    } else {
        let digits = longest_hex_literal_run(content);
        if digits > MAX_ENCODED_RUN {
            problems.push(format!(
                "{digits} hex digits in one run of \\x/0x literals (embedded data?)"
            ));
        }
    }
    problems
}

/// Longest run of characters that could be hex or base64 payload.
fn longest_encoded_run(content: &[u8]) -> Option<usize> {
    let is_payload = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    content.split(|b| !is_payload(b)).map(<[u8]>::len).max()
}

/// Most hex digits in `\xNN` escapes or `0x` literals with only commas,
/// whitespace or backslashes between them: a byte string or `xxd -i` array,
/// which `longest_encoded_run` sees as many 3- or 4-character runs.
/// shortcut: decimal arrays (`[77, 90, ...]`) still pass, add a literal count if one shows up.
fn longest_hex_literal_run(content: &[u8]) -> usize {
    let (mut i, mut run, mut longest) = (0, 0, 0);
    while i < content.len() {
        match &content[i..] {
            [b'\\' | b'0', b'x' | b'X', rest @ ..] => {
                let len = rest
                    .iter()
                    .take_while(|b| b.is_ascii_hexdigit() || **b == b'_')
                    .count();
                run += rest[..len].iter().filter(|b| b.is_ascii_hexdigit()).count();
                longest = longest.max(run);
                // Skip a type suffix such as `u8` or `u32`.
                let suffix = rest[len..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric())
                    .count();
                i += 2 + len + suffix;
            }
            [b, ..] if matches!(b, b',' | b'\\') || b.is_ascii_whitespace() => i += 1,
            _ => {
                run = 0;
                i += 1;
            }
        }
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::{check, forgiven, size_problem, EXCEPTIONS, MAX_FILE_SIZE, SIZE_EXCEPTIONS};

    /// Enforces the policy wherever tests run, even in clones without the hook.
    #[test]
    fn repository_passes_policy() {
        super::run(&crate::workspace_root(), false).unwrap();
    }

    #[test]
    fn accepts_source() {
        assert!(check("crates/x/src/lib.rs", b"fn main() {}\n").is_empty());
        assert!(check(".gitignore", b"/target/\n").is_empty());
        assert!(check(".githooks/pre-commit", b"#!/bin/sh\n").is_empty());
    }

    #[test]
    fn rejects_game_like_files() {
        assert!(!check("assets/tex.dds", b"DDS \x7c\0\0\0").is_empty());
        assert!(
            !check("notes.txt", b"MZ\x90\0").is_empty(),
            "magic wins over extension"
        );
        assert!(
            !check("data.bin", b"hello").is_empty(),
            "extension not allowed"
        );
        assert!(
            !check("a.rs", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
    }

    #[test]
    fn rejects_data_smuggled_into_text() {
        let blob = format!("const DATA: &str = \"{}\";", "A1".repeat(400));
        assert!(!check("src/blob.rs", blob.as_bytes()).is_empty());
    }

    /// Synthetic bytes, never game data.
    fn synthetic(n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(|i| (i * 37 + 11) % 256)
    }

    #[test]
    fn rejects_data_smuggled_as_an_escaped_byte_string() {
        // 4096 bytes as one unbroken `\xNN` hex run, the shape a byte-string
        // literal of copied data takes.
        let esc: String = synthetic(4096).map(|b| format!("\\x{b:02x}")).collect();
        let src = format!("pub const DATA: &[u8] = b\"{esc}\";\n");
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of \\x-escaped hex passed",
            src.len()
        );
    }

    #[test]
    fn rejects_data_smuggled_as_a_hex_byte_array() {
        // `xxd -i` style: 4096 bytes as hex literals.
        let lits: Vec<String> = synthetic(4096).map(|b| format!("0x{b:02x}")).collect();
        let src = format!("pub const DATA: [u8; 4096] = [{}];\n", lits.join(", "));
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of hex array passed",
            src.len()
        );
        // A short constant table, like the 16-entry ones in the tree, stays legal.
        let table: Vec<String> = synthetic(16).map(|w| format!("0x{w:08x}_u32")).collect();
        let src = format!(
            "const T: [u32; 16] = [\n    {},\n];\n",
            table.join(",\n    ")
        );
        assert!(check("src/table.rs", src.as_bytes()).is_empty());
    }

    /// A size exemption forgives the size limit and nothing else; a data exemption still forgives
    /// everything, which is the promise its reason makes.
    #[test]
    fn a_size_exemption_forgives_only_the_size_limit() {
        let sized = "crates/victory-gpu/src/vulkan/frame.rs";
        assert!(SIZE_EXCEPTIONS.iter().any(|(path, _)| *path == sized));
        assert!(!EXCEPTIONS.iter().any(|(path, _)| *path == sized));
        let big = MAX_FILE_SIZE + 1;
        assert!(forgiven(sized, big, &size_problem(big)));
        assert!(
            !forgiven(sized, big, "800-character hex/base64 run (embedded data?)"),
            "a size exemption must not forgive smuggled data"
        );
        assert!(!forgiven("crates/x/src/lib.rs", big, &size_problem(big)));

        // The data kind keeps its old meaning: it forgives every check.
        let data = "crates/victory-dxil/shaders/tri_vs.dxil";
        assert!(EXCEPTIONS.iter().any(|(path, _)| *path == data));
        assert!(forgiven(data, 4096, "looks like a shader container"));

        // And the encoded-run check still fires on the size-exempt path, so the forgiveness above
        // is the only thing between that file and the size limit.
        let smuggled = format!("let s = \"{}\";", "ab".repeat(400));
        assert!(
            check(sized, smuggled.as_bytes())
                .iter()
                .any(|problem| problem.contains("embedded data")),
            "the encoded-run check must still fire on a size-exempt file"
        );
    }
}
