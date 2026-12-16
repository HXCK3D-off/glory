//! The operating system, told once: where tools live, how a child is started,
//! and which directories this panel manages.
//!
//! Every path decision is a pure function over the environment and a home
//! directory, so the tests can build a Windows-shaped answer on Linux (and the
//! CI, which runs on Windows, can build a Linux-shaped one).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The two hosts the launcher runs on. Named rather than `cfg!`-checked at each
/// call site because the command lines differ and a test needs both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Os {
    Linux,
    Windows,
    Mac,
}

impl Os {
    pub fn here() -> Os {
        if cfg!(target_os = "windows") {
            Os::Windows
        } else if cfg!(target_os = "macos") {
            Os::Mac
        } else {
            Os::Linux
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Os::Linux => "linux",
            Os::Windows => "windows",
            Os::Mac => "macos",
        }
    }

    pub fn exe(self, name: &str) -> String {
        if self == Os::Windows {
            format!("{name}.exe")
        } else {
            name.to_string()
        }
    }
}

/// The home directory, from the variable the platform sets.
pub fn home() -> PathBuf {
    let key = if Os::here() == Os::Windows {
        "USERPROFILE"
    } else {
        "HOME"
    };
    std::env::var_os(key)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Everything this panel installs into, and nothing else on the machine.
/// `~/.victory` holds the settings, the SDK and JDK it fetched, and the logs.
pub fn managed_root() -> PathBuf {
    home().join(".victory")
}

pub fn managed_sdk() -> PathBuf {
    managed_root().join("sdk")
}

pub fn managed_jdk() -> PathBuf {
    managed_root().join("jdk")
}

pub fn logs_dir() -> PathBuf {
    managed_root().join("logs")
}

pub fn config_file() -> PathBuf {
    managed_root().join("launcher.conf")
}

/// The library the shader translator needs, and the search this project's own
/// scripts make for it: LLVM's directory, or the Python `clang` package's.
pub fn libclang_candidates(home: &Path, sdk: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![
        PathBuf::from("/usr/lib/llvm-19/lib"),
        PathBuf::from("/usr/lib/llvm-18/lib"),
        PathBuf::from("/usr/lib/llvm-17/lib"),
        PathBuf::from("/usr/lib/llvm-16/lib"),
        PathBuf::from("/usr/local/opt/llvm/lib"),
        PathBuf::from("/opt/homebrew/opt/llvm/lib"),
        PathBuf::from("/usr/lib/llvm/lib"),
    ];
    candidates.push(home.join(".local/lib"));
    candidates.push(home.join(".victory/tools/lib"));
    candidates.push(sdk.join("ndk-bundle/toolchains/llvm/prebuilt/linux-x86_64/bin"));
    candidates
}

/// True when `dir` holds `name` plus the `.so`/`.dylib`/`.dll` suffix that
/// platform uses.
pub fn holds_library(dir: &Path, name: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for suffix in ["so", "dylib", "dll"] {
        let path = dir.join(format!("{name}.{suffix}"));
        if path.is_file() {
            return Some(path);
        }
        // A versioned soname: libclang.so.18.1
        let prefix = format!("{name}.{suffix}.");
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let file = entry.file_name().to_string_lossy().to_string();
                if file.starts_with(&prefix) {
                    return Some(entry.path());
                }
            }
        }
    }
    None
}

/// The executable names a tool has on a platform: Windows also runs `.cmd` and
/// `.bat` shims, which is how rustup and the SDK install it.
pub fn program_names(os: Os, name: &str) -> Vec<String> {
    if os == Os::Windows {
        vec![
            format!("{name}.exe"),
            format!("{name}.cmd"),
            format!("{name}.bat"),
            name.to_string(),
        ]
    } else {
        vec![name.to_string()]
    }
}

/// The directories a program is looked for in, in order: what this tool
/// manages, then PATH, then the platform's own install locations.
pub fn search_order(managed: &[PathBuf], path: Vec<PathBuf>, defaults: &[PathBuf]) -> Vec<PathBuf> {
    let mut directories: Vec<PathBuf> = managed.to_vec();
    directories.extend(path);
    directories.extend_from_slice(defaults);
    directories
}

/// PATH, split, exactly as the shell handed it over.
pub fn path_dirs() -> Vec<PathBuf> {
    std::env::var_os("PATH")
        .map(|value| std::env::split_paths(&value).collect())
        .unwrap_or_default()
}

/// Where a program is in an explicit directory list, searched in that order.
pub fn find_program(name: &str, directories: &[PathBuf]) -> Option<PathBuf> {
    let names = program_names(Os::here(), name);
    for directory in directories {
        for candidate in &names {
            let path = directory.join(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// Where a tool is, searching PATH and then this panel's own directories.
pub fn which(name: &str, extra: &[PathBuf]) -> Option<PathBuf> {
    let os = Os::here();
    let names: Vec<String> = program_names(os, name);
    let mut directories: Vec<PathBuf> = path_dirs();
    directories.extend_from_slice(extra);
    for directory in directories {
        for candidate in &names {
            let path = directory.join(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// Runs a program and returns its combined output, or why it did not run. `rustc`
/// and `cargo` answer for the directory's toolchain. `rustc` and `cargo` answer for the toolchain the
/// directory selects, which is how a repository's `rust-toolchain.toml` pins
/// the version: run from outside the checkout they report another toolchain.
pub fn capture_in(program: &Path, args: &[&str], directory: Option<&Path>) -> Result<String, String> {
    let mut command = Command::new(program);
    if let Some(directory) = directory {
        command.current_dir(directory);
    }
    command.args(args);
    hide_window(&mut command);
    match command.output() {
        Ok(output) => {
            let mut text = String::from_utf8_lossy(&output.stdout).to_string();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Ok(text)
        }
        Err(error) => Err(format!("{}: {error}", program.display())),
    }
}

/// The first non-empty line of a tool's version output, for a row to show.
pub fn first_line(text: &str) -> Option<String> {
    text.lines()
        .map(|line| line.trim())
        .find(|line| !line.is_empty())
        .map(|line| line.to_string())
}

/// On Windows every child of a GUI-ish process otherwise flashes a console.
pub fn hide_window(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

/// The PATH a child gets: this panel's managed directories first, then whatever
/// the shell had. That is what lets `scripts/build-android.sh` find the NDK and
/// the JDK we installed even though the user's shell has neither.
pub fn child_path(prefixes: &[PathBuf]) -> OsString {
    let mut parts: Vec<PathBuf> = prefixes
        .iter()
        .filter(|path| path.is_dir())
        .cloned()
        .collect();
    if let Some(existing) = std::env::var_os("PATH") {
        parts.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(parts).unwrap_or_else(|_| OsString::new())
}

/// True when the directory holds a `bin/java` (or `bin/java.exe`).
pub fn looks_like_jdk(dir: &Path) -> bool {
    dir.join("bin").join(Os::here().exe("java")).is_file()
}

/// The newest entry of `dir` by version-ish name: `27.2.12479018` sorts after
/// `26.3.1` when compared as numbers, not as text.
pub fn newest_version_dir(dir: &Path) -> Option<PathBuf> {
    let mut entries: Vec<(Vec<u64>, PathBuf)> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            (version_numbers(&name), entry.path())
        })
        .collect();
    entries.sort();
    entries.pop().map(|(_, path)| path)
}

/// `27.2.12479018` -> `[27, 2, 12479018]`; anything else keeps the numbers it
/// has, in order, so `jdk-21.0.2+13` still compares sensibly.
pub fn version_numbers(text: &str) -> Vec<u64> {
    let mut numbers = Vec::new();
    let mut current = String::new();
    for character in text.chars() {
        if character.is_ascii_digit() {
            current.push(character);
        } else if !current.is_empty() {
            numbers.push(current.parse().unwrap_or(0));
            current.clear();
        }
    }
    if !current.is_empty() {
        numbers.push(current.parse().unwrap_or(0));
    }
    numbers
}

/// The major version of a Java home or of `java -version` output.
pub fn java_major(text: &str) -> Option<u32> {
    let quoted = text.split('"').nth(1).unwrap_or(text);
    let first = quoted.split(['.', '_', '-', '+']).next()?.trim();
    let major: u32 = first.parse().ok()?;
    if major == 1 {
        // 1.8.0_392 is Java 8.
        let second = quoted.split(['.', '_', '-', '+']).nth(1)?;
        return second.parse().ok();
    }
    Some(major)
}

/// True when Gradle 8.14 will run on it: 17 through 24, which is what
/// `scripts/android/env.ps1` resolves.
pub fn java_usable(major: u32) -> bool {
    (17..=24).contains(&major)
}

/// The label a directory's `source.properties` gives, when it has one: the NDK
/// and every SDK package announce their own revision there.
pub fn property(path: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        if let Some((name, value)) = line.split_once('=') {
            if name.trim() == key {
                return Some(value.trim().to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_sort_as_numbers_not_as_text() {
        let dir = std::env::temp_dir().join(format!("version-sort-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["27.2.12479018", "26.3.1", "9.0.0"] {
            std::fs::create_dir_all(dir.join(name)).unwrap();
        }
        let newest = newest_version_dir(&dir).unwrap();
        assert_eq!(newest.file_name().unwrap(), "27.2.12479018");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn java_versions_are_read_from_the_line_java_writes() {
        assert_eq!(
            java_major("openjdk version \"21.0.4\" 2024-07-16"),
            Some(21)
        );
        assert_eq!(java_major("java version \"1.8.0_392\""), Some(8));
        assert_eq!(java_major("openjdk version \"17\" 2021-09-14"), Some(17));
        assert_eq!(java_major("not a version"), None);
        assert!(java_usable(17));
        assert!(java_usable(24));
        assert!(!java_usable(25), "Gradle 8.14 refuses newer than 24");
        assert!(!java_usable(11));
    }

    #[test]
    fn a_jdk_is_a_directory_with_bin_java() {
        let dir = std::env::temp_dir().join(format!("jdk-look-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin").join(Os::here().exe("java")), b"").unwrap();
        assert!(looks_like_jdk(&dir));
        assert!(!looks_like_jdk(&dir.join("bin")));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_managed_folder_is_searched_before_path() {
        let base = std::env::temp_dir().join(format!("order-{}", std::process::id()));
        let managed = base.join("managed");
        let on_path = base.join("path");
        let default = base.join("default");
        for directory in [&managed, &on_path, &default] {
            std::fs::create_dir_all(directory).unwrap();
            std::fs::write(directory.join(Os::here().exe("cmake")), b"").unwrap();
        }
        let order = search_order(&[managed.clone()], vec![on_path.clone()], &[default.clone()]);
        assert_eq!(order, vec![managed.clone(), on_path, default]);
        assert_eq!(find_program("cmake", &order), Some(managed.join(Os::here().exe("cmake"))));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn a_search_order_that_misses_every_directory_finds_nothing() {
        let missing = std::env::temp_dir().join(format!("absent-{}", std::process::id()));
        assert!(find_program("cmake", &[missing]).is_none());
    }

    #[test]
    fn windows_looks_for_the_exe_then_the_cmd_shim() {
        assert_eq!(
            program_names(Os::Windows, "cargo"),
            vec!["cargo.exe", "cargo.cmd", "cargo.bat", "cargo"]
        );
        assert_eq!(program_names(Os::Linux, "cargo"), vec!["cargo"]);
        assert_eq!(program_names(Os::Mac, "cargo"), vec!["cargo"]);
    }

    #[test]
    fn a_library_is_found_with_any_of_the_three_suffixes() {
        let dir = std::env::temp_dir().join(format!("libclang-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("libclang.so.18.1"), b"").unwrap();
        assert!(holds_library(&dir, "libclang").is_some());
        std::fs::remove_dir_all(&dir).ok();
        let empty = std::env::temp_dir().join(format!("libclang-empty-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        assert!(holds_library(&empty, "libclang").is_none());
        std::fs::remove_dir_all(&empty).ok();
    }

    #[test]
    fn a_property_is_read_from_the_packages_own_file() {
        let dir = std::env::temp_dir().join(format!("properties-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("source.properties"),
            "Pkg.Desc = Android NDK\nPkg.Revision = 27.2.12479018\n",
        )
        .unwrap();
        assert_eq!(
            property(&dir.join("source.properties"), "Pkg.Revision").as_deref(),
            Some("27.2.12479018")
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
