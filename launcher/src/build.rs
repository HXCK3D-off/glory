//! The commands, as data.
//!
//! The APK is not assembled here: `scripts/build-android.sh` /
//! `build-android.ps1` build the native library for aarch64, stage and strip it,
//! check the 16 KB page alignment and the exported `android_main`, and then run
//! Gradle. A button that called `gradlew` directly would skip all four checks,
//! so this file builds the script's own command line.
//!
//! Every command line is pure data, so Windows and Linux can both be asserted
//! on any machine.

use std::path::{Path, PathBuf};

use crate::settings::{Library, Variant};
use crate::sys::Os;

/// A command line as data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandLine {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
}

impl CommandLine {
    pub fn show(&self) -> String {
        let mut parts = vec![quote(&self.program)];
        for argument in &self.args {
            parts.push(quote(argument));
        }
        parts.join(" ")
    }

    pub fn command(&self) -> std::process::Command {
        let mut command = std::process::Command::new(&self.program);
        command.args(&self.args).current_dir(&self.cwd);
        command
    }
}

/// A program or argument as a person would type it: quoted only when it holds
/// a space or a quote, so a copied line runs as it reads.
fn quote(value: &str) -> String {
    if value.contains(' ') || value.contains('"') {
        format!("\"{}\"", value.replace('"', "\\\""))
    } else {
        value.to_string()
    }
}

/// The APK: the project's script, with the variant and the library profile.
pub fn apk_command(os: Os, repo: &Path, variant: Variant, library: Library) -> CommandLine {
    match os {
        Os::Windows => {
            let mut args = vec![
                "-NoProfile".to_string(),
                "-ExecutionPolicy".to_string(),
                "Bypass".to_string(),
                "-File".to_string(),
                "scripts/build-android.ps1".to_string(),
                "-Assemble".to_string(),
            ];
            if variant == Variant::Release {
                args.push("-Release".to_string());
            }
            if library == Library::Diagnostics {
                args.push("-Diagnostics".to_string());
            }
            CommandLine {
                program: "powershell".into(),
                args,
                cwd: repo.to_path_buf(),
            }
        }
        _ => {
            let mut args = vec![
                "scripts/build-android.sh".to_string(),
                "--assemble".to_string(),
            ];
            if variant == Variant::Release {
                args.push("--release".to_string());
            }
            if library == Library::Diagnostics {
                args.push("--diagnostics".to_string());
            }
            CommandLine {
                program: "bash".into(),
                args,
                cwd: repo.to_path_buf(),
            }
        }
    }
}

/// The workspace's own test command, with the arguments the Settings pane holds.
pub fn test_command(repo: &Path, arguments: &str) -> CommandLine {
    let mut args = vec!["test".to_string()];
    args.extend(split_args(arguments));
    CommandLine {
        program: "cargo".into(),
        args,
        cwd: repo.to_path_buf(),
    }
}

/// Gradle's clean, and nothing else: the library and the APK's build folder are
/// removed by the caller, which reports every path it deletes.
pub fn gradle_clean_command(os: Os, repo: &Path) -> CommandLine {
    match os {
        Os::Windows => CommandLine {
            program: "cmd".into(),
            args: vec!["/C".into(), "gradlew.bat".into(), "--no-daemon".into(), "clean".into()],
            cwd: repo.join("android"),
        },
        _ => CommandLine {
            program: "bash".into(),
            args: vec!["gradlew".into(), "--no-daemon".into(), "clean".into()],
            cwd: repo.join("android"),
        },
    }
}

/// Splits a command-line string the way a shell would for the simple case:
/// whitespace separates, and single or double quotes keep a run together.
pub fn split_args(text: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for character in text.chars() {
        match (quote, character) {
            (Some(open), character) if character == open => quote = None,
            (Some(_), character) => current.push(character),
            (None, '"') | (None, '\'') => quote = Some(character),
            (None, character) if character.is_whitespace() => {
                if !current.is_empty() {
                    args.push(std::mem::take(&mut current));
                }
            }
            (None, character) => current.push(character),
        }
    }
    if !current.is_empty() {
        args.push(current);
    }
    args
}

/// Where the script leaves the APK, for each variant.
pub fn apk_path(repo: &Path, variant: Variant) -> PathBuf {
    let (folder, name) = match variant {
        Variant::Debug => ("debug", "app-debug.apk"),
        Variant::Release => ("release", "app-release.apk"),
    };
    repo.join("android/app/build/outputs/apk")
        .join(folder)
        .join(name)
}

/// The other name a variant's APK can carry. Without `VICTORY_KEYSTORE`,
/// `android/app/build.gradle.kts` leaves release signing unset and AGP writes
/// `app-release-unsigned.apk`; a release build that produced that is a build
/// that worked, not one with a missing artifact.
pub fn apk_alternates(repo: &Path, variant: Variant) -> Vec<PathBuf> {
    match variant {
        Variant::Release => vec![
            repo.join("android/app/build/outputs/apk/release")
                .join("app-release-unsigned.apk"),
        ],
        Variant::Debug => Vec::new(),
    }
}

/// The folders a clean removes: Gradle's output and the staged library.
pub fn clean_paths(repo: &Path) -> Vec<PathBuf> {
    vec![
        repo.join("android/app/build"),
        repo.join("android/build"),
        repo.join("android/app/src/main/jniLibs/arm64-v8a/libvictory_android.so"),
    ]
}

/// Copy the finished APK somewhere a person will find it, named so two builds
/// cannot overwrite each other.
pub fn copy_to_output(apk: &Path, output_dir: &Path, variant: Variant, stamp: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(output_dir)?;
    let target = output_dir.join(format!(
        "glory-{}-{stamp}.apk",
        variant.key()
    ));
    std::fs::copy(apk, &target)?;
    Ok(target)
}

/// A repository is a checkout when the workspace manifest and the Android shell
/// are both there.
pub fn looks_like_repo(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("android/app/build.gradle.kts").is_file()
}

/// The folders a fresh machine usually keeps a checkout in.
pub fn repo_candidates(home: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for base in [
        home.to_path_buf(),
        home.join("src"),
        home.join("code"),
        home.join("dev"),
        home.join("Documents"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() && looks_like_repo(&path) {
                    candidates.push(path);
                }
            }
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_apk_button_runs_the_projects_script_on_both_hosts() {
        let repo = Path::new("/home/me/glory");
        assert_eq!(
            apk_command(Os::Linux, repo, Variant::Debug, Library::Standard).show(),
            "bash scripts/build-android.sh --assemble"
        );
        assert_eq!(
            apk_command(Os::Linux, repo, Variant::Release, Library::Standard).show(),
            "bash scripts/build-android.sh --assemble --release"
        );
        assert_eq!(
            apk_command(Os::Linux, repo, Variant::Debug, Library::Diagnostics).show(),
            "bash scripts/build-android.sh --assemble --diagnostics"
        );
        assert_eq!(
            apk_command(Os::Windows, repo, Variant::Release, Library::Diagnostics).show(),
            "powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-android.ps1 -Assemble -Release -Diagnostics"
        );
        assert_eq!(
            apk_command(Os::Windows, repo, Variant::Debug, Library::Standard).cwd,
            repo
        );
    }

    #[test]
    fn the_artifact_paths_are_the_ones_the_scripts_write() {
        let repo = Path::new("/home/me/glory");
        assert_eq!(
            apk_path(repo, Variant::Debug),
            PathBuf::from("/home/me/glory/android/app/build/outputs/apk/debug/app-debug.apk")
        );
        assert_eq!(
            apk_path(repo, Variant::Release),
            PathBuf::from("/home/me/glory/android/app/build/outputs/apk/release/app-release.apk")
        );
    }

    #[test]
    fn a_release_without_a_keystore_is_looked_for_under_its_unsigned_name() {
        let repo = Path::new("/home/me/glory");
        assert_eq!(
            apk_alternates(repo, Variant::Release),
            vec![PathBuf::from(
                "/home/me/glory/android/app/build/outputs/apk/release/app-release-unsigned.apk"
            )]
        );
        assert!(apk_alternates(repo, Variant::Debug).is_empty());
    }

    #[test]
    fn a_test_run_is_the_workspaces_own_command_with_the_given_arguments() {
        let command = test_command(Path::new("/repo"), "-p victory --locked");
        assert_eq!(command.show(), "cargo test -p victory --locked");
        let command = test_command(Path::new("/repo"), "");
        assert_eq!(command.show(), "cargo test");
    }

    #[test]
    fn arguments_split_on_whitespace_and_respect_quotes() {
        assert_eq!(split_args("-p victory"), vec!["-p", "victory"]);
        assert_eq!(
            split_args("--test \"one two\" 'three four'"),
            vec!["--test", "one two", "three four"]
        );
        assert_eq!(split_args("  "), Vec::<String>::new());
        assert_eq!(split_args("a=b c"), vec!["a=b", "c"]);
    }

    #[test]
    fn a_clean_removes_the_gradle_output_and_the_staged_library_only() {
        let repo = Path::new("/home/me/glory");
        let paths = clean_paths(repo);
        assert!(paths.contains(&repo.join("android/app/build")));
        assert!(paths
            .contains(&repo.join("android/app/src/main/jniLibs/arm64-v8a/libvictory_android.so")));
        assert!(!paths.iter().any(|path| path.ends_with("target")));
    }

    #[test]
    fn a_checkout_is_recognised_by_both_of_its_files() {
        let dir = std::env::temp_dir().join(format!("repo-look-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("android/app")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), b"[workspace]\n").unwrap();
        assert!(!looks_like_repo(&dir), "no build.gradle.kts yet");
        std::fs::write(dir.join("android/app/build.gradle.kts"), b"").unwrap();
        assert!(looks_like_repo(&dir));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_finished_apk_can_be_collected_under_a_name_of_its_own() {
        let dir = std::env::temp_dir().join(format!("out-{}", std::process::id()));
        let apk = dir.join("app-debug.apk");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&apk, b"apk bytes").unwrap();
        let collected = copy_to_output(&apk, &dir.join("collected"), Variant::Debug, "20261216T1700")
            .unwrap();
        assert_eq!(
            collected.file_name().unwrap(),
            "glory-debug-20261216T1700.apk"
        );
        assert_eq!(std::fs::read(&collected).unwrap(), b"apk bytes");
        std::fs::remove_dir_all(&dir).ok();
    }
}
