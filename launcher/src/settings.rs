//! What the build tool remembers.
//!
//! This is a build tool, not the phone's launcher: the model is the checkout,
//! the variant, and the paths and switches the build reads. It is one
//! `key=value` file under `~/.victory`, and all of it is pure data so the round
//! trip is tested with no checkout, no SDK and no display.

use std::fmt;

/// Which APK the build produces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    Debug,
    Release,
}

impl Variant {
    pub fn key(self) -> &'static str {
        match self {
            Variant::Debug => "debug",
            Variant::Release => "release",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Variant::Debug => "debug",
            Variant::Release => "release",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "debug" => Some(Variant::Debug),
            "release" => Some(Variant::Release),
            _ => None,
        }
    }
}

/// How the Android library is compiled. The project's script always builds it
/// in release; `--diagnostics` is the one flag that changes that build, and it
/// is the switch that lets `VICTORY_LOG` raise the host to debug and trace.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Library {
    Standard,
    Diagnostics,
}

impl Library {
    pub fn key(self) -> &'static str {
        match self {
            Library::Standard => "standard",
            Library::Diagnostics => "diagnostics",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Library::Standard => "release",
            Library::Diagnostics => "release + diagnostics",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "standard" | "release" => Some(Library::Standard),
            "diagnostics" => Some(Library::Diagnostics),
            _ => None,
        }
    }
}

/// The ABI the APK carries. One value, because the port builds one: the
/// workspace's `.cargo/config.toml` names `aarch64-linux-android` and nothing
/// else, and the Gradle project stages exactly `arm64-v8a`.
pub const ABI: &str = "arm64-v8a";
pub const TARGET: &str = "aarch64-linux-android";

/// Every setting the build tool owns.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Settings {
    pub repo: String,
    pub variant: Variant,
    pub library: Library,
    /// Where the finished APK is also copied, when it is set. Empty leaves it
    /// in the Gradle output folder.
    pub output_dir: String,

    pub jdk: String,
    pub sdk: String,
    pub ndk: String,
    pub cmake: String,
    pub cargo: String,

    /// Exported as `GRADLE_OPTS` for the Gradle the script runs: JVM options,
    /// not task flags, because the script chooses the task.
    pub gradle_opts: String,
    /// The arguments the Console pane's own `cargo test` run uses.
    pub test_args: String,
    /// `RUST_LOG`/`VICTORY_LOG` for the build, and the CLI's own output.
    pub verbose: bool,
    /// One `KEY=value` per line, exported to every child process. Comments are
    /// kept, so a list can explain itself.
    pub env_text: String,
}

impl Settings {
    pub fn defaults() -> Self {
        Settings {
            repo: String::new(),
            variant: Variant::Debug,
            library: Library::Standard,
            output_dir: String::new(),
            jdk: String::new(),
            sdk: String::new(),
            ndk: String::new(),
            cmake: String::new(),
            cargo: String::new(),
            gradle_opts: String::new(),
            test_args: "-p victory".into(),
            verbose: false,
            env_text: seed_environment(),
        }
    }

    /// The pairs from `env_text`, in order, skipping comments and blanks. A line
    /// that is not `KEY=value` is named in the second half of the result so the
    /// Settings pane can show it rather than export something odd.
    pub fn environment_pairs(&self) -> (Vec<(String, String)>, Vec<String>) {
        let mut pairs = Vec::new();
        let mut bad = Vec::new();
        for line in self.env_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            match trimmed.split_once('=') {
                Some((name, value)) if valid_name(name.trim()) => {
                    pairs.push((name.trim().to_string(), value.trim().to_string()))
                }
                _ => bad.push(trimmed.to_string()),
            }
        }
        (pairs, bad)
    }

    pub fn parse(text: &str) -> (Self, Vec<String>) {
        let mut settings = Settings::defaults();
        let mut unknown = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((key, raw)) = trimmed.split_once('=') else {
                unknown.push(line.to_string());
                continue;
            };
            let key = key.trim();
            let value = unescape(raw.trim());
            match key {
                "repo" => settings.repo = value,
                "variant" => {
                    if let Some(variant) = Variant::parse(&value) {
                        settings.variant = variant;
                    }
                }
                "library" => {
                    if let Some(library) = Library::parse(&value) {
                        settings.library = library;
                    }
                }
                "output_dir" => settings.output_dir = value,
                "jdk" => settings.jdk = value,
                "sdk" => settings.sdk = value,
                "ndk" => settings.ndk = value,
                "cmake" => settings.cmake = value,
                "cargo" => settings.cargo = value,
                "gradle_opts" => settings.gradle_opts = value,
                "test_args" => settings.test_args = value,
                "verbose" => settings.verbose = truthy(&value),
                "env_text" => settings.env_text = value,
                _ => unknown.push(format!("{key}={raw}")),
            }
        }
        (settings, unknown)
    }

    pub fn to_text(&self) -> String {
        self.text_with(false)
    }

    /// The same file, with credentials taken out of the extra environment. This
    /// is the copy that goes into a diagnostics file a person is told to paste
    /// into a bug report, so a signing password in `env_text` must not go with it.
    pub fn redacted_text(&self) -> String {
        self.text_with(true)
    }

    fn text_with(&self, redact: bool) -> String {
        // Every value is escaped: a Windows path is full of backslashes, and a
        // `\n` in one must not come back as a newline on the next start.
        let env_text = if redact {
            redact_env(&self.env_text)
        } else {
            self.env_text.clone()
        };
        let entries: Vec<(&str, String)> = vec![
            ("repo", escape(&self.repo)),
            ("variant", self.variant.key().to_string()),
            ("library", self.library.key().to_string()),
            ("output_dir", escape(&self.output_dir)),
            ("jdk", escape(&self.jdk)),
            ("sdk", escape(&self.sdk)),
            ("ndk", escape(&self.ndk)),
            ("cmake", escape(&self.cmake)),
            ("cargo", escape(&self.cargo)),
            ("gradle_opts", escape(&self.gradle_opts)),
            ("test_args", escape(&self.test_args)),
            ("verbose", bool_text(self.verbose)),
            ("env_text", escape(&env_text)),
        ];
        let mut text = String::from(
            "# victory build tool: one key=value per line. The tool rewrites this\n\
             # file when a setting changes, so edit it while the window is closed.\n",
        );
        for (key, value) in entries {
            text.push_str(key);
            text.push('=');
            text.push_str(&value);
            text.push('\n');
        }
        text
    }

    /// Applies one setting by the name the file uses. The caller gets an error
    /// for a name it does not know rather than a silent no-op.
    pub fn apply(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            "repo" => self.repo = value.trim().to_string(),
            "variant" => {
                self.variant = Variant::parse(value).ok_or_else(|| format!("not a variant: {value}"))?
            }
            "library" => {
                self.library =
                    Library::parse(value).ok_or_else(|| format!("not a library profile: {value}"))?
            }
            "output_dir" => self.output_dir = value.trim().to_string(),
            "jdk" => self.jdk = value.trim().to_string(),
            "sdk" => self.sdk = value.trim().to_string(),
            "ndk" => self.ndk = value.trim().to_string(),
            "cmake" => self.cmake = value.trim().to_string(),
            "cargo" => self.cargo = value.trim().to_string(),
            "gradle_opts" => self.gradle_opts = value.trim().to_string(),
            "test_args" => self.test_args = value.trim().to_string(),
            "verbose" => self.verbose = truthy(value),
            "env_text" => self.env_text = value.replace("\r\n", "\n"),
            other => return Err(format!("unknown setting: {other}")),
        }
        Ok(())
    }

    /// The environment a build or an install runs with: the pairs from the
    /// advanced list plus the ones the panes own.
    pub fn child_environment(&self) -> Vec<(String, String)> {
        let (pairs, _) = self.environment_pairs();
        let mut environment = pairs;
        if !self.gradle_opts.trim().is_empty() {
            environment.push(("GRADLE_OPTS".into(), self.gradle_opts.trim().into()));
        }
        let level = if self.verbose { "debug" } else { "warn" };
        environment.push(("RUST_LOG".into(), level.into()));
        environment.push(("VICTORY_LOG".into(), level.into()));
        environment
    }

    /// A summary for the footer and the window title.
    pub fn summary(&self) -> String {
        format!(
            "{} · {} APK",
            if self.repo.trim().is_empty() {
                "no checkout"
            } else {
                "checkout set"
            },
            self.variant.label()
        )
    }
}

fn bool_text(value: bool) -> String {
    if value { "1".into() } else { "0".into() }
}

fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// A name a process environment can actually hold: letters, digits and `_`,
/// not starting with a digit. `export` and `set` both refuse anything else.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with(|character: char| character.is_ascii_digit())
        && name
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_')
}

/// A name that says it carries a credential. The signed release reads
/// `VICTORY_KEYSTORE_PASSWORD` and `VICTORY_KEY_PASSWORD`; a keystore *path* is
/// not a secret and keeps its value.
fn secret_name(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    ["PASS", "SECRET", "TOKEN"]
        .iter()
        .any(|marker| upper.contains(marker))
        || upper.ends_with("_KEY")
}

/// The same environment text with every credential's value replaced in place.
/// Lines that are not `NAME=value` (comments, blanks) come back untouched, and a
/// trailing newline survives, because this is a copy of a file people edit.
fn redact_env(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (index, line) in text.lines().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        match line.split_once('=') {
            Some((name, _)) if secret_name(name) => {
                out.push_str(name);
                out.push_str("=(redacted)");
            }
            _ => out.push_str(line),
        }
    }
    if text.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

fn unescape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut characters = value.chars();
    while let Some(character) = characters.next() {
        if character != '\\' {
            out.push(character);
            continue;
        }
        match characters.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// The advanced list a new install starts with. Every line is a comment: a
/// setting is exported by typing it, not by reading an example.
fn seed_environment() -> String {
    String::from(
        "# Extra KEY=value pairs, exported to the build and to every tool it runs.\n\
         # Comments and blank lines are kept. Examples that this build understands:\n\
         # CARGO_BUILD_JOBS=8        how many crates cargo compiles at once\n\
         # VICTORY_BUILD_STAMP=dev   the stamp the APK reports as its build\n\
         # GRADLE_OPTS=-Xmx4g        Gradle's JVM options (the row above sets this too)\n",
    )
}

impl fmt::Display for Variant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_round_trip_through_the_file() {
        let settings = Settings::defaults();
        let (back, unknown) = Settings::parse(&settings.to_text());
        assert!(unknown.is_empty());
        assert_eq!(back, settings);
    }

    #[test]
    fn every_field_round_trips() {
        let mut settings = Settings::defaults();
        settings.repo = "C:\\Users\\me\\glory".into();
        settings.variant = Variant::Release;
        settings.library = Library::Diagnostics;
        settings.output_dir = "D:\\out".into();
        settings.jdk = "C:\\Program Files\\Java\\jdk-21".into();
        settings.sdk = "C:\\Android\\Sdk".into();
        settings.ndk = "C:\\Android\\Sdk\\ndk\\27.2.12479018".into();
        settings.cmake = "C:\\Android\\Sdk\\cmake\\3.22.1\\bin\\cmake.exe".into();
        settings.cargo = "/home/me/.cargo/bin/cargo".into();
        settings.gradle_opts = "-Xmx4g -Dfile.encoding=UTF-8".into();
        settings.test_args = "--workspace --locked".into();
        settings.verbose = true;
        settings.env_text = "# a comment\nCARGO_BUILD_JOBS=8\n".into();
        assert_eq!(Settings::parse(&settings.to_text()).0, settings);
    }

    #[test]
    fn a_newline_in_the_list_survives_the_escape() {
        let mut settings = Settings::defaults();
        settings.env_text = "# a\r\nB=2\n\nC=3\\4".into();
        assert_eq!(Settings::parse(&settings.to_text()).0.env_text, settings.env_text);
    }

    #[test]
    fn the_shareable_copy_redacts_credentials_but_keeps_the_file() {
        let mut settings = Settings::defaults();
        settings.env_text =
            "# signing\nVICTORY_KEYSTORE_PASSWORD=hunter2\nFLAVOUR=release\nVICTORY_KEY_PATH=/k.jks\n"
                .into();
        let redacted = settings.redacted_text();
        assert!(!redacted.contains("hunter2"), "{redacted}");
        assert!(redacted.contains("VICTORY_KEYSTORE_PASSWORD=(redacted)"), "{redacted}");
        assert!(redacted.contains("FLAVOUR=release"), "{redacted}");
        assert!(redacted.contains("VICTORY_KEY_PATH=/k.jks"), "{redacted}");
        assert!(redacted.contains("# signing"), "{redacted}");
        // The file the build reads keeps the real value.
        assert!(settings.to_text().contains("hunter2"));
    }

    #[test]
    fn an_unknown_key_is_named_and_a_known_one_is_applied() {
        let (settings, unknown) = Settings::parse("repo=/tmp/glory\nnonesuch=1\n");
        assert_eq!(settings.repo, "/tmp/glory");
        assert_eq!(unknown, vec!["nonesuch=1".to_string()]);
    }

    #[test]
    fn the_model_refuses_a_value_it_does_not_understand() {
        let mut settings = Settings::defaults();
        assert!(settings.apply("variant", "sideways").is_err());
        assert!(settings.apply("library", "fast").is_err());
        assert!(settings.apply("nonesuch", "1").is_err());
        assert!(settings.apply("variant", "release").is_ok());
        assert_eq!(settings.variant, Variant::Release);
    }

    #[test]
    fn only_names_a_process_can_hold_are_exported() {
        let mut settings = Settings::defaults();
        settings.env_text = "GOOD=1\nALSO_GOOD=a=b\n# comment\nbad name=1\n2START=1\nempty\n".into();
        let (pairs, bad) = settings.environment_pairs();
        assert_eq!(
            pairs,
            vec![
                ("GOOD".to_string(), "1".to_string()),
                ("ALSO_GOOD".to_string(), "a=b".to_string())
            ]
        );
        assert_eq!(bad.len(), 3, "{bad:?}");
    }

    #[test]
    fn the_environment_the_children_get_carries_the_panes_own_values() {
        let mut settings = Settings::defaults();
        settings.gradle_opts = "-Xmx4g".into();
        settings.verbose = true;
        settings.env_text = "CARGO_BUILD_JOBS=8\n".into();
        let environment = settings.child_environment();
        assert!(environment.contains(&("GRADLE_OPTS".to_string(), "-Xmx4g".to_string())));
        assert!(environment.contains(&("CARGO_BUILD_JOBS".to_string(), "8".to_string())));
        assert!(environment.contains(&("RUST_LOG".to_string(), "debug".to_string())));
        assert!(environment.contains(&("VICTORY_LOG".to_string(), "debug".to_string())));
    }

    #[test]
    fn the_seed_explains_itself_and_enables_nothing() {
        let settings = Settings::defaults();
        let (pairs, bad) = settings.environment_pairs();
        assert!(pairs.is_empty());
        assert!(bad.is_empty());
        assert!(settings.env_text.contains("CARGO_BUILD_JOBS"));
    }
}
