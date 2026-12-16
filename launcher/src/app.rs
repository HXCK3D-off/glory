//! The window: four panes over one build tool.
//!
//! Build is the pane a person comes for: the checkout, the variant, the library
//! profile, and one accent button that runs the project's own script. Settings
//! is every path and switch that build reads. Utilities checks and installs the
//! toolchain, runs the workspace's tests, and gathers a diagnostics file.
//! Console is the raw output, filterable, with the exact command lines.
//!
//! Nothing here talks to a phone. This tool compiles the APK; the app on the
//! device is somebody else's screen.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use eframe::egui;
use egui::{Color32, RichText, Vec2};

use crate::build;
use crate::deps::{self, Snapshot};
use crate::jobs::{self, Artifact, JobState, Jobs};
use crate::md5;
use crate::settings::{Library, Settings, Variant, ABI, TARGET};
use crate::sys::{self, Os};
use crate::theme;

/// The widest the content column gets; a window wider than this keeps the
/// sidebar's rhythm instead of stretching rows across the screen.
const CONTENT_WIDTH: f32 = 1024.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Build,
    Settings,
    Utilities,
    Console,
}

impl Tab {
    const ALL: [Tab; 4] = [Tab::Build, Tab::Settings, Tab::Utilities, Tab::Console];
}

impl Tab {
    fn label(self) -> &'static str {
        match self {
            Tab::Build => "Build",
            Tab::Settings => "Settings",
            Tab::Utilities => "Utilities",
            Tab::Console => "Console",
        }
    }
}

struct Confirm {
    title: String,
    body: String,
    hint: String,
    word: String,
    typed: String,
    action: ConfirmAction,
}

#[derive(Clone, Copy)]
enum ConfirmAction {
    Clean,
    Reset,
}

pub struct Launcher {
    tab: Tab,
    settings: Settings,
    note: Option<(String, bool)>,
    snapshot: Snapshot,
    detecting: bool,
    deps_tx: Sender<Snapshot>,
    deps_rx: Receiver<Snapshot>,
    jobs: Jobs,
    selected_job: Option<u64>,
    console_filter: String,
    commit: String,
    repo_scan: Option<Vec<PathBuf>>,
    confirm: Option<Confirm>,
    last_artifact: Option<Artifact>,
    edits: BTreeMap<&'static str, String>,
    written: Instant,
}

impl Launcher {
    pub fn new(context: &egui::Context) -> Self {
        theme::install(context);
        let settings = load_settings();
        let (deps_tx, deps_rx) = mpsc::channel();
        let commit = git_commit(Path::new(&settings.repo));
        let launcher = Launcher {
            tab: initial_tab(),
            settings,
            note: None,
            snapshot: Snapshot::default(),
            detecting: true,
            deps_tx,
            deps_rx,
            jobs: Jobs::new(),
            selected_job: None,
            console_filter: String::new(),
            commit,
            repo_scan: None,
            confirm: None,
            last_artifact: None,
            edits: BTreeMap::new(),
            written: Instant::now(),
        };
        launcher.detect_deps();
        launcher
    }

    fn detect_deps(&self) {
        let settings = self.settings.clone();
        let sender = self.deps_tx.clone();
        std::thread::Builder::new()
            .name("victory-deps".into())
            .spawn(move || {
                let snapshot = deps::detect(&settings);
                let _ = sender.send(snapshot);
            })
            .ok();
    }

    fn change(&mut self, key: &str, value: &str) {
        if let Err(error) = self.settings.apply(key, value) {
            self.note = Some((error, false));
            return;
        }
        // A committed value wins over whatever a field was still holding: a draft
        // that outlived its field (the first-run card stops being drawn the moment
        // the path it holds becomes a checkout) would otherwise keep showing the
        // old text while the build used the new setting.
        self.edits.remove(key);
        self.save();
        // A saved path changes what detection would find, so the panes and the
        // jobs must not keep reading the snapshot the old value produced.
        if matches!(key, "repo" | "sdk" | "ndk" | "jdk" | "cmake" | "cargo") {
            self.detect_deps();
        }
    }

    fn save(&mut self) {
        self.note = Some(match self.save_quiet() {
            Some(error) => (error, false),
            None => ("Saved.".into(), true),
        });
    }

    /// Writes the settings file and hands back the error, if any. Quiet because
    /// it runs once per keystroke, which is not worth six seconds of "Saved.".
    fn save_quiet(&mut self) -> Option<String> {
        let path = sys::config_file();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&path, self.settings.to_text()) {
            Ok(()) => {
                self.written = Instant::now();
                None
            }
            Err(error) => Some(format!("Cannot write {}: {error}", path.display())),
        }
    }

    /// What a field shows: the text being typed, or the setting it mirrors. The
    /// field's buffer used to be a clone of the setting thrown away at the end of
    /// the frame unless focus was lost in that same frame, so typing a path went
    /// nowhere; the draft is what survives between frames.
    fn draft(&self, key: &'static str, from: &str) -> String {
        self.edits
            .get(key)
            .cloned()
            .unwrap_or_else(|| from.to_string())
    }

    /// Keeps a field's text while it is being typed, writes the setting as soon as
    /// the text is one, and hands the field back to the setting when focus leaves
    /// it: a half-typed value is kept in the draft and only reported as an error
    /// when the person stops typing.
    fn edited(&mut self, key: &'static str, text: String, response: &egui::Response) {
        if response.lost_focus() {
            self.edits.remove(key);
            self.change(key, &text);
        } else if response.changed() {
            if self.settings.apply(key, &text).is_ok() {
                if let Some(error) = self.save_quiet() {
                    self.note = Some((error, false));
                }
            }
            self.edits.insert(key, text);
        }
    }

    fn repo(&self) -> Option<PathBuf> {
        let path = PathBuf::from(self.settings.repo.trim());
        (!self.settings.repo.trim().is_empty()).then_some(path)
    }

    fn repo_is_checkout(&self) -> bool {
        self.repo()
            .map(|path| build::looks_like_repo(&path))
            .unwrap_or(false)
    }

    fn ready_count(&self) -> (usize, usize) {
        self.snapshot.ready_count()
    }

    fn build_running(&self) -> bool {
        self.jobs
            .latest_of(&["apk"])
            .map(|job| job.state == JobState::Running)
            .unwrap_or(false)
    }

    fn clean_running(&self) -> bool {
        self.jobs
            .latest_of(&["clean"])
            .map(|job| job.state == JobState::Running)
            .unwrap_or(false)
    }

    fn latest_apk_job(&self) -> Option<jobs::Job> {
        self.jobs.latest_of(&["apk"])
    }

    fn status(&self) -> (Color32, String) {
        if let Some(job) = self.jobs.recent(8).into_iter().find(|job| job.state == JobState::Running) {
            return (theme::ACCENT, format!("{}…", job.title));
        }
        if let Some(job) = self.jobs.latest() {
            if job.state == JobState::Failed {
                return (theme::BAD, format!("{} failed", job.title));
            }
        }
        if let Some(artifact) = self.last_artifact.as_ref() {
            let name = PathBuf::from(&artifact.path)
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| artifact.path.clone());
            return (theme::ACCENT, format!("Built {name}"));
        }
        if !self.repo_is_checkout() {
            return (theme::WARN, "No checkout selected".into());
        }
        let missing = self.missing_for_build();
        if !missing.is_empty() {
            return (
                theme::WARN,
                format!("{} missing from this machine", missing.len()),
            );
        }
        (theme::ACCENT, "Ready to build".into())
    }

    // ---- the build ---------------------------------------------------

    fn start_build(&mut self) {
        if self.clean_running() {
            self.note = Some((
                "A clean is running: it is emptying the output this build would read.".into(),
                false,
            ));
            return;
        }
        let Some(repo) = self.repo() else {
            self.note = Some(("Point at your checkout first: the Build pane's first row.".into(), false));
            return;
        };
        if !repo.is_dir() {
            self.note = Some((format!("That folder does not exist: {}", repo.display()), false));
            return;
        }
        if !build::looks_like_repo(&repo) {
            self.note = Some((
                format!(
                    "{} is not this checkout: it needs Cargo.toml and android/app/build.gradle.kts",
                    repo.display()
                ),
                false,
            ));
            return;
        }
        let settings = self.settings.clone();
        let snapshot = self.snapshot.clone();
        let line = build::apk_command(Os::here(), &repo, settings.variant, settings.library);
        let handle = self.jobs.start("apk", "build the APK");
        let job_id = handle.id;
        self.selected_job = Some(job_id);
        self.tab = Tab::Build;
        std::thread::spawn(move || {
            handle.line(&format!(
                "building the {} APK with the project's own script",
                settings.variant.label()
            ));
            handle.line(&format!("checkout: {}", repo.display()));
            let mut command = line.command();
            command.env("PATH", sys::child_path(&snapshot.path_prefixes()));
            if let Some(sdk) = snapshot.sdk.as_ref() {
                command.env("ANDROID_HOME", sdk);
                command.env("ANDROID_SDK_ROOT", sdk);
            }
            if let Some(ndk) = snapshot.ndk.as_ref() {
                command.env("ANDROID_NDK_HOME", ndk);
                command.env("ANDROID_NDK_ROOT", ndk);
                command.env("ANDROID_NDK", ndk);
            }
            if let Some(jdk) = snapshot.jdk.as_ref() {
                command.env("JAVA_HOME", jdk);
            }
            if let Some(cmake) = snapshot.cmake.as_ref() {
                if let Some(bin) = cmake.parent() {
                    let mut prefixes = vec![bin.to_path_buf()];
                    prefixes.extend(snapshot.path_prefixes());
                    command.env("PATH", sys::child_path(&prefixes));
                }
            }
            for (name, value) in settings.child_environment() {
                command.env(name, value);
            }
            match handle.run(command) {
                Ok(status) if status.success() => {
                    let expected = match build::apk_path(&repo, settings.variant) {
                        signed if signed.is_file() => signed,
                        signed => match build::apk_alternates(&repo, settings.variant)
                            .into_iter()
                            .find(|path| path.is_file())
                        {
                            Some(other) => other,
                            None => {
                                handle.fail(&format!(
                                    "the script reported success but {} is missing",
                                    signed.display()
                                ));
                                return;
                            }
                        },
                    };
                    let size = std::fs::metadata(&expected).map(|meta| meta.len()).unwrap_or(0);
                    let digest = match md5::file_hex(&expected) {
                        Ok(digest) => digest,
                        Err(error) => {
                            handle.fail(&format!(
                                "the APK is at {} but cannot be hashed: {error}",
                                expected.display()
                            ));
                            return;
                        }
                    };
                    let mut path = expected.clone();
                    let mut note = String::new();
                    if !settings.output_dir.trim().is_empty() {
                        let stamp = format!("{}", jobs::now());
                        match build::copy_to_output(
                            &expected,
                            &PathBuf::from(settings.output_dir.trim()),
                            settings.variant,
                            &stamp,
                        ) {
                            Ok(copied) => {
                                note = format!("\nalso copied to {}", copied.display());
                                path = copied;
                            }
                            Err(error) => {
                                handle.line(&format!(
                                    "the APK is built, but the copy to {} failed: {error}",
                                    settings.output_dir
                                ));
                            }
                        }
                    }
                    handle.line(&format!(
                        "apk: {} ({} bytes, md5 {digest}){note}",
                        path.display(),
                        size
                    ));
                    handle.ok(Some(Artifact {
                        label: format!("{} APK", settings.variant.label()),
                        path: path.display().to_string(),
                        size,
                        md5: digest,
                    }));
                }
                Ok(status) => handle.fail(&format!(
                    "the build exited with {}; the log above names the step",
                    exit_text(status)
                )),
                Err(error) => handle.fail(&error),
            }
        });
    }

    fn start_clean(&mut self) {
        if self.build_running() {
            self.note = Some((
                "A build is running: a clean now would remove what it is packaging.".into(),
                false,
            ));
            return;
        }
        let Some(repo) = self.repo() else {
            self.note = Some(("There is no checkout to clean.".into(), false));
            return;
        };
        let line = build::gradle_clean_command(Os::here(), &repo);
        let snapshot = self.snapshot.clone();
        let paths = build::clean_paths(&repo);
        let handle = self.jobs.start("clean", "clean the build output");
        self.selected_job = Some(handle.id);
        self.tab = Tab::Console;
        let working = repo.join("android").join(Os::here().exe("gradlew"));
        std::thread::spawn(move || {
            for path in &paths {
                let worked = if path.is_dir() {
                    std::fs::remove_dir_all(path).is_ok()
                } else if path.is_file() {
                    std::fs::remove_file(path).is_ok()
                } else {
                    false
                };
                handle.line(&format!(
                    "{} {}",
                    if worked { "removed" } else { "nothing at" },
                    path.display()
                ));
            }
            if !working.is_file() {
                handle.line("there is no gradle wrapper here; the folders above are what a clean removes");
            } else {
                let mut command = line.command();
                command.env("PATH", sys::child_path(&snapshot.path_prefixes()));
                match handle.run(command) {
                    Ok(status) if status.success() => {}
                    Ok(status) => {
                        handle.line(&format!("gradle clean exited with {}", exit_text(status)));
                    }
                    Err(error) => handle.line(&format!("gradle clean did not run: {error}")),
                }
            }
            handle.ok(None);
        });
    }

    // ---- dependencies ------------------------------------------------

    fn start_install(&mut self, id: &str) {
        let id = id.to_string();
        let snapshot = self.snapshot.clone();
        let sdk = snapshot.sdk.clone().unwrap_or_else(sys::managed_sdk);
        let steps = match deps::install_steps(&id, Os::here(), &sdk) {
            Ok(steps) => steps,
            Err(error) => {
                self.note = Some((error, false));
                return;
            }
        };
        if steps.iter().any(|step| step.feed_yes) && snapshot.jdk.is_none() {
            self.note = Some((
                "sdkmanager runs on Java: install the JDK row first, then this one.".into(),
                false,
            ));
            return;
        }
        let handle = self.jobs.start("install", &format!("install {id}"));
        let id_for_thread = id.clone();
        let job_id = handle.id;
        self.selected_job = Some(job_id);
        let sender = self.deps_tx.clone();
        let settings_for_detect = self.settings.clone();
        let environment = self.settings.child_environment();
        let base_prefixes = snapshot.path_prefixes();
        let yes_file = sys::logs_dir().join("licenses-yes.txt");
        std::thread::spawn(move || {
            if let Some(parent) = yes_file.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&yes_file, "y\n".repeat(64));
            let _ = std::fs::create_dir_all(sys::managed_root());
            let _ = std::fs::create_dir_all(sys::managed_jdk());
            for dir in deps::install_dirs(&id_for_thread) {
                if let Err(error) = std::fs::create_dir_all(&dir) {
                    handle.fail(&format!(
                        "cannot create {} for the install: {error}",
                        dir.display()
                    ));
                    return;
                }
            }
            let _ = std::fs::create_dir_all(&sdk);
            handle.line(&format!(
                "installing {} into {} (nothing outside that folder is touched)",
                id_for_thread,
                sdk.display()
            ));
            for step in &steps {
                handle.line(&format!(":: {}", step.note));
                let mut command = std::process::Command::new(&step.program);
                command.args(&step.args).current_dir(sys::managed_root());
                let mut prefixes = base_prefixes.clone();
                if let Some(jdk) = snapshot.jdk.as_ref() {
                    command.env("JAVA_HOME", jdk);
                    prefixes.insert(0, jdk.join("bin"));
                }
                if let Some(sdk_dir) = snapshot.sdk.as_ref() {
                    command.env("ANDROID_HOME", sdk_dir);
                    command.env("ANDROID_SDK_ROOT", sdk_dir);
                }
                command.env("PATH", sys::child_path(&prefixes));
                for (name, value) in &environment {
                    command.env(name, value);
                }
                let stdin = if step.feed_yes {
                    match std::fs::File::open(&yes_file) {
                        Ok(file) => std::process::Stdio::from(file),
                        Err(error) => {
                            handle.fail(&format!("cannot open the licence answers: {error}"));
                            return;
                        }
                    }
                } else {
                    std::process::Stdio::null()
                };
                match handle.run_input(command, stdin) {
                    Ok(status) if status.success() => {}
                    Ok(status) => {
                        handle.fail(&format!(
                            "{} exited with {}. Nothing outside {} was changed.",
                            step.note,
                            exit_text(status),
                            sys::managed_root().display()
                        ));
                        return;
                    }
                    Err(error) => {
                        handle.fail(&error);
                        return;
                    }
                }
            }
            // The row turns green only because a fresh detection says so, with
            // the same settings the install used.
            let _ = sender.send(deps::detect(&settings_for_detect));
            handle.ok(None);
        });
    }

    // ---- tests and diagnostics ---------------------------------------

    fn start_tests(&mut self) {
        let Some(repo) = self.repo() else {
            self.note = Some(("Point at your checkout first: tests run in it.".into(), false));
            return;
        };
        if !repo.is_dir() {
            self.note = Some((format!("That folder does not exist: {}", repo.display()), false));
            return;
        }
        let line = build::test_command(&repo, &self.settings.test_args);
        let snapshot = self.snapshot.clone();
        let settings = self.settings.clone();
        let handle = self.jobs.start("test", "run cargo test");
        self.selected_job = Some(handle.id);
        self.tab = Tab::Console;
        std::thread::spawn(move || {
            let mut command = line.command();
            command.env("PATH", sys::child_path(&snapshot.path_prefixes()));
            for (name, value) in settings.child_environment() {
                command.env(name, value);
            }
            match handle.run(command) {
                Ok(status) if status.success() => {
                    handle.say("the tests passed");
                    handle.ok(None);
                }
                Ok(status) => handle.fail(&format!("cargo test exited with {}", exit_text(status))),
                Err(error) => handle.fail(&error),
            }
        });
    }

    fn gather_diagnostics(&mut self) {
        let settings = self.settings.clone();
        let snapshot = self.snapshot.clone();
        let path = sys::logs_dir().join(format!("diagnostics-{}.txt", jobs::now()));
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut text = String::new();
        text.push_str(&format!("glory build tool {}\n", env!("CARGO_PKG_VERSION")));
        text.push_str(&format!("gathered {} (unix time)\n\n", jobs::now()));
        text.push_str(&format!("platform: {}\n", Os::here().key()));
        text.push_str(&format!("git: {}\n", self.commit));
        text.push_str(&format!("summary: {}\n\n", settings.summary()));
        text.push_str("[paths]\n");
        text.push_str(&format!("checkout: {}\n", settings.repo));
        text.push_str(&format!(
            "sdk: {}\n",
            snapshot
                .sdk
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "(not found)".into())
        ));
        text.push_str(&format!(
            "ndk: {}\n",
            snapshot
                .ndk
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "(not found)".into())
        ));
        text.push_str(&format!(
            "jdk: {}\n",
            snapshot
                .jdk
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "(not found)".into())
        ));
        text.push_str(&format!(
            "cmake: {}\n",
            snapshot
                .cmake
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "(not found)".into())
        ));
        text.push_str("\n[tools]\n");
        for dep in &snapshot.deps {
            text.push_str(&format!(
                "{:<16} {:<8} {:<40} {}\n",
                dep.id,
                dep.readiness.key(),
                dep.version.clone().unwrap_or_else(|| "-".into()),
                dep.detail
            ));
        }
        text.push_str("\n[settings]\n");
        // This file's UI tells the person to paste it into a bug report, so the
        // copy carries the settings with credentials taken out, not the real file.
        text.push_str(&settings.redacted_text());
        if let Some(job) = self.jobs.latest_of(&["apk"]) {
            text.push_str("\n[last build]\n");
            text.push_str(&format!("state: {}\n", job.state.key()));
            text.push_str(&format!("message: {}\n", job.message));
            text.push_str(&job.log);
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                self.note = Some((format!("Wrote {}", path.display()), true));
                self.tab = Tab::Utilities;
            }
            Err(error) => self.note = Some((format!("Could not write {}: {error}", path.display()), false)),
        }
    }

    // ---- panes -------------------------------------------------------

    /// The rows a build cannot start without: the cross-compiler, the JVM, and
    /// the SDK packages the APK's Gradle files name.
    fn missing_for_build(&self) -> Vec<String> {
        const NEEDED: [&str; 8] = [
            "rust",
            "rust-target",
            "jdk",
            "ndk",
            "platform",
            "build-tools",
            "cmake",
            "ninja",
        ];
        self.snapshot
            .deps
            .iter()
            .filter(|dep| !dep.ready() && NEEDED.contains(&dep.id))
            .map(|dep| dep.name.clone())
            .collect()
    }

    fn build_pane(&mut self, ui: &mut egui::Ui) {
        let (colour, status) = self.status();
        let heading = if self.build_running() {
            "Building the APK"
        } else if self.last_artifact.is_some() {
            "Built"
        } else if !self.repo_is_checkout() {
            "Point at a checkout"
        } else if !self.missing_for_build().is_empty() {
            "The toolchain is not complete"
        } else {
            "Ready to build"
        };
        ui.horizontal(|ui| {
            theme::heading(ui, heading);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::dot(ui, colour);
                ui.label(RichText::new(status).size(12.5).color(colour));
            });
        });
        theme::subtitle(
            ui,
            "Compiles the Android host into an APK with the project's own script. Nothing here talks to a phone.",
        );
        ui.add_space(12.0);

        if !self.repo_is_checkout() {
            self.onboarding(ui);
        } else if !self.missing_for_build().is_empty() {
            let missing = self.missing_for_build().join(", ");
            let mut open = false;
            theme::warning_card(ui, |ui| {
                theme::section_label_colour(ui, "Before the first build", theme::WARN);
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "This machine is missing {missing}. The script will stop on the first of them; \
                         Utilities installs each one into the folder this tool manages."
                    ))
                    .size(13.0)
                    .color(theme::DIM),
                );
                ui.add_space(8.0);
                open = theme::ghost_button(ui, "Open Utilities");
            });
            if open {
                self.tab = Tab::Utilities;
            }
            ui.add_space(14.0);
        }

        ui.horizontal(|ui| {
            theme::section_label(ui, "Build settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .link(RichText::new("All settings").size(12.0).color(theme::DIM))
                    .clicked()
                {
                    self.tab = Tab::Settings;
                }
            });
        });
        ui.add_space(6.0);

        theme::accent_card(ui, |ui| {
            let mut row_index = 0usize;
            let alternate = |index: &mut usize| {
                let value = *index % 2 == 1;
                *index += 1;
                value
            };

            let mut repo = self.draft("repo", &self.settings.repo);
            let alternate_row = alternate(&mut row_index);
            let mut scan = false;
            theme::setting_row(
                ui,
                alternate_row,
                "Checkout folder",
                "The folder with Cargo.toml and android/app/build.gradle.kts.",
                |ui| {
                    if theme::ghost_button(ui, "Find") {
                        scan = true;
                    }
                    let response = theme::field(ui, &mut repo, "/home/you/glory", 330.0);
                    self.edited("repo", repo.clone(), &response);
                },
            );
            if scan {
                self.repo_scan = Some(build::repo_candidates(&sys::home()));
            }

            let mut variant = self.settings.variant;
            let alternate_row = alternate(&mut row_index);
            theme::setting_row(
                ui,
                alternate_row,
                "Build variant",
                "Which APK Gradle packages: debug is the working build; release is unsigned without a keystore.",
                |ui| {
                    let selected = if variant == Variant::Debug { 0 } else { 1 };
                    if let Some(picked) =
                        theme::pill_group(ui, egui::Id::new("variant"), &["debug", "release"], selected, true, 300.0)
                    {
                        variant = if picked == 0 { Variant::Debug } else { Variant::Release };
                    }
                },
            );
            if variant != self.settings.variant {
                self.change("variant", variant.key());
            }

            let alternate_row = alternate(&mut row_index);
            theme::setting_row(
                ui,
                alternate_row,
                "ABI",
                &format!("The port builds one: .cargo/config.toml names {TARGET} and Gradle stages {ABI}."),
                |ui| {
                    theme::tag(ui, ABI, theme::ACCENT);
                },
            );

            let mut library = self.settings.library;
            let alternate_row = alternate(&mut row_index);
            theme::setting_row(
                ui,
                alternate_row,
                "Library profile",
                "The native library is always built in release; diagnostics adds the Victory diagnostics feature that VICTORY_LOG drives.",
                |ui| {
                    let selected = if library == Library::Standard { 0 } else { 1 };
                    if let Some(picked) = theme::pill_group(
                        ui,
                        egui::Id::new("library"),
                        &[Library::Standard.label(), Library::Diagnostics.label()],
                        selected,
                        false,
                        330.0,
                    ) {
                        library = if picked == 0 {
                            Library::Standard
                        } else {
                            Library::Diagnostics
                        };
                    }
                },
            );
            if library != self.settings.library {
                self.change("library", library.key());
            }

            let mut output = self.draft("output_dir", &self.settings.output_dir);
            let alternate_row = alternate(&mut row_index);
            theme::setting_row(
                ui,
                alternate_row,
                "Copy the APK to",
                "Optional. A finished APK is also copied here as glory-<variant>-<stamp>.apk.",
                |ui| {
                    let response = theme::field(ui, &mut output, "leave empty", 330.0);
                    self.edited("output_dir", output.clone(), &response);
                },
            );
            let _ = alternate(&mut row_index);
        });

        if let Some(found) = self.repo_scan.clone() {
            theme::card(ui, |ui| {
                theme::subsection(ui, "Checkouts found nearby");
                if found.is_empty() {
                    theme::caption(ui, "Nothing with Cargo.toml and android/app/build.gradle.kts beside your home. Type the path above.");
                }
                for path in found {
                    ui.horizontal(|ui| {
                        theme::mono(ui, &path.display().to_string(), theme::DIM);
                        if theme::ghost_button(ui, "Use") {
                            self.repo_scan = None;
                            self.change("repo", &path.display().to_string());
                        }
                    });
                }
            });
        }

        ui.add_space(6.0);
        theme::section_label(ui, "Artifact");
        ui.add_space(6.0);
        match self.last_artifact.clone().or_else(|| {
            self.latest_apk_job()
                .and_then(|job| job.artifact)
        }) {
            Some(artifact) => theme::card(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::dot(ui, theme::ACCENT);
                    ui.label(
                        RichText::new(&artifact.label)
                            .size(14.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if theme::ghost_button(ui, "Copy path") {
                            ui.ctx().copy_text(artifact.path.clone());
                        }
                    });
                });
                ui.add_space(6.0);
                theme::mono(ui, &artifact.path, theme::TEXT);
                ui.add_space(4.0);
                theme::caption(
                    ui,
                    &format!(
                        "{} bytes · md5 {}",
                        artifact.size, artifact.md5
                    ),
                );
            }),
            None => theme::card(ui, |ui| {
                theme::caption(
                    ui,
                    "No APK yet. A build that succeeds leaves its file here with the size and md5 beside it.",
                );
            }),
        }

        if let Some(job) = self.latest_apk_job() {
            ui.add_space(4.0);
            theme::section_label(ui, "Build output");
            ui.add_space(6.0);
            theme::log_view(ui, job.tail(24_000), 260.0);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                theme::caption(ui, &format!("{} · {}", job.title, job.state.label()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::ghost_button(ui, "Open in Console") {
                        self.selected_job = Some(job.id);
                        self.tab = Tab::Console;
                    }
                });
            });
        }
    }

    fn onboarding(&mut self, ui: &mut egui::Ui) {
        theme::warning_card(ui, |ui| {
            theme::section_label(ui, "First run");
            theme::body(
                ui,
                "Every pane works without a checkout: this one says what a build needs, Settings shows the toolchain it found, Utilities installs what is missing, and Console stays empty until something runs. Point at your clone and the build button becomes the next step.",
                theme::TEXT,
            );
            ui.add_space(10.0);
            let mut repo = self.draft("repo", &self.settings.repo);
            ui.horizontal(|ui| {
                let response = theme::field(ui, &mut repo, "/home/you/glory", 380.0);
                self.edited("repo", repo.clone(), &response);
                if theme::ghost_button(ui, "Use this folder") {
                    self.change("repo", &repo);
                }
                if theme::ghost_button(ui, "Find a checkout") {
                    self.repo_scan = Some(build::repo_candidates(&sys::home()));
                }
            });
            if !self.settings.repo.trim().is_empty() && !self.repo_is_checkout() {
                ui.add_space(6.0);
                theme::caption(
                    ui,
                    "That folder is not this checkout: it needs Cargo.toml and android/app/build.gradle.kts.",
                );
            }
        });
    }

    fn settings_pane(&mut self, ui: &mut egui::Ui) {
        theme::heading(ui, "Settings");
        theme::subtitle(
            ui,
            "Every path and switch the build reads. An empty field means \"find it\"; the grey text in it is what was found and will be used.",
        );
        ui.add_space(16.0);

        theme::section_label(ui, "Toolchain");
        ui.add_space(6.0);
        let snapshot = self.snapshot.clone();
        theme::card(ui, |ui| {
            let rows: Vec<(&str, &str, &str, String, Option<String>)> = vec![
                (
                    "jdk",
                    "JDK home",
                    "Gradle 8.14 runs on Java 17-24. Empty finds one; a wrong one stops Gradle at startup.",
                    self.settings.jdk.clone(),
                    snapshot.jdk.as_ref().map(|path| path.display().to_string()),
                ),
                (
                    "sdk",
                    "Android SDK",
                    "platforms;android-35 and build-tools;35.0.0 live here. Gradle reads ANDROID_HOME.",
                    self.settings.sdk.clone(),
                    snapshot.sdk.as_ref().map(|path| path.display().to_string()),
                ),
                (
                    "ndk",
                    "Android NDK",
                    "The cross-compiler and llvm-strip. r27 or newer; this build names 27.2.12479018.",
                    self.settings.ndk.clone(),
                    snapshot.ndk.as_ref().map(|path| path.display().to_string()),
                ),
                (
                    "cmake",
                    "CMake",
                    "Builds the shader translator for the phone. Empty finds the one on PATH or in the SDK.",
                    self.settings.cmake.clone(),
                    snapshot.cmake.as_ref().map(|path| path.display().to_string()),
                ),
                (
                    "cargo",
                    "Cargo",
                    "Builds the native library. Empty uses the one on PATH.",
                    self.settings.cargo.clone(),
                    snapshot.cargo.as_ref().map(|path| path.display().to_string()),
                ),
            ];
            for (index, (key, label, description, value, found)) in rows.into_iter().enumerate() {
                let mut text = self.draft(key, &value);
                let alternate = index % 2 == 1;
                let hint = found.clone().unwrap_or_else(|| "not found".into());
                theme::setting_row(ui, alternate, label, description, |ui| {
                    let response = theme::field(ui, &mut text, &hint, 330.0);
                    self.edited(key, text.clone(), &response);
                });
            }
        });

        ui.add_space(4.0);
        theme::section_label(ui, "Build");
        ui.add_space(6.0);
        theme::card(ui, |ui| {
            let mut gradle = self.draft("gradle_opts", &self.settings.gradle_opts);
            theme::setting_row(
                ui,
                false,
                "Gradle JVM options",
                "Exported as GRADLE_OPTS for the Gradle the project's script runs. Not task flags: the script chooses the task.",
                |ui| {
                    let response = theme::field(ui, &mut gradle, "-Xmx4g", 330.0);
                    self.edited("gradle_opts", gradle.clone(), &response);
                },
            );
            let mut tests = self.draft("test_args", &self.settings.test_args);
            theme::setting_row(
                ui,
                true,
                "cargo test arguments",
                "What the Utilities pane's test runner passes after `cargo test`, run in the checkout.",
                |ui| {
                    let response = theme::field(ui, &mut tests, "-p victory", 330.0);
                    self.edited("test_args", tests.clone(), &response);
                },
            );
            let mut verbose = self.settings.verbose;
            theme::setting_row(
                ui,
                false,
                "Verbose logging",
                "Exports RUST_LOG=debug and VICTORY_LOG=debug for the build, so the host prints what it normally keeps quiet.",
                |ui| {
                    if theme::switch(ui, verbose) {
                        verbose = !verbose;
                    }
                },
            );
            if verbose != self.settings.verbose {
                self.change("verbose", if verbose { "1" } else { "0" });
            }
        });

        ui.add_space(4.0);
        theme::section_label(ui, "Environment");
        ui.add_space(6.0);
        theme::card(ui, |ui| {
            theme::caption(
                ui,
                "Extra KEY=value pairs, exported to the build and every tool it runs. Comments and blank lines are kept.",
            );
            ui.add_space(6.0);
            let mut text = self.draft("env_text", &self.settings.env_text);
            let response = theme::text_area(ui, &mut text, 7);
            self.edited("env_text", text, &response);
            let (pairs, bad) = self.settings.environment_pairs();
            if !bad.is_empty() {
                theme::caption(
                    ui,
                    &format!("{} line(s) are not NAME=value and will not be exported: {}", bad.len(), bad.join(", ")),
                );
            } else {
                theme::caption(ui, &format!("{} pair(s) will be exported.", pairs.len()));
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if theme::danger_button(ui, "Reset every setting") {
                self.confirm = Some(Confirm {
                    title: "Reset every setting".into(),
                    body: "The tool's own settings go back to their first-run values: the checkout, the variant, the paths and the environment list. Nothing in the checkout is touched.".into(),
                    hint: "Type RESET to confirm.".into(),
                    word: "RESET".into(),
                    typed: String::new(),
                    action: ConfirmAction::Reset,
                });
            }
            if theme::ghost_button(ui, "Re-detect the toolchain") {
                self.detecting = true;
                self.detect_deps();
            }
            theme::caption(ui, &format!("{} of {} tools ready.", self.ready_count().0, self.ready_count().1));
        });
    }

    fn utilities_pane(&mut self, ui: &mut egui::Ui) {
        theme::heading(ui, "Utilities");
        theme::subtitle(
            ui,
            "The toolchain the build needs, what was found, and one button each to install what is missing — into ~/.victory.",
        );
        ui.add_space(16.0);

        ui.horizontal(|ui| {
            theme::section_label(ui, "Dependencies");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::ghost_button(ui, "Check again") {
                    self.detecting = true;
                    self.detect_deps();
                }
            });
        });
        ui.add_space(6.0);
        let snapshot = self.snapshot.clone();
        for (index, dep) in snapshot.deps.iter().enumerate() {
            let ready = dep.readiness == deps::Readiness::Ready;
            theme::card(ui, |ui| {
                ui.horizontal(|ui| {
                    theme::dot(ui, if ready { theme::ACCENT } else { theme::WARN });
                    ui.label(RichText::new(&dep.name).size(14.0).strong().color(theme::TEXT));
                    if ready {
                        theme::tag(ui, "READY", theme::ACCENT);
                    } else {
                        theme::tag(ui, "MISSING", theme::WARN);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let label = if ready { "Reinstall" } else { "Install" };
                        if theme::ghost_button_enabled(ui, label, dep.installable) {
                            self.start_install(dep.id);
                        }
                    });
                });
                theme::caption(ui, &dep.purpose);
                ui.add_space(2.0);
                theme::caption(ui, &format!("Without it: {}", dep.if_wrong));
                ui.add_space(2.0);
                theme::mono(
                    ui,
                    &format!(
                        "{} · needs {} · {}",
                        dep.version.clone().unwrap_or_else(|| "not found".into()),
                        dep.requirement,
                        dep.detail
                    ),
                    theme::FAINT,
                );
                if let Some(job) = self
                    .jobs
                    .recent(12)
                    .into_iter()
                    .find(|job| job.kind == "install" && job.title == format!("install {}", dep.id))
                {
                    ui.add_space(6.0);
                    theme::log_view(ui, job.tail(8_000), 120.0);
                }
            });
            let _ = index;
        }
        if snapshot.deps.is_empty() {
            theme::card(ui, |ui| {
                theme::caption(ui, "Checking what is installed…");
            });
        }

        ui.add_space(4.0);
        theme::section_label(ui, "Tests");
        ui.add_space(6.0);
        theme::card(ui, |ui| {
            theme::caption(
                ui,
                "Runs the workspace's own tests in the checkout, with the arguments from Settings.",
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if theme::ghost_button_enabled(ui, "Run cargo test", self.repo_is_checkout()) {
                    self.start_tests();
                }
                theme::mono(ui, &format!("cargo test {}", self.settings.test_args), theme::DIM);
            });
            if let Some(job) = self.jobs.latest_of(&["test"]) {
                ui.add_space(8.0);
                theme::caption(
                    ui,
                    &format!("{} · {}", job.state.label(), job.message),
                );
                theme::log_view(ui, job.tail(12_000), 180.0);
            }
        });

        ui.add_space(4.0);
        theme::section_label(ui, "Diagnostics");
        ui.add_space(6.0);
        theme::card(ui, |ui| {
            theme::caption(
                ui,
                "One text file with the versions, the paths, the settings and the last build's log — what you would paste into a bug report.",
            );
            ui.add_space(8.0);
            if theme::ghost_button(ui, "Gather diagnostics") {
                self.gather_diagnostics();
            }
        });
    }

    fn console_pane(&mut self, ui: &mut egui::Ui) {
        theme::heading(ui, "Console");
        theme::subtitle(
            ui,
            "The raw output of the last thing this tool ran, filterable, with the exact command lines above it.",
        );
        ui.add_space(14.0);
        let recent = self.jobs.recent(8);
        if recent.is_empty() {
            theme::card(ui, |ui| {
                theme::caption(
                    ui,
                    "Nothing has run yet. A build, an install, a test run or a clean writes its output here — and to ~/.victory/logs.",
                );
            });
            return;
        }
        let selected = self
            .selected_job
            .filter(|id| recent.iter().any(|job| job.id == *id))
            .unwrap_or_else(|| recent[0].id);
        ui.horizontal_wrapped(|ui| {
            for job in &recent {
                let label = format!(
                    "{} {}",
                    job.title,
                    if job.state == JobState::Running { "…" } else { "" }
                );
                let chosen = job.id == selected;
                let text = RichText::new(label)
                    .size(12.0)
                    .color(if chosen { theme::ON_ACCENT } else { theme::DIM });
                let button = egui::Button::new(text)
                    .fill(if chosen { theme::ACCENT } else { theme::RAISED })
                    .stroke(egui::Stroke::new(1.0_f32, theme::STROKE))
                    .corner_radius(8);
                if ui.add(button).clicked() {
                    self.selected_job = Some(job.id);
                }
            }
        });
        ui.add_space(10.0);
        if let Some(job) = self.jobs.get(selected) {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.console_filter)
                        .hint_text("filter lines")
                        .font(egui::FontId::monospace(12.0))
                        .desired_width(260.0),
                );
                if theme::ghost_button(ui, "Copy log") {
                    ui.ctx().copy_text(job.log.clone());
                }
                if !job.commands.is_empty() && theme::ghost_button(ui, "Copy command") {
                    ui.ctx().copy_text(job.commands.join("\n"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    theme::caption(
                        ui,
                        &format!(
                            "{} · {} · {}",
                            job.title,
                            job.state.label(),
                            job.ended
                                .map(|ended| format!("{}", ended.saturating_sub(job.started)))
                                .map(|seconds| format!("{seconds}s"))
                                .unwrap_or_else(|| "now".into())
                        ),
                    );
                });
            });
            ui.add_space(8.0);
            if !job.commands.is_empty() {
                theme::subsection(ui, "Command lines");
                for command in &job.commands {
                    theme::mono(ui, command, theme::TEXT);
                }
                ui.add_space(8.0);
            }
            let filter = self.console_filter.to_lowercase();
            let text = if filter.is_empty() {
                job.tail(200_000).to_string()
            } else {
                job.log
                    .lines()
                    .filter(|line| line.to_lowercase().contains(&filter))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            theme::log_view(ui, &text, 460.0);
            ui.add_space(8.0);
            theme::caption(
                ui,
                &format!(
                    "Full log: {}",
                    jobs::log_path(job.id, &job.kind).display()
                ),
            );
        }
    }

    // ---- the shell ---------------------------------------------------

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Glory").size(26.0).strong().color(theme::TEXT));
            ui.allocate_exact_size(Vec2::new(1.0, 1.0), egui::Sense::hover());
            let (rect, _) = ui.allocate_exact_size(Vec2::new(9.0, 9.0), egui::Sense::hover());
            ui.painter().circle_filled(
                rect.center() + Vec2::new(0.0, -7.0),
                4.5,
                theme::ACCENT,
            );
        });
        ui.label(RichText::new("build tool").size(11.5).color(theme::FAINT));
        ui.add_space(22.0);
        for tab in [Tab::Build, Tab::Settings, Tab::Utilities, Tab::Console] {
            if theme::nav_item(ui, tab.label(), self.tab == tab) {
                self.tab = tab;
            }
            ui.add_space(2.0);
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
            ui.add_space(8.0);
            theme::mono(ui, &self.commit, theme::FAINT);
            ui.add_space(2.0);
            theme::mono(
                ui,
                &format!("v{} · {}", env!("CARGO_PKG_VERSION"), Os::here().key()),
                theme::FAINT,
            );
            ui.add_space(6.0);
            theme::hairline(ui);
        });
    }

    fn footer(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            let (colour, status) = self.status();
            theme::dot(ui, colour);
            ui.label(RichText::new(status).size(13.0).color(theme::TEXT));
            if let Some((message, ok)) = &self.note {
                ui.add_space(12.0);
                ui.label(
                    RichText::new(message)
                        .size(12.0)
                        .color(if *ok { theme::DIM } else { theme::BAD }),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let building = self.build_running();
                let busy = building || self.clean_running();
                if theme::primary_button(ui, if building { "Building…" } else { "Build APK" }, !busy) {
                    self.start_build();
                }
                ui.add_space(6.0);
                if theme::ghost_button_enabled(ui, "Clean", !busy) {
                    self.confirm = Some(Confirm {
                        title: "Clean the build output".into(),
                        body: "Removes android/app/build, android/build and the staged libvictory_android.so, then runs Gradle's clean. The checkout's sources are untouched; the next build takes as long as a first build.".into(),
                        hint: "Type CLEAN to confirm.".into(),
                        word: "CLEAN".into(),
                        typed: String::new(),
                        action: ConfirmAction::Clean,
                    });
                }
            });
        });
    }

    /// Draws every pane once into a context with no window and no GPU: the
    /// check that `--self-test` runs where there is no display. Returns the
    /// number of shapes egui produced, so a silently empty frame fails.
    pub fn render_headless(&mut self) -> usize {
        let context = egui::Context::default();
        theme::install(&context);
        let mut shapes = 0usize;
        for tab in Tab::ALL {
            self.tab = tab;
            let output = context.run(egui::RawInput::default(), |context| {
                egui::SidePanel::left("headless-sidebar")
                    .exact_width(202.0)
                    .show(context, |ui| self.sidebar(ui));
                egui::TopBottomPanel::bottom("headless-footer")
                    .exact_height(62.0)
                    .show(context, |ui| self.footer(ui));
                egui::CentralPanel::default().show(context, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.pane(ui));
                });
            });
            shapes += output.shapes.len();
        }
        shapes
    }

    fn pane(&mut self, ui: &mut egui::Ui) {
        ui.set_width(ui.available_width().min(CONTENT_WIDTH));
        match self.tab {
            Tab::Build => self.build_pane(ui),
            Tab::Settings => self.settings_pane(ui),
            Tab::Utilities => self.utilities_pane(ui),
            Tab::Console => self.console_pane(ui),
        }
    }

    fn confirm_window(&mut self, context: &egui::Context) {
        let Some(confirm) = self.confirm.as_mut() else {
            return;
        };
        let mut close = false;
        let mut run = false;
        egui::Window::new(&confirm.title)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(context, |ui| {
                ui.set_max_width(430.0);
                ui.label(RichText::new(&confirm.body).size(13.0).color(theme::DIM));
                ui.add_space(8.0);
                ui.label(RichText::new(&confirm.hint).size(12.0).color(theme::WARN));
                ui.add_space(8.0);
                ui.add(
                    egui::TextEdit::singleline(&mut confirm.typed)
                        .hint_text(&confirm.word)
                        .font(egui::FontId::monospace(13.0))
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if theme::ghost_button(ui, "Cancel") {
                        close = true;
                    }
                    let typed = confirm.typed.trim().eq_ignore_ascii_case(&confirm.word);
                    if theme::primary_button(ui, "Do it", typed) {
                        run = true;
                    }
                });
            });
        if context.input(|input| input.key_pressed(egui::Key::Escape)) {
            close = true;
        }
        if run {
            let action = self.confirm.as_ref().map(|confirm| confirm.action);
            self.confirm = None;
            match action {
                Some(ConfirmAction::Clean) => self.start_clean(),
                Some(ConfirmAction::Reset) => {
                    self.settings = Settings::defaults();
                    self.edits.clear();
                    self.save();
                    self.detect_deps();
                }
                None => {}
            }
        } else if close {
            self.confirm = None;
        }
    }
}

impl eframe::App for Launcher {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(snapshot) = self.deps_rx.try_recv() {
            self.snapshot = snapshot;
            self.detecting = false;
        }
        if self.detecting {
            context.request_repaint_after(Duration::from_millis(300));
        }
        if self.jobs.running() {
            context.request_repaint_after(Duration::from_millis(200));
        }
        if let Some(job) = self.latest_apk_job() {
            // The newest finished build is the one the card shows: a second build
            // that produced different bytes must replace the first one's path,
            // size and md5, and a build that failed shows nothing built.
            if job.state != JobState::Running {
                self.last_artifact = job.artifact.clone();
            }
        }
        if self.note.is_some() && self.written.elapsed() > Duration::from_secs(6) {
            // A saved note is not a permanent banner.
            if let Some((_, ok)) = &self.note {
                if *ok {
                    self.note = None;
                }
            }
        }

        egui::SidePanel::left("sidebar")
            .exact_width(202.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(14, 10)),
            )
            .show(context, |ui| self.sidebar(ui));

        egui::TopBottomPanel::bottom("footer")
            .exact_height(62.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin::symmetric(22, 10))
                    .stroke(egui::Stroke::new(1.0_f32, theme::HAIRLINE)),
            )
            .show(context, |ui| self.footer(ui));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(egui::Margin {
                        left: 26,
                        right: 26,
                        top: 18,
                        bottom: 8,
                    }),
            )
            .show(context, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.pane(ui);
                    });
            });

        self.confirm_window(context);
    }
}

/// The pane the window opens on. A flag for the same reason a log has a
/// `--verbose`: a screenshot or a first run can say which pane matters.
fn initial_tab() -> Tab {
    match std::env::var("VICTORY_PANE").ok().as_deref() {
        Some("settings") => Tab::Settings,
        Some("utilities") => Tab::Utilities,
        Some("console") => Tab::Console,
        _ => Tab::Build,
    }
}

pub fn load_settings() -> Settings {
    match std::fs::read_to_string(sys::config_file()) {
        Ok(text) => {
            let (settings, unknown) = Settings::parse(&text);
            if !unknown.is_empty() {
                eprintln!(
                    "launcher: {} line(s) in {} were not understood",
                    unknown.len(),
                    sys::config_file().display()
                );
            }
            settings
        }
        Err(_) => {
            let settings = Settings::defaults();
            if let Some(parent) = sys::config_file().parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(sys::config_file(), settings.to_text());
            settings
        }
    }
}

/// The checkout's own commit, for the sidebar. Not a build stamp: it says what
/// a build of that checkout came from, which is what a bug report needs. A
/// checkout that is not a git tree says so rather than inventing one.
fn git_commit(repo: &Path) -> String {
    if !repo.is_dir() {
        return "no checkout".into();
    }
    let output = std::process::Command::new("git")
        .args(["rev-parse", "--short=8", "HEAD"])
        .current_dir(repo)
        .output();
    match output {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let hex_only = !text.is_empty()
                && text.len() <= 40
                && text.chars().all(|character| character.is_ascii_hexdigit());
            if hex_only {
                format!("commit {text}")
            } else {
                "not a git checkout".into()
            }
        }
        _ => "not a git checkout".into(),
    }
}

fn exit_text(status: std::process::ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("code {code}"),
        None => "a signal".to_string(),
    }
}
