//! What the build needs, whether it is here, and the one button per row that
//! fetches it into `~/.victory`.
//!
//! The list is the project's own: `docs/android.md` names the JDK and the SDK
//! packages (`platforms;android-35`, `build-tools;35.0.0`, `platform-tools`,
//! `ndk;27.2.12479018`), `android/README.md` names CMake, Ninja and libclang
//! for the shader translator, and the workspace's `rust-toolchain.toml` names
//! the toolchain and the `aarch64-linux-android` target.
//!
//! Nothing here installs itself. A row says what it is for, what it found, what
//! breaks without it, and starts work only when the button is pressed.

use std::path::{Path, PathBuf};

use crate::settings::Settings;
use crate::sys::{self, Os};

/// The SDK packages, in the versions this project's build files name.
pub const PLATFORM: &str = "android-35";
pub const BUILD_TOOLS: &str = "35.0.0";
pub const NDK: &str = "27.2.12479018";
pub const CMAKE: &str = "3.22.1";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Readiness {
    Ready,
    Missing,
}

impl Readiness {
    pub fn key(self) -> &'static str {
        match self {
            Readiness::Ready => "ready",
            Readiness::Missing => "missing",
        }
    }
}

/// One row of the dependency panel.
#[derive(Clone, Debug)]
pub struct Dep {
    pub id: &'static str,
    pub name: String,
    pub purpose: String,
    pub if_wrong: String,
    pub requirement: String,
    pub version: Option<String>,
    pub detail: String,
    pub readiness: Readiness,
    pub installable: bool,
}

impl Dep {
    pub fn ready(&self) -> bool {
        self.readiness == Readiness::Ready
    }
}

/// Where every tool was found, so a later step does not search twice.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub sdk: Option<PathBuf>,
    pub ndk: Option<PathBuf>,
    pub jdk: Option<PathBuf>,
    pub adb: Option<PathBuf>,
    pub sdkmanager: Option<PathBuf>,
    pub cmake: Option<PathBuf>,
    pub ninja: Option<PathBuf>,
    pub libclang: Option<PathBuf>,
    pub git: Option<PathBuf>,
    pub python: Option<PathBuf>,
    pub cargo: Option<PathBuf>,
    pub rustc: Option<PathBuf>,
    pub rust_target: bool,
    /// The checkout the probes ran in, so a row can report the toolchain that
    /// repository pins rather than the machine's default.
    pub checkout: String,
    pub deps: Vec<Dep>,
}

impl Snapshot {
    pub fn ready_count(&self) -> (usize, usize) {
        (
            self.deps.iter().filter(|dep| dep.ready()).count(),
            self.deps.len(),
        )
    }

    /// The directories a child process gets in front of its PATH: what this
    /// panel installed, in the order the project's scripts expect to find it.
    pub fn path_prefixes(&self) -> Vec<PathBuf> {
        let mut prefixes = Vec::new();
        if let Some(adb) = self.adb.as_ref().and_then(|adb| adb.parent()) {
            prefixes.push(adb.to_path_buf());
        }
        if let Some(sdk) = self.sdk.as_ref() {
            prefixes.push(sdk.join("cmdline-tools/latest/bin"));
            prefixes.push(sdk.join("cmdline-tools/bin"));
            prefixes.push(sdk.join("platform-tools"));
            prefixes.push(sdk.join("cmake").join(CMAKE).join("bin"));
        }
        if let Some(ndk) = self.ndk.as_ref() {
            let host = match Os::here() {
                Os::Windows => "windows-x86_64",
                Os::Mac => "darwin-x86_64",
                Os::Linux => "linux-x86_64",
            };
            prefixes.push(ndk.join("toolchains/llvm/prebuilt").join(host).join("bin"));
        }
        if let Some(jdk) = self.jdk.as_ref() {
            prefixes.push(jdk.join("bin"));
        }
        if let Some(cargo) = self.cargo.as_ref().and_then(|cargo| cargo.parent()) {
            prefixes.push(cargo.to_path_buf());
        }
        prefixes.push(sys::home().join(".cargo/bin"));
        prefixes.push(sys::home().join(".local/bin"));
        prefixes.push(sys::home().join(".victory/tools/bin"));
        if let Some(python) = self.python.as_ref().and_then(|python| python.parent()) {
            prefixes.push(python.to_path_buf());
        }
        prefixes
    }
}

fn env_of(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

/// Runs a tool and returns the first line it prints, or nothing.
fn version_line(program: &Path, args: &[&str]) -> Option<String> {
    version_line_in(program, args, None)
}

/// A version line the directory's toolchain answers, when there is one.
fn version_line_in(program: &Path, args: &[&str], directory: Option<&Path>) -> Option<String> {
    sys::capture_in(program, args, directory)
        .ok()
        .and_then(|text| sys::first_line(&text))
}

/// `android-35` is the directory name; the package is `platforms;android-35`.
fn platform_dir(sdk: &Path, platform: &str) -> PathBuf {
    sdk.join("platforms").join(platform)
}

/// Reads the revision a package announces, when the package is there at all.
/// An absent directory is not a version, and a row that says `android-35` while
/// the folder is missing would be the one lie this panel cannot afford.
fn package_version(dir: &Path) -> Option<String> {
    if !dir.is_dir() {
        return None;
    }
    sys::property(&dir.join("source.properties"), "Pkg.Revision").or_else(|| {
        dir.file_name()
            .map(|name| name.to_string_lossy().to_string())
    })
}

/// Finds the JDK the build can use: 17 through 24, which is what Gradle 8.14
/// accepts and what `scripts/android/env.ps1` resolves.
pub fn find_jdk() -> Option<(PathBuf, u32)> {
    for candidate in jdk_candidates(&env_of, &sys::home()) {
        if !sys::looks_like_jdk(&candidate) {
            continue;
        }
        let java = candidate.join("bin").join(Os::here().exe("java"));
        if let Some(line) = version_line(&java, &["-version"]) {
            if let Some(major) = sys::java_major(&line) {
                if sys::java_usable(major) {
                    return Some((candidate, major));
                }
            }
        }
    }
    None
}

/// Finds `sdkmanager`, wherever this panel or the user's SDK put it.
pub fn find_sdkmanager(sdk: &Path, extra: &[PathBuf]) -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "sdkmanager.bat"
    } else {
        "sdkmanager"
    };
    let mut candidates = vec![
        sdk.join("cmdline-tools/latest/bin").join(name),
        sdk.join("cmdline-tools/bin").join(name),
    ];
    if let Ok(entries) = std::fs::read_dir(sdk.join("cmdline-tools")) {
        for entry in entries.flatten() {
            candidates.push(entry.path().join("bin").join(name));
        }
    }
    candidates.extend_from_slice(extra);
    candidates.into_iter().find(|path| path.is_file())
}

/// True when the Rust toolchain of this machine has the Android standard
/// library: `sysroot/lib/rustlib/aarch64-linux-android` is the file the target
/// adds, and its absence is exactly what makes the build fail.
/// The same question asked in a directory, so the answer is about the toolchain
/// that repository pins rather than whichever one PATH happens to offer.
pub fn has_android_target_in(rustc: &Path, directory: Option<&Path>) -> bool {
    let Ok(sysroot) = sys::capture_in(rustc, &["--print", "sysroot"], directory) else {
        return false;
    };
    let sysroot = sysroot.trim();
    !sysroot.is_empty()
        && Path::new(sysroot)
            .join("lib/rustlib/aarch64-linux-android")
            .is_dir()
}

/// The SDK roots, in the order this tool promises: the folder it manages, then
/// the environment, then where the platform installers usually put one. A path
/// only counts when it exists, so an empty managed folder never hides a real SDK.
pub fn sdk_candidates(env: &dyn Fn(&str) -> Option<String>, home: &Path) -> Vec<PathBuf> {
    let mut candidates = vec![sys::managed_sdk()];
    for key in ["ANDROID_SDK_ROOT", "ANDROID_HOME"] {
        if let Some(value) = env(key) {
            candidates.push(PathBuf::from(value));
        }
    }
    candidates.extend([
        home.join("Android/Sdk"),
        home.join("Library/Android/sdk"),
        home.join("android-sdk"),
        PathBuf::from("/usr/lib/android-sdk"),
    ]);
    // Android Studio's default on Windows, which `scripts/android/env.ps1` also
    // reads: without it a normal installed SDK looks absent.
    if let Some(local) = env("LOCALAPPDATA") {
        candidates.push(PathBuf::from(local).join("Android/Sdk"));
    }
    candidates
}

/// The folders an install step writes into and expects to exist first: `tar -C`
/// and `unzip -d` both refuse a destination that is not there, and the JDK's is
/// a version folder rather than the managed root.
pub fn install_dirs(id: &str) -> Vec<PathBuf> {
    match id {
        "jdk" => vec![sys::managed_jdk().join("21")],
        _ => Vec::new(),
    }
}

/// The NDKs, in the same order. An NDK is always inside an SDK's `ndk/` folder,
/// so the managed SDK is searched before the environment's.
pub fn ndk_candidates(env: &dyn Fn(&str) -> Option<String>, sdk: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for base in [Some(sys::managed_sdk()), sdk.map(Path::to_path_buf)]
        .into_iter()
        .flatten()
    {
        if let Some(found) = sys::newest_version_dir(&base.join("ndk")) {
            candidates.push(found);
        }
    }
    for key in ["ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"] {
        if let Some(value) = env(key) {
            candidates.push(PathBuf::from(value));
        }
    }
    candidates
}

/// The JDKs to try, managed first: a tarball this tool unpacked needs no
/// administrator and no package manager, so it must win over the system's.
pub fn jdk_candidates(env: &dyn Fn(&str) -> Option<String>, home: &Path) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(sys::managed_jdk()) {
        let mut managed: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        managed.sort();
        candidates.extend(managed.into_iter().rev());
    }
    if let Some(home_dir) = env("JAVA_HOME") {
        candidates.push(PathBuf::from(home_dir));
    }
    for base in [
        home.join("Android/Android Studio/jbr"),
        home.join("android-studio/jbr"),
        PathBuf::from("/usr/lib/jvm"),
        PathBuf::from("/opt/android-studio/jbr"),
    ] {
        if sys::looks_like_jdk(&base) {
            candidates.push(base);
        } else if let Ok(entries) = std::fs::read_dir(&base) {
            let mut found: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
            found.sort();
            candidates.extend(found.into_iter().rev());
        }
    }
    if cfg!(windows) {
        for key in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
            if let Some(base) = env(key) {
                let base = PathBuf::from(base);
                for candidate in [
                    base.join("Java"),
                    base.join("Eclipse Adoptium"),
                    base.join("Microsoft"),
                    base.join("Programs/Eclipse Adoptium"),
                    base.join("Android/Android Studio/jbr"),
                ] {
                    if sys::looks_like_jdk(&candidate) {
                        candidates.push(candidate);
                    } else if let Ok(entries) = std::fs::read_dir(&candidate) {
                        let mut found: Vec<PathBuf> =
                            entries.flatten().map(|entry| entry.path()).collect();
                        found.sort();
                        candidates.extend(found.into_iter().rev());
                    }
                }
            }
        }
    }
    candidates
}

/// Looks a program up the way every row does: managed folders first, then PATH,
/// then the platform defaults. The order is `sys::search_order`, tested there.
pub fn locate(name: &str, managed: &[PathBuf], defaults: &[PathBuf]) -> Option<PathBuf> {
    sys::find_program(name, &sys::search_order(managed, sys::path_dirs(), defaults))
}

/// A path a person typed: a directory, or nothing.
fn existing_dir(text: &str) -> Option<PathBuf> {
    let path = PathBuf::from(text.trim());
    path.is_dir().then_some(path)
}

/// A tool a person typed: the file itself, or an executable on PATH.
fn existing_tool(text: &str) -> Option<PathBuf> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = PathBuf::from(trimmed);
    if path.is_file() {
        return Some(path);
    }
    sys::which(trimmed, &[])
}

/// Detects every row, with the Settings pane's paths taking precedence over
/// the environment and the panel's own managed folders. The result is cached by
/// the caller and refreshed after an install, so a row turns green without a
/// restart.
pub fn detect(settings: &Settings) -> Snapshot {
    let os = Os::here();
    let home = sys::home();
    let mut snapshot = Snapshot::default();

    snapshot.sdk = existing_dir(&settings.sdk)
        .or_else(|| sdk_candidates(&env_of, &home).into_iter().find(|path| path.is_dir()));
    snapshot.ndk = existing_dir(&settings.ndk).or_else(|| {
        ndk_candidates(&env_of, snapshot.sdk.as_deref())
            .into_iter()
            .find(|path| path.is_dir())
    });
    snapshot.jdk = existing_dir(&settings.jdk)
        .filter(|path| sys::looks_like_jdk(path))
        .or_else(|| find_jdk().map(|(path, _)| path));

    // sdkmanager is only ever inside an SDK; without one there is nothing to run,
    // and the row says so instead of pointing at a folder that is not there.
    let sdk = snapshot.sdk.clone().unwrap_or_default();
    snapshot.sdkmanager = if sdk.as_os_str().is_empty() {
        None
    } else {
        find_sdkmanager(&sdk, &[])
    };

    let mut managed: Vec<PathBuf> = Vec::new();
    if let Some(ndk) = snapshot.ndk.as_ref() {
        let host = match os {
            Os::Windows => "windows-x86_64",
            Os::Mac => "darwin-x86_64",
            Os::Linux => "linux-x86_64",
        };
        managed.push(ndk.join("toolchains/llvm/prebuilt").join(host).join("bin"));
    }
    if !sdk.as_os_str().is_empty() {
        managed.push(sdk.join("cmake").join(CMAKE).join("bin"));
        managed.push(sdk.join("platform-tools"));
    }
    managed.push(home.join(".cargo/bin"));
    let defaults = vec![
        home.join(".local/bin"),
        home.join(".victory/tools/bin"),
        home.join(".cargo/bin"),
    ];

    snapshot.cmake = existing_tool(&settings.cmake)
        .or_else(|| locate("cmake", &managed, &defaults));
    snapshot.ninja = locate("ninja", &managed, &defaults);
    snapshot.libclang = sys::libclang_candidates(&home, &sdk)
        .iter()
        .find_map(|directory| sys::holds_library(directory, "libclang"))
        .or_else(|| find_python_libclang(&home));
    snapshot.git = locate("git", &managed, &defaults);
    snapshot.python = locate("python3", &managed, &defaults)
        .or_else(|| locate("python", &managed, &defaults));
    snapshot.cargo = existing_tool(&settings.cargo).or_else(|| locate("cargo", &managed, &defaults));
    snapshot.rustc = locate("rustc", &managed, &defaults);
    let checkout = existing_dir(&settings.repo);
    snapshot.rust_target = snapshot
        .rustc
        .as_ref()
        .map(|rustc| has_android_target_in(rustc, checkout.as_deref()))
        .unwrap_or(false);

    // adb is not on the build path; it is listed because a build tool that can
    // install the APK it made needs platform-tools, and a person should see it.
    snapshot.adb = locate("adb", &managed, &defaults);

    snapshot.checkout = settings.repo.trim().to_string();
    snapshot.deps = rows(&snapshot, &sdk);
    snapshot
}

/// The library bindgen loads, when the Python `clang` package is the one that
/// supplied it.
fn find_python_libclang(home: &Path) -> Option<PathBuf> {
    let mut bases: Vec<PathBuf> = vec![
        home.join(".local/lib"),
        home.join(".local/share"),
        home.join("Library/Python"),
    ];
    if let Some(local) = env_of("LOCALAPPDATA") {
        bases.push(PathBuf::from(&local).join("Programs/Python"));
        bases.push(PathBuf::from(&local).join("Packages"));
    }
    bases.iter().find_map(|base| search_libclang(base, 0))
}

fn search_libclang(directory: &Path, depth: usize) -> Option<PathBuf> {
    if depth > 6 || !directory.is_dir() {
        return None;
    }
    if directory.file_name().is_some_and(|name| name == "native") {
        if let Some(found) = sys::holds_library(directory, "libclang") {
            return Some(found);
        }
    }
    for entry in std::fs::read_dir(directory).ok()?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = search_libclang(&path, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

fn row(
    id: &'static str,
    name: String,
    purpose: &str,
    if_wrong: &str,
    requirement: String,
    version: Option<String>,
    detail: String,
    ready: bool,
    installable: bool,
) -> Dep {
    Dep {
        id,
        name,
        purpose: purpose.to_string(),
        if_wrong: if_wrong.to_string(),
        requirement,
        version,
        detail,
        readiness: if ready {
            Readiness::Ready
        } else {
            Readiness::Missing
        },
        installable,
    }
}

/// The twelve rows, in the order a fresh machine needs them.
fn rows(snapshot: &Snapshot, sdk: &Path) -> Vec<Dep> {
    let mut rows = Vec::new();
    let checkout = existing_dir(&snapshot.checkout);

    let cargo_version = snapshot
        .cargo
        .as_ref()
        .and_then(|cargo| version_line_in(cargo, &["--version"], checkout.as_deref()));
    rows.push(row(
        "rust",
        "Rust toolchain".into(),
        "Compiles the desktop host and the Android library. The workspace pins 1.98.1.",
        "The host build stops at the first crate; the Android library is not built at all, so the APK has no native code in it.",
        "1.98.1 (rust-toolchain.toml)".into(),
        cargo_version.clone(),
        snapshot
            .cargo
            .as_ref()
            .map(|cargo| cargo.display().to_string())
            .unwrap_or_else(|| "not found on PATH or in ~/.cargo/bin".into()),
        cargo_version.is_some(),
        true,
    ));

    rows.push(row(
        "rust-target",
        "Rust Android target".into(),
        "The aarch64-linux-android target the APK's native library is built for.",
        "`cargo build --target aarch64-linux-android` fails with 'can't find crate for core': the APK stage never happens.",
        "aarch64-linux-android".into(),
        if snapshot.rust_target {
            Some("installed".into())
        } else {
            None
        },
        if snapshot.cargo.is_some() {
            "added with `rustup target add aarch64-linux-android`".into()
        } else {
            "needs the Rust toolchain first".into()
        },
        snapshot.rust_target,
        snapshot.cargo.is_some(),
    ));

    let jdk = find_jdk();
    rows.push(row(
        "jdk",
        "JDK 17-24".into(),
        "Gradle 8.14 and the Android Gradle plugin run on it; it also runs sdkmanager.",
        "Gradle refuses to start ('Unsupported class file major version') and nothing packages the APK.",
        "17 through 24; 21 is what the plugin is tested against".into(),
        jdk.as_ref().map(|(_, major)| format!("Java {major}")),
        jdk.as_ref()
            .map(|(path, _)| path.display().to_string())
            .unwrap_or_else(|| "no usable JDK found".into()),
        jdk.is_some(),
        true,
    ));

    rows.push(row(
        "cmdline-tools",
        "Android cmdline-tools".into(),
        "`sdkmanager`, which installs every other Android row below.",
        "The platform, build-tools and NDK rows cannot be installed from here; you would fetch them by hand.",
        "latest".into(),
        snapshot
            .sdkmanager
            .as_ref()
            .map(|_| "present".to_string()),
        snapshot
            .sdkmanager
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| format!("not in {}", sdk.join("cmdline-tools").display())),
        snapshot.sdkmanager.is_some(),
        true,
    ));

    let adb_version = snapshot
        .adb
        .as_ref()
        .and_then(|adb| version_line(adb, &["--version"]));
    rows.push(row(
        "platform-tools",
        "Android platform-tools (adb)".into(),
        "Talks to the phone: install the APK, copy the title, open the tunnel, read the battery.",
        "No row on the Play tab can reach the phone; every button that touches it says 'no device'.",
        "any recent revision".into(),
        adb_version.clone(),
        snapshot
            .adb
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "adb not found".into()),
        adb_version.is_some(),
        true,
    ));

    let platform = platform_dir(sdk, PLATFORM);
    rows.push(row(
        "platform",
        format!("Android platform {PLATFORM}"),
        "The `compileSdk = 35` the APK's build.gradle.kts names; without it Gradle cannot compile.",
        "Gradle says 'Failed to find target with hash string android-35' and stops before packaging.",
        format!("platforms;{PLATFORM}"),
        package_version(&platform),
        platform.display().to_string(),
        platform.is_dir(),
        true,
    ));

    let build_tools = sdk.join("build-tools").join(BUILD_TOOLS);
    rows.push(row(
        "build-tools",
        format!("Android build-tools {BUILD_TOOLS}"),
        "aapt2, d8 and zipalign, which turn the library and resources into an APK.",
        "Gradle fails at packaging with 'Failed to find build tools revision 35.0.0'.",
        format!("build-tools;{BUILD_TOOLS}"),
        package_version(&build_tools),
        build_tools.display().to_string(),
        build_tools.is_dir(),
        true,
    ));

    let ndk = snapshot.ndk.clone();
    rows.push(row(
        "ndk",
        format!("Android NDK {NDK}"),
        "clang for aarch64, llvm-strip and llvm-readelf: the cross-compiler and the 16 KB page check.",
        "`scripts/build-android.*` stops with 'Android NDK not found', and the shader translator has no C++ compiler for the phone.",
        format!("ndk;{NDK} (r27 or newer)"),
        ndk.as_ref().and_then(|root| {
            sys::property(&root.join("source.properties"), "Pkg.Revision")
                .or_else(|| root.file_name().map(|name| name.to_string_lossy().to_string()))
        }),
        ndk.as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "no NDK under the SDK".into()),
        ndk.is_some(),
        true,
    ));

    let cmake_version = snapshot
        .cmake
        .as_ref()
        .and_then(|cmake| version_line(cmake, &["--version"]));
    rows.push(row(
        "cmake",
        "CMake".into(),
        "Builds the shader translator (`dxil-spirv`) for the phone; the NDK's own CMake is enough.",
        "The Android library build fails in victory-dxil's CMake step; the APK then has no translator.",
        format!("cmake;{CMAKE} or newer"),
        cmake_version,
        snapshot
            .cmake
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not found on PATH or in the SDK".into()),
        snapshot.cmake.is_some(),
        true,
    ));

    let ninja_version = snapshot
        .ninja
        .as_ref()
        .and_then(|ninja| version_line(ninja, &["--version"]));
    rows.push(row(
        "ninja",
        "Ninja".into(),
        "The generator that CMake uses to cross-compile; the Visual Studio generator cannot.",
        "CMake stops with 'CMAKE_MAKE_PROGRAM not found', and the translator is never built.",
        "any recent version (ships with the SDK's CMake)".into(),
        ninja_version,
        snapshot
            .ninja
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not found on PATH or beside CMake".into()),
        snapshot.ninja.is_some(),
        true,
    ));

    rows.push(row(
        "libclang",
        "libclang".into(),
        "bindgen loads it to read the translator's C++ headers while building victory-dxil.",
        "The build stops with 'Unable to find libclang'; the Android library never links.",
        "any LLVM matching the NDK (or the Python `clang` package)".into(),
        snapshot.libclang.as_ref().map(|_| "present".to_string()),
        snapshot
            .libclang
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "no libclang.so/.dylib/.dll found".into()),
        snapshot.libclang.is_some(),
        true,
    ));

    let git_version = snapshot
        .git
        .as_ref()
        .and_then(|git| version_line(git, &["--version"]));
    rows.push(row(
        "git",
        "Git".into(),
        "The checkout this panel builds is a git tree; branch, status and the patch workflow need it.",
        "This panel never needs it to build, but a checkout without it cannot be updated or compared.",
        "any recent version".into(),
        git_version,
        snapshot
            .git
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not on PATH".into()),
        snapshot.git.is_some(),
        true,
    ));

    let python_version = snapshot
        .python
        .as_ref()
        .and_then(|python| version_line(python, &["--version"]));
    rows.push(row(
        "python",
        "Python 3".into(),
        "Only used to fetch libclang, and CMake and Ninja with pip on some machines.",
        "libclang then has to be installed by hand (apt, or LLVM's installer).",
        "3.8 or newer".into(),
        python_version,
        snapshot
            .python
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not on PATH".into()),
        snapshot.python.is_some(),
        true,
    ));

    rows
}

/// One command an install runs. `feed_yes` is for programs that ask for a
/// licence: the job answers from a file rather than from a prompt nobody sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub note: String,
    pub program: String,
    pub args: Vec<String>,
    pub feed_yes: bool,
}

impl Step {
    fn new(note: &str, program: impl Into<String>, args: &[&str]) -> Self {
        Step {
            note: note.to_string(),
            program: program.into(),
            args: args.iter().map(|arg| arg.to_string()).collect(),
            feed_yes: false,
        }
    }
}

/// What the button under a row runs. Pure so both hosts' command lines can be
/// asserted with nothing installed.
pub fn install_steps(id: &str, os: Os, sdk: &Path) -> Result<Vec<Step>, String> {
    let sdk_arg = sdk.display().to_string();
    let manager = find_sdkmanager(sdk, &[]).unwrap_or_else(|| {
        sdk.join("cmdline-tools/latest/bin")
            .join(if os == Os::Windows {
                "sdkmanager.bat"
            } else {
                "sdkmanager"
            })
    });
    let manager_program = if os == Os::Windows {
        "cmd".to_string()
    } else {
        manager.display().to_string()
    };
    let manager_prefix: Vec<String> = if os == Os::Windows {
        vec!["/C".into(), manager.display().to_string()]
    } else {
        Vec::new()
    };
    let manager_step = |note: &str, package: &str| -> Step {
        let mut args = manager_prefix.clone();
        args.push("--sdk_root".into());
        args.push(sdk_arg.clone());
        args.push(package.to_string());
        Step {
            note: note.to_string(),
            program: manager_program.clone(),
            args,
            feed_yes: true,
        }
    };

    let steps = match id {
        "rust" => {
            let installer = sys::logs_dir().join(if os == Os::Windows {
                "rustup-init.exe"
            } else {
                "rustup-init.sh"
            });
            let url = if os == Os::Windows {
                "https://win.rustup.rs/x86_64"
            } else {
                "https://sh.rustup.rs"
            };
            vec![
                Step::new(
                    "download the rustup installer",
                    "curl",
                    &["-sSfL", "-o", &installer.display().to_string(), url],
                ),
                if os == Os::Windows {
                    Step::new(
                        "install the toolchain into %USERPROFILE%\\.cargo",
                        installer.display().to_string(),
                        &["-y", "--no-modify-path"],
                    )
                } else {
                    Step::new(
                        "install the toolchain into ~/.cargo",
                        "sh",
                        &[&installer.display().to_string(), "-y", "--no-modify-path"],
                    )
                },
            ]
        }
        "rust-target" => vec![Step::new(
            "add the Android target",
            "rustup",
            &["target", "add", "aarch64-linux-android"],
        )],
        "jdk" => {
            let arch = if os == Os::Windows {
                "windows"
            } else {
                "linux"
            };
            let extension = if os == Os::Windows { "zip" } else { "tar.gz" };
            let url = format!(
                "https://api.adoptium.net/v3/binary/latest/21/ga/{arch}/x64/jdk/hotspot/normal/eclipse"
            );
            let archive = sys::logs_dir().join(format!("temurin-21.{extension}"));
            let jdk_dir = sys::managed_jdk().join("21");
            vec![
                Step::new(
                    "download Temurin 21 (no elevation, no package manager)",
                    "curl",
                    &["-sSfL", "-o", &archive.display().to_string(), &url],
                ),
                Step::new(
                    "unpack it into ~/.victory/jdk/21",
                    "tar",
                    &[
                        "-xf",
                        &archive.display().to_string(),
                        "-C",
                        &jdk_dir.display().to_string(),
                        "--strip-components=1",
                    ],
                ),
            ]
        }
        "cmdline-tools" => {
            let host = match os {
                Os::Windows => "win",
                Os::Mac => "mac",
                Os::Linux => "linux",
            };
            let url = format!(
                "https://dl.google.com/android/repository/commandlinetools-{host}-11076708_latest.zip"
            );
            let archive = sys::logs_dir().join("commandlinetools.zip");
            // Google ships a ZIP, and GNU tar cannot read one: on Linux and macOS
            // the extractor is `unzip`, and only Windows' bsdtar takes a ZIP as
            // `tar -xf`.
            let unpack = if os == Os::Windows {
                Step::new(
                    "unpack them under the SDK",
                    "tar",
                    &["-xf", &archive.display().to_string(), "-C", &sdk_arg],
                )
            } else {
                Step::new(
                    "unpack them under the SDK",
                    "unzip",
                    &["-q", "-o", &archive.display().to_string(), "-d", &sdk_arg],
                )
            };
            vec![
                Step::new(
                    "download Google's command-line tools",
                    "curl",
                    &["-sSfL", "-o", &archive.display().to_string(), &url],
                ),
                unpack,
            ]
        }
        "platform-tools" => vec![manager_step("install platform-tools", "platform-tools")],
        "platform" => vec![manager_step(
            "install the platform compileSdk names",
            &format!("platforms;{PLATFORM}"),
        )],
        "build-tools" => vec![manager_step(
            "install aapt2, d8 and zipalign",
            &format!("build-tools;{BUILD_TOOLS}"),
        )],
        "ndk" => vec![manager_step("install the NDK", &format!("ndk;{NDK}"))],
        "cmake" => vec![manager_step(
            "install the SDK's CMake (with its Ninja)",
            &format!("cmake;{CMAKE}"),
        )],
        "ninja" => vec![manager_step(
            "install the SDK's CMake, which carries Ninja",
            &format!("cmake;{CMAKE}"),
        )],
        "libclang" => {
            let python = if os == Os::Windows {
                "python"
            } else {
                "python3"
            };
            vec![Step::new(
                "install the Python clang bindings, which carry libclang",
                python,
                &["-m", "pip", "install", "--user", "libclang"],
            )]
        }
        "git" => vec![package_manager_step("git", os)],
        "python" => vec![package_manager_step("python3", os)],
        _ => return Err(format!("no install for {id}")),
    };
    Ok(steps)
}

/// `git` and `python3` have no managed copy worth carrying: the platform's own
/// package manager is the honest route, and it is run without a password
/// prompt (`sudo -n`) so a machine that needs one says so in the log instead of
/// waiting forever.
fn package_manager_step(package: &str, os: Os) -> Step {
    if os == Os::Windows {
        let id = if package == "git" {
            "Git.Git"
        } else {
            "Python.Python.3.13"
        };
        return Step::new(
            "install with winget (it may ask for administrator once)",
            "winget",
            &[
                "install",
                "--id",
                id,
                "-e",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ],
        );
    }
    if package == "git" {
        Step::new(
            "install git with the system package manager (needs passwordless sudo)",
            "sudo",
            &["-n", "apt-get", "install", "-y", "git"],
        )
    } else {
        Step::new(
            "install python3 with the system package manager (needs passwordless sudo)",
            "sudo",
            &["-n", "apt-get", "install", "-y", "python3", "python3-pip"],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sdk_is_looked_for_in_the_managed_folder_first() {
        let home = Path::new("/home/me");
        let none = |_: &str| None;
        let candidates = sdk_candidates(&none, home);
        assert_eq!(candidates[0], sys::managed_sdk());
        assert_eq!(candidates[1], home.join("Android/Sdk"));

        let with_env = |key: &str| (key == "ANDROID_HOME").then(|| "/opt/android".to_string());
        let candidates = sdk_candidates(&with_env, home);
        assert_eq!(candidates[0], sys::managed_sdk());
        assert_eq!(candidates[1], PathBuf::from("/opt/android"));
    }

    #[test]
    fn the_jdk_in_the_managed_folder_beats_the_systems() {
        let home = Path::new("/home/me");
        let env = |key: &str| (key == "JAVA_HOME").then(|| "/tmp/typed-jdk".to_string());
        let candidates = jdk_candidates(&env, home);
        let typed = candidates
            .iter()
            .position(|path| path == Path::new("/tmp/typed-jdk"))
            .expect("the environment's JDK is a candidate");
        let system = candidates
            .iter()
            .position(|path| path.starts_with("/usr/lib/jvm"));
        if let Some(system) = system {
            assert!(typed < system, "{candidates:?}");
        }
    }

    #[test]
    fn the_newest_ndk_in_the_managed_sdk_comes_first() {
        let base = std::env::temp_dir().join(format!("ndk-order-{}", std::process::id()));
        for version in ["26.3.11579264", "27.2.12479018"] {
            std::fs::create_dir_all(base.join("ndk").join(version)).unwrap();
        }
        let env = |_: &str| None;
        let found = ndk_candidates(&env, Some(&base));
        assert_eq!(found[0], base.join("ndk/27.2.12479018"));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn locate_prefers_the_managed_folder_over_path() {
        let base = std::env::temp_dir().join(format!("locate-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let managed = base.join("managed");
        std::fs::create_dir_all(&managed).unwrap();
        let name = "victory-locate-probe";
        let program = managed.join(sys::program_names(Os::here(), name)[0].as_str());
        std::fs::write(&program, b"").unwrap();
        assert_eq!(locate(name, &[managed.clone()], &[]), Some(program));
        assert!(locate("victory-no-such-program", &[managed], &[]).is_none());
        std::fs::remove_dir_all(&base).ok();
    }

    fn line(step: &Step) -> String {
        format!("{} {}", step.program, step.args.join(" "))
    }

    #[test]
    fn the_sdk_rows_ask_for_the_versions_the_build_files_name() {
        let sdk = Path::new("/home/me/.victory/sdk");
        let steps = install_steps("platform", Os::Linux, sdk).unwrap();
        let text = line(&steps[0]);
        assert!(text.contains("sdkmanager"), "{text}");
        assert!(text.contains("--sdk_root /home/me/.victory/sdk"));
        assert!(text.contains("platforms;android-35"));
        assert!(
            line(&install_steps("build-tools", Os::Linux, sdk).unwrap()[0])
                .contains("build-tools;35.0.0")
        );
        assert!(
            line(&install_steps("ndk", Os::Linux, sdk).unwrap()[0]).contains("ndk;27.2.12479018")
        );
        assert!(line(&install_steps("cmake", Os::Linux, sdk).unwrap()[0]).contains("cmake;3.22.1"));
    }

    #[test]
    fn sdkmanager_runs_through_cmd_on_windows() {
        let sdk = Path::new("C:\\Users\\me\\.victory\\sdk");
        let steps = install_steps("platform-tools", Os::Windows, sdk).unwrap();
        let text = line(&steps[0]);
        assert!(text.starts_with("cmd /C "), "{text}");
        assert!(text.contains("sdkmanager.bat"));
        assert!(text.contains("platform-tools"));
    }

    #[test]
    fn the_jdk_install_needs_no_administrator() {
        let steps = install_steps("jdk", Os::Linux, Path::new("/sdk")).unwrap();
        assert_eq!(steps.len(), 2);
        assert!(line(&steps[0]).contains("adoptium"));
        assert!(!line(&steps[0]).contains("sudo"));
        assert!(line(&steps[1]).starts_with("tar -xf"));
    }

    #[test]
    fn the_rust_install_is_the_official_installer() {
        let steps = install_steps("rust", Os::Linux, Path::new("/sdk")).unwrap();
        assert!(line(&steps[0]).contains("https://sh.rustup.rs"));
        assert!(line(&steps[1]).contains("--no-modify-path"));
        assert!(!line(&steps[1]).contains("sudo"));
    }

    #[test]
    fn the_android_target_is_one_rustup_command() {
        let steps = install_steps("rust-target", Os::Linux, Path::new("/sdk")).unwrap();
        assert_eq!(line(&steps[0]), "rustup target add aarch64-linux-android");
    }

    #[test]
    fn git_and_python_use_the_platform_package_manager_without_a_prompt() {
        let steps = install_steps("git", Os::Linux, Path::new("/sdk")).unwrap();
        assert!(line(&steps[0]).starts_with("sudo -n apt-get install -y git"));
        let steps = install_steps("git", Os::Windows, Path::new("C:\\sdk")).unwrap();
        assert!(line(&steps[0]).starts_with("winget install --id Git.Git"));
    }

    #[test]
    fn an_unknown_row_is_an_error_rather_than_a_silent_no_op() {
        assert!(install_steps("nonesuch", Os::Linux, Path::new("/sdk")).is_err());
    }

    #[test]
    fn the_licence_answers_are_yes_for_sdkmanager_steps_only() {
        assert!(install_steps("ndk", Os::Linux, Path::new("/sdk")).unwrap()[0].feed_yes);
        assert!(
            !install_steps("rust", Os::Linux, Path::new("/sdk"))
                .unwrap()
                .iter()
                .any(|step| step.feed_yes)
        );
    }

    #[test]
    fn the_path_prefixes_are_what_the_build_scripts_look_for() {
        let snapshot = Snapshot {
            sdk: Some(PathBuf::from("/sdk")),
            ..Snapshot::default()
        };
        let prefixes = snapshot.path_prefixes();
        assert!(prefixes.contains(&PathBuf::from("/sdk/platform-tools")));
        assert!(prefixes.contains(&PathBuf::from("/sdk/cmake/3.22.1/bin")));
    }
}
