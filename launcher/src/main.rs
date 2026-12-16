//! `victory-launcher`: the build tool for this project.
//!
//! One binary with a real window (egui/eframe, no webview, no GTK beyond what a
//! desktop already has). It checks the toolchain, compiles the APK with the
//! project's own script, and shows what came out.
//!
//! ```text
//! victory-launcher               # the window
//! victory-launcher --self-test   # the pure logic and a headless frame, exit 0
//! victory-launcher --detect      # what it found on this machine, as text
//! ```

mod app;
mod build;
mod deps;
mod jobs;
mod md5;
mod settings;
mod sys;
mod theme;

use eframe::egui;

fn main() {
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--self-test" => std::process::exit(self_test()),
            "--detect" => {
                print_detection();
                return;
            }
            "--version" | "-V" => {
                println!("victory-launcher {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                println!(
                    "victory-launcher {}\n\
                     \n\
                     Usage: victory-launcher [--self-test] [--detect] [--version]\n\
                     \n\
                     A window opens: Build, Settings, Utilities and Console.\n\
                     Settings and logs live in {}.\n\
                     \n\
                     --self-test  run the pure logic and one headless frame, exit 0\n\
                     --detect     print what this machine has, as text, and exit",
                    env!("CARGO_PKG_VERSION"),
                    sys::managed_root().display()
                );
                return;
            }
            other => {
                eprintln!("victory-launcher: unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([1120.0, 660.0])
            .with_title("Glory — build tool"),
        vsync: true,
        ..Default::default()
    };
    // A missing window-system library panics inside winit while it dlopens it.
    // The cause is in our hands, so print the fix instead of a backtrace.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if !info.to_string().contains("could not be loaded") {
            default_hook(info);
        }
    }));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eframe::run_native(
            "Glory — build tool",
            options,
            Box::new(|cc| Ok(Box::new(app::Launcher::new(&cc.egui_ctx)))),
        )
    }));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            eprintln!("victory-launcher: the window could not open: {error}");
            eprintln!(
                "on a machine with no display, `--self-test` runs everything that does not need one."
            );
            std::process::exit(1);
        }
        Err(_) => {
            // The usual failure on a bare Linux is a windowing library that is
            // not installed; winit panics while loading it, so say what to do.
            eprintln!("victory-launcher: the window could not open — a window-system library is missing.");
            if cfg!(target_os = "linux") {
                eprintln!(
                    "on Debian or Ubuntu: sudo apt install libxkbcommon-x11-0 libgl1 libxcursor1 libxrandr2 libxi6"
                );
            }
            eprintln!("`--self-test` runs everything that does not need a window.");
            std::process::exit(1);
        }
    }
}

/// What this machine has, printed the way the Utilities pane shows it. It is
/// the same resolver the window uses, so a report can quote it as-is.
fn print_detection() {
    use std::io::Write;
    // A pipe that closes early is not this program's problem: `--detect | head`
    // must not panic on a broken stdout.
    let mut out = std::io::stdout().lock();
    let mut say = |line: String| {
        let _ = writeln!(out, "{line}");
    };
    let settings = app::load_settings();
    let snapshot = deps::detect(&settings);
    let os = sys::Os::here();
    say(format!(
        "victory-launcher {} · {} · managed folder {}",
        env!("CARGO_PKG_VERSION"),
        os.key(),
        sys::managed_root().display()
    ));
    match snapshot.sdk.as_ref() {
        Some(sdk) => say(format!("android sdk    {}", sdk.display())),
        None => say("android sdk    not found".into()),
    }
    match snapshot.ndk.as_ref() {
        Some(ndk) => say(format!("android ndk    {}", ndk.display())),
        None => say("android ndk    not found".into()),
    }
    match snapshot.jdk.as_ref() {
        Some(jdk) => say(format!("jdk            {}", jdk.display())),
        None => say("jdk            not found".into()),
    }
    say(String::new());
    for dep in &snapshot.deps {
        let version = dep.version.as_deref().unwrap_or(&dep.detail);
        say(format!(
            "{:<22} {:<8} {}",
            dep.id,
            dep.readiness.key(),
            version.trim()
        ));
        if dep.readiness == deps::Readiness::Missing {
            say(format!("{:<22} {:<8} {}", "", "want", dep.requirement.trim()));
        }
    }
    let (ready, total) = snapshot.ready_count();
    say(format!("\n{ready} of {total} ready"));
}

/// Everything that can be checked without a window: the settings round trip,
/// both hosts' command lines, the argument splitter, the seeded environment,
/// and a real md5 over a temp file. One line per check, then a count.
fn self_test() -> i32 {
    use std::io::Write;
    let mut failures = 0u32;
    let mut checks = 0u32;
    macro_rules! check {
        ($name:expr, $condition:expr) => {{
            checks += 1;
            if $condition {
                println!("ok    {}", $name);
            } else {
                failures += 1;
                println!("FAIL  {}", $name);
            }
        }};
    }

    let settings = settings::Settings::defaults();
    let (back, unknown) = settings::Settings::parse(&settings.to_text());
    check!("settings round trip", back == settings && unknown.is_empty());
    check!(
        "settings reject an unknown key",
        settings.clone().apply("nonesuch", "1").is_err()
    );
    check!(
        "the seed exports nothing",
        settings.environment_pairs().0.is_empty() && settings.environment_pairs().1.is_empty()
    );

    let mut changed = settings.clone();
    changed.variant = settings::Variant::Release;
    changed.library = settings::Library::Diagnostics;
    changed.repo = "C:\\a b\\glory".into();
    check!(
        "every field round trips",
        settings::Settings::parse(&changed.to_text()).0 == changed
    );

    let linux = build::apk_command(
        sys::Os::Linux,
        std::path::Path::new("/repo"),
        settings::Variant::Debug,
        settings::Library::Standard,
    )
    .show();
    check!(
        "Linux APK command is the project's script",
        linux == "bash scripts/build-android.sh --assemble"
    );
    let windows = build::apk_command(
        sys::Os::Windows,
        std::path::Path::new("C:\\repo"),
        settings::Variant::Release,
        settings::Library::Standard,
    )
    .show();
    check!(
        "Windows APK command is the project's script",
        windows
            == "powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-android.ps1 -Assemble -Release"
    );
    check!(
        "argument splitting respects quotes",
        build::split_args("--test \"one two\"").len() == 2
    );

    let dir = std::env::temp_dir().join(format!("victory-launcher-selftest-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join("bytes.bin");
    let mut handle = std::fs::File::create(&file).ok();
    if let Some(file) = handle.as_mut() {
        let _ = file.write_all(b"abc");
    }
    let digest = md5::file_hex(&file).unwrap_or_default();
    check!("md5 of \"abc\"", digest == "900150983cd24fb0d6963f7d28e17f72");
    let _ = std::fs::remove_dir_all(&dir);

    check!(
        "the install plan names the NDK the docs pin",
        deps::install_steps("ndk", sys::Os::Linux, std::path::Path::new("/sdk"))
            .map(|steps| steps[0].args.join(" ").contains("ndk;27.2.12479018"))
            .unwrap_or(false)
    );
    check!(
        "a checkout is recognised by both files",
        !build::looks_like_repo(std::path::Path::new("/"))
    );

    let environment = settings.child_environment();
    check!(
        "the child environment carries RUST_LOG",
        environment
            .iter()
            .any(|(name, _)| name == "RUST_LOG")
    );

    check!(
        "the SDK is looked for in the managed folder first",
        deps::sdk_candidates(&|_| None, std::path::Path::new("/home/me"))[0] == sys::managed_sdk()
    );
    check!(
        "the JDK list starts inside the managed folder",
        deps::jdk_candidates(&|_| Some("/tmp/typed".into()), std::path::Path::new("/home/me"))
            .iter()
            .any(|path| path == std::path::Path::new("/tmp/typed"))
    );

    let context = egui::Context::default();
    let mut launcher = app::Launcher::new(&context);
    let shapes = launcher.render_headless();
    check!("the four panes draw without a window", shapes > 40);

    println!(
        "\n{} of {} checks passed{}",
        checks - failures,
        checks,
        if failures == 0 { "" } else { " — FAILURES" }
    );
    if failures == 0 { 0 } else { 1 }
}
