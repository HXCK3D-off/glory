# The build tool (`launcher/`)

A desktop window that checks the toolchain, compiles the APK with the project's
own scripts, and shows what came out. It is a build tool, not the app: it never
talks to a phone, it does not play the title, and it does not manage a device.

- **Stack**: Rust, egui/eframe 0.32 (glow, X11 on Linux). No webview, no
  Electron, no Tauri, no GTK beyond what a desktop already has.
- **Palette and type**: taken from the Android launcher's own
  `android/app/src/main/java/com/victory/android/Ui.java` — `#08090A` ground,
  `#121516` cards, `#EDEFEF` text, `#4CC85E` accent, `#E3A63C` warning. The
  constants in `launcher/src/theme.rs` cite the line each one came from.
- **Its own crate**: it is not a workspace member (`Cargo.toml` has
  `exclude = ["tests/fixtures", "launcher"]`), so the eframe dependency tree never
  runs in the workspace's CI.

## Run it

```sh
# Linux
cargo build --release --manifest-path launcher/Cargo.toml
./launcher/target/release/victory-launcher

# Windows (PowerShell)
cargo build --release --manifest-path launcher/Cargo.toml
.\launcher\target\release\victory-launcher.exe
```

On a bare Debian 13 / Ubuntu the window needs the X11 keyboard and GL libraries
that a desktop normally has already:

```sh
sudo apt install libxkbcommon-x11-0 libgl1 libxcursor1 libxrandr2 libxi6
```

The Utilities pane's one install button that needs a program of its own is
command-line tools: Google ships them as a ZIP, which GNU tar cannot read, so on
Linux and macOS the row unpacks with `unzip` (`sudo apt install unzip`). Every
other row uses `curl`, the platform's package manager, or `sdkmanager`.

A headless machine runs everything except the window:

```sh
victory-launcher --self-test   # pure logic plus one headless frame, exit 0
victory-launcher --detect      # what this machine has, as text
```

## Panes

| pane | what it is for |
|---|---|
| Build | the checkout, the variant (debug/release), the library profile, an optional folder to copy the APK into, the artifact with size and md5, and the build's own output |
| Settings | every path and switch the build reads; an empty field means "find it", and the grey text is what was found |
| Utilities | the toolchain row by row — what it is for, what breaks without it, the version found, and one button to install it |
| Console | the raw output of the last job, filterable, with the exact command lines above it |

The footer carries the state, `Clean`, and `Build APK`.

## What it runs

It does not reimplement the build. It runs the project's scripts:

- Linux: `bash scripts/build-android.sh --assemble [--release]`
- Windows: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-android.ps1 -Assemble [-Release]`

`Clean` removes `android/app/build`, `android/build` and the staged
`jniLibs/arm64-v8a/libvictory_android.so`, then runs Gradle's `clean`.

## Where a tool is looked for

One resolver, the same order on both platforms:

1. the path typed in Settings,
2. the folder this tool manages (`~/.victory/sdk`, `~/.victory/jdk/<version>`),
3. `PATH`,
4. the platform's own locations (`/usr/lib/jvm`, `~/Android/Sdk`,
   `%ProgramFiles%\Eclipse Adoptium`, and so on).

Managed-first is what makes an install from the Utilities pane show up green
without a restart: the installer writes into `~/.victory`, and the next
detection pass looks there first. A path only counts when it exists, so an empty
managed folder never hides a real SDK.

`deps::sdk_candidates`, `deps::ndk_candidates` and `deps::jdk_candidates` are the
lists in that order, and the tests assert the order for both hosts.

## State

- `~/.victory/launcher.conf` — every setting, one `key=value` per line. Paths are
  escaped, so a Windows path survives the round trip.
- `~/.victory/logs/job-<id>-<kind>.log` — the full output of every build,
  install, test run and clean.
- `~/.victory/sdk`, `~/.victory/jdk/<version>` — what the Utilities pane installs.

## Installing a missing tool

| row | how |
|---|---|
| Rust toolchain | the official `rustup` installer, no administrator |
| Rust Android target | `rustup target add aarch64-linux-android` |
| JDK 17–24 | Adoptium Temurin 21 as a tarball into `~/.victory/jdk/21` — no `sudo`, no package manager, and 21 is what AGP 8.7 is tested against |
| Android cmdline-tools, platform 35, build-tools 35.0.0, platform-tools, NDK 27.2.12479018, CMake | `sdkmanager` into `~/.victory/sdk` |
| CMake, Ninja, libclang, git, python | the platform's package manager (apt / winget) |

Gradle is not in the list on purpose: the checkout carries the wrapper
(`android/gradlew`), which downloads the version the project pins.

## Tests

```sh
cargo test --manifest-path launcher/Cargo.toml    # the unit tests
victory-launcher --self-test                      # the same logic, in the binary
```

The unit tests cover the settings round trip (including Windows paths), both
hosts' command lines, quote-aware argument splitting, the resolver order on both
hosts, the install plans, the md5 of a known file, and the repository marker. The
self-test adds a headless render of all four panes, so a UI that panics without a
display fails before a person opens it.
