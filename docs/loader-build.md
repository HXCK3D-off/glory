# Building the loader

The loader is [../loader/](../loader/): the `Probe/` target of the FEX fork this
port runs x86-64 guest code on. It builds twice — as `fexloader`, a standalone
executable, and as `libvictoryloader.so`, the library the Android app loads —
from the same `loader.cpp`. Only the second is packaged.

## What it needs

| | |
|---|---|
| NDK | r27c, at `$NDK` (`android-ndk-r27c`) |
| ninja | on `PATH`; CMake's generator is Ninja |
| JDK | 21, for the Gradle half |
| Rust | the `aarch64-linux-android` target, for the host |
| FEX fork | a checkout of the fork, with `Probe/` replaced by `loader/` |

The two build directories are configured once, from the fork's root:

```sh
export NDK=/path/to/android-ndk-r27c
export CMAKE_TOOLCHAIN_FILE=$PWD/../../android/ndk-arm64.toolchain.cmake
export ANDROID_ABI=arm64-v8a ANDROID_PLATFORM=android-33
export CMAKE_GENERATOR=Ninja
export CC_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang
export CXX_aarch64_linux_android=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++

cmake -S . -B build-android -DCMAKE_BUILD_TYPE=Release   # fexloader
cmake -S . -B build-bridge  -DCMAKE_BUILD_TYPE=Release   # victoryloader
```

`build-bridge` is the one that matters: it is the only directory that has ever
been configured on the machine this port is built on, and it carries both
targets. `build-android` is where `fexloader` is configured when it is wanted.

## Build

```sh
ninja -C build-bridge victoryloader     # Probe/libvictoryloader.so
ninja -C build-bridge fexloader         # Probe/fexloader, the standalone harness
```

`fexloader` does not currently compile: it is built without `VICTORY_BRIDGE`,
and the frame-handoff and present-pacing code is inside `#if defined(VICTORY_BRIDGE)`
blocks that the standalone target calls into. The library target is the one that
builds.

## The whole app

`build_stage_rebuilt.sh` is the script that builds everything the phone runs and
refuses to install an artefact that does not contain the build it claims to be:

1. `ninja fexloader` in `build-android` if that directory is configured;
2. `ninja victoryloader` in `build-bridge`, then copy `Probe/libvictoryloader.so`
   into `android/app/src/main/jniLibs/arm64-v8a/`;
3. `cargo build --package victory-android --target aarch64-linux-android --release`,
   copy the `.so`, strip both;
4. **the gate**: the staged `libvictory_android.so` must contain
   `$VICTORY_BUILD_STAMP`, or the build stops with exit 3;
5. `cargo test -p victory-gpu --lib description_fixtures`, then
   `./gradlew testDebugUnitTest` and `./gradlew assembleDebug`;
6. **the gate again**: `unzip -p app-debug.apk lib/arm64-v8a/libvictory_android.so`
   must contain the same stamp, or nothing is installed (exit 4);
7. stage the APK as `app-debug-staged-$VICTORY_BUILD_STAMP.apk`.

The gate exists because four times in one night the log said `BUILD SUCCESSFUL`
while the phone ran a library from a previous build: cargo rebuilt, and the copy,
strip or repackage step that followed silently did not.

## The content path

The title's data is tens of gigabytes of `.rpf` archives that live on the PC, not
on the phone. A file is, to the guest, a size and reads at an offset — which is
exactly an HTTP range request — so the file APIs are a client for one, and
`content-server.py` serves the dump folder over `adb reverse` on port 7137.

Where the data lives is a setting, not a property of the file code:

| `loader.args` | `ContentMode` | What it does |
|---|---|---|
| `--content=local` | `LocalOnly` | the phone's own storage; no socket is opened |
| `--content=stream` | `RemoteStream` | the configured host, always |
| `--content=fallback` | `LocalFirstWithRemoteFallback` | phone storage first, the PC behind it |

`--host` and `--port` name the server. `CapySetContentSource(mode, directory,
host, port)` is the same setting through C, for the launcher's picker.
