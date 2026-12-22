# Building the loader, and measuring its content path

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
builds. Use `contentbench` (below) to drive the loader's own code without the app.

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

Where the data lives is a setting, not a property of the file code. The app has
no shell to give the loader a command line, so it reads `loader.args` beside the
title, one argument per line, and passes each line through unchanged:

| line in `loader.args` | `ContentMode` | What it does |
|---|---|---|
| `source:local` | `LocalOnly` | the phone's own storage; no socket is opened |
| `source:stream` | `RemoteStream` | the configured host, always |
| `source:fallback` | `LocalFirstWithRemoteFallback` | phone storage first, the PC behind it |
| `content:<directory>` | — | the phone's own copy of the dump |
| `files:[host:]port` | — | the server, e.g. `files:7137` or `files:192.168.1.20:7137` |

A `source:` line is honoured as written, with one exception: a `stream` or
`fallback` line with no `files:` line has no remote to reach, so it falls back to
`local` rather than failing every read. Only a run that names a directory or a
port and no source at all gets a mode inferred, because "local only" is the one
setting whose whole promise is that no socket is opened.
`CapySetContentSource(mode, directory, host, port)` is the same setting through
C, for the launcher's picker, and it is explicit in the same way.

### What the link actually carries

Two transports reach this machine, and they are not equivalent. Measured from
the phone on 2026-12-22 on the USB cable to the PC, with
`loader/tools/tunnelbench.c`, which speaks the same HTTP range protocol and
reports the rate and the mean request cost:

```sh
aarch64-linux-android33-clang -O2 -static -o tunnelbench loader/tools/tunnelbench.c
adb push tunnelbench /data/local/tmp/
adb shell 'cd /data/local/tmp && ./tunnelbench 127.0.0.1 7137 data.rpf once 200 61440'
```

| Shape | `adb reverse` | USB tethering |
|---|---|---|
| 60 KB range, fresh connection per request | 28.4 MB/s, 2.2 ms | 7.5 MB/s, 8.3 ms |
| 60 KB range, one kept-alive connection | **1.54 MB/s, 39.9 ms** | 23.2 MB/s, 2.7 ms |
| 1 MiB range, kept-alive | 170 MB/s, 6.2 ms | 141 MB/s, 7.4 ms |
| one 64 MiB range | 258 MB/s, 260 ms | 177 MB/s, 379 ms |
| one 256 MiB range | 277 MB/s, 969 ms | 212 MB/s, 1269 ms |

Three things follow, and all three are counter-intuitive:

* **Neither transport is the cable's 5 Gbps.** `adb reverse` tops out near
  277 MB/s and USB tethering near 212 MB/s on this machine — both about 2 Gbps.
  That is the number to plan against, not the link's rating.
* **A kept-alive connection is slower than a fresh one for a small response on
  `adb reverse`.** The relay's delayed ACK costs about 40 ms per small response
  when the connection stays open, and closing it flushes the response instead.
  So keep-alive alone is a regression there; keep-alive *with large requests* is
  the win. Tethering has no such stall.
* **For the loader's own read pattern the tether is faster**, because its
  requests are megabytes rather than kilobytes: 235 MB/s against 186 MB/s over
  three runs each of 20,000 reads of 17,408 bytes. `adb reverse` is faster for a
  single huge request; the tether is faster for the shape a block cache makes.

### Choosing the transport

`scripts/android/content-source.ps1` picks one and writes the answer into the
loader's `loader.args` on the device, so nothing is hand-typed and a stale
address cannot silently point at 127.0.0.1:

```powershell
.\scripts\android\content-source.ps1                  # tether if it answers, else adb reverse
.\scripts\android\content-source.ps1 -Transport reverse
.\scripts\android\content-source.ps1 -Show            # what it would write
```

It finds this machine's address on the tether interface, proves the phone can
fetch a byte from it — a ping is not enough, because Windows allows ICMP and
blocks the port — and only then writes `files:<address>:<port>`. If tethering is
up but the server does not answer there, it says so and falls back to
`files:<port>` through `adb reverse`; with `-Transport tether` it fails instead
of falling back.

Tethering is enabled from the phone: `adb shell svc usb setFunctions rndis`
(or the USB tethering toggle). Changing the USB function drops `adb reverse`, so
re-run the script afterwards — it re-creates the mapping when it needs it.

The server binds `0.0.0.0` so one process answers both transports:
`adb reverse` forwards to 127.0.0.1, the tether arrives on this machine's own
address. `loader/tools/content-server.py` takes `CONTENT_DATA`, `CONTENT_PORT`,
`CONTENT_BIND` and `CONTENT_LOG` from the environment.

### The shape the loader uses

`HttpRangeLink` keeps up to four connections and, on each, the window it last
fetched. A read inside that window is a memcpy. A read past its end doubles the
window, from 1 MiB up to 8 MiB, because a window is worth its size only while the
reads keep moving forward in the same file; a jump back starts at 1 MiB again. A
read larger than 8 MiB is asked for exactly and not cached. Each window is
fetched one read longer than its own size, so a read that starts inside the
window and ends past its edge is still served from it — a separate small request
for those bytes would cost the relay's delayed ACK, which is more than the extra
bytes are worth.

`GDK_CONTENT_LEGACY=1` puts the one-connection-per-read path back, so the two can
be measured against each other in one build.

Measured on the device, reads of 17,408 bytes forward through `data.rpf`, from
the loader's own accounting:

| Run | Rate | Mean read | Requests | Bytes fetched |
|---|---|---|---|---|
| 2,000 reads, one connection per read | 5.25 MB/s | 3,317 µs | 2,000 | 34.8 MB |
| 2,000 reads, kept-alive link, read-ahead | 195 MB/s | 89 µs | 7 | 41 MB |
| 20,000 reads, kept-alive link, read-ahead, `adb reverse` | 186 MB/s | 93 µs | 44 | 352 MB |
| 20,000 reads, the same over USB tethering | 235 MB/s | 74 µs | 44 | 352 MB |

The 2,000-read rows fetch more than they serve because the window grows past the
end of the run; the 20,000-read rows are the ones to compare, and they fetch 1%
more than they serve.

### Measuring it

`contentbench` drives the loader's own `FileRange` inside
`libvictoryloader.so`, without the title and without the APK:

```sh
aarch64-linux-android33-clang -O2 -o contentbench loader/tools/contentbench.c \
    -L. -lvictoryloader -Wl,-rpath,/data/local/tmp
adb push libvictoryloader.so contentbench /data/local/tmp/
adb shell 'cd /data/local/tmp && \
    GDK_CONTENT_MODE=stream ./contentbench bench data.rpf 2000 17408'
```

`bench` reads `count` ranges of `bytes` forward from zero, which is the shape a
block cache produces. `dump` writes one range out so it can be compared byte for
byte with the file it came from:

```sh
adb shell 'cd /data/local/tmp && GDK_CONTENT_MODE=stream \
    ./contentbench dump data.rpf 1048576 4194304 /data/local/tmp/range.bin'
adb pull /data/local/tmp/range.bin
cmp range.bin <(dd if=/path/to/dump/data.rpf bs=1M skip=1 count=4 2>/dev/null)
```

The loader prints its own accounting, so a run says what it did without a
stopwatch:

```
loader: io done 500 G:/shaders.rpf connect=0 us first-byte=... us recv=... us bytes=8388608 window=8388608
loader: content requests=500 bytes=... mean=... us rate=... MB/s
```

`rate` is the link's own rate — bytes over the time spent waiting on the link —
not the wall clock's, so a phase that stalls somewhere else cannot read as a slow
link.
