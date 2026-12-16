<img src="docs/glory-icon.svg" width="96" align="left" alt="Glory" hspace="14" vspace="2" />

# Glory — a GDK compatibility layer for Android

Glory is an Android host, a Vulkan backend, and a high-level emulation layer for titles
built against the Microsoft GDK for Xbox, grown out of the Android fork of
[VIctory](https://github.com/Marvisak/VIctory). Three pieces, in three states:
the GPU half draws the title's own shaders on the phone, the CPU half now
executes the title's own x86-64 code on the phone, and the GDK surface between
them — the calls the title makes into its platform — is where most of the
remaining work is.

The project lives at [HXCK3D-off/glory](https://github.com/HXCK3D-off/glory); it
was `xbox-gdk-android` until 2026-12-15, and GitHub redirects the old URLs.

It runs the title. The title maps, imports bind, it loads every file it asks for
(398 MB across 61 opens on a 120 MB image), creates sixteen threads and settles
into a steady frame loop: about 92 presents a second, some 27,000 command lists
closed in a seven-minute window, 40,000 draws recorded. The port replays those
lists into Vulkan and the draws execute — one of them covers half the screen in
4.1 million samples.

What it does not yet do is put a picture on the screen. The frame it presents is
one colour all the way through, and the reason is now measured rather than
guessed: the title's fragment stage multiplies white by a value sampled from its
console window block, and the port has been filling that block from a zero page
while the title writes its data into a different 64 KiB block thousands of times
a second — zero of 16,384 replayed writes ever touched the page the shader read.
Filling that binding from the pages the writers actually write is implemented and
under test, and until it lands the frame is transparent by construction. Beyond
the picture, the title never calls `ExecuteCommandLists`: it records and closes
lists and submits nothing, so the frames this port renders come from its own
replay of the title's closed lists. Whether the title is waiting on something it
never receives is the next question after the picture.

**This repository contains no game files, code or assets.** Shader containers
come from your own dump, on your own device, and only the SPIR-V the translator
derives from them is kept anywhere.

## The GPU half: the title's shaders, on the phone

Verified on a Galaxy S25 Ultra (`SM-S938W`), Android 17 / SDK 37, Adreno 830,
Vulkan 1.3.284, driver 512.800.64, 3120×1440:

| | |
| --- | --- |
| Vulkan device, swap chain, frame loop | 60–62 fps at 3120×1440, `FIFO` present, pipelined cache persisted |
| DXIL → SPIR-V translation | in process, `dxil-spirv` 2.72.1 built into the APK, no PC in the loop |
| The title's shader programs | all 12 in the image translate; 11 build pipelines and draw |
| Its four-target clear | a four-attachment pass, then sampled back into the frame |
| Descriptor layouts | reflected out of each module's own SPIR-V, bindless and unbounded arrays included |
| Pipeline state | blend, rasterizer, depth, topology and samples translated from the console's D3D12 numbers |
| Textures | upload through a staging buffer, two barriers, a sampler, a reflected set |

The vertex stage the backend could not feed now draws: its vertices arrive through
a `Buffer` SRV bound as a uniform texel buffer, the pipeline builds, and the draw
covers half the frame — 4,147,200 of 8,294,400 samples. Its colour is what the
console window block says it is, which today is zero; that is the open item
above, not a missing capability.

## The CPU half: FEXCore in process

The title is x86-64 machine code, and an ARM64 phone cannot execute it. The
execution side is [FEX-Emu](https://github.com/FEX-Emu/FEX)'s JIT (MIT), built
without its Linux frontend and run in this process, with the console's platform
supplied by this project instead of by a kernel. It runs today on the same
phone: the PE maps at its preferred base, its imports bind, the guest makes more
than a million calls into the emulation layer in a five-minute window, and it does
not stop — it reaches its own steady state and keeps presenting frames.

| | |
| --- | --- |
| x86-64 → ARM64 | FEXCore JIT in process, x86-64 mode, multiblock, 4 KiB pages |
| Guest threads | sixteen created and running: per-thread TEB and TLS copy, stack, argument page, call/return stack, per-thread signal attribution |
| Windows ABI | import stubs and trampolines, Win64 argument and shadow-space rules, thread create/resume/exit |
| Calls answered | over a million a window: the UCRT (formatting core, the string family including the wide one, heap, time), threads and sync primitives, the Win32 file APIs, DirectStorage's factory and `OpenFile` with per-file objects, `D3D12.X` device, queue, heap, pipeline and resource calls, the `GameInput` and runtime interface objects |
| Where it stands | a steady frame loop: the title loads its content, presents ~92 times a second, and records its own command lists. It has never been seen to call `ExecuteCommandLists` |
| Not started | audio endpoints the title actually uses, archive mounts at scale, networking, guest SEH unwinding |

Two things are worth stating plainly because they are easy to misread. The
interface layouts — which slot of which object, which field of which structure —
are derived from the title's own call sites, by reading the code that calls
them; no SDK headers, binaries or documentation are required, used or
distributed. And the threads are genuinely concurrent — it took a real condition
variable to get fifteen of them past a critical-section pile-up — which is why
the current wall is a dispatch question rather than a missing function: the pool
builds an entry per worker, and one virtual slot it calls through was never
filled.

## Progress, by subsystem

Percentages toward the first frame, which is not the same thing as a percentage
of a playable game — the distance from a frame to playable is the part of this
that cannot be estimated yet.

| Subsystem | Where it is |
| --- | --- |
| x86-64 → ARM64 execution | **90%** — the title runs to its own steady state and holds it |
| Guest ↔ host ABI bridge | **90%** — stubs, trampolines, TLS, threads, shadow space, fault attribution; guest SEH unwinding still missing |
| GDK / Win32 emulation on Android | **70%** — the device, queue, heap, pipeline and resource surface the title uses; audio, mounts at scale and networking still at zero |
| Vulkan backend | **80%** — it is fed by the title's recorded command lists and executes them; the front-face, layout and descriptor paths are exercised every frame |
| Loader, files, input, audio | **80%** loader and files (398 MB served across 61 opens, byte-identical); input arrives at the device callback but nothing builds the title's own input manager; audio not reached |
| Shader translation (DXIL → SPIR-V) | **85%** — every program the frame uses translates and runs; the fragment input behind the transparent frame is the open item |

Overall: **~45% toward the first frame**, up from the ~5% this document reported when
it stopped in the job system's initialiser. The number is not a schedule: the
distance from a frame to a menu is progression the title has not been seen to
run, and nothing here estimates that.
## Status: a proof of concept

This is a proof of concept, published so the GPU-side work is readable and
reusable. It is not a product and it is not on a schedule: it gets worked on
when its author has time, which means there is no roadmap, no support, and no
promise that a given bug gets fixed. Issues and pull requests are welcome, and
they may sit unanswered for a long while. Read it as a worked example of
running a console title's own shaders on a phone, not as a port that is coming.

## Requirements

* An ARM64 Android phone with a Vulkan driver — Adreno 800-series is what this
  was developed and tested against.
* Rust: the toolchain is pinned in `rust-toolchain.toml` with the
  `aarch64-linux-android` target (`rustup toolchain install` picks it up).
* The Android NDK (r27c is what this was built with), the Android SDK with
  build-tools and platform 34+, and a JDK 21.
* `cmake` and `ninja` on `PATH` — the DXIL translator is C++ and CMake builds it.
* `libclang`, because the translator's bindings are generated. `LIBCLANG_PATH`
  pointing at `clang/native` is enough; `scripts/android/env.ps1` finds the one
  Python's `libclang` wheel installs.

## Build

Everything runs from `scripts/build-android.ps1`, which sets the toolchain up,
builds `libvictory_android.so`, stages it beside the manifest and (with
`-Assemble`) packages the APK:

```powershell
# find the toolchain, build, package
.\scripts\build-android.ps1 -Assemble `
    -Ndk  C:\path\to\android-ndk-r27c `
    -Sdk  C:\path\to\sdk `
    -JavaHome C:\path\to\jdk-21

# and install it on the device adb sees
.\scripts\build-android.ps1 -Assemble -Install -Ndk ... -Sdk ... -JavaHome ...

# debug and trace logging in logcat
.\scripts\build-android.ps1 -Assemble -Install -Diagnostics -Ndk ...
```

`-Ndk`, `-Sdk` and `-JavaHome` are optional when `ANDROID_NDK_HOME`,
`ANDROID_HOME` and `JAVA_HOME` already point at them. There is no Gradle
project to run by hand: `android/` is a small Gradle build whose JNI libraries
are the ones the script stages. The app has two activities — the launcher, which
is ordinary Java, and the title's, which is the framework's own
`android.app.NativeActivity`.

To build the library alone, without the APK:

```powershell
.\scripts\build-android.ps1 -Ndk ... -Sdk ... -JavaHome ...
```

## Install and run

```bash
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.victory.android/.LauncherActivity
adb logcat -s victory:V victory-launcher:I
```

To start a run from a script, send the launcher's launch action instead of tapping
**Play**:

```bash
adb shell am start -a com.victory.android.LAUNCH -n com.victory.android/.LauncherActivity
```

It does what the control does — the title guard, the run record, the overlay
service — and logs both outcomes under `victory-launcher`: the title's size and
that `GameActivity` is starting, or `launch: no title at <path>`. A tap is a
position in a layout and stops naming the right control the moment the layout
moves; four run scripts went silent that way on 2026-12-15, leaving the launcher
up and a window with nothing in it.

The app is `com.victory.android` (the package id predates the name and is kept
because the loader's data directory, the run scripts and every existing window
depend on it). What you see is the launcher: five tabs, one of which starts the
title. The title's surface is `libvictory_android.so` plus its manifest entry.
Dropping the title's own shaders in is optional — without them the host draws the
shader it ships — but it is the point of the exercise:

```bash
# one shader container per program, from your own dump
adb shell run-as com.victory.android mkdir -p files/victory/shaders

# a pixel stage, given as any .dxil container the translator takes
adb shell "run-as com.victory.android sh -c 'cat > files/victory/shaders/title.dxil'" < clear.dxil

# the four-target clear, if you have it
adb shell "run-as com.victory.android sh -c 'cat > files/victory/shaders/title-multi4.dxil'" < multi4.dxil
```

Containers come from `victory translate`, which writes the DXIL it emits for
each of the image's programs:

```powershell
$env:VICTORY_EMIT_DUMP = 'C:\scratch\dxil'
cargo run --release -p victory -- translate <path to your dump's executable> --list
```

The host takes the first container whose interface it can feed and reports the
rest, so a directory of them is fine. Nothing is uploaded anywhere.

## What you should see

Today: one colour, and it is the title's own. The frame is a transparent clear —
`top_argb=0x00000000` over all 8,294,400 pixels — with the title's three draws
issuing into it, one of which covers half the screen in samples. The pixel stages
multiply their vertex colour by a sample of the console window block, and that
block is being filled from a zero page; a transparent frame is the arithmetic
result, not a rendering failure.

With the window filled from the pages the title's own writers fill, the frame
becomes whatever those dwords say: the target is bound correctly, the draw state
is legal in every field — write mask `R|G|B|A`, blending off, no depth test,
samples 1, scissor full-frame — and the layout transition is forced where the
title's own barrier is not in the recorded list.

A flat fill in the title's clear colour is what this host drew before the title
was driving it. That is no longer what is on screen, and the difference is the
point of the exercise.

## The launcher

The app opens on Glory's own launcher, which is where every setting lives. It is
ordinary Java on platform views — no Compose, no AndroidX, no image assets, and
no work on the frame path — and it writes the two files the loader already reads
(`files/victory/loader.env` and `loader.args`) rather than inventing a channel.

| tab | what it does |
| --- | --- |
| **Play** | starts a run and shows what the last one did: the title's size, the overlay permission, the tunnel, safe mode, the HUD, and the record of the last run |
| **Settings** | the file source (on-device, adb stream, hybrid), the reported console and its two memory ranges, the reported resolution, safe mode, and the files the loader reads |
| **Overlay** | the overlay permission, a preview of the HUD's own lines, and where the HUD sits, how big it is and which rows it shows |
| **Tools** | exports a report, captures the launcher's window, and the logcat grant |
| **Status** | how far the port has got — the figure, what works, what is blocked, what is next — plus the phone and the last run, read live |

The Status tab's figure and lists are **generated**: they come from the `progress`
block in `docs/bringup-state.md`, `cargo xtask progress` writes
`android/app/src/main/assets/progress.properties` from it, the Android build runs
that step itself, and a test fails when the committed asset and the block
disagree. The number on the phone is the number in the record, or the build says
so.

### While the port is compiling

The load is minutes long and, until the first frame, the HUD has nothing to measure. The
port can publish what it has compiled to `files/victory/compile-progress`, which the HUD
reads on its 2 Hz tick:

```
done=6051
total=95369
state=compiling
```

`state` is `compiling`, `done` or `idle`; the port rewrites the file at most twice a
second. While `state=compiling` **and** the file has been written within the last 1.5 s,
the HUD is one strip — `Compiling pipelines` on the left, `done / total` in mono on the
right, a thin green bar under both — and the launcher's Play tab shows the same count as
a row. Outside that the HUD is exactly what it was.

Two cases are drawn as unknown rather than filled in: no total (or `total=0`) shows the
count alone with an indeterminate bar, and a file that says `compiling` but has stopped
being rewritten is no progress at all, so the ordinary HUD returns. Nothing here ever
invents a denominator.

## Logs from the device

```
victory_android::render: Vulkan device device=Adreno (TM) 830 vendor=Qualcomm vendor_id=0x5143
  device_id=0x44050001 kind=INTEGRATED_GPU api=1.3.284 driver=512.800.64
victory_android::render: swap chain format=R8G8B8A8_UNORM present_mode=FIFO images=4
  extent=3120x1440 transform=ROTATE_90 composite_alpha=INHERIT
victory_dxil: DXIL translated to SPIR-V converter=2.72.1 vertex=257 fragment=373
victory_android::title: the title's shader runs shader=title.dxil stage=Pixel varying=true words=196
victory_android::title: the title's shader runs shader=title-multi4.dxil stage=Pixel varying=true colours=4 words=334
victory_android::render: uploaded a sampleable image format=R8G8B8A8_UNORM extent=256x256 texels=65536
victory_android::render: the textured draw's state comes from a description format=R8G8B8A8_UNORM
  source=SRC_ALPHA destination=ONE_MINUS_SRC_ALPHA cull= topology=TRIANGLE_LIST samples=TYPE_1
victory_android::render: the title's multi-target clear has a pass colours=4 format=R8G8B8A8_UNORM extent=3120x1440
victory_android: Vulkan host ready width=3120 height=1440
victory_android::render: presenting frames=312 fps=62.2 extent=3120x1440 queue=0
```

## Tests

```
cargo test -p victory-gpu vulkan::        19 passed
cargo test -p victory-gpu                339 passed, 2 failed
cargo test -p xtask                       15 passed
cargo check --workspace                   clean
cargo check --workspace --exclude victory --target aarch64-linux-android
                                          clean
cargo xtask policy --staged               every staged file ok
```

The 19 are the backend's: SPIR-V reflection (uniform buffers, image and sampler
pairs, bindless arrays with their lengths, unbounded runtime arrays, texel
buffers), the descriptor union and unbounded cap, and the D3D12 → Vulkan state
translation (every blend factor and operation, all eight comparison functions,
write masks, the front-face flip, integer targets refusing to blend, four
targets becoming four blend attachments).

The 2 failures are `indirect::tests` against the Windows D3D12 host — a
subsystem this fork does not touch and cannot reach on Android. They fail on a
machine with a D3D12 adapter and skip on one without.

## What is missing

In the order it is being worked:

1. **The console window the fragment reads.** The window block is filled from a
   page derived by rounding the console's offset; the title's writers fill a
   different 64 KiB block. Filling the binding from the pages the writers write —
   and the first window fill before the first draw that reads it — is the change
   that puts a picture on screen.
2. **Mappings the title asks for.** `XMemMapPhysicalPages` is served with real
   file-backed mappings, and the two large ranges the title maps verify clean
   (`real=1` over 752 and 1,600 pages). One stub of this class did exist — an
   in-window page requested without a backing array came back `PROT_NONE` and was
   answered as success — and it is fixed. The crash this port used to take about
   thirty seconds in was not that: it was a diagnostic probe of our own reading a
   tagged handle as a pointer, now guarded.
3. **The submit question.** The title records and closes command lists and never
   calls `ExecuteCommandLists`: 20,878 sampled queue dispatches, none of them slot
   10. This port replays closed lists itself, which is why anything is drawn at
   all — and every pixel number in this document is produced by that replay, not
   by a submit the title made.
4. **The UI thread's once-claim.** The startup gate hands its one-time claim to
   whichever thread runs the predicate first and gives every other thread a false
   for ever; the UI thread is one of the losers, so its per-thread gate byte is
   never set and it submits no geometry. Nothing the pipeline does can put a menu
   on screen until that thread is the winner.
5. **Input.** Touch and key events reach the host and stop there; nothing builds
   the title's own input manager, which is why the HUD has no latency row.