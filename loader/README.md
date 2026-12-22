# The loader, in the tree

`loader.cpp`, `bridge.cpp`, `main.cpp` and `CMakeLists.txt` are the `Probe/`
target of the FEX fork this port runs x86-64 guest code on. They lived only in a
scratch worktree until 2026-12-22, untracked, with a dozen `loader.cpp.before-*`
copies beside them, which is why work on them kept being lost.

They are here so a change to the loader is a diff, a review and a commit like
any other. The build recipe is [../docs/loader-build.md](../docs/loader-build.md).

| File | What it is |
|---|---|
| `loader.cpp` | The whole loader: PE mapping, the import stubs, the HLE arms, the content path, the frame handoff. One translation unit, deliberately. |
| `bridge.cpp` | The plain-C boundary to the Android host: a table of function pointers in, frames and log lines out. |
| `main.cpp` | The `fexprobe` harness: does FEXCore run guest code on this device, and can the guest call back. |
| `CMakeLists.txt` | The three targets: `fexprobe`, `fexloader` (the standalone harness) and `victoryloader` (the shared library the app loads). |
| `tools/tunnelbench.c` | What a transport carries: the same range protocol, three shapes, a rate and a mean request cost. |
| `tools/contentbench.c` | Drives the loader's own `FileRange` inside `libvictoryloader.so`, without the title and without the APK. |
| `tools/content-server.py` | The other half of the content path: the dump folder over HTTP range, on `0.0.0.0` so one process answers both transports. |

## What is not here

The FEX fork itself. These files are compiled *against* it — `FEXCore`,
`FEXCore_Base`, `fmt`, and the NDK toolchain — and the fork is a separate
checkout. Nothing in this directory needs the fork to be read, only to be built.

## Nothing from the title

The loader names the title's own files and offsets, and that is all it does with
them. No game bytes, no dumps, no logs and no derived assets are in this
directory or in any commit that touches it; [asset-policy.md](asset-policy.md)
is the rule and `cargo xtask policy` is the gate.
