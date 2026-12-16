# The launcher, screen by screen, with what each control must do

This is the checklist for the first run on the phone after the launcher landed. Every
line is a thing to look at and a thing that must be true; if a line is not true, the
launcher has a bug and the run should stop there rather than be worked around.

Two files are the launcher's whole contract with the rest of the system, so most checks
end at them:

- `files/victory/loader.env` - read by the host at the top of `android_main`.
- `files/victory/loader.args` - the loader's command line, one argument per line.

Read them with:

```
adb shell run-as com.victory.android cat files/victory/loader.env
adb shell run-as com.victory.android cat files/victory/loader.args
```

`scripts/launcher-acceptance.sh` automates the checks marked **[script]**. The rest are
by eye, because they are about what the screen looks like.

## The first run after the console wiring (baseline first)

The console profile is a variable now, and the barrier is the thing being measured, so the
order matters:

1. **Leave the console on Unset** for the first run. `loader.env` must carry no
   `GDK_CONSOLE` at all, which is the configuration the last run had; the startup line will
   still say `loader: run as Xbox Series X`, because that is the loader's default. This is
   the baseline.
2. If the barrier behaves differently from the last run, re-run immediately with
   **Xbox Series X** chosen, so the file says `GDK_CONSOLE=series_x` out loud. Same
   numbers, one variable made explicit — if the second run differs from the first, the
   memory member is causal and the difference is in front of us.
3. Only then compare against the previous session's log.

Two runs, ten minutes, and the question stays answerable.

## Before anything

| check | expected |
|---|---|
| `adb install -r android/app/build/outputs/apk/debug/app-debug.apk` | `Success` |
| the home screen's icon | **Glory**, the green emblem on a dark squircle, and it opens the launcher, not the title |
| the launcher's first frame | five tabs: Play, Settings, Overlay, Tools, Status, the showing one in green |
| the header, nothing running | the Glory lockup (emblem, wordmark, green underline) and the pill `idle` in grey |
| the header, title presenting | the pill reads `running` in green |
| the header, title stopped | the pill reads `stalled` in amber |

## Play

| control | expected |
|---|---|
| the three chips under **RUN**, first launch | `Series X`, `1920x1080`, `:7002 stream` |
| **Title** row with the title pushed | its size, green. With no title: `missing`, red |
| **Title** row's path when missing | the sentence names the title's executable under `files/victory/title/` |
| **Tunnel** row, `adb reverse tcp:7002 tcp:7002` up | `listening`, green, within a second |
| **Tunnel** row, nothing on the port | `offline`, amber |
| **Overlay window** row, permission denied | `not permitted`, amber |
| **Safe mode** row | `off` unless it was turned on |
| **HUD** row | `on, top left` by default |
| **Play** with no title | disabled, says `Title missing` |
| **Play** with a title | starts the title; the pill goes `running` once frames arrive **[script --play]** |
| the launch action, `am start -a com.victory.android.LAUNCH -n com.victory.android/.LauncherActivity` | the same run as **Play**, reached with no tap: `victory-launcher` logs the title's size and that `GameActivity` is starting **[script --play]** |
| the launch action with no title | nothing starts, and the same tag logs `launch: no title at <path>` |
| **Last run**, fresh install | `No run has been recorded since this app was installed.` |
| **Last run** after a title run that ended | the start time, the frames presented, and `The game activity finished at ...` |
| **Last run** after a run that was killed | the same, plus `No ending was written: the process was killed or the phone restarted` in amber |
| **Last run** after a stall | `At HH:MM:SS the title had presented N frames, then no present for X s.` |
| **Forget this record** | the panel goes back to the fresh-install sentence |
| **This build** | the stamp the APK carries, the process uptime, `Host library: loaded` |

## Settings

Each change writes `loader.env` and `loader.args` before the tab redraws.

| control | expected, and the files |
|---|---|
| **On-Device** | `loader.args` has `source:local` and no `files:` line |
| **ADB Stream** | `loader.args` has `files:7002` and `source:stream` |
| **Hybrid** | `loader.args` has `source:fallback` |
| host and port, then **Apply** | `loader.args` has `files:<host>:<port>`; a non-numeric port leaves the old one |
| **Unset** (the default) | `loader.env` has **no** `GDK_CONSOLE` line at all; the Title memory line reads `13.5 GiB (default)` |
| **Series X** | `loader.env` has `GDK_CONSOLE=series_x` **[script]**; the Title memory line reads `13.5 GiB`, and the bar under it is three quarters green with `10.0 GiB GPU-Optimal` and `3.5 GiB Standard` beside it |
| **Series S** | `loader.env` has `GDK_CONSOLE=series_s`, and the Play chips say `Series S` after a relaunch **[script]**; the Title memory line reads `7.6 GiB`, and the bar is full green with one legend entry |
| the run that follows either choice | logcat holds one line: `loader: run as Xbox Series X (13824 MiB title memory), content -- ...` or the Series S counterpart with 7776 MiB |
| `XMemGetWorkingSetStatistics` in that run | its log line ends `limit <n> MiB as Xbox Series X` (or Series S), with n = 13824 or 7776 |
| a resolution button | `loader.env` has `GDK_RESOLUTION=<w>x<h>` |
| the **Title's frame** line under the resolution buttons | `not yet presented` before a run; after one, the extent the title's swap chain asked for (the loader logs it as `hle: swap chain WxH format ...`) |
| the resolution copy | says in as many words that nothing reads `GDK_RESOLUTION`, and that the title's own frame is the real one |
| **Start without overlays** on | `loader.env` has `GDK_SAFE_MODE=1`; Play starts no overlay service |
| **Start without overlays** off | no `GDK_SAFE_MODE` line at all |
| the file preview under **Files the loader reads** | exactly what the two files hold, before it is written |
| a hand-edited line in `loader.env`, then any change | the line is still there, in place, unchanged |
| **Reset to defaults** | the chips return to `Series X`, `1920x1080`, `:7002 stream` |

The console control is read by the loader for two members, and the card names those two
and the ones it cannot cover. The resolution control is still inert, and the card says so
while showing the title's own frame beside it. Neither should be mistaken for more than it
is.

## Overlay

| control | expected |
|---|---|
| without `SYSTEM_ALERT_WINDOW` | the amber Permission card is shown, and **Grant permission** opens the system screen |
| with the permission | the card is gone |
| the **HUD PREVIEW** box | the lines the floating panel would draw, in mono green, refreshed once a second; `The HUD is off.` when it is off |
| **Record every run** off | Play starts no service; the last-run panel gets frames only from the game activity's ending |
| **Show the HUD** off | the service runs and records, but no window appears |
| a corner segment | the HUD moves to that corner on the next run |
| a size segment | the HUD's text changes on the next run |
| a row toggle off | that line is gone from the HUD on the next run |
| the GPU row on a kernel that publishes no busy counter | `gpu --`; the Diagnostics report says `unavailable` |
| the title stalls for more than 1.2 s | the HUD gains an amber `stall no present for X s` line, and the last-run panel records it |
| `files/victory/compile-progress` with `state=compiling`, `done`, `total`, rewritten twice a second | the HUD is one strip: `Compiling pipelines` left, `done / total` in mono right, a thin green bar under both; the Play tab's Before play card gains the same count |
| the same file with `total=0` or no `total` | the count alone and an indeterminate bar — never a denominator the port did not give |
| the file left at `state=compiling` and not rewritten for 1.5 s | the ordinary HUD returns: a stopped port is not progress |
| no such file, or `state=done`/`idle` | the HUD is exactly what it was before this existed |
| the HUD while the launcher is in front | nothing: it is removed when the run ends |

The HUD samples at 2 Hz and draws only when it is on. It must never be the reason a
frame is late: if the title's frame rate drops when the HUD appears and recovers when it
is switched off, that is a bug worth stopping for.

## Tools

| control | expected |
|---|---|
| **Export report** | a toast names `files/victory-last-run.txt`; the file starts with `glory launcher report`, holds the two loader files verbatim, the last-run record, and the logcat tail it could read **[script]** |
| **Capture this screen** | a toast names `files/victory-screenshot.png`, and the PNG is the launcher's own window |
| **Copy** next to the logcat command | the `pm grant ... READ_LOGS` line is on the clipboard |
| **Forget the last run** | the same effect as the Play tab's forget button |

The report says in its own text that a screenshot of the title needs a capture session
this app does not open. That sentence is the honest limit, not a defect to file.

## Status

| control | expected |
|---|---|
| the figure | whatever the `progress` block in `docs/bringup-state.md` says and nothing else: 45% at the time of writing |
| the bar under it | filled to the figure, and never full below 100% |
| the headline | the block's `headline` line, word for word |
| **Running today** | the block's `works` lines, each with a green tick |
| **Blocked** | the block's `blocked` lines in the amber card: the once-claim, the transparent frame, the missing atlas, the unwired input |
| **Next** | the block's `next` lines, each with a green arrow |
| **The port, right now** | `Host library: loaded`, `Title presenting` and the tunnel, read from the host library and the loopback port rather than from the record |
| **The last run** | started, frames presented and the state, re-read every second while a run is up |
| **Memory** | used of total, and this app's RSS |
| **CPU** | percent of all cores |
| **GPU** | a percentage and the source node, or `unavailable` with no source |
| **Frames** | `unavailable: the loader reported no presents` before a run, `measuring` for the first second, then fps and ms |
| **Frame size** | `not yet presented` before a run, then the extent the title presented at |
| **Worst gap** | a number, or `unavailable` |
| **This build** | the stamp, the process uptime, `Host library: loaded` |

The percent is not a score to defend. If the blocked list is wrong, the sentence is
wrong and fixing it matters more than the number.

Neither the figure nor the lists are edited in the APK: the asset is generated from the
`progress` block in `docs/bringup-state.md` by `cargo xtask progress`, the Android build
runs that step itself, and `cargo test -p xtask` fails when the committed asset and the
block disagree. If the figure on the phone looks stale, the block is stale — fix the
block, not the asset.

## What is known not to work

- Touch and key events reach the host and stop there; the title gets no input. The HUD
  has no latency row for exactly that reason.
- A screenshot of the title's surface is not possible without a capture session.
- The reported console is read by the loader for two members (title memory and machine
  memory). Device type and GPU tier are not applied anywhere, and the UI says so per
  member. The reported resolution is not read by anything: the card shows the title's own
  frame beside it instead.
- If the system kills the app's process, the HUD disappears with it and the run is
  recorded as having no ending.
