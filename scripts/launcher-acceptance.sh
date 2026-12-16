#!/bin/sh
# Proves the launcher works on the phone, without anyone touching the screen.
#
#   sh scripts/launcher-acceptance.sh                 # build already installed
#   sh scripts/launcher-acceptance.sh --install       # install the APK first
#   sh scripts/launcher-acceptance.sh --install --play # also start the title
#
# What it proves, in order:
#   1. the APK installs and the launcher comes up as the home screen entry;
#   2. the launcher's Settings tab writes loader.env, checked by reading the file
#      back off the device;
#   3. the change survives a force-stop and relaunch - the Play tab's own summary
#      line shows the new profile, which is the app reading the file back into its
#      model, not just the file happening to still be there;
#   4. a screenshot of the screen it was reading is saved next to the APK.
#
# It restores loader.env and launcher.properties before it exits, whatever
# happens, because the person's live configuration is `files:7002` and losing it
# would cost a run.
#
# Coordinates come from `uiautomator dump`, not from remembered pixels, so a
# layout change makes this script fail loudly instead of tapping the wrong thing.
# The run itself is started by the app's own launch action and not by a tap: a tap
# is a position, and the 2026-12-15 redesign moved Play and left four run scripts
# tapping empty screen.
set -e
ADB="${ADB:-adb}"
SERIAL="${SERIAL:-R3GYB059FHF}"
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
APK="$REPO/android/app/build/outputs/apk/debug/app-debug.apk"
OUT="${OUT:-I:/tmp/launcher-acceptance}"
PACKAGE=com.victory.android
ACTIVITY=$PACKAGE/.LauncherActivity
LAUNCH_ACTION=$PACKAGE.LAUNCH
BACKUP_FILE="$OUT/loader.env.before"
PROPERTIES_BACKUP="$OUT/launcher.properties.before"
SCREENSHOT="$OUT/launcher-settings.png"
PROFILE_LABEL="Series S"
SUMMARY_NEEDLE="Xbox Series S /"

install=no
play=no
for argument in "$@"; do
    case "$argument" in
        --install) install=yes ;;
        --play) play=yes ;;
        *) echo "unknown argument: $argument" >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT"
say() { printf '\n== %s\n' "$*"; }
die() { printf 'FAIL: %s\n' "$*" >&2; exit 1; }
device() { "$ADB" -s "$SERIAL" "$@"; }

say "device"
state=$(device get-state 2>/dev/null || true)
[ "$state" = "device" ] || die "no device $SERIAL (adb says: ${state:-nothing})"
battery=$(device shell dumpsys battery | awk -F': ' '/ level:/ {print $2}')
if [ -z "$battery" ]; then
    echo "battery: unreadable; check it by hand before a long run"
else
    echo "battery ${battery}%"
    [ "$battery" -ge 20 ] || die "battery below 20%: stop here rather than dropping a run"
fi

say "back up the live configuration"
device exec-out run-as $PACKAGE cat files/victory/loader.env > "$BACKUP_FILE" 2>/dev/null || : > "$BACKUP_FILE"
device exec-out run-as $PACKAGE cat files/victory/launcher.properties > "$PROPERTIES_BACKUP" 2>/dev/null || : > "$PROPERTIES_BACKUP"
echo "loader.env: $(wc -c < "$BACKUP_FILE") bytes saved to $BACKUP_FILE"

restore() {
    say "restore"
    if [ -s "$BACKUP_FILE" ]; then
        device shell "run-as $PACKAGE sh -c 'cat > files/victory/loader.env'" < "$BACKUP_FILE"
        echo "loader.env restored"
    else
        device shell "run-as $PACKAGE sh -c 'rm -f files/victory/loader.env'"
        echo "loader.env removed (it did not exist before)"
    fi
    if [ -s "$PROPERTIES_BACKUP" ]; then
        device shell "run-as $PACKAGE sh -c 'cat > files/victory/launcher.properties'" < "$PROPERTIES_BACKUP"
        echo "launcher.properties restored"
    fi
}
trap restore EXIT

if [ "$install" = yes ]; then
    say "install"
    [ -f "$APK" ] || die "no APK at $APK: run sh I:/victory-build/build_app.sh first"
    device install -r "$APK" | sed 's/^/  /'
fi

dump() {
    # One uiautomator dump, on the device, read back as XML into a local file.
    # uiautomator waits for an idle window, and the launcher's ticker repaints once a
    # second, so the dump times out after its ten seconds and writes nothing: one
    # retry covers a tick that landed mid-dump, and past that the tree cannot be read
    # at all. Say that, in words, rather than report the app as absent.
    attempt=1
    while :; do
        device shell rm -f /sdcard/victory-ui.xml > /dev/null 2>&1 || true
        device shell uiautomator dump /sdcard/victory-ui.xml > /dev/null 2>&1 || true
        device shell cat /sdcard/victory-ui.xml > "$OUT/ui.xml" 2>/dev/null || : > "$OUT/ui.xml"
        head -c 5 "$OUT/ui.xml" | grep -q '<?xml' && break
        [ "$attempt" -lt 2 ] || die "uiautomator cannot read this screen: it waits for an idle window and the launcher repaints once a second, so no tree is written after ten seconds. The taps that use this dump need another way to find controls; the run no longer does."
        attempt=$((attempt + 1))
        sleep 1
    done
    cat "$OUT/ui.xml"
}

tap_text() {
    # Finds the node whose text or content-desc is exactly $1 and taps its centre.
    dump > /dev/null
    bounds=$(python - "$1" "$OUT/ui.xml" <<'PY'
import re, sys, xml.etree.ElementTree as ET
wanted = sys.argv[1]
text = open(sys.argv[2], encoding='utf-8', errors='replace').read()
start = text.find('<?xml')
if start < 0:
    sys.exit("no ui dump")
root = ET.fromstring(text[start:])
for node in root.iter('node'):
    for key in ('text', 'content-desc'):
        if node.get(key) == wanted:
            match = re.match(r'\[(\d+),(\d+)\]\[(\d+),(\d+)\]', node.get('bounds', ''))
            if match:
                x1, y1, x2, y2 = map(int, match.groups())
                print((x1 + x2) // 2, (y1 + y2) // 2)
                sys.exit(0)
sys.exit("no node with text %r" % wanted)
PY
    ) || die "could not find '$1' on screen"
    echo "  tapping '$1' at $bounds"
    device shell input tap $bounds
    sleep 1
}

read_env() {
    device exec-out run-as $PACKAGE cat files/victory/loader.env
}

say "launch the launcher"
device shell am force-stop $PACKAGE
device shell am start -n $ACTIVITY > /dev/null
sleep 2
dump | grep -q "Settings" || die "the launcher did not come up"
echo "  the launcher is up"

say "it is the home screen entry"
device shell cmd package resolve-activity --brief -c android.intent.category.LAUNCHER $PACKAGE \
    | tail -1 | grep -q "$ACTIVITY" || die "the launcher is not the MAIN/LAUNCHER activity"
echo "  $ACTIVITY is what the home screen starts"

say "change a setting through the UI"
tap_text "Settings"
tap_text "$PROFILE_LABEL"
env_after=$(read_env)
echo "$env_after" | sed 's/^/  /'
echo "$env_after" | grep -qx "GDK_CONSOLE=series_s" \
    || die "the Settings screen did not write GDK_CONSOLE=series_s"

say "relaunch and read the value back through the app"
device shell am force-stop $PACKAGE
device shell am start -n $ACTIVITY > /dev/null
sleep 2
dump > /dev/null
summary=$(python - "$OUT/ui.xml" <<'PY'
import sys, xml.etree.ElementTree as ET
text = open(sys.argv[1], encoding='utf-8', errors='replace').read()
start = text.find('<?xml')
root = ET.fromstring(text[start:])
for node in root.iter('node'):
    body = node.get('text') or ''
    if 'Xbox' in body and ' / ' in body:
        print(body)
        break
PY
)
echo "  Play tab says: ${summary:-nothing}"
echo "$summary" | grep -q "$SUMMARY_NEEDLE" \
    || die "after the relaunch the app did not read {$SUMMARY_NEEDLE} back from loader.env"

say "screenshot"
device exec-out screencap -p > "$SCREENSHOT"
[ -s "$SCREENSHOT" ] || die "screencap wrote nothing"
echo "  $SCREENSHOT ($(wc -c < "$SCREENSHOT") bytes)"

say "the in-app report exporter"
tap_text "Tools"
tap_text "Export report"
sleep 3
report_path=$(device shell run-as $PACKAGE ls files 2>/dev/null | grep victory-last-run.txt || true)
[ -n "$report_path" ] || die "the report exporter wrote no file"
echo "  the exporter wrote files/$report_path"
device exec-out run-as $PACKAGE cat files/victory-last-run.txt | head -12 | sed 's/^/  /'

if [ "$play" = yes ]; then
    say "start the title"
    # The action, not a tap: it does what the Play control does, and it still names
    # the right work after a layout moves the control.
    device shell am start -W -a $LAUNCH_ACTION -n $ACTIVITY > /dev/null
    sleep 20
    device shell dumpsys window | grep mCurrentFocus | sed 's/^/  /'
    device exec-out logcat -d -t 400 | grep -E "victory-launcher|victory|present|loader" | tail -15 | sed 's/^/  /'
    echo "  (a run is a phone-side check: the script only reports what the log said)"
else
    say "the title was not started"
    echo "  pass --play to start it after the settings checks"
fi

say "done"
echo "loader.env is restored; the screenshot and a copy of the original configuration are in $OUT"
