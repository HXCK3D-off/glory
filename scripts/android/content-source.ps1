# Point the loader at the content server over whichever transport is up.
#
# Two transports reach the PC, and they are not equivalent:
#
#   tether   USB tethering puts a real network device on the cable, so the phone
#            reaches this machine by address and the loader speaks plain TCP to
#            it. Measured on this machine at 235 MB/s for the loader's own read
#            pattern, against adb reverse's 186 MB/s.
#   reverse  `adb reverse` needs no address but rides a userspace multiplexer.
#            It is the fallback for when tethering is off.
#
# The address is found here, proved reachable from the phone, and written into
# `loader.args` on the device. Nothing is hand-typed, and a stale address cannot
# silently point at 127.0.0.1: if the tether is up but the server does not answer
# on it, this fails loudly instead of writing an address that will not work.
#
#   .\scripts\android\content-source.ps1                 # tether if up, else reverse
#   .\scripts\android\content-source.ps1 -Transport reverse
#   .\scripts\android\content-source.ps1 -Show           # what it would write
#
# The server must be listening on 0.0.0.0 (loader/tools/content-server.py is),
# because adb reverse forwards to 127.0.0.1 while the tether arrives on the
# machine's own address.
[CmdletBinding()]
param(
    [ValidateSet('auto', 'tether', 'reverse')]
    [string]$Transport = 'auto',
    [int]$Port = 7137,
    [string]$Package = 'com.victory.android',
    [string]$Probe = 'appdata0.rpf',
    [switch]$Show
)

$ErrorActionPreference = 'Stop'

function Get-Adb {
    if ($env:ADB -and (Test-Path $env:ADB)) { return (Resolve-Path $env:ADB).Path }
    $found = Get-Command adb -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    # Where platform-tools usually lands on this machine, so the script works
    # from a fresh shell without anyone setting PATH first.
    $usual = 'C:\Users\felix\Downloads\platform-tools\adb.exe'
    if (Test-Path $usual) { return $usual }
    throw 'adb not found: put platform-tools on PATH or set $env:ADB'
}

$adb = Get-Adb

# The phone's own view of the tunnel, so a reverse mapping that was dropped by a
# USB function change is put back rather than assumed.
function Ensure-Reverse {
    $listed = & $adb reverse --list 2>$null
    if ($listed -notmatch "tcp:$Port\s+tcp:$Port") {
        & $adb reverse "tcp:$Port" "tcp:$Port" | Out-Null
    }
}

# The PC's address on the tether interface, or $null when tethering is off.
function Get-TetherAddress {
    $adapters = Get-NetAdapter -ErrorAction SilentlyContinue |
        Where-Object { $_.InterfaceDescription -match 'Remote NDIS|RNDIS' -and $_.Status -eq 'Up' }
    foreach ($adapter in $adapters) {
        $address = Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($address) { return $address.IPAddress }
    }
    return $null
}

# Whether the phone can actually fetch a byte from that address. A ping is not
# enough: Windows allows ICMP and blocks the port, which is exactly the failure
# this check exists to catch.
function Test-FromPhone([string]$Address) {
    $url = "http://${Address}:${Port}/${Probe}"
    $answer = & $adb shell "curl -s -m 6 -o /dev/null -w '%{http_code}' -r 0-0 '$url'" 2>$null
    return ($answer -match '206')
}

$lines = @()
$chosen = $null

if ($Transport -ne 'reverse') {
    $address = Get-TetherAddress
    if ($address) {
        if (Test-FromPhone $address) {
            $chosen = "tether $address"
            $lines = @("source:stream", "files:${address}:${Port}")
        } elseif ($Transport -eq 'tether') {
            throw "USB tethering is up at $address but the phone cannot fetch $Probe from ${address}:${Port}. Is the server listening on 0.0.0.0:${Port}, and is the port allowed through the firewall?"
        } else {
            Write-Warning "USB tethering is up at $address but ${address}:${Port} does not answer; falling back to adb reverse."
        }
    } elseif ($Transport -eq 'tether') {
        throw 'USB tethering is not up: enable it with `adb shell svc usb setFunctions tethering` or the USB tethering toggle.'
    }
}

if (-not $chosen) {
    Ensure-Reverse
    $chosen = "adb reverse 127.0.0.1:$Port"
    $lines = @("source:stream", "files:$Port")
}

# `loader.args` holds more than the transport: the launcher writes a
# `content:<directory>` line for the phone's own copy, and a person may have put
# other switches there. Only the two lines this script owns are replaced; the
# rest is kept, so running it cannot quietly remove the local copy that
# `source:fallback` depends on.
$existing = & $adb shell "run-as $Package cat files/victory/loader.args 2>/dev/null"
$kept = @()
foreach ($line in @($existing)) {
    if ($null -eq $line) { continue }
    foreach ($piece in ($line -split "`r?`n")) {
        $trimmed = $piece.Trim()
        if ($trimmed -eq '') { continue }
        if ($trimmed -match '^(source|files):') { continue }
        $kept += $trimmed
    }
}
$lines = $kept + $lines

if ($Show) {
    Write-Output "transport: $chosen"
    $lines | ForEach-Object { Write-Output $_ }
    return
}

# `loader.args` is one argument per line, read by the host and passed to the
# loader unchanged. It lives in the app's private storage, which `run-as` reaches
# because the app is debuggable.
$text = ($lines -join "`n") + "`n"
$staged = Join-Path ([System.IO.Path]::GetTempPath()) 'loader.args'
[System.IO.File]::WriteAllText($staged, $text)

& $adb push $staged /data/local/tmp/loader.args | Out-Null
& $adb shell "run-as $Package sh -c 'cat /data/local/tmp/loader.args > files/victory/loader.args'" | Out-Null
$written = & $adb shell "run-as $Package cat files/victory/loader.args"
Remove-Item $staged -ErrorAction SilentlyContinue

Write-Output "transport: $chosen"
Write-Output "loader.args on the device:"
$written | ForEach-Object { Write-Output "  $_" }
