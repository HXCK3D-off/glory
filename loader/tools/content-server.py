"""Serve the title's data folder to the phone, over whichever transport is up.

Only the content port: the app already has the executable on its own storage.

Two transports reach this server, and it serves both from one socket:

  * `adb reverse tcp:<port> tcp:<port>` -- the phone connects to 127.0.0.1 on
    its own loopback and adb carries it. No address to configure, but it rides a
    userspace multiplexer: measured on this machine, a small response on a
    kept-alive connection costs about 40 ms there, against 2.7 ms over USB
    tethering.
  * USB tethering -- the phone gets a real network device on the cable and
    connects to this machine's address on it. Measured at 235 MB/s against adb
    reverse's 186 MB/s for the loader's own read pattern.

Binding 0.0.0.0 is what lets one process answer both. `scripts/android/content-source.ps1`
picks the transport and writes the answer into the loader's `loader.args`.

Keep-alive is the difference that matters for the small-request case. The title
asks for 20-50 KB at a time, and a fresh TCP connection per request is what
turned a 10 MB/s stream into 0.3 MB/s. One connection now carries as many ranges
as the client asks for, and TCP_NODELAY keeps a small response from waiting on
Nagle.

Environment:
  CONTENT_DATA   the folder to serve (default: the dump this machine has)
  CONTENT_PORT   the port to listen on (default 7137)
  CONTENT_BIND   the address to bind (default 0.0.0.0, so both transports work)
  CONTENT_LOG    the request log (default: content-rate.log beside this file)
"""
import os
import socket
import threading
import time

DATA = os.environ.get("CONTENT_DATA", r"C:/Downloads/GTA6.XboxPersonalDump")
HOST_PORT = int(os.environ.get("CONTENT_PORT", "7137"))
BIND = os.environ.get("CONTENT_BIND", "0.0.0.0")

# The folder a request may read from, resolved once. Binding 0.0.0.0 is what
# lets one process answer both transports, which also means anything that can
# reach the port can ask for a path -- so the path is resolved and checked
# against this root before a byte of it is sent. Without that, `GET
# /../../../Users/<user>/secret.txt` is a file this process can read and would
# stream.
ROOT = os.path.realpath(DATA).rstrip(os.sep)


def resolve(path):
    """The file a request names, or None when it is outside the served folder."""
    full = os.path.realpath(os.path.join(ROOT, path.replace("/", os.sep)))
    if full != ROOT and not full.startswith(ROOT + os.sep):
        return None
    return full

# What the title's loading phase actually costs, in the terms that decide whether
# it can finish: bytes moved and the rate they move at. One line per request into
# a file, plus a running total every ten seconds, so a phase that is going to
# take hours says so early.
LOG = os.environ.get("CONTENT_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "content-rate.log"))
LOCK = threading.Lock()
SERVED = [0, 0, 0]  # bytes, requests, started
STARTED = time.time()
SERVED[2] = STARTED


def note(path, start, end, length):
    with LOCK:
        SERVED[0] += length
        SERVED[1] += 1
        total, requests = SERVED[0], SERVED[1]
        elapsed = time.time() - STARTED
        rate = total / elapsed / 1e6 if elapsed > 0 else 0.0
        line = (f"200 {path} {start}-{end} bytes={length} "
                f"total={total} ({total/1e9:.3f} GB) requests={requests} "
                f"elapsed={elapsed:.1f}s rate={rate:.2f} MB/s")
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(line + chr(10))


def serve(connection, head):
    """Answers one request. False when the connection should close."""
    lines = head.split(b"\r\n")
    try:
        path = lines[0].split(b" ")[1].decode("latin1").lstrip("/")
    except IndexError:
        connection.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
        return False
    keep = True
    start, end = 0, -1
    for line in lines[1:]:
        low = line.lower()
        if low.startswith(b"range:"):
            span = line.split(b"=")[1].decode()
            first, _, last = span.partition("-")
            start = int(first or 0)
            end = int(last) if last else -1
        elif low.startswith(b"connection:") and b"close" in low:
            keep = False
    full = resolve(path)
    if full is None:
        print(f"403 {path}", flush=True)
        connection.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n")
        return keep
    if not os.path.isfile(full):
        print(f"404 {path}", flush=True)
        connection.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n")
        return keep
    size = os.path.getsize(full)
    if end < 0 or end >= size:
        end = size - 1
    length = max(0, end - start + 1)
    header = (
        "HTTP/1.1 206 Partial Content\r\n"
        f"Content-Range: bytes {start}-{end}/{size}\r\n"
        f"Content-Length: {length}\r\n"
        f"Connection: {'keep-alive' if keep else 'close'}\r\n\r\n"
    )
    connection.sendall(header.encode())
    with open(full, "rb") as data:
        data.seek(start)
        remaining = length
        while remaining > 0:
            block = data.read(min(1 << 20, remaining))
            if not block:
                break
            connection.sendall(block)
            remaining -= len(block)
    note(path, start, end, length)
    return keep


def handle(connection):
    try:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buffer = b""
        while True:
            while b"\r\n\r\n" not in buffer:
                block = connection.recv(65536)
                if not block:
                    return
                buffer += block
            head, buffer = buffer.split(b"\r\n\r\n", 1)
            if not serve(connection, head):
                return
    except (ConnectionError, OSError):
        pass
    finally:
        connection.close()


def reporter():
    while True:
        time.sleep(10)
        with LOCK:
            total, requests = SERVED[0], SERVED[1]
        elapsed = time.time() - STARTED
        rate = total / elapsed / 1e6 if elapsed > 0 else 0.0
        line = (f"rate total={total} ({total/1e9:.3f} GB) requests={requests} "
                f"elapsed={elapsed:.1f}s rate={rate:.2f} MB/s")
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(line + chr(10))


def main():
    threading.Thread(target=reporter, daemon=True).start()
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((BIND, HOST_PORT))
    server.listen(16)
    print(f"serving {DATA} on {BIND}:{HOST_PORT} (keep-alive)", flush=True)
    while True:
        connection, _ = server.accept()
        threading.Thread(target=handle, args=(connection,), daemon=True).start()


main()
