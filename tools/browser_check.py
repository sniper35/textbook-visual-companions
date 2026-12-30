#!/usr/bin/env python3
"""Fail-closed page-load/JavaScript check using Chrome's local DevTools protocol.

No page files are modified. CHROME_BIN or --chrome selects an executable; otherwise
Chrome/Chromium is discovered. A private temporary profile is always used. This is
a load check, not an interaction or visual review. The default observation window
is six seconds after load, bounded by a 35-second overall timeout.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


class ProtocolError(RuntimeError):
    pass


def chrome_executable(explicit=None):
    """The program to start Chrome with: tools/chrome_wrapper.sh, which finds Chrome (CHROME_BIN first) and stops it when
    the calling script is killed. Review scripts written for one use get that by calling this function. Only an explicit
    argument is started as it is."""
    wrapper = ROOT / "tools" / "chrome_wrapper.sh"
    wrapper = str(wrapper) if os.access(wrapper, os.X_OK) else None
    selected = explicit or os.environ.get("CHROME_BIN")
    if selected:
        found = shutil.which(selected)
        if not found:
            raise FileNotFoundError(f"Chrome executable not found: {selected}")
        return found if explicit else wrapper or found
    for candidate in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                      "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return wrapper or found
    raise FileNotFoundError("Chrome/Chromium not found; set CHROME_BIN or use --chrome")


class DevTools:
    """Small deadline-bounded RFC 6455 client for Chrome's local CDP socket."""

    def __init__(self, url, deadline, on_event):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "ws" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise ProtocolError("Expected a local Chrome WebSocket")
        self.deadline, self.on_event, self.seq = deadline, on_event, 0
        self.buffer = b""
        self.sock = socket.create_connection((parsed.hostname, parsed.port), self.remaining())
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            request = (f"GET {parsed.path} HTTP/1.1\r\nHost: {parsed.netloc}\r\n"
                       f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                       f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
            self.sock.sendall(request.encode())
            while b"\r\n\r\n" not in self.buffer:
                self.sock.settimeout(self.remaining())
                chunk = self.sock.recv(4096)
                if not chunk:
                    raise ProtocolError("Chrome closed the WebSocket handshake")
                self.buffer += chunk
                if len(self.buffer) > 65536:
                    raise ProtocolError("Oversized WebSocket handshake")
            header, self.buffer = self.buffer.split(b"\r\n\r\n", 1)
            lines = header.decode().split("\r\n")
            fields = {name.lower(): value.strip() for name, value in
                      (line.split(":", 1) for line in lines[1:] if ":" in line)}
            expected = base64.b64encode(hashlib.sha1(
                (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
            if " 101 " not in lines[0] or fields.get("sec-websocket-accept", "") != expected:
                raise ProtocolError("Chrome rejected the WebSocket handshake")
        except Exception:
            self.sock.close()
            raise

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Browser check exceeded its deadline")
        return remaining

    def close(self):
        self.sock.close()

    def read(self, count):
        while len(self.buffer) < count:
            self.sock.settimeout(self.remaining())
            chunk = self.sock.recv(max(4096, count - len(self.buffer)))
            if not chunk:
                raise ProtocolError("Chrome closed its debugging connection")
            self.buffer += chunk
        out, self.buffer = self.buffer[:count], self.buffer[count:]
        return out

    def send_frame(self, payload, opcode=1):
        size = len(payload)
        header = bytes([0x80 | opcode])
        if size < 126:
            header += bytes([0x80 | size])
        elif size < 65536:
            header += bytes([0x80 | 126]) + struct.pack("!H", size)
        else:
            header += bytes([0x80 | 127]) + struct.pack("!Q", size)
        mask = os.urandom(4)
        self.sock.settimeout(self.remaining())
        self.sock.sendall(header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def receive(self):
        fragments = []
        while True:
            first, second = self.read(2)
            opcode, size = first & 15, second & 127
            if size == 126:
                size = struct.unpack("!H", self.read(2))[0]
            elif size == 127:
                size = struct.unpack("!Q", self.read(8))[0]
            if size > 16 * 1024 * 1024 or second & 128:
                raise ProtocolError("Invalid or oversized Chrome frame")
            payload = self.read(size)
            if opcode == 8:
                raise ProtocolError("Chrome closed its debugging connection")
            if opcode == 9:
                self.send_frame(payload, 10)
                continue
            if opcode == 10:
                continue
            if opcode not in (0, 1):
                raise ProtocolError("Unexpected Chrome frame type")
            fragments.append(payload)
            if first & 128:
                return json.loads(b"".join(fragments))

    def call(self, method, params=None):
        self.seq += 1
        self.send_frame(json.dumps({"id": self.seq, "method": method, "params": params or {}}).encode())
        while True:
            message = self.receive()
            if message.get("id") == self.seq:
                if "error" in message:
                    raise ProtocolError(str(message["error"]))
                return message.get("result", {})
            if "method" in message:
                self.on_event(message)


def record_error(event, errors):
    method, params = event.get("method"), event.get("params", {})
    if method == "Runtime.exceptionThrown":
        detail = params.get("exceptionDetails", {})
        errors.append(detail.get("exception", {}).get("description") or detail.get("text", "Uncaught exception"))
    elif method == "Runtime.consoleAPICalled" and params.get("type") in ("error", "assert"):
        errors.append("console." + params["type"] + ": " + " ".join(
            str(arg.get("value", arg.get("description", arg.get("type", "?"))))
            for arg in params.get("args", [])))
    elif method == "Network.loadingFailed" and params.get("type") in ("Script", "Document"):
        errors.append(f"{params['type']} load failed: {params.get('errorText', 'unknown error')}")
    elif method == "Network.loadingFailed" and params.get("errorText") == "net::ERR_FILE_NOT_FOUND":     # a local file; a font server that is down is no fault of the page
        errors.append(f"{params.get('type')} missing: a local file that the page asks for does not exist")


def probe_page(client, target, settle_ms):
    for domain in ("Page", "Runtime", "Network"):
        client.call(domain + ".enable")
    nav = client.call("Page.navigate", {"url": target})
    if nav.get("errorText"):
        return "navigation_failed", [nav["errorText"]]
    expression = "({url:location.href, ready:document.readyState, body:!!document.body, js:2+2===4})"
    while True:
        try:
            result = client.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        except ProtocolError as exc:
            if "context" not in str(exc).lower():
                raise
            time.sleep(0.05)
            continue
        if result.get("exceptionDetails"):
            return "javascript_error", ["Page readiness evaluation raised an exception"]
        state = result.get("result", {}).get("value", {})
        if state.get("url", "").startswith("chrome-error:"):
            return "navigation_failed", ["Chrome displayed an error document"]
        if state.get("url") == target and state.get("ready") == "complete":
            if not state.get("body") or not state.get("js"):
                return "load_failed", ["Target DOM or JavaScript readiness probe is missing"]
            break
        client.remaining()
        time.sleep(0.05)
    # The promise keeps CDP draining exception/console/resource events during observation.
    result = client.call("Runtime.evaluate", {
        "expression": f"new Promise(resolve => setTimeout(() => resolve({expression}), {settle_ms}))",
        "returnByValue": True, "awaitPromise": True,
    })
    state = result.get("result", {}).get("value", {})
    if result.get("exceptionDetails") or state != {"url": target, "ready": "complete", "body": True, "js": True}:
        return "load_failed", ["Target changed or JavaScript did not complete the observation probe"]
    return "passed", []


def check_page(page, chrome=None, timeout=35, settle_ms=6000):
    page = Path(page).resolve()
    result = {"page": str(page), "ok": False, "status": "missing_page", "errors": []}
    if not page.is_file():
        result["errors"] = [f"Page does not exist: {page}"]
        return result
    try:
        executable = chrome_executable(chrome)
    except FileNotFoundError as exc:
        result.update(status="browser_unavailable", errors=[str(exc)])
        return result
    deadline = time.monotonic() + timeout
    errors, process, client = [], None, None
    with tempfile.TemporaryDirectory(prefix="companion-chrome-") as profile, tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen([
                executable, "--headless=new", "--disable-gpu", "--no-first-run",
                "--no-default-browser-check", "--remote-debugging-port=0",
                f"--user-data-dir={profile}", "about:blank",
            ], stdout=log, stderr=log)
            port_file = Path(profile) / "DevToolsActivePort"
            targets = []
            while not targets:
                if process.poll() is not None:
                    result["status"] = "browser_launch_failed"
                    raise RuntimeError(f"Chrome exited before readiness (exit {process.returncode})")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Chrome did not expose a debugging target before the deadline")
                if port_file.exists():
                    try:
                        port = int(port_file.read_text().splitlines()[0])
                        # Ignore proxy environment variables for our own loopback browser.
                        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                        with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=min(remaining, 1)) as response:
                            targets = [t for t in json.load(response) if t.get("type") == "page"]
                    except (OSError, ValueError, IndexError, urllib.error.URLError):
                        pass
                if not targets:
                    time.sleep(0.05)
            client = DevTools(targets[0]["webSocketDebuggerUrl"], deadline,
                              lambda event: record_error(event, errors))
            status, probe_errors = probe_page(client, page.as_uri(), settle_ms)
            errors.extend(probe_errors)
            if process.poll() is not None:
                status = "browser_failed"
                errors.append(f"Chrome exited during the check (exit {process.returncode})")
            if status == "passed" and errors:
                status = "javascript_error"
            result.update(ok=status == "passed", status=status, errors=errors)
        except (TimeoutError, socket.timeout) as exc:
            result.update(status="timeout", errors=errors + [str(exc)])
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            status = result["status"] if result["status"] == "browser_launch_failed" else "browser_failed"
            result.update(status=status, errors=errors + [str(exc)])
        finally:
            if client:
                client.close()
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if not result["ok"]:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 2000))
                result["browser_log"] = log.read().decode(errors="replace")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path, help="Absolute path or path relative to repository root")
    parser.add_argument("--chrome", help="Chrome/Chromium executable (or CHROME_BIN)")
    parser.add_argument("--timeout", type=float, default=35)
    parser.add_argument("--settle-ms", type=int, default=6000)
    parser.add_argument("--json", action="store_true", help="Print structured result")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.settle_ms < 0:
        parser.error("--timeout must be positive and --settle-ms nonnegative")
    result = check_page(ROOT / args.page, args.chrome, args.timeout, args.settle_ms)
    if args.json:
        print(json.dumps(result))
    elif result["ok"]:
        print("no console errors")
    else:
        print(f"browser check failed [{result['status']}]: " + "; ".join(result["errors"]), file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
