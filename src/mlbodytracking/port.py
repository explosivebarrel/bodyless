"""Port takeover: make server restarts painless.

Startup sequence (docs/00 decision: restarts must never require manual
process cleanup):
1. Try binding the configured port.
2. If busy, find the owning PID(s) and kill only processes whose command line
   matches our own app name (stale instances of ourselves). Other apps are
   never touched.
3. If the port is still busy (foreign app), fall through to alternative ports
   and log the new URL loudly.
"""

import logging
import socket
import subprocess

log = logging.getLogger(__name__)


def _can_bind(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _port_pids(port: int) -> list[int]:
    """PIDs holding TCP connections on `port` (netstat -ano parse)."""
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True,
                             text=True, timeout=20).stdout
    except Exception:
        return []
    pids = set()
    for line in out.splitlines():
        if f":{port}" in line and ("LISTENING" in line or "ESTABLISHED" in line):
            parts = line.split()
            if len(parts) >= 5 and parts[-1].isdigit() and int(parts[-1]) != 0:
                pids.add(int(parts[-1]))
    return sorted(pids)


def _cmdline(pid: int) -> str:
    try:
        out = subprocess.run(
            ["powershell", "-Command",
             f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}')"
             ".CommandLine"],
            capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except Exception:
        return ""


def ensure_port_available(host: str, port: int, match: str = "mlbodytracking",
                          extra_attempts: int = 10) -> tuple[int, str]:
    """Guarantee a bindable port, killing only our own stale instances.
    Returns (port, human-readable action)."""
    if _can_bind(host, port):
        return port, "port free"

    killed = 0
    for pid in _port_pids(port):
        cmdline = _cmdline(pid)
        if match in cmdline:
            log.warning("port %s busy with stale %s instance (PID %s) — taking over",
                        port, match, pid)
            subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                           capture_output=True)
            killed += 1
        else:
            log.warning("port %s held by unrelated PID %s: %s",
                        port, pid, cmdline[:80])
    if killed and _can_bind(host, port):
        return port, f"took over port {port} (closed {killed} stale instance(s))"

    for alt in range(port + 1, port + 1 + extra_attempts):
        if _can_bind(host, alt):
            return alt, (f"port {port} busy with a foreign app — "
                         f"UI moved to port {alt}")
    raise RuntimeError(f"no free port in {port}..{port + extra_attempts}")
