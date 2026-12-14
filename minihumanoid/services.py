"""On-demand voice / camera services (12-07 user: they must not run from boot - CPU and memory - the page starts one when a
feature needs it, says "starting...", then "ready", and only then uses it).

Start / stop go through the root helper /usr/local/sbin/minihumanoid-svc (sudoers allows exactly that file, like
minihumanoid-wifi).  "ready" is not systemd's "active": the service's own HTTP port has to answer (the voice service needs a
few seconds to open the sound card, the camera service to load the detector).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request

HELPER = "/usr/local/sbin/minihumanoid-svc"
PROBE = {"voice": "http://127.0.0.1:8092/status", "vision": "http://127.0.0.1:8091/api/vision/state"}
_busy: dict[str, dict] = {}          # name -> {"action": start|stop, "t0": monotonic, "error": str}
_lock = threading.Lock()


def _helper(args, timeout=30) -> dict:
    if not shutil.which("sudo") or not os.path.exists(HELPER):
        return dict(ok=False, error=f"{HELPER} not installed (run install/install_voice.sh / install_vision.sh)")
    try:
        p = subprocess.run(["sudo", "-n", HELPER, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error=f"{HELPER} {' '.join(args)}: timed out")
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return dict(ok=False, error=(p.stderr or p.stdout).strip()[-300:] or f"exit {p.returncode}")


def _ready(name: str) -> bool:
    try:
        with urllib.request.urlopen(PROBE[name], timeout=0.6) as r:
            return r.status == 200
    except Exception:                       # noqa: BLE001 - not up (yet)
        return False


def status() -> dict:
    """{"voice": {"state": stopped|starting|ready|stopping|error, "active", "enabled", "error", "since_s"}, "vision": ...}"""
    h = _helper(["status"], timeout=5)
    out = {}
    for n in PROBE:
        s = h.get(n, {}) if h.get("ok") else {}
        ready = _ready(n)
        with _lock:
            b = dict(_busy.get(n) or {})
        st = "ready" if ready else ("stopped" if s.get("active") in ("inactive", "failed", "", None) else "starting")
        if b:
            age = time.monotonic() - b["t0"]
            if b.get("error"):
                st = "error"
            elif b["action"] == "start" and not ready:
                st = "starting" if age < 45 else "error"
            elif b["action"] == "stop" and (ready or s.get("active") == "active"):
                st = "stopping"
            if st in ("ready", "stopped") and not b.get("error"):
                with _lock:
                    _busy.pop(n, None)
            if st == "error" and not b.get("error"):
                b["error"] = "45 s and the service still does not answer - see journalctl -u minihumanoid-" + n
                with _lock:
                    if n in _busy:
                        _busy[n]["error"] = b["error"]
        out[n] = dict(state=st, active=s.get("active"), enabled=s.get("enabled"), error=b.get("error") or (None if h.get("ok") else h.get("error")),
                      since_s=round(time.monotonic() - b["t0"], 1) if b else None)
    return out


def _act(name: str, action: str, log=None):
    r = _helper([action, name])
    if log:
        log(f"service {name} {action}: {'ok' if r.get('ok') else r.get('error')}")
    if not r.get("ok"):
        with _lock:
            if name in _busy:
                _busy[name]["error"] = r.get("error") or f"{action} failed"


def request(name: str, action: str, log=None) -> dict:
    """start / stop in the background; the page polls status() for starting -> ready"""
    if name not in PROBE or action not in ("start", "stop"):
        return dict(ok=False, error="name voice|vision, action start|stop")
    with _lock:
        _busy[name] = dict(action=action, t0=time.monotonic(), error="")
    threading.Thread(target=_act, args=(name, action, log), daemon=True).start()
    return dict(ok=True, name=name, action=action)
