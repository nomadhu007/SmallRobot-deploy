"""Network setup from the control page (12-02): a robot fresh out of the box knows no Wi-Fi, so at boot it opens a
hotspot (install/minihumanoid-wifi boot); a phone joins it, opens http://10.42.0.1:8090, picks the home Wi-Fi here and
types its password.  The robot then leaves the hotspot and joins that network (saved, auto-connect at every boot); if it
cannot, the hotspot comes back and the page shows why.

Everything runs through the root helper /usr/local/sbin/minihumanoid-wifi (sudoers allows exactly that file, no
password), always as an argument list - never through a shell.  Connecting is started in the background: the phone loses
the hotspot the moment the robot leaves it, so the HTTP reply has to go out first.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading

HELPER = "/usr/local/sbin/minihumanoid-wifi"


def _run(args, timeout=30):
    if not shutil.which("sudo") or not os.path.exists(HELPER):
        return dict(ok=False, error="network setup not installed on this board (install/install.sh on a NetworkManager board)")
    try:
        p = subprocess.run(["sudo", "-n", HELPER, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error=f"{args[0]}: no answer within {timeout} s")
    line = (p.stdout or "").strip().splitlines()
    try:
        return json.loads(line[-1]) if line else dict(ok=False, error=(p.stderr or "no output").strip()[:300])
    except ValueError:
        return dict(ok=False, error=(p.stdout + p.stderr).strip()[:300])


def check_ssid(ssid: str, password: str) -> str | None:
    """Reason the pair is refused, or None (same limits as the helper: WPA-PSK)."""
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode("utf-8")) <= 32:
        return "Wi-Fi name must be 1..32 bytes"
    if not isinstance(password, str) or (password and not 8 <= len(password) <= 63):
        return "password must be 8..63 characters (or empty for an open network)"
    if any(c in ssid + password for c in "\x00\n\r"):
        return "control characters are not allowed"
    return None


def status() -> dict:
    return _run(["status"], timeout=10)


def scan() -> dict:
    return _run(["scan"], timeout=30)


def hotspot(on: bool) -> dict:
    return _run(["hotspot-on" if on else "hotspot-off"], timeout=40)


def connect(ssid: str, password: str = "", log=print) -> dict:
    why = check_ssid(ssid, password)
    if why:
        return dict(ok=False, error=why)

    def work():
        r = _run(["connect", ssid] + ([password] if password else []), timeout=90)
        log(f"wifi connect {ssid!r}: {'ok' if r.get('ok') else r.get('error')}")

    threading.Thread(target=work, daemon=True, name="wifi-connect").start()
    return dict(ok=True, started=True, ssid=ssid,
                note="the robot leaves the hotspot now; if it joins, reconnect the phone to that Wi-Fi and open http://<hostname>.local:8090")
