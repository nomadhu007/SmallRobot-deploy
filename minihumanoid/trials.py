"""Real-robot test records for the web console (11-08, user: "where can I see my earlier tests - did it fall, how many
seconds did it walk, how much did it turn").

One record = one stay in RL mode ("policy"), rebuilt from the controller's own logs, so manual tests from the page and
scripted ones (tools/strap_test.py) both show up, including the ones made before this module existed:
  run_*.csv  per-tick rows: t (s since service start), mode, vx/turn (normalised command), imu lean/yaw/gyro
  run_*.log  events with wall-clock time: "mode X -> policy", "policy live: <npz> (cmd ranges {...})", "FAULT ..."
The k-th "-> policy" event belongs to the k-th policy stretch of the CSV (both are written by the same RunLog).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import math
import re
from pathlib import Path

FALL_TILT_DEG = 35.0          # lean protection cuts torque at ~45 deg; any stretch reaching 35 deg went over
WALK_EPS = 0.01               # |normalised command| above this = being commanded to move


def _events(log_path: Path) -> list[tuple[str, str]]:
    out = []
    try:
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"(\d\d:\d\d:\d\d) (.*)", line)
            if m:
                out.append((m.group(1), m.group(2)))
    except OSError:
        pass
    return out


def _policy_entries(events: list[tuple[str, str]]) -> list[dict]:
    """one dict per '-> policy' event: wall time, model file, vx/turn range, fault text seen before leaving policy"""
    entries, cur, model, ranges = [], None, None, None
    for hhmmss, msg in events:
        m = re.match(r"policy live: (\S+\.npz) \(cmd ranges (\{[^}]*\})", msg)
        if m:
            model = m.group(1)
            mm = re.search(r"\[model (\S+) it(\d+)\]", msg)
            if mm and mm.group(1) != "None":           # policy.npz after a boot: name it by run + iteration
                model = f"{mm.group(1)}_it{mm.group(2)}.npz" if model == "policy.npz" else model
            try:
                ranges = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                ranges = None
            if cur is not None:
                cur["model"], cur["ranges"] = model, ranges
            continue
        m = re.match(r"model switched -> (\S+\.npz)", msg)
        if m:
            model = m.group(1)
            continue
        m = re.match(r"mode (\S+) -> (\S+)", msg)
        if m:
            if m.group(2) == "policy":
                cur = dict(time=hhmmss, model=model, ranges=ranges, fault="", end_time=None, end_mode=None)
                entries.append(cur)
            elif cur is not None and m.group(1) == "policy":
                cur["end_time"], cur["end_mode"] = hhmmss, m.group(2)
                cur = None
            continue
        if cur is not None and ("FAULT" in msg or msg.startswith("fault") or "fall:" in msg) and "cleared" not in msg:
            cur["fault"] = cur["fault"] or msg[:120]
    return entries


_KEEP = ("t", "vx", "turn", "imu_lean_x", "imu_lean_y", "imu_yaw", "imu_gx", "imu_gy")


def _stretches(csv_path: Path) -> list[list[dict]]:
    """rows of each policy stretch, only the columns used.  A run CSV has ~180 columns and reaches 60 MB: non-policy lines
    are skipped after reading the mode field only (11-08: DictReader over the newest 12 files took > 20 s on the board)."""
    out, cur = [], None
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        head = f.readline().rstrip(chr(13) + chr(10)).split(",")
        idx = {k: head.index(k) for k in _KEEP if k in head}
        for line in f:
            parts = line.split(",", 2)
            if len(parts) < 3:
                continue
            if parts[1] == "policy":
                if cur is None:
                    cur = []
                    out.append(cur)
                fs = line.rstrip(chr(13) + chr(10)).split(",")
                cur.append({k: fs[i] for k, i in idx.items() if i < len(fs)})
            else:
                if cur is not None:
                    cur.append({"_next_mode": parts[1]})
                cur = None
    return out


def _num(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _summarise(rows: list[dict], entry: dict | None) -> dict:
    nxt = rows[-1].get("_next_mode") if rows and "_next_mode" in rows[-1] else None
    rows = [r for r in rows if "_next_mode" not in r]
    t = [_num(r, "t") for r in rows]
    tilt = [math.hypot(_num(r, "imu_lean_x"), _num(r, "imu_lean_y")) for r in rows]
    walk_s, gyro_sq, n_g, vmax, tmax = 0.0, 0.0, 0, 0.0, 0.0
    yaw_prev, yaw_turn, started = None, 0.0, False
    for i, r in enumerate(rows):
        vx, turn = _num(r, "vx"), _num(r, "turn")
        moving = abs(vx) > WALK_EPS or abs(turn) > WALK_EPS
        yaw = _num(r, "imu_yaw")
        if moving:
            started = True
            if i > 0:
                walk_s += max(0.0, min(0.2, t[i] - t[i - 1]))
            gx, gy = _num(r, "imu_gx"), _num(r, "imu_gy")
            if not (math.isnan(gx) or math.isnan(gy)):
                gyro_sq += gx * gx + gy * gy
                n_g += 1
            vmax = max(vmax, abs(vx))
            tmax = max(tmax, abs(turn))
        if started and not math.isnan(yaw):      # heading change from the first commanded tick to the end of the stretch
            if yaw_prev is not None:
                d = (yaw - yaw_prev + 180.0) % 360.0 - 180.0
                yaw_turn += d
            yaw_prev = yaw
    max_tilt = max(tilt) if tilt else 0.0
    fault = (entry or {}).get("fault", "")
    fell = max_tilt >= FALL_TILT_DEG or "fall" in fault
    ranges = (entry or {}).get("ranges") or {}
    vx_hi = (ranges.get("vx") or [0, 0])[1] or 0.0
    # the CSV decides: a stretch with no row after it ended inside RL mode (still running, or the power went)
    end = "摔倒" if fell else ("进行中" if nxt is None else {"stand": "正常停下", "off": "卸力"}.get(nxt, nxt))
    if "lean" in fault and not fell:
        end = "倾斜保护"
    return dict(
        time=(entry or {}).get("time", ""), model=(entry or {}).get("model") or "?",
        policy_s=round(t[-1] - t[0], 1) if len(t) > 1 else 0.0, walk_s=round(walk_s, 1),
        vx_mps=round(vmax * vx_hi, 2) if vx_hi else None, vx_norm=round(vmax, 2), turn_norm=round(tmax, 2),
        yaw_deg=round(yaw_turn, 1), gyro_rms=round(math.sqrt(gyro_sq / n_g), 1) if n_g else None,
        max_tilt=round(max_tilt, 1), fell=fell, end=end, fault=fault,
    )


CACHE_NAME = ".trials_cache.json"
CACHE_VERSION = 3                # bump when a record field changes meaning (2: end decided by the CSV, 11-08)
LIVE_REFRESH_S = 30.0          # the file being written changes every tick: re-parse it at most this often


def _key(csv_path: Path):
    log_path = csv_path.with_suffix(".log")
    st = csv_path.stat()
    return [st.st_size, st.st_mtime_ns, log_path.stat().st_size if log_path.exists() else 0, CACHE_VERSION]


def _records_for(csv_path: Path) -> list[dict]:
    log_path = csv_path.with_suffix(".log")
    entries = _policy_entries(_events(log_path))
    stretches = _stretches(csv_path)
    # the event log is opened in APPEND mode and, after a power cut, the RTC restarts at 2000-01-01 08:00 so a new boot can
    # reuse an old name (11-08: run_20000101_080023.log held 11-07 events too); the CSV is the newest boot only -> align the
    # LAST len(stretches) '-> policy' events with the CSV stretches
    entries = entries[-len(stretches):] if stretches else []
    entries = [None] * (len(stretches) - len(entries)) + entries
    recs = []
    for k, rows in enumerate(stretches):
        rec = _summarise(rows, entries[k])
        rec["log"] = csv_path.name
        recs.append(rec)
    return recs


def _files(log_dir: Path, max_files: int):
    return sorted(log_dir.glob("run_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)[:max_files]


def _load_cache(log_dir: Path) -> dict:
    try:
        return json.loads((log_dir / CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def refresh(log_dir, max_files: int = 12) -> dict:
    """parse every file whose size/mtime changed and store the records next to the logs.  Runs in a separate, niced
    process (python -m minihumanoid.trials refresh <log_dir>): parsing in the HTTP thread would hold the GIL against
    the 50 Hz control loop while the robot walks."""
    d = Path(log_dir)
    cache = _load_cache(d)
    fresh = {}
    for p in _files(d, max_files):
        try:
            key = _key(p)
        except OSError:
            continue
        hit = cache.get(p.name)
        if hit and hit.get("key") == key:
            fresh[p.name] = hit
            continue
        fresh[p.name] = dict(key=key, recs=_records_for(p), parsed_at=time.time())
    tmp = d / (CACHE_NAME + ".tmp")
    tmp.write_text(json.dumps(fresh, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, d / CACHE_NAME)
    return fresh


_refresher = None


def _start_refresh(log_dir: Path, max_files: int):
    global _refresher
    if _refresher is not None and _refresher.poll() is None:
        return True
    pkg_parent = str(Path(__file__).resolve().parents[1])
    cmd = [sys.executable, "-m", "minihumanoid.trials", "refresh", str(log_dir), str(max_files)]
    if os.name == "posix":
        cmd = ["nice", "-n", "19"] + cmd
    try:
        _refresher = subprocess.Popen(cmd, cwd=pkg_parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


MARKS_NAME = "trials_marks.json"


def load_marks(log_dir) -> dict:
    try:
        return json.loads((Path(log_dir) / MARKS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def set_mark(log_dir, rec_id: str, verdict) -> dict:
    """verdict 'ok' / 'fail' overrides the automatic result of one record, None clears it.  Kept next to the logs."""
    if verdict not in ("ok", "fail", None):
        raise ValueError(f"verdict must be ok / fail / null, got {verdict!r}")
    if not re.match(r"run_[\w.-]+\.csv@\d\d:\d\d:\d\d$", str(rec_id)):
        raise ValueError(f"bad record id {rec_id!r}")
    d = Path(log_dir)
    marks = load_marks(d)
    if verdict is None:
        marks.pop(rec_id, None)
    else:
        marks[rec_id] = verdict
    tmp = d / (MARKS_NAME + ".tmp")
    tmp.write_text(json.dumps(marks, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, d / MARKS_NAME)
    return dict(ok=True, id=rec_id, verdict=verdict)


def listing(log_dir, cfg_dir=None, max_files: int = 12, min_walk_s: float = 0.5, background: bool = False) -> dict:
    """newest first.  Stretches that never moved (policy entered, no command) are dropped unless they fell.
    background=True (the web server): never parse here - answer from the cache and start a niced refresher process
    when a file changed (the live one at most every LIVE_REFRESH_S)."""
    d = Path(log_dir)
    files = _files(d, max_files)
    if background:
        cache = _load_cache(d)
        stale = False
        for p in files:
            hit = cache.get(p.name)
            try:
                key = _key(p)
            except OSError:
                continue
            if not hit or (hit.get("key") != key and time.time() - hit.get("parsed_at", 0) > LIVE_REFRESH_S):
                stale = True
        updating = _start_refresh(d, max_files) if stale else (_refresher is not None and _refresher.poll() is None)
    else:
        cache, updating = refresh(d, max_files), False
    labels = {}
    if cfg_dir is not None:
        try:
            for e in json.loads((Path(cfg_dir) / "policies" / "models.json").read_text(encoding="utf-8")):
                labels[e["file"]] = e.get("label", e["file"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    marks = load_marks(d)
    out = []
    for i, p in enumerate(files):
        recs = [r for r in (cache.get(p.name) or {}).get("recs", []) if r["walk_s"] >= min_walk_s or r["fell"]]
        try:                                       # the event log only has HH:MM:SS; the file's last write gives the day
            day = time.strftime("%m-%d", time.localtime(p.stat().st_mtime))
        except OSError:
            day = ""
        recs = [dict(r, date=day) for r in recs]
        if i > 0:                                  # an older file whose last stretch never left policy: the log was cut off
            # the log of an older boot ends inside RL mode = the power went (user 11-08: "断电一般就是失败")
            recs = [dict(r, end="断电（算失败）", fell=True, power_cut=True) if r["end"] == "进行中" else r for r in recs]
        for r in reversed(recs):
            r = dict(r)
            r["id"] = f"{p.name}@{r.get('time', '')}"
            v = marks.get(r["id"])
            if v in ("ok", "fail"):                  # the people at the robot decide (11-08: a cable pulled out is not a fall)
                r["auto_end"], r["auto_fell"] = r["end"], r["fell"]
                r["marked"] = v
                r["fell"] = v == "fail"
            m = re.search(r"_(X\d+_[ld]|SOUP_\d+|[A-Z]\d_\w+?)_it(\d+)\.npz$", r["model"])
            lab = labels.get(r["model"]) or next((v for k, v in labels.items() if k.endswith("_" + r["model"])), None)
            r["label"] = lab or (f"{m.group(1)} {m.group(2)}" if m else
                                 ("开机默认模型（当时没记型号）" if r["model"] == "policy.npz" else r["model"].replace(".npz", "")))
            out.append(r)
    return dict(ok=True, trials=out, files=[p.name for p in files], updating=bool(updating),
                cached=sum(1 for p in files if p.name in cache))


TESTED_NAME = "trials_tested.json"


def model_tests(log_dir, cfg_dir=None, max_files: int = 12) -> dict:
    """{model file: dict(n, falls, best_s, last)} - every real-robot walk of each model (12-10, user: "a model I have tested
    must get marked as tested by itself").  Built from the test records (so the people's ok / fail marks count) and kept
    in logs/trials_tested.json, because the records only cover the newest log files: a model tested last week stays tested.
    A stretch still running is not counted until it ends."""
    d = Path(log_dir)
    try:
        seen = json.loads((d / TESTED_NAME).read_text(encoding="utf-8"))
        seen = seen if isinstance(seen, dict) else {}
    except (OSError, ValueError):
        seen = {}
    before = json.dumps(seen, sort_keys=True)
    for r in listing(d, cfg_dir, max_files, background=True)["trials"]:
        if r.get("end") == "进行中" or not str(r.get("model", "")).endswith(".npz") or r["model"] == "policy.npz":
            continue
        # failed = fell, or tipped past the 20 deg lean alarm (the robot was caught / stopped before lying down:
        # 12-10 Q97_c it400 rolled to 30 deg and the automatic result said "no fall").  A person's ok / fail mark wins.
        bad = bool(r["fell"]) if r.get("marked") else bool(r["fell"]) or float(r.get("max_tilt") or 0.0) >= 20.0
        seen[r["id"]] = dict(model=r["model"], walk_s=r["walk_s"], fell=bad, date=r.get("date", ""))
    if json.dumps(seen, sort_keys=True) != before:
        try:
            tmp = d / (TESTED_NAME + ".tmp")
            tmp.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, d / TESTED_NAME)
        except OSError:
            pass
    out = {}
    for rid in sorted(seen, key=lambda k: (seen[k].get("date", ""), k)):
        r = seen[rid]
        o = out.setdefault(r["model"], dict(n=0, falls=0, best_s=0.0, last=""))
        o["n"] += 1
        o["falls"] += int(r["fell"])
        if not r["fell"]:
            o["best_s"] = max(o["best_s"], float(r["walk_s"]))
        o["last"] = r.get("date", "") or o["last"]
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "refresh":
        refresh(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
