"""Which robot description the controller runs: 8-DoF legs (built 10-31) or 6-DoF legs (hip yaw + ankle roll, 11-01).

config/robots/<name>.json are the descriptions (deploy copies them); config/mini_humanoid_legs_robot.json is the ACTIVE
one that the service loads.

Automatic choice (``auto_select``, run by main() at every start and by POST /api/robot/detect): the servo ids of every
description are probed on the bus (3 tries each).  The largest description whose ids ALL answer wins.  Nothing is
switched when the answer is ambiguous - no servo answers (servo power still off), or only some of the extra joints of a
bigger robot answer (a loose cable on one new servo must not silently make it run the 8-joint program) - then the active
description stays and the web page shows which ids are missing.

``use_robot`` switches - only with torque off: it archives calib.json / poses.json / the active file into calib_history/,
stores the outgoing robot's calib.json + poses.json in config/per_robot/<name>/ and brings back the incoming robot's
copies from there.  A robot never used on this board before keeps the live calib.json (the eight shared servos keep
their ids and signs; zeros are re-recorded after a rebuild anyway, new joints show 未标定) and starts without saved poses.
The service restarts itself to load the new description.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

ACTIVE = "mini_humanoid_legs_robot.json"


def _joints(path: Path) -> list[str]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return [j["name"] for j in d["joints"]]
    except Exception:                       # noqa: BLE001
        return []


def describe(name: str, joints: list[str]) -> str:
    n = len(joints)
    return f"{n} 关节" + ("（髋偏航+踝滚转，6 自由度腿）" if any("hip_yaw" in j for j in joints) else "（4 自由度腿）")


def list_robots(cfg_dir: str | Path, active: str | Path | None = None) -> dict:
    d = Path(cfg_dir)
    active = Path(active) if active else d / ACTIVE
    act = _joints(active)
    out = []
    for p in sorted((d / "robots").glob("*.json")):
        j = _joints(p)
        out.append(dict(name=p.stem, joints=len(j), label=describe(p.stem, j), active=bool(j) and j == act))
    return dict(robots=out, active_joints=len(act), active_label=describe("", act), active_file=str(active))


STASH = "per_robot"
PER_ROBOT_FILES = ("calib.json", "poses.json")
LAST_DETECT: dict = {}                   # result of the latest auto_select (shown on the web page)


def active_name(cfg_dir: str | Path, active: str | Path | None = None) -> str | None:
    d = Path(cfg_dir)
    act = _joints(Path(active) if active else d / ACTIVE)
    for p in sorted((d / "robots").glob("*.json")):
        if act and _joints(p) == act:
            return p.stem
    return None


def robot_ids(cfg_dir: str | Path, name: str, active: str | Path | None = None) -> dict[str, int]:
    """joint -> servo id of a description, with the servo_id overrides of the calibration that robot would run with."""
    d = Path(cfg_dir)
    desc = json.loads((d / "robots" / f"{name}.json").read_text(encoding="utf-8"))
    ids = {j["name"]: int(j["servo_id"]) for j in desc["joints"]}
    cal = d / STASH / name / "calib.json"
    if name == active_name(d, active) or not cal.exists():
        cal = d / "calib.json"
    try:
        for jn, c in (json.loads(cal.read_text(encoding="utf-8")).get("joints") or {}).items():
            if jn in ids and "servo_id" in c:
                ids[jn] = int(c["servo_id"])
    except (OSError, ValueError):
        pass
    return ids


def decide(robots: dict[str, set[int]], answering: set[int]) -> dict:
    """Pick the description for the servos that answer.  choice None = ambiguous: keep the active one."""
    A = set(answering)
    order = sorted(robots, key=lambda n: (-len(robots[n]), n))
    if not A:
        return dict(choice=None, reason="总线上没有舵机应答（舵机电源没开 / 总线没插？）")
    full = [n for n in order if robots[n] <= A]
    if not full:
        miss = {n: sorted(robots[n] - A) for n in order}
        return dict(choice=None, missing=miss,
                    reason="没有一个机型的舵机全部应答：" + "；".join(f"{n} 缺 {m}" for n, m in miss.items()))
    best = full[0]
    for n in order:
        extra = robots[n] - robots[best]
        if len(robots[n]) > len(robots[best]) and extra & A:
            return dict(choice=None, missing={n: sorted(robots[n] - A)},
                        reason=f"{n} 的新关节只应答了 {sorted(extra & A)}，缺 {sorted(robots[n] - A)}：查这几只的线，接好之前不切机型")
    return dict(choice=best, reason=f"{best} 的 {len(robots[best])} 只舵机全部应答")


def probe_ids(bus, ids, tries: int = 3) -> set[int]:
    found: set[int] = set()
    for _ in range(tries):
        left = sorted(set(ids) - found)
        if not left:
            break
        found |= {f["id"] for f in bus.scan(left)}
    return found


def auto_select(cfg_dir: str | Path, bus, active: str | Path | None = None, log=print) -> dict:
    """Probe the bus and switch the active description when the answer is unambiguous.  r["switched"] -> restart."""
    d = Path(cfg_dir)
    cur = active_name(d, active)
    names = [p.stem for p in sorted((d / "robots").glob("*.json"))]
    robots = {n: set(robot_ids(d, n, active).values()) for n in names}
    A = probe_ids(bus, set().union(*robots.values())) if robots else set()
    r = decide(robots, A) if robots else dict(choice=None, reason="板上没有 config/robots/*.json")
    r.update(answering=sorted(A), active_before=cur, switched=False, time=time.strftime("%H:%M:%S"))
    if r["choice"] and r["choice"] != cur:
        use_robot(d, r["choice"], active, log=log)
        r["switched"] = True
        log(f"auto-detect: {r['reason']} -> switched {cur} -> {r['choice']}")
    else:
        log(f"auto-detect: {r['reason']} -> keeping {cur}")
    r["active"] = r["choice"] if r["switched"] else cur
    LAST_DETECT.clear()
    LAST_DETECT.update(r)
    return r


def startup_detect(cfg_dir: str | Path, port: str, active: str | Path | None = None, log=print, bus_factory=None) -> dict:
    """main(): open the bus just for the probe (the backend opens it again afterwards); never fails the start."""
    try:
        if bus_factory is None:
            from .feetech import FeetechBus as bus_factory
        bus = bus_factory(port)
    except Exception as e:                   # noqa: BLE001 - no adapter: the backend reports it properly
        r = dict(choice=None, switched=False, reason=f"总线打不开：{type(e).__name__}: {e}", answering=[], time=time.strftime("%H:%M:%S"))
        LAST_DETECT.clear()
        LAST_DETECT.update(r)
        log("auto-detect skipped: " + r["reason"])
        return r
    try:
        return auto_select(cfg_dir, bus, active, log=log)
    finally:
        bus.close()


def use_robot(cfg_dir: str | Path, name: str, active: str | Path | None = None, log=print) -> dict:
    d = Path(cfg_dir)
    src = d / "robots" / f"{name}.json"
    if not src.exists():
        raise FileNotFoundError(f"no robot description {src}")
    active = Path(active) if active else d / ACTIVE
    cur = active_name(d, active)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    hist = d / "calib_history"
    hist.mkdir(exist_ok=True)
    base, k = stamp, 1
    while any(hist.glob(f"before_use_{name}_{stamp}_*")):    # two switches within a second must not overwrite an archive
        k += 1
        stamp = f"{base}_{k}"
    for fn in ("calib.json", "poses.json", ACTIVE):
        p = d / fn
        if p.exists():
            shutil.copyfile(p, hist / f"before_use_{name}_{stamp}_{fn}")
    if cur and cur != name:                  # keep the outgoing robot's calibration + poses for switching back
        out = d / STASH / cur
        out.mkdir(parents=True, exist_ok=True)
        for fn in PER_ROBOT_FILES:
            if (d / fn).exists():
                shutil.copyfile(d / fn, out / fn)
            elif (out / fn).exists():
                (out / fn).unlink()
    shutil.copyfile(src, active)
    restored = []
    if cur != name:
        back = d / STASH / name
        for fn in PER_ROBOT_FILES:
            if (back / fn).exists():
                shutil.copyfile(back / fn, d / fn)
                restored.append(fn)
            elif fn == "poses.json" and (d / fn).exists():
                (d / fn).unlink()
                log("saved stand/crouch poses removed (other leg geometry); archived in calib_history/")
    if restored:
        log(f"restored {name}'s own {', '.join(restored)} from {STASH}/{name}/")
    log(f"active robot -> {name} ({len(_joints(active))} joints); previous files archived in calib_history/ as before_use_{name}_{stamp}_*")
    return dict(active=name, joints=len(_joints(active)), archived=stamp, restored=restored, previous=cur)
