"""Switchable RL walking models on the board (11-07, user: "show the model list in the page so I can switch and test;
only models proven on the robot or waiting to be proven").

config/policies/models.json  [{"file": "<name>.npz", "label": "...", "status": "verified" | "pending", "note": "...",
                               "servo_acc": 70}]
config/policies/<name>.npz   the exported policies (rl/export_policy.py)

Only "verified" (walked on the real robot without falling) and "pending" (passed the sim acceptance, not yet tried on the
robot) entries are listed; anything else is dropped.

servo_acc (11-28, user): the leg servo acceleration (REG 85) the model was trained / tested well at.  Switching to the model
and booting with it set the servos to it first (Controller.apply_servo_acc); an entry without it leaves the servos as they
are.  A switch whose acceleration cannot be set is refused and the old model stays.

slew_dps (12-03, user: "open the board limit to 180, evaluate in sim first, then 254"): the joint target speed limit the model
was trained at (training MINI_SLEW_DPS).  Switching to / booting with the model sets Controller.set_speed_limit to it; an entry
WITHOUT slew_dps gets the board's own value from config/limits.json back (every model before 12-03 was trained at 90), so a
180 deg/s model never leaves the board at 180 for the next one.  config/limits.json itself is not changed.  Switching loads the file into a new PolicyRunner, swaps it into the
controller, and copies it over config/policy.npz so a restart keeps the choice.  Refused while the policy is driving the
joints (mode "policy") - switch from off / hold / stand / crouch.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

STATUSES = ("verified", "pending")
MANIFEST = "models.json"


def _dir(cfg_dir: Path) -> Path:
    return Path(cfg_dir) / "policies"


def load_manifest(cfg_dir: Path) -> list[dict]:
    p = _dir(cfg_dir) / MANIFEST
    if not p.exists():
        return []
    try:
        entries = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict) or e.get("status") not in STATUSES or not e.get("file"):
            continue
        f = _dir(cfg_dir) / Path(str(e["file"])).name          # no path tricks: files live in config/policies only
        if f.exists():
            acc = e.get("servo_acc")
            acc = int(acc) if isinstance(acc, (int, float)) and not isinstance(acc, bool) else None
            slew = e.get("slew_dps")
            slew = float(slew) if isinstance(slew, (int, float)) and not isinstance(slew, bool) else None
            out.append(dict(file=f.name, label=str(e.get("label") or f.stem), status=e["status"], note=str(e.get("note", "")),
                            servo_acc=acc, slew_dps=slew))
    return out


def board_slew_dps(cfg_dir: Path) -> float | None:
    """the board's own joint speed limit (config/limits.json, written by POST /api/limits), deg/s; None = no file"""
    import math
    p = Path(cfg_dir) / "limits.json"
    try:
        return round(math.degrees(float(json.loads(p.read_text(encoding="utf-8"))["max_joint_speed_radps"])), 3)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def apply_slew(ctl, cfg_dir: Path, slew_dps: float | None, why: str = "") -> float | None:
    """set the model's joint speed limit (slew_dps), or the board's own value when the model has none; returns deg/s set"""
    import math
    target = slew_dps if slew_dps is not None else board_slew_dps(cfg_dir)
    if target is None:
        return None
    cur = math.degrees(ctl.lim.max_joint_speed_radps)
    if abs(cur - target) > 0.05:
        ctl.set_speed_limit(math.radians(target))             # raises on an out-of-range value -> the caller refuses the switch
        ctl.log.event(f"joint speed limit {target:.0f} deg/s {why}" + ("" if slew_dps is not None else " (board limits.json: model has no slew_dps)"))
    return target


def current_id(policy) -> dict | None:
    if policy is None:
        return None
    m = policy.net.meta
    return dict(experiment=m.get("experiment"), run=m.get("run"), iteration=m.get("iteration"), source=m.get("source_file"))


def _same(entry_meta: dict, cur: dict | None) -> bool:
    return bool(cur) and all(entry_meta.get(k) == cur.get(k) for k in ("experiment", "run", "iteration"))


def tested_tag(t: dict) -> str:
    """the label tag of a model that has walked on the real robot, e.g. 【已测 3 轮·失败 2·最长不倒 31 s】"""
    tag = f"【已测 {t['n']} 轮·失败 {t['falls']}"
    if t.get("best_s"):
        tag += f"·最长不倒 {t['best_s']:.0f} s"
    return tag + "】"


def listing(cfg_dir: Path, policy, tests: dict | None = None) -> dict:
    """tests (12-10, user: "a tested model must mark itself as tested"): trials.model_tests() - a model with real-robot
    walks gets `tested` and its label's 【未测】 replaced by the count (a label without 【未测】 gets the count in front)."""
    from .policy import PolicyNet
    cur = current_id(policy)
    models = []
    for e in load_manifest(cfg_dir):
        try:
            meta = PolicyNet.load(_dir(cfg_dir) / e["file"]).meta
            e.update(experiment=meta.get("experiment"), run=meta.get("run"), iteration=meta.get("iteration"),
                     active=_same(meta, cur))
        except Exception as ex:                                  # noqa: BLE001
            e.update(error=f"{type(ex).__name__}: {ex}", active=False)
        t = (tests or {}).get(e["file"])
        if t and t.get("n"):
            e["tested"] = t
            tag = tested_tag(t)
            import re                                # the hand-written 【未测】 / 【已测·失败】 tag gives way to the counted one
            e["label"], k = re.subn(r"【(?:未测|已测)[^】]*】", tag, e["label"], count=1)
            if not k:
                e["label"] = f"{tag}{e['label']}"
        models.append(e)
    return dict(models=models, current=cur)


def select(ctl, cfg, cfg_dir: Path, file: str) -> dict:
    from .policy import PolicyNet, PolicyRunner
    names = {e["file"] for e in load_manifest(cfg_dir)}
    file = Path(str(file)).name
    if file not in names:
        raise ValueError(f"{file} 不在板上的模型清单里（只能选 ✅/🕒 的模型）")
    if ctl.mode == "policy":
        raise RuntimeError("正在 RL 行走，不能切换模型：先点「站立」（或卸力），再点「切换」")
    src = _dir(cfg_dir) / file
    runner = PolicyRunner(PolicyNet.load(src), cfg)            # validates (refuses sim-only / wrong layout) before swapping
    ent = next(e for e in load_manifest(cfg_dir) if e["file"] == file)
    acc = ent["servo_acc"]
    if acc is not None and acc != getattr(ctl, "servo_acc", None):
        ctl.apply_servo_acc(acc, why=f"for {file}")          # raises -> switch refused, the old model stays
    slew = apply_slew(ctl, cfg_dir, ent.get("slew_dps"), why=f"for {file}")
    ctl.policy = runner
    tmp = Path(cfg_dir) / "policy.npz.tmp"
    shutil.copyfile(src, tmp)
    tmp.replace(Path(cfg_dir) / "policy.npz")
    js = src.with_suffix(".json")
    if js.exists():
        shutil.copyfile(js, Path(cfg_dir) / "policy.json")
    ctl.log.event(f"model switched -> {file} ({runner.net.describe()}) servo acc {getattr(ctl, 'servo_acc', None)}")
    return dict(ok=True, file=file, current=current_id(runner), servo_acc=getattr(ctl, "servo_acc", None), slew_dps=slew)


def apply_for_current(ctl, cfg_dir: Path) -> dict | None:
    """At boot, before the control loop starts: the model in config/policy.npz is found in the manifest (same run and
    iteration) and the leg servos get its servo_acc.  Not in the manifest / no servo_acc: nothing changes (logged)."""
    from .policy import PolicyNet
    cur = current_id(ctl.policy)
    if cur is None:
        return None
    for e in load_manifest(cfg_dir):
        try:
            meta = PolicyNet.load(_dir(cfg_dir) / e["file"]).meta
        except Exception:                                        # noqa: BLE001
            continue
        if _same(meta, cur):
            apply_slew(ctl, cfg_dir, e.get("slew_dps"), why=f"for the boot model {e['file']}")
            if e["servo_acc"] is None:
                break
            if e["servo_acc"] == getattr(ctl, "servo_acc", None):
                ctl.log.event(f"servo acc {e['servo_acc']} already set for the boot model {e['file']}")
                return dict(ok=True, value=e["servo_acc"], written=[])
            return ctl.apply_servo_acc(e["servo_acc"], why=f"for the boot model {e['file']}")
    ctl.log.event(f"servo acc unchanged ({getattr(ctl, 'servo_acc', None)}): boot model {cur.get('run')} it{cur.get('iteration')} has no servo_acc in the manifest")
    return None
