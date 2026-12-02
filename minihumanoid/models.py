"""Switchable RL walking models on the board (11-07, user: "show the model list in the page so I can switch and test;
only models proven on the robot or waiting to be proven").

config/policies/models.json  [{"file": "<name>.npz", "label": "...", "status": "verified" | "pending", "note": "...",
                               "servo_acc": 70}]
config/policies/<name>.npz   the exported policies (rl/export_policy.py)

Only "verified" (walked on the real robot without falling) and "pending" (passed the sim acceptance, not yet tried on the
robot) entries are listed; anything else is dropped.

servo_acc (11-28, user): the leg servo acceleration (REG 85) the model was trained / tested well at.  Switching to the model
and booting with it set the servos to it first (Controller.apply_servo_acc); an entry without it leaves the servos as they
are.  A switch whose acceleration cannot be set is refused and the old model stays.  Switching loads the file into a new PolicyRunner, swaps it into the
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
            out.append(dict(file=f.name, label=str(e.get("label") or f.stem), status=e["status"], note=str(e.get("note", "")),
                            servo_acc=acc))
    return out


def current_id(policy) -> dict | None:
    if policy is None:
        return None
    m = policy.net.meta
    return dict(experiment=m.get("experiment"), run=m.get("run"), iteration=m.get("iteration"), source=m.get("source_file"))


def _same(entry_meta: dict, cur: dict | None) -> bool:
    return bool(cur) and all(entry_meta.get(k) == cur.get(k) for k in ("experiment", "run", "iteration"))


def listing(cfg_dir: Path, policy) -> dict:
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
    acc = next(e["servo_acc"] for e in load_manifest(cfg_dir) if e["file"] == file)
    if acc is not None and acc != getattr(ctl, "servo_acc", None):
        ctl.apply_servo_acc(acc, why=f"for {file}")          # raises -> switch refused, the old model stays
    ctl.policy = runner
    tmp = Path(cfg_dir) / "policy.npz.tmp"
    shutil.copyfile(src, tmp)
    tmp.replace(Path(cfg_dir) / "policy.npz")
    js = src.with_suffix(".json")
    if js.exists():
        shutil.copyfile(js, Path(cfg_dir) / "policy.json")
    ctl.log.event(f"model switched -> {file} ({runner.net.describe()}) servo acc {getattr(ctl, 'servo_acc', None)}")
    return dict(ok=True, file=file, current=current_id(runner), servo_acc=getattr(ctl, "servo_acc", None))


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
            if e["servo_acc"] is None:
                break
            if e["servo_acc"] == getattr(ctl, "servo_acc", None):
                ctl.log.event(f"servo acc {e['servo_acc']} already set for the boot model {e['file']}")
                return dict(ok=True, value=e["servo_acc"], written=[])
            return ctl.apply_servo_acc(e["servo_acc"], why=f"for the boot model {e['file']}")
    ctl.log.event(f"servo acc unchanged ({getattr(ctl, 'servo_acc', None)}): boot model {cur.get('run')} it{cur.get('iteration')} has no servo_acc in the manifest")
    return None
