"""User-defined stand / crouch poses (关节 tab 「把当前姿态存为站姿/蹲姿」), persisted in config/poses.json.

The gait generator works in its own IK stand pose; what the robot actually holds is  IK pose + trim, where
trim = saved stand pose - IK stand pose.  The same trim is added to every walking output, so a stance the user tuned by
hand carries over into walking without a jump.  A saved crouch pose is used as-is (absolute) for mode crouch.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time


class PoseStore:
    def __init__(self, cfg_dir: str | Path, names: list[str]):
        self.path = Path(cfg_dir) / "poses.json"
        self.names = list(names)
        self.stand: dict[str, float] | None = None      # rad, absolute
        self.crouch: dict[str, float] | None = None
        self.created = ""
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.created = d.get("created", "")
        for kind in ("stand", "crouch"):
            p = d.get(kind)
            if p and all(n in p for n in self.names):
                setattr(self, kind, {n: math.radians(float(p[n])) for n in self.names})

    def _write(self) -> None:
        d = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"),
                 stand={n: round(math.degrees(v), 2) for n, v in self.stand.items()} if self.stand else None,
                 crouch={n: round(math.degrees(v), 2) for n, v in self.crouch.items()} if self.crouch else None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d, indent=2), encoding="utf-8")
        self.created = d["created"]

    def save(self, kind: str, pose: dict[str, float], ik_stand: dict[str, float], ik_crouch: dict[str, float]) -> dict:
        if kind not in ("stand", "crouch"):
            raise ValueError(kind)
        setattr(self, kind, {n: float(pose[n]) for n in self.names})
        self._write()
        return self.status(ik_stand, ik_crouch)

    def clear(self, kind: str) -> str | None:
        """Drop saved poses.  The file is archived first (calib_history/poses_<time>.json): a re-recorded home clears them
        automatically, and 11-03 the user's hand-tuned crouch was only recoverable because the robot switch had happened
        to keep a copy.  Returns the archive path (None if there was nothing to keep)."""
        kept = None
        if (self.stand or self.crouch) and self.path.exists():
            hist = self.path.parent / "calib_history"
            hist.mkdir(parents=True, exist_ok=True)
            kept = hist / time.strftime("poses_%Y%m%d_%H%M%S.json")
            kept.write_bytes(self.path.read_bytes())
        if kind == "all":
            self.stand = self.crouch = None
        else:
            setattr(self, kind, None)
        self._write()
        return str(kept) if kept else None

    def trim_vec(self, ik_stand: dict[str, float]) -> dict[str, float]:
        if not self.stand:
            return {n: 0.0 for n in self.names}
        return {n: self.stand[n] - ik_stand[n] for n in self.names}

    def trim(self, g: dict[str, float], ik_stand: dict[str, float] | None = None) -> dict[str, float]:
        """Add the stand trim to a generator output (stand or walking)."""
        if not self.stand:
            return g
        if ik_stand is None:
            ik_stand = self._ik_stand
        t = self.trim_vec(ik_stand)
        return {k: v + t.get(k, 0.0) for k, v in g.items()}

    def apply(self, name: str, ik_pose: dict[str, float], ik_stand: dict[str, float]) -> dict[str, float]:
        self._ik_stand = ik_stand
        if name == "crouch" and self.crouch:
            return dict(self.crouch)
        return self.trim(ik_pose, ik_stand)

    def status(self, ik_stand: dict[str, float], ik_crouch: dict[str, float]) -> dict:
        self._ik_stand = ik_stand
        deg = lambda p: {n: round(math.degrees(v), 1) for n, v in p.items()} if p else None
        return dict(file=str(self.path), created=self.created, stand=deg(self.stand), crouch=deg(self.crouch),
                    ik_stand=deg(ik_stand), ik_crouch=deg(ik_crouch),
                    trim_deg={n: round(math.degrees(v), 1) for n, v in self.trim_vec(ik_stand).items()})
