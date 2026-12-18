"""12-14 robot No. 4: the ankle pitch offset that keeps the whole-body CoM over the feet for ANY arm pose.

Why: a dance's leg compensation track (rl/r4_tools/r4_dance_legcomp.py) is made for the dance's own samples.  Stopped by the
button, the arms creep home on a straight path the track never saw ('star' stopped at 23 s: arms 136 deg up come down through
forward poses) - the robot fell forward even with the offsets shrinking in step with the arms.  This model gives the offset
for the arms' CURRENT pose, so the stopped dance's legs follow the arms on any path.

Model (rl/r4_tools/r4_arm_com_fit.py, judge body imu_zero/com-25/m0.910, stand MODE pose): the CoM along the sole is
c0 + cos(a) * wc.f + sin(a) * ws.f, f = the 27 products {1, sin, cos}(shoulder_pitch) x (shoulder_roll) x (elbow) per side,
a = the ankle pitch offset of both legs (see ArmCom).  Angles: model convention
(rad, 0 = arm hanging), as the dance files.  Pure Python: runs on the board without numpy.
"""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

ARMS = ("L_shoulder_pitch", "L_shoulder_roll", "L_elbow", "R_shoulder_pitch", "R_shoulder_roll", "R_elbow")
_ONE = lambda x: 1.0                                     # noqa: E731


def features(pose: dict) -> list:
    """54 terms; a missing joint counts as 0 rad"""
    out = []
    for side in ("L", "R"):
        a, b, c = (float(pose.get(f"{side}_{j}", 0.0)) for j in ("shoulder_pitch", "shoulder_roll", "elbow"))
        for fa, fb, fc in itertools.product((_ONE, math.sin, math.cos), repeat=3):
            out.append(fa(a) * fb(b) * fc(c))
    return out


class ArmCom:
    """com_x(arms, a) = c0 + cos(a) * (wc . f) + sin(a) * (ws . f): an ankle pitch offset a turns everything above the ankles
    rigidly about the ankle axis (the feet stay), so this form is exact; target = com_x(arm stand, 0)."""

    def __init__(self, wc: list, ws: list, c0: float, target: float, max_rad: float, legs: list):
        if len(wc) != 54 or len(ws) != 54:
            raise ValueError("arm_com model: 2 x 54 weights expected")
        self.wc, self.ws = [float(x) for x in wc], [float(x) for x in ws]
        self.c0, self.target, self.max_rad, self.legs = float(c0), float(target), float(max_rad), list(legs)

    @classmethod
    def load(cls, f: Path, stand_pose: dict) -> "ArmCom":
        """refuses a model made for another stand pose (the same check as the leg tracks)"""
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        now = {k: round(v, 6) for k, v in sorted(stand_pose.items())}
        if d.get("stand_pose") != now:
            raise ValueError("arm_com model was made for another stand pose (re-run rl/r4_tools/r4_arm_com_fit.py)")
        return cls(d["wc"], d["ws"], d["c0"], d["target"], math.radians(float(d["max_offset_deg"])), d["legs"])

    def com_x(self, pose: dict, a: float = 0.0) -> float:
        f = features(pose)
        return self.c0 + math.cos(a) * sum(w * x for w, x in zip(self.wc, f)) + math.sin(a) * sum(w * x for w, x in zip(self.ws, f))

    def offset(self, pose: dict) -> float:
        """ankle pitch offset (rad, both legs) that puts the CoM back where it is with the arms at the stand (Newton from
        0), clipped to +-max_rad"""
        f = features(pose)
        A = sum(w * x for w, x in zip(self.wc, f))
        Bs = sum(w * x for w, x in zip(self.ws, f))
        a = 0.0
        for _ in range(8):
            g = self.c0 + A * math.cos(a) + Bs * math.sin(a) - self.target
            dg = -A * math.sin(a) + Bs * math.cos(a)
            if abs(dg) < 1e-9:
                break
            a = max(-1.0, min(1.0, a - g / dg))
        return max(-self.max_rad, min(self.max_rad, a))
