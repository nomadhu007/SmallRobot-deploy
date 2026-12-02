"""Robot No. 2 (hip pitch -> roll -> yaw): stand posture + policy mode only (11-15).

The open-loop generators gait.py / gait6.py need the closed-form IK of the OLD hip (yaw -> roll -> pitch); No. 2 has none
on the board yet.  This class gives the Controller everything it needs to stand and to run a trained policy:

    posture("stand")    the home pose of the robot json (= the policy's default pose, rl/make_pry_reference.py `stand`)
    posture("crouch")   geometry["crouch_pose"] of the robot json if present, else the stand pose (status: crouch_pose False)
    step()              never walks open loop: a stick command in mode stand is ignored (walking stays False)
    leg_cart()          None -> the Controller blends in joint space and the IMU body-shift balance is a no-op

Open-loop walking / foot-space blending for No. 2 = numeric IK on the board, not done.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


def is_pry(geo: dict) -> bool:
    return all(geo.get(s, {}).get("hip_order") == "pitch_roll_yaw" for s in "LR")


@dataclass
class GaitParamsPry:
    period_s: float = 1.32          # the stride of the trained reference (information only; the policy has its own clock)

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, float(v))

    def as_dict(self):
        return asdict(self)


class PryStandGenerator:
    six_dof = True                   # 12 joints, vy commands pass through to the policy
    walking = False                  # no open-loop gait
    active = False

    def __init__(self, cfg, params: GaitParamsPry | None = None):
        self.cfg = cfg
        self.p = params or GaitParamsPry()
        self.cmd = (0.0, 0.0, 0.0)
        self.phase = 0.0
        self._stand = {k: cfg.joint(k).clamp(v) for k, v in cfg.home().items()}
        crouch = cfg.geometry.get("crouch_pose")
        self.has_crouch = isinstance(crouch, dict) and set(crouch) >= set(cfg.names)
        self._crouch = {k: cfg.joint(k).clamp(float(crouch[k])) for k in cfg.names} if self.has_crouch else dict(self._stand)

    @property
    def vx(self):
        return self.cmd[0]

    @property
    def turn(self):
        return self.cmd[2]

    def set_command(self, vx: float, turn: float, vy: float = 0.0) -> None:
        c = lambda v: max(-1.0, min(1.0, float(v)))
        self.cmd = (c(vx), c(vy), c(turn))

    def stop(self) -> None:
        self.cmd = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.phase = 0.0
        self.stop()

    def posture(self, name: str) -> dict[str, float]:
        return dict({"stand": self._stand, "crouch": self._crouch}[name])

    def leg_cart(self, pose, s):
        return None

    def leg_ik(self, s, c):
        raise ValueError("robot No. 2 has no leg IK on the board yet")

    def step(self, dt: float) -> dict[str, float]:
        return dict(self._stand)

    def status(self) -> dict:
        return dict(active=False, phase=0.0, ramp=0.0, vx=self.cmd[0], vy=self.cmd[1], turn=self.cmd[2], vel=[0.0, 0.0, 0.0],
                    cycles=0, params=self.p.as_dict(), six_dof=True, robot="pry", open_loop_walk=False,
                    crouch_pose=self.has_crouch)
