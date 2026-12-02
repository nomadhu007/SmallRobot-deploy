"""Open-loop walking for the 8-DOF legs (no hip yaw, no ankle roll).

Default GaitParams = winner of a 900-run random search in MuJoCo on the legs-only design-mass model (2026-10-31),
re-checked over 11 conditions (vx 0.35..1, turning, backward, friction x0.6/x1.5, servo stiffness x0.7, +0.3 kg on the
pelvis, 20 s run) with zero falls: 0.33 m in 8 s at vx=1.  It is a shuffling gait with almost no hip sway, see the note below.

Lateral balance: both hip-roll joints move together, so the two legs stay parallel and the torso shifts
sideways over the stance foot like a parallelogram (feet stay flat).  A roll of -A puts the torso over the
LEFT foot (negative roll = foot moves to -Y relative to the pelvis = pelvis moves to +Y).
Cycle (phase 0..1): roll = -A sin(2 pi phase); right leg swings around phase 0.25 (torso over left foot),
left leg around 0.75.  Stance foot slides back linearly, swing foot goes forward on a smooth curve with a sine
lift.  Step length / height ramp in over one cycle and ramp out before the generator falls back to the stand
pose, so starting and stopping never jump.  Turning (no yaw joints): unequal step lengths left/right, which yaws
the robot through foot slip - slow, works on hard floors only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

from .kinematics import LegGeometry, fk_planar, leg_joints, home_ankle_xz


@dataclass
class GaitParams:
    period_s: float = 0.96          # one full cycle (two steps)
    step_length_m: float = 0.068    # at |vx| = 1
    step_height_m: float = 0.030    # at full speed (MuJoCo 11-01: 30 mm + floor 0.7 falls as often as the old 22 mm, 35 mm falls 3x more).  11-01: 22 mm x speed gave 9 mm real lift at 0.6 (looked like shuffling)
    lift_min_scale: float = 0.7     # lift never below this fraction of step_height_m (slow walk still lifts its feet)
    sway_deg: float = 1.0           # hip-roll amplitude; without ankle roll a large sway only tips the robot onto a foot edge
    sway_shape: float = 2.5         # 1 = sine; >1 = clipped sine (flat top during the swing)
    sway_sign: float = -1.0         # -1: torso over the LEFT foot while the right leg swings (derived); +1 flips it
    double_support: float = 0.70    # fraction of the cycle with both feet down
    stand_dz_m: float = 0.0035      # vertical offset of the ankle from the home pose while walking (positive = ankle up = lower body)
    foot_pitch_deg: float = -4.7    # toes down (+) / up (-) offset of both feet while walking
    turn_gain: float = 0.4          # stride difference at |turn| = 1 (MuJoCo 11-01: 0.4 turns 28..50 deg / 8 s while walking, no falls; 0.6 falls)
    ramp_cycles: float = 1.0        # cycles to ramp sway/steps in or out
    crouch_dz_m: float = 0.035      # how much lower the crouch posture is (ankle moves up towards the hip)

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, float(v))

    def as_dict(self):
        return asdict(self)


class WalkGenerator:
    def __init__(self, cfg, params: GaitParams | None = None):
        self.cfg = cfg
        self.p = params or GaitParams()
        self.geo = {s: LegGeometry(cfg.geometry, s) for s in "LR"}
        home = cfg.home()
        self.x0 = {s: home_ankle_xz(self.geo[s], home)[0] for s in "LR"}
        self.z0 = {s: home_ankle_xz(self.geo[s], home)[1] for s in "LR"}
        self.vx = 0.0
        self.turn = 0.0
        self.phase = 0.0
        self.ramp = 0.0
        self.active = False
        self.cycles = 0

    # ---------------------------------------------------------------- commands
    six_dof = False

    def set_command(self, vx: float, turn: float, vy: float = 0.0) -> None:   # vy: no sideways steps without ankle roll
        self.vx = max(-1.0, min(1.0, float(vx)))
        self.turn = max(-1.0, min(1.0, float(turn)))

    def stop(self) -> None:
        self.set_command(0.0, 0.0)

    def reset(self) -> None:
        self.phase, self.ramp, self.active, self.cycles = 0.0, 0.0, False, 0
        self.stop()

    @property
    def walking(self) -> bool:
        return self.active

    # ---------------------------------------------------------------- postures
    def posture(self, name: str) -> dict[str, float]:
        out = {}
        for s in "LR":
            dz = {"stand": 0.0, "crouch": self.p.crouch_dz_m}[name]
            out.update(leg_joints(self.geo[s], self.x0[s], self.z0[s] + dz, 0.0, math.radians(self.p.foot_pitch_deg) if name != "stand" else 0.0))
        return self._clamp(out)

    # controller hooks: foot space of one leg = (ankle x, ankle z under the hip pitch axis, sole pitch, hip roll)
    def leg_cart(self, pose: dict[str, float], s: str):
        try:
            h, k, a, r = pose[f"{s}_hip_pitch"], pose[f"{s}_knee"], pose[f"{s}_ankle_pitch"], pose.get(f"{s}_hip_roll", 0.0)
        except KeyError:
            return None
        g = self.geo[s]
        x, z = fk_planar(h, k, g.L1, g.L2)
        return x, z, h + k + a, r

    def leg_ik(self, s: str, c) -> dict[str, float]:
        return leg_joints(self.geo[s], c[0], c[1], c[3], c[2], margin=0.0)

    # ---------------------------------------------------------------- one control tick
    def step(self, dt: float) -> dict[str, float]:
        p = self.p
        want = abs(self.vx) > 0.05 or abs(self.turn) > 0.05
        if want and not self.active:
            self.active, self.phase, self.ramp = True, 0.0, 0.0
        if not self.active:
            return self.posture("stand")
        rate = dt / (p.ramp_cycles * p.period_s)
        self.ramp = min(1.0, self.ramp + rate) if want else max(0.0, self.ramp - rate)
        prev = self.phase
        self.phase += dt / p.period_s
        if self.phase >= 1.0:
            self.phase -= 1.0
            self.cycles += 1
        if not want and self.ramp <= 0.0 and (self.phase < prev or self.phase < 0.02):
            self.active = False
            self.phase = 0.0
            return self.posture("stand")
        a_sway = min(1.0, 2.0 * self.ramp)                 # sway builds first, steps follow
        a_step = max(0.0, 2.0 * self.ramp - 1.0)
        roll = p.sway_sign * math.radians(p.sway_deg) * a_sway * max(-1.0, min(1.0, p.sway_shape * math.sin(2 * math.pi * self.phase)))
        # per-foot stride = forward part +/- turn part.  The old form (S * (1 +/- gain*turn)) is 0 whenever vx is 0, so
        # an in-place turn was a march on the spot (11-01: "左转右转也转不动").  Scaled so neither foot exceeds 1 stride.
        # sign from MuJoCo (11-01): a longer RIGHT stride turned the robot RIGHT on this shuffling, slipping gait, so turn>0
        # (left) lengthens the LEFT stride
        vr, vl = self.vx - p.turn_gain * self.turn, self.vx + p.turn_gain * self.turn
        k = max(1.0, abs(vr), abs(vl))
        h = p.step_height_m * a_step * max(p.lift_min_scale, min(1.0, abs(self.vx) + abs(self.turn)))
        sw = (1.0 - p.double_support) / 2.0                 # swing fraction of the cycle per leg
        out = {}
        for s, centre, v in (("R", 0.25, vr / k), ("L", 0.75, vl / k)):
            Ss = p.step_length_m * v * a_step
            u = (self.phase - (centre + sw / 2)) % 1.0        # 0 at swing end
            if u < 1.0 - sw:                                   # stance: slide the foot back
                prog = u / (1.0 - sw)
                x, z = Ss / 2 - Ss * prog, 0.0
            else:                                              # swing: forward on a smooth curve with a sine lift
                sgm = (u - (1.0 - sw)) / sw
                x = -Ss / 2 + Ss * (sgm - math.sin(2 * math.pi * sgm) / (2 * math.pi))
                z = h * math.sin(math.pi * sgm)
            out.update(leg_joints(self.geo[s], self.x0[s] + x, self.z0[s] + p.stand_dz_m + z, roll, math.radians(p.foot_pitch_deg)))
        return self._clamp(out)

    def _clamp(self, q: dict[str, float]) -> dict[str, float]:
        return {k: self.cfg.joint(k).clamp(v) for k, v in q.items()}

    def status(self) -> dict:
        return dict(active=self.active, phase=round(self.phase, 3), ramp=round(self.ramp, 3), vx=self.vx, turn=self.turn,
                    cycles=self.cycles, params=self.p.as_dict())
