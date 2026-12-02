"""Open-loop walking for the 6-DoF legs (hip yaw + hip roll + hip pitch + knee + ankle pitch + ankle roll).

Why a new generator: the 8-DoF legs had no ankle roll, so any sideways sway tipped the feet onto an edge; the gait could
only shuffle (sway 1 deg, 0.04 m/s, "原地踏步").  With ankle roll the feet stay FLAT while the pelvis moves sideways over
the stance foot, and hip yaw turns the feet instead of slipping them.

Structure (the classic small-humanoid IK walk, Rhoban IKWalk / Darwin-OP family, tuned in MuJoCo on the design model):
  * every target is a FOOT POSE in the torso frame (foot origin = a point on the ankle-roll axis), solved by the exact
    closed-form IK of kinematics.Leg6 each tick; the sole stays parallel to the floor (torso lean is compensated);
  * one cycle = two steps; the right leg swings in the first half, the left in the second; each step has a short
    double-support phase at both ends (``double_support`` = fraction of a step with both feet down);
  * stance foot slides back linearly relative to the torso (constant body speed, no slip in double support), the swing
    foot comes forward on a min-jerk path with a (1-cos) lift (soft lift-off and touchdown);
  * the torso sways sideways over the stance foot: y = sway_m * clipped sine.  With a 0.3 m pendulum at ~3.5 steps/s
    the ZMP swing is ~4x the COM swing, so a 10..15 mm sway is enough - fast stepping is EASIER to balance than slow;
  * sideways steps (vy) and turning (hip yaw) use the same stance/swing profile as the forward stride; the feet spread
    apart automatically by the amount they would otherwise close in on each other;
  * commands are slew-limited (cmd_rate per second) so a change of direction never makes a foot jump; steps ramp in
    after the sway has built up and ramp out before the generator returns to the stand pose.
Same interface as gait.WalkGenerator (the controller does not care which one it drives).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

from .kinematics import Leg6, _mv, _ry, _rz


@dataclass
class GaitParams6:
    period_s: float = 1.2893          # one full cycle = two steps.  11-03 evening set: slow, small sway (14 mm vs 24), soles flat by
                                    # ankle roll - the 8-DoF robot walked by keeping its weight between the feet.  Searched on the servo
                                    # model identified on the real robot (sts3215_real/_soft/_hard) WITH hip/ankle-roll zero errors of
                                    # +-2 deg: the afternoon's sideways falls happened with those zeros 2.4..3.2 deg off, and the previous
                                    # set (period 0.6874) fell on that error; this one keeps body roll at 4..5.5 deg and walks through it
                                    # (falls at +3 deg).  Turning / side steps on the spot with a 2 deg error still fall
    double_support: float = 0.2     # fraction of each STEP with both feet on the ground
    step_length_m: float = 0.0629     # stance-foot travel per step at |vx| = 1 (forward)
    back_scale: float = 0.7         # backward steps are this fraction of the forward ones
    lateral_step_m: float = 0.025   # per step at |vy| = 1
    turn_step_deg: float = 16.0     # foot yaw travel per step at |turn| = 1 (split +/- half around straight)
    step_height_m: float = 0.0409    # swing-foot lift at full speed
    lift_min_scale: float = 0.9891     # lift is NOT reduced at low speed (11-03: at 0.6 the soft real servos left 2-3 mm)
    sway_m: float = 0.0139           # sideways torso swing (each way)
    sway_shape: float = 2.0024         # 1 = sine, >1 = clipped sine (flat top while the other foot is in the air)
    sway_phase: float = -0.0897         # cycles; + = the sway leads the steps
    stance_dz_m: float = 0.0102        # walking height vs the home pose: + = feet closer to the hip (lower body)
    foot_spread_m: float = -0.005      # extra sideways distance of each foot from its home position
    trunk_x_m: float = 0.01          # feet this much BEHIND their home position (= body forward over the feet)
    trunk_pitch_deg: float = -0.3344    # torso lean forward (+); the soles stay flat
    hip_comp_deg: float = -3.0     # stance hip-roll pre-tension against the sag towards the swing side (ankle roll compensates)
    swing_x_delay: float = 0.2007      # fraction of the swing spent lifting before the foot starts to travel
    cmd_rate: float = 2.0           # command slew limit, units of full command per second
    ramp_cycles: float = 1.0        # cycles to ramp sway / steps in or out
    crouch_dz_m: float = 0.035      # crouch posture: feet this much closer to the hip than the stand posture

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, float(v))

    def as_dict(self):
        return asdict(self)


def _smooth(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Walk6Generator:
    six_dof = True

    def __init__(self, cfg, params: GaitParams6 | None = None):
        self.cfg = cfg
        self.p = params or GaitParams6()
        self.geo = {s: Leg6(cfg.geometry, s) for s in "LR"}
        home = cfg.home()
        self.home_cart = {s: self.geo[s].cart(home) for s in "LR"}
        self.cmd = (0.0, 0.0, 0.0)       # requested (vx, vy, turn)
        self.vel = [0.0, 0.0, 0.0]       # slew-limited
        self.phase = 0.0
        self.ramp = 0.0
        self.active = False
        self.cycles = 0
        self.last = None

    # ---------------------------------------------------------------- commands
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
        self.phase, self.ramp, self.active, self.cycles = 0.0, 0.0, False, 0
        self.vel = [0.0, 0.0, 0.0]
        self.stop()

    @property
    def walking(self) -> bool:
        return self.active

    # ---------------------------------------------------------------- foot poses -> joints
    def _feet(self, rel: dict, dz: float = 0.0) -> dict[str, float]:
        """rel[side] = (dx, dy, dz, yaw) of the foot relative to its walking-stance position, in the level frame."""
        p = self.p
        th = math.radians(p.trunk_pitch_deg)
        Rp = _ry(-th)                                  # level frame -> torso frame
        out = {}
        for s in "LR":
            hx, hy, hz = self.home_cart[s][:3]
            ddx, ddy, ddz, yaw = rel[s]
            sy = 1.0 if s == "L" else -1.0
            # home foot position expressed in the level frame of a torso pitched by th about the root origin
            base = _mv(_ry(th), (hx, hy, hz))
            x = base[0] - p.trunk_x_m
            y = base[1] + sy * p.foot_spread_m
            z = base[2] + p.stance_dz_m + dz
            # turning: the foot position turns with its yaw about the torso's vertical axis
            q = _mv(_rz(yaw), (x + ddx, y + ddy, 0.0))
            pt = _mv(Rp, (q[0], q[1], z + ddz))
            out.update(self.geo[s].ik(pt, yaw, -th, 0.0))
        return out

    def posture(self, name: str) -> dict[str, float]:
        dz = {"stand": 0.0, "crouch": self.p.crouch_dz_m}[name]
        zero = {s: (0.0, 0.0, 0.0, 0.0) for s in "LR"}
        return self._clamp(self._feet(zero, dz))

    # controller hooks: foot-space blending between arbitrary joint poses (same idea as the 8-DoF generator)
    def leg_cart(self, pose: dict[str, float], s: str):
        try:
            return self.geo[s].cart(pose)
        except KeyError:
            return None

    def leg_ik(self, s: str, c) -> dict[str, float]:
        return self.geo[s].ik(c[:3], c[3], c[4], c[5], margin=0.0)

    # ---------------------------------------------------------------- one control tick
    def step(self, dt: float) -> dict[str, float]:
        p = self.p
        want = any(abs(v) > 0.05 for v in self.cmd)
        if want and not self.active:
            self.active, self.phase, self.ramp = True, 0.0, 0.0
            self.vel = [0.0, 0.0, 0.0]
        if not self.active:
            return self.posture("stand")
        rate = dt / (p.ramp_cycles * p.period_s)
        self.ramp = min(1.0, self.ramp + rate) if want else max(0.0, self.ramp - rate)
        dv = p.cmd_rate * dt
        for i in range(3):
            self.vel[i] += max(-dv, min(dv, self.cmd[i] - self.vel[i]))
        prev = self.phase
        self.phase += dt / p.period_s
        if self.phase >= 1.0:
            self.phase -= 1.0
            self.cycles += 1
        if not want and self.ramp <= 0.0 and (self.phase < prev or self.phase < 0.02):
            self.active = False
            self.phase = 0.0
            self.vel = [0.0, 0.0, 0.0]
            return self.posture("stand")
        a_sway = min(1.0, 2.0 * self.ramp)
        a_step = max(0.0, 2.0 * self.ramp - 1.0)
        vx, vy, vt = self.vel
        Sx = p.step_length_m * vx * (1.0 if vx >= 0 else p.back_scale) * a_step
        Sy = p.lateral_step_m * vy * a_step
        St = math.radians(p.turn_step_deg) * vt * a_step
        mag = min(1.0, abs(vx) + abs(vy) + abs(vt))
        h = p.step_height_m * a_step * max(p.lift_min_scale, mag)
        # feet would close in on each other by |Sy| (side steps) and by the toe swing of the yaw: spread them
        spread = abs(Sy) / 2 + 0.056 * math.sin(abs(St) / 2)
        sway = p.sway_m * a_sway * max(-1.0, min(1.0, p.sway_shape * math.sin(2 * math.pi * (self.phase + p.sway_phase))))
        ds = min(0.9, max(0.0, p.double_support))
        sw = (1.0 - ds) / 2.0                       # swing fraction of the cycle
        rel = {}
        swing_of = None
        for s, start in (("R", ds / 4), ("L", 0.5 + ds / 4)):
            u = (self.phase - start) % 1.0          # 0 = lift-off
            sy = 1.0 if s == "L" else -1.0
            if u < sw:                              # swing: back -> front, lifted
                sg = u / sw
                prog = _smooth((sg - p.swing_x_delay) / max(1e-3, 1.0 - 2 * p.swing_x_delay))
                f = -0.5 + prog                     # -1/2 -> +1/2
                z = h * 0.5 * (1.0 - math.cos(2 * math.pi * sg))   # zero vertical speed at lift-off AND touchdown (a sine half wave
                                                                    # lands at full speed: 0.3 m/s stomp, knee 5.6 rad/s)
                swing_of = s
            else:                                   # stance: front -> back, linear (constant body speed)
                f = 0.5 - (u - sw) / (1.0 - sw)
                z = 0.0
            rel[s] = (Sx * f, Sy * f + sy * spread - sway, z, St * f)
        out = self._feet(rel)
        if p.hip_comp_deg and swing_of:
            st = "L" if swing_of == "R" else "R"
            c = math.radians(p.hip_comp_deg) * a_sway * (1.0 if st == "L" else -1.0)
            out[f"{st}_hip_roll"] += c              # lift the swing side of the pelvis
            out[f"{st}_ankle_roll"] -= c            # keep the sole flat
        self.last = out
        return self._clamp(out)

    def _clamp(self, q: dict[str, float]) -> dict[str, float]:
        return {k: self.cfg.joint(k).clamp(v) for k, v in q.items() if k in self.cfg.names}

    def status(self) -> dict:
        return dict(active=self.active, phase=round(self.phase, 3), ramp=round(self.ramp, 3), vx=self.cmd[0], vy=self.cmd[1],
                    turn=self.cmd[2], vel=[round(v, 2) for v in self.vel], cycles=self.cycles, params=self.p.as_dict(), six_dof=True)
