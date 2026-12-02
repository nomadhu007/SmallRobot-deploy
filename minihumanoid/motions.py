"""Scripted whole-body motions for the 6-DoF legs (11-02: single-leg kick show).

A motion is a list of key frames in FOOT SPACE - for each foot (dx, dy, dz, yaw) relative to its walking-stance position
in the level frame, exactly what gait6.Walk6Generator._feet() turns into joint angles with the closed-form IK - plus a
stance hip-roll pre-tension.  Between key frames the feet follow min-jerk paths (zero speed and acceleration at every
frame), so the joint targets are smooth; the controller's speed limit still applies on top.

Kick (stand on one leg, kick with the other):
  shift    pelvis over the stance foot (both feet slide sideways under the torso), knees stay at the walk stance
  lift     kick foot up, slightly outwards (clears the stance ankle)
  chamber  knee pulled up, foot back under the hip
  kick     foot forward and up (the fast part)
  hold     leg out, showing the kick
  retract  back to chamber, lower the foot to the floor, settle on both feet, shift back
Optional ``twist_deg``: the stance hip yaw turns the body while the kick leg is out (the "whirlwind" flavour; the hip yaw
range is +/-25 deg, so it is a twist, not a spin).

``abort()`` (alarm, stop button): from wherever the motion is, the kick foot goes back down beside the stance foot, then
the pelvis shifts back - never a jump, never stopping on one leg.

Dance (11-02): four routines (``DANCES``) built from the same key frames plus the arms - double-support moves (bounce,
sway, twist, lean, squat, arm poses) and single-leg moves that reuse the kick's validated balance recipe (shift over the
stance foot, hip-roll pre-tension, lifted foot tucked in, pelvis back): knee lift, toe point.  Arm joints are part of
every frame; on the legs-only robot the controller drops them (gait._clamp keeps only the robot's joints).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math


@dataclass
class KickParams:
    side: str = "R"                 # kicking leg; the other one stands
    # defaults: 11-02 MuJoCo search (identified STS3215 model), 20/20 runs up = both legs x (no twist, 15 deg twist) x
    # (standard / stiff servo / +0.2 kg / friction 0.6 / 2 ticks latency); tilt <= 8 deg, stance-foot slip <= 7 mm,
    # kick foot >= 45 mm off the floor, peak servo load 0.70 of stall
    shift_frac: float = 1.0         # pelvis shift as a fraction of the stance foot's sideways distance from the centre
    shift_extra_m: float = 0.015    # + = further over the stance foot (the kick leg's own mass stays on the other side)
    shift_s: float = 1.2
    lift_h_m: float = 0.0286
    lift_out_m: float = -0.0174     # - = kick foot moves IN under the body while in the air (keeps the COM over the stance foot)
    lift_s: float = 1.3685
    chamber_x_m: float = -0.0036
    chamber_z_m: float = 0.065
    chamber_s: float = 0.5
    kick_x_m: float = 0.08
    kick_z_m: float = 0.0404
    kick_s: float = 0.4461
    hold_s: float = 0.4
    retract_s: float = 0.5
    lower_s: float = 1.5            # 11-03: 0.94 fell with +0.2 kg on the servo model identified on the real robot + the new stand
    settle_s: float = 0.3501
    unshift_s: float = 1.4
    twist_deg: float = 0.0          # body turn by the stance hip yaw while the leg is out (|.| <= 20)
    hip_comp_deg: float = 1.3391    # stance hip-roll pre-tension against the sag towards the kick side (ankle roll compensates)
    trunk_back_m: float = 0.0219    # + = pelvis back while the leg kicks forward (counter-balance)
    max_speed_radps: float = 3.5    # any segment that would need a faster joint is slowed down (servo: 4.7 no-load, ~3 loaded)

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v if k == "side" else float(v))

    def as_dict(self):
        return asdict(self)


def _mj(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


# arm home pose of the descriptor (deg): shoulder pitch (- = forward / up), shoulder roll (+ = away from the body), elbow
# (- = bent).  11-02: roll 20 deg out keeps the hanging forearm clear of the thigh at 30 deg hip roll (55 mm torso)
ARM_HOME_DEG = (10.0, 20.0, -30.0)
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "elbow")


def arm_targets(left=None, right=None) -> dict[str, float]:
    """Joint targets (rad) of the arms from (pitch, out, elbow) in degrees per side; None = that arm at home."""
    out = {}
    for sd, v in (("L", left), ("R", right)):
        pt, ot, el = v if v is not None else ARM_HOME_DEG
        if pt > -40 and ot < 15:
            raise ValueError(f"{sd} arm ({pt}, {ot}, {el}): a hanging arm must stay >= 15 deg out (forearm vs thigh)")
        sy = 1.0 if sd == "L" else -1.0
        out[f"{sd}_shoulder_pitch"] = math.radians(pt)
        out[f"{sd}_shoulder_roll"] = math.radians(sy * ot)
        out[f"{sd}_elbow"] = math.radians(el)
    return out


class KeyframeMotion:
    """Plays (duration, frame) segments; frame = {"L": (dx, dy, dz, yaw), "R": (..), "comp": rad, "arms": {joint: rad}}.
    ``comp`` is signed: > 0 pre-tensions the LEFT hip roll (left stance), < 0 the right one."""

    name = "motion"

    def __init__(self, gait, segments: list[tuple[str, float, dict]]):
        self.gait = gait
        self.segs = segments
        self.zero = self._zero()
        self.i = 0
        self.t = 0.0
        self.prev = self.zero
        self.aborted = False
        self.done = False

    @property
    def phase(self) -> str:
        return "done" if self.done else self.segs[self.i][0]

    @property
    def progress(self) -> float:
        tot = sum(d for _, d, _ in self.segs)
        return round(min(1.0, (sum(d for _, d, _ in self.segs[:self.i]) + self.t) / max(tot, 1e-9)), 3)

    def _frame(self) -> dict:
        name, dur, f = self.segs[self.i]
        s = _mj(self.t / dur) if dur > 0 else 1.0
        a = self.prev
        return self._lerp(a, f, s)

    @staticmethod
    def _lerp(a: dict, f: dict, s: float) -> dict:
        out = {k: tuple(a[k][j] + (f[k][j] - a[k][j]) * s for j in range(4)) for k in "LR"}
        out["comp"] = a["comp"] + (f["comp"] - a["comp"]) * s
        aa, fa = a.get("arms") or {}, f.get("arms") or {}
        out["arms"] = {j: aa.get(j, fa[j]) + (fa[j] - aa.get(j, fa[j])) * s for j in fa}
        return out

    def step(self, dt: float) -> dict[str, float] | None:
        """Joint targets for this tick, None when finished (the robot is back on the walk stance)."""
        if self.done:
            return None
        self.t += dt
        while self.i < len(self.segs) and self.t >= self.segs[self.i][1]:
            self.t -= self.segs[self.i][1]
            self.prev = self.segs[self.i][2]
            self.i += 1
        if self.i >= len(self.segs):
            self.done = True
            return None
        return self.joints(self._frame())

    def joints(self, fr: dict) -> dict[str, float]:
        g = self.gait
        q = g._feet({k: fr[k] for k in "LR"})
        c = fr["comp"]
        if c:
            st = "L" if c > 0 else "R"
            q[f"{st}_hip_roll"] += c
            q[f"{st}_ankle_roll"] -= c
        q.update(fr.get("arms") or {})                   # dropped by _clamp on a robot without arms
        return g._clamp(q)

    def _speed_limited(self, segs, vmax_radps: float):
        """Stretch every segment whose fastest joint would exceed vmax (sampled along the min-jerk path)."""
        vmax = max(0.5, vmax_radps)
        out, prev = [], self.zero
        self.stretched = {}
        for name, dur, f in segs:
            n = 40
            q0, peak = None, 0.0
            for i in range(n + 1):
                q = self.joints(self._lerp(prev, f, _mj(i / n)))
                if q0 is not None:
                    peak = max(peak, max(abs(q[j] - q0[j]) for j in q) / (dur / n))
                q0 = q
            if peak > vmax:
                self.stretched[name] = round(dur * peak / vmax, 3)
                dur = dur * peak / vmax
            out.append((name, dur, f))
            prev = f
        return out

    @staticmethod
    def _zero():
        return {"L": (0.0, 0.0, 0.0, 0.0), "R": (0.0, 0.0, 0.0, 0.0), "comp": 0.0, "arms": arm_targets()}

    def abort(self, frames_home: list[tuple[str, float, dict]]):
        if self.aborted or self.done:
            return
        cur = self._frame() if self.i < len(self.segs) else self.prev
        self.prev, self.t, self.i, self.aborted = cur, 0.0, 0, True
        self.segs = frames_home


class Kick(KeyframeMotion):
    name = "kick"

    def __init__(self, gait, params: KickParams | None = None):
        p = self.p = params or KickParams()
        if p.side not in ("L", "R"):
            raise ValueError("side must be L or R")
        if abs(p.twist_deg) > 20:
            raise ValueError("twist_deg must be within +/-20 (hip yaw range +/-25)")
        self.kick_side = k = p.side
        self.stance = st = "L" if k == "R" else "R"
        sy_st = 1.0 if st == "L" else -1.0
        sy_k = -sy_st
        # sideways distance of the stance foot from the torso centre at the walk stance (level frame)
        y_st = abs(gait.home_cart[st][1]) + gait.p.foot_spread_m
        Y = p.shift_frac * y_st + p.shift_extra_m
        dy = -sy_st * Y                                  # both feet slide under the torso: torso ends over the stance foot
        comp = math.radians(p.hip_comp_deg)
        tw = math.radians(p.twist_deg)
        bx = p.trunk_back_m

        def fr(kick, stance_yaw=0.0, c=comp, x=bx):
            f = {st: (x, dy, 0.0, stance_yaw), k: (x + kick[0], dy + kick[1], kick[2], stance_yaw), "comp": c * sy_st,
                 "arms": arm_targets()}
            return f
        shifted = fr((0.0, 0.0, 0.0), c=comp, x=0.0)
        out = sy_k * p.lift_out_m
        self.home = [("lower", p.lower_s, fr((0.0, 0.0, 0.0), x=0.0)), ("settle", p.settle_s, shifted),
                     ("unshift", p.unshift_s, dict(self._zero()))]
        segs = [
            ("shift", p.shift_s, shifted),
            ("lift", p.lift_s, fr((0.0, out, p.lift_h_m))),
            ("chamber", p.chamber_s, fr((p.chamber_x_m, out, p.chamber_z_m), stance_yaw=tw * 0.3)),
            ("kick", p.kick_s, fr((p.kick_x_m, out, p.kick_z_m), stance_yaw=tw)),
            ("hold", p.hold_s, fr((p.kick_x_m, out, p.kick_z_m), stance_yaw=tw)),
            ("retract", p.retract_s, fr((p.chamber_x_m, out, p.chamber_z_m), stance_yaw=tw * 0.3)),
        ] + self.home
        super().__init__(gait, segs)
        self.segs = self._speed_limited(self.segs, p.max_speed_radps)
        self.home = self.segs[-3:]

    def abort(self, *_):
        if self.phase in ("lower", "settle", "unshift", "done"):
            return                                       # already on the way home
        if self.phase == "shift":                        # both feet still down: just shift back
            super().abort([("unshift", self.p.unshift_s, self._zero())])
        else:
            super().abort(list(self.home))


@dataclass
class DanceParams:
    routine: str = "groove"         # one of DANCES
    tempo: float = 1.0              # 1 = 120 beats/min; 0.5..1.2.  Single-leg moves never go faster than the validated kick timing
    size: float = 1.0               # amplitude of the double-support moves, 0.3..1.0 (single-leg geometry is fixed)
    max_speed_radps: float = 3.5

    def update(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v if k == "routine" else float(v))

    def as_dict(self):
        return asdict(self)


class _Score:
    """Choreography builder.  Body offsets are relative to the feet: x forward, y left, z DOWN (m), yaw left (deg);
    each foot can also move on its own (single-leg moves).  Every call appends one segment to the current state."""

    # KickParams overrides for the dance's single-leg moves (11-02 sim): the dance holds a leg up 1..1.5 s, the body sags
    # ~4.5 deg towards the lifted side and the foot lands early; the kick's 0.94 s lowering + 0.35 s settle then rocked a
    # +0.2 kg robot over on the second leg.  Lowering 1.5 s + settling 0.8 s: 20/20 up.  More hip pre-tension (2.5 / 3.5
    # deg) made every run fall.
    single_leg: dict = {"lower_s": 1.5, "settle_s": 0.8}

    def __init__(self, gait, tempo: float, size: float):
        self.g, self.beat, self.size, self.tempo = gait, 0.5 / tempo, size, tempo
        self.body = [0.0, 0.0, 0.0, 0.0]
        self.foot = {"L": [0.0, 0.0, 0.0, 0.0], "R": [0.0, 0.0, 0.0, 0.0]}
        self.comp = 0.0
        self.arms = arm_targets()
        self.segs: list = []
        self.k = KickParams()                           # the validated single-leg recipe ...
        self.k.update(**self.single_leg)                # ... with the dance's longer holds on one leg

    def frame(self) -> dict:
        bx, by, bz, byaw = self.body
        f = {s: (-bx + e[0], -by + e[1], bz + e[2], -math.radians(byaw) + e[3]) for s, e in self.foot.items()}
        f["comp"], f["arms"] = self.comp, dict(self.arms)
        return f

    def go(self, name: str, beats: float = 1.0, x=None, y=None, z=None, yaw=None, arms=None, seconds=None, scale=True):
        """Move the body (x, y, z in m, yaw in deg; scaled by size) and/or set the arms ((pitch, out, elbow) per side)."""
        k = self.size if scale else 1.0
        for i, v in enumerate((x, y, z, yaw)):
            if v is not None:
                self.body[i] = v * k
        if arms is not None:
            self.arms = arm_targets(*arms)
        self.segs.append((name, seconds if seconds is not None else beats * self.beat, self.frame()))

    def hold(self, beats: float = 1.0, name: str = "hold"):
        self.segs.append((name, beats * self.beat, self.frame()))

    def sway(self, side: str, frac: float, beats: float = 1.0, arms=None, z=None):
        """Pelvis towards one foot by ``frac`` of that foot's sideways distance (double support)."""
        sy = 1.0 if side == "L" else -1.0
        y_st = abs(self.g.home_cart[side][1]) + self.g.p.foot_spread_m
        self.go(f"sway {side}", beats, y=sy * frac * y_st, z=z, arms=arms)

    # ---- single-leg moves: the kick's balance recipe, never faster than its timing ----
    def _t(self, s: float) -> float:
        return s / min(self.tempo, 1.0)

    def _onto(self, st: str):
        p, sy = self.k, (1.0 if st == "L" else -1.0)
        y_st = abs(self.g.home_cart[st][1]) + self.g.p.foot_spread_m
        self.body[0:2] = [0.0, sy * (p.shift_frac * y_st + p.shift_extra_m)]
        self.comp = sy * math.radians(p.hip_comp_deg)
        self.segs.append((f"shift onto {st}", self._t(p.shift_s), self.frame()))

    def _up(self, lift: str):
        p, sk = self.k, (1.0 if lift == "L" else -1.0)
        self.body[0] = -p.trunk_back_m
        self.foot[lift] = [0.0, sk * p.lift_out_m, p.lift_h_m, 0.0]
        self.segs.append((f"lift {lift}", self._t(p.lift_s), self.frame()))

    def _down(self, lift: str):
        p = self.k
        self.body[0] = 0.0
        self.foot[lift] = [0.0, 0.0, 0.0, 0.0]
        self.segs.append((f"lower {lift}", self._t(p.lower_s), self.frame()))
        self.segs.append(("settle", self._t(p.settle_s), self.frame()))
        self.body[1], self.comp = 0.0, 0.0
        self.segs.append(("unshift", self._t(p.unshift_s), self.frame()))

    def knee_lift(self, lift: str, hold_beats: float = 2.0, arms=None):
        p, sk = self.k, (1.0 if lift == "L" else -1.0)
        self._onto("R" if lift == "L" else "L")
        self._up(lift)
        if arms is not None:
            self.arms = arm_targets(*arms)
        self.foot[lift] = [p.chamber_x_m, sk * p.lift_out_m, p.chamber_z_m, 0.0]
        self.segs.append((f"knee up {lift}", self._t(0.7), self.frame()))
        self.hold(hold_beats, f"knee hold {lift}")
        self.foot[lift] = [0.0, sk * p.lift_out_m, p.lift_h_m, 0.0]
        self.segs.append((f"knee down {lift}", self._t(0.7), self.frame()))
        self._down(lift)

    def toe_point(self, lift: str, fwd_m: float = 0.045, hold_beats: float = 1.0, arms=None, toe_z_m: float = 0.03):
        p, sk = self.k, (1.0 if lift == "L" else -1.0)
        self._onto("R" if lift == "L" else "L")
        self._up(lift)
        if arms is not None:
            self.arms = arm_targets(*arms)
        self.foot[lift] = [fwd_m, sk * p.lift_out_m, toe_z_m, 0.0]   # 20 mm: the toe touched down with the body pitched
        self.segs.append((f"point {lift}", self._t(0.7), self.frame()))
        self.hold(hold_beats, f"point hold {lift}")
        self.foot[lift] = [0.0, sk * p.lift_out_m, p.lift_h_m, 0.0]
        self.segs.append((f"point back {lift}", self._t(0.6), self.frame()))
        self._down(lift)

    def home(self, beats: float = 3.0):
        self.body, self.comp, self.arms = [0.0, 0.0, 0.0, 0.0], 0.0, arm_targets()
        self.foot = {"L": [0.0, 0.0, 0.0, 0.0], "R": [0.0, 0.0, 0.0, 0.0]}
        self.segs.append(("home", beats * self.beat, self.frame()))


# squat / horse stance: 11-02 sim - 28..30 mm below the walk stance (which is already 10 mm down) in 0.6 s tipped the
# body back 15 deg and a +0.2 kg robot fell; 20 mm with the pelvis 6 mm forward, over 2 beats, holds
SQUAT_Z, SQUAT_X = 0.02, 0.006

# arm poses (pitch, out, elbow) in degrees
READY = (-20, 25, -80)
V_UP = (-150, 30, -10)
FWD = (-90, 20, -5)
FOREARM_UP = (-90, 20, -90)
FLEX = (0, 85, -100)
WING = (-10, 85, -10)
FIST = (25, 20, -110)
CLAP = (-75, 12, -40)
CHEER = (-120, 40, -40)
DOWN_OUT = (15, 35, -10)


def _groove(sc: _Score):
    """律动: bounce with pumping arms, sway with waving arms, twist, cheer."""
    sc.go("ready", 2, arms=(READY, READY))
    for i in range(4):
        sc.go("bounce down", 1, z=0.016, arms=((-25, 25, -110), (-25, 25, -110)))
        sc.go("bounce up", 1, z=0.004, arms=(READY, READY))
    for i in range(4):
        side = "L" if i % 2 == 0 else "R"
        up = (-110, 60, -60)
        sc.sway(side, 0.6, 2, z=0.012, arms=(up, DOWN_OUT) if side == "L" else (DOWN_OUT, up))
    sc.sway("L", 0.0, 1, z=0.008, arms=(READY, READY))
    for i in range(4):
        sgn = 1 if i % 2 == 0 else -1
        sc.go("twist", 1.5, yaw=15 * sgn, z=0.016, arms=((-40 if sgn < 0 else 20, 25, -70), (20 if sgn < 0 else -40, 25, -70)))
    sc.go("twist back", 1.5, yaw=0, z=0.006, arms=(READY, READY))
    sc.go("cheer", 2, z=0.0, arms=(V_UP, V_UP))
    sc.hold(2)
    sc.home(4)


def _robot(sc: _Score):
    """机器人舞: crisp moves, frozen poses."""
    sc.go("arms forward", 1, arms=(FWD, FWD)); sc.hold(1)
    sc.go("forearms up", 0.7, arms=(FOREARM_UP, FOREARM_UP)); sc.hold(1)
    sc.go("snap left", 0.7, yaw=15); sc.hold(1)
    sc.go("snap right", 1.0, yaw=-15); sc.hold(1)
    sc.go("snap centre", 0.7, yaw=0, arms=(V_UP, DOWN_OUT)); sc.hold(1)
    sc.go("switch", 1.2, arms=(DOWN_OUT, V_UP)); sc.hold(1)
    sc.go("squat flex", 2, x=SQUAT_X, z=SQUAT_Z, arms=(FLEX, FLEX)); sc.hold(1.5)
    sc.go("up", 2, x=0.0, z=0.0, arms=(READY, READY))
    sc.sway("L", 0.5, 1.0, arms=((-140, 45, -5), (20, 40, -5))); sc.hold(1)
    sc.sway("R", 0.5, 1.5, arms=((20, 40, -5), (-140, 45, -5))); sc.hold(1)
    sc.sway("L", 0.0, 1.0, arms=(FOREARM_UP, FOREARM_UP))
    sc.go("lean", 1.2, x=0.012, arms=((40, 25, -10), (40, 25, -10))); sc.hold(1)
    sc.go("bow", 1.5, x=0.015, z=0.012, arms=((-60, 20, -100), (-60, 20, -100))); sc.hold(1.5)
    sc.home(4)


def _steps(sc: _Score):
    """踏点: sway-clap, toe points, knee lifts."""
    sc.go("ready", 2, arms=(CLAP, CLAP))
    for i in range(4):
        side = "L" if i % 2 == 0 else "R"
        sc.sway(side, 0.55, 1, z=0.01, arms=(CLAP, CLAP))
        sc.go("clap", 1, arms=((-75, 25, -60), (-75, 25, -60)))
    sc.sway("L", 0.0, 1, z=0.0, arms=(READY, READY))
    sc.toe_point("R", arms=(CHEER, READY))
    sc.toe_point("L", arms=(READY, CHEER))
    sc.knee_lift("R", 2, arms=(WING, WING))
    sc.knee_lift("L", 2, arms=(WING, WING))
    sc.go("finish", 2, arms=((-100, 70, -10), (-100, 70, -10)))
    sc.hold(2)
    sc.home(4)


def _kungfu(sc: _Score):
    """功夫: bow, horse stance punches, palm push, crane stance both sides, bow."""
    sc.go("salute", 2, x=0.012, arms=((-60, 15, -100), (-60, 15, -100))); sc.hold(1)
    sc.go("horse stance", 2.5, x=SQUAT_X, z=SQUAT_Z, arms=(FIST, FIST)); sc.hold(1)
    for i in range(6):
        left = i % 2 == 0
        sc.go("punch", 1, yaw=-8 if left else 8, arms=((-90, 18, -5), FIST) if left else (FIST, (-90, 18, -5)))
        sc.hold(0.5)
    sc.go("palms", 1.5, yaw=0, x=SQUAT_X + 0.004, arms=((-85, 20, -20), (-85, 20, -20))); sc.hold(1)
    sc.go("rise", 2, x=0.0, z=0.0, arms=(READY, READY))
    sc.knee_lift("R", 3, arms=(WING, WING))
    sc.knee_lift("L", 3, arms=(WING, WING))
    sc.go("salute", 2, x=0.012, arms=((-60, 15, -100), (-60, 15, -100))); sc.hold(1.5)
    sc.home(4)


DANCES = {"groove": ("律动", _groove), "robot": ("机器人舞", _robot), "steps": ("踏点", _steps), "kungfu": ("功夫", _kungfu)}


class Dance(KeyframeMotion):
    name = "dance"

    def __init__(self, gait, params: DanceParams | None = None):
        p = self.p = params or DanceParams()
        if p.routine not in DANCES:
            raise ValueError(f"unknown dance {p.routine}; known: {sorted(DANCES)}")
        if not 0.5 <= p.tempo <= 1.2:
            raise ValueError("tempo must be within 0.5..1.2")
        if not 0.3 <= p.size <= 1.0:
            raise ValueError("size must be within 0.3..1.0")
        sc = _Score(gait, p.tempo, p.size)
        DANCES[p.routine][1](sc)
        self.k = sc.k                                    # single-leg timing, also for abort()
        super().__init__(gait, sc.segs)
        self.segs = self._speed_limited(self.segs, p.max_speed_radps)
        self.name = f"dance {p.routine}"

    @property
    def duration_s(self) -> float:
        return sum(d for _, d, _ in self.segs)

    def abort(self, *_):
        """Lifted foot down beside the other one first (keeping the shift), then everything home."""
        if self.aborted or self.done:
            return
        cur = self._frame()
        lifted = [s for s in "LR" if cur[s][2] - cur["R" if s == "L" else "L"][2] > 0.003]
        segs = []
        if lifted:
            st = "R" if lifted[0] == "L" else "L"
            down = dict(cur)
            down[lifted[0]] = cur[st]
            segs += [("lower", self.k.lower_s, down), ("settle", self.k.settle_s, down)]
        segs.append(("home", self.k.unshift_s, self._zero()))
        super().abort(segs)


ACTIONS = {"kick": (Kick, KickParams), "dance": (Dance, DanceParams)}


def make_action(name: str, gait, **kw):
    if name not in ACTIONS:
        raise ValueError(f"unknown action {name}; known: {sorted(ACTIONS)}")
    if not getattr(gait, "six_dof", False):
        raise ValueError(f"{name} needs the 6-DoF legs (ankle roll): the 8-DoF legs cannot stand on one foot")
    cls, pcls = ACTIONS[name]
    p = pcls()
    p.update(**kw)
    return cls(gait, p)
