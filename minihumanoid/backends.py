"""Hardware and simulation backends with one interface:

    read()  -> {joint: {pos (rad), temp, load (%), voltage, error, ok}}
    write(targets {joint: rad})
    torque(on) -> on: dict of the pose now held; off: None
    tick(dt, deadline)   real: sleep to the deadline; sim: advance physics (and optionally keep real time)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

from .feetech import BusError, FeetechBus, FakeBus, REG_TORQUE_ENABLE


ARM_HOME_STEP = 10            # ticks per control tick towards the arm home: 10 * 50 Hz = 500 ticks/s = 44 deg/s
ARM_HOME_MAX_TRAVEL = 1400    # ticks (123 deg): further than this from the home at torque-on = something is wrong, hold instead
# 11-25 arm swing (policies trained with variant arm_swing; meta arm_swing): the arm goals follow the gait clock around the
# recorded home.  Same slew as the training / SimBackend (1.57 rad/s = 1024 ticks/s), offsets clamped.
ARM_SWING_STEP = 21           # ticks per control tick (50 Hz)
ARM_SWING_MAX = 400           # ticks (35 deg) from the recorded home, whatever the policy file says
ARM_SWING_RADPS = 1.57        # SimBackend: slew of the arm spring reference
# 11-28 (user: the dance models move far too little): a FULL-BODY DANCE policy (meta gait_ref pry_fbdance_*: arm reference
# checked for limits / clearance / speed by its generator) drives the arms through the arm-dance range instead of the
# walking swing's +-35 deg - the four K1 dances asked for 38..174 deg of arm travel and got 35 on the robot.
ARM_WIDE_STEP = 36            # ticks per control tick = 2.76 rad/s (arm servos measured 2.4..2.8 rad/s on 45 deg steps)
ARM_WIDE_RADPS = 2.76         # SimBackend: the same
# 11-26 arm jog (finding each arm servo's direction, cfg.arm_swing_sign): ONE arm servo leaves its home by a few degrees for
# a moment and comes back; its load is read every 5th tick and the jog is dropped above ARM_JOG_LOAD
ARM_JOG_MAX = 170             # ticks (15 deg)
ARM_HOME_SHIFT_MAX = 350      # ticks (31 deg) per call of shift_arm_home
# 11-26 arm dance (rl/make_pry_dance.py: 50 Hz arm trajectory, rad from 'arm hanging down', checked for limits / speed /
# self-collision / standing): one sample per control tick, goal = recorded home + sign * q
ARM_DANCE_STEP = 30           # ticks per control tick: the generator's 1.8 rad/s is 23.5, this only catches a jump
ARM_DANCE_MAX = 1750          # ticks (154 deg) from the recorded home
ARM_JOG_SECONDS = 4.0
ARM_JOG_LOAD = 35.0           # % (an arm pushed into the body)
# 12-08 (robot No. 4: a knock in 'hello', then the whole servo bus died 11 s into 'party'; the arms had NO load limit while
# dancing - only the jog had one): every tick one arm servo (round robin) reports position + load in one read; the same
# servo at >= ARM_DANCE_LOAD on two reads in a row, or not answering twice, stops the dance (arms creep back to the home).
ARM_DANCE_LOAD = 60.0         # % of the servo's maximum torque
# 12-08 (user: dances with the head moving too, singing along): a dance may carry head columns (cfg.head_servo_ids, e.g.
# 'head_pitch'), direction from cfg.head_dance_sign (robot No. 4: +1 = tick up = head UP, checked by the user with the jog
# 16:36).  Kept small: the head has no measured range.
HEAD_DANCE_MAX = 200          # ticks (17.6 deg) from the recorded home


def dance_from_home(joint_names, q, home_from_hanging: dict, step_ticks: float = ARM_DANCE_STEP / 2) -> list:
    """12-08 robot No. 4: the dances are rad from 'arm hanging down', but No. 4's recorded arm home is the model's arm STAND
    (cfg.arm_home_from_jig: shoulder roll +-8, elbow -25 deg from the jig's hanging pose).  Played as they are, every pose
    came out with the elbow 25 deg and the shoulder 8 deg further.  Returns the trajectory relative to the recorded home:
    q - home_from_hanging, with a cosine lead-in from the home to the first pose and a lead-out back to the home (the dance
    starts and ends hanging, i.e. away from this home), each sample step <= step_ticks.  No entry -> q unchanged."""
    s = [float(home_from_hanging.get(n, 0.0) or 0.0) for n in joint_names]
    rows = [[float(v) for v in row] for row in q]
    if not rows or not any(s):
        return rows
    rows = [[v - sk for v, sk in zip(row, s)] for row in rows]
    step = step_ticks * 2 * math.pi / 4096.0

    def ramp(a, b):
        d = max(abs(y - x) for x, y in zip(a, b))
        n = max(1, math.ceil(math.pi / 2 * d / step))        # a cosine ramp's steepest step is pi/2 x the mean step
        return [[x + (y - x) * (1 - math.cos(math.pi * i / n)) / 2 for x, y in zip(a, b)] for i in range(1, n)]

    zero = [0.0] * len(s)
    return [zero] + ramp(zero, rows[0]) + rows + ramp(rows[-1], zero) + [zero]


class ServoBackend:
    kind = "servo"

    def __init__(self, cfg, bus: FeetechBus, speed_ticks: int = 0, acc: int = 0):
        self.cfg = cfg
        self.bus = bus
        self.speed = speed_ticks          # 0 = servo maximum; goals are refreshed every tick anyway
        self.acc = acc
        self.enabled = False
        self.fails = 0
        self.torque_flags: dict[int, int | None] = {i: None for i in cfg.ids}   # last read REG_TORQUE_ENABLE per servo
        self._n = 0
        self.hold_goal: dict[int, int] = {}       # 11-20 arm servos (cfg.hold_ids): ticks they hold while torque is on
        # 11-24 arm home (user: the arms were never calibrated - one hung, one stuck out): ticks recorded with the arms
        # posed by hand (record_arm_home, torque off) in <config dir>/arm_home.json.  At torque-on the arms still lock
        # where they are (no jump), then walk to the home at ARM_HOME_STEP ticks per write and hold it.
        self.hold_home: dict[int, int] = {}
        self.hold_home_at = ""
        self.hold_skipped: list[int] = []         # home further than ARM_HOME_MAX_TRAVEL from the present pose: left held
        self.arm_dest: dict[int, int] = {}        # 11-25 arm swing: where each arm servo is heading this tick (write_arms)
        self.arm_jog: dict = {}                   # 11-26 one arm servo off its home for a moment (arm_jog_start)
        self.dance: dict = {}                     # 11-26 arm dance being played (dance_start): name, per-servo tick offsets, index
        self.dance_last: dict = {}
        self.arm_jog_last: dict = {}
        self.motion_regs: dict[int, dict] = {}    # 11-26 read once by the controller before its loop starts (read only)
        self.load_arm_home()

    def read_motion_regs(self) -> dict[int, dict]:
        """READ ONLY, call while nothing else uses the bus: what caps the servos' acceleration?  One failed read skips the servo."""
        out = {}
        for sid in list(self.cfg.ids) + [int(i) for i in (getattr(self.cfg, "hold_ids", []) or []) if i not in self.cfg.ids]:
            try:
                out[sid] = self.bus.motion_regs(sid)
            except (BusError, IndexError):
                continue
        self.motion_regs = out
        return out

    def read(self) -> dict:
        try:
            raw = self.bus.read_states(self.cfg.ids)
        except BusError:
            raw = {}
        self._n += 1
        if self._n % 25 == 0:                                   # 2 Hz: the 11-byte block has no torque-enable byte
            self.poll_torque_flags()
        out = {}
        for j in self.cfg.joints:
            r = raw.get(j.servo_id)
            if r is None:
                continue
            out[j.name] = dict(pos=j.to_rad(r["pos"]), tick=r["pos"], temp=r["temp"], load=r["load"], voltage=r["voltage"],
                               error=r["error"], speed=j.sign * r["speed"] * 2 * math.pi / 4096.0, ok=True,   # steps/s -> rad/s, joint sign

                               torque=self.torque_flags.get(j.servo_id))
        return out

    def poll_torque_flags(self) -> dict[int, int | None]:
        for sid in self.cfg.ids:
            try:
                self.torque_flags[sid] = self.bus.read_u8(sid, REG_TORQUE_ENABLE)
            except BusError:
                self.torque_flags[sid] = None
        return self.torque_flags

    def write(self, targets: dict) -> None:
        if not self.enabled:
            return
        goals = self.cfg.ticks(targets)
        self._arm_jog_tick()
        self._dance_guard()
        for sid, home in self.hold_home.items():                # arms: creep to the recorded home (or the swing goal), hold it
            g = self.hold_goal.get(sid)
            dest, step = (self.arm_dest[sid], ARM_WIDE_STEP if getattr(self, "arm_wide", False) else ARM_SWING_STEP) if sid in self.arm_dest else (home, ARM_HOME_STEP)
            if self.arm_jog.get("sid") == sid:
                dest, step = self.arm_jog["dest"], ARM_HOME_STEP
            if self.dance and sid in self.dance["off"]:
                dest, step = home + self.dance["off"][sid][self.dance["i"]], ARM_DANCE_STEP
            if g is not None and g != dest and sid not in self.hold_skipped:
                self.hold_goal[sid] = g + max(-step, min(step, dest - g))
        if self.dance:                                          # one sample per tick; after the last one the arms creep home
            self.dance["i"] += 1
            if self.dance["i"] >= self.dance["n"]:
                self.dance_last = dict(name=self.dance["name"], end="done", samples=self.dance["n"], peak_load=self._dance_peaks())
                self.dance = {}
        goals.update(self.hold_goal)                            # arms: re-send the held pose every tick
        self.bus.sync_write_goals(goals, self.speed, self.acc)

    def confirm_temp(self, name: str, sync_temp: float, limit: float) -> float:
        """The 11-byte sync read returns a dirty temperature byte on a turning servo (measured 11-01: 4 % of reads 40..92 C
        at 33 C real); the single-register read is clean.  Re-read before anyone acts on a high value."""
        from .calibration import confirmed_temp
        return confirmed_temp(self.bus, self.cfg.joint(name).servo_id, int(sync_temp), limit)

    def torque(self, on: bool):
        if on:
            hold = list(getattr(self.cfg, "hold_ids", []) or [])
            if hold:                                              # arms first: a missing arm servo -> nothing goes on
                self.hold_goal = dict(self.bus.preload_and_enable(hold))
            try:
                held = self.bus.preload_and_enable(self.cfg.ids)  # raises -> stays off
            except BusError:
                if hold:
                    self.torque_off_verified()
                    self.hold_goal = {}
                raise
            self.hold_skipped = [i for i, h in self.hold_home.items()
                                 if i in self.hold_goal and abs(h - self.hold_goal[i]) > ARM_HOME_MAX_TRAVEL]
            self.enabled = True
            return self.cfg.rads(held)
        self.enabled = False
        self.hold_goal = {}
        self.arm_dest = {}
        self.arm_jog = {}
        self.dance_stop("torque off")
        still_on = self.torque_off_verified()
        if still_on:
            raise BusError(f"torque still ON after 3 attempts on ids {still_on}")
        return None

    # ---------------------------------------------------------------- arm home (cfg.hold_ids)
    def arm_home_file(self) -> Path | None:
        src = getattr(self.cfg, "source", "")
        return Path(src).parent / "arm_home.json" if src else None

    def load_arm_home(self) -> None:
        f = self.arm_home_file()
        hold = [int(i) for i in (getattr(self.cfg, "hold_ids", []) or [])]
        self.hold_home, self.hold_home_at = {}, ""
        if not hold or f is None or not f.exists():
            return
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            home = {int(k): int(v) for k, v in d.get("ticks", {}).items()}
        except (ValueError, TypeError, OSError):
            return
        if sorted(home) == sorted(hold) and all(0 <= v < 4096 for v in home.values()):   # a partial file is not used
            self.hold_home, self.hold_home_at = home, str(d.get("created", ""))

    def record_arm_home(self, center: bool = True) -> dict:
        """The pose the arms are in NOW becomes their home (torque must be off: the user posed them by hand).
        Every arm servo is read 3 times and must agree within 8 ticks; any failed read -> nothing is saved."""
        hold = [int(i) for i in (getattr(self.cfg, "hold_ids", []) or [])]
        if not hold:
            raise BusError("this robot has no arm servos (hold_ids)")
        if self.enabled:
            raise BusError("torque is on: switch to off, pose the arms by hand, then record")
        before, offsets, failed = {}, {}, []
        for sid in hold:                                              # every servo must answer before anything is written
            r = [self.bus.read_pos(sid) for _ in range(3)]            # raises BusError -> nothing saved
            if max(r) - min(r) > 8:
                raise BusError(f"id {sid}: unstable position readings {r}; nothing saved")
            before[sid] = sorted(r)[1]
        if center:
            # 11-24: the first recording read 31 and 4077 on the two shoulder-roll servos - 3 deg from the encoder wrap,
            # one push across it and the servo runs the long way round.  Servo offset (EEPROM, verified, restored on
            # failure) so the home reads 2048: +-180 deg of margin, the same centring the leg servos got.
            for sid in hold:
                try:
                    offsets[sid] = list(self.bus.center_here(sid))
                except BusError as e:                                 # servos centred before this one already read differently:
                    failed.append(f"{e}")                             # the home is still saved from what they read NOW
        ticks = {}
        for sid in hold:
            r = [self.bus.read_pos(sid) for _ in range(3)]
            if max(r) - min(r) > 8:
                raise BusError(f"id {sid}: unstable position readings {r} after centring; nothing saved")
            ticks[sid] = sorted(r)[1]
        # 12-07 robot No. 4: the calibration jig holds the arms at 0 deg (straight down, elbow straight) while the model's arm
        # stand is roll +-8 / elbow -25 deg.  arm_home_from_jig (robot json, joint -> rad of the stand pose measured from the
        # jig pose) moves the recorded home there in the same click, through the verified arm_swing_sign.  Robots without the
        # key record the pose as posed by hand, as before.
        jig = getattr(self.cfg, "arm_home_from_jig", {}) or {}
        jig_shift = {}
        if jig:
            sign, ids = getattr(self.cfg, "arm_swing_sign", {}) or {}, getattr(self.cfg, "arm_servo_ids", {}) or {}
            for n, rad in jig.items():
                if str(n).startswith("_") or n == "note":
                    continue
                sid, sg = ids.get(n), sign.get(n)
                if sid not in ticks or sg not in (1, -1):
                    raise BusError(f"arm_home_from_jig: {n} has no arm servo id / verified sign; nothing saved")
                dv = int(round(sg * float(rad) * 4096.0 / (2 * math.pi)))
                if abs(dv) > ARM_HOME_SHIFT_MAX or not 300 <= ticks[sid] + dv <= 3796:
                    raise BusError(f"arm_home_from_jig: {n} {dv:+d} ticks from {ticks[sid]} out of range; nothing saved")
                jig_shift[sid] = dv
            for sid, dv in jig_shift.items():
                ticks[sid] += dv
        created = time.strftime("%Y-%m-%d %H:%M:%S")
        f = self.arm_home_file()
        if f is not None:
            if f.exists():
                f.with_name(f"arm_home.before_{time.strftime('%m%d_%H%M%S')}.json").write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
            f.write_text(json.dumps(dict(created=created, ticks={str(k): v for k, v in ticks.items()},
                                         before_centring={str(k): v for k, v in before.items()},
                                         servo_offset_old_new={str(k): v for k, v in offsets.items()},
                                         jig_to_stand_ticks={str(k): v for k, v in jig_shift.items()}), indent=1) + "\n", encoding="utf-8")
            back = {int(k): int(v) for k, v in json.loads(f.read_text(encoding="utf-8"))["ticks"].items()}
            if back != ticks:
                raise BusError("arm_home.json read back differently; not used")
        self.hold_home, self.hold_home_at = dict(ticks), created
        if failed:
            raise BusError(f"home saved {ticks}, but not every servo could be centred: {'; '.join(failed)}")
        return dict(created=created, ticks=ticks, before_centring=before, servo_offset_old_new=offsets, deg_from_centre={k: round((v - 2048) * 360.0 / 4096, 1) for k, v in ticks.items()})

    def write_arms(self, targets: dict | None, stand: dict | None = None, wide: bool = False) -> bool:
        """11-25 arm swing (wide=True: a full-body dance policy, offsets up to ARM_DANCE_MAX at ARM_WIDE_STEP).  targets / stand: joint name -> rad in the model's convention (PolicyRunner.arm_targets /
        arm_stand); None = back to the recorded home.  The servo goal = recorded home + sign * (target - stand): the
        home the user posed by hand IS the stand pose, so no arm zero calibration is needed - only the direction of each
        servo (cfg.arm_swing_sign, verified on the robot).  Refuses (arms keep holding the home, returns False) without
        verified signs, without a complete recorded home, or while an arm was left where it was at torque-on."""
        sign, ids = getattr(self.cfg, "arm_swing_sign", {}) or {}, getattr(self.cfg, "arm_servo_ids", {}) or {}
        if targets is None or stand is None or not sign or not self.hold_home or self.hold_skipped:
            self.arm_dest = {}
            return False
        dest = {}
        for n, v in targets.items():
            sid, sg = ids.get(n), sign.get(n)
            if sid not in self.hold_home or sg not in (1, -1) or n not in stand or not math.isfinite(v):
                self.arm_dest = {}
                return False
            off = int(round(sg * (float(v) - float(stand[n])) * 4096.0 / (2 * math.pi)))
            mx = ARM_DANCE_MAX if wide else ARM_SWING_MAX
            dest[sid] = self.hold_home[sid] + max(-mx, min(mx, off))
        self.arm_dest = dest
        self.arm_wide = bool(wide)
        return True

    def shift_arm_home(self, deltas: dict) -> dict:
        """11-26 (user: 'I do not know what 8 and 25 degrees look like - move the servos to the trained arm pose yourself'):
        the recorded home of some arm servos moves by `deltas` ticks (servo id -> ticks, each within +-ARM_HOME_SHIFT_MAX) and
        is saved in arm_home.json (the old file is kept); the arms creep there at 44 deg/s.  The servo EEPROM is not touched."""
        if not self.hold_home:
            raise BusError("no recorded arm home to shift")
        if self.arm_jog or self.arm_dest:
            raise BusError("arm home shift refused: a jog or the arm swing is active")
        new = dict(self.hold_home)
        for sid, dv in deltas.items():
            sid, dv = int(sid), int(dv)
            if sid not in new or abs(dv) > ARM_HOME_SHIFT_MAX or not 300 <= new[sid] + dv <= 3796:
                raise BusError(f"arm home shift refused: id {sid} by {dv} ticks (within +-{ARM_HOME_SHIFT_MAX}, home stays in 300..3796)")
            new[sid] += dv
        created = time.strftime("%Y-%m-%d %H:%M:%S")
        f = self.arm_home_file()
        if f is not None:
            old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            if f.exists():
                f.with_name(f"arm_home.before_{time.strftime('%m%d_%H%M%S')}.json").write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
            old.update(created=created, ticks={str(k): v for k, v in new.items()})
            old.setdefault("shifts", []).append(dict(at=created, deltas={str(k): int(v) for k, v in deltas.items()}))
            f.write_text(json.dumps(old, indent=1) + chr(10), encoding="utf-8")
            back = {int(k): int(v) for k, v in json.loads(f.read_text(encoding="utf-8"))["ticks"].items()}
            if back != new:
                raise BusError("arm_home.json read back differently; home not changed")
        self.hold_home, self.hold_home_at = new, created
        return dict(created=created, ticks=dict(new))

    def dance_start(self, name: str, joint_names: list, q) -> dict:
        """11-26: play an arm dance.  q: (N, len(joint_names)) rad per control tick, 0 = the arm's recorded home, the model's
        sign convention.  Needs torque on, a complete recorded home and verified arm_swing_sign; one dance at a time.
        12-08: head columns (cfg.head_servo_ids names) with cfg.head_dance_sign, at most HEAD_DANCE_MAX from the home."""
        sign = {**(getattr(self.cfg, "arm_swing_sign", {}) or {}), **(getattr(self.cfg, "head_dance_sign", {}) or {})}
        heads = {k: v for k, v in (getattr(self.cfg, "head_servo_ids", {}) or {}).items() if k != "note"}
        ids = {**(getattr(self.cfg, "arm_servo_ids", {}) or {}), **heads}
        if not self.enabled or not self.hold_home or self.hold_skipped:
            raise BusError("dance refused: torque off, no recorded arm home, or an arm was left where it was")
        if self.dance or self.arm_jog or self.arm_dest:
            raise BusError("dance refused: a dance, a jog or the arm swing is active")
        jig = {k: v for k, v in (getattr(self.cfg, "arm_home_from_jig", {}) or {}).items() if k != "note"}
        q = dance_from_home(joint_names, q, jig)                # 12-08: home = arm stand on robot No. 4, not 'hanging'
        off = {}
        for k, n in enumerate(joint_names):
            sid, sg = ids.get(n), sign.get(n)
            if sid not in self.hold_home or sg not in (1, -1):
                raise BusError(f"dance refused: arm joint {n!r} has no verified direction / home")
            vals = [float(row[k]) for row in q]
            if not vals or not all(math.isfinite(v) for v in vals):
                raise BusError("dance refused: empty or non-finite trajectory")
            col = [int(round(sg * v * 4096.0 / (2 * math.pi))) for v in vals]
            h = self.hold_home[sid]
            cap = HEAD_DANCE_MAX if n in heads else ARM_DANCE_MAX
            if max(abs(v) for v in col) > cap or h + min(col) < 150 or h + max(col) > 3946:
                raise BusError(f"dance refused: {n} leaves +-{cap} ticks from its home or the encoder range")
            if abs(col[0]) > ARM_DANCE_STEP * 4 or max(abs(b - a) for a, b in zip(col, col[1:] + col[-1:])) > ARM_DANCE_STEP:
                raise BusError(f"dance refused: {n} does not start at the home or jumps more than {ARM_DANCE_STEP} ticks in one tick")
            off[sid] = col
        self.dance = dict(name=str(name), off=off, i=0, n=len(next(iter(off.values()))),
                          peak={sid: 0.0 for sid in off}, hot={sid: 0 for sid in off}, mute={sid: 0 for sid in off}, k=0)
        self.dance_last = {}
        return dict(name=str(name), samples=self.dance["n"], seconds=round(self.dance["n"] / 50.0, 1))

    def dance_stop(self, why: str = "stopped") -> None:
        if self.dance:
            self.dance_last = dict(name=self.dance["name"], end=why, samples=self.dance["i"], peak_load=self._dance_peaks())
        self.dance = {}

    def arm_remaining_ticks(self) -> float:
        """12-14: how far (ticks, the arm servo furthest away) the commanded arms still are from their recorded home - the
        controller lets a stopped dance's leg compensation go back in step with the arms (Controller._dance_legs)"""
        return float(max((abs(g - self.hold_home[sid]) for sid, g in self.hold_goal.items()
                          if sid in self.hold_home and sid not in self.hold_skipped), default=0))

    def arm_pose(self) -> dict:
        """12-14: the commanded arm pose in the model convention (rad, 0 = hanging) = arm_home_from_jig + sign * (goal - home)
        - the inverse of dance_start's mapping; Controller._dance_legs balances a stopped dance on it (arm_com.py)"""
        sign = getattr(self.cfg, "arm_swing_sign", {}) or {}
        jig = {k: v for k, v in (getattr(self.cfg, "arm_home_from_jig", {}) or {}).items() if k != "note"}
        out = {}
        for n, sid in (getattr(self.cfg, "arm_servo_ids", {}) or {}).items():
            if n == "note" or sid not in self.hold_home or sid not in self.hold_goal or sign.get(n) not in (1, -1):
                continue
            out[n] = float(jig.get(n, 0.0)) + sign[n] * (self.hold_goal[sid] - self.hold_home[sid]) * 2 * math.pi / 4096.0
        return out

    def _dance_peaks(self) -> dict:
        names = {v: k for k, v in {**(getattr(self.cfg, "arm_servo_ids", {}) or {}),
                                   **(getattr(self.cfg, "head_servo_ids", {}) or {})}.items() if k != "note"}
        return {names.get(sid, str(sid)): round(v, 1) for sid, v in (self.dance.get("peak") or {}).items()}

    def _dance_guard(self) -> None:
        """12-08: arm load limit while dancing (ARM_DANCE_LOAD).  One arm servo per tick: present position, speed and load in
        one 6-byte read (registers 56..61); stops the dance on two over-limit or two missing answers in a row of one servo."""
        d = self.dance
        if not d:
            return
        sids = sorted(d["off"])
        sid = sids[d["k"] % len(sids)]
        d["k"] += 1
        try:
            p = self.bus.read(sid, 56, 6)[1]
            load = ((p[4] | (p[5] << 8)) & 0x3FF) / 10.0        # 0.1 %, bit 10 = direction
            d["mute"][sid] = 0
        except (BusError, IndexError):
            d["mute"][sid] += 1
            if d["mute"][sid] >= 2:
                self.dance_stop(f"arm servo {sid} did not answer twice: dance stopped, arms back to the home")
            return
        d["peak"][sid] = max(d["peak"][sid], load)
        d["hot"][sid] = d["hot"][sid] + 1 if load >= ARM_DANCE_LOAD else 0
        if d["hot"][sid] >= 2:
            self.dance_stop(f"arm servo {sid} load {load:.0f} % >= {ARM_DANCE_LOAD:.0f} % twice (arm blocked / hit the body): "
                            f"dance stopped, arms back to the home")

    def arm_jog_start(self, sid: int, offset: int, seconds: float = 2.0) -> dict:
        """11-26: arm servo sid goes to its recorded home + offset ticks (at 44 deg/s), stays, and returns after `seconds`.
        Torque must be on; one servo at a time; refused without a recorded home."""
        sid, offset = int(sid), int(offset)
        if not self.enabled or sid not in self.hold_home or sid in self.hold_skipped or sid not in self.hold_goal:
            raise BusError(f"arm jog refused: torque off, or id {sid} has no recorded home / was left where it was")
        if self.arm_jog or self.arm_dest:
            raise BusError("arm jog refused: another jog or the arm swing is active")
        if not 0 < abs(offset) <= ARM_JOG_MAX or not 0.2 <= float(seconds) <= ARM_JOG_SECONDS:
            raise BusError(f"arm jog refused: offset within +-{ARM_JOG_MAX} ticks (not 0), 0.2..{ARM_JOG_SECONDS} s")
        self.arm_jog = dict(sid=sid, dest=self.hold_home[sid] + offset, offset=offset, until=time.monotonic() + float(seconds), n=0, peak=0.0, far=0)
        self.arm_jog_last = {}
        return dict(sid=sid, offset=offset, seconds=float(seconds))

    def _arm_jog_tick(self) -> None:
        j = self.arm_jog
        if not j:
            return
        j["n"] += 1
        end = ""
        if j["n"] % 5 == 0:
            try:
                raw = self.bus.read_u16(j["sid"], 60)                # present load, 0.1 %, bit 10 = sign
                load = (raw & 0x3FF) / 10.0
                j["peak"] = max(j["peak"], load)
                pos = self.bus.read_pos(j["sid"])
                if abs(pos - self.hold_home[j["sid"]]) > abs(j["far"]):
                    j["far"] = pos - self.hold_home[j["sid"]]
                if load >= ARM_JOG_LOAD:
                    end = f"load {load:.0f} % >= {ARM_JOG_LOAD:.0f} %: back to the home"
            except BusError:
                end = "arm servo did not answer: back to the home"
        if not end and time.monotonic() >= j["until"]:
            end = "done"
        if end:
            self.arm_jog_last = dict(sid=j["sid"], offset=j["offset"], end=end, peak_load=round(j["peak"], 1), moved_ticks=j["far"])
            self.arm_jog = {}

    def arm_status(self) -> dict:
        return dict(hold_ids=list(getattr(self.cfg, "hold_ids", []) or []), home=dict(self.hold_home), home_recorded=self.hold_home_at,
                    goal=dict(self.hold_goal), skipped=list(self.hold_skipped), swing=dict(self.arm_dest),
                    swing_sign=dict(getattr(self.cfg, "arm_swing_sign", {}) or {}),
                    names={**{str(v): k for k, v in (getattr(self.cfg, "arm_servo_ids", {}) or {}).items()},
                           **{str(v): k for k, v in (getattr(self.cfg, "head_servo_ids", {}) or {}).items()},
                           **{str(v): k for k, v in (getattr(self.cfg, "gripper_servo_ids", {}) or {}).items()}},
                    jog=dict(self.arm_jog), jog_last=dict(self.arm_jog_last),
                    dance=dict(name=self.dance["name"], i=self.dance["i"], n=self.dance["n"]) if self.dance else {},
                    dance_last=dict(self.dance_last))

    def torque_off_verified(self, attempts: int = 3) -> list[int]:
        """Torque off on every servo, read REG_TORQUE_ENABLE back, retry the ones still on.  Returns ids still on.
        (11-01: the web 卸力 looked accepted but the legs stayed locked; the old code swallowed bus errors silently.)"""
        pending = list(self.cfg.ids) + [i for i in (getattr(self.cfg, "hold_ids", []) or []) if i not in self.cfg.ids]
        for _ in range(attempts):
            for sid in pending:
                try:
                    self.bus.torque(sid, False)
                except BusError:
                    pass
            time.sleep(0.02)
            still = []
            for sid in pending:
                try:
                    v = self.bus.read_u8(sid, REG_TORQUE_ENABLE)
                except BusError:
                    v = None
                self.torque_flags[sid] = v
                if v != 0:
                    still.append(sid)
            pending = still
            if not pending:
                break
        return pending

    def tick(self, dt: float, deadline: float) -> None:
        rem = deadline - time.monotonic()
        if rem > 0:
            time.sleep(rem)

    def close(self):
        self.bus.close()


# STS3215 joint/actuator model for the simulator.  The RoboForge MJCF estimates the rotor inertia with an outer-rotor
# BLDC law applied to the WHOLE 55 g servo (armature 0.268 kg m^2: the joint could only accelerate at 11 rad/s^2 and no
# fast gait could exist in simulation).  These are identified values for the STS3215 (Open Duck Mini / Rhoban BAM
# identification, same servo): armature ~0.028, viscous 0.6 Nms/rad, Coulomb 0.05 Nm, firmware P gain ~ 17.8 Nm/rad.
# The gait is validated over a stiffness range (kp 17.8 .. 58.8) because the real gain at 12 V is not measured yet.
# "sts3215_real": identified on the 12-joint robot 11-03 (walk vx 0.6, period 0.69 s, fit of the logged targets/positions
# at the gait frequency).  The weight-bearing pitch chain (hip_pitch/knee/ankle_pitch) lags 196..232 ms at 73..81 % of the
# commanded amplitude, the roll joints 105..110 ms at ~92 %; "sts3215" (uniform, 85 ms, 100 %) is far too stiff - with it
# the old gait walked in simulation while the real robot marched on the spot (the swing foot lifted 2-3 mm, not 22).
# Keys: the roll/yaw servo + optional "pitch" (servo for the pitch chain), "latency_ticks", "pitch_extra_latency_ticks".
PITCH_CHAIN = ("hip_pitch", "knee", "ankle_pitch")
SERVO_MODELS = {
    "design": None,                                                  # whatever the MJCF says
    "sts3215": dict(armature=0.028, damping=0.6, frictionloss=0.052, kp=17.8, kv=0.0),
    "sts3215_stiff": dict(armature=0.028, damping=0.6, frictionloss=0.052, kp=40.0, kv=0.0),
    "sts3215_real": dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                         pitch=dict(armature=0.028, damping=0.6, frictionloss=0.05, kp=9.0, kv=0.0), pitch_extra_latency_ticks=3),
    # 11-05 23:08 first real RL walk: fitted by rl/fit_servo_model.py on logs/run_20261105_225306.csv (open-loop replay of
    # the policy targets, 50 ticks): the servo HOLDS stiff (kp 45, no sag) but answers late - 120 ms unloaded, 200 ms on
    # the loaded pitch chain.  Joint rms 3.7 / 1.5 deg, IMU pitch rms 2.7 deg (sts3215_real: 3.4 / 1.7 / 5.0).  This is the
    # sim-to-sim acceptance model from now on: it2999 passed on sts3215_real and fell on the robot within a second.
    "sts3215_fit1105": dict(armature=0.028, damping=0.6, frictionloss=0.05, kp=45.0, kv=0.0, latency_ticks=6, stall_nm=1.9,
                            pitch=dict(armature=0.028, damping=0.6, frictionloss=0.05, kp=45.0, kv=0.0), pitch_extra_latency_ticks=4),
    # 11-06 04:10 re-fit of the same log with the identified stall (1.9 N.m): roll/yaw 60 ms, pitch chain 140 ms, kp 45,
    # damping 1.0 (score 5.3 vs 5.8 for the 2.94 N.m fit).  Acceptance model from now on (sim2sim default).
    "sts3215_fit1105b": dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=45.0, kv=0.0, latency_ticks=3, stall_nm=1.9,
                             pitch=dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=45.0, kv=0.0), pitch_extra_latency_ticks=4),
    # 11-07: re-fit on 20 s of real WALKING (rl/fit_servo_walk.py, logs/real_1107 run_20261107_120455 t0 815, s2 52 s walk):
    # kp 17.8 everywhere, NO extra pitch-chain latency, 1 tick latency.  Joint RMS 0.92 deg (validation windows 0.90 / 0.92;
    # sts3215_real 2.1, fit1105b 1.4).  fit1105b was fitted on 60 ticks right after take-over and its pitch chain is
    # ~100 ms too slow: open-loop replay of that real 52 s walk fell after 7.6 s.  Acceptance model from now on.
    "sts3215_fit1107": dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=1, stall_nm=1.9,
                            pitch=dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    # 11-11: Feetech firmware speed profile (profile_torque) fitted on the hanging step test of id 8 (10 / 20 / 30 deg:
    # dead / t63 / t90 / peak within ~10-50 ms and 0.1 rad/s) and checked on the 11-07 real walk replay (joint RMS 0.84
    # deg on three windows, fit1107 0.92).  Datasheet speed (4.71 rad/s no-load) and the identified 1.9 N.m stall, no
    # torque discount; tiny passive damping (the gearbox), the "damping" lives in the speed loop inside the cap.
    "sts3215_fw1111": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=3, stall_nm=1.9,
                           no_load_radps=4.71, profile=dict(acc=5.0, kw=3.0, k_hold=60.0),
                           pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    # 11-11 evening: fw1111 failed the robot's SUCCESSES - s2 it2999 (11-07: 6 walks, 0 falls) fell 3/3 within 6 s
    # untugged, and the 11-08 tug rate was 39 s per fall vs the real 67.  Re-fitted on closed-loop outcomes
    # (rl/servo_closed_loop_probe.py, rl/sim_model_hazard.py) + the walk replay (rl/servo_replay_compare.py): 1 tick (20 ms)
    # and speed loop kw 4.5 -> 11-07 untugged s2 0/6, s42 2/6 (real 0/6, 2/6); 11-08 tugged 68 s per fall (real 67), all
    # 12 real failures fail; replay joint rms 0.60-0.66 deg (fw1111 0.82-0.85).  Not matched: the hanging id-8 step dead
    # time (sim 40-60 ms vs measured 74-100 ms; the step tool's own read-back is suspected, unproven) and X44 5600 (sim
    # 31 s per fall vs real 120).  Judge model from now on; Isaac token servo_fw2.
    "sts3215_fw1111b": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=1, stall_nm=1.9,
                            no_load_radps=4.71, profile=dict(acc=5.0, kw=4.5, k_hold=60.0),
                            pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    # 11-22: re-fit on robot No. 2's 11-19 real walks (policy targets pinned at the board's 90 deg/s slew for 30-60 % of the
    # time on knee / ankle pitch).  fw1111b turns round the instant the error changes sign; the real servo keeps going
    # ~180 ms and keeps the amplitude (knee / ankle pitch tgt->pos lag 250-280 ms, fw1111b 108).  New state: the firmware's
    # speed command ramps at acc_up rad/s^2 (SimBackend.tick), which also explains the hanging step dead time growing with
    # the step (72 / 90 / 100 ms).  acc_up is a compromise between three data sets:
    #   open-loop replay (pelvis held) alone wants 8 (knee + ankle pitch rms 8.1 -> 1.2 deg on the held-out 15:16 walk), but
    #   with 8 the model that WALKED on the real robot that day (P04_d it1800, minutes, no fall) falls within 3 s closed loop;
    #   the hanging step curves want 11-12;  with 10 P04_d it1800 walks 60 s, gyro RMS 59 deg/s, max tilt 19-20 deg (real
    #   44-68 deg/s, 16-24 deg; fw1111b 18 deg/s, 5 deg), replay rms 4.0 deg (fw1111b 8.1), step curve error 0.033 (0.177).
    # NOT the default anywhere: judge with PRY_SERVO=sts3215_fw1122.
    "sts3215_fw1122": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                           no_load_radps=4.71, profile=dict(acc=7.0, kw=4.5, k_hold=60.0, acc_up=10.0),
                           pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    # 11-24: robot No. 2 WHOLE BODY (2.32 kg), 10 real runs with 5 models: 9 fell after 5-18 s of walking, body pitch gyro
    # 31-48 deg/s.  With fw1122 (ramp 10) none of the F models fell and the pitch gyro was 6-13.  Scan of ramp 5..8 x extra
    # pitch-chain latency 0..3 ticks (scratchpad calib2/cv.py, 8 real cases x 3 starts): ramp 6..8 reproduces every fall at
    # about the real time (F08_l 4-8 s / real 6, F11_d 5-7 / 6, F09_d 10-18 / 16-18, P04_d 2-3 / 3.5), standing stays calm.
    # Not reproduced: A24_d shaking while standing; roll gyro 30-40 (real 22).  The legs-only robot of 11-19 walked for
    # minutes with a model that this ramp fails within seconds - the ramp looks load dependent; these three are for the
    # whole body only.  A model must pass all three (lo / mid / hi) before it goes to the robot.
    "sts3215_fw1124": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                           no_load_radps=4.71, profile=dict(acc=7.0, kw=4.5, k_hold=60.0, acc_up=7.0),
                           pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=2),
    # 12-01 robot No. 3 (leg servos from robot No. 1, battery 11.3 V): fw1122 + 1 control tick of latency + speed-loop
    # damping kw 2.0.  Hung step tests 8 / 15 deg (90 and 269 deg/s slew): dead time 100..120 ms, t63 300, t90 400 ms -
    # fw1122 80 / 280 / 360, this model 100 / 300 / 400; P x0.7..x2 changes nothing unloaded.  Closed loop R16_d it108800
    # (scratchpad r3an/hazard_kw.py, 4 take-over times x 200 s): joystick 1.0 falls 4/4 after 6..20 s (real 28 s), yaw gyro
    # 31..55 (real 36..59); joystick 0.4 walks 200 s 4/4 (real 197 s).  fw1122 (kw 4.5, 40 ms): nothing falls, gyro 1/2..1/3.
    # Robot No. 2 found the same kw on 11-29 (H44).  Not used by robot No. 2's judges (open-closed).
    "sts3215_r3_1201": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=3, stall_nm=1.9,
                            no_load_radps=4.71, profile=dict(acc=11.2, kw=2.0, k_hold=60.0, acc_up=11.5),
                            pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    # 12-03 robot No. 3 walking under load (R51_d it112800, joystick 0.4, robot log 12-03 16:09): joint lag behind the target hip
    # pitch 119 / knee 142 / ankle pitch 119 / hip roll 116 / ankle roll 129 ms.  r3_1201 (latency 3, from the leg-in-air step test):
    # 142 / 170 / 141 / 127 / 143; latency 2: 124 / 152 / 125 / 108 / 126; latency 1: 94 / 130 / 101 / 79 / 106.  Same model, 2 ticks.
    "sts3215_r3_1203": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                            no_load_radps=4.71, profile=dict(acc=11.2, kw=2.0, k_hold=60.0, acc_up=11.5),
                            pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    "sts3215_fw1124_lo": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                              no_load_radps=4.71, profile=dict(acc=7.0, kw=4.5, k_hold=60.0, acc_up=6.0),
                              pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=0),
    "sts3215_fw1124_hi": dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2, stall_nm=1.9,
                              no_load_radps=4.71, profile=dict(acc=7.0, kw=4.5, k_hold=60.0, acc_up=8.0),
                              pitch=dict(armature=0.028, damping=0.03, frictionloss=0.05, kp=17.8, kv=0.0), pitch_extra_latency_ticks=3),
    "sts3215_real_hard": dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2,
                              pitch=dict(armature=0.028, damping=0.6, frictionloss=0.3, kp=9.0, kv=0.0), pitch_extra_latency_ticks=3),
    "sts3215_real_soft": dict(armature=0.028, damping=1.0, frictionloss=0.05, kp=17.8, kv=0.0, latency_ticks=2,
                              pitch=dict(armature=0.028, damping=0.6, frictionloss=0.05, kp=7.0, kv=0.0), pitch_extra_latency_ticks=4),
}


OFFICIAL_NO_LOAD_RADPS = 4.71        # STS3215 (C018) datasheet at 12 V: 0.222 s / 60 deg


def profile_torque(e, w, acc: float, kw: float, k_hold: float, w_top: float = OFFICIAL_NO_LOAD_RADPS):
    """11-11 Feetech servo firmware as measured on the robot (logs/servo_step_1111, id 8 hanging): the peak speed of a
    10 / 20 / 30 deg step is 1.13 / 1.59 / 1.96 rad/s = sqrt(1 : 2 : 3) - a constant-deceleration speed profile
    w_ref = sqrt(2 acc |e|), up to the datasheet no-load speed (the 11-11 runaway with a ~94 deg error ran 4.2-4.6
    rad/s), linear near zero (k_hold / kw rad/s per rad, the holding stiffness is k_hold N.m/rad), then a speed loop
    tau = kw (w_ref - w).  A linear PD cannot draw this: fit1107 (passive damping 1.0) matched small steps but topped
    out at 1.3 rad/s for ANY error."""
    import numpy as np
    a = np.abs(e)
    w_ref = np.sign(e) * np.minimum(np.minimum(np.sqrt(2.0 * acc * a), (k_hold / kw) * a), w_top)
    return kw * (w_ref - w)


class SimBackend:
    """MuJoCo legs model driven exactly like the servos (position actuators, kp from the design)."""
    kind = "sim"

    def __init__(self, cfg, xml_path: str, realtime: bool = False, viewer: bool = False, temp_c: float = 35.0, volt: float = 12.0,
                 motor_model: bool = True, latency_ticks: int = 1, servo_model: str | dict | None = "sts3215_real"):
        """motor_model: STS3215 torque-speed envelope (drive torque falls linearly from stall to 0 at the no-load speed;
        a plain forcerange lets the simulated servo run a fast gait the real one cannot follow).
        latency_ticks: goals reach the servos this many control ticks late (bus round trip + servo loop)."""
        import mujoco
        self.mujoco = mujoco
        self.cfg = cfg
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        if self.m.nkey:
            mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        if isinstance(servo_model, str) and servo_model not in SERVO_MODELS:
            # 11-11: an unknown name used to fall back SILENTLY to the MJCF actuators (a whole probe sweep ran on them)
            raise KeyError(f"unknown servo model {servo_model!r}; known: {sorted(SERVO_MODELS)}")
        sm = SERVO_MODELS.get(servo_model, None) if isinstance(servo_model, str) else servo_model
        self.pitch_extra = 0
        self.extra_joints = PITCH_CHAIN
        if sm:
            if "latency_ticks" in sm:                          # an identified model carries its own bus/servo delay
                latency_ticks = sm["latency_ticks"]
            self.pitch_extra = int(sm.get("pitch_extra_latency_ticks", 0))
            # 11-24: which joints get that extra delay (default the whole pitch chain; ("knee",) = knees only)
            self.extra_joints = tuple(sm.get("extra_latency_joints", PITCH_CHAIN))
            for i in range(self.m.nu):
                j = self.m.actuator_trnid[i, 0]
                dof = self.m.jnt_dofadr[j]
                name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
                s = sm["pitch"] if ("pitch" in sm and name.endswith(PITCH_CHAIN)) else sm
                self.m.dof_armature[dof] = s["armature"]
                self.m.dof_damping[dof] = s["damping"]
                self.m.dof_frictionloss[dof] = s["frictionloss"]
                self.m.actuator_gainprm[i, 0] = s["kp"]
                self.m.actuator_biasprm[i, 1] = -s["kp"]
                self.m.actuator_biasprm[i, 2] = -s["kv"]
        self.servo_model = servo_model
        self.profile = dict(sm["profile"]) if sm and sm.get("profile") else None
        if self.profile is not None:
            self.profile.setdefault("w_top", float(sm.get("no_load_radps", OFFICIAL_NO_LOAD_RADPS)))
        # 11-22 (sts3215_fw1122): the firmware's speed command cannot jump - it ramps at acc_up rad/s^2 (state per actuator)
        self.acc_up = float(self.profile.pop("acc_up", 0.0)) if self.profile is not None else 0.0
        self._wcmd = None
        # 12-07 optional gear backlash (rad, total free play; scalar or {joint-name key: rad}).  The STS3215 encoder sits on
        # the output shaft, so the servo loop cannot see the play: when its torque reverses, the motor first crosses the gap
        # unloaded (at the no-load speed) and the output gets no torque meanwhile.  Off (None) = the old behaviour.
        self._bl_cfg = (sm or {}).get("backlash_rad") if sm else None
        self.backlash = None
        self._bl_side = None
        mujoco.mj_forward(self.m, self.d)
        self.act = {mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(self.m.nu)}
        self.act_qadr = [self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]] for i in range(self.m.nu)]
        self.qadr = {n: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in cfg.names}
        self.gain = self.m.actuator_gainprm.copy()
        self.bias = self.m.actuator_biasprm.copy()
        self.enabled = False
        self.realtime = realtime
        self.temp, self.volt = temp_c, volt
        self.steps_per_tick = None
        self.viewer = None
        if viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
        self.fallen = False
        self.max_tilt = 0.0
        self.max_roll = 0.0
        self.max_pitch = 0.0
        import numpy as np
        self.np = np
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.motor_model = motor_model
        self.dof = np.array([self.m.jnt_dofadr[self.m.actuator_trnid[i, 0]] for i in range(self.m.nu)])
        self.stall = np.array([float((cfg.joint(n).stall_nm if n in cfg.names and cfg.joint(n).stall_nm else self.m.actuator_forcerange[i][1]))
                               for i, n in enumerate(names)])
        self.w0 = np.array([float((cfg.joint(n).no_load_radps if n in cfg.names and cfg.joint(n).no_load_radps else 1e9)) for n in names])
        # 11-06: the design table's 2.94 N.m (30 kg.cm at 12 V) overstates the STS3215 on the robot (identified ~1.9 N.m); with
        # 2.94 a stiff servo model slams at 55 % more torque than the real one and policies that walk at kp 45 fall
        if sm and sm.get("stall_nm"):
            self.stall[:] = float(sm["stall_nm"])
        if sm and sm.get("no_load_radps"):
            self.w0[:] = float(sm["no_load_radps"])
        # 11-08: per-joint stall scaling ({"knee": 0.6, "ankle_pitch": 0.6} matches every actuator whose name contains the
        # key).  Real knee / ankle pitch servos chase a >10 deg error at 0.3-0.5 rad/s, 2-3x slower than fit1107 in the sim.
        # the servo reports load as a share of its FULL stall torque; keep that reference before any per-joint scaling
        self.stall_ref = self.stall.copy()
        for key, sc in ((sm or {}).get("stall_scale") or {}).items():
            for i, n in enumerate(names):
                if key in n:
                    self.stall[i] *= float(sc)
        if self._bl_cfg:
            bl = np.zeros(len(names))
            for i, n in enumerate(names):
                if isinstance(self._bl_cfg, dict):
                    bl[i] = max((float(v) for k, v in self._bl_cfg.items() if k in (n or "")), default=0.0)
                else:
                    bl[i] = float(self._bl_cfg)
            self.backlash = bl / 2.0                   # half play each side of centre
            self._bl_side = np.zeros(len(names))       # motor minus output angle, within +-half play
        self.latency = max(0, int(latency_ticks))
        self.pending: list[dict] = []
        self.pending_pitch: list[dict] = []    # the pitch chain's extra delay (sts3215_real)
        self.max_speed = 0.0        # fastest joint speed seen while walking (rad/s), for reports
        self._yaw_last = self._yaw_wrapped()
        self._yaw_total = self._yaw_last   # unwrapped: a turn past 180 deg must not read as the other direction (11-01)
        self.sat_frac_n = 0
        self.sat_frac_d = 0
        # swing-foot clearance: lowest corner of each foot box above the floor, max over the run (reports the REAL lift,
        # not the commanded one: 11-01 22.6 mm commanded gave 7 mm because the stance leg sags on the soft servos)
        self.foot_geoms = {s: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_foot_col") for s in "LR"}
        self.foot_lift = {s: 0.0 for s in "LR"}
        # 11-25 arm swing: the arm joints of the whole-body MJCF are springs (rl/make_pry_full_xml.py: k 20, springref =
        # the hold pose).  write_arms moves the spring reference, slewed like the servos (ARM_SWING_RADPS).
        self.spring0 = self.m.qpos_spring.copy()
        self.arm_goal: dict[int, float] = {}       # qpos address -> spring reference wanted

    def write_arms(self, targets: dict | None, stand: dict | None = None, wide: bool = False) -> bool:
        """targets: joint name -> rad (absolute, PolicyRunner.arm_targets); None = back to the MJCF's hold pose.
        wide: a full-body dance policy - slewed at ARM_WIDE_RADPS (the real robot: ARM_DANCE_MAX range, ARM_WIDE_STEP).
        False when the model has no such joints (legs-only MJCF)."""
        if targets is None:
            self.arm_goal = {a: float(self.spring0[a]) for a in self.arm_goal}
            return True
        if __import__("os").environ.get("SR_SIM_ARMS_HOLD") == "1":
            # judge only: the real robot's arms HOLD until arm_swing_sign is verified (ServoBackend.write_arms refuses);
            # the same refusal here, to test a model trained with swinging arms the way the robot would run it today
            self.arm_goal = {a: float(self.spring0[a]) for a in self.arm_goal}
            return False
        # 12-01 sim-only experiment (rl/r3_arm_probe.py): the real ServoBackend sends home + sign * (target - stand) and
        # robot No. 3's home was recorded with the arms hanging straight (joint 0 in the MJCF), so the real arms stand at
        # 0 / 0 deg where the sim puts them at the policy's stand pose (roll 8 deg out, elbow -25 deg).  SR_SIM_ARM_REAL_HOME=1
        # moves the sim arms the robot's way: joint = target - stand.
        real_home = __import__("os").environ.get("SR_SIM_ARM_REAL_HOME") == "1" and stand is not None
        goal = {}
        for n, v in targets.items():
            j = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0:
                return False
            goal[int(self.m.jnt_qposadr[j])] = float(v) - (float(stand[n]) if real_home and n in stand else 0.0)
        self.arm_goal = goal
        self.arm_wide, self.arm_creep = bool(wide), False
        return True

    # ----------------------------------------------------------------
    def read(self) -> dict:
        out = {}
        for n in self.cfg.names:
            a = self.act[n]
            # 11-08: was force / the CURRENT force cap, which the torque-speed curve and stall_scale shrink, so a fast
            # or scaled joint read ~100 % and tripped the stall fault while the real servos never exceed ~53 % (knee /
            # ankle) or 79 % (hip pitch).  The real servo's load is a share of its full stall torque.
            load = 100.0 * float(self.d.actuator_force[a]) / max(1e-6, float(self.stall_ref[a]) if self.motor_model else float(self.m.actuator_forcerange[a][1]))
            w = float(self.d.qvel[self.m.jnt_dofadr[self.m.joint(n).id]])
            out[n] = dict(pos=float(self.d.qpos[self.qadr[n]]), temp=self.temp, load=load, voltage=self.volt, error=0, speed=w, ok=True)
        return out

    def write(self, targets: dict) -> None:
        if not self.enabled:
            return
        targets = dict(targets)
        if self.pitch_extra:
            self.pending_pitch.append({n: targets.pop(n) for n in list(targets) if n.endswith(getattr(self, "extra_joints", PITCH_CHAIN))})
            if len(self.pending_pitch) > self.pitch_extra:
                targets.update(self.pending_pitch.pop(0))
        self.pending.append(targets)
        while len(self.pending) > self.latency:
            for n, v in self.pending.pop(0).items():
                self.d.ctrl[self.act[n]] = v

    def torque(self, on: bool):
        if on:
            self.m.actuator_gainprm[:] = self.gain
            self.m.actuator_biasprm[:] = self.bias
            self.enabled = True
            self.pending = []
            self.pending_pitch = []
            self._wcmd = None
            for n in self.cfg.names:
                self.d.ctrl[self.act[n]] = self.d.qpos[self.qadr[n]]
            return {n: float(self.d.qpos[self.qadr[n]]) for n in self.cfg.names}
        self.m.actuator_gainprm[:, 0] = 0
        self.m.actuator_biasprm[:, :] = 0
        self.enabled = False
        return None

    def _backlash(self, tau):
        """torque reaching the output through the gear play (see backlash_rad); updates the motor-side gap state"""
        np = self.np
        h, side = self.backlash, self._bl_side
        w_free = np.minimum(self.w0, 50.0) * self.m.opt.timestep     # unloaded motor crossing the gap
        push = np.sign(tau)
        engaged = (push * side >= h - 1e-9) & (push != 0)
        side[:] = np.where(engaged, push * h, np.clip(side + push * w_free, -h, h))
        side[h <= 0] = 0.0
        return np.where(engaged | (h <= 0), tau, 0.0)

    def dance_start(self, name: str, joint_names: list, q) -> dict:
        """12-08: the arm dance the way ServoBackend plays it (dance_from_home, the arm stand of cfg.arm_home_from_jig as 0,
        one sample per tick, wide slew), so a sim check runs Controller.dance and its leg compensation unchanged.  Model
        convention: 0 = arm hanging, so the absolute joint = the jig stand + the dance."""
        if getattr(self, "dance", None):
            raise BusError("dance refused: a dance is active")
        jig = {k: v for k, v in (getattr(self.cfg, "arm_home_from_jig", {}) or {}).items() if k != "note"}
        q = dance_from_home(joint_names, q, jig)
        heads = {k for k in (getattr(self.cfg, "head_servo_ids", {}) or {}) if k != "note"}
        adr, keep = {}, []
        for k, n in enumerate(joint_names):
            j = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0 and n in heads:
                j = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_JOINT, "H_" + n)   # head_pitch -> H_head_pitch
                if j < 0:
                    continue                                    # 12-08: a model without a head joint ignores the head column
            if j < 0:
                raise BusError(f"dance refused: no joint {n!r} in the model")
            adr[n] = int(self.m.jnt_qposadr[j]); keep.append(k)
        names = [joint_names[k] for k in keep]
        self.dance = dict(name=str(name), names=names, adr=adr, home={n: float(jig.get(n, 0.0)) for n in names},
                          q=[[float(r[k]) for k in keep] for r in q], i=0, n=len(q))
        return dict(name=str(name), samples=len(q), seconds=round(len(q) / 50.0, 1))

    def dance_stop(self, why: str = "stopped") -> None:
        d = getattr(self, "dance", None)
        if d:                                # 12-11: as ServoBackend - a stopped dance's arms creep back to the home at
            self.arm_goal = {d["adr"][n]: d["home"][n] for n in d["names"]}     # ARM_HOME_STEP (they stayed where they were)
            self.arm_creep = True
        self.dance = {}

    def arm_remaining_ticks(self) -> float:
        """12-14: as ServoBackend - ticks the commanded arms (spring set points) still have to go to their goal"""
        goal = getattr(self, "arm_goal", None) or {}
        return float(max((abs(v - self.m.qpos_spring[a]) * 4096.0 / (2 * math.pi) for a, v in goal.items()), default=0.0))

    def arm_pose(self) -> dict:
        """12-14: as ServoBackend - the commanded arm pose, model convention (the spring set points are absolute here)"""
        out = {}
        for n in ("L_shoulder_pitch", "L_shoulder_roll", "L_elbow", "R_shoulder_pitch", "R_shoulder_roll", "R_elbow"):
            j = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0:
                out[n] = float(self.m.qpos_spring[int(self.m.jnt_qposadr[j])])
        return out

    def _dance_tick(self) -> None:
        d = getattr(self, "dance", None)
        if not d:
            return
        i = d["i"]
        row = d["q"][min(i, d["n"] - 1)] if i < d["n"] else [0.0] * len(d["names"])
        self.arm_goal = {d["adr"][n]: d["home"][n] + row[k] for k, n in enumerate(d["names"])}
        self.arm_wide, self.arm_creep = True, False
        d["i"] += 1
        if d["i"] >= d["n"]:
            self.arm_goal = {d["adr"][n]: d["home"][n] for n in d["names"]}     # arms rest at the stand pose
            self.dance = {}

    def tick(self, dt: float, deadline: float) -> None:
        if self.steps_per_tick is None:
            self.steps_per_tick = max(1, int(round(dt / self.m.opt.timestep)))
        np = self.np
        self._dance_tick()
        if self.arm_goal:
            lim = (ARM_WIDE_RADPS if getattr(self, "arm_wide", False) else ARM_SWING_RADPS) * dt
            if getattr(self, "arm_creep", False):
                lim = ARM_HOME_STEP * 2 * math.pi / 4096.0          # per tick, as the servo backend's creep to the arm home
            for a, v in self.arm_goal.items():
                self.m.qpos_spring[a] += min(lim, max(-lim, v - self.m.qpos_spring[a]))
        for _ in range(self.steps_per_tick):
            if self.motor_model and self.enabled:
                w = self.d.qvel[self.dof]
                cap = self.stall * np.clip(1.0 - np.abs(w) / self.w0, 0.0, 1.0)
                self.m.actuator_forcerange[:, 1] = np.where(w > 0, cap, self.stall)
                self.m.actuator_forcerange[:, 0] = np.where(w < 0, -cap, -self.stall)
            if self.profile is not None and self.enabled:
                # 11-11 Feetech firmware: speed reference from the remaining error (constant-deceleration profile, linear
                # near zero), then a speed loop; the force range above caps it (actuator force = bias0 = tau)
                e = self.d.ctrl - self.d.qpos[self.act_qadr]
                self.m.actuator_gainprm[:, 0] = 0.0
                self.m.actuator_biasprm[:, 1:3] = 0.0
                if self.acc_up > 0.0:
                    pr = self.profile
                    a = np.abs(e)
                    w_ref = np.sign(e) * np.minimum(np.minimum(np.sqrt(2.0 * pr["acc"] * a), (pr["k_hold"] / pr["kw"]) * a), pr["w_top"])
                    if self._wcmd is None:
                        self._wcmd = np.zeros(self.m.nu)
                    lim = self.acc_up * self.m.opt.timestep
                    self._wcmd += np.clip(w_ref - self._wcmd, -lim, lim)
                    self.m.actuator_biasprm[:, 0] = pr["kw"] * (self._wcmd - self.d.qvel[self.dof])
                else:
                    self.m.actuator_biasprm[:, 0] = profile_torque(e, self.d.qvel[self.dof], **self.profile)
                if self.backlash is not None:
                    self.m.actuator_biasprm[:, 0] = self._backlash(self.m.actuator_biasprm[:, 0])
            self.mujoco.mj_step(self.m, self.d)
        for sd, gi in self.foot_geoms.items():
            if gi >= 0:
                R = self.d.geom_xmat[gi].reshape(3, 3)
                low = self.d.geom_xpos[gi][2] - float(np.abs(R[2, :]) @ self.m.geom_size[gi])
                self.foot_lift[sd] = max(self.foot_lift[sd], low)
        if self.enabled:
            w = np.abs(self.d.qvel[self.dof])
            self.max_speed = max(self.max_speed, float(w.max()))
            self.sat_frac_n += int((np.abs(self.d.actuator_force) >= 0.98 * np.abs(self.m.actuator_forcerange[:, 1] + 1e-9)).sum())
            self.sat_frac_d += self.m.nu
        y = self._yaw_wrapped()
        self._yaw_total += (y - self._yaw_last + 180.0) % 360.0 - 180.0
        self._yaw_last = y
        self.max_tilt = max(self.max_tilt, self.tilt_deg())
        r, pch = self.roll_pitch_deg()
        self.max_roll = max(self.max_roll, abs(r))
        self.max_pitch = max(self.max_pitch, abs(pch))
        if self.d.qpos[2] < 0.5 * self.m.key_qpos[0][2] or self.tilt_deg() > 50:
            self.fallen = True
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime or self.viewer is not None:
            rem = deadline - time.monotonic()
            if rem > 0:
                time.sleep(rem)

    def tilt_deg(self) -> float:
        w, x, y, z = self.d.qpos[3:7]
        up = 1 - 2 * (x * x + y * y)
        return math.degrees(math.acos(max(-1.0, min(1.0, up))))

    def roll_pitch_deg(self):
        w, x, y, z = self.d.qpos[3:7]
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        return roll, pitch

    def xy(self):
        return float(self.d.qpos[0]), float(self.d.qpos[1])

    def yaw_deg(self):
        """Heading in degrees, UNWRAPPED since the start (sum of per-tick changes)."""
        return self._yaw_total

    def _yaw_wrapped(self):
        w, x, y, z = self.d.qpos[3:7]
        return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def close(self):
        if self.viewer is not None:
            self.viewer.close()


def make_backend(cfg, args):
    """From CLI args: --sim <legs.xml> | --port <serial> | --fake."""
    if getattr(args, "sim", None):
        return SimBackend(cfg, args.sim, realtime=getattr(args, "realtime", False), viewer=getattr(args, "viewer", False))
    if getattr(args, "fake", False):
        return ServoBackend(cfg, FakeBus(cfg.ids))
    return ServoBackend(cfg, FeetechBus(args.port, cfg.servo.get("baud", 1_000_000)))
