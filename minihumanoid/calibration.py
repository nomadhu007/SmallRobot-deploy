"""Calibration shared by the CLI tools and the web page: home ticks, joint range (hand-marked or load-guarded sweep),
sign flips, servo offset centring, and a calib.json store that keeps the previous three calibrations.

Everything that moves a servo goes through ``Guard`` (load / temperature / status watchdog, all servos off on a trip)
and every step is written to a tools_*.log.  Temperature from the 11-byte sync read is DIRTY on a servo that is
turning (11-01 measured: 4 % of the reads show 40..92 C while the servo is at 33 C; the single-register read is clean),
so a reading over the limit is always confirmed by re-reading the temperature register before anyone acts on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import shutil
import threading
import time

from .config import K, RobotConfig

SEAM_MARGIN_TICKS = 57             # 5 deg: a joint's design travel must stay this far from the encoder's 0/4095 seam
from .feetech import BusError, REG_GOAL_POS, REG_PRESENT_TEMP, REG_P_GAIN, REG_D_GAIN, REG_I_GAIN, TICKS

GUARD_LOAD_PCT = 60.0      # one joint moving slowly: anything above this is pushing against something
GUARD_TEMP_C = 60.0
GUARD_POLL_S = 0.02
HISTORY_KEEP = 3

EXPECT = {  # what a POSITIVE joint motion looks like (MJCF axes, see kinematics.py)
    "hip_yaw": "toes turn to the robot's LEFT (seen from above, counter-clockwise): left foot toes outward, right foot toes inward",
    "ankle_roll": "the sole's LEFT edge (robot's left) goes UP: left foot outer edge up, right foot inner edge up",
    "hip_roll": "foot swings to the robot's LEFT (+Y): left leg moves outward, right leg moves inward",
    "hip_pitch": "thigh swings BACKWARD",
    "knee": "knee flexes, foot moves BACKWARD",
    "ankle_pitch": "toes go DOWN",
}
EXPECT_CN = {
    "hip_yaw": "从上往下看脚尖逆时针转（向机器人左边）：左脚脚尖向外、右脚脚尖向内",
    "ankle_roll": "脚底板靠机器人左侧的那条边抬起：左脚外侧边抬起、右脚内侧边抬起",
    "hip_roll": "脚向机器人左侧摆：左腿向外张、右腿向内收",
    "hip_pitch": "大腿向后摆",
    "knee": "屈膝，脚向后",
    "ankle_pitch": "脚尖向下压",
}


class ToolLog:
    """Line log to logs/tools_<name>_<stamp>.log, plus an in-memory tail for the web page."""

    def __init__(self, name: str, log_dir: Path | None = None, echo: bool = True):
        d = log_dir or Path(__file__).resolve().parent.parent / "logs"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"tools_{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self.f = open(self.path, "a", encoding="utf-8")
        self.echo = echo
        self.lines: list[str] = []

    def __call__(self, msg: str, echo: bool | None = None):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        self.f.write(line + "\n")
        self.f.flush()
        self.lines.append(line)
        del self.lines[:-200]
        if self.echo if echo is None else echo:
            print(msg, flush=True)

    def close(self):
        self.f.close()


class GuardTrip(RuntimeError):
    pass


def confirmed_temp(bus, sid: int, sync_temp: int, limit: float) -> int:
    """Sync-read temperature over the limit -> re-read the register (clean) three times and use the median."""
    if sync_temp < limit:
        return sync_temp
    vals = []
    for _ in range(3):
        try:
            vals.append(bus.read_u8(sid, REG_PRESENT_TEMP))
        except BusError:
            pass
        time.sleep(0.005)
    if not vals:
        return sync_temp
    return sorted(vals)[len(vals) // 2]


class Guard:
    """Load / temperature / servo-status watchdog for everything that moves a servo outside the control loop.
    ``check`` reads every servo in ``ids``; on a limit it switches ALL of them off before raising GuardTrip."""

    def __init__(self, bus, ids, log, load_pct=GUARD_LOAD_PCT, temp_c=GUARD_TEMP_C, stop: threading.Event | None = None):
        self.bus, self.ids, self.log = bus, list(ids), log
        self.load_pct, self.temp_c = load_pct, temp_c
        self.stop = stop or threading.Event()
        self.dirty_temp_reads = 0

    def all_off(self, why: str):
        for sid in self.ids:
            try:
                self.bus.torque(sid, False)
            except BusError:
                pass
        self.log(f"GUARD: {why} -> ALL servos torque OFF")

    def check(self) -> dict:
        if self.stop.is_set():
            self.all_off("stop requested")
            raise GuardTrip("stopped by user")
        st = self.bus.read_states(self.ids)
        for sid in self.ids:
            r = st.get(sid)
            if r is None:
                self.all_off(f"id {sid} stopped answering")
                raise GuardTrip(f"id {sid} missing")
            if abs(r["load"]) >= self.load_pct:
                self.all_off(f"id {sid} load {r['load']:.0f}% >= {self.load_pct:.0f}%")
                raise GuardTrip(f"id {sid} load {r['load']:.0f}%")
            if r["temp"] >= self.temp_c:
                t = confirmed_temp(self.bus, sid, r["temp"], self.temp_c)
                if t < self.temp_c:
                    self.dirty_temp_reads += 1
                    self.log(f"dirty temperature read id {sid}: sync {r['temp']} C, register {t} C (ignored)", echo=False)
                    r["temp"] = t
                else:
                    self.all_off(f"id {sid} temp {t} C >= {self.temp_c:.0f} C (confirmed)")
                    raise GuardTrip(f"id {sid} temp {t} C")
            if r["error"] & 0b101100:
                self.all_off(f"id {sid} status 0x{r['error']:02x} (overheat/overcurrent/overload)")
                raise GuardTrip(f"id {sid} status 0x{r['error']:02x}")
        return st

    def move(self, sid: int, goal: int, speed: int, timeout_s: float, acc: int = 20, settle_ticks: int = 10) -> int:
        """Goal with servo-side speed; poll until present is within settle_ticks of goal.  Bounded by timeout_s."""
        self.bus.write_goal(sid, goal, speed=speed, acc=acc)
        t0 = time.monotonic()
        while True:
            st = self.check()
            pos = st[sid]["pos"]
            if abs(pos - goal) <= settle_ticks:
                return pos
            if time.monotonic() - t0 > timeout_s:
                self.all_off(f"id {sid} did not reach {goal} in {timeout_s:.1f}s (at {pos})")
                raise GuardTrip(f"id {sid} move timeout at {pos}")
            time.sleep(GUARD_POLL_S)


def prep_new_servo(bus, target_id: int, log, max_volt: float = 13.0, center: bool = True, center_tick: int = 2048,
                   label_12v: bool = False) -> dict:
    """Get a NEW servo ready for the robot.  Exactly ONE servo may be on the bus (new STS3215 all ship as id 1, which
    is L_hip_roll's id - two servos on one id answer on top of each other and an id write renames both).
      1. scan 0..253, refuse unless exactly one servo answers and it is an STS3215 (model 777) of the 12 V version
         (factory Max_Voltage 8.0 V = 7.4 V version: refuse, raising its limit would only disable its protection)
      2. id -> target_id (verified by probing the new id)
      3. Max_Voltage_Limit -> max_volt (factory 12.0 V trips on a 12 V supply: lerobot reported "servo not found", 09-14)
      4. firmware protection 60 C / 80 % for 1 s -> torque 0 (same as tools set-protect)
      5. position offset -> 0 (fresh centre; tools center sets it later on the robot if the horn is off-centre)
      6. centre: torque on with goal = present (no jump), guarded move to center_tick, torque off.  Fit the horn in the
         joint's home position after this (yaw / ankle roll home = 0 deg: foot straight / sole flat).
    Every EEPROM write is read back.  Returns what was found and done."""
    from .feetech import REG_OFS
    found = bus.scan(range(0, 254))
    ids = [f["id"] for f in found]
    if len(found) != 1:
        raise RuntimeError(f"found {len(found)} servos {ids}: connect ONLY the new servo to the adapter (unplug the robot's chain)"
                           if found else "no servo answered: check the 12 V supply and the cable at the adapter")
    f = found[0]
    if f["model"] != 777:
        raise RuntimeError(f"id {f['id']} model {f['model']} is not an STS3215 (777)")
    info = bus.servo_info(f["id"])
    if info["max_volt"] <= 8.5:
        # 11-19: Max_Voltage 8.0 V is NOT proof of a 7.4 V unit - lamp No. 4's five 12 V STS3215 shipped at 8.0 V (09-25)
        # and have run at 13.0 V since; lamp No. 1's real 7.4 V unit (09-10) read the same.  Only the case label tells
        # (C018 = 12 V / 30 kg.cm).  Raising a 7.4 V unit's limit would just switch its protection off, so this needs the
        # explicit label confirmation and logs it.
        if not label_12v:
            raise RuntimeError(f"id {f['id']}: Max_Voltage {info['max_volt']} V - LABEL_CHECK: 8.0 V limit = a 7.4 V unit OR a 12 V batch shipped at 8.0 V (lamp No. 4, 09-25); the registers cannot tell (model 777 both), read the case label. "
                               "Only if it says C018 (12 V) rerun with the label confirmed; C001/C044/C046 = 7.4 V, do not use")
        log(f"id {f['id']}: Max_Voltage {info['max_volt']} V, case label confirmed C018 (12 V) by the user -> limit will be raised")
    old = f["id"]
    log(f"found one STS3215: id {old}, {info['voltage']} V, {info['temp']} C, pos {info['pos']}, max voltage {info['max_volt']} V, offset {bus.read_offset(old)}")
    bus.torque(old, False)
    if old != target_id:
        bus.set_id(old, target_id)
        log(f"id {old} -> {target_id} (verified)")
    sid = target_id
    if abs(info["max_volt"] - max_volt) > 0.05:
        bus.set_voltage_limit(sid, max_volt)
        log(f"max voltage {info['max_volt']} -> {max_volt} V (read back)")
    bus.set_protection(sid)
    log("firmware protection 60 C / 80 % 1 s -> torque 0 (read back)")
    if bus.read_offset(sid) != 0:
        bus.write_eeprom_verified(sid, REG_OFS, 0, width=2)
        log("position offset -> 0 (read back)")
    pos = None
    if center:
        g = Guard(bus, [sid], log)
        bus.preload_and_enable([sid])
        try:
            pos = g.move(sid, int(center_tick), speed=300, timeout_s=8.0, settle_ticks=6)
            time.sleep(0.3)
            pos = bus.read_pos(sid)
        finally:
            bus.torque(sid, False)
        log(f"centred: reads {pos} (goal {center_tick}), torque off - fit the horn with the joint at its home angle now")
    after = bus.servo_info(sid)
    return dict(old_id=old, id=sid, pos=pos, max_volt=after["max_volt"], max_temp=after["max_temp"], overload_pct=after["overload_pct"],
                protect_torque_pct=after["protect_torque_pct"], voltage=after["voltage"], temp=after["temp"])


def scan_bus(bus) -> list[dict]:
    out = []
    for f in bus.scan(range(0, 254)):
        try:
            i = bus.servo_info(f["id"])
            i["model"] = f["model"]
            out.append(i)
        except BusError as e:
            out.append(dict(id=f["id"], model=f["model"], error=str(e)))
    return out


# ---------------------------------------------------------------- calib.json + history
class CalibStore:
    """config/calib.json is the live calibration; every snapshot() moves the previous one into config/calib_history/
    (the newest HISTORY_KEEP are kept) so the last three calibrations can be restored from the web page."""

    def __init__(self, cfg_dir: str | Path):
        self.dir = Path(cfg_dir)
        self.path = self.dir / "calib.json"
        self.hist = self.dir / "calib_history"

    def write(self, cfg: RobotConfig, note: str = "") -> None:
        """Overwrite the live file (no history entry): used by small edits (mark an end, flip a sign)."""
        d = cfg.calib_dict()
        d["note"] = note or (self.current() or {}).get("note", "")
        self.path.write_text(json.dumps(d, indent=2), encoding="utf-8")
        cfg.calib_path = str(self.path)

    def snapshot(self, cfg: RobotConfig, note: str) -> str | None:
        """Archive the live file into the history, then write the new live calibration.  Returns the archive name."""
        archived = None
        if self.path.exists():
            self.hist.mkdir(parents=True, exist_ok=True)
            old = self.current() or {}
            stamp = (old.get("created") or time.strftime("%Y-%m-%d %H:%M:%S")).replace(":", "").replace("-", "").replace(" ", "_")
            archived = f"calib_{stamp}.json"
            k = 1
            while (self.hist / archived).exists():                        # several snapshots within one second
                k += 1
                archived = f"calib_{stamp}_{k}.json"
            shutil.copyfile(self.path, self.hist / archived)
            for p in sorted(self.hist.glob("calib_*.json"), key=lambda p: p.stat().st_mtime)[:-HISTORY_KEEP]:
                p.unlink()
        self.write(cfg, note)
        return archived

    def current(self) -> dict | None:
        if not self.path.exists():
            return None
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def history(self) -> list[dict]:
        out = []
        if self.hist.exists():
            for p in sorted(self.hist.glob("calib_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                out.append(dict(name=p.name, created=d.get("created", ""), note=d.get("note", ""),
                                joints={k: dict(v) for k, v in d.get("joints", {}).items()}))
        return out

    def restore(self, cfg: RobotConfig, name: str) -> None:
        p = self.hist / name
        if not p.exists() or p.parent != self.hist:
            raise FileNotFoundError(name)
        d = json.loads(p.read_text(encoding="utf-8"))
        cfg.reset_calib()
        cfg.apply_calib(d)
        self.snapshot(cfg, note=f"restored {name}" + (f" ({d.get('note')})" if d.get("note") else ""))


# ---------------------------------------------------------------- operations
def record_home(bus, cfg: RobotConfig, at: str, log, samples: int = 5) -> dict:
    """Torque off, read every joint ``samples`` times (must be still), set home ticks.
    at="straight": the pose held is joint angle 0 everywhere; at="home": the pose held IS the home pose."""
    if at not in ("straight", "home"):
        raise ValueError(at)
    for sid in cfg.ids:
        bus.torque(sid, False)
    reads = {j.name: [] for j in cfg.joints}
    for _ in range(samples):
        for j in cfg.joints:
            reads[j.name].append(bus.read_pos(j.servo_id))
        time.sleep(0.05)
    # 12-13 robot No. 5: horns fitted off-centre (straight pose read 70..173 deg away from 2048).  Recording the zero alone
    # left R_ankle_pitch 6 deg from the 0/4095 seam: "+10 deg" made the servo turn ~330 deg the other way.  A servo whose
    # design travel would cross the seam is centred here first (position offset in its EEPROM, held pose -> 2048), so
    # "record zero" is the one step it always was on the robots whose servos were centred before assembly.
    centred = {}
    for j in cfg.joints:
        s = sorted(reads[j.name])
        if s[-1] - s[0] > 8:
            raise RuntimeError(f"{j.name}: readings unstable {s} - hold still and retry")
        ref_rad = j.home_rad if at == "home" else 0.0
        zero = s[len(s) // 2] - j.sign * ref_rad * K                      # tick at joint angle 0
        lo = j.design_lower_rad if j.design_lower_rad is not None else j.lower_rad
        hi = j.design_upper_rad if j.design_upper_rad is not None else j.upper_rad
        ends = [zero + j.sign * q * K for q in (lo, hi)]
        if min(ends) < SEAM_MARGIN_TICKS or max(ends) > TICKS - 1 - SEAM_MARGIN_TICKS:
            old, new = bus.center_here(j.servo_id)
            centred[j.name] = dict(servo_id=j.servo_id, read=s[len(s) // 2], offset_old=old, offset_new=new)
            log(f"{j.name:14s} id {j.servo_id}: travel {min(ends):.0f}..{max(ends):.0f} crosses the 0/4095 seam -> centred "
                f"(offset {old:+d} -> {new:+d}, servo EEPROM)")
            reads[j.name] = [bus.read_pos(j.servo_id) for _ in range(samples)]
    out = {}
    for j in cfg.joints:
        s = sorted(reads[j.name])
        if s[-1] - s[0] > 8:
            raise RuntimeError(f"{j.name}: readings unstable {s} - hold still and retry")
        ref_tick = s[len(s) // 2]
        ref_rad = j.home_rad if at == "home" else 0.0
        j.home_tick = int(round(ref_tick - j.sign * (ref_rad - j.home_rad) * K))
        j.calibrated = True
        if j.lower_tick is not None or j.upper_tick is not None:          # measured ends belong to the previous zero
            j.lower_tick = j.upper_tick = None
            cfg.apply_range(j)
            log(f"{j.name}: measured range dropped (zero changed), back to design {math.degrees(j.lower_rad):+.0f}..{math.degrees(j.upper_rad):+.0f} deg")
        out[j.name] = dict(ref_tick=ref_tick, home_tick=j.home_tick, **({"centred": centred[j.name]} if j.name in centred else {}))
        log(f"{j.name:14s} id {j.servo_id}: {at} = {ref_tick:4d} -> home tick {j.home_tick:4d} (home {math.degrees(j.home_rad):+.0f} deg, sign {j.sign:+d})")
    return out


def seam_crossing(j) -> tuple[float, float] | None:
    """Ticks of the design travel ends if they come within SEAM_MARGIN_TICKS of the encoder's 0/4095 seam, else None."""
    lo = j.design_lower_rad if j.design_lower_rad is not None else j.lower_rad
    hi = j.design_upper_rad if j.design_upper_rad is not None else j.upper_rad
    zero = j.home_tick + j.sign * (0.0 - j.home_rad) * K
    ends = (zero + j.sign * lo * K, zero + j.sign * hi * K)
    if min(ends) < SEAM_MARGIN_TICKS or max(ends) > TICKS - 1 - SEAM_MARGIN_TICKS:
        return min(ends), max(ends)
    return None


def recentre_from_calib(bus, cfg: RobotConfig, log, samples: int = 3) -> dict:
    """12-13 robot No. 5 (user: "the jig was in when I recorded the zero - centre from that record, putting the jig back is
    a pain"): the recorded zero already says which tick is joint angle 0, so the robot can be in ANY pose.  For every
    calibrated joint whose design travel crosses the 0/4095 seam: shift the servo's position offset by
    delta = 2048 - zero_tick (the pose held now reads delta more, verified by reading back) and shift home_tick (and any
    measured ends) by the same delta.  Joint angles do not change, so saved stand/crouch poses stay valid."""
    for sid in cfg.ids:
        bus.torque(sid, False)
    out = {}
    for j in cfg.joints:
        if not j.calibrated or seam_crossing(j) is None:
            continue
        ends = seam_crossing(j)
        zero = j.home_tick + j.sign * (0.0 - j.home_rad) * K
        delta = int(round(2048 - zero))
        s = sorted(bus.read_pos(j.servo_id) for _ in range(samples))
        if s[-1] - s[0] > 8:
            raise RuntimeError(f"{j.name}: readings unstable {s} - keep the robot still and retry")
        pos = s[len(s) // 2]
        q_before = j.to_rad(pos)
        old, new = bus.center_here(j.servo_id, target=(pos + delta) % TICKS)
        j.home_tick += delta
        if j.lower_tick is not None:
            j.lower_tick += delta
        if j.upper_tick is not None:
            j.upper_tick += delta
        cfg.apply_range(j)
        now = bus.read_pos(j.servo_id)
        drift = (math.degrees(j.to_rad(now) - q_before) + 180.0) % 360.0 - 180.0   # before: the reading may sit across the seam
        if abs(drift) > 1.0:
            raise RuntimeError(f"{j.name}: angle moved {drift:+.1f} deg after re-centring (offset {old:+d} -> {new:+d}) - check the servo")
        out[j.name] = dict(servo_id=j.servo_id, delta=delta, offset_old=old, offset_new=new, zero_tick=2048)
        log(f"{j.name:14s} id {j.servo_id}: travel {ends[0]:.0f}..{ends[1]:.0f} crossed the seam -> offset {old:+d} -> {new:+d}, "
            f"zero now at tick 2048 (angle unchanged, {math.degrees(j.to_rad(now)):+.1f} deg)")
    if not out:
        log("no joint's travel crosses the 0/4095 seam - nothing to do")
    return out


def mark_end(bus, cfg: RobotConfig, name: str, end: str, log) -> dict:
    """Torque off on that servo; the limb is held by hand at its real end of travel; record the tick as lower/upper."""
    j = cfg.joint(name)
    bus.torque(j.servo_id, False)
    ticks = sorted(bus.read_pos(j.servo_id) for _ in range(3))
    tick = ticks[1]
    q = j.to_rad(tick)
    if end == "lower":
        j.lower_tick = tick
    elif end == "upper":
        j.upper_tick = tick
    else:
        raise ValueError(end)
    if j.lower_tick is not None and j.upper_tick is not None and j.to_rad(j.lower_tick) > j.to_rad(j.upper_tick):
        j.lower_tick, j.upper_tick = j.upper_tick, j.lower_tick                 # the user marked them the other way round
    cfg.apply_range(j)
    log(f"{name}: {end} end marked at tick {tick} = {math.degrees(q):+.1f} deg -> range now {math.degrees(j.lower_rad):+.1f}..{math.degrees(j.upper_rad):+.1f} deg")
    return dict(tick=tick, deg=math.degrees(q))


def clear_range(cfg: RobotConfig, names: list[str] | None, log) -> None:
    """Drop measured ends (back to the design limits) for the given joints, or all."""
    for name in names or cfg.names:
        j = cfg.joint(name)
        j.lower_tick = j.upper_tick = None
        cfg.apply_range(j)
        log(f"{name}: measured range cleared -> design {math.degrees(j.lower_rad):+.0f}..{math.degrees(j.upper_rad):+.0f} deg")


def set_sign(cfg: RobotConfig, name: str, sign: int, log) -> None:
    """Flip a joint's direction.  The tick at joint angle 0 (the straight pose that was calibrated) is a physical fact
    and must not move, so home_tick is recomputed around it: home_tick = zero_tick - sign * (0 - home_rad) * K.
    Measured ends swap sides."""
    j = cfg.joint(name)
    old = j.sign
    new = 1 if sign >= 0 else -1
    if new == old:
        return
    zero_tick = int(round(j.home_tick + old * (0.0 - j.home_rad) * K))
    j.sign = new
    j.home_tick = int(round(zero_tick - new * (0.0 - j.home_rad) * K))
    if j.lower_tick is not None or j.upper_tick is not None:
        j.lower_tick, j.upper_tick = j.upper_tick, j.lower_tick                 # ticks swap ends when the sign flips
        cfg.apply_range(j)
    log(f"{name}: sign {old:+d} -> {new:+d}, home tick -> {j.home_tick} (joint 0 deg stays at tick {zero_tick})")


def jog(bus, cfg: RobotConfig, name: str, deg: float, log, hold: bool = False, speed: int = 200,
        stop: threading.Event | None = None) -> dict:
    """Move ONE joint by ``deg`` from where it is (guarded), report what a positive move should look like, move back."""
    j = cfg.joint(name)
    g = Guard(bus, [j.servo_id], log, stop=stop)
    pos = bus.read_pos(j.servo_id)
    q0 = j.to_rad(pos)
    q1 = j.clamp(q0 + math.radians(deg))
    t1 = j.to_tick(q1)
    kind = j.name.split("_", 1)[1]
    # 12-13 robot No. 5: no calib.json yet (home tick 2048 assumed) -> id 1 read +80 deg, id 2 -125 deg, far outside the
    # range; the clamp turned "+10 deg" into a 50 deg pull back to the range limit (load guard / timeout), and flipping the
    # sign gave the SAME limit tick, so the user saw "flip does nothing".  A jog now only moves the way it was asked and
    # never further than asked; anything else means the zero is not calibrated yet.
    step = q1 - q0
    if deg == 0 or step * deg <= 0 or abs(step) > abs(math.radians(deg)) + 1e-6 or not 0 <= t1 < 4096:
        msg = (f"{j.name} id {j.servo_id}: reads {math.degrees(q0):+.0f} deg (tick {pos}), outside its range "
               f"{math.degrees(j.lower_rad):+.0f}..{math.degrees(j.upper_rad):+.0f} deg or at its end - the zero is not calibrated "
               f"(or the servo horn is mounted far off centre).  Calibrate the zero first (straight pose, torque off), then jog; "
               f"the direction check / sign flip is meaningless until then")
        log(f"REFUSED: {msg}")
        return dict(ok=False, error=msg, start=pos, expected=EXPECT[kind], expected_cn=EXPECT_CN[kind])
    log(f"{j.name} id {j.servo_id}: now tick {pos} = {math.degrees(q0):+.1f} deg -> {math.degrees(q1):+.1f} deg (tick {t1}), sign {j.sign:+d}")
    log(f"EXPECTED for a positive move: {EXPECT[kind]}")
    bus.write_u16(j.servo_id, REG_GOAL_POS, pos)
    bus.torque(j.servo_id, True)
    time.sleep(0.1)
    try:
        reached = g.move(j.servo_id, t1, speed=speed, timeout_s=4.0)
        log(f"{j.name}: reached tick {reached}.  If the limb moved the OTHER way, flip the sign for {j.name}.")
        if not hold:
            g.move(j.servo_id, pos, speed=speed, timeout_s=4.0)
            bus.torque(j.servo_id, False)
            log("moved back, torque off")
        return dict(ok=True, start=pos, reached=reached, expected=EXPECT[kind], expected_cn=EXPECT_CN[kind], held=hold)
    except GuardTrip as e:
        log(f"ABORTED: {e}")
        return dict(ok=False, error=str(e), start=pos, expected=EXPECT[kind], expected_cn=EXPECT_CN[kind])


JOG_SERVO_MAX_TICKS = 228          # 20 deg: arm / head / gripper jog in calibration (mode off)


def jog_servo(bus, cfg: RobotConfig, sid: int, ticks: int, log, speed: int = 200,
              stop: threading.Event | None = None) -> dict:
    """11-30: ONE non-leg servo (cfg.hold_ids: arms, head, grippers) moves by ``ticks`` from where it is (guarded), then
    back, then torque off - the leg jog for servos that have no joint in the leg description.  The web page turns its
    +-10 deg buttons into ticks with the arm_swing_sign of the robot json, so + is the model's positive direction."""
    sid, ticks = int(sid), int(ticks)
    hold = [int(i) for i in (getattr(cfg, "hold_ids", []) or [])]
    if sid not in hold:
        raise ValueError(f"id {sid} is not an arm/head/gripper servo of this robot (hold_ids {hold})")
    if not 0 < abs(ticks) <= JOG_SERVO_MAX_TICKS:
        raise ValueError(f"ticks {ticks}: must be within +-{JOG_SERVO_MAX_TICKS} and not 0")
    # 12-01 user: a gripper pushed past closed stalls on its stop, heats and burns the servo (several lost this way).
    # A gripper jogs only towards OPEN (model + = open; raw ticks = arm_swing_sign * model), never towards closed.
    grip = {int(v): str(k) for k, v in (getattr(cfg, "gripper_servo_ids", {}) or {}).items() if isinstance(v, int)}
    if sid in grip:
        sg = (getattr(cfg, "arm_swing_sign", {}) or {}).get(grip[sid])
        if sg not in (1, -1):
            raise ValueError(f"id {sid} ({grip[sid]}): no verified arm_swing_sign - a gripper is not jogged blind")
        if ticks * sg < 0:
            raise ValueError(f"id {sid} ({grip[sid]}): closing jog refused (a gripper past closed stalls and burns) - jog + (open) only")
    g = Guard(bus, [sid], log, stop=stop)
    pos = bus.read_pos(sid)
    goal = pos + ticks
    if not 0 <= goal < 4096:
        raise ValueError(f"id {sid}: {pos} {ticks:+d} = {goal} crosses the encoder seam; record the home (centring) first")
    log(f"id {sid}: now tick {pos} -> {goal} ({ticks:+d} ticks = {ticks * 360 / 4096:+.1f} deg servo side)")
    bus.write_u16(sid, REG_GOAL_POS, pos)
    bus.torque(sid, True)
    time.sleep(0.1)
    try:
        reached = g.move(sid, goal, speed=speed, timeout_s=4.0)
        log(f"id {sid}: reached tick {reached}")
        time.sleep(0.4)
        g.move(sid, pos, speed=speed, timeout_s=4.0)
        bus.torque(sid, False)
        log("moved back, torque off")
        return dict(ok=True, id=sid, start=pos, reached=reached, ticks=ticks)
    except GuardTrip as e:
        log(f"ABORTED: {e}")
        return dict(ok=False, id=sid, error=str(e), start=pos, ticks=ticks)


@dataclass
class RangeOptions:
    speed: int = 120            # ticks/s (120 = 10.5 deg/s)
    contact_pct: float = 30.0   # load that counts as "met something"
    abort_pct: float = GUARD_LOAD_PCT
    margin_deg: float = 5.0     # sweep this far past the design limit
    backoff_deg: float = 2.0    # recorded end = contact tick backed off by this
    timeout_s: float = 20.0     # per sweep direction


def measure_range(bus, cfg: RobotConfig, names: list[str], log, opt: RangeOptions | None = None,
                  stop: threading.Event | None = None, progress=None) -> dict:
    """One joint at a time, the others holding their pose (preloaded, never jumps).  Each direction: move slowly towards
    the design limit + margin; the end is where |load| >= contact (backed off), where the servo stalls, or the goal
    itself (nothing in the way).  Sets lower_tick/upper_tick on the joints; the caller saves.  Raises GuardTrip."""
    opt = opt or RangeOptions()
    g = Guard(bus, cfg.ids, log, load_pct=opt.abort_pct, stop=stop)
    log(f"range: joints {names}, speed {opt.speed} ticks/s, contact {opt.contact_pct}%, abort {opt.abort_pct}%, margin {opt.margin_deg} deg")
    held = bus.preload_and_enable(cfg.ids)
    log("torque on, holding: " + " ".join(f"{cfg.by_id(i).name}={t}" for i, t in held.items()))
    results = {}
    try:
        for name in names:
            j = cfg.joint(name)
            sid = j.servo_id
            start = bus.read_pos(sid)
            ends = {}
            for d in (+1, -1):
                if progress:
                    progress(name, "+" if d > 0 else "-")
                q_lim = ((j.design_upper_rad if j.design_upper_rad is not None else j.upper_rad) if d > 0
                         else (j.design_lower_rad if j.design_lower_rad is not None else j.lower_rad)) + d * math.radians(opt.margin_deg)
                goal = max(0, min(TICKS - 1, int(round(j.home_tick + j.sign * (q_lim - j.home_rad) * K))))
                direction = 1 if goal >= start else -1
                log(f"{name}: sweep {'+' if d > 0 else '-'} from {start} towards {goal} ({math.degrees(q_lim):+.1f} deg)")
                bus.write_goal(sid, goal, speed=opt.speed, acc=10)
                t0 = time.monotonic()
                last_pos, last_move_t = start, t0
                end_tick, why, peak = None, "", 0.0
                while True:
                    st = g.check()
                    r = st[sid]
                    pos, ld = r["pos"], abs(r["load"])
                    peak = max(peak, ld)
                    if ld >= opt.contact_pct:
                        end_tick = pos - direction * int(round(math.radians(opt.backoff_deg) * K))
                        why = f"contact: load {ld:.0f}% at tick {pos}"
                        break
                    if abs(pos - goal) <= 12:                                # servo steady-state error is ~9 ticks
                        end_tick, why = goal, "design limit reached, nothing in the way"
                        break
                    if abs(pos - last_pos) >= 3:
                        last_pos, last_move_t = pos, time.monotonic()
                    elif time.monotonic() - last_move_t > 0.4:
                        end_tick, why = pos, f"stalled at tick {pos} (load {ld:.0f}%)"
                        break
                    if time.monotonic() - t0 > opt.timeout_s:
                        g.all_off(f"{name}: sweep timeout {opt.timeout_s}s at {pos}")
                        raise GuardTrip("sweep timeout")
                    time.sleep(GUARD_POLL_S)
                bus.write_goal(sid, pos, speed=opt.speed, acc=10)          # stop where we are, then back to start
                time.sleep(0.1)
                g.move(sid, start, speed=opt.speed, timeout_s=opt.timeout_s)
                log(f"{name}: {'+' if d > 0 else '-'} end tick {end_tick} = {math.degrees(j.to_rad(end_tick)):+.1f} deg  ({why}; peak load {peak:.0f}%)")
                ends[d] = end_tick
            lo, hi = sorted(ends.values())
            j.lower_tick, j.upper_tick = lo, hi
            cfg.apply_range(j)
            results[name] = dict(lower_tick=lo, upper_tick=hi, lower_deg=math.degrees(j.lower_rad), upper_deg=math.degrees(j.upper_rad))
    finally:
        for sid in cfg.ids:
            try:
                bus.torque(sid, False)
            except BusError:
                pass
        log("torque off on all servos")
    if g.dirty_temp_reads:
        log(f"{g.dirty_temp_reads} dirty temperature reads ignored (confirmed by register re-read)")
    return results


def range_table(cfg: RobotConfig, names: list[str] | None = None) -> str:
    lines = [f"{'joint':14s} {'measured range (deg)':>22s}   design range (deg)"]
    for name in names or cfg.names:
        j = cfg.joint(name)
        lo = j.design_lower_rad if j.design_lower_rad is not None else j.lower_rad
        hi = j.design_upper_rad if j.design_upper_rad is not None else j.upper_rad
        lines.append(f"{name:14s} {math.degrees(j.lower_rad):+8.1f} .. {math.degrees(j.upper_rad):+8.1f}   {math.degrees(lo):+8.1f} .. {math.degrees(hi):+8.1f}")
    return "\n".join(lines)


def set_gains(bus, cfg: RobotConfig, log, joints=None, p=None, d=None, i=None) -> dict:
    """Read (and optionally write, EEPROM, verified) the servo position-loop gains P/D/I (regs 21/22/23, factory 32/32/0).
    11-05: the roll chain identified at ~kp 5 N.m/rad could not hold single support; a higher firmware P stiffens the
    servo without any mechanical change.  Torque must be off (the controller is paused by the caller)."""
    names = list(joints) if joints else list(cfg.names)
    out = {}
    for n in names:
        j = cfg.joint(n)
        sid = j.servo_id
        before = {k: bus.read_u8(sid, r) for k, r in (("p", REG_P_GAIN), ("d", REG_D_GAIN), ("i", REG_I_GAIN))}
        for k, r, v in (("p", REG_P_GAIN, p), ("d", REG_D_GAIN, d), ("i", REG_I_GAIN, i)):
            if v is not None and int(v) != before[k]:
                if not 0 <= int(v) <= 254:
                    raise ValueError(f"{k} gain must be 0..254")
                bus.write_eeprom_verified(sid, r, int(v))
        after = {k: bus.read_u8(sid, r) for k, r in (("p", REG_P_GAIN), ("d", REG_D_GAIN), ("i", REG_I_GAIN))}
        # read-only context for the 11-06 lag hunt: minimum startup force (24), CW/CCW dead zone (26/27, 0.087 deg
        # units), acceleration (41, 0 = unlimited).  A dead zone or startup threshold shows up as command->motion dead time.
        extra = {}
        for k, r in (("min_start_force", 24), ("dead_cw", 26), ("dead_ccw", 27), ("acc", 41), ("mode", 33), ("phase", 18)):
            try:
                extra[k] = bus.read_u8(sid, r)
            except BusError:
                pass
        # 16-bit: max torque (16, EEPROM, 1000 = 100 %), protect current (28), torque limit (48, RAM), goal speed (46)
        for k, r in (("max_torque", 16), ("protect_current", 28), ("torque_limit", 48), ("goal_speed", 46), ("goal_time", 44)):
            try:
                extra[k] = bus.read_u16(sid, r)
            except BusError:
                extra[k] = None
        out[n] = dict(id=sid, before=before, after=after, extra=extra)
        log(f"{n} id {sid}: P/D/I {before['p']}/{before['d']}/{before['i']} -> {after['p']}/{after['d']}/{after['i']}")
    return out
