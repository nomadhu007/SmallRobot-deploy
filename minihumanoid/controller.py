"""50 Hz control loop: mode machine + gait + rate limiting + safety monitors + per-run CSV log.

Backends: ``ServoBackend`` (Feetech bus) and ``SimBackend`` (MuJoCo, same code path) - see ``backends.py``.
Modes:
    off     torque off (robot must be held or lying down)
    hold    torque on, hold the current pose
    stand   home pose; a non-zero velocity command runs the walking generator from here
    crouch  lower pose for resting / before switching torque off
    manual  torque on, every joint goes where set_joints() says (web sliders), at most manual_speed_radps, inside the limits
    policy  RL walking (policy.py, rl/export_policy.py): blend into the policy's stand pose, then the network drives every joint
            at 50 Hz from IMU + servo positions + the velocity command; alarms zero the command, a lost IMU/servo -> hold

Safety (all thresholds in SafetyLimits):
    servo temperature, bus voltage, sustained load, missing servos, stale command -> walking stops, or crouch, or torque off
    every decision is written to the event log with the measured value that triggered it.
    FAULT (torque off at once + latched): any servo at/above temp_off_c on temp_confirm_ticks consecutive reads, |load| at/above
    load_off_pct while the joint is not turning (stalled against something) for load_off_hold_s, or the servo's own
    overload/overheat/overcurrent status bit.  While latched every
    request for a torque-on mode is refused; clear_fault() (POST /api/clear_fault) re-arms it once the readings are back
    under the limits.  The robot DROPS on a fault: that is the point - a servo pushing against something or cooking is
    worse than a fall onto the table.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import csv
import collections
import math
import os
from pathlib import Path
import queue
import shutil
import threading
import time

from .gait import GaitParams, WalkGenerator
from .gait6 import GaitParams6, Walk6Generator
from .gait_pry import GaitParamsPry, PryStandGenerator, is_pry
from .kinematics import has_six_dof_legs
from .poses import PoseStore


def make_gait(cfg, params=None):
    """6-DoF legs (hip yaw + ankle roll in the robot json) -> Walk6Generator, else the 8-DoF WalkGenerator."""
    if is_pry(cfg.geometry):                       # robot No. 2: stand + policy only (gait_pry.py)
        return PryStandGenerator(cfg, params if isinstance(params, GaitParamsPry) else None)
    if has_six_dof_legs(cfg.geometry) and all(f"{s}_{j}" in cfg.names for s in "LR" for j in ("hip_yaw", "ankle_roll")):
        return Walk6Generator(cfg, params if isinstance(params, GaitParams6) else None)
    return WalkGenerator(cfg, params if isinstance(params, GaitParams) else None)


def gait_params_for(cfg):
    if is_pry(cfg.geometry):
        return GaitParamsPry()
    return GaitParams6() if has_six_dof_legs(cfg.geometry) else GaitParams()

MODES = ("off", "hold", "stand", "crouch", "manual", "policy")


@dataclass
class SafetyLimits:
    temp_warn_c: float = 50.0
    temp_stop_walk_c: float = 55.0
    temp_crouch_c: float = 60.0
    temp_off_c: float = 65.0          # FAULT: torque off + latch (servo firmware limit is set to 60 by tools set-protect)
    temp_confirm_ticks: int = 2       # a single dirty temperature read (X1 saw 59 C vs 38 C real) must not drop the robot
    temp_median_ticks: int = 50       # 11-07: temperature levels act on the 1 s median (walking reads spike +10..+28 C)
    volt_min_walk_v: float = 10.5     # 3S LiPo 3.5 V/cell
    volt_crouch_v: float = 9.6
    load_stop_walk_pct: float = 70.0  # |load| above this for load_hold_s -> stop walking
    load_hold_s: float = 1.0
    load_off_pct: float = 90.0        # FAULT: |load| at/above this WHILE THE JOINT IS NOT TURNING for load_off_hold_s -> off + latch
    load_off_hold_s: float = 0.2      # (sim: walking saturates the pitch servos 25 % of the time but never > 0.06 s without motion)
    stall_speed_radps: float = 0.3    # "not turning": |joint speed| below this
    missing_ticks: int = 5            # servo not answering this many ticks -> hold
    cmd_timeout_s: float = 0.8        # no fresh velocity command -> walking stops
    max_joint_speed_radps: float = 4.71           # 11-11: STS3215 datasheet no-load speed; training (duck_all) slews targets at the same rate
    manual_speed_radps: float = 1.0   # web slider moves: ~60 deg/s, slow enough to watch and stop
    blend_s: float = 2.5              # posture change duration (stand <-> crouch), Cartesian path, min-jerk
    policy_ramp_s: float = 1.0        # RL takeover: network targets fade in from the stand pose over this time (11-05: the
                                      # first real tick straightened the knees 23 deg at once, 120..220 ms servo lag turned it into a fall)
    walk_linger_s: float = 1.5        # after the last walk command, stay in the walk stance this long before standing up
    scripted_walk: bool = False       # 11-07 (user: "no walking before RL is started"): the old open-loop scripted gait in mode
                                      # "stand" is off; walk commands are refused unless mode is "policy".  The user had pushed
                                      # forward in stand mode thinking it was the RL walker and it fell twice.  True only for
                                      # gait-generator tests / bring-up without a policy.
    # IMU (11-05): body lean from the pelvis IMU, zeroed in the stand pose
    lean_stop_walk_deg: float = 20.0  # leaning this much: no walking / action
    # 12-12 (user: "晃动有点大的时候先停一下，稳住了再走"): sway pause in mode policy.  Deviation = lean - its 3 s moving
    # average (each model's own steady lean drops out).  Any of side dev / fore-aft dev / roll-or-pitch rate over its limit ->
    # the walk/turn command fades to 0 in sway_down_s (the policy balances in place); all three back under half their
    # limit for sway_calm_s -> the command fades back in over sway_resume_s.  0 = off (default).  Real 12-11/12 logs:
    # normal walking p99.5 side dev 6.3 deg / fore-aft 9.6 / rate 67 deg/s; about half the falls exceed that 0.3..2 s before.
    sway_side_deg: float = 0.0
    sway_fwd_deg: float = 0.0
    sway_rate_dps: float = 0.0
    sway_calm_s: float = 1.0
    sway_down_s: float = 0.3
    sway_resume_s: float = 1.0
    fall_deg: float = 40.0            # FAULT "fall": torque off + latch (11-04: the gait kept flailing on the floor and pulled
    fall_hold_s: float = 0.1          #   the servo bus down to 8.1 V); held this long so one hit/bump does not drop the robot
    # heading hold (11-05): walking straight turned right at ~8.6 deg/s on the real robot (symmetric servo tracking, so foot
    # slip); while the user asks for no turn, the gyro-integrated heading is held with a P turn command
    yaw_hold_kp: float = 0.04         # turn command (|turn| <= 1 = turn_step_deg per step) per degree of heading error
    yaw_hold_max: float = 0.5
    # 11-06 19:16: the RL policy walked straight at 0.2 m/s but yawed right at 8.1 deg/s (60 deg in 7 s; gyro bias is
    # -0.3 deg/s, so it is the robot: same 8.6 deg/s the hand gait showed).  The same heading hold drives the policy's
    # turn command (trained range +-0.3 rad/s); a higher cap because that range is small.
    policy_yaw_hold_max: float = 1.0
    # IMU balance (11-05): PD from the body lean to a BODY SHIFT in foot space - both feet move towards the lean relative
    # to the pelvis (IK, soles stay flat), i.e. the pelvis moves back over the feet.  A plain ankle-roll PD did nothing in
    # MuJoCo (soft servos, 100..200 ms lag); the shift works through the whole leg.  Gains in mm per deg / per deg/s.
    balance_on: bool = False          # 11-05 MuJoCo sweep (walk12/bal_sweep.py): no gain set beat gains 0 - the pitch chain lags
                                      # ~200 ms, a lean PD arrives too late; left in for the next attempt (step placement)
    bal_roll_kp: float = 0.0          # mm of sideways shift per deg of lean_y
    bal_roll_kd: float = 0.0          # mm per deg/s of lean_y rate
    bal_pitch_kp: float = 0.0         # mm of fore-aft shift per deg of lean_x
    bal_pitch_kd: float = 0.0
    bal_max_mm: float = 25.0          # shift clamp
    bal_rate_mmps: float = 120.0      # shift slew (mm/s)


LOG_CAP_BYTES = int(float(os.environ.get("MINIHUMANOID_LOG_CAP_GB", "2")) * 1e9)
LOG_KEEP_FREE_BYTES = int(1e9)


def prune_logs(log_dir: str | Path, cap_bytes: int = LOG_CAP_BYTES, keep_free: int = LOG_KEEP_FREE_BYTES, log=print) -> list[str]:
    """11-18 (robot No. 2 runs from an 8 GB SD card; robot No. 1 wrote 311 MB in one day at 50 Hz): delete the OLDEST runs
    (run_*.csv + run_*.log together) while all runs take more than cap_bytes or the disk has less than keep_free left.
    The newest run is never deleted.  Every test's logs are pulled to the laptop for analysis; the board only buffers them."""
    d = Path(log_dir)
    runs: dict[str, list[Path]] = {}
    for p in d.glob("run_*"):
        if p.suffix in (".csv", ".log"):
            runs.setdefault(p.stem, []).append(p)
    order = sorted(runs, key=lambda k: min(p.stat().st_mtime for p in runs[k]))
    size = lambda: sum(p.stat().st_size for ps in runs.values() for p in ps if p.exists())
    gone = []
    while len(order) > 1 and (size() > cap_bytes or shutil.disk_usage(d).free < keep_free):
        k = order.pop(0)
        for p in runs.pop(k):
            p.unlink(missing_ok=True)
        gone.append(k)
    if gone:
        log(f"logs   pruned {len(gone)} old runs ({gone[0]} .. {gone[-1]}): runs over {cap_bytes / 1e9:g} GB or < {keep_free / 1e9:g} GB free")
    return gone


class RunLog:
    """CSV + event log written by a background thread (fsync in the control loop stalled X1 by 0.2..0.8 s)."""

    def __init__(self, log_dir: str | Path, names: list[str]):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            prune_logs(self.dir)
        except Exception as e:                      # noqa: BLE001 - a failed clean-up must never stop the controller
            print(f"logs   prune failed: {type(e).__name__}: {e}")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        # 11-08: after a power cut the RTC restarts at 2000-01-01 08:00, so a boot can get the SAME stamp as an earlier one
        # (run_20000101_080023 twice): the CSV ("w") would erase that test and the event log ("a") mixed both boots
        base, k = f"run_{stamp}", 1
        # 11-08 evening: the name has to be RESERVED here, not just checked - the CSV is only created later by the writer
        # thread, so parallel sim runs started in the same second (judge / acceptance pools) picked the same name and
        # interleaved their rows into one file (50 of 132 judge_v2 CSVs).  "x" = atomic exclusive create, also across processes.
        while True:
            if not (self.dir / f"{base}.log").exists():
                try:
                    open(self.dir / f"{base}.csv", "x").close()
                    break
                except FileExistsError:
                    pass
            k += 1
            base = f"run_{stamp}_{k}"
        self.csv_path = self.dir / f"{base}.csv"
        self.evt_path = self.dir / f"{base}.log"
        self.q: queue.Queue = queue.Queue(maxsize=20000)
        self.names = names
        self.t = threading.Thread(target=self._writer, daemon=True)
        self.t.start()

    def _writer(self):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f, open(self.evt_path, "a", encoding="utf-8") as ev:
            w = csv.writer(f)
            w.writerow(["t", "mode", "vx", "turn", "vy", "phase"] + [f"tgt_{n}" for n in self.names] + [f"pos_{n}" for n in self.names]
                       + [f"temp_{n}" for n in self.names] + [f"load_{n}" for n in self.names] + ["volt", "ok"]
                       + ["imu_lean_x", "imu_lean_y", "imu_yaw", "imu_gx", "imu_gy", "imu_gz"] + ["wall_ms", "late_ms"]
                       # 12-04 appended (the readers go by column name): the turn command the heading hold adds while walking
                       # straight (robot No. 3 turns left ~1.5 x and right ~0.4 x the command - the hold hides it in straight
                       # walking) and the policy's own gait clock (the "phase" column is the scripted gait's, 0 under a policy)
                       + ["turn_hold", "policy_phase"])
            # fsync once a second from this thread: 11-03 two hard power cuts lost the last ~20 s of CSV and the whole event
            # log (the page cache was never written; the file ended in NUL bytes), i.e. exactly the seconds that mattered
            last_sync = time.monotonic()
            while True:
                try:
                    item = self.q.get(timeout=0.5)
                except queue.Empty:
                    item = ()
                if item is None:
                    break
                if item:
                    kind, payload = item
                    if kind == "row":
                        w.writerow(payload)
                    else:
                        ev.write(payload + "\n")
                if time.monotonic() - last_sync >= 1.0:
                    for fh in (f, ev):
                        fh.flush()
                        try:
                            os.fsync(fh.fileno())
                        except OSError:
                            pass
                    last_sync = time.monotonic()
            f.flush(); ev.flush()

    def row(self, r):
        try:
            self.q.put_nowait(("row", r))
        except queue.Full:
            pass

    def event(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        try:
            self.q.put_nowait(("evt", line))
        except queue.Full:
            pass

    def close(self):
        self.q.put(None)
        self.t.join(timeout=2)


class Controller:
    def __init__(self, cfg, backend, params: GaitParams | None = None, limits: SafetyLimits | None = None, log_dir="logs", rate_hz=None,
                 imu=None, policy=None):
        self.cfg = cfg
        self.backend = backend
        self.policy = policy              # policy.PolicyRunner or None (mode "policy" refused without one)
        self.policy_live = False          # mode policy: the network is driving (the entry blend has finished)
        self.policy_bad = 0               # consecutive ticks without a usable observation
        self.imu = imu                    # imu.IMUBase or None; sampled every tick (lean -> safety, status, CSV)
        self.imu_state: dict | None = None
        self.fall_since: float | None = None
        self.yaw_gyro = 0.0               # heading from the integrated gyro (deg, + = left); the module's magnetic yaw is useless next to 12 servos
        self.yaw_module_sign = 0          # 11-28 _update_heading: +-1 once the gyro confirmed the fused module yaw, 0 = gyro integrated
        self._yaw_prev, self._yaw_sign_ev = None, None
        self._yaw_mod_sum, self._yaw_base = 0.0, None   # module yaw change since its first sample / yaw_gyro then
        self.yaw_ref: float | None = None # heading held while walking without a turn command
        self.turn_hold = 0.0              # the turn command the heading hold is applying
        self.bal = [0.0, 0.0]             # ankle balance corrections applied (roll, pitch) deg
        self._bal_prev: tuple | None = None   # (lean_x, lean_y) last tick, for the derivative
        self._bal_rate = [0.0, 0.0]       # filtered lean rates (deg/s)
        self.lim = limits or SafetyLimits()
        self.rate = float(rate_hz or cfg.control.get("rate_hz", 50))
        self.dt = 1.0 / self.rate
        self.gait = make_gait(cfg, params)
        self.log = RunLog(log_dir, cfg.names)
        # 11-26 read only, before the loop owns the bus: which register caps the servo acceleration (~10 rad/s2 measured in
        # every real walking log; REG_ACC 0 / 254 made no difference on 11-06)?  Shown in the event log and in status
        self.servo_motion_regs = backend.read_motion_regs() if hasattr(backend, "read_motion_regs") else {}
        if self.servo_motion_regs:
            self.log.event("servo motion regs (read only) id:max_acc/acc_mult/max_speed_limit/acc/start_force/dead " + " ".join(
                f"{i}:{r['max_acc']}/{r['acc_mult']}/{r['max_speed_limit']}/{r['acc']}/{r['start_force']}/{r['dead_cw']},{r['dead_ccw']}"
                for i, r in sorted(self.servo_motion_regs.items())))
        # 11-28 (user): every model runs with the leg servo acceleration it was trained / tested well at (REG 85, see
        # apply_servo_acc); this is what the leg servos hold now (None = unknown: sim backend / nothing read)
        accs = [self.servo_motion_regs[i]["max_acc"] for i in cfg.ids if i in self.servo_motion_regs]
        self.servo_acc = max(set(accs), key=accs.count) if accs and len(set(accs)) == 1 else None
        self.servo_acc_busy = False
        self.mode = "off"
        self.requested = None
        self.cmd = (0.0, 0.0, 0.0)        # vx, turn, vy (vy only on 6-DoF legs)
        self.cmd_time = 0.0
        self.targets: dict[str, float] | None = None
        self.manual: dict[str, float] = {}   # manual-mode goals (rad), filled with the held pose on entry
        self.manual_pose_req = None          # True: whole-body goal (复位) -> foot-space blend; False: single joints -> cancel it
        self.manual_step_until = 0.0         # servo lag test: goals sent with step=True go out unslewed (<= 10 deg) and log every tick
        self.poses = PoseStore(Path(cfg.calib_path).parent if cfg.calib_path else Path(cfg.source).parent, cfg.names)
        self.torque_still_on: list[str] = []
        self._err_last, self._err_t, self._err_n = "", 0.0, 0
        self.state: dict[str, dict] = {}
        self.alarms: list[str] = []
        self.blend = None                 # (start targets, end targets, t0, duration)
        # 11-28: joints found OUTSIDE their limits at torque-on (robot posed by hand: the 11-24 calibration reads straight
        # legs as knee -20 deg) -> name: (lo, hi) widened to the present pose for the entry blend only.  Before, the
        # rate limiter pulled such a knee inside ALONE at the speed limit (20 deg in 0.25 s with hip / ankle still) and
        # the robot fell over backwards at every first torque-on (11-28 14:02, lean -26 deg, held by a rope).
        self.entry_wide: dict[str, tuple[float, float]] = {}
        self.params_changed = False       # set by set_params (web thread); the tick blends the held posture
        self.blend_after_walk = None      # posture to blend into once the walking ramp-out has finished
        self.stance = "stand"             # "stand": user stand pose held; "walk": gait's bent-knee stance, generator live
        self.blend_kind = None            # "to_walk" / "to_stand" while a stance change blend runs
        self.walk_linger = 0.0
        self.action = None                # running scripted motion (motions.py), mode stand only
        self.action_req = None            # (name, params) requested, started once the walk stance is reached
        self.action_last = ""             # last motion result for the status
        self.action_abort = False
        self.missing = {n: 0 for n in cfg.names}
        self.load_since = {n: None for n in cfg.names}
        self.load_off_since = {n: None for n in cfg.names}
        self.temp_hits = {n: 0 for n in cfg.names}
        self.dirty_temp_reads = 0
        self.temp_hist = {}
        self._vmin = float("inf")         # lowest servo voltage since the last CSV row
        self.fault = ""                   # latched fault reason; "" = armed
        self.paused = ""                  # calibration job owns the bus: the loop neither reads nor writes
        self.tick = 0
        self.now = 0.0                    # controller clock (s), advanced by dt per tick: works unchanged in fast-than-real-time sim
        self.t0 = time.monotonic()
        self.loop_late = 0
        self.last_late_ms = 0.0
        self.policy_live_t = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.thread = None
        self.last_error = ""

    # ---------------------------------------------------------------- public API (thread-safe)
    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=3)
        self.log.close()

    def request_mode(self, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        if mode == "policy" and self.servo_acc_busy:
            self.last_error = "正在按模型设置舵机加速度，几秒后再点「RL 行走」"
            return
        with self._lock:
            self.requested = mode

    def set_command(self, vx: float, turn: float, vy: float = 0.0) -> bool:
        """Joystick.  Returns False (command dropped, last_error set) for a non-zero command outside mode "policy" unless
        lim.scripted_walk: walking only ever happens under the RL policy (11-07)."""
        c = lambda v: max(-1.0, min(1.0, float(v)))
        moving = any(abs(float(v)) > 0.02 for v in (vx, turn, vy))
        if moving and self.mode != "policy" and self.requested != "policy" and not self.lim.scripted_walk:
            with self._lock:
                self.cmd = (0.0, 0.0, 0.0)
                self.cmd_time = self.now
            self.last_error = "未启动 RL 行走：先点「RL 行走」，等显示「网络接管」后再前进"
            return False
        with self._lock:
            self.cmd = (c(vx), c(turn), c(vy) if self.gait.six_dof else 0.0)
            self.cmd_time = self.now
        return True

    def start_action(self, name: str, **params):
        """Scripted motion (e.g. "kick", side="R").  Only in mode stand, standing still, 6-DoF legs; walking commands
        are ignored while it runs.  The robot first lowers into the walk stance, plays the motion, and stands back up
        after walk_linger_s like after walking."""
        from .motions import make_action
        make_action(name, self.gait, **params)                # validates name / params / leg type now (HTTP gets the error)
        with self._lock:
            if self.mode != "stand" or self.requested not in (None, "stand"):
                raise RuntimeError("先「上力·站立」（mode stand），再做动作")
            if self.action is not None or self.action_req is not None:
                raise RuntimeError(f"动作 {self.action.name if self.action else self.action_req[0]} 还没做完")
            self.action_req = (name, dict(params))
        self.log.event(f"action {name} requested {params}")

    def stop_action(self) -> bool:
        """Finish the motion early but safely: kick foot back down, pelvis back to the centre (motions.abort)."""
        with self._lock:
            if self.action_req is not None and self.action is None:
                self.action_req = None
                self.log.event("action request cancelled")
                return True
            if self.action is None:
                return False
            self.action_abort = True                        # applied by the control thread (the motion is not locked)
        self.log.event("action stop requested: going back to both feet")
        return True

    def set_joints(self, goals_deg: dict[str, float], step: bool = False):
        """Manual mode goals in degrees (unknown joints ignored, clamped to the limits in the tick).

        A goal for every joint (关节 tab 复位: straight / stand / crouch) moves the whole body along the same foot-space
        min-jerk path as the remote tab's stand/crouch.  Per-joint rate limiting alone made hip and ankle arrive long
        before the knee: stand -> straight had the hip at 0 with the knee still at 32 deg, the body leaned back 25 deg
        and the robot fell over (11-03, both reset buttons).  A goal for some joints only (jog buttons) cancels that
        path and moves just those joints at manual_speed_radps."""
        with self._lock:
            for k, v in goals_deg.items():
                if k in self.cfg.names:
                    self.manual[k] = math.radians(float(v))
            self.manual_pose_req = all(n in goals_deg for n in self.cfg.names)
            if step:                      # tools/servo_step_test.py: a true step, not the 60 deg/s ramp (robot held in the air)
                self.manual_pose_req = False
                self.manual_step_until = self.now + 2.0
        self.log.event(f"manual goals {dict((k, round(float(v), 1)) for k, v in goals_deg.items() if k in self.cfg.names)}")

    def estop(self):
        """Stop moving NOW: walking off, hold the current pose.  Torque stays on (switching it off drops the robot)."""
        with self._lock:
            self.cmd = (0.0, 0.0, 0.0)
            self.requested = "hold"
        self.log.event("ESTOP: hold")

    def pause(self, reason: str) -> bool:
        """Hand the bus to a calibration job.  Only from mode off (torque is off, nothing to hold)."""
        with self._lock:
            if self.mode != "off" or self.requested not in (None, "off"):
                return False
            self.paused = reason
            self.log.event(f"paused: {reason}")
            return True

    def resume(self):
        with self._lock:
            if self.paused:
                self.log.event(f"resumed (was: {self.paused})")
            self.paused = ""
            self.temp_hits = {n: 0 for n in self.cfg.names}
            self.load_off_since = {n: None for n in self.cfg.names}

    def clear_fault(self) -> bool:
        """Re-arm after a fault.  Only from mode off, and only when no temp/load/servo alarm is still present."""
        with self._lock:
            blocking = [a for a in self.alarms if a.startswith(("temp", "load", "stall", "servo", "missing", "fall", "lean"))]
            if self.mode != "off" or blocking:
                self.log.event(f"clear_fault refused: mode {self.mode}, alarms {blocking}")
                return False
            self.log.event(f"fault cleared (was: {self.fault})")
            self.fault = ""
            return True

    SWAY_DEFAULT = (5.5, 9.0, 60.0)    # 12-12 sway pause on: side dev deg, fore-aft dev deg, roll/pitch rate deg/s (~real p99; judge sim Q122 soft right leg falls 7 -> 1 of 12, 6.5/10/70 gave 4)

    def set_sway(self, on: bool, limits=None) -> list:
        """12-12 web switch for the sway pause (_sway_gate).  on: limits (default SWAY_DEFAULT); off: all 0."""
        v = [float(x) for x in (limits or self.SWAY_DEFAULT)] if on else [0.0, 0.0, 0.0]
        with self._lock:
            self.lim.sway_side_deg, self.lim.sway_fwd_deg, self.lim.sway_rate_dps = v
        self.log.event(f"sway pause {'ON' if on else 'off'}: side {v[0]} deg, fwd {v[1]} deg, rate {v[2]} deg/s")
        return v

    SPEED_LIMIT_RANGE = (0.5, 4.71)     # rad/s; 4.71 = STS3215 datasheet no-load speed (the default)

    def set_speed_limit(self, radps: float) -> float:
        """11-19 robot No. 2: every policy fell 3-4 s into a walk because the legs swung back and forth too hard (real
        tracking error 2x sim at the same commanded slew); the joint target slew is the one knob that caps it live.
        Sim (judge_pry setup): P04_d 1800 still walks at 2.5 and 1.5 rad/s.  Applies to every mode (rate limiter)."""
        lo, hi = self.SPEED_LIMIT_RANGE
        v = float(radps)
        if not lo <= v <= hi:
            raise ValueError(f"joint speed limit {v} rad/s outside {lo}..{hi}")
        with self._lock:
            old, self.lim.max_joint_speed_radps = self.lim.max_joint_speed_radps, v
        self.log.event(f"joint speed limit {old:.2f} -> {v:.2f} rad/s ({math.degrees(v):.0f} deg/s)")
        return v

    def set_params(self, **kw):
        """Gait parameters, live.  Stance parameters (trunk_x_m, stance_dz_m, ...) move the stand/crouch posture: the tick
        blends the robot over 1.5 s instead of letting the joints jump at the speed limit (11-04: tuning the stance while
        it stands)."""
        with self._lock:
            self.gait.p.update(**kw)
            self.params_changed = True
        self.log.event(f"gait params {kw}")

    def status(self) -> dict:
        with self._lock:
            st = {n: dict(v) for n, v in self.state.items()}
            tg = dict(self.targets) if self.targets else {}
            sw = getattr(self, "_sway", None) or {}
            return dict(sway=dict(on=bool(self.lim.sway_side_deg or self.lim.sway_fwd_deg or self.lim.sway_rate_dps),
                                  limits=[self.lim.sway_side_deg, self.lim.sway_fwd_deg, self.lim.sway_rate_dps],
                                  paused=bool(sw.get("paused")), n=int(sw.get("n", 0))),
                        mode=self.mode, requested=self.requested, cmd=self.cmd, cmd_age=round(self.now - self.cmd_time, 2),
                        walking=self.gait.walking, stance=self.stance, stance_blend=self.blend_kind,
                        action=(dict(name=self.action.name, phase=self.action.phase, progress=self.action.progress,
                                     aborted=self.action.aborted) if self.action else
                                dict(name=self.action_req[0], phase="waiting for the walk stance", progress=0.0, aborted=False)
                                if self.action_req else None), action_last=self.action_last,
                        gait=self.gait.status(), targets=tg, state=st, alarms=list(self.alarms),
                        tick=self.tick, uptime=round(time.monotonic() - self.t0, 1), loop_late=self.loop_late, dirty_temp_reads=self.dirty_temp_reads,
                        backend=self.backend.kind, last_error=self.last_error, calibrated=all(j.calibrated for j in self.cfg.joints),
                        fault=self.fault, paused=self.paused, log=str(self.log.csv_path), imu=self.imu_state,
                        heading=dict(yaw=round(self.yaw_gyro, 1), source=('module' if self.yaw_module_sign else 'gyro'), ref=None if self.yaw_ref is None else round(self.yaw_ref, 1), turn=round(self.turn_hold, 3)),
                        balance=dict(dy_mm=round(self.bal[0], 1), dx_mm=round(self.bal[1], 1), on=self.lim.balance_on,
                                     kp=[self.lim.bal_roll_kp, self.lim.bal_pitch_kp], kd=[self.lim.bal_roll_kd, self.lim.bal_pitch_kd]),
                        manual={k: round(math.degrees(v), 1) for k, v in self.manual.items()},
                        poses=self.poses.status(self.gait.posture("stand"), self.gait.posture("crouch")),
                        stand_pose={k: round(math.degrees(v), 1) for k, v in self.posture("stand").items()},
                        crouch_pose={k: round(math.degrees(v), 1) for k, v in self.posture("crouch").items()},
                        torque_still_on=list(self.torque_still_on), servo_motion_regs=self.servo_motion_regs, servo_acc=self.servo_acc,
                        policy=(dict(self.policy.status(), live=self.policy_live, bad_ticks=self.policy_bad) if self.policy else None),
                        bus=dict(getattr(getattr(self.backend, "bus", None), "stats", {}) or {}),
                        speed_limit_dps=round(math.degrees(self.lim.max_joint_speed_radps), 1),
                        limits={j.name: [round(math.degrees(j.lower_rad), 1), round(math.degrees(j.upper_rad), 1)] for j in self.cfg.joints},
                        home={j.name: round(math.degrees(j.home_rad), 1) for j in self.cfg.joints})

    # ---------------------------------------------------------------- loop
    def _run(self):
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:                       # never let the loop die silently
                self.last_error = f"{type(e).__name__}: {e}"
                self._log_loop_error(self.last_error)
            next_t += self.dt
            late = time.monotonic() - next_t
            self.last_late_ms = max(0.0, late * 1000.0)
            if late > self.dt:
                self.loop_late += 1
                next_t = time.monotonic()
            self.backend.tick(self.dt, next_t)

    def _log_loop_error(self, msg: str):
        """Same error every tick -> one line per 2 s with a repeat count (11-01: 10 000 identical lines in 3 min)."""
        now = time.monotonic()
        if msg == self._err_last and now - self._err_t < 2.0:
            self._err_n += 1
            return
        if self._err_n:
            self.log.event(f"loop error repeated {self._err_n} more times: {self._err_last}")
        self._err_last, self._err_t, self._err_n = msg, now, 0
        self.log.event(f"loop error {msg}")

    def _tick(self):
        self.tick += 1
        self.now += self.dt
        if getattr(self, "dance_audio", None) is not None and self.tick % 10 == 0:
            self._dance_audio_check()
        lim = self.lim
        with self._lock:
            req, self.requested = self.requested, None
            cmd = self.cmd
            fresh = (self.now - self.cmd_time) < lim.cmd_timeout_s
            paused = self.paused
        if paused:
            if req and req != "off":
                self.log.event(f"mode request {req} ignored: {paused}")
            return
        state = self.backend.read()
        self._update_missing(state)
        imu = self.imu.sample() if self.imu is not None else None
        if imu and imu["ok"]:
            self._update_heading(imu)
        alarms = self._safety(state, imu)
        # -- mode transitions --------------------------------------------------
        if req and req != self.mode:
            self._enter(req, state)
        if any(a.startswith("missing") for a in alarms) and self.mode in ("stand", "crouch"):
            self._enter("hold", state, reason=alarms[0])
        # -- targets -----------------------------------------------------------
        targets = None
        if self.mode == "hold":
            targets = self.targets
        elif self.mode == "manual":
            with self._lock:
                goals = dict(self.manual)
                req, self.manual_pose_req = self.manual_pose_req, None
            base = self.targets or {}
            g = {n: goals.get(n, base.get(n, state[n]["pos"] if n in state else 0.0)) for n in self.cfg.names}
            g = {k: self.cfg.joint(k).clamp(v, 0.0) for k, v in g.items()}
            if req is True:
                start = {n: base.get(n, state[n]["pos"] if n in state else g[n]) for n in self.cfg.names}
                span = max((abs(g[k] - start[k]) for k in g), default=0.0)
                self.blend = (start, dict(g), self.now, max(lim.blend_s, span / lim.manual_speed_radps))
            elif req is False:
                self.blend = None
            if self.blend is not None:
                targets = self._blend(g)
            else:
                lim_step = math.radians(10.0) if self.now < self.manual_step_until else lim.manual_speed_radps * self.dt
                targets = {k: base.get(k, v) + max(-lim_step, min(lim_step, v - base.get(k, v))) for k, v in g.items()}
        elif self.mode == "policy":
            pc = cmd if fresh else (0.0, 0.0, 0.0)
            # 11-28: a dance that follows turn commands (its clock always runs: gait_cmd_threshold < 0, and its yaw command
            # range is not zero) holds its heading on the spot as well - the judge's yaw drift of a stepping dance is a fixed
            # bias of policy x servo (same value run after run) that only a closed loop removes.  No other policy qualifies.
            pm = self.policy.net.meta if self.policy is not None else {}
            wz = (pm.get("cmd_ranges") or {}).get("wz") or (0.0, 0.0)
            dance = float(pm.get("gait_cmd_threshold", 0.06)) < 0.0 and max(abs(float(wz[0])), abs(float(wz[1]))) > 0.0
            hold_walk = self.policy_live and (pc[0] != 0.0 or pc[2] != 0.0 or dance)
            if hold_walk and not dance and getattr(self.cfg, "heading_hold_needs_gait", False) and self.policy is not None:
                # 12-01 opt-in (robot No. 3): below the policy's gait threshold the network stands (clock frozen); a heading
                # hold turn there (0.04 / deg, |turn| > 0.05 from 1.25 deg of drift) started the clock - the robot stepped and
                # turned on the spot at joystick 0.2..0.3 and fell (log replay: clock running 81 % of those ticks)
                mv = self.policy.map_command(pc[0], 0.0, pc[2])
                hold_walk = math.hypot(mv[0], mv[1]) > float(pm.get("gait_cmd_threshold", 0.06))
            pturn = self._heading_hold(pc[0], pc[1], pc[2], imu, walking=hold_walk,
                                       max_turn=lim.policy_yaw_hold_max, in_place=dance)
            targets = self._policy_tick(state, imu, (pc[0], pturn, pc[2]), alarms)
        elif self.mode in ("stand", "crouch"):
            with self._lock:
                changed, self.params_changed = self.params_changed, False
            if changed and self.targets and self.blend is None and not self.gait.walking and self.action is None:
                self.blend = (dict(self.targets), {}, self.now, 1.5)
            allow_walk = self.mode == "stand" and fresh and not any(a.startswith(("temp", "volt", "load", "lean")) for a in alarms)
            if allow_walk and not lim.scripted_walk and any(abs(c) > 0.05 for c in cmd):
                alarms.append("stand: joystick ignored - press RL 行走 (policy mode) to walk")
                allow_walk = False
            vx, turn, vy = cmd if allow_walk else (0.0, 0.0, 0.0)
            turn = self._heading_hold(vx, turn, vy, imu)
            if self.mode == "stand" and (self.action is not None or self.action_req is not None):
                if any(a.startswith(("temp", "volt", "load", "lean")) for a in alarms) and self.action is not None:
                    if not self.action.aborted:
                        self.log.event(f"action {self.action.name} aborted by alarm {alarms}")
                    self.action.abort()
                g = self._run_action()
            elif self.mode == "stand":
                g = self._stand_or_walk(vx, turn, vy)
                if not self.gait.walking:
                    g = self._dance_legs(g)                     # 12-08: arm dance leg compensation (no dance: unchanged)
                self._dance_report()
            elif self.gait.walking:                             # crouch requested mid-walk: let the generator ramp out
                self.gait.set_command(0.0, 0.0)
                g = self.gait.step(self.dt)
            else:
                g = self.posture("crouch")
                if self.blend_after_walk:                       # walk ramp-out just finished on the walk stance: now blend down
                    self.blend = (dict(self.targets), g, self.now, lim.blend_s)
                    self.blend_after_walk = None
            targets = self._balance(self._blend(g), imu)
            if self.blend is None and self.blend_kind:
                if self.blend_kind == "to_walk":
                    self.stance = "walk"
                    self.log.event("walk stance reached: stepping enabled")
                self.blend_kind = None
        if self.mode != "policy" and getattr(self, "arms_swinging", None) is not None:    # left the policy: arms back to their home
            if hasattr(self.backend, "write_arms"):
                self.backend.write_arms(None)
            self.arms_swinging = None
        if targets is not None:
            targets = self._rate_limit(targets)
            self.backend.write(targets)
            self.targets = targets
        with self._lock:
            self.state = state
            self.alarms = alarms
            self.imu_state = imu
        # volt = the LOWEST servo reading since the last row (11-03: the board browned out twice mid-motion and the old
        # 10 Hz max-of-servos column showed a flat 12.5 V); every tick while walking / in an action, else every 5th
        volts = [s["voltage"] for s in state.values() if s.get("voltage")]
        if volts:
            self._vmin = min(self._vmin, min(volts))
        # 11-07 17:50: calibration tests (ankle steps in manual mode) were logged at 10 Hz and the latency read 40 ms
        # instead of ~200 ms; every tick whenever torque is on, 10 Hz only in mode off
        moving = self.mode != "off" or self.gait.walking or self.action is not None or self.policy_live or self.now < self.manual_step_until
        if moving or self.tick % 5 == 0:
            n = self.cfg.names
            self.log.row([round(self.now, 3), self.mode, cmd[0], cmd[1], cmd[2], round(self.gait.phase, 3)]
                         + [round(self.targets.get(k, float("nan")), 4) if self.targets else "" for k in n]
                         + [round(state[k]["pos"], 4) if k in state else "" for k in n]
                         + [state[k].get("temp", "") if k in state else "" for k in n]
                         + [state[k].get("load", "") if k in state else "" for k in n]
                         + [self._vmin if self._vmin < float("inf") else "", int(not alarms)]
                         + ([imu["lean_x"], imu["lean_y"], round(self.yaw_gyro, 2), imu["gx"], imu["gy"], imu["gz"]] if imu and imu["ok"] else [""] * 6)
                         # 11-08: t is the controller clock (+dt per tick) and cannot show a stall; real time + how late
                         # the previous tick ran let a fall be checked against loop hiccups (loop_late 0.1 % of ticks)
                         + [round((time.monotonic() - self.t0) * 1000.0, 1), round(self.last_late_ms, 1)]
                         + [round(float(self.turn_hold), 3), round(float(getattr(self.policy, "phase", 0.0) or 0.0), 3) if self.policy is not None else ""])
            self._vmin = float("inf")

    def _fault(self, reason: str, state: dict):
        """Torque off NOW and latch.  Called from _safety; idempotent while latched."""
        if not self.fault:
            self.log.event(f"FAULT {reason}: torque off, latched (POST /api/clear_fault after fixing the cause)")
            self.fault = reason
        if self.mode != "off":
            self._enter("off", state, reason="FAULT " + reason)

    def _enter(self, mode: str, state: dict, reason: str = ""):
        old = self.mode
        if self.action is not None or self.action_req is not None:
            name = self.action.name if self.action else self.action_req[0]
            self.action_last = f"{name} interrupted by mode {mode}"
            self.log.event(f"action {name} dropped: mode {old} -> {mode}")
            self.action = self.action_req = None
        if mode != "off" and self.fault:
            self.log.event(f"mode {old} -> {mode} REFUSED: fault latched ({self.fault})")
            return
        try:
            if mode == "off":
                self.gait.reset()
                self._set_entry_wide({})
                self.blend = self.blend_after_walk = None
                self.backend.torque(False)
                self.targets = None
            else:
                if mode == "policy" and self.policy is None:
                    raise RuntimeError("no walking policy loaded (start with --policy <file.npz>)")
                if old == "off":
                    held = self.backend.torque(True)          # preload goals = present, then enable (never jumps)
                    self.targets = dict(held)
                    wide = {}
                    for k, v in held.items():
                        j = self.cfg.joint(k)
                        if v < j.lower_rad or v > j.upper_rad:
                            wide[k] = (min(j.lower_rad, v), max(j.upper_rad, v))
                    self._set_entry_wide(wide)
                    if self.entry_wide:
                        self.log.event("torque-on outside the limits: " + ", ".join(
                            f"{k} {math.degrees(held[k]):+.0f} deg (limits {math.degrees(self.cfg.joint(k).lower_rad):+.0f}..{math.degrees(self.cfg.joint(k).upper_rad):+.0f})"
                            for k in self.entry_wide) + " -> the entry blend starts from there in joint space (all joints together)")
                    self.gait.reset()
                self.policy_live = False
                if mode == "policy":
                    self.gait.reset()
                    self.blend_after_walk = None
                    self.stance, self.blend_kind = "stand", None
                    self.policy_bad = 0
                    self.policy.reset()
                    start = dict(self.targets) if self.targets else {n: state[n]["pos"] for n in self.cfg.names if n in state}
                    pe = getattr(self.cfg, "policy_entry", None) or {}
                    if pe.get("skip_stand_blend") and self.targets:
                        # 12-01 opt-in (robot No. 3): the stand mode already holds the pose the policy settles into -
                        # no blend back to the policy stand pose (which made the network crouch again at once)
                        self.blend = None
                    else:
                        self.blend = (start, self.policy.stand_pose(), self.now, self.lim.blend_s)
                    self.policy_entry_pose = dict(start)
                if mode == "manual":
                    self.gait.reset()
                    self.blend = self.blend_after_walk = None
                    with self._lock:
                        self.manual_pose_req = None
                    self.manual = dict(self.targets) if self.targets else {n: state[n]["pos"] for n in self.cfg.names if n in state}
                if mode in ("stand", "crouch"):
                    was_walking = self.gait.walking
                    self.gait.stop()
                    self.stance, self.blend_kind = "stand", None
                    if mode == "crouch" and was_walking:
                        # the generator keeps running while it ramps out (continuous targets); the crouch blend starts
                        # only after that, otherwise the posture would switch stand -> crouch in one tick
                        self.blend = None
                        self.blend_after_walk = mode
                    else:
                        self.blend_after_walk = None
                        start = dict(self.targets) if self.targets else {n: state[n]["pos"] for n in self.cfg.names if n in state}
                        end = self.posture(mode)
                        self.blend = (start, end, self.now, self.lim.blend_s)
            self.mode = mode
            self.log.event(f"mode {old} -> {mode}" + (f" ({reason})" if reason else ""))
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            self.log.event(f"mode {old} -> {mode} FAILED: {self.last_error}; staying in {old}")

    def _sway_gate(self, imu: dict | None, cmd: tuple) -> tuple:
        """12-12 sway pause (limits sway_*; MINI_SWAY_PAUSE="side,fwd,rate" overrides, for the judge sim).  Off: cmd unchanged."""
        lim = self.lim
        env = os.environ.get("MINI_SWAY_PAUSE", "").strip()
        side, fwd, rate = ([float(x) for x in env.split(",")] if env else [lim.sway_side_deg, lim.sway_fwd_deg, lim.sway_rate_dps])
        if side <= 0 and fwd <= 0 and rate <= 0:
            return cmd
        st = getattr(self, "_sway", None)
        if st is None or st["t_live"] != self.policy_live_t:
            st = self._sway = dict(t_live=self.policy_live_t, bx=None, by=None, paused=False, calm=None, scale=1.0, n=0)
        if imu and imu.get("ok"):
            lx, ly = float(imu["lean_x"]), float(imu["lean_y"])
            if st["bx"] is None:
                st["bx"], st["by"] = lx, ly
            k = self.dt / 3.0
            st["bx"] += k * (lx - st["bx"]); st["by"] += k * (ly - st["by"])
            dx, dy = abs(lx - st["bx"]), abs(ly - st["by"])
            r = max(abs(float(imu.get("gx", 0.0))), abs(float(imu.get("gy", 0.0))))
            over = (side > 0 and dy > side) or (fwd > 0 and dx > fwd) or (rate > 0 and r > rate)
            calm = (side <= 0 or dy < side / 2) and (fwd <= 0 or dx < fwd / 2) and (rate <= 0 or r < rate / 2)
            if over:
                if not st["paused"]:
                    st["n"] += 1
                    self.log.event(f"sway pause #{st['n']}: side dev {dy:.1f} deg, fwd dev {dx:.1f} deg, rate {r:.0f} deg/s -> command 0 until calm {lim.sway_calm_s} s")
                st["paused"], st["calm"] = True, None
            elif st["paused"]:
                if calm:
                    st["calm"] = self.now if st["calm"] is None else st["calm"]
                    if self.now - st["calm"] >= lim.sway_calm_s:
                        st["paused"] = False
                        self.log.event(f"sway pause #{st['n']} over: command back in {lim.sway_resume_s} s")
                else:
                    st["calm"] = None
        tgt = 0.0 if st["paused"] else 1.0
        step = self.dt / max(1e-3, lim.sway_down_s if tgt < st["scale"] else lim.sway_resume_s)
        st["scale"] = max(tgt, st["scale"] - step) if tgt < st["scale"] else min(tgt, st["scale"] + step)
        s = st["scale"]
        return (cmd[0] * s, cmd[1] * s, cmd[2] * s) if len(cmd) == 3 else tuple(c * s for c in cmd)

    def _policy_tick(self, state: dict, imu: dict | None, cmd: tuple, alarms: list[str]) -> dict[str, float] | None:
        """Mode policy.  Entry blend into the policy's stand pose (foot-space, blend_s), then the network every tick.
        Alarms that stop the gait (temp / volt / load / lean) zero the command - the policy keeps balancing in place.
        An observation that cannot be built (IMU stale, servo missing, NaN) holds the last targets; missing_ticks of
        that in a row -> hold."""
        pr = self.policy
        stand = pr.stand_pose()
        if self.blend is not None:
            return self._blend(stand)
        if not self.policy_live:
            self.policy_live = True
            self.policy_live_t = self.now
            pr.reset()
            self.log.event(f"policy live: {pr.net.describe()['file']} (cmd ranges {pr.net.meta['cmd_ranges']}, "
                           f"ramp {self.lim.policy_ramp_s} s, obs history {pr.history}) "
                           # 11-08: after a boot the file is just policy.npz - name the model so the test records can
                           f"[model {pr.net.meta.get('run')} it{pr.net.meta.get('iteration')}] [servo acc {self.servo_acc}]")
        quiet = any(a.startswith(("temp", "volt", "load", "lean")) for a in alarms)
        cmd = self._sway_gate(imu, cmd)
        try:
            g = pr.step(state, imu, (0.0, 0.0, 0.0) if quiet else cmd, self.dt)
        except ValueError as e:
            self.policy_bad += 1
            if self.policy_bad == 1:
                self.log.event(f"policy: no observation ({e}); holding")
            if self.policy_bad >= self.lim.missing_ticks:
                self._enter("hold", state, reason=f"policy: {e}")
            return self.targets
        if self.policy_bad:
            self.log.event(f"policy: observation back after {self.policy_bad} ticks")
            self.policy_bad = 0
        arm = pr.arm_targets(self.dt)             # 11-25 arm swing: arm servos follow the policy's gait clock (meta arm_swing)
        if arm is not None and hasattr(self.backend, "write_arms"):
            ok = bool(self.backend.write_arms(arm, pr.arm_stand(), wide=pr.arm_wide))
            if ok != getattr(self, "arms_swinging", None):
                self.log.event("arm swing: on (arm servos follow the gait clock)" if ok else
                               "arm swing: REFUSED by the backend (no verified arm_swing_sign / no recorded arm home) - arms hold")
            self.arms_swinging = ok
        ramp_s, base = self.lim.policy_ramp_s, stand
        pe = getattr(self.cfg, "policy_entry", None) or {}
        if pe:
            # 12-01 opt-in (robot No. 3): fade in from the pose RL was entered from (with skip_stand_blend that is the stand
            # mode pose, not the policy stand pose - fading from the latter would yank the joints there first), over
            # action_ramp_s.  Robots without policy_entry keep the line below exactly as before.
            ramp_s = float(pe.get("action_ramp_s", ramp_s) or 0)
            if pe.get("skip_stand_blend") and getattr(self, "policy_entry_pose", None):
                base = {k: self.policy_entry_pose.get(k, stand[k]) for k in stand}
        ramp = min(1.0, (self.now - self.policy_live_t) / ramp_s) if ramp_s > 0 else 1.0
        if ramp < 1.0:                       # the network still sees its own raw actions; only what reaches the servos fades in
            g = {k: base[k] + ramp * (v - base[k]) for k, v in g.items()}
        return g

    def posture(self, name: str) -> dict[str, float]:
        """stand / crouch pose actually used: the gait's IK pose plus the user's saved trim (关节 tab 「存为站姿」)."""
        p = self.poses.apply(name, self.gait.posture(name), self.gait.posture("stand"))
        ov = getattr(self.cfg, "stand_pose_override", None)
        if name == "stand" and ov:                  # 12-01 opt-in (robot No. 3): the stand mode pose from the description
            p = dict(p)
            p.update({k: v for k, v in ov.items() if k in p})
        return p

    def save_pose(self, kind: str) -> dict:
        """Store the pose held right now (manual targets) as the stand or crouch pose.  Only from manual mode."""
        if self.mode != "manual" or not self.targets:
            raise RuntimeError("pose the robot in manual mode first (关节 tab), then save")
        return self.poses.save(kind, dict(self.targets), self.gait.posture("stand"), self.gait.posture("crouch"))

    def clear_pose(self, kind: str) -> None:
        kept = self.poses.clear(kind)
        self.log.event(f"saved pose(s) cleared: {kind}" + (f", previous file archived -> {kept}" if kept else ""))

    @staticmethod
    def _pose_dist(a: dict[str, float], b: dict[str, float]) -> float:
        return max((abs(a[k] - b[k]) for k in a if k in b), default=0.0)

    def _stand_or_walk(self, vx: float, turn: float, vy: float = 0.0) -> dict[str, float]:
        """Mode stand.  The user's stand pose (e.g. straight legs) is not a walking stance: the gait is built around its
        own bent-knee stance (knee ~40 deg) and adding a straight-leg trim on top clamps the knees at 0 - the robot
        shuffled on locked legs (11-01 19:00: forward = stepping in place, knees only 3..26 deg).  So a walk command first
        blends (foot space, blend_s) down into the walk stance, steps run there, and after walk_linger_s without a
        command the robot blends back up into the stand pose."""
        lim = self.lim
        stand_pose = self.posture("stand")
        walk_pose = self.gait.posture("stand")
        want = abs(vx) > 0.05 or abs(turn) > 0.05 or abs(vy) > 0.05
        if want:
            self.walk_linger = self.now + lim.walk_linger_s
        if self.stance == "walk":
            self.gait.set_command(vx, turn, vy)
            g = self.gait.step(self.dt)
            if not self.gait.walking and not want and self.now >= self.walk_linger:
                self.stance = "stand"
                if self._pose_dist(walk_pose, stand_pose) > math.radians(2):
                    self.blend = (dict(self.targets or walk_pose), stand_pose, self.now, lim.blend_s)
                    self.blend_kind = "to_stand"
                    self.log.event("walking stopped: back to the stand pose")
                return stand_pose
            return g
        self.gait.set_command(0.0, 0.0)
        if want and self.blend_kind != "to_walk":
            if self._pose_dist(stand_pose, walk_pose) <= math.radians(2):
                self.stance = "walk"                              # stand pose already is the walk stance: step right away
                self.gait.set_command(vx, turn, vy)                   # (a running stand blend just continues into the gait)
                return self.gait.step(self.dt)
            self.blend = (dict(self.targets or stand_pose), walk_pose, self.now, lim.blend_s)
            self.blend_kind = "to_walk"
            self.log.event("walk command: lowering into the walk stance first")
        return walk_pose if self.blend_kind == "to_walk" else stand_pose

    def _run_action(self) -> dict[str, float]:
        """Mode stand with a motion requested/running: ramp out of walking, blend into the walk stance, then play."""
        lim = self.lim
        self.walk_linger = self.now + lim.walk_linger_s          # stand back up only a while after the motion
        walk_pose = self.gait.posture("stand")
        with self._lock:
            ab, self.action_abort = self.action_abort, False
        if ab and self.action is not None:
            self.log.event(f"action {self.action.name} aborted at {self.action.phase}")
            self.action.abort()
        if self.action is None:
            if self.gait.walking:
                self.gait.set_command(0.0, 0.0)
                return self.gait.step(self.dt)
            if self.stance != "walk":
                if self.blend_kind != "to_walk":
                    stand_pose = self.posture("stand")
                    if self._pose_dist(stand_pose, walk_pose) <= math.radians(2):
                        self.stance = "walk"
                    else:
                        self.blend = (dict(self.targets or stand_pose), walk_pose, self.now, lim.blend_s)
                        self.blend_kind = "to_walk"
                        self.log.event("action: lowering into the walk stance first")
                if self.stance != "walk":
                    return walk_pose
            if self.blend is not None:
                return walk_pose
            from .motions import make_action
            name, params = self.action_req
            self.action_req = None
            self.action = make_action(name, self.gait, **params)
            self.log.event(f"action {name} start")
        g = self.action.step(self.dt)
        if g is None:
            a = self.action
            self.action_last = f"{a.name} {'aborted' if a.aborted else 'done'}"
            self.log.event(f"action {a.name} {'aborted, back on both feet' if a.aborted else 'done'}")
            self.action = None
            return walk_pose
        return g

    def _leg_cart(self, pose: dict[str, float], s: str):
        """Foot-space coordinates of one leg for a joint pose (generator-specific: 8-DoF (x, z, sole pitch, hip roll),
        6-DoF (x, y, z, yaw, pitch, roll) of the foot); None if the pose is incomplete."""
        return self.gait.leg_cart(pose, s)

    def _blend(self, g: dict[str, float]) -> dict[str, float]:
        """Min-jerk blend from the pose at the mode change into the generator output.  Interpolated in foot space
        (ankle x/z under the hip + sole pitch + hip roll, joints by IK each tick), not in joint space: a joint-space
        path between straight legs and a deep crouch swings the hip 57 mm back while the body has only dropped 20 % of
        the way (11-01: fell over both ways).  Falls back to joint space for a leg the IK cannot reach."""
        if self.blend is None:
            return g
        start, end, t0, dur = self.blend
        s = min(1.0, (self.now - t0) / dur)
        s = s * s * s * (10 - 15 * s + 6 * s * s)
        if s >= 1.0:
            self.blend = None
            return g
        out = {k: start.get(k, g[k]) + (g[k] - start.get(k, g[k])) * s for k in g}       # joint-space default
        if self.entry_wide:                 # a start outside the limits: foot-space IK would mirror a -20 deg knee to +20
            return out
        for side in "LR":
            a, b = self._leg_cart(start, side), self._leg_cart(g, side)
            if a is None or b is None:
                continue
            c = tuple(a[i] + (b[i] - a[i]) * s for i in range(len(a)))
            try:
                out.update(self.gait.leg_ik(side, c))      # margin 0: straight legs are a legal end pose (2 mm = 17 deg of knee at the singularity)
            except (ValueError, ZeroDivisionError):
                pass                                                                       # unreachable: keep joint-space
        return out

    def _set_entry_wide(self, wide: dict):
        for k in set(self.entry_wide) | set(wide):
            self.cfg.joint(k).entry_bounds = wide.get(k)
        if self.entry_wide and not wide:
            self.log.event("entry blend done: joint limits back to normal")
        self.entry_wide = dict(wide)

    def _rate_limit(self, targets: dict[str, float]) -> dict[str, float]:
        """Joint limits + speed limit, applied to everything that reaches the bus.  A pose outside the limits (robot posed
        by hand while torque was off) is pulled inside at the speed limit, not clamped in one write by the tick mapping."""
        if self.entry_wide and self.blend is None:
            self._set_entry_wide({})                               # the entry blend is over: the normal limits again
        targets = {k: (min(max(v, self.entry_wide[k][0]), self.entry_wide[k][1]) if k in self.entry_wide
                       else self.cfg.joint(k).clamp(v, 0.0)) for k, v in targets.items()}
        if not self.targets:
            return targets
        lim = self.lim.max_joint_speed_radps * self.dt
        out = {}
        for k, v in targets.items():
            prev = self.targets.get(k, v)
            out[k] = prev + max(-lim, min(lim, v - prev))
        return out

    def _update_missing(self, state: dict):
        for n in self.cfg.names:
            self.missing[n] = 0 if (n in state and state[n].get("ok", True)) else self.missing[n] + 1

    def _balance(self, targets: dict[str, float], imu: dict | None) -> dict[str, float]:
        """IMU balance by a body shift in foot space (6-DoF legs): PD on the lean -> both feet offset (dx, dy) relative to
        the pelvis through the leg IK, soles kept flat.  No IMU / gains 0 = no-op; the shift decays to 0 when the IMU
        drops out so a dead sensor never leaves an offset in."""
        lim = self.lim
        six = getattr(self.gait, "six_dof", False)
        step = lim.bal_rate_mmps * self.dt
        if not lim.balance_on or imu is None or not imu["ok"] or not six:
            self._bal_prev = None
            self.bal = [b + max(-step, min(step, -b)) for b in self.bal]
            if not any(abs(b) > 1e-3 for b in self.bal):
                return targets
        else:
            lx, ly = imu["lean_x"], imu["lean_y"]
            if self._bal_prev is not None:
                for i, (v, p) in enumerate(((lx, self._bal_prev[0]), (ly, self._bal_prev[1]))):
                    self._bal_rate[i] += 0.3 * ((v - p) / self.dt - self._bal_rate[i])      # ~70 ms low-pass on the rate
            self._bal_prev = (lx, ly)
            want = (lim.bal_roll_kp * ly + lim.bal_roll_kd * self._bal_rate[1],            # dy (mm, + = feet to the left)
                    lim.bal_pitch_kp * lx + lim.bal_pitch_kd * self._bal_rate[0])          # dx (mm, + = feet forward)
            for i, w in enumerate(want):
                w = max(-lim.bal_max_mm, min(lim.bal_max_mm, w))
                self.bal[i] += max(-step, min(step, w - self.bal[i]))
        dy, dx = self.bal[0] / 1000.0, self.bal[1] / 1000.0
        out = dict(targets)
        for side in "LR":
            c = self.gait.leg_cart(targets, side)
            if c is None:
                continue
            c = list(c)
            c[0] += dx
            c[1] += dy
            try:
                out.update(self.gait.leg_ik(side, c))
            except (ValueError, ZeroDivisionError):
                pass                                        # unreachable: leave that leg as the gait asked
        return out

    def _heading_hold(self, vx: float, turn: float, vy: float, imu: dict | None, walking: bool | None = None,
                      max_turn: float | None = None, in_place: bool = False) -> float:
        """Walking with no turn asked for: hold the heading the walk started with (gyro-integrated yaw) by a P turn command.
        A turn command from the user, or standing still, releases the hold and takes the current heading as the new reference.
        `walking` defaults to the hand gait's state; the policy branch passes its own (11-06)."""
        lim = self.lim
        if walking is None:
            walking = self.gait.walking
        if max_turn is None:
            max_turn = lim.yaw_hold_max
        still = vx == 0.0 and vy == 0.0 and not in_place      # in_place (11-28): a turn-following dance holds its heading at zero speed
        if imu is None or not imu["ok"] or turn != 0.0 or still or not walking:
            if self.yaw_ref is not None and (turn != 0.0 or still):
                self.yaw_ref = None
            self.turn_hold = 0.0
            return turn
        if self.yaw_ref is None:
            self.yaw_ref = self.yaw_gyro
            self.log.event(f"heading hold on: ref {self.yaw_ref:.1f} deg (kp {lim.yaw_hold_kp}, max {max_turn})")
        err = self.yaw_ref - self.yaw_gyro
        self.turn_hold = max(-max_turn, min(max_turn, lim.yaw_hold_kp * err))
        return self.turn_hold

    FUSED_YAW_IMUS = ("bno08x", "sim")      # heading fused inside the module from the gyro alone (no magnetometer)
    YAW_SIGN_MIN = (50, 2.0, 0.7)           # ticks, deg^2 of module yaw steps, |correlation| with the gyro steps: then the sign is known

    def _update_heading(self, imu: dict) -> None:
        """yaw_gyro (deg, + = left): the heading the heading hold works on.
        11-28: integrating the gyro z sampled once per 20 ms tick loses most of a stepping dance's slow turn (sim, D23_l:
        true heading +29 deg in 36 s, integrated gyro +4 - the contact spikes alias), so the heading hold held a heading
        the robot did not have.  A module that fuses the heading itself at its own rate (BNO08x game rotation vector,
        ~180 Hz; the simulator) gives the change of its yaw instead.  Its sign against this code's + = left is learnt, not
        assumed: until the gyro has confirmed it (YAW_SIGN_EVIDENCE), and for WitMotion (magnetic yaw, useless next to 12
        servos), the gyro is integrated as before."""
        gz_step = float(imu["gz"]) * self.dt
        y = imu.get("yaw")
        if imu.get("kind") not in self.FUSED_YAW_IMUS or y is None:
            self._yaw_prev = None
            self.yaw_gyro += gz_step
            return
        y = float(y)
        prev, self._yaw_prev = getattr(self, "_yaw_prev", None), y
        if prev is None:
            if getattr(self, "_yaw_base", None) is None:
                self._yaw_base, self._yaw_mod_sum = self.yaw_gyro, 0.0
            self.yaw_gyro += gz_step
            return
        dy = ((y - prev + 180.0) % 360.0) - 180.0
        self._yaw_mod_sum = getattr(self, "_yaw_mod_sum", 0.0) + dy
        sign = getattr(self, "yaw_module_sign", 0)
        if sign == 0:
            n, sxy, sxx, syy = getattr(self, "_yaw_sign_ev", None) or (0, 0.0, 0.0, 0.0)
            n, sxy, sxx, syy = n + 1, sxy + dy * gz_step, sxx + dy * dy, syy + gz_step * gz_step
            self._yaw_sign_ev = (n, sxy, sxx, syy)
            ev = sxy / max((sxx * syy) ** 0.5, 1e-12)         # correlation of the two per-tick heading steps
            if n >= self.YAW_SIGN_MIN[0] and sxx >= self.YAW_SIGN_MIN[1] and abs(ev) >= self.YAW_SIGN_MIN[2]:
                # the module's heading from its first sample replaces what the gyro integrated meanwhile: the error the
                # aliased gyro built up before the sign was known (sim D23_l: 15 deg in the first 12 s) is not kept
                self.yaw_module_sign = sign = 1 if ev > 0 else -1
                fixed = self._yaw_base + sign * self._yaw_mod_sum
                self.log.event(f"heading from the {imu.get('kind')} module's own yaw (sign {sign:+d}, correlation {ev:+.2f} over {n} ticks); "
                               f"was the integrated gyro, corrected {fixed - self.yaw_gyro - sign * dy:+.1f} deg")
                self.yaw_gyro = fixed
                return
        self.yaw_gyro += sign * dy if sign else gz_step

    SERVO_ACC_RANGE = (30, 254)

    def apply_servo_acc(self, value: int, why: str = "") -> dict:
        """11-28 (user: "every model, above all the tested ones, should run with the servo acceleration it was trained or
        tested well at; set it when the model is enabled or switched, then you can change the acceleration for a test
        whenever needed").  REG 85 (max acceleration, EEPROM) of the leg servos (cfg.ids) := value: it is what caps the
        acceleration (REG_ACC 41 made no difference, 11-06; 85 = 50 -> 70 on 11-26 changed every model).  A servo already
        at the value is not written (EEPROM wear); every write is read back; all or nothing - if one servo fails, the
        ones already written go back.  Never while the policy drives the joints, and mode policy is refused meanwhile.
        The servos keep holding their goals (no torque change, nothing moves).  Sim backend: only remembered."""
        lo, hi = self.SERVO_ACC_RANGE
        value = int(value)
        if not lo <= value <= hi:
            raise ValueError(f"舵机加速度 {value} 超出 {lo}..{hi}")
        if self.mode == "policy" or self.requested == "policy":
            raise RuntimeError("正在 RL 行走，不能改舵机加速度：先点「站立」（或卸力）")
        bus = getattr(self.backend, "bus", None)
        if bus is None or not hasattr(bus, "write_eeprom_verified"):
            self.servo_acc = value
            return dict(ok=True, value=value, written=[], old={}, sim=True)
        from .feetech import REG_MAX_ACC, BusError
        ids = list(self.cfg.ids)
        old, written = {}, []
        self.servo_acc_busy = True
        try:
            for i in ids:                                    # every servo must answer before anything is written
                old[i] = bus.stable_read_u8(i, REG_MAX_ACC)
            for i in ids:
                if old[i] != value:
                    bus.write_eeprom_verified(i, REG_MAX_ACC, value)
                    written.append(i)
        except (BusError, OSError, IndexError) as e:
            restore = {}
            for i in written:
                try:
                    bus.write_eeprom_verified(i, REG_MAX_ACC, old[i])
                except (BusError, OSError, IndexError) as e2:
                    restore[i] = repr(e2)[:80]
            self.log.event(f"servo acc -> {value} FAILED {why}: {e}; restored {written} {('errors ' + str(restore)) if restore else ''}")
            raise RuntimeError(f"设置舵机加速度 {value} 失败（{e}），已改回原值") from e
        finally:
            self.servo_acc_busy = False
        for i in ids:
            if i in self.servo_motion_regs:
                self.servo_motion_regs[i]["max_acc"] = value
        prev = sorted(set(old.values()))
        self.servo_acc = value
        self.log.event(f"servo acc (REG 85, leg servos {ids[0]}..{ids[-1]}) {prev} -> {value}: wrote {len(written)} {why}".rstrip())
        return dict(ok=True, value=value, written=written, old=old)

    def imu_zero(self) -> dict:
        """The lean held now (standing still in the stand pose) becomes the zero; persisted in config/imu.json."""
        if self.imu is None:
            raise RuntimeError("no IMU")
        if self.mode not in ("stand", "off", "manual"):
            raise RuntimeError(f"record the IMU zero standing still (mode {self.mode})")
        r = self.imu.record_zero()
        self.log.event(f"imu zero recorded: lean fwd {r['lean_x']} left {r['lean_y']}")
        return r

    def arm_home(self) -> dict:
        """11-24: the pose the arm servos (hold_ids) are in now becomes their home; persisted in config/arm_home.json.
        Mode must be off (arms posed by hand).  From the next torque-on the arms creep to this pose and hold it."""
        if self.mode != "off":
            raise RuntimeError(f"record the arm home with torque off (mode {self.mode}): pose the arms by hand first")
        if not hasattr(self.backend, "record_arm_home"):
            raise RuntimeError("this backend has no arm servos")
        r = self.backend.record_arm_home()
        self.log.event(f"arm home recorded: ticks {r['ticks']} (deg from centre {r['deg_from_centre']})")
        return r

    def dance(self, name: str, folder) -> dict:
        """11-26: play the arm dance <folder>/pry_dance_<name>.npz (rl/make_pry_dance.py) while standing (mode stand)."""
        import re
        from pathlib import Path
        import numpy as np
        if self.mode != "stand":
            raise RuntimeError(f"dance only in mode stand (now {self.mode})")
        if not re.fullmatch(r"[a-z0-9_]{1,40}", str(name)) or not hasattr(self.backend, "dance_start"):
            raise RuntimeError(f"no dance {name!r}")
        f = Path(folder) / f"pry_dance_{name}.npz"
        if not f.exists():
            raise RuntimeError(f"no dance file {f.name} on the board")
        z = np.load(f, allow_pickle=False)
        if int(z["fps"]) != int(round(self.rate)):
            raise RuntimeError(f"dance {name} is sampled at {int(z['fps'])} Hz, the controller runs at {self.rate:.0f}")
        comp = self._dance_legcomp(str(name), Path(folder))
        r = self.backend.dance_start(str(name), [str(n) for n in z["arm_names"]], z["arm_q"].tolist())
        if comp is not None and len(comp["q"]) != int(r["samples"]):      # the backend plays dance_from_home's length
            why = f"leg compensation has {len(comp['q'])} samples, the dance plays {r['samples']}"
            if getattr(self.cfg, "dance_require_legcomp", False):
                self.backend.dance_stop(why)
                raise RuntimeError(f"dance {name} refused: {why} (dance_require_legcomp)")
            self.log.event(f"dance {name}: {why} - playing without leg compensation")
            comp = None
        self.dance_comp = comp
        self.dance_arm_com = self._dance_arm_com(Path(folder)) if comp is not None and not comp.get("together") else None
        self._dance_audio_start(str(name), Path(folder), z)
        self.log.event(f"dance {name}: {r['samples']} samples, {r['seconds']} s"
                       + (f", leg compensation {comp['names']} {comp['lo_deg']:+.1f}..{comp['hi_deg']:+.1f} deg" if comp else ""))
        return r

    DANCE_LEG_MAX_DEG = 20.0            # leg compensation: largest offset from the stand pose (the default tracks: ankle pitch)
    DANCE_LEG_RATE_DPS = 60.0           # ... and how fast the controller lets an offset move (also the creep back to 0)
    DANCE_LEG_FULL_MAX_DEG = 35.0       # 12-11 a track that asks for more (max_offset_deg / rate_dps in its file): hard caps
    DANCE_LEG_FULL_RATE_DPS = 120.0
    DANCE_LEG_FULL_HOLD_S = 2.0         # ... stopped mid-dance: the legs keep their pose this long while the arms creep home
    DANCE_ARMS_HOME_TICKS = 2.0         # 12-14 a stopped dance: arms this close to the home count as home (legs then finish)
    DANCE_LEG_FULL_RETURN_DPS = 10.0   # (44 deg/s), then the largest offset goes back this slowly, the others in proportion

    def _dance_legcomp(self, name: str, folder) -> dict | None:
        """12-08 (robot No. 4 fell forward in 'hello'): the dance's leg compensation track, <folder>/legcomp/<robot>/<name>.npz
        (rl/r4_tools/r4_dance_legcomp.py) - per sample offsets added to the stand pose so the CoM stays over the feet while the
        arms reach forward.  Checked here: made for THIS stand pose, known leg joints, |offset| <= 20 deg (the sample count
        against what the backend plays: Controller.dance).
        Missing / not matching: None, unless the robot json sets dance_require_legcomp (then the dance is refused).
        12-11 (xmas1 as an open-loop dance: all 12 leg joints, knee bends on every beat - offsets to 28 deg, 73 deg/s): a track
        file may carry max_offset_deg and rate_dps (rl/r4_tools/r4_xmas_openloop.py).  Then the offsets may reach max_offset_deg
        (<= 35) and move at rate_dps (<= 120) instead of 20 deg / 60 deg/s, every sample must stay 2 deg inside the joint
        limits, and a stopped dance brings all leg joints back to the stand pose TOGETHER (_dance_legs).  Files without the
        two entries (every dance before xmas1) are checked and played exactly as before."""
        import json
        import math
        import numpy as np
        need = bool(getattr(self.cfg, "dance_require_legcomp", False))
        f = folder / "legcomp" / self.cfg.name / f"{name}.npz"
        why = ""
        if not f.exists():
            why = f"no leg compensation file legcomp/{self.cfg.name}/{name}.npz"
        else:
            z = np.load(f, allow_pickle=False)
            names, q = [str(n) for n in z["leg_names"]], np.asarray(z["leg_q"], float)
            made_for = json.loads(str(z["stand_pose_json"]))
            now = {k: round(v, 6) for k, v in sorted((getattr(self.cfg, "stand_pose_override", {}) or {}).items())}
            known = {j.name for j in self.cfg.joints}
            full = "max_offset_deg" in z.files or "rate_dps" in z.files
            max_deg = float(z["max_offset_deg"]) if "max_offset_deg" in z.files else self.DANCE_LEG_MAX_DEG
            rate_dps = float(z["rate_dps"]) if "rate_dps" in z.files else self.DANCE_LEG_RATE_DPS
            if q.ndim != 2 or q.shape[1] != len(names) or len(q) == 0:
                why = f"leg compensation shape {q.shape} does not match its {len(names)} joints"
            elif made_for != now:
                why = "leg compensation was made for another stand pose (re-run rl/r4_tools/r4_dance_legcomp.py)"
            elif not set(names) <= known:
                why = f"leg compensation joints {sorted(set(names) - known)} unknown"
            elif full and not (0.0 < max_deg <= self.DANCE_LEG_FULL_MAX_DEG and 0.0 < rate_dps <= self.DANCE_LEG_FULL_RATE_DPS):
                why = (f"leg track asks for {max_deg:g} deg / {rate_dps:g} deg/s, the controller allows "
                       f"{self.DANCE_LEG_FULL_MAX_DEG:g} / {self.DANCE_LEG_FULL_RATE_DPS:g}")
            elif not np.all(np.isfinite(q)) or float(np.max(np.abs(q))) > math.radians(max_deg) + 1e-9:
                why = f"leg compensation offsets non-finite or beyond {max_deg:g} deg"
            elif full and float(np.max(np.abs(np.diff(q, axis=0)), initial=0.0)) > math.radians(rate_dps) * self.dt + 1e-9:
                why = f"leg track moves faster than its rate_dps {rate_dps:g} deg/s"
            elif full and (why := self._dance_leg_limits(names, q)):
                pass
            else:
                out = dict(dance=name, names=names, q=q, lo_deg=math.degrees(float(q.min())), hi_deg=math.degrees(float(q.max())))
                if full:
                    out.update(rate=math.radians(rate_dps), together=True)
                return out
        if need:
            raise RuntimeError(f"dance {name} refused: {why} (dance_require_legcomp)")
        self.log.event(f"dance {name}: {why} - playing without leg compensation")
        return None

    def _dance_arm_com(self, folder):
        """12-14: <folder>/legcomp/<robot>/arm_com.json (rl/r4_tools/r4_arm_com_fit.py) - the ankle offset for any arm pose, used
        while a stopped dance's arms creep home (_dance_legs).  Missing / made for another stand pose: None (logged)."""
        from .arm_com import ArmCom
        f = folder / "legcomp" / self.cfg.name / "arm_com.json"
        if not f.exists() or not hasattr(self.backend, "arm_pose"):
            return None
        try:
            return ArmCom.load(f, getattr(self.cfg, "stand_pose_override", {}) or {})
        except (ValueError, KeyError, OSError) as e:
            self.log.event(f"arm_com model not used: {e}")
            return None

    def _dance_leg_limits(self, names: list, q) -> str:
        """a full leg track (12-11): stand pose + offset of every sample at least 2 deg inside the joint's limits ('' = ok)"""
        import math
        over = {k: v for k, v in (getattr(self.cfg, "stand_pose_override", {}) or {}).items() if isinstance(v, (int, float))}
        joints = {j.name: j for j in self.cfg.joints}
        m = math.radians(2.0)
        for k, n in enumerate(names):
            j = joints[n]
            base = float(over.get(n, j.home_rad))
            lo, hi = base + float(q[:, k].min()), base + float(q[:, k].max())
            if lo < j.lower_rad + m or hi > j.upper_rad - m:
                return (f"leg track takes {n} to {math.degrees(lo):+.1f}..{math.degrees(hi):+.1f} deg, limits "
                        f"{math.degrees(j.lower_rad):+.1f}..{math.degrees(j.upper_rad):+.1f} (2 deg margin)")
        return ""

    def _dance_report(self) -> None:
        """12-08: one event when a dance ends (done / stopped by the arm load limit / stopped), with each arm joint's peak load"""
        last = getattr(self.backend, "dance_last", None) or {}
        if last and last is not getattr(self, "_dance_reported", None):
            self._dance_reported = last
            self.log.event(f"dance {last.get('name')} end: {last.get('end')} after {last.get('samples')} samples, "
                           f"arm peak load % {last.get('peak_load', {})}")

    def _dance_legs(self, g: dict) -> dict:
        """add the playing dance's leg compensation (Controller.dance) to the stand targets; after the dance ends or is stopped
        the offsets creep back to 0 at 60 deg/s.  No dance / no compensation: g unchanged.
        12-11 a full leg track (_dance_legcomp: rate / together): follows the track at its own rate_dps.  Stopped mid-dance
        (button / arm load limit) the leg pose still balances arms that are up or forward, and the arms need up to 3.5 s to
        creep home: the offsets are held DANCE_LEG_FULL_HOLD_S, then shrink in proportion (largest one at
        DANCE_LEG_FULL_RETURN_DPS) so the legs go back through poses of one straight line.  Sim, calibrated body: back at
        once (60 or 10 deg/s) fell forward about 1 s after a stop at 20.5 / 30 / 44.5 s."""
        comp, off = getattr(self, "dance_comp", None), getattr(self, "dance_leg_off", None)
        ending = getattr(self, "dance_leg_ending", False)          # 12-14: a dance with compensation just ended / was stopped
        if comp is None and not off and not ending:
            return g
        d = getattr(self.backend, "dance", None) or {}
        want = {}
        step = 1.0472 * self.dt                                  # 60 deg/s
        if comp is not None and d.get("name") == comp["dance"]:
            i = min(int(d.get("i", 0)), len(comp["q"]) - 1)
            want = {n: float(comp["q"][i, k]) for k, n in enumerate(comp["names"])}
            step = float(comp.get("rate", 1.0472)) * self.dt
            self.dance_leg_together = bool(comp.get("together", False))
        elif comp is not None:
            self.dance_comp = None                               # the dance is over (done / stopped / refused)
            ending = self.dance_leg_ending = True
        off = dict(off or {})
        big = max((abs(v) for v in off.values()), default=0.0)
        if want:
            self.dance_leg_held = 0
            self.dance_leg_stop, ending, self.dance_leg_ending = None, False, False
        rem_fn = getattr(self.backend, "arm_remaining_ticks", None)
        rem = float(rem_fn()) if rem_fn is not None and not want else 0.0
        model = getattr(self, "dance_arm_com", None)
        arms_out = rem > self.DANCE_ARMS_HOME_TICKS
        if not want and ending and not getattr(self, "dance_leg_together", False) and rem_fn is not None and (
                big > 1e-6 or (model is not None and arms_out)):
            # 12-14 robot No. 4 'star' stopped by the button at 7.8 s: the ankle offsets (+10 deg) went back at 60 deg/s in
            # 0.25 s while the arms were still forward (they creep home at 44 deg/s) -> fell forward 0.5 s later; the
            # calibrated sim fell the same way (stops at 7.8 / 12 / 20 s).  Now the offsets shrink in step with the arms:
            # offset = offset at the stop * (arm ticks still to go / arm ticks to go at the stop), still <= 60 deg/s.
            # 12-14 (star stopped at 23 s still fell: the arms, 136 deg up, come down through forward poses the shrinking
            # offset did not cover) with the arm CoM model (arm_com.json): the offset the arms' CURRENT pose needs.
            st = getattr(self, "dance_leg_stop", None)
            if st is None:
                st = self.dance_leg_stop = dict(off=dict(off), rem=rem)
            if model is not None:
                a = model.offset(self.backend.arm_pose()) if arms_out else 0.0
                goal = {n: a for n in model.legs}
            else:
                frac = min(1.0, rem / st["rem"]) if st["rem"] > self.DANCE_ARMS_HOME_TICKS else 0.0
                goal = {n: v * frac for n, v in st["off"].items()}
            for n in set(off) | set(goal):
                cur, w = off.get(n, 0.0), goal.get(n, 0.0)
                off[n] = cur + max(-step, min(step, w - cur))
        elif not want and getattr(self, "dance_leg_together", False) and big > 1e-6:
            self.dance_leg_held = getattr(self, "dance_leg_held", 0) + 1
            if self.dance_leg_held * self.dt > self.DANCE_LEG_FULL_HOLD_S:
                k = max(0.0, 1.0 - math.radians(self.DANCE_LEG_FULL_RETURN_DPS) * self.dt / big)    # all reach 0 in the same tick
                off = {n: v * k for n, v in off.items()}
        else:
            for n in set(off) | set(want):
                cur, w = off.get(n, 0.0), want.get(n, 0.0)
                off[n] = cur + max(-step, min(step, w - cur))
        off = {n: v for n, v in off.items() if abs(v) > 1e-6 or n in want}
        self.dance_leg_off = off
        if not off:
            self.dance_leg_together = False
            if not (ending and model is not None and rem_fn is not None and arms_out):   # arms still coming home: keep following
                self.dance_leg_stop, self.dance_leg_ending, self.dance_arm_com = None, False, None
            return g
        out = dict(g)
        for n, v in off.items():
            if n in out:
                out[n] = out[n] + v
        return out

    def dance_stop(self) -> None:
        if hasattr(self.backend, "dance_stop"):
            self.backend.dance_stop("stopped by the user")
            self.log.event("dance stopped")
        self._dance_audio_kill("dance stopped")

    def _dance_audio_start(self, name: str, folder, z) -> None:
        """12-08 (user: dances that sing along): a dance file with an 'audio' entry (a wav next to it in the dances folder,
        rl/r4_tools/r4_song.py) is played with aplay on cfg.dance_audio_card from the first dance sample; the dance file was made
        with the song's timing.  No entry: silent as before.  A missing file / aplay error is logged, the dance goes on."""
        import subprocess
        self._dance_audio_kill("a new dance")
        if "audio" not in getattr(z, "files", []):
            return
        f = folder / str(z["audio"])
        if f.suffix != ".wav" or f.parent != folder or not f.exists():
            self.log.event(f"dance {name}: song {f.name} missing - dancing without it")
            return
        import re
        m = re.search(r"CARD=([^,]+)", self.cfg.dance_audio_card)
        vol = str(getattr(self.cfg, "dance_audio_volume", "") or "")
        if m and vol:                                                # 12-08: after a boot the card's PCM was at 0 % (silent)
            try:
                r = subprocess.run(["amixer", "-c", m.group(1), "sset", "PCM", vol], capture_output=True, text=True, timeout=2)
                if r.returncode != 0:
                    self.log.event(f"dance {name}: amixer PCM {vol} failed: {r.stderr.strip()[:120]}")
            except (OSError, subprocess.TimeoutExpired) as e:
                self.log.event(f"dance {name}: amixer failed ({e})")
        try:
            self.dance_audio = subprocess.Popen(["aplay", "-q", "-D", self.cfg.dance_audio_card, str(f)],
                                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.dance_audio_name = name
            self.log.event(f"dance {name}: singing {f.name} on {self.cfg.dance_audio_card}")
        except OSError as e:
            self.dance_audio = None
            self.log.event(f"dance {name}: aplay failed ({e}) - dancing without the song")

    def _dance_audio_check(self) -> None:
        """every 10 ticks while a song plays: it ended by itself (log an aplay error), or the dance was stopped early (kill it)"""
        p = self.dance_audio
        rc = p.poll()
        if rc is not None:
            err = (p.stderr.read() or b"").decode(errors="replace").strip()[-200:] if p.stderr else ""
            if rc != 0:
                self.log.event(f"dance {getattr(self, 'dance_audio_name', '')}: aplay exit {rc} {err}")
            self.dance_audio = None
            return
        d = getattr(self.backend, "dance", None) or {}
        if d.get("name") != getattr(self, "dance_audio_name", None):
            last = getattr(self.backend, "dance_last", None) or {}
            if last.get("end") != "done":                            # stopped / load limit / torque off: the song stops too
                self._dance_audio_kill(f"dance ended: {last.get('end', self.mode)}")

    def _dance_audio_kill(self, why: str) -> None:
        p = getattr(self, "dance_audio", None)
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=0.5)
            except Exception:                                        # noqa: BLE001 - never block the control loop longer
                p.kill()
            self.log.event(f"song stopped: {why}")
        self.dance_audio = None

    def arm_home_shift(self, joints: dict) -> dict:
        """11-26: move the recorded home of arm joints by ticks (joint name -> ticks); standing or torque off, never walking."""
        if self.mode not in ("stand", "off"):
            raise RuntimeError(f"arm home shift only in mode stand / off (now {self.mode})")
        # 12-01 robot No. 3: the head (head_servo_ids) and grippers (gripper_servo_ids) are hold servos too - their home moves the same way
        ids = dict(getattr(self.cfg, "arm_servo_ids", {}) or {})
        ids.update(getattr(self.cfg, "head_servo_ids", {}) or {})
        ids.update(getattr(self.cfg, "gripper_servo_ids", {}) or {})
        ids = {k: v for k, v in ids.items() if isinstance(v, int)}
        if not joints or any(j not in ids for j in joints) or not hasattr(self.backend, "shift_arm_home"):
            raise RuntimeError(f"unknown arm joint in {sorted(joints)} (have {sorted(ids)})")
        r = self.backend.shift_arm_home({ids[j]: int(v) for j, v in joints.items()})
        self.log.event(f"arm home shifted {dict(joints)} -> ticks {r['ticks']}")
        return r

    def arm_jog(self, joint: str, offset: int, seconds: float = 2.0) -> dict:
        """11-26: one arm servo leaves its home by `offset` ticks for a moment (to see which way it turns).  Only while
        standing with torque on (mode stand): not while walking, not with torque off."""
        if self.mode != "stand":
            raise RuntimeError(f"arm jog only in mode stand (now {self.mode})")
        ids = getattr(self.cfg, "arm_servo_ids", {}) or {}
        if joint not in ids or not hasattr(self.backend, "arm_jog_start"):
            raise RuntimeError(f"no arm servo {joint!r} (have {sorted(ids)})")
        r = self.backend.arm_jog_start(ids[joint], int(offset), float(seconds))
        self.log.event(f"arm jog {joint} (id {ids[joint]}) {int(offset):+d} ticks for {float(seconds):.1f} s")
        return r

    def _imu_safety(self, imu: dict | None, state: dict, alarms: list[str]):
        """Lean -> no walking; sustained fall angle -> FAULT (torque off, latched).  A stale IMU only warns."""
        lim = self.lim
        if imu is None:
            return
        if not imu["ok"]:
            alarms.append("warn imu: no data" + (f" for {imu['age_s']} s" if imu["age_s"] else ""))
            self.fall_since = None
            return
        tilt = imu["tilt"]
        if tilt >= lim.fall_deg:
            self.fall_since = self.fall_since if self.fall_since is not None else self.now
            held = self.now - self.fall_since
            if held >= lim.fall_hold_s and self.mode != "off":
                self._fault(f"fall: body tilted {tilt:.0f} deg (fwd {imu['lean_x']:+.0f}, left {imu['lean_y']:+.0f}) for {held:.2f}s", state)
            alarms.append(f"fall: tilt {tilt:.0f} deg" + ("" if self.mode == "off" else f": torque off after {lim.fall_hold_s}s"))
        else:
            self.fall_since = None
            if tilt >= lim.lean_stop_walk_deg:
                alarms.append(f"lean {tilt:.0f} deg (fwd {imu['lean_x']:+.0f}, left {imu['lean_y']:+.0f}): no walking")

    def _safety(self, state: dict, imu: dict | None = None) -> list[str]:
        lim = self.lim
        alarms = []
        now = self.now
        self._imu_safety(imu, state, alarms)
        for n in self.cfg.names:
            if self.missing[n] >= lim.missing_ticks:
                alarms.append(f"missing {n} ({self.missing[n]} ticks)")
            s = state.get(n)
            if not s:
                continue
            t = s.get("temp")
            if t is not None and t >= lim.temp_warn_c and hasattr(self.backend, "confirm_temp"):
                t2 = self.backend.confirm_temp(n, t, lim.temp_warn_c)      # sync-read temps are dirty on a turning servo
                if t2 != t:
                    self.dirty_temp_reads += 1
                    s["temp"] = t = t2
            if t is not None:
                # 11-07 17:31: walking reads give single-sample spikes of 41..61 C (14-22 per servo per walk) while the 5 s
                # median stays 30..35 C; one spike stopped the RL walk mid-step ("55 C: no walking") or crouched it (61 C)
                # and the robot fell.  confirm_temp's re-read is dirty too on a turning servo.  Every level now uses the
                # median of the last temp_median_ticks reads (real temperature moves degrees per MINUTE).
                hist = self.temp_hist.setdefault(n, collections.deque(maxlen=lim.temp_median_ticks))
                hist.append(t)
                t_raw, t = t, sorted(hist)[len(hist) // 2]
                if t_raw >= lim.temp_warn_c and t < lim.temp_warn_c:
                    self.dirty_temp_reads += 1
                self.temp_hits[n] = self.temp_hits[n] + 1 if t >= lim.temp_off_c else 0
                if t >= lim.temp_off_c:
                    confirmed = self.temp_hits[n] >= lim.temp_confirm_ticks
                    # 11-03: one dirty 100 C read was logged as "torque off" although nothing was switched off
                    alarms.append(f"temp {n} {t} C >= {lim.temp_off_c}: " + ("torque off" if confirmed else
                                  f"read {self.temp_hits[n]}/{lim.temp_confirm_ticks}, torque off if it repeats"))
                    if confirmed:
                        self._fault(f"temp {n} {t} C >= {lim.temp_off_c} C ({self.temp_hits[n]} reads)", state)
                elif t >= lim.temp_crouch_c:
                    alarms.append(f"temp {n} {t} C: crouch")
                    if self.mode == "stand":
                        self._enter("crouch", state, reason=f"{n} {t} C")
                elif t >= lim.temp_stop_walk_c:
                    alarms.append(f"temp {n} {t} C: no walking")
                elif t >= lim.temp_warn_c:
                    alarms.append(f"warn temp {n} {t} C")
            ld = abs(s.get("load", 0.0))
            if ld >= lim.load_off_pct and abs(s.get("speed", 0.0)) < lim.stall_speed_radps:
                self.load_off_since[n] = self.load_off_since[n] or now
                held = now - self.load_off_since[n]
                alarms.append(f"stall {n} load >= {lim.load_off_pct:.0f}% while not turning: torque off after {lim.load_off_hold_s}s")
                if held >= lim.load_off_hold_s:
                    self._fault(f"load {n} {ld:.0f}% >= {lim.load_off_pct:.0f}% stalled for {held:.2f}s", state)
            else:
                self.load_off_since[n] = None
            if ld >= lim.load_stop_walk_pct:
                self.load_since[n] = self.load_since[n] or now
                if now - self.load_since[n] >= lim.load_hold_s:
                    alarms.append(f"load {n} {ld:.0f}% for {now - self.load_since[n]:.1f}s: no walking")
            else:
                self.load_since[n] = None
            err = s.get("error") or 0
            if err:
                alarms.append(f"servo {n} status 0x{err:02x}")
                if err & 0b101100:                                   # temperature / current / overload bits of the servo itself
                    self._fault(f"servo {n} status 0x{err:02x} (overheat/overcurrent/overload)", state)
        if self.imu is None and self.policy is not None and getattr(self.backend, "kind", "") == "servo":
            # 12-14 robot No. 5: no IMU -> every RL start fell back to hold with only "IMU not ok" in the log; say it on the page
            alarms.append("IMU 没有数据：不能 RL 行走（查 IMU 杜邦线，图 docs/img/imu_wiring_40pin.png：1 脚 3.3V→VCC、6 脚→GND、8 脚→IMU RX、10 脚→IMU TX，IMU 灯亮）")
        volts = [s.get("voltage") for s in state.values() if s.get("voltage")]
        if volts:
            v = min(volts)
            if v < lim.volt_crouch_v:
                alarms.append(f"volt {v:.1f} V < {lim.volt_crouch_v}: crouch")
                if self.mode == "stand":
                    self._enter("crouch", state, reason=f"{v:.1f} V")
            elif v < lim.volt_min_walk_v:
                alarms.append(f"volt {v:.1f} V: no walking")
        if self.mode == "off" and not self.paused:
            on = [n for n in self.cfg.names if (state.get(n) or {}).get("torque") == 1]
            if on and on != self.torque_still_on:
                self.log.event(f"torque still ON in mode off: {on} -> re-disabling")
                try:
                    self.backend.torque(False)
                except Exception as e:                        # noqa: BLE001
                    self.log.event(f"re-disable failed: {e}")
            if on:
                alarms.append(f"torque still on: {', '.join(on)} (卸力没生效, 已重发)")
            self.torque_still_on = on
        # alarm edges go to the event log once
        new = [a for a in alarms if a not in self.alarms and not a.startswith("warn")]
        for a in new:
            self.log.event("ALARM " + a)
        return alarms
