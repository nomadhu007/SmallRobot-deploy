"""HTTP remote control (stdlib only), default port 8090.

GET  /                 web page (web/index.html)
GET  /api/state        controller status (mode, command, joint positions/temps/loads, alarms, gait)
GET  /healthz          {"ok": true, "mode": ..., "alarms": n, "tick": n}
POST /api/mode         {"mode": "stand"|"crouch"|"hold"|"off"|"manual"|"policy"}   policy = RL walking (needs --policy / config/policy.npz)
POST /api/cmd          {"vx": -1..1, "turn": -1..1, "vy": -1..1}   refresh every < cmd_timeout_s (0.8 s); vy only on 6-DoF legs
POST /api/estop        stop moving, hold pose (torque stays on)
POST /api/joints       {"L_knee": 55, ...} degrees: goals for mode "manual" (enter it first with /api/mode); moves <= 60 deg/s
                       ("_step": true -> unslewed step <= 10 deg, logged every tick; servo lag test, robot held in the air)
POST /api/servo_params {"speed": 0..4000, "acc": 0..254}  sync-write goal speed / acc fields (0 = servo max); lag test
POST /api/pose/save    {"kind": "stand"|"crouch"}  store the pose held now (manual mode) as the stand/crouch pose -> config/poses.json
POST /api/pose/clear   {"kind": "stand"|"crouch"|"all"}
POST /api/clear_fault  re-arm after a load/temperature/fall fault (mode must be off and the readings back under the limits)
POST /api/imu/zero     the body lean held now (standing still) becomes the IMU zero -> config/imu.json
GET  /api/calib        calibration: per joint home/sign/range, current file, history (last 3), running job + its log
POST /api/calib/home   {"at": "straight"|"home"}   record home ticks from the pose held now (torque off) -> archived + saved
POST /api/calib/recentre                            servos whose travel crosses the 0/4095 seam: centre from the recorded zero (any pose)
POST /api/calib/mark   {"joint": .., "end": "lower"|"upper"}  torque off on that joint; record where it is held as that end
POST /api/calib/sign   {"joint": .., "sign": 1|-1}
POST /api/calib/jog    {"joint": .., "deg": 10, "hold": false}  guarded move (+ back unless hold; hold keeps that servo on)
POST /api/calib/range  {"joints": [..], "speed":..}  load-guarded sweep in a background job (POST /api/calib/stop to abort)
POST /api/calib/range_clear {"joints": [..]|null}   drop measured ends (back to design limits); done automatically when home is re-recorded
POST /api/calib/relax  torque off on all servos (after a jog with hold)
POST /api/calib/gains  {"joints": [..]|null, "p": 64, "d": 32, "i": 0}  read / set the servo position-loop gains (EEPROM; mode off)
POST /api/calib/restore {"name": "calib_....json"}  bring back one of the archived calibrations
POST /api/calib/snapshot {"note": ".."}            archive the live calibration explicitly
All calibration calls need the controller in mode off; the control loop is paused while a job owns the bus.
GET  /api/calib/scan    every servo on the bus (id, model, voltage, limits, protection) - mode off
POST /api/calib/prep_servo {"id": 9[, "label_c018": true][, "center": false]}  ONE new servo alone on the bus: id, 13 V limit, protection, offset 0, centre 2048
GET  /api/robot        robot descriptions on the board (config/robots/*.json) and which one is active
POST /api/robot/use    {"name": "12dof"}  switch the active description (torque off only); the service restarts itself
POST /api/robot/detect probe which servo ids answer and switch to the matching description (torque off; restarts if switched)
POST /api/action       {"name": "kick", "side": "R", ...KickParams}  scripted motion, mode stand, 6-DoF legs only
POST /api/action/stop  finish the motion early, safely (kick foot down, back to both feet)
POST /api/params       {"period_s": 0.5, ...}  gait parameters (GaitParams / GaitParams6 names); saved to the gait file
POST /api/limits       {"max_joint_speed_dps": 90}  joint target slew limit (all modes), 29..270 deg/s; saved to config/limits.json
POST /api/sway         {"on": true}  12-12 sway pause in RL (sway big -> command 0 until calm 1 s); saved to config/limits.json
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading

from .calibration import (EXPECT_CN, CalibStore, GuardTrip, RangeOptions, ToolLog, clear_range, jog, mark_end, measure_range,
                          prep_new_servo, record_home, recentre_from_calib, scan_bus, set_sign)
from .feetech import BusError
from . import robots as robots_mod

WEB = Path(__file__).resolve().parent / "web"
RESTART = threading.Event()          # set by /api/robot/use: main() shuts down cleanly and exits 3 -> systemd restarts it


# 12-09: GET /api/services and GET /api/wifi each start `sudo <helper> status` (0.15 s / 0.9 s).  The web page polls them every
# 2 s / 10 s, and the 50 Hz control loop showed 40..50 ms stalls every 2 s and 100..140 ms stalls every 10 s in the walking logs
# (run_20261209_183614: three stalls in the second before the fall).  While the policy is walking, answer from the last result.
_SLOW_CACHE: dict = {}
_SLOW_LOCK = threading.Lock()
_SLOW_QUIET_MODES = ("policy", "walk")



def _save_limits(cfg_dir, **kw):
    """config/limits.json is shared by the joint speed limit and the sway pause: merge, never overwrite the other key."""
    if not cfg_dir:
        return
    f = Path(cfg_dir, "limits.json")
    try:
        d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except Exception:                                       # noqa: BLE001
        d = {}
    d.update(kw)
    f.write_text(json.dumps(d, indent=1), encoding="utf-8")

def slow_status(name: str, fn, mode: str) -> dict:
    """fn() normally (and remember the answer); in a walking mode the remembered answer with cached=True, without calling fn."""
    if mode in _SLOW_QUIET_MODES:
        with _SLOW_LOCK:
            c = _SLOW_CACHE.get(name)
        if c is not None:
            return dict(c, cached=True)
        return dict(ok=False, cached=True, error="not read while the robot is walking")
    r = fn()
    with _SLOW_LOCK:
        _SLOW_CACHE[name] = r
    return r


class CalibService:
    """Calibration operations on the controller's bus.  One job at a time; the control loop is paused meanwhile."""

    def __init__(self, ctl, cfg_dir: str | Path | None = None):
        self.ctl = ctl
        self.cfg = ctl.cfg
        d = Path(cfg_dir) if cfg_dir else (Path(self.cfg.calib_path).parent if self.cfg.calib_path else Path(self.cfg.source).parent)
        self.store = CalibStore(d)
        self.lock = threading.Lock()
        self.job = None                      # dict(kind, running, step, lines, result, error)
        self.stop = threading.Event()
        self.log_dir = Path(getattr(ctl.log, "dir", "logs"))

    @property
    def bus(self):
        b = getattr(self.ctl.backend, "bus", None)
        if b is None:
            raise RuntimeError("calibration needs the servo backend (not sim)")
        return b

    def _begin(self, kind: str):
        with self.lock:
            if self.job and self.job["running"]:
                raise RuntimeError(f"a {self.job['kind']} job is still running")
            if not self.ctl.pause(f"calibration {kind}"):
                raise RuntimeError("controller must be in mode off (卸力) before calibrating")
            self.stop.clear()
            log = ToolLog(kind, self.log_dir, echo=False)
            self.job = dict(kind=kind, running=True, step="", lines=log.lines, result=None, error="", started=log.path.name)
            return log

    def _end(self, log, result=None, error=""):
        self.job.update(running=False, result=result, error=error)
        log.close()
        self.ctl.resume()

    def _sync(self, kind, fn, note=None, snapshot=False):
        log = self._begin(kind)
        try:
            r = fn(log)
            if snapshot:
                self.store.snapshot(self.cfg, note or kind)
            else:
                self.store.write(self.cfg)
            self._end(log, result=r)
            return r
        except Exception as e:                                   # noqa: BLE001 - whatever happens, the bus goes back
            self._end(log, error=f"{type(e).__name__}: {e}")
            raise RuntimeError(f"{type(e).__name__}: {e}")

    def _poses_invalid(self, log, why: str):
        """Saved stand/crouch poses are joint angles under the OLD tick mapping: any home/sign change makes them wrong."""
        if self.ctl.poses.stand or self.ctl.poses.crouch:
            self.ctl.clear_pose("all")
            log(f"saved stand/crouch poses cleared ({why}): they were recorded under the previous zero mapping")

    def home(self, at: str):
        def run(log):
            r = record_home(self.bus, self.cfg, at, log)
            self._poses_invalid(log, f"home recorded at {at}")
            return r
        return self._sync("home", run, note=f"home recorded at {at} pose (web)", snapshot=True)

    def recentre(self):
        """12-13: centre the servos whose travel crosses the 0/4095 seam from the zero already recorded (any pose, no jig)."""
        return self._sync("recentre", lambda log: recentre_from_calib(self.bus, self.cfg, log),
                          note="servos re-centred from the recorded zero (web)", snapshot=True)

    def range_clear(self, joints):
        return self._sync("range_clear", lambda log: clear_range(self.cfg, joints, log))

    def mark(self, joint: str, end: str):
        return self._sync("mark", lambda log: mark_end(self.bus, self.cfg, joint, end, log))

    def sign(self, joint: str, sign: int):
        def run(log):
            set_sign(self.cfg, joint, sign, log)
            self._poses_invalid(log, f"sign of {joint} changed")
        return self._sync("sign", run)

    def jog(self, joint: str, deg: float, hold: bool = False):
        return self._sync("jog", lambda log: jog(self.bus, self.cfg, joint, deg, log, hold=hold, stop=self.stop))

    def jog_servo(self, sid: int, ticks: int):
        """11-30: arm / head / gripper servo (hold_ids) +-ticks and back, torque off (mode off, like the leg jog)."""
        from .calibration import jog_servo
        return self._sync("jog_servo", lambda log: jog_servo(self.bus, self.cfg, sid, ticks, log, stop=self.stop))

    def scan(self):
        return self._sync("scan", lambda log: scan_bus(self.bus))

    def gains(self, joints=None, p=None, d=None, i=None):
        """Servo P/D/I gains (EEPROM); read-only when no value is given."""
        from .calibration import set_gains
        return self._sync("gains", lambda log: set_gains(self.bus, self.cfg, log, joints, p, d, i))

    def detect_robot(self, cfg_dir):
        """Bus probe for the robot auto-detect.  Not _sync(): that writes the running robot's calibration back to
        calib.json, which would overwrite the other robot's calibration that use_robot has just restored."""
        log = self._begin("detect_robot")
        try:
            r = robots_mod.auto_select(cfg_dir, self.bus, self.cfg.source, log=log)
        except Exception as e:                                   # noqa: BLE001
            self._end(log, error=f"{type(e).__name__}: {e}")
            raise RuntimeError(f"{type(e).__name__}: {e}")
        self._end(log, result=r)
        return r

    def prep_servo(self, target_id: int, label_12v: bool = False, center: bool = False):
        if not 1 <= int(target_id) <= 253:
            raise ValueError("id must be 1..253")

        def run(log):
            r = prep_new_servo(self.bus, int(target_id), log, label_12v=label_12v, center=center)
            owner = next((j.name for j in self.cfg.joints if j.servo_id == int(target_id)), None)
            r["joint"] = owner
            log(f"id {target_id} ready" + (f" for {owner}" if owner else " (no joint of the active robot uses this id)"))
            return r
        return self._sync("prep_servo", run)

    def relax(self):
        """Torque off on every servo (after a jog with hold)."""
        if self.ctl.mode != "off":
            raise RuntimeError("controller must be in mode off")
        for sid in self.cfg.ids:
            try:
                self.bus.torque(sid, False)
            except BusError:
                pass
        return dict(relaxed=self.cfg.ids)

    def snapshot(self, note: str):
        return self.store.snapshot(self.cfg, note or "manual snapshot (web)")

    def restore(self, name: str):
        if self.job and self.job["running"]:
            raise RuntimeError("job running")
        if self.ctl.mode != "off":
            raise RuntimeError("controller must be in mode off")
        self.store.restore(self.cfg, name)
        if self.ctl.poses.stand or self.ctl.poses.crouch:
            self.ctl.clear_pose("all")
            self.ctl.log.event(f"saved stand/crouch poses cleared: calibration {name} restored")

    def range(self, joints: list[str] | None, **kw):
        names = joints or self.cfg.names
        bad = [n for n in names if n not in self.cfg.names]
        if bad:
            raise RuntimeError(f"unknown joints {bad}")
        if not all(j.calibrated for j in self.cfg.joints):
            raise RuntimeError("record home first")
        opt = RangeOptions(**{k: v for k, v in kw.items() if k in RangeOptions.__dataclass_fields__})
        log = self._begin("range")

        def run():
            try:
                r = measure_range(self.bus, self.cfg, names, log, opt, stop=self.stop,
                                  progress=lambda n, d: self.job.__setitem__("step", f"{n} {d}"))
                self.store.snapshot(self.cfg, note=f"range measured: {', '.join(names)} (web)")
                self._end(log, result=r)
            except Exception as e:                               # noqa: BLE001
                log(f"ABORTED: {type(e).__name__}: {e}. Nothing written.")
                self._end(log, error=f"{type(e).__name__}: {e}")
        threading.Thread(target=run, daemon=True).start()
        return dict(started=True, joints=names)

    def request_stop(self):
        self.stop.set()

    def status(self) -> dict:
        joints = {}
        for j in self.cfg.joints:
            kind = j.name.split("_", 1)[1]
            joints[j.name] = dict(servo_id=j.servo_id, sign=j.sign, home_tick=j.home_tick, calibrated=j.calibrated,
                                  lower_tick=j.lower_tick, upper_tick=j.upper_tick,
                                  lower_deg=round(math.degrees(j.lower_rad), 1), upper_deg=round(math.degrees(j.upper_rad), 1),
                                  design_lower_deg=round(math.degrees(j.design_lower_rad if j.design_lower_rad is not None else j.lower_rad), 1),
                                  design_upper_deg=round(math.degrees(j.design_upper_rad if j.design_upper_rad is not None else j.upper_rad), 1),
                                  home_deg=round(math.degrees(j.home_rad), 1), expect_cn=EXPECT_CN[kind])
        job = None
        if self.job:
            job = dict(self.job)
            job["lines"] = list(self.job["lines"])[-60:]
        return dict(joints=joints, current=self.store.current(), history=self.store.history(), job=job,
                    paused=self.ctl.paused, mode=self.ctl.mode)


def make_handler(ctl, calib: CalibService | None = None, cfg_dir=None, gait_file=None):
    cfg_dir = Path(cfg_dir) if cfg_dir else Path(ctl.cfg.source).resolve().parent
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):           # keep the console for the controller's event log
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            if self.path.split("?", 1)[0].split("#", 1)[0] in ("/", "/index.html"):     # 11-30: "/?lang=en" (three-language console) was a 404
                data = (WEB / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path.startswith("/api/state"):
                self._json(ctl.status())
            elif self.path.startswith("/api/wifi/scan"):            # 12-02: network setup (hotspot -> home Wi-Fi), minihumanoid/wifi.py
                from . import wifi
                self._json(wifi.scan())
            elif self.path.startswith("/api/wifi"):
                from . import wifi
                self._json(slow_status("wifi", wifi.status, ctl.mode))
            elif self.path.startswith("/api/services"):              # 12-07: on-demand voice / camera services
                from . import services
                self._json(slow_status("services", services.status, ctl.mode))
            elif self.path.startswith("/api/dances"):                # 11-26: dance files on the board
                from pathlib import Path
                folder = (Path(cfg_dir) if cfg_dir else Path(ctl.cfg.source).parent) / "dances"
                self._json(dict(dances=sorted(p.stem[len("pry_dance_"):] for p in folder.glob("pry_dance_*.npz")) if folder.exists() else []))
            elif self.path.startswith("/api/arms"):                  # 11-24: arm servos (hold_ids): recorded home / goals
                bk = ctl.backend
                self._json(bk.arm_status() if hasattr(bk, "arm_status") else dict(hold_ids=[]))
            elif self.path.startswith("/api/calib/scan"):
                if calib is None:
                    return self._json(dict(error="no calibration service (sim)"), 404)
                try:
                    self._json(dict(ok=True, servos=calib.scan()))
                except Exception as e:                   # noqa: BLE001
                    self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 400)
            elif self.path.startswith("/api/trials"):
                from . import trials as trials_mod
                try:
                    self._json(trials_mod.listing(ctl.log.dir, cfg_dir, background=True))
                except Exception as e:                   # noqa: BLE001
                    self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 500)
            elif self.path.startswith("/api/models"):
                from . import models as models_mod
                try:                                     # 12-10: models that walked on the robot mark themselves as tested
                    from . import trials as trials_mod
                    tests = trials_mod.model_tests(ctl.log.dir, cfg_dir)
                except Exception:                        # noqa: BLE001 - the list must come up even with a bad log
                    tests = None
                self._json(models_mod.listing(cfg_dir, ctl.policy, tests))
            elif self.path.startswith("/api/robot"):
                self._json(dict(robots_mod.list_robots(cfg_dir, ctl.cfg.source), detect=robots_mod.LAST_DETECT or None))
            elif self.path.startswith("/api/calib"):
                if calib is None:
                    return self._json(dict(error="no calibration service (sim)"), 404)
                self._json(calib.status())
            elif self.path.startswith("/healthz"):
                st = ctl.status()
                self._json(dict(ok=True, mode=st["mode"], alarms=len(st["alarms"]), tick=st["tick"], backend=st["backend"], uptime=st["uptime"],
                                fault=st["fault"]))
            else:
                self._json(dict(error="not found"), 404)

        def do_POST(self):
            try:
                body = self._body()
                if self.path.startswith("/api/wifi/connect"):         # 12-02: join a Wi-Fi (started in the background)
                    from . import wifi
                    return self._json(wifi.connect(str(body.get("ssid", "")), str(body.get("password", "")), log=ctl.log.event))
                if self.path.startswith("/api/wifi/hotspot"):
                    from . import wifi
                    return self._json(wifi.hotspot(bool(body.get("on", True))))
                if self.path.startswith("/api/services"):             # 12-07: {"name": voice|vision, "action": start|stop}
                    from . import services
                    return self._json(services.request(str(body.get("name", "")), str(body.get("action", "")), log=ctl.log.event))
                if self.path.startswith("/api/trials/mark"):
                    from . import trials as trials_mod
                    try:
                        r = trials_mod.set_mark(ctl.log.dir, str(body.get("id", "")), body.get("verdict"))
                        ctl.log.event(f"test record marked {r['id']} -> {r['verdict']}")
                        return self._json(r)
                    except ValueError as e:
                        return self._json(dict(ok=False, error=str(e)), 400)
                if self.path.startswith("/api/models/select"):
                    from . import models as models_mod
                    try:
                        return self._json(models_mod.select(ctl, ctl.cfg, cfg_dir, str(body.get("file", ""))))
                    except (ValueError, RuntimeError, OSError) as e:
                        # 11-08: refused switches left no trace - the user thought they had tested 3 models, the board ran one
                        ctl.log.event(f"model switch REFUSED -> {body.get('file', '')}: {e}")
                        return self._json(dict(ok=False, error=str(e)), 400)
                if self.path.startswith("/api/mode"):
                    ctl.request_mode(str(body.get("mode", "")))
                elif self.path.startswith("/api/cmd"):
                    if not ctl.set_command(float(body.get("vx", 0.0)), float(body.get("turn", 0.0)), float(body.get("vy", 0.0))):
                        return self._json(dict(ok=False, need_rl=True, error=ctl.last_error), 409)
                elif self.path.startswith("/api/estop"):
                    ctl.estop()
                elif self.path.startswith("/api/joints"):
                    ctl.set_joints({k: float(v) for k, v in body.items() if k != "_step"}, step=bool(body.get("_step")))
                elif self.path.startswith("/api/servo_params"):
                    # servo lag test: the goal-speed / acceleration fields of the sync write (0 = servo maximum).  Live, no restart.
                    bk = ctl.backend
                    if "speed" in body:
                        bk.speed = max(0, min(4000, int(body["speed"])))
                    if "acc" in body:
                        bk.acc = max(0, min(254, int(body["acc"])))
                    ctl.log.event(f"servo_params speed {getattr(bk, 'speed', None)} acc {getattr(bk, 'acc', None)}")
                    return self._json(dict(ok=True, speed=getattr(bk, "speed", None), acc=getattr(bk, "acc", None)))
                elif self.path.startswith("/api/pose/save"):
                    return self._json(dict(ok=True, result=ctl.save_pose(str(body.get("kind", "stand")))))
                elif self.path.startswith("/api/pose/clear"):
                    ctl.clear_pose(str(body.get("kind", "all")))
                elif self.path.startswith("/api/imu/zero"):
                    return self._json(dict(ok=True, result=ctl.imu_zero()))
                elif self.path.startswith("/api/dance"):              # 11-26: arm dance while standing; /api/dance/stop
                    # 12-01: no local "from pathlib import Path" here - it made Path local to the whole handler and
                    # /api/limits and /api/params failed to save (UnboundLocalError); Path comes from the module import
                    from .feetech import BusError
                    folder = (Path(cfg_dir) if cfg_dir else Path(ctl.cfg.source).parent) / "dances"
                    try:
                        if self.path.startswith("/api/dance/stop"):
                            ctl.dance_stop()
                            return self._json(dict(ok=True))
                        return self._json(dict(ok=True, result=ctl.dance(str(body.get("name", "")), folder)))
                    except (RuntimeError, BusError, ValueError, OSError, KeyError) as e:
                        ctl.log.event(f"dance REFUSED ({body.get('name', '')}): {e}")      # a refusal leaves a trace
                        return self._json(dict(ok=False, error=str(e)), 400)
                elif self.path.startswith("/api/arms/home_shift"):  # 11-26: before /api/arms/home (same prefix)
                    from .feetech import BusError
                    try:
                        return self._json(dict(ok=True, result=ctl.arm_home_shift({str(k): int(v) for k, v in dict(body.get("joints", {})).items()})))
                    except (RuntimeError, BusError, ValueError, OSError) as e:
                        return self._json(dict(ok=False, error=str(e)), 400)
                elif self.path.startswith("/api/arms/jog"):         # 11-26: one arm servo off its home for a moment (mode stand)
                    from .feetech import BusError
                    try:
                        return self._json(dict(ok=True, result=ctl.arm_jog(str(body.get("joint", "")), int(body.get("offset", 0)), float(body.get("seconds", 2.0)))))
                    except (RuntimeError, BusError, ValueError) as e:
                        return self._json(dict(ok=False, error=str(e)), 400)
                elif self.path.startswith("/api/arms/home"):        # 11-24: arms posed by hand (mode off) -> their home
                    return self._json(dict(ok=True, result=ctl.arm_home()))
                elif self.path.startswith("/api/clear_fault"):
                    if not ctl.clear_fault():
                        return self._json(dict(ok=False, error="refused: mode must be off and temp/load alarms gone"), 409)
                elif self.path.startswith("/api/calib/"):
                    if calib is None:
                        return self._json(dict(ok=False, error="no calibration service (sim)"), 404)
                    op = self.path.split("/api/calib/", 1)[1].split("?")[0]
                    r = None
                    if op == "home":
                        r = calib.home(str(body.get("at", "straight")))
                    elif op == "recentre":
                        r = calib.recentre()
                    elif op == "mark":
                        r = calib.mark(str(body["joint"]), str(body["end"]))
                    elif op == "sign":
                        r = calib.sign(str(body["joint"]), int(body["sign"]))
                    elif op == "jog":
                        r = calib.jog(str(body["joint"]), float(body.get("deg", 10)), bool(body.get("hold", False)))
                    elif op == "jog_servo":
                        r = calib.jog_servo(int(body["id"]), int(body["ticks"]))
                    elif op == "range":
                        r = calib.range(body.get("joints"), **{k: v for k, v in body.items() if k != "joints"})
                    elif op == "stop":
                        calib.request_stop()
                    elif op == "range_clear":
                        r = calib.range_clear(body.get("joints"))
                    elif op == "relax":
                        r = calib.relax()
                    elif op == "restore":
                        calib.restore(str(body["name"]))
                    elif op == "snapshot":
                        r = calib.snapshot(str(body.get("note", "")))
                    elif op == "prep_servo":
                        r = calib.prep_servo(int(body["id"]), bool(body.get("label_c018", False)), bool(body.get("center", False)))
                    elif op == "gains":
                        r = calib.gains(body.get("joints"), body.get("p"), body.get("d"), body.get("i"))
                    else:
                        return self._json(dict(error="not found"), 404)
                    return self._json(dict(ok=True, result=r))
                elif self.path.startswith("/api/robot/detect"):
                    if calib is None:
                        return self._json(dict(ok=False, error="no servo bus (sim/fake)"), 404)
                    r = calib.detect_robot(cfg_dir)
                    if r["switched"]:
                        RESTART.set()
                    return self._json(dict(ok=True, result=r))
                elif self.path.startswith("/api/robot/use"):
                    if ctl.mode != "off" or ctl.paused:
                        return self._json(dict(ok=False, error="卸力（mode off）并且没有标定任务时才能切换机型"), 409)
                    r = robots_mod.use_robot(cfg_dir, str(body["name"]), ctl.cfg.source, log=ctl.log.event)
                    RESTART.set()
                    return self._json(dict(ok=True, result=r, note="service restarts in ~5 s"))
                elif self.path.startswith("/api/action/stop"):
                    return self._json(dict(ok=ctl.stop_action()))
                elif self.path.startswith("/api/action"):
                    kw = {k: v for k, v in body.items() if k != "name"}
                    ctl.start_action(str(body.get("name", "")), **kw)
                elif self.path.startswith("/api/limits"):
                    v = ctl.set_speed_limit(math.radians(float(body["max_joint_speed_dps"])))
                    _save_limits(cfg_dir, max_joint_speed_radps=v)
                elif self.path.startswith("/api/sway"):
                    v = ctl.set_sway(bool(body.get("on")))
                    _save_limits(cfg_dir, sway_pause=v)
                    return self._json(dict(ok=True, limits=v))
                elif self.path.startswith("/api/params"):
                    ctl.set_params(**{k: float(v) for k, v in body.items()})
                    if gait_file:
                        Path(gait_file).write_text(json.dumps(ctl.gait.p.as_dict(), indent=1), encoding="utf-8")
                else:
                    return self._json(dict(error="not found"), 404)
                self._json(dict(ok=True))
            except Exception as e:
                self._json(dict(ok=False, error=f"{type(e).__name__}: {e}"), 400)

    return H


def serve(ctl, host="0.0.0.0", port=8090, calib: CalibService | None = None, cfg_dir=None, gait_file=None):
    srv = ThreadingHTTPServer((host, port), make_handler(ctl, calib, cfg_dir, gait_file))
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv
