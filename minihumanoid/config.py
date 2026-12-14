"""Robot description (urdf/<name>_legs_robot.json written by ``roboforge design``) + on-robot calibration (calib.json).

Joint angle <-> servo tick:  tick = home_tick + sign * (q - home_rad) * 4096 / 2pi
``home_tick`` is 2048 by construction (ASSEMBLY_GUIDE step 16: servos at the centre position when the horn discs
are fitted in the home pose) until tools/calibrate.py measures the real value; ``sign`` is predicted from the
design (horn axis vs joint axis) and must be confirmed with tools/jog.py before the first stand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time

TICKS = 4096
K = TICKS / (2 * math.pi)          # ticks per radian
LIMIT_MARGIN_RAD = math.radians(2)


@dataclass
class Joint:
    name: str
    servo_id: int
    sign: int
    home_rad: float
    lower_rad: float
    upper_rad: float
    home_tick: int = 2048
    stall_nm: float | None = None
    no_load_radps: float | None = None
    calibrated: bool = False
    entry_bounds: tuple | None = None       # 11-28: widened limits while the torque-on blend starts outside them
    design_lower_rad: float | None = None   # limits from the design, before the measured range tightened them
    design_upper_rad: float | None = None
    design_sign: int = 1
    lower_tick: int | None = None           # measured range (tools range): ticks at which the joint met something
    upper_tick: int | None = None

    def to_tick(self, q: float) -> int:
        lo, hi = self.entry_bounds or (self.lower_rad, self.upper_rad)   # 11-28: Controller.entry_wide (torque-on blend)
        q = min(max(q, lo), hi)
        return int(round(self.home_tick + self.sign * (q - self.home_rad) * K))

    def to_rad(self, tick: int) -> float:
        return self.home_rad + self.sign * (tick - self.home_tick) / K

    def clamp(self, q: float, margin: float = LIMIT_MARGIN_RAD) -> float:
        return min(max(q, self.lower_rad + margin), self.upper_rad - margin)


@dataclass
class RobotConfig:
    name: str
    joints: list[Joint]
    geometry: dict
    control: dict
    servo: dict
    mass_kg: dict = field(default_factory=dict)
    source: str = ""
    calib_path: str = ""
    # 11-20 robot No. 2 whole body: arm servos the policy does not drive.  They are torqued on with the legs and HOLD the
    # pose they are in at torque-on (goal preloaded = present position), the way training holds them (variant arms_hold).
    hold_ids: list[int] = field(default_factory=list)
    # 11-25 arm swing: joint name -> servo id of the arm servos, and the VERIFIED direction of each (+1 / -1: servo ticks
    # per joint radian sign).  No arm_swing_sign = the arms only hold (ServoBackend.write_arms refuses).
    arm_servo_ids: dict = field(default_factory=dict)
    arm_swing_sign: dict = field(default_factory=dict)
    head_servo_ids: dict = field(default_factory=dict)      # 11-30 robot No. 3: name -> id (hold servos, calibration jog page)
    gripper_servo_ids: dict = field(default_factory=dict)
    # 12-07 robot No. 4 (opt-in): arm joint -> rad of the model's arm stand pose measured from the calibration-jig pose.
    # "Record arm home" with the jig in place then saves the stand pose directly (ServoBackend.record_arm_home).
    arm_home_from_jig: dict = field(default_factory=dict)
    # 12-01 robot No. 3 (opt-in extensions, absent = the behaviour every other robot has; open-closed: robot No. 2 keeps
    # its path untouched).  stand_pose_override: joint -> rad of the STAND mode pose only (the policy's stand pose /
    # robot home stay what the policy was trained on).  policy_entry: {"skip_stand_blend": bool - enter RL from the
    # present pose instead of blending back to the policy stand pose first, "action_ramp_s": s - the first seconds of RL
    # blend from the entry pose to the network's targets}.
    stand_pose_override: dict = field(default_factory=dict)
    policy_entry: dict = field(default_factory=dict)
    # 12-08 robot No. 4 opt-in: an arm dance only plays with its leg compensation file (config/dances/legcomp/<name>/<dance>.npz,
    # rl/r4_tools/r4_dance_legcomp.py) made for this stand pose - 'hello' tipped No. 4 over forward without one.  False = the
    # dances play as before (every other robot).
    dance_require_legcomp: bool = False
    # 12-08 head in the dances: sign per head joint (+1: + = servo ticks up = head UP on robot No. 4); empty = head columns refused
    head_dance_sign: dict = field(default_factory=dict)
    # 12-08 songs: a dance file with an 'audio' entry plays <dances>/<audio> through this ALSA device while it dances
    dance_audio_card: str = "plughw:CARD=MIC,DEV=0"
    # 12-08: the card's PCM volume set before a song (the voice service sets it only when it runs; after a boot it was 0 %)
    dance_audio_volume: str = "100%"
    # 12-01 robot No. 3 opt-in: the policy heading hold only acts once the forward command is above the policy's gait
    # threshold (below it the hold's turn started the gait clock: stepping on the spot, falls at joystick 0.2..0.3)
    heading_hold_needs_gait: bool = False

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def ids(self) -> list[int]:
        return [j.servo_id for j in self.joints]

    def joint(self, name: str) -> Joint:
        return next(j for j in self.joints if j.name == name)

    def by_id(self, sid: int) -> Joint:
        return next(j for j in self.joints if j.servo_id == sid)

    def home(self) -> dict[str, float]:
        return {j.name: j.home_rad for j in self.joints}

    def ticks(self, q: dict[str, float]) -> dict[int, int]:
        return {j.servo_id: j.to_tick(q[j.name]) for j in self.joints if j.name in q}

    def rads(self, ticks: dict[int, int]) -> dict[str, float]:
        return {j.name: j.to_rad(ticks[j.servo_id]) for j in self.joints if j.servo_id in ticks}

    def unique_ids_ok(self) -> bool:
        a = self.ids + list(self.hold_ids)
        return len(set(a)) == len(a) and all(1 <= i <= 253 for i in a)

    # ---------------------------------------------------------------- calibration file
    def apply_calib(self, calib: dict) -> None:
        for j in self.joints:
            c = calib.get("joints", {}).get(j.name)
            if not c:
                continue
            if "home_tick" in c:
                # 12-01 bug: home_tick is the tick of home_rad AT CALIBRATION TIME.  The lean stand (home_rad_override,
                # ankle -20 -> -29) left home_tick alone, so "-29" was sent to the old -20 tick: the servos never moved,
                # every ankle reading was 9 deg off and the policy stood on an upright robot believing it leaned.
                # The angle <-> tick map must not depend on the stand pose: home_tick follows home_rad.
                ref = float(c.get("home_rad", getattr(j, "design_home_rad", j.home_rad)))
                j.home_tick = int(round(int(c["home_tick"]) + j.sign * (j.home_rad - ref) * K))
                j.calibrated = True
            if "sign" in c:
                j.sign = 1 if int(c["sign"]) >= 0 else -1
            if "servo_id" in c:
                j.servo_id = int(c["servo_id"])
            if "lower_tick" in c:
                j.lower_tick = int(c["lower_tick"])
            if "upper_tick" in c:
                j.upper_tick = int(c["upper_tick"])
            self.apply_range(j)

    @staticmethod
    def apply_range(j: Joint) -> None:
        """Measured ends (ticks) only ever TIGHTEN the design range; a missing end stays at the design limit."""
        if j.design_lower_rad is None:
            j.design_lower_rad, j.design_upper_rad = j.lower_rad, j.upper_rad
        lo, hi = j.design_lower_rad, j.design_upper_rad
        meas = [j.to_rad(t) for t in (j.lower_tick, j.upper_tick) if t is not None]
        if len(meas) == 2:
            a, b = sorted(meas)
            lo, hi = max(lo, a), min(hi, b)
        elif len(meas) == 1:
            q = meas[0]
            if j.lower_tick is not None:
                lo = max(lo, q)
            else:
                hi = min(hi, q)
        if hi - lo < math.radians(5):                                  # nonsense marks: keep the design range, drop the marks
            j.lower_tick = j.upper_tick = None
            lo, hi = j.design_lower_rad, j.design_upper_rad
        j.lower_rad, j.upper_rad = lo, hi

    def reset_calib(self) -> None:
        """Back to the design description (home 2048, design signs/limits) before applying another calib file."""
        for j in self.joints:
            j.home_tick = 2048
            j.calibrated = False
            j.sign = j.design_sign
            j.lower_tick = j.upper_tick = None
            if j.design_lower_rad is not None:
                j.lower_rad, j.upper_rad = j.design_lower_rad, j.design_upper_rad

    def calib_dict(self) -> dict:
        js = {}
        for j in self.joints:
            # home_rad = the angle home_tick belongs to (12-01): a later stand-pose change re-derives home_tick from it
            js[j.name] = dict(servo_id=j.servo_id, sign=j.sign, home_tick=j.home_tick, home_rad=round(j.home_rad, 6))
            if j.lower_tick is not None:
                js[j.name]["lower_tick"] = j.lower_tick
            if j.upper_tick is not None:
                js[j.name]["upper_tick"] = j.upper_tick
        return dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), robot=self.name, joints=js)

    def save_calib(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.calib_dict(), indent=2), encoding="utf-8")


def load_config(robot_json: str | Path, calib_json: str | Path | None = None) -> RobotConfig:
    d = json.loads(Path(robot_json).read_text(encoding="utf-8"))
    joints = [Joint(name=j["name"], servo_id=int(j.get("servo_id") or 0), sign=1 if j.get("sign", 1) >= 0 else -1,
                    home_rad=float(j["home_rad"]), lower_rad=float(j["lower_rad"]), upper_rad=float(j["upper_rad"]),
                    stall_nm=j.get("stall_nm"), no_load_radps=j.get("no_load_radps")) for j in d["joints"]]
    # 12-01 robot No. 3 lean stand (deploy/config/robot_overlay/r3.json): the home (stand) pose of named joints, rad.
    # The policy's stand pose must equal the robot home (policy.py refuses otherwise), so a robot whose policies were
    # trained with MINI_STAND_ANKLE_LEAN_DEG stands like that in every mode.
    override = {k: v for k, v in (d.get("home_rad_override") or {}).items() if k != "note"}
    names = {j.name for j in joints}
    unknown = sorted(set(override) - names)
    if unknown:
        raise ValueError(f"home_rad_override: unknown joints {unknown}")
    for j in joints:
        j.design_home_rad = j.home_rad          # the home the calib.json home_tick values were recorded against (old files)
        if j.name in override:
            v = float(override[j.name])
            if not j.lower_rad <= v <= j.upper_rad:
                raise ValueError(f"home_rad_override {j.name} {v} outside its limits {j.lower_rad}..{j.upper_rad}")
            j.home_rad = v
    for j in joints:
        j.design_sign = j.sign
        j.design_lower_rad, j.design_upper_rad = j.lower_rad, j.upper_rad
    cfg = RobotConfig(name=d["name"], joints=joints, geometry=d["geometry"], control=d.get("control", {}),
                      servo=d.get("servo", {}), mass_kg=d.get("mass_kg", {}), source=str(robot_json),
                      hold_ids=[int(i) for i in d.get("hold_ids", [])],
                      arm_servo_ids={k: int(v) for k, v in (d.get("arm_servo_ids") or {}).items() if k != "note"},
                      arm_swing_sign={k: int(v) for k, v in (d.get("arm_swing_sign") or {}).items() if k != "note"},
                      head_servo_ids={k: int(v) for k, v in (d.get("head_servo_ids") or {}).items() if k != "note"},
                      gripper_servo_ids={k: int(v) for k, v in (d.get("gripper_servo_ids") or {}).items() if k != "note"},
                      arm_home_from_jig={k: float(v) for k, v in (d.get("arm_home_from_jig") or {}).items() if k != "note"},
                      stand_pose_override={k: float(v) for k, v in (d.get("stand_pose_override") or {}).items() if k != "note"},
                      policy_entry={k: v for k, v in (d.get("policy_entry") or {}).items() if k != "note"},
                      heading_hold_needs_gait=bool(d.get("heading_hold_needs_gait", False)),
                      dance_require_legcomp=bool(d.get("dance_require_legcomp", False)),
        head_dance_sign={k: int(v) for k, v in (d.get("head_dance_sign") or {}).items() if k != "note" and int(v) in (1, -1)},
        dance_audio_card=str(d.get("dance_audio_card", "plughw:CARD=MIC,DEV=0")),
        dance_audio_volume=str(d.get("dance_audio_volume", "100%")))
    bad = sorted(set(cfg.stand_pose_override) - {j.name for j in joints})
    if bad:
        raise ValueError(f"stand_pose_override: unknown joints {bad}")
    for n, v in cfg.stand_pose_override.items():
        j = next(j for j in joints if j.name == n)
        if not j.lower_rad <= v <= j.upper_rad:
            raise ValueError(f"stand_pose_override {n} {v} outside its limits {j.lower_rad}..{j.upper_rad}")
    unknown = sorted(set(cfg.policy_entry) - {"skip_stand_blend", "action_ramp_s"})
    if unknown:
        raise ValueError(f"policy_entry: unknown keys {unknown}")
    if calib_json and Path(calib_json).exists():
        cfg.apply_calib(json.loads(Path(calib_json).read_text(encoding="utf-8")))
        cfg.calib_path = str(calib_json)
    return cfg
