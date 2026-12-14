"""RL walking policy on the board: numpy forward pass of the Isaac Lab / rsl_rl actor exported by rl/export_policy.py.

Observation (45, exactly the training PolicyCfg in robolab amp_env_cfg.py, no scaling, no normalisation):
    base_ang_vel 3        body angular rate (rad/s), body frame x forward / y left / z up     <- IMU gyro (deg/s)
    projected_gravity 3   gravity unit vector in the body frame (level = 0, 0, -1)            <- IMU fused lean (deg)
    velocity_commands 3   vx, vy (m/s), wz (rad/s)                                            <- /api/cmd mapped to the trained ranges
    joint_pos_rel 12      q - stand pose (rad), training joint order (BFS, L/R alternating)   <- servo positions
    joint_vel 12          dq (rad/s)                                                           <- finite difference of the positions
    last_action 12        the previous raw policy output
Action: target joint angle = stand pose + action_scale * a  (the controller's clamp / rate limit still apply).

Observation history (meta obs_history = H > 1, the hist5 training variant): Isaac Lab keeps one circular buffer per term
and concatenates term by term, each term flattened oldest frame first, so the vector is
    ang_vel[t-H+1..t] (3H)  gravity (3H)  cmd (3H)  joint_pos_rel (12H)  joint_vel (12H)  last_action (12H)
and on reset every slot holds the first frame (Isaac Lab's CircularBuffer fills the whole history on the first push).

Conventions that must hold on the robot (checked by tests/test_policy.py in simulation, to be verified once on the
real IMU with tools/policy_check.py):  pitch the body forward -> gravity x > 0 and gyro y > 0 while it moves;
roll left -> gravity y > 0, gyro x < 0;  turn left (counter-clockwise from above) -> gyro z > 0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OBS_DIM = 45
ACT_DIM = 12
OBS_TERM_DIMS = (3, 3, 3, 12, 12, 12)     # ang_vel, gravity, command, joint_pos_rel, joint_vel, last_action
PHASE_DIMS = (2,)                         # + gait_phase [sin, cos] when meta has gait_period_s (phase variant, 11-06)


def obs_layout(meta: dict) -> tuple:
    return OBS_TERM_DIMS + (PHASE_DIMS if meta.get("gait_period_s") else ())


class PolicyNet:
    """MLP with ELU hidden activations, weights from the npz written by rl/export_policy.py."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], meta: dict, path: str = ""):
        self.layers = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in layers]
        self.meta = meta
        self.path = path
        self.obs_dim = int(self.layers[0][0].shape[1])
        self.act_dim = int(self.layers[-1][0].shape[0])
        if meta.get("activation", "elu") != "elu":
            raise ValueError(f"activation {meta.get('activation')!r} not supported")

    @classmethod
    def load(cls, path: str | Path, allow_sim_only: bool = False) -> "PolicyNet":
        path = str(path)
        z = np.load(path)
        meta = json.loads(str(z["meta_json"]))
        layers = []
        k = 0
        while f"W{k}" in z:
            layers.append((z[f"W{k}"], z[f"b{k}"]))
            k += 1
        net = cls(layers, meta, path)
        hist = int(meta.get("obs_history", 1))
        frame = sum(obs_layout(meta))
        if net.obs_dim != frame * hist or net.act_dim != ACT_DIM:
            raise ValueError(f"{path}: actor is {net.obs_dim}->{net.act_dim}, the runner builds {frame}x{hist}->{ACT_DIM}")
        if not meta.get("deployable", False) and not allow_sim_only:
            raise ValueError(f"{path}: not deployable - {meta.get('deployable_reason', 'no reason recorded')}")
        return net

    @staticmethod
    def _elu(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = self._elu(x)
        return x

    def describe(self) -> dict:
        m = self.meta
        return dict(file=Path(self.path).name if self.path else "", experiment=m.get("experiment"), run=m.get("run"),
                    iteration=m.get("iteration"), hidden=m.get("hidden"), obs_history=int(m.get("obs_history", 1)),
                    action_clip=m.get("action_clip"), dq_scale=m.get("dq_scale", 1.0), gait_period_s=m.get("gait_period_s"), deployable=m.get("deployable"),
                    cmd_ranges=m.get("cmd_ranges"), action_scale=m.get("action_scale"),
                    gait_cmd_threshold=m.get("gait_cmd_threshold"),   # 11-26 for the web page: a speed below it does not step
                    stand_trim_deg=m.get("stand_trim_deg"), phase0=m.get("phase0"))


def gravity_from_lean(lean_x_deg: float, lean_y_deg: float) -> tuple[float, float, float]:
    """Gravity unit vector in the body frame from the IMU lean (lean_x > 0 = top leans forward, lean_y > 0 = leans left).
    Inverse of imu.lean_from_acc: the two angles are independent atan2 of the body-frame 'up' vector."""
    ux, uy = -math.tan(math.radians(lean_x_deg)), -math.tan(math.radians(lean_y_deg))
    n = math.sqrt(ux * ux + uy * uy + 1.0)
    return (-ux / n, -uy / n, -1.0 / n)


def gait_phase_step(vx: float, dt: float, period_s: float, threshold: float, rate_ref=None, rate_max: float = 1.0,
                    reverse: bool = False) -> float:
    """one control tick of the gait clock while moving (11-16, = srlab gait_imitation): dt / period, times
    clamp(|vx| / rate_ref, 1, rate_max) when rate_ref is set, negative for vx < -threshold when reverse"""
    step = dt / period_s
    if rate_ref:
        step *= min(max(abs(vx) / float(rate_ref), 1.0), rate_max)
        if reverse and vx < -threshold:
            step = -step
    return step


class PolicyRunner:
    """Builds the observation from the controller's servo state + IMU sample and turns the action into joint targets."""

    def __init__(self, net: PolicyNet, cfg, gyro_signs=(1.0, 1.0, 1.0), stand_tolerance_rad: float = math.radians(0.5)):
        self.net = net
        self.cfg = cfg
        m = net.meta
        self.names: list[str] = list(m["joint_order"])
        missing = [n for n in self.names if n not in cfg.names]
        if missing:
            raise ValueError(f"policy joints not in the robot description: {missing}")
        self.stand = np.array(m["stand_pose"], dtype=np.float64)
        home = np.array([cfg.joint(n).home_rad for n in self.names])
        off = np.abs(home - self.stand)
        if off.max() > stand_tolerance_rad:
            bad = {n: (round(math.degrees(h), 2), round(math.degrees(s), 2)) for n, h, s in zip(self.names, home, self.stand) if abs(h - s) > stand_tolerance_rad}
            raise ValueError(f"robot home pose != policy stand pose (deg robot/policy): {bad} - the policy's zero action is its stand pose")
        # 12-03 (user: every real fall of robot No. 3 is FORWARD - "lean the initial posture less and test"): optional meta
        # stand_trim_deg {joint name suffix: deg} added to the policy's stand pose AFTER the home-pose check, e.g.
        # {"ankle_pitch": 1.5} = 1.5 deg less dorsiflexion on both ankles -> the whole body leans 1.5 deg less while the policy
        # drives (rl/trim_policy_stand.py writes such a copy of a model).  No key: nothing changes.
        self.stand_trim_deg = {}
        for key, v in (m.get("stand_trim_deg") or {}).items():
            v = float(v)
            if not -5.0 <= v <= 5.0:
                raise ValueError(f"stand_trim_deg {key}: {v} deg outside +-5")
            hit = [i for i, n in enumerate(self.names) if n.endswith(str(key))]
            if not hit:
                raise ValueError(f"stand_trim_deg: no joint ends with {key!r}")
            self.stand[hit] += math.radians(v)
            self.stand_trim_deg[str(key)] = v
        self.scale = float(m["action_scale"])
        self.rate_hz = float(m.get("rate_hz", 50.0))
        r = m["cmd_ranges"]
        self.vx_range, self.vy_range, self.wz_range = tuple(r["vx"]), tuple(r["vy"]), tuple(r["wz"])
        self.gyro_signs = np.array(gyro_signs, dtype=np.float64)
        # command slew (per second): a joystick that jumps 0 -> 0.3 m/s in one tick froze the it2999 policy at the start
        # once in sim2sim (never stepped off); the training resamples commands mid-walk, never from a standstill jump
        self.cmd_slew = (0.3, 0.3, 1.0)
        self.cmd_target = (0.0, 0.0, 0.0)
        self.history = int(m.get("obs_history", 1))
        self.action_clip = m.get("action_clip")       # training wrapper clamp (rsl_rl clip_actions); None = unclipped
        self.dq_scale = float(m.get("dq_scale", 1.0))   # joint_vel obs scale (duck variant 0.05); 1.0 = raw rad/s
        self.frames: list[np.ndarray] = []          # the last `history` single-frame observations, oldest first
        self.last_action = np.zeros(ACT_DIM)
        self.prev_q: np.ndarray | None = None
        # gait clock (phase variant): advances by dt / period while the command is non-zero, frozen at zero command,
        # exactly like the gait_imitation reward term in training (which advances before the observation is built)
        self.gait_period = m.get("gait_period_s")
        self.gait_cmd_threshold = float(m.get("gait_cmd_threshold", 0.06))
        # 11-16 gait_rate: the clock runs faster with vx and backwards for vx < 0, as the training reward's clock
        self.gait_rate_ref = m.get("gait_rate_ref_speed")
        self.gait_rate_max = float(m.get("gait_rate_max", 1.0))
        self.gait_reverse = bool(m.get("gait_reverse", False))
        # 12-04 optional meta phase0 (0..1, default 0): where the gait clock rests at the start / after reset.  The policy is a
        # left-right mirror-symmetric function, but mirror(state at phase p) = state at phase p + 0.5 - so with the clock resting
        # at 0 every model stands in ONE of its two mirror stances (R51_d it112800: both hip yaws +20 / +18 deg) and starts its
        # first step with the same leg.  phase0 = 0.5 runs the exact mirror image: on the robot it tells a policy / clock
        # asymmetry (the failing turn direction flips) from a robot asymmetry (it stays).  tests/test_policy_phase0.py
        self.phase0 = float(m.get("phase0", 0.0)) % 1.0
        self.phase = self.phase0
        self.moving = False
        # 11-25 arm swing (training variant arm_swing, srlab gait_imitation): the arm servos are not in the policy; their
        # targets follow q_ref(phase) while the clock runs and the stand pose at zero command, slewed.  meta arm_swing =
        # dict(names, stand, q_ref (K x 6), slew_radps), written by rl/export_policy.py.  tests/test_arm_swing.py
        self.arm = m.get("arm_swing") or None
        # 11-28: a full-body dance (reference pry_fbdance_*) moves the arms through the arm-dance range, not the walking
        # swing's +-35 deg (backends.ARM_WIDE_STEP / ARM_DANCE_MAX)
        self.arm_wide = bool(self.arm) and str(m.get("gait_ref", "")).startswith("pry_fbdance_")
        if self.arm:
            self.arm_q_ref = np.array(self.arm["q_ref"], dtype=np.float64)
            self.arm_stand_q = np.array(self.arm["stand"], dtype=np.float64)
            n_arm = len(self.arm["names"])
            if self.arm_q_ref.ndim != 2 or self.arm_q_ref.shape[1] != n_arm or self.arm_stand_q.shape != (n_arm,) or not self.gait_period:
                raise ValueError("meta arm_swing: q_ref / stand / names do not fit, or the policy has no gait clock")
            self.arm_tgt = self.arm_stand_q.copy()
        self.term_dims = obs_layout(m)
        self.frame_dim = sum(self.term_dims)
        self.obs = np.zeros(self.frame_dim * self.history)
        self.steps = 0
        self.cmd = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ pieces
    def reset(self):
        self.last_action[:] = 0.0
        self.prev_q = None
        self.frames = []
        self.steps = 0
        self.phase = self.phase0
        self.moving = False
        if self.arm:
            self.arm_tgt = self.arm_stand_q.copy()
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_target = (0.0, 0.0, 0.0)

    def map_command(self, vx_norm: float, turn_norm: float, vy_norm: float = 0.0) -> tuple[float, float, float]:
        """/api/cmd values (-1..1) -> m/s, m/s, rad/s inside the ranges the policy was trained on."""
        c = lambda v: max(-1.0, min(1.0, float(v)))
        vx, turn, vy = c(vx_norm), c(turn_norm), c(vy_norm)
        def m(v, rng):
            lo, hi = rng
            return v * max(hi, 0.0) if v >= 0 else -v * min(lo, 0.0)     # a range without that sign maps to 0
        return (m(vx, self.vx_range), m(vy, self.vy_range), m(turn, self.wz_range))

    def observe(self, state: dict, imu: dict | None, cmd_mps: tuple[float, float, float], dt: float) -> np.ndarray:
        """Raises ValueError when the observation cannot be built (servo missing, IMU stale, non-finite values)."""
        if imu is None or not imu.get("ok"):
            raise ValueError("IMU not ok")
        missing = [n for n in self.names if n not in state]
        if missing:
            raise ValueError(f"servo state missing: {missing}")
        q = np.array([float(state[n]["pos"]) for n in self.names])
        dq = (np.zeros(ACT_DIM) if self.prev_q is None else (q - self.prev_q) / dt) * self.dq_scale
        self.prev_q = q
        gyro = np.radians([float(imu["gx"]), float(imu["gy"]), float(imu["gz"])]) * self.gyro_signs
        grav = gravity_from_lean(float(imu["lean_x"]), float(imu["lean_y"]))
        parts = [gyro, grav, np.asarray(cmd_mps, dtype=np.float64), q - self.stand, dq, self.last_action]
        if self.gait_period:
            moving = math.hypot(cmd_mps[0], cmd_mps[1]) > self.gait_cmd_threshold or abs(cmd_mps[2]) > self.gait_cmd_threshold
            self.moving = moving
            if moving:
                self.phase = (self.phase + gait_phase_step(cmd_mps[0], dt, float(self.gait_period), self.gait_cmd_threshold,
                                                           self.gait_rate_ref, self.gait_rate_max, self.gait_reverse)) % 1.0
            parts.append(np.array([math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)]))
        frame = np.concatenate(parts)
        if frame.shape != (self.frame_dim,) or not np.all(np.isfinite(frame)):
            raise ValueError("observation not finite")
        if self.history == 1:
            return frame
        if not self.frames:
            self.frames = [frame] * self.history          # Isaac Lab: the first push fills the whole history
        else:
            self.frames = self.frames[1:] + [frame]
        return self.stack(self.frames, self.term_dims)

    @staticmethod
    def stack(frames: list[np.ndarray], term_dims: tuple = OBS_TERM_DIMS) -> np.ndarray:
        """Term-major flattening (Isaac Lab ObservationManager with flatten_history_dim): for each term, its H frames
        oldest first."""
        f = np.stack(frames)                      # (H, frame_dim)
        parts = []
        o = 0
        for dim in term_dims:
            parts.append(f[:, o:o + dim].reshape(-1))
            o += dim
        return np.concatenate(parts)

    def act(self, obs: np.ndarray) -> dict[str, float]:
        a = self.net(obs)
        if self.action_clip is not None:
            a = np.clip(a, -float(self.action_clip), float(self.action_clip))
        self.last_action = a
        self.obs = obs
        self.steps += 1
        return {n: float(self.stand[i] + self.scale * a[i]) for i, n in enumerate(self.names)}

    def step(self, state: dict, imu: dict | None, cmd_norm: tuple[float, float, float], dt: float) -> dict[str, float]:
        self.cmd_target = self.map_command(*cmd_norm)
        self.cmd = tuple(c + max(-s * dt, min(s * dt, t - c)) for c, t, s in zip(self.cmd, self.cmd_target, self.cmd_slew))
        return self.act(self.observe(state, imu, self.cmd, dt))

    def arm_targets(self, dt: float) -> dict[str, float] | None:
        """Arm joint targets (rad) for this tick, after observe() advanced the clock; None = this policy has no arm swing."""
        if not self.arm:
            return None
        K = self.arm_q_ref.shape[0]
        want = self.arm_q_ref[min(K - 1, max(0, int(self.phase * K)))] if self.moving else self.arm_stand_q
        lim = float(self.arm.get("slew_radps", 1.57)) * dt
        self.arm_tgt = self.arm_tgt + np.clip(want - self.arm_tgt, -lim, lim)
        return {n: float(v) for n, v in zip(self.arm["names"], self.arm_tgt)}

    def arm_stand(self) -> dict[str, float] | None:
        return {n: float(v) for n, v in zip(self.arm["names"], self.arm_stand_q)} if self.arm else None

    def stand_pose(self) -> dict[str, float]:
        return {n: float(self.stand[i]) for i, n in enumerate(self.names)}

    def status(self) -> dict:
        o = self.obs
        h = self.history                       # newest frame of each term sits at the end of that term's block
        return dict(net=self.net.describe(), steps=self.steps, cmd_mps=[round(v, 3) for v in self.cmd],
                    ang_vel=[round(float(v), 3) for v in o[3 * h - 3:3 * h]], gravity=[round(float(v), 3) for v in o[6 * h - 3:6 * h]],
                    action_abs_max=round(float(np.abs(self.last_action).max()), 3), gait_phase=round(self.phase, 3) if self.gait_period else None)
