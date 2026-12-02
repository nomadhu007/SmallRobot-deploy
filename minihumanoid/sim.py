"""Run the real controller against the legs-only MJCF.

    python -m minihumanoid.sim --xml <mini_humanoid_legs.xml> --config <robot.json> [--seconds 8] [--vx 1] [--turn 0]
                               [--viewer] [--set period_s=1.2 step_length_m=0.03 ...]

Prints distance walked, yaw drift, max tilt and whether the robot fell: the same numbers the test suite asserts.
"""
from __future__ import annotations

import argparse
import json
import math
import time

from .backends import SimBackend
from .config import load_config
from .controller import Controller, SafetyLimits, gait_params_for


def run(xml, config, seconds=8.0, vx=1.0, turn=0.0, params=None, viewer=False, settle=1.5, log_dir="logs/sim", realtime=False, perturb=None,
        vy=0.0, motor_model=True, latency_ticks=1, schedule=None, calib=None, servo_model="sts3215_real", imu=False, limits=None,
        push=None) -> dict:
    """schedule: optional list of (t_from_walk_start, vx, turn, vy) command changes (start/stop/reverse tests).
    imu: give the controller the simulated pelvis IMU (lean alarms, fall -> torque off, ankle balance) as on the robot.
    limits: SafetyLimits (balance gains etc.).  push: (t_from_walk_start, fx, fy, duration_s) force on the pelvis, N."""
    cfg = load_config(config, calib)
    gp = gait_params_for(cfg)
    if params:
        gp.update(**params)
    perturb = perturb or {}
    bk = SimBackend(cfg, xml, realtime=realtime, viewer=viewer, motor_model=motor_model, servo_model=perturb.get("servo_model", servo_model),
                    latency_ticks=int(perturb.get("latency_ticks", latency_ticks)))
    if perturb:                                   # robustness checks: friction, extra root mass (upper body), servo stiffness
        import mujoco
        bk.m.geom_friction[:, 0] *= perturb.get("friction", 1.0)
        bk.m.body_mass[1] += perturb.get("root_mass_add", 0.0)
        k = perturb.get("kp_scale", 1.0)
        bk.m.actuator_gainprm[:, 0] *= k
        bk.m.actuator_biasprm[:, 1] *= k
        bk.gain = bk.m.actuator_gainprm.copy()
        bk.bias = bk.m.actuator_biasprm.copy()
        mujoco.mj_setConst(bk.m, bk.d)
    from .imu import SimIMU
    ctl = Controller(cfg, bk, gp, limits or SafetyLimits(), log_dir=log_dir, imu=SimIMU(bk) if imu else None)
    # drive the loop synchronously (deterministic): same _tick/backend.tick sequence as the thread
    dt = ctl.dt
    t = 0.0
    ctl.request_mode("stand")
    x0 = y0 = None
    yaw0 = 0.0
    walk_t = 0.0
    try:
        while t < seconds + settle:
            if t >= settle:
                if x0 is None:
                    x0, y0 = bk.xy()
                    bk.foot_lift = {k: 0.0 for k in bk.foot_lift}      # clearance counts from the first walk command on
                    yaw0 = bk.yaw_deg()
                c = (vx, turn, vy)
                for (ts, *cc) in (schedule or []):
                    if walk_t >= ts:
                        c = tuple(cc)
                ctl.set_command(c[0], c[1], c[2] if len(c) > 2 else 0.0)
                walk_t += dt
                if push is not None:
                    on = push[0] <= walk_t < push[0] + push[3]
                    bk.d.xfrc_applied[1, 0] = push[1] if on else 0.0
                    bk.d.xfrc_applied[1, 1] = push[2] if on else 0.0
            ctl._tick()
            bk.tick(dt, time.monotonic() + (dt if (viewer or realtime) else 0))
            t += dt
            if bk.fallen:
                break
        # stop and let it settle; after a fall with the IMU on, keep ticking 1 s so the fall safety gets its say
        ctl.set_command(0, 0)
        for _ in range(int((1.0 if (bk.fallen and imu) else 2.5) / dt)):
            ctl._tick()
            bk.tick(dt, time.monotonic() + (dt if (viewer or realtime) else 0))
            if bk.fallen and not imu:
                break
    finally:
        ctl.log.close()
        bk.close()
    x1, y1 = bk.xy()
    out = dict(fallen=bk.fallen, distance_x=round(x1 - (x0 or 0), 4), drift_y=round(y1 - (y0 or 0), 4),
               yaw_deg=round(bk.yaw_deg() - yaw0, 2), max_tilt_deg=round(bk.max_tilt, 2), max_roll_deg=round(bk.max_roll, 2), max_pitch_deg=round(bk.max_pitch, 2), walk_s=round(walk_t, 2),
               speed_mps=round((x1 - (x0 or 0)) / max(walk_t, 1e-6), 4), cycles=ctl.gait.cycles, params=gp.as_dict(),
               max_joint_speed=round(bk.max_speed, 2), lift_mm=round(1000 * min(bk.foot_lift.values()), 1), sat_frac=round(bk.sat_frac_n / max(1, bk.sat_frac_d), 3),
               alarms=ctl.alarms, fault=ctl.fault, imu=ctl.imu_state, log=str(ctl.log.csv_path))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--vx", type=float, default=1.0)
    ap.add_argument("--turn", type=float, default=0.0)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--no-motor-model", action="store_true")
    ap.add_argument("--latency", type=int, default=1)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="gait params, e.g. period_s=1.2 sway_deg=9")
    a = ap.parse_args(argv)
    params = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    r = run(a.xml, a.config, a.seconds, a.vx, a.turn, params, a.viewer, realtime=a.realtime, vy=a.vy,
            motor_model=not a.no_motor_model, latency_ticks=a.latency)
    print(json.dumps(r, indent=1))
    return 0 if not r["fallen"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
