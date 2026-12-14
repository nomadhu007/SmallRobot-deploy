"""Entry point on the robot (and for the simulator / fake bus on a PC).

    python -m minihumanoid.main --config config/mini_humanoid_legs_robot.json --calib config/calib.json --port /dev/humanoid_bus
    python -m minihumanoid.main --config ... --sim output/mini_humanoid_0.6m/mini_humanoid_legs.xml --realtime --viewer
    python -m minihumanoid.main --config ... --fake              # HTTP UI without hardware

Starts in mode "off" (torque off).  Everything else is driven from the web page / API on --http-port (8090).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import threading
import time

from .backends import make_backend
from .config import load_config
from .controller import Controller, SafetyLimits, gait_params_for
from .kinematics import has_six_dof_legs
from .server import RESTART, CalibService, serve
from . import robots as robots_mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="urdf/<name>_legs_robot.json from roboforge design")
    ap.add_argument("--calib", default=None, help="calib.json written by tools calibrate (default: next to --config)")
    ap.add_argument("--gait", default=None, help="gait params overrides (default: next to --config, gait.json for 8-DoF legs, gait12.json for 6-DoF)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--port", default="/dev/humanoid_bus", help="serial port of the FE-URT-1")
    g.add_argument("--sim", default=None, help="legs MJCF: run against MuJoCo instead of servos")
    g.add_argument("--fake", action="store_true", help="in-memory bus (UI test)")
    ap.add_argument("--realtime", action="store_true", help="sim: keep real time")
    ap.add_argument("--viewer", action="store_true", help="sim: open the MuJoCo viewer")
    ap.add_argument("--http-port", type=int, default=8090)
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--imu", default="auto", help="pelvis IMU serial port (WitMotion): auto = /dev/ttyS1 if it answers, none, or a path")
    ap.add_argument("--policy", default=None, help="RL walking policy .npz (rl/export_policy.py); default: policy.npz next to --config if present")
    ap.add_argument("--robot", choices=("auto", "keep"), default="auto",
                    help="auto (servo bus only): probe which servo ids answer and run the 8- or 12-joint description that matches "
                         "(switches config/robots/*.json over --config, see robots.py); keep: run --config as it is")
    a = ap.parse_args(argv)

    cfg_dir = Path(a.config).resolve().parent
    if a.robot == "auto" and not a.sim and not a.fake:
        robots_mod.startup_detect(cfg_dir, a.port, a.config)
    calib = a.calib or (cfg_dir / "calib.json")
    cfg = load_config(a.config, calib)
    if not cfg.unique_ids_ok():
        print(f"servo ids are not unique/valid: {cfg.ids}", file=sys.stderr)
        return 2
    params = gait_params_for(cfg)
    six = has_six_dof_legs(cfg.geometry)
    gait_file = Path(a.gait or (cfg_dir / ("gait12.json" if six else "gait.json")))
    if gait_file.exists():
        kv = json.loads(gait_file.read_text(encoding="utf-8"))
        known = {k: v for k, v in kv.items() if hasattr(params, k)}
        dropped = sorted(set(kv) - set(known))
        params.update(**known)
        if dropped:
            print(f"gait file {gait_file}: ignored unknown keys {dropped}")
    print(f"config {a.config}\ncalib  {calib} ({'loaded' if Path(calib).exists() else 'MISSING: home_tick = 2048 assumed, signs from the design'})"
          f"\ngait   {gait_file} ({'loaded' if gait_file.exists() else 'defaults'})")
    backend = make_backend(cfg, a)
    from .imu import open_imu, retry_loop
    imu = open_imu(a.imu, cfg_dir, backend)
    policy = None
    policy_file = Path(a.policy) if a.policy else (cfg_dir / "policy.npz")
    if policy_file.exists():
        from .policy import PolicyNet, PolicyRunner
        try:
            policy = PolicyRunner(PolicyNet.load(policy_file, allow_sim_only=backend.kind != "servo"), cfg)
            print(f"policy {policy_file} ({policy.net.describe()})")
        except (ValueError, OSError) as e:
            if a.policy:
                print(f"policy {policy_file}: {e}", file=sys.stderr)
                return 2
            print(f"policy {policy_file}: not loaded ({e})")
    elif a.policy:
        print(f"policy {policy_file}: no such file", file=sys.stderr)
        return 2
    limits = SafetyLimits()
    lim_file = Path(cfg_dir) / "limits.json"        # 11-19: joint speed limit set from the web page (/api/limits)
    if lim_file.exists():
        try:
            _lj = json.loads(lim_file.read_text(encoding="utf-8"))
            _sw = _lj.get("sway_pause")                     # 12-12 sway pause switch from the web page
            if _sw and len(_sw) == 3:
                limits.sway_side_deg, limits.sway_fwd_deg, limits.sway_rate_dps = (float(x) for x in _sw)
                print(f"limits {lim_file}: sway pause {_sw}")
            v = float(_lj.get("max_joint_speed_radps", limits.max_joint_speed_radps))
            lo, hi = Controller.SPEED_LIMIT_RANGE
            if lo <= v <= hi:
                limits.max_joint_speed_radps = v
                print(f"limits {lim_file}: joint speed {v:.2f} rad/s")
            else:
                print(f"limits {lim_file}: {v} rad/s outside {lo}..{hi}, ignored", file=sys.stderr)
        except (OSError, ValueError, KeyError) as e:
            print(f"limits {lim_file}: unreadable ({e}), default kept", file=sys.stderr)
    ctl = Controller(cfg, backend, params, limits, log_dir=a.log_dir, imu=imu, policy=policy)
    try:                                            # 11-28: the boot model's servo acceleration, before the loop owns the bus
        from . import models as models_mod
        models_mod.apply_for_current(ctl, cfg_dir)
    except Exception as e:                          # noqa: BLE001 - a boot must not die on it; it is in the event log
        ctl.log.event(f"servo acc for the boot model FAILED: {e}")
    ctl.start()
    stop = {"flag": False}
    if imu is None and a.imu != "none" and backend.kind == "servo":   # wired up later: picked up without a restart
        threading.Thread(target=retry_loop, args=(ctl, a.imu, cfg_dir, backend, stop), daemon=True, name="imu-retry").start()
    calib = CalibService(ctl, cfg_dir) if getattr(backend, "bus", None) is not None else None
    srv = serve(ctl, port=a.http_port, calib=calib, cfg_dir=cfg_dir, gait_file=gait_file)
    print(f"HTTP on :{a.http_port}  backend={backend.kind}  legs={'6-DoF' if six else '4-DoF'} ({len(cfg.joints)} joints)  log={ctl.log.csv_path}", flush=True)

    def _sig(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop["flag"] and not RESTART.is_set():
            time.sleep(0.2)
        if RESTART.is_set():
            time.sleep(0.5)                               # let the HTTP answer go out
            ctl.log.event("restart requested (robot description changed)")
    finally:
        ctl.log.event("shutdown: torque off")
        try:
            ctl.request_mode("off")
            time.sleep(0.2)
        except Exception:
            pass
        ctl.stop()
        srv.shutdown()
        backend.close()
        if imu is not None:
            imu.close()
    return 3 if RESTART.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
