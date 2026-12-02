"""Bring-up tools for the servo bus.  All take --port (default /dev/humanoid_bus) and --config.

    python -m minihumanoid.tools scan                       list every servo: id, model, voltage limits, present voltage/temp, errors
    python -m minihumanoid.tools set-id 1 3                 rename the ONLY servo on the bus from id 1 to 3
    python -m minihumanoid.tools set-voltage [--max 13.0]   raise Max_Voltage_Limit on every 12 V servo (refuses 7.4 V units)
    python -m minihumanoid.tools preflight                  torque state, goal==present check, limits, temperatures; exit 1 on a problem
    python -m minihumanoid.tools center                     horns fitted off-centre: set each servo's position offset so the CURRENT pose reads 2048
    python -m minihumanoid.tools calibrate [--at straight|home]   record home ticks: torque off, you pose the legs, Enter -> calib.json
    python -m minihumanoid.tools jog L_knee +10             move one joint by +10 deg from where it is and report what should have happened
    python -m minihumanoid.tools range [--joints L_knee ..] sweep every joint slowly to both ends; stops on contact (load) -> calib.json range
    python -m minihumanoid.tools mark L_knee upper           torque off; you hold the limb at its real end; records it as that end
    python -m minihumanoid.tools sign L_knee -1              flip a joint's sign (after jog showed the wrong direction)
    python -m minihumanoid.tools set-protect                servo firmware protection: max temp 60 C, overload 80 % for 1 s -> torque 0
    python -m minihumanoid.tools relax                      torque off on all servos
    python -m minihumanoid.tools prep-servo 9               ONE new servo alone on the bus: id 9, 13 V limit, protection, offset 0, centre 2048
    python -m minihumanoid.tools use-robot 12dof            switch the active robot description (config/robots/12dof.json); restart the service after

Every tool that moves a servo polls load/temperature/status every 20 ms and switches ALL servos off the moment a limit
is crossed (Guard); the loops are bounded in time and everything is logged to logs/tools_*.log.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

from .config import K, load_config
from .feetech import BusError, FakeBus, FeetechBus, REG_GOAL_POS, REG_TORQUE_ENABLE

from .calibration import (EXPECT, GUARD_LOAD_PCT, GUARD_POLL_S, CalibStore, Guard, GuardTrip, RangeOptions, ToolLog, jog as _jog,
                          measure_range, range_table, record_home, mark_end, set_sign)


def _bus(a):
    if a.fake:
        return FakeBus()
    return FeetechBus(a.port, a.baud)


def _store(a):
    return CalibStore(Path(a.calib).resolve().parent if a.calib else Path(a.config).resolve().parent)


def cmd_scan(a):
    bus = _bus(a)
    found = bus.scan(range(1, 254))
    if not found:
        print("no servo answered (check 12 V power, bus cable orientation, FE-URT-1 port, baud 1000000)")
        return 1
    print(f"{'id':>3} {'model':>5} {'volt':>5} {'temp':>4} {'pos':>5} {'maxV':>5} {'minV':>5} {'trq':>3} {'mode':>4} "
          f"{'maxT':>5} {'limT':>5} {'ovl%':>4} {'prot':>9} {'P/D/I':>8}  errors / verdict")
    bad = 0
    for f in found:
        i = bus.servo_info(f["id"])
        verdict = ""
        if i["max_volt"] <= 8.5:
            verdict = "8.0 V LIMIT - check the case label: C018 = 12 V (prep-servo / set-voltage --label-c018), C001/C044/C046 = 7.4 V (do not use)"
            bad += 1
        elif i["voltage"] > i["max_volt"]:
            verdict = f"over-voltage: {i['voltage']} V > limit {i['max_volt']} V -> run set-voltage"
            bad += 1
        if min(i.get("max_torque", 1000), i.get("torque_limit", 1000)) < 1000:   # 11-10: loads never above ~53 % on the robot
            verdict += f" TORQUE CAPPED at {min(i['max_torque'], i['torque_limit']) / 10:.0f} %"
        print(f"{i['id']:>3} {f['model']:>5} {i['voltage']:>5.1f} {i['temp']:>4} {i['pos']:>5} {i['max_volt']:>5.1f} {i['min_volt']:>5.1f} {i['torque_enable']:>3} {i['mode']:>4} "
              f"{i.get('max_torque', 0):>5} {i.get('torque_limit', 0):>5} {i['overload_pct']:>4} {str(i['protect_time_ms']) + 'ms/' + str(i['protect_torque_pct']) + '%':>9} "
              f"{str(i.get('p_gain')) + '/' + str(i.get('d_gain')) + '/' + str(i.get('i_gain')):>8}  {','.join(i['errors']) or '-'} {verdict}")
    print(f"{len(found)} servo(s)")
    return 1 if bad else 0


def cmd_set_id(a):
    bus = _bus(a)
    found = bus.scan(range(1, 254))
    ids = [f["id"] for f in found]
    if ids != [a.old]:
        print(f"expected exactly one servo with id {a.old} on the bus, found {ids}; connect ONE servo for id changes")
        return 1
    bus.set_id(a.old, a.new)
    print(f"id {a.old} -> {a.new} OK (verified by probing {a.new})")
    return 0


def cmd_set_voltage(a):
    bus = _bus(a)
    found = bus.scan(range(1, 254))
    rc = 0
    for f in found:
        i = bus.servo_info(f["id"])
        if i["max_volt"] <= 8.5 and not a.label_c018:
            print(f"id {f['id']}: max {i['max_volt']} V - 7.4 V unit or a 12 V batch shipped at 8.0 V; SKIPPED. "
                  "Check the case label; only if it says C018 rerun with --label-c018 (raising a 7.4 V unit only disables its protection)")
            rc = 1
            continue
        if abs(i["max_volt"] - a.max) < 0.05:
            print(f"id {f['id']}: already {i['max_volt']} V")
            continue
        bus.set_voltage_limit(f["id"], a.max)
        print(f"id {f['id']}: max voltage {i['max_volt']} -> {a.max} V (read back OK)")
    return rc


def cmd_relax(a):
    bus = _bus(a)
    for sid in load_config(a.config, a.calib).ids:
        try:
            bus.torque(sid, False)
            print(f"id {sid}: torque off")
        except BusError as e:
            print(f"id {sid}: {e}")
    return 0


def cmd_preflight(a):
    cfg = load_config(a.config, a.calib)
    bus = _bus(a)
    problems = []
    print(f"config {cfg.source}  calib {'loaded' if cfg.calib_path else 'MISSING (2048 assumed)'}")
    if not cfg.unique_ids_ok():
        problems.append(f"servo ids not unique: {cfg.ids}")
    for j in cfg.joints:
        try:
            i = bus.servo_info(j.servo_id)
        except BusError as e:
            problems.append(f"{j.name} id {j.servo_id}: no answer ({e})")
            continue
        q = math.degrees(j.to_rad(i["pos"]))
        lo, hi = math.degrees(j.lower_rad), math.degrees(j.upper_rad)
        flags = []
        if i["errors"]:
            flags.append("errors " + ",".join(i["errors"]))
        if i["max_volt"] <= 8.5:
            flags.append("8.0 V limit (check label: C018 or 7.4 V unit)")
        if i["voltage"] > i["max_volt"]:
            flags.append(f"over-voltage {i['voltage']}>{i['max_volt']}")
        if i["temp"] >= 50:
            flags.append(f"warm {i['temp']} C")
        if not (lo - 5 <= q <= hi + 5):
            flags.append(f"outside joint range ({lo:.0f}..{hi:.0f})")
        if i["torque_enable"] and abs(i["goal"] - i["pos"]) > 40:
            flags.append(f"torque ON with goal {i['goal']} != present {i['pos']} (would jump)")
        if i["mode"] != 0:
            flags.append(f"mode {i['mode']} (not position)")
        print(f"{j.name:14s} id {j.servo_id:2d} tick {i['pos']:4d} = {q:7.1f} deg  {i['voltage']:.1f} V {i['temp']} C trq {i['torque_enable']}  {'; '.join(flags) or 'ok'}")
        problems += [f"{j.name}: {f}" for f in flags]
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    print("preflight OK")
    return 0


def cmd_calibrate(a):
    """--at straight (default): the pose held is joint angle 0 everywhere (legs straight, feet square, on the back).
    --at home: the pose held IS the design home pose (hip -20 / knee +40 / ankle -20).  Writes calib.json, archives the
    previous one (config/calib_history, last 3 kept)."""
    cfg = load_config(a.config, a.calib)
    bus = _bus(a)
    log = ToolLog("calibrate")
    for sid in cfg.ids:
        bus.torque(sid, False)
    print("torque is OFF on all leg servos.")
    if a.at == "home":
        print("Hold the robot in the HOME pose: " + ", ".join(f"{j.name} {math.degrees(j.home_rad):+.0f} deg" for j in cfg.joints))
    else:
        print("Put the robot on its back.  Straighten BOTH legs completely (thigh, shank and foot in one line, feet parallel,")
        print("soles square to the shank) and hold them there.  The straight pose is joint angle 0 on every joint.")
    if not a.fake and not a.yes:
        input("press Enter when the legs are in that pose and still... ")
    try:
        record_home(bus, cfg, a.at, log)
    except RuntimeError as e:
        print(e)
        return 1
    archived = _store(a).snapshot(cfg, note=f"home recorded at {a.at} pose (cli)")
    print(f"written {_store(a).path}" + (f" (previous archived as {archived})" if archived else ""))
    print("NOW verify every sign with: python -m minihumanoid.tools jog <joint> +10")
    return 0


def cmd_jog(a):
    cfg = load_config(a.config, a.calib)
    r = _jog(_bus(a), cfg, a.joint, a.deg, ToolLog("jog"), hold=a.hold)
    return 0 if r["ok"] else 1


def cmd_mark(a):
    """Torque off on that joint; hold the limb at its real end of travel; record it."""
    cfg = load_config(a.config, a.calib)
    log = ToolLog("mark")
    mark_end(_bus(a), cfg, a.joint, a.end, log)
    _store(a).write(cfg)
    print(range_table(cfg, [a.joint]))
    return 0


def cmd_sign(a):
    cfg = load_config(a.config, a.calib)
    set_sign(cfg, a.joint, a.sign, ToolLog("sign"))
    _store(a).write(cfg)
    return 0


def cmd_center(a):
    """Run with the robot in the straight pose (same pose as calibrate): afterwards every servo reads 2048 there, so no
    joint range can cross the 0/4095 seam.  Re-run calibrate after this (home ticks change)."""
    cfg = load_config(a.config, a.calib)
    bus = _bus(a)
    rc = 0
    for j in cfg.joints:
        try:
            bus.torque(j.servo_id, False)
            old, new = bus.center_here(j.servo_id)
            print(f"{j.name:14s} id {j.servo_id}: offset {old:+5d} -> {new:+5d}, now reads {bus.read_pos(j.servo_id)}")
        except (BusError, ValueError) as e:
            print(f"{j.name:14s} id {j.servo_id}: FAILED {e}")
            rc = 1
    if rc == 0:
        print("all centred. NOW re-run:  tools calibrate --at straight  (in this same pose)")
    return rc


def cmd_set_protect(a):
    """Servo firmware protection (EEPROM, read back): the layer that still works if the controller process dies."""
    cfg = load_config(a.config, a.calib)
    bus = _bus(a)
    rc = 0
    for j in cfg.joints:
        try:
            before = bus.servo_info(j.servo_id)
            bus.set_protection(j.servo_id, a.max_temp, a.overload, a.protect_ms, a.protect_torque)
            after = bus.servo_info(j.servo_id)
            print(f"{j.name:14s} id {j.servo_id}: max temp {before['max_temp']}->{after['max_temp']} C, overload {before['overload_pct']}->{after['overload_pct']} %"
                  f" for {before['protect_time_ms']}->{after['protect_time_ms']} ms -> torque {before['protect_torque_pct']}->{after['protect_torque_pct']} %")
        except BusError as e:
            print(f"{j.name} id {j.servo_id}: FAILED {e}")
            rc = 1
    return rc


def cmd_range(a):
    """Load-guarded sweep of every joint (see calibration.measure_range).  Writes calib.json + archives the previous."""
    cfg = load_config(a.config, a.calib)
    if not all(j.calibrated for j in cfg.joints):
        print("home not calibrated (calib.json missing): run  tools calibrate  first, then verify signs with  tools jog")
        return 2
    names = a.joints or cfg.names
    log = ToolLog("range")
    opt = RangeOptions(speed=a.speed, contact_pct=a.contact, abort_pct=a.abort, margin_deg=a.margin_deg, backoff_deg=a.backoff_deg, timeout_s=a.timeout)
    try:
        measure_range(_bus(a), cfg, names, log, opt)
    except (GuardTrip, BusError) as e:
        log(f"ABORTED: {e}.  Nothing written.  Check what the limb was pushing against, then rerun.")
        return 1
    archived = _store(a).snapshot(cfg, note=f"range measured: {', '.join(names)} (cli)")
    log(f"written {_store(a).path}" + (f" (previous archived as {archived})" if archived else ""))
    log(range_table(cfg, names))
    return 0


def cmd_prep_servo(a):
    from .calibration import prep_new_servo
    log = ToolLog("prep_servo")
    try:
        r = prep_new_servo(_bus(a), a.id, log, center=not a.no_center, label_12v=a.label_c018)
    except (RuntimeError, BusError, GuardTrip) as e:
        log(f"FAILED: {e}")
        return 1
    finally:
        log.close()
    print(json.dumps(r))
    return 0


def cmd_use_robot(a):
    from .robots import list_robots, use_robot
    cfg_dir = Path(a.config).resolve().parent
    if not a.name:
        print(json.dumps(list_robots(cfg_dir, a.config), ensure_ascii=False, indent=1))
        return 0
    use_robot(cfg_dir, a.name, a.config)
    print("now restart the controller:  sudo systemctl restart minihumanoid")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/humanoid_bus")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config" / "mini_humanoid_legs_robot.json"))
    ap.add_argument("--calib", default=None)
    ap.add_argument("--fake", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan").set_defaults(fn=cmd_scan)
    p = sub.add_parser("set-id"); p.add_argument("old", type=int); p.add_argument("new", type=int); p.set_defaults(fn=cmd_set_id)
    p = sub.add_parser("set-voltage"); p.add_argument("--max", type=float, default=13.0)
    p.add_argument("--label-c018", action="store_true", help="the case label of the 8.0 V-limit servo(s) says C018 (12 V version)")
    p.set_defaults(fn=cmd_set_voltage)
    sub.add_parser("preflight").set_defaults(fn=cmd_preflight)
    p = sub.add_parser("calibrate"); p.add_argument("--at", choices=("straight", "home"), default="straight")
    p.add_argument("--yes", action="store_true", help="no Enter prompt (remote/non-interactive use: the pose is already held)")
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("mark"); p.add_argument("joint"); p.add_argument("end", choices=("lower", "upper")); p.set_defaults(fn=cmd_mark)
    p = sub.add_parser("sign"); p.add_argument("joint"); p.add_argument("sign", type=int); p.set_defaults(fn=cmd_sign)
    p = sub.add_parser("range")
    p.add_argument("--joints", nargs="*", default=None)
    p.add_argument("--speed", type=int, default=120, help="ticks/s (120 = 10.5 deg/s)")
    p.add_argument("--contact", type=float, default=30.0, help="%% load that counts as 'met something'")
    p.add_argument("--abort", type=float, default=GUARD_LOAD_PCT, help="%% load -> all servos off, nothing written")
    p.add_argument("--margin-deg", type=float, default=5.0, help="sweep this far past the design limit")
    p.add_argument("--backoff-deg", type=float, default=2.0, help="recorded end = contact tick backed off by this")
    p.add_argument("--timeout", type=float, default=20.0, help="s per sweep direction")
    p.set_defaults(fn=cmd_range)
    sub.add_parser("center").set_defaults(fn=cmd_center)
    p = sub.add_parser("set-protect")
    p.add_argument("--max-temp", type=int, default=60); p.add_argument("--overload", type=int, default=80)
    p.add_argument("--protect-ms", type=int, default=1000); p.add_argument("--protect-torque", type=int, default=0)
    p.set_defaults(fn=cmd_set_protect)
    sub.add_parser("relax").set_defaults(fn=cmd_relax)
    p = sub.add_parser("prep-servo"); p.add_argument("id", type=int); p.add_argument("--no-center", action="store_true")
    p.add_argument("--label-c018", action="store_true", help="the servo's case label says C018 (12 V) although its limit reads 8.0 V")
    p.set_defaults(fn=cmd_prep_servo)
    p = sub.add_parser("use-robot"); p.add_argument("name", nargs="?", default=""); p.set_defaults(fn=cmd_use_robot)
    p = sub.add_parser("jog"); p.add_argument("joint"); p.add_argument("deg", type=float); p.add_argument("--hold", action="store_true"); p.set_defaults(fn=cmd_jog)
    a = ap.parse_args(argv)
    if a.calib is None and a.cmd != "calibrate":
        c = Path(a.config).resolve().parent / "calib.json"
        a.calib = str(c) if c.exists() else None
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
