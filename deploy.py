"""Deploy the controller to the RDK X5 over SSH with a password (paramiko; scp/ssh in PowerShell ask for it many times).

    python deploy\\deploy.py                      # picks 192.168.1.161 (WiFi) or 10.32.0.14 (wired), whichever answers
    python deploy\\deploy.py --host 10.32.0.14 --install
    python deploy\\deploy.py --check              # health only

Password: env MINIHUMANOID_PW, else asked (never stored in the repo).
Ships code + config/robots/{8dof,12dof}.json + both legs MJCFs; NEVER overwrites the active
robot description (config/mini_humanoid_legs_robot.json, switched on the web page), calib.json, poses.json, gait*.json;
restarts the service only while the controller is in mode off (stopping it switches torque off = the robot drops).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = {"8dof": ROOT / "output" / "mini_humanoid_0.6m", "12dof": ROOT / "output" / "mini_humanoid_12dof_feet80",   # feet80 since 11-05 (foot plates swapped)
           "pry": ROOT / "output" / "mini_humanoid_12dof_pry",    # robot No. 2 (11-18, Raspberry Pi 3)
           "r3": ROOT / "output" / "mini_humanoid_12dof_pry"}     # robot No. 3 (11-30, RDK X5 from No. 1): pry legs + overlay r3.json
# 11-18: robot No. 2 uses the SAME 12 servo IDs as 12dof, so the start-up auto-detect (robots.py, picks by answering IDs)
# cannot tell them apart and would pick 12dof (No. 1 geometry) by name order.  Each board therefore only gets the
# descriptions of its own robot: --robots 8dof,12dof (robot No. 1, default) or --robots pry (robot No. 2).


def legs_json(d: Path) -> Path:
    js = sorted((d / "urdf").glob("*legs_robot.json"))
    if not js:
        raise SystemExit(f"no urdf/*legs_robot.json in {d}")
    return js[0]


def legs_xml(d: Path):
    xs = [x for x in sorted(d.glob("*_legs.xml"))]
    return xs[0] if xs else None
HOSTS = ("192.168.1.161", "10.32.0.14")
REMOTE = "/home/{user}/minihumanoid"


def pick_host(cands, port=22, timeout=2.0):
    for h in cands:
        try:
            with socket.create_connection((h, port), timeout=timeout):
                return h
        except OSError:
            pass
    raise SystemExit(f"robot unreachable on {cands} (powered? same network?) - give the board's address: --host <IP or hostname.local>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=None)
    ap.add_argument("--user", default="wheeltec")
    ap.add_argument("--robots", default="8dof,12dof", help="robot descriptions for THIS board: 8dof,12dof (No. 1), pry (No. 2) or r3 (No. 3)")
    ap.add_argument("--install", action="store_true", help="run install/install.sh (apt deps, udev, systemd unit)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true", help="restart even with torque on (robot drops)")
    ap.add_argument("--models", nargs="?", const=str(ROOT / "rl" / "models_board.json"), default=None,
                    help="switchable model list (default rl/models_board.json: verified / pending policies) -> "
                         "config/policies/ + models.json; the web page lists them for switching (11-07)")
    ap.add_argument("--policy", default=None, help="RL walking policy .npz (rl/export_policy.py) -> config/policy.npz on the board; "
                                                    "only shipped when given, and a sim-only (ideal actuator) file is refused")
    a = ap.parse_args(argv)
    import paramiko
    host = a.host or pick_host(HOSTS)
    pw = os.environ.get("MINIHUMANOID_PW") or getpass.getpass(f"{a.user}@{host} password: ")
    remote = REMOTE.format(user=a.user)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, username=a.user, password=pw, timeout=10, look_for_keys=False, allow_agent=False)

    def run(cmd, sudo=False, timeout=180, quiet=False):
        if sudo:
            cmd = "sudo -S -p '' bash -c " + json.dumps(cmd)
        si, so, se = c.exec_command(cmd, timeout=timeout)
        if sudo:
            si.write(pw + "\n")
            si.flush()
        out = so.read().decode(errors="replace") + se.read().decode(errors="replace")
        if not quiet:
            print(f"$ {cmd[:110]}\n{out.strip()}", flush=True)
        return so.channel.recv_exit_status(), out

    def health():
        rc, out = run("curl -s -m 3 http://127.0.0.1:8090/healthz; echo; systemctl is-active minihumanoid; ls -l /dev/humanoid_bus; "
                      "curl -s -m 3 http://127.0.0.1:8090/api/robot")
        ok = '"ok": true' in out
        print("controller", "healthy" if ok else "NOT healthy", flush=True)
        return ok

    if a.check:
        return 0 if health() else 1

    robots = ROOT / "deploy" / "config" / "robots"
    robots.mkdir(parents=True, exist_ok=True)
    sel = [k.strip() for k in a.robots.split(",") if k.strip()]
    bad = [k for k in sel if k not in DESIGNS]
    if bad or not sel:
        raise SystemExit(f"--robots {a.robots}: unknown {bad}, choose from {list(DESIGNS)}")
    overlays = {}
    for k in sel:
        if not (DESIGNS[k] / "urdf").is_dir():
            # 12-02 the deploy folder on its own (open-source checkout, no ../output): ship config/robots/<k>.json as it is
            # (it was generated with its overlay already merged in)
            if not (robots / f"{k}.json").exists():
                raise SystemExit(f"no design output {DESIGNS[k]} and no config/robots/{k}.json")
            print(f"  {k}.json as checked in (no design output next to deploy/)", flush=True)
            continue
        shutil.copyfile(legs_json(DESIGNS[k]), robots / f"{k}.json")
        ov = ROOT / "deploy" / "config" / "robot_overlay" / f"{k}.json"
        if ov.exists():           # 11-24: hold_ids (arm servos) etc. are not in the design output; the copy above wiped them
            o = {kk: v for kk, v in json.loads(ov.read_text(encoding="utf-8")).items() if not kk.startswith("_")}
            d = json.loads((robots / f"{k}.json").read_text(encoding="utf-8"))
            d.update(o)
            (robots / f"{k}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            overlays[k] = o
            print(f"  {k}.json + overlay {sorted(o)}", flush=True)
    sftp = c.open_sftp()

    def mkdir_p(path):
        cur = ""
        for part in path.strip("/").split("/"):
            cur += "/" + part
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)

    def put_tree(local: Path, rdir: str):
        n = 0
        for dp, dns, fns in os.walk(local):
            dns[:] = [x for x in dns if x != "__pycache__"]
            rel = Path(dp).relative_to(local).as_posix()
            tgt = rdir if rel == "." else f"{rdir}/{rel}"
            mkdir_p(tgt)
            for fn in fns:
                if not fn.endswith(".pyc"):
                    sftp.put(str(Path(dp) / fn), f"{tgt}/{fn}")
                    n += 1
        print(f"  {local.name} -> {rdir}: {n} files", flush=True)

    for sub in ("config/robots", "logs", "models"):
        mkdir_p(f"{remote}/{sub}")
    put_tree(ROOT / "deploy" / "minihumanoid", f"{remote}/minihumanoid")
    put_tree(ROOT / "deploy" / "install", f"{remote}/install")
    put_tree(ROOT / "deploy" / "voice", f"{remote}/voice")        # 12-02 voice chat + camera (install/install_voice.sh installs the service)
    if (ROOT / "deploy" / "release").is_dir():               # 12-02 released models / arm dances (tools/release_board_models.py)
        put_tree(ROOT / "deploy" / "release", f"{remote}/release")
    dances = sorted((ROOT / "rl" / "motions").glob("pry_dance_*.npz"))       # 11-26 arm dances (rl/make_pry_dance.py)
    if dances:
        mkdir_p(f"{remote}/config/dances")
        for f in dances:
            sftp.put(str(f), f"{remote}/config/dances/{f.name}")
        print(f"  dances -> config/dances: {[f.stem[10:] for f in dances]}", flush=True)
    for k in sel:
        d = DESIGNS[k]
        sftp.put(str(robots / f"{k}.json"), f"{remote}/config/robots/{k}.json")
        xml = legs_xml(d)
        if xml is not None:
            sftp.put(str(xml), f"{remote}/models/mini_humanoid_legs_{k}.xml")
    if a.policy:
        sys.path.insert(0, str(ROOT / "deploy"))
        from minihumanoid.policy import PolicyNet
        net = PolicyNet.load(a.policy)                      # raises for a sim-only file or a wrong obs/action size
        sftp.put(str(a.policy), f"{remote}/config/policy.npz")
        print(f"  policy {Path(a.policy).name} (iteration {net.meta.get('iteration')}) -> config/policy.npz", flush=True)
    if a.models:
        sys.path.insert(0, str(ROOT / "deploy"))
        from minihumanoid.policy import PolicyNet
        from minihumanoid.models import STATUSES
        entries = json.loads(Path(a.models).read_text(encoding="utf-8"))
        mkdir_p(f"{remote}/config/policies")
        keep = []
        for e in entries:
            if e.get("status") not in STATUSES:
                print(f"  model {e.get('file')}: status {e.get('status')!r} not listed (only {STATUSES})", flush=True)
                continue
            src = ROOT / "rl" / "policies" / e["file"]
            net = PolicyNet.load(src)                       # refuses sim-only / wrong layout before it reaches the board
            sftp.put(str(src), f"{remote}/config/policies/{src.name}")
            if src.with_suffix(".json").exists():
                sftp.put(str(src.with_suffix(".json")), f"{remote}/config/policies/{src.with_suffix('.json').name}")
            keep.append(e)
            print(f"  model [{e['status']}] {e.get('label')} <- {src.name} (iteration {net.meta.get('iteration')})", flush=True)
        with sftp.open(f"{remote}/config/policies/models.json", "w") as fo:
            fo.write(json.dumps(keep, ensure_ascii=False, indent=1))
    run(f"test -f {remote}/config/mini_humanoid_legs_robot.json || cp {remote}/config/robots/{sel[0]}.json {remote}/config/mini_humanoid_legs_robot.json")
    # the active description is never replaced, but the overlay keys of the SAME robot are merged in (backup kept once per day)
    active = f"{remote}/config/mini_humanoid_legs_robot.json"
    with sftp.open(active, "r") as fi:
        cur = json.loads(fi.read().decode("utf-8"))
    for k, o in overlays.items():
        gen = json.loads((robots / f"{k}.json").read_text(encoding="utf-8"))
        if cur.get("name") == gen.get("name") and any(cur.get(kk) != v for kk, v in o.items()):
            run(f"cp -n {active} {active}.before_overlay_{time.strftime('%m%d')}", quiet=True)
            cur.update(o)
            with sftp.open(active, "w") as fo:
                fo.write(json.dumps(cur, ensure_ascii=False, indent=2))
            print(f"  active description ({cur.get('name')}) + overlay {sorted(o)}", flush=True)
    run(f"sed -i 's/\\r$//' {remote}/install/*.sh {remote}/install/*.rules {remote}/install/*.service {remote}/install/minihumanoid-wifi; chmod +x {remote}/install/install.sh {remote}/install/minihumanoid-wifi; "
        f"find {remote} -name __pycache__ -type d -exec rm -rf {{}} + 2>/dev/null; true", quiet=True)
    sftp.close()

    # nothing listening (service down / crash-looping) = nobody holds torque -> restart is safe; a reply we cannot read is
    # treated as torque on (the old check fed the JSON error text in as the "mode")
    rc, st = run("curl -sf -m 3 http://127.0.0.1:8090/api/state || echo __DOWN__", quiet=True)
    st = st.strip()
    if st.endswith("__DOWN__"):
        mode = ""
    else:
        try:
            mode = str(json.loads(st)["mode"])
        except (ValueError, KeyError, TypeError):
            mode = "unreadable state: " + st[:80]
    if mode and mode != "off" and not a.force:
        print(f"controller mode is {mode!r} (torque ON): 蹲下 + 卸力 on the web page first, or --force (the robot drops)")
        return 1
    # 11-28: a power cut on robot No. 2 (USB camera brown-out) left models.json and 4 model files as all-zero bytes of the
    # right size - written, never flushed.  Flush everything just deployed before the controller restarts.
    if (ROOT / "deploy" / "release").is_dir():               # into config/policies + config/dances (merges models.json)
        run(f"bash {remote}/install/install_release.sh {sel[0]}")
    run("sync")
    if a.install:
        rc, _ = run(f"bash {remote}/install/install.sh {sel[0]}", sudo=True, timeout=600)
    else:
        rc, _ = run("systemctl restart minihumanoid", sudo=True)
    ok = False                      # 11-30: the RDK X5 needs 4~5 s to answer after a restart (a fixed 3 s reported NOT healthy)
    for _ in range(5):
        time.sleep(3)
        ok = health()
        if ok:
            break
    run("systemctl is-enabled --quiet minihumanoid-voice && systemctl restart minihumanoid-voice && echo voice restarted || true", sudo=True)
    run("journalctl -u minihumanoid --no-pager -n 12")
    c.close()
    print(f"web UI: http://{host}:8090")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
