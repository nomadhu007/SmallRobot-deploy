"""WitMotion serial IMU (WT901 / WT61 / JY901 family, TTL UART) for the pelvis.

Wiring (RDK X5 40-pin header, 11-05): VCC -> pin 1 (3.3 V), GND -> pin 6, IMU TX -> pin 10 (RXD), IMU RX -> pin 8 (TXD)
-> /dev/ttyS1.  Sticker up, X arrow forward: the module frame is then the robot frame (x forward, y left, z up).

Protocol: 11-byte frames  55 <id> <8 data bytes, int16 LE x4> <sum of the first 10 bytes & 0xFF>
  id 0x51 acceleration (/32768*16 g, 4th word = temperature /100 C),  0x52 angular rate (/32768*2000 deg/s),
  0x53 angles roll/pitch/yaw (/32768*180 deg, the module's own Kalman filter),  0x54 magnetometer (ignored).

What the controller consumes is the LEAN of the body, derived from the gravity direction (the accelerometer) and
therefore independent of the module's Euler sign conventions:  lean_x > 0 = the top of the body leans FORWARD,
lean_y > 0 = leans LEFT.  The module's filtered angles and rates are logged alongside.  A zero (the lean held in the
stand pose, recorded from the web page) is subtracted and persisted next to calib.json (imu.json).

python -m minihumanoid.imu [/dev/ttyS1]            print the stream (auto-baud) - the first thing to run after wiring
python -m minihumanoid.imu /dev/ttyS1 --setup 200  set 200 Hz output + 115200 baud and save it in the module
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import threading
import time

BAUDS = (9600, 115200, 230400, 460800)
FRAME = 11
RATE_CODES = {10: 0x06, 20: 0x07, 50: 0x08, 100: 0x09, 200: 0x0B}
BAUD_CODES = {9600: 0x02, 115200: 0x06, 230400: 0x07}
ACC_ALPHA = 0.1                  # EMA weight per acceleration frame (200 Hz -> ~50 ms time constant)
SETUP_RATE_HZ, SETUP_BAUD = 200, 115200   # what open_imu() configures the module to (control loop runs at 50 Hz)


def parse(buf: bytearray, out: dict) -> int:
    """Consume complete frames from buf into out (keys acc/gyro/angle/temp, plus a counter per id); returns frames used."""
    n = 0
    while True:
        i = buf.find(b"\x55")
        if i < 0:
            buf.clear()
            return n
        if i:
            del buf[:i]
        if len(buf) < FRAME:
            return n
        f = bytes(buf[:FRAME])
        if (sum(f[:10]) & 0xFF) != f[10] or f[1] not in (0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A):
            del buf[0]                                    # not a frame start: resync on the next 0x55
            continue
        del buf[:FRAME]
        n += 1
        w = struct.unpack("<hhhh", f[2:10])
        if f[1] == 0x51:
            acc = tuple(v / 32768.0 * 16.0 for v in w[:3])
            out["acc_raw"] = acc
            prev = out.get("acc")
            # light low-pass (~50 ms at 200 Hz): the raw accelerometer jitters +-4 deg of lean on the standing robot
            out["acc"] = acc if prev is None else tuple(p + ACC_ALPHA * (a - p) for p, a in zip(prev, acc))
            out["temp"] = w[3] / 100.0
        elif f[1] == 0x52:
            out["gyro"] = tuple(v / 32768.0 * 2000.0 for v in w[:3])
        elif f[1] == 0x53:
            out["angle"] = tuple(v / 32768.0 * 180.0 for v in w[:3])
            out["n_angle"] = out.get("n_angle", 0) + 1
        out["t"] = time.monotonic()


def lean_from_acc(acc) -> tuple[float, float]:
    """(lean_x, lean_y) in degrees from the specific force in the body frame (z up when level).
    Nose down -> the x axis points below the horizon -> ax < 0 -> lean_x > 0 (forward)."""
    ax, ay, az = acc
    return math.degrees(math.atan2(-ax, max(1e-6, abs(az)))), math.degrees(math.atan2(-ay, max(1e-6, abs(az))))


def check_mount(m) -> list[list[int]]:
    """11-30: imu.json "mount" = 3x3 matrix, row k = robot axis k in sensor axes (robot No. 3: chip face down, sensor x
    = robot left, sensor y = robot forward -> [[0,1,0],[1,0,0],[0,0,-1]]).  Must be a rotation: a signed permutation with
    determinant +1 (a mirror is not a way to mount a chip, it would be a typo)."""
    try:
        m = [[int(v) for v in row] for row in m]
    except (TypeError, ValueError):
        raise ValueError(f"imu.json mount {m!r}: not a 3x3 list of integers")
    if len(m) != 3 or any(len(r) != 3 or sorted(abs(v) for v in r) != [0, 0, 1] for r in m)             or sorted(next(c for c in range(3) if r[c]) for r in m) != [0, 1, 2]:
        raise ValueError(f"imu.json mount {m}: must be a signed permutation (one +-1 per row and column)")
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if det != 1:
        raise ValueError(f"imu.json mount {m}: determinant {det}, a mirror - not a rotation")
    return m


class IMUBase:
    """Zero handling + the sample dict the controller reads; subclasses fill self._raw."""

    kind = "imu"

    def __init__(self, zero_file: str | Path | None = None):
        self.zero_file = Path(zero_file) if zero_file else None
        self.zero = (0.0, 0.0)
        self.zero_at = ""
        self.mount = None              # 11-30: 3x3 sensor -> robot axes from config/imu.json "mount" (BNO08x); None = as designed
        self._raw: dict = {}
        self._lock = threading.Lock()
        self.load_zero()

    def load_zero(self):
        if self.zero_file and self.zero_file.exists():
            try:
                d = json.loads(self.zero_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                return
            self.zero = (float(d.get("lean_x", 0.0)), float(d.get("lean_y", 0.0)))
            self.zero_at = str(d.get("created", ""))
            if d.get("mount") is not None:
                self.mount = check_mount(d["mount"])          # a bad mounting raises: no IMU beats a wrong IMU

    def record_zero(self) -> dict:
        """The lean held NOW becomes 0 (call with the robot standing still in the stand pose)."""
        s = self.sample(raw=True)
        if not s["ok"]:
            raise RuntimeError("no IMU data (stale or never received)")
        self.zero = (s["lean_x"], s["lean_y"])
        self.zero_at = time.strftime("%Y-%m-%d %H:%M:%S")
        if self.zero_file:
            d = dict(created=self.zero_at, lean_x=round(self.zero[0], 3), lean_y=round(self.zero[1], 3))
            if self.mount is not None:
                d["mount"] = self.mount                        # 11-30: recording a zero must keep the mounting
            self.zero_file.write_text(json.dumps(d, indent=1), encoding="utf-8")
        return dict(lean_x=round(self.zero[0], 2), lean_y=round(self.zero[1], 2), created=self.zero_at)

    def sample(self, raw: bool = False) -> dict:
        with self._lock:
            r = dict(self._raw)
        t = r.get("t")
        age = (time.monotonic() - t) if t else float("inf")
        acc = r.get("acc")
        ok = acc is not None and age < 0.5
        ax, ay = lean_from_acc(acc) if acc else (0.0, 0.0)
        ang = r.get("angle")
        # the module's own (gyro-fused) angles are the lean used for control: the accelerometer alone reads the shuffle's
        # linear accelerations as +-20 deg of "lean" (11-05, tripped the 20 deg no-walking alarm mid-walk).  Mapping
        # verified static on the robot: pitch = lean_x (+ forward), roll = -lean_y (+ left); the accelerometer lean is kept
        # for the zero / mounting checks
        lx, ly = (ang[1], -ang[0]) if ang else (ax, ay)
        if not raw:
            lx, ly = lx - self.zero[0], ly - self.zero[1]
        ang = ang or (0.0, 0.0, 0.0)
        gyr = r.get("gyro") or (0.0, 0.0, 0.0)
        return dict(ok=ok, age_s=round(age, 3) if age < 1e9 else None, lean_x=round(lx, 2), lean_y=round(ly, 2),
                    tilt=round(math.hypot(lx, ly), 2), lean_acc_x=round(ax, 2), lean_acc_y=round(ay, 2),
                    roll=round(ang[0], 2), pitch=round(ang[1], 2), yaw=round(ang[2], 2),
                    gx=round(gyr[0], 1), gy=round(gyr[1], 1), gz=round(gyr[2], 1), temp=r.get("temp"),
                    rate_hz=r.get("rate_hz"), zero=dict(lean_x=round(self.zero[0], 2), lean_y=round(self.zero[1], 2), created=self.zero_at),
                    kind=self.kind, port=getattr(self, "port", None), baud=getattr(self, "baud", None))

    def close(self):
        pass


class WitMotionIMU(IMUBase):
    """Background reader thread; auto-detects the baud rate from the first valid frames."""

    kind = "witmotion"

    def __init__(self, port: str, baud: int | None = None, zero_file=None, probe_s: float = 0.7):
        super().__init__(zero_file)
        import serial                                      # pyserial (the servo bus needs it too)
        self.port = port
        self.baud = baud or self._probe(serial, port, probe_s)
        if not self.baud:
            raise RuntimeError(f"no WitMotion frames on {port} at any of {BAUDS} (wiring? TX/RX swapped?)")
        self.ser = serial.Serial(port, self.baud, timeout=0.05)
        self._stop = False
        self.frames = 0
        self._rate_n, self._rate_t = 0, time.monotonic()
        self.thread = threading.Thread(target=self._reader, daemon=True, name="imu")
        self.thread.start()

    @staticmethod
    def _probe(serial, port: str, probe_s: float) -> int | None:
        for b in BAUDS:
            try:
                with serial.Serial(port, b, timeout=0.05) as s:
                    buf, out, t0 = bytearray(), {}, time.monotonic()
                    n = 0
                    while time.monotonic() - t0 < probe_s:
                        buf += s.read(256)
                        n += parse(buf, out)
                        if n >= 3:
                            return b
            except (OSError, ValueError):
                return None
        return None

    def _reader(self):
        buf, out = bytearray(), {}
        while not self._stop:
            try:
                data = self.ser.read(256)
            except (OSError, ValueError):
                time.sleep(0.1)
                continue
            if not data:
                continue
            buf += data
            n = parse(buf, out)
            if n:
                self.frames += n
                now = time.monotonic()
                if now - self._rate_t >= 1.0:              # angle frames per second (one per output cycle)
                    out["rate_hz"] = round((out.get("n_angle", 0) - self._rate_n) / (now - self._rate_t), 1)
                    self._rate_n, self._rate_t = out.get("n_angle", 0), now
                with self._lock:
                    self._raw = dict(out)
            if len(buf) > 4096:
                del buf[:-FRAME]

    def setup(self, rate_hz: int = 200, baud: int = 115200):
        """Write output rate + baud to the module and save (the module answers at the NEW baud afterwards)."""
        if rate_hz not in RATE_CODES or baud not in BAUD_CODES:
            raise ValueError(f"rate in {sorted(RATE_CODES)}, baud in {sorted(BAUD_CODES)}")
        cmds = [b"\xff\xaa\x69\x88\xb5", bytes([0xFF, 0xAA, 0x03, RATE_CODES[rate_hz], 0x00]),
                bytes([0xFF, 0xAA, 0x04, BAUD_CODES[baud], 0x00]), b"\xff\xaa\x00\x00\x00"]
        for c in cmds:
            self.ser.write(c)
            self.ser.flush()
            time.sleep(0.2)
        self._stop = True
        self.thread.join(timeout=1)
        self.ser.close()
        import serial
        self.ser = serial.Serial(self.port, baud, timeout=0.05)
        self.baud = baud
        self._stop = False
        self.thread = threading.Thread(target=self._reader, daemon=True, name="imu")
        self.thread.start()

    def close(self):
        self._stop = True
        try:
            self.thread.join(timeout=1)
            self.ser.close()
        except Exception:                                   # noqa: BLE001
            pass


class FakeIMU(IMUBase):
    """Tests: set .acc / .gyro / .angle; sample() sees them as fresh."""

    kind = "fake"

    def __init__(self, zero_file=None):
        super().__init__(zero_file)
        self.set(acc=(0.0, 0.0, 1.0))

    def set(self, acc=None, gyro=None, angle=None, stale: bool = False):
        with self._lock:
            if acc is not None:
                self._raw["acc"] = tuple(acc)
            if gyro is not None:
                self._raw["gyro"] = tuple(gyro)
            if angle is not None:
                self._raw["angle"] = tuple(angle)
            self._raw["t"] = time.monotonic() - (10.0 if stale else 0.0)
            self._raw["rate_hz"] = 200.0

    def set_lean(self, lean_x_deg: float, lean_y_deg: float):
        """Gravity direction for a body leaning forward by lean_x and left by lean_y (small-angle composition)."""
        ax = -math.sin(math.radians(lean_x_deg))
        ay = -math.sin(math.radians(lean_y_deg))
        az = math.sqrt(max(0.0, 1.0 - ax * ax - ay * ay))
        self.set(acc=(ax, ay, az), angle=(-lean_y_deg, lean_x_deg, self._raw.get("angle", (0, 0, 0))[2]))


class SimIMU(IMUBase):
    """MuJoCo: the gravity direction in the root body frame + the root's angular rate, sampled every control tick."""

    kind = "sim"

    def __init__(self, backend, zero_file=None):
        super().__init__(zero_file)
        self.bk = backend

    def sample(self, raw: bool = False) -> dict:
        d = self.bk.d
        w, x, y, z = d.qpos[3:7]
        # third row of R^T = world up expressed in the body frame
        up = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
        gyro = tuple(math.degrees(v) for v in d.qvel[3:6])    # body-frame angular rate (MuJoCo free joint: qvel[3:6] in the body frame)
        lx, ly = lean_from_acc(up)
        with self._lock:                                      # "module" angles in the WitMotion convention (pitch = lean_x, roll = -lean_y)
            self._raw = dict(acc=up, gyro=gyro, angle=(-ly, lx, self.bk._yaw_wrapped()), t=time.monotonic(), rate_hz=None)
        return super().sample(raw)


AUTO_PORTS = ("/dev/ttyS1", "/dev/serial0")


BNO08X_BUS = 1


# 11-30 robot No. 3 (RDK X5): the 40-pin header I2C (pins 3/5) is /dev/i2c-5 there (module found at 0x4B on i2c-5);
# the Raspberry Pi 3 (robot No. 2) has it as i2c-1.  Tried in this order; the first that answers is used.
BNO08X_BUSES = (BNO08X_BUS, 5)


def _bno08x_buses() -> list[int]:
    return [b for b in BNO08X_BUSES if Path(f"/dev/i2c-{b}").exists()]


def _open_bno08x(zero_file, log):
    from .bno08x import BNO08xIMU
    buses = _bno08x_buses()
    if not buses:
        raise RuntimeError(f"no I2C bus of {BNO08X_BUSES} on this board")
    errs = []
    for b in buses:
        try:
            imu = BNO08xIMU(b, zero_file=zero_file)
        except Exception as e:                              # noqa: BLE001 - try the next bus, report all
            errs.append(f"i2c-{b}: {e}")
            continue
        log(f"imu    BNO08x {imu.port}, zero {imu.zero_at or 'not recorded'}")
        return imu
    raise RuntimeError("; ".join(errs))


def open_imu(spec: str | None, cfg_dir: str | Path, backend=None, log=print):
    """spec: None/'auto' -> the first of AUTO_PORTS that exists, if it answers, else a BNO08x on I2C-1 (Pi) / I2C-5 (RDK X5), else no IMU;
    'bno08x' / 'i2c' -> the BNO08x (error if silent); 'none' -> no IMU; a path -> that WitMotion port (error if silent).
    A SimBackend gets the simulated IMU."""
    zero_file = Path(cfg_dir) / "imu.json"
    if backend is not None and backend.kind == "sim":
        return SimIMU(backend, zero_file)
    if spec == "none" or (backend is not None and backend.kind != "servo"):
        return None
    if spec in ("bno08x", "i2c"):
        return _open_bno08x(zero_file, log)
    if spec in (None, "auto"):
        # RDK X5 (robot No. 1): /dev/ttyS1; Raspberry Pi 3 (robot No. 2, 11-18): /dev/serial0 -> ttyAMA0 (Bluetooth off)
        port = next((p for p in AUTO_PORTS if Path(p).exists()), AUTO_PORTS[0])
    else:
        port = spec
    try:
        imu = WitMotionIMU(port, zero_file=zero_file)
    except Exception as e:                                  # noqa: BLE001
        if spec in (None, "auto"):
            # robot No. 2 (11-19): BNO08x on I2C-1 (pins 3/5) instead of the WitMotion UART module
            if _bno08x_buses():
                try:
                    return _open_bno08x(zero_file, log)
                except Exception as e2:                     # noqa: BLE001
                    log(f"imu    none ({port}: {e}; BNO08x: {e2})")
                    return None
            log(f"imu    none ({port}: {e})")
            return None
        raise
    if imu.baud != SETUP_BAUD:
        # 11-05: the module came up at its factory 9600 baud / 10 Hz again after a power cut although setup() had
        # been saved - so the output rate is set on every start (takes ~1 s; harmless when already set)
        try:
            imu.setup(SETUP_RATE_HZ, SETUP_BAUD)
            log(f"imu    {port}: set to {SETUP_RATE_HZ} Hz @ {SETUP_BAUD} baud")
        except Exception as e:                              # noqa: BLE001
            log(f"imu    {port}: setup failed ({e}); staying at {imu.baud} baud")
    log(f"imu    {port} @ {imu.baud} baud, zero {imu.zero_at or 'not recorded'}")
    return imu


def retry_loop(ctl, spec, cfg_dir, backend, stop: dict, interval_s: float = 5.0, opener=None):
    """Background thread body: an IMU wired up after the service started is picked up without a restart.
    Explicit arguments on purpose (11-05: a closure over a later-defined variable crashed the thread on the robot)."""
    opener = opener or open_imu
    while ctl.imu is None and not stop.get("flag"):
        time.sleep(interval_s)
        if ctl.imu is not None or stop.get("flag"):
            break
        try:
            found = opener(spec, cfg_dir, backend, log=lambda m: None)
        except Exception as e:                              # noqa: BLE001  (an explicit --imu path that stays silent)
            ctl.log.event(f"imu retry: {e}")
            found = None
        if found is not None:
            ctl.imu = found
            ctl.log.event(f"imu found on {found.port} @ {found.baud} baud, zero {found.zero_at or 'not recorded'}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default="/dev/ttyS1")
    ap.add_argument("--baud", type=int, default=None)
    ap.add_argument("--setup", type=int, default=None, metavar="HZ", help="set this output rate + 115200 baud, save")
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args(argv)
    imu = WitMotionIMU(a.port, a.baud)
    print(f"{a.port}: frames at {imu.baud} baud")
    if a.setup:
        imu.setup(a.setup, 115200)
        print(f"setup sent: {a.setup} Hz, 115200 baud")
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        time.sleep(0.5)
        s = imu.sample(raw=True)
        print(f"ok={s['ok']} rate={s['rate_hz']} Hz  lean fwd {s['lean_x']:+6.1f}  left {s['lean_y']:+6.1f}  |  module roll {s['roll']:+7.1f} "
              f"pitch {s['pitch']:+7.1f} yaw {s['yaw']:+7.1f}  gyro {s['gx']:+6.1f} {s['gy']:+6.1f} {s['gz']:+6.1f}  temp {s['temp']}")
    imu.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
