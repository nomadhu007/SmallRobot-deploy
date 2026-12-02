"""CEVA / Hillcrest BNO08x (BNO080 / BNO085 / BNO086) 9-axis IMU over I2C (SHTP protocol) - robot No. 2 (11-18).

The module the user bought was listed as a "BNO055" (board print GY-BNO055 HW-921) but answers only at I2C 0x4B with
SHTP headers and SH-2 product-ID responses (main firmware 2.6, part 10003676, 11-19), i.e. it is a BNO08x-family chip;
0x28 / 0x29 (BNO055) do not answer.  11-19: ~180 Hz game RV, 0 I2C errors at 400 kHz, data age < 10 ms.  Wiring on the Raspberry Pi 3: VIN -> pin 1 (3.3 V), GND -> pin 6, SDA -> pin 3,
SCL -> pin 5 (I2C-1); config.txt: dtparam=i2c_arm=on.

What is read (no magnetometer: the servo motors' fields would disturb it):
  0x08 game rotation vector (accelerometer + gyroscope fusion, quaternion Q14)  -> the up vector -> lean_x / lean_y
  0x02 calibrated gyroscope (rad/s Q9)                                           -> gx, gy, gz (deg/s)
The lean is computed from the gravity direction exactly like SimIMU / WitMotionIMU (lean_from_acc on the up vector),
so it does not depend on the chip's Euler conventions; "acc" is that up vector in g (the controller's zero / mounting
checks read it).

SHTP over I2C: every transfer starts with a 4-byte header (length LSB, length MSB | continuation bit 15, channel,
sequence).  A read returns the header again followed by the payload.  Channel 2 = control (Set Feature 0xFD),
channel 3 = input reports, each packet starting with a 0xFB timestamp base.

    python -m minihumanoid.bno08x [--bus 1] [--addr 0x4b] [--seconds 10]   stream + rate + I2C error count
"""
from __future__ import annotations

try:
    import fcntl                                        # Linux only; parsing is testable anywhere
except ImportError:                                     # pragma: no cover
    fcntl = None
import math
import os
import struct
import sys
import threading
import time

from .imu import IMUBase, lean_from_acc

I2C_SLAVE = 0x0703
ADDRS = (0x4B, 0x4A)
CH_COMMAND, CH_EXEC, CH_CONTROL, CH_REPORTS = 0, 1, 2, 3
SET_FEATURE = 0xFD
GAME_RV, GYRO_CAL = 0x08, 0x02
# report lengths on channel 3 (SH-2 reference manual); anything unknown ends the packet
REPORT_LEN = {0x01: 10, 0x02: 10, 0x03: 16, 0x04: 10, 0x05: 14, 0x06: 10, 0x07: 16, 0x08: 12, 0x09: 14,
              0x0A: 16, 0x0F: 16, 0x14: 16, 0x2A: 14, 0xFA: 5, 0xFB: 5}
RATE_HZ = 200


def set_feature(report_id: int, interval_us: int) -> bytes:
    return struct.pack("<BBBHIII", SET_FEATURE, report_id, 0, 0, interval_us, 0, 0)


def quat_up(i: float, j: float, k: float, r: float) -> tuple[float, float, float]:
    """World +Z (up) expressed in the sensor frame = third row of R(q) (sensor -> world)."""
    return (2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j))


def quat_yaw_deg(i: float, j: float, k: float, r: float) -> float:
    return math.degrees(math.atan2(2 * (r * k + i * j), 1 - 2 * (j * j + k * k)))


def mount_apply(mount, v):
    """11-30: sensor-frame vector -> robot frame.  mount = 3x3 signed permutation, row k = robot axis k in sensor axes
    (config/imu.json "mount"); None = the module is mounted x forward, y left, z up."""
    if mount is None:
        return tuple(v)
    return tuple(sum(mount[r][c] * v[c] for c in range(3)) for r in range(3))


def parse_reports(payload: bytes, out: dict, mount=None) -> int:
    """Input-report payload (after the 4-byte SHTP header) -> out; returns the number of sensor reports used.
    mount (see mount_apply): gyro and the up vector are turned into the robot frame before anything uses them."""
    n, p = 0, 0
    while p < len(payload):
        rid = payload[p]
        L = REPORT_LEN.get(rid)
        if L is None or p + L > len(payload):
            break
        rep = payload[p:p + L]
        if rid == GYRO_CAL:
            x, y, z = struct.unpack_from("<hhh", rep, 4)
            s = 180.0 / math.pi / 512.0                          # Q9 rad/s -> deg/s
            out["gyro"] = mount_apply(mount, (x * s, y * s, z * s))
            n += 1
        elif rid == GAME_RV:
            i, j, k, r = (v / 16384.0 for v in struct.unpack_from("<hhhh", rep, 4))   # Q14
            up = mount_apply(mount, quat_up(i, j, k, r))
            out["acc"] = up                                     # "specific force" at rest = +1 g up
            lx, ly = lean_from_acc(up)
            yaw = quat_yaw_deg(i, j, k, r) * (-1.0 if mount is not None and mount[2][2] < 0 else 1.0)   # upside down: yaw turns the other way
            out["angle"] = (-ly, lx, yaw)                       # WitMotion convention: pitch = lean_x, roll = -lean_y
            out["n_angle"] = out.get("n_angle", 0) + 1
            n += 1
        p += L
    return n


class BNO08xIMU(IMUBase):
    kind = "bno08x"

    def __init__(self, bus: int = 1, addr: int | None = None, zero_file=None, rate_hz: int = RATE_HZ, timeout_s: float = 1.5):
        super().__init__(zero_file)
        self.bus = bus
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        self.addr = addr if addr is not None else self._find()
        fcntl.ioctl(self.fd, I2C_SLAVE, self.addr)
        self.port, self.baud = f"i2c-{bus}@0x{self.addr:02x}", None
        self.seq = [0] * 6
        self.errors = 0
        self.packets = 0
        self._io = threading.Lock()
        self.soft_resets = 0
        out = self._start(rate_hz, timeout_s)
        if "angle" not in out:
            # 11-18 the chip answered every control request but never streamed (even after a power cycle); 11-19 after a
            # night off it streamed at once.  Cause unknown, so one SH-2 soft reset (exec channel, command 1) is tried and
            # counted - the event log shows it, and a module that still stays silent is reported, not used.
            self._write(CH_EXEC, bytes([1]))
            self.soft_resets += 1
            time.sleep(0.3)
            out = self._start(rate_hz, timeout_s)
        if "angle" not in out:
            os.close(self.fd)
            raise RuntimeError(f"BNO08x at {self.port}: no rotation-vector reports within {timeout_s} s (also after a soft reset)")
        self._raw = dict(out, t=time.monotonic())
        self._stop = False
        self._rate_n, self._rate_t = 0, time.monotonic()
        self.thread = threading.Thread(target=self._reader, daemon=True, name="imu")
        self.thread.start()

    def _start(self, rate_hz: int, timeout_s: float) -> dict:
        self._drain(0.3)
        for rid in (GAME_RV, GYRO_CAL):
            self._write(CH_CONTROL, set_feature(rid, int(1e6 / rate_hz)))
        out: dict = {}
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s and "angle" not in out:
            self._poll(out)
        return out

    def _find(self) -> int:
        for a in ADDRS:
            try:
                fcntl.ioctl(self.fd, I2C_SLAVE, a)
                os.read(self.fd, 4)
                return a
            except OSError:
                continue
        os.close(self.fd)
        raise RuntimeError(f"no BNO08x at {[hex(a) for a in ADDRS]} on /dev/i2c-{self.bus} (wiring? dtparam=i2c_arm=on?)")

    def _write(self, ch: int, payload: bytes):
        L = len(payload) + 4
        pkt = struct.pack("<HBB", L, ch, self.seq[ch]) + payload
        self.seq[ch] = (self.seq[ch] + 1) & 0xFF
        with self._io:
            os.write(self.fd, pkt)

    def _read_packet(self) -> tuple[int, bytes] | None:
        with self._io:
            h = os.read(self.fd, 4)
            L = (h[0] | (h[1] << 8)) & 0x7FFF
            if L <= 4:
                return None
            data = os.read(self.fd, L)                      # the chip resends the header, then the payload
        return data[2], data[4:]

    def _poll(self, out: dict) -> int:
        try:
            pk = self._read_packet()
        except OSError:
            self.errors += 1
            time.sleep(0.002)
            return 0
        if pk is None:
            time.sleep(0.001)
            return 0
        ch, payload = pk
        self.packets += 1
        if ch == CH_REPORTS:
            n = parse_reports(payload, out, getattr(self, "mount", None))
            if n:
                out["t"] = time.monotonic()
            return n
        return 0

    def _drain(self, seconds: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                if self._read_packet() is None:
                    time.sleep(0.005)
            except OSError:
                self.errors += 1
                time.sleep(0.005)

    def _reader(self):
        out = dict(self._raw)
        while not self._stop:
            if self._poll(out):
                now = time.monotonic()
                if now - self._rate_t >= 1.0:
                    out["rate_hz"] = round((out.get("n_angle", 0) - self._rate_n) / (now - self._rate_t), 1)
                    out["i2c_errors"] = self.errors
                    self._rate_n, self._rate_t = out.get("n_angle", 0), now
                with self._lock:
                    self._raw = dict(out)

    def close(self):
        self._stop = True
        try:
            self.thread.join(timeout=1)
        except Exception:                                   # noqa: BLE001
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", type=int, default=1)
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args(argv)
    imu = BNO08xIMU(a.bus, a.addr)
    print(f"BNO08x at {imu.port}  soft resets {imu.soft_resets}")
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.seconds:
            s = imu.sample(raw=True)
            print(f"lean x {s['lean_x']:+6.2f}  y {s['lean_y']:+6.2f}  yaw {s['yaw']:+7.2f}  gyro {s['gx']:+7.1f} {s['gy']:+7.1f} {s['gz']:+7.1f}"
                  f"  rate {s['rate_hz']} Hz  age {s['age_s']} s  i2c errors {imu.errors}  packets {imu.packets}", flush=True)
            time.sleep(0.5)
    finally:
        imu.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
