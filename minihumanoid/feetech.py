"""Feetech STS/SMS bus servo driver (STS3215 and friends), protocol 0, pyserial only.

Packet: FF FF ID LEN INST PARAM... CHK, CHK = ~(ID+LEN+INST+PARAM) & 0xFF.  Status: FF FF ID LEN ERR PARAM... CHK.

Design rules learnt on LeLamp / X1 (see memory feetech-sts3215-voltage-limit, x1-servo-gotchas, lelamp-goal-zero-fling):
- never trust the return code of an EEPROM write: read back (several times) and compare
- clear the *input* buffer before every read (``reset_input_buffer``, never ``flush``/tcdrain which can block forever)
- do not use ping to detect servos: read Model_Number (reg 3); comm success = present, and it returns the error byte
- torque on only after Goal_Position has been written to the present position and read back
- sync write is unacknowledged: re-read positions regularly to detect a servo that dropped off the bus
"""
from __future__ import annotations

import threading
import time

try:
    import serial
except ImportError:  # pragma: no cover
    serial = None

BROADCAST = 0xFE
INST_PING, INST_READ, INST_WRITE, INST_REG_WRITE, INST_ACTION, INST_RESET = 1, 2, 3, 4, 5, 10
INST_SYNC_READ, INST_SYNC_WRITE = 0x82, 0x83

# register map (STS3215)
REG_MODEL = 3             # 2 bytes, 777 for STS3215 (12 V and 7.4 V versions alike)
REG_ID = 5
REG_BAUD = 6
REG_MIN_ANGLE = 9         # 2
REG_MAX_ANGLE = 11        # 2
REG_MAX_TEMP = 13
REG_MAX_VOLT = 14         # 0.1 V
REG_MIN_VOLT = 15         # 0.1 V
REG_MAX_TORQUE = 16       # 2, 0..1000
REG_UNLOAD_COND = 19
REG_LED_COND = 20
REG_P_GAIN = 21           # position loop P (factory 32), EEPROM
REG_D_GAIN = 22           # D (factory 32)
REG_I_GAIN = 23           # I (factory 0)
REG_PROTECT_CURRENT = 28  # 2, 6.5 mA
REG_OFS = 31              # 2, position offset
REG_MODE = 33             # 0 position, 1 wheel, 2 pwm, 3 step
REG_PROTECT_TORQUE = 34   # % of max torque after overload protection
REG_PROTECT_TIME = 35     # 10 ms units
REG_OVERLOAD_TORQUE = 36  # %
REG_TORQUE_ENABLE = 40
REG_ACC = 41              # 100 step/s^2 units
REG_GOAL_POS = 42         # 2
REG_GOAL_TIME = 44        # 2
REG_GOAL_SPEED = 46       # 2, step/s
REG_TORQUE_LIMIT = 48     # 2, 0..1000
REG_LOCK = 55
REG_PRESENT_POS = 56      # 2
REG_PRESENT_SPEED = 58    # 2 (bit 15 = sign)
REG_PRESENT_LOAD = 60     # 2 (bit 10 = sign), 0.1 %
REG_PRESENT_VOLT = 62     # 0.1 V
REG_PRESENT_TEMP = 63     # degC
REG_ASYNC_FLAG = 64
REG_STATUS = 65           # error bits
REG_MOVING = 66
REG_PRESENT_CURRENT = 69  # 2, 6.5 mA
# 11-26 motion-profile registers this code has never read or written (addresses from lerobot's STS/SMS table, not checked
# against the Feetech manual).  REG_ACC 0 / 254 and P 32 / 64 made no difference to the 10 deg step on 11-06 and the
# loaded joints top out near 10 rad/s2 in every real walking log -> something else caps the acceleration; lerobot
# writes REG_MAX_ACC = 254 "to speed up acceleration and deceleration"
REG_START_FORCE = 24      # 2
REG_CW_DEAD = 26
REG_CCW_DEAD = 27
REG_MOTION_BLOCK = 80     # 80..87 (read one register at a time: the block read is not answered)
REG_MAX_SPEED_LIMIT = 84
REG_MAX_ACC = 85          # EEPROM, 100 step/s^2 units like REG_ACC
REG_ACC_MULT = 87

STATUS_BITS = {0: "voltage", 1: "sensor", 2: "temperature", 3: "current", 4: "angle", 5: "overload"}
TICKS = 4096


class BusError(RuntimeError):
    pass


def _lo(v):
    return v & 0xFF


def _hi(v):
    return (v >> 8) & 0xFF


def _s15(v):
    """STS signed 16-bit: bit 15 is the sign (magnitude in bits 0..14)."""
    return -(v & 0x7FFF) if v & 0x8000 else v


def _s10(v):
    return -(v & 0x3FF) if v & 0x400 else v & 0x3FF


class FeetechBus:
    """One serial bus.  All public calls are thread-safe (one lock per bus)."""

    def __init__(self, port: str, baud: int = 1_000_000, timeout_s: float = 0.02, retries: int = 2):
        if serial is None:
            raise ImportError("pyserial is required: pip install pyserial")
        self.port_name = port
        self.baud = baud
        self.ser = serial.Serial(port, baudrate=baud, bytesize=8, parity="N", stopbits=1, timeout=timeout_s)
        self.timeout_s = timeout_s
        self.retries = retries
        self.lock = threading.RLock()
        self.stats = dict(tx=0, rx_ok=0, rx_timeout=0, rx_bad=0, io_error=0, reopen=0)
        self._last_reopen = 0.0

    def _io_failed(self, e: Exception) -> BusError:
        """The adapter dropped off USB (11-01: hub disabled the port 'EMI?', CH343 came back as ttyACM1 while we held the
        dead fd -> errno 5 on every call).  Close and reopen by name (the udev symlink follows the new node), at most
        twice a second; every call meanwhile fails fast with a BusError instead of hanging the control loop."""
        self.stats["io_error"] += 1
        now = time.monotonic()
        if now - self._last_reopen >= 0.5:
            self._last_reopen = now
            try:
                self.ser.close()
            except Exception:
                pass
            try:
                self.ser = serial.Serial(self.port_name, baudrate=self.baud, bytesize=8, parity="N", stopbits=1, timeout=self.timeout_s)
                self.stats["reopen"] += 1
                return BusError(f"serial I/O error ({e}); port reopened")
            except Exception as e2:
                return BusError(f"serial I/O error ({e}); reopen failed: {e2}")
        return BusError(f"serial I/O error ({e})")

    def close(self):
        with self.lock:
            try:
                self.ser.close()
            except Exception:
                pass

    # ---------------------------------------------------------------- packets
    @staticmethod
    def _packet(sid: int, inst: int, params: list[int]) -> bytes:
        body = [sid, len(params) + 2, inst] + list(params)
        chk = (~sum(body)) & 0xFF
        return bytes([0xFF, 0xFF] + body + [chk])

    def _tx(self, pkt: bytes):
        try:
            self.ser.reset_input_buffer()
            self.ser.write(pkt)
        except (OSError, serial.SerialException) as e:
            raise self._io_failed(e)
        self.stats["tx"] += 1

    def _rx(self, expect_id: int | None, n_params: int) -> tuple[int, list[int]]:
        """Read one status packet; returns (error byte, params).  Raises BusError on timeout / corruption."""
        want = 6 + n_params
        deadline = time.monotonic() + self.timeout_s
        buf = b""
        while len(buf) < want and time.monotonic() < deadline:
            try:
                chunk = self.ser.read(want - len(buf))
            except (OSError, serial.SerialException) as e:
                raise self._io_failed(e)
            if chunk:
                buf += chunk
                # resync on the 0xFF 0xFF header in case of leading garbage
                i = buf.find(b"\xff\xff")
                if i > 0:
                    buf = buf[i:]
        if len(buf) < want:
            self.stats["rx_timeout"] += 1
            raise BusError(f"timeout (got {len(buf)}/{want} bytes)")
        sid, ln, err = buf[2], buf[3], buf[4]
        params = list(buf[5:5 + n_params])
        chk = (~(sid + ln + err + sum(params))) & 0xFF
        if ln != n_params + 2 or chk != buf[5 + n_params] or (expect_id is not None and sid != expect_id):
            self.stats["rx_bad"] += 1
            raise BusError(f"bad status packet {buf.hex()}")
        self.stats["rx_ok"] += 1
        return err, params

    def _ser_read(self, n: int) -> bytes:
        try:
            return self.ser.read(n)
        except (OSError, serial.SerialException) as e:
            raise self._io_failed(e)

    def _txrx(self, sid: int, inst: int, params: list[int], n_params: int) -> tuple[int, list[int]]:
        last = None
        for _ in range(self.retries + 1):
            with self.lock:
                self._tx(self._packet(sid, inst, params))
                try:
                    return self._rx(sid, n_params)
                except BusError as e:
                    last = e
        raise last

    # ---------------------------------------------------------------- basic register access
    def read(self, sid: int, reg: int, n: int) -> tuple[int, list[int]]:
        return self._txrx(sid, INST_READ, [reg, n], n)

    def read_u8(self, sid, reg) -> int:
        return self.read(sid, reg, 1)[1][0]

    def read_u16(self, sid, reg) -> int:
        p = self.read(sid, reg, 2)[1]
        return p[0] | (p[1] << 8)

    def write(self, sid: int, reg: int, data: list[int], ack: bool = True) -> int:
        """Write bytes; returns the error byte (0 when ack=False or broadcast)."""
        if sid == BROADCAST or not ack:
            with self.lock:
                self._tx(self._packet(sid, INST_WRITE, [reg] + list(data)))
            return 0
        err, _ = self._txrx(sid, INST_WRITE, [reg] + list(data), 0)
        return err

    def write_u8(self, sid, reg, v, ack=True):
        return self.write(sid, reg, [v & 0xFF], ack)

    def write_u16(self, sid, reg, v, ack=True):
        return self.write(sid, reg, [_lo(v), _hi(v)], ack)

    def stable_read_u8(self, sid, reg, n=3) -> int:
        """EEPROM reads right after a write can return one-off garbage: require n identical consecutive reads."""
        vals = []
        for _ in range(n * 3):
            time.sleep(0.02)
            vals.append(self.read_u8(sid, reg))
            if len(vals) >= n and len(set(vals[-n:])) == 1:
                return vals[-1]
        raise BusError(f"id {sid} reg {reg} unstable: {vals}")

    # ---------------------------------------------------------------- discovery / identity
    def probe(self, sid: int) -> dict | None:
        """Model number + error byte, or None when nobody answers.  Does NOT use ping (see module doc)."""
        try:
            err, p = self.read(sid, REG_MODEL, 2)
        except BusError:
            return None
        return dict(id=sid, model=p[0] | (p[1] << 8), error=err, errors=[n for b, n in STATUS_BITS.items() if err >> b & 1])

    def scan(self, ids=range(1, 254)) -> list[dict]:
        found = []
        old = self.timeout_s
        self.timeout_s = 0.006
        try:
            for i in ids:
                r = self.probe(i)
                if r:
                    found.append(r)
        finally:
            self.timeout_s = old
        return found

    def servo_info(self, sid: int) -> dict:
        err, p = self.read(sid, REG_PRESENT_POS, 11)          # 56..66
        info = dict(id=sid, error=err, errors=[n for b, n in STATUS_BITS.items() if err >> b & 1],
                    pos=p[0] | (p[1] << 8), speed=_s15(p[2] | (p[3] << 8)), load=_s10(p[4] | (p[5] << 8)),
                    voltage=p[6] / 10.0, temp=p[7], status=p[9], moving=p[10])
        info["max_volt"] = self.read_u8(sid, REG_MAX_VOLT) / 10.0
        info["min_volt"] = self.read_u8(sid, REG_MIN_VOLT) / 10.0
        info["torque_enable"] = self.read_u8(sid, REG_TORQUE_ENABLE)
        info["goal"] = self.read_u16(sid, REG_GOAL_POS)
        info["mode"] = self.read_u8(sid, REG_MODE)
        info["max_temp"] = self.read_u8(sid, REG_MAX_TEMP)
        info["overload_pct"] = self.read_u8(sid, REG_OVERLOAD_TORQUE)
        info["protect_time_ms"] = self.read_u8(sid, REG_PROTECT_TIME) * 10
        info["protect_torque_pct"] = self.read_u8(sid, REG_PROTECT_TORQUE)
        # 11-10: never read before - the real knee / ankle load never went above ~53 % although they chased >10 deg errors
        # at only ~0.4 rad/s; a max-torque / torque-limit near 500 would explain it (0..1000 = 0..100 %)
        info["max_torque"] = self.read_u16(sid, REG_MAX_TORQUE)
        info["torque_limit"] = self.read_u16(sid, REG_TORQUE_LIMIT)
        info["protect_current_ma"] = round(self.read_u16(sid, REG_PROTECT_CURRENT) * 6.5)
        info["p_gain"], info["d_gain"], info["i_gain"] = (self.read_u8(sid, r) for r in (REG_P_GAIN, REG_D_GAIN, REG_I_GAIN))
        return info

    def motion_regs(self, sid: int) -> dict:
        """READ ONLY: the registers that could cap how fast the servo accelerates (see REG_MAX_ACC above)."""
        # 11-26 on the robot the 8-byte block read of 80..87 got no answer from any of the 18 servos (54 timeouts = 18 x 3
        # tries); 84 and 85 answer when read singly, 87 does not: None = not read
        b = [None] * 8
        for reg in (REG_MAX_SPEED_LIMIT, REG_MAX_ACC):      # 87 never answered on robot No. 2 (54 timeouts delayed the start by ~3 s)
            try:
                b[reg - REG_MOTION_BLOCK] = self.read_u8(sid, reg)
            except (BusError, IndexError):
                pass
        return dict(id=sid, max_acc=b[REG_MAX_ACC - REG_MOTION_BLOCK], acc_mult=b[REG_ACC_MULT - REG_MOTION_BLOCK],
                    max_speed_limit=b[REG_MAX_SPEED_LIMIT - REG_MOTION_BLOCK], block80_87=list(b), acc=self.read_u8(sid, REG_ACC),
                    start_force=self.read_u16(sid, REG_START_FORCE), dead_cw=self.read_u8(sid, REG_CW_DEAD),
                    dead_ccw=self.read_u8(sid, REG_CCW_DEAD),
                    p_d_i=[self.read_u8(sid, r) for r in (REG_P_GAIN, REG_D_GAIN, REG_I_GAIN)])

    # ---------------------------------------------------------------- EEPROM (id, limits)
    def write_eeprom_verified(self, sid: int, reg: int, value: int, width: int = 1) -> None:
        """Unlock -> write -> read back (stable) -> lock.  Lock is restored in finally."""
        with self.lock:
            self.write_u8(sid, REG_LOCK, 0)
            try:
                time.sleep(0.02)
                try:
                    if width == 1:
                        self.write_u8(sid, reg, value)
                    else:
                        self.write_u16(sid, reg, value)
                except BusError:
                    pass                                       # EEPROM writes often answer late or not at all
                time.sleep(0.05)
                got = self.stable_read_u8(sid, reg) if width == 1 else self._stable_u16(sid, reg)
                if got != value:
                    raise BusError(f"id {sid} reg {reg}: wrote {value}, read back {got}")
            finally:
                try:
                    self.write_u8(sid, REG_LOCK, 1)
                except BusError:
                    pass

    def _stable_u16(self, sid, reg, n=3):
        vals = []
        for _ in range(n * 3):
            time.sleep(0.02)
            vals.append(self.read_u16(sid, reg))
            if len(vals) >= n and len(set(vals[-n:])) == 1:
                return vals[-1]
        raise BusError(f"id {sid} reg {reg} unstable: {vals}")

    def set_id(self, old: int, new: int) -> None:
        """Change a servo id.  Only one servo with ``old`` may be on the bus.  Verified by probing the new id."""
        with self.lock:
            self.write_u8(old, REG_LOCK, 0)
            time.sleep(0.02)
            try:
                self.write_u8(old, REG_ID, new)
            except BusError:
                pass
            time.sleep(0.1)
            try:
                self.write_u8(new, REG_LOCK, 1)
            except BusError:
                pass
            if self.probe(new) is None:
                raise BusError(f"id change {old}->{new} not confirmed (no answer on {new})")

    def set_voltage_limit(self, sid: int, max_v: float = 13.0, min_v: float | None = None) -> None:
        """Only for the 12 V version!  A 7.4 V version (factory max 8.0 V) must not be raised: that would just
        disable its over-voltage protection while running it at 12 V."""
        self.write_eeprom_verified(sid, REG_MAX_VOLT, int(round(max_v * 10)))
        if min_v is not None:
            self.write_eeprom_verified(sid, REG_MIN_VOLT, int(round(min_v * 10)))

    def set_protection(self, sid: int, max_temp_c: int = 60, overload_pct: int = 80, protect_time_ms: int = 1000,
                       protect_torque_pct: int = 0) -> None:
        """Servo-side (firmware) protection, the layer under the controller: above max_temp_c the servo raises the
        temperature error and unloads; load above overload_pct for protect_time_ms drops its torque to
        protect_torque_pct (0 = free).  Factory: 70 C / 80 % / 2000 ms / 20 %.  EEPROM, verified by read-back."""
        self.write_eeprom_verified(sid, REG_MAX_TEMP, int(max_temp_c))
        self.write_eeprom_verified(sid, REG_OVERLOAD_TORQUE, int(overload_pct))
        self.write_eeprom_verified(sid, REG_PROTECT_TIME, int(round(protect_time_ms / 10)))
        self.write_eeprom_verified(sid, REG_PROTECT_TORQUE, int(protect_torque_pct))

    def read_offset(self, sid: int) -> int:
        """Position offset (reg 31), signed: bit 11 = sign, 11-bit magnitude, added to the raw encoder reading."""
        v = self.read_u16(sid, REG_OFS)
        return -(v & 0x7FF) if v & 0x800 else v & 0x7FF

    @staticmethod
    def encode_offset(v: int) -> int:
        if not -2047 <= v <= 2047:
            raise ValueError(f"offset {v} out of +-2047")
        return (abs(v) & 0x7FF) | (0x800 if v < 0 else 0)

    def center_here(self, sid: int, target: int = 2048, tol: int = 8) -> tuple[int, int]:
        """Change the position offset so that the CURRENT pose reads ``target`` (horn fitted off-centre: the design range
        would otherwise cross 0/4095).  Tries the offset sign both ways, verifies by reading the position, restores the
        old offset on failure.  Returns (old_offset, new_offset)."""
        old = self.read_offset(sid)
        pos = self.read_pos(sid)
        if abs(pos - target) <= tol:
            return old, old
        for delta in (target - pos, pos - target):
            new = (old + delta + 2048) % TICKS - 2048             # 11-24: the offset works modulo one turn (id 15: old 85,
            if not -2047 <= new <= 2047:                          # pos 4077 needed +2114 = -1982; the unwrapped value was refused)
                continue
            self.write_eeprom_verified(sid, REG_OFS, self.encode_offset(new), width=2)
            time.sleep(0.05)
            got = self._stable_u16(sid, REG_PRESENT_POS)
            if abs(got - target) <= tol:
                return old, new
        self.write_eeprom_verified(sid, REG_OFS, self.encode_offset(old), width=2)
        raise BusError(f"id {sid}: could not centre (pos {pos}, offset {old}); offset restored")

    # ---------------------------------------------------------------- motion
    def torque(self, sid: int, on: bool, ack: bool = True) -> None:
        self.write_u8(sid, REG_TORQUE_ENABLE, 1 if on else 0, ack)

    def read_pos(self, sid: int) -> int:
        return self.read_u16(sid, REG_PRESENT_POS)

    def write_goal(self, sid: int, pos: int, speed: int = 0, acc: int = 0) -> None:
        pos = max(0, min(TICKS - 1, int(pos)))
        self.write(sid, REG_ACC, [acc & 0xFF, _lo(pos), _hi(pos), 0, 0, _lo(speed), _hi(speed)])

    def sync_write_goals(self, goals: dict[int, int], speed: int = 0, acc: int = 0) -> None:
        """Unacknowledged broadcast of ACC..GOAL_SPEED (7 bytes) to many servos in one packet."""
        params = [REG_ACC, 7]
        for sid, pos in goals.items():
            pos = max(0, min(TICKS - 1, int(pos)))
            params += [sid, acc & 0xFF, _lo(pos), _hi(pos), 0, 0, _lo(speed), _hi(speed)]
        with self.lock:
            self._tx(self._packet(BROADCAST, INST_SYNC_WRITE, params))

    def sync_read(self, ids: list[int], reg: int = REG_PRESENT_POS, n: int = 11) -> dict[int, list[int]]:
        """Sync read (inst 0x82).  Returns {id: bytes} for the servos that answered; missing ids are absent."""
        out = {}
        with self.lock:
            self._tx(self._packet(BROADCAST, INST_SYNC_READ, [reg, n] + list(ids)))
            deadline = time.monotonic() + self.timeout_s + 0.002 * len(ids)
            want = (6 + n) * len(ids)
            buf = b""
            while len(buf) < want and time.monotonic() < deadline:
                chunk = self._ser_read(want - len(buf))
                if chunk:
                    buf += chunk
        i = 0
        while True:
            i = buf.find(b"\xff\xff", i)
            if i < 0 or i + 6 + n > len(buf):
                break
            sid, ln, err = buf[i + 2], buf[i + 3], buf[i + 4]
            params = list(buf[i + 5:i + 5 + n])
            chk = (~(sid + ln + err + sum(params))) & 0xFF
            if ln == n + 2 and chk == buf[i + 5 + n] and sid in ids:
                out[sid] = [err] + params
                i += 6 + n
            else:
                i += 2
        return out

    def read_states(self, ids: list[int]) -> dict[int, dict]:
        """Present pos/speed/load/voltage/temp/status for each id (sync read, falls back to single reads)."""
        raw = self.sync_read(ids)
        for sid in ids:
            if sid not in raw:
                try:
                    err, p = self.read(sid, REG_PRESENT_POS, 11)
                    raw[sid] = [err] + p
                except BusError:
                    pass
        out = {}
        for sid, v in raw.items():
            err, p = v[0], v[1:]
            out[sid] = dict(error=err, pos=p[0] | (p[1] << 8), speed=_s15(p[2] | (p[3] << 8)), load=_s10(p[4] | (p[5] << 8)) / 10.0,
                            voltage=p[6] / 10.0, temp=p[7], status=p[9], moving=p[10])
        return out

    def preload_and_enable(self, ids: list[int], tol: int = 20) -> dict[int, int]:
        """The only safe way to switch torque on: read present positions (abort if any read fails), write them as
        goals, read the goals back, then enable.  Returns the positions the servos are now holding."""
        present = {}
        for sid in ids:
            present[sid] = self.read_pos(sid)                  # raises BusError -> abort, never assume 2048
        for sid, pos in present.items():
            self.write_u16(sid, REG_GOAL_POS, pos)
        for sid, pos in present.items():
            goal = self.read_u16(sid, REG_GOAL_POS)
            if abs(goal - pos) > tol:
                raise BusError(f"id {sid}: goal {goal} != present {pos} after preload; torque stays OFF")
        for sid in ids:
            self.torque(sid, True)
        return present


class FakeBus(FeetechBus):
    """In-memory bus for unit tests and for the HTTP server without hardware."""

    def __init__(self, ids=(1, 2, 3, 4, 5, 6, 7, 8), model=777):
        self.lock = threading.RLock()
        self.timeout_s = 0.0
        self.retries = 0
        self.stats = dict(tx=0, rx_ok=0, rx_timeout=0, rx_bad=0)
        self.regs = {i: {REG_MODEL: model, REG_MAX_VOLT: 120, REG_MIN_VOLT: 45, REG_TORQUE_ENABLE: 0, REG_GOAL_POS: 0,
                         REG_PRESENT_POS: 2048, REG_PRESENT_VOLT: 122, REG_PRESENT_TEMP: 35, REG_STATUS: 0, REG_LOCK: 1, REG_MODE: 0, REG_ID: i}
                     for i in ids}
        self.goals_log = []

    def close(self):
        pass

    def _ofs(self, r):
        v = int(r.get(REG_OFS, 0))
        return -(v & 0x7FF) if v & 0x800 else v & 0x7FF

    def _state_bytes(self, r):
        pos = (int(r[REG_PRESENT_POS]) + self._ofs(r)) % TICKS
        ld = int(r.get(REG_PRESENT_LOAD, 0))               # signed, 0.1 % units like the real servo
        lw = (abs(ld) & 0x3FF) | (0x400 if ld < 0 else 0)
        return [_lo(pos), _hi(pos), 0, 0, _lo(lw), _hi(lw), r[REG_PRESENT_VOLT], r[REG_PRESENT_TEMP], 0, r[REG_STATUS], 0]

    def read(self, sid, reg, n):
        r = self.regs.get(sid)
        if r is None:
            raise BusError("timeout")
        if reg == REG_PRESENT_POS and n == 11:
            return r[REG_STATUS], self._state_bytes(r)
        v = r.get(reg, 0)
        if reg == REG_PRESENT_POS:
            v = (int(v) + self._ofs(r)) % TICKS
        return r[REG_STATUS], [_lo(v), _hi(v)][:n] if n <= 2 else [int(r.get(reg + k, 0)) & 0xFF for k in range(n)]

    def write(self, sid, reg, data, ack=True):
        targets = list(self.regs) if sid == BROADCAST else [sid]
        for t in targets:
            r = self.regs.get(t)
            if r is None:
                raise BusError("timeout")
            if reg == REG_ACC and len(data) == 7:
                r[REG_GOAL_POS] = data[1] | (data[2] << 8)
                if r[REG_TORQUE_ENABLE]:
                    r[REG_PRESENT_POS] = (r[REG_GOAL_POS] - self._ofs(r)) % TICKS   # goal is in the offset frame, like reads
            elif len(data) == 2:
                r[reg] = data[0] | (data[1] << 8)
                if reg == REG_GOAL_POS and r[REG_TORQUE_ENABLE]:
                    r[REG_PRESENT_POS] = (r[reg] - self._ofs(r)) % TICKS
            else:
                r[reg] = data[0]
                if reg == REG_ID:
                    self.regs[data[0]] = self.regs.pop(t)
        return 0

    def sync_write_goals(self, goals, speed=0, acc=0):
        self.goals_log.append(dict(goals))
        for sid, pos in goals.items():
            r = self.regs.get(sid)
            if r is not None:
                r[REG_GOAL_POS] = int(pos)
                if r[REG_TORQUE_ENABLE]:
                    r[REG_PRESENT_POS] = (int(pos) - self._ofs(r)) % TICKS

    def sync_read(self, ids, reg=REG_PRESENT_POS, n=11):
        return {i: [self.regs[i][REG_STATUS]] + self._state_bytes(self.regs[i]) for i in ids if i in self.regs}

    def stable_read_u8(self, sid, reg, n=3):
        return self.read_u8(sid, reg)

    def _stable_u16(self, sid, reg, n=3):
        return self.read_u16(sid, reg)
