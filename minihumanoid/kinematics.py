"""Leg kinematics of the RoboForge mini humanoid: hip_roll (X) -> hip_pitch (Y) -> knee (Y) -> ankle_pitch (Y).

Frames follow the MJCF: joint angles are right-handed about the stated axes, so for the pitch chain
(rotation about +Y) a NEGATIVE hip pitch swings the thigh FORWARD (+X), a POSITIVE knee flexes (foot backward)
and a POSITIVE ankle points the toes down.  Home pose: hip -20 deg, knee +40 deg, ankle -20 deg (foot flat).

Planar targets are given in the hip-pitch frame: x forward, z up, (0, 0) on the hip-pitch axis.
"""
from __future__ import annotations

import math


class LegGeometry:
    def __init__(self, geo: dict, side: str):
        g = geo[side]
        self.side = side
        self.sy = 1.0 if side == "L" else -1.0
        self.L1 = float(g["thigh"])                      # hip pitch axis -> knee axis
        self.L2 = float(g["shank"])                      # knee axis -> ankle axis
        self.hip_roll_in_root = tuple(g["hip_roll_in_root"])
        self.hip_pitch_in_hip_roll = tuple(g["hip_pitch_in_hip_roll"])
        self.sole_z = float(g["sole_z"])                 # ankle axis -> sole (negative)
        self.sole_center = tuple(g["sole_center_in_foot"])
        self.sole_half = tuple(g["sole_half_size"])
        # roll axis -> sole distance at home (used for lateral sway estimates)
        self.roll_to_sole = -self.hip_pitch_in_hip_roll[2] + self.L1 * math.cos(math.radians(20)) + self.L2 * math.cos(math.radians(20)) - self.sole_z

    @property
    def reach(self) -> float:
        return self.L1 + self.L2


def fk_planar(hip: float, knee: float, L1: float, L2: float) -> tuple[float, float]:
    """Ankle axis position (x, z) in the hip-pitch frame."""
    a1 = hip
    a2 = hip + knee
    return (-L1 * math.sin(a1) - L2 * math.sin(a2), -L1 * math.cos(a1) - L2 * math.cos(a2))


def ik_planar(x: float, z: float, L1: float, L2: float, margin: float = 0.002) -> tuple[float, float]:
    """(hip_pitch, knee) that puts the ankle axis at (x, z); knee >= 0.  Targets beyond reach are pulled inside."""
    d = math.hypot(x, z)
    dmax = L1 + L2 - margin
    dmin = abs(L1 - L2) + margin
    if d > dmax or d < dmin:
        k = max(dmin, min(dmax, d)) / max(d, 1e-9)
        x, z, d = x * k, z * k, max(dmin, min(dmax, d))
    c = (L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2)
    knee = math.pi - math.acos(max(-1.0, min(1.0, c)))
    phi = math.atan2(-x, -z)                                     # direction of the hip->ankle vector, 0 = straight down
    beta = math.atan2(L2 * math.sin(knee), L1 + L2 * math.cos(knee))
    hip = phi - beta
    return hip, knee


def leg_joints(geo: LegGeometry, x: float, z: float, roll: float = 0.0, foot_pitch: float = 0.0, margin: float = 0.002) -> dict[str, float]:
    """Joint targets for the ankle axis at (x, z) in the hip-pitch frame with the sole parallel to the torso
    (plus ``foot_pitch``: positive = toes down) and the given hip roll."""
    hip, knee = ik_planar(x, z, geo.L1, geo.L2, margin=margin)
    s = geo.side
    return {f"{s}_hip_roll": roll, f"{s}_hip_pitch": hip, f"{s}_knee": knee, f"{s}_ankle_pitch": -(hip + knee) + foot_pitch}


def home_ankle_xz(geo: LegGeometry, home: dict[str, float]) -> tuple[float, float]:
    s = geo.side
    return fk_planar(home[f"{s}_hip_pitch"], home[f"{s}_knee"], geo.L1, geo.L2)


# ==================================================================== 6-DoF legs (11-01 design: + hip yaw, + ankle roll)
# chain (MJCF): root -> hip_yaw (Z) -> hip_roll (X) -> hip_pitch (Y) -> knee (Y) -> ankle_pitch (Y) -> ankle_roll (X) -> foot
# The ankle-roll axis sits 60 mm under the ankle-pitch axis (it is its own servo in the ankle bracket), 25 mm above
# the sole.  Foot targets are the ORIGIN OF THE FOOT FRAME (a point on the ankle-roll axis) in the root frame.
#
# Closed form, exact: with the foot orientation built as Rz(yaw) Rx(r) Ry(pitch) Rx(roll - r) (r = hip roll), the
# y-coordinate of the target in the roll frame is a constant of the leg (hip_pitch_in_hip_roll.y + ankle_roll_in_ankle.y),
# which gives r; the rest is the planar two-link problem.  pitch / roll are the foot's pitch / roll relative to the
# torso (0 / 0 = sole parallel to the torso), so for r = 0 or pitch = 0 the orientation is exactly Rz Ry Rx.


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _mv(R, v):
    return tuple(R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2] for i in range(3))


def _mm(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def has_six_dof_legs(geo: dict) -> bool:
    return all(k in geo.get(s, {}) for s in "LR" for k in ("hip_yaw_in_root", "hip_roll_in_hip_yaw", "ankle_roll_in_ankle"))


class Leg6:
    """One 6-DoF leg.  fk(q) -> (foot origin in root, foot rotation); ik(p, yaw, pitch, roll) -> joint dict."""

    JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")

    def __init__(self, geo: dict, side: str):
        g = geo[side]
        self.side = side
        self.sy = 1.0 if side == "L" else -1.0
        self.Y0 = tuple(g["hip_yaw_in_root"])
        self.R0 = tuple(g["hip_roll_in_hip_yaw"])
        self.P0 = tuple(g["hip_pitch_in_hip_roll"])
        self.L1 = float(g["thigh"])
        self.L2 = float(g["shank"])
        self.A0 = tuple(g["ankle_roll_in_ankle"])
        self.sole_center = tuple(g["sole_center_in_foot"])
        self.sole_half = tuple(g["sole_half_size"])
        self.sole_z = float(g["sole_z"])                  # foot origin (roll axis) -> sole, negative
        self.names = tuple(f"{side}_{j}" for j in self.JOINTS)

    @property
    def reach(self) -> float:
        return self.L1 + self.L2

    def fk(self, q: dict) -> tuple[tuple, tuple]:
        s = self.side
        R = _rz(q.get(f"{s}_hip_yaw", 0.0))
        p = self.Y0
        p = _add(p, _mv(R, self.R0))
        R = _mm(R, _rx(q.get(f"{s}_hip_roll", 0.0)))
        p = _add(p, _mv(R, self.P0))
        R = _mm(R, _ry(q[f"{s}_hip_pitch"]))
        p = _add(p, _mv(R, (0.0, 0.0, -self.L1)))
        R = _mm(R, _ry(q[f"{s}_knee"]))
        p = _add(p, _mv(R, (0.0, 0.0, -self.L2)))
        R = _mm(R, _ry(q[f"{s}_ankle_pitch"]))
        p = _add(p, _mv(R, self.A0))
        R = _mm(R, _rx(q.get(f"{s}_ankle_roll", 0.0)))
        return p, R

    def cart(self, q: dict) -> tuple[float, ...]:
        """(x, y, z, yaw, pitch, roll) of the foot for a joint pose: the exact inverse of ik()."""
        s = self.side
        p, _ = self.fk(q)
        return (p[0], p[1], p[2], q.get(f"{s}_hip_yaw", 0.0), q[f"{s}_hip_pitch"] + q[f"{s}_knee"] + q[f"{s}_ankle_pitch"],
                q.get(f"{s}_hip_roll", 0.0) + q.get(f"{s}_ankle_roll", 0.0))

    def ik(self, p, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, margin: float = 0.002) -> dict[str, float]:
        G = _sub(_mv(_rz(-yaw), _sub(tuple(p), self.Y0)), self.R0)       # target in the yaw frame, from the roll axis
        A = _mv(_ry(pitch), self.A0)
        cy = self.P0[1] + A[1]
        rho = math.hypot(G[1], G[2])
        if rho < abs(cy) + 1e-6:
            raise ValueError("foot target on the hip-roll axis")
        phi = math.atan2(G[2], G[1])
        da = math.acos(max(-1.0, min(1.0, cy / rho)))
        r = min((_wrap(phi + da), _wrap(phi - da)), key=abs)
        c, sn = math.cos(r), math.sin(r)
        v = (G[0], c * G[1] + sn * G[2], -sn * G[1] + c * G[2])          # Rx(-r) G
        x_a = v[0] - self.P0[0] - A[0]
        z_a = v[2] - self.P0[2] - A[2]
        hip, knee = ik_planar(x_a, z_a, self.L1, self.L2, margin=margin)
        s = self.side
        return {f"{s}_hip_yaw": yaw, f"{s}_hip_roll": r, f"{s}_hip_pitch": hip, f"{s}_knee": knee,
                f"{s}_ankle_pitch": pitch - hip - knee, f"{s}_ankle_roll": roll - r}

    def sole_point(self, q: dict) -> tuple:
        """Centre of the sole bottom (root frame) - for balance / support-polygon checks."""
        p, R = self.fk(q)
        c = (self.sole_center[0], self.sole_center[1], self.sole_z)
        return _add(p, _mv(R, c))
