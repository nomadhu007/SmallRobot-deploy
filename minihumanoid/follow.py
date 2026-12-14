"""Person following: the control law, pure Python (no camera, no network) so it is unit-tested on any machine.

12-07 robot No. 4 (user: "增加自动跟随功能").  minihumanoid/vision.py feeds it the person boxes of the head camera (left eye,
YOLOv5s on the RDK X5 BPU, ~10 Hz) and sends what it returns to the controller's POST /api/cmd (vx, turn in -1..1).

    ex   = 2 * box_centre_x / image_width - 1          (-1 = left edge, +1 = right edge)
    turn = -kp * ex  outside a dead band                (turn > 0 = turn LEFT on the controller: a person on the right -> < 0)
    size = box width / image width                      (a stand-in for the distance: bigger = closer)
    vx   = max_vx below slow_size, falls linearly to 0 at stop_size, 0 beyond (never backwards: the policy walks forward)
    vx   = 0 while |ex| > turn_only_ex                  (turn towards the person first, then walk)

Target choice: the person nearest to the last target (normalised centre distance < keep_dist), else the biggest box.
Lost (no person for lost_s): one zero command, then nothing (the controller stops by itself 0.8 s after the last command).
Only sends while the controller is in RL walking ("policy"); elsewhere /api/cmd answers 409 anyway.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class FollowCfg:
    min_score: float = 0.45       # YOLO confidence for a person box
    deadband: float = 0.10        # |ex| below this: no turning (the box jitters a few pixels per frame)
    kp_turn: float = 1.4          # turn command per unit of ex
    max_turn: float = 0.8
    turn_only_ex: float = 0.45    # |ex| above this: turn on the spot (no forward command)
    slow_size: float = 0.22       # box width / image width: start slowing (~1 m for an adult at the camera height)
    stop_size: float = 0.35       # stop walking forward (~0.6 m)
    max_vx: float = 1.0           # x the speed slider of the page (FollowState.speed)
    keep_dist: float = 0.25       # normalised centre distance: still the same person as last frame
    lost_s: float = 1.0           # no person this long -> stop


def box_geom(det: dict, img_w: int, img_h: int) -> tuple[float, float, float]:
    """(ex, size, cy) of a detection {bbox: [x1, y1, x2, y2] in pixels}"""
    x1, y1, x2, y2 = (float(v) for v in det["bbox"])
    x1, x2 = max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))
    y1, y2 = max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))
    cx = 0.5 * (x1 + x2) / img_w
    cy = 0.5 * (y1 + y2) / img_h
    return 2.0 * cx - 1.0, max(0.0, x2 - x1) / img_w, cy


def people(dets: list, min_score: float) -> list:
    return [d for d in dets or [] if d.get("name") == "person" and float(d.get("score", 0.0)) >= min_score]


def pick_target(dets: list, img_w: int, img_h: int, prev: tuple | None, cfg: FollowCfg) -> dict | None:
    """the person to follow: nearest to prev (ex, cy) if close enough, else the biggest box"""
    ps = people(dets, cfg.min_score)
    if not ps:
        return None
    if prev is not None:
        def dist(d):
            ex, _, cy = box_geom(d, img_w, img_h)
            return math.hypot((ex - prev[0]) / 2.0, cy - prev[1])
        near = min(ps, key=dist)
        if dist(near) < cfg.keep_dist:
            return near
    return max(ps, key=lambda d: box_geom(d, img_w, img_h)[1] * (float(d["bbox"][3]) - float(d["bbox"][1])))


def command(det: dict, img_w: int, img_h: int, cfg: FollowCfg) -> tuple[float, float]:
    """(vx, turn) in -1..1 for one target box (vx before the speed slider)"""
    ex, size, _ = box_geom(det, img_w, img_h)
    turn = 0.0 if abs(ex) < cfg.deadband else max(-cfg.max_turn, min(cfg.max_turn, -cfg.kp_turn * ex))
    if size >= cfg.stop_size:
        vx = 0.0
    elif size > cfg.slow_size:
        vx = cfg.max_vx * (cfg.stop_size - size) / (cfg.stop_size - cfg.slow_size)
    else:
        vx = cfg.max_vx
    if abs(ex) > cfg.turn_only_ex:
        vx = 0.0
    return round(vx, 3), round(turn, 3)


@dataclass
class Follower:
    """the following state machine.  step() per detection frame, tick() between frames; both return the command to send
    to /api/cmd as (vx, turn), or None = send nothing"""
    cfg: FollowCfg = field(default_factory=FollowCfg)
    on: bool = False
    speed: float = 0.5            # x vx (the page's slider; turning is not scaled: it has to keep the person in view)
    target: tuple | None = None   # (ex, cy) of the last target
    last_seen: float = -1e9
    last_step: float = -1e9
    sending: bool = False         # the last thing sent was a non-zero command
    last_cmd: tuple = (0.0, 0.0)
    note: str = "off"

    def set_on(self, on: bool, now: float):
        """-> (0, 0) when switching off while commands were going out"""
        was = self.on
        self.on = bool(on)
        self.target, self.last_seen = None, -1e9
        if was and not self.on:
            self.note = "off"
            if self.sending:
                self.sending = False
                self.last_cmd = (0.0, 0.0)
                return (0.0, 0.0)
        if self.on and not was:
            self.note = "looking for a person"
        return None

    def step(self, dets: list, img_w: int, img_h: int, now: float, ctl_mode: str):
        if not self.on:
            return None
        self.last_step = now
        det = pick_target(dets, img_w, img_h, self.target, self.cfg)
        if det is not None:
            ex, size, cy = box_geom(det, img_w, img_h)
            self.target, self.last_seen = (ex, cy), now
            vx, turn = command(det, img_w, img_h, self.cfg)
            cmd = (round(vx * max(0.0, min(1.0, self.speed)), 3), turn)
            self.note = f"person ex {ex:+.2f} size {size:.2f}"
        elif now - self.last_seen <= self.cfg.lost_s:
            self.note = "person missed a frame"     # keep the target; keep going, no stutter
            if not self.sending:
                return None
            cmd = self.last_cmd
        else:
            self.target = None
            self.note = "no person"
            return self._stop()
        if ctl_mode != "policy":
            self.note += " (not sent: the robot is not in RL walking)"
            self.sending = False
            return None
        self.sending, self.last_cmd = cmd != (0.0, 0.0), cmd
        return cmd

    def tick(self, now: float):
        """between detections: the camera / detector stalled for lost_s -> stop"""
        if self.on and self.sending and now - self.last_step > self.cfg.lost_s:
            self.note = "no picture (camera / detector stalled)"
            return self._stop()
        return None

    def _stop(self):
        if self.sending:
            self.sending, self.last_cmd = False, (0.0, 0.0)
            return (0.0, 0.0)
        return None
