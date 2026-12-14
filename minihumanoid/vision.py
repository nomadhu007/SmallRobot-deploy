#!/usr/bin/env python3
"""Head camera viewer + person following, its own process (HTTP :8091).  12-07 robot No. 4 (user: "页面增加相机的观察入口",
"增加自动跟随功能").

    python3 -m minihumanoid.vision            (systemd: minihumanoid-vision.service, install/install_vision.sh)

Why a separate process: the controller (main.py, 50 Hz) must never wait for a JPEG encode or a BPU call (one Python GIL).
This process talks to the controller only through its HTTP API, like the web page does: GET /healthz (mode), POST /api/cmd.

Camera: the USB stereo camera on the head, found BY NAME under /dev/v4l/by-id (the /dev/videoN number moves on replug).
MJPG 1280x480 = both eyes side by side (640x480 each, 20 fps; 12-07 probe: 2560x720 MJPG 30 fps, YUYV only 5 fps there).
One mode for everything: the page shows the left eye or both, the detector uses the left eye.  The camera is opened only
while somebody needs it (a viewer, following, a snapshot) and closed IDLE_CLOSE_S later: the voice service's photo
(v4l2-ctl) can only open it while it is closed, and while it is open it takes /snapshot.jpg from here instead.

Detector: YOLOv5s v6 640x640 on the BPU (the board image's model + sample code /app/pydev_demo/12_yolov5s_v6_v7_sample,
loaded from there, not copied: its ctypes structs must match the board's libpostprocess.so).  12-07 probe: ~47 ms per
frame (8 prep + 16 BPU + 23 post).  Runs only while following or "show boxes" is on.  Without hobot_dnn (Raspberry Pi
robots) the viewer works and following says why it cannot.

HTTP (CORS open: the control page on :8090 calls it):
    GET  /stream.mjpg?eye=left|both&fps=10&q=70    multipart MJPEG for an <img>
    GET  /snapshot.jpg?eye=left&q=90&if_open=1     one frame; if_open=1 -> 409 unless the camera is already open
    GET  /api/vision/state                         camera / detector / following status
    POST /api/follow   {"on": bool, "speed": 0..1}
    POST /api/detect   {"on": bool}                boxes on the stream without following
Log: <app>/logs/vision.log
"""
from __future__ import annotations

import glob
import importlib.util
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .follow import FollowCfg, Follower

logger = logging.getLogger("vision")

APP = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("VISION_PORT", "8091"))
CTL = os.environ.get("VISION_CTL", "http://127.0.0.1:8090")
CAM_GLOBS = [g for g in (os.environ.get("VISION_CAM", ""), "/dev/v4l/by-id/*USB_Camera*-video-index0",
                         "/dev/v4l/by-id/*SPCA2100*-video-index0", "/dev/v4l/by-id/*-video-index0") if g]
WIDTH, HEIGHT, FPS = int(os.environ.get("VISION_W", "1280")), int(os.environ.get("VISION_H", "480")), 30
STEREO = WIDTH >= 2 * HEIGHT          # side by side: the left half is one eye
IDLE_CLOSE_S = 10.0
YOLO_SAMPLE = os.environ.get("VISION_YOLO_SAMPLE", "/app/pydev_demo/12_yolov5s_v6_v7_sample/test_yolov5s_v6.py")
YOLO_MODEL = os.environ.get("VISION_YOLO_MODEL", "/app/pydev_demo/models/yolov5s_v6_640x640_nv12.bin")
DET_MAX_HZ = 10.0
CMD_MIN_PERIOD = 0.2                  # /api/cmd at >= 5 Hz while following (the controller stops 0.8 s after the last one)


def camera_device() -> str | None:
    for g in CAM_GLOBS:
        hits = sorted(glob.glob(g))
        if hits:
            return hits[0]
    return None


def crop_eye(frame, eye: str):
    if STEREO and eye != "both":
        return frame[:, : frame.shape[1] // 2]
    return frame


class Camera:
    """latest-frame grabber, opened on demand"""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame, self.seq, self.t = None, 0, 0.0
        self.last_need = 0.0
        self.dev, self.open, self.error = None, False, ""
        self.fps = 0.0
        threading.Thread(target=self._run, daemon=True, name="camera").start()

    def need(self):
        self.last_need = time.monotonic()
        with self.cond:
            self.cond.notify_all()

    def wait(self, after_seq: int, timeout: float = 2.0):
        """-> (frame, seq) newer than after_seq, or (None, after_seq)"""
        self.need()
        end = time.monotonic() + timeout
        with self.cond:
            while self.seq <= after_seq:
                left = end - time.monotonic()
                if left <= 0:
                    return None, after_seq
                self.cond.wait(left)
            return self.frame, self.seq

    def _run(self):
        import cv2
        while True:
            with self.cond:
                while time.monotonic() - self.last_need > IDLE_CLOSE_S:
                    self.cond.wait(1.0)
            dev = camera_device()
            if dev is None:
                self.error = "no camera under /dev/v4l/by-id"
                time.sleep(2.0)
                continue
            cap = cv2.VideoCapture(os.path.realpath(dev), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.error = f"cannot open {dev} (busy? the voice service takes photos with it)"
                logger.warning("[CAM] %s", self.error)
                cap.release()
                time.sleep(2.0)
                continue
            self.dev, self.open, self.error = dev, True, ""
            logger.info("[CAM] open %s -> %s %dx%d", dev, os.path.realpath(dev), int(cap.get(3)), int(cap.get(4)))
            n, t0, fails = 0, time.monotonic(), 0
            while time.monotonic() - self.last_need <= IDLE_CLOSE_S:
                ok, f = cap.read()
                if not ok or f is None:
                    fails += 1
                    if fails >= 10:                       # unplugged / stalled: reopen
                        self.error = "camera stopped giving frames"
                        logger.warning("[CAM] %s", self.error)
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                with self.cond:
                    self.frame, self.t = f, time.monotonic()
                    self.seq += 1
                    self.cond.notify_all()
                n += 1
                if time.monotonic() - t0 >= 2.0:
                    self.fps, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()
            cap.release()
            with self.cond:
                self.frame = None                           # never hand out a frame of an earlier session
            self.open, self.fps = False, 0.0
            logger.info("[CAM] closed (%s)", self.error or "idle")


class Yolo:
    """YOLOv5s on the BPU through the board's own sample module (its ctypes structs + libpostprocess)"""

    def __init__(self):
        self.ok, self.error, self.m, self.y = False, "", None, None
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            if self.ok or self.error:
                return self.ok
            try:
                if not Path(YOLO_SAMPLE).is_file() or not Path(YOLO_MODEL).is_file():
                    raise FileNotFoundError(f"{YOLO_SAMPLE} / {YOLO_MODEL} not on this board (RDK X5 image only)")
                spec = importlib.util.spec_from_file_location("rdk_yolov5_sample", YOLO_SAMPLE)
                y = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(y)
                self.y, self.m = y, y.dnn.load(YOLO_MODEL)[0]
                self.ok = True
                logger.info("[DET] YOLOv5s loaded on the BPU (%s)", YOLO_MODEL)
            except Exception as e:                          # noqa: BLE001 - any failure = following unavailable, said why
                self.error = f"{type(e).__name__}: {e}"
                logger.warning("[DET] unavailable: %s", self.error)
            return self.ok

    def detect(self, bgr, score=0.4) -> list:
        import ctypes
        import cv2
        y = self.y
        h, w = bgr.shape[:2]
        out = self.m.forward(y.bgr2nv12_opencv(cv2.resize(bgr, (640, 640))))
        info = y.Yolov5PostProcessInfo_t()
        info.height, info.width, info.ori_height, info.ori_width = 640, 640, h, w
        info.score_threshold, info.nms_threshold, info.nms_top_k, info.is_pad_resize = score, 0.45, 20, 0
        T = (y.hbDNNTensor_t * len(out))()
        for i in range(len(out)):
            T[i].properties.tensorLayout = y.get_TensorLayout(out[i].properties.layout)
            if len(out[i].properties.scale_data) == 0:
                T[i].properties.quantiType = 0
                T[i].sysMem[0].virAddr = ctypes.cast(out[i].buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_void_p)
            else:
                T[i].properties.quantiType = 2
                T[i].properties.scale.scaleData = out[i].properties.scale_data.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                T[i].sysMem[0].virAddr = ctypes.cast(out[i].buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_void_p)
            for j in range(len(out[i].properties.shape)):
                T[i].properties.validShape.dimensionSize[j] = out[i].properties.shape[j]
            y.libpostprocess.Yolov5doProcess(T[i], ctypes.pointer(info), i)
        res = y.get_Postprocess_result(ctypes.pointer(info)).decode()
        dets = json.loads(res[16:]) if len(res) > 16 else []
        return [dict(name=d["name"], score=round(float(d["score"]), 3), bbox=[round(float(v), 1) for v in d["bbox"]]) for d in dets]


def _ctl(path: str, body: dict | None = None, timeout: float = 1.0):
    """-> (http status, json) from the controller; (0, {error}) when it does not answer"""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(CTL + path, data=data, headers={"Content-Type": "application/json"} if data else {},
                                 method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except (OSError, ValueError) as e:
        return 0, {"error": str(e)}


class Vision:
    def __init__(self):
        self.cam = Camera()
        self.yolo = Yolo()
        self.follow = Follower(FollowCfg(**{k: float(os.environ[f"FOLLOW_{k.upper()}"]) for k in FollowCfg.__dataclass_fields__
                                            if f"FOLLOW_{k.upper()}" in os.environ}))
        self.detect_on = False
        self.lock = threading.Lock()
        self.dets, self.det_t, self.det_ms, self.det_wh = [], 0.0, 0.0, (0, 0)
        self.ctl_mode, self.ctl_t = "", 0.0
        self.sent, self.sent_t, self.sent_err = None, 0.0, ""
        threading.Thread(target=self._detect_loop, daemon=True, name="detect").start()
        threading.Thread(target=self._ctl_loop, daemon=True, name="ctl").start()

    # ---- controller link
    def _ctl_loop(self):
        while True:
            st, j = _ctl("/healthz")
            self.ctl_mode, self.ctl_t = (str(j.get("mode", "")) if st == 200 else ""), time.monotonic()
            with self.lock:
                cmd = self.follow.tick(time.monotonic())
            if cmd is not None:
                self._send(cmd)
            time.sleep(1.0 if not self.follow.on else 0.3)

    def _send(self, cmd):
        st, j = _ctl("/api/cmd", {"vx": cmd[0], "turn": cmd[1], "vy": 0.0}, timeout=0.5)
        self.sent, self.sent_t = cmd, time.monotonic()
        self.sent_err = "" if st == 200 else (j.get("error") or f"HTTP {st}")
        if st != 200:
            logger.warning("[FOLLOW] /api/cmd %s -> %s %s", cmd, st, self.sent_err)

    def set_follow(self, on: bool, speed=None):
        if speed is not None:
            self.follow.speed = max(0.0, min(1.0, float(speed)))
        if on and not self.yolo.load():
            return {"ok": False, "error": "detector unavailable: " + self.yolo.error}
        with self.lock:
            cmd = self.follow.set_on(on, time.monotonic())
        if cmd is not None:
            self._send(cmd)
        logger.info("[FOLLOW] %s (speed %.2f, controller mode %r)", "ON" if on else "OFF", self.follow.speed, self.ctl_mode)
        return {"ok": True, "on": self.follow.on, "speed": self.follow.speed}

    def set_detect(self, on: bool):
        if on and not self.yolo.load():
            return {"ok": False, "error": "detector unavailable: " + self.yolo.error}
        self.detect_on = bool(on)
        return {"ok": True, "on": self.detect_on}

    # ---- detection
    def _detect_loop(self):
        seq = 0
        while True:
            if not (self.follow.on or self.detect_on) or not self.yolo.ok:
                time.sleep(0.2)
                continue
            frame, seq2 = self.cam.wait(seq, timeout=2.0)
            if frame is None:
                continue
            seq = seq2
            t0 = time.monotonic()
            eye = crop_eye(frame, "left")
            try:
                dets = self.yolo.detect(eye)
            except Exception as e:                          # noqa: BLE001 - logged; following stops via tick()
                logger.exception("[DET] failed: %s", e)
                time.sleep(1.0)
                continue
            now = time.monotonic()
            h, w = eye.shape[:2]
            with self.lock:
                self.dets, self.det_t, self.det_ms, self.det_wh = dets, now, (now - t0) * 1000, (w, h)
                cmd = self.follow.step(dets, w, h, now, self.ctl_mode)
                resend = (cmd is None and self.follow.sending and now - self.sent_t >= CMD_MIN_PERIOD)
            if cmd is not None:
                self._send(cmd)
            elif resend:
                self._send(self.follow.last_cmd)
            time.sleep(max(0.0, 1.0 / DET_MAX_HZ - (time.monotonic() - t0)))

    # ---- pictures
    def jpeg(self, frame, eye: str, q: int, boxes: bool) -> bytes:
        import cv2
        img = crop_eye(frame, eye)
        if boxes and time.monotonic() - self.det_t < 1.0:
            img = img.copy()
            with self.lock:
                dets, tgt = list(self.dets), self.follow.target
            for d in dets:
                x1, y1, x2, y2 = (int(v) for v in d["bbox"])
                is_t = tgt is not None and d["name"] == "person" and abs(((x1 + x2) / self.det_wh[0] - 1) - tgt[0]) < 0.02
                col = (0, 200, 0) if is_t else (0, 200, 255) if d["name"] == "person" else (160, 160, 160)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if is_t else 1)
                cv2.putText(img, f"{d['name']} {d['score']:.2f}", (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        return buf.tobytes() if ok else b""

    def state(self) -> dict:
        now = time.monotonic()
        f = self.follow
        return dict(ok=True, camera=self.cam.dev or camera_device(), open=self.cam.open, fps=round(self.cam.fps, 1),
                    cam_error=self.cam.error, stereo=STEREO, size=[WIDTH, HEIGHT],
                    detector=dict(ok=self.yolo.ok, error=self.yolo.error, on=self.follow.on or self.detect_on,
                                  ms=round(self.det_ms), age_s=round(now - self.det_t, 1) if self.det_t else None),
                    dets=self.dets if now - self.det_t < 1.0 else [],
                    follow=dict(on=f.on, speed=f.speed, note=f.note, target=f.target, sending=f.sending,
                                sent=self.sent, sent_age_s=round(now - self.sent_t, 1) if self.sent_t else None,
                                sent_error=self.sent_err),
                    ctl_mode=self.ctl_mode, detect_on=self.detect_on)


V: Vision | None = None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self._json({})

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        eye = "both" if q.get("eye") == "both" else "left"
        if u.path == "/api/vision/state" or u.path == "/healthz":
            return self._json(V.state())
        if u.path == "/snapshot.jpg":
            if q.get("if_open") == "1" and not V.cam.open:
                return self._json({"ok": False, "error": "camera not open"}, 409)
            frame, _ = V.cam.wait(V.cam.seq, timeout=4.0)  # a frame taken after the request
            if frame is None:
                return self._json({"ok": False, "error": V.cam.error or "no frame"}, 503)
            b = V.jpeg(frame, eye, int(q.get("q", 90)), boxes=q.get("boxes") == "1")
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if u.path == "/stream.mjpg":
            return self._stream(eye, max(1.0, min(20.0, float(q.get("fps", 10)))), int(q.get("q", 70)))
        self._json({"error": "not found"}, 404)

    def _stream(self, eye: str, fps: float, quality: int):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        seq, n = V.cam.seq, 0
        logger.info("[VIEW] %s opened a stream (%s, %.0f fps)", self.client_address[0], eye, fps)
        try:
            while True:
                t0 = time.monotonic()
                frame, seq2 = V.cam.wait(seq, timeout=3.0)
                if frame is None:
                    continue                                # keeps the camera wanted; the page shows the last frame
                seq = seq2
                b = V.jpeg(frame, eye, quality, boxes=True)
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                n += 1
                time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - t0)))
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass
        logger.info("[VIEW] %s closed the stream after %d frames", self.client_address[0], n)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except ValueError:
            return self._json({"ok": False, "error": "bad json"}, 400)
        path = urlparse(self.path).path
        if path == "/api/follow":
            r = V.set_follow(bool(body.get("on", False)), body.get("speed"))
            return self._json(r, 200 if r["ok"] else 400)
        if path == "/api/detect":
            r = V.set_detect(bool(body.get("on", False)))
            return self._json(r, 200 if r["ok"] else 400)
        self._json({"error": "not found"}, 404)


def main():
    global V
    log_dir = APP / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = RotatingFileHandler(log_dir / "vision.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    V = Vision()
    logger.info("vision service on :%d (camera %s, controller %s)", PORT, camera_device(), CTL)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
