#!/usr/bin/env python3
"""Robot No. 2: take a photo + recognise what is in it (11-30, user: "加一个拍照功能，和一个图像识别功能").

Camera: the USB stereo camera on the head (SunplusIT SPCA2100, found BY NAME under /dev/v4l/by-id/, never by /dev/videoN:
the index moves when anything USB is replugged).  It only streams MJPG; 1280x720 is the LEFT eye alone with normal colour,
2560x720 is both eyes side by side (11-30 board test).  The frame is grabbed with v4l2-ctl straight to a JPEG file: the Pi
3B has no OpenCV / PIL and needs none (no decode, ~0.3 MB per photo).  The first frames of a fresh stream are dark / green
(auto exposure and white balance still settling), so SKIP_FRAMES are thrown away first.

Photos: PHOTO_DIR/photo_YYYYmmdd_HHMMSS_mmm.jpg, at most KEEP_PHOTOS kept (the oldest beyond that are removed, like a log
rotation: the SD card had 991 MB free on 11-30); refused when less than MIN_FREE_MB is free.

Recognition: DashScope OpenAI-compatible chat with the image inline (data URL).  On this account only qwen3-vl-plus exists
(11-30 probe: qwen3-vl-flash / qwen-vl-plus / qwen-vl-max -> model_not_found); ~4 s per picture from the board.
Used by robot2_voice.py: HTTP /photo, /photos, /photo/<name>, /recognize, and a spoken "小二，你看到了什么" turn.
    python3 robot2_vision.py photo            # local test: one photo, prints the file
    python3 robot2_vision.py look [question]  # photo + recognition (needs the key file)
"""
from __future__ import annotations

import base64
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

logger = logging.getLogger("vision")

CAM_GLOB = os.environ.get("VISION_CAM", "/dev/v4l/by-id/*SPCA2100*-video-index0")
CAM_FALLBACK_GLOB = "/dev/v4l/by-id/*-video-index0"
WIDTH, HEIGHT = 1280, 720            # = the left eye only (2560x720 = both eyes)
SKIP_FRAMES = 20                     # ~0.7 s at 30 fps: exposure / white balance settle (frame 10 was still green-tinted)
PHOTO_DIR = Path(os.environ.get("VISION_PHOTO_DIR", str(Path(__file__).resolve().parent.parent / "photos")))
KEEP_PHOTOS = 300                    # ~100 MB
MIN_FREE_MB = 300
VL_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
VL_MODEL = os.environ.get("VISION_MODEL", "qwen3-vl-plus")
VL_TIMEOUT = 40.0
_NAME_RE = re.compile(r"^photo_\d{8}_\d{6}_\d{3}(_\d+)?\.jpg$")
VISION_SNAPSHOT = os.environ.get("VISION_SNAPSHOT_URL", "http://127.0.0.1:8091/snapshot.jpg?eye=left&q=92&if_open=1")
_cam_lock = threading.Lock()        # one v4l2 stream at a time (a second open fails with "device busy")

ASK = {   # default question per language: short, spoken aloud afterwards
    "zh": "请用一两句话告诉我画面里主要有什么，先说最显眼的东西。",
    "en": "In one or two short sentences, tell me what is mainly in this picture, the most noticeable thing first.",
    "th": "ช่วยบอกสั้น ๆ หนึ่งถึงสองประโยคว่าในภาพมีอะไรบ้าง เริ่มจากสิ่งที่เด่นที่สุด",
}
LANG_RULE = {"zh": "用中文回答。", "en": "Answer in English.", "th": "ตอบเป็นภาษาไทย"}
SYSTEM = ("You are the eyes of a small humanoid robot; the picture comes from the camera on its head, at about 60 cm above "
          "the floor. Describe only what is really visible; if you are unsure what an object is, say so. No markdown, no "
          "lists. {rule}")

# what a spoken sentence must contain to be a "look" request (the robot's name is checked by the caller)
LOOK_WORDS = ("看到了什么", "看到什么", "看见什么", "看见了什么", "看看这", "看一看", "看一下", "你看看", "瞧瞧", "拍照",
              "拍张", "拍一张", "这是什么", "那是什么", "前面有什么", "面前有什么",
              "what do you see", "what can you see", "take a photo", "take a picture", "look at", "what is this",
              "เห็นอะไร", "ถ่ายรูป", "นี่คืออะไร", "ดูสิ")


def wants_look(text: str) -> bool:
    t = (text or "").lower().replace(" ", "")
    return any(w.replace(" ", "") in t for w in LOOK_WORDS)


def camera_device() -> str | None:
    for g in (CAM_GLOB, CAM_FALLBACK_GLOB):
        hits = sorted(glob.glob(g))
        if hits:
            return hits[0]
    return None


def free_mb(path: Path) -> float:
    p = path if path.exists() else path.parent
    return shutil.disk_usage(p).free / 1e6


def _prune():
    files = sorted(p for p in PHOTO_DIR.glob("photo_*.jpg") if _NAME_RE.match(p.name))
    for p in files[:-KEEP_PHOTOS] if len(files) > KEEP_PHOTOS else []:
        try:
            p.unlink()
        except OSError:
            pass


def _from_vision_service() -> bytes | None:
    """12-07: minihumanoid/vision.py (:8091, camera viewer + following) keeps the camera open while somebody watches;
    v4l2-ctl then fails with "device busy".  Only while it has the camera open (if_open=1) is its frame used; otherwise
    None and the photo is taken here at full size as before."""
    try:
        with urllib.request.urlopen(VISION_SNAPSHOT, timeout=5) as r:
            data = r.read()
        return data if data[:2] == b"\xff\xd8" and len(data) > 5_000 else None
    except (OSError, ValueError):
        return None


def capture() -> dict:
    """one photo -> {ok, name, path, bytes, ms} or {ok: False, msg}"""
    dev = camera_device()
    if dev is None:
        return {"ok": False, "msg": "no camera (nothing under /dev/v4l/by-id)"}
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    if free_mb(PHOTO_DIR) < MIN_FREE_MB:
        return {"ok": False, "msg": f"SD card almost full ({free_mb(PHOTO_DIR):.0f} MB free < {MIN_FREE_MB})"}
    if not _cam_lock.acquire(timeout=10):
        return {"ok": False, "msg": "camera busy"}
    try:
        now = time.time()                                    # ms in the name: never reused after a prune (cached by browsers)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"
        out = PHOTO_DIR / f"photo_{stamp}.jpg"
        n = 1
        while out.exists():
            out = PHOTO_DIR / f"photo_{stamp}_{n}.jpg"; n += 1
        tmp = out.with_suffix(".part")
        t0 = time.monotonic()
        shared = _from_vision_service()
        if shared:                                           # the viewer / following holds the camera: take its frame
            out.write_bytes(shared)
            _prune()
            ms = round((time.monotonic() - t0) * 1000)
            logger.info("[PHOTO] %s %d bytes in %d ms (from the vision service, left eye)", out.name, len(shared), ms)
            return {"ok": True, "name": out.name, "path": str(out), "bytes": len(shared), "ms": ms}
        cmd = ["v4l2-ctl", "-d", dev, f"--set-fmt-video=width={WIDTH},height={HEIGHT},pixelformat=MJPG",
               "--stream-mmap", f"--stream-skip={SKIP_FRAMES}", "--stream-count=1", f"--stream-to={tmp}"]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=15)
        except subprocess.TimeoutExpired:
            tmp.unlink(missing_ok=True)
            return {"ok": False, "msg": "camera timeout (15 s)"}
        ms = round((time.monotonic() - t0) * 1000)
        data = tmp.read_bytes() if tmp.exists() else b""
        # a whole JPEG: starts FFD8, ends FFD9 (some UVC MJPG frames carry padding after FFD9), not a stub
        if r.returncode != 0 or len(data) < 10_000 or data[:2] != b"\xff\xd8" or b"\xff\xd9" not in data[-4096:]:
            tmp.unlink(missing_ok=True)
            err = (r.stderr or b"").decode(errors="ignore").strip()[-200:]
            return {"ok": False, "msg": f"bad frame (rc {r.returncode}, {len(data)} bytes) {err}"}
        os.replace(tmp, out)
    finally:
        _cam_lock.release()
    _prune()
    logger.info("[PHOTO] %s %d bytes in %d ms (%s)", out.name, len(data), ms, dev)
    return {"ok": True, "name": out.name, "path": str(out), "bytes": len(data), "ms": ms}


def photo_path(name: str) -> Path | None:
    """only plain photo names inside PHOTO_DIR (no path tricks)"""
    if not _NAME_RE.match(name or ""):
        return None
    p = PHOTO_DIR / name
    return p if p.is_file() else None


def list_photos(n: int = 20) -> list:
    files = sorted((p for p in PHOTO_DIR.glob("photo_*.jpg") if _NAME_RE.match(p.name)), reverse=True)[:n]
    return [{"name": p.name, "bytes": p.stat().st_size} for p in files]


def vl_messages(jpeg: bytes, question: str, lang: str, system: str | None = None) -> list:
    sysmsg = system if system is not None else SYSTEM.format(rule=LANG_RULE.get(lang, LANG_RULE["zh"]))
    return [{"role": "system", "content": sysmsg},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": question or ASK.get(lang, ASK["zh"])}]}]


def recognize(key: str, jpeg: bytes, question: str = "", lang: str = "zh", max_tokens: int = 150) -> dict:
    """one picture -> {ok, text, model, ms, tokens} (non-streaming; the web page shows the text)"""
    if not key:
        return {"ok": False, "msg": "no DashScope key"}
    body = dict(model=VL_MODEL, messages=vl_messages(jpeg, question, lang), max_tokens=max_tokens, temperature=0.3)
    rq = urllib.request.Request(VL_URL, data=json.dumps(body).encode(),
                                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        r = json.load(urllib.request.urlopen(rq, timeout=VL_TIMEOUT))
        text = (r["choices"][0]["message"]["content"] or "").strip()
        text = re.sub(r"\*\*|__|^#+\s*|^[-*]\s+", "", text, flags=re.M)   # 11-30: "**one** chair" despite "no markdown"
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="ignore")[:300]
        logger.error("[VISION] HTTP %s %s", e.code, msg)
        return {"ok": False, "msg": f"HTTP {e.code}: {msg}"}
    except Exception as e:                                    # noqa: BLE001  (timeout / DNS / bad JSON)
        logger.error("[VISION] %s", e)
        return {"ok": False, "msg": str(e)[:300]}
    ms = round((time.monotonic() - t0) * 1000)
    tokens = (r.get("usage") or {}).get("total_tokens")
    logger.info("[VISION] %s %d ms, %s tokens: %r", VL_MODEL, ms, tokens, text[:120])
    return {"ok": True, "text": text, "model": VL_MODEL, "ms": ms, "tokens": tokens}


def main():
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "photo"
    r = capture()
    print(json.dumps(r, ensure_ascii=False))
    if cmd == "look" and r.get("ok"):
        kf = Path(os.environ.get("VOICE_KEY_FILE", str(Path.home() / ".dashscope_key")))
        key = (os.environ.get("DASHSCOPE_API_KEY") or (kf.read_text().strip() if kf.exists() else ""))
        q = " ".join(sys.argv[2:])
        print(json.dumps(recognize(key, Path(r["path"]).read_bytes(), q), ensure_ascii=False))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
