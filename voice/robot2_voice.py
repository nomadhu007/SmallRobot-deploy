#!/usr/bin/env python3
"""Robot No. 2: fast-reacting funny voice chat (11-28, user: "add the K1's tuned quick AI voice chat").

Same pipeline as the K1 (booster_robot, 10-26 all-streaming version), modules copied unchanged next to this file:
    mic (USB "HK MIC", ALSA card named MIC) -> DashScope streaming ASR (streaming_asr.py; the server decides where a sentence
    ends) -> cloud LLM streamed (qwen-flash, OpenAI-compatible endpoint) -> sentence splitter -> DashScope TTS PCM
    streamed sentence by sentence (chat_service.DashScopeTTSProvider.stream_pcm) -> one aplay on the same USB card
    (voice_stream.VoiceTurnRunner, which also takes the phone brain route when a phone registers).
Persona: the witty robot of JujiVoiceChatApp (llm/Persona.kt cloudSystem), react first, then a joke / fact / question.

Listening is OFF at start (the K1 rule 09-14: a streaming ASR left open bills all day); the web page / HTTP turns it on.
While the robot talks (and MUTE_AFTER_S after) the mic is not fed, or it would answer itself.

11-28 (user approved): the LISTENING half now comes from the LeLamp (lelamp_runtime voice/agent.py listen_once), the
SPEAKING half stays the K1's.  Copied unchanged from the lamp: lelamp_vad_calib.py (threshold maths + "an untrusted
sample never changes the threshold"), lelamp_asr_verify.py (qwen3-asr-flash one-shot, Opus 32 kbps upload, pick_better),
lelamp_httpclient.py.  After /start:
    arecord runs locally; a local VAD (RMS vs a threshold calibrated at /start and following the live noise floor) gates
    the cloud: NO speech = NO streaming session, nothing uploaded, nothing billed.  2 loud frames in a row (120 ms) open
    one streaming session, the 1300 ms pre-roll is sent first (or the wake word "小二" is cut off), 0.9 s of silence ends
    it (12 s max).  The streaming text wins; only when it is under 4 characters the same clip goes once to the one-shot
    model (which invents fluent wrong sentences on VAD-cut clips, so it is a fallback, never the judge).
    Then the wake word / follow-up window (wanted()) and turn().  All VAD timing runs on the AUDIO clock (bytes read), so
    the ~1 s cross-border session handshake, during which arecord keeps buffering, cannot end a sentence early.

HTTP on :8092 (CORS open, the controller page on :8090 calls it):
    GET  /status                     state, last heard / said, latency of the last turn
    POST /start  {"lang":"zh"}       start listening        POST /stop
    POST /say    {"text":"..."}      one turn as if heard (test without talking)
    POST /phone_brain {"url":"..."}  the phone control app registers (same as the K1)
    11-30 camera (robot2_vision.py; head USB camera, left eye 1280x720; recognition = qwen3-vl-plus):
    POST /photo                      take one photo -> {ok, name}     GET /photos   newest 30     GET /photo/<name>  the JPEG
    POST /recognize {"question":"..", "lang":"zh", "speak":false, "name":""}  new photo (or the named one) -> {ok, text}
    Spoken: "小二，你看到了什么 / 拍张照 / 这是什么" takes a photo and the vision model answers in the turn.
Key: ~/.dashscope_key (mode 600, VOICE_KEY_FILE) or DASHSCOPE_API_KEY.  Log: <app>/logs/voice.log (VOICE_LOG_DIR).
Install on the board: bash install/install_voice.sh (service minihumanoid-voice).
"""
from __future__ import annotations

import base64
import collections
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chat_service import DashScopeTTSProvider          # noqa: E402
from streaming_asr import StreamingASRConfig, create_asr  # noqa: E402
from voice_stream import PcmSink, PhoneBrainClient, VoiceTurnRunner  # noqa: E402
from lelamp_asr_verify import OneShotASR, VerifyConfig, encode_opus, pick_better  # noqa: E402
from lelamp_httpclient import DashScopeClient            # noqa: E402
from lelamp_vad_calib import NoiseTracker, compute as vad_compute, pick as vad_pick, polluted  # noqa: E402
from lelamp_vad_calib import DEAD_ZERO_RATIO as VC_DEAD_ZERO  # noqa: E402
import robot2_vision as vision                           # noqa: E402  (11-30 photo + recognition)

CARD = os.environ.get("VOICE_CARD", "plughw:CARD=MIC,DEV=0")   # USB "HK MIC" (mic in + the speaker on its output), BY NAME:
#   its card number moves between boots (11-28: 2 before the camera was plugged, 1 after -> card 2 became HDMI, aplay error 524)
LLM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
LLM_MODEL = os.environ.get("VOICE_LLM", "qwen-flash")
MAX_TOKENS = 60                    # 11-28 user "reacts slowly": 3 sentences / 13 s of audio -> 1~2 short sentences
LLM_PENALTIES = dict(presence_penalty=1.0, frequency_penalty=0.5)   # 11-28 the same joke told twice (accepted: HTTP 200)
REPEAT_SIM = 0.6                   # a new reply this similar (difflib) to one of the last 3 replies is thrown away once
REPEAT_PREFIX = 16                 # checked on the first 16 characters, BEFORE anything is spoken
HISTORY_TURNS = 8
MUTE_AFTER_S = 0.5
# 11-28 (user called "小二小二，讲个笑话"): while listening, answer only a sentence that names the robot, or any sentence
# within FOLLOW_S after its last reply (a conversation goes on without the name).  ASR writes the name several ways.
WAKE_WORDS = tuple(w for w in os.environ.get(
    "VOICE_WAKE", "小二,小儿,晓二,小耳,肖二,小想,小尔,晓尔,小饿,小鹅,小二儿,xiao er,xiaoer").split(",") if w)
# 11-28 17:45:41 (user on site): "小二小二，讲个笑话" came back as "小想想讲个笑话。" and was ignored.  Fuzzy rule, no
# library: within the first 4 characters a 小/晓/肖 directly followed by a character that sounds like er / xiang, or the
# sentence opens with a doubled "小X小X" / "小XX" call.  Rather a false wake than a deaf robot (the lamp's rule).
WAKE_LEAD = "小晓肖"
WAKE_SOUNDALIKE = "二儿尔耳饿鹅而娥额恶想响象像乡香享向"
_PUNCT = " ，,。.！!？?、~～…:：;；\"'“”‘’()（）"
STATE_FILE = Path(os.environ.get("VOICE_STATE_FILE", str(HERE / "state.json")))


def called_by_name(text: str) -> bool:
    t = "".join(c for c in text.lower() if c not in _PUNCT)
    if any(w.lower().replace(" ", "") in t for w in WAKE_WORDS):
        return True
    for i in range(min(4, len(t) - 1)):
        if t[i] in WAKE_LEAD and t[i + 1] in WAKE_SOUNDALIKE:
            return True
    # doubled call at the start: 小X小X / 小XX (the name said twice, whatever ASR made of it)
    if len(t) >= 4 and t[0] in WAKE_LEAD and t[2] in WAKE_LEAD and t[1] == t[3]:
        return True
    if len(t) >= 3 and t[0] in WAKE_LEAD and t[1] == t[2] and not t[1] in WAKE_LEAD:
        return True
    return False
FOLLOW_S = 20.0
TURN_AUDIO_MAX_S = 45.0
BOT_NAME = os.environ.get("VOICE_BOT_NAME", "小二")
CITY = os.environ.get("VOICE_CITY", "曼谷")
LOG_DIR = Path(os.environ.get("VOICE_LOG_DIR", str(HERE.parent / "logs")))              # 12-02: next to the controller's logs
KEY_FILE = Path(os.environ.get("VOICE_KEY_FILE", str(Path.home() / ".dashscope_key")))
PORT = int(os.environ.get("VOICE_PORT", "8092"))
ASR_MODEL = os.environ.get("VOICE_ASR_MODEL", "").strip()     # 12-07 optional streaming model (see Voice._new_asr)
# 11-28 (user: "too quiet, turn it to the maximum"): the card's PCM is at 100 % (+3.9 dB) and the TTS has no volume
# field, so the PCM is amplified before aplay: x VOICE_GAIN, but never above PEAK_CAP of full scale (no clipping)
GAIN = float(os.environ.get("VOICE_GAIN", "3.0"))
PEAK_CAP = 0.92

# ---- local VAD gate: the LeLamp's tuned values (lelamp agent.py VoiceConfig, the reasons are written there) ----
RATE = 16000
BYTES_PER_S = RATE * 2
FRAME_BYTES = 1920                 # 60 ms
VAD_MARGIN = 1.5                   # threshold = noise x 1.5 ("rather a false wake than no wake", lamp 09-29)
VAD_FLOOR = float(os.environ.get("VOICE_VAD_FLOOR", "300"))
VAD_CEILING = 1200.0               # above this normal speech never triggers (lamp 09-16: a servo spike gave 3272)
HOT_FRAMES = 2                     # 2 x 60 ms loud in a row = speech (an isolated servo click is 1 frame)
SILENCE_TO_END = float(os.environ.get("VOICE_SILENCE_END", "0.6"))   # lamp 0.9; 11-28 0.6 for a faster reply
# ---- latency (11-28 user "reacts slowly", target: end of speech -> first sound <= 3 s) ----
WARM_MAX_S = 60.0                  # a warm streaming session idles (no audio = not billed) at most this long, then is
#                                    replaced; measured on the board 11-28: an idle session is still alive after 75 s
FINISH_HEDGE_S = 1.5               # streaming final not back after this -> the one-shot model runs in parallel
TTS_HEDGE_S = 3.0                  # no first TTS chunk after this -> a second request on a fresh connection, first wins
ACK_PHRASES = {"zh": ["嗯？", "来啦！", "哈哈好", "我在！"], "en": ["Hmm?", "Here!", "Okay!"],
               "th": ["ครับ?", "มาแล้ว!"]}
ACK_DIR = Path(os.environ.get("VOICE_ACK_DIR", str(HERE / "ack_cache")))
MAX_UTTERANCE = 12.0
MIN_SPEECH = 0.45                  # shorter = door / cough / knock: dropped
PREROLL_MS = 1300                  # sent before the trigger frame, or the wake word is lost (lamp 09-16 / 09-17)
VERIFY_BELOW = 4                   # streaming shorter than this -> the one-shot model fills in (pick_better)
CALIB_S = 2.0
CALIB_TRIES = 3
POLLUTED_RATIO = 3.0


def rms(pcm: bytes) -> float:
    import numpy as np
    a = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32)
    return float(np.sqrt((a * a).mean())) if len(a) else 0.0

logger = logging.getLogger("robot2_voice")

LANG_RULE = {"zh": "永远用中文回答。", "en": "Always answer in English.", "th": "ตอบเป็นภาษาไทยเสมอ (Always answer in Thai)."}


def persona(lang: str) -> str:
    """JujiVoiceChatApp Persona.cloudSystem (the funny one), our robot's name"""
    return (f'You are "{BOT_NAME}", a witty little open-source humanoid robot (about 60 cm tall, 2.4 kg, 18 servos) '
            f"physically located in {CITY}.\n"
            "You are voice-chatting; the user hears your words spoken aloud right away.\n"
            "Personality: playful, warm, quick, a little self-deprecating about being a small robot; you like jokes and "
            "surprising facts.\nRules:\n"
            "1. Reply in 1-2 SHORT sentences for being read aloud, normally no more than 35 Chinese characters (about 20 "
            "English words) in total (中文最多两句、不超过35个字); never use lists, markdown, emoji or parentheses.\n"
            "2. React to what the user said first (agree, tease, be surprised), THEN one punchline or a question back, so "
            "the chat keeps flowing and stays funny.\n"
            f"3. {LANG_RULE.get(lang, LANG_RULE['zh'])}\n"
            f"4. Never say you are an AI language model; you are {BOT_NAME} the robot.\n"
            "5. If you don't know something, say so playfully in one sentence.\n"
            "6. NEVER repeat anything you said before in this chat, especially a joke. If the user says it is not funny, "
            "tell a completely different joke on a different topic.")


NO_REPEAT_RULE = ("\nIMPORTANT: your previous attempt repeated an earlier reply. Say something completely different "
                  "this time, with a different joke or topic.")


def save_state(listening: bool, lang: str) -> None:
    """11-28 (user): a redeploy / restart turned listening off and it looked broken.  Only listening + lang are kept."""
    try:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"listening": bool(listening), "lang": lang}), encoding="utf-8")
        os.replace(tmp, STATE_FILE)
    except OSError as e:
        logger.warning("[STATE] cannot write %s: %s", STATE_FILE, e)


def load_state() -> dict:
    try:
        d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_key() -> str:
    k = (os.environ.get("DASHSCOPE_API_KEY") or "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
    return k


LLM_PATH = "/compatible-mode/v1/chat/completions"
TTS_PATH = "/api/v1/services/audio/tts/SpeechSynthesizer"
_clients: dict = {}
_clients_lock = threading.Lock()


def client(key: str, name: str) -> DashScopeClient:
    """persistent HTTPS connections (lamp httpclient: a fresh TLS handshake across the border costs ~1 s per request,
    K1's urllib paid it for every LLM call and every TTS sentence).  KeepAlive re-handshakes them while idle."""
    with _clients_lock:
        c = _clients.get(name)
        if c is None or c.api_key != key:
            c = _clients[name] = DashScopeClient(key, timeout=20.0, name=name)
        return c


def llm_stream(key: str):
    """callable(messages) -> token generator (DashScope OpenAI-compatible SSE on a kept-alive connection)"""
    def _gen(messages):
        body = dict(model=LLM_MODEL, messages=messages, stream=True, max_tokens=MAX_TOKENS, temperature=0.9,
                    **LLM_PENALTIES)
        for ev in client(key, "llm").stream_sse(LLM_PATH, body):
            try:
                delta = ev["choices"][0].get("delta", {}).get("content")
            except (KeyError, IndexError, TypeError):
                continue
            if delta:
                yield delta
    return _gen


def vl_stream(key: str):
    """the same SSE stream from the vision model (a spoken "what do you see" turn: the last user message carries the photo)"""
    def _gen(messages):
        body = dict(model=vision.VL_MODEL, messages=messages, stream=True, max_tokens=MAX_TOKENS, temperature=0.5)
        for ev in client(key, "vl").stream_sse(LLM_PATH, body):
            try:
                delta = ev["choices"][0].get("delta", {}).get("content")
            except (KeyError, IndexError, TypeError):
                continue
            if delta:
                yield delta
    return _gen


def fixed_stream(text: str):
    """speak a reply that is already known (the web page's recognition result)"""
    return lambda messages: iter([text])


class NoPhone:
    """image turns always go to the cloud (the phone brain has no vision)"""
    usable = False
    url = ""


SEE_RULE = {   # 11-30: without "say it plainly first" the persona answered only a joke ("another me peeking in the mirror")
    "zh": "用户的这句话附带了你头上摄像头刚拍的照片。这次例外：第一句先直接说清楚画面里最显眼的一两样东西（是什么、在哪边），"
          "回答用户问的具体问题；只根据真实看到的说，看不清就直说；最后可以加半句俏皮话。",
    "en": "The user's message comes with a photo just taken by the camera on your head. This time, your first sentence must "
          "plainly name the one or two most noticeable things (what and where) or answer the user's question; describe only "
          "what is really visible, say so if unclear; at most a tiny joke at the end.",
    "th": "ข้อความของผู้ใช้มีรูปที่กล้องบนหัวของคุณเพิ่งถ่าย ครั้งนี้ประโยคแรกต้องบอกตรง ๆ ว่าสิ่งที่เด่นที่สุดหนึ่งถึงสองอย่างคืออะไร "
          "อยู่ตรงไหน หรือตอบคำถามของผู้ใช้ ตอบจากสิ่งที่เห็นจริงเท่านั้น ถ้าไม่ชัดให้บอกตรง ๆ แล้วค่อยเล่นมุกสั้น ๆ ท้ายประโยค"}


def similarity(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def no_repeat(gen_factory, recent: list):
    """wraps llm(messages): holds back the first REPEAT_PREFIX characters (nothing is spoken yet), and if they are more
    than REPEAT_SIM like the start of one of the last 3 replies, throws this answer away and asks ONCE more with a
    "say something different" rule added to the system prompt (11-28 17:48:27: the same joke word for word)."""
    def _gen(messages):
        for attempt in (1, 2):
            buf, it, repeated = "", gen_factory(messages), None
            for tok in it:
                buf += tok
                if len(buf) >= REPEAT_PREFIX:
                    break
            if attempt == 1:
                sims = [similarity(buf, r[:len(buf)]) for r in recent[-3:]]
                if sims and max(sims) > REPEAT_SIM:
                    repeated = max(sims)
            if repeated is not None:
                logger.warning("[LLM] reply repeats an earlier one (similarity %.2f): %r, asking once more", repeated,
                               buf)
                try:
                    it.close()
                except Exception:                            # noqa: BLE001
                    pass
                messages = [dict(messages[0], content=messages[0]["content"] + NO_REPEAT_RULE)] + messages[1:]
                continue
            if buf:
                yield buf
            yield from it
            return
    return _gen


MAX_SENTENCES = 2
_SENT_END = "。！？!?…"


def max_sentences(gen_factory, n: int = MAX_SENTENCES):
    """hard cap: stop the LLM after its n-th sentence (11-28 17:58: asked for <= 35 characters, qwen-flash still said
    3 sentences / 9.4 s).  The rest of a token after the cut is dropped."""
    def _gen(messages):
        ends = 0
        it = gen_factory(messages)
        try:
            for tok in it:
                for i, ch in enumerate(tok):
                    if ch in _SENT_END:
                        ends += 1
                        if ends >= n:
                            # keep trailing closing punctuation of the same run (e.g. "！？")
                            j = i + 1
                            while j < len(tok) and tok[j] in _SENT_END:
                                j += 1
                            yield tok[:j]
                            return
                yield tok
        finally:
            try:
                it.close()
            except Exception:                                # noqa: BLE001
                pass
    return _gen


def _audio_of(ev) -> bytes:
    import base64
    try:
        b64 = ev["output"]["audio"]["data"]
    except (KeyError, TypeError):
        return b""
    return base64.b64decode(b64) if isinstance(b64, str) and b64 else b""


class Tts:
    """DashScope PCM TTS (same body as K1's DashScopeTTSProvider.stream_pcm) on kept-alive connections, timed per
    sentence, with a hedge: no first chunk after TTS_HEDGE_S -> a second request on a fresh connection, the first one
    to deliver audio is played (11-28 17:48:27: first sound 22.5 s while the text was ready at 1.05 s)."""

    def __init__(self, key: str, lang: str):
        self.key, self.lang = key, lang
        self.n = 0
        self.first_audio_t = None              # monotonic time of the first reply chunk of this turn

    def _body(self, text):
        body = DashScopeTTSProvider(api_key=self.key, language=self.lang).build_body(text)
        body["input"]["format"] = "pcm"
        body["input"]["sample_rate"] = RATE
        return body

    def _pick_client(self, tag):
        for name in ("tts", "tts2"):
            c = client(self.key, name)
            if not c._lock.locked():
                return c
        return DashScopeClient(self.key, timeout=20.0, name="tts-" + tag)

    def __call__(self, text: str):
        import queue
        self.n += 1
        n, t0, body = self.n, time.monotonic(), self._body(text)
        q = queue.Queue()
        cancel = set()

        def worker(tag, c):
            try:
                for ev in c.stream_sse(TTS_PATH, body, {"X-DashScope-SSE": "enable"}):
                    if tag in cancel:
                        return
                    pcm = _audio_of(ev)
                    if pcm:
                        q.put((tag, pcm))
                q.put((tag, None))
            except Exception as e:                           # noqa: BLE001
                q.put((tag, e))

        threading.Thread(target=worker, args=("A", self._pick_client("A")), daemon=True).start()
        live, winner, hedged, first, nbytes = {"A"}, None, False, None, 0
        while live:
            try:
                tag, item = q.get(timeout=TTS_HEDGE_S if not hedged and winner is None else 25.0)
            except queue.Empty:
                if not hedged and winner is None:
                    hedged = True
                    logger.warning("[TTS] #%d no audio after %.1f s, second request on a fresh connection: %r", n,
                                   TTS_HEDGE_S, text[:30])
                    threading.Thread(target=worker, args=("B", DashScopeClient(self.key, timeout=20.0, name="tts-B")),
                                     daemon=True).start()
                    live.add("B")
                    continue
                logger.error("[TTS] #%d stalled for 25 s, sentence dropped: %r", n, text[:30])
                break
            if winner is not None and tag != winner:
                continue
            if item is None or isinstance(item, Exception):
                live.discard(tag)
                if isinstance(item, Exception):
                    logger.warning("[TTS] #%d request %s failed after %.2f s: %s", n, tag, time.monotonic() - t0, item)
                if tag == winner:
                    break
                continue
            if winner is None:
                winner = tag
                cancel.update(live - {tag})
                first = time.monotonic() - t0
                if self.first_audio_t is None:
                    self.first_audio_t = time.monotonic()
            nbytes += len(item)
            yield item
        total = time.monotonic() - t0
        if winner is None:
            raise RuntimeError(f"TTS #{n}: no audio ({total:.1f} s)")
        logger.info("[TTS] #%d first chunk %.2f s (%s%s), done %.2f s, %.1f s of audio: %r", n, first, winner,
                    " after a hedge" if hedged else "", total, nbytes / BYTES_PER_S, text[:30])


class GainSink(PcmSink):
    """PcmSink that amplifies s16le PCM: x GAIN, limited per chunk so the peak stays under PEAK_CAP (no clipping).
    A write that blocks (aplay stuck / the card busy) is logged: 11-28 a 22 s silence had to be explained."""
    _carry = b""

    def write(self, data: bytes) -> None:
        import numpy as np
        data = self._carry + data
        n = len(data) - (len(data) % 2)
        self._carry = data[n:]
        if not n:
            return
        a = np.frombuffer(data[:n], dtype="<i2").astype(np.float32)
        peak = float(np.abs(a).max()) or 1.0
        g = min(GAIN, PEAK_CAP * 32767.0 / peak)
        fresh = getattr(self, "_proc", None) is None
        t0 = time.monotonic()
        super().write(np.clip(a * g, -32767, 32767).astype("<i2").tobytes())
        dt = time.monotonic() - t0
        # once the pipe holds ~2 s, a blocking write is just playback pacing; before that it means aplay is stuck
        if dt > 0.5 and (fresh or getattr(self, "bytes_written", 0) < 2 * BYTES_PER_S):
            logger.warning("[SINK] a write to aplay blocked %.2f s (%s, the card busy?)", dt,
                           "starting aplay" if fresh else "playing")
        if getattr(self, "broken", False) and not getattr(self, "_broken_logged", False):
            self._broken_logged = True
            logger.error("[SINK] aplay on %s failed: this turn is silent", CARD)


class Mic:
    """arecord -> 16 kHz mono s16le chunks (60 ms)"""

    def __init__(self, device: str = CARD):
        self.p = subprocess.Popen(["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def read(self, n: int = 1920) -> bytes:
        return self.p.stdout.read(n) if self.p.stdout else b""

    def close(self):
        try:
            self.p.terminate(); self.p.wait(2)
        except Exception:                                    # noqa: BLE001
            self.p.kill()


class VadGate:
    """The lamp's listen_once VAD as a frame-by-frame state machine (no I/O, testable).

    push(chunk) returns one of
        None                       nothing to do (silence, or pre-roll being collected)
        ("start", [frames])        speech began: open ONE streaming session and send these (pre-roll + this frame)
        ("feed", chunk)            speech goes on: send this frame
        ("short", seconds)         it was a click / cough (< MIN_SPEECH): close the session, nothing recognised
        ("end", reason)            the sentence is over (silence / max length): finish the session, recognise
    Time is the audio clock (bytes pushed), not the wall clock."""

    def __init__(self, base: float, suspect: bool = False):
        self.base, self.suspect = float(base), bool(suspect)
        self.noise = NoiseTracker(margin=VAD_MARGIN, ceiling=VAD_CEILING)
        self.preroll = collections.deque(maxlen=max(1, PREROLL_MS // 60))
        self.t = 0.0
        self.level = 0.0
        self.reset()

    def reset(self):
        self.started = False
        self.hot = 0
        self.began = self.last_voice = 0.0
        self.captured = bytearray()
        self.trigger_level = 0.0
        self.preroll_n = 0
        self.preroll.clear()

    def threshold(self) -> float:
        return self.noise.threshold(self.base, trust_base=not self.suspect, floor_min=VAD_FLOOR)

    def push(self, chunk: bytes):
        self.t += len(chunk) / float(BYTES_PER_S)
        self.level = level = rms(chunk)
        self.noise.push(level)
        thr = self.threshold()
        self.hot = self.hot + 1 if level >= thr else 0
        if self.hot >= HOT_FRAMES:
            if not self.started:
                frames = list(self.preroll) + [chunk]
                self.preroll_n = len(self.preroll)
                self.preroll.clear()
                self.started, self.began, self.last_voice, self.trigger_level = True, self.t, self.t, level
                self.captured = bytearray(b"".join(frames))
                return ("start", frames)
            self.last_voice = self.t
        if not self.started:
            self.preroll.append(chunk)
            return None
        self.captured += chunk
        if self.t - self.last_voice > SILENCE_TO_END:
            spoke = self.last_voice - self.began
            if spoke < MIN_SPEECH:
                # 12-07 robot No. 4: "小二，你好..." with a pause after the wake word: "小二" alone (0.30 s) was dropped
                # as a click and the rest was "ignored (no wake word)".  The short clip (and the silence after it)
                # goes back into the pre-roll, so the next utterance is sent WITH it; a real click just rides along.
                keep = bytes(self.captured)
                self.reset()
                for i in range(max(0, len(keep) - self.preroll.maxlen * FRAME_BYTES), len(keep), FRAME_BYTES):
                    self.preroll.append(keep[i:i + FRAME_BYTES])
                return ("short", spoke)
            return ("end", "静音 %.1fs" % SILENCE_TO_END)
        if self.t - self.began > MAX_UTTERANCE:
            return ("end", "到单句上限 %.0fs" % MAX_UTTERANCE)
        return ("feed", chunk)


class ResultCollector:
    """Collects every streaming result, including the ones K1's finish() drains internally (it calls self.poll(),
    which this instance attribute wraps).  paraformer may split one utterance into several sentences and finish()
    only keeps the LAST one, so the full text is the finished sentences + the current partial."""

    def __init__(self, asr):
        self.done: list = []
        self.partial = ""
        self.t_final = 0.0
        orig = asr.poll

        def poll():
            r = orig()
            if r is not None:
                self.add(r)
            return r
        asr.poll = poll

    def add(self, r):
        if r.is_final:
            if r.text:
                self.done.append(r.text)
                self.t_final = time.monotonic()
            self.partial = ""
        elif r.text:
            self.partial = r.text

    def text(self) -> str:
        return ("".join(self.done) + self.partial).strip()


class OneShot(OneShotASR):
    """the lamp's OneShotASR, remembering what it uploaded last (format, bytes) for the log and /status"""
    last_upload = ("", 0)

    def _audio_uri(self, pcm):
        uri, codec, nbytes = super()._audio_uri(pcm)
        self.last_upload = (codec, nbytes)
        return uri, codec, nbytes


def close_later(asr):
    """K1's close() can wait 3+1 s for its thread: never on the listening loop"""
    if asr is not None:
        threading.Thread(target=asr.close, daemon=True).start()


class _QuietIdleClose(logging.Filter):
    """a warm session retired without audio ends with NO_VALID_AUDIO_ERROR and, from K1's forced loop stop, "Event loop
    stopped before Future completed": both expected, they would fill the log every minute"""
    def filter(self, record):
        msg = record.getMessage()
        return not ("NO_VALID_AUDIO" in msg or "Event loop stopped before Future completed" in msg)


logging.getLogger("streaming_asr").addFilter(_QuietIdleClose())


class WarmASR:
    """Keeps ONE streaming session connected and started (run-task done) but fed nothing: DashScope bills the audio
    sent, an idle session costs nothing, and the 1.2~1.5 s connect + run-task across the border is paid before the user
    speaks, not after (11-28 17:47: "opened in 1.20~1.35 s", then finish 2.8~3.0 s because the backlog was sent in a
    burst).  take() hands the ready session over and opens the next one in the background.  A session older than
    WARM_MAX_S or one the server closed is replaced; failures back off 1 s -> 30 s."""

    def __init__(self, factory, max_age: float = WARM_MAX_S):
        self.factory, self.max_age = factory, max_age
        self._lock = threading.Lock()
        self.ready = None                 # (asr, collector, t_ready)
        self.opening = False
        self.backoff, self.next_try = 1.0, 0.0
        self.opened = 0
        self.closed = False

    @staticmethod
    def _alive(asr) -> bool:
        th = getattr(asr, "_thread", None)
        return not asr.error and (th is None or th.is_alive())

    def ensure(self):
        now = time.monotonic()
        with self._lock:
            if self.closed or self.opening or now < self.next_try:
                return
            r = self.ready
            if r is not None and self._alive(r[0]) and now - r[2] < self.max_age:
                return
            self.opening = True
        threading.Thread(target=self._open, daemon=True).start()

    def _open(self):
        t0 = time.monotonic()
        try:
            asr = self.factory()
            col = ResultCollector(asr)
            asr.start()
        except Exception as e:                               # noqa: BLE001
            with self._lock:
                self.opening = False
                self.next_try = time.monotonic() + self.backoff
                logger.warning("[ASR] warm session failed (%s), retry in %.0f s", e, self.backoff)
                self.backoff = min(self.backoff * 2, 30.0)
            return
        with self._lock:
            old, self.ready = self.ready, (asr, col, time.monotonic())
            self.opening, self.backoff = False, 1.0
            self.opened += 1
            closed = self.closed
        logger.info("[ASR] warm session #%d ready in %.2f s (%s, idle: nothing sent)", self.opened,
                    time.monotonic() - t0, getattr(asr, "model", "?"))
        if old is not None:
            close_later(old[0])
        if closed:
            self.close()

    def take(self):
        with self._lock:
            r, self.ready = self.ready, None
        self.ensure()
        if r is not None and self._alive(r[0]):
            return r[0], r[1]
        if r is not None:
            close_later(r[0])
        return None, None

    def close(self):
        with self._lock:
            self.closed = True
            r, self.ready = self.ready, None
        if r is not None:
            close_later(r[0])


class Voice:
    def __init__(self):
        self.key = load_key()
        self.lang = "zh"
        self.phone = PhoneBrainClient()
        self.history: list = []
        self.listening = False
        self.busy = False
        self.mute_until = 0.0
        self.heard = self.said = self.error = self.ignored = ""
        self.last_metrics: dict = {}
        self.turns = 0
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        # listening half (LeLamp)
        self.verifier = None                      # OneShot, made at /start
        self.vad_base = VAD_FLOOR                 # until a trusted calibration says otherwise
        self.calib_suspect = False
        self.calib: dict = {}
        self.gate = None
        self.asr_open = False
        self.sessions = 0                         # streaming sessions opened since the service started
        self.utterances = 0
        self.last_utt: dict = {}
        self.opus_ok = None                       # None = not checked yet
        self.mic_drops = 0
        self.acks: dict = {}
        self.warm = None                          # WarmASR while listening
        self.last_photo: dict = {}                # 11-30 camera
        self.last_vision: dict = {}

    # ---------------------------------------------------------------- one turn
    def turn(self, text: str, ack: bool = False, t_spoken=None, t_text=None, fixed: str | None = None) -> dict:
        """one reply.  ack: first play a cached short "嗯？/来啦！" on the SAME aplay (one sink per turn, the reply's
        first sentence follows on it, no second process fighting for the card).  t_spoken / t_text: when the user
        stopped talking / the text was ready (monotonic), for the latency line.
        11-30: a "what do you see / 拍照" sentence takes a photo first and the vision model answers with it;
        fixed: speak this reply as is (the web page's recognition result)."""
        if not self.key:
            self.error = f"no DashScope key ({KEY_FILE})"
            return {"ok": False, "msg": self.error}
        self.busy, self.heard = True, text
        t0 = time.monotonic()
        jpeg, cam_note = None, ""
        if fixed is None and vision.wants_look(text):
            ph = vision.capture()
            self.last_photo = ph
            if ph.get("ok"):
                jpeg = Path(ph["path"]).read_bytes()
            else:
                cam_note = f"\n(Your camera failed just now: {ph.get('msg')}. Tell the user you could not see.)"
                logger.warning("[LOOK] no photo: %s", ph.get("msg"))
        with self._lock:
            sys_msg = persona(self.lang) + (("\n" + SEE_RULE.get(self.lang, SEE_RULE["zh"])) if jpeg else "") + cam_note
            user = ({"role": "user", "content": [{"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                        {"type": "text", "text": text}]} if jpeg else {"role": "user", "content": text})
            messages = [{"role": "system", "content": sys_msg}] + self.history[-2 * HISTORY_TURNS:] + [user]
            recent = [h["content"] for h in self.history if h["role"] == "assistant"]
        sink = GainSink(device=CARD)
        t_ack = None
        if ack:
            pcm = self.ack_pcm()
            if pcm:
                sink.write(pcm)
                t_ack = time.monotonic()
        tts = Tts(self.key, self.lang)
        if fixed is not None:
            stream = fixed_stream(fixed)
        elif jpeg is not None:
            stream = max_sentences(vl_stream(self.key))
        else:
            stream = max_sentences(no_repeat(llm_stream(self.key), recent))
        runner = VoiceTurnRunner(phone=self.phone if (fixed is None and jpeg is None) else NoPhone(), llm_stream=stream, pcm_tts=tts,
                                 file_tts=lambda t: None, play_file=lambda p: False,
                                 sink_factory=lambda *a: sink if not a else GainSink(a[0], device=CARD))
        try:
            reply, m = runner.run(messages, self.lang, MAX_TOKENS)
        except Exception as e:                               # noqa: BLE001
            self.error = f"turn failed: {e}"
            logger.error("[TURN] %s", self.error, exc_info=True)
            return {"ok": False, "msg": self.error}
        finally:
            try:
                sink.finish()                                # idempotent; plays out the ack if the reply failed
            except Exception:                                # noqa: BLE001
                pass
            self.busy = False
            self.mute_until = time.monotonic() + MUTE_AFTER_S
        reply = (reply or "").strip()
        self.said, self.turns = reply, self.turns + 1
        base = t_spoken if t_spoken is not None else t0

        def rel(t):
            return None if t is None else round(t - base, 2)
        lat = dict(from_="end of speech" if t_spoken is not None else "request", text_ready=rel(t_text),
                   ack_sound=rel(t_ack), first_token=rel(m.first_text), first_sentence=rel(m.first_sentence),
                   first_reply_sound=rel(tts.first_audio_t), end=rel(m.end))
        self.last_metrics = dict(summary=m.summary(), route=m.route, total_s=round(time.monotonic() - t0, 2),
                                 latency=lat)
        logger.info("[LATENCY] from %s: text %s, ack sound %s, first token %s, first sentence %s, first reply sound %s, "
                    "done %s (s)", lat["from_"], lat["text_ready"], lat["ack_sound"], lat["first_token"],
                    lat["first_sentence"], lat["first_reply_sound"], lat["end"])
        logger.info("[TURN] heard %r -> said %r  %s", text[:60], reply[:80], self.last_metrics)
        if reply:
            with self._lock:
                self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
                self.history = self.history[-2 * HISTORY_TURNS:]
        return {"ok": True, "reply": reply, "metrics": self.last_metrics}

    # ---------------------------------------------------------------- listening loop
    def start(self, lang: str = "zh") -> dict:
        if lang in LANG_RULE:
            self.lang = lang
        if not self.key:
            self.key = load_key()
        if not self.key:
            return {"ok": False, "msg": f"no DashScope key ({KEY_FILE})"}
        if self.listening:
            return {"ok": True, "msg": "already listening"}
        if self.verifier is None:
            self.verifier = OneShot(VerifyConfig(api_key=self.key, language=self.lang),
                                    client=DashScopeClient(self.key, timeout=25.0, name="asr1"))
        self.verifier.cfg.language = self.lang
        self._stop.clear(); self.listening = True
        self._thread = threading.Thread(target=self._loop, daemon=True); self._thread.start()
        save_state(True, self.lang)
        logger.info("listening on (%s)", self.lang)
        return {"ok": True}

    def stop(self) -> dict:
        self._stop.set(); self.listening = False
        save_state(False, self.lang)
        logger.info("listening off")
        return {"ok": True}

    # ---------------------------------------------------------------- ack sounds
    def prepare_acks(self, lang: str = None):
        """synthesise the short acks once with the same TTS (disk cache, survives restarts), keep them in memory"""
        import hashlib
        lang = lang or self.lang
        out = []
        for phrase in ACK_PHRASES.get(lang, []):
            h = hashlib.md5(f"{DashScopeTTSProvider.DEFAULT_VOICE}|{lang}|{phrase}".encode()).hexdigest()[:12]
            f = ACK_DIR / f"{lang}_{h}.pcm"
            try:
                if f.exists() and f.stat().st_size > 1000:
                    out.append(f.read_bytes()); continue
                pcm = b"".join(Tts(self.key, lang)(phrase))
                ACK_DIR.mkdir(parents=True, exist_ok=True)
                f.write_bytes(pcm)
                out.append(pcm)
            except Exception as e:                           # noqa: BLE001
                logger.warning("[ACK] cannot prepare %r: %s", phrase, e)
        self.acks[lang] = out
        logger.info("[ACK] %d short acks ready for %s (%s)", len(out), lang,
                    ", ".join("%.2f s" % (len(p) / BYTES_PER_S) for p in out))

    def ack_pcm(self) -> bytes:
        import random
        pcms = self.acks.get(self.lang) or []
        return random.choice(pcms) if pcms else b""

    def _muted(self) -> bool:
        return self.busy or time.monotonic() < self.mute_until

    WARM = True                   # keep a warm streaming session (WarmASR)
    MIC_BACKOFF = (1.0, 30.0)    # reopen delay after a drop: 1 s, doubling, at most 30 s
    MIC_OK_S = 10.0               # a mic that ran this long was fine: the backoff and the failure count start over
    MIC_FAILS_ERROR = 3           # this many quick failures in a row -> reported as an error on /status

    def _loop(self):
        """11-28 17:36 / 17:44: the HK MIC's USB hub port drops out (dmesg "usb 1-1.2-port4: cannot reset (err = -71)
        ... Maybe the USB cable is bad?", the first time right when the legs took torque) and arecord ends.  That is a
        hardware fault to fix at the cable / hub power; until then listening must not silently die: every drop is
        logged loudly and counted (/status mic_drops), and arecord is reopened when the card is back."""
        mic = None
        calibrated = False
        backoff, fails = self.MIC_BACKOFF[0], 0
        if self.opus_ok is None:
            threading.Thread(target=self._check_opus, daemon=True).start()
        if not self.acks.get(self.lang):
            threading.Thread(target=self.prepare_acks, args=(self.lang,), daemon=True).start()
        if self.WARM:
            self.warm = WarmASR(self._new_asr)
        try:
            while not self._stop.is_set():
                t_open = time.monotonic()
                try:
                    mic = Mic()
                    if not calibrated:
                        calibrated = self._calibrate(mic)
                    if calibrated:
                        self._listen(mic)
                except OSError as e:                         # arecord could not even be started
                    logger.warning("[MIC] cannot start arecord: %s", e)
                finally:
                    if mic is not None:
                        mic.close(); mic = None
                if self._stop.is_set():
                    break
                if time.monotonic() - t_open > self.MIC_OK_S:
                    backoff, fails = self.MIC_BACKOFF[0], 0
                    if self.error.startswith("mic"):
                        self.error = ""
                fails += 1
                self.mic_drops += 1
                logger.warning("[MIC] 麦克风流断了: arecord on %s ended (drop #%d, %d in a row; `dmesg | grep usb` "
                               "shows a USB port reset / bad cable), reopening in %.0f s", CARD, self.mic_drops, fails,
                               backoff)
                if fails >= self.MIC_FAILS_ERROR:
                    self.error = f"mic keeps failing ({fails} times in a row, card {CARD}): USB cable / hub power?"
                    logger.error("[MIC] 【麦克风掉线】%s", self.error)
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, self.MIC_BACKOFF[1])
        except Exception as e:                               # noqa: BLE001
            self.error = f"listen loop: {e}"
            logger.error("[LISTEN] %s", self.error, exc_info=True)
        finally:
            if mic is not None:
                mic.close()
            if self.warm is not None:
                self.warm.close(); self.warm = None
            self.listening = False
            self.asr_open = False

    def _check_opus(self):
        """PyAV loaded and the Opus encoder works?  Without it every one-shot clip goes up as WAV (lamp 09-30: across the
        border ~7x slower, 1.5 s -> 10.6 s).  Checked once per process, loudly."""
        try:
            n = len(encode_opus(b"\x00\x00" * (RATE // 2), RATE, 32000))
            self.opus_ok = n > 0
            logger.info("[OPUS] PyAV Opus encoder OK (0.5 s silence -> %d bytes)", n)
        except Exception as e:                               # noqa: BLE001
            self.opus_ok = False
            logger.error("[OPUS] NOT available, one-shot ASR will upload WAV (much slower across the border): %s", e)

    def _calibrate(self, mic) -> bool:
        """The lamp's calibrate_vad: sample CALIB_S of room noise (frames while the robot talks are skipped), up to
        CALIB_TRIES times while the window is polluted by a spike; an untrusted sample (dead mic) never changes the
        threshold; a clamped / polluted one is only an upper estimate (the live noise floor takes over).
        Returns False when the mic stream ended."""
        tries = []
        for attempt in range(CALIB_TRIES):
            levels, got = [], 0
            while got < CALIB_S * BYTES_PER_S and not self._stop.is_set():
                chunk = mic.read()
                if not chunk:
                    logger.warning("[VAD] mic stream ended during calibration")
                    return False
                if self._muted():
                    continue
                levels.append(rms(chunk)); got += len(chunk)
            if self._stop.is_set():
                return False
            r = vad_compute(levels, margin=VAD_MARGIN, floor_min=VAD_FLOOR, ceiling=VAD_CEILING)
            tries.append(r)
            if not polluted(r, POLLUTED_RATIO):
                break
            logger.warning("[VAD] calibration window polluted (median %.0f / P90 %.0f), retry %d/%d",
                           r["median"], r["p90"], attempt + 1, CALIB_TRIES)
        chosen = vad_pick(tries, POLLUTED_RATIO)
        for bad, why in chosen["rejected"]:
            logger.warning("[VAD] calibration sample dropped (median %.0f / P90 %.0f / %d frames): %s",
                           bad.get("median", 0.0), bad.get("p90", 0.0), bad.get("samples", 0), why)
        best = chosen["best"]
        # 11-28 17:49: this HK MIC is near digital silence in a quiet room (RMS median 1.8, below the lamp's 2.0 "dead"
        # line, the lamps' analog mics never go under ~200).  Bytes arrive and they are not mostly exact zeros -> a quiet
        # room, not a dead mic: keep the floor threshold, warn, no /status error.  (17:46: speech came in at RMS 400~2900.)
        if best is None and tries and all(r.get("samples") and r.get("zero_ratio", 1.0) < VC_DEAD_ZERO for r in tries):
            logger.warning("[VAD] the room is near digital silence (median %.1f): threshold stays at %.0f",
                           tries[-1].get("median", 0.0), self.vad_base)
            self.calib = dict(ok=True, quiet_mic=True, median=round(tries[-1].get("median", 0.0), 1),
                              p90=round(tries[-1].get("p90", 0.0), 1), frames=tries[-1].get("samples", 0),
                              threshold=round(self.vad_base), clamped=False, suspect=False, tries=len(tries))
            self.gate = VadGate(self.vad_base, False)
            return True
        if best is None:
            logger.error("[VAD] 【麦克风没出数】all %d calibration samples untrusted, threshold kept at %.0f "
                         "(card %s busy or the mic gives zeros?)", len(tries), self.vad_base, CARD)
            self.error = "VAD calibration untrusted (mic gives no data?)"
            self.calib = dict(ok=False, tries=len(tries), threshold=round(self.vad_base))
        else:
            self.vad_base = best["threshold"]
            self.calib_suspect = bool(best.get("clamped") or polluted(best, POLLUTED_RATIO))
            self.calib = dict(ok=True, median=round(best["median"]), p90=round(best["p90"]), frames=best["samples"],
                              threshold=round(best["threshold"]), clamped=bool(best["clamped"]),
                              suspect=self.calib_suspect, tries=len(tries))
            logger.info("[VAD] calibrated: median %.0f / P90 %.0f / %d frames -> threshold %.0f%s", best["median"],
                        best["p90"], best["samples"], best["threshold"],
                        " (CLAMPED / suspect: the live noise floor will decide)" if self.calib_suspect else "")
            if best["clamped"]:
                logger.error("[VAD] 【环境太吵】threshold above the ceiling %.0f, clamped: normal speech may not trigger",
                             VAD_CEILING)
        self.gate = VadGate(self.vad_base, self.calib_suspect)
        return True

    def _listen(self, mic):
        """lamp listen_once, continuous: the cloud is touched only between a VAD start and its end"""
        g = self.gate
        asr = col = None
        got = 0
        thr_logged = g.threshold()
        logger.info("[VAD] listening: threshold %.0f, no ASR session until someone speaks", thr_logged)
        try:
            while not self._stop.is_set():
                chunk = mic.read()
                if not chunk:
                    logger.warning("[LISTEN] mic stream ended"); break
                got += len(chunk)
                if got > self.MIC_OK_S * BYTES_PER_S and self.error.startswith("mic"):
                    logger.info("[MIC] the mic works again, error cleared: %s", self.error)
                    self.error = ""
                if self._muted():
                    # the robot talks: whatever was being recorded has its own voice in it -> thrown away whole
                    if g.started:
                        logger.info("[VAD] the robot started talking during a recording, %.1f s thrown away",
                                    g.t - g.began)
                        asr = self._close_asr(asr)
                    g.reset()
                    continue
                if self.warm is not None and not g.started:
                    self.warm.ensure()                       # cheap check; (re)opens in the background
                ev = g.push(chunk)
                thr = g.threshold()
                if thr_logged and abs(thr - thr_logged) / thr_logged >= 0.25:
                    logger.info("[VAD] threshold %.0f -> %.0f (noise floor %.0f, calibrated %.0f)", thr_logged, thr,
                                g.noise.floor, g.base)
                    thr_logged = thr
                if ev is None:
                    continue
                kind = ev[0]
                if kind == "start":
                    asr, col = self._open_asr(ev[1], g, thr)
                elif kind == "feed":
                    if asr is not None:
                        asr.feed(ev[1])
                        while asr.poll() is not None:
                            pass
                elif kind == "short":
                    logger.info("[VAD] only %.2f s of sound, ignored (click / cough)", ev[1])
                    asr = self._close_asr(asr)
                elif kind == "end":
                    t_spoken = time.monotonic() - (g.t - g.last_voice)   # when the voice actually stopped
                    text = self._finish_utterance(asr, col, bytes(g.captured), ev[1], g, thr)
                    asr = col = None
                    g.reset()
                    self._dispatch(text, t_spoken)
        finally:
            self._close_asr(asr)

    def _new_asr(self):
        # 12-07 optional VOICE_ASR_MODEL (unset = streaming_asr picks by language, as before): robot No. 4's HK MIC
        # (hardware noise suppression) got '' from paraformer-realtime-v2 on every turn, only the one-shot fallback
        # recognised (+2..3 s); the LeLamp's DSP mic had the same and only fun-asr-realtime coped.  Thai keeps gummy.
        model = ASR_MODEL if ASR_MODEL and not (self.lang or "zh").lower().startswith("th") else ""
        return create_asr(StreamingASRConfig(api_key=self.key, language=self.lang, model=model))

    def _open_asr(self, frames, g, thr):
        self.sessions += 1
        self.asr_open = True
        t0 = time.monotonic()
        asr, col = self.warm.take() if self.warm is not None else (None, None)
        how = "warm"
        if asr is None:
            how = "cold"
            try:
                asr = self._new_asr()
                col = ResultCollector(asr)
                asr.start()
            except Exception as e:                           # noqa: BLE001
                logger.warning("[ASR] streaming session failed to open (%s), this clip goes to the one-shot model", e)
                self.asr_open = False
                return None, None
        for f in frames:
            asr.feed(f)
        logger.info("[VAD] speech start: RMS %.0f >= threshold %.0f (noise floor %.0f), session #%d %s (%s, %.2f s), "
                    "pre-roll %d frames (%.0f ms) sent", g.trigger_level, thr, g.noise.floor, self.sessions,
                    getattr(asr, "model", "?"), how, time.monotonic() - t0, g.preroll_n, g.preroll_n * 60)
        return asr, col

    def _close_asr(self, asr):
        close_later(asr)
        self.asr_open = False
        return None

    def _finish_stream(self, asr, col, pcm):
        """streaming text, with the hedge: final not back after FINISH_HEDGE_S -> the one-shot model on the same clip
        runs in parallel (pick_better still decides).  Fast path: every sentence already final -> no finish wait."""
        if col is not None and col.done and not col.partial and col.t_final >= time.monotonic() - SILENCE_TO_END:
            close_later(asr)
            return col.text(), "already final", None
        box = {}

        def fin():
            try:
                box["fin"] = asr.finish() or ""
            except Exception as e:                           # noqa: BLE001
                box["err"] = e
        th = threading.Thread(target=fin, daemon=True); th.start()
        th.join(FINISH_HEDGE_S)
        hedge = None
        if th.is_alive() and self.verifier is not None:
            logger.warning("[ASR] streaming final not back after %.1f s, one-shot model in parallel", FINISH_HEDGE_S)
            hedge = {}

            def one():
                hedge["text"] = (self.verifier.transcribe(pcm) or "").strip()
            hedge["th"] = threading.Thread(target=one, daemon=True); hedge["th"].start()
        th.join(10.0)
        if "err" in box:
            logger.warning("[ASR] streaming finish failed: %s", box["err"])
        if asr.error:
            logger.warning("[ASR] streaming session error: %s", asr.error)
        close_later(asr)
        stream = (col.text() if col is not None else "") or box.get("fin", "").strip()
        return stream, "finish", hedge

    def _finish_utterance(self, asr, col, pcm: bytes, reason: str, g, thr) -> str:
        import numpy as np
        self.utterances += 1
        a = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], dtype="<i2")
        dur = len(a) / float(RATE)
        u_rms = int(np.sqrt((a.astype(np.float64) ** 2).mean())) if len(a) else 0
        peak = int(np.abs(a).max()) if len(a) else 0
        logger.info("[VAD] utterance: %.2f s, RMS %d, peak %d, threshold %.0f, end=%s", dur, u_rms, peak, thr, reason)
        t0 = time.monotonic()
        stream, how, hedge = "", "no session", None
        if asr is not None:
            stream, how, hedge = self._finish_stream(asr, col, pcm)
        self.asr_open = False
        t_stream = time.monotonic() - t0
        logger.info("[ASR] streaming %r (%s, uploaded PCM %.0f KB, %.2f s)", stream, how, len(pcm) / 1024.0, t_stream)
        one, upload = "", ("", 0)
        if len(stream) < VERIFY_BELOW and self.verifier is not None:
            if hedge is not None:
                hedge["th"].join(25.0)
                one = hedge.get("text", "")
            else:
                one = (self.verifier.transcribe(pcm) or "").strip()
            upload = getattr(self.verifier, "last_upload", ("", 0))
            logger.info("[ASR] one-shot %r (uploaded %s %.1f KB)", one, upload[0] or "-", upload[1] / 1024.0)
        text = pick_better(stream, one, VERIFY_BELOW).strip()
        used = "none" if not text else ("stream" if text == stream else "oneshot")
        total = time.monotonic() - t0
        self.last_utt = dict(at=time.strftime("%H:%M:%S"), seconds=round(dur, 2), rms=u_rms, peak=peak,
                             threshold=round(thr), end=reason, stream=stream, oneshot=one, used=used, text=text,
                             upload=dict(stream_pcm_kb=round(len(pcm) / 1024.0, 1), oneshot_format=upload[0],
                                         oneshot_kb=round(upload[1] / 1024.0, 1)),
                             asr_s=round(total, 2), stream_finish_s=round(t_stream, 2), stream_how=how)
        logger.info("[ASR] used %s: %r  (recognition %.2f s after the end of speech)", used, text, total)
        return text

    def _dispatch(self, text: str, t_spoken=None):
        if not text:
            return
        if self.busy:
            logger.info("[ASR] dropped (a turn is already running): %s", text)
            return
        if not self.wanted(text):
            logger.info("[ASR] ignored (no wake word): %s", text)
            self.ignored = text
            return
        logger.info("[ASR] %s", text)
        self.busy = True                                     # set here: the next chunks are muted
        threading.Thread(target=self.turn, args=(text,), daemon=True,
                         kwargs=dict(ack=True, t_spoken=t_spoken, t_text=time.monotonic())).start()

    def say(self, text: str, ack: bool = False) -> dict:
        """/say (typed test turn): refused while the robot talks or someone is speaking to it (11-28: a test turn must
        never cut into the user's conversation)"""
        g = self.gate
        if self.busy or (g is not None and g.started):
            logger.info("[SAY] refused, %s: %r", "a turn is running" if self.busy else "someone is speaking", text[:40])
            return {"ok": False, "msg": "busy"}
        return self.turn(text, ack=ack)

    def photo(self) -> dict:
        r = vision.capture()
        self.last_photo = r
        return r

    def look(self, question: str = "", lang: str | None = None, speak: bool = False, name: str = "") -> dict:
        """/recognize: a new photo (or an earlier one by name) -> the vision model's text; speak=True also says it aloud
        (skipped, not queued, while the robot is talking or someone is speaking to it)"""
        lang = lang if lang in LANG_RULE else self.lang
        if name:
            p = vision.photo_path(name)
            if p is None:
                return {"ok": False, "msg": "no such photo"}
            ph = {"ok": True, "name": p.name, "path": str(p)}
        else:
            ph = self.photo()
            if not ph.get("ok"):
                return ph
        r = vision.recognize(self.key, Path(ph["path"]).read_bytes(), question, lang)
        r.update(name=ph["name"], question=question or vision.ASK.get(lang, vision.ASK["zh"]), spoken=False)
        self.last_vision = {k: r.get(k) for k in ("ok", "name", "text", "msg", "ms", "question")}
        if r.get("ok") and speak and r.get("text"):
            g = self.gate
            if self.busy or (g is not None and g.started):
                r["spoken_msg"] = "busy"
            else:
                r["spoken"] = True
                q = question or {"zh": "你看到了什么？", "en": "What do you see?", "th": "เห็นอะไร"}.get(lang, "你看到了什么？")
                threading.Thread(target=self.turn, args=(q,), kwargs=dict(fixed=r["text"]), daemon=True).start()
        return r

    def wanted(self, text: str) -> bool:
        """the robot's name in the sentence, or still inside the follow-up window of the last reply"""
        return called_by_name(text) or time.monotonic() < self.mute_until + FOLLOW_S

    def status(self) -> dict:
        return dict(listening=self.listening, busy=self.busy, lang=self.lang, key=bool(self.key), turns=self.turns,
                    heard=self.heard, said=self.said, error=self.error, last=self.last_metrics, bot_name=BOT_NAME,
                    phone_brain=dict(url=self.phone.url, usable=self.phone.usable), card=CARD, llm=LLM_MODEL,
                    wake=list(WAKE_WORDS), ignored=self.ignored,
                    follow_up_s=round(max(0.0, self.mute_until + FOLLOW_S - time.monotonic()), 1),
                    vad=self.vad_status(), last_utt=self.last_utt, opus=self.opus_ok,
                    camera=vision.camera_device(), last_photo={k: self.last_photo.get(k) for k in ("ok", "name", "msg")},
                    last_vision=self.last_vision, vl_model=vision.VL_MODEL)

    def vad_status(self) -> dict:
        g = self.gate
        return dict(threshold=round(g.threshold()) if g else round(self.vad_base),
                    noise_floor=round(g.noise.floor) if g else None, level=round(g.level) if g else None,
                    hearing=bool(g and g.started), asr_open=self.asr_open, sessions=self.sessions,
                    utterances=self.utterances, calib=self.calib, mic_drops=self.mic_drops,
                    warm_ready=bool(self.warm and self.warm.ready), warm_opened=self.warm.opened if self.warm else 0,
                    silence_to_end=SILENCE_TO_END, acks=len(self.acks.get(self.lang) or []))


V = Voice()


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_OPTIONS(self):
        self._send(200, {})

    def _send_file(self, p: Path):
        b = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "max-age=86400")      # a photo name never changes content
        self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/status"):
            self._send(200, V.status())
        elif path == "/photos":
            self._send(200, {"ok": True, "photos": vision.list_photos(30), "camera": vision.camera_device()})
        elif path.startswith("/photo/"):
            p = vision.photo_path(path[len("/photo/"):])
            self._send_file(p) if p else self._send(404, {"ok": False, "msg": "no such photo"})
        else:
            self._send(404, {"ok": False})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            body = {}
        if self.path == "/start":
            self._send(200, V.start(body.get("lang", V.lang)))
        elif self.path == "/stop":
            self._send(200, V.stop())
        elif self.path == "/say":
            t = (body.get("text") or "").strip()
            self._send(200, V.say(t, bool(body.get("ack", False))) if t else {"ok": False, "msg": "empty"})
        elif self.path == "/phone_brain":
            V.phone.set_url(body.get("url", "")); self._send(200, {"ok": True})
        elif self.path == "/photo":
            self._send(200, V.photo())
        elif self.path == "/recognize":
            self._send(200, V.look(str(body.get("question") or "").strip()[:200], body.get("lang"),
                                   bool(body.get("speak", False)), str(body.get("name") or "")))
        else:
            self._send(404, {"ok": False})

    def log_message(self, *a):
        pass


def resume(v) -> dict:
    """it was listening before the restart -> listen again (the boot default stays OFF: no state file = off)"""
    st = load_state()
    if not st.get("listening"):
        return {"ok": True, "msg": "not resumed"}
    r = v.start(st.get("lang", "zh"))
    logger.info("[STATE] it was listening before the restart (%s) -> resumed: %s", STATE_FILE, r)
    return r


def set_card_volume() -> None:
    """12-07 robot No. 4: its USB "HK MIC" card comes up with the PCM playback at 0 of 999, which is MUTE (closed-loop test:
    nothing audible at 0, the reply transcribed word for word at 999); robot No. 2's card started at 100 %.  Optional:
    VOICE_CARD_VOLUME (e.g. "100%") sets the card's 'PCM' control at start; unset = the card is left as it is."""
    vol = os.environ.get("VOICE_CARD_VOLUME", "").strip()
    if not vol:
        return
    card = CARD.split("CARD=", 1)[1].split(",", 1)[0] if "CARD=" in CARD else CARD.split(":", 1)[-1].split(",", 1)[0]
    r = subprocess.run(["amixer", "-c", card, "sset", "PCM", vol], capture_output=True, text=True)
    level = [l.strip() for l in r.stdout.splitlines() if "Playback" in l and "[" in l][-1:]
    if r.returncode != 0:
        logger.error("[VOLUME] amixer -c %s sset PCM %s failed (%d): %s", card, vol, r.returncode, r.stderr.strip()[:200])
    else:
        logger.info("[VOLUME] card %s PCM playback set to %s: %s", card, vol, level[0] if level else "?")


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger(); root.setLevel(logging.INFO)
    fh = RotatingFileHandler(LOG_DIR / "voice.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"); fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    root.addHandler(fh); root.addHandler(sh)
    logger.info("robot2 voice on :%d, card %s, llm %s, key %s, listening OFF until /start", PORT, CARD, LLM_MODEL,
                "present" if V.key else "MISSING")
    set_card_volume()
    if V.key:
        from lelamp_httpclient import KeepAlive
        cs = [client(V.key, n) for n in ("llm", "tts", "tts2")]
        for c in cs:
            threading.Thread(target=c.warmup, daemon=True).start()
        KeepAlive(cs, interval=150.0).start()                # re-handshake while idle (no API call, no cost)
    resume(V)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
