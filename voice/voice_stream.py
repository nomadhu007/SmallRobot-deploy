# -*- coding: utf-8 -*-
"""
语音聊天的流式一轮 (2026-10-26)。

为什么要有这个模块
------------------
K1 机器人麦克风那条语音路径原来是全串行的 (chat_service.chat_voice):
    等大模型写完整段 (实测 2.7~6.9 s) -> 整段交给阿里 TTS 等全部音频收完 (2.1~7.1 s) -> 才开始播
10-14 下午 4 轮实测: 识别出一句话到机器人开口要 6~13 s。用户: "聊天反应太慢"。

用户进一步要求 (10-26): 参考 JujiVoiceChatApp, 让手机控制 App 跑大模型 (可以是本地模型),
**合成也放到手机上** (sherpa 本地 TTS, 中文 RTF≈0.1, 不用等网络), 流式传给机器人播放。
阿里 TTS 每句首包实测 1.6~2.2 s (10-26 机器人上量的), 手机本地合成能把这段省掉。

一轮的两条路
------------
1. 手机大脑 (首选)
     机器人 POST {phone}/v1/voice_turn  {messages, language, max_tokens}
     手机流式回帧: 文字增量 + 每句的 16 kHz PCM, 机器人收到音频就写进 aplay。
     手机说"这门语言我合成不了"(header 里 tts=false) 时, 机器人拿 'S' 帧里的句子自己合成。
2. 云端 (手机没开 / 连不上 / 中途断)
     机器人自己: 云端大模型流式 -> 分句 -> 阿里 TTS 以 PCM 流式合成 -> 边收边写 aplay。
     某句 PCM 流式失败 -> 用原来的整句合成链 (阿里 mp3 / edge / espeak) 兜底这一句。
两条路都**阻塞到声音放完**才返回: voice_worker 靠这个决定什么时候重新开麦,
返回早了机器人会把自己说的话录进去。

手机连不上时标记 DOWN_S 秒不再尝试, 免得每句话都先白等一个连接超时。

帧格式 (手机 -> 机器人, HTTP 响应体里连续排列)
    1 字节类型 + 4 字节大端长度 + 载荷
    H  JSON  {"sample_rate":16000,"channels":1,"format":"s16le","tts":true,"llm":"..."}
    T  UTF-8 文字增量
    S  UTF-8 一句话的全文 (这句的音频紧随其后)
    A  PCM 字节 (s16le, header 里的采样率/声道)
    F  UTF-8 一句话 —— 手机这句合成失败了, 请机器人自己合成 (不能让这句沉默)
    E  JSON  {"reply": "...", "metrics": {...}}     正常结束
    X  JSON  {"msg": "..."}                          出错结束
"""
from __future__ import annotations

import json
import logging
import unicodedata
import queue
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional

logger = logging.getLogger("voice_stream")

PCM_RATE = 16000
# 一轮最多播多少秒。最后一道保险: 10-26 手机本地 Gemma 1B 复读 "你，你，你……" 合成出 130 s 音频,
# 机器人会念两分钟。手机端已有截断/复读检测, 这里防它们漏掉或别的来源出同样的问题。
MAX_TURN_AUDIO_S = 45.0
PCM_CHANNELS = 1
PCM_SAMPLE_BYTES = 2


# ═══════════════════════════════════════════════════════════════════════════
# PCM 播放
# ═══════════════════════════════════════════════════════════════════════════

class PcmSink:
    """
    一轮对话一个 aplay 进程, 原始 PCM 直接写 stdin —— 不转码、不落盘, 第一块数据到了就出声。
    整轮复用同一个进程: 每句再起一个 aplay 会有几十毫秒启动 + 句间咔哒声。

    设备用 plughw:0,0 (和 robot_service.speak 一致, 卡 0 是 USB 声卡); plug 层负责重采样。
    """

    def __init__(self, rate: int = PCM_RATE, channels: int = PCM_CHANNELS,
                 device: str = "plughw:0,0", cmd: Optional[list] = None):
        self.rate = rate
        self.channels = channels
        self._cmd = cmd or ["aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE",
                            "-r", str(rate), "-c", str(channels), "-"]
        self._proc: Optional[subprocess.Popen] = None
        self.first_write_t: Optional[float] = None
        self.bytes_written = 0
        self.broken = False
        self._odd = b""

    def write(self, data: bytes) -> None:
        if not data or self.broken:
            return
        data = self._odd + data                       # 保证按整样本写 (帧可能在样本中间切开)
        cut = len(data) - len(data) % (PCM_SAMPLE_BYTES * self.channels)
        data, self._odd = data[:cut], data[cut:]
        if not data:
            return
        if self._proc is None:
            try:
                self._proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except Exception as e:
                logger.error("[VOICE-STREAM] 启动 aplay 失败: %s", e)
                self.broken = True
                return
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
            if self.first_write_t is None:
                self.first_write_t = time.monotonic()
            self.bytes_written += len(data)
        except (BrokenPipeError, OSError) as e:
            err = b""
            try:
                err = self._proc.stderr.read(300) if self._proc.stderr else b""
            except Exception:
                pass
            logger.error("[VOICE-STREAM] aplay 写入失败: %s %s", e, err[:200])
            self.broken = True

    @property
    def seconds_written(self) -> float:
        return self.bytes_written / float(self.rate * self.channels * PCM_SAMPLE_BYTES)

    def finish(self, timeout: float = 120.0) -> None:
        """关闭输入并等 aplay 把缓冲里的声音放完。"""
        p = self._proc
        self._proc = None
        if p is None:
            return
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()

    def abort(self) -> None:
        p = self._proc
        self._proc = None
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass


def speakable(text: str) -> Optional[str]:
    """
    去掉表情等符号 (Unicode 类别 So/Cs/Sk), 没有任何可读文字 (字母/数字/汉字/泰文) 就返回 None。
    10-26 机器人上实测: 大模型回复结尾单独一个 "😄" 被切成一句, 合成不出音频, 两层兜底都报错。
    """
    if not text:
        return None
    t = "".join(ch for ch in text if unicodedata.category(ch) not in ("So", "Cs", "Sk")).strip()
    if not any(ch.isalnum() for ch in t):
        return None
    return t


# ═══════════════════════════════════════════════════════════════════════════
# 分句 (移植自 JujiVoiceChatApp util/SentenceSplitter.kt, 规则一致)
# ═══════════════════════════════════════════════════════════════════════════

_HARD = set("。！？!?\n；;")
_SOFT = set("，,、：:–—")


class SentenceSplitter:
    """
    把大模型 token 流切成"可以马上送去合成"的句子。
      · 中/英: 句末标点切; 英文句号后面跟空格才算句末 (避开 3.14 / e.g.)
      · 泰语: 没有句号, 按空格且累计够长切
      · 第一句尽量短: 遇到逗号就先发, 让第一个声音尽早出来 (整句合成, 第一句越长首音越晚)
      · 太长没标点就强切
    """

    def __init__(self, lang: str = "zh", first_max_len: int = 12):
        self.lang = (lang or "zh").lower()
        self.first_max_len = first_max_len
        self._buf = ""
        self.emitted = 0

    def feed(self, token: str) -> list:
        self._buf += token or ""
        out = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            s = self._buf[:cut].strip()
            self._buf = self._buf[cut:]
            if s:
                out.append(s)
                self.emitted += 1
        return out

    def flush(self) -> Optional[str]:
        s = self._buf.strip()
        self._buf = ""
        if not s:
            return None
        self.emitted += 1
        return s

    def _min_soft_len(self) -> int:
        return self.first_max_len if self.lang == "en" else 4

    def _find_cut(self) -> Optional[int]:
        s = self._buf
        n = len(s)
        if n == 0:
            return None
        for i, c in enumerate(s):
            if c in _HARD:
                return i + 1
            if (c == "." and i >= 1 and s[i - 1].isalnum() and i + 1 < n and s[i + 1] == " "
                    and not (i >= 2 and s[i - 2] == ".")):
                return i + 1
            if c in _SOFT and self.emitted == 0 and i + 1 >= self._min_soft_len():
                return i + 1
            if self.lang == "th" and c == " " and i >= (12 if self.emitted == 0 else 28):
                return i + 1
        if self.emitted == 0:
            hard_max = 24 if self.lang == "zh" else 48
        else:
            hard_max = 50 if self.lang == "zh" else 80
        if n > hard_max:
            sp = s.rfind(" ")
            return sp + 1 if sp > hard_max // 2 else hard_max
        return None


# ═══════════════════════════════════════════════════════════════════════════
# 帧协议
# ═══════════════════════════════════════════════════════════════════════════

FRAME_TYPES = set(b"HTSAFEX")
MAX_FRAME = 4 * 1024 * 1024


def encode_frame(kind: str, payload) -> bytes:
    if isinstance(payload, (dict, list)):
        payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    elif isinstance(payload, str):
        payload = payload.encode("utf-8")
    return kind.encode("ascii") + struct.pack(">I", len(payload)) + payload


class FrameReader:
    """增量解析: feed() 任意切块的字节, 拿出完整的 (类型, 载荷)。"""

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data: bytes) -> list:
        self._buf.extend(data)
        out = []
        while len(self._buf) >= 5:
            kind = self._buf[0]
            if kind not in FRAME_TYPES:
                raise ValueError(f"非法帧类型 0x{kind:02x}")
            (length,) = struct.unpack(">I", bytes(self._buf[1:5]))
            if length > MAX_FRAME:
                raise ValueError(f"帧过大 {length}")
            if len(self._buf) < 5 + length:
                break
            payload = bytes(self._buf[5:5 + length])
            del self._buf[:5 + length]
            out.append((chr(kind), payload))
        return out

    @property
    def pending(self) -> int:
        return len(self._buf)


# ═══════════════════════════════════════════════════════════════════════════
# 一轮的度量
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class TurnMetrics:
    t0: float = field(default_factory=time.monotonic)
    route: str = ""                        # phone / cloud / phone->cloud
    first_text: Optional[float] = None     # 第一段文字到达
    first_sentence: Optional[float] = None
    first_audio: Optional[float] = None    # 第一块音频写进 aplay
    end: Optional[float] = None
    sentences: int = 0
    audio_s: float = 0.0
    note: str = ""

    def mark(self, attr: str) -> None:
        if getattr(self, attr) is None:
            setattr(self, attr, time.monotonic())

    def _ms(self, t: Optional[float]) -> str:
        return "-" if t is None else f"{(t - self.t0):.2f}s"

    def summary(self) -> str:
        return (f"路线={self.route} 首字={self._ms(self.first_text)} 首句={self._ms(self.first_sentence)} "
                f"首音={self._ms(self.first_audio)} 总={self._ms(self.end)} 句数={self.sentences} "
                f"音频={self.audio_s:.1f}s{(' ' + self.note) if self.note else ''}")


# ═══════════════════════════════════════════════════════════════════════════
# 手机大脑
# ═══════════════════════════════════════════════════════════════════════════

class PhoneUnavailable(Exception):
    """在收到任何有效帧之前就失败 —— 可以安全地整轮改走云端。"""


class PhoneBusy(PhoneUnavailable):
    """手机明说"这一轮忙" (本地模型还在跑上一轮): 这一轮走云端, 但**不**把手机标记成不可用。"""


class PhoneBrainClient:
    CONNECT_TIMEOUT = 1.5    # 同一个局域网, 连不上就是没开
    FIRST_FRAME_TIMEOUT = 8.0
    READ_TIMEOUT = 20.0      # 两帧之间最长间隔 (本地模型偶尔会卡一下)
    DOWN_S = 30.0            # 失败后多久内不再尝试

    def __init__(self):
        self.url = ""
        self.down_until = 0.0
        self.last_error = ""

    def set_url(self, url: str) -> None:
        url = (url or "").strip().rstrip("/")
        if url != self.url:
            self.url = url
            self.down_until = 0.0
            logger.info("[VOICE-STREAM] 手机大脑地址: %s", url or "(未设置)")

    @property
    def usable(self) -> bool:
        return bool(self.url) and time.monotonic() >= self.down_until

    def mark_down(self, why: str) -> None:
        self.last_error = why
        self.down_until = time.monotonic() + self.DOWN_S
        logger.warning("[VOICE-STREAM] 手机大脑不可用 (%s), %.0fs 内改走云端", why, self.DOWN_S)

    def open_turn(self, messages: list, language: str, max_tokens: int):
        """建立请求, 返回 HTTP 响应对象 (还没读体)。连不上 -> PhoneUnavailable。"""
        body = json.dumps({"messages": messages, "language": language,
                           "max_tokens": max_tokens}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url + "/v1/voice_turn", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=self.CONNECT_TIMEOUT)
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            raise PhoneUnavailable(f"连接失败: {e}")
        if resp.status != 200:
            raise PhoneUnavailable(f"HTTP {resp.status}")
        return resp

    @staticmethod
    def iter_frames(resp, first_timeout: float, read_timeout: float) -> Iterator[tuple]:
        """从响应体里读帧。超时/断开抛 socket.timeout / OSError。"""
        reader = FrameReader()
        try:
            resp.fp.raw._sock.settimeout(first_timeout)      # http.client 的底层 socket
        except Exception:
            pass
        first = True
        while True:
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                if reader.pending:
                    raise OSError(f"连接在帧中间断开 (剩 {reader.pending} 字节)")
                return
            if first:
                first = False
                try:
                    resp.fp.raw._sock.settimeout(read_timeout)
                except Exception:
                    pass
            for fr in reader.feed(chunk):
                yield fr


# ═══════════════════════════════════════════════════════════════════════════
# 一轮
# ═══════════════════════════════════════════════════════════════════════════

class VoiceTurnRunner:
    """
    llm_stream:  callable(messages) -> 迭代 token 的生成器 (云端大模型)
    pcm_tts:     callable(text) -> 迭代 16 kHz PCM 块 (阿里 TTS 流式); 失败抛异常
    file_tts:    callable(text) -> 音频文件路径或 None (整句兜底链)
    play_file:   callable(path) -> bool
    sink_factory: callable() -> PcmSink   (单测注入假的)
    """

    def __init__(self, phone: PhoneBrainClient, llm_stream: Callable, pcm_tts: Callable,
                 file_tts: Callable, play_file: Callable,
                 sink_factory: Callable = PcmSink):
        self.phone = phone
        self.llm_stream = llm_stream
        self.pcm_tts = pcm_tts
        self.file_tts = file_tts
        self.play_file = play_file
        self.sink_factory = sink_factory

    # ── 入口 ──
    def run(self, messages: list, language: str, max_tokens: int) -> tuple:
        """阻塞到声音放完。返回 (回复全文, TurnMetrics)。"""
        m = TurnMetrics()
        reply = None
        if self.phone.usable:
            try:
                reply = self._run_phone(messages, language, max_tokens, m)
            except PhoneBusy as e:
                m.note = f"手机忙({e})"
            except PhoneUnavailable as e:
                self.phone.mark_down(str(e))
                m.note = f"手机不可用({e})"
        if reply is None:
            m.route = "phone->cloud" if m.note else "cloud"
            reply = self._run_cloud(messages, language, m)
        m.end = time.monotonic()
        logger.info("[VOICE-TURN] %s", m.summary())
        return reply, m

    # ── 手机 ──
    def _run_phone(self, messages: list, language: str, max_tokens: int, m: TurnMetrics) -> str:
        resp = self.phone.open_turn(messages, language, max_tokens)
        m.route = "phone"
        sink = None
        text_parts = []
        robot_tts = None          # 手机说这门语言合成不了 -> 机器人自己合成, 走一个后台合成线程
        got_any = False
        final_reply = None
        try:
            for kind, payload in PhoneBrainClient.iter_frames(
                    resp, PhoneBrainClient.FIRST_FRAME_TIMEOUT, PhoneBrainClient.READ_TIMEOUT):
                got_any = True
                if kind == "H":
                    hdr = json.loads(payload.decode("utf-8") or "{}")
                    rate = int(hdr.get("sample_rate", PCM_RATE))
                    sink = self.sink_factory(rate) if rate != PCM_RATE else self.sink_factory()
                    m.note = f"手机 LLM={hdr.get('llm', '?')} TTS={'手机' if hdr.get('tts') else '机器人'}"
                    if not hdr.get("tts", True):
                        robot_tts = _SentenceSynth(self, sink, m)
                elif kind == "T":
                    m.mark("first_text")
                    text_parts.append(payload.decode("utf-8", "replace"))
                elif kind == "S":
                    m.mark("first_sentence")
                    m.sentences += 1
                    if robot_tts is not None:
                        robot_tts.put(payload.decode("utf-8", "replace"))
                elif kind == "F":
                    if sink is None:
                        sink = self.sink_factory()
                    if robot_tts is None:
                        robot_tts = _SentenceSynth(self, sink, m)
                    robot_tts.put(payload.decode("utf-8", "replace"))
                    m.note += " 手机合成失败一句,机器人补"
                elif kind == "A":
                    if sink is None:
                        sink = self.sink_factory()
                    if sink.seconds_written >= MAX_TURN_AUDIO_S:
                        m.note += f" 音频超过{MAX_TURN_AUDIO_S:.0f}s已截断"
                        logger.warning("[VOICE-STREAM] 本轮音频超过 %.0fs, 截断", MAX_TURN_AUDIO_S)
                        break
                    sink.write(payload)
                    if sink.first_write_t is not None and m.first_audio is None:
                        m.first_audio = sink.first_write_t
                elif kind == "E":
                    info = json.loads(payload.decode("utf-8") or "{}")
                    final_reply = info.get("reply")
                    pm = info.get("metrics") or {}
                    if pm:
                        m.note += " 手机端:" + ",".join(f"{k}={v}" for k, v in pm.items())
                    break
                elif kind == "X":
                    info = json.loads(payload.decode("utf-8") or "{}")
                    if info.get("busy") and not text_parts:
                        raise PhoneBusy(info.get("msg", "手机忙"))
                    raise RuntimeError(info.get("msg", "手机报错"))
        except PhoneUnavailable:
            raise
        except Exception as e:
            spoke = bool(text_parts) or (sink is not None and sink.bytes_written > 0)
            if not got_any or not spoke:
                # 还一个字没说 (例如手机上大模型没加载好, 只发了 H 就报 X): 整轮改走云端, 不能让机器人哑着
                raise PhoneUnavailable(f"开口前就出错: {e}")
            # 已经说了一部分: 不换路重来 (会把前半句再说一遍), 记下来就结束这一轮
            logger.warning("[VOICE-STREAM] 手机中途出错, 本轮到此为止: %s", e)
            m.note += f" 中途出错({e})"
            self.phone.mark_down(f"中途出错: {e}")
        finally:
            try:
                resp.close()
            except Exception:
                pass
            if robot_tts is not None:
                robot_tts.close_and_wait()
            if sink is not None:
                m.audio_s = sink.seconds_written
                sink.finish()
        return (final_reply if final_reply is not None else "".join(text_parts)).strip()

    # ── 云端 ──
    def _run_cloud(self, messages: list, language: str, m: TurnMetrics) -> str:
        sink = self.sink_factory()
        synth = _SentenceSynth(self, sink, m)
        splitter = SentenceSplitter(language)
        parts = []
        try:
            for tok in self.llm_stream(messages):
                if not tok:
                    continue
                m.mark("first_text")
                parts.append(tok)
                for s in splitter.feed(tok):
                    m.mark("first_sentence")
                    m.sentences += 1
                    synth.put(s)
            tail = splitter.flush()
            if tail:
                m.mark("first_sentence")
                m.sentences += 1
                synth.put(tail)
        except Exception as e:
            logger.error("[VOICE-STREAM] 云端大模型流式出错: %s", e)
        finally:
            synth.close_and_wait()
            m.audio_s = sink.seconds_written
            sink.finish()
        return "".join(parts).strip()


class _SentenceSynth:
    """
    机器人侧逐句合成 + 播放的后台线程: 句子进来就合成, 第一块 PCM 到了就写 aplay;
    这句合成的同时上一句在播 (aplay 自己有缓冲, 写入很快返回)。
    某句 PCM 流式失败 -> 整句合成链兜底这一句 (需要先把 aplay 放完、关掉, 再播文件, 再继续)。
    """

    def __init__(self, runner: VoiceTurnRunner, sink: PcmSink, m: TurnMetrics):
        self.r = runner
        self.sink = sink
        self.m = m
        self.q: queue.Queue = queue.Queue()
        self.th = threading.Thread(target=self._loop, name="voice-synth", daemon=True)
        self.th.start()

    def put(self, sentence: str) -> None:
        s = speakable(sentence)
        if s is not None:
            self.q.put(s)

    def close_and_wait(self, timeout: float = 180.0) -> None:
        self.q.put(None)
        self.th.join(timeout)

    def _loop(self) -> None:
        while True:
            s = self.q.get()
            if s is None:
                return
            if self.sink.seconds_written >= MAX_TURN_AUDIO_S:
                logger.warning("[VOICE-STREAM] 本轮音频超过 %.0fs, 后面的句子不再合成", MAX_TURN_AUDIO_S)
                continue
            ok = False
            try:
                for pcm in self.r.pcm_tts(s):
                    self.sink.write(pcm)
                    if self.sink.first_write_t is not None and self.m.first_audio is None:
                        self.m.first_audio = self.sink.first_write_t
                    ok = True
            except Exception as e:
                logger.warning("[VOICE-STREAM] PCM 流式合成失败, 这句改用整句合成兜底: %s (%s)", e, s[:20])
            if ok:
                continue
            try:
                path = self.r.file_tts(s)
                if path:
                    self.sink.finish()                 # 先把前面的放完, 再占声卡播这一句
                    if self.m.first_audio is None:
                        self.m.first_audio = time.monotonic()
                    self.r.play_file(path)
                else:
                    logger.error("[VOICE-STREAM] 整句合成也失败, 这句跳过: %s", s[:30])
            except Exception as e:
                logger.error("[VOICE-STREAM] 兜底合成异常: %s", e)
