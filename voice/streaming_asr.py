#!/usr/bin/env python3
"""
流式 ASR：边说边传、边传边出文字。

为什么要它
----------
原来的链路是「录完整句 → 整段上传 Whisper → 等结果」：

    静音判定 700ms  +  Whisper 上传识别 1~3s   = 说完后 2~4 秒才有文字

而流式 ASR 在你还在说的时候就已经在识别了，实测（阿里 paraformer-realtime-v2，
2.83 秒中文音频、60ms 一包实时推送）：

    task-started   @0.81s
    "你好"          @1.50s   ← 音频才推了 0.7 秒就出首字
    "你好，今天"     @2.74s
    最终文本        @3.91s   ← 音频 3.6s 推完，说完后约 0.3s 出结果

人感知到的延迟是「最后一个字 → 第一个音」，所以这一段从 2~4s 降到 ~0.3s
是整条链路上收益最大的一处改动。

设计
----
* Provider 可插拔：换供应商只要再实现一个 StreamingASR 子类。
* 对上层是**同步**接口（voice_worker 是同步循环），内部用后台线程跑 asyncio，
  调用方只管 feed(pcm) / 读 partial / final，不需要理解 async。
* 不缓存整段音频：喂进来就发走，内存占用与说话长度无关。

供应商现状（2026-08-25 实测，key 为阿里百炼）
-------------------------------------------
    paraformer-realtime-v2   可用，中文；**不支持泰语**
    paraformer-realtime-v1   可用
    gummy-realtime-v1        可用，多语言（泰语走这条）
    fun-asr-realtime         可用
    qwen3-asr-flash          WebSocket 通道 **不存在**（ModelNotFound）——
                             它是 HTTP 多模态接口上的模型，只能整段识别，
                             不要在这里用。
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("streaming_asr")

DASHSCOPE_WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference/"

# 每包音频时长。60ms 是小智用的粒度：包够小所以延迟低，
# 又不至于小到让每包的协议开销占比过高。
FRAME_MS = 60
SAMPLE_RATE = 16000
FRAME_BYTES = int(SAMPLE_RATE * FRAME_MS / 1000) * 2  # s16le 单声道


def asr_parameters(model: str, lang: str, sample_rate: int) -> dict:
    """
    按模型拼识别参数。**不同模型要的参数不一样，给错就静默返回空结果。**

    实测：gummy 只传 format/sample_rate 时能连上、能跑完整个流程、
    task-finished 也正常，但一个字都不返回 —— 不报错，就是空。
    必须带 source_language 和 transcription_enabled。

    source_language 用 "auto" 而不是写死 "th"：实测 auto 的输出连词间空格
    都保留（"สวัสดีครับ วันนี้..."），写死 th 反而把空格吃掉了。
    """
    params = {"format": "pcm", "sample_rate": sample_rate}
    if model.startswith("fun-asr"):
        # 12-07: fun-asr-realtime is the one realtime model that copes with a DSP mic (LeLamp 09-04, robot No. 4 12-07);
        # it needs the language given explicitly
        code = (lang or "zh").strip().lower().split("-")[0]
        params["language_hints"] = [code if code in ("zh", "en", "ja", "ko", "yue") else "zh"]
    if model.startswith("gummy"):
        # 显式指定语言, 不要用 "auto"。
        # 本地拿纯净音频测时 auto 没问题, 但真机是麦克风收空气传播的声音,
        # 信噪比低很多 —— 实测放泰语进去, auto 判成了中文, 输出一句莫名其妙的
        # 中文("那一个东西不对")。上层本来就知道要说哪国话, 没必要让它猜。
        code = (lang or "zh").strip().lower()
        code = {"zh-cn": "zh", "th-th": "th", "en-us": "en"}.get(code, code)
        if code not in ("zh", "th", "en", "ja", "ko", "yue"):
            code = "auto"
        params.update({
            "source_language": code,
            "transcription_enabled": True,
            "translation_enabled": False,
        })
    return params


def model_for_language(lang: str) -> str:
    """
    按语言选模型。

    paraformer 中文效果好但不支持泰语；gummy 是多语言的。
    选错的后果是泰语识别直接出乱码或空串，且不会报错。
    """
    l = (lang or "zh").strip().lower()
    if l.startswith("th"):
        return "gummy-realtime-v1"
    return "paraformer-realtime-v2"


@dataclass
class ASRResult:
    """一次识别结果。partial 会来很多次，final 只在句子结束时来一次。"""
    text: str = ""
    is_final: bool = False
    at: float = 0.0            # 相对会话开始的秒数


@dataclass
class StreamingASRConfig:
    api_key: str = ""
    language: str = "zh"
    model: str = ""                     # 空 = 按 language 自动选
    sample_rate: int = SAMPLE_RATE
    connect_timeout: float = 15.0
    # 从最后一次 feed 起，等最终结果的时间上限
    final_timeout: float = 8.0
    # 服务端识别不出任何文字时，是否也返回空串（否则抛错）
    allow_empty: bool = True


class StreamingASR(ABC):
    """流式 ASR 的最小接口。实现新供应商时继承它。"""

    @abstractmethod
    def start(self) -> None:
        """建立连接并开始一次识别会话。"""

    @abstractmethod
    def feed(self, pcm: bytes) -> None:
        """喂入 16k/单声道/s16le 的 PCM。可以随时调用，内部会切成小包。"""

    @abstractmethod
    def poll(self) -> Optional[ASRResult]:
        """取一条增量结果；没有就返回 None（非阻塞）。"""

    @abstractmethod
    def finish(self, timeout: Optional[float] = None) -> str:
        """告诉服务端说完了，等最终文本。返回识别到的完整文本。"""

    @abstractmethod
    def close(self) -> None:
        """无论成功失败都要调用，释放连接和线程。"""

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class DashScopeStreamingASR(StreamingASR):
    """
    阿里百炼实时 ASR（DashScope WebSocket 双工协议）。

    协议要点（实测确认）：
      1. 连接带 header  Authorization: bearer <key>
      2. 发 run-task(JSON) → 等 task-started，**在这之前发音频会被丢弃**
      3. 直接发二进制帧作为音频
      4. 发 finish-task(JSON) → 收若干 result-generated → task-finished
      5. 文本在 payload.output.sentence.text，
         payload.output.sentence.sentence_end 为 true 时是这句的最终结果
    """

    def __init__(self, config: StreamingASRConfig):
        self.cfg = config
        self.model = config.model or model_for_language(config.language)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._results: "queue.Queue[ASRResult]" = queue.Queue()
        self._audio: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._started = threading.Event()
        self._finished = threading.Event()
        self._error: Optional[str] = None
        self._final_text = ""
        self._t0 = 0.0
        self._closed = False
        self._pending = bytearray()

    # ── 对外同步接口 ────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread is not None:
            return
        self._t0 = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_loop, name="asr_ws", daemon=True)
        self._thread.start()
        if not self._started.wait(timeout=self.cfg.connect_timeout):
            err = self._error or "连接/启动超时"
            self.close()
            raise RuntimeError(f"流式 ASR 启动失败: {err}")

    def feed(self, pcm: bytes) -> None:
        if self._closed or not pcm:
            return
        # 攒够一帧再发：包太碎会放大协议开销，太大又会拖慢首字
        self._pending.extend(pcm)
        while len(self._pending) >= FRAME_BYTES:
            frame = bytes(self._pending[:FRAME_BYTES])
            del self._pending[:FRAME_BYTES]
            self._audio.put(frame)

    def poll(self) -> Optional[ASRResult]:
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None

    def finish(self, timeout: Optional[float] = None) -> str:
        if self._closed:
            return self._final_text
        # 把不足一帧的尾巴也发出去，否则最后半个字会丢
        if self._pending:
            self._audio.put(bytes(self._pending))
            self._pending.clear()
        self._audio.put(None)          # 结束信号 → 触发 finish-task
        self._finished.wait(timeout=timeout or self.cfg.final_timeout)
        # 把队列里剩下的结果也吸收掉，取最后一条非空文本
        while True:
            r = self.poll()
            if r is None:
                break
            if r.text:
                self._final_text = r.text
        return self._final_text

    def close(self) -> None:
        """
        关闭会话。

        注意顺序：先用 None 让 _sender 自然返回、会话正常收尾, 再等线程退出;
        只有线程赖着不走时才强停 event loop。
        反过来先 loop.stop() 会把正在 await 的 future 打断, 抛
        "Event loop stopped before Future completed" —— 结果虽然已经拿到了,
        但每次识别都往日志里塞一条异常, 而且连接不是干净关闭的。
        """
        if self._closed:
            return
        self._closed = True
        try:
            self._audio.put_nowait(None)
        except Exception:
            pass
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
            if t.is_alive():
                loop = self._loop
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(loop.stop)
                t.join(timeout=1.0)
        self._thread = None

    @property
    def error(self) -> Optional[str]:
        return self._error

    # ── 后台 asyncio ───────────────────────────────────────────────
    def _run_loop(self) -> None:
        try:
            asyncio.run(self._session())
        except Exception as e:
            self._error = repr(e)
            logger.error("ASR 会话异常: %s", e)
        finally:
            self._started.set()     # 失败也要放行 start()，否则调用方卡死
            self._finished.set()

    async def _session(self) -> None:
        import websockets

        self._loop = asyncio.get_running_loop()
        task_id = uuid.uuid4().hex
        # websockets >= 13 calls it additional_headers, older releases (Ubuntu 22.04 apt: 9.x) extra_headers
        try:
            major = int(str(getattr(websockets, "__version__", None) or getattr(getattr(websockets, "version", None), "version", "13")).split(".")[0])
        except ValueError:
            major = 13
        headers = {"Authorization": f"bearer {self.cfg.api_key}", "X-DashScope-DataInspection": "enable"}
        hdr_kw = "additional_headers" if major >= 13 else "extra_headers"
        async with websockets.connect(
            DASHSCOPE_WS_URL,
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            **{hdr_kw: headers},
        ) as ws:
            await ws.send(json.dumps({
                "header": {"action": "run-task", "task_id": task_id,
                           "streaming": "duplex"},
                "payload": {
                    "task_group": "audio", "task": "asr",
                    "function": "recognition",
                    "model": self.model,
                    "parameters": asr_parameters(
                        self.model, self.cfg.language, self.cfg.sample_rate),
                    "input": {},
                },
            }))

            started = asyncio.Event()
            reader = asyncio.create_task(self._reader(ws, started))
            try:
                await asyncio.wait_for(started.wait(),
                                       timeout=self.cfg.connect_timeout)
            except asyncio.TimeoutError:
                self._error = self._error or "等待 task-started 超时"
                reader.cancel()
                return
            self._started.set()

            await self._sender(ws, task_id)
            try:
                await asyncio.wait_for(reader, timeout=self.cfg.final_timeout)
            except asyncio.TimeoutError:
                logger.warning("等最终结果超时，用已有的增量结果")
                reader.cancel()

    async def _sender(self, ws, task_id: str) -> None:
        """把音频队列里的帧发出去；收到 None 就发 finish-task。"""
        loop = asyncio.get_running_loop()
        while True:
            frame = await loop.run_in_executor(None, self._audio.get)
            if frame is None:
                await ws.send(json.dumps({
                    "header": {"action": "finish-task", "task_id": task_id,
                               "streaming": "duplex"},
                    "payload": {"input": {}},
                }))
                return
            try:
                await ws.send(frame)
            except Exception as e:
                self._error = f"发送音频失败: {e}"
                return

    async def _reader(self, ws, started: asyncio.Event) -> None:
        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            header = ev.get("header", {}) or {}
            name = header.get("event", "")
            if name == "task-started":
                started.set()
            elif name == "result-generated":
                text, is_final = _extract_text(ev)
                if text or is_final:
                    if text:
                        self._final_text = text
                    self._results.put(ASRResult(
                        text=text, is_final=is_final,
                        at=time.monotonic() - self._t0))
            elif name == "task-finished":
                self._finished.set()
                return
            elif name == "task-failed":
                self._error = "%s: %s" % (header.get("error_code"),
                                          header.get("error_message"))
                logger.error("ASR 任务失败: %s", self._error)
                started.set()
                self._finished.set()
                return


def _extract_text(ev: dict) -> tuple:
    """
    从 result-generated 事件里取 (文本, 是否句末)。

    结构（实测）：payload.output.sentence.{text, sentence_end}
    多留一条 output.text 的后路，免得供应商换字段就整条链路哑掉。
    """
    payload = ev.get("payload") or {}
    out = payload.get("output") or {}

    # 字段随模型而不同, 而且 **gummy 会把两个字段一起返回**:
    #     output keys = ['transcription', 'sentence']
    # 其中只有 transcription 里有文本, sentence 是个没有 text 的非空 dict。
    # 所以不能写成 `sentence or transcription` —— 那样会优先选中非空但无文本
    # 的 sentence, 结果永远是空串, 而且不报错(实测泰语就是这么静默失败的)。
    # 正确做法: 谁有 text 就用谁。
    nodes = [out.get(k) for k in ("transcription", "sentence")]
    nodes = [n for n in nodes if isinstance(n, dict)]
    for node in nodes:
        if node.get("text"):
            return node["text"], bool(node.get("sentence_end"))
    # 没有文本时仍要如实报告"这句是否结束"(句首事件 text 就是空的)
    for node in nodes:
        if "sentence_end" in node:
            return "", bool(node.get("sentence_end"))
    return out.get("text") or "", False


def create_asr(config: StreamingASRConfig) -> StreamingASR:
    """目前只有阿里一家；将来加供应商时在这里分流。"""
    return DashScopeStreamingASR(config)
