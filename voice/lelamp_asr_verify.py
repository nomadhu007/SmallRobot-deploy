"""One-shot (non-streaming) ASR used to double-check the streaming result.

Why both: the streaming models are noticeably worse on this hardware. The
iflytek mic array high-passes hard (energy below 300 Hz drops from 12.7% to
0.7%), and the realtime acoustic models cope badly with it. Measured on the
same clip:

    streaming fun-asr-realtime : "聚集聚集" / "具体具体" / "财神财神"
    one-shot  qwen3-asr-flash  : "台灯你好，今天天气怎么样"  (exact)

So the streaming pass stays for live feedback and endpointing, and the final
transcript comes from the one-shot model. Costs roughly one extra second, and
that second buys the difference between the lamp understanding you or not.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import time
import wave
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("voice.asr_verify")

ASR_PATH = "/api/v1/services/aigc/multimodal-generation/generation"
ASR_MODEL = "qwen3-asr-flash"


@dataclass
class VerifyConfig:
    api_key: str
    model: str = ASR_MODEL
    language: str = "zh"
    sample_rate: int = 16000
    timeout: float = 25.0
    # 音频短于这个长度就别送了，识别不出东西还白等一秒
    min_seconds: float = 0.35
    # 上传用什么格式。**默认 Opus，不是 WAV。**
    # 2026-09-30 四号台灯：台灯在泰国、识别服务在北京，往返 419ms 且丢包，
    # 瓶颈是上传量而不是识别本身。同一支麦克风录的 5 句已知内容：
    #     WAV   131KB  平均 10.6s  最慢 20.3s  错字率 2.0%
    #     Opus   16KB  平均  1.5s  最慢  1.9s  错字率 2.0%   <- 逐字一致
    # 14 秒的一段 WAV 要 52~55 秒，还超时过一次。
    # 24kbps 在一段嘈杂录音上丢过内容，32kbps 在已知内容上和 WAV 逐字一致。
    upload_codec: str = "opus"          # "opus" | "wav"
    opus_bitrate: int = 32000


def encode_opus(pcm: bytes, rate: int = 16000, bitrate: int = 32000) -> bytes:
    """16-bit 单声道 PCM -> Ogg/Opus 字节。用进程内的 PyAV，不起子进程。

    编码器要求每帧恰好 frame_size 个采样，最后一帧不足就补静音 ——
    多出来的不到 20ms 静音对识别没有影响。
    """
    import av
    import numpy as np
    buf = io.BytesIO()
    out = av.open(buf, "w", format="ogg")
    try:
        st = out.add_stream("libopus", rate=rate)
        st.layout = "mono"
        st.bit_rate = bitrate
        n = st.codec_context.frame_size or 960
        a = np.frombuffer(pcm, dtype=np.int16)
        if len(a) % n:
            a = np.concatenate([a, np.zeros(n - len(a) % n, dtype=np.int16)])
        pts = 0
        for i in range(0, len(a), n):
            fr = av.AudioFrame.from_ndarray(a[i:i + n].reshape(1, -1),
                                            format="s16", layout="mono")
            fr.sample_rate = rate
            fr.pts = pts
            pts += n
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)
    finally:
        out.close()
    return buf.getvalue()


class OneShotASR:
    def __init__(self, config: VerifyConfig, client=None):
        self.cfg = config
        # Opus 编码一旦失败（没装 PyAV / 编码器缺失）就永久退回 WAV，
        # 并且只大声报一次 —— 每句话都重试一遍只会刷屏，结果还是一样。
        self._opus_broken = False
        if client is None:
            from .httpclient import DashScopeClient
            client = DashScopeClient(config.api_key, timeout=config.timeout,
                                     name="asr1")
        self.client = client

    def warmup(self) -> float:
        return self.client.warmup()

    def _audio_uri(self, pcm: bytes) -> tuple:
        """返回 (data URI, 格式名, 上传字节数)。"""
        if self.cfg.upload_codec == "opus" and not self._opus_broken:
            try:
                blob = encode_opus(pcm, self.cfg.sample_rate, self.cfg.opus_bitrate)
                return ("data:audio/ogg;base64," + base64.b64encode(blob).decode(),
                        "opus", len(blob))
            except Exception as e:
                self._opus_broken = True
                logger.error("【识别会变慢】Opus 编码不可用，退回 WAV 上传："
                             "跨境链路上平均慢 7 倍（1.5s -> 10.6s）。原因: %s", e)
        b64 = self._wav_b64(pcm)
        return "data:audio/wav;base64," + b64, "wav", len(b64) * 3 // 4

    def _wav_b64(self, pcm: bytes) -> str:
        buf = io.BytesIO()
        w = wave.open(buf, "wb")
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(self.cfg.sample_rate)
        w.writeframes(pcm)
        w.close()
        return base64.b64encode(buf.getvalue()).decode()

    def transcribe(self, pcm: bytes) -> str:
        """Return the transcript, or '' when the audio is unusable."""
        seconds = len(pcm) / 2.0 / self.cfg.sample_rate
        if seconds < self.cfg.min_seconds:
            logger.debug("音频仅 %.2fs，跳过复核", seconds)
            return ""

        uri, codec, nbytes = self._audio_uri(pcm)
        body = {
            "model": self.cfg.model,
            "input": {"messages": [{
                "role": "user",
                "content": [{"audio": uri}],
            }]},
            "parameters": {"asr_options": {"language": self.cfg.language,
                                           "enable_lid": False}},
        }
        t0 = time.time()
        try:
            data = self.client.post_json(ASR_PATH, body)
        except Exception as e:
            logger.warning("非流式复核失败（保留流式结果）: %s", e)
            return ""

        text = ""
        for choice in (data.get("output") or {}).get("choices") or []:
            for part in (choice.get("message") or {}).get("content") or []:
                if isinstance(part, dict) and part.get("text"):
                    text += part["text"]
        text = text.strip()
        logger.info("复核 %.2fs (%.1fs 音频, %s %.1fKB) -> %r", time.time() - t0,
                    seconds, codec, nbytes / 1024.0, text[:40])
        return text


def pick_better(streaming: str, oneshot: str, min_trust: int = 4) -> str:
    """决定用哪一份文本。

    **流式优先**。最初的判断（非流式更准）来自用手工裁剪的干净片段做的对比，
    在真实链路上不成立：VAD 截出的片段边界不干净，非流式模型会在这种输入上
    "脑补"出通顺但完全错误的句子。两次实测：

        流式 '你能点个头吗'        -> 非流式 '一次，我是我用的。'
        流式 '反正他跟你高兴一下'  -> 非流式 '好的，好的，好的，很高兴见到你。'

    两次都是流式对、非流式错，而且错得很"通顺"，从文本上根本看不出是幻觉。

    所以只在流式明显失败（空、或短到不足以成句）时，才拿非流式补位 ——
    那种情况下流式本来也没法用，非流式再差也是净收益。
    """
    st = (streaming or "").strip()
    os_ = (oneshot or "").strip()
    if len(st) >= min_trust:
        return st
    if os_:
        return os_
    return st
