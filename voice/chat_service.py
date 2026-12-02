#!/usr/bin/env python3
"""
语音聊天服务 — LLM 对话 + TTS 语音播放。

OCP 设计:
  - LLMProvider 抽象基类 → OpenAILLMProvider / DoubaoLLMProvider
  - TTSProvider 抽象基类 → EdgeTTSProvider / EspeakTTSProvider
  - ChatService 组合两者，对外提供 chat(text) → reply

依赖:
  - openai (pip install openai)  — OpenAI / 豆包兼容接口
  - edge-tts (pip install edge-tts) — 高质量 TTS（可选，备选 espeak-ng）
"""

from __future__ import annotations

import abc
import asyncio
import base64
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from chat_language import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    VOICE_MAX_TOKENS,
    estimate_tts_seconds,
    get_profile,
    normalize_language,
)

logger = logging.getLogger("chat_service")

from voice_stream import PhoneBrainClient, VoiceTurnRunner, PCM_RATE  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
# LLM Provider 抽象
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ChatConfig:
    """LLM + TTS 配置。"""
    # LLM
    llm_backend: str = "openai"          # "openai" | "doubao"
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    llm_base_url: Optional[str] = None   # 豆包需要自定义 base_url
    llm_system_prompt: str = (
        "你是一个友好的 K1 机器人助手。回答简洁有趣，不超过 100 字。"
    )
    llm_max_tokens: int = 256
    llm_temperature: float = 0.7
    # TTS
    tts_backend: str = "edge"            # "edge" | "dashscope" | "espeak"
    tts_voice: str = "zh-CN-YunxiNeural" # edge-tts 声音
    tts_rate: str = "+10%"               # edge-tts 语速
    # 阿里百炼 TTS。音色和 edge 的完全是两套命名, 不能共用一个字段。
    # key 留空时按 环境变量 > ~/.dashscope_key（或 VOICE_KEY_FILE）的顺序找,
    # 所以一般不用填 —— 和 ASR 用的是同一把 key。
    tts_dashscope_voice: str = "longanhuan_v3.6"
    tts_dashscope_key: str = ""
    # 对话历史
    max_history: int = 10                # 保留最近 N 轮对话
    # 语言：手动切换 zh|en|th，默认中文
    language: str = "zh"


class LLMProvider(abc.ABC):
    """LLM 提供者抽象基类。"""

    @abc.abstractmethod
    def chat(self, messages: list[dict]) -> str:
        """发送消息列表，返回助手回复文本。"""
        ...

    def stream_chat(self, messages: list[dict], max_tokens: Optional[int] = None):
        """流式输出，yield 每个 token 文本片段。默认回退到非流式。"""
        yield self.chat(messages)


class OpenAILLMProvider(LLMProvider):
    """OpenAI 兼容 LLM（支持 OpenAI / Azure / 豆包等兼容接口）。"""

    def __init__(self, config: ChatConfig):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

        kwargs = {"api_key": config.llm_api_key}
        if config.llm_base_url:
            kwargs["base_url"] = config.llm_base_url
        self._client = OpenAI(**kwargs)
        self._model = config.llm_model
        self._max_tokens = config.llm_max_tokens
        self._temperature = config.llm_temperature

    def chat(self, messages: list[dict]) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return f"抱歉，我暂时无法回答。({e})"

    def stream_chat(self, messages: list[dict], max_tokens: Optional[int] = None):
        """流式调用 OpenAI API，逐 token yield。max_tokens 给了就只用于这一次 (语音要短回复)。"""
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens or self._max_tokens,
                temperature=self._temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield delta.content
        except Exception as e:
            logger.error(f"LLM 流式调用失败: {e}")
            yield f"抱歉，我暂时无法回答。({e})"


class DoubaoLLMProvider(LLMProvider):
    """豆包 (ByteDance Doubao) LLM — 使用 OpenAI 兼容接口。"""

    def __init__(self, config: ChatConfig):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

        base_url = config.llm_base_url or "https://ark.cn-beijing.volces.com/api/v3"
        self._client = OpenAI(
            api_key=config.llm_api_key,
            base_url=base_url,
        )
        self._model = config.llm_model
        self._max_tokens = config.llm_max_tokens
        self._temperature = config.llm_temperature

    def chat(self, messages: list[dict]) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"豆包 LLM 调用失败: {e}")
            return f"抱歉，我暂时无法回答。({e})"

    def stream_chat(self, messages: list[dict], max_tokens: Optional[int] = None):
        """流式调用豆包 API，逐 token yield。"""
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens or self._max_tokens,
                temperature=self._temperature,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield delta.content
        except Exception as e:
            logger.error(f"豆包 LLM 流式调用失败: {e}")
            yield f"抱歉，我暂时无法回答。({e})"


# ═══════════════════════════════════════════════════════════════════════════
# TTS Provider 抽象
# ═══════════════════════════════════════════════════════════════════════════

class TTSProvider(abc.ABC):
    """TTS 提供者抽象基类。"""

    @abc.abstractmethod
    def speak(self, text: str) -> bool:
        """将文本转为语音并播放，成功返回 True。"""
        ...

    def generate_audio(self, text: str) -> str | None:
        """生成音频文件但不播放，返回临时文件路径。子类可覆盖优化。"""
        return None

    @staticmethod
    def play_audio(path: str) -> bool:
        """播放音频文件（公开方法）。"""
        return EdgeTTSProvider._play_audio(path)


class EdgeTTSProvider(TTSProvider):
    """Microsoft Edge TTS — 高质量免费中文语音。"""

    def __init__(self, voice: str = "zh-CN-YunxiNeural", rate: str = "+10%"):
        self._voice = voice
        self._rate = rate
        # 检查 edge-tts 可用性
        try:
            import edge_tts  # noqa: F401
            self._available = True
        except ImportError:
            logger.warning("edge-tts 未安装，将回退到 espeak-ng")
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def speak(self, text: str) -> bool:
        if not self._available:
            return False
        wav_path = None
        mp3_path = None
        try:
            import edge_tts

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                mp3_path = f.name

            # edge-tts 是异步的，需要在事件循环中调用
            async def _generate():
                comm = edge_tts.Communicate(text, self._voice, rate=self._rate)
                await comm.save(mp3_path)

            # 运行异步代码
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # 如果已有事件循环，在新线程中运行
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        pool.submit(lambda: asyncio.run(_generate())).result(timeout=30)
                else:
                    loop.run_until_complete(_generate())
            except RuntimeError:
                asyncio.run(_generate())

            # 播放音频
            return self._play_audio(mp3_path)

        except Exception as e:
            logger.error(f"Edge TTS 失败: {e}")
            return False
        finally:
            for p in (wav_path, mp3_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    def _run_edge_tts(self, text: str, mp3_path: str):
        """运行 edge-tts 异步生成（封装事件循环处理）。"""
        import edge_tts

        async def _generate():
            comm = edge_tts.Communicate(text, self._voice, rate=self._rate)
            await comm.save(mp3_path)

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    pool.submit(lambda: asyncio.run(_generate())).result(timeout=30)
            else:
                loop.run_until_complete(_generate())
        except RuntimeError:
            asyncio.run(_generate())

    def generate_audio(self, text: str) -> str | None:
        """生成 mp3 文件但不播放，返回临时文件路径（调用者负责删除）。"""
        if not self._available:
            return None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                mp3_path = f.name
            self._run_edge_tts(text, mp3_path)
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
                return mp3_path
            return None
        except Exception as e:
            logger.error(f"Edge TTS 生成失败: {e}")
            return None

    @staticmethod
    def _play_audio(path: str) -> bool:
        """尝试多种播放器播放音频文件。"""
        # 如果是 mp3，先尝试转 wav（aplay 不支持 mp3）
        wav_path = None
        play_path = path
        if path.endswith(".mp3"):
            try:
                wav_path = path.rsplit(".", 1)[0] + ".wav"
                r = subprocess.run(
                    ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", wav_path],
                    capture_output=True, timeout=15,
                )
                if r.returncode == 0 and os.path.exists(wav_path):
                    play_path = wav_path
                    logger.debug(f"mp3→wav 转换成功: {wav_path}")
                else:
                    wav_path = None  # 转换失败，直接播放 mp3
            except (FileNotFoundError, Exception):
                wav_path = None

        players = [
            # aplay 直连 ALSA 硬件（与 robot_service.speak 一致）
            ["aplay", "-q", "-D", os.environ.get("VOICE_CARD", "plughw:0,0"), play_path],
            ["aplay", "-q", play_path],
            ["mpv", "--no-video", "--really-quiet", "--audio-device=alsa/" + os.environ.get("VOICE_CARD", "plughw:0,0"), path],
            ["mpv", "--no-video", "--really-quiet", path],
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
        ]
        try:
            for cmd in players:
                try:
                    logger.debug(f"TTS 尝试播放: {' '.join(cmd)}")
                    r = subprocess.run(cmd, capture_output=True, timeout=30)
                    if r.returncode == 0:
                        logger.info(f"TTS 播放成功: {cmd[0]}")
                        return True
                    else:
                        logger.debug(f"TTS {cmd[0]} rc={r.returncode} stderr={r.stderr[:200] if r.stderr else b''}")
                except FileNotFoundError:
                    continue
                except Exception as e:
                    logger.debug(f"TTS {cmd[0]} 异常: {e}")
                    continue
            logger.warning("TTS 所有播放器均失败")
            return False
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass


class EspeakTTSProvider(TTSProvider):
    """espeak-ng TTS — 基础质量但无需网络。"""

    def speak(self, text: str) -> bool:
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            r = subprocess.run(
                ["espeak-ng", "-v", "zh", "-s", "160", "-w", wav_path, text],
                capture_output=True, timeout=10,
            )
            if r.returncode != 0:
                return False
            return EdgeTTSProvider._play_audio(wav_path)
        except Exception as e:
            logger.error(f"espeak-ng TTS 失败: {e}")
            return False
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

    def generate_audio(self, text: str) -> str | None:
        """生成 wav 文件但不播放。"""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            r = subprocess.run(
                ["espeak-ng", "-v", "zh", "-s", "160", "-w", wav_path, text],
                capture_output=True, timeout=10,
            )
            if r.returncode == 0 and os.path.exists(wav_path):
                return wav_path
            if os.path.exists(wav_path):
                os.unlink(wav_path)
            return None
        except Exception as e:
            logger.error(f"espeak-ng 生成失败: {e}")
            return None


class DashScopeTTSProvider(TTSProvider):
    """
    阿里百炼 TTS —— 和 ASR/LLM 同一把 key、同一条网络路径。

    存在的理由不是"更快", 是"和 edge-tts 不会同时挂"。实测对比(机器人上):
        edge-tts 整段      1.35~2.03s, 15 次里失败 1 次(NoAudioReceived)
        本 provider 流式   首包 1.74~5.05s, 8 次全成, 但出现过一次 62s
    两家都有偶发抽风, 但抽风时刻互不相关 —— 串起来用, 哑火概率从 ~7% 掉到千分之几。
    单独看谁都不够格当独苗。

    **三个坑, 改这里之前先看**(X1 项目上踩出来的, 这份实现是从那儿移过来的)
      1. ``voice`` 是必填。漏了报 ``Engine error [411]: TTS speak operation
         failed``, 看着像没开通权限, 其实只是少一个字段。
      2. 音频在 ``output.audio.url``, **不是** ``output.url``。取错一层会
         HTTP 200 却拿不到音频, 一路误报成"TTS 没开通"。
      3. ``cosyvoice-v2`` / ``paraformer`` 系列**不支持泰语**, 而报错不会告诉你
         这一点。本机默认跑泰语, 所以模型只能用 qwen-audio-3.0-tts-flash。
    """

    URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
    MODEL = "qwen-audio-3.0-tts-flash"
    #: 这个音色三语通吃。换音色前先确认它有没有泰语, 没有的话是静默出中文腔。
    DEFAULT_VOICE = "longanhuan_v3.6"
    #: 12-02 开源：key 文件放在运行用户的家目录（VOICE_KEY_FILE 可改），不再写死某台机器的用户名
    KEY_FILES = (os.environ.get("VOICE_KEY_FILE", ""),
                 os.path.join(os.path.expanduser("~"), ".dashscope_key"))

    def __init__(self, api_key: str = "", voice: str = "", language: str = "zh"):
        self._key = (api_key or self._load_key()).strip()
        self._voice = (voice or self.DEFAULT_VOICE).strip()
        self._language = (language or "zh").strip().lower()

    @classmethod
    def _load_key(cls) -> str:
        import os as _os
        k = (_os.environ.get("DASHSCOPE_API_KEY") or "").strip()
        if k:
            return k
        for path in cls.KEY_FILES:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    k = f.read().strip()
                if k:
                    return k
            except OSError:
                continue
        return ""

    @property
    def available(self) -> bool:
        return bool(self._key)

    @staticmethod
    def audio_from_sse_line(line: str) -> bytes:
        """
        从一行 SSE 里抠出音频字节, 抠不出返回 b""。

        单独拎出来是为了能离线单测 —— 供应商改一层字段结构, 这里就静默
        吐空, HTTP 还是 200, 表现是"机器人不说话"而不是报错。
        取值层级是 output.audio.data, **不是** output.data / output.audio 本身。
        """
        import json as _json

        line = (line or "").strip()
        if not line.startswith("data:"):
            return b""
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return b""
        try:
            evt = _json.loads(payload)
        except ValueError:
            return b""
        if not isinstance(evt, dict):
            return b""
        out = evt.get("output")
        if not isinstance(out, dict):
            return b""
        audio = out.get("audio")
        if not isinstance(audio, dict):
            return b""
        b64 = audio.get("data")
        if not isinstance(b64, str) or not b64:
            return b""
        try:
            return base64.b64decode(b64)
        except Exception:
            return b""

    def build_body(self, text: str) -> dict:
        """请求体。拆出来是为了单测能盯住 voice 必填这件事。"""
        return {
            "model": self.MODEL,
            "input": {
                "text": text,
                "voice": self._voice,          # 必填, 见类注释
                "format": "mp3",
                "sample_rate": 16000,
                "language_hints": [self._language],
            },
        }

    def _synth(self, text: str) -> bytes:
        """
        流式合成, 返回完整 mp3 字节。

        为什么要流式而不是整段: 整段接口实测 4.2~5.0s, 流式首包 1.7~2.3s、
        收完 2.2~6.5s。这里先收完再播(播放链路是文件式的), 所以拿到的是
        "收完"那个数, 仍比整段接口快。要把首包优势真正吃到, 得边收边喂
        播放器 —— 等 LLM 也改成流式时一起做, 现在单独做收益有限。
        """
        import json as _json
        import urllib.request as _ureq

        body = self.build_body(text)
        req = _ureq.Request(
            self.URL, data=_json.dumps(body).encode("utf-8"),
            headers={"Authorization": "Bearer " + self._key,
                     "Content-Type": "application/json",
                     "X-DashScope-SSE": "enable"})

        chunks = []
        with _ureq.urlopen(req, timeout=45) as resp:
            for raw in resp:
                piece = self.audio_from_sse_line(raw.decode("utf-8", "replace"))
                if piece:
                    chunks.append(piece)
        if not chunks:
            # 一个字节都没拿到就别静默返回空 —— 上层会以为"说完了",
            # 而现场是机器人一声不吭, 没人知道发生了什么。
            raise RuntimeError("流式合成没有返回任何音频")
        return b"".join(chunks)

    def stream_pcm(self, text: str):
        """
        流式合成, 逐块 yield 16 kHz 单声道 s16le PCM —— 第一块到了调用方就能写进 aplay 出声。
        (2026-10-26 机器人上实测: format=pcm 返回裸 PCM, 首包 1.6~2.2 s, 和 mp3 相当。)
        一块都没拿到就抛异常, 让调用方改用整句兜底, 不能静默变哑。
        """
        if not self.available:
            raise RuntimeError("阿里 TTS 没有 key")
        import json as _json
        import urllib.request as _ureq
        body = self.build_body(text)
        body["input"]["format"] = "pcm"
        body["input"]["sample_rate"] = PCM_RATE
        req = _ureq.Request(
            self.URL, data=_json.dumps(body).encode("utf-8"),
            headers={"Authorization": "Bearer " + self._key,
                     "Content-Type": "application/json",
                     "X-DashScope-SSE": "enable"})
        got = False
        with _ureq.urlopen(req, timeout=20) as resp:
            for raw in resp:
                piece = self.audio_from_sse_line(raw.decode("utf-8", "replace"))
                if piece:
                    got = True
                    yield piece
        if not got:
            raise RuntimeError("PCM 流式合成没有返回任何音频")

    def generate_audio(self, text: str) -> str | None:
        if not self.available:
            return None
        mp3_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                mp3_path = f.name
            data = self._synth(text)
            with open(mp3_path, "wb") as f:
                f.write(data)
            return mp3_path
        except Exception as e:
            logger.error(f"DashScope TTS 生成失败: {e}")
            if mp3_path and os.path.exists(mp3_path):
                try:
                    os.unlink(mp3_path)
                except OSError:
                    pass
            return None

    def speak(self, text: str) -> bool:
        path = self.generate_audio(text)
        if not path:
            return False
        try:
            return EdgeTTSProvider._play_audio(path)
        finally:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass


class FallbackTTSProvider(TTSProvider):
    """
    按顺序试多个 provider, 第一个成功就收工。

    注意这**不是**重试: 重试同一个挂掉的服务毫无意义(而且掩盖问题)。
    这里换的是供应商 —— edge-tts 抽风和阿里抽风是两件不相关的事,
    串起来才有意义。所以列表里放同一家的两个 provider 是没有价值的。

    每次成功都记 INFO 日志带 provider 名: 光看"有没有报错"会漏掉
    "主路一直在失败、全靠兜底撑着"这种情况 —— 功能看着正常, 实际已经
    退化成备用链路在扛, 延迟和音质都不是预期的那个。
    """

    def __init__(self, providers: list):
        self._providers = [p for p in providers if p is not None]

    @property
    def names(self) -> list:
        return [type(p).__name__ for p in self._providers]

    def speak(self, text: str) -> bool:
        if not self._providers:
            logger.error("TTS 没有任何可用 provider")
            return False
        errors = []
        for i, p in enumerate(self._providers):
            name = type(p).__name__
            try:
                if p.speak(text):
                    if i > 0:
                        # 主路没成 —— 这条必须显眼, 否则没人知道已经在吃备用了
                        logger.warning("TTS 主路失败, 由 %s 兜底成功 (前面失败: %s)",
                                       name, ", ".join(errors) or "?")
                    else:
                        logger.info("TTS 成功: %s", name)
                    return True
                errors.append(name + "(返回False)")
            except Exception as e:
                errors.append("%s(%s)" % (name, type(e).__name__))
                logger.warning("TTS %s 抛异常: %s", name, e)
        logger.error("TTS 全部失败: %s", ", ".join(errors))
        return False

    def generate_audio(self, text: str) -> str | None:
        """
        和 speak 一样要把"谁干的活"记下来。

        流式对话走的是这条路而不是 speak —— 第一版只在 speak 里记了日志,
        结果真机上主路挂了、兜底救回来了, 日志里却只有一行 edge 的 ERROR,
        完全看不出是谁把声音发出来的, 也就无从判断主路到底还能不能用。
        """
        if not self._providers:
            logger.error("TTS 没有任何可用 provider")
            return None
        errors = []
        for i, p in enumerate(self._providers):
            name = type(p).__name__
            try:
                path = p.generate_audio(text)
                if path:
                    if i > 0:
                        logger.warning("TTS 主路失败, 由 %s 兜底成功 (前面失败: %s)",
                                       name, ", ".join(errors) or "?")
                    else:
                        logger.info("TTS 成功: %s", name)
                    return path
                errors.append(name + "(返回None)")
            except Exception as e:
                errors.append("%s(%s)" % (name, type(e).__name__))
                logger.warning("TTS %s generate_audio 抛异常: %s", name, e)
        logger.error("TTS 全部失败: %s", ", ".join(errors))
        return None


# ═══════════════════════════════════════════════════════════════════════════
# ChatService — 组合 LLM + TTS，对外提供 chat()
# ═══════════════════════════════════════════════════════════════════════════

class ChatService:
    """
    语音聊天服务。

    用法:
        config = ChatConfig(llm_api_key="sk-...", llm_model="gpt-4.1-mini")
        svc = ChatService(config)
        reply = svc.chat("你好")  # 阻塞：调用 LLM + TTS 播放
    """

    def __init__(self, config: ChatConfig):
        self._config = config
        self._lock = threading.Lock()
        self._history: list[dict] = []
        # 手机控制 App 提供的聊天大脑 (大模型 + 合成, 见 voice_stream.py)。
        # 地址只在内存里: App 每隔一阵来报到; 机器人重启后手机可能已经不在了, 不该持久化。
        self._phone = PhoneBrainClient()

        # 初始化 LLM Provider
        self._llm = self._create_llm_provider(config)

        # 初始化 TTS Provider（edge-tts 优先，espeak-ng 备选）
        self._tts = self._create_tts_provider(config)
        self._apply_language_profile(
            normalize_language(getattr(config, "language", DEFAULT_LANGUAGE)),
            clear_history=False,
        )

        if self._llm:
            chain = " -> ".join(self._tts.names) if hasattr(self._tts, "names")                 else type(self._tts).__name__
            logger.info(
                f"ChatService 初始化: LLM={config.llm_backend}/{config.llm_model}, "
                f"TTS={config.tts_backend}, lang={self._config.language}, "
                f"TTS链路={chain}"
            )
        else:
            logger.warning(
                "ChatService 初始化: LLM 不可用（缺少 openai 包或配置错误），"
                "请通过 App 推送配置或安装 openai: pip install openai"
            )

    @staticmethod
    def _create_llm_provider(config: ChatConfig) -> LLMProvider | None:
        try:
            if config.llm_backend == "doubao":
                return DoubaoLLMProvider(config)
            else:
                return OpenAILLMProvider(config)
        except ImportError as e:
            logger.warning(f"LLM Provider 创建失败（缺少依赖）: {e}")
            return None
        except Exception as e:
            logger.warning(f"LLM Provider 创建失败: {e}")
            return None

    @staticmethod
    def _create_tts_provider(config: ChatConfig) -> TTSProvider:
        """
        组一条 主路 -> 另一家 -> 离线 的链, 而不是只挑一个。

        起因: 2026-09-17 真机上 edge-tts 报 "No audio was received", 机器人
        能听能想就是不出声, 日志里只有一行 ERROR。按成功率量了一下 —— edge-tts
        15 次失败 1 次, 阿里流式也出现过一次 62s。**两家都不够格当独苗**,
        但它们不会同时抽风, 串起来哑火概率就掉到千分之几。

        espeak 放最后只是"总比没声音强": 它写死中文发音, 念泰语是错的,
        真掉到这一层说明前面两家都出事了, 该去看日志而不是就这么用着。
        """
        chain = []
        backend = (config.tts_backend or "edge").strip().lower()

        edge = EdgeTTSProvider(voice=config.tts_voice, rate=config.tts_rate)
        ali = DashScopeTTSProvider(api_key=config.tts_dashscope_key,
                                   voice=config.tts_dashscope_voice,
                                   language=config.language)

        if backend == "dashscope":
            chain = [ali, edge]
        elif backend == "espeak":
            chain = [EspeakTTSProvider()]
        else:                      # "edge" 及未知值都走默认链
            chain = [edge, ali]

        chain = [p for p in chain
                 if getattr(p, "available", True)]
        chain.append(EspeakTTSProvider())

        prov = FallbackTTSProvider(chain)
        # debug 而不是 info: 每次切语言都会重建 provider, 光启动就要打 3 次,
        # 刷屏还让人误以为创建了三套。真正需要看的那一次由调用方打(见 __init__)。
        logger.debug("TTS 链路: %s", " -> ".join(prov.names))
        return prov

    def chat(self, text: str, tts: bool = True) -> dict:
        """
        处理一轮对话。

        Args:
            text: 用户输入文本
            tts: 是否在机器人上播放语音

        Returns:
            {"ok": True, "data": {"reply": "...", "tts_played": True/False}}
        """
        if not text.strip():
            return {"ok": False, "msg": "输入为空"}

        if self._llm is None:
            return {"ok": False, "msg": "LLM 未就绪，请先在 App 设置中配置 API Key 并安装 openai 包"}

        with self._lock:
            # 构建消息列表
            messages = [
                {"role": "system", "content": self._config.llm_system_prompt}
            ]
            messages.extend(self._history)
            messages.append({"role": "user", "content": text})

            # 调用 LLM
            logger.info(f"Chat 请求: {text[:50]}")
            reply = self._llm.chat(messages)
            logger.info(f"Chat 回复: {reply[:80]}")

            # 更新对话历史
            self._history.append({"role": "user", "content": text})
            self._history.append({"role": "assistant", "content": reply})
            # 裁剪历史（保留最近 N 轮 = 2N 条消息）
            max_msgs = self._config.max_history * 2
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

        # TTS 播放（在锁外执行，避免阻塞其他请求）
        tts_played = False
        if tts:
            def _play():
                nonlocal tts_played
                tts_played = self._tts.speak(reply)
                if tts_played:
                    logger.info("TTS 播放完成")
                else:
                    logger.warning("TTS 播放失败")

            t = threading.Thread(target=_play, daemon=True)
            t.start()
            # 注意：不等待 TTS 完成，立即返回回复文本给 App
            # App 端能立刻看到文字，机器人端异步播放语音

        return {
            "ok": True,
            "data": {
                "reply": reply,
                "tts_playing": tts,
            },
        }

    def chat_sync(self, text: str, tts: bool = True) -> dict:
        """Blocking chat: wait for LLM + TTS (for robot-mic voice loop)."""
        result = self.chat(text, tts=False)
        if not result.get("ok"):
            return result
        reply = (result.get("data") or {}).get("reply") or ""
        tts_played = False
        if tts and reply:
            try:
                tts_played = bool(self._tts.speak(reply))
            except Exception as e:
                logger.warning(f"chat_sync TTS failed: {e}")
        data = dict(result.get("data") or {})
        data["tts_played"] = tts_played
        data["tts_playing"] = False
        data["language"] = self._config.language
        data["tts_estimate_s"] = estimate_tts_seconds(reply, self._config.language)
        return {"ok": True, "data": data}

    def chat_voice(self, text: str, language: str | None = None) -> dict:
        """
        Robot-mic fast path: short LLM reply + blocking TTS once.

        Caller must NOT add a second mute sleep after this returns.
        Temporarily lowers max_tokens for lower latency.
        """
        if language:
            self.set_language(language, clear_history=False)

        if not text.strip():
            return {"ok": False, "msg": "输入为空"}
        if self._llm is None and not self._phone.usable:
            return {"ok": False, "msg": "LLM 未就绪，请先配置 API Key 或在 App 里打开手机聊天大脑"}

        # 2026-10-26 改成全流式 (voice_stream.VoiceTurnRunner):
        #   原来: 等大模型写完整段 -> 整段合成等全部音频 -> 才播, 识别完到开口 6~13 s。
        #   现在: 手机大脑 (大模型+本地合成, 流式回 PCM) 优先; 不可用就云端大模型流式
        #         + 阿里 TTS 逐句 PCM 流式, 第一块音频到了就出声。阻塞到放完才返回。
        with self._lock:
            lang = self._config.language
            prompt = self._config.llm_system_prompt
            messages = [{"role": "system", "content": prompt}]
            messages.extend(self._history)
            messages.append({"role": "user", "content": text})
            llm = self._llm
            ali = DashScopeTTSProvider(api_key=self._config.tts_dashscope_key,
                                       voice=self._config.tts_dashscope_voice,
                                       language=lang)
            fallback_tts = self._tts

        def _llm_stream(msgs):
            if llm is None:
                raise RuntimeError("云端大模型未就绪")
            return llm.stream_chat(msgs, max_tokens=VOICE_MAX_TOKENS)

        runner = VoiceTurnRunner(
            phone=self._phone,
            llm_stream=_llm_stream,
            pcm_tts=ali.stream_pcm,
            file_tts=fallback_tts.generate_audio,
            play_file=EdgeTTSProvider._play_audio,
        )
        logger.info(f"Chat(voice/{lang}) 请求: {text[:50]}")
        try:
            reply, metrics = runner.run(messages, lang, VOICE_MAX_TOKENS)
        except Exception as e:
            logger.error(f"Chat(voice) 流式一轮失败: {e}", exc_info=True)
            return {"ok": False, "msg": str(e)}
        reply = (reply or "").strip()
        logger.info(f"Chat(voice/{lang}) 回复({metrics.route}): {reply[:80]}")
        if reply:
            with self._lock:
                self._history.append({"role": "user", "content": text})
                self._history.append({"role": "assistant", "content": reply})
                max_msgs = self._config.max_history * 2
                if len(self._history) > max_msgs:
                    self._history = self._history[-max_msgs:]
        tts_played = metrics.audio_s > 0 or metrics.first_audio is not None
        return {
            "ok": True,
            "data": {
                "reply": reply,
                "tts_played": tts_played,
                "tts_playing": False,
                "language": lang,
                "tts_estimate_s": estimate_tts_seconds(reply, lang),
                "voice_mode": True,
                "route": metrics.route,
                "metrics": metrics.summary(),
            },
        }

    def set_phone_brain(self, url: str) -> dict:
        """手机控制 App 来报到 (定期调用)。url 为空 = 手机不再提供。"""
        self._phone.set_url(url or "")
        return {"ok": True, "data": self.phone_brain_status()}

    def phone_brain_status(self) -> dict:
        p = self._phone
        return {"url": p.url, "usable": p.usable,
                "down_for_s": max(0.0, round(p.down_until - time.monotonic(), 1)),
                "last_error": p.last_error}

    def _apply_language_profile(self, code: str, clear_history: bool) -> None:
        profile = get_profile(code)
        self._config.language = code
        self._config.llm_system_prompt = profile["system_prompt"]
        self._config.tts_voice = profile["tts_voice"]
        self._config.tts_rate = profile["tts_rate"]
        self._tts = self._create_tts_provider(self._config)
        if clear_history:
            self._history.clear()
        logger.info(
            "language=%s voice=%s clear_history=%s",
            code,
            self._config.tts_voice,
            clear_history,
        )

    def set_language(self, language: str, clear_history: bool = True) -> dict:
        """Manual language switch (zh|en|th). Clears history by default."""
        code = normalize_language(language)
        with self._lock:
            if code == self._config.language and not clear_history:
                return {
                    "ok": True,
                    "msg": f"语言已是 {code}",
                    "data": self._language_status_unlocked(),
                }
            changed = code != self._config.language
            self._apply_language_profile(code, clear_history=clear_history or changed)
            return {
                "ok": True,
                "msg": f"语言已切换为 {get_profile(code)['label']}",
                "data": self._language_status_unlocked(),
            }

    def _language_status_unlocked(self) -> dict:
        code = self._config.language
        profile = get_profile(code)
        return {
            "language": code,
            "label": profile["label"],
            "tts_voice": self._config.tts_voice,
            "supported": list(SUPPORTED_LANGUAGES),
        }

    def get_language(self) -> dict:
        with self._lock:
            return {"ok": True, "data": self._language_status_unlocked()}

    # ── 句子分割标点 ──
    _SENTENCE_DELIMITERS = set("。！？；\n!?;")
    _CLAUSE_DELIMITERS = set("，,、：:")

    def chat_stream(self, text: str, tts: bool = True) -> dict:
        """
        流式对话：LLM 流式输出 → 按句分割 → TTS 逐句并行生成+播放。

        流程：
        1. LLM stream_chat() 逐 token 输出
        2. 句子缓冲器按标点切分句子（。！？ 等）
        3. 每切出一句立即在后台线程生成 TTS 音频
        4. 音频按顺序播放（生产者-消费者队列）

        首字延迟：~1-2s（第一句话生成完毕即播放）
        """
        if not text.strip():
            return {"ok": False, "msg": "输入为空"}

        if self._llm is None:
            return {"ok": False, "msg": "LLM 未就绪，请先在 App 设置中配置 API Key 并安装 openai 包"}

        import queue

        # 快照消息列表（短暂持锁）
        with self._lock:
            messages = [
                {"role": "system", "content": self._config.llm_system_prompt}
            ]
            messages.extend(self._history)
            messages.append({"role": "user", "content": text})

        logger.info(f"Chat(stream) 请求: {text[:50]}")

        # 音频播放队列：放入 (audio_path, sentence) 元组，None 表示结束
        audio_queue: queue.Queue = queue.Queue(maxsize=20)

        # ── 播放线程：从队列取音频依次播放 ──
        def _player():
            played_count = 0
            while True:
                item = audio_queue.get()
                if item is None:
                    break  # 结束信号
                audio_path, sentence = item
                try:
                    if EdgeTTSProvider._play_audio(audio_path):
                        played_count += 1
                    else:
                        logger.warning(f"TTS 播放失败: {sentence[:20]}")
                finally:
                    try:
                        os.unlink(audio_path)
                    except OSError:
                        pass
            logger.info(f"TTS 流式播放完成，共 {played_count} 句")

        if tts:
            player_thread = threading.Thread(target=_player, daemon=True)
            player_thread.start()

        # 句子队列：LLM 线程 → TTS 生成线程 → 音频队列 → 播放线程
        sentence_queue: queue.Queue = queue.Queue(maxsize=20)

        # ── TTS 生成线程：从句子队列取文本，生成音频，放入播放队列 ──
        def _tts_generator():
            while True:
                item = sentence_queue.get()
                if item is None:
                    break  # 结束信号
                idx, s = item
                try:
                    audio_path = self._tts.generate_audio(s)
                    if audio_path:
                        audio_queue.put((audio_path, s))
                    else:
                        logger.warning(f"TTS 生成失败(句#{idx}): {s[:20]}")
                except Exception as e:
                    logger.error(f"TTS 生成异常(句#{idx}): {e}")
            # 传递结束信号给播放线程
            audio_queue.put(None)

        if tts:
            tts_gen_thread = threading.Thread(target=_tts_generator, daemon=True)
            tts_gen_thread.start()

        # ── 流式 LLM + 句子缓冲（无锁，不阻塞其他请求） ──
        full_reply = []
        sentence_buf = []
        sentences_sent = 0

        def _flush_sentence():
            """将当前缓冲的文本作为一句，提交 TTS 生成队列。"""
            nonlocal sentences_sent
            s = "".join(sentence_buf).strip()
            sentence_buf.clear()
            if not s:
                return
            sentences_sent += 1
            idx = sentences_sent
            logger.debug(f"句子 #{idx}: {s[:30]}")

            if tts:
                sentence_queue.put((idx, s))

        try:
            for token in self._llm.stream_chat(messages):
                full_reply.append(token)
                for ch in token:
                    sentence_buf.append(ch)
                    if ch in self._SENTENCE_DELIMITERS:
                        _flush_sentence()
                    elif ch in self._CLAUSE_DELIMITERS and len("".join(sentence_buf)) > 15:
                        # 逗号处如果已累积>15字也切分（避免过长等待）
                        _flush_sentence()

            # 刷出最后残留的文本
            _flush_sentence()

        except Exception as e:
            logger.error(f"Chat stream 异常: {e}")
        finally:
            if tts:
                sentence_queue.put(None)  # 结束信号给 TTS 生成线程

        reply = "".join(full_reply).strip()
        logger.info(f"Chat(stream) 回复: {reply[:80]}")

        # 更新对话历史（短暂持锁）
        with self._lock:
            self._history.append({"role": "user", "content": text})
            self._history.append({"role": "assistant", "content": reply})
            max_msgs = self._config.max_history * 2
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

        # 注意：此时 TTS 可能还在播放，但 HTTP 立即返回文字给 App
        return {
            "ok": True,
            "data": {
                "reply": reply,
                "tts_playing": tts,
                "stream": True,
                "sentences": sentences_sent,
            },
        }

    def update_config(self, **kwargs) -> dict:
        """动态更新配置并重建 LLM Provider。

        支持的 key: llm_api_key, llm_model, llm_backend, llm_base_url,
                    tts_backend, tts_voice, llm_system_prompt, language
        """
        with self._lock:
            notes: list[str] = []
            if kwargs.get("language") is not None:
                code = normalize_language(kwargs.pop("language"))
                changed_lang = code != self._config.language
                self._apply_language_profile(code, clear_history=changed_lang)
                notes.append(f"language={code}")

            changed = []
            for key, val in list(kwargs.items()):
                if val is not None and hasattr(self._config, key):
                    old = getattr(self._config, key)
                    if old != val:
                        setattr(self._config, key, val)
                        changed.append(key)

            if not changed and not notes:
                return {"ok": True, "msg": "无变更"}

            llm_keys = {"llm_api_key", "llm_model", "llm_backend", "llm_base_url"}
            if llm_keys & set(changed):
                self._llm = self._create_llm_provider(self._config)
                if self._llm:
                    logger.info(
                        f"LLM Provider 已重建: {self._config.llm_backend}/{self._config.llm_model}"
                    )
                else:
                    return {"ok": False, "msg": "LLM 重建失败，请检查 openai 包是否已安装"}

            # 任何影响 TTS 链路组成的字段变了都要重建。
            # 漏掉 tts_dashscope_* 的话, 改了音色/key 却一直用旧 provider,
            # 表现是"配置改了没反应", 而日志里什么都没有。
            tts_keys = {"tts_backend", "tts_voice", "tts_rate",
                        "tts_dashscope_voice", "tts_dashscope_key"}
            if tts_keys & set(changed):
                self._tts = self._create_tts_provider(self._config)
                logger.info(f"TTS Provider 已重建: {self._config.tts_backend}")

            notes.extend(changed)
            return {"ok": True, "msg": f"已更新: {', '.join(notes)}"}

    def get_config(self) -> dict:
        """获取当前配置（隐藏 API key 中间部分）。"""
        key = self._config.llm_api_key
        if len(key) > 8:
            masked = key[:4] + "****" + key[-4:]
        elif key:
            masked = "****"
        else:
            masked = ""
        return {
            "ok": True,
            "data": {
                "llm_backend": self._config.llm_backend,
                "llm_model": self._config.llm_model,
                "llm_api_key_masked": masked,
                "llm_base_url": self._config.llm_base_url or "",
                "tts_backend": self._config.tts_backend,
                "tts_voice": self._config.tts_voice,
                "language": self._config.language,
                "has_api_key": bool(key),
                "phone_brain": self.phone_brain_status(),
            },
        }

    def clear_history(self) -> dict:
        """清空对话历史。"""
        with self._lock:
            self._history.clear()
        return {"ok": True, "msg": "对话历史已清空"}

    def get_history(self) -> dict:
        """获取当前对话历史。"""
        with self._lock:
            return {
                "ok": True,
                "data": {"history": list(self._history)},
            }
