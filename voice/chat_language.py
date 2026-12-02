#!/usr/bin/env python3
"""
Chat language profiles for Booster K1 robot-mic voice chat.

Phase-1: manual switch only. Default = zh.
"""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES = ("zh", "en", "th")
DEFAULT_LANGUAGE = "zh"

# Voice-mode keeps replies short to cut LLM + TTS latency.
VOICE_MAX_TOKENS = 80

LANGUAGE_PROFILES: dict[str, dict[str, Any]] = {
    "zh": {
        "label": "中文",
        "tts_voice": "zh-CN-YunxiNeural",
        "tts_rate": "+10%",
        "system_prompt": (
            "你是 Booster K1 人形机器人助手。只用中文简短回答，"
            "口语化，通常不超过 60 字，不要列表和 Markdown。"
        ),
        "sentence_delimiters": "。！？；\n!?;",
        "clause_delimiters": "，,、：:",
    },
    "en": {
        "label": "English",
        "tts_voice": "en-US-JennyNeural",
        "tts_rate": "+10%",
        "system_prompt": (
            "You are a Booster K1 humanoid robot assistant. "
            "Reply ONLY in clear spoken English. Keep answers short "
            "(usually under 40 words). No lists or Markdown."
        ),
        "sentence_delimiters": ".!?;\n。！？",
        "clause_delimiters": ",，、:",
    },
    "th": {
        "label": "ไทย",
        "tts_voice": "th-TH-PremwadeeNeural",
        "tts_rate": "+5%",
        "system_prompt": (
            "คุณเป็นผู้ช่วยหุ่นยนต์ Booster K1 "
            "ตอบเป็นภาษาไทยเท่านั้น ให้สั้น กระชับ พูดเหมือนคุยปากเปล่า "
            "โดยปกติไม่เกิน 60 คำ ห้ามใช้รายการหรือ Markdown"
        ),
        "sentence_delimiters": ".!?;\n。！？",
        "clause_delimiters": ",，、:",
    },
}


def normalize_language(lang: str | None) -> str:
    """Map aliases to zh|en|th; unknown → zh."""
    if not lang:
        return DEFAULT_LANGUAGE
    key = str(lang).strip().lower().replace("_", "-")
    aliases = {
        "zh": "zh",
        "zh-cn": "zh",
        "zh-hans": "zh",
        "cn": "zh",
        "chinese": "zh",
        "en": "en",
        "en-us": "en",
        "en-gb": "en",
        "english": "en",
        "th": "th",
        "th-th": "th",
        "thai": "th",
        "ไทย": "th",
    }
    return aliases.get(key, DEFAULT_LANGUAGE)


def get_profile(lang: str | None) -> dict[str, Any]:
    code = normalize_language(lang)
    return dict(LANGUAGE_PROFILES[code])


def estimate_tts_seconds(text: str, language: str = "zh") -> float:
    """Rough playback length for local mute (no second sleep after TTS)."""
    n = max(0, len((text or "").strip()))
    code = normalize_language(language)
    if code == "en":
        # ~13 chars/sec for English TTS
        sec = n / 13.0 + 0.4
    elif code == "th":
        sec = n / 10.0 + 0.5
    else:
        sec = n / 8.0 + 0.4
    return max(0.8, min(14.0, sec))
