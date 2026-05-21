"""
转录器抽象接口 — Transcriber 及其实现

定义从处理后的音频到结构化文本的转换契约。
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TranscriptionResult:
    """结构化转录结果"""
    text: str
    language: str
    confidence: float


class Transcriber(ABC):
    """转录器抽象基类——所有语音模型实现必须继承此类"""

    @abstractmethod
    def transcribe(self, audio_data: np.ndarray, language: str = "auto") -> TranscriptionResult:
        """将音频转为结构化文本

        Args:
            audio_data: 一维 float32 音频数组 (16kHz, mono)
            language: 语言代码 ('auto' 自动检测, 'zh' 中文, 'en' 英文等)

        Returns:
            TranscriptionResult 包含识别文本、检测语言和置信度
        """
        ...


class WhisperTranscriber(Transcriber):
    """基于 OpenAI Whisper 的 Transcriber 实现"""

    # 模型推荐说明（供 CLI 界面展示用）
    MODEL_DESCRIPTIONS = {
        "tiny":   "极小 (75MB, 极快, 无标点)",
        "base":   "基础 (142MB, 快, ★带标点★ 推荐日常)",
        "small":  "小 (466MB, 中等, 标点+更高准确率)",
        "medium": "中 (1.5GB, 慢, 高质量)",
        "large":  "大 (3.1GB, 极慢, 极致准确率)",
        "turbo":  "涡轮 (1.5GB, 快, ★接近large精度★ 强推荐)",
    }

    SUPPORTED_LANGUAGES = {
        "auto": "自动检测",
        "zh": "中文",
        "en": "英文",
        "ja": "日文",
        "ko": "韩文",
        "fr": "法文",
        "de": "德文",
    }

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """懒加载 Whisper 模型"""
        if self._model is not None:
            return
        import whisper
        self._model = whisper.load_model(self.model_name)

    def transcribe(self, audio_data: np.ndarray, language: str = "auto") -> TranscriptionResult:
        """调用 Whisper 进行语音识别"""
        self._load_model()

        opts = {
            "fp16": False,
            "verbose": False,
            "without_timestamps": True,
        }
        if language != "auto":
            opts["language"] = language

        result = self._model.transcribe(audio_data, **opts)
        text = result.get("text", "").strip()
        detected_lang = result.get("language", "unknown")

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            confidence=0.0,  # Whisper API 不直接返回置信度，设为 0.0 占位
        )
