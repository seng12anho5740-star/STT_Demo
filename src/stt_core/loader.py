"""
音频加载模块 — AudioLoader

负责从不同来源（麦克风、音频文件、视频文件）加载原始音频数据，
输出统一的 AudioSource.
"""
import os
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioSource:
    """统一的音频源数据"""
    audio: np.ndarray    # 一维 float32 音频数据 (16kHz, mono)
    sample_rate: int     # 采样率 (Hz)
    duration: float      # 时长 (秒)
    source_path: str     # 源文件路径


class AudioLoader:
    """音频加载器：支持 WAV 文件和 ffmpeg 转码"""

    # 支持的音频格式
    AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
    # 支持的视频格式（提取音轨）
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

    TARGET_SAMPLE_RATE = 16000

    def __init__(self, ffmpeg_path: str = "ffmpeg"):
        self.ffmpeg_path = ffmpeg_path

    def load_file(self, file_path: str) -> AudioSource:
        """从文件加载音频

        Args:
            file_path: 音频或视频文件路径

        Returns:
            AudioSource 包含音频数据和元数据

        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的格式
        """
        # 先检查格式是否支持，再检查文件是否存在
        ext = os.path.splitext(file_path)[1].lower()
        all_supported = self.AUDIO_EXTS | self.VIDEO_EXTS
        if ext not in all_supported:
            raise ValueError(
                f"unsupported format: {ext}. "
                f"支持的格式: {', '.join(sorted(all_supported))}"
            )

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        if ext == ".wav":
            # WAV 直接用 soundfile 读取
            return self._load_wav(file_path)
        else:
            # 其他格式通过 ffmpeg 转码为 WAV
            return self._load_via_ffmpeg(file_path)

    def _resample_to_16k(self, audio: np.ndarray, orig_sr: int) -> np.ndarray:
        """将音频重采样到 16000Hz（使用 scipy.signal.resample）"""
        if orig_sr == self.TARGET_SAMPLE_RATE:
            return audio

        from scipy import signal

        num_samples = int(len(audio) * self.TARGET_SAMPLE_RATE / orig_sr)
        resampled = signal.resample(audio, num_samples)
        return resampled.astype(np.float32)

    def _load_wav(self, file_path: str) -> AudioSource:
        """直接读取 WAV 文件（强制重采样到 16000Hz）"""
        import soundfile as sf

        data, sr = sf.read(file_path)
        audio_1d = data.squeeze().astype(np.float32)
        if audio_1d.ndim > 1:
            # 多声道取平均值转为单声道
            audio_1d = np.mean(audio_1d, axis=1)

        # 强制重采样到 16kHz
        if sr != self.TARGET_SAMPLE_RATE:
            audio_1d = self._resample_to_16k(audio_1d, sr)
            sr = self.TARGET_SAMPLE_RATE

        duration = len(audio_1d) / sr

        return AudioSource(
            audio=audio_1d,
            sample_rate=sr,
            duration=duration,
            source_path=file_path,
        )

    def _load_via_ffmpeg(self, file_path: str) -> AudioSource:
        """通过 ffmpeg 将任意音频/视频文件转码为 16kHz mono WAV"""
        import soundfile as sf

        try:
            tmp_wav = os.path.join(
                tempfile.gettempdir(), f"stt_loader_{os.getpid()}.wav"
            )

            # 使用 ffmpeg 转码
            cmd = [
                self.ffmpeg_path, "-i", file_path,
                "-vn",                     # 忽略视频流
                "-acodec", "pcm_s16le",    # WAV 格式
                "-ar", "16000",            # 16kHz
                "-ac", "1",                # 单声道
                "-y",                      # 覆盖已有
                tmp_wav,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg 解码失败: {result.stderr.strip()[:200]}"
                )

            data, sr = sf.read(tmp_wav)
            audio_1d = data.squeeze().astype(np.float32)
            duration = len(audio_1d) / sr

            # 清理临时文件
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

            return AudioSource(
                audio=audio_1d,
                sample_rate=sr,
                duration=duration,
                source_path=file_path,
            )

        except subprocess.TimeoutExpired:
            raise RuntimeError("ffmpeg 解码超时（超过5分钟）")
