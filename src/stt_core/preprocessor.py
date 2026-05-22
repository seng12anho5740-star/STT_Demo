"""
音频预处理模块 — AudioPreprocessor

负责对原始音频进行信号级处理：
  1. 音量归一化 (Normalize)
  2. 静音裁剪 (VAD / Silence Trim)
  3. 高通滤波 (HPF, 去除低频噪音)
"""
import numpy as np


class AudioPreprocessor:
    """音频信号预处理器"""

    # 静音检测阈值：绝对值小于此值视为静音
    SILENCE_THRESHOLD = 0.02
    # 静音裁剪时，首尾允许保留的静音样本数
    PAD_SAMPLES = 800  # 50ms @ 16kHz

    def normalize(self, audio_data: np.ndarray) -> np.ndarray:
        """音量归一化：将音频峰值归一化到 [-1, 1] 范围

        Args:
            audio_data: 一维 float32 音频数组

        Returns:
            归一化后的音频数组（形状不变）
        """
        if audio_data is None or len(audio_data) == 0:
            return audio_data

        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            return audio_data / max_val
        return audio_data  # 全零输入返回原值（避免除零）

    def trim_silence(self, audio_data: np.ndarray) -> np.ndarray:
        """裁剪首尾静音段

        从音频开头和结尾删除低于静音阈值的片段，
        但保留中间静音（保持自然语流停顿）。

        Args:
            audio_data: 一维 float32 音频数组

        Returns:
            裁剪后的音频数组
        """
        if audio_data is None or len(audio_data) == 0:
            return audio_data

        # 计算每个样本的绝对值
        abs_audio = np.abs(audio_data)

        # 如果整个音频的最大值都低于阈值，返回空数组
        if np.max(abs_audio) <= self.SILENCE_THRESHOLD:
            return np.array([], dtype=np.float32)

        # 从开头找到第一个非静音位置
        start_idx = 0
        step = min(self.PAD_SAMPLES, max(1, len(audio_data) // 10))
        for i in range(0, len(audio_data), step):
            if np.max(abs_audio[i:i + step]) > self.SILENCE_THRESHOLD:
                start_idx = max(0, i - self.PAD_SAMPLES // 2)  # 保留一点前导缓冲
                break

        # 从结尾找到最后一个非静音位置
        end_idx = len(audio_data)
        for i in range(len(audio_data), 0, -step):
            chunk_start = max(0, i - step)
            if np.max(abs_audio[chunk_start:i]) > self.SILENCE_THRESHOLD:
                end_idx = min(len(audio_data), i + self.PAD_SAMPLES // 2)
                break

        # 如果整个都是静音，返回空数组
        if start_idx >= end_idx:
            return np.array([], dtype=np.float32)

        return audio_data[start_idx:end_idx]

    def highpass_filter(self, audio_data: np.ndarray, cutoff_hz: float = 80.0) -> np.ndarray:
        """简单高通滤波器：去除低频噪音（如空调、风扇声）

        使用一阶 RC 高通滤波器。

        Args:
            audio_data: 一维 float32 音频数组 (16kHz)
            cutoff_hz: 截止频率 (Hz)，默认 80Hz 去除低频嗡嗡声

        Returns:
            滤波后的音频数组
        """
        import scipy.signal as signal

        nyquist = 8000.0  # 16kHz 的奈奎斯特频率
        normalized_cutoff = cutoff_hz / nyquist
        sos = signal.butter(4, normalized_cutoff, btype='high', output='sos')
        filtered = signal.sosfilt(sos, audio_data)
        return filtered.astype(np.float32)
