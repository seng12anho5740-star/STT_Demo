"""
音频预处理模块 — AudioPreprocessor

负责对原始音频进行信号级处理（音量归一化、降噪滤波等），
输出处理后的 np.ndarray。
"""
import numpy as np


class AudioPreprocessor:
    """音频信号预处理器"""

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
