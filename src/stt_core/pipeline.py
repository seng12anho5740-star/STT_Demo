"""
管线编排模块 — Pipeline Orchestrator

编排 AudioLoader → AudioPreprocessor → Transcriber → TextFormatter → ResultWriter 调用链。
"""
from src.stt_core.loader import AudioLoader
from src.stt_core.preprocessor import AudioPreprocessor
from src.stt_core.transcriber import Transcriber, TranscriptionResult, WhisperTranscriber
from src.stt_core.formatter import TextFormatter
from src.stt_core.writer import ResultWriter


class PipelineOrchestrator:
    """STT 管线编排器——协调完整的语音转文本流程"""

    def __init__(
        self,
        model_name: str = "base",
        ffmpeg_path: str = "ffmpeg",
        transcriber: Transcriber | None = None,
    ):
        self.audio_loader = AudioLoader(ffmpeg_path=ffmpeg_path)
        self.audio_preprocessor = AudioPreprocessor()
        self.transcriber = transcriber or WhisperTranscriber(model_name=model_name)
        self.text_formatter = TextFormatter()
        self.result_writer = ResultWriter()

    def process_audio_array(
        self,
        audio_data: "np.ndarray",
        language: str = "auto",
        source_name: str = "audio",
        output_dir: str | None = None,
    ) -> TranscriptionResult:
        """处理音频数组，返回转录结果

        这是完整的管线处理链路，适用于已经加载好的音频数组（如麦克风录音）。
        包含：归一化 → 静音裁剪 → 转录 → 格式化 → 写入

        Args:
            audio_data: 一维 float32 音频数组 (16kHz, mono)
            language: 识别语言
            source_name: 源名称（用于输出文件名）
            output_dir: 输出目录（可选）

        Returns:
            TranscriptionResult 结构化转录结果
        """
        import numpy as np

        # 步骤 1: 输入校验
        if audio_data is None or len(audio_data) == 0:
            return TranscriptionResult(text="", language="unknown", confidence=0.0)

        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        if audio_data.ndim != 1:
            audio_data = audio_data.squeeze()

        # 步骤 2: 预处理——静音裁剪（去除首尾静音段）
        trimmed = self.audio_preprocessor.trim_silence(audio_data)
        if len(trimmed) == 0:
            return TranscriptionResult(text="", language="unknown", confidence=0.0)

        # 步骤 3: 预处理——音量归一化
        processed_audio = self.audio_preprocessor.normalize(trimmed)

        # 步骤 4: 转录
        result = self.transcriber.transcribe(processed_audio, language)

        # 步骤 5: 格式化文本
        formatted_text = self.text_formatter.format_paragraphs(result.text)
        result.text = formatted_text

        # 步骤 6: 写入文件（如果指定了输出目录）
        if output_dir and result.text:
            self.result_writer.write_txt(
                result, output_dir=output_dir, source_name=source_name
            )

        return result

    def process_file(
        self,
        file_path: str,
        language: str = "auto",
        output_dir: str | None = None,
    ) -> TranscriptionResult:
        """处理音频/视频文件，返回转录结果

        Args:
            file_path: 音频/视频文件路径
            language: 识别语言 ('auto' 自动检测, 'zh', 'en' 等)
            output_dir: 输出目录（可选，不提供则不写入文件）

        Returns:
            TranscriptionResult 结构化转录结果
        """
        # 步骤 1: 加载音频（含强制重采样到 16kHz）
        audio_source = self.audio_loader.load_file(file_path)

        # 步骤 2～6: 复用统一的数组处理链路
        return self.process_audio_array(
            audio_data=audio_source.audio,
            language=language,
            source_name=file_path,
            output_dir=output_dir,
        )
