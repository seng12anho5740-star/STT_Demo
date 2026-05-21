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
        # 步骤 1: 加载音频
        audio_source = self.audio_loader.load_file(file_path)

        # 步骤 2: 预处理（音量归一化）
        processed_audio = self.audio_preprocessor.normalize(audio_source.audio)

        # 步骤 3: 转录
        result = self.transcriber.transcribe(processed_audio, language)

        # 步骤 4: 格式化文本
        formatted_text = self.text_formatter.format_paragraphs(result.text)

        # 更新格式化后的文本
        result.text = formatted_text

        # 步骤 5: 写入文件（如果指定了输出目录）
        if output_dir:
            self.result_writer.write_txt(
                result, output_dir=output_dir, source_name=file_path
            )

        return result
