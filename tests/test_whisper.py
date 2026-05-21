"""
TDD 测试套件 — STT Core 管线模块

覆盖 AudioLoader、AudioPreprocessor、Transcriber、TextFormatter、ResultWriter
"""
import os
import tempfile
import numpy as np
import pytest


# ============================================================
# 测试 1：AudioPreprocessor — 音量归一化
# ============================================================
class TestAudioPreprocessor:
    """测试即将从 STTEngine 中拆出的独立音频预处理模块"""

    def test_normalize_silence_returns_zero(self):
        """全零音频归一化应返回全零（避免除零错误）"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        silence = np.zeros(16000, dtype=np.float32)
        result = preprocessor.normalize(silence)
        assert np.allclose(result, 0.0), "静音输入应返回全零"

    def test_normalize_peak_becomes_one(self):
        """峰值非零时，归一化后最大绝对值应为 1.0"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        audio = np.array([0.5, -0.8, 0.3, -0.2, 0.0], dtype=np.float32)
        result = preprocessor.normalize(audio)
        assert np.max(np.abs(result)) == pytest.approx(1.0), "归一化后峰值应为 1.0"

    def test_normalize_maintains_shape(self):
        """归一化不改变数组形状"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        audio = np.random.randn(16000).astype(np.float32)
        result = preprocessor.normalize(audio)
        assert result.shape == audio.shape, "形状应保持不变"

    def test_normalize_preserves_relative_amplitude(self):
        """归一化应保持相对振幅关系"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        audio = np.array([0.2, 0.4, -0.6], dtype=np.float32)
        result = preprocessor.normalize(audio)
        ratio_0_1 = result[0] / result[1]
        ratio_0_2 = result[0] / result[2]
        assert ratio_0_1 == pytest.approx(0.5), f"相对比例变了: {ratio_0_1}"
        assert ratio_0_2 == pytest.approx(-1.0 / 3.0), f"相对比例变了: {ratio_0_2}"


# ============================================================
# 测试 2：Transcriber 抽象接口
# ============================================================
class TestTranscriberInterface:
    """测试 Transcriber 抽象基类的契约"""

    def test_cannot_instantiate_abstract_transcriber(self):
        """Transcriber 是抽象类，不能直接实例化"""
        from src.stt_core.transcriber import Transcriber

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Transcriber()  # type: ignore

    def test_whisper_transcriber_implements_abstract_methods(self):
        """WhisperTranscriber 应实现所有抽象方法"""
        from src.stt_core.transcriber import WhisperTranscriber

        transcriber = WhisperTranscriber(model_name="tiny")
        assert hasattr(transcriber, "transcribe"), "应实现 transcribe 方法"
        assert callable(transcriber.transcribe), "transcribe 应是可调用的"

    def test_transcription_result_is_dataclass(self):
        """TranscriptionResult 应是一个数据类，携带 text/language/confidence"""
        from src.stt_core.transcriber import TranscriptionResult

        result = TranscriptionResult(
            text="你好世界",
            language="zh",
            confidence=0.95,
        )
        assert result.text == "你好世界"
        assert result.language == "zh"
        assert result.confidence == 0.95


# ============================================================
# 测试 3：TextFormatter — 段落格式化
# ============================================================
class TestTextFormatter:
    """测试独立的文本格式化模块"""

    def test_paragraph_breaks_on_punctuation(self):
        """句号、问号、感叹号处应分句，每2-3句组成一段"""
        from src.stt_core.formatter import TextFormatter

        formatter = TextFormatter()
        input_text = "今天天气真好。我们去公园吧。你带伞了吗？可能要下雨。好的。走吧。"
        result = formatter.format_paragraphs(input_text)
        paragraphs = result.split("\n\n")
        assert len(paragraphs) == 2, f"应为2段，实际{len(paragraphs)}段"
        assert "今天天气真好。我们去公园吧。你带伞了吗？" in paragraphs[0]
        assert "可能要下雨。好的。走吧。" in paragraphs[1]

    def test_empty_text_returns_empty(self):
        """空文本应返回空字符串"""
        from src.stt_core.formatter import TextFormatter

        formatter = TextFormatter()
        assert formatter.format_paragraphs("") == ""
        assert formatter.format_paragraphs(None) == ""


# ============================================================
# 测试 4：AudioLoader — 音频加载（Red 阶段）
# ============================================================
class TestAudioLoader:
    """测试从文件/麦克风加载音频的模块"""

    def test_load_wav_file_returns_float32_16khz_mono(self):
        """AudioLoader 加载 WAV 应返回 (float32 ndarray, sample_rate)"""
        from src.stt_core.loader import AudioLoader, AudioSource

        loader = AudioLoader()
        # 用已知的测试录音文件
        test_wav = os.path.join(
            os.path.dirname(__file__), "..", "recordings", "recording_20260520_211744.wav"
        )
        result = loader.load_file(test_wav)
        assert isinstance(result, AudioSource)
        assert isinstance(result.audio, np.ndarray)
        assert result.audio.dtype == np.float32
        assert result.sample_rate == 16000
        assert result.audio.ndim == 1  # mono

    def test_load_nonexistent_file_raises(self):
        """不存在的文件路径应抛出 FileNotFoundError"""
        from src.stt_core.loader import AudioLoader

        loader = AudioLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_file("nonexistent_file.wav")

    def test_load_unsupported_format_raises(self):
        """不支持的格式应抛出 ValueError"""
        from src.stt_core.loader import AudioLoader

        loader = AudioLoader()
        with pytest.raises(ValueError, match="unsupported format"):
            loader.load_file("test.xyz")


# ============================================================
# 测试 5：ResultWriter — 结果写入（Red 阶段）
# ============================================================
class TestResultWriter:
    """测试将转录结果写入文件和终端"""

    def test_write_txt_creates_file_with_content(self):
        """写入 TXT 应正确创建文件并包含元数据"""
        from src.stt_core.writer import ResultWriter
        from src.stt_core.transcriber import TranscriptionResult

        writer = ResultWriter()
        result = TranscriptionResult(text="你好世界", language="zh", confidence=0.95)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = writer.write_txt(result, output_dir=tmpdir, source_name="test")
            assert os.path.exists(filepath), f"文件应被创建: {filepath}"
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            assert "你好世界" in content
            assert "zh" in content
            assert "0.95" in content

    def test_write_txt_empty_text(self):
        """空文本也应写入文件（标记为无识别结果）"""
        from src.stt_core.writer import ResultWriter
        from src.stt_core.transcriber import TranscriptionResult

        writer = ResultWriter()
        result = TranscriptionResult(text="", language="", confidence=0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = writer.write_txt(result, output_dir=tmpdir, source_name="empty")
            assert os.path.exists(filepath)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            assert "(无识别结果)" in content or "无识别" in content

    def test_writer_creates_output_dir_if_not_exists(self):
        """如果输出目录不存在，应自动创建"""
        from src.stt_core.writer import ResultWriter
        from src.stt_core.transcriber import TranscriptionResult

        writer = ResultWriter()
        result = TranscriptionResult(text="hello", language="en", confidence=0.8)

        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = os.path.join(tmpdir, "new_subdir", "deep")
            filepath = writer.write_txt(result, output_dir=new_dir, source_name="auto_create")
            assert os.path.exists(filepath)


# ============================================================
# 测试 6：Pipeline Orchestrator（Red 阶段）
# ============================================================
class TestPipelineOrchestrator:
    """测试完整的管线编排"""

    def test_pipeline_wires_modules_together(self):
        """Pipeline Orchestrator 应正确编排所有模块"""
        from src.stt_core.pipeline import PipelineOrchestrator

        orchestrator = PipelineOrchestrator(
            model_name="tiny",  # 使用 tiny 模型避免下载耗时
        )
        assert hasattr(orchestrator, "process_file")
        assert callable(orchestrator.process_file)

    def test_process_file_returns_transcription_result(self):
        """处理文件应返回 TranscriptionResult"""
        from src.stt_core.pipeline import PipelineOrchestrator
        from src.stt_core.transcriber import TranscriptionResult

        test_wav = os.path.join(
            os.path.dirname(__file__), "..", "recordings", "recording_20260520_211744.wav"
        )
        if not os.path.exists(test_wav):
            pytest.skip("测试音频文件不存在，跳过集成测试")

        orchestrator = PipelineOrchestrator(model_name="tiny")
        result = orchestrator.process_file(test_wav, language="zh")
        assert isinstance(result, TranscriptionResult)
        assert isinstance(result.text, str)
        assert result.language is not None
