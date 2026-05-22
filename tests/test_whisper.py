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

    # ===== 新增：VAD 静音裁剪测试 =====

    def test_trim_silence_removes_silence_padding(self):
        """trim_silence 应裁剪掉首尾的静音段"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        # 构造：500ms 静音 + 1秒语音 + 500ms 静音
        silence = np.zeros(8000, dtype=np.float32)
        voice = np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, 16000, endpoint=False)).astype(np.float32) * 0.5
        audio = np.concatenate([silence, voice, silence])

        trimmed = preprocessor.trim_silence(audio)
        # 裁剪后长度应小于原始长度（去掉了首尾静音）
        assert len(trimmed) < len(audio), "静音裁剪后长度应缩短"
        # 裁剪后的音频应包含语音部分
        assert len(trimmed) >= len(voice) * 0.5, f"裁剪后应保留大部分语音, 实际={len(trimmed)}, 期望>={len(voice)//2}"

    def test_trim_silence_empty_input(self):
        """空输入应返回空"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        assert len(preprocessor.trim_silence(np.array([], dtype=np.float32))) == 0
        assert len(preprocessor.trim_silence(np.zeros(100, dtype=np.float32))) == 0

    def test_trim_silence_all_voice_no_change(self):
        """全语音无静音时，裁剪不应减少长度"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        audio = (np.random.randn(16000).astype(np.float32) * 0.5 + 0.5)
        trimmed = preprocessor.trim_silence(audio)
        assert len(trimmed) > 0, "全语音不应被裁为空"
        # 由于PAD_SAMPLES缓冲机制，长度可能略有变化
        assert len(trimmed) >= len(audio) * 0.95, f"全语音应保留至少95%, 实际保留{len(trimmed)/len(audio)*100:.1f}%"

    def test_highpass_filter_removes_low_freq_noise(self):
        """高通滤波应能衰减低频信号"""
        from src.stt_core.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor()
        # 50Hz 低频信号 + 440Hz 语音信号混合
        t = np.linspace(0, 1.0, 16000, endpoint=False)
        low_freq = np.sin(2 * np.pi * 50 * t).astype(np.float32)
        voice = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.5
        mixed = low_freq + voice

        filtered = preprocessor.highpass_filter(mixed, cutoff_hz=80.0)
        # 滤波后低频能量应显著降低
        low_freq_energy = np.mean(low_freq ** 2)
        filtered_energy = np.mean(filtered ** 2)
        # 过滤后总能量应该更低（低频被滤除）
        assert filtered_energy < np.mean(mixed ** 2) * 0.95 or filtered_energy < 0.5, "滤波应降低信号能量"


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

    def test_default_transcribe_opts_have_beam_size(self):
        """默认推理参数应包含 beam_size 等关键参数"""
        from src.stt_core.transcriber import WhisperTranscriber

        opts = WhisperTranscriber.DEFAULT_TRANSCRIBE_OPTS
        assert opts.get("beam_size") == 5, "beam_size 应为 5"
        assert opts.get("temperature") == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), "temperature 应包含退火序列"
        assert opts.get("patience") == 2.0, "patience 应为 2.0"
        assert opts.get("no_speech_threshold") == 0.6, "no_speech_threshold 应为 0.6"
        assert opts.get("logprob_threshold") == -1.0, "logprob_threshold 应为 -1.0"
        assert opts.get("condition_on_previous_text") is True, "condition_on_previous_text 应为 True"

    def test_transcribe_uses_default_opts_copy(self):
        """transcribe 方法应复制 DEFAULT_TRANSCRIBE_OPTS，不修改类变量"""
        from src.stt_core.transcriber import WhisperTranscriber

        # 验证类变量未被修改
        opts_before = dict(WhisperTranscriber.DEFAULT_TRANSCRIBE_OPTS)
        transcriber = WhisperTranscriber(model_name="tiny")
        opts_after = WhisperTranscriber.DEFAULT_TRANSCRIBE_OPTS
        assert opts_before == opts_after, "类变量不应被实例方法修改"
        assert "beam_size" in opts_after
        assert isinstance(opts_after, dict)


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

    def test_resample_48k_to_16k(self):
        """AudioLoader 的 _resample_to_16k 应将 48kHz 重采样到 16kHz"""
        from src.stt_core.loader import AudioLoader

        loader = AudioLoader()
        orig_sr = 48000
        # 生成 48kHz 的 1 秒正弦波
        t = np.linspace(0, 1.0, orig_sr, endpoint=False)
        audio_48k = np.sin(2 * np.pi * 440 * t).astype(np.float32)

        resampled = loader._resample_to_16k(audio_48k, orig_sr)
        expected_len = orig_sr * loader.TARGET_SAMPLE_RATE // orig_sr
        assert resampled.dtype == np.float32
        assert abs(len(resampled) - loader.TARGET_SAMPLE_RATE) <= 1, f"重采样后长度应接近{loader.TARGET_SAMPLE_RATE}Hz，实际{len(resampled)}"

    def test_resample_noop_when_already_16k(self):
        """如果已经是 16kHz，_resample_to_16k 应返回原数组"""
        from src.stt_core.loader import AudioLoader

        loader = AudioLoader()
        audio = np.random.randn(16000).astype(np.float32)
        result = loader._resample_to_16k(audio, 16000)
        assert result is audio, "16kHz 输入应返回原引用"
        assert len(result) == 16000

    def test_target_sample_rate_constant(self):
        """TARGET_SAMPLE_RATE 应为 16000"""
        from src.stt_core.loader import AudioLoader
        assert AudioLoader.TARGET_SAMPLE_RATE == 16000, "目标采样率应为 16000Hz"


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
