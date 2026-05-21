# STT Demo — Speech-to-Text Pipeline

一个基于 Whisper 的本地离线语音转文本管线工具，支持交互录音和文件处理两种入口。

## Language

**AudioLoader**:
负责从不同来源（麦克风、音频文件、视频文件）加载原始音频数据，输出统一的 `np.ndarray` (float32, 16kHz, mono)。
_Avoid_: AudioReader, AudioSource

**AudioPreprocessor**:
对原始音频进行信号级处理，如音量归一化、降噪滤波，输出处理后的 `np.ndarray`。
_Avoid_: AudioNormalizer, AudioEnhancer

**Transcriber**:
抽象接口，定义将处理后的音频转换为结构化文本的行为。输入 `(audio: np.ndarray, language: str)`，输出 `TranscriptionResult`。
_Avoid_: STTEngine, Recognizer, SpeechModel

**WhisperTranscriber**:
`Transcriber` 的具体实现，内部封装 OpenAI Whisper 的模型加载与 `transcribe()` 调用。
_Avoid_: WhisperModel, STTEngine (已废弃)

**TranscriptionResult**:
包含识别文本 (`text: str`)、检测语言 (`language: str`)、置信度 (`confidence: float`) 的结构化数据类。

**TextFormatter**:
将 `TranscriptionResult.text` 按段落规则格式化（分段、标点整理），输出美观的可读文本。

**ResultWriter**:
将格式化后的文本写入文件（TXT）并输出到终端，负责文件路径管理。
_Avoid_: FileSaver, OutputWriter

**Pipeline Orchestrator**:
编排 `AudioLoader → AudioPreprocessor → Transcriber → TextFormatter → ResultWriter` 调用链的函数或类。

**app_config**:
从 `.env` 文件和环境变量加载的应用配置，包含 `ffmpeg_path`、`model_name`、`output_dirs` 等。
_Avoid_: hardcoded paths, Config (过于通用)

## Flagged ambiguities

- **"STTEngine"**: 旧代码中 `STTEngine` 类同时承担了模型管理、预处理、识别、格式化四重职责。重构后废弃此术语，拆分出 `Transcriber`（抽象） + `WhisperTranscriber`（实现） + `AudioPreprocessor`（独立模块）。
- **"ffmpeg 路径"**: 旧代码硬编码为 `C:\Users\adas\...\ffmpeg.exe`。重构后通过 `app_config.ffmpeg_path` 从 `.env` 文件读取，避免泄露本机路径。

## Example dialogue

**Dev**: 用户上传了一个 30 分钟的 MP4 录播课，Pipeline Orchestrator 应该怎么处理？

**Domain Expert**: AudioLoader 先提取并重采样为 16kHz 单声道浮点数组，AudioPreprocessor 做音量归一化确保 Whisper 识别稳定，然后 WhisperTranscriber 用 turbo 模型做语音转文本，TextFormatter 按句号分段，最后 ResultWriter 把文稿写入 `transcripts/` 目录。

**Dev**: 如果用户想换用 faster-whisper 模型呢？

**Domain Expert**: 直接实现一个新的 `FasterWhisperTranscriber` 继承 `Transcriber` 接口，通过配置文件切换实现类就行，管线其他部分不需要改动。这正是接口抽象的价值。
