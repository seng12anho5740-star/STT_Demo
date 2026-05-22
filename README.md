# 🎙️ STT Demo — 语音转文字管线工具

> **基于 OpenAI Whisper 的本地离线语音转文本管线工具，支持交互录音和文件处理双入口。**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Whisper-base%20%7C%20turbo-green" alt="Whisper">
  <img src="https://img.shields.io/badge/Tests-26%20passing-brightgreen" alt="26 tests passing">
</p>

---

## 📋 项目简介

STT Demo 是一个基于 **OpenAI Whisper** 的本地离线语音识别工具。它采用 **管线化架构** 设计，将音频加载、预处理、语音识别、文本格式化和结果写入解耦为独立模块，便于测试、维护和扩展。

**核心能力：**
- 🎤 **交互录音**：按回车开始/停止录音，实时识别并保存文稿
- 📁 **文件处理**：支持 WAV / MP3 / MP4 / AVI / MKV 等主流音频视频格式
- 🧠 **模型可选**：支持 tiny / base / small / medium / large / turbo 六种 Whisper 模型
- 🌐 **多语言**：支持中文、英文、日文、韩文等多语言自动检测或指定

---

## 🏗️ 核心架构

项目采用 **管线编排器模式**，将语音转文本流程拆分为 6 个独立模块：

```
┌─────────────┐    ┌─────────────────┐    ┌──────────────┐
│ AudioLoader │───→│ AudioPreprocessor│───→│  Transcriber │
│  (加载音频)  │    │ (归一化+静音裁剪) │    │ (Whisper推理) │
└─────────────┘    └─────────────────┘    └──────┬───────┘
                                                 │
┌─────────────┐    ┌─────────────────┐          │
│ ResultWriter│←───│  TextFormatter  │←──────────┘
│ (写入TXT文件)│    │  (段落格式化)   │
└─────────────┘    └─────────────────┘
```

| 模块 | 文件 | 职责说明 |
|------|------|----------|
| **AudioLoader** | `src/stt_core/loader.py` | 从 WAV / MP4 等文件加载音频，强制重采样到 **16kHz 单声道 float32** |
| **AudioPreprocessor** | `src/stt_core/preprocessor.py` | 音量归一化、首尾静音裁剪 (VAD)、高通滤波去噪 |
| **Transcriber** | `src/stt_core/transcriber.py` | 抽象接口，定义 `transcribe(audio, language) → TranscriptionResult` |
| **WhisperTranscriber** | `src/stt_core/transcriber.py` | Whisper 实现，使用 `beam_size=5` + 多温度退火策略等高质量推理参数 |
| **TextFormatter** | `src/stt_core/formatter.py` | 按标点符号分句分段，输出美观可读文本 |
| **ResultWriter** | `src/stt_core/writer.py` | 将结果写入 TXT 文件，附带元数据（语言、置信度、时间戳） |
| **PipelineOrchestrator** | `src/stt_core/pipeline.py` | 编排完整管线调用链，提供 `process_file()` 和 `process_audio_array()` 双入口 |

---

## 🔧 环境依赖

### 必要环境

| 依赖 | 版本要求 | 说明 |
|------|----------|------|
| **Python** | 3.10 | 推荐使用 Anaconda 管理 |
| **Anaconda 环境** | `ai_audio` | 已配置好所有依赖的专用环境 |
| **ffmpeg** | 任意版本 | 用于音频/视频格式转码 |

### Python 依赖

```
openai-whisper    # Whisper 语音识别模型
soundfile         # WAV 音频读写
sounddevice       # 麦克风录音
numpy             # 数值计算
scipy             # 音频重采样 + 高通滤波
pytest            # 单元测试框架
```

---

## 🚀 快速开始

### 方法一：双击运行（推荐新手）

在文件资源管理器中找到项目根目录，**双击 `run_stt.bat`**：

```
E:\03_Projects\STT_Demo\
├── run_stt.bat       ← 双击这个文件！
├── src/
├── tests/
└── recordings/
```

**操作流程：**
1. 双击 `run_stt.bat` → 自动打开 CMD 窗口
2. 按 **回车键** → 开始录音（对着麦克风说话）
3. 再按 **回车键** → 结束录音，等待识别结果
4. 查看识别文字，按 `q` 退出

**高级用法 — 拖拽文件识别：**
直接将音频/视频文件拖拽到 `run_stt.bat` 图标上，即可自动识别。

---

### 方法二：命令行运行（进阶）

```powershell
# 1. 进入项目目录
cd E:\03_Projects\STT_Demo

# 2. 交互录音模式
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m src.stt_demo --lang=zh --model=base

# 3. 文件处理模式
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m src.stt_demo recordings/抖音2026520-465768.mp4 --lang=zh --model=base

# 4. 高精度模式（推荐 turbo 模型）
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m src.stt_demo your_video.mp4 --lang=zh --model=turbo
```

### 命令行参数说明

| 参数 | 可选值 | 默认值 | 说明 |
|------|--------|--------|------|
| `file` | 文件路径 | 无 | 音频/视频文件路径（留空则交互录音） |
| `--lang` | `auto`, `zh`, `en`, `ja`, `ko` 等 | `auto` | 识别语言 |
| `--model` | `tiny`, `base`, `small`, `medium`, `large`, `turbo` | `base` | Whisper 模型大小 |

**模型选择建议：**

| 模型 | 大小 | 速度 | 推荐场景 |
|------|------|------|----------|
| `tiny` | 75 MB | ⚡ 极快 | 测试、低资源环境 |
| `base` | 142 MB | ⚡ 快 | **日常推荐 ★** 带标点 |
| `turbo` | 1.5 GB | ⚡ 快 | **高精度推荐 ★** 接近 large 质量 |

---

## 🧪 测试

项目包含 **26 项单元测试**，覆盖所有核心模块：

```powershell
cd E:\03_Projects\STT_Demo

# 运行全部测试（排除需要推理的集成测试）
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m pytest tests/test_whisper.py -v

# 运行特定测试类
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m pytest tests/test_whisper.py::TestAudioPreprocessor -v

# 运行带实时输出的测试
C:\Users\adas\anaconda3\envs\ai_audio\python.exe -m pytest tests/test_whisper.py -v --tb=short
```

**测试覆盖范围：**
- ✅ **AudioPreprocessor** — 音量归一化 (4项) + 静音裁剪 (3项) + 高通滤波 (1项)
- ✅ **Transcriber** — 抽象接口契约 (3项) + 推理参数校验 (2项)
- ✅ **TextFormatter** — 段落格式化 (2项)
- ✅ **AudioLoader** — WAV 加载 (1项) + 异常处理 (2项) + 重采样 (3项)
- ✅ **ResultWriter** — TXT 写入 (3项)
- ✅ **PipelineOrchestrator** — 管线编排 (2项)

---

## 📂 项目结构

```
E:\03_Projects\STT_Demo/
├── run_stt.bat              # 一键启动脚本（双击运行）
├── README.md                # 本文件
├── requirements.txt         # Python 依赖清单
├── docs/
│   ├── CONTEXT.md           # 核心术语规范（架构文档）
│   └── instructions.md      # 使用说明（旧版）
├── src/
│   ├── stt_demo.py          # 主程序入口（CLI 交互/文件处理）
│   └── stt_core/
│       ├── __init__.py      # 模块初始化
│       ├── loader.py        # AudioLoader — 音频加载
│       ├── preprocessor.py  # AudioPreprocessor — 预处理(VAD+归一化)
│       ├── transcriber.py   # Transcriber — 抽象接口 + Whisper实现
│       ├── formatter.py     # TextFormatter — 段落格式化
│       ├── writer.py        # ResultWriter — 文本写入
│       └── pipeline.py      # PipelineOrchestrator — 管线编排
├── tests/
│   └── test_whisper.py      # 26 项单元测试
├── recordings/              # 录音文件目录
└── transcripts/             # 识别文稿输出目录
```

---

## 🎯 性能调优

### 识别准确率优化

本项目的 WhisperTranscriber 已配置 **高质量推理参数**：

```python
# 关键参数（对比 Whisper 默认值）
beam_size = 5                     # 提高搜索广度，显著提升准确率
temperature = (0.0, 0.2, ..., 1.0) # 多温度退火策略
patience = 2.0                    # Beam Search 耐心值
no_speech_threshold = 0.6         # 过滤静音误识别
compression_ratio_threshold = 2.4 # 防止过短/过长输出
condition_on_previous_text = True # 利用上下文改善连贯性
```

### 预处理优化

- **静音裁剪 (VAD)**：自动去除录音首尾的空白段，减少模型无效计算
- **音量归一化**：峰值归一化到 [-1, 1]，确保不同录制设备一致性
- **重采样**：所有音频统一重采样到 16kHz，符合 Whisper 输入要求

---

## 📜 许可证

本项目仅供学习和个人使用。

---

<p align="center">
  <sub>Built with ❤️ using OpenAI Whisper + TDD 开发流程</sub>
</p>
