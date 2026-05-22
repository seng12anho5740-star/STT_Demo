"""
语音转文字 (STT) 增强版 v2.1 — 管线化重构版

基于 src/stt_core/ 管线模块构建。
支持两种模式：
  1. 交互录音模式：实时录音 → 保存 WAV + TXT
  2. 文件处理模式：传入音频/视频 → 输出 TXT 文稿

见 docs/CONTEXT.md 了解项目术语规范。
"""

import io
import os
import sys
import argparse
from datetime import datetime

import numpy as np

# 解决 Windows 终端中文乱码
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleCP(65001)
        kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass

from src.stt_core.pipeline import PipelineOrchestrator
from src.stt_core.transcriber import WhisperTranscriber, TranscriptionResult


# ============================================================
# 路径配置 — 输出文件夹
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(BASE_DIR, "recordings")
TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "transcripts")

os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)


# ============================================================
# 彩色终端输出
# ============================================================
class Colors:
    BOLD = "\033[1m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    RED = "\033[91m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    RESET = "\033[0m"


def color_print(text: str, color: str = "", bold: bool = False) -> None:
    prefix = Colors.BOLD if bold else ""
    print(f"{prefix}{color}{text}{Colors.RESET}")


def info(text: str) -> None:
    color_print(f"[信息] {text}", Colors.CYAN)


def success(text: str) -> None:
    color_print(text, Colors.GREEN, bold=True)


def warn(text: str) -> None:
    color_print(f"[警告] {text}", Colors.YELLOW)


def error(text: str) -> None:
    color_print(f"[错误] {text}", Colors.RED, bold=True)


def highlight(text: str) -> None:
    color_print(text, Colors.MAGENTA, bold=True)


# ============================================================
# 交互录音模式（保留 Recorder 类，通过管线识别）
# ============================================================
class Recorder:
    """录音封装（使用 sounddevice）"""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.recording: list[np.ndarray] = []
        self.is_recording = False
        self.stream = None

    def start(self) -> None:
        import sounddevice as sd

        self.recording = []
        self.is_recording = True
        try:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=self._callback,
                dtype="float32",
            )
            self.stream.start()
            info("录音已开始...")
        except Exception as e:
            self.is_recording = False
            error(f"启动录音失败: {e}")
            raise

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            warn(f"录音状态异常: {status}")
        if self.is_recording:
            self.recording.append(indata.copy())

    def stop(self):
        if not self.is_recording:
            return None, None
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if not self.recording:
            warn("未录制到任何音频")
            return None, None
        audio_data = np.concatenate(self.recording, axis=0)
        return audio_data.squeeze().astype(np.float32), audio_data


def run_interactive_mode(orchestrator: PipelineOrchestrator, language: str = "auto"):
    """交互式录音 + 识别，保存 WAV 和 TXT 到 recordings/"""
    import sounddevice as sd

    devices = sd.query_devices()
    input_devices = [d for d in devices if d["max_input_channels"] > 0]
    if not input_devices:
        error("未检测到麦克风！")
        return
    info(f"检测到 {len(input_devices)} 个麦克风设备")

    lang_label = WhisperTranscriber.SUPPORTED_LANGUAGES.get(language, language)
    success(f"🎤 交互录音模式  |  语言: {lang_label}")
    print("-" * 65)

    while True:
        try:
            print()
            color_print("🎤 【按回车键】开始录音...", Colors.CYAN, bold=True)
            input()

            recorder = Recorder()
            recorder.start()
            color_print("🔴 正在录音，请说话... 【再按一次回车键】结束录音", Colors.YELLOW, bold=True)
            input()

            audio_1d, audio_2d = recorder.stop()
            if audio_1d is None:
                continue

            # 保存原始 WAV
            import soundfile as sf

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            wav_path = os.path.join(RECORDINGS_DIR, f"recording_{timestamp}.wav")
            sf.write(wav_path, audio_2d, 16000)
            size_kb = os.path.getsize(wav_path) / 1024
            info(f"原始音频已保存: {wav_path} ({size_kb:.1f} KB)")

            # 通过完整管线识别（归一化→静音裁剪→转录→格式化）
            result = orchestrator.process_audio_array(
                audio_1d, language=language, source_name=f"recording_{timestamp}",
                output_dir=TRANSCRIPTS_DIR
            )

            # 保存 TXT 文稿
            txt_path = os.path.join(RECORDINGS_DIR, f"recording_{timestamp}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"录音时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"识别语言: {result.language}\n")
                f.write(f"置信度: {result.confidence:.2f}\n")
                f.write("=" * 40 + "\n\n")
                f.write(result.text if result.text else "(无识别结果)")
            info(f"文稿已保存: {txt_path}")

            # 终端显示
            print()
            if result.text:
                success("📝 识别结果：")
                print()
                color_print(f"   {result.text}", Colors.GREEN, bold=True)
                print()
            else:
                warn("⚠️ 未识别到有效语音，请重试")
            print()
            print("-" * 65)
            color_print("按回车键继续录音，或输入 q 退出", Colors.CYAN)
            if input().strip().lower() == "q":
                break

        except KeyboardInterrupt:
            info("用户中断")
            break
        except Exception as e:
            error(f"运行出错: {e}")
            break

    success("👋 感谢使用！")


# ============================================================
# 文件处理模式（使用管线）
# ============================================================
def run_file_mode(orchestrator: PipelineOrchestrator, file_path: str, language: str = "auto"):
    """处理外部音频/视频文件，输出 TXT 到 transcripts/"""
    try:
        result = orchestrator.process_file(file_path, language=language, output_dir=TRANSCRIPTS_DIR)
    except FileNotFoundError as e:
        error(str(e))
        return
    except ValueError as e:
        error(str(e))
        return
    except Exception as e:
        error(f"处理失败: {e}")
        return

    # 终端显示
    print()
    if result.text:
        success("📝 识别结果：")
        print()
        color_print(f"   {result.text}", Colors.GREEN, bold=True)
        print()
    else:
        warn("⚠️ 未识别出文字")

    # 查找最后一篇输出文件
    files = sorted(os.listdir(TRANSCRIPTS_DIR), reverse=True)
    if files:
        latest = os.path.join(TRANSCRIPTS_DIR, files[0])
        success(f"✅ 输出文件: {latest}")


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="🎙️ 语音转文字工具 v2.1 - 管线化重构版",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s                                    # 交互录音模式（按回车录音）
  %(prog)s voice.mp3                          # 处理音频文件
  %(prog)s video.mp4 --lang=zh                # ★推荐: 处理视频并识别中文
  %(prog)s video.mp4 --lang=zh --model=base   # ★推荐: base模型(带标点)
  %(prog)s video.mp4 --lang=zh --model=turbo  # ★推荐: turbo模型(高性能)
  %(prog)s --lang=zh                          # 交互模式，指定中文
        """,
    )
    parser.add_argument("file", nargs="?", default=None,
                        help="音频/视频文件路径（留空则进入交互录音模式）")
    parser.add_argument("--lang", default="auto",
                        choices=list(WhisperTranscriber.SUPPORTED_LANGUAGES.keys()),
                        help="识别语言 (默认: auto 自动检测; 中文推荐 --lang=zh)")
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large", "turbo"],
                        help="Whisper 模型大小 (默认: base 带标点; 高性能推荐 turbo)")

    args = parser.parse_args()

    # 显示欢迎信息
    print()
    color_print("=" * 70, Colors.CYAN)
    success("   🎙️  语音转文字 (STT) v2.1 — 管线化重构版")
    highlight("   交互录音  |  文件处理  |  管线架构  |  可测试")
    color_print("=" * 70, Colors.CYAN)
    print()
    info(f"输出目录:")
    info(f"  🎧 录音保存 → {RECORDINGS_DIR}  (WAV + TXT)")
    info(f"  📄 文稿输出 → {TRANSCRIPTS_DIR}  (TXT)")
    print()
    info(f"模型: {args.model}")
    info(f"语言: {WhisperTranscriber.SUPPORTED_LANGUAGES.get(args.lang, args.lang)}")
    print()

    # 初始化管线
    info(f"正在加载 Whisper 模型 '{args.model}' ...")
    orchestrator = PipelineOrchestrator(model_name=args.model)
    # 主动加载模型，显示加载进度
    if hasattr(orchestrator.transcriber, '_load_model'):
        orchestrator.transcriber._load_model()
    print()

    # 判断模式
    if args.file:
        info(f"模式: 文件处理 → {args.file}")
        run_file_mode(orchestrator, args.file, args.lang)
    else:
        info(f"模式: 交互录音")
        print()
        run_interactive_mode(orchestrator, args.lang)

    print()


if __name__ == "__main__":
    main()
