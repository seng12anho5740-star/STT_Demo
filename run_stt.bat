@echo off
chcp 65001 >nul
echo ================================================
echo   🎙️ 语音转文字 v2.0 - 增强版
echo   模型: base (带标点)  |  语言: 中文优先
echo   交互录音 / 文件拖拽 / 双语支持
echo ================================================
echo.
echo 使用方式：
echo   ① 直接双击       → 交互录音模式（按回车录音）
echo   ② 拖拽文件到图标 → 处理音频/视频文件（自动识别中文）
echo   ③ 命令行运行     → 可指定更多参数
echo.
echo 命令行进阶用法:
echo   python stt_demo.py 文件.mp4 --lang=zh --model=base    ★日常推荐
echo   python stt_demo.py 文件.mp4 --lang=zh --model=turbo   ★高精度推荐
echo   python stt_demo.py --help                             查看全部选项
echo.
echo 正在启动，请稍候...
echo.

REM 如果拖入文件，默认用 base 模型 + 中文识别
if not "%1"=="" (
    C:\Users\adas\anaconda3\envs\ai_audio\python.exe "%~dp0stt_demo.py" %* --lang=zh --model=base
) else (
    C:\Users\adas\anaconda3\envs\ai_audio\python.exe "%~dp0stt_demo.py" --lang=zh --model=base
)

echo.
echo 程序已退出，按任意键关闭窗口...
pause >nul
