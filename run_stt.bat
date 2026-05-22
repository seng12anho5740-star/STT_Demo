@echo off
chcp 65001 >nul
title STT 语音转文字工具 v2.1

REM ================================================
REM  STT 语音转文字 — 一键启动脚本
REM  支持：交互录音 / 文件拖拽识别
REM ================================================

echo.
echo  ============================================
echo    语音转文字 v2.1 — 管线化重构版
echo    模型: base [带标点]    语言: 中文优先
echo    交互录音 / 文件拖拽 / 高效管线
echo  ============================================
echo.
echo  使用方式:
echo    ① 直接双击     - 交互录音模式(按回车录音)
echo    ② 拖拽文件到图标 - 处理音频/视频文件
echo.
echo  模型选择(命令行):
echo    python -m src.stt_demo 文件.mp4 --model=turbo
echo.
echo  正在启动, 请稍候...
echo.

REM === 设置项目根目录 (兼容任意盘符双击) ===
set "PROJ_DIR=%~dp0"
set "MAIN_MODULE=src.stt_demo"
set "PYTHON_EXE="

REM === 自动检测 Python (优先 conda 环境) ===
if exist "C:\Users\adas\anaconda3\envs\ai_audio\python.exe" (
    set "PYTHON_EXE=C:\Users\adas\anaconda3\envs\ai_audio\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel% equ 0 (
        set "PYTHON_EXE=python"
    ) else (
        echo [错误] 未找到 Python 解释器!
        echo 请确保已安装 Anaconda 或 Python 并加入 PATH。
        pause
        exit /b 1
    )
)

REM === 切换到项目目录 ===
cd /d "%PROJ_DIR%" || (
    echo [错误] 无法进入项目目录: %PROJ_DIR%
    pause
    exit /b 1
)

REM === 执行主程序 ===
echo [信息] 使用 Python: %PYTHON_EXE%
echo.

if not "%1"=="" (
    REM 文件拖拽模式: 处理传入的文件
    "%PYTHON_EXE%" -m %MAIN_MODULE% %* --lang=zh --model=base
) else (
    REM 交互录音模式
    "%PYTHON_EXE%" -m %MAIN_MODULE% --lang=zh --model=base
)

REM === 结果反馈 ===
echo.
if %errorlevel% neq 0 (
    echo [注意] 程序执行遇到错误 (退出码: %errorlevel%)
    echo 请检查上方错误信息后重试。
) else (
    echo 程序已正常结束。
)
echo 按任意键关闭窗口...
pause >nul
