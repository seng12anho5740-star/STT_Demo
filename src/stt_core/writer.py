"""
结果写入模块 — ResultWriter

负责将 TranscriptionResult 写入 TXT 文件并输出到终端。
"""
import os
from datetime import datetime

from src.stt_core.transcriber import TranscriptionResult


class ResultWriter:
    """将转录结果持久化到文件并展示到终端"""

    def write_txt(
        self,
        result: TranscriptionResult,
        output_dir: str,
        source_name: str = "recording",
    ) -> str:
        """将转录结果写入 TXT 文件

        Args:
            result: 转录结果
            output_dir: 输出目录
            source_name: 源文件名（用于生成 TXT 文件名）

        Returns:
            创建的 TXT 文件路径
        """
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = os.path.splitext(os.path.basename(source_name))[0]
        filename = f"{stem}_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)

        content_parts = [
            f"来源文件: {source_name}",
            f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"识别语言: {result.language}",
            f"置信度: {result.confidence:.2f}",
            "=" * 50 + "\n",
        ]

        if result.text:
            content_parts.append(result.text)
        else:
            content_parts.append("(无识别结果)")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(content_parts))

        return filepath
