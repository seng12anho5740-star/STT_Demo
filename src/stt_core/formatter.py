"""
文本格式化模块 — TextFormatter

负责将 TranscriptionResult.text 按段落规则格式化（分段、标点整理），
输出美观的可读文本。
"""
import re


class TextFormatter:
    """文本后处理器：分段、整理标点间距"""

    def format_paragraphs(self, text: str) -> str:
        """将识别文本按段落格式化

        - 根据句号、问号、感叹号、省略号分句
        - 每2-3句组成一段
        - 空文本返回空字符串

        Args:
            text: 原始识别文本

        Returns:
            格式化后的文本（段落间双换行分隔）
        """
        if not text:
            return ""

        # 根据句号、问号、感叹号、省略号分句
        sentences = re.split(r'(?<=[。！？\.\!\?])', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return ""

        # 每3句组成一段
        paragraphs = []
        for i in range(0, len(sentences), 3):
            para = ''.join(sentences[i:i+3])
            paragraphs.append(para)

        return '\n\n'.join(paragraphs)
