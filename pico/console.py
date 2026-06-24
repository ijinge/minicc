"""终端美化模块：Rich 富文本 + 流式输出

使用 Rich 库实现：
1. 富文本输出（颜色、样式）
2. 流式输出（逐字符/逐词显示）
3. 进度条和任务
4. 表格展示
5. 面板布局
"""

from __future__ import annotations

import sys
import time
from typing import Any, Callable, Generator, Iterator

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.style import Style
from rich.table import Table
from rich.text import Text

# 全局 Console 实例
console = Console()


# ──────────────────────────────────────────────
# 基础输出
# ──────────────────────────────────────────────

def print_info(msg: str, **kwargs) -> None:
    """信息输出（蓝色）"""
    console.print(f"[blue]ℹ[/blue] {msg}", **kwargs)


def print_success(msg: str, **kwargs) -> None:
    """成功输出（绿色）"""
    console.print(f"[green]✓[/green] {msg}", **kwargs)


def print_warning(msg: str, **kwargs) -> None:
    """警告输出（黄色）"""
    console.print(f"[yellow]⚠[/yellow] {msg}", **kwargs)


def print_error(msg: str, **kwargs) -> None:
    """错误输出（红色）"""
    console.print(f"[red]✗[/red] {msg}", **kwargs)


def print_header(msg: str) -> None:
    """标题输出（粗体）"""
    console.print(f"\n[bold cyan]▶ {msg}[/bold cyan]\n")


def print_dim(msg: str, **kwargs) -> None:
    """暗淡输出（次要信息）"""
    console.print(f"[dim]{msg}[/dim]", **kwargs)


# ──────────────────────────────────────────────
# 流式输出
# ──────────────────────────────────────────────

class StreamingText:
    """流式文本输出器（使用 Rich）"""

    def __init__(
        self,
        prefix: str = "",
        suffix: str = "",
        style: str = "default",
        delay: float = 0.01,
        show_cursor: bool = True,
    ):
        self.prefix = prefix
        self.suffix = suffix
        self.style = style
        self.delay = delay
        self.show_cursor = show_cursor
        self._text = ""
        self._finished = False

    def print(self, text: str) -> None:
        """打印文本（不换行）"""
        self._text += text
        if self.show_cursor:
            cursor = "[blink]▋[/]"
        else:
            cursor = ""

        if self.style != "default":
            console.print(f"{self.prefix}[{self.style}]{self._text}[/{self.style}]{cursor}", end="", flush=True)
        else:
            console.print(f"{self.prefix}{self._text}{cursor}", end="", flush=True)

    def update(self, text: str) -> None:
        """更新显示的文本（覆盖之前的）"""
        self._text = text
        # 使用 \r 回到行首并清除
        if self.show_cursor:
            cursor = "[blink]▋[/]"
        else:
            cursor = ""

        if self.style != "default":
            console.print(
                f"\r{self.prefix}[{self.style}]{self._text}[/{self.style}]{cursor}",
                end="",
                flush=True,
            )
        else:
            console.print(f"\r{self.prefix}{self._text}{cursor}", end="", flush=True)

    def finish(self) -> None:
        """结束流式输出"""
        self._finished = True
        # 清除光标
        console.print()  # 换行

    def stream(self, text: str) -> Generator[str, None, None]:
        """逐字符流式生成器"""
        for char in text:
            yield char
            if self.delay > 0:
                time.sleep(self.delay)


def stream_print(
    text: str,
    prefix: str = "",
    style: str = "",
    char_delay: float = 0.005,
    word_delay: float = 0,
) -> None:
    """
    流式打印文本

    Args:
        text: 要打印的文本
        prefix: 前缀（如工具名）
        style: Rich 样式
        char_delay: 每个字符延迟（秒），0 为立即
        word_delay: 每个单词延迟（秒）
    """
    if char_delay > 0:
        # 逐字符模式
        if prefix:
            console.print(prefix, end="", style=style if style else None)

        for char in text:
            console.print(char, end="", flush=True, style=style if style else None)
            time.sleep(char_delay)

        console.print()  # 换行

    elif word_delay > 0:
        # 逐词模式
        if prefix:
            console.print(prefix, end=" ", style=style if style else None)

        for word in text.split():
            console.print(word, end=" ", flush=True, style=style if style else None)
            time.sleep(word_delay)

        console.print()  # 换行

    else:
        # 立即模式
        if prefix or style:
            console.print(prefix, text, style=style if style else None)
        else:
            console.print(text)


# ──────────────────────────────────────────────
# LLM 流式输出（用于模型响应）
# ──────────────────────────────────────────────

class LLMStreamer:
    """
    LLM 响应流式渲染器

    用法:
        streamer = LLMStreamer()
        for token in llm_stream:
            streamer.add_token(token)
        streamer.finish()
    """

    def __init__(
        self,
        show_thinking: bool = False,
        thinking_style: str = "dim italic",
        response_style: str = "",
    ):
        self.show_thinking = show_thinking
        self.thinking_style = thinking_style
        self.response_style = response_style
        self._buffer = ""
        self._thinking_buffer = ""
        self._is_thinking = False
        self._started = False

    def add_token(self, token: str) -> None:
        """添加一个 token"""
        if not self._started:
            self._started = True

        # 简单判断是否在思考（< > 标签或 think: 前缀）
        if token.strip() in ("<", "</", "<thinking", "</thinking", "**"):
            self._is_thinking = True
        elif token.strip() == ">" and self._is_thinking:
            self._is_thinking = False
            self._thinking_buffer += ">"
            console.print(
                f"[dim]{self._thinking_buffer}[/dim]",
                end="",
                flush=True,
            )
            self._thinking_buffer = ""
            return

        if self._is_thinking:
            self._thinking_buffer += token
        else:
            self._buffer += token
            style = self.response_style if self.response_style else None
            console.print(token, end="", flush=True, style=style)

    def finish(self) -> str:
        """结束流式输出，返回完整文本"""
        console.print()  # 换行
        return self._buffer

    def clear(self) -> None:
        """清除输出"""
        console.print("\r" + " " * (len(self._buffer) + len(self._thinking_buffer)), end="")


def stream_llm_response(
    tokens: Iterator[str],
    show_thinking: bool = True,
) -> str:
    """
    流式渲染 LLM 响应

    Args:
        tokens: token 生成器
        show_thinking: 是否显示思考过程

    Returns:
        完整的响应文本
    """
    streamer = LLMStreamer(show_thinking=show_thinking)
    for token in tokens:
        streamer.add_token(token)
    return streamer.finish()


# ──────────────────────────────────────────────
# 进度条和任务
# ──────────────────────────────────────────────

def create_progress() -> Progress:
    """创建进度条实例"""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    )


class ProgressContext:
    """进度条上下文管理器"""

    def __init__(self, description: str):
        self.description = description
        self.progress: Progress | None = None
        self.task_id: int | None = None

    def __enter__(self) -> "ProgressContext":
        self.progress = create_progress()
        self.progress.__enter__()
        self.task_id = self.progress.add_task(self.description, total=100)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.progress:
            self.progress.__exit__(exc_type, exc_val, exc_tb)

    def update(self, advance: float = 1, **kwargs) -> None:
        """更新进度"""
        if self.progress and self.task_id is not None:
            self.progress.update(self.task_id, advance=advance, **kwargs)

    def set_description(self, description: str) -> None:
        """更新描述"""
        if self.progress and self.task_id is not None:
            self.progress.update(self.task_id, description=description)


# ──────────────────────────────────────────────
# 表格展示
# ──────────────────────────────────────────────

def print_table(
    title: str,
    columns: list[str],
    rows: list[list[str]],
    show_lines: bool = True,
) -> None:
    """打印表格"""
    table = Table(title=title, show_lines=show_lines)

    for col in columns:
        table.add_column(col, style="cyan")

    for row in rows:
        table.add_row(*row)

    console.print(table)


def print_key_value_table(items: dict[str, str], title: str = "") -> None:
    """打印键值对表格"""
    table = Table(title=title, show_lines=False)

    table.add_column("Key", style="cyan bold")
    table.add_column("Value", style="white")

    for key, value in items.items():
        table.add_row(key, str(value))

    console.print(table)


# ──────────────────────────────────────────────
# 面板布局
# ──────────────────────────────────────────────

def print_panel(
    content: str,
    title: str = "",
    border_style: str = "blue",
    width: int | None = None,
) -> None:
    """打印面板"""
    from rich.panel import Panel

    panel = Panel(
        content,
        title=title,
        border_style=border_style,
        width=width,
    )
    console.print(panel)


def print_panels(*contents: tuple[str, str], **kwargs) -> None:
    """并排打印多个面板"""
    from rich.columns import Columns
    from rich.panel import Panel

    panels = [Panel(c, title=t, **kwargs) for c, t in contents]
    console.print(Columns(panels))


# ──────────────────────────────────────────────
# Markdown 渲染
# ──────────────────────────────────────────────

def print_markdown(md_text: str) -> None:
    """渲染 Markdown"""
    md = Markdown(md_text)
    console.print(md)


# ──────────────────────────────────────────────
# 诊断和调试
# ──────────────────────────────────────────────

def print_diagnostic(data: dict[str, Any], title: str = "Diagnostic") -> None:
    """打印诊断信息"""
    print_table(
        title=title,
        columns=["Key", "Value"],
        rows=[[k, str(v)] for k, v in data.items()],
        show_lines=False,
    )


def print_json(data: dict[str, Any], compact: bool = False) -> None:
    """打印 JSON（带颜色）"""
    from rich.json import JSON

    json_str = JSON(json=data, compact=compact)
    console.print(json_str)


# ──────────────────────────────────────────────
# 交互式确认
# ──────────────────────────────────────────────

def confirm(prompt: str, default: bool = False) -> bool:
    """确认提示"""
    return console.ask(
        f"[bold]{prompt}[/bold] ({'Y/n' if default else 'y/N'}): "
    ) in ("y", "Y", "yes", "Yes") or (
        default and console.input().strip() == ""
    )


def input_with_options(prompt: str, options: list[str]) -> str:
    """带选项的输入"""
    options_str = "/".join(f"[bold]{o}[/bold]" for o in options)
    while True:
        answer = console.input(f"[cyan]{prompt}[/cyan] ({options_str}): ").strip()
        if answer in options:
            return answer
        print_warning(f"请输入 {options_str} 之一")


# ──────────────────────────────────────────────
# 导出
# ──────────────────────────────────────────────

__all__ = [
    # Console 实例
    "console",
    # 基础输出
    "print_info",
    "print_success",
    "print_warning",
    "print_error",
    "print_header",
    "print_dim",
    # 流式输出
    "StreamingText",
    "stream_print",
    "stream_llm_response",
    "LLMStreamer",
    # 进度条
    "create_progress",
    "ProgressContext",
    # 表格
    "print_table",
    "print_key_value_table",
    # 面板
    "print_panel",
    "print_panels",
    # Markdown
    "print_markdown",
    # 诊断
    "print_diagnostic",
    "print_json",
    # 交互
    "confirm",
    "input_with_options",
]
