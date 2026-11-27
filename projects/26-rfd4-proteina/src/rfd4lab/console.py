"""
rfd4lab.console — 终端输出helpers / stdlib-only ANSI console helpers
====================================================================================

上游三个脚本各自抄了一份一模一样的 ``class C`` 和 ``rule/info/warn/err/ok``，
这里把它们合成一份，并补上 Windows 的 VT 开关——上游是 Linux-only 的，没这个问题，
而本复现必须在 Windows 上跑。

The three upstream scripts each carry an identical copy of ``class C`` and of
``rule/info/warn/err/ok``. This is the single shared copy, plus the Windows VT switch the
Linux-only upstream never needed and this reproduction does.

规矩 / Rules:
  · 只用标准库 —— ``import rfd4lab.console`` 必须在零第三方依赖下成功。
    Stdlib only: importing this module must work with zero third-party packages.
  · 非 TTY 或设了 NO_COLOR 就自动关颜色，这样重定向到文件和 pytest 捕获都是干净文本。
    Colour auto-disables when stdout is not a TTY or NO_COLOR is set, so redirected output
    and pytest capture stay plain text.
  · 开 VT 的那段**永远不能抛** —— 控制台句柄在服务、管道、IDE 里什么情况都可能出现。
    The VT-enabling block can never raise: the console handle behaves unpredictably under
    services, pipes and IDE terminals.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import sys
import textwrap

__all__ = ["COLOUR_ENABLED", "C", "banner", "err", "info", "ok", "render_cmd", "rule", "warn"]

#: 分隔线/抬头的最大宽度 / max width of a rule or banner. 上游也是 min(terminal, 100)。
_MAX_WIDTH = 100

#: ENABLE_VIRTUAL_TERMINAL_PROCESSING，来自 Windows 的 consoleapi.h。
#: From Windows' consoleapi.h; -11 is STD_OUTPUT_HANDLE.
_ENABLE_VT = 0x0004
_STD_OUTPUT_HANDLE = -11


def _enable_windows_vt() -> None:
    """在 Windows 上打开 ANSI 转义支持；任何失败都静默吞掉 / enable VT on Windows, never raises."""
    if os.name != "nt":
        return
    try:
        # ctypes 在这里**惰性导入**：非 Windows 平台连 windll 属性都没有，不值得为它付导入成本。
        # ctypes is imported lazily: non-Windows builds have no `windll` at all.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(_STD_OUTPUT_HANDLE)
        mode = wintypes.DWORD()
        # GetConsoleMode 在句柄是管道/文件时返回 0，这时没有控制台可配置，直接放弃。
        # GetConsoleMode returns 0 when the handle is a pipe or file: nothing to configure.
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | _ENABLE_VT)
    except Exception:
        # 故意吞掉一切：颜色是锦上添花，拿不到就降级成纯文本，绝不让它弄垮调用方。
        # Deliberately swallow everything: colour is cosmetic, plain text is a fine fallback,
        # and this must never take the caller down.
        pass


def _ensure_utf8_streams() -> None:
    """把 stdout/stderr 切到 UTF-8；任何失败都静默吞掉 / force UTF-8 streams, never raises."""
    # ★ 为什么必须有这一步 ★
    # 本包的输出是中英双语的。Windows 控制台默认代码页是 cp1252/cp936，
    # 一旦 print 到它，CPython 会抛 UnicodeEncodeError 直接把程序打断 ——
    # 不是显示成问号，是**崩溃**。在 Cursor 的集成终端里同样会发生。
    # 这不是锦上添花，是「能不能跑起来」的问题，所以放在模块导入时做。
    # ★ Why this is mandatory ★ this package prints bilingual text, and a Windows
    # console defaulting to cp1252/cp936 raises UnicodeEncodeError on the first
    # Chinese character — it CRASHES rather than degrading to question marks, in
    # Cursor's integrated terminal too. Hence: at import, not on demand.
    #
    # errors="replace" 是第二道保险：万一某个终端连 UTF-8 都设不上，
    # 也只是把个别字符替换掉，而不是让整条流水线挂掉。
    # errors="replace" is the backstop: a terminal that refuses UTF-8 loses a few
    # glyphs instead of taking the whole run down.
    for stream in (sys.stdout, sys.stderr):
        # 被替换掉的 stdout（pytest 捕获器、日志包装）没有 reconfigure，忽略即可。
        # A replaced stdout (pytest's capture, a log wrapper) has no reconfigure.
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def _colour_enabled() -> bool:
    """判断是否该上色 / decide whether colour is appropriate for this stdout."""
    try:
        tty = sys.stdout.isatty()
    except Exception:
        # 某些被替换掉的 stdout（捕获器、日志包装）连 isatty 都没有，一律按非 TTY 处理。
        # Some replaced stdouts (capturers, log wrappers) have no isatty; treat as non-TTY.
        tty = False
    # NO_COLOR 是跨工具的事实标准：只要定义了（哪怕是空字符串）就必须关颜色。
    # NO_COLOR is the cross-tool convention: defined at all — even empty — means no colour.
    return tty and os.environ.get("NO_COLOR") is None


_ensure_utf8_streams()
_enable_windows_vt()

#: 本次进程是否启用颜色；在 import 时定下，和上游 ``class C`` 的求值时机一致。
#: Whether colour is on for this process, fixed at import time exactly like upstream's `class C`.
COLOUR_ENABLED: bool = _colour_enabled()


class C:
    """ANSI 颜色常量；关掉颜色时全部是空字符串 / ANSI codes, all "" when colour is disabled."""

    GREEN = "\033[32m" if COLOUR_ENABLED else ""
    YELLOW = "\033[33m" if COLOUR_ENABLED else ""
    RED = "\033[31m" if COLOUR_ENABLED else ""
    BLUE = "\033[34m" if COLOUR_ENABLED else ""
    DIM = "\033[2m" if COLOUR_ENABLED else ""
    BOLD = "\033[1m" if COLOUR_ENABLED else ""
    OFF = "\033[0m" if COLOUR_ENABLED else ""


def _width() -> int:
    """当前可用宽度 / usable terminal width, capped at 100 so wide terminals stay readable."""
    return min(shutil.get_terminal_size((80, 20)).columns, _MAX_WIDTH)


def rule(title: str = "") -> None:
    """打印一条分隔线，可带标题 / print a separator line, optionally titled. 副作用：写 stdout."""
    width = _width()
    if title:
        # 4 = "── " 前缀加标题后的那个空格 / the "── " prefix plus the space after the title.
        pad = max(0, width - len(title) - 4)
        print(f"{C.BLUE}── {C.BOLD}{title}{C.OFF}{C.BLUE} {'─' * pad}{C.OFF}")
    else:
        print(f"{C.BLUE}{'─' * width}{C.OFF}")


def info(msg: str) -> None:
    """普通信息行 / a plain information line. 副作用：写 stdout."""
    print(f"  {msg}")


def warn(msg: str) -> None:
    """警告行 / a warning line. 副作用：写 stdout."""
    print(f"{C.YELLOW}  ! {msg}{C.OFF}")


def err(msg: str) -> None:
    """错误行 / an error line. 副作用：写 stdout（不是 stderr，和上游保持一致）."""
    print(f"{C.RED}  x {msg}{C.OFF}")


def ok(msg: str) -> None:
    """成功行 / a success line. 副作用：写 stdout."""
    print(f"{C.GREEN}  + {msg}{C.OFF}")


def render_cmd(cmd: list[str]) -> str:
    """把命令渲染成可直接粘贴的一行 / render argv as one paste-ready shell line."""
    # 用 shlex.quote 而不是简单 join：Hydra 的 override 里全是 [] = + 这些会被 shell 吃掉的字符，
    # 比如 metrics_tags=[design] 不加引号在 bash 里直接是语法错误。
    # shlex.quote, not a bare join: Hydra overrides are full of [] = + characters the shell
    # would eat — `metrics_tags=[design]` unquoted is a bash syntax error.
    # 注：shlex 用 POSIX 规则，所以在 Windows 上打印出来的是给 bash/WSL 用的那一行，
    # 这正是我们要的 —— 上游命令本来就只在 Linux 上跑。
    # Note: shlex is POSIX, so on Windows this prints the bash/WSL line — which is the point,
    # since the upstream commands only ever run on Linux.
    return " ".join(shlex.quote(c) for c in cmd)


def banner(n: int, total: int, title: str, why: str) -> None:
    """阶段抬头：第几步、做什么、**为什么** / stage header: index, what, and WHY. 写 stdout."""
    width = _width()
    print()
    print(f"{C.BLUE}{'═' * width}{C.OFF}")
    print(f"{C.BLUE}  {C.BOLD}[{n}/{total}] {title}{C.OFF}")
    print(f"{C.BLUE}{'═' * width}{C.OFF}")
    # why 一律换行包裹：上游的阶段说明都是整段中英文，不包裹会在 80 列终端里烂掉。
    # Always wrap `why`: the upstream stage rationales are full bilingual paragraphs and
    # would shred an 80-column terminal otherwise.
    for line in textwrap.wrap(why, width=width - 4):
        print(f"  {C.DIM}{line}{C.OFF}")
    print()
