# -*- coding: utf-8 -*-
"""
tests.test_console — 颜色开关与命令渲染 / colour gating and command rendering
====================================================================================

契约 §5 对本模块只点名两件事，但它们都是「坏了很久才被发现」的那一类：

  1. **非 TTY 必须关颜色**。开着颜色重定向到文件，拿到的就是满屏 ``\\x1b[32m``；
     pytest 捕获、CI 日志、``| tee`` 全是非 TTY，所以这是默认路径而不是边角情况。
  2. **``render_cmd`` 必须能往返**。它打印出来的那一行是给人直接粘贴进 bash 的，
     Hydra 的 override 里全是 ``[] = + ~`` 这些会被 shell 吃掉的字符
     （``metrics_tags=[design]`` 不加引号在 bash 里直接是语法错误），
     所以「渲染完再 ``shlex.split`` 回来必须一字不差」是它唯一有意义的正确性定义。

Contract §5 names two things here, both of the kind that stay broken for a long time before
anyone notices: colour must switch off when stdout is not a TTY (pytest capture, CI logs and
``| tee`` are all non-TTY, so that is the default path, not an edge case), and ``render_cmd``
must round-trip, because the line it prints is meant to be pasted into bash and Hydra
overrides are full of characters the shell would eat.
"""

from __future__ import annotations

import importlib
import os
import shlex
import sys
from collections.abc import Callable

import pytest

from rfd4lab import console

#: 契约 §3.2 点名的颜色属性 / the colour attributes §3.2 requires.
COLOUR_ATTRS = ("GREEN", "YELLOW", "RED", "BLUE", "DIM", "BOLD", "OFF")

#: 一条有代表性的 Hydra 命令：方括号、波浪号、等号、空格、Windows 路径全齐。
#: A representative Hydra command: brackets, a tilde, equals signs, a space and a Windows path.
HYDRA_CMD = [
    "rfd4-generate",
    "inputs=[specs/monomer.yaml]",
    "metrics_tags=[design]",
    "~metrics",
    "out=" + "C:\\runs\\my design",
    "compile_lengths=null",
]


class _FakeTTY:
    """假装是 TTY 的最小 stdout / the smallest stdout that claims to be a terminal."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        return None


class _NoIsatty:
    """连 isatty 都没有的 stdout / a stdout with no isatty at all, like some log wrappers."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        return None


# ==============================================================================================
# 1. 颜色开关 / the colour gate
# ==============================================================================================


def test_colour_is_off_under_pytest_capture() -> None:
    """★ 头条 ★ pytest 捕获 stdout ⇒ 非 TTY ⇒ 颜色必须是空字符串."""
    # 这是本次进程 import 时就定下的事实，断言的是「默认路径确实走对了」。
    # Fixed at import for this process; this asserts the default path really took.
    assert console.COLOUR_ENABLED is False
    for attr in COLOUR_ATTRS:
        assert getattr(console.C, attr) == "", f"C.{attr} should be empty without a TTY"


def test_colour_attributes_are_consistent_with_the_flag() -> None:
    """C 的七个属性要么全空要么全非空 / all seven are empty together, or none are."""
    values = [getattr(console.C, attr) for attr in COLOUR_ATTRS]
    assert all(v == "" for v in values) is not console.COLOUR_ENABLED
    assert all(v != "" for v in values) is console.COLOUR_ENABLED


def test_colour_enabled_requires_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """判据函数：TTY 且没有 NO_COLOR 才上色 / the predicate: a TTY and no NO_COLOR."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", _FakeTTY())
    assert console._colour_enabled() is True


def test_colour_disabled_without_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 TTY（重定向到文件、管道、CI 日志）一律不上色 / redirected output stays plain."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", _NoIsatty())
    # 连 isatty 方法都没有的 stdout 也必须按非 TTY 处理，而不是抛 AttributeError。
    # A stdout without isatty must be treated as non-TTY rather than raising AttributeError.
    assert console._colour_enabled() is False


@pytest.mark.parametrize("value", ["1", "", "0", "false"])
def test_no_color_env_wins_even_on_a_tty(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """NO_COLOR 只要被定义就生效，哪怕是空串或 "0" / defined at all means off, per the standard."""
    # NO_COLOR 的跨工具约定是「存在即生效」，不解析它的值 —— "0" 不代表开。
    # The NO_COLOR convention is presence-based; its value is never parsed, so "0" is not "on".
    monkeypatch.setattr(sys, "stdout", _FakeTTY())
    monkeypatch.setenv("NO_COLOR", value)
    assert console._colour_enabled() is False


def test_colour_codes_are_real_ansi_when_stdout_is_a_tty() -> None:
    """重载模块来验证开色分支 / reload under a fake TTY to exercise the colour-on branch."""
    # C 的值在 import 时定死（和上游 `class C` 的求值时机一致），所以验证开色分支只能重载。
    # 必须在 finally 里恢复，否则后续测试文件会拿到带颜色的 C。
    # C is fixed at import (matching upstream's `class C`), so the colour-on branch can only be
    # reached by reloading. The restore in `finally` is mandatory: without it, later test files
    # would see a coloured C.
    before = console.COLOUR_ENABLED
    saved_stdout = sys.stdout
    saved_no_color = os.environ.pop("NO_COLOR", None)
    try:
        sys.stdout = _FakeTTY()
        reloaded = importlib.reload(console)
        assert reloaded.COLOUR_ENABLED is True
        assert reloaded.C.GREEN == "\033[32m"
        assert reloaded.C.YELLOW == "\033[33m"
        assert reloaded.C.RED == "\033[31m"
        assert reloaded.C.OFF == "\033[0m"
    finally:
        sys.stdout = saved_stdout
        if saved_no_color is not None:
            os.environ["NO_COLOR"] = saved_no_color
        importlib.reload(console)
    # 恢复到进程原本的状态，而不是硬编码 False —— `pytest -s` 下原状态可能是 True。
    # Restored to this process's ambient state, not a hard-coded False: under `pytest -s` the
    # ambient state may legitimately be True.
    assert console.COLOUR_ENABLED is before


# ==============================================================================================
# 2. render_cmd —— 粘贴即可用 / paste-ready rendering
# ==============================================================================================


def test_render_cmd_round_trips() -> None:
    """★ 头条 ★ render_cmd 之后 shlex.split 回来必须一字不差."""
    line = console.render_cmd(HYDRA_CMD)
    assert shlex.split(line) == HYDRA_CMD


@pytest.mark.parametrize(
    "cmd",
    [
        [],
        ["rfd4-train"],
        ["a b", "c'd", 'e"f', "g$h", "i|j", "k;l", "m&n", "*", "~metrics"],
        ["inputs=[a.yaml,b.yaml]", "lora.r=8", "+single=true"],
    ],
)
def test_render_cmd_round_trips_for_shell_metacharacters(cmd: list[str]) -> None:
    """shell 元字符、引号、空列表都要能往返 / metacharacters, quotes and the empty argv."""
    assert shlex.split(console.render_cmd(cmd)) == cmd


def test_render_cmd_quotes_hydra_brackets() -> None:
    """方括号必须被引起来 / brackets must be quoted — bare `[design]` is a bash syntax error."""
    line = console.render_cmd(["x", "metrics_tags=[design]"])
    # 裸的 metrics_tags=[design] 在 bash 里是语法错误，所以渲染结果里不能出现未加引号的它。
    # The bare form is a bash syntax error, so it must not appear unquoted.
    assert "metrics_tags=[design]" not in line.split()
    assert "'metrics_tags=[design]'" in line


def test_render_cmd_leaves_plain_tokens_unquoted() -> None:
    """安全字符不该被多余地加引号 / safe tokens stay bare, so the line reads like a command."""
    assert console.render_cmd(["rfd4-generate", "--help"]) == "rfd4-generate --help"


def test_render_cmd_returns_a_single_line() -> None:
    """渲染结果是一行 / exactly one line — it is meant to be pasted, not read as a block."""
    line = console.render_cmd(HYDRA_CMD)
    assert isinstance(line, str)
    assert "\n" not in line


# ==============================================================================================
# 3. 打印 helpers / the print helpers
# ==============================================================================================


@pytest.mark.parametrize(
    ("fn", "marker"),
    [(console.info, "msg"), (console.warn, "!"), (console.err, "x"), (console.ok, "+")],
)
def test_line_helpers_write_one_line_to_stdout(
    fn: Callable[[str], None], marker: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """info/warn/err/ok 各写一行到 stdout / one line each, all on stdout."""
    # err 也写 stdout（不是 stderr），这是刻意和上游保持一致的 / err goes to stdout, as upstream.
    fn("msg")
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count("\n") == 1
    assert "msg" in captured.out
    assert marker in captured.out


def test_rule_with_a_title_shows_the_title(capsys: pytest.CaptureFixture[str]) -> None:
    """带标题的分隔线 / a titled rule carries the title and fills the rest with dashes."""
    console.rule("验证 / verdict")
    out = capsys.readouterr().out
    assert "验证 / verdict" in out
    assert "─" in out


def test_rule_without_a_title_is_all_dashes(capsys: pytest.CaptureFixture[str]) -> None:
    """不带标题就是一整条线 / an untitled rule is nothing but the line."""
    console.rule()
    out = capsys.readouterr().out.strip()
    assert out
    assert set(out) == {"─"}


@pytest.mark.parametrize("title", ["", "T", "一条很长的标题 " * 12])
def test_rule_never_exceeds_the_width_cap(title: str, capsys: pytest.CaptureFixture[str]) -> None:
    """宽度上限 100 字符，超长标题也不能把行撑爆 / the 100-char cap holds, even for long titles."""
    console.rule(title)
    for line in capsys.readouterr().out.splitlines():
        assert len(line) <= console._MAX_WIDTH


def test_banner_shows_index_title_and_why(capsys: pytest.CaptureFixture[str]) -> None:
    """阶段抬头要同时给出「第几步」「做什么」和「为什么」/ index, what, and WHY."""
    console.banner(2, 5, "导出 adapter / export", "因为 checkpoint 里是全量权重 " * 10)
    out = capsys.readouterr().out
    assert "[2/5]" in out
    assert "导出 adapter / export" in out
    assert "因为 checkpoint 里是全量权重" in out
    assert "═" in out


def test_banner_wraps_the_rationale(capsys: pytest.CaptureFixture[str]) -> None:
    """长 why 必须折行，否则 80 列终端会烂掉 / a long rationale wraps instead of bleeding."""
    console.banner(1, 1, "T", "word " * 120)
    lines = capsys.readouterr().out.splitlines()
    body = [ln for ln in lines if ln.strip().startswith("word")]
    assert len(body) > 1
    for line in lines:
        assert len(line) <= console._MAX_WIDTH


def test_helpers_emit_no_ansi_escapes_without_a_tty(capsys: pytest.CaptureFixture[str]) -> None:
    """非 TTY 下输出必须是纯文本 / plain text under capture — no stray escape sequences."""
    console.rule("t")
    console.info("i")
    console.warn("w")
    console.err("e")
    console.ok("o")
    console.banner(1, 2, "b", "why")
    assert "\033[" not in capsys.readouterr().out


# ==============================================================================================
# 4. 模块卫生 / module hygiene
# ==============================================================================================


def test_all_entries_resolve() -> None:
    """__all__ 里不能有悬空的名字 / no dangling names in __all__."""
    for name in console.__all__:
        assert hasattr(console, name), f"__all__ advertises a missing name: {name}"


def test_vt_enable_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """★ 开 VT 的那段永远不能抛 ★ 控制台句柄在服务/管道/IDE 里什么都可能是."""
    # 伪造 os.name == "nt" 让非 Windows 也走到这条分支；ctypes 炸了也必须被吞掉。
    # Force the Windows branch everywhere; even an exploding ctypes must be swallowed.
    monkeypatch.setattr(console.os, "name", "nt")
    monkeypatch.setitem(sys.modules, "ctypes", None)  # import ctypes -> ImportError
    console._enable_windows_vt()  # 不抛就算通过 / passing == not raising


def test_utf8_stream_setup_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """★ 切 UTF-8 的那段也永远不能抛 ★ 被替换掉的 stdout 可能没有 reconfigure."""
    # pytest 的捕获器、logging 包装器都没有 reconfigure —— 模块导入时就会走到这条路径。
    # pytest's capturer and logging wrappers have no reconfigure; module import hits this path.
    monkeypatch.setattr(sys, "stdout", _NoIsatty())
    monkeypatch.setattr(sys, "stderr", _NoIsatty())
    console._ensure_utf8_streams()
