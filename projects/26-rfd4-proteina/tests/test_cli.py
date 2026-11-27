# -*- coding: utf-8 -*-
"""
test_cli.py —— 命令行入口 / the console entry point
================================================================================

审计指出 cli.py 的覆盖率是 8%：``build_parser()`` 和 ``main()`` 从未在进程内被执行过。
那意味着一个拼错的 ``set_defaults``、一个忘了加 ``type=Path`` 的参数，都要等用户
敲到那条命令才会暴露 —— 而 README 的 quickstart 第一条就踩过这个坑。

The audit found cli.py at 8% coverage: build_parser() and main() were never executed
in-process, so a typo'd set_defaults or a missing type=Path surfaced only when a user
typed that command — which is exactly how the README's first quickstart line broke.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rfd4lab.cli import build_parser, main


def test_every_subcommand_is_reachable_and_wired_to_a_handler() -> None:
    """每个子命令都必须解析得出来并带着 func / each subcommand parses and carries a handler."""
    expected = {
        "doctor",
        "selfcheck",
        "install",
        "spec",
        "infer",
        "finetune",
        "export-adapter",
        "data",
        "inspect",
        "train-lora",
        "demo",
    }
    parser = build_parser()
    sub = next(a for a in parser._actions if a.dest == "cmd")
    assert set(sub.choices) == expected
    # 光有子命令名不够：set_defaults(func=...) 漏了的话，main() 会在 args.func 处
    # AttributeError，而解析本身是成功的 —— 典型的"到用户手上才炸"。
    # Names alone are not enough: a missing set_defaults(func=...) parses fine and then
    # explodes on args.func inside main().
    for name, p in sub.choices.items():
        assert callable(p.get_default("func")), f"{name} has no handler"


def test_spec_out_is_parsed_as_a_path_not_a_string() -> None:
    """★ 回归测试 ★ -o 曾经是 str，write_spec 对它调 .parent 直接 AttributeError。"""
    # 这条命令是 README quickstart 的第一行，坏掉时后面两条也跟着废。
    # This is the README quickstart's first line; when it broke the next two died with it.
    args = build_parser().parse_args(["spec", "monomer", "-o", "specs/m.yaml"])
    assert isinstance(args.out, Path)


def test_spec_monomer_actually_writes_a_file(tmp_path: Path) -> None:
    """端到端走一遍 main()，证明它真的落盘 / drive main() and prove it writes."""
    out = tmp_path / "nested" / "monomer.yaml"
    assert main(["spec", "monomer", "--length", "80", "-o", str(out)]) == 0
    assert out.is_file()
    import yaml

    assert yaml.safe_load(out.read_text(encoding="utf-8"))["monomer"]["contig"] == "80-80"


def test_inspect_runs_offline_and_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """inspect 不许联网、不许要权重 / offline, no weights, exit 0."""
    assert main(["inspect"]) == 0
    assert "435,600,856" in capsys.readouterr().out


def test_inspect_load_refuses_instead_of_silently_ignoring(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """★ 回归测试 ★ --load 曾被接受然后**静默丢弃**，让人以为核对过真权重了。"""
    # 静默忽略一个"去加载官方权重"的标志，正是本仓库反复在讲的那类错误。
    # Silently ignoring a flag that says "load the official weights" is exactly the class
    # of error this repository exists to point at.
    assert main(["inspect", "--load"]) == 2
    out = capsys.readouterr().out
    assert "--load" in out


def test_builders_do_not_shell_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """--print-only 绝不能执行任何外部命令 / print-only must never spawn a process."""
    import subprocess

    def explode(*a: object, **k: object) -> None:
        raise AssertionError("--print-only spawned a subprocess")

    monkeypatch.setattr(subprocess, "run", explode)
    assert main(["infer", "--inputs", "x.yaml", "--out", "runs/x", "--print-only"]) == 0
    assert main(["finetune", "--print-only"]) == 0


def test_unknown_subcommand_exits_nonzero() -> None:
    """argparse 该拒绝就拒绝 / argparse must refuse, not fall through."""
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["not-a-command"])
    assert exc.value.code != 0
