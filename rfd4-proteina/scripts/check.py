#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
check.py —— 一条命令跑完所有质量闸门 / every quality gate, one command
================================================================================

为什么是一个脚本而不是 GitHub Actions：本项目是 ``C:\coding`` 这个仓库下的一个
**子目录**，而 GitHub 只读仓库根的 ``.github/workflows``。放一份跑不起来的 CI 配置
在这里只是装饰 —— 装饰性的绿勾比没有勾更糟。真正能跑的闸门就是这个脚本，
提交前跑它，或者挂到 pre-commit 上。

A script rather than a GitHub workflow: this project is a SUBDIRECTORY of a larger repo
and GitHub only reads .github/workflows at the repo root. Shipping a CI file that never
runs is decoration, and a decorative green tick is worse than none. This is the gate that
actually runs.

闸门 / gates:
    1. ruff      —— 代码风格与常见错误 / lint
    2. mypy      —— 类型检查（不开 ignore_missing_imports，理由见 pyproject）
    3. pytest    —— 全部用例
    4. selfcheck —— 端到端真的跑一遍（训练→采样→写结构→渲染页面）

用法 / usage:
    python scripts/check.py            # 全部
    python scripts/check.py --fast     # 跳过 selfcheck（最慢的一关）
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def gate(name: str, cmd: list[str]) -> tuple[str, bool, float]:
    """跑一关，返回 (名字, 是否通过, 秒数) / run one gate."""
    print(f"\n\033[34m── {name} {'─' * max(0, 66 - len(name))}\033[0m")
    t0 = time.perf_counter()
    # check=False：我们要自己汇总所有闸门的结果，不能让第一关失败就掀桌子。
    # check=False: we summarise every gate, so the first failure must not abort the rest.
    rc = subprocess.run(cmd, cwd=ROOT, check=False).returncode
    return name, rc == 0, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    """质量闸门入口 / the quality-gate entry point."""
    p = argparse.ArgumentParser(prog="check.py", description="所有质量闸门 / every gate")
    p.add_argument("--fast", action="store_true", help="跳过 selfcheck / skip the slow gate")
    args = p.parse_args(argv)

    gates = [
        (
            "ruff",
            [
                PY,
                "-m",
                "ruff",
                "check",
                "src",
                "tests",
                "benchmarks",
                "scripts",
                "examples",
                "run_demo.py",
            ],
        ),
        ("mypy", [PY, "-m", "mypy"]),
        ("pytest", [PY, "-m", "pytest", "tests", "-q"]),
    ]
    if not args.fast:
        gates.append(("selfcheck", [PY, "-m", "rfd4lab", "selfcheck"]))

    results = [gate(n, c) for n, c in gates]

    print("\n" + "=" * 70)
    for name, passed, secs in results:
        mark = "\033[32mPASS\033[0m" if passed else "\033[31mFAIL\033[0m"
        print(f"  {mark}  {name:<12} {secs:6.1f}s")
    failed = [n for n, ok, _ in results if not ok]
    print("=" * 70)
    if failed:
        print(
            f"  \033[31m{len(failed)} 个闸门未通过 / gate(s) failed: {', '.join(failed)}\033[0m\n"
        )
        return 1
    print("  \033[32m全部通过 / all gates passed\033[0m  [SUCCESS]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
