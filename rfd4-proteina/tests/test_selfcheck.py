# -*- coding: utf-8 -*-
"""
test_selfcheck.py —— 自检本身必须是可信的 / the self-check must itself be trustworthy
================================================================================

自检的价值全在于「它说通过就是真的通过」。所以这里测的是两件事：
  ① 它真的把每一层都跑了一遍（而不是返回一堆写死的 True）
  ② 它不留下任何临时文件 —— 一个在用户项目里拉屎的自检没人会跑第二次

A self-check is only worth running if "passed" means something, so the tests here
cover (1) that it really exercises each layer rather than returning hard-coded
truths, and (2) that it leaves nothing behind.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rfd4lab import selfcheck as SC

pytestmark = pytest.mark.slow  # 端到端那一层要训练+采样 / the e2e layer trains and samples


def test_every_stage_runs_and_reports_a_duration() -> None:
    """每一层都要有名字、结论和耗时 / every stage reports a name, a verdict and a duration."""
    stages = SC.run_stages()
    assert len(stages) >= 6
    for s in stages:
        assert s.name and s.detail
        assert isinstance(s.passed, bool)
        # 耗时为 0 的层要么是被跳过的，要么就是根本没跑 —— 两者都该在 detail 里说清楚。
        # A zero-duration stage is either skipped or never ran; either way detail must say so.
        if s.seconds == 0.0:
            assert "跳过" in s.detail or "skipped" in s.detail


def test_the_identity_stage_actually_checks_the_identities() -> None:
    """恒等式那一层必须把真实数字带出来，而不是只返回 True。"""
    # 如果它只返回 passed=True 而不报数，那它就只是个装饰品 —— 真改坏了 constants 也不会红。
    # A stage that returns passed=True without carrying the numbers is decoration: it
    # would stay green even if constants.py were broken.
    stage = SC._stage_identities()
    assert stage.passed
    assert stage.extra["total_params"] == 435_600_856
    assert stage.extra["lora_params"] == 2_752_512


def test_selfcheck_leaves_no_temp_files_behind(tmp_path: Path) -> None:
    """自检跑完不能在任何地方留下产物 / nothing is left behind, anywhere."""
    import tempfile

    before = set(Path(tempfile.gettempdir()).glob("rfd4lab_selfcheck_*"))
    SC.run_stages()
    after = set(Path(tempfile.gettempdir()).glob("rfd4lab_selfcheck_*"))
    assert after == before, f"自检留下了临时目录 / left temp dirs: {after - before}"


def test_selfcheck_does_not_touch_the_project_outputs() -> None:
    """★ 绝不能动 outputs/ 和 viz/ ★ 否则用户跑一次自检就把真实结果覆盖掉了。"""
    # 这正是曾经发生过的事：run_demo 的一次 CPU 冒烟把 viz/denovo_design/index.html
    # 从 1.18 MB 的真实 GPU 结果覆盖成了 0.15 MB 的玩具结果。自检绝不能重演。
    # This actually happened once: a CPU smoke run overwrote the real 1.18 MB GPU page
    # with a 0.15 MB toy. The self-check must never repeat it.
    root = Path(SC.__file__).resolve().parents[2]
    watched = [root / "viz" / "denovo_design" / "index.html", root / "outputs" / "run.json"]
    before = {p: (p.stat().st_mtime_ns if p.exists() else None) for p in watched}
    SC.run_stages()
    for p in watched:
        now = p.stat().st_mtime_ns if p.exists() else None
        assert now == before[p], f"自检改动了 {p} / the self-check modified it"


def test_cli_selfcheck_json_is_machine_readable() -> None:
    """--json 必须输出可解析的 JSON，退出码反映结论 / valid JSON, exit code mirrors the verdict."""
    root = Path(SC.__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "rfd4lab", "selfcheck", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=root,
        # ⚠️ 子进程不继承 conftest 往 sys.path 里塞的 src/ ⚠️ 不给 PYTHONPATH 的话，
        # 这条用例要求**先 `pip install -e .`** 才能过 —— 而 README 第 333 行明说
        # 「不想装也行，`run_demo.py` 和 `pytest` 都会自己把 `src/` 放进 `sys.path`」。
        # 于是照着 README 不装直接跑 pytest 的人，会收到一条 `JSONDecodeError`，
        # 真正的原因（`No module named rfd4lab`）还被 stderr 吞掉了。
        # The child does not inherit conftest's sys.path edit; without this the test
        # silently requires an install that README:333 says is unnecessary.
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        check=False,
    )
    payload = json.loads(proc.stdout)
    assert isinstance(payload, list) and len(payload) >= 6
    assert all({"name", "passed", "detail", "seconds"} <= set(s) for s in payload)
    assert proc.returncode == (0 if all(s["passed"] for s in payload) else 1)
