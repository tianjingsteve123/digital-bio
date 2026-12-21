# -*- coding: utf-8 -*-
"""
tests.test_doctor — 环境自检的契约 / the preflight's contract
====================================================================================

契约 §5 对 doctor 点名三件事，三件都是「自检本身不能成为故障源」的具体化：

  1. ``cuda_major_from_driver`` 的分界表（>=580 → 13、>=525 → 12、否则 None）；
  2. ``collect_checks()`` 返回的全是 ``Check``，且**永不抛异常**；
  3. ``nvidia_smi()`` 在没有那个二进制时要安静地返回 ``[]``。

为什么这三条值得单独测：自检是用户遇到问题时跑的**第一条**命令。它如果因为
「驱动挂死 / nvidia-smi 不在 / 老驱动不认识 compute_cap / 终端编码不对」而自己崩掉，
用户拿到的就只有一条 traceback，比什么都不输出更糟。所以本文件里有大量
「喂垃圾进去，要求它仍然返回结构化结果」的测试。

Contract §5 names three things, all instances of one rule: preflight must never itself be
the failure. It is the FIRST command a stuck user runs, and a traceback from it is worse
than no output at all — hence the many feed-it-garbage-and-demand-a-structured-result tests
below.

本文件还额外守住两条本移植特有的承诺 / two promises specific to this port:
  · Windows 上「操作系统」判 fail，但必须同时出现「本仓库复现」那一条 ok，
    否则用户会把「官方 CLI 跑不了」读成「这个仓库跑不了」；
  · ``import rfd4lab.doctor`` 必须在零第三方依赖下成功（torch 惰性探测）。
"""

from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rfd4lab import doctor
from rfd4lab.constants import PY_MAX_EXCL, PY_MIN, VENV_GB, WEIGHTS_GB
from rfd4lab.doctor import Check, collect_checks, cuda_major_from_driver, nvidia_smi

#: 合法状态集合 / the only three statuses a Check may carry.
STATUSES = frozenset({"ok", "warn", "fail"})

#: 本移植特有的那条检查的名字 / the name of the check this port adds on top of upstream.
REPRO_CHECK_NAME = "本仓库复现 / this reproduction"


def _smi(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess[str]:
    """造一个假的 nvidia-smi 结果 / fabricate one nvidia-smi CompletedProcess."""
    return subprocess.CompletedProcess(args=["nvidia-smi"], returncode=returncode, stdout=stdout)


@pytest.fixture
def smi_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """让 shutil.which 在本测试里找得到 nvidia-smi / pretend the binary is on PATH."""
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")


@pytest.fixture(scope="module")
def real_checks() -> list[Check]:
    """真跑一次全套自检 / one real end-to-end run, shared by the whole module."""
    # 模块级：第一次调用要付 torch 的导入成本（~4 s），没理由每个测试付一遍。
    # Module-scoped: the first call pays torch's import cost (~4 s); no reason to repeat it.
    return collect_checks()


# ==============================================================================================
# 1. Check 本身 / the Check record
# ==============================================================================================


def test_check_is_frozen_and_fix_defaults_to_empty() -> None:
    """Check 不可变、fix 可省 / immutable, with an optional fix hint."""
    c = Check("名字 / name", "ok", "细节 / detail")
    assert c.fix == ""
    # frozen 是有意义的：Check 会被放进列表传给渲染和 JSON 两条路径，谁都不该改它。
    # frozen matters: a Check travels into both the renderer and the JSON payload; neither
    # may mutate it on the way.
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.name = "other"  # type: ignore[misc]


# ==============================================================================================
# 2. ★ 头条 ★ 驱动版本 → CUDA 大版本 / the driver-to-CUDA heuristic
# ==============================================================================================


@pytest.mark.parametrize(
    ("driver", "expected"),
    [
        # >= 580 → CUDA 13
        ("580.00", 13),
        ("580", 13),
        ("581.15", 13),
        ("621.40", 13),  # 本机的驱动 / this laptop's driver
        ("999.99", 13),
        # [525, 580) → CUDA 12
        ("579.99", 12),
        ("550.54.15", 12),
        ("525", 12),
        ("525.60.13", 12),
        # < 525 → 判不出来 / below the cutoff, unknown
        ("524.99", None),
        ("470.82", None),
        ("0", None),
        # 读不出数字 → 判不出来 / unparseable, unknown
        ("", None),
        ("unknown", None),
        ("v580.00", None),
        (".580", None),
    ],
)
def test_cuda_major_from_driver_table(driver: str, expected: int | None) -> None:
    """★ 分界表逐条 ★ 这是 install.py 选 cu126 还是 cu132 的唯一依据."""
    assert cuda_major_from_driver(driver) == expected


def test_cuda_major_from_driver_is_monotone() -> None:
    """分界必须单调：驱动越新，推断出的 CUDA 不能更旧 / newer driver, never older CUDA."""

    # 用 -1 代表 None 以便排序比较 —— 只是为了把「单调」这件事写成一行断言。
    # -1 stands in for None so the comparison sorts; it only expresses monotonicity.
    def rank(d: str) -> int:
        v = cuda_major_from_driver(d)
        return -1 if v is None else v

    series = ["470.0", "524.9", "525.0", "560.0", "579.9", "580.0", "621.40"]
    ranks = [rank(d) for d in series]
    assert ranks == sorted(ranks)


# ==============================================================================================
# 3. ★ 头条 ★ nvidia_smi() 永不抛异常 / nvidia_smi() never raises
# ==============================================================================================


def test_nvidia_smi_returns_empty_when_the_binary_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """★ 契约点名 ★ 没有 nvidia-smi 就返回 []，不是抛 FileNotFoundError."""
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert nvidia_smi() == []


def test_nvidia_smi_returns_empty_when_the_call_fails(
    smi_present: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """二进制在但跑不起来（超时、权限、驱动挂死）也只返回 [] / an unrunnable binary is just []."""
    monkeypatch.setattr(doctor, "_run_smi", lambda cmd: None)
    assert nvidia_smi() == []


def test_nvidia_smi_returns_empty_when_both_queries_are_rejected(
    smi_present: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """两次查询都被拒就放弃 / give up after the fallback query is rejected too."""
    monkeypatch.setattr(doctor, "_run_smi", lambda cmd: _smi("", returncode=9))
    assert nvidia_smi() == []


def test_nvidia_smi_parses_multiple_gpus(
    smi_present: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """正常路径：每块卡一个 dict，四个键齐全 / the happy path, four keys per card."""
    out = (
        "NVIDIA RTX 5000 Ada Generation Laptop GPU, 16376, 621.40, 8.9\n"
        "NVIDIA L40S, 46068, 580.65.06, 8.9\n"
    )
    monkeypatch.setattr(doctor, "_run_smi", lambda cmd: _smi(out))
    gpus = nvidia_smi()
    assert len(gpus) == 2
    assert gpus[0] == {
        "name": "NVIDIA RTX 5000 Ada Generation Laptop GPU",
        "mem_mib": "16376",
        "driver": "621.40",
        "cc": "8.9",
    }
    assert gpus[1]["name"] == "NVIDIA L40S"
    # 值全是 str：它们直接来自 CSV，转换交给调用方 / all strings, straight from the CSV.
    assert all(isinstance(v, str) for g in gpus for v in g.values())


def test_nvidia_smi_falls_back_when_the_driver_rejects_compute_cap(
    smi_present: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """老驱动不认 compute_cap：退回三字段查询，而不是让整块卡消失 / retry without compute_cap."""
    calls: list[list[str]] = []

    def fake(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "compute_cap" in " ".join(cmd):
            return _smi("", returncode=2)
        return _smi("Tesla T4, 15360, 470.82.01\n")

    monkeypatch.setattr(doctor, "_run_smi", fake)
    gpus = nvidia_smi()
    assert len(calls) == 2, "the fallback query was not attempted"
    # 少一个 sm_xx 标签，总比整块卡消失好 / losing the sm_xx label beats losing the card.
    assert gpus == [{"name": "Tesla T4", "mem_mib": "15360", "driver": "470.82.01", "cc": ""}]


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "\n\n",
        "Failed to initialize NVML: Driver/library version mismatch\n",
        "only, two\n",
        "a, b, c\nnot a gpu line\n",
    ],
)
def test_nvidia_smi_survives_garbage_output(
    stdout: str, smi_present: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """喂垃圾也必须返回 list[dict]，不抛 / garbage in, a well-formed list out."""
    # 驱动警告、NVML 错误行、空行都会混进 stdout —— 少于 3 段的行跳过而不是报错。
    # Driver warnings, NVML errors and blank lines all land in stdout; short lines are skipped.
    monkeypatch.setattr(doctor, "_run_smi", lambda cmd: _smi(stdout))
    gpus = nvidia_smi()
    assert isinstance(gpus, list)
    for g in gpus:
        assert set(g) == {"name", "mem_mib", "driver", "cc"}


def test_run_smi_swallows_os_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """探针层把 OSError / 超时都翻译成 None / the probe maps OSError and timeouts to None."""

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("not executable")

    monkeypatch.setattr(doctor.subprocess, "run", boom)
    assert doctor._run_smi(["nvidia-smi"]) is None

    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=doctor._SMI_TIMEOUT_S)

    monkeypatch.setattr(doctor.subprocess, "run", timeout)
    assert doctor._run_smi(["nvidia-smi"]) is None


# ==============================================================================================
# 4. ★ 头条 ★ collect_checks() 永不抛异常、全是 Check / collect_checks() never raises
# ==============================================================================================


def test_collect_checks_returns_only_checks(real_checks: list[Check]) -> None:
    """★ 契约点名 ★ 真跑一次：返回非空 list[Check]，状态都合法，名字和细节都非空."""
    assert isinstance(real_checks, list)
    assert real_checks, "collect_checks() returned nothing"
    for c in real_checks:
        assert isinstance(c, Check)
        assert c.status in STATUSES, f"{c.name}: illegal status {c.status!r}"
        assert c.name.strip(), "a check has an empty name"
        assert c.detail.strip(), f"{c.name}: empty detail"
        assert isinstance(c.fix, str)


def test_collect_checks_covers_every_required_area(real_checks: list[Check]) -> None:
    """契约 §3.3 点名的检查项都要在 / every area §3.3 names is present."""
    names = " | ".join(c.name for c in real_checks)
    for needle in ["OS", "Python", "PyTorch", "rfd4-proteina", "DATA_PATH", "HuggingFace", "disk"]:
        assert needle in names, f"no check mentions {needle!r}; got: {names}"


def test_collect_checks_is_deterministic_in_order(real_checks: list[Check]) -> None:
    """顺序固定：OS 永远第一条 / stable ordering, OS first, as upstream printed it."""
    assert "OS" in real_checks[0].name
    second = collect_checks()
    assert [c.name for c in second] == [c.name for c in real_checks]


def test_this_repository_check_is_always_present_and_ok(real_checks: list[Check]) -> None:
    """★ 本移植最重要的一行 ★ 不论平台，都要告诉用户这个仓库自己能跑."""
    # 没有这一条，Windows 用户看完满屏 fail 会以为整个仓库都是废的。
    # Without it, a Windows user reads a screen of failures as "nothing in this repo works".
    repro = [c for c in real_checks if c.name == REPRO_CHECK_NAME]
    assert len(repro) == 1, f"missing the {REPRO_CHECK_NAME!r} check"
    assert repro[0].status == "ok"
    assert "run_demo.py" in repro[0].fix


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows 专属分支 / Windows-only")
def test_os_check_fails_on_windows_but_points_at_wsl2(real_checks: list[Check]) -> None:
    """Windows 上官方 CLI 判 fail，修法必须是 WSL2 + 驱动装在 Windows 侧."""
    os_check = real_checks[0]
    assert os_check.status == "fail"
    assert "WSL2" in os_check.fix
    # 上游把「驱动装在 Windows 侧」埋在只有 Linux 才执行的分支里；这个移植把它搬了出来。
    # Upstream buried the driver hint in a Linux-only branch; this port surfaces it.
    assert "driver on the Windows side" in os_check.fix


# ==============================================================================================
# 5. 单项检查 / the individual checks
# ==============================================================================================


def test_python_check_reports_the_running_interpreter_truthfully() -> None:
    """检查结果必须和**本解释器的真实版本**一致，而不是假定它一定合格。"""
    # ⚠️ 这条测试原本断言 status == "ok"，也就是默认跑测试的解释器一定在
    #    [3.12, 3.15) 窗口内。那在 Windows 的 conda base（3.13）上成立，在 WSL 的
    #    bio_env（3.11，带 CUDA 的那个）上就不成立 —— 同一份代码，一个平台绿一个红。
    #    而 doctor 在 3.11 上报 "fail" 是**正确行为**：上游要求 Python >= 3.12。
    #    所以要断言的是「结论和事实一致」，不是「结论一定是 ok」。
    # ⚠️ This used to assert status == "ok", i.e. that whatever interpreter runs the tests
    #    is inside the window. True on the Windows conda base (3.13), false on WSL's
    #    bio_env (3.11, the CUDA one) — same code, green on one platform and red on the
    #    other. Reporting "fail" on 3.11 is CORRECT: upstream requires >= 3.12. The
    #    invariant under test is that the verdict matches reality, not that it is "ok".
    c = doctor._check_python()
    v = sys.version_info
    assert c.detail == f"{v.major}.{v.minor}.{v.micro}"
    inside = PY_MIN <= (v.major, v.minor) < PY_MAX_EXCL
    assert c.status == ("ok" if inside else "fail")
    if not inside:
        # 不合格的时候必须给出可操作的修法，否则这条检查等于没说。
        # A failing check must carry an actionable fix, or it says nothing.
        assert c.fix


def test_python_check_fails_outside_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """区间外判 fail，并给出建环境的命令 / outside the window is a fail with a fix."""
    # 把区间挪开而不是伪造 sys.version_info：后者会波及 pytest 自己。
    # Move the window rather than faking sys.version_info, which would disturb pytest itself.
    monkeypatch.setattr(doctor, "PY_MIN", (9, 0))
    monkeypatch.setattr(doctor, "PY_MAX_EXCL", (9, 1))
    c = doctor._check_python()
    assert c.status == "fail"
    assert "uv venv" in c.fix


def test_gpu_check_fails_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """没有 GPU 对官方 CLI 是阻断项 / no GPU is blocking for the official CLI."""
    monkeypatch.setattr(doctor, "nvidia_smi", lambda: [])
    checks = doctor._check_gpu()
    assert len(checks) == 1
    assert checks[0].status == "fail"
    assert "nvidia-smi" in checks[0].detail


@pytest.mark.parametrize(
    ("mem_mib", "status"),
    [
        ("49152", "ok"),  # 48 GB 数据中心卡 / a datacentre card
        ("16376", "ok"),  # 16 GB 笔记本档 / the 16 GB laptop tier
        ("12288", "warn"),  # 紧张 / tight
        ("8192", "warn"),  # 不够 / insufficient
        ("not-a-number", "warn"),  # 读不出显存也不许崩 / unparseable, still a Check
    ],
)
def test_gpu_memory_tiers(mem_mib: str, status: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """显存分档映射 / the VRAM tiers — note that a small card warns, it never fails."""
    # 显存小是「你会很难受」，不是「你跑不了」，所以最低档也只到 warn。
    # A small card is "you will suffer", not "you cannot run", so the floor is warn, not fail.
    monkeypatch.setattr(
        doctor,
        "nvidia_smi",
        lambda: [{"name": "GPU", "mem_mib": mem_mib, "driver": "580.00", "cc": "8.9"}],
    )
    gpu = doctor._check_gpu()[0]
    assert gpu.status == status


def test_gpu_check_notes_ada_and_the_cuda_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """sm_89 要被认出来，驱动要映射到 CUDA 配置 / the Ada note and the CUDA profile hint."""
    monkeypatch.setattr(
        doctor,
        "nvidia_smi",
        lambda: [{"name": "RTX 5000 Ada", "mem_mib": "16376", "driver": "621.40", "cc": "8.9"}],
    )
    by_name = {c.name: c for c in doctor._check_gpu()}
    assert by_name["GPU 架构 / arch"].detail == "Ada Lovelace (sm_89)"
    assert by_name["CUDA 配置 / profile"].status == "ok"
    assert "CUDA 13" in by_name["CUDA 配置 / profile"].detail
    assert "sm_89" in by_name["GPU 0"].detail


def test_gpu_check_warns_when_the_driver_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    """判不出 CUDA 大版本时给 warn + 手动确认的建议 / unknown driver warns and says so."""
    monkeypatch.setattr(
        doctor,
        "nvidia_smi",
        lambda: [{"name": "Old GPU", "mem_mib": "16376", "driver": "470.82", "cc": ""}],
    )
    by_name = {c.name: c for c in doctor._check_gpu()}
    assert by_name["CUDA 配置 / profile"].status == "warn"
    # cc 为空时不该冒出 "sm_" 标签 / no sm_ label when compute_cap was unavailable.
    assert "sm_" not in by_name["GPU 0"].detail
    assert "GPU 架构 / arch" not in by_name


def test_torch_check_reports_the_build() -> None:
    """torch 已装：报版本；CPU 版要被说成 warn 而不是 fail / a CPU build warns, never fails."""
    c = doctor._check_torch()
    assert c.name == "PyTorch"
    assert c.status in {"ok", "warn"}
    assert "torch" in c.detail


@pytest.mark.parametrize(
    ("value", "status", "needle"),
    [
        (None, "warn", "未设置"),
        ("", "warn", "未设置"),
    ],
)
def test_data_path_unset(value: str | None, status: str, needle: str) -> None:
    """DATA_PATH 没设是 warn，不是 fail / an unset DATA_PATH warns; it is created on download."""
    c = doctor._check_data_path(value)
    assert c.status == status
    assert needle in c.detail


def test_data_path_existing(tmp_path: Path) -> None:
    """指向存在的目录就是 ok / an existing directory is ok."""
    c = doctor._check_data_path(str(tmp_path))
    assert c.status == "ok"
    assert str(tmp_path) in c.detail


def test_data_path_missing(tmp_path: Path) -> None:
    """指向不存在的目录只是 warn —— 下载资产时会自动创建 / missing is a warn, created later."""
    c = doctor._check_data_path(str(tmp_path / "not_there"))
    assert c.status == "warn"
    assert "不存在" in c.detail


def test_hf_auth_sees_the_token_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """HF_TOKEN 在环境里就算已登录 / HF_TOKEN in the environment counts as logged in."""
    monkeypatch.setenv("HF_TOKEN", "hf_dummy_value_not_a_real_token")
    c = doctor._check_hf_auth()
    assert c.status == "ok"
    # ⚠️ token 本身绝不能出现在报告里 / the token value must never reach the report.
    assert "hf_dummy_value_not_a_real_token" not in c.detail


def test_hf_auth_warns_when_nothing_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """既没有环境变量也没有 token 文件 → warn + 怎么登录 / not logged in warns with the fix."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    # 把 home 挪到一个空的 tmp_path，免得测试结果取决于跑测试的人登没登过 HF。
    # Relocate home to an empty tmp_path so the result does not depend on the tester's HF login.
    monkeypatch.setattr(doctor.Path, "home", classmethod(lambda cls: tmp_path))
    c = doctor._check_hf_auth()
    assert c.status == "warn"
    assert "hf auth login" in c.fix


def test_disk_check_walks_up_to_an_existing_parent(tmp_path: Path) -> None:
    """DATA_PATH 还没建出来时要沿父目录上溯再问空间 / walk up to a directory that exists."""
    deep = tmp_path / "a" / "b" / "c" / "d"
    c = doctor._check_disk(str(deep))
    assert c.status in STATUSES
    assert "GB" in c.detail


def test_disk_check_falls_back_to_cwd() -> None:
    """没有 DATA_PATH 就量 cwd 所在盘 / with no DATA_PATH, measure the cwd volume."""
    c = doctor._check_disk(None)
    assert c.name == "磁盘空间 / disk"
    assert c.status in STATUSES


def test_disk_check_fails_when_space_is_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空间不够是真正的阻断项 / genuinely short space is the one disk fail."""
    # 权重 1.7 GB + 环境 7.0 GB = 8.7 GB 下限，给 1 GB 必然判 fail —— 这是唯一的 disk 阻断项。
    # weights 1.7 + venv 7.0 = an 8.7 GB floor, so 1 GB must fail; the only blocking disk case.
    usage = SimpleNamespace(total=2_000_000_000, used=1_000_000_000, free=1_000_000_000)
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda path: usage)
    c = doctor._check_disk(str(tmp_path))
    assert c.status == "fail"
    # 文案必须把下限写出来，而且是从常量算的 / the fix states the floor, derived from constants.
    assert f"~{WEIGHTS_GB + VENV_GB:.0f} GB" in c.fix


# ==============================================================================================
# 6. 渲染与返回码 / rendering and exit codes
# ==============================================================================================


def test_render_checks_returns_the_fail_count(capsys: pytest.CaptureFixture[str]) -> None:
    """返回值就是 fail 条数，不是 bool / the return value is the count, not a flag."""
    checks = [
        Check("A", "ok", "d"),
        Check("B", "warn", "d", "fix b"),
        Check("C", "fail", "d"),
        Check("D", "fail", "d"),
    ]
    assert doctor.render_checks(checks) == 2
    out = capsys.readouterr().out
    for name in "ABCD":
        assert name in out
    assert "fix b" in out


def test_render_checks_prints_multiline_details(capsys: pytest.CaptureFixture[str]) -> None:
    """detail 里的换行要逐行缩进输出 / a multi-line detail is indented line by line."""
    doctor.render_checks([Check("N", "ok", "line one\nline two")])
    out = capsys.readouterr().out
    assert "line one" in out
    assert "line two" in out


def test_render_checks_survives_an_unknown_status(capsys: pytest.CaptureFixture[str]) -> None:
    """外部构造的 Check 写错 status 不该让报告崩在符号表上 / a bad status must not crash."""
    assert doctor.render_checks([Check("N", "bogus", "d")]) == 0
    assert "N" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("checks", "verdict"),
    [
        ([Check("A", "ok", "d")], "全部通过"),
        ([Check("A", "warn", "d")], "警告"),
        ([Check("A", "fail", "d")], "阻断"),
    ],
)
def test_render_checks_verdicts(
    checks: list[Check], verdict: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """三种结论各有各的文案 / one verdict per outcome."""
    doctor.render_checks(checks)
    assert verdict in capsys.readouterr().out


def test_failing_verdict_still_points_at_this_repo(capsys: pytest.CaptureFixture[str]) -> None:
    """★ 有 fail 时必须留一条出路 ★ 阻断的是官方 CLI，不是这个仓库."""
    doctor.render_checks([Check("A", "fail", "d")])
    out = capsys.readouterr().out
    assert "run_demo.py" in out
    assert "OFFICIAL CLI" in out


def test_doctor_returns_zero_when_nothing_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有 fail → 退出码 0 / no failures means exit code 0."""
    monkeypatch.setattr(doctor, "collect_checks", lambda: [Check("A", "ok", "d")])
    assert doctor.doctor() == 0
    assert "全部通过" in capsys.readouterr().out


def test_doctor_returns_one_when_anything_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """只要有一条 fail → 退出码 1 / a single failure means exit code 1."""
    monkeypatch.setattr(
        doctor, "collect_checks", lambda: [Check("A", "ok", "d"), Check("B", "fail", "d")]
    )
    assert doctor.doctor() == 1
    capsys.readouterr()


def test_doctor_json_payload_is_parseable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """as_json 在人读报告**之后**追加一份可解析的 JSON / machine output follows the report."""
    checks = [Check("A", "ok", "d1"), Check("B", "fail", "d2", "fix b")]
    monkeypatch.setattr(doctor, "collect_checks", lambda: checks)
    assert doctor.doctor(as_json=True) == 1

    out = capsys.readouterr().out
    lines = out.splitlines()
    # 人读的报告每一行都带缩进或画线字符，只有 JSON 文档的开头是顶格的 "["。
    # Every human-report line is indented or a rule; only the JSON document starts with a
    # bare "[" at column zero, so that is where the machine payload begins.
    start = max(i for i, ln in enumerate(lines) if ln == "[")
    payload = json.loads("\n".join(lines[start:]))

    assert payload == [
        {"name": "A", "status": "ok", "detail": "d1", "fix": ""},
        {"name": "B", "status": "fail", "detail": "d2", "fix": "fix b"},
    ]


def test_doctor_without_json_prints_no_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """不加 --json 就只有人读的报告 / no payload unless asked for."""
    monkeypatch.setattr(doctor, "collect_checks", lambda: [Check("A", "ok", "d")])
    doctor.doctor()
    assert "[" not in capsys.readouterr().out.splitlines()


# ==============================================================================================
# 7. 模块卫生 / module hygiene
# ==============================================================================================


def test_all_entries_resolve() -> None:
    """__all__ 里不能有悬空的名字 / no dangling names in __all__."""
    for name in doctor.__all__:
        assert hasattr(doctor, name), f"__all__ advertises a missing name: {name}"


def test_importing_doctor_pulls_in_no_third_party_packages() -> None:
    """★ 契约 §3 ★ import rfd4lab.doctor 必须在零第三方依赖下成功，torch 只惰性探测."""
    # 在子进程里验证，因为本进程早就被别的测试把 torch 导进来了。
    # Verified in a subprocess: this process has long since imported torch via other tests.
    src = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys;"
        f"sys.path.insert(0, {src!r});"
        "import rfd4lab.doctor, rfd4lab.console, rfd4lab.constants;"
        "assert 'torch' not in sys.modules, 'doctor imported torch at module import';"
        "assert 'numpy' not in sys.modules, 'doctor imported numpy at module import';"
        "assert 'yaml' not in sys.modules, 'doctor imported pyyaml at module import';"
        "assert 'pandas' not in sys.modules, 'doctor imported pandas at module import'"
    )
    # -I 隔离：不读 site 的 .pth、不把 cwd 放进 sys.path，确保只有我们插进去的 src 生效。
    # -I isolates: no site .pth hooks, no cwd on sys.path, so only our src entry counts.
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
