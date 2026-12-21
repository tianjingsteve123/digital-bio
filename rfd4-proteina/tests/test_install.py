# -*- coding: utf-8 -*-
"""
tests.test_install — 安装配方：纯函数、只打印、不转述哈希 / the recipe: pure, print-only
====================================================================================

本模块移植的是上游 ``cmd_install()``。它有三条性质值得用测试钉死：

  1. **``install_lines`` 是纯函数**：给定 CUDA 大版本就返回 ``list[str]``，不探测硬件、
     不碰网络、不开子进程。这是它能在 Windows 无 GPU 机器上被单测的全部原因。
  2. **永不执行**：上游留了 ``--run`` 的口子，这个移植连口子都不留。配方全是 bash
     （``source`` / ``export`` / ``./scripts/...``），在 PowerShell 里逐条执行只会制造
     半装不装的环境。所以本模块不该有任何 subprocess 的影子。
  3. **★ 安全：不转述哈希 ★**：官方要求先把 pip 升到 26.2.2（2026-10 的 CA 事件），
     并给了一条带 sha256 校验的固定 wheel 地址。那一行必须从官方页面**直接复制** ——
     一个被二手转述过的哈希值没有任何安全意义。所以配方里只能出现官网链接，
     不能出现任何像哈希/钉死 wheel URL 的命令行。第 3 条是本文件最有价值的断言。

A port of upstream's ``cmd_install()``. Three properties are pinned here: ``install_lines``
is pure (hence unit-testable on a GPU-less Windows box), the module never executes anything,
and — the one that actually matters — it never transcribes the hash-pinned pip wheel line.
A second-hand hash proves nothing, so the recipe prints the official URL instead.
"""

from __future__ import annotations

import pytest

from rfd4lab import install as install_mod
from rfd4lab.constants import GIT_REPO
from rfd4lab.install import install, install_lines

#: 任何看起来像「被转述过的钉死 wheel」的痕迹 / tell-tales of a transcribed pinned wheel.
HASH_TELLS = ("sha256:", "--hash", "--hash=", "#sha256")


def _commands(lines: list[str]) -> list[str]:
    """从配方里挑出真正的命令行（去掉注释与空行）/ the runnable lines only."""
    return [ln for ln in lines if ln and not ln.startswith("#")]


# ==============================================================================================
# 1. 纯函数性质 / purity
# ==============================================================================================


def test_install_lines_is_pure_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """★ 不探测硬件 ★ install_lines 绝不能调 nvidia_smi —— 它是可单测的前提."""

    # 把探针换成炸弹：只要被碰一下就立刻失败，而不是悄悄多跑一个子进程。
    # Swap the probe for a bomb: touching it fails loudly instead of quietly spawning a child.
    def bomb() -> list[dict[str, str]]:
        raise AssertionError("install_lines must not probe the hardware")

    monkeypatch.setattr(install_mod, "nvidia_smi", bomb)
    assert install_lines(13)
    assert install_lines(None)


def test_install_lines_returns_plain_strings() -> None:
    """返回 list[str]，没有 None、没有嵌套 / a flat list of strings, nothing else."""
    lines = install_lines(13)
    assert isinstance(lines, list)
    assert lines
    assert all(isinstance(ln, str) for ln in lines)


def test_install_lines_is_deterministic() -> None:
    """同样的输入给同样的输出 / same input, same output — no timestamps, no randomness."""
    assert install_lines(12) == install_lines(12)


def test_install_module_has_no_subprocess_handle() -> None:
    """★ 永不执行 ★ 模块里根本不该存在 subprocess —— 它只打印."""
    # 结构性断言：没有句柄就没法偷偷执行；上游的 --run 口子在这个移植里被彻底拆掉了。
    # Structural: no handle, no way to execute. Upstream's --run escape hatch is gone here.
    assert not hasattr(install_mod, "subprocess")
    assert not hasattr(install_mod, "run")


# ==============================================================================================
# 2. CUDA 大版本 → 安装目标 / the CUDA major to install target mapping
# ==============================================================================================


@pytest.mark.parametrize(
    ("major", "extra", "backend"),
    [
        (13, "all-cuda13", "cu132"),
        (12, "all-cuda12", "cu126"),
        # 上游写的是 `"cu132" if cuda_major == 13 else "cu126"` —— 只有 13 走 cu132，
        # 其余一律回落 cu126。这里把那条三元式的行为钉死。
        # Upstream's ternary sends only 13 to cu132; everything else falls back to cu126.
        (11, "all-cuda11", "cu126"),
    ],
)
def test_profile_mapping(major: int, extra: str, backend: str) -> None:
    """CUDA 大版本决定 extra 与 torch backend / the major picks both the extra and the backend."""
    assert install_mod._profile(major) == (extra, backend)
    body = "\n".join(install_lines(major))
    assert f"rfd4-proteina[{extra}]" in body
    assert f"--torch-backend {backend}" in body


def test_none_is_treated_as_cuda_13() -> None:
    """判不出驱动就按 CUDA 13 给命令 / an unknown driver defaults to 13, the likelier case."""
    # 新驱动是多数，而装错方向的代价是对称的（都要重装），所以按概率选 13。
    # Recent drivers dominate and guessing wrong costs a reinstall either way, so 13 wins.
    assert install_lines(None) == install_lines(13)
    assert install_mod._DEFAULT_CUDA_MAJOR == 13


def test_cuda_12_and_13_recipes_differ_only_in_the_profile() -> None:
    """两份配方只在 extra / backend 那一行不同 / the two recipes differ on exactly one line."""
    differing = [
        (a, b) for a, b in zip(install_lines(12), install_lines(13), strict=True) if a != b
    ]
    assert len(differing) == 1
    assert "uv pip install" in differing[0][0]


# ==============================================================================================
# 3. ★ 安全：不转述哈希 ★ / the security property
# ==============================================================================================


def test_recipe_never_transcribes_the_hash_pinned_wheel() -> None:
    """★ 头条 ★ 可执行的那些行里不能出现任何哈希/钉死 wheel 的痕迹."""
    # 为什么：被二手转述过的哈希值没有任何安全意义 —— 它只会让人**以为**自己验证了。
    # 注释里提到 "sha256" 这个词是可以的（那是在解释风险），但命令行里不行。
    # Why: a transcribed hash proves nothing; it only makes the reader *believe* they verified.
    # Mentioning the word in a comment is fine (that is the warning); in a command it is not.
    for line in _commands(install_lines(13)) + _commands(install_lines(12)):
        lowered = line.lower()
        for tell in HASH_TELLS:
            assert tell not in lowered, f"recipe transcribes a pinned wheel: {line!r}"


def test_recipe_points_at_the_official_page_instead() -> None:
    """既然不转述，就必须给出官方页面的链接 / the URL replaces the transcription."""
    body = "\n".join(install_lines(None))
    assert install_mod._INSTALL_DOC_URL in body
    assert install_mod._INSTALL_DOC_URL.startswith("https://")
    # 中英两版警告都要在 —— 只留一版等于对另一半读者没说。
    # Both language versions of the warning must survive; keeping one means telling half the
    # readership nothing.
    assert "pip" in body and "26.2.2" in body
    assert "官方页面" in body
    assert "official page" in body


def test_recipe_pins_the_prepare_commit_free_clone_to_the_official_repo() -> None:
    """clone 的地址必须来自常量，不是手抄的字符串 / the clone URL comes from the constant."""
    body = "\n".join(install_lines(13))
    assert f"git clone --depth 1 {GIT_REPO}" in body
    assert GIT_REPO.startswith("https://github.com/RosettaCommons/")


# ==============================================================================================
# 4. 配方的形状 / the recipe's shape
# ==============================================================================================


def test_line_kinds_are_comments_blanks_or_commands() -> None:
    """三种行：'#' 注释、'' 空行、其余是可粘贴的命令 / exactly three kinds of line."""
    for line in install_lines(13):
        if line.startswith("#"):
            continue
        if line == "":
            continue
        # 命令行不能有前导空格：它们是要被原样粘贴进 shell 的。
        # No leading whitespace on commands: they are pasted verbatim into a shell.
        assert line == line.lstrip(), f"command line has leading whitespace: {line!r}"


@pytest.mark.parametrize(
    "fragment",
    [
        "git clone",
        "make setup",
        'pip install "uv>=0.13.4"',
        "uv venv --python 3.12",
        "uv pip install",
        "download_assets.sh",
        "rfd4-generate --help",
    ],
)
def test_recipe_keeps_every_upstream_step(fragment: str) -> None:
    """上游的每一步都要还在 / every upstream step survives the port."""
    assert any(fragment in ln for ln in install_lines(13)), f"missing step: {fragment}"


def test_recipe_order_clone_then_env_then_assets_then_smoke() -> None:
    """步骤顺序不能乱 / the order is load-bearing: clone, env, assets, smoke test."""
    body = install_lines(13)
    index = {
        frag: next(i for i, ln in enumerate(body) if frag in ln)
        for frag in ("git clone", "uv pip install", "download_assets.sh", "rfd4-generate --help")
    }
    assert (
        index["git clone"]
        < index["uv pip install"]
        < index["download_assets.sh"]
        < index["rfd4-generate --help"]
    )


def test_recipe_is_bash_not_powershell() -> None:
    """配方是 bash 的 / the recipe is bash — which is exactly why install() warns on Windows."""
    body = "\n".join(install_lines(13))
    assert "source .venv/bin/activate" in body
    assert 'export DATA_PATH="${DATA_PATH:-$PWD/data_path}"' in body


def test_recipe_pins_python_312_for_the_official_cli() -> None:
    """官方 CLI 要 3.12；本仓库的复现不受这条限制 / 3.12 for the official CLI only."""
    assert any("--python 3.12" in ln for ln in install_lines(13))


# ==============================================================================================
# 5. install() —— 探测 + 打印 / probe and print
# ==============================================================================================


def test_install_returns_zero_and_prints_the_recipe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """显式给了 CUDA 版本就不探测硬件，直接打印 / an explicit major skips the probe."""

    def bomb() -> list[dict[str, str]]:
        raise AssertionError("install(cuda_major=...) must not probe the hardware")

    monkeypatch.setattr(install_mod, "nvidia_smi", bomb)
    assert install(12) == 0
    out = capsys.readouterr().out
    assert "CUDA 12" in out
    assert "rfd4-proteina[all-cuda12]" in out
    assert "cu126" in out


def test_install_infers_the_profile_from_the_driver(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """没指定就按本机驱动推断 / with no argument, infer from the local driver."""
    monkeypatch.setattr(
        install_mod,
        "nvidia_smi",
        lambda: [{"name": "RTX 5000 Ada", "mem_mib": "16376", "driver": "621.40", "cc": "8.9"}],
    )
    assert install() == 0
    out = capsys.readouterr().out
    assert "CUDA 13" in out
    assert "cu132" in out


def test_install_warns_and_defaults_when_there_is_no_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """没有 GPU 也要给出一份能用的配方，并说清楚是猜的 / still prints, and says it guessed."""
    monkeypatch.setattr(install_mod, "nvidia_smi", lambda: [])
    assert install() == 0
    out = capsys.readouterr().out
    assert "无法判断 CUDA 版本" in out
    assert "cannot infer the CUDA version" in out
    assert "all-cuda13" in out


def test_install_warns_when_the_driver_is_too_old_to_classify(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """卡在、但驱动判不出 CUDA 版本 → 同样走默认 13 并警告 / an unclassifiable driver warns too."""
    monkeypatch.setattr(
        install_mod,
        "nvidia_smi",
        lambda: [{"name": "Old GPU", "mem_mib": "8192", "driver": "470.82", "cc": ""}],
    )
    assert install() == 0
    assert "无法判断 CUDA 版本" in capsys.readouterr().out


def test_install_always_says_it_only_prints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """★ 必须明说「只打印」★ 否则用户会以为环境已经装好了."""
    monkeypatch.setattr(install_mod, "nvidia_smi", lambda: [])
    install(13)
    out = capsys.readouterr().out
    assert "只负责打印" in out
    assert "only prints" in out
    assert "Linux x86_64" in out


@pytest.mark.skipif(install_mod.os.name != "nt", reason="Windows 专属分支 / Windows-only")
def test_install_tells_windows_users_to_use_wsl2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Windows 上要说「去 WSL2 里跑」，并指回本仓库的复现 / the Windows exit route."""
    # 配方全是 bash，在 PowerShell 里逐条都会失败。用户需要听到的是「去 WSL2」，
    # 而不是一条条失败信息。
    # The recipe is bash throughout and fails line by line in PowerShell. What the user needs
    # to hear is "run it in WSL2", not a cascade of errors.
    monkeypatch.setattr(install_mod, "nvidia_smi", lambda: [])
    install(13)
    out = capsys.readouterr().out
    assert "WSL2" in out
    assert "run_demo.py" in out


def test_install_output_contains_every_recipe_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """打印的内容就是 install_lines 的内容 / what is printed is exactly the pure recipe."""
    monkeypatch.setattr(install_mod, "nvidia_smi", lambda: [])
    install(13)
    out = capsys.readouterr().out
    for line in install_lines(13):
        if line:
            assert line in out, f"recipe line missing from the printed output: {line!r}"


# ==============================================================================================
# 6. 模块卫生 / module hygiene
# ==============================================================================================


def test_all_entries_resolve() -> None:
    """__all__ 里不能有悬空的名字 / no dangling names in __all__."""
    assert set(install_mod.__all__) == {"install", "install_lines"}
    for name in install_mod.__all__:
        assert hasattr(install_mod, name)
