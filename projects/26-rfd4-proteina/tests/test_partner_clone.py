"""一份全新克隆在合作伙伴机器上会怎样 / what a fresh clone does on a partner's machine.

下面每一条都来自一次「按 README 从零走一遍」的演练，而不是读代码读出来的。
它们都只在**干净副本**里出现，在开发机上永远是绿的：

1. `core.autocrlf=true`（Git for Windows 的**默认值**）会把入库的构建产物
   逐行加上 CR。`index.html` 于是从 548,620 B 变成 550,018 B，文档里钉死的
   字节数当场对不上，`test_demo_summary.py` 的体积断言直接红——红在交付物
   自己身上。开发机上不出现，是因为工作区文件早就是 LF 了。

2. `pip install -e .` 带来的依赖是**空的**（`dependencies = []`），而 README
   宣传的「1 分钟、不需要 GPU」那条路径跑的是 `python -m rfd4lab selfcheck`，
   它把「没装 torch 所以跳过」记成了 `passed=False`，于是退出码 1。
   那条命令在干净机器上**永远不可能**成功。

3. 而这个文件**自己**也踩了同一个坑。`_tracked_evidence()` 在
   `@pytest.mark.parametrize` 里调 git 并且 `check=True`，于是合作伙伴拿到的若是
   zip 而不是 clone，异常发生在**装饰器求值**时 —— 不是一条测试变红，是整个收集
   阶段中断、`pytest` 退出 2、**一条测试都没跑**。守卫把它要保护的东西整个掀翻了。
   现在改成：问不到 git 就跳过，并由 `test_git_lists_what_the_parametrized_tests_need`
   保证「在仓库里却列不出东西」仍然是红的。

Found by following the README in a clean copy; none is visible on the development
machine. Item 3 is this file's own bug: raising inside a parametrize decorator aborted
collection, so the guard took down everything it was meant to protect.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from rfd4lab import selfcheck as S

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC = PROJECT_ROOT / "docs" / "demo_summary.md"


def _inside_git_work_tree() -> bool:
    """这份副本在不在一个 git 工作树里 / is this copy inside a git work tree?

    合作伙伴拿到的不一定是 clone —— zip、tarball、vendored 进别的仓库都可能。那时
    `git ls-files` 退出 128，而本节每一条断言问的都是「git 检出这个文件时会怎么做」，
    没有仓库就无从回答。**跳过，不是失败**，和 selfcheck 对可选依赖的处理是同一条规矩。

    A partner may receive a zip rather than a clone. Every assertion in this file asks
    git what a checkout would do; with no repository the question has no answer, so these
    skip rather than fail -- the same rule this repo just adopted for optional deps.
    """
    return (
        subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=PROJECT_ROOT,
            capture_output=True,
        ).returncode
        == 0
    )


IN_GIT = _inside_git_work_tree()
NO_GIT = "不在 git 工作树里（例如 zip 交付）/ not inside a git work tree (e.g. a zip hand-over)"


def _git_lines(args: list[str]) -> list[str]:
    """跑一条只读 git 命令并取回它列出的路径 / run a read-only git command for its paths.

    ⚠️ 绝不能在 `@pytest.mark.parametrize` 里抛异常 ⚠️ 原来这里用的是 `check=True`，
    于是在没有 git 仓库的副本里，异常发生在**装饰器求值**的时刻 —— 不是一条测试变红，
    而是整个收集阶段中断、`pytest` 退出 2、**一条测试都没跑**。守卫把它要保护的东西
    整个掀翻了。2026-11-27 在干净副本里真跑一遍 pytest 才发现。
    Never raise inside a parametrize decorator: with check=True this aborted COLLECTION,
    so the whole suite failed to run at all rather than one test going red.
    """
    if not IN_GIT:
        return []
    proc = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    return proc.stdout.split() if proc.returncode == 0 else []


# ── 1. 换行符转换不能碰按字节钉死的产物 ────────────────────────────────────


def _documented_byte_claims() -> list[tuple[str, int]]:
    """文档里「| `path` | N B」的每一条 / every (path, bytes) the doc pins."""
    claims: list[tuple[str, int]] = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|.*?([0-9][0-9,]{4,})\s*B", line)
        if m:
            claims.append((m.group(1), int(m.group(2).replace(",", ""))))
    return claims


def _tracked(path: str) -> bool:
    return (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", path],
            cwd=PROJECT_ROOT,
            capture_output=True,
        ).returncode
        == 0
    )


@pytest.mark.skipif(not IN_GIT, reason=NO_GIT)
def test_the_doc_pins_at_least_one_tracked_file_by_byte_count() -> None:
    """守住下面那条测试的前提：真的有可被转换的入库产物 / the premise holds."""
    tracked = [p for p, _ in _documented_byte_claims() if _tracked(p)]
    assert tracked, "没有入库的字节断言，下一条测试会变成空转 / next test would be vacuous"


@pytest.mark.skipif(not IN_GIT, reason=NO_GIT)
@pytest.mark.parametrize("path", [p for p, _ in _documented_byte_claims()])
def test_byte_pinned_artifacts_survive_a_windows_clone(path: str) -> None:
    """按字节钉死的入库文件必须 `-text`，否则 Windows 克隆出来就不是那个字节数。

    `git check-attr text` 报 `unset` 等价于「检出时逐字节照搬」。
    """
    if not _tracked(path):
        pytest.skip(f"不入库 / not tracked: {path}")
    out = subprocess.run(
        ["git", "check-attr", "text", "--", path],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out.endswith(": unset"), (
        f"{path} 会被换行符转换 —— Windows 上 `core.autocrlf=true` 克隆出来字节数就变了，"
        f"文档和体积测试都会对不上。需要在 .gitattributes 里标 `-text`。\n"
        f"git check-attr 说：{out}"
    )


def _tracked_evidence() -> list[str]:
    """入库的产物与证据文件 / the tracked artifacts and evidence files.

    直接问 git，而不是从文档里抓路径：文档用 `design_0{1..6}.pdb` 这种写法把六个
    文件缩成一行，按字符串去抓会**漏掉**它们，而它们恰恰也是被字节数钉死的。
    Ask git, not the prose: the doc collapses six files into one brace expression.
    """
    return _git_lines(["ls-files", "outputs", "viz/denovo_design/index.html"])


_EVIDENCE = _tracked_evidence()


@pytest.mark.skipif(not IN_GIT, reason=NO_GIT)
@pytest.mark.parametrize("path", _EVIDENCE or ["<no-git>"])
def test_every_tracked_artifact_is_eol_stable(path: str) -> None:
    """所有入库产物都必须逐字节检出，不只是文档点过名的那几个。"""
    out = subprocess.run(
        ["git", "check-attr", "text", "--", path],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out.endswith(": unset"), (
        f"{path} 没被 .gitattributes 标成 `-text`，Windows 克隆会改写它的字节 / "
        f"not marked `-text`; a Windows clone rewrites its bytes. git check-attr: {out}"
    )


# ── 2. 缺可选依赖是「跳过」，不是「失败」 ──────────────────────────────────


def test_selfcheck_exits_zero_when_only_optional_deps_are_missing(monkeypatch) -> None:
    """README 的「1 分钟 / 不需要 GPU」那条路径必须退出 0。

    `pip install -e .` 的 dependencies 是空的，所以干净机器上 torch 一定不在。
    """
    monkeypatch.setattr(S, "_torch_or_none", lambda: None)
    monkeypatch.setitem(sys.modules, "rfd4lab.model.geometry", None)
    assert S.selfcheck(as_json=True) == 0, (
        "没装可选依赖 ≠ 仓库坏了。README 宣传这条命令只要 1 分钟、不需要 GPU，它必须退出 0。"
    )


def test_missing_optional_deps_are_reported_as_skipped_not_failed(monkeypatch) -> None:
    """跳过的层必须自报是跳过，不能混进「未通过」里 / a skip must not read as a failure."""
    monkeypatch.setattr(S, "_torch_or_none", lambda: None)
    monkeypatch.setitem(sys.modules, "rfd4lab.model.geometry", None)
    stages = S.run_stages()

    skipped = [s for s in stages if getattr(s, "skipped", False)]
    failed = [s for s in stages if not s.passed and not getattr(s, "skipped", False)]

    assert skipped, (
        "torch 和 numpy 都不在，却没有任何一层自报跳过 / nothing reported itself skipped"
    )
    assert not failed, (
        "缺可选依赖被当成了失败 / optional deps missing counted as failures: "
        + ", ".join(s.name for s in failed)
    )


def test_a_real_failure_is_still_a_failure(monkeypatch) -> None:
    """torch 在、但前向炸了，仍然必须是红的 —— 否则上面两条就是在掩盖问题。

    This is the guard that keeps the skip logic from swallowing real breakage.
    """

    class _Exploding:
        def __getattr__(self, name: str):
            raise RuntimeError("boom: torch is present but broken")

    monkeypatch.setattr(S, "_torch_or_none", lambda: _Exploding())
    stages = S.run_stages()
    failed = [s for s in stages if not s.passed and not getattr(s, "skipped", False)]
    assert failed, "torch 坏了却没有任何一层标红 / a broken torch produced no failure"


def test_no_torch_means_no_suggestion_that_needs_torch(monkeypatch, capsys) -> None:
    """缺 torch 时不能推荐 `run_demo.py` —— 那条命令正需要 torch。

    一条在干净机器上必然报错的「下一步」，和一条永远退出 1 的「1 分钟」命令是同一个毛病。
    """
    monkeypatch.setattr(S, "_torch_or_none", lambda: None)
    monkeypatch.setitem(sys.modules, "rfd4lab.model.geometry", None)
    assert S.selfcheck() == 0
    out = capsys.readouterr().out
    # 只禁「用本地解释器跑 run_demo.py」。指向 WSL 的那条是对的 —— 它明说换个
    # 装了 CUDA torch 的环境，不是在这个缺依赖的解释器里跑。
    # Only the LOCAL invocation is banned; the WSL line names another environment.
    assert "python run_demo.py" not in out, (
        "没装 torch 却让用户用本地解释器跑 run_demo.py / suggested the local "
        f"invocation that needs the missing dependency: {out}"
    )
    assert "wsl_gpu.sh" in out, "该保留的 WSL 指引被一起删掉了 / the WSL hint was lost too"
    assert '".[model]"' in out, "没告诉用户怎么把缺的装上 / no hint for installing it"


# ── 3. 脚本不能把「这台机器」的路径写成功能性默认值 ────────────────────────


def _shell_scripts() -> list[Path]:
    found = sorted((PROJECT_ROOT / "scripts").glob("*.sh"))
    assert found, "scripts/ 下一个 .sh 都没有 / no shell scripts found"
    return found


@pytest.mark.parametrize("script", _shell_scripts(), ids=lambda p: p.name)
def test_no_script_defaults_to_this_machines_path(script: Path) -> None:
    """默认值里不能出现某个具体用户的绝对路径。

    `PROJECT="${RFD4_PROJECT_DIR:-/mnt/c/coding/...}"` 这种写法最阴险：克隆到别处
    的人跑同一条命令，产物会落到一个他机器上不存在的目录，而脚本**不会报错**。
    `$HOME/...` 和从 `BASH_SOURCE` 推导都可以 —— 它们跟着使用者走。

    A hardcoded home or repo path as a DEFAULT silently misdirects anyone who
    cloned elsewhere. `$HOME` and BASH_SOURCE-derived paths travel with the user.
    """
    offenders = []
    for n, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
        code = line.split("#", 1)[0]
        if "=" not in code:
            continue
        for bad in ("/home/", "/mnt/c/coding", "C:/coding"):
            if bad in code:
                offenders.append(f"{script.name}:{n} {code.strip()}")
    assert not offenders, (
        "脚本把本机路径写成了默认值 / machine-specific path used as a default: "
        + "; ".join(offenders)
    )


# ── 4. Shell 脚本必须以 LF 检出，否则 bash 根本不解析 ──────────────────────


def _tracked_shell_scripts() -> list[str]:
    return _git_lines(["ls-files", "*.sh"])


_SHELL = _tracked_shell_scripts()


def test_git_lists_what_the_parametrized_tests_need() -> None:
    """★ 防空转 ★ 在仓库里却一条都没列出来，上面那些 parametrize 就是空集。

    `_git_lines` 为了不在收集阶段炸掉，把所有失败都咽成了 `[]`。咽下去的代价是：
    git 真的坏了、或者产物被移出跟踪时，那些测试会**安静地不存在**，而不是变红 ——
    本仓库反复在修的就是这个形状。所以把那条 assert 从模块层挪到这里：
    在仓库里就必须列得出来，不在仓库里才允许跳过。
    _git_lines swallows failures so collection cannot abort; this is where the swallowed
    case is turned back into a red test instead of silently-absent tests.
    """
    if not IN_GIT:
        pytest.skip(NO_GIT)
    assert _EVIDENCE, "git 没列出任何入库产物 / git listed no tracked artifacts"
    assert _SHELL, "git 没列出任何入库的 .sh / git listed no tracked shell scripts"


@pytest.mark.skipif(not IN_GIT, reason=NO_GIT)
@pytest.mark.parametrize("path", _SHELL or ["<no-git>"])
def test_shell_scripts_check_out_as_lf(path: str) -> None:
    """Windows 默认 core.autocrlf=true 会把 .sh 检出成 CRLF，bash 拒绝解析带 CR 的脚本。

    README 的两条 GPU 路径都走 scripts/*.sh，所以在 Windows 上克隆的人两条都跑不起来，
    报的还是看不出原因的 "unexpected end of file"。`eol=lf` 把检出钉死成 LF。
    """
    out = subprocess.run(
        ["git", "check-attr", "eol", "--", path],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out.endswith(": lf"), (
        f"{path} 没被钉成 eol=lf，Windows 克隆会检出成 CRLF 而 bash 不认 / "
        f"not pinned to LF; a Windows checkout yields CRLF. git check-attr: {out}"
    )


@pytest.mark.skipif(not IN_GIT, reason=NO_GIT)
@pytest.mark.parametrize("path", _SHELL or ["<no-git>"])
def test_no_cr_got_committed_into_a_shell_script(path: str) -> None:
    """入库内容本身也不能带 CR —— 编辑器或脚本写回时很容易悄悄带进来。"""
    blob = subprocess.run(
        ["git", "show", f"HEAD:./{path}"], cwd=PROJECT_ROOT, capture_output=True, check=True
    ).stdout
    assert bytes([13]) not in blob, f"{path} 的入库内容里有 CR / the committed blob contains CR"


# ── 5. 声明了 MIT，就必须真的带着 MIT 正文 ──────────────────────────────────


def test_the_repo_ships_the_licence_it_declares() -> None:
    """★ 公开仓库缺 LICENSE 正文 = 默认 all rights reserved ★

    `pyproject.toml` 一直写着 `license = { text = "MIT" }`，README 的许可小节也写着
    MIT —— 但仓库里**没有任何 LICENSE 文件**。打包元数据不是授权：拿到这份项目的人
    严格讲没有使用它的权利，而这个项目存在的全部意义就是让人克隆下来跑。
    2026-11-27 公开发布前体检时发现。

    Packaging metadata is not a grant: without the licence text a public repository
    defaults to all rights reserved, which defeats the entire point of handing it over.
    """
    licence = PROJECT_ROOT / "LICENSE"
    assert licence.is_file(), (
        "没有 LICENSE 文件：pyproject 声明的 MIT 对克隆者不生效 / "
        "no LICENSE file, so the declared MIT grant does not reach whoever clones this"
    )
    text = licence.read_text(encoding="utf-8")
    assert "MIT License" in text, "LICENSE 正文不是 MIT / the licence text is not MIT"
    assert "WITHOUT WARRANTY OF ANY KIND" in text, "LICENSE 正文被截断了 / text is truncated"

    # 三处声明必须互相一致：少改一处就等于在撒谎 / all three statements must agree.
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = { text = "MIT" }' in pyproject, (
        "pyproject 的 license 声明变了，但 LICENSE 还是 MIT / pyproject no longer says MIT"
    )
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "本仓库的代码 **MIT**" in readme, "README 的许可小节和 LICENSE 不一致 / README disagrees"
