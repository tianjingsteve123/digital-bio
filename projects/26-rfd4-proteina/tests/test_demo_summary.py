# -*- coding: utf-8 -*-
"""test_demo_summary.py —— 把 `docs/demo_summary.md` 的数字钉在文件系统和 git 上
================================================================================

**这个文件存在的理由，是那份文档至今完全靠人读来维持正确。**
`grep -rln demo_summary tests/ scripts/` 曾经零命中 —— 没有任何测试或脚本引用它。
而就在 2026-11-26 那一天，它同时漂了三处：

    run.json 写成 1.66 MB（实际 1,380,150 B = 1.38 MB）
    index.html 写成 0.62 MB（当时实际 544,807 B = 0.54 MB）
    「本仓库称重官方 model.safetensors」—— 当时仓库里没有任何称重代码
    （最后这条后来补上了：scripts/weigh_official.py + 入库的普查，见 test_weigh_official.py）

三条的共同点和本仓库此前每一条漂移一样：**没有测试或脚本钉住**。文档里的数字不会
自己变错，是周围的事实变了而它没跟上 —— 产物换了一次运行、文件被移出跟踪、
措辞被「顺手改得更好听」。所以这里不复述文档，而是**从文档里把数字抠出来，
拿去和真实世界对账**。

What this pins: every `path | N B` claim in the document is re-measured against the
file, every MB rendering is re-rounded, and the 入库?/tracked column is re-asked of git.

── 两条设计约束 / two design constraints ──────────────────────────────────────

1. **新克隆必须能跑。** `outputs/run.json` 和两个 `.pt` 都不入库，克隆者手上没有。
   所以缺文件的那一条**单独跳过**，不是整份失败 —— 入库的那些（designs/、
   history.json、index.html）照常断言。

2. **解析器自己必须被验证。** 一个什么都没匹配上的正则会让所有断言空转，
   然后绿得人畜无害 —— 那正是今天刚拆掉的那种「在正确状态下也不会红」的测试的镜像。
   所以 `test_the_parser_actually_found_the_claims` 钉住了条数下界：
   表格被改散或正则失配时，它先红。
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC = PROJECT_ROOT / "docs" / "demo_summary.md"
TEXT = DOC.read_text(encoding="utf-8")

#: 文档里这类断言至少应该有多少条。改表格时这个数会掉，于是先红 —— 这是防止
#: 「正则失配 → 零条断言 → 全绿」的那道闸。
MIN_SIZE_CLAIMS = 6
MIN_TRACKED_CLAIMS = 4

#: ⚠️ 下界是地板，不是清单 ⚠️ 只钉条数的话，**删掉**一整行声明不会被发现：
#: 删六行 `.cif` 后还剩 11 条，删 index.html 那行还剩 16 条，都 ≥ 6，于是静悄悄全绿。
#: 这套测试原本只约束「写出来的声明是不是错的」，不约束「该有的声明还在不在」——
#: 而本仓库今天每一条出事的守卫都是这个形状。所以再钉一份必须出现的路径清单：
#: 删掉任何一行，这里先红。两端的 design_01 / design_06 都要，`{1..5}` 这种截断才抓得住。
#: A floor is not a manifest: deleting a whole row leaves the count above the floor.
#: This pins the rows that must exist, not merely how many do.
REQUIRED_PATHS = frozenset(
    {
        "outputs/designs/design_01.pdb",
        "outputs/designs/design_06.pdb",
        "outputs/designs/design_01.cif",
        "outputs/designs/design_06.cif",
        "outputs/checkpoint/transformer.pt",
        "outputs/checkpoint/autoencoder.pt",
        "outputs/checkpoint/history.json",
        "outputs/run.json",
        "viz/denovo_design/index.html",
    }
)


@dataclass(frozen=True)
class SizeClaim:
    """文档里的一条体积声明 / one size claim lifted out of the document."""

    path: str  # 已展开的具体相对路径 / a concrete relative path
    nbytes: int  # 声称的字节数 / the byte count as written
    mb: float | None  # 同格里的 MB 渲染，没有就是 None / the MB rendering, if any
    tracked: bool | None  # 「入库？」列：✅ / ❌ / 没有这一列 / the tracked column
    line: int  # 文档行号，失败时直接指过去 / 1-indexed line, for the failure message


def _int(text: str) -> int:
    """`"1,380,150"` → `1380150`。"""
    return int(text.replace(",", ""))


def _expand(path: str) -> list[str]:
    """`design_0{1..6}.pdb` 展开成六条具体路径 / brace-expand one `{a..b}` range."""
    m = re.search(r"\{(\d+)\.\.(\d+)\}", path)
    if not m:
        return [path]
    lo, hi = int(m.group(1)), int(m.group(2))
    width = len(m.group(1))
    return [f"{path[: m.start()]}{i:0{width}d}{path[m.end() :]}" for i in range(lo, hi + 1)]


def _collect() -> list[SizeClaim]:
    """扫全文的表格行，抠出「反引号路径 + N B」的声明。

    只认**以反引号路径开头的表格行**，所以正文里顺口提到的数字不会被误抓；
    `6 × 8,505 B` 这种倍数写法展开成每个文件各自的声明。
    Only rows whose first cell is a backticked path count, so prose is never scraped.
    """
    claims: list[SizeClaim] = []
    for lineno, line in enumerate(TEXT.splitlines(), start=1):
        s = line.strip()
        if not s.startswith("|") or "`" not in s:
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        head = re.fullmatch(r"`([^`]+)`", cells[0])
        if not head or len(cells) < 2:
            continue
        raw_path = head.group(1)
        if "/" not in raw_path:  # 不是路径，是别的反引号标识符 / not a path
            continue

        body = cells[1]
        size = re.search(r"(?:(\d+)\s*×\s*)?(\d[\d,]*)\s*B\b", body)
        if not size:
            continue
        multiplier = int(size.group(1)) if size.group(1) else 1
        nbytes = _int(size.group(2))

        mb_match = re.search(r"=\s*\*{0,2}([\d.]+)\s*MB", body)
        mb = float(mb_match.group(1)) if mb_match else None

        tracked: bool | None = None
        tail = " ".join(cells[2:])
        if "✅" in tail:
            tracked = True
        elif "❌" in tail:
            tracked = False

        paths = _expand(raw_path)
        assert multiplier == len(paths), (
            f"{DOC.name}:{lineno} 写的是 {multiplier} × ，但路径展开出 {len(paths)} 个 / "
            f"multiplier {multiplier} disagrees with {len(paths)} expanded paths"
        )
        claims.extend(SizeClaim(p, nbytes, mb, tracked, lineno) for p in paths)
    return claims


CLAIMS = _collect()


def _git_tracked(rel: str) -> bool:
    """这个路径在 git 里吗 / is this path tracked?"""
    proc = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", rel],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def _committed_size(rel: str) -> int | None:
    """入库那一份有多大；不在库里、或根本没有仓库，就是 None / the committed blob's size."""
    proc = subprocess.run(
        ["git", "cat-file", "-s", f"HEAD:./{rel}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    text = proc.stdout.strip()
    return int(text) if proc.returncode == 0 and text.isdigit() else None


def _this_is_the_documented_run() -> bool:
    """工作区里的产物，还是不是文档描述的那一次运行 / is the tree still the documented run?

    ★ 这条判断是 2026-11-27 真跑了一遍 README 的 6 分钟 demo 之后加的 ★
    README 同时文档化了两件事：跑 `run_demo.py` 产出**你自己**的一套设计，和跑
    `python scripts/check.py` 看全套测试绿。但 demo 会就地重写入库的产物
    （`index.html` 548,620 → 547,395 B，并新建 `run.json` 和两个 `.pt`），而这份文档
    里的数字描述的是**入库的那一次**运行。于是先跑 demo 再跑测试，必然红三条 ——
    两条文档化的路径互相排斥，红的还是交付物自己。

    所以：入库的产物一律和 **git 里的那份** 对账（跑不跑 demo 都成立）；不入库的
    产物只在「工作区还是入库那次运行」时才对账，否则跳过并说清楚为什么。

    The README documents both "run the demo" and "run the tests", but the demo rewrites the
    byte-pinned artifacts the document describes, so doing both in order always failed.
    Tracked artifacts are now measured against git; untracked ones only when the tree still
    holds the documented run.
    """
    saw_tracked = False
    for c in CLAIMS:
        size = _committed_size(c.path)
        if size is None:
            continue
        saw_tracked = True
        f = PROJECT_ROOT / c.path
        if not f.is_file() or f.stat().st_size != size:
            return False
    if saw_tracked:
        return True
    # 没有 git 可问（zip 交付）。`outputs/run.json` 不入库，只可能由一次本地运行产生，
    # 所以它的存在就是「这里跑过 demo」的证据。
    # No git to ask: run.json is untracked, so its presence means the demo ran here.
    return not (PROJECT_ROOT / "outputs" / "run.json").is_file()


DOCUMENTED_RUN = _this_is_the_documented_run()


# ── 解析器自身 / the parser itself ──────────────────────────────────────────


def test_the_parser_actually_found_the_claims() -> None:
    """★ 先验证工具 ★ 抓不到声明的正则会让下面每一条断言空转，然后全绿。

    今天刚修掉一条「在完全正确的状态下也会变红」的测试；它的镜像是「在完全错误的
    状态下也不会红」。零条声明 + for 循环 = 后者。所以这里钉住条数下界。
    A regex that matches nothing makes every loop below vacuous and green. Pin a floor.
    """
    assert len(CLAIMS) >= MIN_SIZE_CLAIMS, (
        f"只从 {DOC.name} 抠出 {len(CLAIMS)} 条体积声明，少于 {MIN_SIZE_CLAIMS} —— "
        "多半是表格格式变了而正则没跟上 / the table format probably changed"
    )
    with_tracked = [c for c in CLAIMS if c.tracked is not None]
    assert len(with_tracked) >= MIN_TRACKED_CLAIMS, (
        f"只认出 {len(with_tracked)} 条带「入库？」列的声明 / tracked column not parsed"
    )


def test_every_required_row_is_still_in_the_document() -> None:
    """★ 清单，不是地板 ★ 删掉任何一行该有的声明，这里先红。

    只钉条数的话，删六行 `.cif`（17 → 11）或删 index.html 那行（17 → 16）都还在下界
    之上，于是静悄悄全绿 —— 守卫只约束了「存在的东西对不对」，没约束「该存在的还在不在」。
    本仓库今天每一条出事的守卫都是这个形状，所以这里把该有的行逐条点名。
    A deleted row keeps the count above the floor; this names the rows that must exist.
    """
    present = {c.path for c in CLAIMS}
    missing = sorted(REQUIRED_PATHS - present)
    assert not missing, (
        f"{DOC.name} 里这些产物的声明不见了 / these rows disappeared from the document: {missing}"
    )


def test_every_path_the_document_names_is_spelled_correctly() -> None:
    """文档点名的路径要么存在，要么是已知不入库的那几个 —— 不能是拼错的。

    一条拼错的路径会让下面的体积断言「文件不存在 → 跳过」，于是永远不红。
    A typo'd path would silently become a skip, so it is caught here instead.
    """
    untracked_by_design = {"outputs/run.json"}
    missing = []
    for c in CLAIMS:
        if (PROJECT_ROOT / c.path).exists():
            continue
        if c.path in untracked_by_design or c.path.endswith(".pt"):
            continue  # 不入库且本机没跑过 / not tracked, and this machine never ran it
        missing.append(f"{DOC.name}:{c.line} -> {c.path}")
    assert not missing, (
        f"文档点名了不存在的路径 / document names paths that do not exist: {missing}"
    )


# ── 体积 / sizes ────────────────────────────────────────────────────────────


def test_every_file_size_claim_matches_the_file() -> None:
    """每一条「N B」都拿去量一次 / re-measure every byte count.

    本机缺的文件（run.json、两个 .pt）单独跳过，不拖垮整份测试 —— 新克隆就是这个状态。
    """
    checked, skipped, wrong = 0, [], []
    for c in CLAIMS:
        committed = _committed_size(c.path)
        if committed is not None:
            # 入库的产物：量 git 里的那一份。合作伙伴跑过自己的 demo 也不影响。
            # A tracked artifact: measure what git holds, not what the tree happens to show.
            actual, where = committed, "入库 / committed"
        elif not DOCUMENTED_RUN:
            skipped.append(c.path)
            continue
        else:
            f = PROJECT_ROOT / c.path
            if not f.is_file():
                skipped.append(c.path)
                continue
            actual, where = f.stat().st_size, "工作区 / working tree"
        checked += 1
        if actual != c.nbytes:
            wrong.append(f"{DOC.name}:{c.line} {c.path}: 文档 {c.nbytes:,} B，{where} {actual:,} B")
    assert not wrong, "体积对不上 / size claims disagree with the files:\n  " + "\n  ".join(wrong)
    if not checked:
        # 一条都没量到。只有一种情形是正当的：工作区里是**你自己**跑出来的产物，而且
        # 没有 git 可问入库那一份（zip 交付 + 跑过 demo）。那时这份文档无从对账 ——
        # 该跳过，不是该红。其余情形仍然是「守卫空转」，必须红。
        # Nothing measurable is legitimate only for a zip hand-over where the demo has run:
        # there is no committed copy to ask about. Anything else is a vacuous guard.
        if not DOCUMENTED_RUN:
            pytest.skip("产物是你自己跑的，又没有 git 可问入库那份 / own artifacts, no git")
        raise AssertionError(f"一个文件都没量到（跳过了 {skipped}）/ nothing was measurable")


def test_the_mb_renderings_round_correctly() -> None:
    """`1,380,150 B = **1.38 MB**` 里的 MB 必须是那个字节数按十进制 MB 两位小数的结果。

    这一条专钉 2026-11-26 那次漂移：字节数是对的，MB 却留着上一版的 1.66 / 0.62。
    两个数在同一个格子里，所以**只要有一个没跟着改，这里就红**。
    Pins the drift where the byte count was updated and the MB rendering was not.
    """
    wrong = [
        f"{DOC.name}:{c.line} {c.path}: {c.nbytes:,} B 应渲染为 {c.nbytes / 1e6:.2f} MB，文档写 {c.mb} MB"
        for c in CLAIMS
        if c.mb is not None and abs(c.mb - c.nbytes / 1e6) >= 0.005
    ]
    assert not wrong, "MB 渲染对不上字节数 / MB rendering disagrees:\n  " + "\n  ".join(wrong)
    assert any(c.mb is not None for c in CLAIMS), (
        "没有任何 MB 渲染被检查到 / no MB rendering parsed"
    )


# ── 入库与否 / what git actually holds ──────────────────────────────────────


def test_the_tracked_column_matches_git() -> None:
    """「入库？」那一列去问 git，不靠记忆 / ask git, do not trust the checkmark.

    这一列是 2026-11-26 撤掉 `run.json` 时新增的，正是最容易在下一次调整跟踪范围时
    忘记更新的地方 —— 文档会继续声称一个文件在库里，而克隆者打开目录发现没有。
    """
    if subprocess.run(["git", "--version"], capture_output=True, check=False).returncode:
        pytest.skip("没有 git 可用 / git unavailable")
    # ⚠️ 装了 git ≠ 在仓库里 ⚠️ 合作伙伴拿到的可能是 zip / tarball，`git --version` 照样
    # 成功，而 `git ls-files` 退出 128、输出空 —— 于是**每一条**入库声明都被读成「其实
    # 没入库」，这条测试一口气报 13 个假错，指着交付物说它不在库里。
    # 2026-11-27 在一份没有 .git 的副本里真跑一遍 pytest 才看见。
    # Having git installed is not being inside a repository: from a zip hand-over
    # `git ls-files` exits 128 and every tracked claim reads as untracked -- 13 false
    # failures pointing at the deliverable itself.
    if subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=PROJECT_ROOT, capture_output=True
    ).returncode:
        pytest.skip("不在 git 工作树里（例如 zip 交付）/ not inside a git work tree")
    wrong = []
    for c in CLAIMS:
        if c.tracked is None:
            continue
        actual = _git_tracked(c.path)
        if actual != c.tracked:
            mark = "✅ 入库" if c.tracked else "❌ 不入库"
            real = "确实入库了" if actual else "其实没入库"
            wrong.append(f"{DOC.name}:{c.line} {c.path}: 文档标 {mark}，但 git 说{real}")
    assert not wrong, "入库列与 git 不符 / tracked column disagrees with git:\n  " + "\n  ".join(
        wrong
    )


# ── 权重表的算术 / the checkpoint arithmetic ────────────────────────────────


def test_the_checkpoint_table_arithmetic_adds_up() -> None:
    """`大小 = 参数 × 4 B + 容器开销` 这三列必须自洽，且参数量 × 4 要真的等于中间那列。

    文档拿这条算术当「权重确实是 fp32、确实只有一份」的证据，所以它必须成立；
    任何一列被单独改动都会让等式破掉。
    The document uses this arithmetic as evidence; it must actually hold.
    """
    rows = 0
    for line in TEXT.splitlines():
        s = line.strip()
        if not (s.startswith("| `outputs/checkpoint/") and ".pt`" in s):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        total = _int(re.search(r"(\d[\d,]*)\s*B", cells[1]).group(1))
        payload = _int(re.search(r"(\d[\d,]*)", cells[2]).group(1))
        overhead = _int(re.search(r"(\d[\d,]*)\s*B", cells[3]).group(1))
        params = _int(re.search(r"(\d[\d,]*)\s*参数", cells[4]).group(1))
        assert payload == params * 4, f"{s[:60]}…: 参数 × 4 = {params * 4:,}，文档写 {payload:,}"
        assert payload + overhead == total, (
            f"{s[:60]}…: {payload:,} + {overhead:,} = {payload + overhead:,}，文档总计写 {total:,}"
        )
        rows += 1
    assert rows == 2, f"权重表应有 2 行 .pt，解析到 {rows} 行 / expected 2 checkpoint rows"


def test_the_two_exact_identities_match_the_constants() -> None:
    """文档复述的两条恒等式必须和 `constants.py` 同源，而不是各写各的。"""
    from rfd4lab import constants as K

    assert f"{K.ARCH['total_params']:,}" in TEXT, (
        f"文档里找不到上游总参数 {K.ARCH['total_params']:,} / upstream total absent"
    )
    assert f"{K.OFFICIAL_LORA['trainable_params']:,}" in TEXT, (
        f"文档里找不到 LoRA 可训练参数 {K.OFFICIAL_LORA['trainable_params']:,} / LoRA total absent"
    )


# ── 与产物对账 / against the artifacts themselves ───────────────────────────


def test_the_history_claims_match_the_committed_history() -> None:
    """「76 个日志点（步号 1→1500，步长 20）」要和入库的 history.json 对得上。"""
    history = json.loads(
        (PROJECT_ROOT / "outputs" / "checkpoint" / "history.json").read_text("utf-8")
    )
    steps = history["steps"]
    assert f"{len(steps)} 个日志点" in TEXT, (
        f"文档写的日志点数不是 {len(steps)} / logged points differ"
    )
    assert f"→**{steps[-1]}**" in TEXT or f"→ **{steps[-1]}**" in TEXT, (
        f"文档写的末步不是 {steps[-1]} / final step differs"
    )
    stride = steps[2] - steps[1]
    assert f"步长 {stride}" in TEXT, f"文档写的步长不是 {stride} / stride differs"


@pytest.mark.skipif(
    not (PROJECT_ROOT / "outputs" / "run.json").is_file(),
    reason="本机没有 outputs/run.json —— 新克隆的正常状态 / absent on a fresh clone",
)
@pytest.mark.skipif(
    not DOCUMENTED_RUN,
    reason="工作区里是你自己跑的那次 run.json，不是文档描述的那次 / your own run, not the documented one",
)
def test_the_run_json_composition_claims_hold() -> None:
    """「92.1% 是 62,208 个逐帧坐标浮点」必须是从这份 run.json 真算出来的。"""
    raw = (PROJECT_ROOT / "outputs" / "run.json").read_text(encoding="utf-8")
    payload = json.loads(raw)
    total = len(raw.encode("utf-8"))
    coord_bytes = sum(
        len(json.dumps(d["coords"], separators=(",", ":")).encode("utf-8"))
        for d in payload["designs"]
    )
    floats = sum(len(frame) * 3 for d in payload["designs"] for frame in d["coords"])

    assert f"{floats:,} 个逐帧坐标浮点" in TEXT, (
        f"文档写的浮点数不是 {floats:,} / float count differs"
    )
    pct = coord_bytes / total * 100
    assert f"{pct:.1f}%" in TEXT, f"文档写的坐标占比不是 {pct:.1f}% / coordinate share differs"
