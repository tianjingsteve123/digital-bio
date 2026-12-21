# -*- coding: utf-8 -*-
"""
test_payload_parity.py —— 入库的那一页必须就是 run.json 构建出来的那一页
================================================================================

`outputs/run.json` 不入库（理由见 `.gitignore`）：单行 JSON，1,380,150 B，其中 92.1%
的字节是 62,208 个坐标浮点，每跑一次 demo 全部改写。文档因此把全部出处重定向到了入库
的那一页 —— `viz/denovo_design/index.html` 里 `<script id="rfd4-data">` 的内容 ——
并声称「JSON 指针与 run.json 相同」。

**这个文件存在的唯一理由，是钉住那句话。** 本仓库今天已经有三条声称悄悄漂走：把
`435,600,856` 说成官方公布值（官方印的是 `435,622,465`）、写「本机称重
model.safetensors」而**当时**仓库里没有任何称重代码、让读者「重跑 step_sweep」而没有
扫描脚本。三条的共同点是：**没有测试或脚本钉住。**

（第二条后来真的补上了：`scripts/weigh_official.py` 于 29f3f34 入库，只读 safetensors
头部，`outputs/official_435m/weights_census.json` 是它的输出。所以那句话现在为真 ——
修法是**补上缺的那个脚本**，不是改措辞。第三条至今仍然缺扫描脚本。） 文档现在把所有出处压在一个 `#rfd4-data` 上，
没有这个文件，它就是第四条。

判据是最紧的那一条：拿 run.json **真跑一遍**仓库里这一份构建器（调 `build_viz.build()`，
不是手抄它的步骤），结果必须和页面里嵌着的 payload 逐值相等。它同时挡住三种漂移 ——
页面来自另一次 run、构建器改了而页面没重建、有人手改了页面里的数字。

其余断言大多不增加约束力，只是在失败时把 464 KB 的「不相等」定位成一句人能读的话；
唯一例外是 `test_the_coordinate_bound_is_not_slack`，它拿实测偏差反过来卡舍入上界。

这个文件自己被审出过三个毛病，都记在各自的 docstring 里，因为它们是通用的形状：
断言依赖了一份**过期产物**才成立（会在正确状态下变红）、「验牙」的扰动以**待验常数
本身**为单位（化简成 `2t > t`）、以及**手抄管线**而不是调用它（于是覆盖范围小于声称）。

本机没有 `outputs/run.json` 时整份 skip：它校验的是**本机这一次构建**的自洽，而不是克隆
者需要满足的条件 —— 克隆者本来就拿不到 run.json，这正是不入库的代价。

Pins the claim the docs now rest on: the tracked page embeds exactly what the tracked
builder produces from run.json. Skipped when run.json is absent (a fresh clone).
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import build_viz
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_JSON = PROJECT_ROOT / "outputs" / "run.json"
PAGE = PROJECT_ROOT / "viz" / "denovo_design" / "index.html"

# compact() 把坐标舍到 3 位小数（单位 nm），所以最大偏差是半个 ulp = 5e-4 nm = 0.005 Å。
# 这个界是**紧的**：实测顶到 4.99999e-4。放宽它就等于允许页面来自另一次 run，
# 所以 test_the_coordinate_bound_has_teeth 专门证明它卡得住。
COORD_TOL_NM = 5e-4

# 文档逐条引用的四个指针。compact() 只碰 designs 的坐标与曲线、schedules、training，
# 碰不到这四个，所以它们必须**逐值相等**，不是「约等于」。
CITED_POINTERS = ("/run/command", "/run/args", "/run/vram_gb", "/meta/train/logged_points")

pytestmark = pytest.mark.skipif(
    not RUN_JSON.is_file(),
    reason="本机没有 outputs/run.json —— 新克隆的正常状态 / absent on a fresh clone",
)


def _extract(html: str, where: str) -> dict[str, Any]:
    """从一页 HTML 里取出 #rfd4-data 的 JSON / pull the payload out of a built page."""
    match = re.search(r'<script type="application/json" id="rfd4-data">(.*?)</script>', html, re.S)
    assert match is not None, f'{where} 里找不到 id="rfd4-data" 的 JSON 块 / block not found'
    return json.loads(match.group(1).strip())


def _page_payload() -> dict[str, Any]:
    """取出入库那一页里的 payload / the payload the tracked page carries."""
    return _extract(PAGE.read_text(encoding="utf-8"), str(PAGE))


def _run_payload() -> dict[str, Any]:
    """读 run.json / the untracked run payload."""
    return json.loads(RUN_JSON.read_text(encoding="utf-8"))


def _rebuilt_payload(tmp_path: Path) -> dict[str, Any]:
    """真的跑一遍 `build_viz.build()`，再从产出的 HTML 里把 payload 取回来。

    ⚠️ 这里**必须调 build()**，不能手抄它的步骤 ⚠️ 本文件最早的版本自己拼了
    `compact()` + `backfill` + 一份和 build() 一样的 `json.dumps` 参数，于是 build()
    自身的逻辑 —— 占位符注入、`<` 的 \\u003c 转义、出现次数检查 —— 一行都没被覆盖，
    而提交信息却声称挡得住「构建器改了而页面没重建」。那句话当时超出了测试的覆盖范围。
    Call build() rather than re-implementing its steps: an earlier version hand-copied
    compact + backfill + build()'s dumps arguments, so none of build()'s own logic
    (injection, escaping, the occurrence check) was covered -- while the commit message
    claimed it was.
    """
    payload = build_viz.compact(copy.deepcopy(_run_payload()))
    build_viz.backfill_service_facts(payload)
    out = build_viz.build(
        payload, out=tmp_path / "rebuilt.html", template=build_viz.DEFAULT_TEMPLATE
    )
    return _extract(out.read_text(encoding="utf-8"), str(out))


def _json_paths(node: Any, prefix: str = "") -> Iterator[str]:
    """枚举一份 JSON 的全部路径，列表下标塌缩成 `[]` / every path, list indices collapsed."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _json_paths(value, f"{prefix}/{key}")
    elif isinstance(node, list):
        yield f"{prefix}[]"
        for value in node:
            yield from _json_paths(value, f"{prefix}[]")
    else:
        yield prefix


def _at(doc: Any, pointer: str) -> Any:
    """按 JSON 指针取值，取不到就抛 / resolve a JSON pointer, raising if absent."""
    node = doc
    for part in pointer.strip("/").split("/"):
        node = node[part]
    return node


def max_coord_deviation(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> float:
    """逐点比较两组设计的坐标，返回最大绝对偏差（nm）；形状对不上直接失败。

    ⚠️ 形状必须**显式**断言 ⚠️ 裸 zip() 遇到长短不一会静默截断，于是「少了 10 帧」会被
    读成「偏差 0.0，完全一致」—— 正是本仓库反复在讲的那种不报错的错。这里两道保险：
    先 assert 长度（失败时能说清是哪条设计的第几帧对不上），再 `strict=True`（万一哪天
    有人删掉了上面那行 assert，截断也只会炸，不会悄悄返回 0.0）。
    Two guards against zip()'s silent truncation: explicit length asserts, which name the
    design and frame that differ, plus `strict=True`, which keeps truncation loud even if
    someone later deletes the asserts.
    """
    assert len(left) == len(right), f"设计条数不同 / design count: {len(left)} vs {len(right)}"
    worst = 0.0
    for i, (dl, dr) in enumerate(zip(left, right, strict=True)):
        cl, cr = dl["coords"], dr["coords"]
        assert len(cl) == len(cr), f"design {i} 帧数不同 / frames: {len(cl)} vs {len(cr)}"
        for f, (fl, fr) in enumerate(zip(cl, cr, strict=True)):
            assert len(fl) == len(fr), f"design {i} frame {f} 残基数不同 / residue count"
            for rl, rr in zip(fl, fr, strict=True):
                assert len(rl) == len(rr) == 3, "坐标不是三维 / coordinates are not 3-D"
                for a, b in zip(rl, rr, strict=True):
                    worst = max(worst, abs(a - b))
    return worst


def test_the_page_is_exactly_what_the_builder_produces_from_run_json(tmp_path: Path) -> None:
    """★ 主判据 ★ 页面嵌的 payload 必须逐值等于 run.json 真跑一遍构建器的结果。"""
    rebuilt, page = _rebuilt_payload(tmp_path), _page_payload()
    assert rebuilt == page, (
        "页面里的 payload 和用 run.json 重算的结果不一致。三种可能：页面来自另一次 run；"
        "构建器改了而页面没重建（跑 python scripts/build_viz.py）；页面被手改过。"
        " / page payload differs from a rebuild; see the other tests in this file for where."
    )


def test_page_embeds_every_path_run_json_has() -> None:
    """页面必须覆盖 run.json 的每一条路径，一条都不能少 —— 失败时指出少了哪些。"""
    missing = sorted(set(_json_paths(_run_payload())) - set(_json_paths(_page_payload())))
    assert not missing, f"页面丢了这些路径 / paths dropped by the page: {missing[:20]}"


def test_page_carries_the_upstream_facts_whoever_supplied_them() -> None:
    """页面必须带着官方事实 —— 不管是 run.json 自己记的，还是 backfill 补的。

    ⚠️ 这条曾经断言 `/meta/param_sources` 出现在「页面有、run.json 没有」的差集里，
    那是个定时炸弹 ⚠️ `run_demo.py` 从 eb5c38f 起自己就写 `service` / `param_sources`，
    本机这份 run.json 比那次提交早 5.5 小时，所以还没有，backfill 才有活干。等下一次真
    跑一遍 demo，backfill 就 no-op，差集为空，断言会在**完全正确的状态下变红**。
    实测过：`backfill(新 payload)` 返回 False，差集 0 条。会在正确状态下变红的测试比没有
    测试更坏，因为它教人忽略红灯。文档依赖的性质是页面**有**这些事实，不是谁放的。
    This used to require the facts in the page-minus-run difference, which goes empty once
    run_demo.py records them itself -- red on correct behaviour. The invariant the docs
    rely on is that the page HAS them, whoever supplied them.
    """
    meta = _page_payload()["meta"]
    for key in ("param_sources", "service"):
        assert key in meta, f"页面没有 /meta/{key} / the page is missing it"
    run_meta = _run_payload().get("meta", {})
    for key in ("param_sources", "service"):
        if key in run_meta:
            assert meta[key] == run_meta[key], (
                f"/meta/{key} 与 run.json 记的不一致 —— backfill 盖掉了产物自己的记录 / "
                "the back-fill overwrote what the run recorded"
            )


def test_the_pointers_the_docs_cite_are_value_identical() -> None:
    """docs/results.md 把出处写成 `#rfd4-data` 的那几个字段，必须和 run.json 逐值相等。"""
    run, page = _run_payload(), _page_payload()
    for pointer in CITED_POINTERS:
        assert _at(run, pointer) == _at(page, pointer), (
            f"{pointer} 在页面和 run.json 里不一致 —— 文档引的就是这个指针 / differs"
        )


def test_coordinates_are_a_rounding_not_a_different_run() -> None:
    """坐标只许差一次舍入；差得更多就说明页面和产物来自不同的 run。"""
    worst = max_coord_deviation(_run_payload()["designs"], _page_payload()["designs"])
    assert worst <= COORD_TOL_NM, (
        f"最大偏差 {worst:.3e} nm 超过舍入上界 {COORD_TOL_NM:.0e} nm —— "
        "页面多半不是由这一份 run.json 构建的 / page likely built from another run"
    )


def test_the_coordinate_bound_is_not_slack() -> None:
    """★ 证明上一条卡得住 ★ 上界若比实际需要松一倍，另一次 run 就能藏在余量里。

    ⚠️ 这里曾经写成「把一个坐标挪 `2 * COORD_TOL_NM`，断言偏差 > `COORD_TOL_NM`」⚠️
    化简就是 `2t > t`，对任何正 t 都成立 —— 它测的是浮点减法，不是那个上界。更糟的是
    扰动以**待验常数本身**为单位：把 COORD_TOL_NM 放宽十倍，那条断言照样过，自洽地过。
    下面两条都与它的取值无关：一条拿实测偏差反过来卡上界，一条用绝对量扰动。
    The old version asserted 2t > t -- true for any positive t -- with the perturbation
    expressed in units of the very constant under test, so loosening that constant kept it
    passing. Neither assertion below depends on its value.
    """
    worst = max_coord_deviation(_run_payload()["designs"], _page_payload()["designs"])

    # 舍到 3 位小数必然把偏差顶到 5e-4 附近（62,208 个坐标，不可能全都离上界很远）。
    # 上界比实测大一倍以上就是有余量，而余量正是另一次 run 的藏身处。
    # Rounding to 3 decimals saturates the bound across 62,208 coordinates; more than 2x
    # headroom would mean the bound is slack, and slack is where another run could hide.
    assert 2 * worst > COORD_TOL_NM, (
        f"上界 {COORD_TOL_NM:.0e} nm 比实测偏差 {worst:.3e} nm 松了一倍以上 / bound is slack"
    )

    # 扰动用**绝对量** 0.01 nm，不随 COORD_TOL_NM 变化。
    # An absolute perturbation: this cannot stay self-consistent if the constant moves.
    designs = _run_payload()["designs"][:1]
    nudged = copy.deepcopy(designs)
    nudged[0]["coords"][0][0][0] += 0.01
    assert max_coord_deviation(designs, nudged) > COORD_TOL_NM, (
        "0.01 nm 的改动都没被抓住 / a 0.01 nm change went undetected"
    )

    truncated = copy.deepcopy(designs)
    truncated[0]["coords"].pop()
    with pytest.raises(AssertionError):
        max_coord_deviation(designs, truncated)
