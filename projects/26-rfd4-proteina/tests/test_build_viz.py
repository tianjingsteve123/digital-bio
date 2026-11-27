# -*- coding: utf-8 -*-
"""
test_build_viz.py —— 可视化构建器 / the visualisation builder
================================================================================

这个脚本把一份 JSON 注入 HTML 并对外分发。审计在这里找到两个真 bug，两个都**不报错**：
  ① 占位符在模板里出现了两次（页首注释里也有一处），str.replace 是全局替换，
     于是整份数据被注入了两遍 —— 页面体积翻倍，而且 JSON 落进了 HTML 注释上下文。
  ② ``_round`` 不递归 dict，于是 compact() 里三处对 dict 的四舍五入是静默空操作。
两条都只能靠测试抓住，因为产物照样打得开。

The audit found two real, silent bugs here — a doubly-injected payload and three
no-op rounding calls — neither of which stops the page from opening.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import build_viz
import pytest

TEMPLATE = Path(build_viz.__file__).resolve().parents[1] / "viz" / "denovo_design" / "template.html"


def _payload(extra: dict | None = None) -> dict:
    d = {
        "meta": {
            "model": "t",
            "params": {"transformer": 1, "autoencoder": 2},
            "train": {"steps": 1, "seconds": 1.0, "loss_first": 1.0, "loss_last": 0.5},
            "upstream": {},
            "scope_note": "t",
        },
        "schedules": {},
        "recycle_depths": [],
        "training": {"steps": [], "loss": []},
        "designs": [
            {
                "id": "d1",
                "n_tokens": 2,
                "seed": 0,
                "times": [0.0, 1.0],
                "coords": [[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]] * 2,
                "rg_nm": [1.0, 1.0],
                "clashes": [0, 0],
                "velocity_norm": [1.0, 1.0],
                "secondary_structure": "HH",
                "final_metrics": {"rg_nm": 1.23456789},
            }
        ],
    }
    if extra:
        d.update(extra)
    return d


def test_round_recurses_into_dicts() -> None:
    """★ 回归测试 ★ 不递归 dict 的话，三处四舍五入是**静默空操作**。"""
    assert build_viz._round({"a": 1.23456789}, 3) == {"a": 1.235}
    assert build_viz._round({"a": [1.23456789]}, 3) == {"a": [1.235]}


def test_compact_actually_rounds_the_nested_metrics() -> None:
    """final_metrics 藏在 dict 里，必须真的被压过 / nested metrics must really shrink."""
    out = build_viz.compact(_payload())
    assert out["designs"][0]["final_metrics"]["rg_nm"] == 1.2346


def test_template_contains_exactly_one_placeholder() -> None:
    """★ 回归测试 ★ 占位符多一处，整份数据就被注入多一遍。"""
    assert TEMPLATE.read_text(encoding="utf-8").count(build_viz.PLACEHOLDER) == 1


def test_build_refuses_a_template_with_a_duplicated_placeholder(tmp_path: Path) -> None:
    """重复的占位符必须**抛错**，不能默默注入两遍 / duplication must raise, not double-inject."""
    bad = tmp_path / "bad.html"
    bad.write_text(
        f"<!-- {build_viz.PLACEHOLDER} --><script>{build_viz.PLACEHOLDER}</script>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="2"):
        build_viz.build(_payload(), out=tmp_path / "o.html", template=bad)


def test_built_page_injects_the_payload_exactly_once(tmp_path: Path) -> None:
    """成品里数据只能出现一次 / the data appears once in the artifact."""
    out = build_viz.build(_payload(), out=tmp_path / "index.html", template=TEMPLATE)
    assert out.read_text(encoding="utf-8").count('"d1"') == 1


def test_angle_brackets_are_escaped_out_of_the_script_context(tmp_path: Path) -> None:
    """★ 注入防线 ★ 内联 JSON 里不能留下任何裸 '<'。"""
    # 只转义 "</" 是不够的：HTML 的脚本数据语法里 "<!--" 后面再出现 "<script" 就会
    # 把分词器带进 double-escaped 状态，两者都不含 "</"。这里塞一个这样的字符串，
    # 然后要求成品的 JSON 块里一个尖括号都没有。
    # Escaping "</" alone is insufficient: "<!--" followed by "<script" drives the HTML
    # tokenizer into script-data-double-escaped and neither token contains "</".
    nasty = _payload()
    nasty["designs"][0]["id"] = "<!-- <script>alert(1)</script> -->"
    out = build_viz.build(nasty, out=tmp_path / "index.html", template=TEMPLATE)
    html = out.read_text(encoding="utf-8")
    blob = re.search(r'id="rfd4-data">(.*?)</script>', html, re.S).group(1)
    assert "<" not in blob
    # 转义之后仍然必须能解回**原样**的字符串，否则是破坏数据不是保护数据。
    # It must still decode back to the original string, or this corrupts rather than protects.
    assert json.loads(blob)["designs"][0]["id"] == nasty["designs"][0]["id"]


def test_built_page_has_no_external_resources(tmp_path: Path) -> None:
    """零网络是硬承诺：离线、受限网络、Cursor 内置浏览器都要能开。"""
    out = build_viz.build(_payload(), out=tmp_path / "index.html", template=TEMPLATE)
    assert not re.search(r'(src|href)="https?://', out.read_text(encoding="utf-8"))


def test_non_finite_floats_become_null_not_invalid_json() -> None:
    """NaN / ±inf 必须序列化成 null —— 否则浏览器的 JSON.parse 直接抛错、页面白屏。"""
    # ★ 为什么这条是**阻断级** ★ json.dumps 默认 allow_nan=True，吐出的是裸 NaN /
    # Infinity —— 那是 Python 的扩展，**不是合法 JSON**。浏览器 JSON.parse 遇到就抛
    # SyntaxError，整页脚本停在第一行，用户看到纯黑一片，控制台之外没有任何提示。
    # 而 NaN 是会真实出现的：geometry.handedness 在一条**没有螺旋型残基**的链上，
    # 按设计返回 NaN（「测不了」而不是「测出来是 0」）。
    # ★ Why this is blocking ★ json.dumps defaults to allow_nan=True and emits bare NaN /
    # Infinity, which is a Python extension and NOT valid JSON. The browser's JSON.parse
    # throws, the whole script dies on its first line and the viewer sees a black page
    # with nothing but a console error. And NaN genuinely occurs: handedness returns it
    # for a chain with no helical residues, by design.
    payload = _payload()
    payload["designs"][0]["final_metrics"] = {
        "right_handed_fraction": float("nan"),
        "min_nonbonded_nm": float("inf"),
        "mean_ca_ca_nm": 0.3812345,
    }
    out = build_viz.compact(payload)
    metrics = out["designs"][0]["final_metrics"]

    assert metrics["right_handed_fraction"] is None
    assert metrics["min_nonbonded_nm"] is None
    assert metrics["mean_ca_ca_nm"] == 0.3812

    # 真正的验收：序列化出来必须是**严格合法**的 JSON，浏览器能原样吃下去。
    # The real bar: the serialisation must be STRICTLY valid JSON, as a browser parses it.
    text = json.dumps(out, ensure_ascii=False, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["designs"][0]["final_metrics"]["right_handed_fraction"] is None


def test_build_writes_strictly_valid_json_into_the_page(tmp_path: Path) -> None:
    """落盘的整页里，内联的那段必须能被严格 JSON 解析器解析 —— 这是浏览器的行为。"""
    payload = _payload()
    payload["designs"][0]["final_metrics"] = {"right_handed_fraction": float("nan")}
    out = build_viz.build(payload, out=tmp_path / "index.html", template=TEMPLATE)

    inline = re.search(
        r'<script type="application/json" id="rfd4-data">(.*?)</script>',
        out.read_text(encoding="utf-8"),
        re.S,
    )
    assert inline is not None

    # ⚠️ 光用 json.loads 是**抓不住**这个 bug 的：Python 的解析器默认**接受** NaN /
    # Infinity，而浏览器不接受。parse_constant 是唯一能让 Python 的解析器表现得和
    # 浏览器一样严格的钩子 —— 不挂它，这条测试会对着一个会白屏的页面打绿勾。
    # ⚠️ json.loads alone does NOT catch this: Python's parser ACCEPTS NaN / Infinity
    # while a browser does not. parse_constant is the only hook that makes Python as
    # strict as the browser; without it this test greenlights a page that goes blank.
    def _reject(token: str) -> None:
        raise AssertionError(f"浏览器会在这里抛 / a browser would throw on: {token}")

    json.loads(inline.group(1), parse_constant=_reject)


# ==============================================================================================
# backfill_service_facts —— 给早于 meta.service 的 payload 补上官方服务事实
#
# 它存在的唯一理由是「不必为了让面板有内容就重跑一次 GPU」。它会**写进** payload，所以
# 三件事必须钉死：缺了要补、运行自己记下的绝不能覆盖、补进去的要和 constants 同源。
# 中间那条最要紧 —— 覆盖掉就等于拿一个静态常量冒充某一次运行自己的记录。
# It writes into the payload, so: fill when missing, NEVER overwrite what a run recorded,
# and fill from constants. The middle one matters most: overwriting would pass a static
# constant off as a run's own record.
# ==============================================================================================


def test_backfill_fills_both_blocks_when_absent() -> None:
    """旧 payload 缺这两块时补上，且与 constants 同源 / filled, and from constants."""
    from rfd4lab import constants as K

    payload = _payload()
    assert "service" not in payload["meta"]
    assert build_viz.backfill_service_facts(payload) is True
    assert payload["meta"]["service"] == K.NIM
    assert payload["meta"]["param_sources"] == K.PARAM_SOURCES


def test_backfill_returns_false_when_every_block_is_already_present() -> None:
    """三块都在就提前返回 / all blocks present means nothing to do.

    这条**只管返回值**。别指望它顺带验证「不覆盖」—— 提前返回意味着填充代码根本没执行，
    那种断言在这里是白给的。真正验"不覆盖"的是下面那条。
    This one covers the early return ONLY; a "does not overwrite" assertion here would be
    satisfied by never reaching the fill loop at all.
    """
    payload = _payload()
    payload["meta"].update({key: {"from-the-run": key} for key in build_viz.BACKFILL_KEYS})
    assert build_viz.backfill_service_facts(payload) is False


def test_backfill_never_overwrites_what_the_run_recorded() -> None:
    """运行自己记下的值原样保留 —— 而且必须真的走到填充那一步才算验到。

    ⚠️ 这条测试曾经是白给的 ⚠️ 它原先把 ``BACKFILL_KEYS`` 的每个键都填满，于是
    ``backfill_service_facts`` 在提前返回那一行就走了，**根本到不了 setdefault**。
    用变异验证过：把 ``meta.setdefault(key, value)`` 换成真会覆盖的 ``meta[key] = value``，
    这条测试**照样通过** —— 它验的是提前返回，不是它名字承诺的东西。
    现在故意留**一个键空着**，强制函数走进填充循环，再检查已记录的那些没被动。
    ⚠️ This used to be vacuous: filling every key made the function return early, so it never
    reached setdefault. Verified by mutation -- swapping setdefault for a plain overwrite left
    this test green. One key is now left absent on purpose, so the fill loop actually runs.
    """
    keys = list(build_viz.BACKFILL_KEYS)
    assert len(keys) >= 2, "需要至少两个键才能留一个空着 / need one key to leave out"
    recorded = {key: {"from-the-run": key} for key in keys[:-1]}
    payload = _payload()
    payload["meta"].update(recorded)

    # 少了最后一个键，所以**一定**会走进填充循环 —— 那正是这条测试要覆盖的路径。
    # One key short, so the fill loop is guaranteed to run: that is the path under test.
    assert build_viz.backfill_service_facts(payload) is True
    assert keys[-1] in payload["meta"], "缺的那一块没被补上 / the missing block was not filled"
    for key, value in recorded.items():
        assert payload["meta"][key] == value, f"{key} 被覆盖了 / was overwritten"


def test_backfill_still_fills_a_block_a_fresh_run_does_not_record() -> None:
    """★ 挡住「只在过期产物上才有活干」★ 新 run.json 已经自带 service / param_sources。

    提前返回若写死那两个键，这种 payload 会直接返回，第三块永远补不上 —— 面板在**最新**
    的产物上反而空着，而在旧产物上是满的。这是本仓库今天修掉的同一个形状。
    A fresh run.json already records service and param_sources; a hard-coded early return
    would then skip the remaining block, leaving the panel empty on the NEWEST artifact.
    """
    payload = _payload()
    payload["meta"]["service"] = {"from-the-run": 1}
    payload["meta"]["param_sources"] = {"from-the-run": 1}
    assert build_viz.backfill_service_facts(payload) is True
    for key in build_viz.BACKFILL_KEYS:
        assert key in payload["meta"], f"{key} 没有被补上 / was never filled"


def test_backfill_fills_only_the_missing_half() -> None:
    """只缺一块就补一块，另一块不动 / fills the gap without touching the other."""
    payload = _payload()
    payload["meta"]["service"] = {"version": "from-the-run"}
    assert build_viz.backfill_service_facts(payload) is True
    assert payload["meta"]["service"] == {"version": "from-the-run"}
    assert "param_sources" in payload["meta"]


def test_backfill_degrades_quietly_without_a_meta_block() -> None:
    """meta 缺失或不是 dict 时安静返回 False —— 绝不能炸掉整次构建 / degrade, never crash."""
    assert build_viz.backfill_service_facts({}) is False
    assert build_viz.backfill_service_facts({"meta": None}) is False


def test_backfilled_page_carries_both_artifact_totals(tmp_path: Path) -> None:
    """回填之后，页面里两个产物的总数都在 —— 不是一个无归属的数字。

    这正是回填要达到的效果：面板能把 435,600,856 与 435,622,465 并排摆出来。
    The point of the back-fill: the panel can show both totals side by side.
    """
    payload = _payload()
    build_viz.backfill_service_facts(payload)
    out = build_viz.build(payload, out=tmp_path / "i.html", template=TEMPLATE)
    text = out.read_text(encoding="utf-8")
    assert "435600856" in text
    assert "435622465" in text


def test_build_itself_backfills_so_a_demo_run_cannot_ship_a_page_missing_a_panel(
    tmp_path: Path,
) -> None:
    """★ 2026-11-27 在干净副本里真跑一遍 demo 才发现的缺陷 ★

    `run_demo.py` 自己写 `service` / `param_sources`，但**不写** `official_local_run`；
    而补这一块的只有 `build_viz.main()`。`run_demo.py` 是直接调 `build()` 的，于是：
    入库那一页有这块面板，合作伙伴按 README 跑完 6 分钟 demo 之后，自己那一页里它
    **消失了** —— 交付物被它自己的文档路径弄坏，而且不报任何错。

    上面那些测试都在验 `backfill_service_facts()` 本身对不对；没有一条验「产出页面的
    那条路径到底调没调它」。函数正确而调用缺失，是守卫覆盖不到的典型位置。
    所以这里只走 `build()`，不手动回填：**每一条产出页面的路径都必须产出同一页。**

    run_demo.py calls build() directly and never backfills, while only build_viz.main()
    does -- so a partner following the README loses a panel the committed page shows.
    The tests above all check backfill_service_facts() itself; none checks whether the
    page-producing path calls it. This one calls build() alone, on purpose.
    """
    payload = _payload()
    payload["meta"]["service"] = {"from-the-run": 1}
    payload["meta"]["param_sources"] = {"from-the-run": 1}
    assert "official_local_run" not in payload["meta"], (
        "前提：新跑出来的 payload 正是缺这一块 / premise: a fresh run lacks exactly this block"
    )

    text = build_viz.build(payload, out=tmp_path / "i.html", template=TEMPLATE).read_text(
        encoding="utf-8"
    )
    assert '"official_local_run"' in text, (
        "build() 没有补上静态上游事实：合作伙伴跑完 demo，自己那一页就少了一块面板 / "
        "build() did not complete the static upstream facts; a partner's own page loses a panel"
    )
