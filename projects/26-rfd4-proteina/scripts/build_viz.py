#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_viz.py —— 把一次真实的从头设计运行渲染成自包含 HTML
                render one real de novo design run into a self-contained page
================================================================================

做什么 / What this does
------------------------
读取 ``run_demo.py`` 产出的 run payload（训练历史 + 采样轨迹 + 上游事实），
把它注入 ``viz/denovo_design/template.html`` 的 ``__RFD4_DATA__`` 占位符，
写出一个**单文件、零依赖、零网络**的 ``index.html``。

Takes the payload produced by ``run_demo.py`` (training history + sampling
trajectories + upstream facts), injects it into the template's ``__RFD4_DATA__``
placeholder, and writes a single-file, dependency-free, network-free page.

为什么是单文件 / Why a single file
-----------------------------------
页面要能在三个地方打开：Windows 资源管理器双击、浏览器、Cursor 的 Simple
Browser。任何 CDN、npm 构建或外部字体都会在离线或受限网络下变成白屏，
所以数据内联、渲染器手写、样式内嵌。

The page must open by double-click, in a browser, and inside Cursor. Any CDN,
npm build step or webfont turns into a blank page offline, so the data is
inlined, the renderer is hand-written and the styles are embedded.

数据体积 / Payload size
------------------------
坐标是大头：designs × frames × residues × 3。坐标按纳米保留 3 位小数
（1e-3 nm = 0.01 Å，远超可视化需要），其余曲线保留 4 位。
一次典型运行（6 个设计 × 31 帧 × 96 残基）约 1.5 MB，浏览器毫无压力。

Coordinates dominate. They are rounded to 3 decimals in nm (1e-3 nm = 0.01 A,
far finer than the viewer needs); other series keep 4. A typical run
(6 designs x 31 frames x 96 residues) lands around 1.5 MB.

用法 / Usage
-------------
.. code-block:: bash

    # 通常由 run_demo.py 直接调用 / normally called by run_demo.py
    python scripts/build_viz.py --run outputs/run.json \
        --out viz/denovo_design/index.html
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any

#: 本脚本是**独立**的（只依赖标准库），所以拿不到 rfd4lab.console 的 UTF-8 修复。
#: Windows 控制台默认 cp1252，打印中文会直接抛 UnicodeEncodeError 把脚本打断 ——
#: 不是显示成问号，是崩溃。所以这里自带一份最小的同款修复。
#: This script is standalone (stdlib only) and so misses rfd4lab.console's UTF-8 fix.
#: A Windows console defaults to cp1252 and RAISES on the first Chinese character,
#: so it carries its own minimal copy.
for _stream in (sys.stdout, sys.stderr):
    # 被替换掉的 stdout（pytest 捕获器、日志包装）没有 reconfigure，忽略即可。
    # A replaced stdout (pytest's capture, a log wrapper) has no reconfigure.
    with contextlib.suppress(Exception):
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

#: 模板里的占位符。必须和 template.html 里的字面量一致。
#: The placeholder literal; must match template.html exactly.
PLACEHOLDER = "__RFD4_DATA__"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = PROJECT_ROOT / "viz" / "denovo_design" / "template.html"
DEFAULT_OUT = PROJECT_ROOT / "viz" / "denovo_design" / "index.html"


def _round(value: Any, ndigits: int) -> Any:
    """递归地把浮点数四舍五入，缩小内联 JSON / recursively round floats to shrink the payload."""
    if isinstance(value, float):
        # ⚠️ NaN / ±inf 必须变成 null ⚠️ json.dumps 默认吐裸 NaN / Infinity —— 那是
        # Python 的扩展，**不是合法 JSON**。浏览器 JSON.parse 当场抛 SyntaxError，
        # 整页脚本死在第一行，观众看到一片黑，页面上没有任何提示。
        # 而 NaN 是会真实出现的：geometry.handedness 在没有螺旋型残基的链上按设计返回
        # NaN（「测不了」而不是「测出来是 0」）。null 到了前端被 fmt() 显示成 "—"。
        # ⚠️ NaN / ±inf must become null ⚠️ json.dumps emits bare NaN / Infinity, a Python
        # extension that is NOT valid JSON: the browser's JSON.parse throws, the script
        # dies on its first line and the viewer gets a black page with no on-page clue.
        # NaN genuinely occurs — handedness returns it for a chain with no helical
        # residues, by design. null reaches the front end and fmt() renders it as "—".
        if not math.isfinite(value):
            return None
        # 把 -0.0 规整成 0.0，避免 JSON 里出现一堆负零 / normalise -0.0
        rounded = round(value, ndigits)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, list):
        return [_round(v, ndigits) for v in value]
    if isinstance(value, tuple):
        return [_round(v, ndigits) for v in value]
    if isinstance(value, dict):
        # ⚠️ 少了这一支，三处对 dict 的四舍五入就是**静默空操作** ⚠️
        # compact() 对 final_metrics / schedules / training 调的都是 _round(dict, n)，
        # 不递归 dict 的话它们原样返回，体积没降、精度没统一，而且**不报错** ——
        # 正是本仓库反复在讲的那种"不报错、结果错"。
        # ⚠️ Without this branch the three dict call sites are SILENT NO-OPS ⚠️
        # compact() rounds final_metrics / schedules / training by passing dicts; without
        # dict recursion they come back untouched, unrounded and unreported.
        return {k: _round(v, ndigits) for k, v in value.items()}
    return value


def compact(payload: dict[str, Any]) -> dict[str, Any]:
    """按字段选择精度，返回可以安全 json.dumps 的 payload / per-field rounding."""
    out = dict(payload)

    designs = []
    for d in payload.get("designs", []):
        item = dict(d)
        # 坐标用 3 位小数（nm）—— 0.01 Å，比任何屏幕像素都细
        # Coordinates at 3 decimals in nm: 0.01 A, finer than any screen pixel.
        item["coords"] = _round(d.get("coords", []), 3)
        for key in ("times", "rg_nm", "velocity_norm"):
            if key in item:
                item[key] = _round(item[key], 4)
        if "final_metrics" in item:
            item["final_metrics"] = _round(item["final_metrics"], 4)
        designs.append(item)
    out["designs"] = designs

    if "schedules" in out:
        out["schedules"] = _round(out["schedules"], 5)
    if "training" in out:
        out["training"] = _round(out["training"], 5)
    return out


def build(
    payload: dict[str, Any], *, out: Path = DEFAULT_OUT, template: Path = DEFAULT_TEMPLATE
) -> Path:
    """把 payload 注入模板并写出单文件页面，返回输出路径 / inject and write; returns the path."""
    if not template.is_file():
        raise FileNotFoundError(f"找不到模板 / template not found: {template}")

    # ★ 回填必须在**这里**，不能只在 main() 里 ★ 产出页面的路径有两条：`main()`（即
    # `python scripts/build_viz.py`）和 `run_demo.py` 直接调 `build()`。回填原先只挂在
    # 前者身上，而 `run_demo.py` 自己只写 `service` / `param_sources`，不写
    # `official_local_run` —— 于是入库那一页有这块面板，合作伙伴按 README 跑完 demo
    # 之后自己那一页就少了一块，静悄悄的，不报错。2026-11-27 在干净副本里真跑一遍
    # 才发现。放在这里，是让「产出页面」这件事只有一种结果。
    # ★ The back-fill belongs HERE, not only in main() ★ Two paths produce a page: main()
    # and run_demo.py calling build() directly. Hanging the back-fill off the first one
    # meant a partner's own run silently shipped a page missing a panel. Putting it here
    # makes "produce a page" have exactly one outcome.
    # setdefault only — 绝不覆盖这次运行自己记下的东西 / never overwrites what a run recorded.
    backfill_service_facts(payload)

    html = template.read_text(encoding="utf-8")
    # ★ 必须**恰好**出现一次 ★ str.replace 是全局替换：占位符若在页首注释里也出现过，
    # 整份数据会被灌进那条 HTML 注释，体积翻倍，而且把 JSON 放进了注释上下文
    # （其中一个 "-->" 就能提前闭合注释）。实测踩过：payload 被注入了两次。
    # ★ EXACTLY one occurrence ★ str.replace is global: a placeholder that also appears in
    # the header comment gets the whole dataset injected there too — double the size, and
    # JSON in a comment context where a single "-->" closes it early. This actually
    # happened: the payload was injected twice before this check existed.
    occurrences = html.count(PLACEHOLDER)
    if occurrences != 1:
        raise ValueError(
            f"模板里的占位符 {PLACEHOLDER} 出现了 {occurrences} 次，必须恰好 1 次 / "
            f"found {occurrences} occurrences of {PLACEHOLDER}, expected exactly 1"
        )

    # separators 去掉多余空格；ensure_ascii=False 让中文标签保持可读
    # Drop whitespace; keep Chinese labels readable rather than \\uXXXX-escaped.
    # allow_nan=False：compact() 够不到的地方（比如 meta 里）万一还有 NaN，就在**构建时**
    # 大声失败，而不是产出一个在浏览器里白屏的页面。失败在这里是便宜的，白屏不是。
    # allow_nan=False: if a non-finite survives anywhere compact() does not reach, fail
    # LOUDLY at build time instead of shipping a page that goes blank in the browser.
    data = json.dumps(compact(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    # ⚠️ 数据内联在 <script type="application/json"> 里，必须躲开 HTML 的脚本数据语法。
    #    只替换 "</" 是**不够的**：规范里 "<!--" 之后再出现 "<script"，分词器会切进
    #    script-data-double-escaped 状态，而这两个 token 都不含 "</"。
    #    彻底的办法是把**每一个 "<"** 写成 \u003c —— JSON 规范允许这个转义，
    #    JSON.parse 解回来与原串逐字节相同，而 HTML 分词器再也看不见一个尖括号。
    # ⚠️ Replacing "</" alone is NOT enough: per the HTML script-data grammar, "<!--"
    #    followed by "<script" drives the tokenizer into script-data-double-escaped, and
    #    neither token contains "</". Escaping EVERY "<" as \u003c is airtight — JSON
    #    permits the escape, JSON.parse returns the identical string, and the tokenizer
    #    never sees an angle bracket at all.
    data = data.replace("<", "\\u003c")
    # U+2028 / U+2029 是合法 JSON 字符，但在部分历史解析路径里被当作行终止符。
    # Valid JSON characters that some legacy parse paths treat as line terminators.
    data = data.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    html = html.replace(PLACEHOLDER, data)
    out.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" 不是风格偏好，是**可复现性**：默认值在 Windows 上把每个 \n 翻成 \r\n，
    # 于是同一份 template + 同一份 run.json，在 Windows 和 WSL 下产出的字节数差
    # 「行数」那么多（实测 1221 行 → 1221 字节）。index.html 是**提交进仓库的生成物**，
    # 而「重新构建一遍、和仓库里的比对」是它唯一的验证手段 —— 换台机器就对不上的话，
    # 这个验证手段本身就废了。内容相同而字节不同，比内容不同更难看出来。
    # newline="\n" is reproducibility, not style: the default translates every \n to \r\n on
    # Windows, so one template + one run.json yields byte counts differing by exactly the line
    # count across platforms. index.html is a GENERATED FILE THAT IS COMMITTED, and rebuild-and-
    # compare is the only way to verify it; a build that differs per host destroys that check.
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


# payload 里的键 → constants.py 里的名字。加一块静态事实，只需在这里加一行；
# 提前返回的条件和填充循环都从这张表推出，不会漏掉新键。
# payload key -> name in constants.py. One line adds a block; both the early return and the
# fill loop derive from this table, so a new key cannot be forgotten in one of them.
BACKFILL_KEYS: dict[str, str] = {
    "service": "NIM",
    "param_sources": "PARAM_SOURCES",
    "official_local_run": "OFFICIAL_LOCAL_RUN",
}


def backfill_service_facts(payload: dict[str, Any]) -> bool:
    """把 constants.py 的官方服务事实补进旧 payload，返回是否补上了 / back-fill; did it fill?

    ``meta.service`` / ``meta.param_sources`` 是后来才加到 ``run_demo.py`` 的，比它早的
    ``run.json`` 里没有这两块，对应的面板就会空着。这两块是**静态的上游事实**，不是这一次
    运行的测量值 —— 所以构建时从 ``constants.py`` 现取是正确的，不必为了让面板有内容而
    重跑一次 GPU。两块都已存在时原样返回，绝不覆盖运行自己记下的东西。

    Both blocks are static upstream facts, not measurements of this run, so reading them from
    ``constants.py`` at build time is correct and needs no GPU re-run. Never overwrites what a
    run recorded itself.

    ⚠️ 提前返回的条件必须**由 BACKFILL 这张表推出**，不能写死键名 ⚠️
    原来这里写的是 ``"service" in meta and "param_sources" in meta``。加第三块时若不改它，
    那两块都在的 payload（也就是**新跑出来的** run.json）会直接返回，第三块永远补不上 ——
    面板在最新的产物上反而是空的。这正是本仓库刚修掉的那个形状：**用过期产物才成立的逻辑。**
    ⚠️ Derive the early return FROM the table below, never from hard-coded key names: with a
    third block added, a payload that already has the first two -- i.e. a FRESH run.json --
    would return early and never receive it, leaving the panel empty on the newest artifact.
    """
    meta = payload.get("meta")
    if not isinstance(meta, dict) or all(key in meta for key in BACKFILL_KEYS):
        return False
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        from rfd4lab import constants as K
    except ImportError:
        # 本脚本只依赖标准库是**刻意**的：拿不到 rfd4lab 也必须还能重建页面。补不上就让
        # 面板按「缺数据」渲染，而不是让整个构建失败 —— 页面的其余部分与此无关。
        # Staying stdlib-only is deliberate: a missing rfd4lab must not break the rebuild.
        return False
    for key, attr in BACKFILL_KEYS.items():
        value = getattr(K, attr, None)
        if value is not None:
            meta.setdefault(key, value)
    return True


def main(argv: list[str] | None = None) -> int:
    """命令行入口 / CLI entry point."""
    p = argparse.ArgumentParser(
        prog="build_viz.py",
        description="把一次从头设计运行渲染成自包含 HTML / render a design run into one HTML file",
    )
    p.add_argument(
        "--run",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "run.json",
        help="run payload JSON（由 run_demo.py 产出）/ the payload from run_demo.py",
    )
    p.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="输出 HTML 路径 / output HTML path"
    )
    p.add_argument(
        "--template", type=Path, default=DEFAULT_TEMPLATE, help="模板路径 / template path"
    )
    args = p.parse_args(argv)

    if not args.run.is_file():
        print(f"找不到 run payload / run payload not found: {args.run}", file=sys.stderr)
        print("先跑 / run first:  python run_demo.py", file=sys.stderr)
        return 2

    payload = json.loads(args.run.read_text(encoding="utf-8"))
    if backfill_service_facts(payload):
        print("已从 constants.py 补上官方服务事实 / back-filled the hosted-service facts")
    out = build(payload, out=args.out, template=args.template)
    size_mb = out.stat().st_size / 1e6
    print(f"已写出 / wrote {out}  ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
