"""
rfd4lab.spec — 条件规格生成器 / YAML condition-spec builder
====================================================================================

RFD4-Proteina 的输入要么是一份「带注释的 CIF」，要么是一份 YAML/JSON condition spec。
后者好写得多，所以上游 ``rfd4_laptop.py`` 带了三个模板：monomer / motif / binder。
本模块把这三个模板和它们共用的 ``sel()`` 选择器语法原样移植过来。

Inputs are either an annotated CIF or a YAML/JSON condition spec. The latter is far easier
to author, so upstream ``rfd4_laptop.py`` ships three templates — monomer / motif / binder.
This module is a faithful port of those templates and of the ``sel()`` selector grammar
they share.

★ 本模块存在的唯一理由 ★
``sel()`` 的 4 段字段顺序是整个上游工具箱里最危险的东西：把残基编号写进第 2 段
(res_name) 会匹配到**零个原子**，而且**不会报错**——模型照跑，条件静默失效，设计全错。
所以所有选择器字符串都只在这里构造：语法只有这一处可以改，也只有这一处需要测。

★ The one reason this module exists ★
The 4-field order of ``sel()`` is the most dangerous thing in the upstream toolbox: a
residue id in field 2 (res_name) matches ZERO atoms and fails SILENTLY — the model still
runs, the condition quietly does nothing, and every design is wrong. Every selector string
is therefore built here, in the one place that can be changed and tested.

第二个雷：空的 ``C_HOT:`` 块。``C_HOT:`` + ``true:`` 下面只有注释，等价于 ``true`` 的值是
null，整份 YAML 解析失败。所以没有热点时发的是**整块注释掉**的 :data:`HOTSPOT_HINT`。
The second landmine: an empty ``C_HOT:`` block. ``C_HOT:`` + ``true:`` with nothing but
comments underneath makes ``true``'s value null and the whole file fails to parse — hence
the fully commented-out :data:`HOTSPOT_HINT` when there are no hotspots.

只用标准库：``import rfd4lab.spec`` 不需要 PyYAML。PyYAML 只在测试里出现，用来证明
每一个模板变体都能被 ``yaml.safe_load`` 解析。
Stdlib only: importing this module does not need PyYAML. PyYAML appears only in the tests,
where it proves that every emitted variant parses with ``yaml.safe_load``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from .console import info, ok, warn

__all__ = [
    "HOTSPOT_BLOCK",
    "HOTSPOT_HINT",
    "SEL_FIELDS",
    "SPEC_HEADER",
    "SPEC_KINDS",
    "SPEC_TEMPLATES",
    "build_spec",
    "sel_backbone",
    "sel_chain",
    "sel_residues",
    "write_spec",
    "yaml_scalar",
]


# ==============================================================================================
# 1. 选择器 / selectors
#
# sel() 的字段顺序是 4 段，用 / 分隔：
#       chain / res_name / res_id / atom_name
#         A   /    *     /  17-31 /     CA
# 第 2 段是**残基名**（ALA/GLY/…），第 3 段才是**残基编号**。把编号写进第 2 段
# （`sel('A/17-31')`）是一个极容易犯、而且**不报错**的错误：选择器匹配不到任何原子，
# 条件静默失效，rfd4-generate 照常跑完，你拿到的是一堆无条件设计。
#
# sel() takes four slash-separated fields: chain / res_name / res_id / atom_name.
# Field 2 is the residue NAME (ALA/GLY/…); field 3 is the residue ID. Putting an id in
# field 2 (`sel('A/17-31')`) matches ZERO atoms and fails SILENTLY — generation still
# succeeds and you get unconditioned designs.
# ==============================================================================================

#: sel() 的四个字段，顺序即语义 / the four sel() fields; the order IS the semantics.
#: 核实来源：上游 rfd4_laptop.py 选择器小节的注释 / verified against the upstream selector
#: section's own comment block.
SEL_FIELDS: Final[tuple[str, ...]] = ("chain", "res_name", "res_id", "atom_name")

#: 本模块支持的三种模板 / the three templates this module emits.
SPEC_KINDS: Final[tuple[str, ...]] = ("monomer", "motif", "binder")


def sel_chain(chain: str) -> str:
    """整条链 / an entire chain -> ``sel('A')``. 纯函数 / pure."""
    return f"sel('{chain}')"


def sel_backbone(chain: str) -> str:
    """一条链的主链原子 / backbone N,CA,C,O of a chain -> ``sel('A/*/*/[N,CA,C,O]')``. 纯函数."""
    # 原子名在第 4 段，所以第 2、3 段都必须显式通配。少写一个 `*` 就把原子名列表挤进了
    # res_id，匹配到零个原子——和写错字段是同一类静默失败。
    # Atom names live in field 4, so fields 2 and 3 must both be wildcarded explicitly. One
    # missing `*` slides the atom list into res_id and matches zero atoms — the same silent
    # failure as using the wrong field.
    return f"sel('{chain}/*/*/[N,CA,C,O]')"


def sel_residues(chain: str, res_ids: str) -> str:
    """链上的指定残基 / specific residues -> ``sel('A/*/[17-31]')``；范围与列表自动补方括号."""
    # res_ids 走第 3 段（res_id），第 2 段（res_name）用 * 通配。
    # **范围和列表必须加方括号**：`[17-31]`、`[56, 115, 123]`；单个残基号可以裸写。
    # 不加方括号的 `17-31` 不是范围，会解析失败——所以这里自动补上，不指望调用方记得。
    # res_ids goes in field 3 (res_id); field 2 (res_name) is wildcarded. Ranges and lists
    # MUST be bracketed — `[17-31]`, `[56, 115, 123]`; a single bare id is fine. An
    # unbracketed `17-31` is not a range and fails, so we bracket it here rather than trust
    # the caller to remember.
    spec = res_ids.strip()
    if not spec.startswith("[") and ("-" in spec or "," in spec):
        spec = f"[{spec}]"
    return f"sel('{chain}/*/{spec}')"


# ==============================================================================================
# 2. YAML 标量渲染 / YAML scalar rendering
# ==============================================================================================

#: 可以安全地裸写成 YAML plain scalar 的字符集 / characters safe in a bare YAML plain scalar.
_PLAIN_SAFE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_./][A-Za-z0-9_./-]*\Z")


def _yaml_scalar(value: str) -> str:
    """把一个路径渲染成安全的 YAML 标量 / render a path as a YAML-safe scalar. 纯函数 / pure."""
    # ⚠️ 重构 / RECONSTRUCTION: 上游是 Linux-only 的，模板里直接裸写 `input: {input}`，
    #    因为 POSIX 路径天然是合法的 plain scalar。本复现必须在 Windows 上跑，而
    #    `C:\\coding\\t.cif` 或带空格的路径裸写进 YAML 不保证能解析。这里加了一层最小的
    #    标量渲染：POSIX 风格的路径原样输出（与上游逐字节一致），其余加单引号。
    #    This helper is NOT upstream: upstream is Linux-only and writes the path bare, which
    #    is always a valid plain scalar for POSIX paths. This port must run on Windows, where
    #    `C:\\coding\\t.cif` is not guaranteed to parse. POSIX-shaped paths pass through
    #    byte-identically to upstream; anything else gets quoted.
    if _PLAIN_SAFE.match(value):
        return value
    # 单引号而不是双引号：YAML 的双引号风格有反斜杠转义，`C:\\Users` 里的 `\\U` 会被当成
    # Unicode 转义而报错；单引号风格完全没有转义，只需要把 ' 写成 ''。
    # Single, not double quotes: YAML's double-quoted style has backslash escapes, so `\\U`
    # in `C:\\Users` is read as a Unicode escape and errors. The single-quoted style has no
    # escapes at all and only needs ' doubled.
    return "'" + value.replace("'", "''") + "'"


#: 公开别名：dataset.py 也要渲染 YAML 标量，跨模块引用私有名是个坏味道。
#: Public alias: dataset.py renders YAML scalars too, and reaching for a private
#: name across modules is a smell.
yaml_scalar = _yaml_scalar


# ==============================================================================================
# 3. 模板 / templates
#
# 三个模板都是上游 SPEC_TEMPLATES 的逐字移植，连注释一起搬过来——这些注释就是文档，
# 用户打开生成出来的 YAML 时读到的就是它们。
# All three are a verbatim port of the upstream SPEC_TEMPLATES, comments included: those
# comments ARE the documentation the user reads when they open the generated YAML.
# ==============================================================================================

SPEC_TEMPLATES: Final[dict[str, str]] = {
    "monomer": """\
# 无条件单体设计 / unconditional monomer design
# 最省显存的入口：没有目标结构，纯粹按长度生成一个新蛋白。
# The cheapest entry point: no target, just generate a protein of a given length.
monomer:
  # contig 只写一个长度范围 = 让模型自己采样长度
  # A single length range means the model samples the length itself.
  contig: "{contig}"
""",
    "motif": """\
# Motif scaffolding —— 固定一段已知功能基序，让模型长出支架
# Keep a known functional motif fixed; let the model grow a scaffold around it.
motif_scaffold:
  input: {input}
  # contig 语法 / contig syntax:
  #   20-40      → 采样 20~40 个全新残基 / sample 20-40 de novo residues
  #   A17-31     → 保留链 A 的 17~31 号残基 / keep chain A residues 17-31
  #   /0         → 链断开 / chain break
  contig: "{contig}"
  conditions:
    # C_CRD: 以这些原子的坐标为条件 / condition on these atoms' coordinates
    C_CRD:
      true:
        - select: "{motif_select}"
    # C_SEQ: 同时固定这段的序列 / also fix the sequence there
    C_SEQ:
      true:
        - select: "{motif_select}"
""",
    "binder": """\
# Binder 设计 —— 针对一个目标链设计结合体
# Binder design against a target chain.
binder:
  input: {input}
  # 第一段是要设计的 binder 长度范围，/0 之后是保留的目标链
  # First segment = binder length range to design; after /0 = the target chain.
  contig: "{contig}"{todo}
  conditions:
    # 目标链的主链坐标作为条件（保持目标结构不变）
    # Condition on the target backbone so the target stays put.
    C_CRD:
      true:
        - select: "{target_select}"
    # 目标链的序列也固定
    # Fix the target sequence too.
    C_SEQ:
      true:
        - select: "{target_chain_select}"
{hotspot_block}""",
}

#: C_HOT 片段 —— **只有真的有热点时才发出**。
#: 发一个 ``C_HOT:`` / ``true:`` 而下面只有注释，等价于 true 的值是 null，解析会失败。
#: Emitted ONLY when hotspots actually exist: ``C_HOT:`` + ``true:`` with nothing but
#: comments under it makes true's value null and fails to parse.
HOTSPOT_BLOCK: Final[str] = """\
    # C_HOT: 热点残基 —— 告诉模型「往目标的这几个残基上贴」
    # Hotspots: tell the model where on the target to bind.
    C_HOT:
      true:
{hotspot_lines}
"""

#: 没有热点时发这个：**整块注释掉**，是合法 YAML。
#: When there are no hotspots: a fully commented-out block, which is valid YAML.
HOTSPOT_HINT: Final[str] = """\
    # 想加热点残基就取消下面的注释并填上编号。
    # 注意：不能留一个空的 C_HOT 块，那会解析失败。
    # Uncomment and fill in residue ids to add hotspots.
    # Never leave an empty C_HOT block — it fails to parse.
    # C_HOT:
    #   true:
    #     - select: "{example}"
"""

#: 每份 spec 的抬头 / the header prepended to every emitted spec.
#: 保留上游那条「以你装的那个版本为准」的告警：条件名和选择器语义会随版本变。
#: Keeps the upstream "verify against YOUR installed version" warning — condition names and
#: selector semantics move between releases.
SPEC_HEADER: Final[str] = (
    "# 由 rfd4lab 生成 / generated by rfd4lab spec\n"
    "# 文档 / docs: https://rfd4-proteina.org/latest/how-to/input_prep/yaml-json.html\n"
    "#\n"
    "# ⚠️ 选择器与条件名的精确语义请以你装的那个版本的文档为准。\n"
    "#    本模板按公开文档编写，若 override 报错，先跑:\n"
    "#      rfd4-generate --cfg job\n"
    "#    查看你本地解析出来的真实配置。\n"
    "# ⚠️ Verify selector/condition semantics against YOUR installed version.\n"
    "#    If an override errors, run `rfd4-generate --cfg job` to dump the\n"
    "#    config your install actually resolves.\n"
    "\n"
)


# ==============================================================================================
# 4. 组装 / assembly
# ==============================================================================================


def build_spec(
    kind: str,
    *,
    length: int = 100,
    contig: str | None = None,
    input_path: str | None = None,
    chain: str = "A",
    motif_range: str = "17-31",
    target_range: str | None = None,
    hotspots: str | None = None,
) -> str:
    """生成完整 YAML spec 文本 / full YAML spec text; binder 缺 target_range 时打印告警 (stdout)."""
    # 用户输入错误一律 SystemExit：这是工具箱层的约定（parse_extra 也一样），
    # 让 cli.py 不必为每个子命令写一遍 try/except。
    # User-input errors raise SystemExit throughout the toolbox layer (parse_extra does the
    # same), so cli.py does not need a try/except per subcommand.
    if kind == "monomer":
        contig = contig or f"{length}-{length}"
        return SPEC_HEADER + SPEC_TEMPLATES["monomer"].format(contig=contig)

    if kind == "motif":
        if not input_path:
            raise SystemExit("motif 模式需要 --input <结构文件> / motif needs --input <structure>")
        contig = contig or f"20-40, {chain}{motif_range}, 20-40"
        body = SPEC_TEMPLATES["motif"].format(
            input=_yaml_scalar(input_path),
            contig=contig,
            motif_select=sel_residues(chain, motif_range),
        )
        return SPEC_HEADER + body

    if kind == "binder":
        if not input_path:
            raise SystemExit("binder 模式需要 --input <目标结构> / binder needs --input <target>")
        # contig 里的目标段必须是真实的残基范围（如 A17-131），不能写通配符。
        # 没给就放一个**显眼的占位**并告警，而不是悄悄生成一个错误的设计——这类错误
        # 不会报错，只会浪费一轮 GPU 时间和一轮湿实验。
        # The target segment must be a real residue range (e.g. A17-131); a wildcard is not
        # valid. With none given we emit a LOUD placeholder and warn, rather than silently
        # producing a wrong design — that failure costs a GPU run and a wet-lab round.
        placeholder = target_range is None
        if placeholder:
            target_range = "17-131"
            warn("未指定 target_range，已填入占位值 17-131，请改成目标链的真实残基范围。")
            warn(
                "No target_range given; placeholder 17-131 inserted — replace it "
                "with your target's real residue range."
            )
        contig = contig or f"{length}-{length}, /0, {chain}{target_range}"

        # 热点块：有热点才发完整的 C_HOT，否则整块注释掉。空的 C_HOT 块会让 YAML 解析失败。
        # Full C_HOT only when hotspots exist, otherwise a commented-out block: an empty
        # C_HOT makes the file unparseable.
        ids = [h.strip() for h in (hotspots or "").split(",") if h.strip()]
        if ids:
            # 多个热点写成一个带列表的选择器，和官方文档的写法一致：sel('A/*/[45, 46, 82]')
            # One selector with a bracketed id list, as the docs show.
            hotspot_block = HOTSPOT_BLOCK.format(
                hotspot_lines=f'        - select: "{sel_residues(chain, ", ".join(ids))}"'
            )
        else:
            hotspot_block = HOTSPOT_HINT.format(example=sel_residues(chain, "56, 115, 123"))

        # 占位值的尾注释必须留在 contig 那一行上：用户第一眼看的就是 contig。
        # The placeholder's trailing comment sits on the contig line, which is the first
        # thing a user reads.
        todo = (
            "   # ← ⚠️ 占位值，改成目标链真实残基范围 / PLACEHOLDER, replace" if placeholder else ""
        )
        body = SPEC_TEMPLATES["binder"].format(
            input=_yaml_scalar(input_path),
            contig=contig,
            todo=todo,
            # 只对主链原子设坐标条件，侧链留给模型 / backbone-only coordinate condition
            target_select=sel_backbone(chain),
            target_chain_select=sel_chain(chain),
            hotspot_block=hotspot_block,
        )
        return SPEC_HEADER + body

    raise SystemExit(f"未知类型 / unknown kind: {kind!r}; 可选 / choose from {SPEC_KINDS}")


def write_spec(text: str, out: Path | None) -> int:
    """写盘或打印 / write the spec to ``out``, or print it when ``out`` is None. 返回 0 / returns 0."""
    if out is None:
        print(text)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    # 显式 utf-8：模板里有中文注释、→ 和 ⚠️，Windows 的默认 ANSI 代码页会把它们写坏。
    # Explicit utf-8: the templates carry Chinese comments, → and ⚠️, which the Windows
    # default ANSI code page would mangle on write.
    out.write_text(text, encoding="utf-8")
    ok(f"已写入 / wrote {out}")
    print()
    info(f"下一步 / next: python -m rfd4lab infer --inputs {out} --out runs/demo")
    return 0
