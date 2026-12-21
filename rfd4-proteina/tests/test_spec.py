"""
tests.test_spec — 选择器语法与三份 YAML 模板 / selector grammar and the three templates
====================================================================================

契约 §5 对本模块的要求：三个模板的**每一个变体**都必须能被 ``yaml.safe_load`` 解析；
范围/列表自动补方括号；没有热点时发的是整块注释（不是空的 ``C_HOT:``）；binder 缺
``target_range`` 时插入显眼占位并告警。

Contract §5: every emitted variant of all three templates must ``yaml.safe_load`` cleanly;
ranges/lists auto-bracket; the no-hotspot path emits a fully commented block (never an empty
``C_HOT:``); a binder without ``target_range`` inserts the loud placeholder and warns.

★ 为什么这个文件值得写这么细 ★ 上游这些失败**全都不报错**：选择器字段写错只是匹配到
零个原子，模型照跑，设计全废。断言就是这里唯一的报警器。
★ Why this file is this detailed ★ every upstream failure here is SILENT: a mis-fielded
selector matches zero atoms, generation still succeeds, and every design is wrong. These
assertions are the only alarm.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from rfd4lab.spec import (
    HOTSPOT_HINT,
    SEL_FIELDS,
    SPEC_HEADER,
    SPEC_KINDS,
    build_spec,
    sel_backbone,
    sel_chain,
    sel_residues,
    write_spec,
)

# ==============================================================================================
# 1. 选择器 / selectors
# ==============================================================================================


def test_sel_fields_order_is_the_contract() -> None:
    """字段顺序即语义 / the field order IS the semantics; 改了它上游所有选择器全部失效."""
    assert SEL_FIELDS == ("chain", "res_name", "res_id", "atom_name")
    assert SPEC_KINDS == ("monomer", "motif", "binder")


def test_sel_chain_and_backbone_are_exact_strings() -> None:
    """整链与主链选择器逐字符固定 / chain and backbone selectors are byte-exact."""
    assert sel_chain("A") == "sel('A')"
    # 原子名在第 4 段，所以第 2、3 段都要显式通配；少一个 `*` 就匹配到零个原子。
    # Atom names live in field 4, so fields 2 and 3 must be wildcarded; one missing `*`
    # slides the atom list into res_id and matches nothing.
    assert sel_backbone("B") == "sel('B/*/*/[N,CA,C,O]')"


@pytest.mark.parametrize(
    ("res_ids", "expected"),
    [
        ("17-31", "sel('A/*/[17-31]')"),  # 裸范围自动补括号 / bare range auto-brackets
        ("[17-31]", "sel('A/*/[17-31]')"),  # 已有括号不重复包 / already bracketed, untouched
        ("56, 115, 123", "sel('A/*/[56, 115, 123]')"),  # 列表同样补括号 / lists too
        ("17", "sel('A/*/17')"),  # 单个残基号可以裸写 / a single id stays bare
        ("  17-31  ", "sel('A/*/[17-31]')"),  # 首尾空白先剥掉 / whitespace stripped first
    ],
)
def test_sel_residues_brackets_ranges_and_lists(res_ids: str, expected: str) -> None:
    """范围与列表必须带方括号，裸的 ``17-31`` 不是范围 / unbracketed ``17-31`` is not a range."""
    assert sel_residues("A", res_ids) == expected


def test_sel_residues_never_writes_an_id_into_res_name() -> None:
    """★ 编号必须落在第 3 段 ★ 落到第 2 段(res_name) 会匹配到零个原子且不报错."""
    inner = sel_residues("A", "17-31")[len("sel('") : -len("')")]
    chain, res_name, res_id = inner.split("/")
    assert chain == "A"
    assert res_name == "*"  # 第 2 段是残基**名**，永远不能是编号 / field 2 is the NAME
    assert res_id == "[17-31]"


# ==============================================================================================
# 2. 三个模板都必须能被 yaml.safe_load 解析 / every variant must parse
# ==============================================================================================

#: 覆盖契约 §3.5 列出的全部分支的参数矩阵 / one case per branch named in contract §3.5.
_VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("monomer_default", {"kind": "monomer"}),
    ("monomer_length", {"kind": "monomer", "length": 220}),
    ("monomer_contig", {"kind": "monomer", "contig": "80-120"}),
    ("motif_default", {"kind": "motif", "input_path": "/data/t.cif"}),
    ("motif_custom", {"kind": "motif", "input_path": "/data/t.cif", "motif_range": "56, 115"}),
    ("binder_placeholder", {"kind": "binder", "input_path": "/data/t.cif"}),
    ("binder_target", {"kind": "binder", "input_path": "/data/t.cif", "target_range": "17-131"}),
    (
        "binder_hotspots",
        {
            "kind": "binder",
            "input_path": "/data/t.cif",
            "target_range": "17-131",
            "hotspots": "45, 46, 82",
        },
    ),
    ("binder_windows_path", {"kind": "binder", "input_path": r"C:\coding\my prot.cif"}),
)


@pytest.mark.parametrize(("label", "kwargs"), _VARIANTS, ids=[v[0] for v in _VARIANTS])
def test_every_emitted_variant_is_valid_yaml(label: str, kwargs: dict[str, Any]) -> None:
    """契约 §3.5 的硬性要求：每一个模板变体都能 safe_load 成一个顶层映射 / a mapping."""
    kind = str(kwargs["kind"])
    text = build_spec(kind, **{k: v for k, v in kwargs.items() if k != "kind"})
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict) and len(parsed) == 1, label
    assert text.startswith(SPEC_HEADER), "每份 spec 都要带抬头 / the header is mandatory"


def test_monomer_defaults_to_a_fixed_length_contig() -> None:
    """默认 length=100 展开成 ``100-100`` / the default length becomes a fixed-length contig."""
    parsed = yaml.safe_load(build_spec("monomer"))
    assert parsed["monomer"]["contig"] == "100-100"
    assert yaml.safe_load(build_spec("monomer", length=220))["monomer"]["contig"] == "220-220"
    # 显式 contig 优先于 length / an explicit contig wins over length.
    assert yaml.safe_load(build_spec("monomer", contig="80-120"))["monomer"]["contig"] == "80-120"


def test_motif_conditions_carry_bracketed_selectors() -> None:
    """motif 的 C_CRD / C_SEQ 用同一个加了方括号的残基选择器 / same bracketed selector."""
    parsed = yaml.safe_load(build_spec("motif", input_path="/data/t.cif", motif_range="17-31"))
    body = parsed["motif_scaffold"]
    assert body["input"] == "/data/t.cif"
    assert body["contig"] == "20-40, A17-31, 20-40"
    # YAML 的 `true:` 键解析成 Python 的 True —— 这是上游模板的写法，不是笔误。
    # The `true:` key parses to Python's True; that is upstream's shape, not a typo.
    want = [{"select": "sel('A/*/[17-31]')"}]
    assert body["conditions"]["C_CRD"][True] == want
    assert body["conditions"]["C_SEQ"][True] == want


def test_binder_conditions_are_backbone_crd_plus_whole_chain_seq() -> None:
    """binder 只对主链原子设坐标条件，序列条件给整条目标链 / backbone CRD, whole-chain SEQ."""
    parsed = yaml.safe_load(
        build_spec("binder", input_path="/data/t.cif", target_range="17-131", chain="B")
    )
    cond = parsed["binder"]["conditions"]
    assert cond["C_CRD"][True] == [{"select": "sel('B/*/*/[N,CA,C,O]')"}]
    assert cond["C_SEQ"][True] == [{"select": "sel('B')"}]


# ==============================================================================================
# 3. 两个雷：空 C_HOT 块 与 binder 的占位符 / the two landmines
# ==============================================================================================


def test_no_hotspots_emits_a_commented_block_that_still_parses() -> None:
    """★ 空的 C_HOT 块会让整份 YAML 解析失败 ★ 所以没热点时整块注释掉 / fully commented."""
    text = build_spec("binder", input_path="/data/t.cif", target_range="17-131")
    parsed = yaml.safe_load(text)  # 必须能解析 / must parse at all
    assert "C_HOT" not in parsed["binder"]["conditions"]
    # 提示块在，但每一行都是注释 —— 没有任何一行是生效的 `C_HOT:` 键。
    # The hint is present but every line is a comment: no live `C_HOT:` key anywhere.
    assert "# C_HOT:" in text
    assert not [ln for ln in text.splitlines() if ln.strip().startswith("C_HOT:")]
    # 提示里给的例子本身也要是合法选择器 / the example selector must itself be well-formed.
    assert sel_residues("A", "56, 115, 123") in HOTSPOT_HINT.format(
        example=sel_residues("A", "56, 115, 123")
    )


def test_hotspots_emit_one_bracketed_selector() -> None:
    """多个热点合成一个带列表的选择器 / several hotspots become one bracketed selector."""
    text = build_spec(
        "binder", input_path="/data/t.cif", target_range="17-131", hotspots="45, 46, 82"
    )
    cond = yaml.safe_load(text)["binder"]["conditions"]
    assert cond["C_HOT"][True] == [{"select": "sel('A/*/[45, 46, 82]')"}]


def test_empty_hotspot_string_falls_back_to_the_commented_hint() -> None:
    """只有逗号和空白的热点串等于没给 / a hotspot string of only separators counts as none."""
    text = build_spec("binder", input_path="/data/t.cif", target_range="17-131", hotspots=" , ,")
    assert "C_HOT" not in yaml.safe_load(text)["binder"]["conditions"]


def test_binder_without_target_range_warns_and_marks_the_placeholder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """缺 target_range → 插 17-131 占位 + 行尾 PLACEHOLDER 标记 + 告警 / loud placeholder."""
    text = build_spec("binder", input_path="/data/t.cif")
    out = capsys.readouterr().out
    assert "17-131" in out and "placeholder" in out.lower()
    contig_line = next(ln for ln in text.splitlines() if ln.strip().startswith("contig:"))
    # 标记必须留在 contig 那一行上：用户第一眼看的就是 contig。
    # The marker belongs on the contig line, the first thing a user reads.
    assert "PLACEHOLDER" in contig_line and "←" in contig_line
    assert yaml.safe_load(text)["binder"]["contig"] == "100-100, /0, A17-131"


def test_explicit_target_range_neither_warns_nor_marks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """给了 target_range 就不该有任何占位痕迹 / an explicit range leaves no placeholder."""
    text = build_spec("binder", input_path="/data/t.cif", target_range="20-140")
    assert capsys.readouterr().out == ""
    assert "PLACEHOLDER" not in text
    assert yaml.safe_load(text)["binder"]["contig"] == "100-100, /0, A20-140"


# ==============================================================================================
# 4. 路径标量 / path scalars —— 这层是本移植加的，上游是 Linux-only
# ==============================================================================================


@pytest.mark.parametrize(
    "path",
    [
        "/data/t.cif",  # POSIX：裸写，与上游逐字节一致 / bare, byte-identical to upstream
        r"C:\coding\t.cif",  # Windows：反斜杠必须加引号 / backslashes must be quoted
        r"C:\coding\my prot.cif",  # 带空格 / with a space
        "it's.cif",  # 带单引号，要双写 / an apostrophe must be doubled
    ],
)
def test_input_path_round_trips_through_yaml(path: str) -> None:
    """输入路径解析回来必须与传入**完全一致** / the parsed path must equal the input exactly."""
    parsed = yaml.safe_load(build_spec("motif", input_path=path))
    assert parsed["motif_scaffold"]["input"] == path


def test_posix_path_is_emitted_bare() -> None:
    """POSIX 路径不加引号 —— 与上游模板逐字节一致 / POSIX paths stay bare, as upstream."""
    assert "input: /data/t.cif\n" in build_spec("motif", input_path="/data/t.cif")


# ==============================================================================================
# 5. 错误路径与落盘 / error paths and writing
# ==============================================================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "motif"},  # motif 缺 --input / motif without --input
        {"kind": "binder"},  # binder 缺 --input / binder without --input
        {"kind": "dimer", "input_path": "/data/t.cif"},  # 未知模板 / unknown kind
    ],
)
def test_user_input_errors_raise_systemexit(kwargs: dict[str, Any]) -> None:
    """工具箱层的约定：用户输入错误一律 SystemExit / user errors raise SystemExit."""
    kind = str(kwargs.pop("kind"))
    with pytest.raises(SystemExit):
        build_spec(kind, **kwargs)


def test_write_spec_prints_when_out_is_none(capsys: pytest.CaptureFixture[str]) -> None:
    """out=None 时只打印、不落盘 / with out=None the spec is printed, nothing is written."""
    text = build_spec("monomer", length=64)
    assert write_spec(text, None) == 0
    assert 'contig: "64-64"' in capsys.readouterr().out


def test_write_spec_creates_parents_and_round_trips_utf8(tmp_path: Path) -> None:
    """落盘要建父目录并用 utf-8 —— 模板里有中文和 ⚠️，ANSI 代码页会写坏 / utf-8 is mandatory."""
    out = tmp_path / "nested" / "dir" / "spec.yaml"
    text = build_spec("binder", input_path="/data/t.cif", target_range="17-131")
    assert write_spec(text, out) == 0
    assert out.read_text(encoding="utf-8") == text
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["binder"]["input"] == "/data/t.cif"
