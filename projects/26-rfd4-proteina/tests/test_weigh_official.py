# -*- coding: utf-8 -*-
"""test_weigh_official.py —— 称重脚本的逻辑，以及它那份入库的输出
================================================================================

本仓库把 ``435,622,465`` 当「转录的上游事实」用了很久，因为读取发生在仓库之外。
``constants.py`` 自己给出了唯一的出路：

    要让它可复现，需要提交一个读 safetensors 头部的脚本、并把它的输出入库。

脚本是 ``scripts/weigh_official.py``，输出是 ``outputs/official_435m/weights_census.json``。
这个文件钉住两头：

**一、逻辑**（不联网）：``count_params`` 怎么数、``__metadata__`` 有没有被排除、
前缀拆分对不对、畸形头部会不会**抛错而不是算错**。

**二、那份入库的普查**（不联网）：它必须和 ``constants.py`` 的 PARAM_SOURCES 逐项一致，
必须钉着 ``HF_MODEL_REVISION`` 那个 commit，并且差值必须整个落在 autoencoder 上。

⚠️ 这里**不联网** ⚠️ 联网断言会让测试随上游改动、网络状况、门禁状态变红，那是
「在正确状态下变红」的又一种形状。要重新称重就显式跑脚本：

    python scripts/weigh_official.py --write

Offline by design: the committed census is the evidence, the script is how it is renewed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import weigh_official as W

from rfd4lab import constants as K

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CENSUS_PATH = PROJECT_ROOT / "outputs" / "official_435m" / "weights_census.json"
CENSUS: dict[str, Any] = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))


def _header(**shapes: list[int]) -> dict[str, Any]:
    """造一个最小的 safetensors 头部 / a minimal synthetic header."""
    return {
        name: {"dtype": "F32", "shape": s, "data_offsets": [0, 0]} for name, s in shapes.items()
    }


# ── 逻辑 / the counting logic ───────────────────────────────────────────────


def test_count_params_multiplies_the_shape() -> None:
    """参数量来自 shape 的乘积，和 dtype 无关 —— 数的是个数，不是比特。"""
    total, tensors = W.count_params(_header(a=[2, 3], b=[4]))
    assert (total, tensors) == (10, 2)


def test_count_params_ignores_the_metadata_key() -> None:
    """``__metadata__`` 是 safetensors 的保留键，值是字符串字典，不是张量。

    把它当张量会让每份权重都多算一点，而且**悄悄地**多算 —— 正是这个仓库一整天
    都在拆的那种不报错的错。
    """
    header = _header(a=[5])
    header["__metadata__"] = {"format": "pt", "note": "not a tensor"}
    assert W.count_params(header) == (5, 1)


def test_count_params_respects_the_prefix() -> None:
    """按张量名前缀拆分 —— 原生 checkpoint 一个文件装两个模型，靠这个分开。"""
    header = _header(**{"nn.w": [3, 3], "nn.b": [3], "autoencoder.w": [10]})
    assert W.count_params(header, "nn.") == (12, 2)
    assert W.count_params(header, "autoencoder.") == (10, 1)
    assert W.count_params(header)[0] == 22


def test_count_params_refuses_an_entry_without_a_shape() -> None:
    """头部里出现没有 shape 的条目要**抛错**，不能当成 0 个参数跳过。"""
    with pytest.raises(W.WeighError, match="shape"):
        W.count_params({"a": {"dtype": "F32"}})


def test_count_params_refuses_a_prefix_that_matches_nothing() -> None:
    """★ 前缀打错必须炸 ★ 否则「这个部件 0 个参数」会被当成一次合法的测量。

    拆分前缀写错一个字母，就会得到一个安静的 0，然后总数对不上 —— 而脚本里那道
    「部件合计必须等于文件合计」的检查正依赖这里先抛错。
    """
    with pytest.raises(W.WeighError, match=r"前缀|prefix"):
        W.count_params(_header(a=[5]), "nope.")


# ── 入库的那份普查 / the committed census ───────────────────────────────────


def test_the_census_reconciles_with_the_constants() -> None:
    """★ 这条就是「不再是抄来的」那句话本身 ★ 普查的每个数都要对上 constants.py。"""
    problems = W.reconcile(CENSUS)
    assert not problems, "入库的普查与 constants.py 对不上 / census disagrees:\n  " + "\n  ".join(
        problems
    )


def test_the_census_pins_the_revision_the_constants_name() -> None:
    """普查必须是在 constants.py 钉的那个 commit 上做的，不是在飘的 main 上。"""
    native = CENSUS["artifacts"]["official_checkpoint"]
    assert native["revision_sha"] == K.HF_MODEL_REVISION, (
        f"普查用的是 {native['revision_sha']}，constants.py 钉的是 {K.HF_MODEL_REVISION}"
    )
    assert native["repo"] == K.HF_MODEL_REPO


def test_the_diffusers_revision_is_resolved_to_a_commit() -> None:
    """Diffusers 那一侧请求的是 ``main``，但记下来的必须是具体 commit。

    否则这份普查就不可复查：别人按 ``main`` 重跑可能拿到完全不同的权重。
    """
    port = CENSUS["artifacts"]["diffusers_port"]
    assert port["revision_requested"] == "main"
    assert len(port["revision_sha"]) == 40 and port["revision_sha"] != "main", (
        "main 没有被解析成 commit sha / the mutable ref was not resolved"
    )


def test_the_whole_gap_sits_in_the_autoencoder() -> None:
    """21,609 的差值整个落在 autoencoder 上，两边 denoiser 的参数量完全相同。

    这句话此前只是文档里的断言；现在它是 ``gap_report`` 从两份头部里减出来的。
    """
    gap = W.gap_report(CENSUS)
    assert gap["total"] == 21_609, f"总差应是 21,609，普查给出 {gap['total']:,}"
    assert gap["per_component"]["transformer"] == 0, (
        f"两边 denoiser 参数量应当相同，差 {gap['per_component']['transformer']:,}"
    )
    assert gap["per_component"]["autoencoder"] == 21_609


def test_the_census_carries_evidence_the_constants_do_not() -> None:
    """★ 证明这份普查是量出来的，不是从 constants.py 抄过去的 ★

    张量条数在 ``constants.py`` 里根本不存在，只有真读过头部才会有；而且两份产物的
    transformer **参数量相同（178,448,304）却分成不同数量的张量**（558 vs 614）——
    一个照抄常数表的文件写不出这个。
    Tensor counts exist nowhere in constants.py, and the two artifacts decompose the same
    parameter count into different numbers of tensors. A copy could not produce that.
    """
    native = CENSUS["artifacts"]["official_checkpoint"]["components"]
    port = CENSUS["artifacts"]["diffusers_port"]["components"]
    assert native["transformer"]["params"] == port["transformer"]["params"]
    assert native["transformer"]["tensors"] != port["transformer"]["tensors"], (
        "两份产物的张量分解居然相同 —— 这份普查可能不是真量出来的 / suspiciously identical"
    )
    for comp in (native, port):
        for part in comp.values():
            assert part["tensors"] > 0


def test_the_census_read_only_headers_never_the_weights() -> None:
    """脚本的卖点是「不下载权重」，所以读取量必须远小于权重本身（4.7 GB）。"""
    read = sum(a["header_bytes_read"] for a in CENSUS["artifacts"].values())
    assert 0 < read < 10 * 1024 * 1024, f"读了 {read:,} B，不像只读了头部 / not header-sized"
