"""
tests.test_diffusers_cli — Diffusers 路径的报告与命令装配 / the Diffusers report and builder
====================================================================================

契约 §5 要求断言三件事：``--lora_alpha`` 必须是 ``2*rank``（官方比例，r=32 → 64.0）；
梯度检查点开关；``split_features`` 的划分**精确且无损**。
外加 :func:`arch_report` 的离线性与它必须喊出来的那几条警告。

Contract §5: ``--lora_alpha`` is ``2*rank`` (the official ratio, r=32 -> 64.0), the
gradient-checkpointing flag, and an exact, lossless ``split_features`` partition — plus
:func:`arch_report` staying offline and still shouting the warnings that matter.

整个文件在没装 diffusers、没有网络、没有 GPU 的 Windows 上跑 / runs with diffusers absent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from rfd4lab import diffusers_cli
from rfd4lab.constants import (
    DIFFUSERS_LORA_TARGETS,
    HF_DIFFUSERS_REPO,
    NATIVE_LORA_TARGETS,
    OFFICIAL_LORA,
    OFFICIAL_SCRIPT,
    PIPE_REQUIRED_KEYS,
)
from rfd4lab.diffusers_cli import (
    MIXED_PRECISION_CHOICES,
    arch_report,
    build_train_lora_cmd,
    find_official_script,
    split_features,
)

_DIFFUSERS_INSTALLED = importlib.util.find_spec("diffusers") is not None


def _flag(cmd: list[str], flag: str) -> str | None:
    """取 ``--flag value`` 的值；开关型 flag 返回空串，缺席返回 None / read a flag's value."""
    if flag not in cmd:
        return None
    i = cmd.index(flag)
    nxt = cmd[i + 1] if i + 1 < len(cmd) else ""
    return "" if nxt.startswith("--") else nxt


def _script(tmp_path: Path, name: str = OFFICIAL_SCRIPT) -> Path:
    """在 tmp 下造一个 ``examples/rfd4_proteina/<name>`` / lay out a fake diffusers repo."""
    path = tmp_path / "examples" / "rfd4_proteina" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# fake\n", encoding="utf-8")
    return path


# ==============================================================================================
# 1. arch_report —— 纯函数、离线、必须喊出那几条警告 / pure, offline, and loud
# ==============================================================================================


def test_arch_report_is_pure_text_and_deterministic() -> None:
    """只返回文本行，不打印、不联网 / returns lines; prints nothing, fetches nothing."""
    lines = arch_report()
    assert isinstance(lines, list) and lines
    assert all(isinstance(ln, str) for ln in lines)
    assert arch_report() == lines


def test_arch_report_quotes_the_verified_parameter_counts() -> None:
    """§1.1 的恒等式要在报告里看得见 / the §1.1 identity must be visible in the report."""
    text = "\n".join(arch_report())
    assert "435,600,856" in text
    assert "178,448,304" in text and "257,152,552" in text
    # 官方公布的 2,752,512 与 0.63% —— 两个数都必须和官方对得上。
    # The published 2,752,512 and 0.63% must both agree with upstream.
    assert f"{OFFICIAL_LORA['trainable_params']:,}" in text
    assert "0.63%" in text


def test_arch_report_prints_the_upstream_module_paths() -> None:
    """LoRA 目标名测试依赖这几条路径逐字正确 / the LoRA tests depend on these exact paths."""
    text = "\n".join(arch_report())
    for mod in (*DIFFUSERS_LORA_TARGETS, "to_g", "to_bias"):
        assert f"transformer_layers.{{N}}.mhba.mha.{mod}" in text
    # 门控和 pair->head bias 不是 LoRA 目标，报告里要说清楚 / explicitly not targeted.
    assert "[12,384]" in text  # to_bias 的形状 / the to_bias shape


def test_arch_report_warns_that_the_two_target_sets_are_not_interchangeable() -> None:
    """★ 用错名字 PEFT 命中 0 个模块且不报错 ★ 报告必须把两套名字并排喊出来."""
    text = "\n".join(arch_report())
    assert "/".join(NATIVE_LORA_TARGETS) in text
    assert "/".join(DIFFUSERS_LORA_TARGETS) in text


def test_arch_report_states_training_vram_is_unpublished() -> None:
    """官方从未公布训练显存，报告里一个数都不许编 / never state a training VRAM number."""
    text = "\n".join(arch_report())
    assert "1.4" in text and "8.6" in text  # 官方推理数字 / the official inference figures
    assert "No official training VRAM figures exist" in text


def test_arch_report_avoids_the_glyph_cp936_cannot_encode() -> None:
    """告警前缀用 ``!!`` 而不是 U+26A0：中文 Windows 控制台是 cp936，打印它会直接抛异常."""
    text = "\n".join(arch_report())
    assert "⚠" not in text
    assert "!! " in text


# ==============================================================================================
# 2. build_train_lora_cmd —— 官方比例 alpha = 2r / the official alpha ratio
# ==============================================================================================


@pytest.mark.parametrize("rank", [8, 16, 32, 64])
def test_lora_alpha_is_twice_the_rank(rank: int) -> None:
    """★ alpha=2r 是官方比例 ★ 核实来源：官方 adapter 配置 r=32 / lora_alpha=64.0."""
    cmd = build_train_lora_cmd(data=".", script=Path("t.py"), rank=rank, accelerate=False)
    assert _flag(cmd, "--rank") == str(rank)
    assert _flag(cmd, "--lora_alpha") == str(float(rank * 2))


def test_official_rank_reproduces_the_released_alpha() -> None:
    """用官方的 r=32 必须得到官方的 alpha=64.0 / the official rank must give the official alpha."""
    cmd = build_train_lora_cmd(
        data=".", script=Path("t.py"), rank=OFFICIAL_LORA["r"], accelerate=False
    )
    assert float(str(_flag(cmd, "--lora_alpha"))) == OFFICIAL_LORA["lora_alpha"]


def test_gradient_checkpointing_is_on_by_default() -> None:
    """pair bias 挡死了 FlashAttention 系后端，16 GB 上这是最后的省显存手段 / near-mandatory."""
    on = build_train_lora_cmd(data=".", script=Path("t.py"), accelerate=False)
    assert "--gradient_checkpointing" in on
    off = build_train_lora_cmd(
        data=".", script=Path("t.py"), accelerate=False, gradient_checkpointing=False
    )
    assert "--gradient_checkpointing" not in off


def test_laptop_defaults_are_the_16gb_ones() -> None:
    """默认 max_tokens=256（官方 384），worker=0 / the laptop defaults, not upstream's."""
    cmd = build_train_lora_cmd(data=".", script=Path("t.py"), accelerate=False)
    assert _flag(cmd, "--max_tokens") == "256"
    assert _flag(cmd, "--dataloader_num_workers") == "0"
    assert _flag(cmd, "--pretrained_model_name_or_path") == HF_DIFFUSERS_REPO
    assert _flag(cmd, "--mixed_precision") == "bf16"


def test_every_scalar_knob_lands_on_its_flag() -> None:
    """标量旋钮逐个落到自己的 flag 上 / each scalar knob reaches its own flag."""
    cmd = build_train_lora_cmd(
        data=".",
        script=Path("t.py"),
        accelerate=False,
        max_tokens=128,
        lr=1e-4,
        steps=25,
        accum=4,
        recycle_depth=3,
        seed=7,
    )
    assert _flag(cmd, "--max_tokens") == "128"
    assert _flag(cmd, "--learning_rate") == "0.0001"
    assert _flag(cmd, "--max_train_steps") == "25"
    assert _flag(cmd, "--gradient_accumulation_steps") == "4"
    assert _flag(cmd, "--recycle_depth") == "3"
    assert _flag(cmd, "--seed") == "7"


def test_local_data_wins_over_a_hub_dataset(tmp_path: Path) -> None:
    """两个都给时以 data 为准，与上游的分支顺序一致 / `data` wins, matching upstream."""
    cmd = build_train_lora_cmd(
        data=tmp_path,
        dataset="me/ds",
        structure_column="cif",
        script=Path("t.py"),
        accelerate=False,
    )
    assert "--dataset_name" not in cmd and "--structure_column" not in cmd
    assert Path(str(_flag(cmd, "--instance_data_dir"))).is_absolute()


def test_hub_dataset_carries_its_structure_column() -> None:
    """只给 dataset 时才发 --dataset_name，structure_column 可选 / the Hub path."""
    cmd = build_train_lora_cmd(dataset="me/ds", script=Path("t.py"), accelerate=False)
    assert _flag(cmd, "--dataset_name") == "me/ds"
    assert "--structure_column" not in cmd
    with_col = build_train_lora_cmd(
        dataset="me/ds", structure_column="cif", script=Path("t.py"), accelerate=False
    )
    assert _flag(with_col, "--structure_column") == "cif"


def test_no_data_source_raises() -> None:
    """没有训练数据就不该拼出一条注定失败的命令 / refuse to build a doomed command."""
    with pytest.raises(ValueError, match="data"):
        build_train_lora_cmd(script=Path("t.py"), accelerate=False)


@pytest.mark.parametrize("bad", ["fp8", "BF16", "half"])
def test_unknown_mixed_precision_raises(bad: str) -> None:
    """只接受上游 argparse 的三个取值 / only the three choices upstream's argparse allows."""
    assert MIXED_PRECISION_CHOICES == ("no", "fp16", "bf16")
    with pytest.raises(ValueError, match="mixed_precision"):
        build_train_lora_cmd(data=".", script=Path("t.py"), accelerate=False, mixed_precision=bad)


def test_mixed_precision_none_omits_the_flag() -> None:
    """None 表示「不发这个 flag」，由脚本自己的默认值决定 / None omits the flag entirely."""
    cmd = build_train_lora_cmd(
        data=".", script=Path("t.py"), accelerate=False, mixed_precision=None
    )
    assert "--mixed_precision" not in cmd


def test_launcher_switches_between_accelerate_and_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """accelerate 不在 PATH 上就退回 python，是降级不是报错 / degrade, never fail."""
    monkeypatch.setattr(diffusers_cli, "accelerate_available", lambda: True)
    cmd = build_train_lora_cmd(data=".", script=Path("t.py"))
    assert cmd[:2] == ["accelerate", "launch"] and cmd[2] == "t.py"
    # 显式关掉 accelerate 时，即便 PATH 上有也要用 python / an explicit False still wins.
    assert (
        build_train_lora_cmd(data=".", script=Path("t.py"), accelerate=False)[0] == sys.executable
    )
    monkeypatch.setattr(diffusers_cli, "accelerate_available", lambda: False)
    assert build_train_lora_cmd(data=".", script=Path("t.py"))[0] == sys.executable


def test_extra_and_validation_cif_go_last() -> None:
    """透传放最后：官方脚本的参数以它自己的 --help 为准 / passthrough wins, so it goes last."""
    cmd = build_train_lora_cmd(
        data=".",
        script=Path("t.py"),
        accelerate=False,
        validation_cif="v.cif",
        extra=["--lr_scheduler", "cosine"],
    )
    assert _flag(cmd, "--validation_cif") == "v.cif"
    assert cmd[-2:] == ["--lr_scheduler", "cosine"]


# ==============================================================================================
# 3. find_official_script —— hint / cwd / 已装 diffusers 三条路 / the three lookup paths
# ==============================================================================================


def test_find_script_accepts_file_dir_or_repo_root_as_hint(tmp_path: Path) -> None:
    """hint 可以是脚本、它所在目录或仓库根 —— 用户不该背路径 / all three forms work."""
    script = _script(tmp_path)
    for hint in (script, script.parent, tmp_path):
        found = find_official_script(str(hint), cwd=tmp_path)
        assert found is not None and found == script.resolve()


def test_find_script_searches_the_given_cwd(tmp_path: Path) -> None:
    """没有 hint 时从 cwd 下的 examples/rfd4_proteina 找 / cwd is searched without a hint."""
    script = _script(tmp_path)
    assert find_official_script(None, cwd=tmp_path) == script.resolve()
    # 克隆进 ./diffusers/ 的情形也要认 / a repo cloned into ./diffusers/ is found too.
    nested = _script(tmp_path / "wrap" / "diffusers")
    assert find_official_script(None, cwd=tmp_path / "wrap") == nested.resolve()


def test_find_script_rejects_a_neighbouring_train_script(tmp_path: Path) -> None:
    """名字也要对：指到隔壁的 train_*.py 比找不到更难查 / the filename must match exactly."""
    other = _script(tmp_path, name="train_dreambooth_lora.py")
    assert find_official_script(str(other), cwd=tmp_path) is None


@pytest.mark.skipif(
    _DIFFUSERS_INSTALLED, reason="装了 diffusers 时可能真找到脚本 / may really find it"
)
def test_find_script_returns_none_when_absent(tmp_path: Path) -> None:
    """找不到就返回 None，由调用方打印 clone 提示 / None; the caller prints the hint."""
    assert find_official_script(None, cwd=tmp_path) is None
    assert find_official_script(str(tmp_path / "nope"), cwd=tmp_path) is None


# ==============================================================================================
# 4. split_features —— 划分必须精确且无损 / an exact, lossless partition
# ==============================================================================================


def test_split_features_partition_is_exact_and_lossless() -> None:
    """不在 PIPE_REQUIRED_KEYS 里的特征必须走 conditioning，直传会被 pipeline 拒绝."""
    features: dict[str, Any] = {k: object() for k in PIPE_REQUIRED_KEYS}
    features["secondary_structure"] = [1, 2, 3]
    features["fold_class"] = "alpha"

    required, cond = split_features(features)

    assert set(required) == set(PIPE_REQUIRED_KEYS)
    assert set(cond) == {"secondary_structure", "fold_class"}
    # 无损：两半的并集就是输入，且没有交集 / lossless: union == input, intersection empty.
    assert set(required) | set(cond) == set(features)
    assert not set(required) & set(cond)
    # 值是原对象本身，没有拷贝 / values pass through by identity, never copied.
    for key, value in features.items():
        assert (required.get(key) if key in required else cond[key]) is value


def test_split_features_tolerates_missing_required_keys() -> None:
    """缺键不抛 KeyError：只划分收到的东西 / absent required keys are simply absent."""
    required, cond = split_features({"padding_mask": 1, "fold_class": "beta"})
    assert required == {"padding_mask": 1}
    assert cond == {"fold_class": "beta"}
    assert split_features({}) == ({}, {})


def test_split_features_keeps_the_upstream_key_order() -> None:
    """直传 kwargs 按 PIPE_REQUIRED_KEYS 的顺序出，便于和官方 Quickstart 对读."""
    shuffled = {k: i for i, k in enumerate(reversed(PIPE_REQUIRED_KEYS))}
    required, _ = split_features(shuffled)
    assert tuple(required) == PIPE_REQUIRED_KEYS
