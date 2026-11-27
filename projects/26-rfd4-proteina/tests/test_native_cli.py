"""
tests.test_native_cli — 原生 Hydra 命令构造器 / the native Hydra command builders
====================================================================================

契约 §5 点名要断言的，全是上游用户**最容易弄错而且不会报错**的四件事：

  1. 默认 ``~metrics``；开了 metrics 又没给 tag 就补 ``metrics_tags=[design]``；
  2. ``--adapter`` 强制 ``compile_lengths=null``；
  3. ``--crop`` 调的是 ``COLLATE_TOKEN_DIM``，命令行里**永远不许出现** ``crop_size``；
  4. ``lora_alpha == 2 * lora_r``；外加 ``resume`` 必须把 ``pretrain_ckpt_path`` 删掉。

Contract §5 names exactly the four things upstream users get wrong silently: the metrics
switches, the adapter forcing ``compile_lengths=null``, crop touching the collate token dim
and never ``crop_size``, and ``lora_alpha == 2r`` — plus ``resume`` dropping
``pretrain_ckpt_path``.

构造器是纯函数，所以这整个文件在 Windows + CPU + 没装 rfd4-proteina 的机器上跑得通。
The builders are pure, so this whole file runs on Windows/CPU with rfd4-proteina absent.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rfd4lab.constants import COLLATE_TOKEN_DIM, HF_MODEL_REPO, HF_MODEL_REVISION
from rfd4lab.native_cli import (
    build_export_adapter_script,
    build_generate_cmd,
    build_train_cmd,
    crop_alignment_warning,
    kv_overrides,
    merge_overrides,
    parse_extra,
    pick_checkpoint,
    run,
)


def _ov(cmd: list[str], key: str) -> str | None:
    """取出 ``key=value`` 覆盖项的值，没有则 None / read one Hydra override's value."""
    hits = [a for a in cmd if a.startswith(f"{key}=")]
    assert len(hits) <= 1, f"覆盖项重复 / duplicated override: {key} -> {hits}"
    return hits[0].split("=", 1)[1] if hits else None


# ==============================================================================================
# 1. override 小工具 / override helpers
# ==============================================================================================


def test_kv_overrides_preserves_insertion_order() -> None:
    """顺序即可读性：预设在前、用户覆盖在后 / presets first, user overrides last."""
    assert kv_overrides({"b": "2", "a": "1"}) == ["b=2", "a=1"]
    assert kv_overrides({}) == []


def test_merge_overrides_later_dicts_win() -> None:
    """后面的字典覆盖前面的 / later dicts win, which is how passthroughs beat presets."""
    assert merge_overrides({"a": "1", "b": "2"}, {"b": "3"}) == {"a": "1", "b": "3"}
    assert merge_overrides() == {}


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ("a=b", {"a": "b"}),
        ("a=b=c", {"a": "b=c"}),  # 只在第一个 = 上切 / split on the first = only
        ("  a  =  b  ", {"a": "b"}),  # 两端空白剥掉 / both sides stripped
        (
            "metrics_tags=[design,unconditional_refolding]",
            {"metrics_tags": "[design,unconditional_refolding]"},
        ),
    ],
)
def test_parse_extra_accepts_key_value(item: str, expected: dict[str, str]) -> None:
    """``KEY=VAL`` 透传是整个工具箱的逃生舱 / the escape hatch for un-wrapped overrides."""
    assert parse_extra([item]) == expected


def test_parse_extra_rejects_a_bare_token() -> None:
    """裸 token 必须立刻报错：Hydra 会把它当位置参数**静默吞掉** / a bare token must fail loudly."""
    with pytest.raises(SystemExit):
        parse_extra(["precision"])
    assert parse_extra(None) == {}


# ==============================================================================================
# 2. rfd4-generate —— metrics 的两个开关 / the two metrics switches
# ==============================================================================================


def test_metrics_off_by_default_appends_tilde_metrics() -> None:
    """默认删掉整个 metrics 组：打分要 AF2/OF3 容器，笔记本上没有 / `~metrics` by default."""
    cmd = build_generate_cmd(inputs="in.yaml", out="runs/demo")
    assert "~metrics" in cmd
    assert not any(a.startswith("metrics_tags=") for a in cmd)
    assert cmd[0] == "rfd4-generate"


def test_metrics_on_swaps_tilde_for_the_design_tag() -> None:
    """★ 开 metrics 不补 tag 等于一个指标都不算，而且不报错 ★ 所以必须补 metrics_tags=[design]."""
    cmd = build_generate_cmd(inputs="in.yaml", out="runs/demo", metrics=True)
    assert "~metrics" not in cmd
    assert "metrics_tags=[design]" in cmd


def test_explicit_metrics_tags_are_not_overwritten() -> None:
    """用户自己给了 tag 就不再补 design —— 透传项永远赢 / an explicit tag wins, no duplicate."""
    cmd = build_generate_cmd(
        inputs="in.yaml",
        out="runs/demo",
        metrics=True,
        extra=["metrics_tags=[design,unconditional_refolding]"],
    )
    assert "metrics_tags=[design]" not in cmd
    assert _ov(cmd, "metrics_tags") == "[design,unconditional_refolding]"


def test_metrics_tags_passthrough_without_metrics_still_deletes_the_group() -> None:
    """没开 metrics 时 tag 透传不改变 ``~metrics`` 的发出 / the group is still deleted."""
    cmd = build_generate_cmd(inputs="in.yaml", out="o", extra=["metrics_tags=[design]"])
    assert "~metrics" in cmd


# ==============================================================================================
# 3. rfd4-generate —— adapter 与其余旋钮 / the adapter and the remaining knobs
# ==============================================================================================


def test_adapter_forces_compile_lengths_null_and_an_absolute_path(tmp_path: Path) -> None:
    """★ 官方要求：带 adapter 必须关编译 ★ 编译后的图不走 adapter 的 forward."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    cmd = build_generate_cmd(inputs="in.yaml", out="o", adapter=adapter)
    # 预设里本来就有 compile_lengths=null，这里断言的是「它仍然在、且只有一个」——
    # adapter 分支是第二道保险，任何一天预设改了，这条断言都会抓住。
    # The preset already sets it; this asserts it survives and stays unique, so the
    # adapter branch keeps holding the line if the preset ever changes.
    assert _ov(cmd, "compile_lengths") == "null"
    # Hydra 会 chdir 到 run 目录，相对路径到那时就找不到了 / Hydra chdirs before resolving.
    assert Path(str(_ov(cmd, "adapter_path"))).is_absolute()


def test_generate_passes_through_steps_recycle_and_inverse_folding() -> None:
    """各旋钮落到各自的 override 键上 / each knob lands on its own override key."""
    cmd = build_generate_cmd(
        inputs="in.yaml",
        out="o",
        num=4,
        seed=7,
        steps=30,
        recycle="thinking_high",
        inverse_folding=True,
    )
    assert _ov(cmd, "generation.args.nsteps") == "30"
    # 用户给的 recycle 覆盖预设的 thinking_low，而且只留一条 / overrides the preset, once.
    assert _ov(cmd, "recycle_strategy") == "thinking_high"
    assert _ov(cmd, "generation") == "inverse_folding"
    assert _ov(cmd, "num_replicates") == "4"
    assert _ov(cmd, "seed") == "7"


def test_generate_pins_the_weights_repo_and_revision() -> None:
    """钉死 commit 是复现的前提：上游换一次权重就复现不出同一个结果 / the pin is the point."""
    cmd = build_generate_cmd(inputs="in.yaml", out="o")
    assert _ov(cmd, "hf_ckpt_path") == HF_MODEL_REPO
    assert _ov(cmd, "hf_ckpt_revision") == HF_MODEL_REVISION
    assert _ov(cmd, "inputs") == "in.yaml"
    assert _ov(cmd, "out_dir") == "o"


def test_show_config_is_appended_last() -> None:
    """``--cfg job`` 是排查 override 键名最快的办法，必须在末尾 / last, as Hydra expects."""
    cmd = build_generate_cmd(inputs="in.yaml", out="o", show_config=True, exe="rfd4-gen")
    assert cmd[0] == "rfd4-gen"
    assert cmd[-2:] == ["--cfg", "job"]


# ==============================================================================================
# 4. rfd4-train —— crop / lora / resume
# ==============================================================================================


def test_crop_sets_the_collate_token_dim_and_never_crop_size() -> None:
    """★ 训练显存的头号旋钮 ★ crop_size 是从 I 派生的，单独改它会被 collate 补回去."""
    cmd = build_train_cmd(crop=64)
    assert _ov(cmd, COLLATE_TOKEN_DIM) == "64"
    # 整条命令里一次 crop_size 都不许出现 —— 这是本测试文件最重要的一行。
    # Not one occurrence of crop_size anywhere in the command: the headline assertion.
    assert "crop_size" not in " ".join(cmd)


def test_crop_none_leaves_the_token_dim_alone() -> None:
    """crop=None 表示「不碰这个键」，用配置里的默认 256 / None means: do not touch the key."""
    assert _ov(build_train_cmd(crop=None), COLLATE_TOKEN_DIM) is None


@pytest.mark.parametrize("r", [4, 8, 16, 32])
def test_lora_alpha_is_always_twice_r(r: int) -> None:
    """alpha=2r 把缩放 alpha/r 锁在 2，改秩不用重调学习率；官方 adapter 也是这个比例."""
    cmd = build_train_cmd(lora_r=r)
    assert _ov(cmd, "lora.r") == str(r)
    assert _ov(cmd, "lora.lora_alpha") == str(float(r * 2))
    # 预设里带的 lora.lora_alpha=16.0 必须被这条覆盖掉，不能两条并存。
    # The preset's own lora.lora_alpha must be replaced, never duplicated (checked by _ov).


def test_lora_requires_the_torch_attention_backend() -> None:
    """★ LoRA 的硬性前提 ★ 融合 attention 会绕过 adapter 的 forward，上游会直接抛异常."""
    assert _ov(build_train_cmd(), "nn.attention_type") == "torch"


def test_resume_drops_pretrain_ckpt_path(tmp_path: Path) -> None:
    """两者互斥：一边说「重新加载预训练权重」一边说「接着上次练」/ mutually exclusive."""
    ckpt = tmp_path / "last.ckpt"
    ckpt.write_bytes(b"")
    cmd = build_train_cmd(resume=ckpt)
    assert Path(str(_ov(cmd, "resume_ckpt_path"))).is_absolute()
    assert not any(a.startswith("pretrain_ckpt_path=") for a in cmd)


def test_without_resume_pretrain_ckpt_path_is_null() -> None:
    """官方教程显式设 null：权重从 HF bundle 来 / the tutorial pins it to null."""
    cmd = build_train_cmd()
    assert _ov(cmd, "pretrain_ckpt_path") == "null"
    assert not any(a.startswith("resume_ckpt_path=") for a in cmd)


def test_smoke_adds_the_few_step_preset() -> None:
    """冒烟：几步就停，用来验证数据和配置通不通 / a few steps, to prove the config resolves."""
    cmd = build_train_cmd(smoke=True)
    assert _ov(cmd, "opt.steps_per_epoch") == "3"
    assert _ov(cmd, "opt.max_epochs") == "1"


def test_train_optional_knobs_are_omitted_when_none() -> None:
    """None 一律表示「不发这个键」/ None means "do not emit this key", never "emit 0"."""
    cmd = build_train_cmd(batch_size=None, workers=None, accum=None, crop=None)
    for key in ("dataloaders.batch_size", "dataloaders.num_workers", "opt.accumulate_grad_batches"):
        assert _ov(cmd, key) is None


def test_train_extra_overrides_a_preset() -> None:
    """透传最后合并，用户永远能覆盖预设 / passthroughs merge last so the user always wins."""
    cmd = build_train_cmd(lora_r=8, extra=["lora.r=32", "opt.lr=1e-4"])
    assert _ov(cmd, "lora.r") == "32"
    assert _ov(cmd, "opt.lr") == "1e-4"


def test_train_defaults_and_show_config() -> None:
    """默认实验名、输出目录与 --cfg job / the default experiment, out_dir and config dump."""
    cmd = build_train_cmd(
        experiment="tutorial/finetune_mine", out="runs/x", lr=3e-4, show_config=True
    )
    assert cmd[0] == "rfd4-train"
    assert _ov(cmd, "experiment") == "tutorial/finetune_mine"
    assert _ov(cmd, "out_dir") == "runs/x"
    assert _ov(cmd, "opt.lr") == "0.0003"
    assert cmd[-2:] == ["--cfg", "job"]


# ==============================================================================================
# 5. crop 对齐劝告 / the crop alignment advisory
# ==============================================================================================


@pytest.mark.parametrize("crop", [16, 64, 128, 256])
def test_aligned_crop_has_no_warning(crop: int) -> None:
    """16 对齐就没话说 / nothing to say when the token dim is 16-aligned."""
    assert crop_alignment_warning(crop) is None


@pytest.mark.parametrize(("crop", "lower", "upper"), [(100, "96", "112"), (8, "16", "32")])
def test_unaligned_crop_suggests_both_neighbours(crop: int, lower: str, upper: str) -> None:
    """劝告而非硬性要求：本工具箱默认关掉了 compile / advisory, since compile is off here."""
    msg = crop_alignment_warning(crop)
    assert msg is not None
    assert lower in msg and upper in msg


# ==============================================================================================
# 6. export-adapter 与 checkpoint 挑选 / the export snippet and checkpoint picking
# ==============================================================================================


def test_export_script_is_valid_python_and_repr_escapes_windows_paths() -> None:
    """生成的是**另一个进程的源码**：Windows 路径里的 \\n 必须被 repr 转义，否则路径烂掉."""
    ckpt = r"C:\new\x.ckpt"
    src = build_export_adapter_script(ckpt, r"C:\out\adapter")
    tree = ast.parse(src)  # 先证明它是合法 Python / it must at least parse
    # 只看**字面量**赋值：脚本里还有 `model = Proteina.load_from_checkpoint(...)`，
    # 那是一个 Call，literal_eval 会直接抛 ValueError。我们关心的只有 ckpt / out。
    # Literal assignments only: the script also contains a Call assignment, which
    # literal_eval refuses. Only ckpt and out are under test here.
    assigned = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert assigned["ckpt"] == ckpt  # 反斜杠原样还原 / backslashes survive intact
    assert assigned["out"] == r"C:\out\adapter"
    # 模板里的 {{ckpt}} 要变成生成代码里 f-string 的 {ckpt}，而不是被提前求值。
    # The doubled braces must become the generated f-string's own {ckpt}.
    assert 'f"[1/2] 载入 checkpoint / loading checkpoint: {ckpt}"' in src
    assert "save_lora_adapter(model, out)" in src


def test_pick_checkpoint_prefers_ema_then_last(tmp_path: Path) -> None:
    """EMA 是训练全程的滑动平均，比最后一步的瞬时权重稳 / EMA first, then last."""
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    for name in ("epoch=02.ckpt", "last.ckpt", "ema-epoch=02.ckpt"):
        (ckpts / name).write_bytes(b"")
    assert pick_checkpoint(ckpts).name == "ema-epoch=02.ckpt"
    (ckpts / "ema-epoch=02.ckpt").unlink()
    assert pick_checkpoint(ckpts).name == "last.ckpt"


def test_pick_checkpoint_recurses_and_returns_none_when_empty(tmp_path: Path) -> None:
    """rfd4-train 写在 <out_dir>/checkpoints/ 下，不是 <out_dir>/last.ckpt / it recurses."""
    assert pick_checkpoint(tmp_path) is None
    nested = tmp_path / "run" / "checkpoints"
    nested.mkdir(parents=True)
    (nested / "epoch=00.ckpt").write_bytes(b"")
    assert pick_checkpoint(tmp_path) == nested / "epoch=00.ckpt"


# ==============================================================================================
# 7. 唯一的 subprocess 调用点 / the one subprocess site
# ==============================================================================================


def test_run_print_only_never_spawns_a_process(capsys: pytest.CaptureFixture[str]) -> None:
    """print_only 必须在 subprocess 之前短路：这里的命令一旦执行就会 FileNotFoundError."""
    rc = run(["rfd4-generate-does-not-exist", "metrics_tags=[design]"], print_only=True)
    assert rc == 0
    out = capsys.readouterr().out
    # 回显要可粘贴：metrics_tags=[design] 不加引号在 bash 里是语法错误。
    # The echo must be paste-ready; unquoted [design] is a bash syntax error.
    assert "'metrics_tags=[design]'" in out
