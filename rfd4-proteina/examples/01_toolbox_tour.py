#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_toolbox_tour.py —— 工具箱层导览（不需要 GPU、不需要官方权重、不联网）
                      a tour of the toolbox layer: no GPU, no weights, no network
================================================================================

这个例子演示上游工具箱**做对了的四件事**，每一件都对应一个真实的、会让人
白跑几小时的坑。全部在 Windows 上就能跑，按 F5 即可。

Four things the upstream toolbox gets right, each one guarding against a real
failure mode that silently wastes hours. Runs on Windows; just press F5.

    ① 环境自检先行        —— 在下载 1.7 GB 权重之前就告诉你这台机器行不行
    ② 选择器语法集中      —— sel() 写错段位 = 零匹配且**不报错**
    ③ 命令构造是纯函数    —— 没有 GPU 也能验证 override 名字对不对
    ④ 两套 LoRA 目标名    —— 用错一套，PEFT 匹配 0 个模块且**不报错**

运行 / run:

    python examples/01_toolbox_tour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rfd4lab import constants as K
from rfd4lab.console import info, ok, rule, warn
from rfd4lab.native_cli import build_generate_cmd, build_train_cmd, render_cmd
from rfd4lab.spec import build_spec, sel_backbone, sel_residues


def part_1_facts() -> None:
    """① 上游事实：两条可以精确验证的恒等式 / two exactly verifiable identities."""
    rule("① 上游事实 / upstream facts")
    print()
    t = K.ARCH["transformer"]["params"]
    v = K.ARCH["vae"]["params"]
    info(f"transformer {t:,} + autoencoder {v:,} = {t + v:,}")
    ok(
        f"等于官方公布的 {K.ARCH['total_params']:,} / matches the published total: {t + v == K.ARCH['total_params']}"
    )
    print()

    n = K.official_lora_param_count()
    info("官方 LoRA 可训练参数 = nlayers × |targets| × 2 × token_dim × r")
    info(f"                    =   14    ×    4     × 2 ×   768    × 32  =  {n:,}")
    ok(f"等于官方公布的 2,752,512 / matches the published figure: {n == 2_752_512}")
    info(f"占全模型 {100 * n / K.ARCH['total_params']:.2f}%  (官方说 0.63%)")
    print()
    info("这不是抄常数：任何一个因子理解错了，乘积就对不上。")
    info("Not a copied constant: misread any factor and the product breaks.")
    print()


def part_2_selectors() -> None:
    """② 选择器语法：上游最容易静默失效的地方 / the quietest failure mode upstream."""
    rule("② 选择器语法 / the selector grammar")
    print()
    info("sel() 是 4 段：<chain>/<res_name>/<res_id>/<atom_name>")
    info("sel() takes four fields: chain / res_name / res_id / atom_name")
    print()
    ok(f"链 A 的主链原子      {sel_backbone('A')}")
    ok(f"链 A 的 17-31 号残基  {sel_residues('A', '17-31')}")
    ok(f"链 A 的 56,115,123   {sel_residues('A', '56, 115, 123')}")
    print()
    warn("范围和列表**必须**加方括号。裸写的 17-31 不是范围，匹配到 0 个原子。")
    warn("Ranges and lists MUST be bracketed; a bare 17-31 matches nothing.")
    warn("把残基号写进第 2 段（res_name）同样是零匹配，而且**不报错**。")
    warn("Putting a residue id in field 2 also matches zero atoms, silently.")
    info("→ 所以本包把语法收在 spec.py 一处，改语法只改一个地方。")
    print()


def part_3_specs() -> None:
    """③ 三种输入规格模板 / the three condition-spec templates."""
    rule("③ 输入规格 / condition specs")
    print()
    text = build_spec("monomer", length=100)
    info("无条件单体设计（最省显存的入口）/ unconditional monomer:")
    print()
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            print(f"      {line}")
    print()
    info("motif / binder 模板同样可用；binder 少了 target_range 会插入一个")
    info("**显眼的占位值**并告警，而不是悄悄生成一个错误的设计。")
    info("A binder without a target range gets a LOUD placeholder, not a silent default.")
    print()


def part_4_commands() -> None:
    """④ 命令构造是纯函数，没有 GPU 也能验证 / pure builders, verifiable without a GPU."""
    rule("④ 命令构造 / command builders")
    print()

    gen = build_generate_cmd(inputs="specs/monomer.yaml", out="runs/monomer", num=2)
    info("推理 / inference:")
    print(f"      {render_cmd(gen)}")
    print()
    ok("'~metrics' 默认加上 —— 打分需要 AF2/OF3 容器，笔记本上通常没有")
    ok("metrics are skipped by default: scoring needs AF2/OF3 containers")
    print()

    train = build_train_cmd(crop=96, lora_r=8, smoke=True)
    info("LoRA 微调 / fine-tuning:")
    print(f"      {render_cmd(train)}")
    print()
    ok(f"crop 写到 {K.COLLATE_TOKEN_DIM}")
    ok("而**不是** crop_size —— 后者是从前者派生的，单独改它一点显存都省不下来")
    ok("NOT crop_size, which derives from it; lowering crop_size alone saves nothing")
    print()
    ok("nn.attention_type=torch 默认加上 —— 这是 LoRA 的硬性前提，不是省显存选项")
    ok("attention_type=torch is REQUIRED for LoRA, not a memory option")
    print()


def part_5_lora_footgun() -> None:
    """⑤ 两套 LoRA 目标名 —— 上游最危险的坑 / upstream's most dangerous footgun."""
    rule("⑤ LoRA 目标模块名 / LoRA target names")
    print()
    info(f"原生路径 native     {list(K.NATIVE_LORA_TARGETS)}")
    info(f"Diffusers 路径      {list(K.DIFFUSERS_LORA_TARGETS)}")
    print()
    warn("Diffusers 转换时把融合的 to_qkv 拆开并重命名了。")
    warn("用错一套，PEFT 匹配到 **0 个模块**，而且**不抛任何异常** ——")
    warn("训练照跑几小时，产出一个什么都没学到的 adapter。")
    warn("The wrong set matches ZERO modules and PEFT does not raise: hours of")
    warn("training produce an adapter that learned nothing.")
    print()
    ok("本包的 inject_lora(strict=True) 在零匹配时**直接抛错**。")
    ok("This package's inject_lora(strict=True) RAISES on a zero match.")
    print()


def main() -> int:
    """跑完整个导览 / run the whole tour."""
    print()
    print("=" * 78)
    print("  RFD4-Proteina 工具箱导览 / toolbox tour")
    print("  不需要 GPU · 不需要官方权重 · 不联网 / no GPU, no weights, no network")
    print("=" * 78)
    print()
    part_1_facts()
    part_2_selectors()
    part_3_specs()
    part_4_commands()
    part_5_lora_footgun()
    rule("下一步 / next")
    print()
    info("环境自检 / preflight          python -m rfd4lab doctor")
    info("官方模型剖析 / model facts     python -m rfd4lab inspect")
    info("★ 真实 GPU 从头设计 / design   wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py")
    print()
    print("[SUCCESS]")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
