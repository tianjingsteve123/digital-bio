#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
#
# build_fused_definition() 和 fuse_hybrid_nonbonded() 改编自 NVIDIA cuPotential v0.3.5 的
# data/tyk2_alchemical.py（fuse_pair_definition / convert_to_plugin 和它们的 _interaction_group_* 辅助函数，
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES，Apache-2.0）。相对原文件的改动：
#   * 插件模块作为参数传入（真实插件或模拟器都可用），函数里不再 import nv_openmm_plugin；
#   * 体系不满足要求时抛 cc.CupoRefusal，消息是通用的中英双语措辞（原文件抛 ValueError，措辞针对它的 TYK2 数据）；
#   * 新增 mask 参数，可以强制选用掩码的某一种写法；"auto" 时的取舍规则和原文件相同；
#   * 定义的名字里记下所用的掩码写法；返回普通的元组，不用 dataclass；
#   * 只认原版的 NonbondedForce / CustomNonbondedForce 这两个类本身（原文件用 isinstance）；
#   * 带长程修正的 CustomNonbondedForce 以副本的形式返回；去掉了"逐原子字段不得重名"的检查；
#   * 盒子余量用插件的 AutoBoxSafety（原文件默认传 1.0）；力经由 cc.add_plugin_force 加进 System。
# 表达式本身的构造（普通 LJ 项、switching、两种掩码写法、排除对）和原文件相同。
# build_fused_definition() and fuse_hybrid_nonbonded() are adapted from data/tyk2_alchemical.py of
# NVIDIA cuPotential v0.3.5 (fuse_pair_definition / convert_to_plugin and their
# _interaction_group_* helpers, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).
# Changes against the original:
#   * the plugin module is an argument (real plugin or simulator); nv_openmm_plugin is no longer
#     imported inside the functions;
#   * a System that does not qualify raises cc.CupoRefusal with a generic bilingual message (the
#     original raises ValueError, worded for its TYK2 data);
#   * a new `mask` argument can force one form of the mask; with "auto" the choice follows the
#     rule of the original;
#   * the name of the definition records the mask form in use; a plain tuple is returned instead
#     of a dataclass;
#   * only the stock classes NonbondedForce / CustomNonbondedForce themselves are accepted (the
#     original uses isinstance);
#   * CustomNonbondedForces with a long-range correction are returned as copies; the check
#     against duplicate per-particle field names is gone;
#   * the box headroom is the plugin's AutoBoxSafety (the original passes 1.0 by default); the
#     force is added to the System through cc.add_plugin_force.
# The construction of the expression itself (ordinary LJ term, switching, the two mask forms,
# exclusions) is that of the original.
"""
cupo_alchemy.py -- 让 OpenFE 的 FEP 杂化体系用上 cuPotential / cuPotential for OpenFE's FEP hybrid System
==========================================================================================================

[中文]
本文件是一个库（不直接运行），做两件事：
  1. 融合：把 OpenFE 杂化体系的非键力改写成 cuPotential 能接受的一个力
     （build_fused_definition、fuse_hybrid_nonbonded）；
  2. 自由能估计：当前构型在各个 lambda 状态下的约化势（reduced_potentials），以及 MBAR 分析
     （mbar_estimate：dG、重叠矩阵、自由能剖面、前向 / 反向收敛性）。
用它的是 demo3_fep_on_off.py（两件事都用）和 tests/test_fused_expression.py（在 Reference 平台上验证融合后的
表达式等于原来的力）。build_fused_definition 不需要 GPU，也不需要插件；fuse_hybrid_nonbonded 需要插件模块
（或模拟器）；reduced_potentials 在调用方给的 Context 上求能量；MBAR 在 CPU 上算。

为什么要融合。OpenFE（Open Free Energy）的相对自由能计算用"杂化拓扑"（hybrid topology）：一个 System 里
同时放着配体 A 和配体 B 的原子，用全局参数 lambda_* 在两端之间切换。它的原子对相互作用分在三个力里（括号里的
数字来自本机 openfe 1.13.0 搭出的苯 -> 甲苯体系：3,739 个原子，其中 16 个是配体原子）：

  1. openmm.NonbondedForce          PME 静电 + "环境-环境"原子对的普通 LJ + exceptions（排除对和 1-4 对，
                                    共 3,800 个）；配体原子的电荷随 lambda_electrostatics_* 变化（16 个
                                    parameter offsets）
  2. openmm.CustomNonbondedForce    凡是涉及配体原子的 LJ（softcore），用 8 个 interaction group 限定哪些
                                    原子对参与
  3. openmm.CustomBondForce         涉及某一个配体独有的原子的 1-4 exceptions（14 对；稀疏，留在原版
                                    OpenMM 里）

插件不接受带 interaction group 的 CustomNonbondedForce（它的报错是 "interaction groups are not supported;
encode pair selection in the custom expression"）；而给插件力挂上截断表达式之后，表达式会取代插件自己的普通 LJ。
所以官方的做法（alchemical 示例和 data/tyk2_alchemical.py）是把 1 里的 LJ 和 2 一起写进一个表达式，交给一个
nv.NonbondedForce：
  * interaction group -> 表达式里的逐原子掩码，用 select() 选出该算的原子对。掩码有两种写法：每个原子集合
    一列 0/1 成员标志（flags）；或者一列"类别编码"，用 delta() 判断（classes）。按官方的运算量规则二选一。
    上面的体系有 4 个类别（unique_old、unique_new、core、environment），标志写法估计要 25 次运算、4 列，
    编码写法 9 次运算、1 列，所以选编码写法；
  * 普通 LJ 和 softcore LJ 在同一个截断表达式里，一次原子对遍历全部算完；
  * 库仑（格点求和）、exceptions、电荷 offsets 保持插件的原生实现；
  * lambda_* 仍然是活的全局参数：context.setParameter() 即可切换窗口，不用重建 Context。

这里用的是"保持原版哈密顿量"的那个版本（与官方 benchmark 用的 convert_to_plugin 做法相同）：switching 函数
逐项写进表达式；原生 LJ 的长程（尾部）修正原样保留，并采用原版 OpenMM 的约定（按全局参数的默认值计算，而不是
跟着当前的 lambda 走）。这样 ON 和 OFF 采样的是同一个哈密顿量，两路算出的自由能才可比。

正确性分三层验证：
  * 表达式本身：tests/test_fused_expression.py 在 Reference 平台（双精度，CPU）上，对每个 lambda 窗口、两种
    掩码写法，比较能量和力（全体原子、配体原子），与原来的两个力一致到 1e-10。
  * 真实插件上的单点：demo3 的 hamiltonian_check 在全部 lambda 状态上比较 ON 与 OFF 的相对能量差、全体
    原子的力、配体原子的力，判据是 demo3 的 HAMILTONIAN_LIMITS。每次运行把逐状态的数和结论写进它的结果
    JSON（"hamiltonian_check"）；在你的 GPU 上是否通过，由你自己的运行来说。
  * 自由能：demo3 比较两路的 dG（见它的结果 JSON）。

性能上要知道的（v0.3.5，依据插件源码 upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/
CudaLangevinMiddleKernel.cu）：带截断表达式的 nv.NonbondedForce 不进入"整步 CUDA graph"（whole-step
graph）；杂化体系里的 Custom* 键合力也不在整步 graph 允许的力的名单里。所以按设计，FEP 的 ON 走的是普通
执行路径；每次运行把插件的整步 graph 重放计数记在结果 JSON 里（comparison 的
whole_step_graph_replays_on）。插件的设备端准备推迟到 Context 第一次求力时才做（细节和出处见 demo3 的
run_window），所以 demo3 把启动的各段分开计时。FEP 的动力学、能量重算、启动在你的 GPU 上各要多久，由你
自己的运行来说：demo3 的结果 JSON 记下每一项。demo2 的结果文件（results/demo2_md_on_off.json）完整、
而且它的 NPT 测量干净时，demo3 的 report() 把 FEP 和普通 MD 的两个加速比并排打印出来，否则打印不采用它
的原因。

[English]
This file is a library (it is not run by itself) and does two things:
  1. Fusion: it rewrites the nonbonded forces of an OpenFE hybrid System as one force that
     cuPotential accepts (build_fused_definition, fuse_hybrid_nonbonded).
  2. Free energy estimation: the reduced potentials of the current configuration in every lambda
     state (reduced_potentials) and the MBAR analysis (mbar_estimate: dG, overlap matrix, free
     energy profile, forward / reverse convergence).
It is used by demo3_fep_on_off.py (both parts) and by tests/test_fused_expression.py (which checks
on the Reference platform that the fused expression equals the original forces).
build_fused_definition needs neither a GPU nor the plugin; fuse_hybrid_nonbonded needs the plugin
module (or the simulator); reduced_potentials evaluates energies on the Context the caller
supplies; MBAR runs on the CPU.

Why fuse. OpenFE's (Open Free Energy) relative free energy calculations use a "hybrid topology":
one System holds the atoms of ligand A and ligand B, and global parameters lambda_* interpolate
between the end states. Its pair interactions are spread over three forces (the numbers in
parentheses are those of the benzene -> toluene System that openfe 1.13.0 builds on this machine:
3,739 atoms, 16 of them ligand atoms):

  1. openmm.NonbondedForce          PME electrostatics + ordinary LJ of the environment-environment
                                    pairs + exceptions (exclusions and 1-4 pairs, 3,800 in all);
                                    the charges of the ligand atoms follow lambda_electrostatics_*
                                    (16 parameter offsets)
  2. openmm.CustomNonbondedForce    every LJ interaction that involves a ligand atom (soft-core),
                                    restricted to the right pairs by 8 interaction groups
  3. openmm.CustomBondForce         the 1-4 exceptions that involve an atom unique to one ligand
                                    (14 pairs; sparse, left to stock OpenMM)

The plugin refuses a CustomNonbondedForce with interaction groups (its message: "interaction
groups are not supported; encode pair selection in the custom expression"), and once a cutoff
expression is attached to a plugin force, the expression replaces the plugin's own ordinary LJ.
The official route (the alchemical sample and data/tyk2_alchemical.py) therefore writes the LJ of
force 1 and force 2 into ONE expression and hands it to one nv.NonbondedForce:
  * interaction groups become a per-particle mask inside the expression, and select() picks the
    pairs to evaluate. The mask has two forms: one column of 0/1 membership flags per set of
    atoms (flags), or one column of "class codes" tested with delta() (classes). The official
    operation-count rule chooses. The System above has 4 classes (unique_old, unique_new, core,
    environment); the flag form is estimated at 25 operations and 4 columns, the class form at 9
    operations and 1 column, so the class form is chosen;
  * ordinary and soft-core LJ share one cutoff expression, evaluated in a single pair traversal;
  * Coulomb (lattice sum), exceptions and charge offsets stay with the plugin's native code;
  * lambda_* remain live global parameters: context.setParameter() changes the window without
    rebuilding the Context.

This is the Hamiltonian-preserving variant (the approach of convert_to_plugin of the official
benchmark): switching functions are written into the expression term by term; the native LJ
long-range (tail) correction is kept as it is and follows stock OpenMM's convention (evaluated at
the default values of the global parameters instead of following the live lambda). ON and OFF
then sample the same Hamiltonian, which is what makes the free energies of the two arms
comparable.

Correctness is checked on three levels:
  * The expression itself: on the Reference platform (double precision, CPU)
    tests/test_fused_expression.py compares energy and forces (all atoms, ligand atoms) for every
    lambda window and both mask forms; they equal the two original forces to 1e-10.
  * Single points on the real plugin: the hamiltonian_check of demo3 compares ON with OFF at
    every lambda state: the relative energy difference, the forces on all atoms and the forces
    on the ligand atoms, against the limits HAMILTONIAN_LIMITS of demo3. Every run writes the
    numbers per state and the verdict into its result JSON ("hamiltonian_check"); whether the
    check passes on your GPU is for your own run to say.
  * The free energy: demo3 compares dG of the two arms (see its result JSON).

What to know about performance (v0.3.5, according to the plugin source
upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu): an
nv.NonbondedForce carrying a cutoff expression is excluded from the whole-step CUDA graph, and
the Custom* bonded forces of a hybrid System are not on the list of forces the whole-step graph
allows either. By design the ON arm of an FEP therefore takes the ordinary execution path; every
run records the plugin's whole-step graph replay count in its result JSON
(whole_step_graph_replays_on of the comparison). The plugin defers its device set-up to the
first force evaluation of a Context (run_window of demo3 has the details and the source), which
is why demo3 times the parts of the set-up separately. What the dynamics, the energy sweeps and
the set-up of an FEP cost on your GPU is for your own run to say: the result JSON of demo3
records each of them. When the result file of demo2 (results/demo2_md_on_off.json) is complete
and its NPT measurement clean, report() of demo3 prints the speedups of FEP and of plain MD side
by side; otherwise it prints why the file is not used.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy as np
import openmm as mm
from openmm import unit

# cupo_common 必须先于 pymbar / openfe 被导入：它在导入时设置 PYMBAR_DISABLE_JAX=1（本环境装有 JAX；
# JAX 在 GPU 上默认会预先占用一大块显存（JAX 文档里的默认行为），pymbar 一旦用上 CUDA 版 jaxlib，就会
# 和被测的 Context 抢显存；这是预防措施，没有单独测量），同时设置 CUDA_CACHE_DISABLE=1（原因见
# cupo_common.ensure_runtime_environment）。所以本文件里 pymbar 都在函数内部才导入。
# cupo_common has to be imported before pymbar / openfe: at import it sets PYMBAR_DISABLE_JAX=1
# (JAX is installed in this environment; on a GPU JAX preallocates a large share of the device
# memory by default (the documented default), so pymbar on a CUDA jaxlib would compete for memory
# with the Contexts under test; a precaution, not measured on its own) as well as
# CUDA_CACHE_DISABLE=1 (cupo_common.ensure_runtime_environment gives the reason). This is why
# pymbar is imported inside the functions of this file only.
import cupo_common as cc

# 单位换算和物理常数。OpenMM 的能量是 kJ/mol，本文件报告的自由能是 kcal/mol（热化学卡：1 kcal = 4.184 kJ）。
# pV 项：1 bar x 1 nm^3 = 1e5 Pa x 1e-27 m^3 = 1e-22 J，乘以阿伏伽德罗常数得 0.0602214076 kJ/mol。
# Unit conversions and physical constants. OpenMM's energies are in kJ/mol, the free energies
# reported by this file in kcal/mol (thermochemical calorie: 1 kcal = 4.184 kJ). The pV term:
# 1 bar x 1 nm^3 = 1e5 Pa x 1e-27 m^3 = 1e-22 J, times Avogadro's number 0.0602214076 kJ/mol.
KCAL_PER_KJ = 1.0 / 4.184
PV_KJ_PER_BAR_NM3 = 0.0602214076  # 1 bar * 1 nm^3 * N_A, in kJ/mol
GAS_CONSTANT_KJ_MOL_K = 8.31446261815324e-3  # R (CODATA 2018), kJ/(mol K)
# 相邻窗口的 MBAR 重叠低于这个值时不给自由能数值（见 mbar_estimate）。0.01 是本项目自己定的下限：
# 重叠矩阵元素 O[i, i+1] 估计的是"窗口 i 的样本出现在窗口 i+1 里"的概率，不到 1% 时结果只靠极少数样本。
# 文献里常用的建议值是 0.03（Klimovich, Shirts & Mobley, J. Comput. Aided Mol. Des. 2015）。
# Below this MBAR overlap of neighbouring windows no free energy is reported (see mbar_estimate).
# 0.01 is this project's own floor: the overlap element O[i, i+1] estimates the probability that
# a sample of window i is observed in window i+1, and under 1 % the result rests on very few
# samples. The value suggested in the literature is 0.03 (Klimovich, Shirts & Mobley,
# J. Comput. Aided Mol. Des. 2015).
MIN_NEIGHBOUR_OVERLAP = 0.01
# 收敛性分析用的样本比例，以十分之一为单位。用整数是为了让"样本数 * 比例"（len * tenths // 10）是精确的：
# 0.1 这样的十进制小数在二进制浮点数里没有精确表示。
# Sample fractions of the convergence analysis, in tenths. Integers keep "number of samples times
# fraction" (len * tenths // 10) exact: a decimal fraction such as 0.1 has no exact binary
# floating-point representation.
CONVERGENCE_TENTHS = tuple(range(1, 11))


def _scalar(value: Any, target: unit.Unit) -> float:
    """把 OpenMM 的 Quantity（或已经是数值的参数）转成 target 单位下的 float。
    Convert an OpenMM Quantity (or an already bare number) to a float in the unit `target`.

    不带单位的数被当作已经是 target 单位下的值，不做换算。需要这样处理，是因为 OpenMM 的 getter 有的返回
    Quantity（例如 getParticleParameters），有的返回普通的数（例如 getParticleParameterOffset）。
    A bare number is taken to be in `target` already and is not converted. This is needed because
    some OpenMM getters return a Quantity (getParticleParameters, for one) and others a plain
    number (getParticleParameterOffset, for one)."""
    return float(value.value_in_unit(target)) if unit.is_quantity(value) else float(value)


def _rename(expression: str, names: Mapping[str, str]) -> str:
    """整词替换表达式里的标识符；不在 names 里的标识符原样保留。返回新的表达式文本。
    Rename whole identifiers of an expression; identifiers absent from `names` stay. Returns the
    new expression text.

    expression  OpenMM 的自定义表达式，或其中的一段。 / an OpenMM custom expression, or a piece
                of one.
    names       {旧名字: 新名字}。逐原子参数要连同原子后缀一起给出，例如 {"sigmaA1": "pair8_sigmaA1"}。
                {old name: new name}. A per-particle parameter is given with its particle suffix,
                e.g. {"sigmaA1": "pair8_sigmaA1"}.

    按整个标识符匹配（字母或下划线开头，后面是字母、数字、下划线），所以改 sigma 不会碰到 sigmaA，数字常量
    （1e-5 里的 e）和不在 names 里的函数名也不受影响。
    Whole identifiers are matched (a letter or underscore followed by letters, digits and
    underscores), so renaming sigma leaves sigmaA alone, and numeric constants (the e of 1e-5)
    and function names absent from `names` are untouched as well."""
    return re.sub(r"\b[A-Za-z_]\w*\b", lambda m: names.get(m[0], m[0]), expression)


def _switched(expression: str, start: float, cutoff: float) -> str:
    """给一项乘上 OpenMM 的 switching 函数，返回新的表达式文本。
    Multiply one term by OpenMM's switching function and return the new expression text.

    S(x) = 1 - 10x^3 + 15x^4 - 6x^5，x = (r - start) / (cutoff - start)。r < start 时不乘（S = 1），
    r = cutoff 时 S = 0。
    S(x) = 1 - 10x^3 + 15x^4 - 6x^5 with x = (r - start) / (cutoff - start). Below r = start the
    term is left as it is (S = 1); at r = cutoff S = 0.

    expression     要乘的那一项。 / the term to multiply.
    start, cutoff  switching 的起点和截断半径 (nm)。 / where the switching starts, and the cutoff (nm).

    为什么逐项写进表达式：OpenMM 自动的 switching 乘的是一个力的整个表达式。几个源力的项合成一个表达式之后，
    如果对融合后的表达式整体打开 switching，每一项都会被乘上；逐项写才能保住每个源力自己的设置（上游转换器
    的说明）。OpenFE 默认搭出的两个力都没有打开 switching（本机核对过），那时这个函数不会被调用。
    Why term by term: OpenMM's automatic switching multiplies the complete expression of a force.
    Once the terms of several source forces share one expression, a switch on the fused expression
    would multiply every term; writing it per term keeps each source force's own setting (the
    reasoning of the upstream converter). Neither force of a default OpenFE System uses switching
    (checked on this machine), in which case this function is not called.

    数值用 %.17g 写出：17 位有效数字足以让一个 double 原样读回。
    Numbers are written with %.17g: 17 significant digits read back to the same double."""
    x = "((r-(%.17g))/(%.17g))" % (start, cutoff - start)
    return "(%s)*select(step(r-(%.17g)),1-10*%s^3+15*%s^4-6*%s^5,1)" % (expression, start, x, x, x)


# ---- 相互作用组掩码的"类别编码"写法（移植自官方转换器）/ the class-code form of the group mask (ported) ----
def _class_plan(n: int, groups: Sequence[Sequence[Collection[int]]]) -> dict[str, Any] | None:
    """把原子按"属于哪些组端点"分成类别，每个类别用一个 2 的幂作编码。
    Partition the atoms into classes by the group end points they belong to; every class gets a
    power of two as its code.

    n       原子数。 / the number of atoms.
    groups  全部相互作用组；每个组是 (集合 1, 集合 2)，元素是原子下标。
            every interaction group; a group is (set 1, set 2) of atom indices.
    返回 / returns:
        {"codes": 长度 n 的 float32 数组，每个原子的类别编码,
         "signatures": 各个类别的签名，按编码从小到大排列}
        {"codes": float32 array of length n with the class code of every atom,
         "signatures": the signature of every class, in ascending order of the codes}
        没有原子、没有组，或者需要的类别多于 24 个时返回 None（调用方改用标志写法）。
        None when there are no atoms, no groups, or more than 24 classes would be needed (the
        caller then uses the flag form).
    异常 / raises: ValueError：组里有体系之外的原子下标。
                   ValueError when a group names an atom index outside the System.

    "端点"是一个组的两个原子集合之一。一个原子的签名是它对每个端点"属于 / 不属于"的 0/1 元组；签名相同的原子
    归为一类。两个原子落在哪些组里，只取决于它们各自的类别。
    An "end point" is one of the two atom sets of a group. The signature of an atom is the 0/1
    tuple of its membership in every end point; atoms with equal signatures form one class. Which
    groups a pair of atoms falls into depends on the classes of the two atoms only.

    为什么用 2 的幂，为什么最多 24 类：不同类别的两个编码之和有两个二进制位，同一类别的两个原子之和是单独的
    一个更高的位，所以"编码之和"唯一确定类别对。24 个类别时最大的和是 2^23 + 2^22，对角线上最大是 2^24，
    都能用 float32 精确表示（它的尾数有 24 位），所以表达式里可以用 delta(编码1 + 编码2 - 常数) 来判断。
    Why powers of two, and why at most 24 classes: the sum of the codes of two different classes
    has two bits set, the sum for two atoms of one class is a single higher bit, so the sum
    identifies the pair of classes. With 24 classes the largest sum is 2^23 + 2^22 and the largest
    diagonal value 2^24; both are exact in float32 (24 mantissa bits), so the expression can test
    delta(code1 + code2 - constant)."""
    if not n or not groups:
        return None
    endpoints = [frozenset(atoms) for group in groups for atoms in group]
    if any(any(atom < 0 or atom >= n for atom in atoms) for atoms in endpoints):
        raise ValueError("interaction-group atom outside System")
    signatures = [tuple(int(atom in atoms) for atoms in endpoints) for atom in range(n)]
    classes = sorted(set(signatures))
    if len(classes) > 24:
        return None
    lookup = {signature: index for index, signature in enumerate(classes)}
    ids = np.array([lookup[signature] for signature in signatures], dtype=np.int32)
    return dict(codes=np.ldexp(np.ones(n, dtype=np.float32), ids), signatures=classes)


def _class_table(plan: Mapping[str, Any], offset: int, count: int) -> list[tuple[int, int]]:
    """列出每个类别对的 (编码之和, 重数)；重数 = 指定的那些相互作用组里有几个包含这一对。
    List (sum of the two codes, multiplicity) for every pair of classes; the multiplicity is the
    number of the given interaction groups that contain the pair.

    plan           _class_plan 的返回值。 / what _class_plan returned.
    offset, count  一个 CustomNonbondedForce 的组在全体组的列表里的起始下标和个数。
                   first index and number of the groups of one CustomNonbondedForce within the
                   list of all groups.
    返回的列表按 (i, j)、i <= j 的顺序排列，i 和 j 是类别的序号，编码之和是 2^i + 2^j。
    The returned list runs over (i, j) with i <= j, the indices of the classes; the sum of the
    codes is 2^i + 2^j.

    一个组 (A, B) 包含一对原子，是指其中一个在 A 里、另一个在 B 里，不分先后。重数可以大于 1：按 OpenMM 的
    规定，同时落在两个组里的原子对会被计算两次，融合后必须照样计算两次。
    A group (A, B) contains a pair when one atom is in A and the other in B, in either order. The
    multiplicity can exceed 1: by OpenMM's rule a pair that appears in two interaction groups is
    computed twice, and the fused expression has to count it twice as well."""
    signatures = plan["signatures"]
    table = []
    for i, first in enumerate(signatures):
        for j in range(i, len(signatures)):
            second = signatures[j]
            multiplicity = 0
            for group in range(offset, offset + count):
                a, b = 2 * group, 2 * group + 1
                multiplicity += bool((first[a] and second[b]) or (first[b] and second[a]))
            table.append(((1 << i) + (1 << j), multiplicity))
    return table


def _class_expression(plan: Mapping[str, Any], offset: int, count: int, field: str) -> str:
    """用"默认值 + 少数例外"的形式写出一个力的掩码表达式；表达式的值是这对原子的重数。
    Write the mask expression of one force as a default value plus a few exceptions; the value of
    the expression is the multiplicity of the pair.

    plan, offset, count  同 _class_table。 / as in _class_table.
    field                存放类别编码的逐原子参数的名字。
                         the name of the per-particle parameter that holds the class codes.
    返回表达式文本；没有任何类别对时返回 "0"。
    Returns the expression text; "0" when there is no pair of classes at all.

    例子（本机 openfe 1.13.0 的苯 -> 甲苯体系，4 个类别）：除了两种类别对，每一对原子都恰好落在一个组里，
    所以默认值是 1，例外有两个：
        1 + (-1)*delta(c1 + c2 - 9) + (-1)*delta(c1 + c2 - 4)
    9 = 1 + 8 是 unique_new 配 unique_old（两个端点的原子互不作用），4 = 2 + 2 是 environment 配 environment
    （归原生的 LJ 项管）。
    Example (the benzene -> toluene System of openfe 1.13.0 on this machine, 4 classes): every
    pair of atoms falls into exactly one group, save two kinds of class pairs, so the default is 1
    and there are two exceptions:
        1 + (-1)*delta(c1 + c2 - 9) + (-1)*delta(c1 + c2 - 4)
    9 = 1 + 8 is unique_new with unique_old (atoms of the two end states do not interact), 4 = 2 + 2
    is environment with environment (which the native LJ term covers)."""
    table = _class_table(plan, offset, count)
    if not table:
        return "0"
    values = [value for _code, value in table]
    # 默认值取出现次数最多的重数（并列时取较小的）：这样需要写出来的 delta 例外最少（上游转换器的做法）。
    # The default is the most frequent multiplicity (the smaller one on a tie): this needs the
    # fewest delta exceptions (as the upstream converter does).
    default = min(set(values), key=lambda value: (-values.count(value), value))
    terms = [str(default)] if default else []
    pair = "(%s1+%s2)" % (field, field)
    for code, value in table:
        coefficient = value - default
        if coefficient:
            terms.append("(%d)*delta(%s-(%d))" % (coefficient, pair, code))
    return "+".join(terms) if terms else "0"


def _mask_costs(
    plan: Mapping[str, Any],
    groups: Sequence[Sequence[Collection[int]]],
    ranges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """估计两种掩码写法各自的运算量：返回 ((标志写法的运算数, 列数), (编码写法的运算数, 列数))。
    Estimate the work of the two mask forms: returns ((operations, columns) of the flag form,
    (operations, columns) of the class form).

    plan    _class_plan 的返回值。 / what _class_plan returned.
    groups  全部相互作用组。 / every interaction group.
    ranges  ranges[i] = (第 i 个 CustomNonbondedForce 的第一个组在 groups 里的下标, 它的组数)。
            ranges[i] = (index in `groups` of the first group of the i-th CustomNonbondedForce,
            its number of groups).

    数的是表达式里的算术运算，和上游转换器的数法相同；它不是编译器或 GPU 指令的模型，也不是实测的运行时间。
    "列数"是需要的逐原子参数的列数。
    What is counted are the arithmetic operations of the expression, in the way the upstream
    converter counts them; it is no model of the compiler or of GPU instructions, and no measured
    run time. "Columns" are the per-particle parameter columns that are needed.

    本机 openfe 1.13.0 的苯 -> 甲苯体系（8 个组、4 个原子集合）：标志写法 (25, 4)，编码写法 (9, 1)。
    The benzene -> toluene System of openfe 1.13.0 on this machine (8 groups, 4 sets of atoms):
    (25, 4) for the flag form, (9, 1) for the class form."""
    terms, fields, codes, products = {}, set(), set(), set()
    simple_adds = encoded_adds = 0
    for offset, count in ranges:
        if not count:
            continue
        simple_adds += count - 1
        for left, right in groups[offset : offset + count]:
            left, right = frozenset(left), frozenset(right)
            fields.update((left, right))
            # 标志写法里一个组的运算数，对应 build_fused_definition 写出的三种掩码：两个集合相同 a1*b2（1 次）；
            # 不相交 a1*b2 + a2*b1（3 次）；有重叠 a1*b2 + a2*b1 - (a1*b2)*(a2*b1)（5 次）。
            # Operations of one group in the flag form, matching the three masks that
            # build_fused_definition writes: equal sets a1*b2 (1); disjoint sets a1*b2 + a2*b1 (3);
            # overlapping sets a1*b2 + a2*b1 - (a1*b2)*(a2*b1) (5).
            terms[frozenset((left, right))] = (
                1 if left == right else 3 if left.isdisjoint(right) else 5
            )
        table = _class_table(plan, offset, count)
        values = [value for _code, value in table]
        default = min(set(values), key=lambda value: (-values.count(value), value))
        exceptions = [(code, value - default) for code, value in table if value != default]
        codes.update(code for code, _coefficient in exceptions)
        products.update((code, coefficient) for code, coefficient in exceptions if coefficient != 1)
        encoded_adds += max(0, len(exceptions) + bool(default) - 1)
    # 编码写法：两个编码之和只算一次、各个 delta 共用（1 次）；每个 delta 是一次减法加一次判断（2 次）；系数不是 1
    # 的例外再乘一次；最后把各项加起来。
    # The class form: the sum of the two codes is computed once and shared by every delta (1); each
    # delta is one subtraction and one test (2); an exception whose coefficient is not 1 costs one
    # more multiplication; then the terms are added up.
    encoded_ops = bool(codes) + 2 * len(codes) + len(products) + encoded_adds
    return (sum(terms.values()) + simple_adds, len(fields)), (encoded_ops, int(bool(codes)))


def _choose_classes(
    n: int,
    groups: Sequence[Sequence[Collection[int]]],
    ranges: Sequence[tuple[int, int]],
    mask: str = "auto",
) -> dict[str, Any] | None:
    """决定掩码用哪种写法：返回类别编码方案（用编码写法），或 None（用 0/1 标志写法）。
    Decide the form of the mask: returns the class plan (class-code form) or None (0/1 flag form).

    n, groups, ranges  同 _mask_costs。 / as in _mask_costs.
    mask  "auto"     官方的规则：编码写法的运算更少、而且列数不更多时才用它；打平时用标志写法。
                     the official rule: the class form only when it needs fewer operations and no
                     more columns; on a tie the flag form.
          "flags"    总是用标志写法。 / always the flag form.
          "classes"  只要编码写法可行就用它；不可行时（没有相互作用组、多于 24 个类别，或某个力的组数超过
                     2^24）仍然返回 None，也就是退回标志写法。实际用的是哪一种，记在定义的名字里。
                     the class form whenever it is possible; when it is not (no interaction groups,
                     more than 24 classes, or more than 2^24 groups in one force) None is returned
                     all the same, i.e. the flag form is used. The name of the definition tells
                     which form was used."""
    # 重数最大可以等于一个力的组数；它要作为系数写进 float32 的表达式，所以必须能被 float32 精确表示
    # （上游转换器的限制）。
    # A multiplicity can be as large as the number of groups of a force; it enters a float32
    # expression as a coefficient and therefore has to be exact in float32 (the limit of the
    # upstream converter).
    if mask == "flags" or any(count > 2**24 for _offset, count in ranges):
        return None
    plan = _class_plan(n, groups)
    if plan is None or mask == "classes":
        return plan
    simple, encoded = _mask_costs(plan, groups, ranges)
    return plan if encoded[0] < simple[0] and encoded[1] <= simple[1] else None


def build_fused_definition(
    system: mm.System, mask: str = "auto"
) -> tuple[mm.CustomNonbondedForce, int, tuple[int, ...], bool, list[mm.CustomNonbondedForce]]:
    """把杂化 System 的两类"原子对"力写成一个 CustomNonbondedForce 定义（还没交给插件）；不修改 system。
    Write the pair forces of a hybrid System as ONE CustomNonbondedForce definition (not yet
    handed to the plugin); `system` is not modified.

    参数 / parameters:
      system  OpenFE 的杂化 System。要求见下。 / an OpenFE hybrid System; requirements below.
      mask    "auto"（官方规则）、"flags"（0/1 成员标志）或 "classes"（类别编码），见 _choose_classes。两种
              写法给出同一个哈密顿量。
              "auto" (the official rule), "flags" (0/1 membership flags) or "classes" (class codes),
              see _choose_classes. The two forms give the same Hamiltonian.

    返回 / returns (definition, native_index, custom_indices, native_tail, custom_tails):
      definition      融合后的定义：CutoffPeriodic，截断和原生力相同，排除对 = 原生力的 exceptions，力组 =
                      原生力的力组；名字以 "[mask=classes]" 或 "[mask=flags]" 结尾，记下实际用的写法。
                      the fused definition: CutoffPeriodic with the cutoff of the native force, its
                      exclusions = the exceptions of the native force, its force group = that of the
                      native force; the name ends in "[mask=classes]" or "[mask=flags]", recording
                      the form in use.
      native_index    原版 NonbondedForce 在 system 里的下标。
                      the index of the stock NonbondedForce in `system`.
      custom_indices  各个 CustomNonbondedForce 在 system 里的下标。
                      the indices of the CustomNonbondedForces in `system`.
      native_tail     原生力是否打开了 LJ 长程修正。
                      whether the native force uses its LJ long-range correction.
      custom_tails    打开了长程修正的 CustomNonbondedForce 的副本；OpenFE 默认不打开，这时是空列表。
                      copies of the CustomNonbondedForces that use a long-range correction; empty
                      with OpenFE's defaults, which leave it off.

    对 system 的要求（不满足时抛 cc.CupoRefusal）/ requirements on `system` (cc.CupoRefusal otherwise):
      * 恰好一个原版 NonbondedForce、至少一个 CustomNonbondedForce；只认这两个类本身，不认子类。
        exactly one stock NonbondedForce and at least one CustomNonbondedForce; the classes
        themselves, not subclasses.
      * NonbondedForce 用 PME。 / the NonbondedForce uses PME.
      * 每个 CustomNonbondedForce 都是 CutoffPeriodic，粒子数和截断与 NonbondedForce 相同，排除对正好是
        NonbondedForce 的 exception 对。
        every CustomNonbondedForce is CutoffPeriodic, has the particle count and the cutoff of the
        NonbondedForce, and its exclusions are exactly the exception pairs of the NonbondedForce.
      * 没有表格函数、computed values、能量参数导数。
        no tabulated functions, computed values or energy parameter derivatives.
      * 同名的全局参数在各个力里的默认值相同。
        a global parameter has the same default value in every force that defines it.

    融合后的表达式 = 原生力的普通 LJ 项 + 每个 CustomNonbondedForce 的表达式 x 它的相互作用组掩码。各个
    CustomNonbondedForce 的逐原子参数和中间变量都加上前缀 "pair<力的下标>_"，以免重名；全局参数的名字不变，
    仍然由 context.setParameter 控制。逐原子参数的数值是调用这一刻的快照：之后修改源力的粒子参数或相互作用组，
    需要重新转换。
    The fused expression = the ordinary LJ term of the native force + the expression of every
    CustomNonbondedForce times its interaction-group mask. Per-particle parameters and local
    variables of a CustomNonbondedForce get the prefix "pair<index of the force>_", which keeps
    names apart; global parameters keep their names and stay under the control of
    context.setParameter. The per-particle values are a snapshot taken at the time of the call:
    after a change of particle parameters or interaction groups of a source force the conversion
    has to be repeated.

    这个定义本身也是一个合法的原版 OpenMM 力：tests/test_fused_expression.py 用它在 Reference 平台上验证
    "融合后的表达式 == 原来的两个力"。本函数只做字符串和数组运算，不需要 GPU，也不需要插件。
    The definition is a valid stock OpenMM force by itself: tests/test_fused_expression.py uses
    it to check on the Reference platform that the fused expression equals the two original
    forces. The function works on strings and arrays only and needs neither a GPU nor the plugin."""
    forces = list(system.getForces())
    native_indices = [i for i, f in enumerate(forces) if type(f) is mm.NonbondedForce]
    custom_indices = tuple(i for i, f in enumerate(forces) if type(f) is mm.CustomNonbondedForce)
    if len(native_indices) != 1 or not custom_indices:
        raise cc.CupoRefusal(
            "需要一个原版 NonbondedForce 和至少一个 CustomNonbondedForce，找到 %d 和 %d 个 / expected one "
            "stock NonbondedForce and at least one CustomNonbondedForce, found %d and %d"
            % (len(native_indices), len(custom_indices), len(native_indices), len(custom_indices))
        )
    native_index = native_indices[0]
    native = forces[native_index]
    if native.getNonbondedMethod() != mm.NonbondedForce.PME:
        raise cc.CupoRefusal(
            "杂化体系的 NonbondedForce 必须使用 PME / the hybrid NonbondedForce must use PME"
        )
    cutoff = _scalar(native.getCutoffDistance(), unit.nanometer)
    n = system.getNumParticles()
    exceptions = {
        tuple(sorted(native.getExceptionParameters(i)[:2]))
        for i in range(native.getNumExceptions())
    }

    names, columns, terms, definitions, global_defaults, tails = [], [], [], [], {}, []
    snapshots = {}

    def add_field(name: str, values: Sequence[float] | np.ndarray) -> str:
        """加一列逐原子参数；内容完全相同的列共用一个名字。返回实际使用的列名。
        Add one per-particle column; identical columns share one name. Returns the name in use.

        "完全相同"按 float64 的字节逐位比较（所以 0.0 和 -0.0 算不同）。合并相同的列能减少逐原子参数的个数：
        本机的苯 -> 甲苯体系里，sigmaA、sigmaB 和原生力的 sigma 三列相同，合成了一列。
        "Identical" is a bitwise comparison of the float64 bytes (so 0.0 and -0.0 differ). Sharing
        equal columns saves per-particle parameters: in the benzene -> toluene System of this
        machine sigmaA, sigmaB and the sigma of the native force are equal and became one column."""
        column = np.asarray(values, dtype=np.float64)
        key = column.tobytes()
        if key not in snapshots:
            snapshots[key] = name
            names.append(name)
            columns.append(column)
        return snapshots[key]

    def add_globals(force: mm.Force) -> None:
        """把 force 的全局参数及默认值并入 global_defaults；同名参数默认值不同则拒绝。
        Merge the global parameters of `force` and their defaults into global_defaults; refuse
        when one name carries two different defaults."""
        for k in range(force.getNumGlobalParameters()):
            name, value = (
                force.getGlobalParameterName(k),
                float(force.getGlobalParameterDefaultValue(k)),
            )
            if global_defaults.get(name, value) != value:
                raise cc.CupoRefusal(
                    "全局参数 %s 的默认值互相冲突 / conflicting default for global parameter %s"
                    % (name, name)
                )
            global_defaults[name] = value

    # ---- (a) 原生 NonbondedForce 的普通 LJ，包括 sigma/epsilon 的 parameter offsets ----
    # ---- (a) ordinary LJ of the native NonbondedForce, with sigma/epsilon parameter offsets ----
    # 为什么要把它写进表达式：挂上截断表达式之后，表达式会取代插件自己的普通 LJ（插件头文件 NonbondedForce.h 里
    # setCutoffInteraction 的说明），所以原生力的 LJ 必须由表达式来提供。库仑和 exceptions 仍由插件自己算。
    # Why it has to be part of the expression: once a cutoff expression is attached it replaces the
    # plugin's own ordinary LJ (the documentation of setCutoffInteraction in the plugin header
    # NonbondedForce.h), so the LJ of the native force has to come from the expression. Coulomb and
    # the exceptions stay with the plugin.
    add_globals(native)
    lj = np.asarray(
        [
            (_scalar(s, unit.nanometer), _scalar(e, unit.kilojoule_per_mole))
            for _q, s, e in (native.getParticleParameters(i) for i in range(n))
        ]
    )
    offsets = {}
    lj_is_zero = not np.any(lj[:, 1] != 0)
    finite_sigmas = bool(np.all(np.isfinite(lj[:, 0])))
    for k in range(native.getNumParticleParameterOffsets()):
        parameter, atom, _dq, ds, de = native.getParticleParameterOffset(k)
        ds, de = _scalar(ds, unit.nanometer), _scalar(de, unit.kilojoule_per_mole)
        lj_is_zero &= de == 0
        finite_sigmas &= bool(np.isfinite(ds))
        if ds or de:
            offsets.setdefault(parameter, np.zeros((n, 2)))[atom] += (ds, de)
    # 原生 LJ 恒为零时可以省掉这一项。"恒为零"要对每一个 epsilon 和每一个 epsilon offset 逐个判断，而不是看
    # 当前 lambda 下的值：全局参数是活的，只有这样，这一项在任何 lambda 下才都是零。sigma 不是有限数时保留这一项，
    # 结果才和原版一样是 NaN（与官方转换器相同）。
    # A native LJ that is identically zero can be left out. "Identically zero" is decided on every
    # epsilon and every epsilon offset, not on their values at the current lambda: the global
    # parameters are live, and only then is the term zero at every lambda. With a non-finite sigma
    # the term is kept, so that the result is NaN as in stock OpenMM (as the official converter
    # does).
    if not lj_is_zero or not finite_sigmas:
        sigma_terms = [add_field("nativeSigma", lj[:, 0])]
        epsilon_terms = [add_field("nativeEpsilon", lj[:, 1])]
        for k, (parameter, values) in enumerate(offsets.items()):
            sigma_terms.append(
                "%s*%s" % (parameter, add_field("nativeSigmaOffset%d" % k, values[:, 0]))
            )
            epsilon_terms.append(
                "%s*%s" % (parameter, add_field("nativeEpsilonOffset%d" % k, values[:, 1]))
            )

        def per_atom(parts: Sequence[str], suffix: str) -> str:
            """把各项相加，并给其中的逐原子参数名加上原子后缀（"1" 或 "2"）。
            Sum the parts and append the particle suffix ("1" or "2") to the per-particle names."""
            return _rename("+".join(parts), {name: name + suffix for name in names})

        s1, s2 = (per_atom(sigma_terms, suffix) for suffix in ("1", "2"))
        e1, e2 = (per_atom(epsilon_terms, suffix) for suffix in ("1", "2"))
        # Lorentz-Berthelot 混合规则：sigma 取算术平均，epsilon 取几何平均（与原生 NonbondedForce 相同）。
        # Lorentz-Berthelot mixing: arithmetic mean of sigma, geometric mean of epsilon (as the
        # native NonbondedForce does).
        term = "4*sqrt((%s)*(%s))*nativeSr6*(nativeSr6-1)" % (e1, e2)
        definitions.append("nativeSr6=(((%s)+(%s))/(2*r))^6" % (s1, s2))
        if native.getUseSwitchingFunction():
            term = _switched(term, _scalar(native.getSwitchingDistance(), unit.nanometer), cutoff)
        terms.append(term)

    # ---- (b) 每个 CustomNonbondedForce：改名后的表达式 x 相互作用组掩码 ----
    # ---- (b) every CustomNonbondedForce: its renamed expression times the group mask ----
    # all_groups 把所有 CustomNonbondedForce 的相互作用组连成一个列表，group_offsets[i] 是下标为 i 的那个力的
    # 第一个组在其中的位置。掩码的写法对所有的力一起决定一次：类别是按全部组划分的，各个力共用同一列类别编码。
    # all_groups chains the interaction groups of every CustomNonbondedForce into one list;
    # group_offsets[i] is where the groups of the force with index i start. The mask form is decided
    # once for all forces: the classes are formed over all groups, and the forces share one column
    # of class codes.
    membership = {}
    all_groups, group_offsets = [], {}
    for index in custom_indices:
        group_offsets[index] = len(all_groups)
        all_groups.extend(
            forces[index].getInteractionGroupParameters(g)
            for g in range(forces[index].getNumInteractionGroups())
        )
    ranges = [
        (group_offsets[index], forces[index].getNumInteractionGroups()) for index in custom_indices
    ]
    class_plan = _choose_classes(n, all_groups, ranges, mask)
    class_field = (
        add_field("interactionClass", class_plan["codes"]) if class_plan is not None else None
    )
    for index in custom_indices:
        force = forces[index]
        prefix = "pair%d_" % index
        if (
            force.getNumParticles() != n
            or force.getNonbondedMethod() != mm.CustomNonbondedForce.CutoffPeriodic
            or _scalar(force.getCutoffDistance(), unit.nanometer) != cutoff
        ):
            raise cc.CupoRefusal(
                "CustomNonbondedForce 必须是 CutoffPeriodic，且粒子数和截断与 NonbondedForce 相同 / the "
                "CustomNonbondedForce must be CutoffPeriodic with the same particle count and cutoff"
            )
        if (
            force.getNumTabulatedFunctions()
            or force.getNumEnergyParameterDerivatives()
            or getattr(force, "getNumComputedValues", lambda: 0)()
        ):
            raise cc.CupoRefusal(
                "表格函数、computed values 和能量参数导数无法融合 / tabulated functions, computed values "
                "and energy parameter derivatives cannot be fused"
            )
        if {
            tuple(sorted(force.getExclusionParticles(i))) for i in range(force.getNumExclusions())
        } != exceptions:
            raise cc.CupoRefusal(
                "CustomNonbondedForce 的排除对必须与 NonbondedForce 的 exception 对完全一致 / the custom "
                "exclusions must equal the NonbondedForce exception pairs"
            )
        add_globals(force)
        rename = {}
        rows = np.asarray(
            [force.getParticleParameters(i) for i in range(n)], dtype=np.float64
        ).reshape(n, -1)
        for k in range(force.getNumPerParticleParameters()):
            source = force.getPerParticleParameterName(k)
            field = add_field(prefix + source, rows[:, k])
            rename.update({source + suffix: field + suffix for suffix in ("1", "2")})
        # OpenMM 的自定义表达式的写法是 "能量; 名字=定义; 名字=定义; ..."：第一段是能量，其余是中间变量的定义。
        # An OpenMM custom expression reads "energy; name=definition; name=definition; ...": the
        # first piece is the energy, the others define local variables.
        pieces = [p.strip() for p in force.getEnergyFunction().split(";") if p.strip()]
        for piece in pieces[1:]:  # 中间变量也加前缀，避免重名 / prefix the locals too
            local = piece.split("=", 1)[0].strip()
            rename[local] = prefix + local
        energy = _rename(pieces[0], rename)
        local_definitions = [_rename(piece, rename) for piece in pieces[1:]]
        if force.getUseSwitchingFunction():
            energy = _switched(
                energy, _scalar(force.getSwitchingDistance(), unit.nanometer), cutoff
            )
        masks = []
        if class_plan is not None and force.getNumInteractionGroups():
            # "类别编码"写法：每个原子一个编码，用 delta() 判断这对原子落在哪些组里。
            # The class-code form: one code per atom; delta() tests which groups the pair falls
            # into.
            masks.append(
                _class_expression(
                    class_plan, group_offsets[index], force.getNumInteractionGroups(), class_field
                )
            )
        # 标志写法：只有没选编码写法时才进这个循环。
        # The flag form: this loop is entered only when the class form was not chosen.
        for g in range(force.getNumInteractionGroups() if class_plan is None else 0):
            left, right = force.getInteractionGroupParameters(g)

            def flag(atoms: Collection[int]) -> str:
                """返回"是否属于 atoms 这个集合"的 0/1 逐原子参数名（同一个集合只建一列）。
                Name of the 0/1 per-particle parameter "belongs to the set `atoms`" (one column
                per distinct set)."""
                key = frozenset(atoms)
                if key not in membership:
                    membership[key] = add_field(
                        "region%d" % len(membership), [int(a in key) for a in range(n)]
                    )
                return membership[key]

            a, b = flag(left), flag(right)
            ab, ba = "%s1*%s2" % (a, b), "%s2*%s1" % (a, b)
            if set(left) == set(right):
                masks.append(ab)  # 组内 / within one set
            elif set(left).isdisjoint(right):
                masks.append("(%s+%s)" % (ab, ba))  # 两个不相交的集合之间 / between disjoint sets
            else:
                # 两个集合有重叠：同在重叠区的原子对会被 ab 和 ba 各算一次，减掉一次。
                # Overlapping sets: a pair inside the overlap is hit by both ab and ba; one of the
                # two is subtracted.
                masks.append("(%s+%s-(%s)*(%s))" % (ab, ba, ab, ba))
        if masks:
            mask = prefix + "selected"
            local_definitions.append(mask + "=" + "+".join(masks))
            # 掩码的值是这对原子的重数（落在几个相互作用组里）：乘上它，同时落在两个组里的原子对和原版一样被
            # 计算两次。外面再套一层 select()，保证 softcore 分支只对被选中的原子对求值（在别的原子对上它可能
            # 没有定义）。
            # The value of the mask is the multiplicity of the pair (the number of interaction
            # groups it falls into): multiplying by it counts a pair that is in two groups twice,
            # as stock OpenMM does. The select() around it makes sure the soft-core branch is
            # evaluated for selected pairs only (for other pairs it may be undefined).
            energy = "%s*select(%s,(%s),0)" % (mask, mask, energy)
        terms.append(energy)
        definitions.extend(local_definitions)
        # 各个源力的长程修正分开保留、不并进融合后的表达式（上游转换器的说明：只打开了一部分的修正，不能把没有
        # 打开修正的项也积分进去）。存的是副本：返回值因此不依赖 system 里的对象，而 System.removeForce 会销毁
        # 被删掉的力。
        # The long-range correction of every source force is kept apart instead of being merged into
        # the fused expression (the reasoning of the upstream converter: a correction that is on
        # for some terms must not integrate terms whose correction is off). A copy is stored: the
        # returned list then does not depend on objects owned by `system`, and System.removeForce
        # destroys the force it removes.
        if force.getUseLongRangeCorrection():
            tails.append(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force)))

    definition = mm.CustomNonbondedForce(
        "+".join("(%s)" % t for t in terms) + ";" + ";".join(definitions)
    )
    # 名字里记下掩码的写法；demo3 和测试都从这里读它。
    # The name records the form of the mask; demo3 and the test read it from here.
    definition.setName(
        "fused ordinary and alchemical pair expression [mask=%s]"
        % ("classes" if class_plan is not None else "flags")
    )
    definition.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    definition.setCutoffDistance(cutoff)
    definition.setForceGroup(native.getForceGroup())
    for name in names:
        definition.addPerParticleParameter(name)
    for name, value in global_defaults.items():
        definition.addGlobalParameter(name, value)
    table = np.column_stack(columns) if columns else np.empty((n, 0))
    for row in table:
        definition.addParticle(row.tolist())
    for i, j in sorted(exceptions):
        definition.addExclusion(i, j)  # 排除 = 原生 exceptions / exclusions = native exceptions
    return (
        definition,
        native_index,
        custom_indices,
        bool(native.getUseDispersionCorrection()),
        tails,
    )


def fuse_hybrid_nonbonded(
    system: mm.System, nv: ModuleType, method: str = "prolate", mask: str = "auto"
) -> mm.Force:
    """就地把杂化 System 里的 NonbondedForce + CustomNonbondedForce 换成一个 nv.NonbondedForce，返回它。
    Replace, in place, NonbondedForce + CustomNonbondedForce of a hybrid System by one
    nv.NonbondedForce and return it.

    参数 / parameters:
      system  OpenFE 的杂化 System；要求见 build_fused_definition。它被就地修改。
              an OpenFE hybrid System; build_fused_definition lists the requirements. It is
              modified in place.
      nv      插件模块：真实的 nv_openmm_plugin，或 --simulate 时的 cupo_sim。
              the plugin module: the real nv_openmm_plugin, or cupo_sim with --simulate.
      method  "prolate"：插件默认的 C2 Prolate 分裂；"pme"：Ewald 分裂，和原版 PME 是同一种库仑分解。
              "prolate": the plugin's default C2 Prolate splitting; "pme": Ewald splitting, the same
              Coulomb decomposition as stock PME.
      mask    掩码的写法，见 build_fused_definition。 / the mask form, see build_fused_definition.

    返回新的插件力；它已经在 system 里。 / Returns the new plugin force; it is part of `system` already.
    异常 / raises: cc.CupoRefusal：体系不能融合。插件自己拒绝时抛它自己的异常（真实插件抛普通的 Exception）。
                   cc.CupoRefusal when the System cannot be fused. A refusal by the plugin itself
                   raises the plugin's own exception (a plain Exception with the real plugin).

    融合之后：原生力的库仑、exceptions、电荷 offsets 由插件力接手；普通 LJ 和 softcore LJ 由挂在它上面的截断
    表达式提供；键合力（包括炼金 1-4 的 CustomBondForce）原样留在 System 里。
    After the fusion: Coulomb, exceptions and charge offsets of the native force are taken over by
    the plugin force; ordinary and soft-core LJ come from the cutoff expression attached to it;
    the bonded forces (the CustomBondForce of the alchemical 1-4 pairs included) stay in the System
    as they are.

    可以直接作为 cc.make_sim(..., convert=fuse_hybrid_nonbonded) 的参数（那样用的是默认的 method 和 mask；
    demo3 用 functools.partial 传入别的取值）。
    Usable directly as cc.make_sim(..., convert=fuse_hybrid_nonbonded), which uses the default
    method and mask; demo3 passes other values through functools.partial."""
    definition, native_index, custom_indices, native_tail, custom_tails = build_fused_definition(
        system, mask
    )
    # 插件力以原生力的一份副本为源：库仑、exceptions、电荷 offsets 都从它来。method 是第三个位置参数，所以选 PME 时
    # 第二个参数（盒子余量）也得写出来；AutoBoxSafety 的含义见 cc.swap_nonbonded。
    # The plugin force is built from a copy of the native force: Coulomb, exceptions and charge
    # offsets come from it. The method is the third positional argument, so choosing PME means
    # spelling out the second one (the box headroom) too; cc.swap_nonbonded explains AutoBoxSafety.
    base = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system.getForce(native_index)))
    if method == "pme":
        fused = nv.NonbondedForce(base, nv.NonbondedForce.AutoBoxSafety, nv.NonbondedForce.PME)
    else:
        fused = nv.NonbondedForce(base)  # C2 Prolate（默认）/ the default
    # 原生 LJ 尾部修正按"默认参数值"计算 —— 原版 OpenMM 的约定；插件默认会跟随当前 lambda。
    # Native LJ tail at the DEFAULT parameter values: stock OpenMM's convention; the plugin would
    # otherwise follow the live lambda values.
    fused.setDispersionCorrectionFollowsParameters(False)
    # 第二个参数 preserveDispersionCorrection：保留原生 LJ 的解析尾部修正。
    # Second argument, preserveDispersionCorrection: keep the native analytic LJ tail.
    fused.setCutoffInteraction(definition, native_tail)
    # 只有 OpenFE 打开了 use_dispersion_correction 才会有（默认不打开，列表是空的）。模拟器不模拟
    # addExpressionTailCorrection，那种体系在 --simulate 下会抛 NotImplementedError。
    # Present only when OpenFE's use_dispersion_correction is on (off by default: the list is
    # empty). The simulator does not emulate addExpressionTailCorrection; with --simulate such a
    # System raises NotImplementedError.
    for correction in custom_tails:
        fused.addExpressionTailCorrection(correction)
    # 从后往前删，前面的下标才不会错位。 / Back to front, so that the remaining indices stay valid.
    for index in sorted((native_index, *custom_indices), reverse=True):
        system.removeForce(index)
    # 不直接用 system.addForce：模拟器把带表达式的插件力表示成两个原版力，add_plugin_force 把它们都加进去。
    # Not system.addForce: the simulator represents a plugin force that carries an expression as
    # two stock forces, and add_plugin_force adds both.
    cc.add_plugin_force(system, fused)
    return fused


def fuse_pme(system: mm.System, nv: ModuleType) -> mm.Force:
    """同 fuse_hybrid_nonbonded，但固定用 Ewald 分裂（和原版 PME 是同一种库仑分解）。
    fuse_hybrid_nonbonded with Ewald splitting fixed (the same Coulomb decomposition as stock PME).

    就地修改 system，返回插件力；掩码的写法是 "auto"。签名正好是 cc.make_sim 的 convert 所要的
    (system, nv)，方便直接传入。demo3 自己不用它（它经 _fuse_converter 传 method 和 mask）。
    Modifies `system` in place and returns the plugin force; the mask form is "auto". The
    signature is the (system, nv) that convert of cc.make_sim expects, so it can be passed as it
    is. demo3 itself does not use it (it passes method and mask through _fuse_converter)."""
    return fuse_hybrid_nonbonded(system, nv, "pme")


# ==============================================================================================
# 自由能估计 / free energy estimate
# ==============================================================================================
def reduced_potentials(
    context: mm.Context,
    states: Sequence[Mapping[str, float]],
    restore: Mapping[str, float],
    kT_kj_mol: float,
    pressure_bar: float,
) -> np.ndarray:
    """当前构型在所有 lambda 状态下的约化势 u_k = (U_k + pV) / kT；返回长度为 len(states) 的数组。
    Reduced potentials of the current configuration in every lambda state, u_k = (U_k + pV) / kT;
    returns an array of length len(states).

    参数 / parameters:
      context       带着当前坐标和盒子的 Context（ON 或 OFF）。
                    the Context that holds the current coordinates and box (ON or OFF).
      states        每个 lambda 状态一个 {全局参数名: 值}；名字必须都是这个 Context 有的（demo3 先用
                    _known_states 裁剪）。
                    one {global parameter name: value} per lambda state; every name has to exist in
                    this Context (demo3 trims the table with _known_states first).
      restore       算完之后要恢复的参数，也就是这个窗口自己的状态。
                    the parameters to restore afterwards, i.e. the state of this window itself.
      kT_kj_mol     kT，单位 kJ/mol。 / kT in kJ/mol.
      pressure_bar  压强，单位 bar。 / the pressure in bar.
    返回 / returns: float64 数组，无量纲（单位 kT）；第 k 个元素对应 states[k]。
                    a float64 array, dimensionless (in units of kT); element k belongs to states[k].
    副作用 / side effect: 改动 Context 的全局参数，结束时停在 restore 上；坐标、速度、盒子不动。
                          changes the global parameters of the Context, leaving them at `restore`;
                          coordinates, velocities and box are not touched.

    做法：逐个状态 setParameter，再取一次势能。坐标和盒子不变，所以 pV 项对所有状态相同，在 MBAR 里会消掉；
    写上它只是为了让 u 是完整的 NPT 约化势。
    How: setParameter for each state, then one potential energy evaluation. Coordinates and box do
    not change, so the pV term is the same for every state and cancels in MBAR; it is included so
    that u is the complete NPT reduced potential.

    代价是每个状态一次能量计算。demo3 把这一遍重算和动力学分开计时（每个窗口的 energy_s），两路的比记在
    结果 JSON 的 comparison 里（energy_sweep_ratio_off_over_on）；它在你的 GPU 上是多少，由你自己的运行
    来说。
    The cost is one energy evaluation per state. demo3 times this sweep apart from the dynamics
    (energy_s of every window) and records the ratio of the two arms in the comparison of its
    result JSON (energy_sweep_ratio_off_over_on); what it is on your GPU is for your own run to
    say."""
    u = np.empty(len(states))
    for k, params in enumerate(states):
        for name, value in params.items():
            context.setParameter(name, value)
        state = context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
        u[k] = (energy + pressure_bar * volume * PV_KJ_PER_BAR_NM3) / kT_kj_mol
    for name, value in restore.items():
        context.setParameter(name, value)
    return u


def _mbar_solve(
    u_kn_by_window: Sequence[np.ndarray], with_overlap: bool = False
) -> dict[str, np.ndarray]:
    """对给定的样本做一次 MBAR 求解：返回 K x K 的自由能差和它的标准误差（单位 kT），可选返回重叠矩阵。
    One MBAR solve on the given samples: returns the K x K free energy differences and their
    standard errors (in units of kT) and, on request, the K x K overlap matrix.

    u_kn_by_window  每个窗口一个数组，形状 (该窗口的样本数, K)：每个样本在 K 个状态下的约化势。
                    one array per window, of shape (samples of that window, K): the reduced
                    potentials of every sample in the K states.
    with_overlap    是否同时计算重叠矩阵。 / whether the overlap matrix is computed as well.
    返回 / returns: {"delta_f": (K, K), "d_delta_f": (K, K)}，with_overlap 为真时再加 "overlap": (K, K)。
                    delta_f[i, j] = f_j - f_i，单位 kT。
                    {"delta_f": (K, K), "d_delta_f": (K, K)}, plus "overlap": (K, K) when
                    with_overlap is true. delta_f[i, j] = f_j - f_i, in units of kT.
    求解失败时 pymbar 的异常照常抛出，由调用方处理。
    An exception of pymbar on a failed solve propagates to the caller.

    本文件里的每个 MBAR 数值都出自这一个函数；全部样本、去相关样本、收敛性分析的各个子集，只是输入不同。
    Every MBAR number of this file comes from this one function; all samples, the decorrelated
    samples and the subsets of the convergence analysis differ in the input only."""
    import pymbar

    n_k = np.array([len(u) for u in u_kn_by_window])
    u_kn = np.concatenate(u_kn_by_window, axis=0).T  # (状态数, 总样本数) / (n_states, n_total)
    mbar = pymbar.MBAR(u_kn, n_k)
    result = mbar.compute_free_energy_differences()
    solved = {
        "delta_f": np.asarray(result["Delta_f"], dtype=float),
        "d_delta_f": np.asarray(result["dDelta_f"], dtype=float),
    }
    if with_overlap:
        solved["overlap"] = np.asarray(mbar.compute_overlap()["matrix"], dtype=float)
    return solved


def _end_to_end(solved: Mapping[str, np.ndarray], kT_kcal: float) -> tuple[float, float]:
    """从一次求解里取出"第一个状态 -> 最后一个状态"的 (dG, sigma)，单位 kcal/mol。
    (dG, sigma) from the first to the last state of one solve, in kcal/mol.

    solved   _mbar_solve 的返回值。 / what _mbar_solve returned.
    kT_kcal  kT，单位 kcal/mol，用来把 kT 换成 kcal/mol。
             kT in kcal/mol, the factor that turns units of kT into kcal/mol.
    dG = f(最后一个状态) - f(第一个状态)：对 demo3 就是一支里配体 A -> 配体 B 的自由能变化（默认的边是
    ejm_31 -> ejm_42，小体系是苯 -> 甲苯）。
    dG = f(last state) - f(first state): for demo3 the free energy change ligand A -> ligand B
    within one leg (ejm_31 -> ejm_42 for the default edge, benzene -> toluene for the toy one)."""
    return (
        float(solved["delta_f"][0, -1]) * kT_kcal,
        float(solved["d_delta_f"][0, -1]) * kT_kcal,
    )


def _finite_or_none(value: float) -> float | None:
    """有限的数原样返回（转成 float）；nan / inf 返回 None（写进 JSON 就是 null）。
    A finite number as a float; None (null in JSON) for nan / inf."""
    value = float(value)
    return value if np.isfinite(value) else None


def _empty_convergence() -> dict[str, list[float | None]]:
    """没有估计值时的收敛性表：比例照常给出，四列数值全是 None。
    The convergence table when there is no estimate: the fractions, and None in all four columns."""
    blank: list[float | None] = [None] * len(CONVERGENCE_TENTHS)
    return {
        "fraction": [tenths / 10 for tenths in CONVERGENCE_TENTHS],
        "forward_dg": list(blank),
        "forward_ddg": list(blank),
        "reverse_dg": list(blank),
        "reverse_ddg": list(blank),
    }


def _convergence(
    thinned: Sequence[np.ndarray], kT_kcal: float, full: tuple[float, float]
) -> dict[str, list[float | None]]:
    """前向 / 反向收敛性：只用每个窗口去相关样本的前 f（前向）或后 f（反向）部分重做 MBAR，f = 0.1 ... 1.0。
    Forward / reverse convergence: MBAR repeated on the first (forward) or the last (reverse)
    fraction f of every window's decorrelated samples, f = 0.1 ... 1.0.

    thinned  每个窗口去相关之后的样本，形状 (样本数, K)，按时间先后排列。
             the decorrelated samples of every window, shape (n_samples, K), in time order.
    kT_kcal  kT，单位 kcal/mol。 / kT in kcal/mol.
    full     全部去相关样本的 (dG, sigma)，单位 kcal/mol。 / (dG, sigma) of all decorrelated
             samples, in kcal/mol.
    返回 / returns: {"fraction", "forward_dg", "forward_ddg", "reverse_dg", "reverse_ddg"}，五个等长的
                    列表；fraction 是 0.1 到 1.0，其余四列的单位是 kcal/mol，没有数值的地方是 None。
                    five lists of equal length; fraction runs from 0.1 to 1.0, the other four are
                    in kcal/mol with None where there is no value.

    怎么读：采样充分时，两条曲线随 f 增大在误差范围内靠拢到同一个值；f 小的地方两者相差很大，
    说明每个窗口前一段和后一段给出的自由能不一样（没有平衡好，或采样太短）。
    How to read it: with enough sampling the two curves meet within their errors as f grows; a
    large gap at small f means that the early and the late part of the windows give different
    free energies (not equilibrated, or too short).

    full 直接用作 f = 1.0 的那一项（此时前向、反向是同一组样本）。某个比例下只要有一个窗口不足 2 个样本，
    或求解失败，或结果不是有限数，该项就是 None。这里不对每个子集再判一次重叠：有没有估计值由 mbar_estimate
    按全部样本的重叠决定。
    `full` is used as the f = 1.0 entry (forward and reverse are the same sample set there). An
    entry is None when any window would have fewer than 2 samples at that fraction, when the solve
    fails, or when the result is not finite. The overlap is not judged again per subset:
    mbar_estimate decides on the overlap of all samples whether there is an estimate at all."""
    out = _empty_convergence()
    for position, tenths in enumerate(CONVERGENCE_TENTHS):
        # 向下取整：子集绝不会比名义上的比例 f 用更多样本。
        # Floor: a subset never holds more samples than its nominal fraction f.
        counts = [len(u) * tenths // 10 for u in thinned]
        for direction in ("forward", "reverse"):
            if tenths == 10:
                dg, ddg = full
            elif min(counts) < 2:
                continue
            else:
                subset = [
                    u[:m] if direction == "forward" else u[len(u) - m :]
                    for u, m in zip(thinned, counts, strict=True)
                ]
                try:
                    dg, ddg = _end_to_end(_mbar_solve(subset), kT_kcal)
                except Exception:  # noqa: BLE001
                    # 个别子集解不出来只让这一项留空，不影响主结果。
                    # A subset that cannot be solved leaves its entry empty; the main result stands.
                    continue
            out[direction + "_dg"][position] = _finite_or_none(dg)
            out[direction + "_ddg"][position] = _finite_or_none(ddg)
    return out


def mbar_estimate(
    u_kn_by_window: Sequence[np.ndarray],
    temperature_k: float,
    lambdas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """MBAR 自由能差（第一个状态 -> 最后一个状态，kcal/mol）和三项诊断；相邻窗口不重叠时不给数值。
    MBAR free energy difference (first state -> last state, kcal/mol) with three diagnostics; no
    number is given when neighbouring windows do not overlap.

    参数 / parameters:
      u_kn_by_window  每个窗口一个数组，形状 (样本数, 状态数)，按时间先后排列，元素是约化势（无量纲）；窗口数
                      必须等于状态数。
                      one array per window of shape (n_samples, n_states), in time order, holding
                      reduced potentials (dimensionless); there must be as many windows as states.
      temperature_k   温度 (K)，用来把 kT 换成 kcal/mol。
                      the temperature (K), used to turn units of kT into kcal/mol.
      lambdas         可选：每个状态的 lambda，只用来给 free_energy_profile 的每一行标注。
                      optional: the lambda of every state; it only labels the rows of
                      free_energy_profile.
    异常 / raises: ValueError：数组的形状不对，或 lambdas 的长度不等于状态数。
                   ValueError when an array has the wrong shape or `lambdas` has the wrong length.

    做法 / method:
      1. 去相关。相邻时刻的样本是相关的，都交给 MBAR 的话给出的误差会偏小。所以和 OpenFE / openmmtools 的
         分析一样，先用每个窗口自己那个状态下的约化势时间序列估计统计低效因子 g，按 g 抽取互不相关的样本。
         估计失败时（例如序列是常数）取 g = 1，样本全部保留；每个窗口至少留 2 个样本（第一个和最后一个）。
         Decorrelation. Successive samples are correlated, and giving all of them to MBAR makes its
         error too small. As in the analysis of OpenFE / openmmtools, the statistical inefficiency g
         is estimated from the time series of each window's reduced potential in its own state, and
         samples are thinned by g. When the estimate fails (a constant series, for instance) g = 1
         and every sample is kept; a window keeps at least 2 samples (its first and its last).
      2. 求解两次：去相关样本给出主要结果；全部样本给出重叠矩阵和一个仅供对照的 dG（它的误差偏小）。
         Two solves: the decorrelated samples give the main result; all samples give the overlap
         matrix and a dG for comparison only (its error is too small).
      3. 相邻窗口的最小重叠低于 MIN_NEIGHBOUR_OVERLAP 时不给数值，而不是给一个没有意义的数。
         When the smallest overlap of neighbouring windows is below MIN_NEIGHBOUR_OVERLAP no number
         is given, rather than a meaningless one.

    返回的字典 / the returned dict:
      "没有估计值"指下面四种情况之一：窗口少于 2 个；某个窗口的样本不足 2 个或含有非有限数；MBAR 求解失败；
      相邻窗口不重叠。
      "No estimate" below means one of four cases: fewer than 2 windows; a window with fewer than 2
      samples or with non-finite values; a failed MBAR solve; no overlap between neighbouring
      windows.
      dg_kcal_mol, ddg_kcal_mol   去相关样本给出的 dG 和它的标准误差 (kcal/mol)；没有估计值时是 nan
                                  （cc.write_json 把它写成 null）。
                                  dG and its standard error from the decorrelated samples
                                  (kcal/mol); nan when there is no estimate (cc.write_json writes
                                  null).
      dg_all_samples_kcal_mol, ddg_all_samples_kcal_mol
                                  全部样本给出的结果，仅供对照；只在有估计值时出现。
                                  the result from all samples, for comparison only; present only
                                  when there is an estimate.
      n_samples_per_window        每个窗口的样本数。 / the number of samples per window.
      statistical_inefficiency    每个窗口的 g，保留两位小数。 / g of every window, 2 decimals.
      n_decorrelated_per_window   每个窗口去相关后的样本数。 / decorrelated samples per window.
      min_neighbour_overlap       相邻窗口重叠 O[i, i+1] 里最小的一个；没有算出重叠时是 nan。
                                  the smallest overlap O[i, i+1] of neighbouring windows; nan when
                                  the overlap was not computed.
      neighbour_overlap           每一对相邻窗口的重叠，保留四位小数。
                                  the overlap of every pair of neighbouring windows, 4 decimals.
      overlap_matrix              K x K 的 MBAR 重叠矩阵，用全部样本（重叠估计的是采样分布的性质，样本越多
                                  越准）；MBAR 解不出来时是 []。
                                  the K x K MBAR overlap matrix from ALL samples (the overlap
                                  estimates a property of the sampled distributions and gains from
                                  every sample); [] when MBAR could not be solved.
      free_energy_profile         [{"state", "lambda", "dg_kcal_mol", "ddg_kcal_mol"}]：状态 0 到状态 k 的
                                  自由能和它的误差，用去相关样本；第一行是 0 和 0。没有估计值时是 []。
                                  the free energy from state 0 to state k with its error, from the
                                  decorrelated samples; the first row is 0 and 0. [] when there is
                                  no estimate.
      convergence                 见 _convergence；没有估计值时四列全是 None。
                                  see _convergence; all four columns None when there is no estimate.
      note                        没有估计值时的原因；有估计值时没有这个键。
                                  why there is no estimate; absent when there is one.
    后面这几个键只在算到那一步时才有：statistical_inefficiency 和 n_decorrelated_per_window 要过了样本检查，
    neighbour_overlap 要 MBAR 解出来。
    Some keys exist only once their step was reached: statistical_inefficiency and
    n_decorrelated_per_window after the sample check, neighbour_overlap after a successful MBAR
    solve."""
    from pymbar import timeseries

    n_states = len(u_kn_by_window)
    if any(np.ndim(u) != 2 or np.shape(u)[1] != n_states for u in u_kn_by_window):
        raise ValueError(
            "every u_kn_by_window[i] must have shape (n_samples, %d): one column per window"
            % n_states
        )
    if lambdas is not None and len(lambdas) != n_states:
        raise ValueError("lambdas must have one value per state (%d)" % n_states)
    kT_kcal = GAS_CONSTANT_KJ_MOL_K * temperature_k * KCAL_PER_KJ
    n_all = [len(u) for u in u_kn_by_window]
    out: dict[str, Any] = {
        "n_samples_per_window": [int(x) for x in n_all],
        "dg_kcal_mol": float("nan"),
        "ddg_kcal_mol": float("nan"),
        "min_neighbour_overlap": float("nan"),
        "overlap_matrix": [],
        "free_energy_profile": [],
        "convergence": _empty_convergence(),
    }
    if n_states < 2:
        out["note"] = "fewer than 2 windows: there is no free energy difference to estimate"
        return out
    if min(n_all) < 2 or not all(np.all(np.isfinite(u)) for u in u_kn_by_window):
        out["note"] = "non-finite reduced potentials or fewer than 2 samples in a window"
        return out
    # ---- 去相关：用每个窗口"自己的"约化势时间序列估计 g / decorrelate: g from each window's own reduced potential ----
    thinned, inefficiency = [], []
    for i, u in enumerate(u_kn_by_window):
        try:
            g = float(timeseries.statistical_inefficiency(u[:, i]))
            index = timeseries.subsample_correlated_data(u[:, i], g=g)
        except Exception:  # noqa: BLE001  (例如序列是常数 / e.g. a constant series)
            g, index = 1.0, list(range(len(u)))
        if len(index) < 2:
            index = [0, len(u) - 1]
        inefficiency.append(round(g, 2))
        thinned.append(u[index])
    out["statistical_inefficiency"] = inefficiency
    out["n_decorrelated_per_window"] = [len(t) for t in thinned]
    try:
        everything = _mbar_solve(u_kn_by_window, with_overlap=True)
        decorrelated = _mbar_solve(thinned)
    except Exception as err:  # noqa: BLE001
        out["note"] = "MBAR failed: %s: %s" % (type(err).__name__, err)
        return out
    overlap = everything["overlap"]
    neighbours = [float(overlap[i, i + 1]) for i in range(n_states - 1)]
    out["overlap_matrix"] = [[round(float(x), 5) for x in row] for row in overlap]
    out["min_neighbour_overlap"] = min(neighbours)
    out["neighbour_overlap"] = [round(x, 4) for x in neighbours]
    if min(neighbours) < MIN_NEIGHBOUR_OVERLAP:
        out["note"] = (
            "neighbouring windows do not overlap (smallest overlap %.3g): run longer"
            % min(neighbours)
        )
        return out
    dg, ddg = _end_to_end(decorrelated, kT_kcal)
    dg_all, ddg_all = _end_to_end(everything, kT_kcal)
    out.update(
        dg_kcal_mol=dg,
        ddg_kcal_mol=ddg,
        dg_all_samples_kcal_mol=dg_all,
        ddg_all_samples_kcal_mol=ddg_all,
    )
    # 第一行按定义是 0 和 0（状态 0 到它自己），直接写 0.0，不依赖求解器在对角线上的舍入。
    # The first row is 0 and 0 by definition (state 0 to itself); written as 0.0 instead of relying
    # on the solver's rounding on the diagonal.
    profile = [{"state": 0, "dg_kcal_mol": 0.0, "ddg_kcal_mol": 0.0}]
    for k in range(1, n_states):
        profile.append(
            {
                "state": k,
                "dg_kcal_mol": _finite_or_none(decorrelated["delta_f"][0, k] * kT_kcal),
                "ddg_kcal_mol": _finite_or_none(decorrelated["d_delta_f"][0, k] * kT_kcal),
            }
        )
    for row in profile:
        row["lambda"] = None if lambdas is None else float(lambdas[row["state"]])
    out["free_energy_profile"] = profile
    out["convergence"] = _convergence(thinned, kT_kcal, (dg, ddg))
    return out
