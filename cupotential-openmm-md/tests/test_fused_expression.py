#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_fused_expression.py -- 验证"融合表达式 == 原来的两个力"（不需要 GPU，也不需要插件）
                                  Check that the fused expression equals the two original forces
                                  (needs neither a GPU nor the plugin)
==============================================================================================

[中文]
为什么有这个测试
    demo3 让插件用"一个融合表达式"代替 OpenFE 杂化体系里的两个力。插件在 GPU 上的数值按设计就
    不会和原版 OpenMM 一致到舍入误差：它用另一种库仑分裂（Prolate），并且用混合精度计算。所以在
    GPU 上分不清"表达式写错了"和"数值精度不同"。这个测试把前一个问题单独拿出来，放到双精度的
    Reference 平台上回答：在那里，两种写法只差浮点舍入。

它证明什么
    cupo_alchemy.build_fused_definition() 把 OpenFE 杂化体系的 NonbondedForce（普通 LJ）和
    CustomNonbondedForce（softcore LJ + interaction groups）写成一个表达式。这里在原版 OpenMM 的
    Reference 平台（双精度，纯 CPU）上，对每个 lambda 状态、对掩码的两种写法（flags / classes）
    分别比较：

        参考：  原始杂化 System（关掉两个力的长程修正）
        被测：  NonbondedForce（epsilon 清零，只剩静电和 exceptions）+ 融合表达式
                CustomNonbondedForce

      1. test_fused_expression_matches_two_force_system：势能、全体原子的力、以及"相互作用组里的
         原子"（配体原子）的力都一致到 1e-10。最后一项很重要：配体只有 16 个原子，体系有 2,632
         个；只看全体原子的力，漏掉或重复计算一个相互作用组造成的差别会被两千多个水原子冲淡。
      2. test_a_dropped_interaction_group_is_detected：反向测试。故意清空一个相互作用组，判据必须
         能发现（差别大于 1e-10）；否则第 1 项的"通过"就没有意义。
    这和 cuPotential 自己的测试 test_tyk2_alchemical.py 的做法是同一个思路：在 Reference 平台上
    比较融合之前和之后的体系。

它不证明什么
    它不运行插件，所以不涉及插件在 GPU 上的数值；那一项由 demo3 的 hamiltonian_check 在真实插件上
    逐个 lambda 状态检查。它也不检查长程修正：比较的两边都把它关掉了（原因见
    without_long_range_corrections）。

被测体系（demo3.build_edge(padding_nm=1.5, windows=3) 搭建；数字是 2026-11-26 在本机读到的）
    苯 -> 甲苯的溶剂相，OpenFE 1.13.0，AM1-BCC 电荷；2,632 个原子，立方盒子边长 3.0 nm。
    配体的杂化拓扑有 16 个原子（1 个只属于苯，4 个只属于甲苯，11 个两者共有），其余 2,616 个是
    水。3 个 lambda 状态（0、0.5、1），每个状态 9 个全局参数。CustomNonbondedForce 有 8 个
    相互作用组。

实测结果（2026-11-26，本机，Reference 平台）
    两种掩码的最大相对差相同：能量 8.5e-16，全体原子的力 8.6e-16，配体原子的力 3.4e-16，
    比界限 1e-10 低五个数量级。
    清空原子对最多的那个组（11 个共有原子 x 2,616 个水原子）之后，全体原子的力差 9.3e-4，比界限
    高近七个数量级。在 GPU 上用不了这么严的界限：那里 ON 和 OFF 按设计就不会一致到舍入误差（见
    上面"为什么有这个测试"），而漏掉一个组的影响在全体原子的力里又被水原子冲淡 —— 这就是本
    测试要在双精度下做、demo3 的判据要单列配体原子的原因。
    两个测试合计用时：两次运行，pytest 报告 12.19 s 和 15.64 s（当时机器上还有别的任务）。

需要 openmm 和 openfe（用来生成杂化体系）；缺少其中任何一个时整个文件被跳过（skip），而不是报错。

[English]
Why this test exists
    demo3 lets the plugin evaluate ONE fused expression in place of the two forces of an OpenFE
    hybrid System. On the GPU the plugin's numbers are not expected to agree with stock OpenMM
    to rounding: by design it splits the Coulomb sum differently (Prolate splitting) and
    computes in mixed precision. So on the GPU "the expression is wrong" cannot be told from
    "the arithmetic is different". This test takes the first question out and answers it on the
    double-precision Reference platform, where the two forms differ by floating-point rounding
    only.

What it proves
    cupo_alchemy.build_fused_definition() writes the NonbondedForce (ordinary LJ) and the
    CustomNonbondedForce (softcore LJ + interaction groups) of an OpenFE hybrid System as one
    expression. On stock OpenMM's Reference platform (double precision, CPU only) this test
    compares, for every lambda state and for both forms of the mask (flags / classes):

        reference:   the original hybrid System (long-range corrections of both forces off)
        under test:  NonbondedForce (epsilon zeroed: electrostatics and exceptions only) + the
                     fused-expression CustomNonbondedForce

      1. test_fused_expression_matches_two_force_system: the energy, the forces on all atoms, and
         the forces on the atoms that appear in interaction groups (the ligand atoms) agree to
         1e-10. The last criterion matters: the ligand has 16 atoms and the System 2,632; in the
         forces on all atoms, the effect of a dropped or double-counted interaction group is
         diluted by more than two thousand water atoms.
      2. test_a_dropped_interaction_group_is_detected: the negative test. With one interaction
         group emptied on purpose the criterion must notice (a difference above 1e-10); otherwise
         a pass of item 1 would mean nothing.
    This follows the approach of cuPotential's own test_tyk2_alchemical.py, which compares the
    System before and after fusing on the Reference platform.

What it does not prove
    It never runs the plugin, so it says nothing about the plugin's numerics on the GPU; that is
    checked on the real plugin, lambda state by lambda state, by the hamiltonian_check of demo3.
    Nor does it check the long-range corrections: both sides of the comparison have them
    switched off (without_long_range_corrections explains why).

The System under test (built by demo3.build_edge(padding_nm=1.5, windows=3); the numbers were
read on this machine on 2026-11-26)
    The solvent leg of benzene -> toluene, OpenFE 1.13.0, AM1-BCC charges; 2,632 atoms in a cubic
    box of 3.0 nm. The hybrid topology of the ligand has 16 atoms (1 that belongs to benzene
    only, 4 to toluene only, 11 shared), the other 2,616 are water. 3 lambda states (0, 0.5, 1)
    with 9 global parameters each. The CustomNonbondedForce has 8 interaction groups.

Measured (2026-11-26, this machine, Reference platform)
    Both masks give the same largest relative differences: 8.5e-16 in the energy, 8.6e-16 in the
    forces on all atoms, 3.4e-16 in the forces on the ligand atoms -- five orders of magnitude
    below the bound of 1e-10.
    With the group of the most pairs emptied (the 11 shared atoms x the 2,616 water atoms) the
    forces on all atoms differ by 9.3e-4, almost seven orders of magnitude above the bound. On
    the GPU a bound this tight cannot be used: ON is not expected to agree with OFF to rounding
    there (see "Why this test exists"), and in the forces on all atoms the effect of a dropped
    group is diluted by the water atoms -- which is why this test runs in double precision and
    why the criteria of demo3 list the ligand atoms separately.
    Run time of the two tests together: 12.19 s and 15.64 s reported by pytest in two runs (other
    jobs were running on the machine at the time).

Needs openmm and openfe (to generate the hybrid System); without either the whole file is skipped
rather than failing.

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests -q        tests/ 里的全部测试，本文件是其中之一 /
                                                    every test in tests/, this file among them
    bash in_env.sh python -m pytest tests/test_fused_expression.py -q -s
                                                    只跑本文件；-s 把上面那些实测数字打印出来 /
                                                    this file only; -s prints the measured numbers
                                                    quoted above
    bash in_env.sh python tests/test_fused_expression.py
                                                    不经过 pytest，两个测试都通过时打印 PASS /
                                                    without pytest; prints PASS when both tests pass
    Cursor: 任务 / task "cuPotential: run tests"（全部测试 / every test），或测试面板 / or the
    Testing panel
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError。
# Without OpenMM (the wrong interpreter, for instance) skip the whole file instead of failing with
# an ImportError during collection.
mm = pytest.importorskip("openmm")
unit = mm.unit

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# cupo_common 必须在 openfe 之前导入：它在导入时设置 PYMBAR_DISABLE_JAX=1。pymbar 发现 JAX 就会导入它，
# 而 CUDA 版的 jaxlib 会占用显存 —— 这个测试不该碰 GPU。
# cupo_common has to be imported before openfe: at import it sets PYMBAR_DISABLE_JAX=1. pymbar
# imports JAX when it finds it, and a CUDA jaxlib would reserve GPU memory -- this test must not
# touch the GPU.
import cupo_common  # noqa: E402, F401

pytest.importorskip("openfe")

import cupo_alchemy  # noqa: E402
import demo3_fep_on_off as demo3  # noqa: E402

# 相对误差的上限（无量纲）。两种写法在双精度的 Reference 平台上只差浮点舍入，所以界限可以定得
# 这么严：实测的差是 1e-15 量级，而漏掉一个相互作用组的差是 1e-3 量级（见文件开头"实测结果"），
# 1e-10 在两者之间，离哪一边都有五个数量级以上。
# Upper bound on the relative difference (dimensionless). On the double-precision Reference
# platform the two forms differ by floating-point rounding only, which is why the bound can be this
# tight: the measured differences are of order 1e-15 and a dropped interaction group gives order
# 1e-3 (see "Measured" at the top of the file); 1e-10 lies between the two, more than five orders
# of magnitude from either.
TOLERANCE = 1e-10


def energy_forces(
    system: mm.System, positions: Any, parameters: dict[str, float]
) -> tuple[float, np.ndarray]:
    """在 Reference 平台上求 system 的势能 (kJ/mol) 和力 (kJ/mol/nm，形状 (原子数, 3))。
    Potential energy (kJ/mol) and forces (kJ/mol/nm, shape (n_atoms, 3)) of system on the Reference
    platform.

    system      要求值的 System，不会被修改。 / The System to evaluate; it is not modified.
    positions   坐标，带长度单位的量（demo3.build_edge 返回的 "positions"）。
                The coordinates, a Quantity with a length unit ("positions" as returned by
                demo3.build_edge).
    parameters  {全局参数名: 值}，一个 lambda 状态。只在 Context 有这个参数时才设置，所以同一份
                参数表可以用在参考体系和被测体系上。
                {global parameter name: value}, one lambda state. A parameter is set only when the
                Context has it, so one table serves the reference System and the System under
                test.

    每次调用都新建一个 Context 并在返回时丢弃；只用 CPU。积分器只是创建 Context 所必需的，从不
    走步。
    Every call creates a new Context and drops it on return; CPU only. The integrator is there
    because a Context needs one; it never takes a step.
    """
    integ = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    for name, value in parameters.items():
        if name in context.getParameters():
            context.setParameter(name, value)
    state = context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        np.array(
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        ),
    )


def without_long_range_corrections(system_xml: str) -> mm.System:
    """由 XML 重建 System，并关掉 NonbondedForce 和 CustomNonbondedForce 的长程修正。
    Rebuild a System from XML with the long-range corrections of its NonbondedForce and
    CustomNonbondedForce switched off.

    system_xml  序列化的杂化 System（demo3.build_edge 返回的 "system_xml"）。每次调用返回一个新的、
                独立的 System。
                The serialised hybrid System ("system_xml" as returned by demo3.build_edge). Every
                call returns a new, independent System.

    为什么关掉：这里比较的是原子对相互作用本身。长程修正由 build_fused_definition 另外报告
    （返回值里的 native_tail、custom_tails），本测试不施加它，所以参考体系也要关掉。
    Why off: the comparison is about the pair interactions themselves. build_fused_definition
    reports the long-range corrections separately (native_tail and custom_tails of its return
    value) and this test does not apply them, so the reference has to have them off as well.
    """
    system = mm.XmlSerializer.deserialize(system_xml)
    for f in system.getForces():
        if type(f) is mm.NonbondedForce:
            f.setUseDispersionCorrection(False)
        if type(f) is mm.CustomNonbondedForce:
            f.setUseLongRangeCorrection(False)
    return system


def fused_system(reference: mm.System, mask: str) -> mm.System:
    """返回 reference 的副本：普通 LJ 和 softcore LJ 都改由融合表达式负责；reference 本身不变。
    Return a copy of reference in which the fused expression supplies ordinary and softcore LJ;
    reference itself is left untouched.

    reference  一个原版力和至少一个 CustomNonbondedForce 组成的杂化 System。
               A hybrid System with one stock NonbondedForce and at least one
               CustomNonbondedForce.
    mask       "flags" 或 "classes"，融合表达式里相互作用组掩码的两种写法。
               "flags" or "classes", the two forms of the interaction-group mask in the fused
               expression.

    做法就是 demo3 在真实插件上做的那件事，只是用原版 OpenMM 的力来承载表达式：原生力的 epsilon
    清零（它只剩静电和 exceptions），删掉原来的 CustomNonbondedForce，加入融合后的定义。
    This is what demo3 does on the real plugin, with stock OpenMM forces carrying the expression:
    epsilon of the native force is zeroed (electrostatics and exceptions remain), the original
    CustomNonbondedForce objects are removed and the fused definition is added.
    """
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(reference))
    definition, native_index, custom_indices, _tail, _tails = cupo_alchemy.build_fused_definition(
        system, mask
    )
    native = system.getForce(native_index)
    for i in range(native.getNumParticles()):
        q, sigma, _eps = native.getParticleParameters(i)
        native.setParticleParameters(i, q, sigma, 0.0)
    # 从下标大的删起，前面的下标才不会错位。
    # Highest index first, so that the indices still to be removed stay valid.
    for index in sorted(custom_indices, reverse=True):
        system.removeForce(index)
    system.addForce(definition)
    # 确认拿到的确实是"融合"的定义：相互作用组已经变成表达式里的掩码，名字里记着用的是哪种掩码。
    # Make sure this really is the fused definition: the interaction groups have become a mask
    # inside the expression, and the name records which form of the mask was used.
    assert definition.getNumInteractionGroups() == 0
    assert ("mask=%s" % mask) in definition.getName()
    return system


def test_fused_expression_matches_two_force_system() -> None:
    """融合表达式与原来的两个力一致：每个 lambda 状态、两种掩码，能量和力都一致到 1e-10。
    The fused expression equals the two original forces: for every lambda state and both masks the
    energy and the forces agree to 1e-10.

    三个判据都是相对差（无量纲），取所有 lambda 状态里最大的那个 / the three criteria are
    relative differences (dimensionless), each the largest over all lambda states:
        能量 / energy                    |E_new - E_ref| / max(|E_ref|, 1 kJ/mol)
        全体原子的力 / forces, all atoms  ||F_new - F_ref|| / ||F_ref||
        配体原子的力 / forces, ligand     同上，只取相互作用组里的原子 / the same over the atoms of
                                         the interaction groups only
    """
    edge = demo3.build_edge(padding_nm=1.5, charges="auto", windows=3, workdir=None)
    positions = edge["positions"]
    reference = without_long_range_corrections(edge["system_xml"])
    # 在某个相互作用组的第一个原子集合里出现过的原子，也就是配体原子。
    # The atoms that appear in the first atom set of some interaction group, i.e. the ligand
    # atoms.
    group_atoms = sorted(
        {
            a
            for f in reference.getForces()
            if type(f) is mm.CustomNonbondedForce
            for g in range(f.getNumInteractionGroups())
            for a in f.getInteractionGroupParameters(g)[0]
        }
    )
    # 这个集合必须是"配体"而不是空集或整个体系，否则第三个判据就不是它该有的意思（本机实测 16 个）。
    # The set has to be the ligand, not empty and not the whole System, or the third criterion
    # would not mean what it should (16 atoms measured here).
    assert 0 < len(group_atoms) < 100
    # 参考值每个状态只算一次，两种掩码共用。
    # The reference values are computed once per state and shared by both masks.
    expected = [energy_forces(reference, positions, params) for params in edge["states"]]

    for mask in ("flags", "classes"):
        system = fused_system(reference, mask)
        worst_e = worst_f = worst_ligand = 0.0
        for params, (e_ref, f_ref) in zip(edge["states"], expected, strict=True):
            e_new, f_new = energy_forces(system, positions, params)
            worst_e = max(worst_e, abs(e_new - e_ref) / max(abs(e_ref), 1.0))
            worst_f = max(worst_f, np.linalg.norm(f_new - f_ref) / np.linalg.norm(f_ref))
            worst_ligand = max(
                worst_ligand,
                np.linalg.norm((f_new - f_ref)[group_atoms]) / np.linalg.norm(f_ref[group_atoms]),
            )
        print(
            "mask=%-7s  largest relative differences: energy %.1e, forces (all atoms) %.1e, "
            "forces (ligand atoms) %.1e" % (mask, worst_e, worst_f, worst_ligand)
        )
        assert worst_e < TOLERANCE and worst_f < TOLERANCE and worst_ligand < TOLERANCE

    # 只是告诉读者官方规则（mask="auto"）在这个体系上选了哪种掩码；不做断言（选的是哪一种会打印出来：
    # 给 pytest 加 -s，或者直接运行本文件就能看到）。
    # Information for the reader only: which mask the official rule (mask="auto") picks for this
    # System; nothing is asserted (the choice is printed: run pytest with -s, or run this file
    # directly, to see it).
    auto = cupo_alchemy.build_fused_definition(
        mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(reference))
    )[0]
    print("the official rule (mask='auto') chooses:", auto.getName())


def test_a_dropped_interaction_group_is_detected() -> None:
    """反向测试：故意清空一个相互作用组，力的差别必须超过 1e-10，即上面的判据能发现这种错误。
    Negative test: with one interaction group emptied on purpose the force difference must exceed
    1e-10, i.e. the criteria above do notice such an error.

    在中间那个 lambda 状态（3 个状态里的第 2 个，lambda = 0.5）上做：softcore 项在端点之间才起
    作用。本机实测的差是 9.3e-4。
    Done at the middle lambda state (the second of 3, lambda = 0.5): the soft-core term acts
    between the end states only. The difference measured here is 9.3e-4.
    """
    edge = demo3.build_edge(padding_nm=1.5, charges="auto", windows=3, workdir=None)
    positions, params = edge["positions"], edge["states"][1]
    reference = without_long_range_corrections(edge["system_xml"])
    broken = without_long_range_corrections(edge["system_xml"])
    custom = next(f for f in broken.getForces() if type(f) is mm.CustomNonbondedForce)
    groups = [
        custom.getInteractionGroupParameters(g) for g in range(custom.getNumInteractionGroups())
    ]
    largest = max(range(len(groups)), key=lambda g: len(groups[g][0]) * len(groups[g][1]))
    # 清空原子对最多的那个组。按大小而不是按编号来选，这个反例就不依赖 OpenFE 给相互作用组排的
    # 顺序。
    # Empty the group with the most pairs. Chosen by size and not by index, so that this
    # counter-example does not depend on the order in which OpenFE lists the interaction groups.
    custom.setInteractionGroupParameters(largest, [], [])
    e_ref, f_ref = energy_forces(reference, positions, params)
    system = fused_system(broken, "classes")
    e_new, f_new = energy_forces(system, positions, params)
    difference = np.linalg.norm(f_new - f_ref) / np.linalg.norm(f_ref)
    print(
        "with one group dropped the force difference is %.1e (must exceed the tolerance %.0e)"
        % (difference, TOLERANCE)
    )
    assert difference > TOLERANCE


# 不经过 pytest 直接运行：两个测试依次执行，都通过才打印 PASS（失败时以 AssertionError 结束）。
# Run directly, without pytest: both tests in turn, and PASS is printed only when both pass (a
# failure ends with an AssertionError).
if __name__ == "__main__":
    test_fused_expression_matches_two_force_system()
    test_a_dropped_interaction_group_is_detected()
    print("PASS")
