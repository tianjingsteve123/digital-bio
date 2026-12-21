#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
cupo_sim.py -- cuPotential OpenMM 插件的"模拟器" / a SIMULATOR of the cuPotential OpenMM plugin
================================================================================================

!! 这不是 NVIDIA 的软件，也不是 cuPotential。 !!
!! This is NOT NVIDIA software and it is NOT cuPotential. !!

[中文]
用途
    在没有 NVIDIA GPU 的机器上（例如 Mac）走通本项目的控制流。它模仿 ``nv_openmm_plugin`` 0.3.5
    的 Python 接口（构造函数、方法名、拒绝条件），而所有数值都由原版 OpenMM 计算。因此：
      * 可以用它检查脚本的控制流：力替换、积分器 / 恒压器的选择、lambda 更新、回退逻辑；
      * 绝对不能用它得到任何性能或精度的结论：模拟器里的 "ON" 就是原版 OpenMM，速度与 "OFF"
        相同，数值也是原版的；
      * 它的产物处处带标记：默认写到 results_simulated/（里面有 SIMULATED_NOT_CUPOTENTIAL.txt），
        JSON 里 environment.simulated 为 true，图上有 "SIMULATED" 水印。

什么时候会用到
    只有命令行加 ``--simulate``、或设置环境变量 ``CUPO_SIMULATE=1`` 时，cupo_common.load_plugin
    才返回本模块来代替真实插件；它从不悄悄切换。在装有 NVIDIA GPU 和真实插件的机器上不需要
    这个文件：那里的三个 demo 默认都用真实插件；.vscode 里的任务和运行配置也没有一个使用
    模拟器。

怎么运行
    它是被导入的模块，不是脚本。经由 demo 使用，例如：
        bash in_env.sh python demo1_simple_md.py --simulate
    直接运行 ``python cupo_sim.py`` 只打印这段说明。
    依赖只有 OpenMM；cupo_common 是可选的（见 unsupported_constraints）。不读写文件，不设置环境
    变量，不创建 Context；它返回的力、积分器、恒压器都是原版 OpenMM 的对象。

模拟器怎样冒充插件（读懂本文件的三个要点）
    1. 力。nv.NonbondedForce(source) 返回 source 的一份原版副本，用力的名字做标记：
       "nv.NonbondedForce[sim]"，显式给了 box safety 时再加 ";boxSafety=<值>"。名字随 System 一起
       序列化，所以 is_plugin_force / box_safety / check_context 都只认名字。
    2. 截断表达式。setCutoffInteraction 用两个原版力拼出同一个哈密顿量：本力，加一个承载表达式
       的 CustomNonbondedForce（"companion"）。companion 存在 Python 属性 _sim_companions 里，由
       cupo_common.add_plugin_force 和本力一起加进 System。
    3. 创建 Context 时的检查。真实插件在创建 Context 时自己检查；模拟器要调用方显式调用
       check_context()（cupo_common 和 demo1 都这样做）。
    注意：改写过的 getter 和 _sim_* 属性只在构造时返回的那个 Python 对象上。力加进 System 之后
    再用 system.getForce(i) 取回来，得到的是新的代理对象，只剩名字这一个标记。

实测过什么（2026-11-26，OpenMM 的 Reference 平台，纯 CPU，2,094 个原子的 TIP3P 水盒子）
    用普通 LJ 表达式调用 setCutoffInteraction 之后，"本力 + companion"的势能与原版力相比：
        定义对象或关键字形式，不保留尾部修正         相对差 8.6e-16（对照：关掉长程修正的原版力）
        定义对象，preserveDispersionCorrection=True   相对差 0（对照：带长程修正的原版力）
        关键字形式，tailCorrection=True               相对差 3.5e-9（对照同上）
    这只说明模拟器内部自洽，不涉及真实插件的数值。

[English]
Purpose
    Exercises the control flow of this project on a machine without an NVIDIA GPU (a Mac, for
    example). It mirrors the Python surface of ``nv_openmm_plugin`` 0.3.5 (constructors, method
    names, refusals) while stock OpenMM does all the numerics. Therefore:
      * use it to check control flow: the force swap, integrator / barostat selection, live
        lambda updates and the fallbacks;
      * never use it for a statement about performance or accuracy: a simulated "ON" arm IS
        stock OpenMM, with the speed of "OFF" and stock numbers;
      * everything it produces is marked: output goes to results_simulated/ by default (which
        holds SIMULATED_NOT_CUPOTENTIAL.txt), environment.simulated is true in the JSON, and the
        figures carry a "SIMULATED" watermark.

When it is used
    Only with ``--simulate`` on the command line, or with the environment variable
    ``CUPO_SIMULATE=1``, does cupo_common.load_plugin return this module in place of the real
    plugin; it is never switched on silently. On a machine with an NVIDIA GPU and the real plugin
    this file is not needed: the three demos use the real plugin by default there; no task or
    launch configuration in .vscode uses the simulator either.

How to run
    It is a module to import, not a script. Use it through a demo, for example:
        bash in_env.sh python demo1_simple_md.py --simulate
    Running ``python cupo_sim.py`` directly only prints this text.
    It depends on OpenMM alone; cupo_common is optional (see unsupported_constraints). It reads
    and writes no file, sets no environment variable and creates no Context; the forces,
    integrators and barostats it returns are stock OpenMM objects.

How the simulator stands in for the plugin (three points that explain this file)
    1. The force. nv.NonbondedForce(source) returns a stock copy of source that is tagged
       through its name: "nv.NonbondedForce[sim]", followed by ";boxSafety=<value>" when a box
       safety factor was given explicitly. The name is serialised with the System, which is why
       is_plugin_force / box_safety / check_context go by the name alone.
    2. The cutoff expression. setCutoffInteraction assembles the same Hamiltonian from two stock
       forces: this force plus a CustomNonbondedForce that carries the expression (the
       "companion"). The companion is kept in the Python attribute _sim_companions, and
       cupo_common.add_plugin_force adds it to the System together with this force.
    3. The checks at Context creation. The real plugin makes them itself when a Context is
       created; with the simulator the caller has to call check_context() explicitly (cupo_common
       and demo1 do).
    Note: the shadowed getters and the _sim_* attributes exist on the Python object returned by
    the constructor only. Once the force is in a System, system.getForce(i) hands out a fresh
    proxy object, and the name is the one mark that is left.

What was measured (2026-11-26, OpenMM's Reference platform, CPU only, a TIP3P water box of 2,094
atoms)
    After setCutoffInteraction with the ordinary LJ expression, the potential energy of "this
    force + companion" against the stock force:
        definition object or bulk form, tail not preserved    relative difference 8.6e-16
                                                              (against the stock force without
                                                              its long-range correction)
        definition object, preserveDispersionCorrection=True  relative difference 0 (against
                                                              the stock force with it)
        bulk form, tailCorrection=True                        relative difference 3.5e-9 (same
                                                              reference)
    This shows that the simulator is consistent with itself; it says nothing about the numerics
    of the real plugin.

模仿的接口 / mirrored surface (cuPotential v0.3.5: plugins/openmm/python/nv_openmm_plugin/__init__.py,
cpp/swig/NvPlugin.i, cpp/openmmapi/include/nvopenmm/*.h):
    nv.NonbondedForce(source[, boxSafetyFactor[, method]])       positional, as in SWIG
    nv.NonbondedForce.AutoBoxSafety / DefaultNPTBoxSafety / PME / Prolate
    force.setCutoffInteraction(interaction=None, preserveDispersionCorrection=None, *,
                               expression=None, parameterNames=None, particleParameters=None,
                               globalParameters=None, tailCorrection=None)
    force.setDispersionCorrectionFollowsParameters(bool), force.hasCutoffExpression()
    nv.LangevinMiddleIntegrator(temperature, friction, stepSize, comFrequency=100, seed=0)
    nv.MonteCarloBarostat(pressure, temperature, frequency=25, seed=0)

与真实插件的已知差别 / known differences from the real plugin:
  * 真实的 nv.NonbondedForce 只继承 openmm.Force（NonbondedForce.h）：
    ``isinstance(f, openmm.NonbondedForce)`` 为 False，getter 返回不带单位的 float，力的名字沿用
    source 的名字。这里返回的是带标记的原版 NonbondedForce，并把最容易被误用的几个 getter 改成
    与真实插件一致。
    The real force derives from openmm.Force only (NonbondedForce.h):
    isinstance(..., openmm.NonbondedForce) is False, the getters return bare floats and the force
    keeps the name of source. Here a tagged stock force is returned and the getters most likely
    to be misused are shadowed to behave like the real ones.
  * method（PME / Prolate）和 setDispersionCorrectionFollowsParameters() 的值只被记下来、原样
    返回，不改变任何数值：模拟器里静电永远是原版 PME，色散修正永远按原版的规则计算。
    The method (PME / Prolate) and the value of setDispersionCorrectionFollowsParameters() are
    recorded and returned, and change no number: in the simulator electrostatics is always stock
    PME and the dispersion correction always follows stock rules.
  * 盒子小于 3 倍截断：按上游测试 tests/test_device_fault_help.py 里的说明，真实插件的这类主机端
    错误（"a box below the grid minimum"）是打印 FATAL 并中止进程。本项目没有去复现（demo 在
    创建 Context 之前就把这种盒子拒绝了）；模拟器抛出异常。
    A box below 3 cutoffs: according to upstream's tests/test_device_fault_help.py the real plugin
    treats host-side failures of this kind ("a box below the grid minimum") by printing FATAL and
    aborting the process. Not reproduced by this project (the demos refuse such a box before any
    Context is created); the simulator raises an exception.
  * seed=0：真实插件会去读环境变量 CUPO_OPENMM_PLUGIN_RNG_SEED；模拟器不读，只是不设种子。
    seed=0: the real plugin consults the environment variable CUPO_OPENMM_PLUGIN_RNG_SEED; the
    simulator does not and simply sets no seed.
  * 拒绝信息：多数与上游逐字相同（2026-11-26 对照 v0.3.5 的源码核对过：构造函数里的 box safety、
    源力的方法、分裂方式、Ewald 容差；setCutoffInteraction 的行数 / 粒子数 / 截断 / 尾部修正检查；
    恒压器个数；有恒压器时的 box safety；双精度；CCMA 约束）。其余几条是意思相同的简写：固定的
    alpha / 网格、exclusions、参数名重复、行宽、表达式定义里不支持的特性。
    Refusal texts: most are verbatim upstream's (compared with the v0.3.5 source on 2026-11-26:
    in the constructor the box safety factor, the method of the source, the splitting and the
    Ewald tolerance; the row-count / particle-count / cutoff / tail checks of
    setCutoffInteraction; the barostat count; the box safety factor under a barostat; double
    precision; the CCMA constraints). The remaining ones are paraphrases with the same meaning:
    a pinned alpha / mesh, the exclusions, a duplicate parameter name, the row width, the
    unsupported features of an expression definition.
  * 不模拟 / not emulated: 其他构造方式（CustomNonbondedForce 源、表达式字符串、逐粒子手工组装）、
    addExpressionTailCorrection()、lattice-sum editing、带截断表达式的 LJPME 源、C2 Prolate 的
    数值、表达式的 FP32 运算、CUDA graph。
    the other ways of constructing a force (a CustomNonbondedForce source, an expression string,
    assembling particle by particle), addExpressionTailCorrection(), lattice-sum editing, LJPME
    sources with a cutoff expression, C2 Prolate numerics, FP32 expression arithmetic, CUDA
    graphs.
"""

from __future__ import annotations

import math
import types
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

import openmm as mm
from openmm import unit

# "+sim" 后缀让任何打印版本号的地方都能一眼看出这不是真实插件。
# The "+sim" suffix makes every place that prints the version show that this is not the real
# plugin.
__version__ = "0.3.5+sim"
# cupo_common.is_simulator() 靠这个标记区分模拟器和真实插件。
# cupo_common.is_simulator() tells the simulator from the real plugin by this flag.
IS_SIMULATOR = True

# 插件唯一接受的 Ewald 容差：NonbondedForce::ForceErrorTolerance（NonbondedForce.h），无量纲。
# The only Ewald tolerance the plugin accepts: NonbondedForce::ForceErrorTolerance
# (NonbondedForce.h), dimensionless.
EWALD_TOLERANCE = 5e-4
# 盒子每个方向的宽度至少是截断的这么多倍：元胞列表每个方向至少要 3 个格子（上游测试
# test_plugin_vs_stock.py："at least 3 cells per axis"）。
# Every box width has to be at least this many cutoffs: the cell list needs at least 3 cells per
# axis (upstream's test_plugin_vs_stock.py: "at least 3 cells per axis").
MIN_BOX_IN_CUTOFFS = 3.0
# 写在力的名字里的标记。_EXPR_TAG 以 _FORCE_TAG 开头，所以 is_plugin_force() 要把它单独排除。
# The tags written into force names. _EXPR_TAG starts with _FORCE_TAG, which is why
# is_plugin_force() has to exclude it explicitly.
_FORCE_TAG = "nv.NonbondedForce[sim]"
_EXPR_TAG = "nv.NonbondedForce[sim]:cutoff-expression"
_BAROSTAT_TAG = "nv.MonteCarloBarostat[sim]"
# 本模块造出来的积分器的 id()。积分器没有名字可以做标记，所以登记对象的 id；对象被回收时由
# weakref.finalize 把它的 id 删掉（见 LangevinMiddleIntegrator）。
# id() of the integrators made by this module. An integrator has no name to carry a tag, so the
# id of the object is registered; weakref.finalize removes it when the object is collected (see
# LangevinMiddleIntegrator).
_SIM_INTEGRATORS: set[int] = set()


class CuPotentialSimError(Exception):
    """转换或 setter 被拒绝。真实插件的 SWIG 包装把 C++ 异常变成普通的 Exception，
    所以调用方应当写 ``except Exception``。
    Refusal at conversion or in a setter. The real SWIG wrapper turns C++ exceptions into a
    plain Exception, so callers should write ``except Exception``."""


class CuPotentialSimContextError(mm.OpenMMException):
    """创建 Context 时被拒绝（真实插件此处抛 OpenMMException）。只由 check_context() 抛出。
    Refusal at Context creation (an OpenMMException on the real plugin as well). Raised by
    check_context() only."""


def _copy(force: Any) -> Any:
    """返回 OpenMM 对象的一份独立副本（经由 XML 序列化），类型与原对象相同；原对象不变。
    Return an independent copy of an OpenMM object (through XML serialisation), of the same type;
    the original is left untouched.

    副本是全新的 Python 对象：原对象上的 Python 属性（例如 _sim_companions）不会跟过来。
    The copy is a new Python object: Python attributes of the original (_sim_companions, for
    example) do not come along."""
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force))


def _value(x: Any, u: unit.Unit) -> float:
    """把 x 变成以 u 为单位的 float；x 不带单位时认为它已经是 u 这个单位。
    Return x as a bare float in unit u; an x without a unit is taken to be in u already."""
    return x.value_in_unit(u) if unit.is_quantity(x) else float(x)


# ------------------------------------------------------------------------- NonbondedForce
class NonbondedForce:
    """``nv.NonbondedForce`` 的工厂：``NonbondedForce(source, ...)`` 返回的不是本类的实例，而是
    source 的一份带标记的原版 ``openmm.NonbondedForce`` 副本。
    Factory mirroring ``nv.NonbondedForce``: ``NonbondedForce(source, ...)`` does not return an
    instance of this class but a tagged stock ``openmm.NonbondedForce`` copy of source.

    为什么是工厂而不是子类：返回原版的力，它才能直接加进 System、在任何平台上求值，这正是
    模拟器的用处。类属性是插件的常量，数值与 NonbondedForce.h / NvPlugin.i 相同。
    Why a factory and not a subclass: only a stock force can be added to a System and evaluated
    on any platform as it is, which is the whole point of the simulator. The class attributes are
    the plugin's constants, with the values of NonbondedForce.h / NvPlugin.i."""

    # AutoBoxSafety 不是一个系数，而是"请在创建 Context 时替我选"：没有起作用的恒压器时选 1.0，
    # 有时选 DefaultNPTBoxSafety（NonbondedForce.h）。系数是盒子边长方向的余量，无量纲。
    # AutoBoxSafety is not a factor but a request to choose one at Context creation: 1.0 without
    # an active barostat, DefaultNPTBoxSafety with one (NonbondedForce.h). The factor is linear
    # headroom of the box and dimensionless.
    AutoBoxSafety: float = 0.0
    DefaultNPTBoxSafety: float = 1.15
    # 静电分裂方式；这三个数是插件的枚举值，和原版 OpenMM 的 NonbondedMethod 枚举不是一回事
    # （原版的 PME 是 4）。在真实插件上，按上游头文件 NonbondedForce.h 的说明：PME 分裂在数值上
    # 就是 OpenMM 自己的 PME（"same alpha, same mesh, same rounding"），要和原版平台对比时该选
    # 它；PME 和 Prolate 表示同一个库仑相互作用，但有限网格误差不同，所以两者不必一致到浮点
    # 舍入的程度。它们各自离 OFF 多远，demo2 每次运行都记在结果文件的 accuracy 里。在模拟器里
    # 两者没有任何数值差别。
    # The electrostatics splitting. These three numbers are the plugin's enum values, not the
    # NonbondedMethod enum of stock OpenMM (where PME is 4). On the real plugin, according to
    # upstream's header NonbondedForce.h, the PME splitting is numerically what OpenMM's own PME
    # does ("same alpha, same mesh, same rounding") and is the one to ask for when the point is a
    # comparison with the stock platform; PME and Prolate represent the same Coulomb interaction
    # with different finite-mesh errors, so they need not agree to floating-point roundoff. How
    # far each is from OFF is recorded by every run of demo2 under accuracy in its results file.
    # In the simulator the two differ in no number at all.
    PME: int = 0  # Ewald 分裂 / Ewald splitting
    Prolate: int = 1  # C2 Prolate 分裂，插件的默认值 / C2 Prolate splitting, the plugin default
    CutoffPeriodic: int = 2  # 仅用于 Custom 表达式 / Custom expressions only

    def __new__(
        cls,
        source: mm.NonbondedForce,
        boxSafetyFactor: float = AutoBoxSafety,
        method: int = Prolate,
    ) -> mm.NonbondedForce:
        """按真实插件的规则检查 source，然后返回它的带标记副本；source 本身不变。
        Check source by the rules of the real plugin, then return a tagged copy of it; source
        itself is not modified.

        source           PME 或 LJPME 的原版力，Ewald 容差正好是 5e-4，没有固定 alpha / 网格
                         （固定的 alpha 只有等于由截断推出的默认值时才接受）。
                         a stock PME or LJPME force with an Ewald tolerance of exactly 5e-4 and no
                         pinned alpha / mesh (a pinned alpha is accepted only when it equals the
                         default derived from the cutoff).
        boxSafetyFactor  AutoBoxSafety，或 >= 1.0 的数（无量纲）。
                         AutoBoxSafety, or a number >= 1.0 (dimensionless).
        method           PME 或 Prolate（插件的枚举值，不是原版 OpenMM 的）。
                         PME or Prolate (the plugin's enum values, not stock OpenMM's).
        不满足时抛 CuPotentialSimError；source 不是 openmm.NonbondedForce 时抛 TypeError。检查的
        顺序和上游的构造函数相同（NonbondedForce.cpp）。
        Raises CuPotentialSimError when a rule is broken, TypeError when source is not an
        openmm.NonbondedForce. The checks run in the order of upstream's constructor
        (NonbondedForce.cpp).

        返回的副本 / the returned copy:
          * 名字是标记 "nv.NonbondedForce[sim]"，显式给了系数时加 ";boxSafety=<%g 格式的值>"。
            Its name is the tag "nv.NonbondedForce[sim]", plus ";boxSafety=<value in %g format>"
            when a factor was given explicitly.
          * 多了插件才有的方法：setCutoffInteraction、hasCutoffExpression、
            addExpressionTailCorrection、set/getDispersionCorrectionFollowsParameters、
            getBoxSafetyFactor（返回传进来的值，包括 AutoBoxSafety 这个哨兵值）。
            It gains the plugin-only methods: setCutoffInteraction, hasCutoffExpression,
            addExpressionTailCorrection, set/getDispersionCorrectionFollowsParameters and
            getBoxSafetyFactor (which returns what was passed in, the sentinel AutoBoxSafety
            included).
          * 四个 getter 改成与真实插件一致：getNonbondedMethod 返回插件的枚举值；
            getCutoffDistance / getSwitchingDistance 返回以 nm 计的 float；getParticleParameters(i)
            返回 [电荷 (e), sigma (nm), epsilon (kJ/mol)] 三个 float。其余的 getter 仍是原版的，
            返回带单位的量。
            Four getters behave like the real class: getNonbondedMethod returns the plugin's enum
            value; getCutoffDistance / getSwitchingDistance return a float in nm;
            getParticleParameters(i) returns three floats [charge (e), sigma (nm), epsilon
            (kJ/mol)]. All other getters remain stock and return Quantities."""
        if boxSafetyFactor != cls.AutoBoxSafety and boxSafetyFactor < 1.0:
            raise CuPotentialSimError(
                "NonbondedForce: box safety factor must be >= 1.0, "
                "or AutoBoxSafety to have it chosen from the System"
            )
        if not isinstance(source, mm.NonbondedForce):
            raise TypeError(
                "the simulator converts only an openmm.NonbondedForce source "
                "(the real plugin also accepts CustomNonbondedForce and expressions)"
            )
        stock_method = source.getNonbondedMethod()
        if stock_method == mm.NonbondedForce.CutoffPeriodic:
            raise CuPotentialSimError(
                "NonbondedForce: Standard conversion requires a PME source; "
                "use CustomNonbondedForce with an explicit cutoff expression"
            )
        if stock_method not in (mm.NonbondedForce.PME, mm.NonbondedForce.LJPME):
            raise CuPotentialSimError(
                "NonbondedForce: only PME or LJPME source forces are supported"
            )
        if method not in (cls.PME, cls.Prolate):
            raise CuPotentialSimError("NonbondedForce: unsupported electrostatics method")
        if source.getEwaldErrorTolerance() != EWALD_TOLERANCE:
            raise CuPotentialSimError(
                "NonbondedForce: only an Ewald error tolerance of 5e-4 is supported by the current "
                "mesh-sizing policies for both PME and C2 Prolate. Call setEwaldErrorTolerance(5e-4) "
                "on the source force."
            )
        alpha, nx, ny, nz = source.getPMEParameters()
        alpha = _value(alpha, unit.nanometer**-1)
        # 由截断和容差推出的默认 alpha (1/nm)，和 OpenMM 自己的算法、上游构造函数里的公式相同。
        # 固定的 alpha 只要和它相差不超过 1e-9（相对值，容许序列化的舍入）就不算"固定"。
        # The default alpha (1/nm) derived from cutoff and tolerance: the formula of OpenMM itself
        # and of upstream's constructor. A pinned alpha within 1e-9 of it (relative, which allows
        # for the rounding of serialisation) does not count as pinned.
        derived = math.sqrt(-math.log(2.0 * EWALD_TOLERANCE)) / _value(
            source.getCutoffDistance(), unit.nanometer
        )
        if alpha and abs(alpha - derived) > 1e-9 * derived:
            raise CuPotentialSimError(
                "NonbondedForce: the source force pins an Ewald alpha; call "
                "setPMEParameters(0, 0, 0, 0) on the source force"
            )
        if nx or ny or nz:
            raise CuPotentialSimError(
                "NonbondedForce: the source force pins a PME mesh; call "
                "setPMEParameters(0, 0, 0, 0) on the source force"
            )
        clone = _copy(source)
        clone.setName(
            _FORCE_TAG
            if boxSafetyFactor == cls.AutoBoxSafety
            else "%s;boxSafety=%g" % (_FORCE_TAG, boxSafetyFactor)
        )
        stock = mm.NonbondedForce
        # 以下都是挂在这一个 Python 对象上的属性：_sim_companions 是承载表达式的 companion 力
        # （没有表达式时为空），_sim_method 和 _sim_follow 只是记下来的设置。
        # Everything below is an attribute of this one Python object: _sim_companions holds the
        # companion force that carries the expression (empty without one); _sim_method and
        # _sim_follow are settings that are merely remembered.
        clone._sim_companions = []
        clone._sim_method = method
        # 插件的默认值是 True，从原版力转换之后也是（NonbondedForce.h）。
        # True is the plugin default, also after conversion from a stock force (NonbondedForce.h).
        clone._sim_follow = True
        clone.setCutoffInteraction = types.MethodType(_set_cutoff_interaction, clone)
        clone.hasCutoffExpression = lambda: bool(clone._sim_companions)
        clone.addExpressionTailCorrection = types.MethodType(_add_expression_tail, clone)
        clone.setDispersionCorrectionFollowsParameters = lambda flag: setattr(
            clone, "_sim_follow", bool(flag)
        )
        clone.getDispersionCorrectionFollowsParameters = lambda: clone._sim_follow
        clone.getBoxSafetyFactor = lambda: float(boxSafetyFactor)
        # 改成与真实插件一致的 getter。调用方如果按真实插件的写法把返回值当作 float 用，在模拟器上
        # 也不会出错。实例属性盖住了类的方法，所以原版的实现要通过类来调用（stock.xxx(clone)）。
        # Getters that behave like the real class, so that a caller who treats the return value as
        # a float, as the real plugin allows, does not break on the simulator. The instance
        # attributes shadow the methods of the class, hence the stock implementations are reached
        # through the class (stock.xxx(clone)).
        clone.getNonbondedMethod = lambda: method
        clone.getCutoffDistance = lambda: _value(stock.getCutoffDistance(clone), unit.nanometer)
        clone.getSwitchingDistance = lambda: _value(
            stock.getSwitchingDistance(clone), unit.nanometer
        )
        clone.getParticleParameters = lambda i: [
            _value(x, u)
            for x, u in zip(
                stock.getParticleParameters(clone, i),
                (unit.elementary_charge, unit.nanometer, unit.kilojoule_per_mole),
            )
        ]
        return clone


# 真实插件里也是同一个类的别名 / an alias of the same class in the real plugin too
CustomNonbondedForce = NonbondedForce

# OpenMM 的五次 switching 函数，写成表达式：r 超过 rs 时是 1 - 10x^3 + 15x^4 - 6x^5，否则是 1；
# {x} = (r - rs) / (rc - rs)。{rs:.17g} 用 17 位有效数字，双精度数写成文本再读回来不走样。
# OpenMM's quintic switching function as an expression: 1 - 10x^3 + 15x^4 - 6x^5 beyond rs and 1
# below; {x} = (r - rs) / (rc - rs). {rs:.17g} writes 17 significant digits, so that a double
# survives the round trip through text unchanged.
_SWITCH = "select(step(r-({rs:.17g})),1-10*{x}^3+15*{x}^4-6*{x}^5,1)"


def _add_expression_tail(self: mm.NonbondedForce, definition: mm.CustomNonbondedForce) -> NoReturn:
    """``addExpressionTailCorrection`` 的占位：模拟器不模拟它，总是抛 NotImplementedError。
    Placeholder for ``addExpressionTailCorrection``: not emulated, always raises
    NotImplementedError.

    self 是 NonbondedForce() 返回的副本，definition 是调用方给的尾部修正定义；两者都不被使用。
    留着这个方法是为了让调用它的代码得到一条说得清原因的错误，而不是 AttributeError。
    self is the copy returned by NonbondedForce() and definition the tail definition given by the
    caller; neither is used. The method exists so that code calling it gets an error that names
    the reason instead of an AttributeError."""
    raise NotImplementedError(
        "模拟器不模拟 addExpressionTailCorrection()（只有打开 OpenFE 的 use_dispersion_correction 才会用到）。"
        " / the simulator does not emulate addExpressionTailCorrection() (needed only when "
        "OpenFE's use_dispersion_correction is switched on)."
    )


def _set_cutoff_interaction(
    self: mm.NonbondedForce,
    interaction: mm.CustomNonbondedForce | None = None,
    preserveDispersionCorrection: bool | None = None,
    *,
    expression: str | None = None,
    parameterNames: Sequence[str] | None = None,
    particleParameters: Sequence[Sequence[float]] | None = None,
    globalParameters: Mapping[str, float] | None = None,
    tailCorrection: bool | None = None,
) -> None:
    """模仿 Standard 模式下的 ``nv.NonbondedForce.setCutoffInteraction``：就地修改 self，并把承载
    表达式的 companion 力存进 ``self._sim_companions``。
    Emulation of ``nv.NonbondedForce.setCutoffInteraction`` in Standard mode: modifies self in
    place and stores the companion force that carries the expression in ``self._sim_companions``.

    两种给法，不能混用 / two forms, never mixed:
      interaction=<openmm.CustomNonbondedForce>                      定义对象 / a definition object
      expression=..., parameterNames=..., particleParameters=...     关键字形式 / the bulk form
    本项目只用第一种（cupo_alchemy.fuse_hybrid_nonbonded）；第二种是照上游接口补齐的。
    This project uses the first form only (cupo_alchemy.fuse_hybrid_nonbonded); the second is
    there to complete upstream's interface.

    参数 / parameters:
      interaction         定义对象：周期性截断、截断与本力相同、粒子数相同、exclusions 正好是本力的
                          exception 对；不能有 interaction groups、表格函数、computed values 或
                          能量的参数导数。它不会被修改（内部用的是副本）。
                          The definition: periodic cutoff, the cutoff of this force, the same
                          number of particles, exclusions equal to the exception pairs of this
                          force; no interaction groups, tabulated functions, computed values or
                          energy parameter derivatives. It is not modified (a copy is used).
      preserveDispersionCorrection  True = 保留本力原生 LJ 的解析长程修正；None 当作 False。
                          True = keep the native analytic LJ tail of this force; None counts as
                          False.
      expression          关键字形式的能量表达式（OpenMM 的 CustomNonbondedForce 语法）。
                          The energy expression of the bulk form (OpenMM's CustomNonbondedForce
                          syntax).
      parameterNames      逐粒子参数的名字，不能重复。 / Names of the per-particle parameters, no
                          duplicates.
      particleParameters  每个粒子一行，行内按 parameterNames 的顺序给数值（不带单位的数，单位随
                          表达式而定）；行数必须等于粒子数，数值必须有限。
                          One row per particle with the values in the order of parameterNames
                          (bare numbers, in whatever units the expression expects); as many rows
                          as particles, finite values only.
      globalParameters    {全局参数名: 默认值}，可省略。 / {global parameter name: default value},
                          optional.
      tailCorrection      True = 给表达式本身加一项均匀的长程修正；不能和
                          preserveDispersionCorrection 同时为 True。None 当作 False。
                          True = add a homogeneous long-range correction for the expression
                          itself; not together with preserveDispersionCorrection. None counts as
                          False.
    被拒绝时抛 CuPotentialSimError 或 TypeError；模拟器没有实现的组合抛 NotImplementedError。
    Raises CuPotentialSimError or TypeError for a refusal, NotImplementedError for a combination
    the simulator does not implement.

    真实插件 / real plugin: 表达式取代本力中所有"普通 LJ 对相互作用"；库仑、exceptions 及其
    offsets 保留；所有项在一次对遍历里求值。preserveDispersionCorrection=True 时保留原生 LJ
    的解析长程修正。
    The expression replaces ALL ordinary LJ pair interactions of this force; Coulomb,
    exceptions and their offsets stay; everything is evaluated in one pair traversal. With
    preserveDispersionCorrection=True the native analytic LJ tail is kept.

    模拟器 / simulator: 用两个原版力拼出同一个哈密顿量 —— 本力 + 一个承载表达式的
    CustomNonbondedForce（"companion"）。请用 ``cupo_common.add_plugin_force`` 把它们一起加入 System。
    再次调用会把上一次的 companion 换掉。
    The same Hamiltonian is assembled from two stock forces: this one plus a stock
    CustomNonbondedForce carrying the expression (the "companion"). Add both to a System with
    ``cupo_common.add_plugin_force``. Calling again replaces the companion of the previous call.
    """
    # 实例上的 getter 已被改写成返回 float 的版本，这里要原版的行为，所以一律通过类来调用。
    # The getters of the instance are shadowed by float-returning ones; stock behaviour is wanted
    # here, so every call goes through the class.
    nb = mm.NonbondedForce
    n = nb.getNumParticles(self)
    bulk = (expression, parameterNames, particleParameters, globalParameters, tailCorrection)
    if interaction is not None and any(v is not None for v in bulk):
        raise TypeError("interaction cannot be combined with bulk expression arguments")
    if nb.getNonbondedMethod(self) == mm.NonbondedForce.LJPME:
        raise NotImplementedError(
            "the simulator does not emulate cutoff expressions on an LJPME force"
        )
    exceptions = {
        tuple(sorted(nb.getExceptionParameters(self, k)[:2]))
        for k in range(nb.getNumExceptions(self))
    }
    preserve = bool(preserveDispersionCorrection)
    switched = nb.getUseSwitchingFunction(self)
    rc = _value(nb.getCutoffDistance(self), unit.nanometer)
    rs = _value(nb.getSwitchingDistance(self), unit.nanometer)

    if interaction is not None:
        if not isinstance(interaction, mm.CustomNonbondedForce):
            raise TypeError("the simulator accepts an openmm.CustomNonbondedForce definition here")
        # getattr 兜底：给 CustomNonbondedForce 没有 getNumComputedValues 的 OpenMM 版本用。
        # The getattr fallback is for an OpenMM whose CustomNonbondedForce has no
        # getNumComputedValues.
        if (
            interaction.getNumInteractionGroups()
            or interaction.getNumTabulatedFunctions()
            or interaction.getNumEnergyParameterDerivatives()
            or getattr(interaction, "getNumComputedValues", lambda: 0)()
        ):
            raise CuPotentialSimError(
                "CutoffInteraction: interaction groups, tabulated functions, computed "
                "values and energy parameter derivatives are unsupported"
            )
        custom = _copy(interaction)
        if custom.getNumParticles() != n:
            raise CuPotentialSimError(
                "NonbondedForce: cutoff expression particle count must match the base force"
            )
        if (
            custom.getNonbondedMethod() != mm.CustomNonbondedForce.CutoffPeriodic
            or abs(_value(custom.getCutoffDistance(), unit.nanometer) - rc) > 1e-12
        ):
            raise CuPotentialSimError(
                "NonbondedForce: cutoff expression must share the base cutoff"
            )
        if {
            tuple(sorted(custom.getExclusionParticles(k))) for k in range(custom.getNumExclusions())
        } != exceptions:
            raise CuPotentialSimError(
                "NonbondedForce: cutoff expression exclusions must equal the exception pairs"
            )
        if preserve and custom.getUseLongRangeCorrection():
            raise CuPotentialSimError(
                "CutoffInteraction: tailCorrection and preserveDispersionCorrection "
                "cannot both be enabled"
            )
    else:
        if expression is None or parameterNames is None or particleParameters is None:
            raise TypeError(
                "bulk cutoff requires expression, parameterNames, and particleParameters"
            )
        if preserve and tailCorrection:
            raise CuPotentialSimError(
                "CutoffInteraction: tailCorrection and preserveDispersionCorrection "
                "cannot both be enabled"
            )
        names, rows = list(parameterNames), list(particleParameters)
        if len(set(names)) != len(names):
            raise CuPotentialSimError("CutoffInteraction: duplicate per-particle parameter name")
        if len(rows) != n:
            raise CuPotentialSimError(
                "CutoffInteraction: particle parameter row count must match the "
                "existing particle count"
            )
        custom = mm.CustomNonbondedForce(expression)
        for name in names:
            custom.addPerParticleParameter(name)
        for name, value in (globalParameters or {}).items():
            custom.addGlobalParameter(name, float(value))
        for row in rows:
            values = [float(v) for v in row]
            # 真实插件要求数值在 FP32 里有限；这里只检查双精度下有限（差别见文件开头）。
            # The real plugin requires values that are finite in FP32; only finiteness in double
            # precision is checked here (a difference listed at the top of the file).
            if len(values) != len(names) or not all(math.isfinite(v) for v in values):
                raise CuPotentialSimError(
                    "CutoffInteraction: particle parameter row width must match "
                    "parameterNames and be finite in FP32"
                )
            custom.addParticle(values)
        custom.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        custom.setCutoffDistance(rc)
        # 关键字形式继承本力的 switching / the bulk form inherits this force's switching function
        custom.setUseSwitchingFunction(switched)
        if switched:
            custom.setSwitchingDistance(rs)
        custom.setUseLongRangeCorrection(bool(tailCorrection))
        for i, j in sorted(exceptions):
            custom.addExclusion(i, j)

    # companion 和本力放在同一个 force group 里：按 group 取能量或做多时间步时，两者是一个整体。
    # The companion shares the force group of this force: when energies are taken by group, or in
    # a multiple-time-step scheme, the two belong together.
    custom.setForceGroup(self.getForceGroup())
    custom.setName(_EXPR_TAG)
    lj_offsets = any(
        _value(o[3], unit.nanometer) or _value(o[4], unit.kilojoule_per_mole)
        for o in (
            nb.getParticleParameterOffset(self, k)
            for k in range(nb.getNumParticleParameterOffsets(self))
        )
    )
    if preserve:
        # 保留原生 LJ 尾部修正：本力保持 LJ 不变（原版 OpenMM 给出对能量 + 尾部修正），companion 计算
        # "表达式 - 原生 LJ 对能量"。两者相加 = 表达式的对能量 + 原生尾部修正，与真实插件的定义一致。
        # Keep the native LJ tail: this force keeps its LJ (stock OpenMM supplies pair energy +
        # tail), and the companion evaluates "expression - native LJ pair energy". The sum is the
        # expression's pair energy plus the native tail, which is what the real plugin defines.
        if lj_offsets:
            raise NotImplementedError(
                "the simulator does not emulate preserveDispersionCorrection=True "
                "together with sigma/epsilon particle offsets"
            )
        if custom.getUseSwitchingFunction():
            raise NotImplementedError(
                "the simulator expects the definition to carry its switch inside the "
                "expression when preserveDispersionCorrection=True"
            )
        # OpenMM 的表达式是"能量; 中间变量=...; ..."：第一个分号之前是对能量，要减去原生 LJ 的只有
        # 这一段，后面的中间变量定义原样接回去。
        # An OpenMM expression reads "energy; intermediate=...; ...": the pair energy is the part
        # before the first semicolon and the native LJ is subtracted from that part alone; the
        # definitions of the intermediates are appended again unchanged.
        head, _, rest = custom.getEnergyFunction().partition(";")
        # 要减去的原生 LJ（Lorentz-Berthelot 混合），本力带 switching 时乘上同一个 switching 函数。
        # 参数名加 simNat 前缀，免得和调用方表达式里的名字相撞。
        # The native LJ to subtract (Lorentz-Berthelot mixing), times the same switching function
        # when this force is switched. The parameter names carry the prefix simNat so that they
        # cannot collide with a name in the caller's expression.
        native = "4*sqrt(simNatEps1*simNatEps2)*simNatSr6*(simNatSr6-1)"
        if switched:
            native = "(%s)*%s" % (
                native,
                _SWITCH.format(rs=rs, x="((r-(%.17g))/(%.17g))" % (rs, rc - rs)),
            )
        custom.setEnergyFunction(
            "(%s)-(%s);simNatSr6=((simNatSig1+simNatSig2)/(2*r))^6;%s" % (head, native, rest)
        )
        custom.addPerParticleParameter("simNatSig")
        custom.addPerParticleParameter("simNatEps")
        for i in range(n):
            _q, sig, eps = nb.getParticleParameters(self, i)
            custom.setParticleParameters(
                i,
                list(custom.getParticleParameters(i))
                + [_value(sig, unit.nanometer), _value(eps, unit.kilojoule_per_mole)],
            )
    else:
        # 表达式完全取代普通 LJ：把本力的 LJ 清零（exceptions 的 LJ 是"原生 exception"，保留）。
        # The expression replaces ordinary LJ entirely: strip LJ from this force (exception LJ is a
        # native exception replacement and stays).
        for i in range(n):
            q, sig, _eps = nb.getParticleParameters(self, i)
            nb.setParticleParameters(self, i, q, sig, 0.0)
        for k in range(nb.getNumParticleParameterOffsets(self)):
            name, atom, dq, _ds, _de = nb.getParticleParameterOffset(self, k)
            nb.setParticleParameterOffset(self, k, name, atom, dq, 0.0, 0.0)
        nb.setUseDispersionCorrection(self, False)
    # 就地替换列表的内容而不是换一个新列表：hasCutoffExpression() 读的是同一个列表对象。
    # The content of the list is replaced in place instead of binding a new list:
    # hasCutoffExpression() reads this very list object.
    self._sim_companions[:] = [custom]


# ------------------------------------------------------------------- integrator / barostat
def LangevinMiddleIntegrator(
    temperature: Any, friction: Any, stepSize: Any, comFrequency: int = 100, seed: int = 0
) -> mm.LangevinMiddleIntegrator:
    """``nv.LangevinMiddleIntegrator`` 的替身；返回原版积分器，并登记为"插件积分器"。
    Stand-in for ``nv.LangevinMiddleIntegrator``; returns the stock integrator and registers it as
    a "plugin integrator".

    temperature / friction / stepSize  带单位的量，或 OpenMM 默认单位（K、1/ps、ps）下的数。
                                       Quantities, or bare numbers in OpenMM's default units (K,
                                       1/ps, ps).
    comFrequency  每隔多少步去一次质心运动；0 = 不去。返回的原版积分器自己不会去质心，这个数只是
                  记下来（getComFrequency()），实际的去除由 cupo_common.make_sim 加的
                  CMMotionRemover 完成。
                  Steps between two removals of centre-of-mass motion; 0 = never. The stock
                  integrator returned here removes nothing itself: the number is only remembered
                  (getComFrequency()), and the removal is done by the CMMotionRemover that
                  cupo_common.make_sim adds.
    seed          非 0 时作为随机数种子；0 = 不设种子，由 OpenMM 在创建 Context 时自己选
                  （真实插件此时还会去读 CUPO_OPENMM_PLUGIN_RNG_SEED，模拟器不读）。
                  The random number seed when non-zero; 0 = no seed is set and OpenMM chooses one
                  when the Context is created (the real plugin would also consult
                  CUPO_OPENMM_PLUGIN_RNG_SEED at this point; the simulator does not).
    返回的积分器多了三个方法：getComFrequency()，以及总是返回 0 的
    getWholeStepGraphCaptureCount() / getWholeStepGraphReplayCount()（模拟器没有 CUDA graph）。
    The returned integrator gains three methods: getComFrequency(), and
    getWholeStepGraphCaptureCount() / getWholeStepGraphReplayCount(), which always return 0 (the
    simulator has no CUDA graph)."""
    integ = mm.LangevinMiddleIntegrator(temperature, friction, stepSize)
    if seed:
        integ.setRandomNumberSeed(int(seed))
    # 真实积分器自己每 comFrequency 步去除质心运动；这里做不到，由 cupo_common 加 CMMotionRemover 代替。
    # The real integrator removes centre-of-mass motion itself every comFrequency steps; the
    # stock one returned here cannot, so cupo_common adds a CMMotionRemover instead.
    integ._sim_com_frequency = int(comFrequency)
    integ.getComFrequency = lambda: int(comFrequency)
    integ.getWholeStepGraphCaptureCount = lambda: 0  # 模拟器没有 CUDA graph / no CUDA graph here
    integ.getWholeStepGraphReplayCount = lambda: 0
    # 登记 id，并在对象被回收时注销：id 会被后来的对象重用，不注销的话，一个不相干的积分器可能
    # 被认成"插件积分器"。
    # Register the id and unregister it when the object is collected: an id is reused by later
    # objects, and without this an unrelated integrator could be taken for a "plugin integrator".
    _SIM_INTEGRATORS.add(id(integ))
    weakref.finalize(integ, _SIM_INTEGRATORS.discard, id(integ))
    return integ


def MonteCarloBarostat(
    pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
) -> mm.MonteCarloBarostat:
    """``nv.MonteCarloBarostat``（各向同性）的替身；返回带标记的原版恒压器。
    Stand-in for ``nv.MonteCarloBarostat`` (isotropic); returns a tagged stock barostat.

    pressure / temperature  带单位的量，或 OpenMM 默认单位（bar、K）下的数。
                            Quantities, or bare numbers in OpenMM's default units (bar, K).
    frequency               每隔多少步尝试一次体积移动；0 = 恒压器不起作用。
                            Steps between two attempted volume moves; 0 = the barostat is
                            inactive.
    seed                    非 0 时作为随机数种子；0 = 不设种子。
                            The random number seed when non-zero; 0 = no seed is set.
    标记写在名字里（"nv.MonteCarloBarostat[sim]"），check_context() 靠它区分插件的恒压器和原版的。
    The tag is in the name ("nv.MonteCarloBarostat[sim]"); check_context() tells the plugin's
    barostat from a stock one by it."""
    baro = mm.MonteCarloBarostat(pressure, temperature, int(frequency))
    if seed:
        baro.setRandomNumberSeed(int(seed))
    baro.setName(_BAROSTAT_TAG)
    return baro


# --------------------------------------------------------------------------------- helpers
def is_plugin_force(force: mm.Force) -> bool:
    """force 是不是本模块 NonbondedForce() 造出来的力（companion 表达式力不算）。
    Whether force was made by this module's NonbondedForce() (a companion expression force does
    not count).

    只看名字，所以对 System 里取回来的代理对象、对反序列化得到的力同样有效。
    Decided by the name alone, so it works for a proxy fetched from a System and for a
    deserialised force as well."""
    name = force.getName()
    return name.startswith(_FORCE_TAG) and not name.startswith(_EXPR_TAG)


def is_plugin_integrator(integrator: mm.Integrator) -> bool:
    """integrator 是不是本模块 LangevinMiddleIntegrator() 造出来的。
    Whether integrator was made by this module's LangevinMiddleIntegrator().

    按对象的 id 判断，所以只认构造时返回的那个 Python 对象本身。
    Decided by the id of the object, so only the very Python object returned by the constructor
    is recognised."""
    return id(integrator) in _SIM_INTEGRATORS


def box_safety(force: mm.Force) -> float | None:
    """转换时显式给出的 box safety factor（无量纲）；用的是 AutoBoxSafety 时返回 None。
    The box safety factor given explicitly at conversion (dimensionless); None when AutoBoxSafety
    was used.

    从名字里的 ";boxSafety=<值>" 读回来；这个值是用 %g 写进去的，所以只有 6 位有效数字。
    Read back from ";boxSafety=<value>" in the name; the value was written with %g and therefore
    has 6 significant digits."""
    name = force.getName()
    return float(name.split(";boxSafety=")[1]) if ";boxSafety=" in name else None


def perpendicular_widths_nm(box_vectors: Sequence[Any]) -> tuple[float, float, float]:
    """周期盒三组对面之间的距离 (nm)；box_vectors 是三个盒矢量 a、b、c（带单位或以 nm 计）。
    Distances between opposite faces of the periodic cell (nm); box_vectors are the three box
    vectors a, b, c (Quantities, or bare numbers in nm).

    返回 (V/|b x c|, V/|c x a|, V/|a x b|)，V 是盒子的体积；长方体盒子时就是三条边长。元胞列表
    要求的"宽度"是这个量，不是盒矢量的长度：三斜盒子的盒矢量可以很长而面间距很小。
    Returns (V/|b x c|, V/|c x a|, V/|a x b|) with V the volume of the cell; for a rectangular box
    these are the three edge lengths. This, not the length of a box vector, is the "width" the
    cell list cares about: a triclinic cell can have long vectors and a small face-to-face
    distance."""
    a, b, c = [[_value(v[i], unit.nanometer) for i in range(3)] for v in box_vectors]

    def cross(u: Sequence[float], v: Sequence[float]) -> list[float]:
        """三维叉乘 / the 3-D cross product."""
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    def norm(u: Sequence[float]) -> float:
        """欧氏长度 / the Euclidean length."""
        return math.sqrt(sum(x * x for x in u))

    volume = abs(sum(x * y for x, y in zip(a, cross(b, c))))
    return volume / norm(cross(b, c)), volume / norm(cross(c, a)), volume / norm(cross(a, b))


def unsupported_constraints(system: mm.System) -> int:
    """插件积分器解不了的约束条数（需要 CCMA 的耦合约束）；0 表示都解得了。不修改 system。
    Number of constraints the plugin integrator cannot solve (coupled ones that would need CCMA);
    0 means it can solve them all. system is not modified.

    规则来自 cuPotential v0.3.5 的 ConstraintClusters.hpp：只支持 (1) 刚性三点水（三条约束成三角形，
    其中两条等长），(2) "星形"：一个中心原子连 1-3 个外围原子，外围原子只有这一条约束，且长度、
    质量都相同。
    Rule from cuPotential v0.3.5 ConstraintClusters.hpp: only (1) rigid three-site water (a
    triangle of three constraints, two of equal length) and (2) "stars" of one central atom with
    1-3 outer atoms, each outer atom having this one constraint only, all with the same length
    and mass.

    能导入 cupo_common 时用其中对插件源码的逐行移植 ccma_constraints()；否则用下面的简化判断。
    在本项目里 cupo_common 总是能导入的，所以简化判断只在单独使用本模块时才会走到。它按约束的
    连通分量判断，容差也比移植版宽（长度 1e-7 / 1e-6，质量 1e-6，都是相对值），边角情况下两者
    可能给出不同的数。
    Uses cupo_common.ccma_constraints(), the line-by-line port of the plugin source, when
    cupo_common can be imported; otherwise the simplified rule below. Inside this project
    cupo_common is always importable, so the simplified rule is reached only when this module is
    used on its own. It judges connected components of the constraint graph and its tolerances
    are looser than those of the port (1e-7 / 1e-6 for lengths, 1e-6 for masses, all relative),
    so in corner cases the two can return different numbers."""
    try:
        import cupo_common

        return cupo_common.ccma_constraints(system)
    except ImportError:
        pass
    n = system.getNumConstraints()
    if n == 0:
        return 0
    # nbrs[i] = [(j, 约束长度 nm), ...]：约束图的邻接表，每条约束在两端各记一次。
    # nbrs[i] = [(j, constraint length in nm), ...]: the adjacency list of the constraint graph;
    # every constraint is listed at both of its ends.
    nbrs: dict[int, list[tuple[int, float]]] = {}
    for k in range(n):
        i, j, d = system.getConstraintParameters(k)
        d = _value(d, unit.nanometer)
        nbrs.setdefault(i, []).append((j, d))
        nbrs.setdefault(j, []).append((i, d))
    seen, bad = set(), 0
    for start in nbrs:
        if start in seen:
            continue
        comp, stack = [], [start]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(j for j, _ in nbrs[x])
        nedges = sum(len(nbrs[x]) for x in comp) // 2
        if len(comp) == 3 and nedges == 3:
            # 每条边在邻接表里出现两次，排序后隔一个取一个，得到三条边的长度（从小到大）。
            # Every edge appears twice in the adjacency list; sorted and taken every other one,
            # that gives the three edge lengths in ascending order.
            lengths = sorted(d for x in comp for _, d in nbrs[x])[::2]
            if min(lengths[1] - lengths[0], lengths[2] - lengths[1]) <= 1e-7 * max(lengths):
                continue  # 刚性水 / rigid water
            bad += nedges
            continue
        centre = max(comp, key=lambda x: len(nbrs[x]))
        outers = nbrs[centre]
        masses = [_value(system.getParticleMass(j), unit.dalton) for j, _ in outers]
        # 星形：边数 = 原子数 - 1（没有环），所有边都连着中心，至多 3 条，长度和外围质量都相同。
        # A star: edges = atoms - 1 (no ring), every edge touches the centre, at most 3 of them,
        # one length and one outer mass.
        ok = (
            nedges == len(comp) - 1
            and len(outers) == len(comp) - 1
            and len(outers) <= 3
            and max(d for _, d in outers) - min(d for _, d in outers)
            <= 1e-6 * max(d for _, d in outers)
            and max(masses) - min(masses) <= 1e-6 * max(max(masses), 1e-30)
        )
        if not ok:
            bad += nedges
    return bad


def check_context(
    system: mm.System,
    integrator: mm.Integrator | None = None,
    platform_name: str = "CUDA",
    precision: str = "mixed",
) -> bool:
    """重现真实插件在创建 Context / 第一次求值时做的检查：通过返回 True，否则抛
    CuPotentialSimContextError。不修改 system。
    Reproduce the checks the real plugin performs at Context creation or first evaluation: returns
    True when they pass, raises CuPotentialSimContextError otherwise. system is not modified.

    system      要检查的 System。盒宽取自它的默认周期盒矢量（不是某个 Context 当前的盒子），所以
                调用前要先把默认盒子设成模拟开始时的盒子（cupo_common.make_sim 就是这样做的）。
                The System to check. Box widths come from its default periodic box vectors (not
                from the current box of some Context), so the default box has to be set to the
                box the simulation starts from beforehand (as cupo_common.make_sim does).
    integrator  将要和 system 一起用的积分器；None，或不是本模块造的积分器，就不检查约束。
                The integrator that will be used with system; with None, or one not made by this
                module, the constraints are not checked.
    precision   CUDA 平台的精度："single"、"mixed" 或 "double"。
                The precision of the CUDA platform: "single", "mixed" or "double".

    检查的内容，按顺序 / what is checked, in this order:
      1. 精度是 single 或 mixed。 / precision is single or mixed.
      2. 有 nv 恒压器时，各向同性的恒压器（nv 的加原版的）总共只能有一个。
         With an nv barostat present there is exactly one isotropic barostat in total (nv and
         stock ones counted together).
      3. 对每个插件力：最小盒宽 >= 3 x 截断；有起作用的恒压器（任何一种，frequency > 0）时，
         显式给出的 box safety factor 必须 > 1.0。
         For each plugin force: the smallest box width >= 3 x cutoff; while a barostat is active
         (any kind, frequency > 0) an explicitly given box safety factor is > 1.0.
      4. 用插件积分器时，没有需要 CCMA 的约束。
         With a plugin integrator, no constraint that needs CCMA.
    platform_name 只为了和调用方的写法一致而保留，这里不使用它。
    platform_name is accepted for the caller's convenience and is not used here."""
    forces = list(system.getForces())
    plugin_forces = [f for f in forces if is_plugin_force(f)]
    if precision not in ("single", "mixed"):
        raise CuPotentialSimContextError(
            "NonbondedForce supports only single or mixed precision, not double."
        )
    widths = perpendicular_widths_nm(system.getDefaultPeriodicBoxVectors())
    # 模拟器的 nv 恒压器本身就是一个带标记的 openmm.MonteCarloBarostat，所以"原版的"要按名字把它
    # 排除掉。
    # The simulator's nv barostat is itself a tagged openmm.MonteCarloBarostat, so the "stock"
    # ones are those without the tag.
    stock_iso = [
        f for f in forces if isinstance(f, mm.MonteCarloBarostat) and f.getName() != _BAROSTAT_TAG
    ]
    nv_iso = [f for f in forces if f.getName() == _BAROSTAT_TAG]
    barostat_types = (
        mm.MonteCarloBarostat,
        mm.MonteCarloAnisotropicBarostat,
        mm.MonteCarloFlexibleBarostat,
        mm.MonteCarloMembraneBarostat,
    )
    active = any(isinstance(f, barostat_types) and f.getFrequency() > 0 for f in forces)
    if nv_iso and len(nv_iso) + len(stock_iso) > 1:
        raise CuPotentialSimContextError(
            "MonteCarloBarostat: the System contains %d barostats. They share the 'MonteCarloPressure' and "
            "'MonteCarloTemperature' parameters and would each propose independent volume moves. "
            "Remove all but one." % (len(nv_iso) + len(stock_iso))
        )
    for f in plugin_forces:
        # f 是 System 新给出的代理对象，没有被改写的 getter，所以这里拿到的是带单位的值。
        # f is a fresh proxy handed out by the System, without the shadowed getters, so what
        # comes back here is a Quantity with its unit.
        rc = _value(mm.NonbondedForce.getCutoffDistance(f), unit.nanometer)
        # 1e-9 nm 的余量：盒宽正好等于 3 x 截断时，不让浮点舍入把它判成"太小"。
        # A margin of 1e-9 nm: a box of exactly 3 x cutoff must not be called too small because
        # of floating-point rounding.
        if min(widths) < MIN_BOX_IN_CUTOFFS * rc - 1e-9:
            raise CuPotentialSimContextError(
                "[sim] periodic box too small for the cell list: minimum width %.3f nm < 3 x cutoff = %.3f nm "
                "(the REAL plugin prints FATAL and aborts the process here)"
                % (min(widths), MIN_BOX_IN_CUTOFFS * rc)
            )
        safety = box_safety(f)
        if active and safety is not None and safety <= 1.0:
            raise CuPotentialSimContextError(
                "NonbondedForce: an active barostat needs box safety factor > 1.0, "
                "or AutoBoxSafety to have one chosen"
            )
    if integrator is not None and is_plugin_integrator(integrator):
        bad = unsupported_constraints(system)
        if bad:
            raise CuPotentialSimContextError(
                "LangevinMiddleIntegrator does not support %d constraint(s) that require CCMA "
                "(only SETTLE and SHAKE constraints are implemented)." % bad
            )
    return True


if __name__ == "__main__":
    print(__doc__)
