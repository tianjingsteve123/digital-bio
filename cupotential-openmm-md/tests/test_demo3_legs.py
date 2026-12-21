#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_demo3_legs.py -- demo3 的"边、支、共用的 Context、结合自由能"这一层逻辑，全部在 CPU 上
                            The layer of demo3 that deals with edges, legs, the shared Context and
                            the binding free energy, all of it on the CPU
==============================================================================================

[中文]
为什么有这个测试
    demo3 现在算的是蛋白-配体的相对结合自由能：一条边分成两支，每一路在每一支里共用一个 Context，最后把
    两支合成 ddG_bind 并和实验值比较。这一层出错的方式都很安静：两支的文件互相覆盖；一次性的开销被算了
    十一次，或者一次也没算；重建过的 Context 混进了"到拿到结果的时间"；两支里只有一支有自由能，却写出了
    汇总。这些都不需要 GPU 就能钉住。

它检验什么（都是 demo3_fep_on_off.py 里的函数）
    leg_plan / parse_args / leg_files     每条边有哪几支、--legs 怎么解析、每一支的文件名互不相同。
    SharedContext / run_window            用一个假的 Sim（不建任何 Context）：共用的 Context 只建一次，
                                          一次性的开销只记一次；每个窗口换上自己的参数和起点；出错之后
                                          Context 被丢掉，下一次重建，重建的开销另外记。
    retry_with_fresh_context / file_one_off
                                          出错之后要不要换一个新 Context 再试；一次性开销记在哪里。
    _arm_summary / time_to_solution / build_comparison
                                          对着手算的数：两种 Context 用法，各三种平衡点的情况；模型在本次
                                          的窗口长度上等于实测；上一版的键在共用 Context 时是换算出来的。
    binding_free_energy / binding_comparison / binding_summary / write_binding / read_leg_result
                                          ddG = complex - solvent，误差按平方和开根号合成，和实验值之差；
                                          只有两支都有数时才写汇总文件。
    molecule_from_record / check_mapping / hybrid_ligand_block / ligand_display / ligand_depictions
                                          用乙烷 -> 丙烷这一对小分子：电荷、映射、角色、键、结构图。
    system_conventions / hybrid_charge_check
                                          用手工搭的三个粒子的 System。
    build_tyk2_complex_leg / build_tyk2_solvent_leg
                                          真实的数据文件（data/ 和 cupo_targets.py 在的时候）：冻结体系和
                                          OpenFE 在 CPU 上搭出的溶剂相，配体电荷都等于数据集的。
    run_leg                               用假的搭建、平衡、Sim 和 nvidia-smi 跑它自己的全部逻辑：两种
                                          Context 用法下，ON 出错、窗口作废重采、中止之后续跑都要行。
    main / run_marker / continues_interrupted_run
                                          各支依次运行；任何一支记录了问题，退出状态就是 3；上一版的文件
                                          和旧的汇总在开始时删掉；运行被打断之后，同一条命令不重算已经
                                          完成的那一支。

它不检验什么
    任何要创建 CUDA Context 的东西：真实插件上换窗口之后的能量、速度、一次性开销的数值。那些只能在 GPU 上
    运行 demo3 来看。假的 Sim 只证明调用的顺序和记账是对的。

[English]
Why this test exists
    demo3 now computes a protein-ligand relative binding free energy: an edge has two legs, every
    arm shares one Context within a leg, and at the end the legs are combined into ddG_bind and
    compared with experiment. The ways this layer goes wrong are quiet ones: the files of one leg
    overwriting those of the other; the one-off cost counted eleven times, or not at all; a
    rebuilt Context leaking into the time to solution; a summary written although only one leg
    has a free energy. None of this needs a GPU to pin down.

What it checks (functions of demo3_fep_on_off.py, all of them)
    leg_plan / parse_args / leg_files     which legs an edge has, how --legs is parsed, and that
                                          the file names of the legs never coincide.
    SharedContext / run_window            with a fake Sim (no Context is ever created): the shared
                                          Context is built once and its one-off cost recorded
                                          once; every window receives its own parameters and
                                          start; after a failure the Context is discarded and
                                          rebuilt next time, the cost of the rebuild recorded
                                          apart.
    retry_with_fresh_context / file_one_off
                                          whether a failed window is tried again with a fresh
                                          Context; where a one-off cost is filed.
    _arm_summary / time_to_solution / build_comparison
                                          against numbers computed by hand: both ways of using
                                          Contexts and the three break-even cases of each; the
                                          model equals the measurement at this run's window
                                          length; the keys of the previous version are conversions
                                          when Contexts are shared.
    binding_free_energy / binding_comparison / binding_summary / write_binding / read_leg_result
                                          ddG = complex - solvent, errors added in quadrature, the
                                          differences against experiment; the summary file is
                                          written only when both legs have a number.
    molecule_from_record / check_mapping / hybrid_ligand_block / ligand_display / ligand_depictions
                                          on the small pair ethane -> propane: charges, map, roles,
                                          bonds, depictions.
    system_conventions / hybrid_charge_check
                                          on a hand-made System of three particles.
    build_tyk2_complex_leg / build_tyk2_solvent_leg
                                          the real data files (when data/ and cupo_targets.py are
                                          there): the frozen system and the solvent leg OpenFE
                                          builds on the CPU both carry the ligand charges of the
                                          dataset.
    run_leg                               all of its own logic, run with a fake set-up,
                                          equilibration, Sim and nvidia-smi: in both ways of using
                                          Contexts an ON failure, a voided window and a resume after
                                          an abort have to work.
    main / run_marker / continues_interrupted_run
                                          the legs run one after the other; a problem recorded by
                                          any leg makes the exit status 3; files of the previous
                                          version and an old summary are removed at the start; after
                                          an interrupted run the same command does not compute the
                                          finished leg again.

What it does not check
    Anything that creates a CUDA Context: energies after a state switch on the real plugin,
    speeds, the size of the one-off cost. Those can only be seen by running demo3 on the GPU. The
    fake Sim proves that the order of the calls and the bookkeeping are right, nothing more.

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests -q
    bash in_env.sh python -m pytest tests/test_demo3_legs.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件（例如用错了解释器），而不是在收集阶段报 ImportError：demo3 在模块顶层
# 导入 openmm。
# Without OpenMM (the wrong interpreter, for instance) skip the whole file instead of failing with
# an ImportError during collection: demo3 imports openmm at module level.
mm = pytest.importorskip("openmm")
unit = mm.unit

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# cupo_common 必须最先导入：它在导入时设置 PYMBAR_DISABLE_JAX=1 和 CUDA_CACHE_DISABLE=1。
# cupo_common has to come first: at import it sets PYMBAR_DISABLE_JAX=1 and CUDA_CACHE_DISABLE=1.
import cupo_common as cc  # noqa: E402
import demo3_fep_on_off as demo3  # noqa: E402


# ==============================================================================================
# 各支的安排和文件名 / the plan of the legs and the file names
# ==============================================================================================
def test_leg_plan_for_each_edge_and_value_of_legs() -> None:
    """TYK2 有两支，苯 -> 甲苯只有溶剂一支；顺序总是先 complex 后 solvent；说不通的值被拒绝。
    TYK2 has two legs, benzene -> toluene the solvent leg only; the order is always complex
    first, solvent second; a value that makes no sense is refused."""
    assert demo3.leg_plan("tyk2") == ["complex", "solvent"]
    assert demo3.leg_plan("tyk2", "complex,solvent") == ["complex", "solvent"]
    # 命令行上写的先后不改变运行的顺序；重复的名字只算一次；空格不碍事。
    # The order on the command line does not change the order of the run; a repeated name counts
    # once; blanks do no harm.
    assert demo3.leg_plan("tyk2", "solvent, complex ,solvent") == ["complex", "solvent"]
    assert demo3.leg_plan("tyk2", "solvent") == ["solvent"]
    assert demo3.leg_plan("tyk2", "complex") == ["complex"]
    assert demo3.leg_plan("benzene_toluene") == ["solvent"]
    assert demo3.leg_plan("benzene_toluene", "solvent") == ["solvent"]
    # 小体系没有蛋白-配体那一支。 / The toy edge has no protein-ligand leg.
    with pytest.raises(ValueError, match="has no complex leg"):
        demo3.leg_plan("benzene_toluene", "complex")
    with pytest.raises(ValueError, match="has no complex leg"):
        demo3.leg_plan("benzene_toluene", "complex,solvent")
    for nonsense in ("", ",", "gas", "complex,gas"):
        with pytest.raises(ValueError, match="--legs takes"):
            demo3.leg_plan("tyk2", nonsense)
    with pytest.raises(ValueError, match="--edge takes"):
        demo3.leg_plan("cdk2")


def test_command_line_defaults_and_the_legs_it_resolves() -> None:
    """默认：TYK2 的两支、共用 Context、每窗口 100 ps；--legs 在解析时换成实际要算的各支。
    The defaults: both legs of TYK2, shared Contexts, 100 ps per window; --legs is replaced by the
    legs really computed while parsing."""
    args = demo3.parse_args([])
    assert (args.edge, args.legs, args.contexts) == ("tyk2", "complex,solvent", "shared")
    assert args.prod_ps == 100.0 and args.windows == 11
    assert demo3.parse_args(["--edge", "benzene_toluene"]).legs == "solvent"
    assert demo3.parse_args(["--legs", "solvent,complex"]).legs == "complex,solvent"
    assert demo3.parse_args(["--contexts", "per-window"]).contexts == "per-window"
    # 这条边没有的支：argparse 以状态 2 结束。 / A leg the edge lacks: argparse exits with 2.
    for argv in (
        ["--edge", "benzene_toluene", "--legs", "complex"],
        ["--legs", "vacuum"],
        ["--contexts", "sometimes"],
        ["--edge", "cdk2"],
    ):
        with pytest.raises(SystemExit) as stopped:
            demo3.parse_args(argv)
        assert stopped.value.code == 2, argv


def test_every_leg_has_file_names_of_its_own() -> None:
    """两支的每个文件名都带着支的名字，互不相同，也不和上一版的名字、汇总的名字相撞。
    Every file name of a leg carries the name of the leg; the names of the two legs never
    coincide, nor do they collide with those of the previous version or of the summary."""
    complex_files, solvent_files = demo3.leg_files("complex"), demo3.leg_files("solvent")
    assert complex_files["json"] == "demo3_fep_complex.json"
    assert solvent_files["json"] == "demo3_fep_solvent.json"
    assert complex_files["png"] == "demo3_fep_complex.png"
    assert complex_files["u_kn"] == {
        "off": "demo3_u_kn_complex_off.npy",
        "on": "demo3_u_kn_complex_on.npy",
    }
    assert solvent_files["u_kn_partial"]["on"] == "demo3_u_kn_solvent_on_partial.npy"

    def flat(files: dict[str, Any]) -> set[str]:
        """一支的全部文件名，摊平成一个集合。 / Every file name of a leg as one flat set."""
        names: set[str] = set()
        for value in files.values():
            names.update(value.values() if isinstance(value, dict) else [value])
        return names

    names_complex, names_solvent = flat(complex_files), flat(solvent_files)
    assert len(names_complex) == len(names_solvent) == 8
    assert not names_complex & names_solvent
    others = set(demo3.LEGACY_FILES) | {demo3.BINDING_JSON_NAME, demo3.BINDING_PNG_NAME}
    assert not (names_complex | names_solvent) & others
    # 上一版的结果文件在要删的清单里，而不是在要写的文件里。
    # The result file of the previous version is on the list to remove, not among those written.
    assert "demo3_fep_on_off.json" in demo3.LEGACY_FILES


# ==============================================================================================
# 共用的 Context：用假的 Sim 检验调用顺序和记账
# The shared Context: the order of the calls and the bookkeeping, checked with a fake Sim
# ==============================================================================================
class FakeState:
    """假 Context 的 getState() 的返回值：势能和盒子体积，都是带单位的量。
    What getState() of the fake Context returns: potential energy and box volume, as quantities."""

    def __init__(self, energy_kj_mol: float) -> None:
        self.energy_kj_mol = energy_kj_mol

    def getPotentialEnergy(self) -> Any:
        """势能 (kJ/mol)。 / The potential energy (kJ/mol)."""
        return self.energy_kj_mol * unit.kilojoule_per_mole

    def getPeriodicBoxVolume(self) -> Any:
        """盒子体积：固定 27 nm^3。 / The box volume: a fixed 27 nm^3."""
        return 27.0 * unit.nanometer**3


class FakeContext:
    """假的 Context：记住全局参数和最后一次写入的坐标；势能是参数 "lam" 的线性函数。
    A fake Context: it remembers the global parameters and the positions written last; the
    potential energy is linear in the parameter "lam"."""

    def __init__(self, parameters: dict[str, float]) -> None:
        self.parameters = {"lam": 0.0, "softcore_alpha": 0.85, **parameters}
        self.positions: Any = None
        self.state_writes = 0

    def getParameters(self) -> dict[str, float]:
        """全部全局参数。 / Every global parameter."""
        return dict(self.parameters)

    def setParameter(self, name: str, value: float) -> None:
        """设置一个全局参数；没有这个参数时像 OpenMM 一样抛异常。
        Set one global parameter; raises as OpenMM does when there is no such parameter."""
        if name not in self.parameters:
            raise KeyError(name)
        self.parameters[name] = float(value)

    def getState(self, getEnergy: bool = False) -> FakeState:  # noqa: N803
        """当前的状态；势能 = 100 x lam。 / The current state; potential energy = 100 x lam."""
        return FakeState(100.0 * self.parameters["lam"])

    def setPeriodicBoxVectors(self, *vectors: Any) -> None:
        """cc.set_state 的第一步。 / The first step of cc.set_state."""
        self.state_writes += 1

    def setPositions(self, positions: Any) -> None:
        """记住写入的坐标。 / Remember the positions that were written."""
        self.positions = positions

    def setVelocities(self, velocities: Any) -> None:
        """cc.set_state 的最后一步；这里什么也不用记。 / The last step of cc.set_state; nothing to
        remember here."""


class FakeIntegrator:
    """假的积分器：数 step() 被调用了几次；fail_at_call 指定的那一次抛异常。
    A fake integrator: it counts the calls of step(); the call fail_at_call names raises."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail_at_call: int | None = None

    def step(self, steps: int) -> None:
        """走 steps 步（什么也不算）。 / Take `steps` steps (nothing is computed)."""
        self.calls += 1
        if self.fail_at_call is not None and self.calls == self.fail_at_call:
            raise RuntimeError("the fake integrator was told to fail at call %d" % self.calls)

    def getWholeStepGraphReplayCount(self) -> int:
        """像 nv 积分器一样的累计计数：这里就是 step() 的调用次数。
        A cumulative counter like that of the nv integrator: the number of step() calls here."""
        return self.calls


class FakeSim:
    """cc.Sim 的替身：一个假的 Context、一个假的积分器，以及 close() 是否被调用过。
    A stand-in for cc.Sim: a fake Context, a fake integrator, and whether close() was called."""

    def __init__(self, parameters: dict[str, float], seed: int) -> None:
        self.context = FakeContext(parameters)
        self.integrator = FakeIntegrator()
        self.notes = {"integrator": "fake", "seed": seed}
        self.closed = False

    def close(self) -> None:
        """记下被释放了。 / Remember the release."""
        self.closed = True


class FakeFactory:
    """cc.make_sim 的替身：记下每次调用的种子和参数，返回一个 FakeSim。
    A stand-in for cc.make_sim: it records seed and parameters of every call and returns a
    FakeSim."""

    def __init__(self) -> None:
        self.sims: list[FakeSim] = []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, start: Any, engine: str, plat: Any, nv: Any, **keywords: Any) -> FakeSim:
        """建一个 FakeSim，全局参数取 keywords["parameters"]。
        Build a FakeSim whose global parameters are keywords["parameters"]."""
        self.calls.append(dict(keywords, engine=engine))
        self.sims.append(FakeSim(dict(keywords["parameters"]), keywords["seed"]))
        return self.sims[-1]


def tiny_edge() -> dict[str, Any]:
    """三个窗口的一支：状态只有一个参数 "lam"，外加一个 Context 里没有的参数（_known_states 会去掉它）。
    A leg of three windows: a state has the single parameter "lam", plus one the Context lacks
    (_known_states drops it)."""
    lambdas = [0.0, 0.5, 1.0]
    return {
        "lambdas": lambdas,
        "states": [{"lam": value, "lambda_not_in_this_context": value} for value in lambdas],
        "temperature_k": 298.15,
        "pressure_bar": 1.0,
        "timestep_fs": 4.0,
        "constraint_tolerance": 1e-6,
    }


def tiny_starts() -> list[cc.StartState]:
    """每个窗口一个起点：两个原子，坐标全是窗口的序号，方便认出写进去的是哪一个。
    One start per window: two atoms whose coordinates all equal the window number, so that the
    start that was written can be recognised."""
    return [
        cc.StartState(
            positions=np.full((2, 3), float(index)),
            velocities=np.zeros((2, 3)),
            box=3.0 * np.eye(3),
            system_xml="",
            n_atoms=2,
        )
        for index in range(3)
    ]


def tiny_args() -> Any:
    """最短的采样设置：2 个样本，5 步预热，没有热身（不让测试等 1 秒）。
    The shortest sampling settings: 2 samples, 5 warm-up steps and no thermal warm-up (so that the
    test does not wait a second)."""
    args = demo3.parse_args(["--quick", "--edge", "benzene_toluene"])
    args.prod_ps, args.sample_ps, args.warmup, args.thermal_warmup_s = 0.8, 0.4, 5, 0.0
    return args


def test_shared_context_is_built_once_and_moved_from_window_to_window() -> None:
    """三个窗口共用一个 Context：只建一次，一次性的开销只有一份；每个窗口换上自己的参数和起点，并且只记
    它自己付的时间。
    Three windows share one Context: it is built once and there is one one-off record; every
    window receives its own parameters and start and records only what it paid itself."""
    edge, starts, args, factory = tiny_edge(), tiny_starts(), tiny_args(), FakeFactory()
    holder = demo3.SharedContext("off", None, None, edge, args, factory)
    book: dict[str, Any] = {"one_off_s": None, "one_off_repeats": []}
    records = []
    for index in range(3):
        u, info = demo3.run_window(starts[index], "off", None, None, edge, index, args, holder)
        demo3.file_one_off(book, holder.take_one_off())
        records.append(info)
        sim = factory.sims[0]
        # Context 停在这个窗口的参数上（能量重算之后恢复过），坐标是这个窗口的起点。
        # The Context sits at the parameters of this window (restored after the energy sweeps)
        # and holds the start of this window.
        assert sim.context.parameters["lam"] == edge["lambdas"][index]
        assert float(sim.context.positions.value_in_unit(unit.nanometer)[0][0]) == float(index)
        # 约化势：每个样本一行，每个状态一列；状态之间只差 100 x lam / kT。
        # Reduced potentials: a row per sample and a column per state; the states differ by
        # 100 x lam / kT only.
        assert u.shape == (2, 3) and info["finite"] is True
        kT = demo3.cupo_alchemy.GAS_CONSTANT_KJ_MOL_K * 298.15
        assert u[0, 2] - u[0, 0] == pytest.approx(100.0 / kT)
    # ---- 只建了一次，种子是 args.seed + 0 / built once, with the seed args.seed + 0 ----
    assert len(factory.sims) == 1 and holder.contexts_built == 1
    assert factory.calls[0]["seed"] == args.seed
    assert factory.calls[0]["ensemble"] == "npt" and factory.calls[0]["com_frequency"] == 0
    assert factory.calls[0]["convert"] is None
    assert holder.windows_served == 3 and factory.sims[0].closed is False
    # ---- 一次性的开销：一份，记在 one_off_s 里 / the one-off cost: one record, filed as one_off_s ----
    one_off = book["one_off_s"]
    assert book["one_off_repeats"] == []
    assert one_off["window"] == 0
    assert one_off["total_s"] == pytest.approx(
        one_off["context_s"] + one_off["first_use_s"] + one_off["first_sweep_s"]
    )
    # ---- 每个窗口的记录 / the record of every window ----
    for info in records:
        assert info["contexts"] == "shared"
        assert info["context_s"] == 0.0 and info["first_use_s"] == 0.0
        assert info["state_switch_s"] >= 0.0
        assert info["setup_s"] == pytest.approx(
            info["state_switch_s"] + info["warmup_s"] + info["first_sweep_s"]
        )
        assert info["n_samples"] == 2 and info["notes"]["integrator"] == "fake"
    # 整步 graph 的计数器属于整个 Context，窗口记的是自己那一段的增量：一次预热 + 两个样本 = 3 次 step。
    # 累计值会是 4、7、10（第一个窗口之前还有第一次使用的那一步）。
    # The whole-step graph counter belongs to the whole Context and a window records its own
    # increase: one warm-up call + two samples = 3 calls of step. The cumulative values would be
    # 4, 7 and 10 (the step of the first use precedes the first window).
    assert [info["wholeStepGraphReplayCount"] for info in records] == [3, 3, 3]
    assert factory.sims[0].integrator.calls == 10
    holder.discard()
    assert factory.sims[0].closed is True and holder.sim is None
    holder.discard()  # 第二次什么也不做 / a second call does nothing


def test_a_failed_shared_context_is_discarded_and_its_rebuild_is_filed_apart() -> None:
    """共用的 Context 在第二个窗口里出错：它被释放；重试时新建一个，新的一次性开销记进 one_off_repeats，
    不改动第一份。
    The shared Context fails in the second window: it is released; the retry builds a new one,
    whose one-off cost goes to one_off_repeats and leaves the first record alone."""
    edge, starts, args, factory = tiny_edge(), tiny_starts(), tiny_args(), FakeFactory()
    holder = demo3.SharedContext("on", None, None, edge, args, factory)
    book: dict[str, Any] = {"one_off_s": None, "one_off_repeats": []}
    demo3.run_window(starts[0], "on", None, None, edge, 0, args, holder)
    demo3.file_one_off(book, holder.take_one_off())
    first = dict(book["one_off_s"])
    # ON 的 Context 用融合力的转换函数建。 / The ON Context is built with the fusing converter.
    assert callable(factory.calls[0]["convert"])
    served_before = holder.windows_served
    assert served_before == 1
    # 第一个窗口用了 4 次 step（第一次使用 1 + 预热 1 + 样本 2）；让第 6 次、即第二个窗口的第一个样本出错。
    # The first window took 4 calls of step (first use 1 + warm-up 1 + samples 2); the 6th call,
    # the first sample of the second window, is made to fail.
    factory.sims[0].integrator.fail_at_call = 6
    with pytest.raises(RuntimeError, match="told to fail"):
        demo3.run_window(starts[1], "on", None, None, edge, 1, args, holder)
    assert factory.sims[0].closed is True and holder.sim is None
    assert holder.take_one_off() is None  # 这一次没有新建 Context / no Context was built this time
    # 出错之前它采完过一个窗口：值得换一个新的再试一次，但只有一次。
    # It had finished a window before it failed: worth one more try with a fresh Context, and only
    # one.
    error = RuntimeError("boom")
    assert demo3.retry_with_fresh_context(True, served_before, 0, error) is True
    assert demo3.retry_with_fresh_context(True, served_before, 1, error) is False
    # ---- 重试：新建，种子是 args.seed + 1 / the retry: a new Context with the seed args.seed + 1 ----
    _, info = demo3.run_window(starts[1], "on", None, None, edge, 1, args, holder)
    demo3.file_one_off(book, holder.take_one_off())
    assert len(factory.sims) == 2 and holder.contexts_built == 2
    assert factory.calls[1]["seed"] == args.seed + 1
    assert factory.calls[1]["parameters"] == edge["states"][1]
    assert holder.windows_served == 1 and info["contexts"] == "shared"
    assert book["one_off_s"] == first
    assert len(book["one_off_repeats"]) == 1 and book["one_off_repeats"][0]["window"] == 1
    # 合计里：这一路建过两个 Context，两份一次性开销都算进实际付的启动时间。
    # In the totals: the arm built two Contexts, and both one-off costs count towards the set-up
    # time really paid.
    summary = demo3._arm_summary([info], "shared", book["one_off_s"], book["one_off_repeats"])
    assert summary["n_contexts"] == 2
    assert summary["wall_one_off_s"] == pytest.approx(
        first["total_s"] + book["one_off_repeats"][0]["total_s"]
    )
    assert summary["wall_setup_s"] == pytest.approx(summary["wall_one_off_s"] + info["setup_s"])


def test_a_failure_while_the_shared_context_is_built_releases_it() -> None:
    """建 Context 的途中（第一次使用）出错：Context 被释放，没有留下一次性开销的记录，也不值得重试。
    A failure while the Context is being built (at its first use): it is released, no one-off
    record is left behind, and a retry is not worth it."""
    edge, starts, args = tiny_edge(), tiny_starts(), tiny_args()

    class FailingFactory(FakeFactory):
        """建出来的 Sim 第一次 step 就出错。 / The Sim it builds fails at its first step."""

        def __call__(self, *positional: Any, **keywords: Any) -> FakeSim:
            sim = super().__call__(*positional, **keywords)
            sim.integrator.fail_at_call = 1
            return sim

    factory = FailingFactory()
    holder = demo3.SharedContext("on", None, None, edge, args, factory)
    with pytest.raises(RuntimeError, match="told to fail"):
        demo3.run_window(starts[0], "on", None, None, edge, 0, args, holder)
    assert factory.sims[0].closed is True and holder.sim is None
    assert holder.take_one_off() is None and holder.windows_served == 0
    assert demo3.retry_with_fresh_context(True, 0, 0, RuntimeError("boom")) is False


def test_retry_with_a_fresh_context_only_for_a_shared_context_that_had_worked() -> None:
    """换一个新 Context 重试的条件：共用的 Context、之前采完过窗口、次数没用完、不是预检查的拒绝。
    The conditions for a retry with a fresh Context: a shared Context that had finished windows,
    retries left, and no refusal of a pre-check."""
    error = RuntimeError("boom")
    assert demo3.retry_with_fresh_context(True, 3, 0, error) is True
    # 每个窗口一个 Context：本来就是新的，没有可换的。
    # One Context per window: it is fresh as it is, and there is nothing to replace.
    assert demo3.retry_with_fresh_context(False, 3, 0, error) is False
    assert demo3.retry_with_fresh_context(True, 0, 0, error) is False
    assert demo3.retry_with_fresh_context(True, 3, demo3.SHARED_CONTEXT_RETRIES, error) is False
    assert demo3.retry_with_fresh_context(True, 3, 0, cc.CupoRefusal("box too small")) is False
    assert demo3.retry_with_fresh_context(True, 3, 0, FloatingPointError("nan")) is True


def test_one_off_costs_are_filed_first_as_the_cost_then_as_repeats() -> None:
    """第一份一次性开销是这一路的 one_off_s；之后的都进 one_off_repeats；None 什么也不记。
    The first one-off cost is one_off_s of the arm; every later one goes to one_off_repeats; None
    files nothing."""
    book: dict[str, Any] = {"one_off_s": None, "one_off_repeats": []}
    demo3.file_one_off(book, None)
    assert book == {"one_off_s": None, "one_off_repeats": []}
    demo3.file_one_off(book, {"total_s": 3.0, "window": 0})
    demo3.file_one_off(book, {"total_s": 4.0, "window": 4})
    demo3.file_one_off(book, {"total_s": 5.0, "window": 7})
    assert book["one_off_s"] == {"total_s": 3.0, "window": 0}
    assert [record["window"] for record in book["one_off_repeats"]] == [4, 7]
    # 续跑读回的账里已经有 one_off_s：新进程建的 Context 记进 repeats。
    # The books a resume reads back hold one_off_s already: the Context of the new process goes to
    # the repeats.
    resumed = {"one_off_s": {"total_s": 3.0, "window": 0}}
    demo3.file_one_off(resumed, {"total_s": 2.0, "window": 6})
    assert resumed["one_off_repeats"] == [{"total_s": 2.0, "window": 6}]


def test_per_window_mode_builds_and_releases_a_context_for_every_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--contexts per-window：每个窗口新建一个 Context（种子是 args.seed + 窗口序号），用完就释放；窗口的
    记录里启动的各段都在，换窗口那一段是 0。
    --contexts per-window: every window builds a Context (seed args.seed + window number) and
    releases it when done; the record of a window holds every part of the set-up, with 0 for the
    state switch."""
    edge, starts, args, factory = tiny_edge(), tiny_starts(), tiny_args(), FakeFactory()
    monkeypatch.setattr(demo3.cc, "make_sim", factory)
    records = [
        demo3.run_window(starts[index], "off", None, None, edge, index, args)[1]
        for index in range(3)
    ]
    assert len(factory.sims) == 3 and all(sim.closed for sim in factory.sims)
    assert [call["seed"] for call in factory.calls] == [args.seed, args.seed + 1, args.seed + 2]
    assert [call["parameters"]["lam"] for call in factory.calls] == [0.0, 0.5, 1.0]
    for info in records:
        assert info["contexts"] == "per-window" and info["state_switch_s"] == 0.0
        assert info["setup_s"] == pytest.approx(
            info["context_s"] + info["first_use_s"] + info["warmup_s"] + info["first_sweep_s"]
        )
        # 新的 Context，计数从 0 开始：第一次使用 1 + 预热 1 + 样本 2 = 4 次 step。
        # A fresh Context whose counter starts at 0: first use 1 + warm-up 1 + samples 2 = 4 calls.
        assert info["wholeStepGraphReplayCount"] == 4
    summary = demo3._arm_summary(records)
    assert summary["contexts"] == "per-window" and summary["n_contexts"] == 3
    assert summary["one_off_s"]["n_contexts"] == 3
    # 出错时也释放。 / Released on failure as well.
    factory.calls.clear()

    def failing(*positional: Any, **keywords: Any) -> FakeSim:
        """建出来的 Sim 在预热时出错。 / The Sim it builds fails during the warm-up."""
        sim = factory(*positional, **keywords)
        sim.integrator.fail_at_call = 2
        return sim

    monkeypatch.setattr(demo3.cc, "make_sim", failing)
    with pytest.raises(RuntimeError, match="told to fail"):
        demo3.run_window(starts[0], "off", None, None, edge, 0, args)
    assert factory.sims[-1].closed is True


# ==============================================================================================
# time_to_solution：对着手算的数 / time_to_solution against numbers computed by hand
# ==============================================================================================
# 这一节夹具里的时间都是编的，取成便于手算的数，不是测量值。
# Every time in the fixtures of this section is invented and chosen for easy arithmetic; none
# is a measurement.
def shared_window(dynamics_s: float, energy_s: float = 1.0, **extra: Any) -> dict[str, Any]:
    """共用 Context 时的一条窗口记录：换窗口 0 s、预热 0.5 s、自己的一遍能量重算 0.5 s、热身 10 s，所以
    窗口自己的开销正好是 11 s。
    A window record with a shared Context: 0 s of state switch, 0.5 s of warm-up, 0.5 s for its
    own energy sweep and 10 s of thermal warm-up, so that the overhead of the window is exactly
    11 s."""
    record: dict[str, Any] = {
        "contexts": "shared",
        "context_s": 0.0,
        "first_use_s": 0.0,
        "state_switch_s": 0.0,
        "warmup_s": 0.5,
        "first_sweep_s": 0.5,
        "thermal_warmup_s": 10.0,
        "dynamics_s": dynamics_s,
        "energy_s": energy_s,
        "n_samples": 100,
        "ns_per_day": 100e-3 / dynamics_s * 86400.0,
        "disturbed": False,
        "finite": True,
        "notes": {"integrator": "test"},
        "gpu": {},
    }
    record.update(extra)
    record["setup_s"] = sum(record[part] for part in demo3.SETUP_PARTS)
    return record


def per_window(
    dynamics_s: float, context_s: float, first_use_s: float, first_sweep_s: float, **extra: Any
) -> dict[str, Any]:
    """每个窗口一个 Context 时的一条窗口记录：预热 1 s、热身 10 s，所以窗口自己的开销正好是 11 s；Context 的
    三段一次性开销由参数给出。
    A window record with one Context per window: 1 s of warm-up and 10 s of thermal warm-up, so
    that the overhead of the window is exactly 11 s; the three parts of the one-off cost of its
    Context are the arguments."""
    record = shared_window(
        dynamics_s,
        contexts="per-window",
        context_s=context_s,
        first_use_s=first_use_s,
        first_sweep_s=first_sweep_s,
        warmup_s=1.0,
        **extra,
    )
    record["setup_s"] = sum(record[part] for part in demo3.SETUP_PARTS)
    return record


def one_off(context_s: float, first_use_s: float, first_sweep_s: float) -> dict[str, Any]:
    """共用 Context 时一路的 one_off_s。 / one_off_s of an arm with a shared Context."""
    return {
        "context_s": context_s,
        "first_use_s": first_use_s,
        "first_sweep_s": first_sweep_s,
        "total_s": context_s + first_use_s + first_sweep_s,
        "window": 0,
    }


def shared_arms(
    dynamics_on_s: float = 29.0, one_off_on: tuple[float, float, float] = (6.0, 12.0, 16.0)
) -> tuple[dict[str, Any], dict[str, Any]]:
    """十个窗口、共用 Context 的两路。OFF：一次性开销 4 s，每窗口动力学 39 s + 能量重算 1 s。ON：一次性
    开销默认 34 s，每窗口动力学默认 29 s + 能量重算 1 s。
    Two arms of ten windows with shared Contexts. OFF: a one-off cost of 4 s, 39 s of dynamics +
    1 s of energy sweeps per window. ON: a one-off cost of 34 s by default, 29 s of dynamics by
    default + 1 s of energy sweeps per window."""
    off = demo3._arm_summary(
        [shared_window(39.0) for _ in range(10)], "shared", one_off(3.0, 0.8, 0.2)
    )
    on = demo3._arm_summary(
        [shared_window(dynamics_on_s) for _ in range(10)], "shared", one_off(*one_off_on)
    )
    return off, on


def test_time_to_solution_with_shared_contexts_against_hand_computed_numbers() -> None:
    """共用 Context：实测的总时间 = 一次性开销（一次）+ 每窗口开销 + 动力学 + 能量重算；两种用法的平衡点
    只差在一次性开销摊到几个窗口上。
    Shared Contexts: the measured total = the one-off cost (once) + the overhead of every window +
    dynamics + energy sweeps; the break-evens of the two modes differ only in the number of windows
    the one-off cost is spread over."""
    off, on = shared_arms()
    t = demo3.time_to_solution(off, on, list(range(10)), 100.0, "shared")
    assert (t["contexts"], t["n_windows"]) == ("shared", 10)
    assert t["one_off_s_off"] == pytest.approx(4.0) and t["one_off_s_on"] == pytest.approx(34.0)
    assert t["one_off_parts_on"] == {"context_s": 6.0, "first_use_s": 12.0, "first_sweep_s": 16.0}
    assert t["per_window_overhead_s_off"] == pytest.approx(11.0)
    assert t["per_window_overhead_s_on"] == pytest.approx(11.0)
    # 每 ps：(39 + 1) / 100 和 (29 + 1) / 100。 / Per ps: (39 + 1) / 100 and (29 + 1) / 100.
    assert t["sampling_s_per_ps_off"] == pytest.approx(0.4)
    assert t["sampling_s_per_ps_on"] == pytest.approx(0.3)
    # `measured` 这一项：OFF 4 + 10 x 11 + 10 x 40 = 514 s；ON 34 + 110 + 300 = 444 s。
    # `measured`: OFF 4 + 10 x 11 + 10 x 40 = 514 s; ON 34 + 110 + 300 = 444 s.
    assert t["measured"]["off_s"] == pytest.approx(514.0)
    assert t["measured"]["on_s"] == pytest.approx(444.0)
    assert t["measured"]["speedup"] == pytest.approx(514.0 / 444.0)
    # 平衡点：shared (34 - 4) / 10 / (0.4 - 0.3) = 30 ps；per_window (34 - 4) / 0.1 = 300 ps。
    # Break-even: shared (34 - 4) / 10 / (0.4 - 0.3) = 30 ps; per_window (34 - 4) / 0.1 = 300 ps.
    assert t["break_even_reason"] == {"shared": "crossover", "per_window": "crossover"}
    assert t["break_even_ps_per_window"]["shared"] == pytest.approx(30.0)
    assert t["break_even_ps_per_window"]["per_window"] == pytest.approx(300.0)
    assert "void_reason" not in t and "linear extrapolation" in t["note"]
    json.dumps(t)

    def model(arm: str, length_ps: float, shared: bool) -> float:
        """契约里的模型：one_off x (1 或 n) + n x (overhead + L x rate)。
        The model of the contract: one_off x (1 or n) + n x (overhead + L x rate)."""
        n = t["n_windows"]
        return t["one_off_s_" + arm] * (1 if shared else n) + n * (
            t["per_window_overhead_s_" + arm] + length_ps * t["sampling_s_per_ps_" + arm]
        )

    # 模型在本次的窗口长度上等于实测；在平衡点上两路相等。
    # The model equals the measurement at this run's window length, and the two arms are equal at
    # the break-evens.
    assert model("off", 100.0, True) == pytest.approx(t["measured"]["off_s"])
    assert model("on", 100.0, True) == pytest.approx(t["measured"]["on_s"])
    assert model("off", 30.0, True) == pytest.approx(model("on", 30.0, True))
    assert model("off", 300.0, False) == pytest.approx(model("on", 300.0, False))


@pytest.mark.parametrize(
    ("dynamics_on_s", "one_off_on", "reason", "shared_ps", "per_window_ps"),
    [
        # ON 每 ps 更便宜、一次性开销更贵：有交点。 / ON cheaper per ps, dearer one-off: a crossing.
        (29.0, (6.0, 12.0, 16.0), "crossover", 30.0, 300.0),
        # ON 的一次性开销不比 OFF 高、每 ps 不比 OFF 慢：始终不落后。 / ON never behind.
        (29.0, (2.0, 0.8, 0.2), "on_always_ahead", None, None),
        # ON 的一次性开销更高、每 ps 更慢：始终不领先。 / ON never ahead.
        (49.0, (6.0, 12.0, 16.0), "on_never_ahead", None, None),
    ],
)
def test_the_three_break_even_cases_with_shared_contexts(
    dynamics_on_s: float,
    one_off_on: tuple[float, float, float],
    reason: str,
    shared_ps: float | None,
    per_window_ps: float | None,
) -> None:
    """共用 Context 的运行：三种情况各自的原因和长度；没有交点时长度是 None。
    A run with shared Contexts: reason and length of each of the three cases; without a crossing
    the length is None."""
    t = demo3.time_to_solution(
        *shared_arms(dynamics_on_s, one_off_on), list(range(10)), 100.0, "shared"
    )
    assert t["break_even_reason"] == {"shared": reason, "per_window": reason}
    assert t["break_even_ps_per_window"]["shared"] == (
        None if shared_ps is None else pytest.approx(shared_ps)
    )
    assert t["break_even_ps_per_window"]["per_window"] == (
        None if per_window_ps is None else pytest.approx(per_window_ps)
    )


def per_window_arms(
    dynamics_on_s: float = 29.0, first_use_on: tuple[float, float] = (11.0, 13.0)
) -> tuple[dict[str, Any], dict[str, Any]]:
    """两个窗口、每个窗口一个 Context 的两路。OFF：每个 Context 的一次性开销 2 + 2 + 0 = 4 s。ON：建
    Context 6 s、第一次使用由参数给出（默认 11 和 13 s）、第一遍能量重算 16 s，默认平均 34 s。
    Two arms of two windows with one Context per window. OFF: a one-off cost of 2 + 2 + 0 = 4 s
    per Context. ON: 6 s for the Context, the first use as given (11 and 13 s by default) and 16 s
    for the first energy sweep, a mean of 34 s by default."""
    off = demo3._arm_summary([per_window(39.0, 2.0, 2.0, 0.0) for _ in range(2)])
    on = demo3._arm_summary([per_window(dynamics_on_s, 6.0, use, 16.0) for use in first_use_on])
    return off, on


def test_time_to_solution_with_a_context_per_window_against_hand_computed_numbers() -> None:
    """每个窗口一个 Context：一次性开销是各窗口的平均值，实测的总时间里它付了 n 次。
    One Context per window: the one-off cost is the mean over the windows, and the measured total
    holds it n times."""
    off, on = per_window_arms()
    t = demo3.time_to_solution(off, on, [0, 1], 100.0, "per-window")
    assert (t["contexts"], t["n_windows"]) == ("per-window", 2)
    assert t["one_off_s_off"] == pytest.approx(4.0) and t["one_off_s_on"] == pytest.approx(34.0)
    assert t["one_off_parts_on"]["first_use_s"] == pytest.approx(12.0)
    assert t["per_window_overhead_s_off"] == pytest.approx(11.0)
    assert t["per_window_overhead_s_on"] == pytest.approx(11.0)
    # `measured` 这一项：OFF 2 x 4 + 2 x 11 + 2 x 40 = 110 s；ON 2 x 34 + 22 + 60 = 150 s。
    # `measured`: OFF 2 x 4 + 2 x 11 + 2 x 40 = 110 s; ON 2 x 34 + 22 + 60 = 150 s.
    assert t["measured"]["off_s"] == pytest.approx(110.0)
    assert t["measured"]["on_s"] == pytest.approx(150.0)
    assert t["measured"]["speedup"] == pytest.approx(110.0 / 150.0)
    # 平衡点：per_window (34 - 4) / 0.1 = 300 ps；shared (34 - 4) / 2 / 0.1 = 150 ps。
    # Break-even: per_window (34 - 4) / 0.1 = 300 ps; shared (34 - 4) / 2 / 0.1 = 150 ps.
    assert t["break_even_ps_per_window"]["per_window"] == pytest.approx(300.0)
    assert t["break_even_ps_per_window"]["shared"] == pytest.approx(150.0)
    # 实测的总时间正好是两路各窗口记录的合计（一次性开销已经在 setup_s 里）。
    # The measured total is exactly the sum over the window records of each arm (the one-off cost
    # is inside setup_s already).
    for arm, record in (("off", off), ("on", on)):
        assert t["measured"][arm + "_s"] == pytest.approx(record["wall_time_to_solution_s"])


@pytest.mark.parametrize(
    ("dynamics_on_s", "first_use_on", "reason", "shared_ps", "per_window_ps"),
    [
        # ON 每 ps 更便宜（0.3 对 0.4 s/ps）、一次性开销 34 s 对 4 s：有交点。
        # ON cheaper per ps (0.3 against 0.4 s/ps) with a one-off cost of 34 s against 4 s: a
        # crossing.
        (29.0, (11.0, 13.0), "crossover", 150.0, 300.0),
        # 第一次使用不花时间，ON 的一次性开销仍然是 6 + 16 = 22 s：交点在 (22 - 4) / 0.1 = 180 ps。
        # With a first use that costs nothing the one-off cost of ON is still 6 + 16 = 22 s: the
        # crossing is at (22 - 4) / 0.1 = 180 ps.
        (29.0, (0.0, 0.0), "crossover", 90.0, 180.0),
        # ON 每 ps 和 OFF 一样（都是 0.4 s/ps）、一次性开销更高：始终不领先。
        # ON as dear per ps as OFF (0.4 s/ps both) with the higher one-off cost: never ahead.
        (39.0, (11.0, 13.0), "on_never_ahead", None, None),
        # ON 每 ps 更贵、一次性开销也更高：始终不领先。
        # ON dearer per ps and with the higher one-off cost: never ahead.
        (49.0, (11.0, 13.0), "on_never_ahead", None, None),
    ],
)
def test_break_even_cases_with_a_context_per_window(
    dynamics_on_s: float,
    first_use_on: tuple[float, float],
    reason: str,
    shared_ps: float | None,
    per_window_ps: float | None,
) -> None:
    """每个窗口一个 Context 的运行（两个窗口）：有交点和始终不领先两种情况的原因和长度。
    A run with one Context per window (two windows): reason and length for a crossing and for
    "never ahead"."""
    t = demo3.time_to_solution(
        *per_window_arms(dynamics_on_s, first_use_on), [0, 1], 100.0, "per-window"
    )
    assert t["break_even_reason"] == {"shared": reason, "per_window": reason}
    assert t["break_even_ps_per_window"]["shared"] == (
        None if shared_ps is None else pytest.approx(shared_ps)
    )
    assert t["break_even_ps_per_window"]["per_window"] == (
        None if per_window_ps is None else pytest.approx(per_window_ps)
    )


def test_on_always_ahead_and_reverse_crossing_with_a_context_per_window() -> None:
    """另外两种情况：ON 的一次性开销不比 OFF 高而且每 ps 不更慢（始终不落后）；ON 的一次性开销更低而每 ps
    更慢（反向的交点，不算平衡点）。
    The other two cases: ON with no higher one-off cost and no slower per ps (never behind); ON
    with the lower one-off cost and slower per ps (a crossing the other way round, which is no
    break-even)."""
    cheap_on = [per_window(29.0, 1.0, 1.0, 0.0) for _ in range(2)]
    off = demo3._arm_summary([per_window(39.0, 2.0, 2.0, 0.0) for _ in range(2)])
    t = demo3.time_to_solution(off, demo3._arm_summary(cheap_on), [0, 1], 100.0, "per-window")
    assert t["break_even_reason"] == {"shared": "on_always_ahead", "per_window": "on_always_ahead"}
    assert t["break_even_ps_per_window"] == {"shared": None, "per_window": None}
    slow_on = [per_window(49.0, 1.0, 1.0, 0.0) for _ in range(2)]
    t = demo3.time_to_solution(off, demo3._arm_summary(slow_on), [0, 1], 100.0, "per-window")
    assert t["break_even_reason"]["per_window"] == "reverse_crossover"
    assert t["break_even_ps_per_window"]["per_window"] is None
    # ON 只在窗口短于 (4 - 2) / (0.5 - 0.4) = 20 ps 时领先。
    # ON is ahead only for windows shorter than (4 - 2) / (0.5 - 0.4) = 20 ps.
    assert t["reverse_crossover_ps_per_window"]["per_window"] == pytest.approx(20.0)


def test_time_to_solution_uses_the_used_windows_only_and_says_when_it_is_void() -> None:
    """只有参与对比的窗口进入实测的总时间；记录不全或没有可用的窗口时说明原因，不给数。
    Only the windows the comparison uses enter the measured total; with incomplete records or no
    usable window the reason is stated and no number is given."""
    off, on = shared_arms()
    # 把 ON 的一个窗口慢十倍：不用它时结果不变。
    # One ON window ten times slower: left out, it changes nothing.
    on["windows"][3] = shared_window(290.0)
    t = demo3.time_to_solution(off, on, [0, 1, 2, 4, 5, 6, 7, 8, 9], 100.0, "shared")
    assert t["n_windows"] == 9
    assert t["measured"]["on_s"] == pytest.approx(34.0 + 9 * 11.0 + 9 * 30.0)
    assert t["sampling_s_per_ps_on"] == pytest.approx(0.3)
    # 没有可用的窗口，或窗口长度不是正数。 / No usable window, or a window length that is not positive.
    for used, length in (([], 100.0), ([0, 1], 0.0)):
        void = demo3.time_to_solution(off, on, used, length, "shared")
        assert "void_reason" in void and void["measured"]["speedup"] is None
        assert void["break_even_ps_per_window"] == {"shared": None, "per_window": None}
    # 共用 Context 的一路没有一次性开销的记录。 / A shared arm without a record of its one-off cost.
    lost = dict(on, one_off_s=None)
    void = demo3.time_to_solution(off, lost, [0, 1], 100.0, "shared")
    assert "ON arm" in void["void_reason"] and void["measured"]["on_s"] is None
    # 上一版写的窗口记录没有分开的各段。 / Window records of the previous version lack the parts.
    old = {"windows": [{"setup_s": 1.5, "dynamics_s": 50.0, "energy_s": 2.0}]}
    assert "void_reason" in demo3.time_to_solution(old, old, [0], 500.0, "per-window")


def test_comparison_of_a_shared_run_keeps_the_per_window_keys_as_a_conversion() -> None:
    """共用 Context 的运行：上一版的键还在，但它们是由实测一次的一次性开销换算出来的，并且这样标明。
    A run with shared Contexts: the keys of the previous version are still there, but they are
    conversions from the one-off cost measured once, and labelled so."""
    off, on = shared_arms()
    c = demo3.build_comparison(off, on, 100.0, cuda_cache_disabled=True)
    assert c["n_windows_used"] == 10 and "void_reason" not in c
    assert c["dynamics_speedup"] == pytest.approx(39.0 / 29.0)
    assert c["time_to_solution"]["measured"]["speedup"] == pytest.approx(514.0 / 444.0)
    assert c["per_window_reading"]["source"] == "one_off"
    assert "shared" in c["per_window_reading"]["note"]
    assert c["setup_conditions"] == {
        "cuda_cache_disabled": True,
        "contexts": "shared",
        "contexts_per_arm": 1,
    }
    # 每个窗口的启动（换算）= 一次性开销 + 预热的平均值：4 + 0.5 和 34 + 0.5。
    # The set-up per window (converted) = the one-off cost + the mean warm-up: 4 + 0.5 and 34 + 0.5.
    assert c["setup_s_per_window_off"] == pytest.approx(4.5)
    assert c["setup_s_per_window_on"] == pytest.approx(34.5)
    # 三段一次性开销取这一路实测的那一次；换窗口和预热取各窗口的中位数。
    # The three one-off parts are the one measurement of the arm; state switch and warm-up are
    # medians over the windows.
    assert c["first_use_s_median_on"] == pytest.approx(12.0)
    assert c["context_s_median_on"] == pytest.approx(6.0)
    assert c["first_sweep_s_median_on"] == pytest.approx(16.0)
    assert c["state_switch_s_median_on"] == pytest.approx(0.0)
    assert c["warmup_s_median_on"] == pytest.approx(0.5)
    # (10 x 4.5 + 400) / (10 x 34.5 + 300)；平衡点 (34.5 - 4.5) / (0.4 - 0.3) = 300 ps，和
    # time_to_solution 的 per_window 一致（两路的窗口开销相同）。
    # (10 x 4.5 + 400) / (10 x 34.5 + 300); the break-even (34.5 - 4.5) / (0.4 - 0.3) = 300 ps
    # agrees with per_window of time_to_solution (the window overhead is the same in both arms).
    assert c["sampling_plus_setup_speedup"] == pytest.approx(445.0 / 645.0)
    assert c["total_speedup_including_setup"] == c["sampling_plus_setup_speedup"]
    assert c["break_even_reason"] == "crossover"
    assert c["break_even_ps_per_window"] == pytest.approx(300.0)
    assert c["break_even_ps_per_window"] == pytest.approx(
        c["time_to_solution"]["break_even_ps_per_window"]["per_window"]
    )
    json.dumps(c)
    # 没有一个窗口可用时 time_to_solution 是 None。 / None when not one window is usable.
    for record in off["windows"]:
        record["disturbed"] = True
    assert demo3.build_comparison(off, on, 100.0)["time_to_solution"] is None


def test_report_of_a_shared_run_names_the_one_off_cost_and_both_break_evens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """共用 Context 的一支：报告写明一次性开销只付了一次、实测的到拿到结果的时间，以及两种用法的平衡点。
    A leg with shared Contexts: the report states that the one-off cost was paid once, the
    measured time to solution, and the break-even of both modes."""
    off, on = shared_arms()
    for arm, integrator in (
        (off, "openmm.LangevinMiddleIntegrator"),
        (on, "nv.LangevinMiddleIntegrator"),
    ):
        for record in arm["windows"]:
            record["notes"] = {"integrator": integrator}
        arm.update(integrators=[integrator], min_neighbour_overlap=0.2)
    off.update(dg_kcal_mol=-0.50, ddg_kcal_mol=0.03)
    on.update(dg_kcal_mol=-0.46, ddg_kcal_mol=0.04)
    data = {
        "edge": "ejm_31 -> ejm_42 bound to TYK2 (complex leg)",
        "leg": "complex",
        "contexts": "shared",
        "n_atoms": 34082,
        "production_ps_actual": 100.0,
        "on_method": "prolate",
        "environment": {"simulated": False, "cuda_cache_disabled": True},
        "engines": {"off": off, "on": on},
        "hamiltonian_check_ok": True,
        "hamiltonian_check_method": "prolate",
        "hamiltonian_check": [{"lambda": 0.1 * k} for k in range(11)],
    }
    demo3.report(data, False, str(tmp_path))
    text = capsys.readouterr().out
    for phrase in (
        "ejm_31 -> ejm_42 bound to TYK2 (complex leg)   [complex leg, --contexts shared]",
        "one-off cost of a Context (Context + first use + first energy sweep): 4.0 s for OFF, "
        "34.0 s for ON",
        "this run built one Context per arm and paid it once",
        "Overhead a window pays itself (state switch + warm-up + one untimed energy sweep + "
        "thermal warm-up): 11.0 s for OFF, 11.0 s for ON",
        "time to solution (measured, 10 windows",
        "514.0 s for OFF, 444.0 s for ON; ON is 1.16x OFF",
        "one Context for all windows (--contexts shared): ON takes less time in total than OFF "
        "once a window is sampled for more than about 30 ps",
        "a new Context for every window (--contexts per-window): ON takes less time in total "
        "than OFF once a window is sampled for more than about 300 ps",
        "This run sampled 100 ps per window with --contexts shared",
        "note: the complex leg of one edge with 100 ps simulated per window",
    ):
        assert phrase in text, phrase
    assert text.count("[中] ") == text.count("[EN] ") > 5
    assert data["comparison"]["time_to_solution"]["contexts"] == "shared"
    assert demo3.recorded_problems(data, ["off", "on"]) == []


# ==============================================================================================
# 结合自由能的算术 / the arithmetic of the binding free energy
# ==============================================================================================
def leg_result(
    leg: str,
    off: tuple[float, float] | None,
    on: tuple[float, float] | None,
    **extra: Any,
) -> dict[str, Any]:
    """一支已经完成的结果字典：每一路给 (dG, 误差)，None 表示没有这一路。
    The result dict of a finished leg: (dG, error) for each arm, None for an arm that is absent."""
    engines = {}
    for engine, numbers, wall in (("off", off, 400.0), ("on", on, 300.0)):
        if numbers is not None:
            engines[engine] = {
                "dg_kcal_mol": numbers[0],
                "ddg_kcal_mol": numbers[1],
                "wall_time_to_solution_s": wall if leg == "complex" else wall / 4.0,
            }
    data: dict[str, Any] = {
        "kind": "fep_on_off",
        "stage": "complete",
        "edge_id": "tyk2",
        "leg": leg,
        "contexts": "shared",
        "n_windows": 11,
        "production_ps": 100.0,
        "production_ps_actual": 100.0,
        "sample_ps": 1.0,
        "timestep_fs": 4.0,
        "on_method": "prolate",
        "n_atoms": 34082 if leg == "complex" else 3666,
        "environment": {"simulated": False},
        "settings": {"seed": 2026, "padding_nm": 1.7, "equil_ps": 20.0},
        "engines": engines,
    }
    if off is not None and on is not None:
        data["comparison"] = {
            "n_windows_used": 11,
            "windows_excluded": [],
            "time_to_solution": {
                "measured": {
                    "off_s": 380.0 if leg == "complex" else 95.0,
                    "on_s": 290.0 if leg == "complex" else 70.0,
                }
            },
        }
    data.update(extra)
    return data


def test_binding_free_energy_is_complex_minus_solvent_with_errors_in_quadrature() -> None:
    """ddG_bind = dG(complex) - dG(solvent)；两支独立，误差按平方和开根号合成；缺一支就没有数。
    ddG_bind = dG(complex) - dG(solvent); the legs are independent and their errors add in
    quadrature; with a leg missing there is no number."""
    complex_arm = {"dg_kcal_mol": -1.0, "ddg_kcal_mol": 0.3}
    solvent_arm = {"dg_kcal_mol": -0.6, "ddg_kcal_mol": 0.4}
    b = demo3.binding_free_energy(complex_arm, solvent_arm)
    assert b == {
        "dg_complex_kcal_mol": -1.0,
        "dg_complex_sigma": 0.3,
        "dg_solvent_kcal_mol": -0.6,
        "dg_solvent_sigma": 0.4,
        "ddg_bind_kcal_mol": pytest.approx(-0.4),
        "ddg_bind_sigma": pytest.approx(0.5),
    }
    # 没有这一路、MBAR 没给数（内存里是 nan，JSON 里是 null）、没有误差：都不给结合自由能。
    # An absent arm, no number from MBAR (nan in memory, null in the JSON), no error: no binding
    # free energy in any of these cases.
    assert demo3.binding_free_energy(None, solvent_arm) is None
    assert demo3.binding_free_energy(complex_arm, None) is None
    for broken in (
        {"dg_kcal_mol": None, "ddg_kcal_mol": None},
        {"dg_kcal_mol": float("nan"), "ddg_kcal_mol": float("nan")},
        {"dg_kcal_mol": -1.0},
    ):
        assert demo3.binding_free_energy(broken, solvent_arm) is None
        assert demo3.binding_free_energy(complex_arm, broken) is None


def test_binding_comparison_against_the_other_arm_and_against_experiment() -> None:
    """ON 对 OFF 的差和它的 sigma；各自对实验值的差；两支合计的墙钟时间和到拿到结果的时间之比。
    The difference of ON against OFF with its sigma; each against experiment; the wall time over
    both legs and the ratio of the times to solution."""
    legs = {
        "complex": leg_result("complex", (-1.0, 0.3), (-0.8, 0.3)),
        "solvent": leg_result("solvent", (-0.6, 0.4), (-0.7, 0.4)),
    }
    engines = {
        engine: demo3.binding_free_energy(
            legs["complex"]["engines"][engine], legs["solvent"]["engines"][engine]
        )
        for engine in ("off", "on")
    }
    # OFF：-1.0 - (-0.6) = -0.4；ON：-0.8 - (-0.7) = -0.1；两者的误差都是 0.5。
    # OFF: -1.0 - (-0.6) = -0.4; ON: -0.8 - (-0.7) = -0.1; an error of 0.5 for both.
    assert engines["off"]["ddg_bind_kcal_mol"] == pytest.approx(-0.4)
    assert engines["on"]["ddg_bind_kcal_mol"] == pytest.approx(-0.1)
    c = demo3.binding_comparison(engines, -0.24, legs)
    assert c["on_minus_off_kcal_mol"] == pytest.approx(0.3)
    assert c["on_minus_off_combined_sigma_kcal_mol"] == pytest.approx(math.sqrt(0.5))
    assert c["on_minus_off_sigma"] == pytest.approx(0.3 / math.sqrt(0.5))
    # 计算值减实验值：-0.4 - (-0.24) = -0.16 和 -0.1 - (-0.24) = 0.14；除以各自的误差 0.5。
    # Computed minus experimental: -0.4 - (-0.24) = -0.16 and -0.1 - (-0.24) = 0.14; over the
    # error of 0.5 of each.
    assert c["off_minus_experiment_kcal_mol"] == pytest.approx(-0.16)
    assert c["on_minus_experiment_kcal_mol"] == pytest.approx(0.14)
    assert c["off_minus_experiment_sigma"] == pytest.approx(-0.32)
    assert c["on_minus_experiment_sigma"] == pytest.approx(0.28)
    # 墙钟时间：两支各自那一路的合计，400 + 100 和 300 + 75；比值用两支的 measured：(380 + 95) / (290 + 70)。
    # Wall time: the totals of the arm in the two legs, 400 + 100 and 300 + 75; the ratio uses
    # `measured` of the two legs: (380 + 95) / (290 + 70).
    assert c["wall_s_off"] == pytest.approx(500.0) and c["wall_s_on"] == pytest.approx(375.0)
    assert c["time_to_solution_speedup"] == pytest.approx(475.0 / 360.0)
    assert c["time_to_solution_windows"] == {
        "complex": {"used": 11, "excluded": 0},
        "solvent": {"used": 11, "excluded": 0},
    }
    # 只有 OFF：没有 ON 对 OFF 的差，没有比值；OFF 对实验的差照常给出。
    # OFF alone: no difference of ON against OFF and no ratio; OFF against experiment still is
    # given.
    alone = {
        "complex": leg_result("complex", (-1.0, 0.3), None),
        "solvent": leg_result("solvent", (-0.6, 0.4), None),
    }
    c = demo3.binding_comparison({"off": engines["off"]}, -0.24, alone)
    assert c["on_minus_off_kcal_mol"] is None and c["on_minus_off_sigma"] is None
    assert c["off_minus_experiment_kcal_mol"] == pytest.approx(-0.16)
    assert c["on_minus_experiment_kcal_mol"] is None
    assert c["wall_s_off"] == pytest.approx(500.0) and c["wall_s_on"] is None
    assert c["time_to_solution_speedup"] is None


def test_binding_summary_needs_a_number_from_both_legs() -> None:
    """汇总只收两支都有自由能的引擎；一个都没有时不给汇总。
    The summary holds only engines with a free energy in both legs; with none there is no
    summary."""
    edge_block = {"target": "TYK2", "ligand_a": {"name": "a"}, "ligand_b": {"name": "b"}}
    experiment = {"ddg_bind_kcal_mol": -0.24, "source": "test"}
    environment = {"simulated": False}
    both = {
        "complex": leg_result("complex", (-1.0, 0.3), (-0.8, 0.3)),
        "solvent": leg_result("solvent", (-0.6, 0.4), (-0.7, 0.4)),
    }
    summary = demo3.binding_summary(edge_block, experiment, both, environment)
    assert summary["kind"] == "fep_binding"
    assert set(summary["engines"]) == {"off", "on"}
    assert summary["legs"] == {
        "complex": "demo3_fep_complex.json",
        "solvent": "demo3_fep_solvent.json",
    }
    assert summary["experiment"]["ddg_bind_kcal_mol"] == -0.24
    assert summary["legs_differ_in"] == []
    assert summary["windows"]["solvent"] == {
        "n_windows": 11,
        "production_ps_actual": 100.0,
        "contexts": "shared",
    }
    assert "not a converged prediction" in summary["note"]
    json.dumps(summary)
    # 蛋白-配体那一支没有 ON 这一路（None）：汇总里只有 OFF。
    # The protein-ligand leg has no ON arm (None): the summary holds OFF only.
    partial = dict(both, complex=leg_result("complex", (-1.0, 0.3), None))
    assert set(demo3.binding_summary(edge_block, experiment, partial, environment)["engines"]) == {
        "off"
    }
    # 没有哪个引擎在两支里都有数：OFF 只在一支里有，ON 的 MBAR 在另一支里没给数。
    # No engine has a number in both legs: OFF exists in one leg only, and MBAR gave no number
    # for ON in the other.
    nothing = {
        "complex": leg_result("complex", None, (-0.8, 0.3)),
        "solvent": leg_result("solvent", (-0.6, 0.4), (float("nan"), float("nan"))),
    }
    assert demo3.binding_summary(edge_block, experiment, nothing, environment) is None
    # 两支来自两次设置不同的运行：照样给汇总，但把差别列出来（体系本来就不同，不算）。
    # The legs come from two runs with different settings: the summary is still given, with the
    # differences listed (the System differs by design and does not count).
    other = dict(both, solvent=leg_result("solvent", (-0.6, 0.4), (-0.7, 0.4), production_ps=500.0))
    other["solvent"]["settings"] = dict(other["solvent"]["settings"], seed=7, padding_nm=3.0)
    summary = demo3.binding_summary(edge_block, experiment, other, environment)
    assert summary["legs_differ_in"] == ["production_ps", "settings.seed"]


# ==============================================================================================
# 一对小分子：乙烷 -> 丙烷 / a small pair of molecules: ethane -> propane
# ==============================================================================================
def small_edge() -> dict[str, Any]:
    """乙烷 -> 丙烷这条"边"，键和 demo3.tyk2_edge 的返回值相同。
    The "edge" ethane -> propane, with the keys of what demo3.tyk2_edge returns.

    RDKit 加氢之后的原子顺序：乙烷 C0 C1，H2 H3 H4 连 C0，H5 H6 H7 连 C1；丙烷 C0 C1 C2，H3 H4 H5 连 C0，
    H6 H7 连 C1，H8 H9 H10 连 C2。映射：两个碳和五个氢一一对应；乙烷的 H7 没有对应（被甲基取代），丙烷的
    C2、H8、H9、H10 没有对应。这正是 ejm_31 -> ejm_42 的那种变化：一个氢换成一个甲基。
    The atom order after RDKit added the hydrogens: ethane C0 C1, H2 H3 H4 on C0, H5 H6 H7 on C1;
    propane C0 C1 C2, H3 H4 H5 on C0, H6 H7 on C1, H8 H9 H10 on C2. The map pairs the two carbons
    and five hydrogens; H7 of ethane has no partner (the methyl group replaces it), nor have C2,
    H8, H9 and H10 of propane. That is the very change of ejm_31 -> ejm_42: a hydrogen becomes a
    methyl group."""
    chem = pytest.importorskip("rdkit.Chem")
    all_chem = pytest.importorskip("rdkit.Chem.AllChem")
    records = {}
    for name, smiles in (("ethane", "CC"), ("propane", "CCC")):
        mol = chem.AddHs(chem.MolFromSmiles(smiles))
        assert all_chem.EmbedMolecule(mol, randomSeed=7) == 0
        n_atoms = mol.GetNumAtoms()
        # 电荷：碳带负、氢带正，总和为零（数值只用来核对"原样带过去"）。
        # Charges: carbons negative, hydrogens positive, summing to zero (the values only serve to
        # check that they are carried over as they are).
        n_carbon = len(smiles)
        charges = [-0.03 * (n_atoms - n_carbon) / n_carbon] * n_carbon + [0.03] * (
            n_atoms - n_carbon
        )
        records[name] = {"molblock": chem.MolToMolBlock(mol), "charges": charges}
    mol_a = demo3.molecule_from_record(records["ethane"], "ethane")
    mol_b = demo3.molecule_from_record(records["propane"], "propane")
    return {
        "id": "small",
        "target": "TEST",
        "name_a": "ethane",
        "name_b": "propane",
        "mol_a": mol_a,
        "mol_b": mol_b,
        "charges_a": records["ethane"]["charges"],
        "charges_b": records["propane"]["charges"],
        "mapping": {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7},
        "exp_dg_a": -9.54,
        "exp_dg_b": -9.78,
        "source": "a test",
        "protein_pdb": str(PROJECT_DIR / "data" / "tyk2_openfe_benchmarks" / "protein.pdb"),
        "records": records,
    }


def test_molecule_from_record_keeps_coordinates_and_charges() -> None:
    """由记录生成的分子带氢，电荷原样写在每个原子上；电荷的个数不对时拒绝。
    The molecule built from a record has its hydrogens, and the charges sit on the atoms as they
    are; a wrong number of charges is refused."""
    edge = small_edge()
    mol = edge["mol_a"]
    assert mol.GetNumAtoms() == 8 and mol.GetProp("_Name") == "ethane"
    assert [atom.GetDoubleProp("PartialCharge") for atom in mol.GetAtoms()] == edge["charges_a"]
    assert [float(x) for x in mol.GetProp("atom.dprop.PartialCharge").split()] == edge["charges_a"]
    assert mol.GetNumConformers() == 1
    broken = dict(edge["records"]["ethane"], charges=[0.0] * 7)
    with pytest.raises(ValueError, match="7 partial charges for 8 atoms"):
        demo3.molecule_from_record(broken, "ethane")
    with pytest.raises(ValueError, match="cannot be parsed"):
        demo3.molecule_from_record({"molblock": "not a molblock", "charges": []}, "nothing")


def test_check_mapping_refuses_a_map_that_does_not_fit_the_ligands() -> None:
    """映射里的每一对必须是同一种元素、下标在分子之内、B 的原子不重复。
    Every pair of the map has to be one element, with indices inside the molecules and no atom of
    B used twice."""
    edge = small_edge()
    demo3.check_mapping(edge["mol_a"], edge["mol_b"], edge["mapping"])
    # 乙烷的 H2 对上丙烷的 C2。 / H2 of ethane paired with C2 of propane.
    with pytest.raises(ValueError, match="pairs H with C"):
        demo3.check_mapping(edge["mol_a"], edge["mol_b"], {**edge["mapping"], 2: 2})
    with pytest.raises(ValueError, match="two atoms of ligand A"):
        demo3.check_mapping(edge["mol_a"], edge["mol_b"], {**edge["mapping"], 7: 7})
    with pytest.raises(ValueError, match="outside the ligands"):
        demo3.check_mapping(edge["mol_a"], edge["mol_b"], {0: 0, 8: 1})


def test_hybrid_ligand_block_follows_the_order_of_the_hybrid_topology() -> None:
    """杂化结构：先是 A 的全部原子，再是只属于 B 的原子；角色由映射决定；键用列表里的位置。
    The hybrid structure: all atoms of A first, then those of B alone; the roles follow from the
    map; bonds use positions in the list."""
    edge = small_edge()
    block = demo3.hybrid_ligand_block(edge["mol_a"], edge["mol_b"], edge["mapping"])
    assert [a["element"] for a in block["atoms"]] == ["C", "C"] + ["H"] * 6 + ["C"] + ["H"] * 3
    assert [a["role"] for a in block["atoms"]] == ["core"] * 7 + ["unique_old"] + ["unique_new"] * 4
    # 乙烷的 7 条键，加上丙烷里连着新原子的 4 条：C1-C2（位置 1 和 8）、C2 的三个氢（8 和 9、10、11）。
    # The 7 bonds of ethane plus the 4 of propane that touch a new atom: C1-C2 (positions 1 and
    # 8) and the three hydrogens of C2 (8 with 9, 10, 11).
    assert len(block["bonds"]) == 11
    for bond in ([0, 1], [1, 7], [1, 8], [8, 9], [8, 10], [8, 11]):
        assert bond in block["bonds"], bond
    assert all(i < j for i, j in block["bonds"])
    # 没给坐标：A 的原子用 A 的坐标，新原子用 B 的坐标；单位从 Å 换成 nm。
    # No coordinates given: the atoms of A carry A's, the new atoms B's; Å become nm.
    own_a = edge["mol_a"].GetConformer().GetPositions() / 10.0
    own_b = edge["mol_b"].GetConformer().GetPositions() / 10.0
    assert block["atoms"][0]["xyz_nm"] == [round(float(x), 4) for x in own_a[0]]
    assert block["atoms"][8]["xyz_nm"] == [round(float(x), 4) for x in own_b[2]]
    # 给了坐标（冻结体系里准备好的坐标）：照给的写。
    # Coordinates given (those prepared in the frozen system): written as given.
    given = np.arange(36, dtype=float).reshape(12, 3)
    block = demo3.hybrid_ligand_block(edge["mol_a"], edge["mol_b"], edge["mapping"], given)
    assert block["atoms"][11]["xyz_nm"] == [33.0, 34.0, 35.0]
    assert json.loads(json.dumps(block)) == block


def test_ligand_display_and_depictions_mark_the_atoms_outside_the_map() -> None:
    """汇总里的配体条目：不在映射里的原子标成 "unique"；结构图是 SVG；画图出错只记 None。
    The ligand entries of the summary: atoms outside the map are "unique"; the depictions are SVG;
    a failure to draw stores None and nothing else."""
    edge = small_edge()
    svg_a, svg_b = demo3.ligand_depictions(edge["mol_a"], edge["mol_b"], edge["mapping"])
    for svg in (svg_a, svg_b):
        assert isinstance(svg, str) and "<svg" in svg and "</svg>" in svg
        # 背景透明（没有底色的矩形）；突出显示的原子各画一个椭圆，两张图里都只有一个：乙烷是那个氢，丙烷是
        # 甲基的碳（它的氢不画）。
        # A transparent background (no rectangle behind the picture); every highlighted atom is
        # drawn with one ellipse, and each picture has exactly one: the hydrogen in ethane, the
        # carbon of the methyl group in propane (whose hydrogens are not drawn).
        assert "<rect" not in svg
        assert svg.count("<ellipse") == 1
    # 乙烷的图里留着那个要被取代的氢（否则这个差别画不出来）：C-C 和 C-H 两条键。丙烷的图不画氢：C-C-C
    # 两条键，没有第三条。
    # The picture of ethane keeps the hydrogen that is replaced (the difference could not be drawn
    # otherwise): the two bonds C-C and C-H. That of propane shows no hydrogen: the two bonds of
    # C-C-C and no third one.
    assert "bond-1" in svg_a and "bond-2" not in svg_a
    assert "bond-1" in svg_b and "bond-2" not in svg_b
    assert "atom-2" in svg_a and "atom-3" not in svg_a
    entry = demo3.ligand_display(edge["mol_a"], "ethane", -9.54, [7], svg_a)
    assert entry["name"] == "ethane" and entry["exp_dg_kcal_mol"] == -9.54
    assert entry["smiles"] == "CC" and entry["svg"] is svg_a
    assert [a["role"] for a in entry["atoms"]] == ["core"] * 7 + ["unique"]
    assert [a["element"] for a in entry["atoms"]] == ["C", "C"] + ["H"] * 6
    assert entry["bonds"][0] == [0, 1, 1.0] and len(entry["bonds"]) == 7
    assert all(i < j for i, j, _order in entry["bonds"])
    json.dumps(entry)


def test_a_depiction_that_cannot_be_drawn_is_none_and_stops_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """画图的函数抛异常：两张图都记 None，打印说明，不向外抛；汇总里的其余内容照常生成。
    The drawing function raises: both pictures are None, a note is printed, nothing propagates,
    and the rest of the summary is built all the same."""
    edge = small_edge()

    def broken(*_positional: Any, **_keywords: Any) -> Any:
        """假装 RDKit 画不出来。 / Pretend RDKit cannot draw."""
        raise RuntimeError("no drawing today")

    monkeypatch.setattr(demo3, "_depiction", broken)
    assert demo3.ligand_depictions(edge["mol_a"], edge["mol_b"], edge["mapping"]) == (None, None)
    block, experiment = demo3.binding_edge(edge)
    assert "could not be drawn" in capsys.readouterr().out
    assert block["ligand_a"]["svg"] is None and block["ligand_b"]["svg"] is None
    assert [a["role"] for a in block["ligand_b"]["atoms"]].count("unique") == 4
    assert block["n_mapped"] == 7 and block["mapping"] == edge["mapping"]
    assert block["target"] == "TEST" and block["source"] == "a test"
    # 蛋白结构文件的路径相对于项目目录。 / The path of the protein structure is relative to the
    # project directory.
    assert block["protein_pdb"] == "data/tyk2_openfe_benchmarks/protein.pdb"
    # 实验的 ddG = B 的减 A 的。 / The experimental ddG = that of B minus that of A.
    assert experiment == {"ddg_bind_kcal_mol": pytest.approx(-0.24), "source": "a test"}


# ==============================================================================================
# 汇总文件：只在两支都有数时写 / the summary file: written only when both legs have a number
# ==============================================================================================
def test_binding_file_is_written_only_when_both_legs_have_a_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """write_binding：两支齐全才写文件；本次没有运行的那一支从磁盘读回；别的边、没完成的、模拟的结果不算。
    write_binding: the file is written only with both legs; a leg this run did not compute is read
    back from disk; a result of another edge, an unfinished or a simulated one does not count."""
    edge = small_edge()
    monkeypatch.setattr(demo3, "tyk2_edge", lambda: edge)
    drawn: list[tuple[Any, ...]] = []

    def plot_binding(*arguments: Any) -> str:
        """假的画图函数：只记下调用的参数。 / A fake drawing function that records its arguments."""
        drawn.append(arguments)
        return str(arguments[2])

    monkeypatch.setattr(demo3.plot_on_off, "plot_binding", plot_binding, raising=False)
    environment = {"simulated": False}
    binding_path = tmp_path / demo3.BINDING_JSON_NAME
    complex_leg = leg_result("complex", (-1.0, 0.3), (-0.8, 0.3))
    solvent_leg = leg_result("solvent", (-0.6, 0.4), (-0.7, 0.4))

    # ---- 只有一支，磁盘上也没有另一支：不写 / one leg, the other not on disk either: nothing ----
    assert (
        demo3.write_binding(
            str(tmp_path), "tyk2", {"complex": complex_leg}, environment, False, "light"
        )
        is None
    )
    assert not binding_path.exists() and not drawn
    assert "needs the results of both legs" in capsys.readouterr().out

    # ---- 两支都在本次运行里 / both legs from this run ----
    results = {"complex": complex_leg, "solvent": solvent_leg}
    binding = demo3.write_binding(str(tmp_path), "tyk2", results, environment, False, "dark")
    on_disk = json.loads(binding_path.read_text(encoding="utf-8"))
    assert on_disk["kind"] == "fep_binding" and set(on_disk["engines"]) == {"off", "on"}
    assert on_disk["engines"]["off"]["ddg_bind_kcal_mol"] == pytest.approx(-0.4)
    assert on_disk["engines"]["off"]["ddg_bind_sigma"] == pytest.approx(0.5)
    assert on_disk["comparison"]["off_minus_experiment_kcal_mol"] == pytest.approx(-0.16)
    assert on_disk["edge"]["ligand_a"]["name"] == "ethane"
    # JSON 的键都是字符串：映射的键读回来是 "0"、"1" ...
    # JSON keys are strings: the keys of the map read back as "0", "1" ...
    assert on_disk["edge"]["mapping"]["2"] == 3 and on_disk["edge"]["n_mapped"] == 7
    assert binding["engines"]["on"]["ddg_bind_kcal_mol"] == pytest.approx(-0.1)
    # 画图函数拿到的是：汇总的路径、输出目录、图的路径、配色。
    # The drawing function received: the path of the summary, the output directory, the path of
    # the figure, the colour scheme.
    assert drawn == [
        (str(binding_path), str(tmp_path), str(tmp_path / demo3.BINDING_PNG_NAME), "dark")
    ]
    text = capsys.readouterr().out
    for phrase in (
        "relative binding free energy (TEST: ethane -> propane)",
        "ddG_bind(ON) - ddG_bind(OFF) = +0.30 kcal/mol",
        "experiment: ddG_bind = -0.24 kcal/mol",
        "OFF against experiment: computed minus experimental = -0.16 kcal/mol",
        "500 s for OFF, 375 s for ON",
        "not a converged prediction",
    ):
        assert phrase in text, phrase

    # ---- 一支在本次运行里，另一支从磁盘读回 / one leg from this run, the other read from disk ----
    binding_path.unlink()
    solvent_path = tmp_path / demo3.leg_files("solvent")["json"]
    solvent_path.write_text(json.dumps(solvent_leg), encoding="utf-8")
    assert demo3.read_leg_result(str(tmp_path), "solvent", "tyk2", False)["leg"] == "solvent"
    binding = demo3.write_binding(
        str(tmp_path), "tyk2", {"complex": complex_leg}, environment, False, "light"
    )
    assert binding is not None and binding_path.exists()
    # 磁盘上的那一支不合用：别的边、没完成、模拟的结果、读不了的文件。
    # The leg on disk does not qualify: another edge, unfinished, a simulated result, an
    # unreadable file.
    binding_path.unlink()
    for change in (
        {"edge_id": "benzene_toluene"},
        {"stage": "sampling"},
        {"environment": {"simulated": True}},
        {"kind": "md_on_off"},
    ):
        solvent_path.write_text(json.dumps(dict(solvent_leg, **change)), encoding="utf-8")
        assert demo3.read_leg_result(str(tmp_path), "solvent", "tyk2", False) is None, change
        assert (
            demo3.write_binding(
                str(tmp_path), "tyk2", {"complex": complex_leg}, environment, False, "light"
            )
            is None
        )
        assert not binding_path.exists()
    solvent_path.write_text("{ not json", encoding="utf-8")
    assert demo3.read_leg_result(str(tmp_path), "solvent", "tyk2", False) is None

    # ---- 两支都在，但没有哪个引擎两支都有数：不写 / both legs, yet no engine has both numbers ----
    capsys.readouterr()
    no_number = {
        "complex": leg_result("complex", (-1.0, 0.3), None),
        "solvent": leg_result("solvent", None, (-0.7, 0.4)),
    }
    assert (
        demo3.write_binding(str(tmp_path), "tyk2", no_number, environment, False, "light") is None
    )
    assert not binding_path.exists()
    assert "no engine has a free energy in both legs" in capsys.readouterr().out
    # ---- 只有溶剂一支的小体系没有结合自由能 / the solvent-only toy edge has no binding free energy ----
    toy = {"solvent": leg_result("solvent", (-0.6, 0.4), (-0.7, 0.4), edge_id="benzene_toluene")}
    assert (
        demo3.write_binding(str(tmp_path), "benzene_toluene", toy, environment, False, "light")
        is None
    )
    assert not binding_path.exists()


def test_a_missing_or_failing_plot_binding_never_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """plot_on_off 里没有 plot_binding，或者它抛异常：返回 None，打印说明，不向外抛。
    plot_on_off without plot_binding, or one that raises: None is returned, a note is printed,
    nothing propagates."""
    json_path = str(tmp_path / demo3.BINDING_JSON_NAME)
    png_path = str(tmp_path / demo3.BINDING_PNG_NAME)
    monkeypatch.delattr(demo3.plot_on_off, "plot_binding", raising=False)
    assert demo3.draw_binding_figure(json_path, str(tmp_path), png_path, "light") is None
    assert "has no plot_binding" in capsys.readouterr().out

    def failing(*_arguments: Any) -> str:
        """假装画图出错。 / Pretend the drawing fails."""
        raise ValueError("no figure today")

    monkeypatch.setattr(demo3.plot_on_off, "plot_binding", failing, raising=False)
    assert demo3.draw_binding_figure(json_path, str(tmp_path), png_path, "light") is None
    captured = capsys.readouterr()
    assert "could not be drawn" in captured.out and "no figure today" in captured.err


# ==============================================================================================
# 非键约定和电荷核对：手工搭的三个粒子 / conventions and the charge check on three hand-made particles
# ==============================================================================================
def three_particle_system(switch_nm: float | None, custom_correction: bool) -> mm.System:
    """一个"杂化配体"只有三个原子的 System：粒子 0 是共有的，粒子 1 只属于 A，粒子 2 只属于 B。
    A System whose "hybrid ligand" has three atoms: particle 0 is shared, particle 1 belongs to A
    only and particle 2 to B only.

    A 的电荷 [0.1, -0.1]，B 的电荷 [0.3, -0.3]，映射 {0: 0}。按 OpenFE 杂化拓扑的存法：共有原子带一个随
    lambda_electrostatics_core 变化的 offset（0.3 - 0.1），只属于 B 的原子电荷是 0、带一个随
    lambda_electrostatics_insert 变化的 offset（-0.3）。
    Charges [0.1, -0.1] in A and [0.3, -0.3] in B, with the map {0: 0}. Stored the way OpenFE's
    hybrid topology does: the shared atom has an offset following lambda_electrostatics_core
    (0.3 - 0.1), and the atom of B alone has charge 0 with an offset following
    lambda_electrostatics_insert (-0.3)."""
    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    native = mm.NonbondedForce()
    native.setNonbondedMethod(mm.NonbondedForce.PME)
    native.setCutoffDistance(0.9)
    native.setUseDispersionCorrection(True)
    if switch_nm is not None:
        native.setUseSwitchingFunction(True)
        native.setSwitchingDistance(switch_nm)
    for charge in (0.1, -0.1, 0.0):
        native.addParticle(charge, 0.3, 0.1)
    for name in ("lambda_electrostatics_core", "lambda_electrostatics_insert"):
        native.addGlobalParameter(name, 0.0)
    native.addParticleParameterOffset("lambda_electrostatics_core", 0, 0.2, 0.0, 0.0)
    native.addParticleParameterOffset("lambda_electrostatics_insert", 2, -0.3, 0.0, 0.0)
    system.addForce(native)
    custom = mm.CustomNonbondedForce("0")
    custom.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    custom.setCutoffDistance(0.9)
    custom.setUseLongRangeCorrection(custom_correction)
    for _ in range(3):
        custom.addParticle([])
    system.addForce(custom)
    return system


def test_system_conventions_reads_the_switch_and_the_two_corrections() -> None:
    """非键约定从 System 里读出：截断、switching 的起点、两个长程修正；两个体系的约定可以直接比较。
    The nonbonded conventions are read from the System: cutoff, start of the switch, the two
    long-range corrections; the conventions of two Systems compare directly."""
    fixture_like = demo3.system_conventions(three_particle_system(0.8, True))
    assert fixture_like == {
        "cutoff_nm": pytest.approx(0.9),
        "lj_switch_distance_nm": pytest.approx(0.8),
        "native_dispersion_correction": True,
        "use_dispersion_correction": True,
    }
    openfe_default = demo3.system_conventions(three_particle_system(None, False))
    assert openfe_default["lj_switch_distance_nm"] is None
    assert openfe_default["use_dispersion_correction"] is False
    different = [key for key in fixture_like if fixture_like[key] != openfe_default[key]]
    assert different == ["lj_switch_distance_nm", "use_dispersion_correction"]
    # 没有非键力的 System。 / A System without nonbonded forces.
    assert demo3.system_conventions(mm.System()) == {
        "cutoff_nm": None,
        "lj_switch_distance_nm": None,
        "native_dispersion_correction": False,
        "use_dispersion_correction": False,
    }


def test_hybrid_charge_check_compares_both_ligands_with_the_dataset() -> None:
    """杂化 System 里两个配体的电荷都要等于数据集的；任何一个原子差了就通不过。
    The charges of both ligands inside the hybrid System have to equal the dataset's; a single
    atom that differs fails the check."""
    system = three_particle_system(0.8, True)
    charges_a, charges_b, mapping = [0.1, -0.1], [0.3, -0.3], {0: 0}
    check = demo3.hybrid_charge_check(system, [0, 1], [2], charges_a, charges_b, mapping)
    assert check["ok"] is True
    assert check["max_abs_diff_a_e"] == pytest.approx(0.0, abs=1e-12)
    assert check["max_abs_diff_b_e"] == pytest.approx(0.0, abs=1e-12)
    assert check["tolerance_e"] == demo3.CHARGE_TOLERANCE_E
    # A 的一个电荷不对。 / One charge of A is off.
    off_a = demo3.hybrid_charge_check(system, [0, 1], [2], [0.1, -0.11], charges_b, mapping)
    assert off_a["ok"] is False and off_a["max_abs_diff_a_e"] == pytest.approx(0.01)
    # 只属于 B 的那个原子的电荷不对。 / The charge of the atom of B alone is off.
    off_b = demo3.hybrid_charge_check(system, [0, 1], [2], charges_a, [0.3, -0.25], mapping)
    assert off_b["ok"] is False and off_b["max_abs_diff_b_e"] == pytest.approx(0.05)
    # 原子顺序错了（把 A 的两个原子对调）：电荷对不上，这正是它要发现的。
    # A wrong atom order (the two atoms of A swapped): the charges do not match, which is the very
    # thing the check is there to find.
    swapped = demo3.hybrid_charge_check(system, [1, 0], [2], charges_a, charges_b, mapping)
    assert swapped["ok"] is False
    with pytest.raises(ValueError, match="do not match"):
        demo3.hybrid_charge_check(system, [0], [2], charges_a, charges_b, mapping)
    with pytest.raises(ValueError, match="no NonbondedForce"):
        demo3.hybrid_charge_check(mm.System(), [0, 1], [2], charges_a, charges_b, mapping)


# ==============================================================================================
# 每个窗口的起点：刚搭好的体系和已经准备好的体系 / the start of a window: a fresh and a prepared system
# ==============================================================================================
def periodic_system() -> tuple[mm.System, np.ndarray, np.ndarray, np.ndarray]:
    """一个 3 nm 立方盒子里的 27 个互不作用的粒子，带一个全局参数 "lam"；返回 (System, 坐标, 速度, 盒子)。
    27 particles that do not interact in a cubic box of 3 nm, with one global parameter "lam";
    returns (System, positions, velocities, box)."""
    system = mm.System()
    box = 3.0 * np.eye(3)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(0.9)
    force.addGlobalParameter("lam", 0.0)
    grid = np.arange(3) + 0.5
    positions = np.array([[x, y, z] for x in grid for y in grid for z in grid], dtype=float)
    for _ in positions:
        system.addParticle(40.0)
        force.addParticle(0.0, 0.3, 0.0)
    system.addForce(force)
    velocities = np.full_like(positions, 0.25)
    return system, positions, velocities, box


def test_a_prepared_start_is_continued_without_minimisation_or_new_velocities() -> None:
    """已经准备好的体系（带速度和盒子）：平衡从它的状态接着跑，不最小化，也不重新生成速度。
    A prepared system (with velocities and a box): the equilibration carries on from its state,
    without a minimisation and without new velocities."""
    system, positions, velocities, box = periodic_system()
    plat = cc.Plat(mm.Platform.getPlatformByName("Reference"), {}, "Reference", "cpu-default")
    # 0 步：返回的就是给进去的状态（没有最小化、没有换速度），所以可以逐个数比较。
    # 0 steps: what comes back is the state that went in (no minimisation, no new velocities), so
    # it can be compared number by number.
    start = demo3.continue_prepared_start(
        system, positions, velocities, box, plat, 0, 11, 298.15, 1.0, {"lam": 0.5}
    )
    assert start.positions == pytest.approx(positions)
    assert start.velocities == pytest.approx(velocities)
    assert start.box == pytest.approx(box) and start.n_atoms == 27
    assert start.info["minimized"] is False and start.info["velocities"] == "continued"
    assert start.info["ensemble"] == "npt" and start.info["equil_steps"] == 0
    assert start.info["box_nm"] == [3.0, 3.0, 3.0]
    assert math.isfinite(start.info["potential_energy_kj_mol"])
    # 交给两路的 System 不带恒压器（各路自己加）；调用方的 System 没有被改动。
    # The System handed to the arms carries no barostat (each arm adds its own); the caller's
    # System was not touched.
    handed_over = mm.XmlSerializer.deserialize(start.system_xml)
    assert [type(f).__name__ for f in handed_over.getForces()] == ["NonbondedForce"]
    assert [type(f).__name__ for f in system.getForces()] == ["NonbondedForce"]
    # 走几步：状态变了，原子数和盒子的形状不变，能量有限。
    # A few steps: the state has changed, the atom count and the shape of the box have not, and
    # the energy is finite.
    moved = demo3.continue_prepared_start(
        system, positions, velocities, box, plat, 20, 11, 298.15, 1.0, {"lam": 0.5}
    )
    assert moved.positions.shape == (27, 3) and moved.box.shape == (3, 3)
    assert not np.allclose(moved.velocities, velocities)
    # 没有的全局参数像 OpenMM 一样报错，而不是被悄悄忽略。
    # A global parameter that does not exist raises as in OpenMM instead of being ignored.
    with pytest.raises(Exception, match="lambda_missing"):
        demo3.continue_prepared_start(
            system, positions, velocities, box, plat, 0, 11, 298.15, 1.0, {"lambda_missing": 1.0}
        )


def test_the_start_of_a_window_depends_on_whether_the_leg_carries_velocities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """刚搭好的体系（没有速度）交给 cc.prepare_start；已经准备好的体系交给 continue_prepared_start。两者都用
    这个窗口自己的 lambda 状态和种子 args.seed + 窗口序号。
    A fresh system (no velocities) goes to cc.prepare_start, a prepared one to
    continue_prepared_start. Both receive the lambda state of this window and the seed
    args.seed + window number."""
    system, positions, velocities, box = periodic_system()
    args = demo3.parse_args(["--equil-ps", "1", "--seed", "100"])
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        demo3.cc,
        "prepare_start",
        lambda *positional, **keywords: calls.append(("fresh", positional, keywords)),
    )
    monkeypatch.setattr(
        demo3,
        "continue_prepared_start",
        lambda *positional, **keywords: calls.append(("prepared", positional, keywords)),
    )
    edge = dict(tiny_edge(), positions=positions * unit.nanometer, velocities=None, box=None)
    demo3.prepare_window_start(system, edge, 2, None, args)
    kind, positional, keywords = calls[-1]
    assert kind == "fresh" and positional[0] is system
    # 1 ps，每步 2 fs：500 步。 / 1 ps at 2 fs per step: 500 steps.
    assert (keywords["equil_steps"], keywords["seed"], keywords["ensemble"]) == (500, 102, "npt")
    assert keywords["parameters"] == edge["states"][2] and keywords["temperature_k"] == 298.15
    prepared = dict(edge, velocities=velocities, box=box)
    demo3.prepare_window_start(system, prepared, 1, None, args)
    kind, positional, keywords = calls[-1]
    assert kind == "prepared" and not keywords
    assert positional[1] == pytest.approx(positions) and positional[2] is velocities
    assert positional[3] is box and positional[5:] == (500, 101, 298.15, 1.0, edge["states"][1])


# ==============================================================================================
# 真实的 TYK2 数据：两支都在 CPU 上搭一遍 / the real TYK2 data: both legs built on the CPU
# ==============================================================================================
def real_tyk2_edge() -> dict[str, Any]:
    """真实的 TYK2 这条边；cupo_targets.py 或数据文件不在时跳过测试。
    The real TYK2 edge; the test is skipped when cupo_targets.py or the data files are missing."""
    pytest.importorskip("rdkit")
    pytest.importorskip("cupo_targets")
    try:
        return demo3.tyk2_edge()
    except (OSError, SystemExit) as err:
        pytest.skip("the TYK2 data files are not available: %s" % err)


def test_the_tyk2_edge_is_the_one_of_the_dataset() -> None:
    """ejm_31 -> ejm_42：31 个原子有映射，一个氢换成一个甲基；实验的 ddG 是 -0.24 kcal/mol。
    ejm_31 -> ejm_42: 31 mapped atoms, a hydrogen replaced by a methyl group; the experimental ddG
    is -0.24 kcal/mol."""
    edge = real_tyk2_edge()
    assert (edge["name_a"], edge["name_b"], edge["target"]) == ("ejm_31", "ejm_42", "TYK2")
    mol_a, mol_b, mapping = edge["mol_a"], edge["mol_b"], edge["mapping"]
    assert (mol_a.GetNumAtoms(), mol_b.GetNumAtoms(), len(mapping)) == (32, 35, 31)
    unique_a = [i for i in range(32) if i not in mapping]
    unique_b = [j for j in range(35) if j not in set(mapping.values())]
    assert [mol_a.GetAtomWithIdx(i).GetSymbol() for i in unique_a] == ["H"]
    assert [mol_b.GetAtomWithIdx(j).GetSymbol() for j in unique_b] == ["C", "H", "H", "H"]
    assert edge["exp_dg_b"] - edge["exp_dg_a"] == pytest.approx(-0.24)
    # 两个配体都不带电。 / Both ligands are neutral.
    assert sum(edge["charges_a"]) == pytest.approx(0.0, abs=1e-6)
    assert sum(edge["charges_b"]) == pytest.approx(0.0, abs=1e-6)
    block, experiment = demo3.binding_edge(edge)
    assert experiment["ddg_bind_kcal_mol"] == pytest.approx(-0.24)
    assert block["ligand_a"]["smiles"] != block["ligand_b"]["smiles"]
    assert [a["role"] for a in block["ligand_b"]["atoms"]].count("unique") == 4
    for key in ("ligand_a", "ligand_b"):
        assert "<svg" in block[key]["svg"]
    json.dumps(block)


def test_the_complex_leg_is_the_frozen_fixture_with_the_default_schedule() -> None:
    """蛋白-配体那一支：冻结体系的坐标、速度、盒子，OpenFE 的默认日程和热力学设置；配体电荷等于数据集的。
    The protein-ligand leg: positions, velocities and box of the frozen fixture, OpenFE's default
    schedule and thermodynamic settings; the ligand charges equal the dataset's."""
    real_tyk2_edge()
    pytest.importorskip("openfe")
    leg = demo3.build_tyk2_complex_leg(5)
    assert leg["n_atoms"] == 34082 and len(leg["alchemical_atoms"]) == 36
    assert leg["lambdas"] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert len(leg["states"]) == 5 and len(leg["states"][0]) == 9
    assert (leg["temperature_k"], leg["pressure_bar"], leg["timestep_fs"]) == (298.15, 1.0, 4.0)
    # 已经准备好的体系：带速度和盒子，平衡时不再最小化。
    # A prepared system: it carries velocities and a box, and its equilibration skips the
    # minimisation.
    assert leg["velocities"].shape == (34082, 3) and leg["box"].shape == (3, 3)
    assert leg["positions"].value_in_unit(unit.nanometer).shape == (34082, 3)
    assert leg["protocol"] is None and leg["factory"] is None
    info = leg["info"]
    assert info["ligand_charges"]["ok"] is True
    assert info["ligand_charges"]["max_abs_diff_a_e"] <= demo3.CHARGE_TOLERANCE_E
    assert info["mapped_atoms"] == 31 and info["hydrogen_mass_amu"] == pytest.approx(3.0, abs=0.01)
    assert info["atom_classes"] == {
        "unique_old_atoms": 1,
        "unique_new_atoms": 4,
        "core_atoms": 31,
        "environment_atoms": 34046,
    }
    assert info["conventions"]["lj_switch_distance_nm"] == pytest.approx(0.8)
    assert info["conventions"]["use_dispersion_correction"] is True
    roles = [a["role"] for a in leg["ligand"]["atoms"]]
    assert (roles.count("core"), roles.count("unique_old"), roles.count("unique_new")) == (31, 1, 4)
    # 盒子够宽，融合也建得出来（都在 CPU 上判断，不碰插件）。
    # The box is wide enough and the fusion can be built (both judged on the CPU, without the
    # plugin).
    system = mm.XmlSerializer.deserialize(leg["system_xml"])
    assert cc.on_blockers(system, "npt", None) == []
    definition = demo3.cupo_alchemy.build_fused_definition(system, "auto")[0]
    assert "mask=" in definition.getName()
    assert (
        demo3.build_leg("tyk2", "complex", demo3.parse_args(["--windows", "3"]), "cpu")["leg"]
        == "complex"
    )


def test_the_solvent_leg_is_built_on_the_cpu_with_the_charges_of_the_dataset() -> None:
    """溶剂那一支：OpenFE 在 CPU 上搭建（dry），配体电荷等于数据集的，非键约定和冻结体系相同，盒子够宽。
    The solvent leg: built by OpenFE on the CPU (dry), with the ligand charges of the dataset, the
    nonbonded conventions of the frozen fixture and a box that is wide enough."""
    real_tyk2_edge()
    pytest.importorskip("openfe")
    leg = demo3.build_tyk2_solvent_leg(1.7, 5, None, "cpu")
    info = leg["info"]
    assert info["charges"] == "dataset" and info["mapped_atoms"] == 31
    assert info["ligand_charges"]["ok"] is True
    assert info["ligand_charges"]["max_abs_diff_a_e"] <= demo3.CHARGE_TOLERANCE_E
    assert info["ligand_charges"]["max_abs_diff_b_e"] <= demo3.CHARGE_TOLERANCE_E
    assert info["atom_classes"]["core_atoms"] == 31
    assert info["atom_classes"]["unique_old_atoms"] == 1
    assert info["atom_classes"]["unique_new_atoms"] == 4
    assert len(leg["alchemical_atoms"]) == 36
    # 非键约定照冻结体系来。 / The nonbonded conventions follow the frozen fixture.
    wanted = demo3.system_conventions(demo3._tyk2_fixture()[1])
    assert info["conventions"] == wanted == info["matched_to_complex_leg"]
    assert info["ion_concentration_molar"] == demo3.TYK2_SALT_MOLAR
    # OpenFE 刚搭好的体系：没有速度，盒子在 System 里。立方盒子，边长至少是插件 NPT 的下限。
    # A System fresh from OpenFE: no velocities, the box inside the System. A cube whose edge is
    # at least the plugin's lower bound for NPT.
    assert leg["velocities"] is None and leg["box"] is None
    system = mm.XmlSerializer.deserialize(leg["system_xml"])
    assert system.getNumParticles() == leg["n_atoms"] > 3000
    widths = cc.perpendicular_widths_nm(system.getDefaultPeriodicBoxVectors())
    assert max(widths) - min(widths) < 1e-6
    assert min(widths) >= 3.0 * cc.CUTOFF_NM * cc.NPT_BOX_MARGIN
    assert cc.on_blockers(system, "npt", None) == []
    # 两支是同一个变换：同样的状态表，同样的杂化配体（元素、角色、键）。
    # The two legs are the same transformation: the same table of states and the same hybrid
    # ligand (elements, roles, bonds).
    edge = demo3.tyk2_edge()
    expected = demo3.hybrid_ligand_block(edge["mol_a"], edge["mol_b"], edge["mapping"])
    for key in ("element", "role"):
        assert [a[key] for a in leg["ligand"]["atoms"]] == [a[key] for a in expected["atoms"]]
    assert leg["ligand"]["bonds"] == expected["bonds"]
    assert leg["states"] == demo3.build_tyk2_complex_leg(5)["states"]


# ==============================================================================================
# run_leg 的采样循环：出错、作废、续跑，两种 Context 用法都要行
# The sampling loop of run_leg: failure, voided window and resume have to work in both modes
# ==============================================================================================
class Abort(BaseException):
    """模拟进程被中止：它不是 Exception，run_leg 的任何 except 都接不住。
    Stands for an aborted process: it is no Exception, and no except clause of run_leg catches it."""


class ScriptedFactory(FakeFactory):
    """按脚本出错的 cc.make_sim 替身：script[引擎] 依次给出这个引擎第 1、2 ... 个 Sim 在第几次 step 出错
    （None = 不出错），abort[引擎] 同理但抛 Abort。
    A stand-in for cc.make_sim that fails to a script: script[engine] lists, for the 1st, 2nd ...
    Sim of that engine, the call of step that fails (None = none); abort[engine] does the same
    with Abort."""

    def __init__(
        self,
        script: dict[str, list[int | None]] | None = None,
        abort: dict[str, list[int | None]] | None = None,
    ) -> None:
        super().__init__()
        self.script = script or {}
        self.abort = abort or {}
        self.built: dict[str, int] = {"off": 0, "on": 0}

    def __call__(self, start: Any, engine: str, plat: Any, nv: Any, **keywords: Any) -> FakeSim:
        """建一个 FakeSim，并照脚本给它安排出错的那一次 step。
        Build a FakeSim and schedule the failing call of step the script names."""
        sim = super().__call__(start, engine, plat, nv, **keywords)
        number = self.built[engine]
        self.built[engine] += 1
        failures = self.script.get(engine, [])
        aborts = self.abort.get(engine, [])
        if number < len(failures):
            sim.integrator.fail_at_call = failures[number]
        if number < len(aborts) and aborts[number] is not None:
            original, at_call = sim.integrator.step, aborts[number]

            def step(steps: int) -> None:
                """到了脚本指定的那一次就中止进程。 / Abort at the call the script names."""
                if sim.integrator.calls + 1 == at_call:
                    raise Abort()
                original(steps)

            sim.integrator.step = step
        return sim


class FakeSampler:
    """cc.GpuSampler 的替身：一个什么也不采的上下文管理器。
    A stand-in for cc.GpuSampler: a context manager that samples nothing."""

    def __init__(self, index: int) -> None:
        self.index = index

    def __enter__(self) -> FakeSampler:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def summary(self, window: Any = None) -> dict[str, Any]:
        """没有读数。 / No readings."""
        return {}


def run_fake_leg(
    monkeypatch: pytest.MonkeyPatch,
    out_dir: Path,
    contexts: str,
    factory: ScriptedFactory,
    disturbed_looks: tuple[int, ...] = (),
) -> dict[str, Any]:
    """用假的搭建、平衡、一致性检查、Sim 和 nvidia-smi 运行一次 demo3.run_leg；返回它的结果字典。
    Run demo3.run_leg once with a fake set-up, equilibration, Hamiltonian check, Sim and
    nvidia-smi; returns its result dict.

    contexts         "shared" 或 "per-window"。 / "shared" or "per-window".
    factory          cc.make_sim 的替身。 / the stand-in for cc.make_sim.
    disturbed_looks  采样前的第几次 GPU 检查（从 1 数）报告"有别的负载"。
                     which looks at the GPU before sampling (counted from 1) report a foreign load.

    三个窗口、每个窗口两个样本；苯 -> 甲苯的溶剂一支（不需要数据文件）。真实运行的是 run_leg 自己的全部
    逻辑：续跑、采样循环、重试、记账、存盘、MBAR 之后的汇总和 report。
    Three windows of two samples each; the solvent leg of benzene -> toluene (which needs no data
    file). What really runs is all the logic of run_leg itself: the resume, the sampling loop,
    the retries, the bookkeeping, the saving, the totals after MBAR and report."""
    args = demo3.parse_args(
        [
            "--edge",
            "benzene_toluene",
            "--contexts",
            contexts,
            "--windows",
            "3",
            "--out",
            str(out_dir),
        ]
    )
    args.prod_ps, args.sample_ps, args.warmup, args.thermal_warmup_s = 0.8, 0.4, 5, 0.0
    system = mm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    edge = dict(
        tiny_edge(),
        name="tiny (solvent leg)",
        n_atoms=2,
        system_xml=mm.XmlSerializer.serialize(system),
        positions=None,
        velocities=None,
        box=None,
        protocol=None,
        ligand=None,
        alchemical_atoms=[0],
        info={"charges": "am1bcc", "mapped_atoms": 1, "atom_classes": {"core_atoms": 1}},
        system_source="a test",
        edge_id="benzene_toluene",
        leg="solvent",
    )
    starts = tiny_starts()
    for start in starts:
        # run_leg 在一致性检查之前要从每个起点的 System 里读盒子，所以这里给它一个真的 System。
        # Before the Hamiltonian check run_leg reads the box from the System of every start, so a
        # real System is supplied here.
        start.system_xml = edge["system_xml"]
        start.info["box_nm"] = [3.0, 3.0, 3.0]
    looks = {"count": 0}

    def wait_for_quiet_gpu(index: int, max_wait_s: float) -> dict[str, Any]:
        """假的"等 GPU 空下来"：不等，按脚本报告安静与否。
        A fake wait for a quiet GPU: no waiting, quiet or not as scripted."""
        looks["count"] += 1
        quiet = looks["count"] not in disturbed_looks
        return {"quiet": quiet, "waited_s": 0.0, "foreign": None, "budget_left_s": 100.0}

    def refuse_fusion(*_arguments: Any) -> Any:
        """两个粒子的 System 不是杂化体系。 / A System of two particles is no hybrid System."""
        raise cc.CupoRefusal("not a hybrid System")

    def mbar_estimate(samples: Any, temperature_k: float, lambdas: Any) -> dict[str, Any]:
        """假的 MBAR：只数样本，给一个固定的 dG。 / A fake MBAR: it counts samples and gives a
        fixed dG."""
        return {
            "dg_kcal_mol": -1.0,
            "ddg_kcal_mol": 0.1,
            "min_neighbour_overlap": 0.2,
            "n_samples_per_window": [len(u) for u in samples],
        }

    check = {
        "rows": [{"lambda": value, "pme": None, "prolate": None} for value in edge["lambdas"]],
        "method": args.method,
        "ok": True,
        "coordinates": {"window": 1, "lambda": 0.5},
        "limits": {},
        "errors": {},
    }
    for name, fake in (
        ("build_leg", lambda *arguments: dict(edge)),
        ("prepare_window_start", lambda system, edge, index, plat, args: starts[index]),
        ("hamiltonian_check", lambda *arguments, **keywords: check),
        ("draw_figure", lambda *arguments: None),
    ):
        monkeypatch.setattr(demo3, name, fake)
    monkeypatch.setattr(demo3.cupo_alchemy, "build_fused_definition", refuse_fusion)
    monkeypatch.setattr(demo3.cupo_alchemy, "mbar_estimate", mbar_estimate)
    for name, fake in (
        ("make_sim", factory),
        ("on_blockers", lambda *arguments: []),
        ("smi_index", lambda plat: 0),
        ("wait_for_quiet_gpu", wait_for_quiet_gpu),
        ("quiet_wait_budget_left", lambda: 100.0),
        ("gpu_quiet_state", lambda index: {"quiet": True, "foreign": None}),
        (
            "host_snapshot",
            lambda: {"loadavg_1m": 0.0, "cpu_canary_ms": 1.0, "cpu_canary_ratio": 1.0},
        ),
        ("GpuSampler", FakeSampler),
    ):
        monkeypatch.setattr(demo3.cc, name, fake)
    environment = {
        "simulated": False,
        "cuda_cache_disabled": True,
        "code": {"demo3_fep_on_off.py": "1"},
    }

    class Plat:
        """只有名字的平台。 / A platform that has a name and nothing else."""

        name = "CPU"

    return demo3.run_leg(
        "benzene_toluene", "solvent", args, None, Plat(), False, str(out_dir), environment, False
    )


@pytest.mark.parametrize(("contexts", "n_sims"), [("shared", 2), ("per-window", 6)])
def test_run_leg_completes_both_arms_in_both_modes(
    contexts: str, n_sims: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有任何意外的一支：两路都采完三个窗口；共用时每一路一个 Context，否则每个窗口一个。
    A leg without any incident: both arms finish their three windows; one Context per arm when
    shared, one per window otherwise."""
    factory = ScriptedFactory()
    data = run_fake_leg(monkeypatch, tmp_path, contexts, factory)
    assert (data["stage"], data["leg"], data["contexts"]) == ("complete", "solvent", contexts)
    assert data["edge_id"] == "benzene_toluene" and data["recorded_problems"] == []
    assert len(factory.sims) == n_sims and all(sim.closed for sim in factory.sims)
    for engine in ("off", "on"):
        arm = data["engines"][engine]
        assert len(arm["windows"]) == 3 and arm["contexts"] == contexts
        assert [w["attempts"] for w in arm["windows"]] == [1, 1, 1]
        assert arm["n_contexts"] == n_sims // 2 and arm["one_off_repeats"] == []
        assert arm["one_off_s"]["total_s"] >= 0.0
    assert data["comparison"]["time_to_solution"]["contexts"] == contexts
    assert data["comparison"]["time_to_solution"]["n_windows"] == 3
    assert "engines_partial" not in data and "shared_context_rebuilds" not in data
    # 磁盘上：这一支的 JSON 和两路的约化势；partial 数组在分析之后删掉了。
    # On disk: the JSON of the leg and the reduced potentials of both arms; the partial arrays
    # were removed after the analysis.
    files = demo3.leg_files("solvent")
    on_disk = json.loads((tmp_path / files["json"]).read_text(encoding="utf-8"))
    assert on_disk["stage"] == "complete" and on_disk["recorded_problems"] == []
    for engine in ("off", "on"):
        assert np.load(tmp_path / files["u_kn"][engine]).shape == (3, 2, 3)
        assert not (tmp_path / files["u_kn_partial"][engine]).exists()
    assert not (tmp_path / "demo3_fep_on_off.json").exists()


def test_a_shared_context_that_fails_is_rebuilt_once_and_the_arm_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """共用的 ON Context 在第二个窗口出错：换一个新的再试，成功；ON 这一路照常完成，重建的开销另外记。
    The shared ON Context fails in the second window: the window is tried again with a fresh one
    and succeeds; the ON arm completes, and the cost of the rebuild is recorded apart."""
    # 第一个 ON Sim 的第 6 次 step 是第二个窗口的第一个样本（第一次使用 1，窗口 1：预热 1 + 样本 2，
    # 窗口 2：预热 1）。
    # The 6th call of step of the first ON Sim is the first sample of the second window (first use
    # 1; window 1: warm-up 1 + samples 2; window 2: warm-up 1).
    factory = ScriptedFactory(script={"on": [6, None]})
    data = run_fake_leg(monkeypatch, tmp_path, "shared", factory)
    assert data["recorded_problems"] == [] and "on_failed" not in data
    rebuilds = data["shared_context_rebuilds"]
    assert len(rebuilds) == 1
    assert (rebuilds[0]["engine"], rebuilds[0]["window"]) == ("on", 1)
    assert "told to fail" in rebuilds[0]["error"]
    on = data["engines"]["on"]
    assert len(on["windows"]) == 3 and [w["attempts"] for w in on["windows"]] == [1, 2, 1]
    assert on["n_contexts"] == 2 and on["one_off_s"]["window"] == 0
    assert [record["window"] for record in on["one_off_repeats"]] == [1]
    # OFF 不受影响：一个 Context，三个窗口。 / OFF is not affected: one Context, three windows.
    assert data["engines"]["off"]["n_contexts"] == 1
    assert factory.built == {"off": 1, "on": 2}
    # 重建的那一份不进入"到拿到结果的时间"的模型（那里每一路只有一次一次性开销），但进入这一路实际等的时间。
    # The rebuild is not part of the model of the time to solution (which has one one-off cost per
    # arm) but is part of what the arm really waited for.
    t = data["comparison"]["time_to_solution"]
    assert t["one_off_s_on"] == pytest.approx(on["one_off_s"]["total_s"])
    assert on["wall_one_off_s"] == pytest.approx(
        on["one_off_s"]["total_s"] + on["one_off_repeats"][0]["total_s"]
    )


@pytest.mark.parametrize(
    ("contexts", "script", "built_on"),
    [
        # 共用：第一个 Context 在第二个窗口出错，重建的那一个在同一个窗口再出错（第一次使用 1 + 预热 1 +
        # 第一个样本）。
        # shared: the first Context fails in the second window, and the rebuilt one fails in the
        # same window again (first use 1 + warm-up 1 + the first sample).
        ("shared", [6, 3], 2),
        # 每个窗口一个：第二个窗口的 Context 出错（第一个窗口的没事）；没有可换的，不重试。
        # per-window: the Context of the second window fails (that of the first is fine); there
        # is nothing to replace and no retry.
        ("per-window", [None, 3], 2),
    ],
)
def test_an_on_arm_that_keeps_failing_is_dropped_and_off_goes_on(
    contexts: str,
    script: list[int | None],
    built_on: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ON 在第二个窗口出错并且救不回来：ON 这一路到此为止，采完的那个窗口留在 on_partial；OFF 照常完成。
    ON fails in the second window and cannot be saved: the ON arm stops there, the window it had
    finished stays in on_partial, and OFF completes as usual."""
    factory = ScriptedFactory(script={"on": script})
    data = run_fake_leg(monkeypatch, tmp_path, contexts, factory)
    assert data["stage"] == "complete" and "on" not in data["engines"]
    assert data["on_failed"]["stage"] == "window 2"
    assert "told to fail" in data["on_failed"]["error"]
    assert len(data["on_partial"]["windows"]) == 1
    assert len(data["engines"]["off"]["windows"]) == 3
    assert factory.built["on"] == built_on and all(sim.closed for sim in factory.sims)
    assert any("failed at window 2" in problem for problem in data["recorded_problems"])
    assert any("no result for the requested ON arm" in p for p in data["recorded_problems"])
    assert "comparison" not in data
    # ON 采完的那个窗口的约化势还在它的 partial 数组里。
    # The reduced potentials of the window ON had finished are still in its partial array.
    files = demo3.leg_files("solvent")
    assert np.load(tmp_path / files["u_kn_partial"]["on"]).shape == (1, 2, 3)
    assert not (tmp_path / files["u_kn"]["on"]).exists()
    if contexts == "shared":
        # 两个 Context 的一次性开销都记下了：第一份是这一路的，重建的那一份另记。
        # The one-off costs of both Contexts are on record: the first as that of the arm, the
        # rebuild apart.
        assert data["on_partial"]["n_contexts"] == 2
        assert len(data["shared_context_rebuilds"]) == 1


@pytest.mark.parametrize(("contexts", "n_sims"), [("shared", 2), ("per-window", 7)])
def test_a_disturbed_window_is_voided_and_sampled_again(
    contexts: str, n_sims: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """采样前发现 GPU 上有别的负载：这一次作废、重采。共用的 Context 不用重建；每个窗口一个时多建一个。
    A foreign load on the GPU before sampling: the attempt is voided and the window sampled again.
    A shared Context is not rebuilt; with one Context per window one more is built."""
    # 第 3 次检查是 OFF 的第二个窗口。 / The 3rd look precedes the second window of OFF.
    factory = ScriptedFactory()
    data = run_fake_leg(monkeypatch, tmp_path, contexts, factory, disturbed_looks=(3,))
    assert data["recorded_problems"] == []
    off = data["engines"]["off"]
    assert [w["attempts"] for w in off["windows"]] == [1, 2, 1]
    assert [w["disturbed"] for w in off["windows"]] == [False, False, False]
    assert off["disturbed_windows"] == 0 and len(factory.sims) == n_sims
    assert data["comparison"]["n_windows_used"] == 3
    if contexts == "shared":
        assert off["n_contexts"] == 1 and off["one_off_repeats"] == []
        assert off["one_off_s"]["disturbed"] is False


def test_the_one_off_cost_says_when_it_was_paid_in_a_disturbed_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """建共用 Context 的那一次尝试受了干扰：窗口作废重采，Context 留着；一次性开销只有一份，并标明是在受
    干扰时测的。
    The attempt in which the shared Context was built was disturbed: the window is voided and
    sampled again while the Context stays; there is one one-off record, flagged as measured under
    disturbance."""
    factory = ScriptedFactory()
    data = run_fake_leg(monkeypatch, tmp_path, "shared", factory, disturbed_looks=(1,))
    off = data["engines"]["off"]
    assert off["windows"][0]["attempts"] == 2 and off["windows"][0]["disturbed"] is False
    assert off["n_contexts"] == 1 and off["one_off_repeats"] == []
    assert off["one_off_s"]["disturbed"] is True
    assert data["engines"]["on"]["one_off_s"]["disturbed"] is False
    assert factory.built == {"off": 1, "on": 1}


@pytest.mark.parametrize("contexts", ["shared", "per-window"])
def test_an_aborted_leg_resumes_from_the_windows_on_disk(
    contexts: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """进程在第三个窗口中止：同样的命令再运行一次，前两个窗口读回、不再重采；共用 Context 时，新进程建的
    Context 记进 one_off_repeats，第一份一次性开销还是上一次测的那一份。
    The process is aborted in the third window: the same command again reads the first two
    windows back and does not sample them again; with shared Contexts the Context of the new
    process goes to one_off_repeats, and the first one-off cost is still the one measured before."""
    # OFF 在第三个窗口的第一个样本中止。共用：第一次使用 1 + 两个窗口各 3 + 预热 1 之后的第 9 次 step；
    # 每个窗口一个：第三个 OFF Sim 的第 3 次 step（第一次使用 1 + 预热 1 之后）。
    # OFF aborts at the first sample of the third window. shared: the 9th call of step, after the
    # first use (1), two windows of 3 calls each and one warm-up; per-window: the 3rd call of the
    # third OFF Sim (after first use 1 + warm-up 1).
    abort = {"off": [9]} if contexts == "shared" else {"off": [None, None, 3]}
    first = ScriptedFactory(abort=abort)
    with pytest.raises(Abort):
        run_fake_leg(monkeypatch, tmp_path, contexts, first)
    assert all(sim.closed for sim in first.sims)
    files = demo3.leg_files("solvent")
    stopped = json.loads((tmp_path / files["json"]).read_text(encoding="utf-8"))
    assert stopped["stage"] == "sampling"
    partial = stopped["engines_partial"]
    assert len(partial["off"]["windows"]) == len(partial["on"]["windows"]) == 2
    assert np.load(tmp_path / files["u_kn_partial"]["off"]).shape == (2, 2, 3)

    second = ScriptedFactory()
    data = run_fake_leg(monkeypatch, tmp_path, contexts, second)
    assert data["resumed"]["windows"] == {"off": 2, "on": 2}
    assert data["stage"] == "complete" and data["recorded_problems"] == []
    for engine in ("off", "on"):
        arm = data["engines"][engine]
        assert len(arm["windows"]) == 3
        assert np.load(tmp_path / files["u_kn"][engine]).shape == (3, 2, 3)
    if contexts == "shared":
        # 新进程每一路只建一个 Context，并且是在第三个窗口上建的（种子 args.seed + 2）。
        # The new process builds one Context per arm, and builds it in the third window (seed
        # args.seed + 2).
        assert second.built == {"off": 1, "on": 1}
        assert [call["seed"] for call in second.calls] == [2026 + 2, 2026 + 2]
        for engine in ("off", "on"):
            arm = data["engines"][engine]
            assert arm["one_off_s"] == partial[engine]["one_off_s"]
            assert [record["window"] for record in arm["one_off_repeats"]] == [2]
            assert arm["n_contexts"] == 2
    else:
        assert second.built == {"off": 1, "on": 1}
        assert data["engines"]["off"]["n_contexts"] == 3
        assert data["engines"]["off"]["one_off_repeats"] == []
    # 换一种 Context 用法就不是同一个计算了：不续跑，从头开始。
    # Another way of using Contexts is another calculation: no resume, a fresh start.
    (tmp_path / files["json"]).write_text(json.dumps(stopped), encoding="utf-8")
    other = "per-window" if contexts == "shared" else "shared"
    fresh = run_fake_leg(monkeypatch, tmp_path, other, ScriptedFactory())
    assert "resumed" not in fresh and "contexts" in fresh["resume_refused"]


# ==============================================================================================
# main：各支依次运行，退出状态看全部各支 / main: the legs in turn, the exit status over all of them
# ==============================================================================================
def run_main(
    monkeypatch: pytest.MonkeyPatch,
    out_dir: Path,
    argv: list[str],
    problems: dict[str, list[str]],
    abort_in: str | None = None,
) -> tuple[int, list[str], list[dict[str, Any]]]:
    """用假的 run_leg 和 write_binding 运行 demo3.main；返回 (退出状态, 运行过的各支, write_binding 收到的
    results)。不建任何 Context，不导入插件。
    Run demo3.main with a fake run_leg and write_binding; returns (the exit status, the legs that
    ran, the results write_binding received). No Context is created and the plugin is not
    imported.

    假的 run_leg 像真的一样把这一支完成的结果写到磁盘上（带着 run_id）；abort_in 指定的那一支不写，而是
    抛 Abort，模拟进程在那一支里被中止。
    The fake run_leg writes the finished result of the leg to disk as the real one does (with its
    run_id); the leg abort_in names writes nothing and raises Abort instead, standing for a
    process that is aborted inside that leg."""
    ran: list[str] = []
    summaries: list[dict[str, Any]] = []

    def fake_run_leg(edge_id: str, leg: str, *rest: Any) -> dict[str, Any]:
        """记下这一支，写出并返回一个带 recorded_problems 的完成的结果；或者在这一支里中止。
        Record the leg, then write and return a finished result with its recorded_problems; or
        abort inside the leg."""
        ran.append(leg)
        if leg == abort_in:
            raise Abort()
        result = {
            "kind": "fep_on_off",
            "stage": "complete",
            "edge_id": edge_id,
            "leg": leg,
            "run_id": rest[-1],
            "environment": {"simulated": False},
            "recorded_problems": problems.get(leg, []),
        }
        path = out_dir / demo3.leg_files(leg)["json"]
        path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def fake_write_binding(_out: str, _edge: str, results: dict[str, Any], *_rest: Any) -> None:
        """记下收到的各支结果。 / Record the leg results it received."""
        summaries.append(dict(results))

    monkeypatch.setattr(sys, "argv", ["demo3_fep_on_off.py", "--out", str(out_dir), *argv])
    monkeypatch.setattr(demo3.cc, "load_plugin", lambda simulate: object())
    monkeypatch.setattr(demo3.cc, "pick_platform", lambda *arguments: None)
    monkeypatch.setattr(demo3.cc, "banner", lambda *arguments: None)
    monkeypatch.setattr(demo3.cc, "environment_report", lambda *arguments: {"simulated": False})
    monkeypatch.setattr(demo3, "run_leg", fake_run_leg)
    monkeypatch.setattr(demo3, "write_binding", fake_write_binding)
    return demo3.main(), ran, summaries


def test_main_runs_the_legs_in_order_and_removes_outdated_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """默认：先 complex 后 solvent，都没有问题时退出状态 0；上一版的文件和旧的汇总在开始时删掉，别的文件
    不动。
    The default: complex first, solvent second, exit status 0 when neither has a problem; the
    files of the previous version and an old summary are removed at the start, other files are
    left alone."""
    for name in (*demo3.LEGACY_FILES, demo3.BINDING_JSON_NAME, "demo2_md_on_off.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    status, ran, summaries = run_main(monkeypatch, tmp_path, [], {})
    assert status == demo3.EXIT_COMPLETE == 0
    assert ran == ["complex", "solvent"]
    assert [sorted(results) for results in summaries] == [["complex", "solvent"]]
    # 留下的只有别的 demo 的文件和这次运行写的两支；运行中的标记在正常结束时删掉了。
    # What is left: the file of another demo and the two legs this run wrote; the marker of a run
    # in progress was removed at the normal end.
    left = sorted(path.name for path in tmp_path.iterdir())
    assert left == ["demo2_md_on_off.json", "demo3_fep_complex.json", "demo3_fep_solvent.json"]
    assert "removed demo3 files" in capsys.readouterr().out
    # 只请求一支。 / One leg requested.
    status, ran, _ = run_main(monkeypatch, tmp_path, ["--legs", "solvent"], {})
    assert (status, ran) == (0, ["solvent"])
    status, ran, _ = run_main(monkeypatch, tmp_path, ["--edge", "benzene_toluene"], {})
    assert (status, ran) == (0, ["solvent"])


def test_an_interrupted_run_does_not_compute_its_finished_leg_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """运行在第二支里被中止：同一条命令再运行一次，第一支用磁盘上的结果，只有第二支重新运行；正常结束之后
    再运行，两支都重新测量；换了选项就不是那次运行的延续。
    A run is aborted in its second leg: the same command again takes the first leg from disk and
    runs the second only; after a normal end both legs are measured anew; with other options it
    is no continuation of that run."""
    marker_path = tmp_path / demo3.RUN_MARKER_NAME
    with pytest.raises(Abort):
        run_main(monkeypatch, tmp_path, [], {}, abort_in="solvent")
    # 被打断的运行留下了标记和已经完成的那一支，两者带着同一个 run_id。
    # The interrupted run left its marker and the leg it had finished, both with the same run_id.
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    complex_path = tmp_path / demo3.leg_files("complex")["json"]
    assert json.loads(complex_path.read_text(encoding="utf-8"))["run_id"] == marker["run_id"]
    assert (
        marker["kind"] == "fep_run_in_progress" and "--legs complex,solvent" in marker["reproduce"]
    )
    capsys.readouterr()

    # ---- 同一条命令：只跑第二支 / the same command: the second leg only ----
    status, ran, summaries = run_main(monkeypatch, tmp_path, [], {})
    assert (status, ran) == (0, ["solvent"])
    assert (
        "the interrupted run had finished this leg (demo3_fep_complex.json)"
        in capsys.readouterr().out
    )
    # 汇总拿到的是两支：一支来自磁盘，一支来自本次运行，同一个 run_id。
    # The summary received both legs, one from disk and one from this run, with one run_id.
    assert sorted(summaries[0]) == ["complex", "solvent"]
    assert {result["run_id"] for result in summaries[0].values()} == {marker["run_id"]}
    assert not marker_path.exists()

    # ---- 正常结束之后再运行：一次全新的测量 / again after a normal end: a measurement of its own ----
    status, ran, summaries = run_main(monkeypatch, tmp_path, [], {})
    assert (status, ran) == (0, ["complex", "solvent"])
    assert summaries[0]["complex"]["run_id"] != marker["run_id"]

    # ---- 被打断之后换了选项：不是延续，两支都跑 / other options after an interruption: no continuation ----
    with pytest.raises(Abort):
        run_main(monkeypatch, tmp_path, [], {}, abort_in="solvent")
    status, ran, _ = run_main(monkeypatch, tmp_path, ["--seed", "7"], {})
    assert (status, ran) == (0, ["complex", "solvent"])
    # 记录了问题的运行也是走到头的运行（退出状态 3）：标记同样删掉。
    # A run that recorded a problem reached its end as well (exit status 3): the marker is removed
    # just the same.
    status, _, _ = run_main(monkeypatch, tmp_path, [], {"complex": ["the ON arm was refused: box"]})
    assert status == 3 and not marker_path.exists()


def test_a_run_continues_only_the_run_of_the_same_command_and_code() -> None:
    """延续的条件：磁盘上有标记，重现命令和代码指纹都相同；这时接过那次运行的 run_id。
    The conditions of a continuation: a marker on disk with the same reproduce command and the
    same code fingerprints; its run_id is taken over then."""
    args = demo3.parse_args([])
    environment = {
        "date": "2026-11-26 18:00:00",
        "code": {"demo3_fep_on_off.py": "a", "other.py": "z"},
    }
    earlier = demo3.run_marker(args, False, True, environment)
    assert earlier["kind"] == "fep_run_in_progress" and earlier["started"] == environment["date"]
    # 只记测量代码的指纹。 / Only the fingerprints of the measurement code are recorded.
    assert earlier["code"] == {"demo3_fep_on_off.py": "a"}
    assert earlier["reproduce"].startswith("bash in_env.sh python demo3_fep_on_off.py --edge tyk2")
    this_run = demo3.run_marker(args, False, True, environment)
    assert this_run["run_id"] != earlier["run_id"]
    assert demo3.continues_interrupted_run(earlier, this_run) is True
    assert this_run["run_id"] == earlier["run_id"]
    # 没有标记、不是标记、别的命令、代码变了：都不是延续，run_id 不变。
    # No marker, something that is no marker, another command, changed code: no continuation in
    # any of these cases, and the run_id stays.
    changed_code = dict(environment, code={"demo3_fep_on_off.py": "b"})
    for other in (
        None,
        {"kind": "fep_on_off"},
        dict(earlier, run_id=None),
        demo3.run_marker(demo3.parse_args(["--prod-ps", "500"]), False, True, environment),
        demo3.run_marker(args, True, True, environment),
        demo3.run_marker(args, False, True, changed_code),
    ):
        fresh = demo3.run_marker(args, False, True, environment)
        own = fresh["run_id"]
        assert demo3.continues_interrupted_run(other, fresh) is False
        assert fresh["run_id"] == own


def test_main_exits_with_3_when_any_leg_recorded_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """任何一支记录了问题，退出状态就是 3，而且另一支照常运行；汇总写不出来也算一个问题。
    A problem recorded by any leg makes the exit status 3, and the other leg still runs; a summary
    that cannot be written counts as a problem as well."""
    problems = {"complex": ["the ON arm failed at window 3: boom"]}
    status, ran, _ = run_main(monkeypatch, tmp_path, [], problems)
    assert status == demo3.EXIT_RECORDED_PROBLEM == 3
    assert ran == ["complex", "solvent"]
    text = capsys.readouterr().out
    assert "complex leg: the ON arm failed at window 3: boom" in text
    assert "recorded 1 problem(s)" in text

    status, _, _ = run_main(
        monkeypatch, tmp_path, [], {"solvent": ["no result for the requested ON arm"]}
    )
    assert status == 3

    def failing_summary(*_arguments: Any) -> None:
        """假装汇总出错。 / Pretend the summary fails."""
        raise KeyError("ddg")

    monkeypatch.setattr(demo3, "write_binding", failing_summary)
    monkeypatch.setattr(sys, "argv", ["demo3_fep_on_off.py", "--out", str(tmp_path)])
    assert demo3.main() == 3
    captured = capsys.readouterr()
    assert "the binding summary could not be written: KeyError" in captured.out
