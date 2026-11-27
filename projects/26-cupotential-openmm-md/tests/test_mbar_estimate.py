#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_mbar_estimate.py -- 用自由能已知的谐振子检验 cupo_alchemy.mbar_estimate（不需要 GPU）
                               Check cupo_alchemy.mbar_estimate on harmonic oscillators whose free
                               energy is known exactly (no GPU)
==============================================================================================

[中文]
为什么有这个测试
    demo3 每一支报告的自由能（dG、误差、自由能剖面、重叠矩阵、收敛曲线）全部出自
    cupo_alchemy.mbar_estimate；相对结合自由能 ddG_bind 只是两支的 dG 之差（demo3.binding_free_energy，
    由 tests/test_demo3_legs.py 检验），所以它的对错也取决于这里。在真实的 FEP 上没有标准答案可以对照；
    谐振子有。所以这里用解析解已知的体系检验它：给它正确的约化势，它应当在自己报告的误差范围内给出正确的
    自由能差，并且在不该给数的时候不给数。

被测体系
    K 个一维谐振子，约化势 u_k(x) = k_k x^2 / 2（单位 kT，k_k 是无量纲的弹簧常数）。配分函数
    Z_k = sqrt(2 pi / k_k)，所以自由能差是精确的：f_j - f_i = ln(k_j / k_i) / 2（单位 kT）。
    第 i 个"窗口"的样本从状态 i 的玻尔兹曼分布（方差 1 / k_i 的正态分布）里抽取；每个样本在全部 K 个
    状态下求约化势，得到 mbar_estimate 要的形状 (样本数, K)。弹簧常数取 1、2、4、8、16：相邻状态的
    宽度相差 sqrt(2) 倍，重叠充分；首尾之间的自由能差是 ln(16) / 2 = 1.386 kT。

它检验什么
    1. 自由能差和每个中间状态的剖面都落在解析值的 4 个标准误差之内（随机数种子固定，结果可重复）。
    2. 剖面从 0 开始、每个状态一行、带着 lambda 标注；最后一行就是 dG。
    3. 重叠矩阵是 K x K，每行之和为 1，相邻窗口的重叠取自它的次对角线。
    4. 收敛曲线的五列都是 len(CONVERGENCE_TENTHS) 个元素；f = 1.0 那一项前向、反向都等于 dG。
    5. 时间相关的样本：统计低效因子大于 1，去相关后样本变少，报告的误差比"把相关样本当独立样本"的大，
       而结果仍然在这个（更大的）误差范围内。
    6. 相邻窗口不重叠时不给数值：dG 是 nan（写进 JSON 是 null），并附原因。
    7. 输入不合格（形状不对、样本太少、含有非有限数）时的行为和文档字符串说的一致。

它不检验什么
    约化势本身是否正确（那是 cupo_alchemy.reduced_potentials 和融合表达式的事，见
    tests/test_fused_expression.py 和 demo3 的 hamiltonian_check）。

[English]
Why this test exists
    Every free energy demo3 reports for a leg (dG, its error, the profile, the overlap matrix,
    the convergence curves) comes from cupo_alchemy.mbar_estimate; the relative binding free
    energy ddG_bind is merely the difference of the dG of the two legs
    (demo3.binding_free_energy, checked by tests/test_demo3_legs.py), so it stands or falls with
    this function as well. A real FEP offers no answer to check against; harmonic oscillators do.
    The function is therefore tested on a system with an analytic solution: given correct reduced
    potentials it has to return the correct free energy difference within the error it reports
    itself, and to return no number when none is due.

The system under test
    K one-dimensional harmonic oscillators with reduced potential u_k(x) = k_k x^2 / 2 (in units
    of kT, k_k a dimensionless spring constant). The partition function is
    Z_k = sqrt(2 pi / k_k), so the free energy difference is exact: f_j - f_i = ln(k_j / k_i) / 2
    (in kT). The samples of "window" i are drawn from the Boltzmann distribution of state i (a
    normal distribution of variance 1 / k_i); every sample is evaluated in all K states, which
    gives the shape (n_samples, K) that mbar_estimate takes. The spring constants are 1, 2, 4, 8
    and 16: neighbouring states differ in width by sqrt(2) and overlap well, and the free energy
    difference between the ends is ln(16) / 2 = 1.386 kT.

What it checks
    1. The free energy difference and the profile at every intermediate state lie within 4
       standard errors of the analytic values (the random seed is fixed, so the result repeats).
    2. The profile starts at 0, has one row per state and carries the lambda labels; its last row
       is dG.
    3. The overlap matrix is K x K, every row sums to 1, and the overlaps of neighbouring windows
       are its first off-diagonal.
    4. The five columns of the convergence table hold len(CONVERGENCE_TENTHS) entries each; at
       f = 1.0 forward and reverse both equal dG.
    5. Time-correlated samples: the statistical inefficiency is above 1, fewer samples remain
       after decorrelation, the reported error is larger than the one obtained by treating the
       correlated samples as independent, and the result still lies within that (larger) error.
    6. Without overlap between neighbouring windows no number is given: dG is nan (null in the
       JSON), with the reason attached.
    7. Unusable input (a wrong shape, too few samples, non-finite numbers) behaves as the
       docstring says.

What it does not check
    Whether the reduced potentials themselves are right (that is the business of
    cupo_alchemy.reduced_potentials and of the fused expression, see
    tests/test_fused_expression.py and the hamiltonian_check of demo3).

运行 / run (从任何目录都可以 / from any directory):
    bash in_env.sh python -m pytest tests -q
    bash in_env.sh python -m pytest tests/test_mbar_estimate.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# 缺少 OpenMM 时跳过整个文件，而不是在收集阶段报 ImportError：cupo_alchemy 在模块顶层导入 openmm。
# Without OpenMM skip the whole file instead of failing with an ImportError during collection:
# cupo_alchemy imports openmm at module level.
pytest.importorskip("openmm")

# 项目的模块在本文件的上一级目录。用 __file__ 定位，所以从哪个目录启动 pytest 都能导入。
# The project's modules live one directory above this file. Located through __file__, so the import
# works whatever directory pytest is started from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# cupo_common 必须在 pymbar 之前导入：它在导入时设置 PYMBAR_DISABLE_JAX=1。pymbar 发现 JAX 就会用它，
# 而 CUDA 版的 jaxlib 会占用显存 —— 这个测试不该碰 GPU。
# cupo_common has to be imported before pymbar: at import it sets PYMBAR_DISABLE_JAX=1. pymbar uses
# JAX when it finds it, and a CUDA jaxlib would reserve GPU memory -- this test must not touch the
# GPU.
import cupo_common as cc  # noqa: E402

pytest.importorskip("pymbar")

import cupo_alchemy  # noqa: E402

# 弹簧常数（无量纲）：五个状态，相邻两个相差一倍。
# The spring constants (dimensionless): five states, each twice the one before.
SPRINGS = (1.0, 2.0, 4.0, 8.0, 16.0)
# 每个状态的 lambda 标注，只用来检查它们被原样带进剖面。
# The lambda label of every state, used only to check that they reach the profile unchanged.
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TEMPERATURE_K = 298.15
# kT，单位 kcal/mol：把解析解（单位 kT）换成 mbar_estimate 报告的单位。
# kT in kcal/mol: turns the analytic values (in kT) into the unit mbar_estimate reports.
KT_KCAL = cupo_alchemy.GAS_CONSTANT_KJ_MOL_K * TEMPERATURE_K * cupo_alchemy.KCAL_PER_KJ
# "在误差范围内"的含义：离解析值不超过这么多个标准误差。
# What "within the error" means: no further from the analytic value than this many standard errors.
N_SIGMA = 4.0


def exact_dg_kcal(first: float, last: float) -> float:
    """弹簧常数从 first 变到 last 的精确自由能差 (kcal/mol)：kT ln(last / first) / 2。
    The exact free energy difference for a spring constant going from `first` to `last`
    (kcal/mol): kT ln(last / first) / 2."""
    return 0.5 * math.log(last / first) * KT_KCAL


def harmonic_windows(
    springs: tuple[float, ...], n_samples: int, seed: int, correlation: float = 0.0
) -> list[np.ndarray]:
    """每个状态一个"窗口"的约化势，形状 (n_samples, 状态数)：样本取自该状态自己的玻尔兹曼分布。
    The reduced potentials of one "window" per state, shape (n_samples, n_states): the samples
    come from the Boltzmann distribution of that state.

    springs      各状态的弹簧常数。 / the spring constant of every state.
    n_samples    每个窗口的样本数。 / samples per window.
    seed         随机数种子。 / the random seed.
    correlation  相邻样本的相关系数 rho（0 = 独立样本）。大于 0 时样本是一条 AR(1) 序列
                 x[t] = rho x[t-1] + sqrt(1 - rho^2) x 噪声，它的平稳分布仍然是那个玻尔兹曼分布，只是相邻
                 样本相关 —— 和 MD 轨迹上的样本一样。
                 the correlation rho of successive samples (0 = independent). Above 0 the samples
                 form an AR(1) series x[t] = rho x[t-1] + sqrt(1 - rho^2) x noise, whose stationary
                 distribution is still that Boltzmann distribution, with correlated neighbours --
                 like the samples of an MD trajectory."""
    rng = np.random.default_rng(seed)
    constants = np.asarray(springs, dtype=float)
    windows = []
    for constant in constants:
        noise = rng.normal(0.0, 1.0 / math.sqrt(constant), n_samples)
        x = noise.copy()
        if correlation > 0.0:
            for t in range(1, n_samples):
                x[t] = correlation * x[t - 1] + math.sqrt(1.0 - correlation**2) * noise[t]
        windows.append(0.5 * x[:, None] ** 2 * constants[None, :])
    return windows


def shifted_windows(centres: tuple[float, ...], n_samples: int, seed: int) -> list[np.ndarray]:
    """弹簧常数都是 1、中心在 centres 的谐振子：中心相距很远时相邻窗口不重叠。
    Harmonic oscillators of spring constant 1 centred at `centres`: with centres far apart the
    neighbouring windows do not overlap."""
    rng = np.random.default_rng(seed)
    positions = np.asarray(centres, dtype=float)
    return [
        0.5 * (rng.normal(centre, 1.0, n_samples)[:, None] - positions[None, :]) ** 2
        for centre in positions
    ]


@pytest.fixture(scope="module")
def estimate() -> dict[str, Any]:
    """五个谐振子、每个窗口 400 个独立样本的 MBAR 结果；模块内的几个测试共用，只算一次。
    The MBAR result for the five oscillators with 400 independent samples per window; shared by
    the tests of this module and computed once."""
    return cupo_alchemy.mbar_estimate(
        harmonic_windows(SPRINGS, 400, seed=2026), TEMPERATURE_K, LAMBDAS
    )


def test_free_energy_difference_matches_the_analytic_value(estimate: dict[str, Any]) -> None:
    """dG 在解析值 kT ln(16) / 2 的 4 个标准误差之内，而且这个误差本身是一个有意义的小数。
    dG lies within 4 standard errors of the analytic kT ln(16) / 2, and that error is itself a
    meaningful, small number."""
    exact = exact_dg_kcal(SPRINGS[0], SPRINGS[-1])
    assert exact == pytest.approx(0.8214, abs=1e-4)  # 1.386 kT at 298.15 K
    assert "note" not in estimate
    assert 0.0 < estimate["ddg_kcal_mol"] < 0.1
    assert abs(estimate["dg_kcal_mol"] - exact) < N_SIGMA * estimate["ddg_kcal_mol"]
    # 全部样本给出的对照值也在它自己的误差范围内。
    # The comparison value from all samples lies within its own error as well.
    assert (
        abs(estimate["dg_all_samples_kcal_mol"] - exact)
        < N_SIGMA * estimate["ddg_all_samples_kcal_mol"]
    )
    assert estimate["n_samples_per_window"] == [400] * len(SPRINGS)
    assert len(estimate["statistical_inefficiency"]) == len(SPRINGS)
    assert all(2 <= n <= 400 for n in estimate["n_decorrelated_per_window"])


def test_profile_starts_at_zero_and_follows_the_analytic_curve(estimate: dict[str, Any]) -> None:
    """剖面第一行是 0 和 0，每个状态一行，各带自己的 lambda；每一行都在解析值的误差范围内。
    The first row of the profile is 0 and 0, there is one row per state with its lambda, and
    every row lies within the error of its analytic value."""
    profile = estimate["free_energy_profile"]
    assert len(profile) == len(SPRINGS)
    assert profile[0] == {"state": 0, "dg_kcal_mol": 0.0, "ddg_kcal_mol": 0.0, "lambda": 0.0}
    assert [row["state"] for row in profile] == list(range(len(SPRINGS)))
    assert [row["lambda"] for row in profile] == list(LAMBDAS)
    for row in profile[1:]:
        exact = exact_dg_kcal(SPRINGS[0], SPRINGS[row["state"]])
        assert row["ddg_kcal_mol"] > 0.0
        assert abs(row["dg_kcal_mol"] - exact) < N_SIGMA * row["ddg_kcal_mol"], row
    # 最后一行就是 dG。 / The last row is dG.
    assert profile[-1]["dg_kcal_mol"] == pytest.approx(estimate["dg_kcal_mol"])
    assert profile[-1]["ddg_kcal_mol"] == pytest.approx(estimate["ddg_kcal_mol"])
    # 不给 lambda 时，标注是 None。 / Without lambdas the labels are None.
    unlabelled = cupo_alchemy.mbar_estimate(
        harmonic_windows(SPRINGS[:2], 50, seed=1), TEMPERATURE_K
    )
    assert [row["lambda"] for row in unlabelled["free_energy_profile"]] == [None, None]


def test_overlap_matrix_rows_sum_to_one(estimate: dict[str, Any]) -> None:
    """重叠矩阵是 K x K 的概率矩阵：元素在 0 和 1 之间，每行之和为 1；相邻窗口的重叠是它的次对角线。
    The overlap matrix is a K x K matrix of probabilities: entries between 0 and 1, every row
    summing to 1; the overlaps of neighbouring windows are its first off-diagonal."""
    overlap = np.array(estimate["overlap_matrix"])
    n_states = len(SPRINGS)
    assert overlap.shape == (n_states, n_states)
    assert np.all(overlap >= 0.0) and np.all(overlap <= 1.0)
    # 矩阵写进 JSON 前四舍五入到 5 位小数，所以行和允许 1e-4 的偏差。
    # The matrix is rounded to 5 decimals for the JSON, hence a tolerance of 1e-4 on the row sums.
    assert np.allclose(overlap.sum(axis=1), 1.0, atol=1e-4)
    neighbours = [overlap[i, i + 1] for i in range(n_states - 1)]
    assert estimate["neighbour_overlap"] == pytest.approx(neighbours, abs=1e-4)
    assert estimate["min_neighbour_overlap"] == pytest.approx(min(neighbours), abs=1e-4)
    # 相邻状态的宽度只差 sqrt(2) 倍：重叠远高于不给数值的下限。
    # Neighbouring states differ in width by sqrt(2) only: the overlap is far above the floor below
    # which no number is given.
    assert estimate["min_neighbour_overlap"] > 10 * cupo_alchemy.MIN_NEIGHBOUR_OVERLAP


def test_convergence_lists_have_the_stated_length(estimate: dict[str, Any]) -> None:
    """收敛表的五列等长（每个比例一项）；f = 1.0 那一项前向和反向都等于 dG。
    The five columns of the convergence table have the same length (one entry per fraction); at
    f = 1.0 forward and reverse both equal dG."""
    convergence = estimate["convergence"]
    n_fractions = len(cupo_alchemy.CONVERGENCE_TENTHS)
    assert set(convergence) == {
        "fraction",
        "forward_dg",
        "forward_ddg",
        "reverse_dg",
        "reverse_ddg",
    }
    for name, column in convergence.items():
        assert len(column) == n_fractions, name
    assert convergence["fraction"] == pytest.approx([k / 10 for k in range(1, 11)])
    for direction in ("forward", "reverse"):
        assert convergence[direction + "_dg"][-1] == pytest.approx(estimate["dg_kcal_mol"])
        assert convergence[direction + "_ddg"][-1] == pytest.approx(estimate["ddg_kcal_mol"])
        # 每个窗口有几百个样本：每个比例都算得出来，没有 None。
        # With hundreds of samples per window every fraction can be solved: no None.
        assert all(value is not None for value in convergence[direction + "_dg"])
        # 样本越少误差越大：10 % 那一项的误差大于全部样本的。
        # Fewer samples, larger error: the error at 10 % exceeds that of all samples.
        assert convergence[direction + "_ddg"][0] > convergence[direction + "_ddg"][-1]


def test_correlated_samples_are_thinned_and_get_a_larger_error() -> None:
    """时间相关的样本：统计低效因子大于 1，样本被抽稀，误差比把它们当独立样本时大，结果仍在误差范围内。
    Time-correlated samples: the statistical inefficiency is above 1, the samples are thinned, the
    error is larger than when they are taken as independent, and the result is still within it."""
    n_samples = 3000
    out = cupo_alchemy.mbar_estimate(
        harmonic_windows(SPRINGS, n_samples, seed=7, correlation=0.9), TEMPERATURE_K, LAMBDAS
    )
    assert "note" not in out
    # rho = 0.9 时 x^2 的相关时间给出 g = (1 + rho^2) / (1 - rho^2) = 9.5 左右。
    # With rho = 0.9 the correlation time of x^2 gives g of about (1 + rho^2) / (1 - rho^2) = 9.5.
    assert all(g > 3.0 for g in out["statistical_inefficiency"])
    assert all(n < n_samples / 3 for n in out["n_decorrelated_per_window"])
    assert out["ddg_kcal_mol"] > out["ddg_all_samples_kcal_mol"]
    exact = exact_dg_kcal(SPRINGS[0], SPRINGS[-1])
    assert abs(out["dg_kcal_mol"] - exact) < N_SIGMA * out["ddg_kcal_mol"]
    # 重叠矩阵用全部样本，行和仍然是 1。 / The overlap matrix uses all samples; rows still sum to 1.
    assert np.allclose(np.array(out["overlap_matrix"]).sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize("centres", [(0.0, 40.0), (0.0, 1.0, 40.0)])
def test_no_number_without_overlap(centres: tuple[float, ...], tmp_path: Path) -> None:
    """相邻窗口不重叠（中心相距 40 个标准差）：不给自由能，而不是给一个没有意义的数。
    Neighbouring windows that do not overlap (centres 40 standard deviations apart): no free
    energy is given, rather than a meaningless number."""
    out = cupo_alchemy.mbar_estimate(shifted_windows(centres, 200, seed=3), TEMPERATURE_K)
    assert math.isnan(out["dg_kcal_mol"])
    assert math.isnan(out["ddg_kcal_mol"])
    assert out["note"]
    assert "dg_all_samples_kcal_mol" not in out
    assert out["free_energy_profile"] == []
    for name in ("forward_dg", "forward_ddg", "reverse_dg", "reverse_ddg"):
        assert out["convergence"][name] == [None] * len(cupo_alchemy.CONVERGENCE_TENTHS)
    # MBAR 解出来了的话，原因是重叠不足，而且看得出是哪一对。
    # When MBAR did solve, the reason is the missing overlap, and the pair in question shows.
    if "neighbour_overlap" in out:
        assert "do not overlap" in out["note"]
        assert out["min_neighbour_overlap"] < cupo_alchemy.MIN_NEIGHBOUR_OVERLAP
        assert out["neighbour_overlap"][-1] < cupo_alchemy.MIN_NEIGHBOUR_OVERLAP
    # 写进结果 JSON 时 nan 变成 null：读结果的程序看到的是"没有数值"，不是一个数。
    # Written to the result JSON the nan becomes null: a reader of the result sees "no value", not
    # a number.
    path = tmp_path / "estimate.json"
    cc.write_json(str(path), out)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["dg_kcal_mol"] is None and stored["ddg_kcal_mol"] is None


def test_unusable_input_gives_no_number_or_raises() -> None:
    """样本太少、含有非有限数、只有一个窗口：不给数值并说明原因；形状不对：ValueError。
    Too few samples, non-finite numbers, a single window: no number and a note with the reason; a
    wrong shape: ValueError."""
    good = harmonic_windows(SPRINGS[:3], 50, seed=5)

    # 有一个窗口只有 1 个样本。 / One window with a single sample.
    short = [good[0], good[1][:1], good[2]]
    out = cupo_alchemy.mbar_estimate(short, TEMPERATURE_K)
    assert math.isnan(out["dg_kcal_mol"]) and "fewer than 2 samples" in out["note"]
    assert out["n_samples_per_window"] == [50, 1, 50]

    # 模拟发散留下的非有限数。 / Non-finite numbers, as a diverged simulation leaves them.
    broken = [u.copy() for u in good]
    broken[2][10, 1] = float("nan")
    out = cupo_alchemy.mbar_estimate(broken, TEMPERATURE_K)
    assert math.isnan(out["dg_kcal_mol"]) and "non-finite" in out["note"]
    broken[2][10, 1] = float("inf")
    assert math.isnan(cupo_alchemy.mbar_estimate(broken, TEMPERATURE_K)["dg_kcal_mol"])

    # 只有一个窗口：没有自由能差可言。 / A single window: there is no difference to estimate.
    single = cupo_alchemy.mbar_estimate([good[0][:, :1]], TEMPERATURE_K)
    assert math.isnan(single["dg_kcal_mol"]) and "fewer than 2 windows" in single["note"]

    # 列数必须等于窗口数；lambda 的个数必须等于状态数。
    # The number of columns has to equal the number of windows, the number of lambdas the number
    # of states.
    with pytest.raises(ValueError):
        cupo_alchemy.mbar_estimate([good[0], good[1]], TEMPERATURE_K)
    with pytest.raises(ValueError):
        cupo_alchemy.mbar_estimate([u[:, 0] for u in good], TEMPERATURE_K)
    with pytest.raises(ValueError):
        cupo_alchemy.mbar_estimate(good, TEMPERATURE_K, lambdas=[0.0, 1.0])
