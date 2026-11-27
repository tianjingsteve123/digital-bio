#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
tests/test_cupo_targets.py -- cupo_targets.py 的单元测试（只用 CPU，不创建 Context）
                              Unit tests of cupo_targets.py (CPU only, no Context is created)
==============================================================================================

[中文]
为什么有这个测试
    三个 demo 现在跑在随项目分发的真实体系上（JACS / FEP+ 基准集的八个蛋白、冻结的 TYK2 FEP 体系、
    TYK2 的 16 个配体）。这些数据一旦和代码里的说法对不上 —— 文件被换过、原子数不对、原子映射
    指错了原子、配体的电荷顺序和体系里的不一样 —— demo 照样能跑完，只是算出来的数不再是它声称的
    那个体系的。这类错误只有在数据这一层才查得出来，而且不需要 GPU，所以放在这里查。

它测什么
    名单和文件      九个体系按原子数排列；每个被读取的文件都在，SHA-256 和记录的一样
    build_system    九个体系都建得出来，原子数是合同里写的数，cc.on_blockers(..., "npt") 为空，
                    cc.ccma_constraints 为 0；最小的 mcl1 另外逐项检查：周期性 PME、截断和 Ewald
                    容差、只约束含氢的键、氢质量重分配、和 cc.build_from_pdb 对解压后的同一个文件
                    建出来的 System 逐字相同；建体系的过程不写文件；别的描述交给 cc.build_named
    load_tyk2_rbfe  数组的形状、34,082 个原子、36 个炼金原子、5 个哑原子（下标就是合同里写的）；
                    XML 能还原成恰好带一个 NonbondedForce 和一个 CustomNonbondedForce 的 System；
                    cc.on_blockers(..., "npt") 为空，cc.ccma_constraints 为 0；原子映射被改错时
                    拒绝加载
    tyk2_ligands    16 个配体，ejm_31 和 ejm_42 的实验值，电荷的个数等于原子数；记录拼起来和原
                    文件一字不差；RDKit 的 MolFromMolBlock 和 SDMolSupplier 都读得了记录；配体
                    确实在蛋白的口袋里
    这条边          映射有 31 对同元素的原子，ejm_31 多出来的是一个氢，ejm_42 多出来的是接在同
                    一个碳上的甲基（RDKit）；数据集的电荷、成键关系和冻结体系里的逐个原子对得上；
                    映射里两个不等价的原子对调时，电荷的比较看得出来
    防篡改          文件缺失、内容被改、SDF 记录不自洽时报错；文本文件换成 CRLF 行尾照样通过
    文档            data/PROVENANCE.md 列出了 data/ 下每个文件的 SHA-256，data/README.md 提到了
                    每个文件

它不测什么
    任何需要 CUDA Context 的东西：这些体系在 GPU 上的速度、插件的行为、自由能。build_system 给
    的坐标能不能直接跑也不在这里测（它们要先经过 cc.prepare_start）。

怎么运行（本目录下；只用 CPU，约半分钟，大半用在把九个体系各建一次上。用到 RDKit 的三个测试在
没有 RDKit 的环境里被跳过）
    bash in_env.sh python -m pytest tests/test_cupo_targets.py -q

[English]
Why this test exists
    The three demos now run on real, vendored systems (the eight proteins of the JACS / FEP+
    benchmark set, the frozen TYK2 FEP system, the 16 TYK2 ligands). Once this data stops
    matching what the code says about it (a replaced file, a wrong atom count, an atom map that
    points at the wrong atom, ligand charges in another order than in the system), the demos
    still run to the end; their numbers just no longer belong to the system they name. Errors of
    this kind can only be caught at the level of the data, and catching them needs no GPU, so
    they are caught here.

What it tests
    list and files  the nine systems are ordered by atom count; every file that is read exists
                    and has the recorded SHA-256
    build_system    all nine systems build with the atom count of the contract, an empty
                    cc.on_blockers(..., "npt") and cc.ccma_constraints == 0; the smallest one,
                    mcl1, is checked item by item: periodic PME, cutoff and Ewald tolerance,
                    constraints on bonds to hydrogen only, hydrogen mass repartitioning, and a
                    System that is character for character the one cc.build_from_pdb builds
                    from the same file once decompressed; building writes no file; any other
                    spec goes to cc.build_named
    load_tyk2_rbfe  array shapes, 34,082 atoms, 36 alchemical atoms, 5 dummy atoms (the very
                    indices of the contract); the XML restores to a System with exactly one
                    NonbondedForce and one CustomNonbondedForce; an empty
                    cc.on_blockers(..., "npt") and cc.ccma_constraints == 0; a corrupted atom
                    map is refused
    tyk2_ligands    16 ligands, the experimental values of ejm_31 and ejm_42, as many charges as
                    atoms; the records put together are the original file to the last character;
                    RDKit's MolFromMolBlock and SDMolSupplier both read a record; the ligands do
                    sit in the pocket of the protein
    the edge        the map has 31 pairs of atoms of the same element, the extra atom of ejm_31
                    is a hydrogen and the extra atoms of ejm_42 are a methyl group on the same
                    carbon (RDKit); the charges and bonds of the dataset agree atom by atom with
                    the frozen system; two inequivalent atoms exchanged in the map show up in the
                    comparison of the charges
    tampering       a missing file, changed content and an inconsistent SDF record raise; a text
                    file with CRLF line endings still passes
    documents       data/PROVENANCE.md lists the SHA-256 of every file under data/, and
                    data/README.md mentions every file

What it does not test
    Anything that needs a CUDA Context: the speed of these systems on the GPU, the plugin, free
    energies. Whether the positions build_system returns can be run directly is not tested
    either (they go through cc.prepare_start first).

How to run (in this directory; CPU only, about half a minute, most of it for building each of
the nine systems once. The three tests that use RDKit are skipped in an environment without
RDKit)
    bash in_env.sh python -m pytest tests/test_cupo_targets.py -q
"""

from __future__ import annotations

import builtins
import gzip
import hashlib
import inspect
import os
import re
import shutil
import sys
import tempfile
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

import cupo_common as cc  # noqa: E402
import cupo_targets as ct  # noqa: E402

# ----------------------------------------------------------------------------------------------
# 合同（contract v3 addendum，2026-11-26）里写下的事实。它们故意在这里再写一遍，而不是从
# cupo_targets 里取：测试要证明的正是模块里的表和文件都符合合同。
# The facts stated in the contract (v3 addendum, 2026-11-26). They are written out again here on
# purpose instead of being read from cupo_targets: that the tables of the module and the files
# meet the contract is exactly what the tests have to show.
# ----------------------------------------------------------------------------------------------
CONTRACT_ATOMS = {
    "mcl1": 20303,
    "thrombin": 38106,
    "tyk2": 48940,
    "ptp1b": 50415,
    "jnk1": 61471,
    "p38": 64242,
    "bace": 69983,
    "cdk2": 96009,
    "water_100k": 100002,
}
RBFE_ATOMS = 34082
RBFE_ALCHEMICAL = [*range(4670, 4702), *range(34078, 34082)]  # 36
RBFE_DUMMY = [4700, *range(34078, 34082)]  # 5
EXPERIMENT_KCAL_MOL = {"ejm_31": -9.54, "ejm_42": -9.78}

SDF_RELATIVE = "tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf"
# data/ 下由本项目自己写的两个文档；其余的文件都是从别处原样取来的。
# The two documents under data/ that this project wrote itself; every other file was taken over
# unchanged from elsewhere.
OWN_DOCUMENTS = ("README.md", "PROVENANCE.md")


# ==============================================================================================
# 辅助函数和夹具 / helpers and fixtures
# ==============================================================================================
def canonical_sha256(path: Path) -> str:
    """一个文件的 SHA-256：二进制文件（.gz、.npz）按原样，文本文件先把 CRLF 换成 LF。
    The SHA-256 of a file: a binary file (.gz, .npz) as it is, a text file with CRLF folded to
    LF.

    这是 cupo_targets.read_vendored 的规则，这里独立地再实现一遍，好拿来核对它。
    This is the rule of cupo_targets.read_vendored, implemented a second time and independently
    so that it can serve as a check.
    """
    content = path.read_bytes()
    if not path.name.endswith((".gz", ".npz")):
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def vendored_files() -> list[str]:
    """data/ 下所有文件相对 data/ 的路径（"/" 分隔），不含本项目自己写的两个文档。
    The paths, relative to data/ and "/"-separated, of all files under data/ except the two
    documents this project wrote itself.
    """
    root = Path(ct.DATA_DIR)
    found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return [name for name in found if name not in OWN_DOCUMENTS]


def hydrogens(topology: Any) -> set[int]:
    """拓扑里所有氢原子的下标。 / The indices of all hydrogen atoms of a topology."""
    return {
        atom.index
        for atom in topology.atoms()
        if atom.element is not None and atom.element.symbol == "H"
    }


def nonbonded_force(system: Any) -> Any:
    """System 里唯一的那个原版 NonbondedForce；不是恰好一个时断言失败。
    The one stock NonbondedForce of a System; the assertion fails unless there is exactly one.
    """
    forces = [f for f in system.getForces() if type(f) is mm.NonbondedForce]
    assert len(forces) == 1
    return forces[0]


def charge_offsets(system: Any) -> dict[int, tuple[str, float]]:
    """NonbondedForce 里每条电荷 offset：原子下标 -> (全局参数名, 电荷的变化量)。
    Every charge offset of the NonbondedForce: atom index -> (name of the global parameter, change
    of the charge).

    一个原子有两条 offset 时断言失败：下面按"每个原子一条"来算端点的电荷。
    The assertion fails for an atom with two offsets: the end-state charges below are computed
    with one offset per atom.
    """
    force = nonbonded_force(system)
    offsets: dict[int, tuple[str, float]] = {}
    for k in range(force.getNumParticleParameterOffsets()):
        parameter, atom, charge_scale, _sigma_scale, _epsilon_scale = (
            force.getParticleParameterOffset(k)
        )
        assert atom not in offsets
        offsets[atom] = (parameter, charge_scale)
    return offsets


def end_state_charges(system: Any, atoms: list[int], new_end: bool) -> list[float]:
    """atoms 在杂化体系的端点 A（全部 lambda 为 0）或端点 B（全部 lambda 为 1）的电荷 (e)。
    The charges (e) of atoms at end state A (every lambda 0) or B (every lambda 1) of a hybrid
    System.

    杂化体系里一个原子的电荷 = 基础值 + lambda x offset：核心原子的 offset 是"新 - 旧"，只属于
    配体 A 的原子随 lambda_electrostatics_delete 减到 0，只属于配体 B 的原子随
    lambda_electrostatics_insert 从 0 加上来。
    The charge of an atom of a hybrid System is base + lambda x offset: the offset of a core atom
    is "new - old", an atom unique to ligand A goes down to 0 with lambda_electrostatics_delete
    and an atom unique to ligand B comes up from 0 with lambda_electrostatics_insert.
    """
    force = nonbonded_force(system)
    offsets = charge_offsets(system)
    return [
        force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        + (offsets[i][1] if new_end else 0.0)
        for i in atoms
    ]


def sdf_coordinates(record: dict[str, Any]) -> np.ndarray:
    """一条配体记录的原子坐标，(n_atoms, 3)，单位 Å；用标准库从原子块里读。
    The atom coordinates of a ligand record, (n_atoms, 3), in Å; read from the atom block with
    the standard library.
    """
    lines = record["molblock"].splitlines()
    return np.array(
        [[float(value) for value in line.split()[:3]] for line in lines[4 : 4 + record["n_atoms"]]]
    )


@pytest.fixture(scope="module")
def mcl1() -> cc.Built:
    """最小的体系 mcl1，整个文件只建一次。 / mcl1, the smallest system, built once per file."""
    return ct.build_system("mcl1")


@pytest.fixture(scope="module")
def rbfe() -> dict[str, Any]:
    """冻结的 TYK2 FEP 体系，整个文件只读一次。 / The frozen TYK2 FEP system, loaded once."""
    return ct.load_tyk2_rbfe()


@pytest.fixture(scope="module")
def rbfe_system(rbfe: dict[str, Any]) -> Any:
    """从 rbfe["system_xml"] 还原出来的 System。 / The System restored from rbfe["system_xml"]."""
    return mm.XmlSerializer.deserialize(rbfe["system_xml"])


@pytest.fixture(scope="module")
def ligands() -> dict[str, dict[str, Any]]:
    """tyk2_ligands() 的结果，整个文件只解析一次。 / tyk2_ligands(), parsed once per file."""
    return ct.tyk2_ligands()


@pytest.fixture()
def data_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """把 cupo_targets.DATA_DIR 指到一个空的临时目录并返回它，测试结束时自动恢复。
    Point cupo_targets.DATA_DIR at an empty temporary directory and return it; undone
    automatically when the test ends.

    防篡改的测试要改文件，改的是这里的副本，随项目分发的文件一个字节也不动。
    The tampering tests have to change files; they change copies in here, and not one byte of
    the vendored files.
    """
    monkeypatch.setattr(ct, "DATA_DIR", str(tmp_path))
    return tmp_path


def copy_vendored(relative: str, target_root: Path) -> Path:
    """把 data/ 下的一个文件复制到 target_root 下的同一个相对位置，返回副本的路径。
    Copy one file under data/ to the same relative place under target_root and return the path
    of the copy.
    """
    source = PROJECT_DIR / "data" / relative
    target = target_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


# ==============================================================================================
# 1. 名单和文件 / the list and the files
# ==============================================================================================
def test_the_nine_targets_are_listed_by_atom_count() -> None:
    """八个 JACS 靶点按原子数从小到大，然后是 water_100k；模块里的原子数就是合同里的数。
    The eight JACS targets in order of atom count, then water_100k; the atom counts of the module
    are those of the contract.
    """
    assert ct.available_targets() == list(CONTRACT_ATOMS)
    assert list(ct.JACS_TARGETS) == list(CONTRACT_ATOMS)[:8]
    assert ct.TARGET_ATOMS == CONTRACT_ATOMS
    sizes = [ct.TARGET_ATOMS[name] for name in ct.JACS_TARGETS]
    assert sizes == sorted(sizes)


def test_every_file_the_module_reads_exists_with_the_recorded_sha256() -> None:
    """VENDORED_SHA256 里的每个文件都在磁盘上，独立算出来的 SHA-256 和记录的一样。
    Every file of VENDORED_SHA256 is on disk, and its SHA-256, computed independently, is the
    recorded one.

    九个体系的文件、TYK2 的五个输入都在这张表里：少一个，build_system 或 load_tyk2_rbfe 读它时
    就没有东西可核对。
    The files of the nine systems and the five TYK2 inputs are all in this table: with one
    missing, build_system or load_tyk2_rbfe would have nothing to verify it against.
    """
    for name in ct.available_targets():
        assert ct.target_file(name) in ct.VENDORED_SHA256
    assert os.path.normpath(ct.TYK2_PROTEIN_PDB) == os.path.normpath(
        ct.vendored_path("tyk2_openfe_benchmarks/protein.pdb")
    )
    for relative, recorded in ct.VENDORED_SHA256.items():
        path = Path(ct.vendored_path(relative))
        assert path.is_file(), relative
        assert canonical_sha256(path) == recorded, relative
        assert hashlib.sha256(ct.read_vendored(relative)).hexdigest() == recorded, relative


def test_target_file_knows_only_the_vendored_systems() -> None:
    """target_file 给出 data/ 下的相对路径；不是随项目分发的名字报 ValueError。
    target_file gives the path relative to data/; a name that is not vendored raises ValueError.
    """
    assert ct.target_file("tyk2") == "jacs_set/tyk2/solvated.pdb.gz"
    assert ct.target_file("water_100k") == "water_100k/solvated.pdb.gz"
    with pytest.raises(ValueError, match="not a vendored system"):
        ct.target_file("dhfr")


def test_system_group() -> None:
    """八个 JACS 靶点属于基准集，其余的名字（包括 water_100k）都是 "reference"。
    The eight JACS targets belong to the benchmark set; every other name (water_100k included)
    is "reference".
    """
    for name in ct.JACS_TARGETS:
        assert ct.system_group(name) == "JACS / FEP+ benchmark set"
    for name in ("water_100k", "water:3.2", "benzene:3.2", "dhfr", "apoa1", "no_such_system"):
        assert ct.system_group(name) == "reference"


def test_forcefields_are_the_default_of_build_from_pdb() -> None:
    """FORCEFIELDS 和 cc.build_from_pdb 的默认力场是同一组：两处写的是同一件事，不能走岔。
    FORCEFIELDS is the default force field of cc.build_from_pdb: the two places state the same
    thing and must not drift apart.
    """
    default = inspect.signature(cc.build_from_pdb).parameters["forcefields"].default
    assert tuple(ct.FORCEFIELDS) == tuple(default)


# ==============================================================================================
# 2. build_system
# ==============================================================================================
def test_any_other_spec_goes_to_build_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """不是随项目分发的名字原样交给 cc.build_named，连同 hmr_amu；它的返回值原样返回。
    A name that is not vendored goes to cc.build_named unchanged, together with hmr_amu, and its
    return value is passed through.
    """
    calls: list[tuple[str, float | None]] = []
    sentinel = object()

    def fake_build_named(spec: str, hmr_amu: float | None) -> object:
        """记下参数，返回一个认得出来的对象。 / Record the arguments, return a known object."""
        calls.append((spec, hmr_amu))
        return sentinel

    monkeypatch.setattr(cc, "build_named", fake_build_named)
    assert ct.build_system("water:3.2") is sentinel
    assert ct.build_system("no_such_system", hmr_amu=None) is sentinel
    assert calls == [("water:3.2", cc.HYDROGEN_MASS_AMU), ("no_such_system", None)]


def test_an_unknown_spec_is_refused() -> None:
    """哪里都不认识的名字最后由 cc.build_named 以 ValueError 拒绝，而不是悄悄换成别的体系。
    A name nobody knows is finally refused by cc.build_named with ValueError instead of being
    replaced by some other system unnoticed.
    """
    with pytest.raises(ValueError, match="unknown system spec"):
        ct.build_system("no_such_system")


@pytest.mark.parametrize("name", list(CONTRACT_ATOMS))
def test_every_target_builds_and_passes_the_plugin_prechecks(name: str) -> None:
    """九个体系每一个都建得出来：原子数是合同里的数，cc.on_blockers(system, "npt") 是空列表，
    cc.ccma_constraints(system) 是 0。
    Each of the nine systems builds: the atom count of the contract, an empty
    cc.on_blockers(system, "npt") and cc.ccma_constraints(system) == 0.

    这是"这个体系能交给 cuPotential"在不碰 GPU 的前提下能证明的全部：盒子够大、PME、Ewald 容差
    正好是 5e-4、网格没有手动指定（on_blockers），约束只有刚性水和星形两种（ccma_constraints）。
    This is all that can be shown without touching the GPU of "cuPotential can take this
    system": a box that is large enough, PME, an Ewald tolerance of exactly 5e-4 and no pinned
    mesh (on_blockers), and constraints of the two kinds rigid water and star only
    (ccma_constraints).
    """
    built = ct.build_system(name)
    assert built.name == name
    assert built.n_atoms == CONTRACT_ATOMS[name]
    assert built.topology.getNumAtoms() == CONTRACT_ATOMS[name]
    assert cc.on_blockers(built.system, "npt") == []
    assert cc.ccma_constraints(built.system) == 0
    group = "reference" if name == "water_100k" else "JACS / FEP+ benchmark set"
    assert group in built.description


def test_mcl1_description_and_positions(mcl1: cc.Built) -> None:
    """description 写明靶点和它所属的组；坐标是带长度单位的 (n_atoms, 3) numpy 数组。
    The description names the target and its group; the positions are an (n_atoms, 3) numpy
    array with a length unit.
    """
    assert mcl1.description == "MCL1 (JACS / FEP+ benchmark set) in TIP3P water, Amber14"
    positions = mcl1.positions.value_in_unit(unit.nanometer)
    assert isinstance(positions, np.ndarray)
    assert positions.shape == (20303, 3)
    assert np.isfinite(positions).all()


def test_mcl1_is_a_periodic_pme_system_with_the_project_settings(mcl1: cc.Built) -> None:
    """周期性、PME、截断 0.9 nm、Ewald 容差 5e-4、PME 网格不指定；立方盒，边长 5.852 nm。
    Periodic, PME, 0.9 nm cutoff, Ewald tolerance 5e-4, no pinned PME mesh; a cubic box of
    5.852 nm.
    """
    system = mcl1.system
    force = nonbonded_force(system)
    assert system.usesPeriodicBoundaryConditions()
    assert force.getNonbondedMethod() == mm.NonbondedForce.PME
    assert force.getCutoffDistance().value_in_unit(unit.nanometer) == cc.CUTOFF_NM == 0.9
    assert force.getEwaldErrorTolerance() == cc.EWALD_TOLERANCE == 5e-4
    assert list(force.getPMEParameters())[1:] == [0, 0, 0]
    box = np.array(
        [
            [c.value_in_unit(unit.nanometer) for c in vector]
            for vector in system.getDefaultPeriodicBoxVectors()
        ]
    )
    # 文件的 CRYST1 记录写的是 58.521 Å。 / The CRYST1 record of the file says 58.521 Å.
    np.testing.assert_allclose(box, 5.8521 * np.eye(3), rtol=0.0, atol=1e-9)


def test_mcl1_constrains_the_bonds_to_hydrogen_and_nothing_else(mcl1: cc.Built) -> None:
    """HBonds + 刚性水：每个氢原子至少在一条约束里，没有一条约束连着两个重原子。
    HBonds + rigid water: every hydrogen is part of at least one constraint, and no constraint
    joins two heavy atoms.
    """
    system = mcl1.system
    hydrogen = hydrogens(mcl1.topology)
    constrained: set[int] = set()
    for k in range(system.getNumConstraints()):
        first, second, _distance = system.getConstraintParameters(k)
        assert first in hydrogen or second in hydrogen
        constrained.update((first, second))
    assert hydrogen <= constrained
    # 5,946 个水分子各 3 条（两条 O-H，一条 H-H），加上蛋白里 1,221 个氢各一条。
    # 3 per water molecule for 5,946 of them (two O-H, one H-H), plus one for each of the 1,221
    # hydrogens of the protein.
    waters = sum(1 for residue in mcl1.topology.residues() if residue.name == "HOH")
    assert waters == 5946
    assert system.getNumConstraints() == 3 * waters + (len(hydrogen) - 2 * waters) == 19059


def test_mcl1_hydrogen_mass_follows_hmr_amu(mcl1: cc.Built) -> None:
    """默认把非水的氢加重到 cc.HYDROGEN_MASS_AMU，总质量不变；hmr_amu=None 时不动质量。
    By default the hydrogens outside water are made as heavy as cc.HYDROGEN_MASS_AMU with the
    total mass unchanged; hmr_amu=None leaves the masses alone.
    """
    plain = ct.build_system("mcl1", hmr_amu=None)
    water = {a.index for a in mcl1.topology.atoms() if a.residue.name == "HOH"}
    solute_hydrogen = sorted(hydrogens(mcl1.topology) - water)
    assert len(solute_hydrogen) == 1221

    def masses(system: Any, atoms: list[int]) -> list[float]:
        """atoms 里每个原子的质量 (amu)。 / The mass (amu) of each atom of atoms."""
        return [system.getParticleMass(i).value_in_unit(unit.dalton) for i in atoms]

    assert set(masses(mcl1.system, solute_hydrogen)) == {cc.HYDROGEN_MASS_AMU}
    assert max(masses(plain.system, solute_hydrogen)) < 1.01
    everything = list(range(mcl1.n_atoms))
    assert sum(masses(mcl1.system, everything)) == pytest.approx(
        sum(masses(plain.system, everything)), rel=1e-12
    )


def test_mcl1_is_what_build_from_pdb_makes_of_the_decompressed_file(
    mcl1: cc.Built, tmp_path: Path
) -> None:
    """build_system 等于"解压文件，再交给 cc.build_from_pdb"：System 的 XML 逐字相同，坐标相同。
    build_system equals "decompress the file and hand it to cc.build_from_pdb": the XML of the
    System is identical character for character, and so are the positions.

    cc.build_from_pdb 是本项目从 PDB 建体系的参考实现（dhfr、apoa1 走的就是它）。这里钉住的是：
    随项目分发的体系和别的体系用的是同一组 createSystem 参数，没有多一项，也没有少一项。
    cc.build_from_pdb is this project's reference implementation for building from a PDB (dhfr
    and apoa1 go through it). What is pinned down here: the vendored systems get the very
    createSystem arguments of every other system, not one more and not one less.
    """
    plain_pdb = tmp_path / "mcl1.pdb"
    plain_pdb.write_bytes(
        gzip.decompress(Path(ct.vendored_path(ct.target_file("mcl1"))).read_bytes())
    )
    reference = cc.build_from_pdb(str(plain_pdb), "mcl1")
    assert mm.XmlSerializer.serialize(mcl1.system) == mm.XmlSerializer.serialize(reference.system)
    np.testing.assert_array_equal(
        mcl1.positions.value_in_unit(unit.nanometer),
        np.array(reference.positions.value_in_unit(unit.nanometer)),
    )


def test_build_system_writes_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """建一个体系的过程中不以写方式打开任何文件，不申请临时文件，data/ 里也不多出东西。
    Building a system opens no file for writing, requests no temporary file and adds nothing to
    data/.

    .gz 是在内存里解压的。这里拦的是 Python 这一层的 open() 和 tempfile：要留下一个临时文件，
    最顺手的两条路都被堵上了。
    The .gz is decompressed in memory. What is intercepted here are open() and tempfile at the
    Python level: the two obvious ways of leaving a temporary file behind are both closed.
    """
    before = vendored_files()
    real_open = builtins.open

    def read_only_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        """只放行读方式的 open()。 / Lets through an open() for reading only."""
        assert not set(mode) & set("wax+"), "build_system opened %r with mode %r" % (file, mode)
        return real_open(file, mode, *args, **kwargs)

    def no_temporary_file(*args: Any, **kwargs: Any) -> None:
        """任何对临时文件的请求都是失败。 / Any request for a temporary file is a failure."""
        raise AssertionError("build_system asked for a temporary file")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", read_only_open)
        for name in ("mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile"):
            patch.setattr(tempfile, name, no_temporary_file)
        built = ct.build_system("mcl1")
    assert built.n_atoms == 20303
    assert vendored_files() == before


# ==============================================================================================
# 3. load_tyk2_rbfe
# ==============================================================================================
def test_rbfe_has_the_documented_keys_shapes_and_counts(rbfe: dict[str, Any]) -> None:
    """字典的键、数组的形状和类型、34,082 个原子、36 个炼金原子、5 个哑原子。
    The keys of the dict, shapes and types of the arrays, 34,082 atoms, 36 alchemical atoms, 5
    dummy atoms.
    """
    assert set(rbfe) == {
        "system_xml",
        "positions_nm",
        "velocities_nm_per_ps",
        "box_nm",
        "alchemical_atoms",
        "dummy_atoms",
        "n_atoms",
        "metadata",
    }
    assert rbfe["n_atoms"] == RBFE_ATOMS
    assert isinstance(rbfe["system_xml"], str) and rbfe["system_xml"].lstrip().startswith("<?xml")
    for key in ("positions_nm", "velocities_nm_per_ps"):
        assert isinstance(rbfe[key], np.ndarray)
        assert rbfe[key].shape == (RBFE_ATOMS, 3)
        assert rbfe[key].dtype == np.float64
        assert np.isfinite(rbfe[key]).all()
        # 新建的数组：调用者改它不会影响下一次加载。
        # A fresh array: a caller changing it does not affect the next load.
        assert rbfe[key].flags.owndata and rbfe[key].flags.writeable
    assert rbfe["box_nm"].shape == (3, 3)
    assert np.linalg.det(rbfe["box_nm"]) > 0.0
    assert rbfe["alchemical_atoms"] == RBFE_ALCHEMICAL
    assert rbfe["dummy_atoms"] == RBFE_DUMMY
    assert len(rbfe["alchemical_atoms"]) == 36 and len(rbfe["dummy_atoms"]) == 5
    assert all(type(i) is int for i in rbfe["alchemical_atoms"] + rbfe["dummy_atoms"])


def test_rbfe_system_restores_with_one_nonbonded_and_one_custom_nonbonded(
    rbfe: dict[str, Any], rbfe_system: Any
) -> None:
    """XML 能还原成 System：34,082 个粒子，恰好一个 NonbondedForce 和一个 CustomNonbondedForce；
    盒子就是字典里的 box_nm；没有恒压器。
    The XML restores to a System: 34,082 particles, exactly one NonbondedForce and one
    CustomNonbondedForce; its box is box_nm of the dict; there is no barostat.
    """
    assert rbfe_system.getNumParticles() == RBFE_ATOMS
    kinds = [type(force).__name__ for force in rbfe_system.getForces()]
    assert kinds.count("NonbondedForce") == 1
    assert kinds.count("CustomNonbondedForce") == 1
    assert not any("Barostat" in kind for kind in kinds)
    box = np.array(
        [
            [c.value_in_unit(unit.nanometer) for c in vector]
            for vector in rbfe_system.getDefaultPeriodicBoxVectors()
        ]
    )
    np.testing.assert_allclose(box, rbfe["box_nm"], rtol=0.0, atol=1e-9)
    force = nonbonded_force(rbfe_system)
    assert force.getNonbondedMethod() == mm.NonbondedForce.PME
    assert force.getCutoffDistance().value_in_unit(unit.nanometer) == 0.9
    assert force.getUseSwitchingFunction()
    assert force.getSwitchingDistance().value_in_unit(unit.nanometer) == 0.8


def test_rbfe_passes_the_plugin_prechecks(rbfe_system: Any) -> None:
    """冻结的体系：cc.on_blockers(system, "npt") 是空列表，cc.ccma_constraints(system) 是 0（都在
    CPU 上判断）。
    For the frozen system, cc.on_blockers(system, "npt") is an empty list and
    cc.ccma_constraints(system) is 0 (both decided on the CPU).
    """
    assert cc.on_blockers(rbfe_system, "npt") == []
    assert cc.ccma_constraints(rbfe_system) == 0


def test_rbfe_metadata_carries_the_manifest_and_the_additions(rbfe: dict[str, Any]) -> None:
    """metadata 带着上游清单的内容，外加整组 lambda、名字、出处和两个配体的原子下标。
    The metadata carries the content of upstream's manifest plus the whole lambda vector, the
    name, the source and the atom indices of the two ligands.
    """
    metadata = rbfe["metadata"]
    assert metadata["atoms"] == RBFE_ATOMS
    assert metadata["hydrogen_mass_amu"] == 3.0
    assert metadata["temperature_kelvin"] == 300.0
    assert metadata["lambda_value"] == 0.5
    assert metadata["cutoff_nm"] == 0.9
    assert metadata["fixture"] == "tyk2_rbfe_dodec"
    assert metadata["edge"] == ["ejm_31", "ejm_42"]
    assert "cuPotential v0.3.5" in metadata["source"] and "fbfc4cb6" in metadata["source"]
    # 上游在这个状态下用的那一个窗口：不是端点。 / The one window upstream used: no end state.
    assert metadata["globals"]["lambda_sterics_insert"] == 0.75
    assert metadata["globals"]["lambda_sterics_delete"] == 0.25
    assert metadata["globals"]["lambda_electrostatics_core"] == 0.5
    assert len(metadata["globals"]) == 10
    assert metadata["old_ligand_atoms"] == list(range(4670, 4702))
    assert metadata["new_ligand_atoms"] == [*range(4670, 4700), 4701, *range(34078, 34082)]


def test_the_recorded_hashes_are_those_of_the_upstream_manifest() -> None:
    """VENDORED_SHA256 里 system.xml.gz 和 positions.npz 的值，就是上游清单自己记录的值。
    The values of system.xml.gz and positions.npz in VENDORED_SHA256 are the ones upstream's own
    manifest records.
    """
    import json

    manifest = json.loads(ct.read_vendored("tyk2_rbfe/manifest.upstream.json"))
    recorded = manifest["file_sha256"]
    assert ct.VENDORED_SHA256["tyk2_rbfe/system.xml.gz"] == recorded["rbfe/system.xml.gz"]
    assert ct.VENDORED_SHA256["tyk2_rbfe/positions.npz"] == recorded["rbfe/positions.npz"]
    # 蛋白和配体文件的值，是上游清单记下的 openfe-benchmarks 原始文件的值。
    # The values of the protein and ligand files are those the manifest records for the original
    # files of openfe-benchmarks.
    sources = manifest["provenance"]["source_files"]
    assert (
        ct.VENDORED_SHA256["tyk2_openfe_benchmarks/protein.pdb"] == sources["protein.pdb"]["sha256"]
    )
    assert ct.VENDORED_SHA256[SDF_RELATIVE] == sources["ligands_antechamber_am1bcc.sdf"]["sha256"]


def test_a_wrong_atom_map_is_refused_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """映射指错原子时 load_tyk2_rbfe 报错：这里把"漏掉 30 号原子"改成"漏掉 31 号原子"。
    load_tyk2_rbfe raises when the map points at the wrong atom: here "atom 30 is left out"
    becomes "atom 31 is left out".

    两张映射都是 31 对，只看个数分不出来；能分出来的是冻结体系自己的标记（它的 unique_old 原子是
    4700，也就是 ejm_31 的 30 号原子）。
    Both maps have 31 pairs and cannot be told apart by counting; what tells them apart is the
    mark of the frozen system itself (its unique_old atom is 4700, i.e. atom 30 of ejm_31).
    """
    monkeypatch.setattr(ct, "TYK2_EDGE_MAPPING", {i: i for i in range(31)})
    with pytest.raises(ValueError, match="TYK2_EDGE_MAPPING"):
        ct.load_tyk2_rbfe()


# ==============================================================================================
# 4. tyk2_ligands
# ==============================================================================================
def test_ligands_are_the_16_of_the_dataset_with_their_experimental_values(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """16 个配体，每个四个键；ejm_31 是 -9.54、ejm_42 是 -9.78 kcal/mol，差值 -0.24。
    16 ligands with four keys each; ejm_31 is -9.54 and ejm_42 is -9.78 kcal/mol, a difference of
    -0.24.
    """
    assert len(ligands) == 16
    assert set(ct.TYK2_EDGE) <= set(ligands)
    for name, record in ligands.items():
        assert set(record) == {"exp_dg_kcal_mol", "molblock", "n_atoms", "charges"}, name
        assert isinstance(record["exp_dg_kcal_mol"], float)
        # 这个数据集里最弱和最强的配体：-7.42 和 -11.70 kcal/mol。
        # The weakest and the strongest binder of this dataset: -7.42 and -11.70 kcal/mol.
        assert -11.7 <= record["exp_dg_kcal_mol"] <= -7.42, name
    for name, value in EXPERIMENT_KCAL_MOL.items():
        assert ligands[name]["exp_dg_kcal_mol"] == pytest.approx(value, abs=1e-12)
    old, new = ct.TYK2_EDGE
    difference = ligands[new]["exp_dg_kcal_mol"] - ligands[old]["exp_dg_kcal_mol"]
    assert difference == pytest.approx(-0.24, abs=1e-12)


def test_ligand_charges_have_the_length_of_the_molecule_and_sum_to_zero(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """每个配体的电荷个数等于原子数，全是 float，加起来是 0（这些配体都是中性分子）。
    Every ligand has as many charges as atoms, all of them float, and they sum to 0 (these
    ligands are all neutral molecules).
    """
    assert ligands["ejm_31"]["n_atoms"] == 32
    assert ligands["ejm_42"]["n_atoms"] == 35
    for name, record in ligands.items():
        assert len(record["charges"]) == record["n_atoms"], name
        assert all(type(value) is float for value in record["charges"]), name
        assert abs(sum(record["charges"])) < 1e-9, name
        assert sdf_coordinates(record).shape == (record["n_atoms"], 3), name


def test_ligand_records_put_together_are_the_original_file(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """16 条记录按顺序拼起来，和原文件一字不差：拆分没有丢东西，也没有添东西。
    The 16 records concatenated in order are the original file to the last character: splitting
    lost nothing and added nothing.
    """
    original = ct.read_vendored(SDF_RELATIVE).decode("utf-8")
    assert "".join(record["molblock"] for record in ligands.values()) == original
    assert all(record["molblock"].endswith("$$$$\n") for record in ligands.values())


def test_ligand_records_are_read_by_rdkit_with_their_charges(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """ "molblock" 既能交给 MolFromMolBlock，也是只含一个分子的 SDF；后一条路上电荷跟着原子走。
    "molblock" can be given to MolFromMolBlock and is a one-molecule SDF as well; on the latter
    route the charges travel with the atoms.

    OpenFE 读配体走的就是后一条路（SDMolSupplier），数据集自带的电荷因此不用重新计算。
    The latter route (SDMolSupplier) is how OpenFE reads a ligand, which is why the charges of
    the dataset need not be computed again.
    """
    chem = pytest.importorskip("rdkit.Chem")
    for name, record in ligands.items():
        molecule = chem.MolFromMolBlock(record["molblock"], removeHs=False)
        assert molecule is not None and molecule.GetNumAtoms() == record["n_atoms"], name
        supplier = chem.SDMolSupplier()
        supplier.SetData(record["molblock"], removeHs=False)
        molecules = list(supplier)
        assert len(molecules) == 1 and molecules[0] is not None, name
        assert molecules[0].GetProp("ofe-name") == name
        charges = [atom.GetDoubleProp("PartialCharge") for atom in molecules[0].GetAtoms()]
        assert charges == pytest.approx(record["charges"], abs=1e-12), name


def test_the_ligands_sit_in_the_pocket_of_the_protein(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """配体的坐标和 TYK2_PROTEIN_PDB 在同一个坐标系里：每个配体原子离最近的蛋白原子 1.5 到 5 Å。
    The ligand coordinates are in the frame of TYK2_PROTEIN_PDB: every ligand atom is 1.5 to 5 Å
    away from its nearest protein atom.

    坐标系不一致的话，配体要么和蛋白重叠（距离接近 0），要么远在蛋白之外（几十 Å）。蛋白文件有
    4,670 个原子，和冻结体系里配体之前的原子数相同。
    In different frames the ligand would either overlap the protein (distances near 0) or lie far
    outside it (tens of Å). The protein file has 4,670 atoms, the number of atoms that precede
    the ligand in the frozen system.
    """
    with open(ct.TYK2_PROTEIN_PDB, encoding="utf-8") as handle:
        atoms = [line for line in handle if line.startswith(("ATOM", "HETATM"))]
    assert len(atoms) == 4670 == RBFE_ALCHEMICAL[0]
    protein = np.array(
        [[float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in atoms]
    )
    for name, record in ligands.items():
        coordinates = sdf_coordinates(record)
        nearest = np.linalg.norm(coordinates[:, None, :] - protein[None, :, :], axis=-1).min(axis=1)
        assert 1.5 < nearest.min() and nearest.max() < 5.0, name


# ==============================================================================================
# 5. 这条边和它的原子映射 / the edge and its atom map
# ==============================================================================================
def test_the_edge_map_replaces_one_hydrogen_by_a_methyl_group(
    ligands: dict[str, dict[str, Any]],
) -> None:
    """映射有 31 对同元素的原子；ejm_31 多出一个氢，ejm_42 多出一个甲基，接在同一个碳上。
    The map has 31 pairs of atoms of the same element; ejm_31 has one extra hydrogen and ejm_42
    one extra methyl group, attached to the same carbon.

    用 RDKit 读两条记录，独立于 cupo_targets 的解析。还检查：映射是一一对应；映射之内的键在两个
    分子里是同一组（映射没有把成键关系打乱）。
    The two records are read with RDKit, independently of the parsing in cupo_targets. Also
    checked: the map is one-to-one, and the bonds among mapped atoms are the same set in both
    molecules (the map does not scramble the bonding).
    """
    chem = pytest.importorskip("rdkit.Chem")
    old, new = (
        chem.MolFromMolBlock(ligands[name]["molblock"], removeHs=False) for name in ct.TYK2_EDGE
    )
    mapping = ct.TYK2_EDGE_MAPPING
    assert len(mapping) == 31 and len(set(mapping.values())) == 31
    assert mapping == {**{i: i for i in range(30)}, 31: 30}
    for i, j in mapping.items():
        assert old.GetAtomWithIdx(i).GetSymbol() == new.GetAtomWithIdx(j).GetSymbol(), (i, j)

    only_old = [i for i in range(old.GetNumAtoms()) if i not in mapping]
    only_new = [j for j in range(new.GetNumAtoms()) if j not in set(mapping.values())]
    assert only_old == [30]
    assert only_new == [31, 32, 33, 34]
    hydrogen = old.GetAtomWithIdx(30)
    assert hydrogen.GetSymbol() == "H" and hydrogen.GetDegree() == 1
    anchor_old = hydrogen.GetNeighbors()[0].GetIdx()

    symbols = {j: new.GetAtomWithIdx(j).GetSymbol() for j in only_new}
    carbons = [j for j, symbol in symbols.items() if symbol == "C"]
    assert sorted(symbols.values()) == ["C", "H", "H", "H"] and len(carbons) == 1
    neighbours = sorted(atom.GetIdx() for atom in new.GetAtomWithIdx(carbons[0]).GetNeighbors())
    methyl_hydrogens = [j for j in only_new if j != carbons[0]]
    assert [j for j in neighbours if j in only_new] == methyl_hydrogens
    for j in methyl_hydrogens:
        assert [atom.GetIdx() for atom in new.GetAtomWithIdx(j).GetNeighbors()] == carbons
    anchors_new = [j for j in neighbours if j not in only_new]
    # 甲基接在哪个碳上，ejm_31 多出来的那个氢就接在映射到它的那个碳上。
    # The carbon that carries the methyl group is the image of the carbon that carries the extra
    # hydrogen of ejm_31.
    assert anchors_new == [mapping[anchor_old]]

    def bonds(molecule: Any) -> set[tuple[int, int]]:
        """分子的键，每条写成 (小下标, 大下标)。 / The bonds as (lower index, higher index)."""
        return {
            tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            for bond in molecule.GetBonds()
        }

    mapped_old = {
        tuple(sorted((mapping[i], mapping[j])))
        for i, j in bonds(old)
        if i in mapping and j in mapping
    }
    images = set(mapping.values())
    mapped_new = {(i, j) for i, j in bonds(new) if i in images and j in images}
    assert mapped_old == mapped_new


def test_the_dataset_charges_are_those_of_the_frozen_system_atom_by_atom(
    rbfe: dict[str, Any], rbfe_system: Any, ligands: dict[str, dict[str, Any]]
) -> None:
    """冻结体系在两个端点的电荷，逐个原子等于数据集里 ejm_31 和 ejm_42 的电荷。
    The charges of the frozen system at its two end states equal, atom by atom, the charges of
    ejm_31 and ejm_42 in the dataset.

    这同时钉住了三件事：tyk2_ligands 的电荷顺序、TYK2_EDGE_MAPPING、metadata 里两个配体的原子
    下标（端点电荷的算法见 end_state_charges）。它分不开的只有电荷相同的原子，例如同一个碳上的
    几个氢；那些由下一个测试用成键关系来管。
    This pins down three things at once: the order of the charges of tyk2_ligands,
    TYK2_EDGE_MAPPING and the atom indices of the two ligands in the metadata (end_state_charges
    says how the end-state charges are computed). The only atoms it cannot tell apart are atoms
    with equal charges, such as the hydrogens of one carbon; the next test covers those through
    the bonding.
    """
    old_atoms = rbfe["metadata"]["old_ligand_atoms"]
    new_atoms = rbfe["metadata"]["new_ligand_atoms"]
    old_name, new_name = ct.TYK2_EDGE
    assert len(old_atoms) == ligands[old_name]["n_atoms"]
    assert len(new_atoms) == ligands[new_name]["n_atoms"]
    assert sorted(set(old_atoms) | set(new_atoms)) == rbfe["alchemical_atoms"]
    assert sorted(set(old_atoms) ^ set(new_atoms)) == rbfe["dummy_atoms"]
    offsets = charge_offsets(rbfe_system)
    assert sorted(offsets) == rbfe["alchemical_atoms"]

    np.testing.assert_allclose(
        end_state_charges(rbfe_system, old_atoms, new_end=False),
        ligands[old_name]["charges"],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        end_state_charges(rbfe_system, new_atoms, new_end=True),
        ligands[new_name]["charges"],
        rtol=0.0,
        atol=1e-12,
    )
    # 只属于一端的原子在另一端不带电荷。 / An atom unique to one end has no charge at the other.
    only_old = [i for i in old_atoms if i not in new_atoms]
    only_new = [i for i in new_atoms if i not in old_atoms]
    assert [offsets[i][0] for i in only_old] == ["lambda_electrostatics_delete"]
    assert [offsets[i][0] for i in only_new] == ["lambda_electrostatics_insert"] * 4
    np.testing.assert_allclose(
        end_state_charges(rbfe_system, only_old, new_end=True), 0.0, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        end_state_charges(rbfe_system, only_new, new_end=False), 0.0, rtol=0.0, atol=1e-12
    )


def test_a_map_that_confuses_two_atoms_shows_in_the_charges(
    rbfe_system: Any, ligands: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """把映射里两个不等价的原子对调（0 和 1，两个电荷不同的碳），上一个测试比较的量就对不上了。
    With two inequivalent atoms of the map exchanged (0 and 1, two carbons with different
    charges), the quantity the previous test compares no longer agrees.

    这样的映射仍然是 31 对，漏掉的仍然是 30 号原子，所以 load_tyk2_rbfe 自己的核对拦不住它；
    拦住它的是电荷的逐个比较。这个测试证明那个比较不是摆设。
    Such a map still has 31 pairs and still leaves out atom 30, so the checks of load_tyk2_rbfe
    itself do not stop it; what stops it is the comparison of the charges atom by atom. This test
    shows that the comparison has teeth.
    """
    wrong = dict(ct.TYK2_EDGE_MAPPING)
    wrong[0], wrong[1] = 1, 0
    monkeypatch.setattr(ct, "TYK2_EDGE_MAPPING", wrong)
    new_atoms = ct.load_tyk2_rbfe()["metadata"]["new_ligand_atoms"]
    charges = end_state_charges(rbfe_system, new_atoms, new_end=True)
    expected = ligands[ct.TYK2_EDGE[1]]["charges"]
    assert charges[2:] == pytest.approx(expected[2:], abs=1e-12)
    assert charges[:2] == pytest.approx([expected[1], expected[0]], abs=1e-12)
    assert abs(expected[0] - expected[1]) > 0.1


def test_the_dataset_bonds_are_those_of_the_frozen_system(
    rbfe: dict[str, Any], rbfe_system: Any, ligands: dict[str, dict[str, Any]]
) -> None:
    """两个配体在 SDF 里的键，换成体系里的下标之后，正好是冻结体系里炼金原子之间的键和约束。
    The bonds of the two ligands in the SDF, translated to indices of the system, are exactly
    the bonds and constraints among the alchemical atoms of the frozen system.

    电荷相同的原子（同一个碳上的几个氢）靠电荷分不开，成键关系把它们的归属也钉住。体系里配体
    内部的"键"分在三处：含氢的键是约束，其余的在 HarmonicBondForce 里，随 lambda 变化的在名叫
    CustomBondForce 的力里。
    Atoms with equal charges (the hydrogens of one carbon) cannot be told apart by charge; the
    bonding pins down where they belong as well. Inside the system the "bonds" of the ligand
    live in three places: bonds to hydrogen are constraints, the others are in the
    HarmonicBondForce, and those that change with lambda in the force named CustomBondForce.
    """
    chem = pytest.importorskip("rdkit.Chem")
    expected: set[tuple[int, int]] = set()
    for name, atoms in zip(
        ct.TYK2_EDGE,
        (rbfe["metadata"]["old_ligand_atoms"], rbfe["metadata"]["new_ligand_atoms"]),
        strict=True,
    ):
        molecule = chem.MolFromMolBlock(ligands[name]["molblock"], removeHs=False)
        for bond in molecule.GetBonds():
            pair = (atoms[bond.GetBeginAtomIdx()], atoms[bond.GetEndAtomIdx()])
            expected.add(tuple(sorted(pair)))

    alchemical = set(rbfe["alchemical_atoms"])
    found: set[tuple[int, int]] = set()

    def note(first: int, second: int) -> None:
        """记下两端都是炼金原子的一对。 / Record a pair whose two ends are alchemical atoms."""
        if first in alchemical and second in alchemical:
            found.add(tuple(sorted((first, second))))

    for k in range(rbfe_system.getNumConstraints()):
        first, second, _distance = rbfe_system.getConstraintParameters(k)
        note(first, second)
    for force in rbfe_system.getForces():
        if type(force) is mm.HarmonicBondForce or (
            type(force) is mm.CustomBondForce and force.getName() == "CustomBondForce"
        ):
            for k in range(force.getNumBonds()):
                first, second, *_parameters = force.getBondParameters(k)
                note(first, second)
    assert found == expected
    assert len(found) == 37


# ==============================================================================================
# 6. 文件缺失、被改动、行尾不同 / missing files, changed files, other line endings
# ==============================================================================================
def test_a_missing_file_raises_file_not_found(data_copy: Path) -> None:
    """文件不在时报 FileNotFoundError，消息里有它的路径；名单并不因此变短。
    A missing file raises FileNotFoundError with its path in the message; the list does not get
    shorter because of it.
    """
    with pytest.raises(FileNotFoundError, match="solvated.pdb.gz"):
        ct.build_system("mcl1")
    with pytest.raises(FileNotFoundError, match="manifest.upstream.json"):
        ct.load_tyk2_rbfe()
    with pytest.raises(FileNotFoundError, match="ligands_antechamber_am1bcc.sdf"):
        ct.tyk2_ligands()
    assert "mcl1" in ct.available_targets()


def test_a_changed_file_is_refused(data_copy: Path) -> None:
    """内容被改过的文件（这里是末尾多了一个字节）以 ValueError 被拒绝，不会被拿去建体系。
    A file whose content was changed (one more byte at its end, here) is refused with ValueError
    and never used to build a system.
    """
    copy = copy_vendored(ct.target_file("mcl1"), data_copy)
    with open(copy, "ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ValueError, match="SHA-256"):
        ct.build_system("mcl1")

    sdf = copy_vendored(SDF_RELATIVE, data_copy)
    sdf.write_bytes(sdf.read_bytes().replace(b"-9.5399999999999991", b"-9.6399999999999991"))
    with pytest.raises(ValueError, match="SHA-256"):
        ct.tyk2_ligands()


def test_a_text_file_with_crlf_line_endings_is_the_same_file(
    data_copy: Path, ligands: dict[str, dict[str, Any]]
) -> None:
    """文本文件的行尾是 CRLF 还是 LF 不影响核对，也不影响读出来的内容。
    Whether a text file ends its lines with CRLF or LF affects neither the verification nor the
    content that is read.

    在 Windows 上检出时，git 可能把文本文件的行尾换成 CRLF（上游的副本就是这样检出的）。内容
    没有变，所以不该被当成"文件被改过"。
    A checkout on Windows may give text files CRLF line endings (upstream's copy was checked out
    that way). The content is the same, so this must not count as a changed file.
    """
    sdf = copy_vendored(SDF_RELATIVE, data_copy)
    original = sdf.read_bytes()
    assert b"\r\n" not in original
    sdf.write_bytes(original.replace(b"\n", b"\r\n"))
    assert ct.tyk2_ligands() == ligands


def test_an_inconsistent_sdf_record_is_refused(
    data_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """记录不自洽时 tyk2_ligands 报错，而且报的是对应的那一条：两个原子却只有一个电荷；名字和标题
    行不一样；缺少实验值；不是 V2000；没有以 $$$$ 结束；文件里一条记录也没有。
    tyk2_ligands raises on an inconsistent record, each time with the matching message: two atoms
    but one charge; a name that differs from the title line; no experimental value; not V2000; no
    closing $$$$; a file without any record.

    真实的文件有 SHA-256 把关，走不到这些检查；它们防的是有人换了数据又更新了 SHA-256 的情形。
    所以这里用合成的记录，并把记录的 SHA-256 换成它们的。第一种情形是一条合格的记录，用来证明
    后面的失败确实出在被改掉的那一处，而不是合成的记录本来就读不了。
    The real file is guarded by its SHA-256 and never reaches these checks; they are for the case
    that somebody replaces the data and updates the SHA-256. Hence synthetic records here, with
    the recorded SHA-256 replaced by theirs. The first case is a valid record; it shows that the
    failures that follow are caused by the one thing that was changed and not by a synthetic
    record that could not be read anyway.
    """
    header = "\n".join(
        [
            "lig",
            "     RDKit          3D",
            "",
            "  2  1  0  0  0  0  0  0  0  0999 V2000",
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
            "    1.0900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "  1  2  1  0",
            "M  END",
        ]
    )
    name = ">  <ofe-name>  (1) \nlig\n\n"
    value = ">  <r_exp_dg>  (1) \n-9.0\n\n"
    two_charges = ">  <atom.dprop.PartialCharge>  (1) \n-0.1 0.1\n\n"
    one_charge = ">  <atom.dprop.PartialCharge>  (1) \n-0.1\n\n"
    good = header + "\n" + value + name + two_charges + "$$$$\n"
    # 情形 -> (文件的内容, 报错消息里应当出现的话；None 表示应当读得出来)
    # case -> (content of the file, words the error message has to contain; None = it must load)
    cases: dict[str, tuple[str, str | None]] = {
        "a valid record": (good, None),
        "one charge for two atoms": (
            header + "\n" + value + name + one_charge + "$$$$\n",
            "is inconsistent",
        ),
        "name differs from the title": (
            good.replace("lig\n     RDKit", "other\n     RDKit"),
            "is inconsistent",
        ),
        "no experimental value": (
            header + "\n" + name + two_charges + "$$$$\n",
            "lacks the properties",
        ),
        "not V2000": (good.replace("V2000", "V3000"), "not a V2000 molfile"),
        "no closing line": (header + "\n" + value + name + two_charges, "does not end with"),
        "no record at all": ("", "no record at all"),
    }
    target = data_copy / SDF_RELATIVE
    target.parent.mkdir(parents=True)
    for case, (text, message) in cases.items():
        target.write_bytes(text.encode("utf-8"))
        monkeypatch.setitem(
            ct.VENDORED_SHA256, SDF_RELATIVE, hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
        if message is None:
            assert ct.tyk2_ligands() == {
                "lig": {
                    "exp_dg_kcal_mol": -9.0,
                    "molblock": text,
                    "n_atoms": 2,
                    "charges": [-0.1, 0.1],
                }
            }, case
        else:
            with pytest.raises(ValueError, match=message):
                ct.tyk2_ligands()


# ==============================================================================================
# 7. data/ 下的两个文档 / the two documents under data/
# ==============================================================================================
def test_provenance_lists_the_sha256_of_every_vendored_file() -> None:
    """data/PROVENANCE.md 里有 data/ 下每个文件的 SHA-256，值和磁盘上的文件一致，不多也不少。
    data/PROVENANCE.md holds the SHA-256 of every file under data/; the values agree with the
    files on disk, none missing and none extra.

    文档里的格式是 sha256sum 的输出格式："<64 位十六进制>  <相对 data/ 的路径>"。
    The format in the document is that of sha256sum: "<64 hex digits>  <path relative to data/>".
    """
    text = (Path(ct.DATA_DIR) / "PROVENANCE.md").read_text(encoding="utf-8")
    listed = dict(
        (path, digest)
        for digest, path in re.findall(r"^([0-9a-f]{64})  (\S+)$", text, re.MULTILINE)
    )
    on_disk = {name: canonical_sha256(Path(ct.DATA_DIR) / name) for name in vendored_files()}
    assert listed == on_disk
    for relative, recorded in ct.VENDORED_SHA256.items():
        assert listed[relative] == recorded, relative


def test_readme_mentions_every_vendored_file() -> None:
    """data/README.md 的文件表提到了 data/ 下的每一个文件（按文件名）。
    The file table of data/README.md mentions every file under data/ (by file name).
    """
    text = (Path(ct.DATA_DIR) / "README.md").read_text(encoding="utf-8")
    for relative in vendored_files():
        assert Path(relative).name in text, relative
    for name in ct.available_targets():
        assert "`%s`" % name in text, name
