#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
cupo_targets.py -- 真实的药物研发体系：JACS / FEP+ 基准集的八个蛋白和 TYK2 的 FEP 输入
                   The real drug-discovery systems: the eight proteins of the JACS / FEP+
                   benchmark set and the TYK2 FEP inputs
==========================================================================================

[中文]
用途
    本文件是一个库（没有 main，不单独运行）。它把 data/ 目录里随项目分发的数据变成 demo 直接能用的
    对象，让三个 demo 跑在 FEP+ 自己做基准用的体系上，而不是水里的一个苯分子：
      build_system()      JACS / FEP+ 基准集的八个蛋白（已溶剂化，20,303 到 96,009 个原子）和一个
                          100,002 个原子的水盒子 -> cc.Built，接着交给 cc.prepare_start
                          （demo1、demo2 的普通 MD）
      load_tyk2_rbfe()    冻结的 TYK2 相对结合自由能体系：TYK2 激酶 + 杂化配体 ejm_31 -> ejm_42，
                          34,082 个原子 -> System 的 XML、坐标、速度、盒子、炼金原子的下标
                          （demo3 的复合物一支）
      tyk2_ligands()      TYK2 数据集的 16 个配体：SDF 记录、AM1-BCC 电荷、实验结合自由能
                          （demo3 的溶剂一支，以及和实验值的对比）
      TYK2_EDGE、TYK2_EDGE_MAPPING、TYK2_PROTEIN_PDB
                          这条边、它的原子映射、蛋白文件的路径
      system_group()      结果文件里一个体系所属的组
    build_system 把它不认识的描述（"water:3.2"、"benzene:3.2"、"dhfr" ...）原样交给
    cc.build_named，所以 demo 建体系只需要调用这一个函数。

数据的出处和许可证
    溶剂化体系和冻结的 TYK2 FEP 体系原样取自 NVIDIA cuPotential v0.3.5（提交 fbfc4cb6，
    Apache-2.0）的 data/ 目录，其中的蛋白和配体来自 OpenFreeEnergy/openfe-benchmarks（提交
    f85850eb，MIT），TYK2 的蛋白文件和配体文件则直接取自后者。来源的网址、MIT 声明的全文、每个
    文件的 SHA-256 和"哪些东西没有改动"都写在 data/PROVENANCE.md 里（data/README.md 说明每个
    目录和文件是什么）。

怎么列出、怎么建一个体系
        import cupo_common as cc
        import cupo_targets as ct
        ct.available_targets()            # ['mcl1', 'thrombin', 'tyk2', 'ptp1b', 'jnk1', 'p38',
                                          #  'bace', 'cdk2', 'water_100k']
        built = ct.build_system("tyk2")   # cc.Built：48,940 个原子
        ct.system_group("tyk2")           # 'JACS / FEP+ benchmark set'
        start = cc.prepare_start(built, built.positions, plat)   # 往后和别的体系一样
    在终端里（只用 CPU，不创建 Context）：
        bash in_env.sh python -c "import cupo_targets as ct; print(ct.build_system('mcl1').n_atoms)"

交出数据之前核对什么
    任何一项不过都抛异常（FileNotFoundError 或 ValueError），不会悄悄换成别的数据：
      * 读到的每个文件的 SHA-256（VENDORED_SHA256）；
      * build_system：建出来的原子数等于 TARGET_ATOMS 里记下的数；
      * load_tyk2_rbfe：原子数、盒子、炼金原子、哑原子、这条边和它的原子映射、整组 lambda 的
        默认值，分别和上游的清单 manifest.upstream.json 以及 System 本身对得上；
      * tyk2_ligands：每条记录是 V2000 格式、三个属性齐全、电荷的个数等于原子数。

它不做什么
    不创建 Context，不用 GPU，不联网，不写任何文件（.gz 在内存里解压，不留临时文件）。不做能量
    最小化，也不做平衡：build_system 给的坐标就是文件里的坐标，load_tyk2_rbfe 给的就是上游准备好
    的那个状态。

只用 CPU 核对过的（不用 GPU，也不用插件）
    2026-11-26，只用 CPU（WSL2 Ubuntu 24.04，Intel Core i9-13950HX，OpenMM 8.4.0）。
      * 九个体系都建得出来：build_system 用时约 0.6 s（mcl1）到约 2.5 s（cdk2）。
      * 九个体系的 cc.on_blockers(system, "npt") 都是空列表，cc.ccma_constraints(system) 都是
        0；最小的盒子是 mcl1 的 5.852 nm，NPT 预检查的下限是 3 x 0.9 x 1.03 = 2.781 nm。
      * 冻结的 TYK2 体系同样：cc.on_blockers(system, "npt") 是空列表，cc.ccma_constraints(system)
        是 0。
      * 文件里的水：O-H 距离平均 0.1012 nm（mcl1 的前 2000 个水分子），这是 TIP3P-FB 的几何
        （上游的 PROVENANCE 写明这些体系是用 TIP3P-FB 溶剂化并平衡的）。这里和上游的示例
        plugins/openmm/samples/solvated_systems/sample.py 一样按 amber14/tip3p.xml 参数化，O-H
        的约束长度是 0.09572 nm。所以文件里的坐标并不满足这个 System 的约束：要先交给
        cc.prepare_start（在原版 OpenMM 上最小化、预平衡），不要直接拿去跑动力学。在 OpenMM 的
        CPU 平台上拿 mcl1 试过这条路（最小化 30 次迭代，再跑 50 步）：势能是有限值，之后 O-H 距离
        是 0.09572 nm。

单位
    坐标和盒子 nm，速度 nm/ps（OpenMM 的单位制）；SDF 记录里的坐标是 Å；电荷 e；实验结合自由能
    kcal/mol；原子下标一律从 0 开始。

[English]
Purpose
    This file is a library (no main; it is not run on its own). It turns the data vendored under
    data/ into the objects the demos use, so that the three demos run on the systems FEP+ itself
    is benchmarked on instead of one benzene molecule in water:
      build_system()      the eight proteins of the JACS / FEP+ benchmark set (solvated, 20,303
                          to 96,009 atoms) and a water box of 100,002 atoms -> cc.Built, which
                          goes on to cc.prepare_start (the plain MD of demo1 and demo2)
      load_tyk2_rbfe()    the frozen TYK2 relative-binding FEP system: TYK2 kinase + the hybrid
                          ligand ejm_31 -> ejm_42, 34,082 atoms -> the XML of the System,
                          positions, velocities, box and the indices of the alchemical atoms
                          (the complex leg of demo3)
      tyk2_ligands()      the 16 ligands of the TYK2 dataset: SDF record, AM1-BCC charges and
                          experimental binding free energy (the solvent leg of demo3 and the
                          comparison with experiment)
      TYK2_EDGE, TYK2_EDGE_MAPPING, TYK2_PROTEIN_PDB
                          the edge, its atom map and the path of the protein file
      system_group()      the group of a system in a result file
    build_system passes every spec it does not know ("water:3.2", "benzene:3.2", "dhfr" ...) to
    cc.build_named unchanged, so a demo needs this one function to build its systems.

Provenance and licences of the data
    The solvated systems and the frozen TYK2 FEP system are taken unchanged from the data/
    directory of NVIDIA cuPotential v0.3.5 (commit fbfc4cb6, Apache-2.0); the proteins and
    ligands in them come from OpenFreeEnergy/openfe-benchmarks (commit f85850eb, MIT), from
    which the TYK2 protein and ligand files are taken directly. The source URLs, the full MIT
    notice, the SHA-256 of every file and the list of what was not changed are in
    data/PROVENANCE.md (data/README.md says what each folder and file is).

How to list and build a target
        import cupo_common as cc
        import cupo_targets as ct
        ct.available_targets()            # ['mcl1', 'thrombin', 'tyk2', 'ptp1b', 'jnk1', 'p38',
                                          #  'bace', 'cdk2', 'water_100k']
        built = ct.build_system("tyk2")   # a cc.Built of 48,940 atoms
        ct.system_group("tyk2")           # 'JACS / FEP+ benchmark set'
        start = cc.prepare_start(built, built.positions, plat)   # from here on like any system
    In a terminal (CPU only, no Context is created):
        bash in_env.sh python -c "import cupo_targets as ct; print(ct.build_system('mcl1').n_atoms)"

What is verified before data is handed out
    Any failed check raises (FileNotFoundError or ValueError); no other data is ever substituted
    silently:
      * the SHA-256 of every file that is read (VENDORED_SHA256);
      * build_system: the number of atoms built equals the number recorded in TARGET_ATOMS;
      * load_tyk2_rbfe: atom count, box, alchemical atoms, dummy atoms, the edge with its atom
        map and the defaults of the whole lambda vector agree with upstream's manifest
        manifest.upstream.json and with the System itself;
      * tyk2_ligands: every record is V2000, has the three properties, and as many charges as
        atoms.

What it does not do
    It creates no Context, uses no GPU, needs no network and writes no file (.gz is decompressed
    in memory; no temporary file is left behind). It neither minimises nor equilibrates:
    build_system returns the positions of the file, load_tyk2_rbfe the state upstream prepared.

Checked on the CPU alone (no GPU, no plugin)
    2026-11-26, CPU only (WSL2 Ubuntu 24.04, Intel Core i9-13950HX, OpenMM 8.4.0).
      * All nine systems build: build_system takes about 0.6 s (mcl1) to about 2.5 s (cdk2).
      * For all nine, cc.on_blockers(system, "npt") is an empty list and
        cc.ccma_constraints(system) is 0; the smallest box is the 5.852 nm of mcl1, and the
        lower bound of the NPT pre-check is 3 x 0.9 x 1.03 = 2.781 nm.
      * For the frozen TYK2 system likewise, cc.on_blockers(system, "npt") is an empty list and
        cc.ccma_constraints(system) is 0.
      * The water in the files: the O-H distance averages 0.1012 nm (the first 2000 water
        molecules of mcl1), the geometry of TIP3P-FB (upstream's PROVENANCE states that these
        systems were solvated and equilibrated with TIP3P-FB). Here, as in upstream's sample
        plugins/openmm/samples/solvated_systems/sample.py, they are parameterised with
        amber14/tip3p.xml, whose O-H constraint length is 0.09572 nm. The positions of a file
        therefore do not satisfy the constraints of this System: hand them to cc.prepare_start
        first (minimisation and equilibration on stock OpenMM) rather than straight to dynamics.
        That route was tried with mcl1 on OpenMM's CPU platform (30 minimiser iterations, then
        50 steps): the potential energy is finite, and the O-H distance is 0.09572 nm afterwards.

Units
    Positions and box in nm, velocities in nm/ps (OpenMM's unit system); the coordinates inside
    an SDF record are in Å; charges in e; experimental binding free energies in kcal/mol; atom
    indices are 0-based throughout.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
from collections.abc import Iterator, Sequence
from typing import Any

# cupo_common 排在 openmm 前面：它在导入时补好运行环境（CUDA_CACHE_DISABLE=1 等，见
# cc.ensure_runtime_environment），按它自己的说明这要发生在 import openmm 之前。本文件自己从不创建
# Context，但导入它的 demo 会；哪怕 demo 先导入的是本文件，那些设置也已经就位。
# cupo_common comes before openmm: at import it completes the runtime environment
# (CUDA_CACHE_DISABLE=1 and others, see cc.ensure_runtime_environment), which by its own account
# has to happen ahead of "import openmm". This file never creates a Context itself, but the demos
# that import it do; even when a demo imports this file first, those settings are in place.
import cupo_common as cc
import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit

# ==============================================================================================
# 1. 数据在哪里、叫什么 / where the data is and what it is called
# ==============================================================================================
# data/ 目录的绝对路径。和 cc.HERE、cc.DEFAULT_OUT 一样是 str 而不是 pathlib.Path：
# openmm.app.PDBFile 只把 str 当路径（传 Path 会被当成一个已经打开的文件），cc.write_json 也
# 写不了 Path。TYK2_PROTEIN_PDB 同理。
# Absolute path of the data/ directory. A str like cc.HERE and cc.DEFAULT_OUT, not a
# pathlib.Path: openmm.app.PDBFile takes only a str for a path (a Path would be treated as a file
# that is open already), and cc.write_json cannot write a Path either. The same holds for
# TYK2_PROTEIN_PDB.
DATA_DIR = os.path.join(cc.HERE, "data")

# 结果文件里 "group" 一栏的两个取值（见 system_group）。
# The two values of the "group" entry of a result file (see system_group).
JACS_GROUP = "JACS / FEP+ benchmark set"
REFERENCE_GROUP = "reference"

# JACS / FEP+ 基准集（Wang et al., JACS 2015）的八个靶点，按原子数从小到大排列。名字就是
# data/jacs_set/ 下的目录名，也是上游 data/ 下的目录名。
# The eight targets of the JACS / FEP+ benchmark set (Wang et al., JACS 2015), ordered by atom
# count. The names are the folder names under data/jacs_set/, which are the folder names under
# upstream's data/.
JACS_TARGETS = ("mcl1", "thrombin", "tyk2", "ptp1b", "jnk1", "p38", "bace", "cdk2")
# 10 万原子的纯水盒子：没有蛋白，用来看"同样大小、只有水"时的速度。
# The 100k-atom box of pure water: no protein; it shows the speed at that size with water alone.
WATER_100K = "water_100k"

# 每个随项目分发的体系的原子数（蛋白、离子和水都算）。这些数是 2026-11-26 用 build_system
# 把每个体系建出来之后数的；build_system 每次都拿刚建好的 System 核对这张表，对不上就报错，所以
# 表不会和文件脱节。
# The number of atoms of every vendored system (protein, ions and water). The numbers were
# counted on 2026-11-26 by building each system with build_system; build_system
# compares the System it has just built with this table on every call and raises on a mismatch,
# so the table cannot drift away from the files.
TARGET_ATOMS: dict[str, int] = {
    "mcl1": 20_303,
    "thrombin": 38_106,
    "tyk2": 48_940,
    "ptp1b": 50_415,
    "jnk1": 61_471,
    "p38": 64_242,
    "bace": 69_983,
    "cdk2": 96_009,
    WATER_100K: 100_002,
}

# 给人看的名字，用在 Built.description 里。
# The names for people, used in Built.description.
_TARGET_LABELS = {
    "mcl1": "MCL1",
    "thrombin": "Thrombin",
    "tyk2": "TYK2",
    "ptp1b": "PTP1B",
    "jnk1": "JNK1",
    "p38": "p38",
    "bace": "BACE",
    "cdk2": "CDK2",
}

# 力场文件：Amber14（ff14SB 蛋白、离子）+ TIP3P 水。和 cc.build_from_pdb 的默认值、上游示例
# plugins/openmm/samples/solvated_systems/sample.py 的 create_system() 是同一组；测试会核对它
# 没有和 cc.build_from_pdb 的默认值走岔。
# The force-field files: Amber14 (ff14SB protein, ions) + TIP3P water. The same pair as the
# default of cc.build_from_pdb and as create_system() of upstream's sample
# plugins/openmm/samples/solvated_systems/sample.py; the test checks that it has not diverged
# from the default of cc.build_from_pdb.
FORCEFIELDS = ("amber14-all.xml", "amber14/tip3p.xml")

# TYK2 的 FEP 输入。路径都相对 DATA_DIR，用 "/" 分隔（也是 VENDORED_SHA256 的键）。
# The TYK2 FEP inputs. Paths are relative to DATA_DIR with "/" as the separator (they are the
# keys of VENDORED_SHA256 as well).
_RBFE_MANIFEST = "tyk2_rbfe/manifest.upstream.json"
_RBFE_SYSTEM = "tyk2_rbfe/system.xml.gz"
_RBFE_POSITIONS = "tyk2_rbfe/positions.npz"
_TYK2_LIGANDS_SDF = "tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf"
_TYK2_PROTEIN = "tyk2_openfe_benchmarks/protein.pdb"

# openfe-benchmarks 的 TYK2 蛋白（已加帽、已加氢，坐标系和 tyk2_ligands() 的配体坐标相同）。
# The TYK2 protein of openfe-benchmarks (capped, with hydrogens; in the coordinate frame of the
# ligand coordinates of tyk2_ligands()).
TYK2_PROTEIN_PDB = os.path.join(DATA_DIR, *_TYK2_PROTEIN.split("/"))

# 本项目计算的那条相对结合自由能的边：(配体 A = "old", 配体 B = "new")，名字是 SDF 里的 ofe-name。
# The edge whose relative binding free energy this project computes: (ligand A = "old", ligand B
# = "new"); the names are the ofe-name entries of the SDF.
TYK2_EDGE = ("ejm_31", "ejm_42")

# 这条边的原子映射：ejm_31 的原子下标 -> ejm_42 的原子下标（都是配体内部的下标，从 0 开始，顺序
# 就是 SDF 里原子的顺序）。0..29 原样对应，31 对 30；ejm_31 的 30 号原子（一个氢）没有对应，
# ejm_42 的 31..34 号原子（一个甲基）没有对应。
#   * 来源：数据集自带的网络文件 industry_benchmarks_network.json 里 ejm_31 -> ejm_42 这条边
#     （上游称 mol0 -> mol3）。那个文件没有随项目分发；这里的映射抄自上游的
#     data/tyk2_rbfe/PROVENANCE.upstream.md，上游就是按它生成冻结体系的。
#   * 核对：load_tyk2_rbfe 每次都检查"映射漏掉的那个 ejm_31 原子正是冻结体系里的 unique_old
#     原子"；tests/test_cupo_targets.py 另外用 RDKit 核对元素和甲基，并用冻结体系里的电荷和成键
#     关系逐个原子核对。
# The atom map of this edge: atom index of ejm_31 -> atom index of ejm_42 (both local to the
# ligand, 0-based, in the order of the atoms in the SDF). 0..29 map onto themselves and 31 onto
# 30; atom 30 of ejm_31 (a hydrogen) has no partner, and neither have atoms 31..34 of ejm_42 (a
# methyl group).
#   * Source: the edge ejm_31 -> ejm_42 (mol0 -> mol3 upstream) of the dataset's own network
#     file industry_benchmarks_network.json. That file is not vendored; the map here is copied
#     from upstream's data/tyk2_rbfe/PROVENANCE.upstream.md, and upstream generated the frozen
#     system from it.
#   * Checks: load_tyk2_rbfe verifies on every call that the one atom of ejm_31 the map leaves
#     out is the unique_old atom of the frozen system; tests/test_cupo_targets.py additionally
#     checks the elements and the methyl group with RDKit, and the map atom by atom against the
#     charges and the bonding in the frozen system.
TYK2_EDGE_MAPPING: dict[int, int] = {**{i: i for i in range(30)}, 31: 30}

# 本文件读取或指向的每个数据文件的 SHA-256（完整的 64 位十六进制）。二进制文件（.gz、.npz）按
# 原样的字节算；文本文件先把 CRLF 换成 LF 再算，也就是 git 按本项目 .gitattributes 存进仓库的
# 那个形式，所以不管检出时行尾是什么，同一份内容得到同一个值。data/PROVENANCE.md 里列着 data/
# 下全部文件的值，测试会核对这张表、那份文档和磁盘上的文件三者一致。
# The SHA-256 (all 64 hex digits) of every data file this module reads or points to. Binary
# files (.gz, .npz) are hashed as they are; text files are hashed with CRLF folded to LF, the
# form in which git stores them under this project's .gitattributes, so that one content gives
# one value whatever the line endings of a checkout. data/PROVENANCE.md lists the values of all
# files under data/, and the test checks that this table, that document and the files on disk
# agree.
VENDORED_SHA256: dict[str, str] = {
    "jacs_set/mcl1/solvated.pdb.gz": (
        "9aa3bfe5dbecf3c45ba4b08fac1f685ee249fcb601b3b5be4e2d3174ec857e1c"
    ),
    "jacs_set/thrombin/solvated.pdb.gz": (
        "b5a017c181a26c967921092693e4835a77103a63571fd015ed1272aea48a89eb"
    ),
    "jacs_set/tyk2/solvated.pdb.gz": (
        "3c6e89b933b994b113310f4000ad987e853530044bb3548a00359a89ee118f57"
    ),
    "jacs_set/ptp1b/solvated.pdb.gz": (
        "53a8c6f80a15340487ad4edef565b13233edc72839151957c9cc7094dbda353b"
    ),
    "jacs_set/jnk1/solvated.pdb.gz": (
        "cbcd747c8d5e6cb8bcac491f5b582e019308b1516de9b558080725ed9c227a0e"
    ),
    "jacs_set/p38/solvated.pdb.gz": (
        "ff8445679a22bac83b26dfb6a2b8f815bf8e1ce52f42113d5e9641b0666e9672"
    ),
    "jacs_set/bace/solvated.pdb.gz": (
        "cefefbbb4a88d720dc207ffadd3ddc7f64ea2f61713f3caa27e9364c2662eb65"
    ),
    "jacs_set/cdk2/solvated.pdb.gz": (
        "6bdc38d1767bfd29140bfc5eba31daa9c4f059a4e2659397bdfbd5f6f27a6e11"
    ),
    "water_100k/solvated.pdb.gz": (
        "303d48f3957749daf1af9c775609b770462a1c4aff2ca33c00051aa7a7cb9626"
    ),
    _RBFE_MANIFEST: "c6d03009d20d851918dbbd56f0bd5be5104182b878e6db7b6969c59f6e99f0f3",
    _RBFE_SYSTEM: "5e1c2312d6c547883acb9e678d81e22c7e2b4082f5455a638edca7e62af84b64",
    _RBFE_POSITIONS: "03ed0c2f47e2ef6cad0f8fbd74623aeb8708624ae082700ef32ea907edeb15ee",
    _TYK2_LIGANDS_SDF: "7cd476fa7f2aa3dfb618c10fd802e637eaf7a2b708ef0961d2ed83f67d1ccc2c",
    _TYK2_PROTEIN: "eb5b4eb0170997d781e878c25a69f5f4ecdd90f5c70797e6d32f0d44024c203b",
}

# 按原样的字节算 SHA-256 的文件后缀；其余的文件都当文本（见 VENDORED_SHA256）。
# File suffixes whose SHA-256 is taken over the bytes as they are; every other file counts as
# text (see VENDORED_SHA256).
_BINARY_SUFFIXES = (".gz", ".npz")


# ==============================================================================================
# 2. 读文件并核对 / reading a file and verifying it
# ==============================================================================================
def _require(condition: bool, zh: str, en: str) -> None:
    """condition 不成立时抛 ValueError，消息是 "中文 / English"。
    Raise ValueError with the message "Chinese / English" unless condition holds.

    本文件的数据都是冻结的：一项检查不过，说明磁盘上的文件不是随项目分发的那一份，继续算下去
    只会得到出处不明的数，所以一律报错，不降级。
    The data of this file is frozen: a failed check means that the files on disk are not the
    vendored ones, and carrying on could only produce numbers of unknown origin; hence always an
    error and never a fallback.
    """
    if not condition:
        raise ValueError("%s / %s" % (zh, en))


def vendored_path(relative: str) -> str:
    """data/ 下一个文件的绝对路径；relative 用 "/" 分隔，例如 "jacs_set/tyk2/solvated.pdb.gz"。
    The absolute path of a file under data/; relative uses "/" as the separator, e.g.
    "jacs_set/tyk2/solvated.pdb.gz".

    每次调用都从 DATA_DIR 现算，不缓存：测试靠这一点把 DATA_DIR 指到一个临时目录。
    Computed from DATA_DIR on every call, without a cache: the test relies on it to point
    DATA_DIR at a temporary directory.
    """
    return os.path.join(DATA_DIR, *relative.split("/"))


def read_vendored(relative: str) -> bytes:
    """读 data/ 下的一个文件，核对它的 SHA-256，返回内容。
    Read one file under data/, verify its SHA-256 and return the content.

    参数 / Args:
        relative: VENDORED_SHA256 的一个键。 / One of the keys of VENDORED_SHA256.

    返回 / Returns:
        文件的内容。二进制文件（.gz、.npz）是原样的字节；文本文件的 CRLF 已经换成 LF，SHA-256
        也是对这个形式算的（原因见 VENDORED_SHA256）。
        The content of the file. A binary file (.gz, .npz) comes as its bytes; a text file comes
        with CRLF folded to LF, which is also the form the SHA-256 refers to (VENDORED_SHA256
        gives the reason).

    抛出 / Raises:
        KeyError: relative 不在 VENDORED_SHA256 里。 / relative is not in VENDORED_SHA256.
        FileNotFoundError: 文件不在磁盘上。 / The file is not on disk.
        ValueError: 内容的 SHA-256 和记录的不一样（文件被改过、截断了，或者不是随项目分发的那
            一份）。
            The SHA-256 of the content differs from the recorded one (the file was changed or
            truncated, or it is not the vendored one).
    """
    expected = VENDORED_SHA256[relative]
    path = vendored_path(relative)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "找不到随项目分发的数据文件 %s（data/README.md 列着应有的文件） / "
            "vendored data file %s is missing (data/README.md lists the files that belong there)"
            % (path, path)
        )
    with open(path, "rb") as fh:
        content = fh.read()
    if not relative.endswith(_BINARY_SUFFIXES):
        content = content.replace(b"\r\n", b"\n")
    found = hashlib.sha256(content).hexdigest()
    _require(
        found == expected,
        "%s 的 SHA-256 是 %s，记录的是 %s：这不是随项目分发的那个文件" % (path, found, expected),
        "the SHA-256 of %s is %s, recorded is %s: this is not the vendored file"
        % (path, found, expected),
    )
    return content


# ==============================================================================================
# 3. JACS / FEP+ 基准集的蛋白和 10 万原子的水盒子
#    The proteins of the JACS / FEP+ benchmark set and the 100k-atom water box
# ==============================================================================================
def available_targets() -> list[str]:
    """build_system 能从随项目分发的文件直接建出来的体系名：八个 JACS 靶点（按原子数），然后是
    water_100k。
    The names of the systems build_system builds from a vendored file: the eight JACS targets
    (by atom count), then water_100k.

    这是一张固定的名单，不看文件在不在：文件缺失时 build_system 报 FileNotFoundError，而不是让
    一个体系从名单里悄悄消失。
    A fixed list that does not look at the disk: a missing file makes build_system raise
    FileNotFoundError instead of making a system vanish from the list unnoticed.
    """
    return [*JACS_TARGETS, WATER_100K]


def target_file(name: str) -> str:
    """一个体系的 solvated.pdb.gz 相对 DATA_DIR 的路径（"/" 分隔），也是 VENDORED_SHA256 的键。
    The path of a system's solvated.pdb.gz relative to DATA_DIR ("/"-separated), which is its key
    in VENDORED_SHA256 as well.

    参数 / Args:
        name: available_targets() 里的一个名字。 / One of the names of available_targets().

    抛出 / Raises:
        ValueError: 不是随项目分发的体系名。 / Not the name of a vendored system.
    """
    if name in JACS_TARGETS:
        return "jacs_set/%s/solvated.pdb.gz" % name
    if name == WATER_100K:
        return "%s/solvated.pdb.gz" % WATER_100K
    raise ValueError(
        "%r 不是随项目分发的体系（可选：%s） / %r is not a vendored system (choose from: %s)"
        % (name, ", ".join(available_targets()), name, ", ".join(available_targets()))
    )


def system_group(name: str) -> str:
    """结果文件里一个体系所属的组："JACS / FEP+ benchmark set" 或 "reference"。
    The group of a system in a result file: "JACS / FEP+ benchmark set" or "reference".

    参数 / Args:
        name: 体系名或命令行上的描述。八个 JACS 靶点的名字属于基准集；其余的一律是 "reference"
            （water_100k、"water:3.2"、"benzene:3.2"、"dhfr"、不认识的名字）。
            A system name or a command-line spec. The names of the eight JACS targets belong to
            the benchmark set; everything else is "reference" (water_100k, "water:3.2",
            "benzene:3.2", "dhfr", unknown names).
    """
    return JACS_GROUP if name in JACS_TARGETS else REFERENCE_GROUP


def build_system(spec: str, hmr_amu: float | None = cc.HYDROGEN_MASS_AMU) -> cc.Built:
    """按名字建一个体系：随项目分发的靶点从 data/ 里的文件建，其余的描述交给 cc.build_named。
    Build a system by name: a vendored target from its file under data/, any other spec through
    cc.build_named.

    随项目分发的体系（available_targets()）：读 solvated.pdb.gz（核对 SHA-256，在内存里解压，
    不留临时文件），套 Amber14 + TIP3P（FORCEFIELDS），createSystem 的参数取自
    cc._create_kwargs，也就是本项目其他体系用的那一组：PME、截断 0.9 nm、Ewald 容差 5e-4、氢键
    约束、刚性水、氢质量重分配。文件自带全部氢原子、水、立方周期盒，蛋白体系还带 Na+ 和 Cl-；
    这里不加任何东西。残基名都是标准的（HIS、CYS、ACE、NME ...），质子化状态和链的末端由 OpenMM
    按原子和成键关系自己认出来，不需要 residueTemplates；上游的 template_pins 只为 GLYCAM 的糖
    残基而设，这些文件里没有糖。
    A vendored system (available_targets()): solvated.pdb.gz is read (SHA-256 verified,
    decompressed in memory, no temporary file), parameterised with Amber14 + TIP3P (FORCEFIELDS)
    and the createSystem arguments of cc._create_kwargs, i.e. the ones every other system of this
    project gets: PME, 0.9 nm cutoff, Ewald tolerance 5e-4, constrained bonds to hydrogen, rigid
    water, hydrogen mass repartitioning. The file brings all hydrogens, the water and a cubic
    periodic box, and Na+ and Cl- as well for the proteins; nothing is added here. All residue
    names are standard ones (HIS, CYS, ACE, NME ...); OpenMM recognises protonation states and
    chain termini from the atoms and their bonding by itself, so no residueTemplates are needed;
    upstream's template_pins exists for GLYCAM sugar residues only, and these files contain no
    sugars.

    只在 CPU 上工作：不创建 Context，不做能量最小化。坐标就是文件里的坐标。文件里的水是 TIP3P-FB
    的几何（O-H 平均 0.1012 nm），这里 TIP3P 的约束长度是 0.09572 nm，所以这些坐标并不满足返回
    的 System 的约束：要先交给 cc.prepare_start（在原版 OpenMM 上最小化、预平衡），不要直接拿去
    跑动力学。
    CPU work only: no Context is created and nothing is minimised. The positions are those of the
    file. Its water has the geometry of TIP3P-FB (O-H 0.1012 nm on average), while the constraint
    length of the TIP3P used here is 0.09572 nm, so these positions do not satisfy the
    constraints of the returned System: hand them to cc.prepare_start first (minimisation and
    equilibration on stock OpenMM) rather than straight to dynamics.

    参数 / Args:
        spec: available_targets() 里的名字（"tyk2"、"water_100k" ...），或者 cc.build_named 认识
            的任何描述（"water:3.2"、"benzene:3.2"、"dhfr"、"pdb:FILE" ...）。
            A name of available_targets() ("tyk2", "water_100k" ...), or any spec cc.build_named
            knows ("water:3.2", "benzene:3.2", "dhfr", "pdb:FILE" ...).
        hmr_amu: 氢原子的质量 (amu)；None 或 0 表示不做氢质量重分配。
            The hydrogen mass (amu); None or 0 means no hydrogen mass repartitioning.

    返回 / Returns:
        cc.Built。随项目分发的体系：name 就是 spec；positions 是带单位的 numpy 数组
        (n_atoms, 3)；description 写明靶点和它所属的组，例如
        "TYK2 (JACS / FEP+ benchmark set) in TIP3P water, Amber14"。
        A cc.Built. For a vendored system: name is spec; positions is a numpy array (n_atoms, 3)
        with a unit; description names the target and its group, e.g.
        "TYK2 (JACS / FEP+ benchmark set) in TIP3P water, Amber14".

    抛出 / Raises:
        FileNotFoundError: 体系的文件不在 data/ 里。 / The file of the system is not in data/.
        ValueError: 文件的 SHA-256 或建出来的原子数和记录的不一样；或者 spec 既不是随项目分发
            的体系，cc.build_named 也不认识。
            The SHA-256 of the file or the number of atoms built differs from the record; or
            spec is neither a vendored system nor known to cc.build_named.
    """
    if spec not in TARGET_ATOMS:
        return cc.build_named(spec, hmr_amu)
    text = gzip.decompress(read_vendored(target_file(spec))).decode("utf-8")
    pdb = app.PDBFile(io.StringIO(text))
    forcefield = app.ForceField(*FORCEFIELDS)
    # cc._create_kwargs 是 cupo_common 的内部函数，这里有意直接用它：全项目只有这一处定义
    # createSystem 的参数。在这里另抄一份，两处迟早会不一样；到那时这些体系和别的体系就不是同一组
    # 设置了，Ewald 容差一旦不再正好是 5e-4，cc.on_blockers 还会把它们拒之门外。
    # cc._create_kwargs is internal to cupo_common and is used here on purpose: it is the one
    # place of the project that defines the createSystem arguments. A copy kept here would differ
    # from it sooner or later; these systems would then no longer share the settings of all
    # others, and once the Ewald tolerance is not exactly 5e-4 any more, cc.on_blockers would
    # turn them away.
    system = forcefield.createSystem(pdb.topology, **cc._create_kwargs(hmr_amu))
    n_atoms = system.getNumParticles()
    _require(
        n_atoms == TARGET_ATOMS[spec],
        "%s 建出 %d 个原子，记录的是 %d" % (spec, n_atoms, TARGET_ATOMS[spec]),
        "%s was built with %d atoms, recorded are %d" % (spec, n_atoms, TARGET_ATOMS[spec]),
    )
    if spec in JACS_TARGETS:
        description = "%s (%s) in TIP3P water, Amber14" % (_TARGET_LABELS[spec], JACS_GROUP)
    else:
        description = "TIP3P water box of %d atoms (%s), Amber14" % (n_atoms, REFERENCE_GROUP)
    # asNumpy=True：带单位的 numpy 数组。默认的形式是"每个原子一个 Vec3 的列表"，setPositions 要
    # 逐个转换；上游在 upstream/data/datasets.py 里量过，9.2 万个原子时是 96 ms 对 0.24 ms。
    # asNumpy=True: a numpy array with a unit. The default form is a list of one Vec3 per atom,
    # which setPositions converts one by one; upstream measured 96 ms against 0.24 ms for 92k
    # atoms (upstream/data/datasets.py).
    return cc.Built(spec, pdb.topology, pdb.getPositions(asNumpy=True), system, description)


# ==============================================================================================
# 4. 冻结的 TYK2 相对结合自由能体系 / the frozen TYK2 relative-binding FEP system
# ==============================================================================================
def _hybrid_atom_sets(system: mm.System) -> tuple[list[int], list[int], list[int]]:
    """从杂化体系的力里读出三组原子下标：受 lambda 控制的、只属于配体 A 的、只属于配体 B 的。
    Read three sets of atom indices from the forces of a hybrid System: the atoms a lambda acts
    on, those unique to ligand A and those unique to ligand B.

    OpenFE 的 HybridTopologyFactory 是这样标记它们的，这里只是读出来：
      * 每个炼金原子在 NonbondedForce 里有一条电荷的 parameter offset（lambda_electrostatics_*）；
      * CustomNonbondedForce 的逐原子参数 unique_old / unique_new 是 1 的原子，分别只属于配体 A /
        配体 B（它们在另一端是不带相互作用的"哑原子"）。
    OpenFE's HybridTopologyFactory marks them as follows, and this function only reads the marks:
      * every alchemical atom has one charge parameter offset in the NonbondedForce
        (lambda_electrostatics_*);
      * the atoms whose per-particle parameter unique_old / unique_new of the CustomNonbondedForce
        is 1 exist in ligand A / ligand B only (at the other end state they are non-interacting
        "dummy" atoms).

    返回 / Returns:
        (alchemical, unique_old, unique_new)，三个都按下标从小到大排列。
        (alchemical, unique_old, unique_new), each sorted by index.

    抛出 / Raises:
        ValueError: System 里不是恰好一个 NonbondedForce 和一个 CustomNonbondedForce，或者后者
            没有 unique_old / unique_new 这两个参数。
            The System does not hold exactly one NonbondedForce and one CustomNonbondedForce, or
            the latter lacks the parameters unique_old / unique_new.
    """
    nonbonded = [f for f in system.getForces() if type(f) is mm.NonbondedForce]
    custom = [f for f in system.getForces() if type(f) is mm.CustomNonbondedForce]
    _require(
        len(nonbonded) == 1 and len(custom) == 1,
        "杂化体系应当恰好有一个 NonbondedForce 和一个 CustomNonbondedForce，找到 %d 和 %d 个"
        % (len(nonbonded), len(custom)),
        "a hybrid System should hold exactly one NonbondedForce and one CustomNonbondedForce, "
        "found %d and %d" % (len(nonbonded), len(custom)),
    )
    native, soft = nonbonded[0], custom[0]
    alchemical = sorted(
        {
            native.getParticleParameterOffset(k)[1]
            for k in range(native.getNumParticleParameterOffsets())
        }
    )
    names = [soft.getPerParticleParameterName(k) for k in range(soft.getNumPerParticleParameters())]
    _require(
        "unique_old" in names and "unique_new" in names,
        "CustomNonbondedForce 没有 unique_old / unique_new 参数（它的参数：%s）" % names,
        "the CustomNonbondedForce has no unique_old / unique_new parameters (it has: %s)" % names,
    )
    i_old, i_new = names.index("unique_old"), names.index("unique_new")
    # 扫全部原子而不只是炼金原子：一个带标记却没有 offset 的原子也要被发现。
    # All atoms are scanned, not the alchemical ones only: a flagged atom without an offset has
    # to be found as well.
    flags = [soft.getParticleParameters(i) for i in range(soft.getNumParticles())]
    unique_old = [i for i, row in enumerate(flags) if row[i_old] == 1.0]
    unique_new = [i for i, row in enumerate(flags) if row[i_new] == 1.0]
    return alchemical, unique_old, unique_new


def _ligand_atoms_in_hybrid(
    alchemical: Sequence[int], unique_old: Sequence[int], unique_new: Sequence[int]
) -> tuple[list[int], list[int]]:
    """两个配体的每个原子在杂化体系里的下标，按各自在 SDF 里的原子顺序。
    The index in the hybrid System of every atom of the two ligands, in the atom order of their
    SDF records.

    杂化体系的排法（OpenFE 的 HybridTopologyFactory）：配体 A 的原子按原来的顺序留在原位，配体 B
    独有的原子按顺序接在体系的最后；B 的其余原子就是它们映射到的那个 A 原子。所以
      old[i] = 炼金原子里去掉 unique_new 之后的第 i 个；
      new[j] = old[i]（TYK2_EDGE_MAPPING[i] == j），没有被映射到的 j 依次取 unique_new。
    The layout of a hybrid System (OpenFE's HybridTopologyFactory): the atoms of ligand A stay
    where they were, in their order, and the atoms unique to ligand B are appended to the System
    in their order; every other atom of B is the atom of A it is mapped onto. Hence
      old[i] = the i-th alchemical atom once the unique_new atoms are left out;
      new[j] = old[i] with TYK2_EDGE_MAPPING[i] == j, and each j that nothing maps onto takes
               the next unique_new atom.

    顺带核对映射：TYK2_EDGE_MAPPING 没有覆盖的那些 A 原子，必须正好是 unique_old 的原子。
    The atom map is checked on the way: the atoms of A that TYK2_EDGE_MAPPING does not cover have
    to be exactly the unique_old atoms.

    返回 / Returns:
        (old, new)：old[i] 是 TYK2_EDGE[0] 的第 i 个原子，new[j] 是 TYK2_EDGE[1] 的第 j 个原子。
        (old, new): old[i] is atom i of TYK2_EDGE[0], new[j] is atom j of TYK2_EDGE[1].

    抛出 / Raises:
        ValueError: 映射和体系里的标记对不上。 / The map and the marks of the System disagree.
    """
    appended = set(unique_new)
    old = [a for a in alchemical if a not in appended]
    unmapped_old = [old[i] for i in range(len(old)) if i not in TYK2_EDGE_MAPPING]
    n_new = len(TYK2_EDGE_MAPPING) + len(unique_new)
    _require(
        unmapped_old == list(unique_old)
        and max(TYK2_EDGE_MAPPING) < len(old)
        and sorted(TYK2_EDGE_MAPPING.values()) == list(range(len(TYK2_EDGE_MAPPING))),
        "TYK2_EDGE_MAPPING 和冻结体系对不上：映射之外的配体 A 原子是 %s，体系里的 unique_old 是 %s"
        % (unmapped_old, list(unique_old)),
        "TYK2_EDGE_MAPPING disagrees with the frozen system: the atoms of ligand A outside the "
        "map are %s, the unique_old atoms of the system are %s" % (unmapped_old, list(unique_old)),
    )
    new = [-1] * n_new
    for i_old, i_new in TYK2_EDGE_MAPPING.items():
        new[i_new] = old[i_old]
    remaining = iter(unique_new)
    new = [atom if atom >= 0 else next(remaining) for atom in new]
    return old, new


def load_tyk2_rbfe() -> dict[str, Any]:
    """读冻结的 TYK2 相对结合自由能体系（复合物一支），核对之后以一个字典返回。
    Load the frozen TYK2 relative-binding FEP system (the complex leg), verify it and return it
    as one dict.

    体系：TYK2 激酶 + 杂化配体 ejm_31 -> ejm_42，菱形十二面体盒子，Amber14 + TIP3P + OpenFF Sage
    2.2.1，数据集自带的 AM1-BCC 电荷，氢质量 3 amu，PME 0.9 nm、LJ 在 0.8 到 0.9 nm 之间
    switching。它是上游用 OpenFE 的 HybridTopologyFactory 生成、在 300 K 下准备好的（最小化，
    5 ps + 20 ps），这里不重新参数化，只读 data/tyk2_rbfe/ 里的三个文件：manifest.upstream.json、
    system.xml.gz、positions.npz。
    The system: TYK2 kinase + the hybrid ligand ejm_31 -> ejm_42 in a rhombic dodecahedron,
    Amber14 + TIP3P + OpenFF Sage 2.2.1, the AM1-BCC charges of the dataset, hydrogen mass 3 amu,
    PME at 0.9 nm with an LJ switch from 0.8 to 0.9 nm. Upstream generated it with OpenFE's
    HybridTopologyFactory and prepared it at 300 K (minimisation, 5 ps + 20 ps); nothing is
    parameterised again here, three files of data/tyk2_rbfe/ are read: manifest.upstream.json,
    system.xml.gz and positions.npz.

    要知道：XML 里 lambda_* 的默认值是上游准备这个状态时用的那一个窗口（OpenFE 的 namd 方案，
    主 lambda 0.5），完整的取值在 metadata["globals"] 里；它不是端点，采样时每个窗口要自己设置
    一整组 lambda。
    To know: the default values of lambda_* in the XML are those of the one window upstream
    prepared this state in (OpenFE's namd schedule at master lambda 0.5); the complete vector is
    in metadata["globals"]. It is no end state, and a sampler has to set a full lambda vector
    for each of its windows.

    每次调用都做的核对（任何一项不过就抛 ValueError）：
      * 三个文件的 SHA-256（read_vendored）；
      * 原子数：System、坐标、速度、清单四者一致；坐标、速度、盒子都是有限的数，盒子体积为正，
        并且等于 System 的默认盒子；
      * 炼金原子和哑原子：从 System 的力里读出来（_hybrid_atom_sets），和清单里的两张表逐个相等；
      * 这条边：清单写的边、映射的原子数、两端独有的原子数，和 TYK2_EDGE、TYK2_EDGE_MAPPING
        一致；映射漏掉的配体 A 原子正是 unique_old 原子；
      * lambda：System 里每个全局参数的默认值等于清单里的值。
    Checks made on every call (any failure raises ValueError):
      * the SHA-256 of the three files (read_vendored);
      * the atom count: System, positions, velocities and manifest agree; positions, velocities
        and box are finite, the box volume is positive and the box equals the default box of the
        System;
      * alchemical and dummy atoms: read from the forces of the System (_hybrid_atom_sets) and
        equal, item by item, to the two lists of the manifest;
      * the edge: the edge named in the manifest, the number of mapped atoms and the numbers of
        atoms unique to either end agree with TYK2_EDGE and TYK2_EDGE_MAPPING; the atom of ligand
        A the map leaves out is the unique_old atom;
      * the lambdas: the default of every global parameter in the System equals the manifest's
        value.

    返回 / Returns:
        一个字典 / a dict:
          "system_xml"            str：原版 OpenMM System 的 XML（没有恒压器，带一个每 100 步的
                                  CMMotionRemover）；用 openmm.XmlSerializer.deserialize 还原
                                  the XML of the stock OpenMM System (no barostat, one
                                  CMMotionRemover every 100 steps); restore it with
                                  openmm.XmlSerializer.deserialize
          "positions_nm"          (n_atoms, 3) float64，nm
          "velocities_nm_per_ps"  (n_atoms, 3) float64，nm/ps
          "box_nm"                (3, 3) float64，每行一个盒矢量，nm / one box vector per row
          "alchemical_atoms"      list[int]：受 lambda 控制的 36 个原子
                                  the 36 atoms a lambda acts on
          "dummy_atoms"           list[int]：只属于一端的 5 个原子（1 个只属于 ejm_31，4 个只属于
                                  ejm_42）/ the 5 atoms that exist at one end only (1 in ejm_31
                                  only, 4 in ejm_42 only)
          "n_atoms"               int：34,082
          "metadata"              dict：清单里 systems.rbfe.metadata 的全部内容，外加
                                  the whole systems.rbfe.metadata of the manifest, plus
              "globals"           {参数名: 值}：这个状态的整组 lambda
                                  {name: value}: the complete lambda vector of this state
              "fixture"           上游给它的名字 "tyk2_rbfe_dodec" / upstream's name for it
              "source"            出处的一行说明 / one line on where it comes from
              "edge"              ["ejm_31", "ejm_42"]
              "old_ligand_atoms"  list[int]：ejm_31 的每个原子在体系里的下标（SDF 的原子顺序）
                                  the index in the System of every atom of ejm_31 (SDF order)
              "new_ligand_atoms"  list[int]：ejm_42 的每个原子在体系里的下标（SDF 的原子顺序）
                                  the index in the System of every atom of ejm_42 (SDF order)
        数组都是新建的，调用者可以随意修改。 / The arrays are fresh; the caller may modify them.

    抛出 / Raises:
        FileNotFoundError: 三个文件之一不在磁盘上。 / One of the three files is not on disk.
        ValueError: 上面任何一项核对不过。 / Any of the checks above fails.
    """
    manifest = json.loads(read_vendored(_RBFE_MANIFEST).decode("utf-8"))
    entry = manifest["systems"]["rbfe"]
    listed = entry["metadata"]
    system_xml = gzip.decompress(read_vendored(_RBFE_SYSTEM)).decode("utf-8")
    with np.load(io.BytesIO(read_vendored(_RBFE_POSITIONS)), allow_pickle=False) as archive:
        positions = np.array(archive["positions_nm"], dtype=np.float64)
        velocities = np.array(archive["velocities_nm_per_ps"], dtype=np.float64)
        box = np.array(archive["box_vectors_nm"], dtype=np.float64)

    system = mm.XmlSerializer.deserialize(system_xml)
    n_atoms = system.getNumParticles()
    _require(
        n_atoms == listed["atoms"]
        and positions.shape == (n_atoms, 3)
        and velocities.shape == (n_atoms, 3)
        and box.shape == (3, 3),
        "原子数对不上：System %d，清单 %s，坐标 %s，速度 %s，盒子 %s"
        % (n_atoms, listed["atoms"], positions.shape, velocities.shape, box.shape),
        "the atom counts disagree: System %d, manifest %s, positions %s, velocities %s, box %s"
        % (n_atoms, listed["atoms"], positions.shape, velocities.shape, box.shape),
    )
    default_box = np.array(
        [
            [c.value_in_unit(unit.nanometer) for c in vector]
            for vector in system.getDefaultPeriodicBoxVectors()
        ]
    )
    _require(
        bool(
            np.isfinite(positions).all()
            and np.isfinite(velocities).all()
            and np.isfinite(box).all()
            and np.linalg.det(box) > 0.0
            and np.allclose(box, default_box, rtol=0.0, atol=1e-9)
        ),
        "坐标、速度或盒子不是有限的数，或者盒子和 System 的默认盒子不一样",
        "positions, velocities or box are not finite, or the box differs from the default box "
        "of the System",
    )

    alchemical, unique_old, unique_new = _hybrid_atom_sets(system)
    dummy = sorted([*unique_old, *unique_new])
    _require(
        alchemical == listed["alchemical_atoms"] and dummy == listed["dummy_atoms"],
        "从 System 读出的炼金原子（%d 个）或哑原子 %s 和清单不一样" % (len(alchemical), dummy),
        "the alchemical atoms (%d) or the dummy atoms %s read from the System differ from the "
        "manifest" % (len(alchemical), dummy),
    )
    provenance = manifest["provenance"]
    _require(
        provenance["edge"] == "%s -> %s" % TYK2_EDGE
        and provenance["mapped_atoms"] == len(TYK2_EDGE_MAPPING)
        and provenance["old_only_atoms"] == len(unique_old)
        and provenance["new_only_atoms"] == len(unique_new),
        "清单里的边（%s，映射 %s 个原子）和 TYK2_EDGE / TYK2_EDGE_MAPPING 不一样"
        % (provenance["edge"], provenance["mapped_atoms"]),
        "the edge of the manifest (%s, %s mapped atoms) differs from TYK2_EDGE / "
        "TYK2_EDGE_MAPPING" % (provenance["edge"], provenance["mapped_atoms"]),
    )
    old_atoms, new_atoms = _ligand_atoms_in_hybrid(alchemical, unique_old, unique_new)

    window = {str(name): float(value) for name, value in entry["globals"].items()}
    defaults: dict[str, float] = {}
    for force in system.getForces():
        if hasattr(force, "getNumGlobalParameters"):
            for k in range(force.getNumGlobalParameters()):
                name = force.getGlobalParameterName(k)
                value = float(force.getGlobalParameterDefaultValue(k))
                _require(
                    defaults.setdefault(name, value) == value,
                    "全局参数 %s 在不同的力里有不同的默认值" % name,
                    "the global parameter %s has different defaults in different forces" % name,
                )
    _require(
        defaults == window,
        "System 里 lambda 的默认值 %s 和清单 %s 不一样" % (defaults, window),
        "the lambda defaults of the System %s differ from the manifest %s" % (defaults, window),
    )

    metadata = dict(listed)
    metadata.update(
        globals=window,
        fixture="tyk2_rbfe_dodec",
        source="NVIDIA cuPotential v0.3.5 (commit fbfc4cb6), data/tyk2_alchemical/rbfe",
        edge=list(TYK2_EDGE),
        old_ligand_atoms=old_atoms,
        new_ligand_atoms=new_atoms,
    )
    return {
        "system_xml": system_xml,
        "positions_nm": positions,
        "velocities_nm_per_ps": velocities,
        "box_nm": box,
        "alchemical_atoms": alchemical,
        "dummy_atoms": dummy,
        "n_atoms": n_atoms,
        "metadata": metadata,
    }


# ==============================================================================================
# 5. TYK2 的 16 个配体 / the 16 TYK2 ligands
# ==============================================================================================
# SDF 属性块的标题行，例如 ">  <r_exp_dg>  (1) "：尖括号里是属性名。
# The header line of an SDF property block, e.g. ">  <r_exp_dg>  (1) ": the property name stands
# between the angle brackets.
_SDF_PROPERTY = re.compile(r"^>\s*<([^>]+)>")


def _sdf_records(text: str) -> Iterator[str]:
    """把一个 SDF 文件的文字拆成一条条记录；每条记录以 "$$$$" 这一行结束，并带着这一行。
    Split the text of an SDF file into its records; each record ends with its "$$$$" line and
    includes it.

    最后一个 "$$$$" 之后只允许有空白；有别的内容说明文件被截断了。
    After the last "$$$$" only white space may follow; anything else means a truncated file.

    抛出 / Raises:
        ValueError: 最后一条记录没有 "$$$$"。 / The last record has no "$$$$".
    """
    lines: list[str] = []
    for line in text.splitlines():
        lines.append(line)
        if line.strip() == "$$$$":
            yield "\n".join(lines) + "\n"
            lines = []
    _require(
        not any(line.strip() for line in lines),
        "SDF 的最后一条记录没有以 $$$$ 结束",
        "the last record of the SDF does not end with $$$$",
    )


def _sdf_properties(lines: Sequence[str]) -> dict[str, str]:
    """一条 SDF 记录的属性块：{属性名: 值}；占多行的值用空格连成一行。
    The property blocks of one SDF record: {name: value}; a value that spans several lines is
    joined with blanks.

    属性块的格式：一行 "> <名字>"，接着是值（一行或多行），以一个空行结束。
    The format of a block: one line "> <name>", then the value (one or more lines), ended by an
    empty line.
    """
    properties: dict[str, str] = {}
    name = None
    for line in lines:
        header = _SDF_PROPERTY.match(line)
        if header:
            name = header.group(1)
            properties[name] = ""
        elif name is not None:
            if line.strip() and line.strip() != "$$$$":
                properties[name] = (properties[name] + " " + line.strip()).strip()
            else:
                name = None
    return properties


def tyk2_ligands() -> dict[str, dict[str, Any]]:
    """openfe-benchmarks 的 TYK2 数据集里的 16 个配体，按文件里的顺序：名字 -> 记录。
    The 16 ligands of the TYK2 dataset of openfe-benchmarks, in the order of the file: name ->
    record.

    读 data/tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf（核对 SHA-256），只用标准库
    解析：记录以 "$$$$" 分隔，名字、实验值和电荷分别取自属性块 "> <ofe-name>"、"> <r_exp_dg>"、
    "> <atom.dprop.PartialCharge>"。坐标是配体在蛋白口袋里的位置，和 TYK2_PROTEIN_PDB 同一个
    坐标系，单位是 Å（SDF 的约定）；电荷是数据集自带的 AM1-BCC 电荷，这里不重新计算。
    Reads data/tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf (SHA-256 verified) with the
    standard library only: records are separated by "$$$$", and name, experimental value and
    charges come from the property blocks "> <ofe-name>", "> <r_exp_dg>" and
    "> <atom.dprop.PartialCharge>". The coordinates place the ligand in the binding pocket, in
    the frame of TYK2_PROTEIN_PDB and in Å (the convention of SDF); the charges are the AM1-BCC
    charges that come with the dataset and are not computed again.

    返回 / Returns:
        {名字: {...}}，每个配体 / {name: {...}}, for each ligand:
          "exp_dg_kcal_mol"  float：实验结合自由能，kcal/mol（数据集的 r_exp_dg）
                             the experimental binding free energy, kcal/mol (r_exp_dg of the
                             dataset)
          "molblock"         str：这个配体完整的 SDF 记录 —— 标题、V2000 的原子块和键块、
                             "M  END"、全部属性块，最后是 "$$$$" 一行。它既能交给
                             rdkit.Chem.MolFromMolBlock（"M  END" 之后的内容被忽略），也是一个
                             只含一个分子的合法 SDF，属性块里的电荷因此跟着分子走
                             the complete SDF record of the ligand: header, the V2000 atom and
                             bond blocks, "M  END", every property block and the closing "$$$$"
                             line. rdkit.Chem.MolFromMolBlock accepts it (it ignores what follows
                             "M  END"), and it is a valid one-molecule SDF, so the charges in
                             the property block travel with the molecule
          "n_atoms"          int：原子数（含氢），取自 counts 行
                             the number of atoms (hydrogens included), from the counts line
          "charges"          list[float]：n_atoms 个部分电荷 (e)，顺序同原子块
                             n_atoms partial charges (e), in the order of the atom block

    抛出 / Raises:
        FileNotFoundError: 文件不在磁盘上。 / The file is not on disk.
        ValueError: SHA-256 不对；或者文件里没有记录；或者某条记录不是 V2000、缺少上面三个属性
            之一、名字和标题行不一样、电荷的个数不等于原子数、名字重复。
            A wrong SHA-256; or a file without any record; or a record that is not V2000, lacks
            one of the three properties, has a name that differs from its title line, has a
            number of charges other than its number of atoms, or repeats a name.
    """
    text = read_vendored(_TYK2_LIGANDS_SDF).decode("utf-8")
    ligands: dict[str, dict[str, Any]] = {}
    for number, record in enumerate(_sdf_records(text), start=1):
        lines = record.splitlines()
        # V2000 的 counts 行是记录的第 4 行：前两个 3 位宽的字段是原子数和键数。
        # The counts line of V2000 is line 4 of the record: its first two fields, 3 columns
        # wide each, are the numbers of atoms and bonds.
        _require(
            len(lines) > 4 and lines[3].rstrip().endswith("V2000") and "M  END" in lines,
            "SDF 的第 %d 条记录不是 V2000 的 molfile" % number,
            "record %d of the SDF is not a V2000 molfile" % number,
        )
        n_atoms = int(lines[3][0:3])
        properties = _sdf_properties(lines[lines.index("M  END") + 1 :])
        missing = [
            key
            for key in ("ofe-name", "r_exp_dg", "atom.dprop.PartialCharge")
            if key not in properties
        ]
        _require(
            not missing,
            "SDF 的第 %d 条记录缺少属性 %s" % (number, missing),
            "record %d of the SDF lacks the properties %s" % (number, missing),
        )
        name = properties["ofe-name"]
        charges = [float(value) for value in properties["atom.dprop.PartialCharge"].split()]
        _require(
            name == lines[0].strip() and name not in ligands and len(charges) == n_atoms,
            "SDF 的第 %d 条记录不自洽：名字 %r，标题 %r，%d 个原子，%d 个电荷"
            % (number, name, lines[0].strip(), n_atoms, len(charges)),
            "record %d of the SDF is inconsistent: name %r, title %r, %d atoms, %d charges"
            % (number, name, lines[0].strip(), n_atoms, len(charges)),
        )
        ligands[name] = {
            "exp_dg_kcal_mol": float(properties["r_exp_dg"]),
            "molblock": record,
            "n_atoms": n_atoms,
            "charges": charges,
        }
    _require(bool(ligands), "SDF 里一条记录也没有", "the SDF holds no record at all")
    return ligands
