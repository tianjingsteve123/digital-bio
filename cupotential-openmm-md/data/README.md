# data/ —— 随项目分发的真实体系 / the real systems vendored with the project

三个 demo 用的药物研发体系都在这里：JACS / FEP+ 基准集（Wang et al., JACS 2015）的八个蛋白、一个 10 万
原子的水盒子、冻结的 TYK2 相对结合自由能体系，以及 TYK2 的蛋白和 16 个配体。这些文件都是从别处原样取来
的，本项目没有改动其中任何一个的内容。出处、许可证和每个文件的 SHA-256 写在
[PROVENANCE.md](PROVENANCE.md) 里。读这些文件的代码只有一处：[`cupo_targets.py`](../cupo_targets.py)。

The drug-discovery systems of the three demos live here: the eight proteins of the JACS / FEP+ benchmark set
(Wang et al., JACS 2015), a 100k-atom water box, the frozen TYK2 relative-binding FEP system, and the TYK2
protein with its 16 ligands. Every file was taken over unchanged from elsewhere; this project changed the
content of none of them. Sources, licences and the SHA-256 of every file are in
[PROVENANCE.md](PROVENANCE.md). One place of the code reads these files:
[`cupo_targets.py`](../cupo_targets.py).

## 1. 目录 / Folders

| 目录 / folder | 内容 / what it holds | 取自 / taken from |
|---|---|---|
| `jacs_set/` | 八个蛋白，每个一个已溶剂化的体系（水、Na+、Cl-、立方盒）/ the eight proteins, one solvated system each (water, Na+, Cl-, cubic box) | NVIDIA cuPotential v0.3.5，`data/<name>/` |
| `water_100k/` | 100,002 个原子的纯水盒子 / a box of pure water, 100,002 atoms | NVIDIA cuPotential v0.3.5，`data/water_100k/` |
| `tyk2_rbfe/` | 冻结的 TYK2 FEP 体系：TYK2 激酶 + 杂化配体 ejm_31 → ejm_42（复合物一支）/ the frozen TYK2 FEP system: TYK2 kinase + the hybrid ligand ejm_31 → ejm_42 (complex leg) | NVIDIA cuPotential v0.3.5，`data/tyk2_alchemical/`（其中的 `rbfe` / its `rbfe` case） |
| `tyk2_openfe_benchmarks/` | TYK2 的蛋白、16 个配体（坐标、AM1-BCC 电荷、实验结合自由能）/ the TYK2 protein and 16 ligands (coordinates, AM1-BCC charges, experimental binding free energies) | OpenFreeEnergy/openfe-benchmarks，`jacs_set/tyk2/` |

## 2. 文件 / Files

字节数：二进制文件是文件本身的大小；文本文件按 LF 行尾计（见 [PROVENANCE.md](PROVENANCE.md) 第 5 节）。
"读它的函数"一栏为空的文件是文档，代码不读它们。

Byte counts: the size of the file itself for binary files; for text files the size with LF line endings (see
section 5 of [PROVENANCE.md](PROVENANCE.md)). Files with an empty "read by" entry are documents the code does
not read.

| 文件 / file | 字节 / bytes | 是什么 / what it is | 读它的函数 / read by |
|---|---:|---|---|
| `README.md` | | 本文件 / this file | |
| `PROVENANCE.md` | | 出处、许可证、SHA-256、没有改动什么 / sources, licences, SHA-256, what was not changed | |
| `LICENSE-apache.cuPotential.txt` | 11,432 | Apache-2.0 全文，cuPotential 仓库里的 `LICENSE-apache.txt` / the Apache-2.0 text, `LICENSE-apache.txt` of the cuPotential repository | |
| `jacs_set/PROVENANCE.upstream.md` | 4,361 | 上游对 `data/` 下各数据集来历的说明（原名 `data/PROVENANCE.md`）/ upstream's account of where its datasets come from (originally `data/PROVENANCE.md`) | |
| `jacs_set/<name>/solvated.pdb.gz` | 见第 3 节 / see section 3 | gzip 压缩的 PDB：拓扑、坐标、周期盒（`CRYST1`）；`<name>` 是八个靶点之一 / a gzip-compressed PDB: topology, coordinates, periodic box (`CRYST1`); `<name>` is one of the eight targets | `build_system` |
| `water_100k/solvated.pdb.gz` | 1,422,671 | 同样的格式，只有水 / the same format, water only | `build_system` |
| `tyk2_rbfe/system.xml.gz` | 1,184,464 | gzip 压缩的 OpenMM System XML（原版力，没有恒压器）/ a gzip-compressed OpenMM System XML (stock forces, no barostat) | `load_tyk2_rbfe` |
| `tyk2_rbfe/positions.npz` | 1,565,301 | numpy 存档：`positions_nm`、`box_vectors_nm`、`velocities_nm_per_ps` / a numpy archive with these three arrays | `load_tyk2_rbfe` |
| `tyk2_rbfe/manifest.upstream.json` | 18,155 | 上游的清单（原名 `manifest.json`）：原子数、力的清单、整组 lambda、炼金原子和哑原子的下标、文件校验值、生成设置。`load_tyk2_rbfe` 读 `systems.rbfe` 和 `provenance` / upstream's manifest (originally `manifest.json`): atom count, list of forces, the lambda vector, indices of alchemical and dummy atoms, checksums, generation settings. `load_tyk2_rbfe` reads `systems.rbfe` and `provenance` | `load_tyk2_rbfe` |
| `tyk2_rbfe/expressions.json` | 1,616 | 体系里 CustomNonbondedForce 的能量表达式和参数名，不用解压 XML 就能看 / the energy expression and parameter names of the CustomNonbondedForce, readable without decompressing the XML | |
| `tyk2_rbfe/preparation.json` | 1,063 | 上游准备这个状态时的记录：种子、各阶段的能量和最大的力 / upstream's record of preparing this state: seed, energy and largest force at each stage | |
| `tyk2_rbfe/README.upstream.md` | 9,461 | 上游对冻结体系的说明（原名 `README.md`）/ upstream's description of the frozen systems (originally `README.md`) | |
| `tyk2_rbfe/PROVENANCE.upstream.md` | 10,787 | 上游对冻结体系来历的说明（原名 `PROVENANCE.md`），原子映射就写在里面 / upstream's provenance of the frozen systems (originally `PROVENANCE.md`); it states the atom map | |
| `tyk2_openfe_benchmarks/protein.pdb` | 543,345 | TYK2 蛋白，4,670 个原子，残基 ACE 889 到 NME 1178，已加氢、已封端（文件头注明由 Maestro 写出）/ the TYK2 protein, 4,670 atoms, residues ACE 889 to NME 1178, with hydrogens and caps (its header says it was written by Maestro) | 路径 / path: `TYK2_PROTEIN_PDB` |
| `tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf` | 67,361 | 16 个配体的 SDF（V2000）：在蛋白口袋里的坐标 (Å)、`ofe-name`、`r_exp_dg`、`atom.dprop.PartialCharge` / the SDF (V2000) of the 16 ligands: coordinates in the binding pocket (Å), `ofe-name`, `r_exp_dg`, `atom.dprop.PartialCharge` | `tyk2_ligands` |
| `tyk2_openfe_benchmarks/PREPARATION_DETAILS.md` | 288 | 数据集对蛋白文件的说明（封端基团的改名和补键）/ the dataset's note on the protein file (renamed caps, added bonds) | |
| `tyk2_openfe_benchmarks/LICENSE.openfe-benchmarks` | 1,069 | openfe-benchmarks 的 MIT 许可证（原名 `LICENSE`）/ the MIT licence of openfe-benchmarks (originally `LICENSE`) | |

## 3. 九个体系 / The nine systems

下表的每个数都是 2026-11-26 在本机用 `cupo_targets.build_system` 把体系建出来之后数的（只用 CPU）；盒子
边长取自文件的 `CRYST1` 记录。"蛋白原子"包括封端基团 ACE / NME。

Every number of the table was counted on this machine on 2026-11-26 after building the system with
`cupo_targets.build_system` (CPU only); the box edge is that of the `CRYST1` record of the file. "Protein
atoms" include the caps ACE / NME.

| 名字 / name | 靶点 / target | 原子 / atoms | 蛋白原子 / protein atoms | 水分子 / water molecules | Na+ | Cl- | 立方盒边长 / cubic box edge (nm) | 文件字节 / file bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mcl1` | MCL1 | 20,303 | 2,428 | 5,946 | 16 | 21 | 5.8521 | 329,303 |
| `thrombin` | Thrombin | 38,106 | 4,784 | 11,086 | 31 | 33 | 7.2153 | 622,588 |
| `tyk2` | TYK2 | 48,940 | 4,670 | 14,729 | 43 | 40 | 7.8569 | 802,228 |
| `ptp1b` | PTP1B | 50,415 | 4,820 | 15,169 | 47 | 41 | 7.9434 | 826,559 |
| `jnk1` | JNK1 | 61,471 | 5,993 | 18,459 | 50 | 51 | 8.4690 | 1,009,903 |
| `p38` | p38 | 64,242 | 5,651 | 19,493 | 60 | 52 | 8.5988 | 1,055,701 |
| `bace` | BACE | 69,983 | 6,044 | 21,271 | 68 | 58 | 8.8546 | 1,151,585 |
| `cdk2` | CDK2 | 96,009 | 9,028 | 28,941 | 79 | 79 | 9.8359 | 1,587,008 |
| `water_100k` | 纯水 / water only | 100,002 | 0 | 33,334 | 0 | 0 | 10.0364 | 1,422,671 |

同一次检查的结果，九个体系都一样：净电荷为 0（到 1e-4 e）；`cc.on_blockers(system, "npt")` 是空列表（盒子够大、PME、
Ewald 容差正好 5e-4、PME 网格没有手动指定）；`cc.ccma_constraints(system)` 是 0（约束只有刚性水和"星形"
两种，nv 积分器都能解）。`build_system` 用时约 0.6 s（`mcl1`）到约 2.5 s（`cdk2`）。这些只说明体系通过了
本项目在创建 Context 之前做的检查（`cc.on_blockers`、`cc.ccma_constraints`，都只用 CPU）；它们在 GPU 上的速度是
demo2 测的，不在这里。

The same check gave, for all nine systems alike: a net charge of 0 (to 1e-4 e); an empty `cc.on_blockers(system, "npt")`
(a box that is large enough, PME, an Ewald tolerance of exactly 5e-4, no pinned PME mesh); and
`cc.ccma_constraints(system)` equal to 0 (only the two kinds of constraints the nv integrator solves: rigid
water and "stars"). `build_system` takes about 0.6 s (`mcl1`) to about 2.5 s (`cdk2`). All this shows only
that the systems pass the checks this project makes before a Context is created (`cc.on_blockers`,
`cc.ccma_constraints`, both CPU only); their speed on the GPU is what demo2 measures, not this folder.

## 4. TYK2 的 FEP 输入 / The TYK2 FEP inputs

**冻结的体系（`tyk2_rbfe/`）。** 34,082 个原子、31,651 条约束，菱形十二面体盒子（OpenMM 的约化形式，三个
盒矢量是 (8.0382, 0, 0)、(0, 8.0382, 0)、(4.0191, 4.0191, 5.6839) nm；三组对面之间的距离是 6.563、6.563、
5.684 nm）。按上游的说明：Amber14 蛋白 + TIP3P 水 + OpenFF Sage 2.2.1 配体，数据集自带的 AM1-BCC 电荷，
氢质量 3 amu，PME 截断 0.9 nm，LJ 在 0.8 到 0.9 nm 之间 switching；由 OpenFE 的 HybridTopologyFactory 生成，
在 300 K 下准备（最小化，5 ps + 20 ps）。炼金原子是 4670..4701 和 34078..34081（36 个），其中 4700 只属于
ejm_31，34078..34081 只属于 ejm_42（共 5 个哑原子）。4670..4701 就是 ejm_31 的 32 个原子，顺序和 SDF 里
相同；`load_tyk2_rbfe` 把两个配体每个原子在体系里的下标放在 `metadata` 里。

**The frozen system (`tyk2_rbfe/`).** 34,082 atoms and 31,651 constraints in a rhombic dodecahedron (OpenMM's
reduced form; the box vectors are (8.0382, 0, 0), (0, 8.0382, 0) and (4.0191, 4.0191, 5.6839) nm, and the three
pairs of opposite faces are 6.563, 6.563 and 5.684 nm apart). According to upstream: Amber14 protein + TIP3P
water + OpenFF Sage 2.2.1 ligand, the AM1-BCC charges of the dataset, hydrogen mass 3 amu, PME with a 0.9 nm
cutoff and an LJ switch from 0.8 to 0.9 nm; generated with OpenFE's HybridTopologyFactory and prepared at 300 K
(minimisation, 5 ps + 20 ps). The alchemical atoms are 4670..4701 and 34078..34081 (36), of which 4700 exists
in ejm_31 only and 34078..34081 in ejm_42 only (5 dummy atoms in all). Atoms 4670..4701 are the 32 atoms of
ejm_31 in the order of the SDF; `load_tyk2_rbfe` puts the index in the system of every atom of both ligands
into `metadata`.

**16 个配体（`tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf`）。** 文件里的顺序，括号里是原子数（含
氢）和实验结合自由能（`r_exp_dg`，kcal/mol）：

**The 16 ligands (`tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf`).** In the order of the file, with
the number of atoms (hydrogens included) and the experimental binding free energy (`r_exp_dg`, kcal/mol):

| 配体 / ligand | 原子 / atoms | 实验 ΔG / experimental ΔG | | 配体 / ligand | 原子 / atoms | 实验 ΔG / experimental ΔG |
|---|---:|---:|---|---|---:|---:|
| `jmc_23` | 36 | -11.70 | | `ejm_42` | 35 | -9.78 |
| `ejm_47` | 39 | -9.70 | | `ejm_55` | 33 | -9.21 |
| `ejm_49` | 39 | -7.75 | | `ejm_48` | 42 | -9.00 |
| `ejm_31` | 32 | -9.54 | | `ejm_54` | 37 | -10.53 |
| `ejm_45` | 39 | -9.56 | | `jmc_28` | 39 | -10.98 |
| `ejm_44` | 41 | -7.42 | | `jmc_27` | 36 | -11.28 |
| `ejm_43` | 38 | -8.26 | | `jmc_30` | 37 | -10.94 |
| `ejm_50` | 33 | -8.98 | | `ejm_46` | 36 | -11.31 |

**本项目算的那条边：ejm_31 → ejm_42。** 用 RDKit 从两条记录读出的 SMILES 是
`CC(=O)Nc1cc(NC(=O)c2c(Cl)cccc2Cl)ccn1` 和 `CCC(=O)Nc1cc(NC(=O)c2c(Cl)cccc2Cl)ccn1`：乙酰胺变成丙酰胺，
也就是一个氢换成一个甲基。实验的相对结合自由能是 -9.78 - (-9.54) = -0.24 kcal/mol。原子映射（配体内部的
下标，从 0 开始）是 0..29 → 0..29 和 31 → 30；ejm_31 的 30 号原子（那个氢）和 ejm_42 的 31..34 号原子
（那个甲基）没有对应。它在代码里是 `cupo_targets.TYK2_EDGE_MAPPING`。

**The edge this project computes: ejm_31 → ejm_42.** The SMILES RDKit reads from the two records are
`CC(=O)Nc1cc(NC(=O)c2c(Cl)cccc2Cl)ccn1` and `CCC(=O)Nc1cc(NC(=O)c2c(Cl)cccc2Cl)ccn1`: an acetamide becomes a
propanamide, i.e. one hydrogen is replaced by a methyl group. The experimental relative binding free energy is
-9.78 - (-9.54) = -0.24 kcal/mol. The atom map (indices local to the ligand, 0-based) is 0..29 → 0..29 and
31 → 30; atom 30 of ejm_31 (that hydrogen) and atoms 31..34 of ejm_42 (that methyl group) have no partner. In
the code it is `cupo_targets.TYK2_EDGE_MAPPING`.

## 5. 代码怎么用这些文件 / How the code uses these files

| `cupo_targets` 里的名字 / name in `cupo_targets` | 读什么 / reads | 给出什么 / gives | 用在哪里 / used for |
|---|---|---|---|
| `available_targets()`、`JACS_TARGETS` | 不读文件 / no file | 九个名字，按原子数排列 / the nine names, by atom count | demo1 的 `--system`、demo2 的 `--systems` |
| `build_system(name)` | `jacs_set/<name>/solvated.pdb.gz` 或 / or `water_100k/solvated.pdb.gz` | `cc.Built`：拓扑、坐标、Amber14 + TIP3P 的 System / topology, positions, a System with Amber14 + TIP3P | demo1、demo2 的普通 MD / the plain MD of demo1 and demo2 |
| `system_group(name)` | 不读文件 / no file | `"JACS / FEP+ benchmark set"` 或 / or `"reference"` | 结果文件里的 `group` / `group` in a result file |
| `load_tyk2_rbfe()` | `tyk2_rbfe/` 下的 `manifest.upstream.json`、`system.xml.gz`、`positions.npz` | System 的 XML、坐标、速度、盒子、炼金原子和哑原子的下标 / the XML of the System, positions, velocities, box, indices of alchemical and dummy atoms | demo3 的复合物一支 / the complex leg of demo3 |
| `tyk2_ligands()` | `ligands_antechamber_am1bcc.sdf` | 每个配体的 SDF 记录、电荷、实验值 / SDF record, charges and experimental value of each ligand | demo3 的溶剂一支、和实验的对比 / the solvent leg of demo3, the comparison with experiment |
| `TYK2_EDGE`、`TYK2_EDGE_MAPPING` | 不读文件 / no file | 这条边和它的原子映射 / the edge and its atom map | demo3 |
| `TYK2_PROTEIN_PDB` | 不读文件 / no file | `protein.pdb` 的路径 / the path of `protein.pdb` | 配体所在的坐标系 / the frame the ligands are in |

```python
import cupo_targets as ct

ct.available_targets()              # ['mcl1', 'thrombin', 'tyk2', ..., 'cdk2', 'water_100k']
built = ct.build_system("tyk2")     # cc.Built, 48,940 atoms
fixture = ct.load_tyk2_rbfe()       # {'system_xml': ..., 'positions_nm': ..., 'n_atoms': 34082, ...}
ligands = ct.tyk2_ligands()         # {'jmc_23': {...}, ..., 'ejm_31': {...}, 'ejm_42': {...}, ...}
```

读文件之前，`cupo_targets` 先核对它的 SHA-256；`build_system` 还核对原子数，`load_tyk2_rbfe` 核对清单和
System 是否一致。任何一项不过就报错，不会换成别的数据。

Before a file is read, `cupo_targets` verifies its SHA-256; `build_system` also checks the atom count, and
`load_tyk2_rbfe` checks that manifest and System agree. Any failed check is an error; no other data is
substituted.

## 6. 要知道的几件事 / Things to know

- **水模型。** 上游说明这些体系是用 TIP3P-FB 水溶剂化并平衡的；文件里 O-H 的平均距离是 0.1012 nm（`mcl1`
  的前 2000 个水分子）。本项目和上游的示例 `plugins/openmm/samples/solvated_systems/sample.py` 一样，用
  `amber14-all.xml` + `amber14/tip3p.xml` 给它们赋参数，TIP3P 的 O-H 约束长度是 0.09572 nm。所以
  `build_system` 给出的坐标并不满足它给出的 System 的约束，要先经过 `cc.prepare_start`（在原版 OpenMM 上
  最小化、预平衡），两条路径都从那之后的状态出发。在 OpenMM 的 CPU 平台上拿 `mcl1` 试过这条路（最小化
  30 次迭代，再跑 50 步）：势能是有限值，之后 O-H 距离是 0.09572 nm。
  **The water model.** Upstream states that these systems were solvated and equilibrated with TIP3P-FB water;
  the O-H distance in the files averages 0.1012 nm (the first 2000 water molecules of `mcl1`). Like upstream's
  sample `plugins/openmm/samples/solvated_systems/sample.py`, this project parameterises them with
  `amber14-all.xml` + `amber14/tip3p.xml`, and the O-H constraint length of TIP3P is 0.09572 nm. The positions
  `build_system` returns therefore do not satisfy the constraints of the System it returns; they go through
  `cc.prepare_start` first (minimisation and equilibration on stock OpenMM), and both arms start from the state
  after that. That route was tried with `mcl1` on OpenMM's CPU platform (30 minimiser iterations, then 50
  steps): the potential energy is finite, and the O-H distance is 0.09572 nm afterwards.
- **冻结的体系是一个窗口，不是端点。** XML 里 `lambda_*` 的默认值是上游准备这个状态时用的窗口（OpenFE 的
  `namd` 方案，主 lambda 0.5：空间位阻 insert 0.75 / delete 0.25，独有原子的电荷关闭，其余 0.5）。采样时每个
  窗口要自己设置一整组 lambda。XML 里没有恒压器，有一个每 100 步一次的 CMMotionRemover。
  **The frozen system is one window, not an end state.** The defaults of `lambda_*` in the XML are those of the
  window upstream prepared the state in (OpenFE's `namd` schedule at master lambda 0.5: sterics insert 0.75 /
  delete 0.25, the charges of the unique atoms off, everything else 0.5). A sampler has to set a full lambda
  vector for each of its windows. The XML holds no barostat and one CMMotionRemover acting every 100 steps.
- **上游文档里的一个数和文件不一样。** `jacs_set/PROVENANCE.upstream.md` 说 `water_100k` 是"35,546 个
  TIP3P-FB 水分子"；文件里是 33,334 个水分子，也就是 100,002 个原子。本项目用的是文件里的数。
  **One number in upstream's document differs from the file.** `jacs_set/PROVENANCE.upstream.md` describes
  `water_100k` as "35,546 TIP3P-FB waters"; the file holds 33,334 water molecules, i.e. 100,002 atoms. This
  project goes by the file.
- **不要编辑这些文件。** 改动任何一个字节，`cupo_targets` 都会以 SHA-256 不符拒绝它。要换数据，就换文件，
  同时更新 `cupo_targets.VENDORED_SHA256` 和 [PROVENANCE.md](PROVENANCE.md)。
  **Do not edit these files.** With a single byte changed, `cupo_targets` refuses the file because its SHA-256
  no longer matches. To change the data, replace the file and update both `cupo_targets.VENDORED_SHA256` and
  [PROVENANCE.md](PROVENANCE.md).
- **没有随项目分发的。** 上游 `data/` 下的其他数据集（十二面体、八面体和 TIP4P-Ew 的变体，`water_10k`，
  冻结体系的 `abfe`）以及数据集的网络文件 `industry_benchmarks_network.json` 都没有取。`dhfr` 和 `apoa1`
  来自本机的 OpenMM 安装（`cc.build_named`）。
  **Not vendored.** The other datasets under upstream's `data/` (the dodecahedral, octahedral and TIP4P-Ew
  variants, `water_10k`, the `abfe` case of the frozen systems) and the dataset's network file
  `industry_benchmarks_network.json` were not taken. `dhfr` and `apoa1` come from the local OpenMM installation
  (`cc.build_named`).

## 7. 怎么核对 / How to verify

```bash
bash in_env.sh python -m pytest tests/test_cupo_targets.py -q
```

只用 CPU，本机五次运行用时 22 到 31 s：核对每个文件的 SHA-256（包括 [PROVENANCE.md](PROVENANCE.md) 里列的值），把九个体系都建
一遍，检查冻结体系、16 个配体和原子映射彼此一致。

CPU only, 22 to 31 s in five runs on this machine: it verifies the SHA-256 of every file (the values listed in
[PROVENANCE.md](PROVENANCE.md) included), builds all nine systems and checks that the frozen system, the 16
ligands and the atom map agree with one another.
