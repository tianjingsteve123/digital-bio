#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
demo3_fep_on_off.py -- 蛋白-配体相对结合自由能（TYK2：ejm_31 -> ejm_42），比较 cuPotential ON 与 OFF
                       Protein-ligand relative binding free energy (TYK2: ejm_31 -> ejm_42) with
                       cuPotential ON versus OFF
==================================================================================================

[中文]
回答的问题：demo2 量的是普通 MD 用上 cuPotential 之后的吞吐。那药物发现里真正要算的东西 —— 一对配体对
同一个蛋白的相对结合自由能（FEP）—— 呢？算出的自由能还一样吗？从启动到拿到结果，一共要等多久？

体系：TYK2 激酶上的 ejm_31 -> ejm_42（乙酰胺换成丙酰胺：一个氢换成一个甲基），FEP+ / JACS 基准集里的一条边。
相对结合自由能由一个热力学循环的两"支"（leg）得到：ddG_bind = dG(complex) - dG(solvent)。
  * complex（蛋白-配体）：随 cuPotential v0.3.5 的源码发布的冻结体系 data/tyk2_rbfe/，34,082 个原子，菱形
    十二面体盒子，Amber14 + TIP3P + OpenFF Sage 2.2.1，数据集的 AM1-BCC 电荷，氢质量 3 amu，PME 截断 0.9 nm、
    LJ 在 0.8 到 0.9 nm 之间 switching。本脚本不重新搭建它，只给它配上 OpenFE 的默认 lambda 日程
    （build_tyk2_complex_leg）。
  * solvent（溶剂）：用 OpenFE 的 RelativeHybridTopologyProtocol 把同一份数据集（openfe-benchmarks 的 TYK2）里的
    两个配体搭进水盒子：坐标、AM1-BCC 电荷、原子映射都用数据集给的，不重新计算；非键约定（LJ switching、长程
    修正）、盐浓度照冻结体系来；盒子是立方的（build_tyk2_solvent_leg）。本机在 CPU 上搭出来的是 3,666 个原子
    （两个配体的杂化拓扑 36 个原子，1,208 个水，3 个 Na+，3 个 Cl-），盒子边长 3.4 nm，映射了 31 个原子；
    System 里配体的电荷和数据集的相差 0。
两支都用 OpenFE 的默认设置：298.15 K、1 bar、4 fs、11 个 lambda 窗口。
另有一条小的边留着做流程检查：--edge benzene_toluene（苯 -> 甲苯，只有溶剂一支，3,739 个原子）。

做法见下面的流程图。几点说明：
  * 为什么自己写采样循环，而不用 OpenFE 的副本交换采样器：公平的 ON/OFF 对比要求两路用同一套采样代码，而
    OpenFE 的采样器（openmmtools）没有选用插件的力或积分器的设置。所以这里是"独立窗口 + MBAR"，OpenFE 的协议
    本身也提供这种方式（sampler_method="independent"）。--openfe-protocol 是实验性的补充，只对 OpenFE 搭的
    那一支有效：OFF 是原样的 OpenFE；ON 在 System 交给采样器之前换成融合力。
  * 为什么每个窗口的起点在原版 OpenMM 上平衡：两路必须从同一个起点出发；刚搭好的体系里力可能很大，不适合
    直接交给插件（原因见 cc.prepare_start）。冻结体系已经准备好了，所以从它的坐标、速度、盒子接着平衡，不再
    最小化（continue_prepared_start）。
  * 为什么默认每一路在每一支里只建一个 Context（--contexts shared）：每个 Context 在第一个计时样本之前都有
    一笔一次性的开销（建 Context、第一次使用、第一遍能量重算），shared 只付一次；而 lambda 是活的全局参数，
    同一个 Context 换上另一个窗口的参数、坐标、速度、盒子就是那个窗口。--contexts per-window 保留上一版
    "每个窗口新建一个 Context"的做法。两种做法下的平衡点都由 report() 给出（time_to_solution）。
  * 为什么每个窗口之后都存盘：插件是原生代码，原生代码里的错误可以直接结束进程而不抛 Python 异常；
    存盘之后最多只丢正在跑的那一个窗口。
  * 中断之后怎么办：用同样的选项再运行一次。磁盘上某一支的 JSON 停在采样阶段、并且和这一次是同一个计算（哪条边、
    哪一支、Context 的用法、体系、窗口、长度、种子、代码都相同，见 resume_plan）时，已经采完的 (引擎, 窗口) 直接
    读回，不再重采。被打断的那次运行已经完成的那一支也不重算：运行期间输出目录里有一个标记文件
    （demo3_fep.running），同一条命令凭它认出自己是那次运行的延续（continues_interrupted_run）。一次正常结束的
    运行不留标记，再运行同一条命令就是一次全新的测量。
  * 最后的数该怎么读：这是一条边、每个窗口默认只采样 100 ps 的短计算。它是 ON 对 OFF 的比较，以及对实验值
    （ddG_bind = -0.24 kcal/mol）的合理性检查，不是收敛的预测。

每个量记在哪里。本文件不写任何测量结果：cuPotential 是预发布软件，按它的许可（upstream/LICENSE-cupo.txt
第 2.12 条），未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。你自己的运行
把每个量写进输出目录里那一支的结果 JSON（demo3_fep_<leg>.json；全部的键见 run_leg 的文档字符串）：
  * 一致性检查（ON 对 OFF 的能量、全体原子的力、配体原子的力，每个 lambda 状态一行，连同所用的判据
    HAMILTONIAN_LIMITS 和结论）："hamiltonian_check"。
  * 每个窗口的动力学和能量重算用时、启动的各段（SETUP_PARTS）、热身、插件的计数器（其中有
    wholeStepGraphReplayCount）、GPU 读数、是否受干扰：engines.<off|on>.windows 的各条记录。
  * 每一路的合计和一个 Context 的一次性开销（ONE_OFF_PARTS，第一次使用是单独的一项）：engines.<off|on>
    （键见 _arm_summary）。
  * 两路的对比（各项的比、到拿到结果的时间、两种 Context 用法下的平衡点）："comparison"
    （build_comparison、time_to_solution）。
  * 自由能和它的收敛性：engines.<off|on> 里的 MBAR 结果；两支合成的 ddG_bind 在 demo3_fep_binding.json 里。
这些量在你的 GPU 上是多少，由你自己的结果来说。
  整个脚本的总用时由这几部分组成（默认 11 个窗口 x 100 ps，--contexts shared；每一支各有一份）：每一路
  一次 Context 的一次性开销；两路的热身，合计 2 x 11 x 10 s（由 --thermal-warmup-s 这个设置定下，不是
  测出来的）；各窗口的动力学和能量重算；一致性检查另外要建两个 ON Context。加起来在你的 GPU 上是多久，
  由你自己的运行来说：采样这一步的墙钟时间按每一路记在每一支的结果 JSON 里（engines.<off|on> 里以
  wall_ 开头的各键，见 _arm_summary）。
  GPU 与别的任务共用时计时不可信，所以每个窗口采样前后都检查 GPU，受干扰的窗口作废重采；等待有全程预算
  （--max-total-wait-s），预算用完后不再重采、只做标记。两路的对比（JSON 的 "comparison"）只用两路都干净、
  数值有限的窗口。

[English]
The question: demo2 measures what cuPotential does to the throughput of plain MD. What about the
thing drug discovery really computes - the relative binding free energy of two ligands to one
protein (FEP)? Is the free energy still the same, and how long does one wait from start to result?

System: ejm_31 -> ejm_42 on the TYK2 kinase (an acetamide becomes a propanamide: one hydrogen is
replaced by a methyl group), an edge of the FEP+ / JACS benchmark set. The relative binding free
energy comes from the two "legs" of a thermodynamic cycle: ddG_bind = dG(complex) - dG(solvent).
  * complex (protein-ligand): the frozen system data/tyk2_rbfe/ that ships with the cuPotential
    v0.3.5 source, 34,082 atoms in a rhombic dodecahedron, Amber14 + TIP3P + OpenFF Sage 2.2.1,
    the AM1-BCC charges of the dataset, hydrogen mass 3 amu, PME with a 0.9 nm cutoff and an LJ
    switch from 0.8 to 0.9 nm. This script does not rebuild it; it adds OpenFE's default lambda
    schedule (build_tyk2_complex_leg).
  * solvent: OpenFE's RelativeHybridTopologyProtocol sets the two ligands of the same dataset
    (TYK2 of openfe-benchmarks) up in a water box: coordinates, AM1-BCC charges and atom map are
    those of the dataset and nothing is computed anew; the nonbonded conventions (LJ switch,
    long-range correction) and the salt concentration follow the frozen system; the box is a cube
    (build_tyk2_solvent_leg). Built on the CPU of this machine it has 3,666 atoms (36 in the
    hybrid topology of the two ligands, 1,208 waters, 3 Na+, 3 Cl-), a box edge of 3.4 nm and 31
    mapped atoms; the ligand charges inside the System differ from the dataset's by 0.
Both legs use OpenFE's defaults: 298.15 K, 1 bar, 4 fs, 11 lambda windows.
A small edge is kept for checks of the control flow: --edge benzene_toluene (benzene -> toluene,
a solvent leg only, 3,739 atoms).

The method is the flow diagram below. Some remarks:
  * Why there is a sampling loop of its own instead of OpenFE's replica-exchange sampler: a fair
    ON/OFF comparison needs one sampling code for both arms, and OpenFE's sampler (openmmtools)
    has no setting that selects the plugin's force or integrator. Hence independent windows +
    MBAR, a mode the OpenFE protocol offers itself (sampler_method="independent").
    --openfe-protocol is an experimental extra and applies to a leg OpenFE built only: OFF is
    OpenFE as it is; ON swaps in the fused force just before the System reaches the sampler.
  * Why the start of every window is equilibrated on stock OpenMM: both arms have to start from
    one and the same state, and a freshly built system can hold forces too large to hand to the
    plugin (cc.prepare_start explains why). The frozen system is prepared already, so its
    equilibration carries on from its positions, velocities and box without another minimisation
    (continue_prepared_start).
  * Why, by default, an arm builds ONE Context per leg (--contexts shared): every Context has a
    one-off cost before its first timed sample (creating it, its first use, its first energy
    sweep), and shared pays it once; lambda is a live global parameter, so the same Context given
    the parameters, positions, velocities and box of another window IS that window.
    --contexts per-window keeps the way of the previous version, a new Context for every window.
    report() gives the break-even length for both ways (time_to_solution).
  * Why progress is saved after every window: the plugin is native code, and a fault in native
    code can end the process without raising a Python exception; with the saving at most the
    window in flight is lost.
  * What to do after an interruption: run the same command again. When the JSON of a leg on disk
    stopped in the sampling stage and belongs to the very same calculation (edge, leg, the way
    Contexts are used, system, windows, lengths, seed and code all equal, see resume_plan), the
    finished (engine, window) pairs are read back and not sampled again. A leg the interrupted
    run had finished is not computed again either: while a run lasts the output directory holds a
    marker file (demo3_fep.running), by which the same command recognises itself as the
    continuation of that run (continues_interrupted_run). A run that ended normally leaves no
    marker, and the same command again is a measurement of its own.
  * How to read the final number: one edge with, by default, only 100 ps sampled per window. It
    is a comparison of ON with OFF and a plausibility check against experiment
    (ddG_bind = -0.24 kcal/mol), not a converged prediction.

Where each quantity is recorded. This file states no result of a measurement: cuPotential is
pre-release software, and under its licence (upstream/LICENSE-cupo.txt, section 2.12) its
performance, benchmark, accuracy or functionality data must not be distributed or disclosed to
third parties without NVIDIA's prior written permission. Your own run writes every quantity into
the result JSON of the leg in the output directory (demo3_fep_<leg>.json; the docstring of
run_leg lists all keys):
  * the Hamiltonian check (energy, forces on all atoms and forces on the ligand atoms of ON
    against OFF, one row per lambda state, with the limits applied, HAMILTONIAN_LIMITS, and the
    verdict): "hamiltonian_check";
  * per window, the time of the dynamics and of the energy sweeps, the parts of the set-up
    (SETUP_PARTS), the thermal warm-up, the plugin's counters (wholeStepGraphReplayCount among
    them), the GPU readings and whether the window was disturbed: the records of
    engines.<off|on>.windows;
  * per arm, the totals and the one-off cost of a Context (ONE_OFF_PARTS, the first use as an
    item of its own): engines.<off|on> (keys in _arm_summary);
  * the comparison of the two arms (the ratios, the time to solution, the break-even of both
    ways of using Contexts): "comparison" (build_comparison, time_to_solution);
  * the free energy and its convergence: the MBAR result in engines.<off|on>; ddG_bind of the
    two legs together is in demo3_fep_binding.json.
What these quantities are on your GPU is for your own results to say.
  The duration of the whole script is made up of (the default 11 windows x 100 ps, --contexts
  shared; once for every leg): one one-off cost of a Context per arm; the thermal warm-up of both
  arms, 2 x 11 x 10 s (fixed by the setting --thermal-warmup-s, not a measurement); the dynamics
  and the energy sweeps of the windows; and the Hamiltonian check, which builds two more ON
  Contexts. What these add up to on your GPU is for your own run to say: the wall times of the
  sampling step are recorded per arm in the result JSON of each leg (the keys of
  engines.<off|on> that begin with wall_, see _arm_summary).
  Timings taken while another job shares the GPU cannot be trusted, so the GPU is checked before
  and after every window and a disturbed window is discarded and sampled again; the waiting has
  a budget for the whole run (--max-total-wait-s), and once it is used up a disturbed window is
  flagged instead of sampled again. The comparison of the two arms ("comparison" of the JSON) is
  built only from windows that are clean and finite in both arms.

流程 / flow（左列是负责这一步的函数；N = 窗口数，默认 11）
            (left column: the function in charge of the step; N = number of windows, 11 by default):

    main()：对 --legs 列出的每一支（先 complex 后 solvent）运行 run_leg()，即下面的 1 到 7
    main(): run_leg(), i.e. steps 1 to 7 below, for every leg --legs lists (complex first)
    ------------------------------------------------------------------------------------------
    1  build_leg()                    complex：读入冻结体系 + OpenFE 的 lambda 日程；solvent：OpenFE 把两个
       |                              配体搭进水盒子。只搭建，不用 GPU
       |                              complex: the frozen system + OpenFE's lambda schedule; solvent:
       v                              OpenFE sets the two ligands up in water. Build only, no GPU
    2  prepare_window_start()  x N    每个窗口在原版 OpenMM 上、在自己的 lambda 状态上平衡；两路共用这个起点
       |                              every window equilibrated on stock OpenMM at its own lambda
       v                              state; the start shared by both arms
    3  hamiltonian_check()            同一组坐标、全部 N 个 lambda 状态：ON 对 OFF 的能量和力
       |                              one set of coordinates, all N lambda states: energy and forces
       |                              of ON against OFF
       v                              （ON 被拒绝或出错 -> 只跑 OFF / ON refused or failed -> OFF only）
    4  run_window()  x N x {off, on}  NPT 采样，两路逐窗口交替。
       |                                shared（默认）：每一路一个 SharedContext。建一次（建 Context ->
       |                                  第一次使用 -> 第一遍能量重算 = 一次性开销），然后每个窗口：
       |                                  换窗口 -> 预热 -> 热身 -> 一遍不计时的能量重算 -> 计时循环
       |                                per-window：每个窗口：建 Context -> 第一次使用 -> 预热 -> 热身 ->
       |                                  第一遍能量重算 -> 计时循环
       |                              计时循环里动力学和能量重算分开计时。每个窗口后存盘；受干扰的窗口重采；
       |                              中断后可以续跑
       |                              NPT sampling, the two arms alternating window by window.
       |                                shared (default): one SharedContext per arm. Built once (Context
       |                                  -> first use -> first energy sweep = the one-off cost), then
       |                                  per window: state switch -> warm-up -> thermal warm-up -> one
       |                                  untimed energy sweep -> the timed loop
       |                                per-window: per window: Context -> first use -> warm-up ->
       |                                  thermal warm-up -> first energy sweep -> the timed loop
       |                              The timed loop times dynamics and energy sweeps apart. Saved
       |                              after every window; a disturbed window is sampled again; an
       v                              interrupted run resumes
    5  cupo_alchemy.mbar_estimate()   每一路：dG、重叠矩阵、自由能剖面、前向 / 反向收敛性
       |                              per arm: dG, overlap matrix, free energy profile, forward /
       v                              reverse convergence
    6  [run_openfe_protocol()]        可选（--openfe-protocol，只对 OpenFE 搭的那一支）：OpenFE 自带的
       |                              副本交换协议，实验性
       |                              optional (--openfe-protocol, a leg OpenFE built only): OpenFE's
       v                              own replica-exchange protocol, experimental
    7  stage = "complete" -> report() -> draw_figure()
                                      先把这一支完整的结果写盘，再算两路对比（JSON 的 "comparison"，其中
                                      time_to_solution 给出实测的总时间和两种 Context 用法下的平衡点）并
                                      打印摘要，最后出图；后两步出错都不会丢掉已经写盘的测量
                                      the complete result of the leg goes to disk first, then the
                                      comparison (JSON "comparison", whose time_to_solution holds the
                                      measured totals and the break-evens of both ways of using
                                      Contexts) with the console summary, the figure last; a failure of
                                      either later step cannot lose the measurement
    ------------------------------------------------------------------------------------------
    8  write_binding()                两支都有自由能时：ddG_bind = dG(complex) - dG(solvent)，两路各一个，
                                      和实验值比较 -> demo3_fep_binding.json -> report_binding() ->
                                      draw_binding_figure()
                                      when both legs have a free energy: ddG_bind = dG(complex) -
                                      dG(solvent) for each arm, compared with experiment ->
                                      demo3_fep_binding.json -> report_binding() ->
                                      draw_binding_figure()

运行 / run（在 WSL 里；in_env.sh 找到并激活 conda 环境 cupotential，不需要事先激活）
           (inside WSL; in_env.sh finds and activates the conda environment cupotential):
    bash in_env.sh python demo3_fep_on_off.py                  默认 / default: TYK2，两支 / both legs,
                                                               11 windows x 100 ps, --contexts shared
                                                               中断之后：同一条命令再运行一次即续跑
                                                               after an interruption: the same
                                                               command again resumes the run
    bash in_env.sh python demo3_fep_on_off.py --legs solvent   只算溶剂那一支（另一支的结果已经在输出
                                                               目录里时，汇总照样写出）/ the solvent
                                                               leg only (the summary is still written
                                                               when the other leg is on disk already)
    bash in_env.sh python demo3_fep_on_off.py --prod-ps 500    每窗口 500 ps / 500 ps per window
    bash in_env.sh python demo3_fep_on_off.py --contexts per-window
                                                               每个窗口新建一个 Context / a new
                                                               Context for every window
    bash in_env.sh python demo3_fep_on_off.py --edge benzene_toluene
                                                               苯 -> 甲苯的小体系 / the small
                                                               benzene -> toluene system
    bash in_env.sh python demo3_fep_on_off.py --wait-quiet-s 0 GPU 上有别的任务时不等待，只做标记
                                                               do not wait while another job uses
                                                               the GPU, only flag the windows
    bash in_env.sh python demo3_fep_on_off.py --quick          极短的流程检查，写到 results_quick/
                                                               a very short check of the control
                                                               flow, written to results_quick/
    python demo3_fep_on_off.py --simulate --quick --edge benzene_toluene
                                                               无 NVIDIA GPU：只检查流程。模拟器不模拟
                                                               TYK2 两支带的表达式尾部修正，所以
                                                               --edge tyk2 在模拟器里只有 OFF 能跑完
                                                               no NVIDIA GPU: control flow only. The
                                                               simulator does not emulate the
                                                               expression tail correction the TYK2
                                                               legs carry, so with --edge tyk2 only
                                                               OFF completes in the simulator
    bash in_env.sh python demo3_fep_on_off.py --help           全部选项 / every option
    bash in_env.sh python -m pytest tests -q                   纯 CPU 的测试 / the tests, CPU only
  从 Windows (PowerShell) / from Windows (PowerShell):
    wsl.exe --cd <本目录 / this folder> -- bash in_env.sh python demo3_fep_on_off.py
  从 Cursor / from Cursor:
    Terminal > Run Task... > "cuPotential: demo3 (OpenFE FEP ON/OFF)"       (.vscode/tasks.json)
    Run and Debug > "cuPotential: demo3_fep_on_off.py (OpenFE FEP ON/OFF, real GPU)"
                                         (.vscode/launch.json；仅 Remote-WSL / Remote-WSL only)

输入 / input:
    --edge tyk2：data/tyk2_rbfe/（冻结的蛋白-配体体系）和 data/tyk2_openfe_benchmarks/（配体的 SDF、蛋白的
    PDB），都由 cupo_targets.py 读入并核对 SHA-256。--edge benzene_toluene 没有输入文件：两个配体由 SMILES
    生成（build_edge 的参数）。输出目录里如果有 demo2_md_on_off.json，report() 读它作对照；只有完整、不是
    --quick、而且 NPT 那一项测量干净的文件才被采用，否则写明不采用的原因（plain_md_reference）。
    --edge tyk2: data/tyk2_rbfe/ (the frozen protein-ligand system) and
    data/tyk2_openfe_benchmarks/ (the SDF of the ligands, the PDB of the protein), all read and
    SHA-256 checked by cupo_targets.py. --edge benzene_toluene has no input file: both ligands are
    generated from SMILES (arguments of build_edge). When the output directory holds
    demo2_md_on_off.json, report() reads it for comparison; only a file that is complete, not
    --quick and clean in its NPT measurement is used, otherwise the reason for not using it is
    recorded (plain_md_reference).
输出 / output:
    目录：默认 results/；--quick 时 results_quick/；--simulate 时 results_simulated/；或 --out 指定的目录。
    Directory: results/ by default, results_quick/ with --quick, results_simulated/ with
    --simulate, or the one --out names.
    下面的 <leg> 是 complex 或 solvent（leg_files）/ <leg> below is complex or solvent (leg_files):
    demo3_fep_<leg>.json                    这一支的全部结果和运行环境；键见 run_leg() / every result of
                                            the leg and the environment; run_leg() lists the keys
    demo3_fep_<leg>.png, .svg, .csv         这一支的图和它的表格视图（plot_on_off.plot_fep 写出）/ the
                                            figure of the leg and its table view (written by
                                            plot_on_off.plot_fep)
    demo3_u_kn_<leg>_off.npy, demo3_u_kn_<leg>_on.npy
                                            约化势，float64，形状 (窗口, 样本, 状态)，单位 kT / reduced
                                            potentials, float64, shape (windows, samples, states),
                                            in units of kT
    demo3_fep_binding.json                  两支都有自由能时：两路各自的 ddG_bind、和实验值的比较、两个配体
                                            的结构；键见 binding_summary() / when both legs have a free
                                            energy: ddG_bind of each arm, the comparison with
                                            experiment, the structures of the two ligands;
                                            binding_summary() lists the keys
    demo3_fep_binding.png                   它的图（plot_on_off 里有 plot_binding 时）/ its figure (when
                                            plot_on_off has plot_binding)
    上一版的 demo3_fep_on_off.json 不再写出；输出目录里旧的那一个在运行开始时删掉（LEGACY_FILES）。
    demo3_fep_on_off.json of the previous version is no longer written; an old one in the output
    directory is removed when a run starts (LEGACY_FILES).
    运行中、或中途停下之后 / while running, or after a run that stopped early:
    这一支 JSON 的 "stage" 不是 "complete"；各路的进度在 "engines_partial"（ON 中途出错时，它采完的窗口在
    "on_partial"）；约化势在 demo3_u_kn_<leg>_<off|on>_partial.npy。用同样的选项再运行一次，就从这些文件续跑
    （load_resume_state）。目录里还有 demo3_fep.running：一次运行进行中的标记（run_marker），正常结束时删掉。
    "stage" of the leg's JSON is not "complete"; the progress of each arm is in "engines_partial"
    (after ON failed on the way, its finished windows are in "on_partial"); the reduced potentials
    are in demo3_u_kn_<leg>_<off|on>_partial.npy. A second run with the same options resumes from
    these files (load_resume_state). The directory also holds demo3_fep.running, the marker of a
    run in progress (run_marker), which is removed at a normal end.
退出状态 / exit status（三个 demo 共用的约定 / the convention shared by the three demos）:
    0      正常结束，每一支里请求的每一路都有结果 / complete, with a result for every requested arm in
           every leg
    3      运行完成，但有一支记录了错误或拒绝（那一支 JSON 的 "recorded_problems" 列出原因）。磁盘上的结果
           就是最终结果，启动脚本不应该重跑 / the run completed but a leg recorded an error or a refusal
           ("recorded_problems" of that leg's JSON lists them). The results on disk are final: a
           launcher must not repeat the run
    其他   崩溃或被中止；同一条命令再运行一次会续跑 / anything else: a crash or an abort; the same
           command again resumes
需要 / needs:
    openfe 1.13.x（conda-forge；用到它的内部接口，见 _OPENFE_NAMES）、rdkit 和 pymbar 4；--edge tyk2 还需要
    cupo_targets.py 和 data/ 目录；ON 还需要 nv_openmm_plugin 0.3.5。
    openfe 1.13.x (conda-forge; its internals are used, see _OPENFE_NAMES), rdkit and pymbar 4;
    --edge tyk2 also needs cupo_targets.py and the data/ directory; ON also needs
    nv_openmm_plugin 0.3.5.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import functools
import importlib
import json
import math
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import openmm as mm

# cupo_common 在导入时设置 CUDA_CACHE_DISABLE=1 和 PYMBAR_DISABLE_JAX=1（已经设置的变量不动；原因见该文件的
# ensure_runtime_environment）。两者都必须早于本进程的第一个 CUDA Context、早于 pymbar / openfe 的导入，
# 所以本文件把 openfe 和 pymbar 都留到函数内部再导入。上面的 import openmm 不创建 Context，排在前面没有影响。
# cupo_common sets CUDA_CACHE_DISABLE=1 and PYMBAR_DISABLE_JAX=1 at import (a variable that is set
# already is left alone; ensure_runtime_environment in that file gives the reasons). Both have to
# precede the first CUDA Context of the process and the import of pymbar / openfe, which is why
# openfe and pymbar are imported inside the functions of this file only. "import openmm" above
# creates no Context, so its place ahead of cupo_common does no harm.
import cupo_alchemy
import cupo_common as cc
import plot_on_off

# rdkit 在运行时只在用到它的函数里导入（_aligned_pair、molecule_from_record、ligand_display 等）；这里的导入
# 只供类型标注使用。
# At run time rdkit is imported inside the functions that use it only (_aligned_pair,
# molecule_from_record, ligand_display ...); this import serves the annotations.
if TYPE_CHECKING:
    from rdkit.Chem import Mol

# 一条"边"（edge）是从配体 A 到配体 B 的一次炼金变换；它的每一"支"（leg）是同一个变换在一种环境里的计算：
# complex = 配体结合在蛋白上，solvent = 配体单独在水里。相对结合自由能 ddG_bind = dG(complex) - dG(solvent)。
# LEGS 的顺序就是各支运行的顺序。EDGES 列出本脚本会算的两条边、各自有哪几支：
#   tyk2             TYK2 激酶上的 ejm_31 -> ejm_42（FEP+ / JACS 基准集里的体系）。蛋白-配体那一支是随
#                    cuPotential 源码发布的冻结体系（data/tyk2_rbfe/），溶剂那一支用 OpenFE 从同一份数据集的
#                    两个配体搭建。
#   benzene_toluene  苯 -> 甲苯，只有溶剂一支：上一版的玩具体系，3 千多个原子，用来快速检查流程。
# An "edge" is one alchemical transformation from ligand A to ligand B; each of its "legs" is that
# transformation computed in one environment: complex = the ligand bound to the protein, solvent =
# the ligand alone in water. The relative binding free energy is
# ddG_bind = dG(complex) - dG(solvent). The order of LEGS is the order the legs run in. EDGES lists
# the two edges this script computes and the legs each has:
#   tyk2             ejm_31 -> ejm_42 on the TYK2 kinase (a system of the FEP+ / JACS benchmark
#                    set). The protein-ligand leg is the frozen system that ships with the
#                    cuPotential source (data/tyk2_rbfe/); the solvent leg is built with OpenFE from
#                    the two ligands of the same dataset.
#   benzene_toluene  benzene -> toluene, a solvent leg only: the toy system of the previous
#                    version, some 3 thousand atoms, for a quick check of the control flow.
LEGS = ("complex", "solvent")
EDGES: dict[str, dict[str, Any]] = {
    "tyk2": {"target": "TYK2", "legs": ("complex", "solvent")},
    "benzene_toluene": {"target": None, "legs": ("solvent",)},
}
DEFAULT_EDGE = "tyk2"
# Context 的两种用法（--contexts）。shared：每一路在每一支里只建一个 Context，逐个窗口换上那个窗口的 lambda
# 参数、坐标、速度和盒子，一次性的开销（建 Context、第一次使用、第一遍能量重算）只付一次。per-window：每个
# 窗口新建一个 Context，上一版的做法。为什么 shared 是默认值：每个 Context 在第一个计时样本
# 之前都有一笔一次性的开销（建 Context、第一次使用、第一遍对全部状态的能量重算；插件的设备端准备推迟到
# 第一次求力时才做，见 upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu
# 的 setupDevice），per-window 时每个窗口各付一次，shared 时每一路每一支只付一次；而 lambda 是活的全局
# 参数，换窗口只需要 setParameter 和 cc.set_state，不用重建 Context。每一段的用时记在结果 JSON 里
# （ONE_OFF_PARTS、SETUP_PARTS）；在你的 GPU 上各是多少，由你自己的结果来说。
# The two ways of using Contexts (--contexts). shared: every arm builds ONE Context per leg and
# gives it, window by window, that window's lambda parameters, positions, velocities and box; the
# one-off cost (Context creation, first use, first energy sweep) is paid once. per-window: a new
# Context for every window, as in the previous version. Why shared is the default: every Context has
# a one-off cost before its first timed sample (creating it, its first use, its first energy sweep
# over all states; the plugin defers its device set-up to the first force evaluation, see
# setupDevice in upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu),
# which per-window pays for every window and shared once per arm and leg; and lambda is a live
# global parameter, so moving a Context to another window takes setParameter and cc.set_state
# and no new Context. The time of each part is recorded in the result JSON (ONE_OFF_PARTS,
# SETUP_PARTS); what it is on your GPU is for your own results to say.
CONTEXT_MODES = ("shared", "per-window")
# 共用的 Context 在已经采完至少一个窗口之后出错时，丢掉它、新建一个，把出错的那个窗口再试这么多次。理由：
# 新建的 Context 正是 per-window 做法在这个窗口上会用的；它也出错，才说明问题在窗口本身而不在"换窗口"。
# After a shared Context that has finished at least one window fails, it is discarded, a new one
# is built, and the failed window is tried again this many times. The reason: a fresh Context is
# what the per-window mode would have used for this window; only if that fails as well does the
# fault lie with the window itself and not with moving a Context.
SHARED_CONTEXT_RETRIES = 1

# 结果文件名，相对于输出目录；%s 是这一支的名字（"complex" 或 "solvent"）。每一支有自己的结果 JSON 和图
# （plot_on_off.plot_fep 另外写出与 PNG 同名的 .svg 和 .csv），所以两支在同一个目录里并存、各自续跑。全部
# 名字由 leg_files 给出。
# Result file names, relative to the output directory; %s is the name of the leg ("complex" or
# "solvent"). Each leg has its own result JSON and figure (plot_on_off.plot_fep also writes an .svg
# and a .csv named like the PNG), so the two legs coexist in one directory and resume
# independently. leg_files returns every name.
LEG_JSON_NAME = "demo3_fep_%s.json"
LEG_PNG_NAME = "demo3_fep_%s.png"
# 约化势的文件名（两个 %s = 这一支的名字、off 或 on）；数组是 float64，形状 (窗口, 样本, 状态)，单位 kT。采完
# 全部窗口的一路用第一个名字；进行中、或中途停下的一路用第二个，它只含已经采完的窗口。
# File names of the reduced potentials (the two %s = the name of the leg, off or on); the arrays
# are float64 of shape (windows, samples, states) in units of kT. An arm that sampled every window
# uses the first name; an arm in progress, or one that stopped early, uses the second, which holds
# the finished windows only.
U_KN_NAME = "demo3_u_kn_%s_%s.npy"
U_KN_PARTIAL_NAME = "demo3_u_kn_%s_%s_partial.npy"
# 结合自由能的汇总（两支都有自由能时才写）和它的图（plot_on_off.plot_binding，那个函数存在时才画）。
# The binding summary (written only when both legs have a free energy) and its figure
# (plot_on_off.plot_binding, drawn only when that function exists).
BINDING_JSON_NAME = "demo3_fep_binding.json"
BINDING_PNG_NAME = "demo3_fep_binding.png"
# 一次运行进行中的标记文件（内容见 run_marker）：运行开始时写，正常结束时删。运行被打断之后它还留在输出
# 目录里，同一条命令再运行一次时凭它认出"这是那一次运行的延续"（continues_interrupted_run）。名字不以 .json
# 结尾：它不是结果，读结果目录的程序不该把它当成一个 demo 的 JSON。
# The marker file of a run in progress (run_marker has its content): written when a run starts and
# removed at its normal end. After an interrupted run it stays in the output directory, and when
# the same command runs again it is what identifies that run as the continuation of this one
# (continues_interrupted_run). The name does not end in .json: it is no result, and a program
# that reads a results directory must not take it for the JSON of a demo.
RUN_MARKER_NAME = "demo3_fep.running"
# 上一版（只有溶剂一支）写的文件名。新的一次运行开始时把它们删掉：上一版是在同一个名字上覆盖，现在名字
# 换了，留着它们会让目录里混着两次不同运行的 demo3 结果。
# The file names of the previous version (a solvent leg only). A new run removes them at its
# start: the previous version overwrote the same names, and now that the names have changed, files
# left behind would mix the demo3 results of two different runs in one directory.
LEGACY_FILES = (
    "demo3_fep_on_off.json",
    "demo3_fep_on_off.png",
    "demo3_fep_on_off.svg",
    "demo3_fep_on_off.csv",
    "demo3_u_kn_off.npy",
    "demo3_u_kn_on.npy",
    "demo3_u_kn_off_partial.npy",
    "demo3_u_kn_on_partial.npy",
)

# 哈密顿量一致性检查的判据，每种分裂一组：(相对能量差, 全体原子的相对力差, 配体原子的相对力差)，都是无量纲的
# 相对值，定义见 _compare_state。pme 一组由上游测试 test_tyk2_alchemical.py 的容差放宽而来，prolate 一组
# 就是上游 benchmark（test_bench_plugin.py）用的；来历见 hamiltonian_check。
# Limits of the Hamiltonian check, one set per splitting: (relative energy difference, relative
# force difference over all atoms, relative force difference on the ligand atoms), all
# dimensionless and defined in _compare_state. The pme set widens the tolerances of upstream's
# test_tyk2_alchemical.py, the prolate set is the one of upstream's benchmark
# (test_bench_plugin.py); hamiltonian_check gives the derivation.
HAMILTONIAN_LIMITS: dict[str, tuple[float, float, float]] = {
    "pme": (1e-5, 2e-4, 2e-4),
    "prolate": (1e-4, 1e-3, 2e-3),
}
# 两种分裂在终端输出里的名字 / the names of the two splittings in the console output
SPLITTING_LABELS = {"pme": "PME", "prolate": "Prolate"}
# 一个窗口因为 GPU 上有别的任务而作废后，最多再重采几次；也就是每个窗口最多采 1 + DISTURBED_RETRIES = 3 次。
# 每重采一次，这个窗口自己的开销都要再付一次：--contexts per-window 时是整个启动（建 Context 和第一次
# 使用），--contexts shared 时只是换窗口、预热和热身。重采还受两个条件限制（见 run_leg 的
# 采样循环）：--wait-quiet-s 是 0 时不重采（不先等 GPU 空下来就重采，多半还是受干扰）；全程的等待预算
# （--max-total-wait-s）用完之后也不再重采。
# How often a window that another job on the GPU disturbed is sampled again at most; a window is
# therefore sampled at most 1 + DISTURBED_RETRIES = 3 times. Every repeat pays the window's own
# overhead again: with --contexts per-window the whole set-up (Context and first use), with
# --contexts shared only the state switch, the warm-up and the thermal
# warm-up. Two more conditions limit the repeats (see the sampling loop of run_leg): with
# --wait-quiet-s 0 nothing is sampled again (a repeat that does not wait for a quiet GPU first is
# most likely disturbed again), and nothing is once the wait budget of the whole run
# (--max-total-wait-s) is used up.
DISTURBED_RETRIES = 2
# 两路在计时循环之前都要跑的、不计时的动力学的长度 (s)，即 --thermal-warmup-s 的默认值。为什么要有它：两路
# 的窗口在计时循环之前做的事不一样（建 Context、第一次使用、换窗口各占多少，取决于引擎和 Context 的
# 用法），GPU 在这期间的负载也就不必相同；紧接着就计时，两路可能从不同的 GPU 状态起跑。同样长的热身把
# 两路都带到"已经满载了一段时间"的状态。10 这个数是本项目自己取的。
# The length (s) of the untimed dynamics both arms run before their timed loop: the default of
# --thermal-warmup-s. Why it exists: what a window does before its timed loop is not the same in
# the two arms (how much of it is Context creation, first use or state switch depends on the
# engine and on the way Contexts are used), so the load on the GPU during that time need not be
# the same either; timed right afterwards, the two arms could start from different states of the
# GPU. A warm-up of equal length takes both to "loaded for a while". The value 10 is this
# project's own choice.
THERMAL_WARMUP_S = 10.0
# 一个窗口的启动阶段（建 Context、第一次使用、换窗口、预热、第一遍能量重算）最多允许多少秒；超过就认为进程
# 卡死，由 _exit_if_stuck 结束它。为什么要有它：启动阶段要是一直不结束，无人值守的运行就会一直等下去。
# 900 这个数是本项目自己取的，取得保守：它应当远长于正常的启动，又不让无人值守的运行无限期地等。
# 启动的各段实际用了多久，每次运行都记在它的结果 JSON 里（SETUP_PARTS、ONE_OFF_PARTS）；你的体系需要更长
# 的时间时，请把它改大。
# The longest a window's set-up (Context, first use, state switch, warm-up, first energy sweep)
# may take, in seconds; beyond it the process counts as stuck and _exit_if_stuck ends it. Why it
# exists: with a set-up that never ended, an unattended run would wait for ever. The value 900 is
# this project's own choice, chosen conservatively: it is meant to lie far above a normal set-up
# and still not keep an unattended run waiting indefinitely.
# How long the parts of the set-up really took is recorded by every run in its result JSON
# (SETUP_PARTS, ONE_OFF_PARTS); raise the value when your system needs longer.
SETUP_WATCHDOG_S = 900.0
# 计时循环的上限 = SETUP_WATCHDOG_S + 这个倍数 x 按热身时的速度估出的循环用时（见 run_window）。50 倍是本项目
# 自己取的，取得保守：和别的任务分用 GPU 的窗口会慢下来，那样的窗口应当跑完、被标记为受干扰，而不是被
# 看门狗结束。
# The limit of the timed loop = SETUP_WATCHDOG_S + this factor x the duration of the loop as
# estimated from the speed during the thermal warm-up (see run_window). The factor 50 is this
# project's own choice, chosen conservatively: a window that shares the GPU with another job runs
# slower, and such a window is meant to finish and be flagged as disturbed, not to be ended by
# the watchdog.
LOOP_WATCHDOG_FACTOR = 50.0
# 一个窗口自己付的启动时间由哪几段组成（run_window 的 info 里的键，setup_s 是它们的和）。两种 Context 用法下
# 键是同一组，不发生的那几段记 0：--contexts per-window 时没有"换窗口"（state_switch_s = 0）；--contexts
# shared 时窗口自己不建 Context（context_s = first_use_s = 0），那笔一次性的开销记在这一路的 one_off_s 里。
# 热身（thermal_warmup_s）不在其中：它是本 benchmark 为了公平加给两路的同样长的一段，不是哪个引擎需要的启动
# 开销，所以单独记录，不计入 setup_s。
# The parts that make up the set-up time a window pays itself (keys of the info of run_window;
# setup_s is their sum). Both ways of using Contexts have the same keys, with 0 for the parts that
# do not happen: with --contexts per-window there is no state switch (state_switch_s = 0); with
# --contexts shared the window builds no Context itself (context_s = first_use_s = 0), and that
# one-off cost is recorded in one_off_s of the arm. The thermal warm-up (thermal_warmup_s) is not
# one of them: it is a stretch of equal length this benchmark adds to both arms for fairness, not
# a start-up cost either engine needs, so it is recorded on its own and stays out of setup_s.
SETUP_PARTS = ("context_s", "first_use_s", "state_switch_s", "warmup_s", "first_sweep_s")
# 一个 Context 的一次性开销由哪几段组成：建 Context、第一次使用、第一遍对全部状态的能量重算。--contexts
# shared 时每一路每一支付一次（one_off_s）；--contexts per-window 时每个窗口都付一次。
# The parts that make up the one-off cost of a Context: creating it, its first use, and its first
# energy sweep over all states. With --contexts shared an arm pays it once per leg (one_off_s);
# with --contexts per-window every window pays it.
ONE_OFF_PARTS = ("context_s", "first_use_s", "first_sweep_s")
# "把启动算进去"的加速比不包括什么；原样写进 JSON 的 comparison["excludes"]。
# What the speedup "with set-up included" leaves out; written verbatim into comparison["excludes"]
# of the JSON.
SPEEDUP_EXCLUDES = (
    "equilibration, the Hamiltonian check and MBAR; also the equal thermal warm-up of both arms"
)
# time_to_solution 的 measured 包括什么、不包括什么；原样写进 JSON。
# What "measured" of time_to_solution includes and what it leaves out; written verbatim into the
# JSON.
TIME_TO_SOLUTION_INCLUDES = (
    "the one-off cost of the Context(s), the per-window overhead (state switch, warm-up, thermal "
    "warm-up, the untimed sweep), the dynamics and the energy sweeps of the windows used"
)
TIME_TO_SOLUTION_EXCLUDES = (
    "building the System, the equilibration on stock OpenMM, the Hamiltonian check, waiting for "
    "a quiet GPU, attempts that were discarded, Contexts that were rebuilt, and MBAR"
)
# 进程的退出状态，三个 demo 共用的约定。0：正常结束，请求的每一路都有结果。3：运行完成，但记录了错误或
# 拒绝 —— 磁盘上的结果就是最终结果，启动脚本不应该重跑（重跑只会把它覆盖掉）。其他值：崩溃或被中止，
# 重跑会从中断处续跑。
# The exit statuses of the process, a convention shared by the three demos. 0: complete, with a
# result for every requested arm. 3: the run completed but recorded an error or a refusal - the
# results on disk are final and a launcher must not repeat the run (a repeat would only overwrite
# them). Anything else: a crash or an abort, after which a repeat resumes.
EXIT_COMPLETE = 0
EXIT_RECORDED_PROBLEM = 3
# 续跑的条件（resume_plan）。磁盘上的 JSON 必须停在这两个阶段之一：sampling 是采样中途；hamiltonian_check
# 只可能是"续跑的那一次又在它自己的一致性检查里停下"，因为第一次运行在这个阶段还没有任何采完的窗口。
# The conditions of a resume (resume_plan). The JSON on disk has to have stopped in one of these
# two stages: sampling is the middle of the sampling; hamiltonian_check can only be a resumed run
# that stopped again during its own Hamiltonian check, because a first run has no finished window
# at that stage.
RESUME_STAGES = ("hamiltonian_check", "sampling")
# "同一个计算"的定义：下面这些值全都记录在案并且相等。前一组是 JSON 的顶层键，后一组在 "settings" 里。
# 哪条边、哪一支、Context 的用法、体系（原子数、padding、电荷、掩码）、窗口的数目和长度、时间步长、ON 的分裂、
# 种子、预热和热身的长度、精度：改了其中任何一个，已经采完的窗口和将要采的窗口就不属于同一次测量。Context 的
# 用法也在其中，因为两种用法下一个窗口记录的是不同的东西（见 SETUP_PARTS）。
# What "the same calculation" means: every value below is on record and equal. The first group are
# top-level keys of the JSON, the second group lives in "settings". The edge, the leg, the way
# Contexts are used, the system (atom count, padding, charges, mask), the number and length of the
# windows, the time step, the splitting of ON, the seed, the lengths of warm-up and thermal
# warm-up, the precision: change any of them and the windows already sampled do not belong to the
# same measurement as the ones still to come. The way Contexts are used is among them because a
# window records different things in the two modes (see SETUP_PARTS).
IDENTITY_KEYS = (
    "edge_id",
    "leg",
    "contexts",
    "n_atoms",
    "n_windows",
    "production_ps",
    "sample_ps",
    "timestep_fs",
    "on_method",
)
IDENTITY_SETTINGS = (
    "seed",
    "warmup_steps",
    "thermal_warmup_s",
    "equil_ps",
    "padding_nm",
    "charges",
    "mask",
    "precision",
)
# 决定测量结果的源文件。environment["code"] 记着它们的指纹（sha256 的前 16 位）；续跑要求指纹没有变，这样
# 一个结果文件里的全部窗口都出自同一份代码。cupo_targets.py（读入 TYK2 的数据文件）的指纹由 leg_environment
# 补进去：cc.code_fingerprints 不认识它。画图的 plot_on_off.py 不在其中：改它不影响测量。
# The source files that determine a measurement. environment["code"] records their fingerprints
# (the first 16 hex digits of the sha256); a resume requires them unchanged, so that every window
# of one result file comes from the same code. The fingerprint of cupo_targets.py (which reads the
# TYK2 data files) is added by leg_environment: cc.code_fingerprints does not know of it.
# plot_on_off.py, which only draws, is not among them: changing it does not change a measurement.
MEASUREMENT_CODE = ("cupo_common.py", "cupo_alchemy.py", "cupo_targets.py", "demo3_fep_on_off.py")
# TYK2 溶剂那一支的盐浓度 (mol/L)，并且中和体系：和蛋白-配体那一支的冻结体系一致（它的说明文件
# data/tyk2_rbfe/README.upstream.md："neutralized, and given 0.15 M salt"），也是 OpenFE 的默认值。两个配体都不
# 带电，所以中和不加任何离子。
# The salt concentration (mol/L) of the TYK2 solvent leg, which is neutralised as well: the
# conditions of the frozen protein-ligand system (its data/tyk2_rbfe/README.upstream.md:
# "neutralized, and given 0.15 M salt") and OpenFE's default. Both ligands are neutral, so
# neutralising adds no ion.
TYK2_SALT_MOLAR = 0.15
# 实验值和原子映射的出处，原样写进结合自由能的汇总。
# Where the experimental values and the atom map come from; written verbatim into the binding
# summary.
TYK2_SOURCE = (
    "openfe-benchmarks, commit f85850eb (MIT): jacs_set/tyk2/ligands_antechamber_am1bcc.sdf "
    "(coordinates in the frame of protein.pdb, AM1-BCC charges, experimental binding free "
    "energies r_exp_dg in kcal/mol) and the atom map of the edge in the dataset's network"
)
# 配体电荷核对的容差（单位：元电荷）。数据集的电荷原样进入 System，所以差应当是 0；1e-6 只是给浮点数留的
# 余量。
# The tolerance of the ligand charge check (in elementary charges). The charges of the dataset
# enter the System as they are, so the difference should be 0; 1e-6 merely leaves room for
# floating point.
CHARGE_TOLERANCE_E = 1e-6
# --charges 认得的三个值 / the three values --charges accepts
CHARGE_CHOICES = ("auto", "am1bcc", "nagl")
# OpenFE 杂化拓扑的原子分类（factory._atom_classes 的键）到结果 JSON 里 "ligand" 的 role 的对应。
# From the atom classes of OpenFE's hybrid topology (keys of factory._atom_classes) to the roles
# of "ligand" in the result JSON.
LIGAND_ROLES = (
    ("core_atoms", "core"),
    ("unique_old_atoms", "unique_old"),
    ("unique_new_atoms", "unique_new"),
)

# 本脚本依赖的 OpenFE 内部名字：两个协议单元类，以及私有模块 _rfe_utils 里的 LambdaProtocol。三个名字在本机
# 环境的 openfe 1.13.0 里都存在（已核对）；别的版本不保证有，所以 _openfe_names 在一开始就逐个解析它们。
# OPENFE_CHECKED_SERIES 是核对过的 (主版本号, 次版本号)；别的版本只打印一行提醒，不拒绝运行。
# The OpenFE internals this script depends on: two protocol unit classes and LambdaProtocol from
# the private module _rfe_utils. All three exist in openfe 1.13.0, the version of this environment
# (checked); other versions are not guaranteed to have them, which is why _openfe_names resolves
# each of them right at the start. OPENFE_CHECKED_SERIES is the (major, minor) version that was
# checked; another version gets a one-line note and is not refused.
OPENFE_CHECKED_SERIES = ("1", "13")
_OPENFE_NAMES: dict[str, tuple[str, str]] = {
    "HybridTopologySetupUnit": ("openfe.protocols.openmm_rfe", "HybridTopologySetupUnit"),
    "HybridTopologyMultiStateSimulationUnit": (
        "openfe.protocols.openmm_rfe",
        "HybridTopologyMultiStateSimulationUnit",
    ),
    "LambdaProtocol": ("openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol", "LambdaProtocol"),
}


# ==============================================================================================
# 1. 用 OpenFE 搭建 FEP / set the FEP up with OpenFE
# ==============================================================================================
def _stop_openfe_mismatch(what: str, version: str, reason: str = "") -> NoReturn:
    """以一条双语消息指出 OpenFE 里缺了什么，然后结束程序（SystemExit）；不返回。
    End the program (SystemExit) with one bilingual message that names what is missing from
    OpenFE; never returns.

    what     缺少的名字，或对所缺之物的英文描述；原样放进消息。
             the missing name, or an English description of what is missing; it goes into the
             message as it is.
    version  已安装的 openfe 的版本号。 / the version of the installed openfe.
    reason   可选的补充，例如底层异常的文字。 / optional detail, e.g. the text of the underlying
             exception.

    带文字的 SystemExit：Python 把这段文字打印到 stderr，以状态 1 退出，不打印 traceback。装错了 OpenFE 版本
    不是运行中能恢复的错误，用户需要的是"该装哪个版本"这一句话。
    A SystemExit carrying a text: Python prints the text to stderr and exits with status 1,
    without a traceback. A wrong OpenFE version is nothing the run can recover from, and the one
    thing the user needs to read is which version to install."""
    detail = " (%s)" % reason if reason else ""
    raise SystemExit(
        "[中] 当前的 openfe %s 里找不到 %s%s。本脚本是按 openfe 1.13.x 写的，请安装 openfe 1.13.x。\n"
        "[EN] %s was not found in this openfe %s%s. This script was written against openfe 1.13.x; "
        "install openfe 1.13.x." % (version, what, detail, what, version, detail)
    )


@functools.lru_cache(maxsize=1)
def _openfe_names() -> dict[str, Any]:
    """导入 OpenFE 并解析本脚本依赖的三个内部名字；缺哪个就指名退出。
    Import OpenFE and resolve the three internal names this script depends on; stop, naming the
    missing one, when any is absent.

    返回 / returns: {"HybridTopologySetupUnit": 类 / class,
                     "HybridTopologyMultiStateSimulationUnit": 类 / class,
                     "LambdaProtocol": 类 / class,
                     "version": openfe.__version__}
    副作用 / side effects:
        导入 openfe（不创建 CUDA Context：没有可见 GPU 时也能导入，本机核对过）；openfe 不是 1.13.x 时
        打印一行提醒，然后照常继续。
        Imports openfe (no CUDA Context is created: the import works with no GPU visible, checked
        on this machine); prints a one-line note when openfe is not 1.13.x and carries on.
    异常 / raises:
        SystemExit：openfe 导入不了，或三个名字里缺了一个。
        SystemExit when openfe cannot be imported or one of the three names is missing.

    为什么一开始就检查：这些名字在 OpenFE 升级后可能改名或搬家。与其在体系搭到一半、或 OFF 已经跑完之后
    才得到一个 AttributeError，不如一开始就说清楚缺的是哪一个。结果按进程缓存（lru_cache），所以检查和提醒
    都只发生一次。
    Why right at the start: these names may be renamed or moved by an OpenFE upgrade. Better to
    say which one is missing at the start than to get an AttributeError half-way through the
    set-up, or after the OFF arm has finished. The result is cached per process (lru_cache), so
    the check and the note happen once."""
    try:
        import openfe
    except ImportError as err:
        raise SystemExit(
            "[中] 无法导入 openfe（%s）。demo3 需要 openfe 1.13.x（conda-forge）；请先运行 bash setup_env.sh。\n"
            "[EN] openfe cannot be imported (%s). demo3 needs openfe 1.13.x (conda-forge); run "
            "bash setup_env.sh first." % (err, err)
        ) from err
    resolved: dict[str, Any] = {"version": openfe.__version__}
    for label, (module_name, attribute) in _OPENFE_NAMES.items():
        try:
            resolved[label] = getattr(importlib.import_module(module_name), attribute)
        except (ImportError, AttributeError) as err:
            _stop_openfe_mismatch(
                "%s.%s" % (module_name, attribute),
                openfe.__version__,
                "%s: %s" % (type(err).__name__, err),
            )
    if tuple(openfe.__version__.split(".")[:2]) != OPENFE_CHECKED_SERIES:
        print(
            "[中/EN] 注意 / note: 本脚本用到的 OpenFE 私有接口只在 openfe 1.13.x 上核对过，当前是 %s / the "
            "private OpenFE names used here were checked against openfe 1.13.x only; found %s."
            % (openfe.__version__, openfe.__version__),
            flush=True,
        )
    return resolved


def _aligned_pair(
    smiles_a: str, name_a: str, smiles_b: str, name_b: str, seed: int = 7
) -> tuple[Mol, Mol]:
    """由 SMILES 生成两个配体的三维结构，并把 A 刚性叠合到 B 上；返回 (A, B)，都是带氢的 RDKit 分子。
    Build 3D structures of the two ligands from SMILES and superimpose A rigidly onto B; returns
    (A, B) as RDKit molecules with hydrogens.

    smiles_a, smiles_b  两个配体的 SMILES。 / the SMILES of the two ligands.
    name_a, name_b      写进分子 "_Name" 属性的名字。 / the names stored in the "_Name" property.
    seed                RDKit 构象嵌入的随机种子；固定下来，每次运行得到同样的坐标。
                        seed of RDKit's conformer embedding; fixed, so that every run gets the same
                        coordinates.

    怎么叠合：求两个分子重原子的最大公共子结构（环只和环匹配，而且只匹配完整的环），再按这些原子做最小 RMSD
    的刚性叠合。
    How: the maximum common substructure of the heavy atoms is found (rings match rings only, and
    only complete rings), and A is fitted rigidly onto B with the least RMSD over those atoms.

    为什么要叠合：Kartograf 按原子在三维空间里的距离建立映射，杂化拓扑也要求共有原子的坐标基本重合。
    Why: Kartograf maps atoms by their distance in 3D, and a hybrid topology needs the shared
    atoms to coincide."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdFMCS, rdMolAlign

    def embed(smiles: str, name: str) -> Mol:
        """SMILES -> 加氢、嵌入三维坐标、MMFF 优化后的分子。
        SMILES -> a molecule with hydrogens, embedded in 3D and optimised with MMFF."""
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        AllChem.MMFFOptimizeMolecule(mol)
        mol.SetProp("_Name", name)
        return mol

    a, b = embed(smiles_a, name_a), embed(smiles_b, name_b)
    core = Chem.MolFromSmarts(
        rdFMCS.FindMCS(
            [Chem.RemoveHs(a), Chem.RemoveHs(b)], ringMatchesRingOnly=True, completeRingsOnly=True
        ).smartsString
    )
    rdMolAlign.AlignMol(
        a,
        b,
        atomMap=list(zip(a.GetSubstructMatch(core), b.GetSubstructMatch(core), strict=True)),
    )
    return a, b


def ligand_block(
    topology: Any, positions_nm: Any, atom_classes: Mapping[str, Collection[int]]
) -> dict[str, Any]:
    """配体的杂化结构，给演示页面画图用：每个原子的元素、角色、坐标，以及它们之间的键。不用 GPU。
    The hybrid structure of the ligand for the demo page: element, role and coordinates of every
    atom and the bonds among them. No GPU.

    参数 / parameters:
      topology      杂化体系的 OpenMM Topology（OpenFE 的 factory.omm_hybrid_topology）；用到它的
                    atoms()（index、element）和 bonds()（atom1、atom2）。
                    the OpenMM Topology of the hybrid System (factory.omm_hybrid_topology of
                    OpenFE); its atoms() (index, element) and bonds() (atom1, atom2) are used.
      positions_nm  杂化体系的坐标，形状 (原子数, 3)，单位 nm，不带单位的数。
                    the coordinates of the hybrid System, shape (n_atoms, 3), bare numbers in nm.
      atom_classes  OpenFE 的原子分类 {类名: 杂化体系里的下标}；只看 LIGAND_ROLES 列出的三类，环境原子
                    （水）不在其中。
                    OpenFE's atom classes {class name: indices in the hybrid System}; only the
                    three classes of LIGAND_ROLES are looked at, which leaves the environment
                    (water) out.

    返回 / returns:
      {"atoms": [{"element", "role", "xyz_nm"}, ...], "bonds": [[i, j], ...]}
        atoms   按杂化体系里的下标升序；element 是元素符号（拓扑没给元素时是 "X"）；role 是 "core"（两个
                配体共有）、"unique_old"（只属于 A）或 "unique_new"（只属于 B）；xyz_nm 是三个坐标 (nm)，
                保留四位小数。
                in ascending order of the index in the hybrid System; element is the chemical
                symbol ("X" when the topology gives none); role is "core" (shared by both ligands),
                "unique_old" (ligand A only) or "unique_new" (ligand B only); xyz_nm holds the three
                coordinates (nm), four decimals.
        bonds   两端都是配体原子的键，每条写一次，i < j；i、j 是 atoms 列表里的位置，不是杂化体系里的下标。
                the bonds with both ends in the ligand, each listed once with i < j; i and j are
                positions in the list `atoms`, not indices of the hybrid System.
    坐标是搭建时的初始坐标（两个配体叠合之后），不是平衡后的。
    The coordinates are those of the set-up (the two ligands superimposed), not equilibrated ones."""
    roles: dict[int, str] = {}
    for class_name, role in LIGAND_ROLES:
        for index in atom_classes.get(class_name, ()):
            roles[int(index)] = role
    order = sorted(roles)
    local = {index: position for position, index in enumerate(order)}
    elements = {
        atom.index: atom.element.symbol if atom.element is not None else "X"
        for atom in topology.atoms()
        if atom.index in local
    }
    xyz = np.asarray(positions_nm, dtype=float)
    bonds = {
        tuple(sorted((local[bond.atom1.index], local[bond.atom2.index])))
        for bond in topology.bonds()
        if bond.atom1.index in local and bond.atom2.index in local
    }
    return {
        "atoms": [
            {
                "element": elements[index],
                "role": roles[index],
                "xyz_nm": [round(float(value), 4) for value in xyz[index]],
            }
            for index in order
        ],
        "bonds": [list(bond) for bond in sorted(bonds)],
    }


def lambda_schedule(functions: Any, windows: int) -> tuple[list[float], list[dict[str, float]]]:
    """OpenFE 的 lambda 日程：返回 (每个窗口的 lambda, 每个窗口的 {全局参数名: 值})。不用 GPU。
    OpenFE's lambda schedule: returns (the lambda of every window, one {global parameter name:
    value} per window). No GPU.

    functions  OpenFE 设置里的 lambda_settings.lambda_functions（默认是 "default"）。
               lambda_settings.lambda_functions of the OpenFE settings ("default" by default).
    windows    lambda 窗口数。 / the number of lambda windows.

    lambda 在 [0, 1] 上等间隔；每个 lambda 换算成每个全局参数的值。默认日程有 9 个参数：lambda_sterics_* 和
    lambda_electrostatics_* 各有 core / insert / delete，再加 lambda_bonds、lambda_angles、lambda_torsions。
    The lambdas are evenly spaced on [0, 1]; each is turned into a value for every global
    parameter. The default schedule has 9 parameters: core / insert / delete for each of
    lambda_sterics_* and lambda_electrostatics_*, plus lambda_bonds, lambda_angles and
    lambda_torsions."""
    lam = _openfe_names()["LambdaProtocol"](functions=functions, windows=windows)
    schedule = [float(x) for x in lam.lambda_schedule]
    states = [{name: float(fn(x)) for name, fn in lam.functions.items()} for x in schedule]
    return schedule, states


def system_conventions(system: mm.System) -> dict[str, Any]:
    """一个杂化 System 的非键约定：截断、LJ switching 从哪里开始、两个长程修正开没开。不用 GPU。
    The nonbonded conventions of a hybrid System: the cutoff, where the LJ switch starts, and
    whether the two long-range corrections are on. No GPU.

    system  带一个原版 NonbondedForce（可以再带 CustomNonbondedForce）的 System；只读。
            a System with one stock NonbondedForce (and possibly CustomNonbondedForce objects);
            read only.

    返回 / returns:
      cutoff_nm                   NonbondedForce 的截断 (nm)；没有这个力时是 None。
                                  the cutoff of the NonbondedForce (nm); None without that force.
      lj_switch_distance_nm       LJ switching 开始的距离 (nm)；没有开 switching 时是 None。
                                  where the LJ switch starts (nm); None when switching is off.
      native_dispersion_correction
                                  NonbondedForce 的长程（尾部）修正开没开。
                                  whether the long-range (tail) correction of the NonbondedForce
                                  is on.
      use_dispersion_correction   CustomNonbondedForce 的长程修正开没开，也就是 OpenFE 的
                                  alchemical_settings.use_dispersion_correction；没有这种力时是 False。
                                  whether the long-range correction of the CustomNonbondedForce is
                                  on, i.e. OpenFE's alchemical_settings.use_dispersion_correction;
                                  False without such a force.

    为什么需要：一条边的两支必须用同一套约定，否则 ddG_bind = dG(complex) - dG(solvent) 里两支各自的系统
    偏差就消不掉。TYK2 的蛋白-配体那一支是冻结的，所以溶剂那一支照它的约定搭建（build_tyk2_solvent_leg），
    搭完再用本函数核对。
    Why: both legs of an edge have to follow one set of conventions; otherwise the systematic
    offsets of the two legs do not cancel in ddG_bind = dG(complex) - dG(solvent). The
    protein-ligand leg of TYK2 is frozen, so its solvent leg is built to the conventions of that
    leg (build_tyk2_solvent_leg) and checked with this function afterwards."""
    native = [f for f in system.getForces() if type(f) is mm.NonbondedForce]
    custom = [f for f in system.getForces() if type(f) is mm.CustomNonbondedForce]
    conventions: dict[str, Any] = {
        "cutoff_nm": None,
        "lj_switch_distance_nm": None,
        "native_dispersion_correction": False,
        "use_dispersion_correction": any(f.getUseLongRangeCorrection() for f in custom),
    }
    if native:
        force = native[0]
        conventions["cutoff_nm"] = force.getCutoffDistance().value_in_unit(mm.unit.nanometer)
        conventions["native_dispersion_correction"] = bool(force.getUseDispersionCorrection())
        if force.getUseSwitchingFunction():
            conventions["lj_switch_distance_nm"] = force.getSwitchingDistance().value_in_unit(
                mm.unit.nanometer
            )
    return conventions


def hybrid_charge_check(
    system: mm.System,
    old_atoms: Sequence[int],
    new_only_atoms: Sequence[int],
    charges_a: Sequence[float],
    charges_b: Sequence[float],
    mapping: Mapping[int, int],
) -> dict[str, Any]:
    """核对杂化 System 里配体的电荷是不是数据集给的那一组；返回最大的偏差和结论。不用 GPU。
    Check that the ligand charges inside a hybrid System are those of the dataset; returns the
    largest deviations and the verdict. No GPU.

    参数 / parameters:
      system          OpenFE 杂化拓扑的 System；只读它的 NonbondedForce。
                      the System of an OpenFE hybrid topology; only its NonbondedForce is read.
      old_atoms       配体 A 的原子在杂化体系里的下标，按 A 自己的原子顺序。
                      the indices of the atoms of ligand A in the hybrid System, in A's own atom
                      order.
      new_only_atoms  只属于配体 B 的原子在杂化体系里的下标，按它们在 B 里的顺序。
                      the indices of the atoms that belong to ligand B only, in their order in B.
      charges_a, charges_b
                      数据集给的两个配体的部分电荷（单位：元电荷），各按自己的原子顺序。
                      the partial charges of the two ligands from the dataset (in elementary
                      charges), each in its own atom order.
      mapping         {A 的原子序号: B 的原子序号}，配体内部的编号。
                      {atom of A: atom of B}, ligand-local indices.

    杂化拓扑怎么存电荷（OpenFE 的 HybridTopologyFactory）：配体 A 的原子，粒子电荷就是 A 的电荷；共有的原子
    另有一个随 lambda_electrostatics_core 变化的 offset，粒子电荷加上它就是 B 的电荷；只属于 B 的原子，粒子
    电荷是 0，随 lambda_electrostatics_insert 变化的 offset 就是 B 的电荷。
    How a hybrid topology stores charges (OpenFE's HybridTopologyFactory): for an atom of ligand
    A the particle charge is the charge in A; a shared atom also has an offset that follows
    lambda_electrostatics_core, and particle charge plus offset is the charge in B; for an atom of
    B only the particle charge is 0 and the offset that follows lambda_electrostatics_insert is
    the charge in B.

    返回 / returns:
      {"max_abs_diff_a_e", "max_abs_diff_b_e", "tolerance_e", "ok"}：A、B 两组电荷各自的最大偏差（元电荷），
      容差 CHARGE_TOLERANCE_E，以及两者是否都在容差之内。
      the largest deviation of the charges of A and of B (elementary charges), the tolerance
      CHARGE_TOLERANCE_E, and whether both are within it.
    异常 / raises: ValueError：原子数和电荷的个数对不上，或 System 里没有 NonbondedForce。
                   ValueError when atom counts and charge counts disagree or the System has no
                   NonbondedForce."""
    native = next((f for f in system.getForces() if type(f) is mm.NonbondedForce), None)
    if native is None:
        raise ValueError("the System has no NonbondedForce to read ligand charges from")
    mapped_b = set(mapping.values())
    new_only = [j for j in range(len(charges_b)) if j not in mapped_b]
    if len(old_atoms) != len(charges_a) or len(new_only_atoms) != len(new_only):
        raise ValueError(
            "ligand atoms and dataset charges do not match: %d hybrid atoms for the %d of ligand "
            "A, %d for the %d atoms of ligand B alone"
            % (len(old_atoms), len(charges_a), len(new_only_atoms), len(new_only))
        )
    offsets: dict[tuple[int, str], float] = {}
    for k in range(native.getNumParticleParameterOffsets()):
        name, particle, charge_scale, _sigma, _epsilon = native.getParticleParameterOffset(k)
        offsets[(particle, name)] = offsets.get((particle, name), 0.0) + charge_scale

    def particle_charge(index: int) -> float:
        """粒子 index 在 NonbondedForce 里的电荷（元电荷）。
        The charge of particle `index` in the NonbondedForce (elementary charges)."""
        charge = native.getParticleParameters(int(index))[0]
        return charge.value_in_unit(mm.unit.elementary_charge)

    diff_a = [abs(particle_charge(h) - q) for h, q in zip(old_atoms, charges_a, strict=True)]
    diff_b = [
        abs(
            particle_charge(old_atoms[i])
            + offsets.get((int(old_atoms[i]), "lambda_electrostatics_core"), 0.0)
            - charges_b[j]
        )
        for i, j in mapping.items()
    ]
    diff_b += [
        abs(
            particle_charge(h)
            + offsets.get((int(h), "lambda_electrostatics_insert"), 0.0)
            - charges_b[j]
        )
        for h, j in zip(new_only_atoms, new_only, strict=True)
    ]
    worst_a, worst_b = max(diff_a, default=0.0), max(diff_b, default=0.0)
    return {
        "max_abs_diff_a_e": worst_a,
        "max_abs_diff_b_e": worst_b,
        "tolerance_e": CHARGE_TOLERANCE_E,
        "ok": bool(worst_a <= CHARGE_TOLERANCE_E and worst_b <= CHARGE_TOLERANCE_E),
    }


def _build_openfe_leg(
    lig_a: Any,
    lig_b: Any,
    mapping: Any,
    solvent: Any,
    name: str,
    padding_nm: float,
    charges: str,
    windows: int,
    workdir: str | os.PathLike[str] | None,
    compute_platform: str,
    use_dispersion_correction: bool | None = None,
    lj_switch_distance_nm: float | None = None,
) -> dict[str, Any]:
    """用 OpenFE 的 RelativeHybridTopologyProtocol 搭建一支溶剂相计算：只搭建，不模拟，不用 GPU。
    Set up one solvent leg with OpenFE's RelativeHybridTopologyProtocol: build only, no
    simulation, no GPU.

    build_edge 和 build_tyk2_solvent_leg 共用的部分；返回的字典见 build_edge。
    The part build_edge and build_tyk2_solvent_leg share; build_edge documents the returned dict.

    参数 / parameters:
      lig_a, lig_b   两个配体，OpenFE 的 SmallMoleculeComponent。
                     the two ligands, SmallMoleculeComponent objects of OpenFE.
      mapping        OpenFE 的 LigandAtomMapping（A -> B）。 / OpenFE's LigandAtomMapping (A -> B).
      solvent        OpenFE 的 SolventComponent：水模型之外，它还决定加不加离子。
                     OpenFE's SolventComponent: besides the water model it decides on the ions.
      name           这一支的名字，写进结果。 / the name of the leg, as it goes into the result.
      padding_nm, windows, workdir, compute_platform
                     同 build_edge。 / as in build_edge.
      charges        "am1bcc" 或 "nagl"：由 OpenFE 计算配体的部分电荷；"dataset"：配体自己带着电荷（OpenFE
                     不会覆盖分子上已有的电荷），OpenFE 的电荷设置保持默认。
                     "am1bcc" or "nagl": OpenFE computes the partial charges of the ligands;
                     "dataset": the ligands carry their own charges (OpenFE does not overwrite
                     charges a molecule has already) and OpenFE's charge settings stay at their
                     defaults.
      use_dispersion_correction
                     OpenFE 的 alchemical_settings.use_dispersion_correction；None = 保持 OpenFE 的默认值
                     （不开）。
                     OpenFE's alchemical_settings.use_dispersion_correction; None = OpenFE's default
                     (off).
      lj_switch_distance_nm
                     给了的话，搭好之后给杂化 System 的 NonbondedForce 和 CustomNonbondedForce 打开
                     switching，从这个距离 (nm) 开始。openfe 1.13.0 的设置里没有这一项，所以在搭好的
                     System 上设置；杂化拓扑的工厂在端点体系带 switching 时做的也是这件事。
                     when given, switching is turned on for the NonbondedForce and the
                     CustomNonbondedForce of the finished hybrid System, starting at this distance
                     (nm). The settings of openfe 1.13.0 have no such entry, hence the change on
                     the finished System; it is what the hybrid topology factory does itself when
                     the end-state Systems carry a switch.

    副作用和异常同 build_edge。 / Side effects and exceptions as in build_edge."""
    names = _openfe_names()
    from openfe import ChemicalSystem
    from openfe.protocols import openmm_rfe
    from openff.units import unit as offunit

    state_a = ChemicalSystem({"ligand": lig_a, "solvent": solvent})
    state_b = ChemicalSystem({"ligand": lig_b, "solvent": solvent})

    s = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    # 重复一次就够：搭建只取一个 setup 单元，run_openfe_protocol 也只跑一次副本交换（OpenFE 默认重复 3 次）。
    # One repeat is enough: the set-up is taken from one unit, and run_openfe_protocol runs one
    # replica-exchange simulation instead of OpenFE's default of three.
    s.protocol_repeats = 1
    # ---- 让体系落在 cuPotential 支持的范围内 / keep the System inside cuPotential's envelope ----
    # 截断和 demo1 / demo2 相同（cc.CUTOFF_NM = 0.9 nm），这也正是 OpenFE 的默认值。
    # The cutoff of demo1 / demo2 (cc.CUTOFF_NM = 0.9 nm), which is OpenFE's default as well.
    s.forcefield_settings.nonbonded_cutoff = cc.CUTOFF_NM * offunit.nanometer
    # OpenFE 默认用菱形十二面体盒子，它最窄处的宽度是边长的 1/sqrt(2)：边长 3.4 nm 时只有 2.4 nm，小于插件的
    # 下限 3 x 截断 = 2.7 nm。立方盒子的宽度就是它的边长。
    # OpenFE defaults to a rhombic dodecahedron, whose narrowest width is edge / sqrt(2): 2.4 nm
    # for an edge of 3.4 nm, below the plugin's minimum of 3 x cutoff = 2.7 nm. A cube is as wide
    # as its edge.
    s.solvation_settings.box_shape = "cube"
    s.solvation_settings.solvent_padding = padding_nm * offunit.nanometer
    # OpenFE 要求副本数等于 lambda 窗口数，所以两者一起设置。
    # OpenFE requires the number of replicas to equal the number of lambda windows, so both are set.
    s.lambda_settings.lambda_windows = windows
    s.simulation_settings.n_replicas = windows
    if charges != "dataset":
        s.partial_charge_settings.partial_charge_method = charges
        s.partial_charge_settings.off_toolkit_backend = (
            "ambertools" if charges == "am1bcc" else "rdkit"
        )
    if use_dispersion_correction is not None:
        s.alchemical_settings.use_dispersion_correction = bool(use_dispersion_correction)
    # 只对 run_openfe_protocol 有意义：下面的 dry 搭建不创建 Context。
    # Matters for run_openfe_protocol only: the dry set-up below creates no Context.
    s.engine_settings.compute_platform = compute_platform

    protocol = openmm_rfe.RelativeHybridTopologyProtocol(s)
    dag = protocol.create(stateA=state_a, stateB=state_b, mapping=mapping)
    setup = next(
        (u for u in dag.protocol_units if isinstance(u, names["HybridTopologySetupUnit"])), None
    )
    if setup is None:
        _stop_openfe_mismatch(
            "a HybridTopologySetupUnit among the units of the protocol DAG", names["version"]
        )
    # scratch 目录建在系统临时目录（Linux 文件系统）里，而不是 --out 下面：本机的 --out 在 /mnt/c 上，那是 WSL2
    # 经 9p 访问的 Windows 盘，读写大量小文件比 Linux 文件系统慢（这是 WSL2 公认的特性，本项目没有单独测量）。
    # The scratch directory lives in the system temp directory (Linux file system), not under
    # --out: on this machine --out is on /mnt/c, the Windows drive that WSL2 reaches through 9p,
    # where many small files are slower than on the Linux file system (a known property of WSL2;
    # not measured by this project).
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="openfe_setup_", dir=workdir))
    try:
        # dry=True：OpenFE 只建好各个对象，不做模拟；没有可见 GPU 时也能运行（本机核对过）。
        # dry=True: OpenFE builds its objects and simulates nothing; it runs with no GPU visible
        # (checked on this machine).
        result = setup.run(dry=True, verbose=False, scratch_basepath=tmp, shared_basepath=tmp)
    finally:
        # 需要的对象都在 result 里（内存中）/ everything needed is in `result`, in memory
        shutil.rmtree(tmp, ignore_errors=True)
    for key in ("hybrid_factory", "hybrid_system", "hybrid_positions"):
        if key not in result:
            _stop_openfe_mismatch(
                "the key %r in the result of HybridTopologySetupUnit.run" % key, names["version"]
            )
    factory = result["hybrid_factory"]
    system = result["hybrid_system"]
    atom_classes = getattr(factory, "_atom_classes", None)
    if atom_classes is None:
        _stop_openfe_mismatch(
            "the private attribute _atom_classes of the hybrid topology factory", names["version"]
        )
    if lj_switch_distance_nm is not None:
        for force in system.getForces():
            if type(force) in (mm.NonbondedForce, mm.CustomNonbondedForce):
                force.setUseSwitchingFunction(True)
                force.setSwitchingDistance(lj_switch_distance_nm * mm.unit.nanometer)

    # OpenFE 的 lambda 日程：把 [0, 1] 上等间隔的 lambda 换算成每个全局参数的值（默认日程有 9 个参数）。
    # OpenFE's lambda schedule: turns evenly spaced lambda values in [0, 1] into a value for every
    # global parameter (9 parameters with the default schedule).
    schedule, states = lambda_schedule(s.lambda_settings.lambda_functions, windows)
    # 演示页面要画的配体结构。它只是展示用的数据：搭不出来（例如 OpenFE 换了拓扑的类型）时记 None 并说明
    # 原因，计算照常进行。
    # The ligand structure the demo page draws. It is display data only: when it cannot be built
    # (OpenFE changing the type of its topology, for instance) None is stored, the reason is
    # printed, and the calculation goes on.
    try:
        ligand = ligand_block(
            factory.omm_hybrid_topology,
            result["hybrid_positions"].value_in_unit(mm.unit.nanometer),
            atom_classes,
        )
    except Exception as err:  # noqa: BLE001
        ligand = None
        cc.say(
            "配体的展示结构没有搭出来（%s: %s）；结果 JSON 的 ligand 记为 null，计算不受影响。"
            % (type(err).__name__, str(err)[:200]),
            "the display structure of the ligand could not be built (%s: %s); ligand is null in "
            "the result JSON and the calculation is not affected."
            % (type(err).__name__, str(err)[:200]),
        )
    conventions = system_conventions(system)
    return {
        "name": name,
        "system_xml": mm.XmlSerializer.serialize(system),
        "positions": result["hybrid_positions"],
        # OpenFE 刚搭好的体系没有速度，盒子就是 System 的默认盒子：两项都是 None，平衡由 cc.prepare_start
        # 从最小化开始做（见 prepare_window_start）。
        # A System fresh from OpenFE has no velocities and its box is the default box of the
        # System: both entries are None, and cc.prepare_start equilibrates it starting with a
        # minimisation (see prepare_window_start).
        "velocities": None,
        "box": None,
        "topology": factory.omm_hybrid_topology,
        "lambdas": schedule,
        "states": states,
        "n_atoms": system.getNumParticles(),
        "temperature_k": float(s.thermo_settings.temperature.to("kelvin").m),
        "pressure_bar": float(s.thermo_settings.pressure.to("bar").m),
        "timestep_fs": float(s.integrator_settings.timestep.to("femtosecond").m),
        "constraint_tolerance": float(s.integrator_settings.constraint_tolerance),
        "protocol": protocol,
        "state_a": state_a,
        "state_b": state_b,
        "mapping": mapping,
        "settings": s,
        "factory": factory,
        # 炼金原子 = 两个配体的全部原子（unique_old、unique_new、core 三类）；环境原子（水、离子）不在内。
        # The alchemical atoms = every atom of the two ligands (the classes unique_old, unique_new
        # and core); the environment atoms (water, ions) are not among them.
        "alchemical_atoms": sorted(
            set().union(
                *(atom_classes[k] for k in ("unique_old_atoms", "unique_new_atoms", "core_atoms"))
            )
        ),
        "ligand": ligand,
        "info": {
            "openfe": names["version"],
            "charges": charges,
            "padding_nm": padding_nm,
            "small_molecule_forcefield": s.forcefield_settings.small_molecule_forcefield,
            "hydrogen_mass_amu": float(s.forcefield_settings.hydrogen_mass),
            "mapped_atoms": len(mapping.componentA_to_componentB),
            "atom_classes": {k: len(v) for k, v in atom_classes.items()},
            "forces": [type(f).__name__ for f in system.getForces()],
            "conventions": conventions,
        },
    }


def build_edge(
    padding_nm: float = 1.7,
    charges: str = "auto",
    windows: int = 11,
    workdir: str | os.PathLike[str] | None = None,
    smiles_a: str = "c1ccccc1",
    name_a: str = "benzene",
    smiles_b: str = "Cc1ccccc1",
    name_b: str = "toluene",
    compute_platform: str = "cuda",
) -> dict[str, Any]:
    """用 OpenFE 搭建 A -> B 的溶剂相计算（solvent leg），两个配体由 SMILES 生成：只搭建，不模拟，不用 GPU。
    Set up the solvent leg A -> B with OpenFE, both ligands generated from SMILES: build only, no
    simulation, no GPU; returns a dict.

    这是 --edge benzene_toluene 的搭建函数（默认参数就是苯 -> 甲苯）。TYK2 的两支由 build_tyk2_complex_leg 和
    build_tyk2_solvent_leg 搭建，返回同样的字典。
    The builder of --edge benzene_toluene (the default arguments are benzene -> toluene). The two
    legs of TYK2 are built by build_tyk2_complex_leg and build_tyk2_solvent_leg, which return the
    same dict.

    参数 / parameters:
      padding_nm        溶质到盒子面的水层厚度 (nm)。溶质很小时 OpenMM 的 Modeller 取盒子边长 = 2 x padding，
                        1.7 给出 3.4 nm（本机核对过）。
                        thickness of the water layer between solute and box face (nm). For a small
                        solute OpenMM's Modeller makes the box edge 2 x padding; 1.7 gives 3.4 nm
                        (checked on this machine).
      charges           配体的部分电荷："am1bcc"（需要 AmberTools）、"nagl"，或 "auto"（有 AmberTools 时用
                        am1bcc，否则用 nagl）。
                        partial charges of the ligands: "am1bcc" (needs AmberTools), "nagl", or
                        "auto" (am1bcc when AmberTools is available, nagl otherwise).
      windows           lambda 窗口数。 / the number of lambda windows.
      workdir           OpenFE 的 scratch 目录建在哪个目录下；None（默认）= 系统临时目录。用完即删。
                        where OpenFE's scratch directory is created; None (the default) = the
                        system temp directory. It is deleted afterwards.
      smiles_a, name_a, smiles_b, name_b
                        两个端点的 SMILES 和名字；默认是苯和甲苯。
                        SMILES and names of the two end states; benzene and toluene by default.
      compute_platform  写进 OpenFE 设置里的平台名（"cuda"、"opencl" 或 "cpu"）。只有 run_openfe_protocol
                        用到它；搭建本身不创建 Context。
                        the platform name stored in the OpenFE settings ("cuda", "opencl" or "cpu").
                        Only run_openfe_protocol uses it; the set-up itself creates no Context.

    返回的字典（三个搭建函数相同；run_leg 用的就是它）
    the returned dict (the same for the three builders; it is what run_leg works on):
      name                这一支的名字，例如 "benzene -> toluene (solvent leg)"。
                          the name of the leg, e.g. "benzene -> toluene (solvent leg)".
      system_xml          杂化 System 的 XML。OpenFE 搭的带着它加的 MonteCarloBarostat；cc.prepare_start 和
                          cc.make_sim 会去掉它，换上各自的恒压器。
                          the hybrid System as XML. One built by OpenFE carries the
                          MonteCarloBarostat OpenFE added; cc.prepare_start and cc.make_sim remove
                          it and add their own.
      positions           杂化体系的坐标，带长度单位的量。
                          the coordinates of the hybrid System, a quantity with a length unit.
      velocities, box     只有已经准备好的体系（TYK2 的冻结体系）才有：速度 (nm/ps) 和盒矢量 (nm) 的数组；
                          OpenFE 刚搭好的体系两项都是 None（见 prepare_window_start）。
                          present for a prepared system only (the frozen TYK2 fixture): arrays of
                          the velocities (nm/ps) and the box vectors (nm); both None for a System
                          fresh from OpenFE (see prepare_window_start).
      topology            杂化体系的 OpenMM Topology；冻结体系没有，是 None。
                          the OpenMM Topology of the hybrid System; None for the frozen fixture,
                          which has none.
      lambdas             每个窗口的 lambda，从 0 到 1 等间隔。
                          the lambda of every window, evenly spaced from 0 to 1.
      states              每个窗口一个 {全局参数名: 值}，见 lambda_schedule。
                          one {global parameter name: value} per window, see lambda_schedule.
      n_atoms             杂化体系的原子数。 / the number of atoms of the hybrid System.
      temperature_k, pressure_bar, timestep_fs, constraint_tolerance
                          OpenFE 的设置：K、bar、fs、约束的相对容差。
                          OpenFE's settings: K, bar, fs and the relative constraint tolerance.
      alchemical_atoms    配体原子（unique_old、unique_new 和 core 三类）在杂化体系里的下标，升序。
                          indices of the ligand atoms (the classes unique_old, unique_new and core)
                          in the hybrid System, ascending.
      ligand              给演示页面用的配体杂化结构，见 ligand_block；搭不出来时是 None（只打印一行
                          说明，不影响计算）。
                          the hybrid structure of the ligand for the demo page, see ligand_block;
                          None when it cannot be built (one line is printed, the calculation is not
                          affected).
      protocol, state_a, state_b, mapping, settings, factory
                          OpenFE 的对象：run_openfe_protocol 用前五个重建同一个计算，factory 是杂化拓扑的
                          工厂。冻结体系没有这些对象，全是 None。
                          OpenFE objects: run_openfe_protocol rebuilds the same calculation from
                          the first five, and factory is the hybrid topology factory. The frozen
                          fixture has none of them: all None.
      info                写进结果 JSON 的摘要：openfe（版本）、charges、padding_nm、
                          small_molecule_forcefield、hydrogen_mass_amu、mapped_atoms、atom_classes
                          （各类原子的个数）、forces（System 里每个力的类名）、conventions
                          （system_conventions 的结果）。
                          the summary that goes into the result JSON: openfe (version), charges,
                          padding_nm, small_molecule_forcefield, hydrogen_mass_amu, mapped_atoms,
                          atom_classes (atoms per class), forces (class name of every force),
                          conventions (what system_conventions returned).
      system_source       一句话：这个体系从哪里来。 / one sentence: where the System comes from.
      build_leg 再加上 edge_id 和 leg。 / build_leg adds edge_id and leg.

    副作用 / side effects:
        进程级地关掉 Python 警告（见函数体里的说明）；在临时目录里建一个 scratch 目录，返回前删除；charges 是
        am1bcc 时在 CPU 上运行 AmberTools。
        Switches Python warnings off for the whole process (see the comment in the body); creates
        a scratch directory in the temp directory and removes it before returning; runs AmberTools
        on the CPU when the charges are am1bcc.
    异常 / raises:
        SystemExit（经 _stop_openfe_mismatch）：OpenFE 的内部结构和 1.13.x 不一样。
        SystemExit (through _stop_openfe_mismatch) when OpenFE's internals differ from 1.13.x."""
    # 第三方的搭建代码（OpenFE / OpenFF / RDKit）会发出与本 demo 无关的警告，这里把它们关掉。注意这是进程级的
    # 设置：从这里起，本进程里的 Python 警告都不再显示，包括之后本项目自己的代码触发的。
    # The third-party set-up code (OpenFE / OpenFF / RDKit) emits warnings that do not concern this
    # demo; they are switched off here. Note that this is process-wide: from here on no Python
    # warning is shown for the rest of the process, those raised by this project's own code
    # included.
    warnings.filterwarnings("ignore")
    _openfe_names()
    from kartograf import KartografAtomMapper
    from openfe import SmallMoleculeComponent, SolventComponent
    from openff.units import unit as offunit

    mol_a, mol_b = _aligned_pair(smiles_a, name_a, smiles_b, name_b)
    lig_a = SmallMoleculeComponent.from_rdkit(mol_a, name=name_a)
    lig_b = SmallMoleculeComponent.from_rdkit(mol_b, name=name_b)
    # 取 Kartograf 建议的第一个映射。氢也参与映射：没有变化的氢因此属于 core，而不是被删掉再插入。苯 -> 甲苯
    # 映射了 11 个原子（返回值的 info["mapped_atoms"]）。
    # The first mapping Kartograf suggests. Hydrogens are mapped as well: an unchanged hydrogen is
    # then part of the core instead of being deleted and inserted again. benzene -> toluene maps
    # 11 atoms (info["mapped_atoms"] of the result).
    mapping = next(KartografAtomMapper(atom_map_hydrogens=True).suggest_mappings(lig_a, lig_b))
    # 不加离子、不中和：默认的两个配体都不带电，盒子里只有配体和水，和 demo1 / demo2 的小体系一样。
    # No ions and no neutralisation: the two default ligands are neutral, and the box holds ligand
    # and water only, like the small systems of demo1 / demo2.
    solvent = SolventComponent(
        positive_ion="Na",
        negative_ion="Cl",
        neutralize=False,
        ion_concentration=0.0 * offunit.molar,
    )
    if charges == "auto":
        # AM1-BCC 要调用 AmberTools（antechamber / sqm，在 CPU 上运行）；本环境装有它。没有 AmberTools 时
        # 改用 NAGL。
        # AM1-BCC calls AmberTools (antechamber / sqm, on the CPU), which this environment has;
        # without AmberTools NAGL is used instead.
        from openff.toolkit.utils import AmberToolsToolkitWrapper

        charges = "am1bcc" if AmberToolsToolkitWrapper.is_available() else "nagl"
    leg = _build_openfe_leg(
        lig_a,
        lig_b,
        mapping,
        solvent,
        "%s -> %s (solvent leg)" % (name_a, name_b),
        padding_nm,
        charges,
        windows,
        workdir,
        compute_platform,
    )
    leg["system_source"] = "built with OpenFE %s from SMILES (%s: %s, %s: %s); no input file" % (
        leg["info"]["openfe"],
        name_a,
        smiles_a,
        name_b,
        smiles_b,
    )
    return leg


# ----------------------------------------------------------------------------------------------
# TYK2：数据集的配体、冻结的蛋白-配体体系、用 OpenFE 搭的溶剂相
# TYK2: the ligands of the dataset, the frozen protein-ligand system, the solvent leg from OpenFE
# ----------------------------------------------------------------------------------------------
def _targets() -> ModuleType:
    """导入并返回 cupo_targets（读入 data/ 下各个体系的模块）；导入不了时以一条双语消息结束程序。
    Import and return cupo_targets (the module that reads the systems under data/); ends the
    program with one bilingual message when it cannot be imported.

    留到用的时候才导入：--edge benzene_toluene 用不到它，那条边在没有 data/ 目录的机器上也应该能跑。
    Imported only when needed: --edge benzene_toluene does not use it, and that edge is meant to
    run on a machine without the data/ directory as well."""
    try:
        import cupo_targets
    except ImportError as err:
        raise SystemExit(
            "[中] 无法导入 cupo_targets（%s）。--edge tyk2 需要它和 data/ 目录；没有它们时可以用 "
            "--edge benzene_toluene。\n"
            "[EN] cupo_targets cannot be imported (%s). --edge tyk2 needs it and the data/ "
            "directory; without them --edge benzene_toluene still works." % (err, err)
        ) from err
    return cupo_targets


def molecule_from_record(record: Mapping[str, Any], name: str) -> Mol:
    """由数据集的一条配体记录生成带氢的 RDKit 分子：坐标原样，数据集的部分电荷写在每个原子上。不用 GPU。
    Build an RDKit molecule with hydrogens from one ligand record of the dataset: coordinates as
    they are, the partial charges of the dataset stored on the atoms. No GPU.

    record  cupo_targets.tyk2_ligands() 的一项：用到 "molblock"（SDF 记录）和 "charges"（每个原子的部分
            电荷，元电荷）。
            one entry of cupo_targets.tyk2_ligands(): "molblock" (the SDF record) and "charges"
            (the partial charge of every atom, elementary charges) are used.
    name    写进分子 "_Name" 属性的名字。 / the name stored in the "_Name" property.

    电荷写两处，都是 OpenFF / OpenFE 认的写法：每个原子的 "PartialCharge" 属性（OpenFF 由 RDKit 分子建
    Molecule 时读它），和分子的 "atom.dprop.PartialCharge" 属性（SDF 里的同名字段）。分子带着电荷，OpenFE
    就不再重新计算（build_tyk2_solvent_leg 每次搭建后都用 hybrid_charge_check 核对：搭出的 System 里
    配体的电荷和数据集的相差超过 CHARGE_TOLERANCE_E 就报错）。
    The charges are stored in two places, both forms OpenFF / OpenFE understand: the property
    "PartialCharge" of every atom (read by OpenFF when it builds a Molecule from an RDKit one) and
    the property "atom.dprop.PartialCharge" of the molecule (the SDF field of that name). With
    charges on the molecule OpenFE computes none (build_tyk2_solvent_leg checks this on every build
    with hybrid_charge_check and raises when the ligand charges in the System differ from the
    dataset's by more than CHARGE_TOLERANCE_E).

    异常 / raises: ValueError：记录解析不了，或电荷的个数不等于原子数。
                   ValueError when the record cannot be parsed or the number of charges is not the
                   number of atoms."""
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(record["molblock"], removeHs=False)
    if mol is None:
        raise ValueError("the SDF record of %s cannot be parsed by RDKit" % name)
    charges = [float(q) for q in record["charges"]]
    if len(charges) != mol.GetNumAtoms():
        raise ValueError(
            "%s: %d partial charges for %d atoms" % (name, len(charges), mol.GetNumAtoms())
        )
    for atom, charge in zip(mol.GetAtoms(), charges, strict=True):
        atom.SetDoubleProp("PartialCharge", charge)
    mol.SetProp("atom.dprop.PartialCharge", " ".join(repr(charge) for charge in charges))
    mol.SetProp("_Name", name)
    return mol


def check_mapping(mol_a: Mol, mol_b: Mol, mapping: Mapping[int, int]) -> None:
    """核对一个原子映射（A -> B，配体内部的编号）说得通；说不通时抛 ValueError。不用 GPU。
    Check that an atom map (A -> B, ligand-local indices) makes sense; raises ValueError when it
    does not. No GPU.

    要求：下标都在各自分子的原子数之内；B 的原子不被映射两次；每一对映射的原子是同一种元素。
    Required: every index lies within its molecule; no atom of B is mapped twice; the two atoms of
    every mapped pair are the same element.

    为什么：映射来自数据文件，而杂化拓扑的每个原子归哪一类（共有、只属于 A、只属于 B）全由它决定。它和配体
    对不上时，宁可在这里用一句话停下，也不要搭出一个错的体系。
    Why: the map comes from a data file, and it alone decides which class every atom of the
    hybrid topology belongs to (shared, A only, B only). When it does not fit the ligands, one
    sentence here is better than a wrong System."""
    n_a, n_b = mol_a.GetNumAtoms(), mol_b.GetNumAtoms()
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("the atom map sends two atoms of ligand A to one atom of ligand B")
    for i, j in mapping.items():
        if not (0 <= i < n_a and 0 <= j < n_b):
            raise ValueError(
                "the atom map %d -> %d is outside the ligands (%d and %d atoms)" % (i, j, n_a, n_b)
            )
        symbol_a = mol_a.GetAtomWithIdx(i).GetSymbol()
        symbol_b = mol_b.GetAtomWithIdx(j).GetSymbol()
        if symbol_a != symbol_b:
            raise ValueError("the atom map %d -> %d pairs %s with %s" % (i, j, symbol_a, symbol_b))


@functools.lru_cache(maxsize=1)
def tyk2_edge() -> dict[str, Any]:
    """TYK2 这条边的描述：两个配体、数据集的原子映射、实验值。只读数据文件；不用 GPU，不导入 OpenFE。
    The description of the TYK2 edge: the two ligands, the atom map of the dataset and the
    experimental values. Reads data files only; no GPU, OpenFE is not imported.

    返回 / returns:
      id, target         "tyk2"、"TYK2"
      name_a, name_b     两个配体在数据集里的名字（cupo_targets.TYK2_EDGE）。
                         the names of the two ligands in the dataset (cupo_targets.TYK2_EDGE).
      mol_a, mol_b       带氢的 RDKit 分子，见 molecule_from_record；坐标在 protein.pdb 的坐标系里。
                         RDKit molecules with hydrogens, see molecule_from_record; coordinates in
                         the frame of protein.pdb.
      charges_a, charges_b
                         数据集的 AM1-BCC 部分电荷（元电荷）。
                         the AM1-BCC partial charges of the dataset (elementary charges).
      mapping            {A 的原子序号: B 的原子序号}（cupo_targets.TYK2_EDGE_MAPPING），已经用
                         check_mapping 核对过。
                         {atom of A: atom of B} (cupo_targets.TYK2_EDGE_MAPPING), checked with
                         check_mapping.
      exp_dg_a, exp_dg_b 实验结合自由能 (kcal/mol)。 / experimental binding free energies (kcal/mol).
      source             出处（TYK2_SOURCE）。 / where all this comes from (TYK2_SOURCE).
      protein_pdb        蛋白结构文件的路径（cupo_targets.TYK2_PROTEIN_PDB）。
                         the path of the protein structure (cupo_targets.TYK2_PROTEIN_PDB).
    结果按进程缓存；调用方不要修改返回的字典和分子。
    The result is cached per process; a caller must not modify the returned dict or molecules.

    异常 / raises: SystemExit：cupo_targets 导入不了；KeyError / ValueError：数据和约定对不上。
                   SystemExit when cupo_targets cannot be imported; KeyError / ValueError when the
                   data do not fit the contract."""
    targets = _targets()
    ligands = targets.tyk2_ligands()
    name_a, name_b = targets.TYK2_EDGE
    mol_a = molecule_from_record(ligands[name_a], name_a)
    mol_b = molecule_from_record(ligands[name_b], name_b)
    mapping = {int(i): int(j) for i, j in targets.TYK2_EDGE_MAPPING.items()}
    check_mapping(mol_a, mol_b, mapping)
    return {
        "id": "tyk2",
        "target": EDGES["tyk2"]["target"],
        "name_a": name_a,
        "name_b": name_b,
        "mol_a": mol_a,
        "mol_b": mol_b,
        "charges_a": [float(q) for q in ligands[name_a]["charges"]],
        "charges_b": [float(q) for q in ligands[name_b]["charges"]],
        "mapping": mapping,
        "exp_dg_a": float(ligands[name_a]["exp_dg_kcal_mol"]),
        "exp_dg_b": float(ligands[name_b]["exp_dg_kcal_mol"]),
        "source": TYK2_SOURCE,
        "protein_pdb": str(targets.TYK2_PROTEIN_PDB),
    }


@functools.lru_cache(maxsize=1)
def _tyk2_fixture() -> tuple[dict[str, Any], mm.System]:
    """读入冻结的 TYK2 蛋白-配体体系：返回 (cupo_targets.load_tyk2_rbfe() 的字典, 反序列化好的 System)。
    Load the frozen TYK2 protein-ligand system: returns (the dict of
    cupo_targets.load_tyk2_rbfe(), the deserialised System).

    结果按进程缓存：两支都要用到它（蛋白-配体那一支用体系本身，溶剂那一支照它的非键约定搭建）。调用方只读，
    不修改返回的 System。不用 GPU。
    Cached per process: both legs need it (the protein-ligand leg the system itself, the solvent
    leg its nonbonded conventions). Callers read the returned System and never modify it. No GPU."""
    fixture = _targets().load_tyk2_rbfe()
    return fixture, mm.XmlSerializer.deserialize(fixture["system_xml"])


def hybrid_ligand_block(
    mol_a: Mol, mol_b: Mol, mapping: Mapping[int, int], xyz_nm: Any | None = None
) -> dict[str, Any]:
    """由两个配体和它们的原子映射写出杂化结构，格式同 ligand_block。不用 GPU。
    The hybrid structure of two ligands and their atom map, in the format of ligand_block. No GPU.

    mol_a, mol_b  带氢、带三维坐标的 RDKit 分子。 / RDKit molecules with hydrogens and 3D
                  coordinates.
    mapping       {A 的原子序号: B 的原子序号}。 / {atom of A: atom of B}.
    xyz_nm        可选：杂化结构每个原子的坐标 (nm)，形状 (原子数, 3)，顺序同下面的 atoms。没给时用分子自己
                  的坐标（SDF 里是 Å，这里换成 nm）：A 的原子用 A 的，只属于 B 的原子用 B 的。
                  optional: the coordinates (nm) of every atom of the hybrid structure, shape
                  (n_atoms, 3), in the order of `atoms` below. Without it the molecules' own
                  coordinates are used (Å in the SDF, converted to nm here): those of A for the
                  atoms of A, those of B for the atoms of B alone.

    atoms 的顺序是 OpenFE 杂化拓扑的顺序：先是 A 的全部原子（按 A 的顺序；在映射里的是 "core"，其余是
    "unique_old"），然后是只属于 B 的原子（按 B 的顺序，"unique_new"）。bonds 是 A 的全部键，加上 B 里至少有
    一端是 "unique_new" 的键，下标是 atoms 列表里的位置，i < j。
    The order of `atoms` is that of OpenFE's hybrid topology: all atoms of A first (in A's order;
    "core" when in the map, "unique_old" otherwise), then the atoms of B alone (in B's order,
    "unique_new"). `bonds` holds every bond of A plus the bonds of B with at least one
    "unique_new" end, as positions in the list `atoms`, i < j."""
    n_a = mol_a.GetNumAtoms()
    new_only = [j for j in range(mol_b.GetNumAtoms()) if j not in set(mapping.values())]
    # B 的原子在杂化结构里的位置：映射到的原子就是 A 的那个原子，只属于 B 的排在 A 的后面。
    # Where an atom of B sits in the hybrid structure: a mapped atom is the atom of A it maps to,
    # an atom of B alone follows after the atoms of A.
    position_of_b = {j: i for i, j in mapping.items()}
    position_of_b.update({j: n_a + k for k, j in enumerate(new_only)})
    if xyz_nm is None:
        own_a = np.asarray(mol_a.GetConformer().GetPositions(), dtype=float) / 10.0
        own_b = np.asarray(mol_b.GetConformer().GetPositions(), dtype=float) / 10.0
        xyz = np.concatenate([own_a, own_b[new_only].reshape(-1, 3)], axis=0)
    else:
        xyz = np.asarray(xyz_nm, dtype=float)
    atoms = [
        {
            "element": mol_a.GetAtomWithIdx(i).GetSymbol(),
            "role": "core" if i in mapping else "unique_old",
            "xyz_nm": [round(float(value), 4) for value in xyz[i]],
        }
        for i in range(n_a)
    ]
    atoms += [
        {
            "element": mol_b.GetAtomWithIdx(j).GetSymbol(),
            "role": "unique_new",
            "xyz_nm": [round(float(value), 4) for value in xyz[n_a + k]],
        }
        for k, j in enumerate(new_only)
    ]
    bonds = {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) for bond in mol_a.GetBonds()
    }
    for bond in mol_b.GetBonds():
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if any(end in new_only for end in ends):
            bonds.add(tuple(sorted(position_of_b[end] for end in ends)))
    return {"atoms": atoms, "bonds": [list(bond) for bond in sorted(bonds)]}


def build_tyk2_complex_leg(windows: int = 11) -> dict[str, Any]:
    """TYK2 的蛋白-配体那一支：冻结的体系加上 OpenFE 的默认 lambda 日程；返回 build_edge 那样的字典。不用 GPU。
    The protein-ligand leg of TYK2: the frozen system with OpenFE's default lambda schedule;
    returns a dict like that of build_edge. No GPU.

    windows  lambda 窗口数。 / the number of lambda windows.

    体系（data/tyk2_rbfe/，随 cuPotential v0.3.5 的源码发布；它的 README.upstream.md 有全部细节）：TYK2 激酶 +
    杂化配体 ejm_31 -> ejm_42，菱形十二面体盒子，Amber14 + TIP3P + OpenFF Sage 2.2.1，数据集的 AM1-BCC 电荷，
    氢质量 3 amu，PME 截断 0.9 nm、LJ 在 0.8 到 0.9 nm 之间 switching，中和并加 0.15 M 盐。它是在 OpenFE 的
    "namd" 日程的 lambda 0.5 上准备的（最小化，5 ps + 20 ps，300 K）。
    The system (data/tyk2_rbfe/, shipped with the cuPotential v0.3.5 source; its README.upstream.md
    has every detail): the TYK2 kinase + the hybrid ligand ejm_31 -> ejm_42 in a rhombic
    dodecahedron, Amber14 + TIP3P + OpenFF Sage 2.2.1, the AM1-BCC charges of the dataset,
    hydrogen mass 3 amu, PME with a 0.9 nm cutoff and an LJ switch from 0.8 to 0.9 nm, neutralised
    with 0.15 M salt. It was prepared at lambda 0.5 of OpenFE's "namd" schedule (minimisation,
    5 ps + 20 ps, 300 K).

    本函数给它配上的东西 / what this function adds:
      * 窗口的状态：OpenFE 的默认 lambda 日程（lambda_schedule），和溶剂那一支相同。冻结体系准备时所在的
        状态不在这个日程上，所以每个窗口都从它的坐标、速度、盒子出发，在自己的状态上重新平衡
        （prepare_window_start）。
        The states of the windows: OpenFE's default lambda schedule (lambda_schedule), the one of
        the solvent leg. The state the fixture was prepared at is not on that schedule, which is
        why every window is equilibrated anew at its own state, starting from the coordinates,
        velocities and box of the fixture (prepare_window_start).
      * 温度、压强、步长、约束容差：OpenFE 的默认设置（298.15 K、1 bar、4 fs），和溶剂那一支相同。
        Temperature, pressure, time step and constraint tolerance: OpenFE's defaults (298.15 K,
        1 bar, 4 fs), as in the solvent leg.
      * 核对：配体的原子顺序和电荷就是数据集的（hybrid_charge_check）；日程里的每个参数在 System 里都有。
        Checks: atom order and charges of the ligand are those of the dataset
        (hybrid_charge_check); every parameter of the schedule exists in the System.

    返回的字典见 build_edge。这里没有 OpenFE 的协议对象（protocol、state_a、state_b、mapping、settings、
    factory 都是 None），所以这一支不能跑 --openfe-protocol。info 多出 prepared_with（体系是怎么准备的）和
    ligand_charges（hybrid_charge_check 的结果）。
    build_edge documents the returned dict. There are no OpenFE protocol objects here (protocol,
    state_a, state_b, mapping, settings and factory are all None), so this leg cannot run
    --openfe-protocol. info also holds prepared_with (how the system was prepared) and
    ligand_charges (what hybrid_charge_check returned).

    副作用 / side effects: 进程级地关掉 Python 警告（同 build_edge）；导入 OpenFE（只为了它的默认设置和日程）。
                 Switches Python warnings off for the whole process (as build_edge does); imports
                 OpenFE (for its default settings and schedule only).
    异常 / raises: ValueError：冻结体系和约定对不上（原子数、电荷、日程的参数）。
                   ValueError when the fixture does not fit the contract (atom count, charges,
                   parameters of the schedule)."""
    warnings.filterwarnings("ignore")
    names = _openfe_names()
    from openfe.protocols import openmm_rfe

    edge = tyk2_edge()
    fixture, system = _tyk2_fixture()
    positions = np.asarray(fixture["positions_nm"], dtype=float)
    n_atoms = system.getNumParticles()
    if not (n_atoms == int(fixture["n_atoms"]) == len(positions)):
        raise ValueError(
            "the TYK2 fixture disagrees with itself: %d particles in the System, n_atoms %s, %d "
            "positions" % (n_atoms, fixture["n_atoms"], len(positions))
        )
    s = openmm_rfe.RelativeHybridTopologyProtocol.default_settings()
    schedule, states = lambda_schedule(s.lambda_settings.lambda_functions, windows)
    known = set()
    for force in system.getForces():
        if hasattr(force, "getNumGlobalParameters"):
            known.update(
                force.getGlobalParameterName(k) for k in range(force.getNumGlobalParameters())
            )
    missing = sorted(set(states[0]) - known)
    if missing:
        raise ValueError(
            "the TYK2 fixture has no global parameter %s, which OpenFE's lambda schedule sets"
            % ", ".join(missing)
        )
    # 配体原子在杂化体系里的下标：前面连续的一段是配体 A 的原子（按 A 的顺序），只属于 B 的原子排在体系的
    # 最后。这个顺序由下面的电荷核对证实，不是假定的。
    # The indices of the ligand atoms in the hybrid System: the leading contiguous run are the
    # atoms of ligand A (in A's order), and the atoms of B alone sit at the very end of the System.
    # The charge check below confirms this order; it is not assumed.
    alchemical = sorted(int(i) for i in fixture["alchemical_atoms"])
    n_a = edge["mol_a"].GetNumAtoms()
    old_atoms, new_only_atoms = alchemical[:n_a], alchemical[n_a:]
    charges = hybrid_charge_check(
        system, old_atoms, new_only_atoms, edge["charges_a"], edge["charges_b"], edge["mapping"]
    )
    if not charges["ok"]:
        raise ValueError(
            "the ligand charges of the TYK2 fixture are not those of the dataset (largest "
            "deviation %.3g e for %s and %.3g e for %s): the atom order or the data files changed"
            % (
                charges["max_abs_diff_a_e"],
                edge["name_a"],
                charges["max_abs_diff_b_e"],
                edge["name_b"],
            )
        )
    unique_old = [old_atoms[i] for i in range(n_a) if i not in edge["mapping"]]
    hydrogens = [
        system.getParticleMass(h).value_in_unit(mm.unit.dalton)
        for h, atom in zip(old_atoms, edge["mol_a"].GetAtoms(), strict=True)
        if atom.GetSymbol() == "H"
    ]
    return {
        "name": "%s -> %s bound to %s (complex leg)"
        % (edge["name_a"], edge["name_b"], edge["target"]),
        "system_xml": fixture["system_xml"],
        "positions": positions * mm.unit.nanometer,
        "velocities": np.asarray(fixture["velocities_nm_per_ps"], dtype=float),
        "box": np.asarray(fixture["box_nm"], dtype=float),
        "topology": None,
        "lambdas": schedule,
        "states": states,
        "n_atoms": n_atoms,
        "temperature_k": float(s.thermo_settings.temperature.to("kelvin").m),
        "pressure_bar": float(s.thermo_settings.pressure.to("bar").m),
        "timestep_fs": float(s.integrator_settings.timestep.to("femtosecond").m),
        "constraint_tolerance": float(s.integrator_settings.constraint_tolerance),
        "protocol": None,
        "state_a": None,
        "state_b": None,
        "mapping": None,
        "settings": None,
        "factory": None,
        "alchemical_atoms": alchemical,
        # 展示用的杂化结构：元素和键来自数据集的两个配体，坐标是冻结体系里准备好的坐标。
        # The hybrid structure for display: elements and bonds from the two ligands of the
        # dataset, coordinates those prepared in the fixture.
        "ligand": hybrid_ligand_block(
            edge["mol_a"], edge["mol_b"], edge["mapping"], positions[alchemical]
        ),
        "info": {
            "openfe": names["version"],
            "charges": "dataset",
            "padding_nm": None,
            "small_molecule_forcefield": "openff-2.2.1",
            "hydrogen_mass_amu": statistics.median(hydrogens) if hydrogens else None,
            "mapped_atoms": len(edge["mapping"]),
            "atom_classes": {
                "unique_old_atoms": len(unique_old),
                "unique_new_atoms": len(new_only_atoms),
                "core_atoms": len(edge["mapping"]),
                "environment_atoms": n_atoms - len(alchemical),
            },
            "forces": [type(f).__name__ for f in system.getForces()],
            "conventions": system_conventions(system),
            "ligand_charges": charges,
            "prepared_with": (
                "the frozen fixture as it ships with cuPotential v0.3.5: Amber14 + TIP3P + OpenFF "
                "Sage 2.2.1, AM1-BCC charges of the dataset, rhombic dodecahedron, neutralised, "
                "0.15 M salt; prepared at lambda 0.5 of OpenFE's namd schedule at 300 K (not "
                "rebuilt here; see data/tyk2_rbfe/README.upstream.md)"
            ),
        },
        "system_source": (
            "frozen fixture data/tyk2_rbfe of cuPotential v0.3.5 (%s + hybrid ligand %s -> %s); "
            "lambda schedule and thermodynamic settings of OpenFE %s"
            % (edge["target"], edge["name_a"], edge["name_b"], names["version"])
        ),
    }


def build_tyk2_solvent_leg(
    padding_nm: float = 1.7,
    windows: int = 11,
    workdir: str | os.PathLike[str] | None = None,
    compute_platform: str = "cuda",
) -> dict[str, Any]:
    """TYK2 的溶剂那一支：用 OpenFE 把数据集的两个配体搭进水盒子；返回 build_edge 那样的字典。不用 GPU。
    The solvent leg of TYK2: the two ligands of the dataset set up in a water box with OpenFE;
    returns a dict like that of build_edge. No GPU.

    padding_nm, windows, workdir, compute_platform  同 build_edge。 / as in build_edge.

    和蛋白-配体那一支保持一致的地方（一条边的两支必须是同一个变换，差别只在环境）
    What is kept equal to the protein-ligand leg (both legs of an edge have to be the same
    transformation, differing in the environment only):
      * 两个配体：数据集的 SDF 记录，坐标原样，AM1-BCC 电荷原样（molecule_from_record）；搭好之后用
        hybrid_charge_check 核对 System 里的电荷，不相等就停下。
        The two ligands: the SDF records of the dataset, coordinates and AM1-BCC charges as they
        are (molecule_from_record); once built, hybrid_charge_check compares the charges inside
        the System, and a difference stops the run.
      * 原子映射：数据集给的那一个（cupo_targets.TYK2_EDGE_MAPPING），不重新计算。
        The atom map: the one the dataset gives (cupo_targets.TYK2_EDGE_MAPPING), not computed
        anew.
      * 力场 OpenFF 2.2.1、氢质量 3 amu、截断 0.9 nm：OpenFE 的默认值，也是冻结体系用的。
        Force field OpenFF 2.2.1, hydrogen mass 3 amu, cutoff 0.9 nm: OpenFE's defaults and what
        the fixture uses.
      * 非键约定照冻结体系来（system_conventions 从它的 System 里读出）：LJ 的 switching 距离，以及
        CustomNonbondedForce 的长程修正（冻结体系打开了它，OpenFE 默认不开）。搭完再核对一次。
        The nonbonded conventions follow the fixture (system_conventions reads them from its
        System): where the LJ switch starts, and the long-range correction of the
        CustomNonbondedForce (on in the fixture, off by OpenFE's default). Checked once more after
        the build.
      * 离子：中和并加 TYK2_SALT_MOLAR 的 NaCl。
        Ions: neutralised, with TYK2_SALT_MOLAR of NaCl.
    和它不同的只有盒子：这里是立方盒子、水层 padding_nm（菱形十二面体对这么小的体系太窄，见
    _build_openfe_leg）。
    Only the box differs: a cube with a water layer of padding_nm here (a rhombic dodecahedron is
    too narrow for a system this small, see _build_openfe_leg).

    要知道的一点：冻结体系打开的长程修正在融合表达式里是一个"表达式尾部修正"；模拟器（--simulate）不模拟它，
    所以这一支在 --simulate 下 ON 会出错、只跑 OFF（真实插件有这个接口：
    upstream/plugins/openmm/cpp/openmmapi/include/nvopenmm/NonbondedForce.h 的
    addExpressionTailCorrection）。
    One thing to know: the long-range correction the fixture has on becomes an "expression tail
    correction" in the fused expression; the simulator (--simulate) does not emulate it, so under
    --simulate the ON arm of this leg fails and OFF alone runs (the real plugin has an interface
    for it: addExpressionTailCorrection in
    upstream/plugins/openmm/cpp/openmmapi/include/nvopenmm/NonbondedForce.h).

    副作用和异常同 build_edge；另外，电荷或非键约定核对不上时抛 RuntimeError。
    Side effects and exceptions as in build_edge; in addition a RuntimeError when the charge check
    or the check of the conventions fails."""
    warnings.filterwarnings("ignore")
    _openfe_names()
    from openfe import LigandAtomMapping, SmallMoleculeComponent, SolventComponent
    from openff.units import unit as offunit

    edge = tyk2_edge()
    wanted = system_conventions(_tyk2_fixture()[1])
    lig_a = SmallMoleculeComponent.from_rdkit(edge["mol_a"], name=edge["name_a"])
    lig_b = SmallMoleculeComponent.from_rdkit(edge["mol_b"], name=edge["name_b"])
    mapping = LigandAtomMapping(
        componentA=lig_a, componentB=lig_b, componentA_to_componentB=dict(edge["mapping"])
    )
    solvent = SolventComponent(
        positive_ion="Na",
        negative_ion="Cl",
        neutralize=True,
        ion_concentration=TYK2_SALT_MOLAR * offunit.molar,
    )
    leg = _build_openfe_leg(
        lig_a,
        lig_b,
        mapping,
        solvent,
        "%s -> %s in water (solvent leg)" % (edge["name_a"], edge["name_b"]),
        padding_nm,
        "dataset",
        windows,
        workdir,
        compute_platform,
        use_dispersion_correction=wanted["use_dispersion_correction"],
        lj_switch_distance_nm=wanted["lj_switch_distance_nm"],
    )
    built = leg["info"]["conventions"]
    different = [key for key in wanted if built[key] != wanted[key]]
    if different:
        raise RuntimeError(
            "the solvent leg does not follow the nonbonded conventions of the complex leg: "
            + ", ".join("%s %r (complex: %r)" % (k, built[k], wanted[k]) for k in different)
        )
    # 配体 A 的原子在杂化体系里按 A 的顺序连续排列，只属于 B 的原子排在体系的最后（OpenFE 的杂化拓扑）；
    # 所以按下标升序取出的"共有 + 只属于 A"就是 A 的原子顺序。下面的核对同时证实了这一点。
    # The atoms of ligand A sit in the hybrid System contiguously in A's order, and the atoms of
    # B alone at its very end (OpenFE's hybrid topology); the shared and A-only atoms taken in
    # ascending order are therefore A's atoms in A's order. The check below confirms that as well.
    classes = leg["factory"]._atom_classes
    old_atoms = sorted(set(classes["core_atoms"]) | set(classes["unique_old_atoms"]))
    system = mm.XmlSerializer.deserialize(leg["system_xml"])
    charges = hybrid_charge_check(
        system,
        old_atoms,
        sorted(classes["unique_new_atoms"]),
        edge["charges_a"],
        edge["charges_b"],
        edge["mapping"],
    )
    if not charges["ok"]:
        raise RuntimeError(
            "OpenFE did not retain the ligand charges of the dataset in the solvent leg (largest "
            "deviation %.3g e for %s and %.3g e for %s)"
            % (
                charges["max_abs_diff_a_e"],
                edge["name_a"],
                charges["max_abs_diff_b_e"],
                edge["name_b"],
            )
        )
    leg["info"].update(
        ligand_charges=charges,
        ion_concentration_molar=TYK2_SALT_MOLAR,
        neutralized=True,
        matched_to_complex_leg={key: wanted[key] for key in sorted(wanted)},
    )
    leg["system_source"] = (
        "built with OpenFE %s from the ligands %s and %s of "
        "data/tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf (coordinates, AM1-BCC charges "
        "and atom map of the dataset retained)"
        % (leg["info"]["openfe"], edge["name_a"], edge["name_b"])
    )
    return leg


def leg_plan(edge_id: str, legs: str | None = None) -> list[str]:
    """一条边要算哪几支，按运行的顺序；--legs 的值说不通时抛 ValueError。不用 GPU。
    The legs of an edge to compute, in the order they run; raises ValueError for a value of
    --legs that makes no sense. No GPU.

    edge_id  EDGES 的一个键。 / a key of EDGES.
    legs     --legs 的值，逗号分隔（例如 "complex,solvent"）；None = 这条边的全部各支。
             the value of --legs, comma separated ("complex,solvent", for instance); None = every
             leg the edge has.

    返回的顺序总是 LEGS 的顺序（先 complex 后 solvent），和命令行上写的先后无关；重复的名字只算一次。
    The order returned is always that of LEGS (complex first, solvent second) whatever the order
    on the command line; a repeated name counts once."""
    if edge_id not in EDGES:
        raise ValueError("--edge takes %s (got %r)" % (" or ".join(EDGES), edge_id))
    available = EDGES[edge_id]["legs"]
    if legs is None:
        return [leg for leg in LEGS if leg in available]
    asked = list(dict.fromkeys(part.strip() for part in legs.split(",") if part.strip()))
    if not asked or any(leg not in LEGS for leg in asked):
        raise ValueError("--legs takes %s or both (got %r)" % (", ".join(LEGS), legs))
    missing = [leg for leg in asked if leg not in available]
    if missing:
        raise ValueError(
            "the edge %s has no %s leg (it has: %s)"
            % (edge_id, ", ".join(missing), ", ".join(available))
        )
    return [leg for leg in LEGS if leg in asked]


def build_leg(
    edge_id: str, leg: str, args: argparse.Namespace, compute_platform: str
) -> dict[str, Any]:
    """搭建一条边的一支：按 (edge_id, leg) 调用对应的搭建函数；返回 build_edge 那样的字典。不用 GPU。
    Build one leg of an edge: calls the builder that belongs to (edge_id, leg); returns a dict
    like that of build_edge. No GPU.

    edge_id, leg      哪条边的哪一支（leg_plan 给出的组合）。 / which leg of which edge (a
                      combination leg_plan gave).
    args              用到 padding_nm、charges、windows。 / padding_nm, charges and windows are used.
    compute_platform  写进 OpenFE 设置里的平台名，见 build_edge。
                      the platform name stored in the OpenFE settings, see build_edge.

    返回的字典多出 "edge_id" 和 "leg"。 / The returned dict also holds "edge_id" and "leg"."""
    if edge_id == "tyk2" and leg == "complex":
        built = build_tyk2_complex_leg(args.windows)
    elif edge_id == "tyk2":
        built = build_tyk2_solvent_leg(args.padding_nm, args.windows, None, compute_platform)
    else:
        built = build_edge(
            args.padding_nm, args.charges, args.windows, None, compute_platform=compute_platform
        )
    built["edge_id"], built["leg"] = edge_id, leg
    return built


def leg_files(leg: str) -> dict[str, Any]:
    """一支的全部结果文件名（相对于输出目录）。不用 GPU。
    Every result file name of one leg (relative to the output directory). No GPU.

    返回 / returns:
      {"json", "png", "svg", "csv": 文件名 / file names,
       "u_kn": {"off": ..., "on": ...}, "u_kn_partial": {"off": ..., "on": ...}}
    json 是结果；png / svg / csv 是 plot_on_off.plot_fep 写的图和表；u_kn 是采完全部窗口的一路的约化势，
    u_kn_partial 是进行中、或中途停下的一路的。
    json is the result; png / svg / csv are the figure and table plot_on_off.plot_fep writes; u_kn
    holds the reduced potentials of an arm that sampled every window, u_kn_partial those of an arm
    in progress or one that stopped early."""
    stem = os.path.splitext(LEG_PNG_NAME % leg)[0]
    return {
        "json": LEG_JSON_NAME % leg,
        "png": stem + ".png",
        "svg": stem + ".svg",
        "csv": stem + ".csv",
        "u_kn": {engine: U_KN_NAME % (leg, engine) for engine in ("off", "on")},
        "u_kn_partial": {engine: U_KN_PARTIAL_NAME % (leg, engine) for engine in ("off", "on")},
    }


# ==============================================================================================
# 2. 一个窗口的采样，以及哈密顿量一致性检查 / sampling one window, and the Hamiltonian check
# ==============================================================================================
def _known_states(
    context: mm.Context, states: Sequence[Mapping[str, float]]
) -> list[dict[str, float]]:
    """把每个 lambda 状态的参数表裁剪到这个 Context 里确实存在的全局参数；返回新的列表，不修改 states。
    Trim the parameter table of every lambda state to the global parameters this Context has;
    returns a new list and leaves `states` untouched.

    context  已经建好的 Context（ON 或 OFF）。 / a finished Context (ON or OFF).
    states   每个 lambda 状态一个 {全局参数名: 值}，即 build_edge 返回的 "states"。
             one {global parameter name: value} per lambda state, the "states" of build_edge.

    为什么：context.setParameter 遇到 Context 里没有的参数名会抛异常，而 ON（融合力）和 OFF（原来的几个力）
    的 Context 不保证定义了完全相同的一组参数。
    Why: context.setParameter raises for a name the Context does not have, and the ON Context
    (fused force) and the OFF Context (the original forces) are not guaranteed to define exactly
    the same set."""
    known = set(context.getParameters())
    return [{name: value for name, value in state.items() if name in known} for state in states]


def _fuse_converter(method: str, mask: str) -> Callable[[mm.System, ModuleType], mm.Force]:
    """返回给 cc.make_sim(convert=...) 用的转换函数：以给定的分裂和掩码写法融合杂化体系的非键力。
    The converter for cc.make_sim(convert=...): fuses the nonbonded forces of the hybrid System
    with the given splitting and mask form.

    method  "prolate" 或 "pme"：ON 的静电分裂。 / "prolate" or "pme": the electrostatics splitting
            of ON.
    mask    "auto"、"flags" 或 "classes"：相互作用组掩码的写法，见 cupo_alchemy.build_fused_definition。
            "auto", "flags" or "classes": the form of the interaction-group mask, see
            cupo_alchemy.build_fused_definition.
    返回的函数是 convert(system, nv) -> 插件力；它就地修改 system。
    The returned function is convert(system, nv) -> plugin force; it modifies `system` in place."""
    return functools.partial(cupo_alchemy.fuse_hybrid_nonbonded, method=method, mask=mask)


def sampling_plan(prod_ps: float, sample_ps: float, timestep_fs: float) -> tuple[int, int, float]:
    """一个窗口的采样安排：返回 (两次能量重算之间的步数, 样本数, 实际模拟的长度 ps)。不用 GPU。
    The sampling plan of one window: returns (steps between two energy sweeps, number of samples,
    simulated length in ps). No GPU.

    prod_ps      命令行给的每窗口采样长度 (ps)，名义值。
                 production per window from the command line (ps), the nominal value.
    sample_ps    能量重算的间隔 (ps)。 / the interval between energy sweeps (ps).
    timestep_fs  时间步长 (fs)。 / the time step (fs).

    步数和样本数都要取整，而且至少取 2 个样本（估计统计低效因子和 MBAR 都需要），所以实际模拟的长度
    样本数 x 步数 x 步长 不一定等于 prod_ps：例如 --prod-ps 10 --sample-ps 3 实际模拟 9 ps。每 ps 的成本和
    平衡点都按实际长度计算（结果 JSON 的 production_ps_actual），名义值只是命令行上的那个数。
    Steps and samples are whole numbers and at least 2 samples are taken (both the statistical
    inefficiency and MBAR need them), so the simulated length samples x steps x time step need not
    equal prod_ps: --prod-ps 10 --sample-ps 3 simulates 9 ps, for instance. The cost per ps and the
    break-even length are computed from the simulated length (production_ps_actual of the result
    JSON); the nominal value is merely the number on the command line."""
    sample_steps = max(1, int(round(sample_ps / (timestep_fs * 1e-3))))
    n_samples = max(2, int(round(prod_ps / sample_ps)))
    return sample_steps, n_samples, n_samples * sample_steps * timestep_fs * 1e-3


def chunk_statistics(
    chunk_s: Sequence[float], sample_steps: int, timestep_fs: float
) -> dict[str, Any]:
    """一个窗口各计时段的统计：每步耗时的第 5、50、95 百分位数，以及由中位数换算的 ns/day。不用 GPU。
    Statistics over the timed chunks of one window: the 5th, 50th and 95th percentile of the time
    per step, and ns/day from the median. No GPU.

    chunk_s       每个计时段的墙钟时间 (s)；一个计时段 = 两次能量重算之间的 sample_steps 步动力学，以一次
                  getState(getEnergy=True) 收尾。
                  wall time of every timed chunk (s); one chunk = the sample_steps steps of dynamics
                  between two energy sweeps, ended by one getState(getEnergy=True).
    sample_steps  每个计时段的步数。 / steps per chunk.
    timestep_fs   时间步长 (fs)。 / the time step (fs).

    返回 / returns:
      n_chunks                    计时段的个数（= 样本数）。 / the number of chunks (= samples).
      dynamics_ms_per_step_p05, dynamics_ms_per_step_p50, dynamics_ms_per_step_p95
                                  每步耗时 (ms) 的百分位数，定义同 cc.percentile（线性插值）。
                                  percentiles of the time per step (ms), defined as in cc.percentile
                                  (linear interpolation).
      ns_per_day_p50              由 p50 换算的 ns/day。 / ns/day from the p50.
    没有计时段时四个数都是 nan（cc.write_json 写成 null）。
    Without a chunk all four numbers are nan (cc.write_json writes null).

    为什么要它：一个窗口的总时间只是一个数，看不出这个窗口里速度是否稳定。默认每窗口 100 个计时段，p05 和
    p95 是真正的百分位数；计时段少于 40 个时（--quick），它们由最快、最慢的两三段插值得到，基本就是最小值
    和最大值，n_chunks 让读者自己判断。
    Why: the total time of a window is one number and does not show whether the speed was steady
    inside the window. With the default of 100 chunks per window p05 and p95 are real percentiles;
    with fewer than 40 chunks (--quick) they are interpolated between the two or three fastest and
    slowest chunks, in effect the minimum and the maximum, and n_chunks lets a reader judge."""
    ms_per_step = [1000.0 * seconds / sample_steps for seconds in chunk_s]
    median = cc.percentile(ms_per_step, 50.0)
    return {
        "n_chunks": len(ms_per_step),
        "dynamics_ms_per_step_p05": cc.percentile(ms_per_step, 5.0),
        "dynamics_ms_per_step_p50": median,
        "dynamics_ms_per_step_p95": cc.percentile(ms_per_step, 95.0),
        "ns_per_day_p50": cc.ns_per_day(median, timestep_fs) if median > 0.0 else float("nan"),
    }


@contextlib.contextmanager
def _exit_if_stuck(seconds: float | None) -> Iterator[None]:
    """上下文管理器：with 块在 seconds 秒内没有结束，就打印所有线程的调用栈，并以状态 1 结束整个进程。
    A context manager: when the with block has not ended after `seconds` seconds, the stacks of
    all threads are printed and the whole process ends with status 1.

    seconds  允许的最长时间 (s)；None 表示不设上限，with 块照常执行。
             the longest time allowed (s); None sets no limit and the with block simply runs.

    为什么：with 块要是一直不结束（见 SETUP_WATCHDOG_S），无人值守的运行就停在那里。结束进程之后，
    启动脚本可以把同一条命令再运行一次，已经采完的窗口由续跑读回（load_resume_state）。状态 1 属于
    "崩溃"一类，不是表示"结果已经是最终结果"的 3。
    Why: if the with block never ended (see SETUP_WATCHDOG_S), an unattended run would stop right
    there. Once the process has ended, a launcher can run the same command again, and the resume
    reads the finished windows back (load_resume_state). Status 1 belongs to the crashes, not to
    the 3 that means "the results are final".

    用标准库的 faulthandler 实现：它的看门狗线程不需要 Python 解释器配合，所以主线程卡在原生代码里
    也照样触发。调用栈写到 stdout 的文件描述符（日志里就在最后一条正常输出之后），不写 stderr：第一次
    使用期间 stderr 被 cc.capture_plugin_stderr 接走了。stdout 没有文件描述符时（例如被 pytest 接管），
    看门狗装不上，with 块照常执行，只是没有这层保护。
    Implemented with faulthandler of the standard library: its watchdog thread needs no help from
    the Python interpreter and fires even while the main thread is stuck inside native code.
    The stacks go to the file descriptor of stdout (in a log right after the last regular
    line) and not to stderr, which cc.capture_plugin_stderr holds during the first use. When stdout
    has no file descriptor (taken over by pytest, for instance) the watchdog cannot be armed and
    the with block runs as usual, just without this protection."""
    armed = False
    if seconds is not None:
        try:
            sys.stdout.flush()
            faulthandler.dump_traceback_later(seconds, exit=True, file=sys.stdout)
            armed = True
        except Exception:  # noqa: BLE001  (没有文件描述符的 stdout 等 / a stdout without a descriptor ...)
            pass
    try:
        yield
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()


def continue_prepared_start(
    system: mm.System,
    positions_nm: np.ndarray,
    velocities_nm_per_ps: np.ndarray,
    box_nm: np.ndarray,
    plat: cc.Plat,
    equil_steps: int,
    seed: int,
    temperature_k: float,
    pressure_bar: float,
    parameters: Mapping[str, float],
) -> cc.StartState:
    """从一个已经准备好的状态（坐标、速度、盒子）出发，在原版 OpenMM 上做 NPT 平衡；返回 cc.StartState。用 GPU。
    Equilibrate under NPT on stock OpenMM, starting from a state that is prepared already
    (positions, velocities, box); returns a cc.StartState. Uses the GPU.

    参数 / parameters:
      system                杂化 System；不会被修改（用的是它的副本）。
                            the hybrid System; it is not modified (a copy is used).
      positions_nm, velocities_nm_per_ps, box_nm
                            起点：(原子数, 3) 的坐标 (nm) 和速度 (nm/ps)，(3, 3) 的盒矢量 (nm)。
                            the start: positions (nm) and velocities (nm/ps) of shape (n_atoms, 3),
                            box vectors (nm) of shape (3, 3).
      plat                  cc.pick_platform 的返回值。 / what cc.pick_platform returned.
      equil_steps           平衡的步数，每步 2 fs。 / steps of equilibration at 2 fs each.
      seed                  恒压器和积分器的随机种子。 / random seed of barostat and integrator.
      temperature_k, pressure_bar
                            温度 (K) 和压强 (bar)。 / temperature (K) and pressure (bar).
      parameters            这个窗口的 lambda 状态 {全局参数名: 值}。
                            the lambda state of this window, {global parameter name: value}.

    这是 cc.prepare_start 的另一种起法，其余完全相同：去掉恒压器的 System 副本、原版的 MonteCarloBarostat、
    LangevinMiddleIntegrator（2 fs、摩擦 cc.FRICTION_PER_PS、约束容差 cc.CONSTRAINT_TOLERANCE）、结束时取出
    状态并检查势能是有限数。不同的只有两处：不做能量最小化，速度不重新随机生成而是接着用给定的。
    cc.prepare_start 没有"带着速度和盒子出发"的入口，所以在这里另写。
    A second way into what cc.prepare_start does, the rest being identical: a copy of the System
    without barostats, a stock MonteCarloBarostat, LangevinMiddleIntegrator (2 fs, friction
    cc.FRICTION_PER_PS, constraint tolerance cc.CONSTRAINT_TOLERANCE), the state read at the end
    and its potential energy checked to be finite. Two things differ: there is no energy
    minimisation, and the velocities are not drawn anew but carried on. cc.prepare_start has no
    entry that starts from velocities and a box, hence this function.

    为什么不最小化：起点是一段 MD 的末态，没有原子重叠；最小化会把它冷却下来，接着用的速度就不再和坐标相配。
    换到这个窗口的 lambda 状态改变的只是配体的相互作用（softcore），2 fs 的步长足以让它松弛。
    Why no minimisation: the start is the final state of an MD run and has no overlapping atoms; a
    minimisation would quench it, and the velocities carried on would no longer belong to the
    coordinates. Changing to the lambda state of this window alters the interactions of the
    ligand only (soft-core), which a 2 fs step relaxes.

    返回的 StartState 和 cc.prepare_start 的一样（坐标折回周期盒，system_xml 是不含恒压器的 System）；info 多出
    "minimized": False 和 "velocities": "continued"。
    The StartState returned is that of cc.prepare_start (positions wrapped into the periodic box,
    system_xml the System without a barostat); info also holds "minimized": False and
    "velocities": "continued".
    异常 / raises: RuntimeError：平衡结束时势能不是有限数。
                   RuntimeError when the potential energy at the end is not finite.
    副作用 / side effect: 在 plat 的设备上创建一个原版 OpenMM 的 Context，返回前释放。
                          creates a stock OpenMM Context on the device of plat and releases it
                          before returning."""
    box = [mm.Vec3(*row) for row in np.asarray(box_nm, dtype=float)]
    base = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    cc.strip_barostats(base)
    base.setDefaultPeriodicBoxVectors(*box)
    base_xml = mm.XmlSerializer.serialize(base)
    work = mm.XmlSerializer.deserialize(base_xml)
    barostat = mm.MonteCarloBarostat(
        pressure_bar * mm.unit.bar, temperature_k * mm.unit.kelvin, cc.BAROSTAT_FREQUENCY
    )
    barostat.setRandomNumberSeed(seed)
    work.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        temperature_k * mm.unit.kelvin,
        cc.FRICTION_PER_PS / mm.unit.picosecond,
        2.0 * mm.unit.femtoseconds,
    )
    integrator.setRandomNumberSeed(seed)
    integrator.setConstraintTolerance(cc.CONSTRAINT_TOLERANCE)
    context = mm.Context(work, integrator, plat.platform, plat.properties)
    try:
        context.setPeriodicBoxVectors(*box)
        context.setPositions(np.asarray(positions_nm, dtype=float) * mm.unit.nanometer)
        context.setVelocities(
            np.asarray(velocities_nm_per_ps, dtype=float) * (mm.unit.nanometer / mm.unit.picosecond)
        )
        for name, value in parameters.items():
            context.setParameter(name, value)
        t0 = time.perf_counter()
        integrator.step(equil_steps)
        state = context.getState(
            getPositions=True, getVelocities=True, getEnergy=True, enforcePeriodicBox=True
        )
        seconds = time.perf_counter() - t0
    finally:
        # 现在就释放这个 Context 占的显存，后面要建的 Context 才不会和它挤在一起。
        # Release the GPU memory of this Context now, so that the Contexts built later do not
        # share the device with it.
        del context, integrator
    energy = state.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    if not math.isfinite(energy):
        raise RuntimeError(
            "the equilibration on stock OpenMM diverged (potential energy %r)" % energy
        )
    final_box = np.array(
        [
            [c.value_in_unit(mm.unit.nanometer) for c in vector]
            for vector in state.getPeriodicBoxVectors()
        ]
    )
    return cc.StartState(
        positions=np.array(state.getPositions(asNumpy=True).value_in_unit(mm.unit.nanometer)),
        velocities=np.array(
            state.getVelocities(asNumpy=True).value_in_unit(mm.unit.nanometer / mm.unit.picosecond)
        ),
        box=final_box,
        system_xml=base_xml,
        n_atoms=base.getNumParticles(),
        info={
            "ensemble": "npt",
            "equil_steps": equil_steps,
            "prepare_seconds": round(seconds, 2),
            "box_nm": [round(float(x), 4) for x in cc.perpendicular_widths_nm(final_box)],
            "potential_energy_kj_mol": energy,
            "minimized": False,
            "velocities": "continued",
        },
    )


def prepare_window_start(
    system: mm.System,
    edge: Mapping[str, Any],
    index: int,
    plat: cc.Plat,
    args: argparse.Namespace,
) -> cc.StartState:
    """窗口 index 的共同起点：在原版 OpenMM 上、在这个窗口自己的 lambda 状态上做 NPT 平衡。用 GPU。
    The common start of window `index`: an NPT equilibration on stock OpenMM at the lambda state
    of this very window. Uses the GPU.

    system  这一支的杂化 System（由 edge["system_xml"] 反序列化；不会被修改）。
            the hybrid System of the leg (deserialised from edge["system_xml"]; not modified).
    edge    搭建函数返回的字典，见 build_edge。 / the dict a builder returned, see build_edge.
    index   窗口序号，从 0 数；随机种子是 args.seed + index。
            the window number, counted from 0; the random seed is args.seed + index.
    plat    cc.pick_platform 的返回值。 / what cc.pick_platform returned.
    args    用到 equil_ps、seed。 / equil_ps and seed are used.

    两种起法，看这一支带不带速度 / two ways in, depending on whether the leg carries velocities:
      * 不带（OpenFE 刚搭好的体系）：cc.prepare_start —— 先最小化，随机生成速度，再平衡。
        without (a System fresh from OpenFE): cc.prepare_start - minimise, draw velocities,
        equilibrate.
      * 带（TYK2 的冻结体系，已经准备好）：continue_prepared_start —— 从它的坐标、速度、盒子接着平衡。
        with (the frozen TYK2 fixture, prepared already): continue_prepared_start - the
        equilibration carries on from its positions, velocities and box.
    两种都用 2 fs 的步长平衡 args.equil_ps，都在原版 OpenMM 上：两路共用这一个起点（原因见 cc.prepare_start）。
    Both equilibrate for args.equil_ps with a 2 fs step and both run on stock OpenMM: the two arms
    share this one start (cc.prepare_start gives the reasons)."""
    # --equil-ps 换算成步数：平衡固定用 2 fs 的步长。
    # --equil-ps in steps: the equilibration always uses a 2 fs step.
    equil_steps = int(round(args.equil_ps / 0.002))
    if edge.get("velocities") is None:
        return cc.prepare_start(
            system,
            edge["positions"],
            plat,
            ensemble="npt",
            equil_steps=equil_steps,
            seed=args.seed + index,
            temperature_k=edge["temperature_k"],
            pressure_bar=edge["pressure_bar"],
            parameters=edge["states"][index],
            log=None,
        )
    return continue_prepared_start(
        system,
        edge["positions"].value_in_unit(mm.unit.nanometer),
        edge["velocities"],
        edge["box"],
        plat,
        equil_steps,
        args.seed + index,
        edge["temperature_k"],
        edge["pressure_bar"],
        edge["states"][index],
    )


def _graph_counters(integrator: Any) -> dict[str, int]:
    """nv 积分器的整步 graph 计数 {"wholeStepGraphCaptureCount", "wholeStepGraphReplayCount"}；原版积分器
    没有这两个计数，返回空字典。
    The whole-step graph counters of the nv integrator, {"wholeStepGraphCaptureCount",
    "wholeStepGraphReplayCount"}; an empty dict for the stock integrator, which has none.

    键名由方法名去掉开头的 "get"、首字母改成小写得到：getWholeStepGraphReplayCount 变成
    wholeStepGraphReplayCount。
    A key is the method name without its leading "get" and with a lower-case first letter:
    getWholeStepGraphReplayCount becomes wholeStepGraphReplayCount."""
    counters: dict[str, int] = {}
    for key in ("getWholeStepGraphCaptureCount", "getWholeStepGraphReplayCount"):
        getter = getattr(integrator, key, None)  # 只有 nv 积分器有 / the nv integrator only
        if getter is not None:
            counters[key[3].lower() + key[4:]] = int(getter())
    return counters


class SharedContext:
    """一路在一支里共用的那一个 Context：建一次，逐个窗口换上那个窗口的状态（--contexts shared）。
    The one Context an arm keeps for a whole leg: built once and given the state of each window in
    turn (--contexts shared).

    用法（run_window 和 run_leg）/ how it is used (run_window and run_leg):
      acquire(start, index)  返回活着的 Context；没有的话先建一个，并把一次性的开销计好时。
                             returns the live Context; builds one first when there is none, timing
                             its one-off cost.
      take_one_off()         取走刚建的那个 Context 的一次性开销记录（每个记录只能取一次）；没有新建过
                             时返回 None。run_leg 把第一份记进这一路的 one_off_s，以后的记进
                             one_off_repeats。
                             hands over the one-off record of a Context that was just built (each
                             record once); None when none was built. run_leg stores the first as
                             one_off_s of the arm and any later one under one_off_repeats.
      discard()              释放 Context。出错之后必须调用：出过错的 Context 不再用来采样。
                             releases the Context. Required after a failure: a Context that failed
                             is not sampled from again.
    属性 / attributes:
      sim               活着的 cc.Sim，没有时是 None。 / the live cc.Sim, None when there is none.
      states            每个 lambda 状态的参数表，已经裁剪到这个 Context 有的参数（_known_states）。
                        the parameter table of every lambda state, trimmed to the parameters this
                        Context has (_known_states).
      plugin_convolution  插件第一次使用时选的倒易空间后端（见 run_window）；OFF 和模拟器是 None。
                        the reciprocal-space back end the plugin chose at first use (see
                        run_window); None for OFF and the simulator.
      windows_served    活着的 Context 已经采完了几个窗口。run_leg 用它判断一次出错值不值得换一个新的
                        Context 再试（retry_with_fresh_context）。
                        how many windows the live Context has finished. run_leg uses it to decide
                        whether a failure is worth another try with a fresh Context
                        (retry_with_fresh_context).
      contexts_built    这个对象一共建过几个 Context。 / how many Contexts this object has built.

    一次性的开销分三段计时（ONE_OFF_PARTS）：建 Context（cc.make_sim）；第一次使用（一步 step(1) 加一次取
    能量：插件的设备端准备推迟到这里才做，带融合表达式时包括表达式的设备端准备，并在这里选倒易空间的
    后端，见 run_window 的 first_use_s）；第一遍对全部状态的能量重算（单独的一段，这样能量路径上第一次
    求值的开销不会算到之后计时的各遍头上）。
    The one-off cost is timed in three parts (ONE_OFF_PARTS): creating the Context (cc.make_sim);
    the first use (one step(1) plus one energy read: the plugin defers its device set-up to this
    point, which with the fused expression includes the device side of the expression, and it
    chooses its reciprocal-space back end here; see first_use_s of run_window); the first energy
    sweep over all states (a part of its own, so that what the first evaluation on the energy
    path costs is not charged to the timed sweeps after it).

    随机种子：Context 用 args.seed + (建它时所在的窗口序号)，所以第一个 Context 和 per-window 做法的第一个
    窗口用同一个种子，重建的 Context 不会重复前一个的随机数序列。同一个 Context 里，后面的窗口接着用它的
    随机数序列。
    The random seed: a Context uses args.seed + (the index of the window it was built in), so the
    first Context has the seed of the first window of the per-window mode and a rebuilt Context
    does not repeat the random numbers of its predecessor. Later windows of one Context carry on
    with its sequence of random numbers."""

    def __init__(
        self,
        engine: str,
        plat: cc.Plat,
        nv: ModuleType,
        edge: Mapping[str, Any],
        args: argparse.Namespace,
        factory: Callable[..., cc.Sim] | None = None,
    ) -> None:
        """engine、plat、nv、edge、args 同 run_window；factory 是建 cc.Sim 的函数，None（默认）= cc.make_sim
        （测试里换成假的）。
        engine, plat, nv, edge and args as in run_window; factory is the function that builds a
        cc.Sim, None (the default) = cc.make_sim (replaced by a fake in the tests)."""
        self.engine = engine
        self.plat = plat
        self.nv = nv
        self.edge = edge
        self.args = args
        self.factory = cc.make_sim if factory is None else factory
        self.sim: cc.Sim | None = None
        self.states: list[dict[str, float]] = []
        self.plugin_convolution: dict[str, Any] | None = None
        self.windows_served = 0
        self.contexts_built = 0
        self._one_off: dict[str, Any] | None = None

    def acquire(self, start: cc.StartState, index: int) -> cc.Sim:
        """返回活着的 Context；没有时用窗口 index 的起点 start 建一个，并给一次性的开销计时。用 GPU。
        Return the live Context; when there is none, build one from `start`, the start of window
        `index`, and time its one-off cost. Uses the GPU.

        新建之后，Context 停在"从 start 走了一步"的状态上；run_window 随后总是把它换回 start，所以每个窗口
        都从自己的起点出发，和 Context 是不是刚建的无关。
        After a build the Context sits one step away from `start`; run_window always moves it back
        to `start` next, so every window begins at its own start whether or not the Context was
        just built."""
        if self.sim is not None:
            return self.sim
        edge, args = self.edge, self.args
        clock = time.perf_counter
        kT = cupo_alchemy.GAS_CONSTANT_KJ_MOL_K * edge["temperature_k"]
        # ---- 建 Context / the Context ----
        # 设置同 run_window 的 per-window 分支（那里有每一项的说明）。
        # The settings of the per-window branch of run_window, which explains each of them.
        t0 = clock()
        self.sim = self.factory(
            start,
            self.engine,
            self.plat,
            self.nv,
            ensemble="npt",
            temperature_k=edge["temperature_k"],
            pressure_bar=edge["pressure_bar"],
            timestep_fs=edge["timestep_fs"],
            seed=args.seed + index,
            method=args.method,
            convert=_fuse_converter(args.method, args.mask) if self.engine == "on" else None,
            constraint_tolerance=edge["constraint_tolerance"],
            parameters=edge["states"][index],
            com_frequency=0,
            log=None,
        )
        context_s = clock() - t0
        sim = self.sim
        self.states = _known_states(sim.context, edge["states"])
        # ---- 第一次使用 / first use ----
        # 只在这一段接住 stderr，原因见 run_window。 / stderr is captured for this phase only;
        # run_window gives the reason.
        t0 = clock()
        with cc.capture_plugin_stderr() as captured:
            sim.integrator.step(1)
            sim.context.getState(getEnergy=True)
        first_use_s = clock() - t0
        self.plugin_convolution = cc.parse_convolution_selection(captured.text)
        # ---- 第一遍能量重算 / the first energy sweep ----
        t0 = clock()
        cupo_alchemy.reduced_potentials(
            sim.context, self.states, self.states[index], kT, edge["pressure_bar"]
        )
        first_sweep_s = clock() - t0
        self.contexts_built += 1
        self.windows_served = 0
        self._one_off = {
            "context_s": context_s,
            "first_use_s": first_use_s,
            "first_sweep_s": first_sweep_s,
            "total_s": context_s + first_use_s + first_sweep_s,
            "window": index,
            "kind": "measured once: the Context this arm keeps for the whole leg",
        }
        return sim

    def take_one_off(self) -> dict[str, Any] | None:
        """取走还没有被取走的一次性开销记录；没有时返回 None。记录的键：ONE_OFF_PARTS、total_s（三段之和）、
        window（建 Context 时所在的窗口序号）、kind。
        Hand over the one-off record that has not been taken yet; None when there is none. Its
        keys: ONE_OFF_PARTS, total_s (their sum), window (the index of the window the Context was
        built in) and kind."""
        record, self._one_off = self._one_off, None
        return record

    def discard(self) -> None:
        """释放活着的 Context（连同它占的显存）；没有时什么也不做。已经计好的一次性开销记录不受影响：那笔
        时间已经付了。
        Release the live Context (with its GPU memory); nothing happens when there is none. A
        one-off record that is complete stays: that time was spent."""
        sim, self.sim = self.sim, None
        self.states = []
        self.windows_served = 0
        if sim is not None:
            sim.close()


def retry_with_fresh_context(
    shared: bool, windows_served: int, retries_used: int, error: BaseException
) -> bool:
    """一个窗口出错之后，要不要换一个新的 Context 再试一次。不用 GPU。
    Whether a window that failed is tried once more with a fresh Context. No GPU.

    shared          这一次运行是不是 --contexts shared。 / whether this run uses --contexts shared.
    windows_served  出错的那个 Context 在这之前已经采完了几个窗口。
                    how many windows the Context that failed had finished before.
    retries_used    这个窗口已经这样重试过几次。 / how often this window was retried like this.
    error           抛出的异常。 / the exception that was raised.

    只在下面三条都成立时重试：是共用的 Context；它在出错之前至少采完过一个窗口（刚建好就出错的不重试：
    再建一个，用的还是同一个起点、同样的设置）；重试次数没有用完（SHARED_CONTEXT_RETRIES）。预检查的拒绝
    （cc.CupoRefusal）不重试：那是确定性的。
    A retry requires all three: the Context is a shared one; it had finished at least one window
    before it failed (a failure right after the build is not retried: a Context built again would
    start from the same state with the same settings); the retries are not used up
    (SHARED_CONTEXT_RETRIES). A refusal of a pre-check (cc.CupoRefusal) is never retried: it is
    deterministic."""
    return (
        shared
        and windows_served > 0
        and retries_used < SHARED_CONTEXT_RETRIES
        and not isinstance(error, cc.CupoRefusal)
    )


def file_one_off(book: dict[str, Any], record: Mapping[str, Any] | None) -> None:
    """把一个 Context 的一次性开销记进这一路的账里：第一份记为 one_off_s，之后的追加到 one_off_repeats。
    File the one-off cost of a Context in the books of an arm: the first as one_off_s, any later
    one appended to one_off_repeats.

    book    {"one_off_s": 记录或 None, "one_off_repeats": [记录, ...]}，就地修改。
            {"one_off_s": a record or None, "one_off_repeats": [record, ...]}, modified in place.
    record  SharedContext.take_one_off() 的返回值；None 时什么也不做。
            what SharedContext.take_one_off() returned; None does nothing.

    为什么分开记：time_to_solution 的模型里每一路只有"一次"一次性的开销；因为出错或续跑而重建的 Context 是
    这一次运行多付的，照实记录，但不混进那个数。
    Why they are kept apart: the model of time_to_solution has ONE one-off cost per arm; a Context
    rebuilt after a failure or by a resumed run is something this run paid on top, recorded
    faithfully but not mixed into that number."""
    if record is None:
        return
    if book.get("one_off_s") is None:
        book["one_off_s"] = dict(record)
    else:
        book.setdefault("one_off_repeats", []).append(dict(record))


def run_window(
    start: cc.StartState,
    engine: str,
    plat: cc.Plat,
    nv: ModuleType,
    edge: Mapping[str, Any],
    index: int,
    args: argparse.Namespace,
    shared: SharedContext | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在窗口 index 上用 engine 做 NPT 采样：返回约化势矩阵和这个窗口的计时。用 GPU。
    Sample window `index` with `engine` under NPT: returns the reduced potentials and the timings
    of this window. Uses the GPU.

    参数 / parameters:
      start     这个窗口平衡后的起点，两路共用。
                the equilibrated start of this window, shared by both arms.
      engine    "off"：原版 OpenMM；"on"：cuPotential（融合力）。
                "off": stock OpenMM; "on": cuPotential (the fused force).
      plat, nv  cc.pick_platform 和 cc.load_plugin 的返回值。
                what cc.pick_platform and cc.load_plugin returned.
      edge      搭建函数返回的字典，见 build_edge。 / the dict a builder returned, see build_edge.
      index     窗口序号，从 0 数。 / the window number, counted from 0.
      args      用到 method、mask、seed、sample_ps、prod_ps、warmup、thermal_warmup_s。
                method, mask, seed, sample_ps, prod_ps, warmup and thermal_warmup_s are used.
      shared    None（--contexts per-window）：本函数为这个窗口新建一个 Context，结束时释放，随机种子是
                args.seed + index。给了 SharedContext（--contexts shared）：用它的 Context，结束时不释放。
                None (--contexts per-window): this function builds a Context for this window and
                releases it at the end; the random seed is args.seed + index. A SharedContext
                (--contexts shared): its Context is used and left alive at the end.

    一个窗口依次经过下面几段；除了最后的计时循环，都不计入 dynamics_s 和 energy_s
    A window goes through the phases below; all but the timed loop at the end count towards
    neither dynamics_s nor energy_s:
      context_s         [per-window] cc.make_sim：建 System、创建 Context、写入起点。
                        [per-window] cc.make_sim: building the System, creating the Context,
                        writing the start.
      first_use_s       [per-window] 第一步 step(1) 加一次 getState(getEnergy=True)。插件的设备端准备推迟到
                        第一次求力才做（upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/
                        CudaNonbondedKernels.cu 的 setupDevice）：带融合表达式的 ON 在这里实例化
                        表达式、建立原子对的工作区（表达式的代码在建工作区时链接，见
                        upstream/include/cupo/pair.h），并给倒易空间的两种后端计时、选出一种。它打印到
                        stderr 的那几行在这一段里被接住，解析成 plugin_convolution，然后原样写回
                        stderr。这一段在你的 GPU 上要多久，记在每次运行的结果 JSON 里。
                        [per-window] the first step, step(1), plus one getState(getEnergy=True). The
                        plugin defers its device set-up to the first force evaluation (setupDevice
                        in upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/
                        CudaNonbondedKernels.cu): ON with the fused expression instantiates the
                        expression and creates the pair workspace here (the code of the expression
                        is linked when the workspace is created, see upstream/include/cupo/pair.h)
                        and times two reciprocal-space back ends to choose one. The lines it prints
                        to stderr are captured during this phase, parsed into plugin_convolution and
                        written back to stderr unchanged. How long this phase takes on your GPU is
                        recorded in the result JSON of every run.
      state_switch_s    [shared] 把共用的 Context 换到这个窗口：setParameter 设好这个窗口的每个 lambda 参数，
                        再用 cc.set_state 写入起点的盒子、坐标、速度。Context
                        是这一次才建的话，它的一次性开销由 SharedContext 计时，不记在窗口上。
                        [shared] moving the shared Context to this window: setParameter for every
                        lambda parameter of the window, then cc.set_state writes box, positions and
                        velocities of the start. When the
                        Context is built in this very call, its one-off cost is timed by
                        SharedContext and not recorded with the window.
      warmup_s          预热：args.warmup 步，加一次 getState（per-window 时第一步已经算在 first_use_s 里，
                        这里是余下的 args.warmup - 1 步）。
                        the warm-up: args.warmup steps and one getState (with per-window the first
                        step is in first_use_s already, and the remaining args.warmup - 1 are here).
      thermal_warmup_s  热身：和计时循环一样的整段动力学（每段 sample_steps 步 + 一次 getState），一直跑到
                        满 args.thermal_warmup_s 秒为止。两路相同；原因见 THERMAL_WARMUP_S。
                        the thermal warm-up: whole chunks of dynamics as in the timed loop
                        (sample_steps steps + one getState each) until args.thermal_warmup_s seconds
                        have passed. The same in both arms; THERMAL_WARMUP_S gives the reason.
      first_sweep_s     不计时的一遍能量重算（对全部状态），让能量路径上的一次性开销留在计时循环之外。
                        per-window 时这是这个 Context 的第一遍；shared 时第一遍已经在建 Context 时做过，这里
                        是这个窗口自己的一遍，记下来是为了看得见换窗口之后有没有新的一次性开销。
                        one untimed energy sweep over all states, which keeps one-off costs of the
                        energy path outside the timed loop. With per-window this is the first sweep of
                        the Context; with shared that one happened when the Context was built, and
                        this is the window's own, recorded so that a one-off cost after a state
                        switch would show.
      计时循环 / the timed loop
                        n_samples 次：sample_steps 步动力学（一个计时段），接着对全部状态做一遍能量重算
                        （MBAR 需要），两部分分别计时。动力学以一次 getState(getEnergy=True) 收尾：GPU 是
                        异步执行的，取能量会等它算完，这是读表之前的同步点；这一次能量计算算在动力学里，
                        两路一样。
                        n_samples times: sample_steps steps of dynamics (one chunk) followed by one
                        energy sweep over all states (which MBAR needs), the two parts timed
                        separately. The dynamics ends with one getState(getEnergy=True): the GPU runs
                        asynchronously, and reading the energy waits for it to finish, which makes it
                        the synchronisation point before the clock is read; that one energy
                        evaluation counts towards the dynamics, in both arms alike.

    返回 / returns (u, info):
      u     float64 数组，形状 (n_samples, 状态数)。第 j 行是第 j 个样本的构型在每个 lambda 状态下的约化势，
            单位 kT（定义见 cupo_alchemy.reduced_potentials）。
            a float64 array of shape (n_samples, n_states). Row j holds the reduced potentials of
            the configuration of sample j in every lambda state, in units of kT (defined in
            cupo_alchemy.reduced_potentials).
      info  lambda               这个窗口的 lambda / the lambda of this window
            contexts             "shared" 或 "per-window"：这个窗口是怎么采的 / how this window was
                                 sampled
            context_s, first_use_s, state_switch_s, warmup_s, first_sweep_s, thermal_warmup_s
                                 上面各段的墙钟时间 (s)；不发生的那一段是 0.0 / wall time of the
                                 phases above (s); 0.0 for a phase that does not happen
            setup_s              这个窗口自己付的启动时间 (s) = SETUP_PARTS 各段之和。热身不算在内：它是
                                 本 benchmark 加给两路的同样长的一段，不是引擎的启动开销。shared 时也不含
                                 Context 的一次性开销（记在这一路的 one_off_s 里）
                                 the set-up time this window paid itself (s) = the sum over
                                 SETUP_PARTS. The thermal warm-up is not part of it: it is a stretch
                                 of equal length this benchmark adds to both arms, not a start-up
                                 cost of the engine. With shared the one-off cost of the Context is
                                 not in it either (it is recorded as one_off_s of the arm)
            dynamics_s           各计时段的动力学时间之和 (s) / dynamics time summed over the chunks (s)
            energy_s             各次能量重算的时间之和 (s) / time of the energy sweeps, summed (s)
            n_samples            样本数，见 sampling_plan / the number of samples, see sampling_plan
            ns_per_day           模拟的总时长除以 dynamics_s，换算成 ns/day
                                 the simulated time divided by dynamics_s, in ns/day
            energy_ms_per_sweep  对全部状态算一遍的平均时间 (ms) = 1000 x energy_s / n_samples
                                 mean time of one sweep over all states (ms)
            n_chunks, dynamics_ms_per_step_p05, dynamics_ms_per_step_p50, dynamics_ms_per_step_p95,
            ns_per_day_p50       各计时段的统计，见 chunk_statistics / statistics over the chunks, see
                                 chunk_statistics
            timed_window_unix    [开始, 结束]，Unix 秒（time.time()）：计时循环的起止。run_leg 把它交给
                                 cc.GpuSampler.summary(window=...)，GPU 的统计就只用这一段里的读数
                                 [start, end] in Unix seconds (time.time()): the timed loop. run_leg
                                 hands it to cc.GpuSampler.summary(window=...), so that the GPU
                                 statistics use the readings of this section only
            finite               u 的每个元素都是有限数。False 说明模拟发散了，这个窗口的计时没有意义；
                                 run_leg 按出错处理
                                 every element of u is finite. False means the simulation diverged and
                                 the timings of this window mean nothing; run_leg treats it as a
                                 failure
            plugin_convolution   插件第一次使用时选了哪种倒易空间后端（cc.parse_convolution_selection 的
                                 结果）；插件没有打印这一行时是 None（OFF、模拟器）
                                 which reciprocal-space back end the plugin chose at first use (the
                                 result of cc.parse_convolution_selection); None when the plugin
                                 printed no such line (OFF, the simulator)
            notes                cc.make_sim 的记录：实际用的力、积分器、恒压器、精度
                                 the notes of cc.make_sim: the force, integrator, barostat and
                                 precision really used
            wholeStepGraphCaptureCount, wholeStepGraphReplayCount
                                 nv 积分器的整步 graph 计数在这个窗口里的增量（shared 时计数器属于整个
                                 Context，所以取这个窗口前后的差）；用原版积分器时没有这两个键
                                 the increase of the whole-step graph counters of the nv integrator
                                 during this window (with shared the counters belong to the whole
                                 Context, hence the difference across the window); absent with the
                                 stock integrator
      run_leg 之后再往 info 里加 gpu、gpu_quiet_check、disturbed、host、attempts。
      run_leg adds gpu, gpu_quiet_check, disturbed, host and attempts to info afterwards.

    副作用 / side effects:
        per-window：创建一个 Context，返回或抛异常之前一定释放它。shared：Context 留给下一个窗口；本函数里
        一旦抛出异常就把它丢掉（SharedContext.discard），出过错的 Context 不再用来采样。启动阶段由
        _exit_if_stuck 看着，超过 SETUP_WATCHDOG_S + args.thermal_warmup_s 秒就结束进程；计时循环也一样，
        上限由热身时实测的速度估出（见函数体里的说明）。
        per-window: creates one Context and always releases it before returning or raising. shared:
        the Context stays for the next window; any exception inside this function discards it
        (SharedContext.discard), and a Context that failed is not sampled from again. The set-up is
        watched by _exit_if_stuck, which ends the process after
        SETUP_WATCHDOG_S + args.thermal_warmup_s seconds; so is the timed loop, with a limit
        estimated from the speed measured during the thermal warm-up (see the comment in the body).

    为什么把启动拆开计时：启动里的各段不是一回事 —— 建 Context（cc.make_sim）是一段，第一次使用是另一段，
    因为插件的设备端准备推迟到第一次求力才做（见上面的 first_use_s）。把各段
    分开记，结果文件才说得清这笔时间花在哪里；report() 据此给出两种 Context 用法下各自的平衡点
    （time_to_solution）。
    Why the set-up is timed in parts: its parts are different things - building the Context
    (cc.make_sim) is one, the first use another, because the plugin defers its device set-up to
    the first force evaluation (see first_use_s above).
    Only with the parts recorded separately can a result file say where the time goes;
    report() derives from them the break-even length for each way of using Contexts
    (time_to_solution)."""
    # 两次能量重算之间的步数和样本数（sampling_plan）。 / steps between two sweeps and the number of
    # samples (sampling_plan).
    sample_steps, n_samples, _ = sampling_plan(args.prod_ps, args.sample_ps, edge["timestep_fs"])
    # kT 的单位是 kJ/mol，和 OpenMM 给出的能量一致。 / kT in kJ/mol, the unit of OpenMM's energies.
    kT = cupo_alchemy.GAS_CONSTANT_KJ_MOL_K * edge["temperature_k"]
    clock = time.perf_counter
    sim = None
    try:
        with _exit_if_stuck(SETUP_WATCHDOG_S + max(0.0, args.thermal_warmup_s)):
            if shared is None:
                # ---- per-window：建 Context / per-window: the Context ----
                # 两路用同一套积分设置。温度、压强、步长、约束容差取 OpenFE 的设置（edge 里的值）；恒温器的
                # 摩擦系数和恒压器的间隔用 cc.make_sim 的默认值（1/ps、每 25 步），和 OpenFE 的默认设置相同
                # （对照过 openfe 1.13.0）。com_frequency=0：OpenFE 的杂化 System 不带 CMMotionRemover（它的
                # remove_com 默认是 False），所以两路都不去质心；TYK2 的冻结体系自带的那一个也因此被去掉。
                # Both arms get the same integration settings. Temperature, pressure, time step and
                # constraint tolerance are OpenFE's (the values in `edge`); thermostat friction and
                # barostat interval are the defaults of cc.make_sim (1/ps, every 25 steps), which
                # equal OpenFE's defaults (compared with openfe 1.13.0). com_frequency=0: OpenFE's
                # hybrid System has no CMMotionRemover (its remove_com defaults to False), so
                # neither arm removes centre-of-mass motion; the one the frozen TYK2 fixture
                # carries is removed for the same reason.
                t0 = clock()
                sim = cc.make_sim(
                    start,
                    engine,
                    plat,
                    nv,
                    ensemble="npt",
                    temperature_k=edge["temperature_k"],
                    pressure_bar=edge["pressure_bar"],
                    timestep_fs=edge["timestep_fs"],
                    seed=args.seed + index,
                    method=args.method,
                    convert=_fuse_converter(args.method, args.mask) if engine == "on" else None,
                    constraint_tolerance=edge["constraint_tolerance"],
                    parameters=edge["states"][index],
                    com_frequency=0,
                    log=None,
                )
                context_s = clock() - t0
                states = _known_states(sim.context, edge["states"])
                counters_before: dict[str, int] = {}

                # ---- per-window：第一次使用 / per-window: first use ----
                # 只在这一段接住 stderr，不把 cc.make_sim 也包进来：进程如果在创建 Context 时被原生代码
                # 直接结束，那时留在临时文件里的 stderr 文字（包括出错信息本身）就再也写不回来了。
                # stderr is captured for this phase only, and cc.make_sim is left outside on
                # purpose: should native code end the process at Context creation, the stderr
                # text held in the temporary file at that moment (the error message included)
                # could never be written back.
                t0 = clock()
                with cc.capture_plugin_stderr() as captured:
                    sim.integrator.step(1)
                    sim.context.getState(getEnergy=True)
                first_use_s = clock() - t0
                plugin_convolution = cc.parse_convolution_selection(captured.text)
                state_switch_s = 0.0
                warmup_steps = args.warmup - 1
            else:
                # ---- shared：取得 Context，换到这个窗口 / shared: the Context, moved to this window ----
                sim = shared.acquire(start, index)
                states = shared.states
                plugin_convolution = shared.plugin_convolution
                context_s = first_use_s = 0.0
                counters_before = _graph_counters(sim.integrator)
                # 先设参数、再写状态。坐标、速度、盒子都换成这个窗口的起点，所以上一个窗口的轨迹不会带
                # 进来；恒压器和积分器的随机数序列接着用。
                # Parameters first, the state second. Positions, velocities and box all become the
                # start of this window, so nothing of the previous window's trajectory carries over;
                # barostat and integrator carry on with their random numbers.
                t0 = clock()
                for name, value in states[index].items():
                    sim.context.setParameter(name, value)
                cc.set_state(sim.context, start)
                state_switch_s = clock() - t0
                warmup_steps = args.warmup

            # ---- 预热 / the warm-up ----
            t0 = clock()
            if warmup_steps > 0:
                sim.integrator.step(warmup_steps)
            sim.context.getState(getEnergy=True)
            warmup_s = clock() - t0

            # ---- 热身 / the thermal warm-up ----
            # 以整段为单位：每段和计时循环里的一段一模一样，所以计时循环开始时 GPU 处在同一种负载下。
            # In whole chunks: each is exactly a chunk of the timed loop, so the GPU is under the very
            # same load when the timed loop starts.
            t0 = clock()
            n_thermal_chunks = 0
            while clock() - t0 < args.thermal_warmup_s:
                sim.integrator.step(sample_steps)
                sim.context.getState(getEnergy=True)
                n_thermal_chunks += 1
            thermal_warmup_s = clock() - t0

            # ---- 不计时的一遍能量重算 / the untimed energy sweep ----
            t0 = clock()
            cupo_alchemy.reduced_potentials(
                sim.context, states, states[index], kT, edge["pressure_bar"]
            )
            first_sweep_s = clock() - t0

        # ---- 计时循环 / the timed loop ----
        # 计时循环也由看门狗看着。它该跑多久，用热身时实测的每段用时估出来：样本数 x（一段动力学 + 一遍能量
        # 重算）；上限是这个估计的 LOOP_WATCHDOG_FACTOR 倍再加 SETUP_WATCHDOG_S。没有热身（--thermal-warmup-s
        # 0）时没有可靠的估计，就不设上限。一遍能量重算按 min(first_sweep_s, 一段动力学的用时) 计入估计：
        # per-window 时刚才那一遍是这个 Context 的第一遍，本脚本把它记在 Context 的一次性开销里
        # （ONE_OFF_PARTS），不把它当作计时循环里各遍重算的样本，所以先以一段动力学的用时封顶，再乘以样本数。
        # The timed loop is watched as well. How long it should take is estimated from the chunks
        # timed during the thermal warm-up: samples x (one chunk of dynamics + one energy sweep);
        # the limit is LOOP_WATCHDOG_FACTOR times that estimate plus SETUP_WATCHDOG_S. Without a
        # thermal warm-up (--thermal-warmup-s 0) there is no reliable estimate and no limit is set.
        # A sweep enters the estimate as min(first_sweep_s, one chunk of dynamics): with per-window
        # the sweep just timed is the first of its Context, which this script books under the
        # one-off cost of the Context (ONE_OFF_PARTS) and does not treat as a sample of the sweeps
        # of the timed loop; it is therefore capped at the duration of one chunk of dynamics before
        # it is multiplied by the number of samples.
        loop_limit_s = None
        if n_thermal_chunks:
            chunk_estimate_s = thermal_warmup_s / n_thermal_chunks
            expected_s = n_samples * (chunk_estimate_s + min(first_sweep_s, chunk_estimate_s))
            loop_limit_s = SETUP_WATCHDOG_S + LOOP_WATCHDOG_FACTOR * expected_s
        rows, chunk_s, t_energy = [], [], 0.0
        with _exit_if_stuck(loop_limit_s):
            # 起止另用 time.time() 记一份：它要和 nvidia-smi 样本的时间戳对上，perf_counter 的零点是任意的。
            # Start and end are recorded with time.time() as well: they have to be matched with the
            # timestamps of the nvidia-smi samples, and the origin of perf_counter is arbitrary.
            window_start = time.time()
            for _ in range(n_samples):
                t0 = clock()
                sim.integrator.step(sample_steps)
                # GPU 是异步执行的：取一次能量，等它算完再读表（同步点）。
                # The GPU runs asynchronously: reading the energy waits for it to finish before the
                # clock is read (the synchronisation point).
                sim.context.getState(getEnergy=True)
                t1 = clock()
                rows.append(
                    cupo_alchemy.reduced_potentials(
                        sim.context, states, states[index], kT, edge["pressure_bar"]
                    )
                )
                t2 = clock()
                chunk_s.append(t1 - t0)
                t_energy += t2 - t1
            window_end = time.time()

        u = np.array(rows)
        t_dyn = sum(chunk_s)
        out = {
            "lambda": edge["lambdas"][index],
            "contexts": "per-window" if shared is None else "shared",
            "context_s": context_s,
            "first_use_s": first_use_s,
            "state_switch_s": state_switch_s,
            "warmup_s": warmup_s,
            "thermal_warmup_s": thermal_warmup_s,
            "first_sweep_s": first_sweep_s,
            "setup_s": context_s + first_use_s + state_switch_s + warmup_s + first_sweep_s,
            "dynamics_s": t_dyn,
            "energy_s": t_energy,
            "n_samples": n_samples,
            "ns_per_day": n_samples * sample_steps * edge["timestep_fs"] * 1e-6 / t_dyn * 86400.0,
            "energy_ms_per_sweep": 1000.0 * t_energy / n_samples,
            **chunk_statistics(chunk_s, sample_steps, edge["timestep_fs"]),
            "timed_window_unix": [window_start, window_end],
            "finite": bool(np.all(np.isfinite(u))),
            "plugin_convolution": plugin_convolution,
            "notes": sim.notes,
        }
        for key, value in _graph_counters(sim.integrator).items():
            out[key] = value - counters_before.get(key, 0)
        if shared is not None:
            shared.windows_served += 1
    except BaseException:
        # shared：出过错的 Context 不再用（它可能停在发散的状态上，出错之后内部留下了什么也无从检查）。
        # shared: a Context that failed is not used again (it may sit in a diverged state, and what
        # an error left behind inside it cannot be checked from here).
        if shared is not None:
            shared.discard()
        raise
    finally:
        # per-window：无论正常结束还是出错都释放 Context：它占着显存，留着会干扰下一个窗口的测量。
        # per-window: the Context is released on success and on failure alike: it holds GPU memory
        # and, left alive, would disturb the measurement of the next window.
        if shared is None and sim is not None:
            sim.close()
    return u, out


def _energies_and_forces_per_state(
    sim: cc.Sim, states: Sequence[Mapping[str, float]]
) -> list[tuple[float, np.ndarray]]:
    """在 sim 当前的坐标上，把每个 lambda 状态依次设进 Context，各取一次势能和力。
    At the current coordinates of `sim`, set every lambda state in turn and read the potential
    energy and the forces at each.

    sim     cc.make_sim 建好的模拟；坐标和盒子不动。
            a simulation built by cc.make_sim; coordinates and box are not touched.
    states  每个 lambda 状态一个 {全局参数名: 值}；Context 里没有的参数被跳过（_known_states）。
            one {global parameter name: value} per lambda state; parameters the Context does not
            have are skipped (_known_states).
    返回 / returns: 每个状态一个 (势能 kJ/mol, 力)，力是 (n_atoms, 3) 的数组，单位 kJ/mol/nm；顺序同 states。
                    one (potential energy in kJ/mol, forces) pair per state, the forces an
                    (n_atoms, 3) array in kJ/mol/nm; in the order of `states`.
    副作用 / side effect: Context 的全局参数停在最后一个状态上。
                          the global parameters of the Context are left at the last state."""
    out = []
    for parameters in _known_states(sim.context, states):
        for name, value in parameters.items():
            sim.context.setParameter(name, value)
        out.append(cc.energy_and_forces(sim))
    return out


def _compare_state(
    on: tuple[float, np.ndarray],
    off: tuple[float, np.ndarray],
    atoms: Sequence[int],
    limits: tuple[float, float, float],
) -> dict[str, Any]:
    """比较一个 lambda 状态下 ON 与 OFF 的 (能量, 力)：返回三个相对偏差，以及它们是否都在判据之内（下文称 H）。
    Compare (energy, forces) of ON and OFF at one lambda state: returns three relative deviations
    and whether all of them are within the limits (called H below).

    on, off  (势能 kJ/mol, 力)，力是 (n_atoms, 3) 的数组，单位 kJ/mol/nm；off 是参照。
             (potential energy in kJ/mol, forces), the forces an (n_atoms, 3) array in kJ/mol/nm;
             `off` is the reference.
    atoms    配体（炼金）原子的下标。 / the indices of the ligand (alchemical) atoms.
    limits   (能量, 全体原子的力, 配体原子的力) 三个判据，都是无量纲的相对值。
             the three limits (energy, all-atom forces, ligand forces), all dimensionless.

    H 的键 / the keys of H:
      rel_energy_diff            |E_on - E_off| / max(|E_off|, 1 kJ/mol)
      rel_force_rmse             sqrt(mean_i |F_on,i - F_off,i|^2) / sqrt(mean_i |F_off,i|^2)，
                                 i 遍历全体原子 / i runs over all atoms
      rel_force_diff_alchemical  同一个比值，但只对 atoms 求和（分母不小于 1e-30）
                                 the same ratio with the sums over `atoms` only (denominator at
                                 least 1e-30)
      within_limits              三项都严格小于各自的判据。只要有一项不是有限数就是 False（nan 参与的
                                 比较总是假）。
                                 all three strictly below their limits. False as soon as one value
                                 is not finite (a comparison with nan is always false).
      energy_on_kj_mol, energy_off_kj_mol   两个势能 (kJ/mol) / the two potential energies (kJ/mol)
    前两项和两个能量由 cc.compare_energy_forces 给出。
    The first two entries and the two energies come from cc.compare_energy_forces."""
    (e_on, f_on), (e_off, f_off) = on, off
    h = cc.compare_energy_forces(e_on, f_on, e_off, f_off)
    atoms = list(atoms)
    h["rel_force_diff_alchemical"] = float(
        np.linalg.norm((f_on - f_off)[atoms]) / max(np.linalg.norm(f_off[atoms]), 1e-30)
    )
    e_limit, f_limit, a_limit = limits
    h["within_limits"] = bool(
        h["rel_energy_diff"] < e_limit
        and h["rel_force_rmse"] < f_limit
        and h["rel_force_diff_alchemical"] < a_limit
    )
    return h


def _largest(values: Sequence[float]) -> float:
    """最大值；只要有一个不是有限数就返回 nan（不让 nan 被 max() 悄悄忽略）。
    The maximum; nan as soon as one value is not finite (max() would silently skip a nan)."""
    values = [float(v) for v in values]
    return max(values) if all(math.isfinite(v) for v in values) else float("nan")


def hamiltonian_check(
    starts: Sequence[cc.StartState],
    plat: cc.Plat,
    nv: ModuleType,
    edge: Mapping[str, Any],
    args: argparse.Namespace,
    save: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """在同一组坐标上、对每一个 lambda 状态比较 OFF 与 ON 的能量和力；返回逐状态的结果和结论。用 GPU。
    Compare energy and forces of OFF and ON at one set of coordinates for EVERY lambda state;
    returns the rows per state and the verdict. Uses the GPU.

    参数 / parameters:
      starts    每个窗口平衡后的起点；只用中间那个（下标 len(starts) // 2）的坐标和盒子。
                the equilibrated start of every window; only the coordinates and box of the middle
                one (index len(starts) // 2) are used.
      plat, nv, edge   同 run_window。 / as in run_window.
      args      用到 method（采样用的分裂）、mask、seed。
                method (the sampled splitting), mask and seed are used.
      save      可选的回调，见下。 / an optional callback, see below.

    做法：建一个 OFF Context，再给两种分裂（prolate、pme）各建一个 ON Context，都是 NVT。然后用
    context.setParameter 把全部 lambda 状态逐个设进去，各取一次能量和力 —— 采样时算 MBAR 所需的能量走的
    就是这条路径（cupo_alchemy.reduced_potentials）。
    How: one OFF Context is built, then one ON Context for each of the two splittings (prolate,
    pme), all of them NVT. context.setParameter then walks through every lambda state, and energy
    and forces are read at each; this is the very path the energies for MBAR take during sampling
    (cupo_alchemy.reduced_potentials).

    为什么是每一个状态，而不只是两个端点加中点：OpenFE 的默认日程在 lambda = 0、0.5、1 这三个点上，
    lambda_sterics_insert 和 lambda_sterics_delete 恰好都是 0 或 1（对照过 openfe 1.13.0 的默认日程），也就是
    softcore 插值的两个端点。只看这三个点，融合表达式的 softcore 分支和 MBAR 用到的"跨 lambda"能量都得不到检验。
    Why every state and not just the two end points and the middle: in OpenFE's default schedule
    lambda_sterics_insert and lambda_sterics_delete are exactly 0 or 1 at lambda = 0, 0.5 and 1
    (compared with the default schedule of openfe 1.13.0), the two end points of the soft-core
    interpolation. Those three points alone would test neither the soft-core branch of the fused
    expression nor the cross-lambda energies MBAR uses.

    每种分裂、每个状态给出三个数（定义见 _compare_state）：相对能量差、全体原子的相对力差、配体原子的相对力差。
    最后一项最敏感：环境（水、蛋白）占了体系的绝大部分，全体原子的范数由它决定；配体只有几十个原子（苯 -> 甲苯
    的杂化配体是 16 个，ejm_31 -> ejm_42 是 36 个），融合表达式如果漏掉一个相互作用组，全体原子的偏差几乎
    不变，配体原子上的力却会明显不对。上游的测试出于同样的理由单独检查配体。
    Three numbers per splitting and state (defined in _compare_state): the relative energy
    difference, the relative force difference over all atoms, and the relative force difference
    on the ligand atoms. The last one is the sensitive one: the environment (water, protein)
    makes up nearly all of the system and dominates the all-atom norm, while the ligand has a few
    dozen atoms (16 in the hybrid ligand of benzene -> toluene, 36 in that of ejm_31 -> ejm_42);
    a fused expression that lost an interaction group would hardly move the
    all-atom deviation, yet the forces on the ligand would be clearly wrong. Upstream's tests
    check the ligand separately for the same reason.

    判据（HAMILTONIAN_LIMITS，都是无量纲的相对值）/ the limits (HAMILTONIAN_LIMITS, all dimensionless):
      pme      ON 用 Ewald 分裂，和原版 PME 是同一种库仑分解。上游的测试（plugins/openmm/tests/
               test_tyk2_alchemical.py）先把原版的 PME 网格设成和插件一样，要求能量 3e-6、力 1e-4、配体力
               1e-4；这里不改原版的网格，所以放宽到能量 1e-5、力 2e-4、配体力 2e-4。
               ON with Ewald splitting, the same Coulomb decomposition as stock PME. Upstream's
               test (plugins/openmm/tests/test_tyk2_alchemical.py) first pins stock OpenMM to the
               plugin's PME mesh and requires 3e-6 (energy), 1e-4 (forces) and 1e-4 (ligand
               forces); the stock mesh is left alone here, so the limits are widened to 1e-5, 2e-4
               and 2e-4.
      prolate  ON 用默认的 C2 Prolate 分裂；它和 OFF 的差别是两种库仑分解各自截断误差之差。判据取上游
               benchmark 的（plugins/openmm/tests/test_bench_plugin.py 里的
               _validate_alchemical_snapshot）：能量 1e-4、力 1e-3、配体力 2e-3。
               ON with the default C2 Prolate splitting; it differs from OFF by the difference of
               the truncation errors of two Coulomb decompositions. The limits are those of
               upstream's benchmark (_validate_alchemical_snapshot in plugins/openmm/tests/
               test_bench_plugin.py): 1e-4 (energy), 1e-3 (forces), 2e-3 (ligand forces).
    每个状态、每种分裂的三个数连同所用的判据和结论，都写进结果 JSON 的 "hamiltonian_check"（见
    _store_check）；它们在你的 GPU 上是多少、是否在判据之内，由你自己的运行来说。融合本身的正确性不依赖
    GPU：融合后的表达式在 Reference 平台（双精度，CPU）上与原体系一致到 1e-10
    （tests/test_fused_expression.py）。
    The three numbers of every state and splitting, with the limits applied and the verdict, go
    into "hamiltonian_check" of the result JSON (see _store_check); what they are on your GPU, and
    whether they are inside the limits, is for your own run to say. The correctness of the fusion
    itself does not depend on a GPU: on the Reference platform (double precision, CPU) the fused
    expression equals the original System to 1e-10 (tests/test_fused_expression.py).

    结论只看采样用的那种分裂（--method）。另一种分裂只是参考信息：它在自己的 try/except 里运行，出错不会连累
    ON 这一路。采样用的分裂出错则照常抛出，由调用方决定放弃 ON。
    The verdict is judged on the sampled splitting (--method) only. The other splitting is
    informational: it runs inside its own try/except, so its failure cannot drop the ON arm. A
    failure of the sampled splitting propagates, and the caller drops the ON arm.

    save: 可选的回调。采样用的分裂一有结论就调用一次 save(结果)，然后才开始另一种分裂 ——
          这样另一种分裂运行期间无论进程出什么事，已有的结论都已经存盘。
          optional callback, called once with the result as soon as the sampled splitting has its
          verdict and before the other splitting starts: the verdict reached so far is then saved
          whatever happens to the process while the other splitting runs.

    返回 / returns:
      rows         每个 lambda 状态一行 {"lambda", "pme": H 或 None, "prolate": H 或 None}；H 见
                   _compare_state，None 表示那种分裂没有算成。
                   one row per lambda state, {"lambda", "pme": H or None, "prolate": H or None};
                   H as in _compare_state, None when that splitting did not complete.
      method       采样用的分裂。 / the sampled splitting.
      ok           采样用的分裂在每个状态上都在判据之内。
                   the sampled splitting is within its limits at every state.
      coordinates  {"window", "lambda"}：坐标取自哪个窗口（从 0 数）及其 lambda。
                   which window the coordinates come from (counted from 0) and its lambda.
      limits       {分裂: {"rel_energy_diff", "rel_force_rmse", "rel_force_diff_alchemical"}}
                   {splitting: {...}}, the limits that were applied.
      errors       {分裂: 错误信息}；只可能有"另一种分裂"。
                   {splitting: error text}; only the other splitting can appear here.
    副作用 / side effects: 先后创建三个 Context，各自用完即释放；向终端打印采样用的分裂的逐状态表格，和
                 另一种分裂的一行摘要。两个 ON Context 各由 _exit_if_stuck 看着：超过 SETUP_WATCHDOG_S 秒
                 没有算完就结束进程。
                 Creates three Contexts one after the other and releases each when done; prints
                 the per-state table of the sampled splitting and a one-line summary of the other
                 one. Each of the two ON Contexts is watched by _exit_if_stuck, which ends the
                 process when it has not finished after SETUP_WATCHDOG_S seconds."""
    index = len(starts) // 2
    start = starts[index]
    atoms = edge["alchemical_atoms"]
    simulated = cc.is_simulator(nv)
    # OFF Context 和每个 ON Context 共用的设置。NVT：单点计算用不着恒压器。
    # The settings shared by the OFF Context and every ON Context. NVT: a single point needs no
    # barostat.
    common = dict(
        ensemble="nvt",
        temperature_k=edge["temperature_k"],
        timestep_fs=edge["timestep_fs"],
        seed=args.seed,
        parameters=edge["states"][index],
        com_frequency=0,
        log=None,
    )
    off = cc.make_sim(start, "off", plat, nv, **common)
    try:
        reference = _energies_and_forces_per_state(off, edge["states"])
    finally:
        off.close()
    rows: list[dict[str, Any]] = [
        {"lambda": lam, "pme": None, "prolate": None} for lam in edge["lambdas"]
    ]
    check: dict[str, Any] = {
        "rows": rows,
        "method": args.method,
        "ok": False,
        "coordinates": {"window": index, "lambda": edge["lambdas"][index]},
        "limits": {
            name: dict(
                zip(
                    ("rel_energy_diff", "rel_force_rmse", "rel_force_diff_alchemical"),
                    v,
                    strict=True,
                )
            )
            for name, v in HAMILTONIAN_LIMITS.items()
        },
        "errors": {},
    }
    other = "pme" if args.method == "prolate" else "prolate"
    for method in (args.method, other):
        # 模拟运行时在名字后面注明：那不是插件的数值 / a simulated run says so next to the name
        label = SPLITTING_LABELS[method] + (", simulator" if simulated else "")
        limits = HAMILTONIAN_LIMITS[method]
        try:
            # 插件的设备端准备推迟到每个 ON Context 的第一次求值才做（见 run_window 的 first_use_s），
            # 所以这一段和 run_window 的启动阶段一样由看门狗看着：超过 SETUP_WATCHDOG_S 秒没有算完，
            # _exit_if_stuck 就结束进程。
            # The plugin defers its device set-up to the first evaluation on every ON Context
            # (see first_use_s of run_window); this phase is therefore watched like the set-up of
            # run_window: _exit_if_stuck ends the process when it has not finished after
            # SETUP_WATCHDOG_S seconds.
            with _exit_if_stuck(SETUP_WATCHDOG_S):
                on = cc.make_sim(
                    start,
                    "on",
                    plat,
                    nv,
                    method=method,
                    convert=_fuse_converter(method, args.mask),
                    **common,
                )
                try:
                    values = _energies_and_forces_per_state(on, edge["states"])
                finally:
                    on.close()
        # 真实插件的 SWIG 包装把 C++ 异常变成普通的 Exception，所以这里只能捕获 Exception。
        # The SWIG wrapper of the real plugin turns C++ exceptions into a plain Exception, so
        # Exception is what has to be caught here.
        except Exception as err:  # noqa: BLE001
            if method == args.method:
                raise
            check["errors"][method] = "%s: %s" % (type(err).__name__, str(err)[:800])
            cc.say(
                "另一种分裂（%s）的对照没有完成：%s。它只是参考信息，不影响 ON 这一路。"
                % (label, check["errors"][method][:300]),
                "the comparison for the other splitting (%s) did not complete: %s. It is "
                "informational and does not affect the ON arm."
                % (label, check["errors"][method][:300]),
            )
            continue
        for row, on_value, off_value in zip(rows, values, reference, strict=True):
            row[method] = _compare_state(on_value, off_value, atoms, limits)
        results = [row[method] for row in rows]
        n_ok = sum(h["within_limits"] for h in results)
        if method == args.method:
            check["ok"] = n_ok == len(results)
            print(
                "    ON(%s) vs OFF at the start coordinates of window %d/%d (lambda %.2f); "
                "limits: dE/E < %.0e, forces < %.0e, ligand forces < %.0e"
                % ((label, index + 1, len(starts), edge["lambdas"][index]) + limits)
            )
            print("      %6s  %9s  %9s  %13s" % ("lambda", "dE/E", "forces", "ligand forces"))
            for row in rows:
                h = row[method]
                print(
                    "      %6.2f  %9.1e  %9.1e  %13.1e   %s"
                    % (
                        row["lambda"],
                        h["rel_energy_diff"],
                        h["rel_force_rmse"],
                        h["rel_force_diff_alchemical"],
                        "ok" if h["within_limits"] else "OUTSIDE LIMITS",
                    ),
                    flush=True,
                )
            if save is not None:
                save(check)
        else:
            print(
                "    ON(%s) vs OFF, informational (not the sampled splitting): largest dE/E %.1e, "
                "forces %.1e, ligand forces %.1e; %d of %d states within its limits "
                "(%.0e, %.0e, %.0e)"
                % (
                    (
                        label,
                        _largest([h["rel_energy_diff"] for h in results]),
                        _largest([h["rel_force_rmse"] for h in results]),
                        _largest([h["rel_force_diff_alchemical"] for h in results]),
                        n_ok,
                        len(results),
                    )
                    + limits
                ),
                flush=True,
            )
    return check


# ==============================================================================================
# 3. 实验性：直接跑 OpenFE 自带的协议 / experimental: OpenFE's own protocol
# ==============================================================================================
def run_openfe_protocol(
    edge: Mapping[str, Any],
    engine: str,
    nv: ModuleType,
    args: argparse.Namespace,
    workdir: str | os.PathLike[str] | None,
    plat: cc.Plat,
) -> dict[str, Any]:
    """跑一次 OpenFE 自带的 RelativeHybridTopologyProtocol（副本交换）并计时；返回一个结果字典。用 GPU。
    Run OpenFE's own RelativeHybridTopologyProtocol (replica exchange) once and time it; returns a
    result dict. Uses the GPU.

    参数 / parameters:
      edge     OpenFE 搭的那一支的字典（build_edge 或 build_tyk2_solvent_leg 的返回值）；用到它的
               settings、state_a、state_b、mapping。冻结体系那一支没有这些对象，不能传进来。
               the dict of a leg OpenFE built (returned by build_edge or build_tyk2_solvent_leg);
               its settings, state_a, state_b and mapping are used. The leg of the frozen fixture
               has none of these objects and must not be passed in.
      engine   "off"：原样的 OpenFE。"on"：在 System 交给采样器之前换成融合的 cuPotential 力（实验性，
               没有在真实插件上验证过）。
               "off": OpenFE as it is. "on": the fused cuPotential force is swapped in just before
               the System reaches the sampler (experimental, not verified on the real plugin).
      nv       插件模块。 / the plugin module.
      args     用到 openfe_prod_ps 和 openfe_equil_ps（单位 ps，必须是整数，因为这里一次迭代是 1 ps）、
               method、mask、device_index。
               openfe_prod_ps and openfe_equil_ps (in ps; whole numbers, because one iteration is
               1 ps here), method, mask and device_index are used.
      workdir  OpenFE 的 shared / scratch 目录建在哪个目录下；None = 系统临时目录（Linux 文件系统）。用完即删。
               where OpenFE's shared / scratch directories are created; None = the system temp
               directory (Linux file system). They are deleted afterwards.
      plat     cc.pick_platform 的返回值；只用来判断要不要退到 CPU 平台。
               what cc.pick_platform returned; only used to decide whether to fall back to the CPU
               platform.

    返回 / returns:
      engine, sampler, production_ps, equilibration_ps, platform, precision, simulated
                                这次运行的设置。 / the settings of this run.
      wall_seconds              execute_DAG 的墙钟时间 (s)：整个 DAG，即搭建、模拟、分析三个单元。
                                wall time of execute_DAG (s): the whole DAG, i.e. the set-up, the
                                simulation and the analysis unit.
      ok                        协议是否成功。 / whether the protocol succeeded.
      dg_kcal_mol, ddg_kcal_mol 成功时：OpenFE 给出的 dG 和它的 MBAR 误差 (kcal/mol)。
                                on success: OpenFE's dG and its MBAR error (kcal/mol).
      simulation_unit_seconds   成功时：模拟单元（名字里带 "simulation" 的那个）自己的用时 (s)。
                                on success: the time of the simulation unit alone (the one with
                                "simulation" in its name) (s).
      error                     失败时：错误信息，截短过。 / on failure: the error text, truncated.
    协议里的错误不抛出，而是写在返回值里（"ok": False 和 "error"）。
    Errors of the protocol are not raised but reported in the dict ("ok": False and "error").

    副作用 / side effects:
        engine="on" 时临时替换 OpenFE 模拟单元类的 run 方法（对整个进程生效，返回前在 finally 里换回）；
        建两个临时目录，返回前删除。
        With engine="on" the run method of OpenFE's simulation unit class is replaced for the
        duration (process-wide; put back in a finally block before returning); two temporary
        directories are created and removed before returning."""
    names = _openfe_names()
    from gufe.protocols import execute_DAG
    from openfe.protocols import openmm_rfe
    from openff.units import unit as offunit

    # 深拷贝：下面要改设置，而 edge 里的那一份要保持原样。model_copy 是 pydantic 2 里的方法名，copy 是
    # pydantic 1 里的。
    # A deep copy: the settings are changed below while the ones in `edge` stay as they are.
    # model_copy is the name of the method in pydantic 2, copy its name in pydantic 1.
    s = (
        edge["settings"].model_copy(deep=True)
        if hasattr(edge["settings"], "model_copy")
        else edge["settings"].copy(deep=True)
    )
    # OpenFE 自己决定精度：CUDA / OpenCL 上固定用 mixed（它的 omm_compute.py），不看本脚本的 --precision。
    # cc.pick_platform 在没有双精度的 OpenCL 设备上（例如 Apple 的 GPU）会退到 single；那样的设备跑不了
    # mixed，所以改用 CPU 平台。
    # OpenFE decides the precision itself: always mixed on CUDA / OpenCL (its omm_compute.py),
    # whatever --precision says here. On an OpenCL device without doubles (an Apple GPU, for
    # example) cc.pick_platform falls back to single; such a device cannot run mixed, hence the
    # CPU platform.
    if plat.name == "OpenCL" and plat.precision != "mixed":
        s.engine_settings.compute_platform = "cpu"
    if args.device_index is not None:
        s.engine_settings.gpu_device_index = [int(i) for i in str(args.device_index).split(",")]
    sim = s.simulation_settings
    # minimization_steps 不去动它，保持 OpenFE 的默认值 5000：OpenFE 最小化之后直接用 4 fs 的步长平衡，结构
    # 必须先松弛好。一次迭代取 1 ps（OpenFE 默认 2.5 ps）；平衡和采样的长度必须是它的整数倍，所以 parse_args
    # 要求整数 ps。
    # minimization_steps is left alone at OpenFE's default of 5000: OpenFE equilibrates with a 4 fs
    # step right after the minimisation, so the structure has to be well relaxed first. One
    # iteration is set to 1 ps (OpenFE's default: 2.5 ps); the equilibration and production
    # lengths have to be multiples of it, which is why parse_args insists on whole ps.
    sim.time_per_iteration = 1.0 * offunit.picosecond
    sim.equilibration_length = args.openfe_equil_ps * offunit.picosecond
    sim.production_length = args.openfe_prod_ps * offunit.picosecond
    sim.real_time_analysis_interval = None  # 不做运行中分析 / no on-the-fly analysis
    # 检查点和坐标的写出间隔都取采样的全长：整个运行只写一次。
    # Checkpoint and position output both take the full production length as their interval: they
    # are written once per run.
    s.output_settings.checkpoint_interval = args.openfe_prod_ps * offunit.picosecond
    s.output_settings.positions_write_frequency = args.openfe_prod_ps * offunit.picosecond
    protocol = openmm_rfe.RelativeHybridTopologyProtocol(s)
    dag = protocol.create(stateA=edge["state_a"], stateB=edge["state_b"], mapping=edge["mapping"])
    unit_cls = names["HybridTopologyMultiStateSimulationUnit"]
    original = unit_cls.run
    if engine == "on":

        def patched(self: Any, *, system: mm.System, positions: Any, **kwargs: Any) -> Any:
            """OpenFE 模拟单元 run() 的替身：先把 System 的非键力换成融合的插件力，再交给原来的 run()。
            Stand-in for the run() of OpenFE's simulation unit: swap the fused plugin force into
            the System, then hand over to the original run().

            参数和返回值与原来的 run() 相同；除 system 以外都原样转交。System 先复制再修改，OpenFE 自己
            持有的那个对象不受影响。体系超出插件支持的范围时抛 cc.CupoRefusal。
            Arguments and return value are those of the original run(); everything but `system` is
            passed through untouched. The System is copied before it is modified, so the object
            OpenFE holds stays as it is. Raises cc.CupoRefusal when the System is outside what the
            plugin accepts."""
            system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
            # 和 cc.make_sim 相同的预检查（盒子 >= 3 x 截断 等）/ the same pre-check as cc.make_sim
            blockers = cc.on_blockers(system, "npt", nv)
            if blockers:
                raise cc.CupoRefusal("; ".join(blockers))
            # 只换非键力；积分器、恒压器仍是 OpenFE 的 / the force only; integrator and barostat stay OpenFE's
            cupo_alchemy.fuse_hybrid_nonbonded(system, nv, args.method, args.mask)
            return original(self, system=system, positions=positions, **kwargs)

        # 换在类上，对这个类的每个单元都生效；下面的 finally 把原来的方法换回来。
        # Replaced on the class, so it holds for every unit of this class; the finally block below
        # puts the original method back.
        unit_cls.run = patched
    # 见 build_edge：放在系统临时目录（Linux 文件系统），不放在 /mnt/c 上的 --out 里。
    # As in build_edge: in the system temp directory (Linux file system), not under --out on /mnt/c.
    shared = pathlib.Path(tempfile.mkdtemp(prefix="openfe_%s_shared_" % engine, dir=workdir))
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="openfe_%s_scratch_" % engine, dir=workdir))
    out = {
        "engine": engine,
        "sampler": "OpenFE replica exchange (openmmtools)",
        "production_ps": args.openfe_prod_ps,
        "equilibration_ps": args.openfe_equil_ps,
        "platform": s.engine_settings.compute_platform,
        "precision": "mixed (fixed by OpenFE)"
        if s.engine_settings.compute_platform in ("cuda", "opencl")
        else "cpu default",
        "simulated": cc.is_simulator(nv),
    }
    t0 = time.perf_counter()
    try:
        # raise_error=False：单元出错时不抛异常，错误记在 result 里，下面读出来写进返回值。n_retries=0：
        # 失败的单元不重试。
        # raise_error=False: a failing unit does not raise; the failure is recorded in `result`
        # and read out below for the returned dict. n_retries=0: a failed unit is not tried again.
        result = execute_DAG(
            dag,
            shared_basedir=shared,
            scratch_basedir=scratch,
            keep_shared=True,
            raise_error=False,
            n_retries=0,
        )
        out["wall_seconds"] = time.perf_counter() - t0
        out["ok"] = bool(result.ok())
        if result.ok():
            gathered = protocol.gather([result])
            dg, ddg = gathered.get_individual_estimates()[0]
            out["dg_kcal_mol"] = float(dg.to("kilocalorie_per_mole").m)
            out["ddg_kcal_mol"] = float(ddg.to("kilocalorie_per_mole").m)
            for unit_result in result.protocol_unit_results:
                if "simulation" in unit_result.name.lower():
                    out["simulation_unit_seconds"] = (
                        unit_result.end_time - unit_result.start_time
                    ).total_seconds()
        else:
            failures = result.protocol_unit_failures
            out["error"] = "; ".join(str(getattr(f, "exception", f))[:400] for f in failures)[:1200]
    except Exception as err:  # noqa: BLE001
        out.update(
            ok=False,
            wall_seconds=time.perf_counter() - t0,
            error="%s: %s" % (type(err).__name__, str(err)[:800]),
        )
    finally:
        unit_cls.run = original
        for folder in (shared, scratch):  # 轨迹文件很大，用完就删 / the trajectory files are large
            shutil.rmtree(folder, ignore_errors=True)
    return out


# ==============================================================================================
# 4. 一路的合计，以及进度存盘 / the totals of one arm, and saving progress
# ==============================================================================================
def _is_number(value: Any) -> bool:
    """value 是不是一个有限的数（None、nan、inf、bool 都不是）。JSON 里的 null 读回来就是 None。
    Whether `value` is a finite number (None, nan, inf and bool are not). A null in the JSON reads
    back as None."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ratio(numerator: Any, denominator: Any) -> float | None:
    """numerator / denominator；有一个不是有限数、或分母不大于 0 时返回 None，而不是抛异常或给出 inf。
    numerator / denominator; None instead of an exception or inf when either is not a finite
    number or the denominator is not above 0."""
    if not (_is_number(numerator) and _is_number(denominator)) or denominator <= 0.0:
        return None
    return numerator / denominator


def _gpu_median(windows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """各窗口 GPU 统计里 key 这一项的中位数；一个有限的读数都没有时返回 None。
    The median over the windows of the entry `key` of their GPU statistics; None when not one
    finite reading exists.

    windows  每个窗口一个 info（带 run_leg 加上的 "gpu"，即 cc.GpuSampler.summary 的结果）。
             one info dict per window (with the "gpu" that run_leg added, the result of
             cc.GpuSampler.summary).
    key      例如 "clock_mhz_p50"、"temperature_c_p50"：计时循环期间的中位数。
             "clock_mhz_p50" or "temperature_c_p50", for example: medians over the timed loop."""
    values = [(w.get("gpu") or {}).get(key) for w in windows]
    values = [v for v in values if _is_number(v)]
    return statistics.median(values) if values else None


def _window_one_off_s(window: Mapping[str, Any]) -> float | None:
    """一个 per-window 窗口为它自己的 Context 付的一次性开销 (s)：ONE_OFF_PARTS 各段之和；缺了哪一段（旧版本
    写的记录）就返回 None。
    The one-off cost (s) a per-window window paid for its own Context: the sum over
    ONE_OFF_PARTS; None when a part is missing (a record written by an older version)."""
    values = [window.get(part) for part in ONE_OFF_PARTS]
    return sum(values) if all(_is_number(value) for value in values) else None


def window_overhead_s(window: Mapping[str, Any], contexts: str) -> float | None:
    """一个窗口在动力学、能量重算和 Context 的一次性开销之外付的时间 (s)；记录不全时返回 None。不用 GPU。
    The time (s) a window paid besides dynamics, energy sweeps and the one-off cost of a Context;
    None for an incomplete record. No GPU.

    window    run_window 的 info。 / the info of run_window.
    contexts  "shared" 或 "per-window"：这个窗口是怎么采的。 / how the window was sampled.

    定义：setup_s + thermal_warmup_s，per-window 时再减去 ONE_OFF_PARTS 各段（那是 Context 的一次性开销，
    time_to_solution 单独算）。也就是：
      per-window  预热 + 热身
      shared      换窗口 + 预热 + 这个窗口自己的那一遍不计时的能量重算 + 热身
    The definition: setup_s + thermal_warmup_s, minus the parts of ONE_OFF_PARTS with per-window
    (they are the one-off cost of the Context, which time_to_solution counts separately). That is:
      per-window  warm-up + thermal warm-up
      shared      state switch + warm-up + the window's own untimed energy sweep + thermal warm-up
    热身算在里面：它是用户确实等了的时间，两路一样长。
    The thermal warm-up is part of it: the user did wait for it, equally long in both arms."""
    setup, thermal = window.get("setup_s"), window.get("thermal_warmup_s", 0.0)
    if not (_is_number(setup) and _is_number(thermal)):
        return None
    if contexts == "shared":
        return setup + thermal
    one_off = _window_one_off_s(window)
    return None if one_off is None else setup + thermal - one_off


def per_window_one_off(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """--contexts per-window 时一路的 one_off_s：各窗口 Context 的一次性开销的平均值；没有一个窗口记录齐全
    时返回 None。不用 GPU。
    one_off_s of an arm with --contexts per-window: the mean one-off cost of the windows'
    Contexts; None when no window has a complete record. No GPU.

    返回 / returns: {"context_s", "first_use_s", "first_sweep_s", "total_s", "n_contexts", "kind"}：
                    三段各自的平均值、它们的和、参与平均的 Context 数，以及一句说明。
                    the mean of each of the three parts, their sum, the number of Contexts that
                    entered the mean, and one sentence saying what this is.
    用平均值而不用中位数：平均值乘以窗口数正好是这一路实际付的总数。
    The mean and not the median: the mean times the number of windows is exactly what the arm
    paid in all."""
    complete = [w for w in windows if _window_one_off_s(w) is not None]
    if not complete:
        return None
    record: dict[str, Any] = {
        part: statistics.fmean(w[part] for w in complete) for part in ONE_OFF_PARTS
    }
    record["total_s"] = sum(record[part] for part in ONE_OFF_PARTS)
    record["n_contexts"] = len(complete)
    record["kind"] = "mean over the Contexts of this arm: one per window"
    return record


def _arm_summary(
    windows: Sequence[Mapping[str, Any]],
    contexts: str | None = None,
    one_off: Mapping[str, Any] | None = None,
    one_off_repeats: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """一路（OFF 或 ON）已采完的窗口及其合计。不用 GPU。
    The finished windows of one arm (OFF or ON) and their totals. No GPU.

    参数 / parameters:
      windows          每个窗口一个 run_window 的 info（连同 run_leg 加上的 gpu、disturbed、host、
                       attempts）。
                       one info dict of run_window per window (with the gpu, disturbed, host and
                       attempts that run_leg added).
      contexts         "shared" 或 "per-window"；None = 取第一个窗口记录里的值（旧记录没有，按
                       "per-window"）。
                       "shared" or "per-window"; None = the value in the first window record
                       ("per-window" for an old record, which has none).
      one_off          [shared] 这一路那个 Context 的一次性开销（SharedContext.take_one_off 的记录）。
                       [shared] the one-off cost of the arm's Context (a record of
                       SharedContext.take_one_off).
      one_off_repeats  [shared] 因为出错或续跑而重建的 Context 的一次性开销，每个一条记录。
                       [shared] the one-off cost of every Context rebuilt after a failure or by a
                       resumed run, one record each.

    返回的键（时间都是墙钟时间，单位 s）/ the returned keys (all times are wall-clock seconds):
      windows                  窗口列表的副本。 / a copy of the list of windows.
      contexts, n_contexts     Context 的用法，以及这一路一共建了几个 Context。
                               the way Contexts were used and how many this arm built in all.
      one_off_s                一个 Context 的一次性开销 {"context_s", "first_use_s", "first_sweep_s",
                               "total_s", ...}。shared：实测一次（参数 one_off）；per-window：各窗口的
                               平均值（per_window_one_off）。没有记录时是 None。
                               the one-off cost of a Context {"context_s", "first_use_s",
                               "first_sweep_s", "total_s", ...}. shared: measured once (the argument
                               one_off); per-window: the mean over the windows
                               (per_window_one_off). None without a record.
      one_off_repeats          [shared] 重建的 Context 的记录；per-window 时是空列表。
                               [shared] the records of rebuilt Contexts; an empty list with
                               per-window.
      wall_one_off_s           这一路实际付的一次性开销之和：shared 是 one_off_s 加上 one_off_repeats；
                               per-window 是各窗口 ONE_OFF_PARTS 之和。
                               the one-off cost the arm paid in all: one_off_s plus one_off_repeats
                               with shared, the windows' ONE_OFF_PARTS summed with per-window.
      wall_setup_s             这一路付的全部启动时间：各窗口 setup_s 之和，shared 时再加 wall_one_off_s
                               （per-window 时它已经在各窗口的 setup_s 里）。不含热身。
                               all the set-up time the arm paid: the sum of the windows' setup_s,
                               plus wall_one_off_s with shared (with per-window it is inside the
                               windows' setup_s already). The thermal warm-up is not included.
      wall_thermal_warmup_s    各窗口 thermal_warmup_s 之和：本 benchmark 加给两路的、同样长的热身。
                               the sum of the windows' thermal_warmup_s: the warm-up of equal length
                               this benchmark adds to both arms.
      wall_dynamics_s          各窗口 dynamics_s 之和。 / the sum of the windows' dynamics_s.
      wall_energy_s            各窗口 energy_s 之和。 / the sum of the windows' energy_s.
      wall_total_s             wall_dynamics_s + wall_energy_s，不含启动。
                               wall_dynamics_s + wall_energy_s, the set-up not included.
      wall_total_with_setup_s  wall_setup_s + wall_total_s：用这个引擎做采样这一步要付的时间。不含平衡、
                               哈密顿量检查、MBAR，也不含热身。
                               wall_setup_s + wall_total_s: what the sampling step costs with this
                               engine. Equilibration, the Hamiltonian check, MBAR and the thermal
                               warm-up are not included.
      wall_time_to_solution_s  wall_total_with_setup_s + wall_thermal_warmup_s：这一路在采样这一步里
                               实际等了多久，全部窗口、连同重建的 Context 都算。
                               wall_total_with_setup_s + wall_thermal_warmup_s: how long this arm
                               really waited in the sampling step, every window and every rebuilt
                               Context counted.
      disturbed_windows        disturbed 为 True 的窗口数：采样前后发现 GPU 上有别的任务，重采之后仍然
                               如此。这些窗口不进入两路的对比（build_comparison）。
                               the number of windows whose disturbed is True: another job was seen
                               on the GPU before or after sampling, even after the repeats. These
                               windows stay out of the comparison of the arms (build_comparison).
      quiet_check_unavailable_windows
                               disturbed 为 None 的窗口数：nvidia-smi 答不上来，无法判断。
                               the number of windows whose disturbed is None: nvidia-smi could not
                               answer, so nothing can be said.
      ns_per_day_median, ns_per_day_min, ns_per_day_max
                               各窗口 ns_per_day 的中位数、最小值、最大值；一个窗口都没有时是 None。窗口
                               只有十来个，所以给的是最小和最大，不是百分位数。
                               median, minimum and maximum of the windows' ns_per_day; None without a
                               window. There are only about ten windows, hence minimum and maximum
                               and no percentiles.
      clock_mhz_p50_median, temperature_c_p50_median
                               各窗口计时循环期间 GPU 图形时钟 (MHz) 和温度 (°C) 中位数的中位数；没有
                               读数时是 None。
                               the median over the windows of the medians of the GPU graphics clock
                               (MHz) and temperature (deg C) during the timed loop; None without
                               readings.
    作废重采的那几次不计入任何一项：windows 里只有每个窗口最后留下来的那一次。
    Discarded attempts enter none of these: `windows` holds the one attempt of each window that
    was kept."""
    mode = contexts or (windows[0].get("contexts") if windows else None) or "per-window"
    setup = sum(w.get("setup_s", 0.0) for w in windows)
    thermal = sum(w.get("thermal_warmup_s", 0.0) for w in windows)
    sampling = sum(w["dynamics_s"] + w["energy_s"] for w in windows)
    speeds = [w["ns_per_day"] for w in windows]
    repeats = [dict(record) for record in one_off_repeats]
    if mode == "shared":
        record = dict(one_off) if one_off else None
        paid = [r.get("total_s", 0.0) for r in ([record] if record else []) + repeats]
        wall_one_off, n_contexts = sum(paid), len(paid)
        wall_setup = wall_one_off + setup
    else:
        record = per_window_one_off(windows)
        costs = [_window_one_off_s(w) for w in windows]
        wall_one_off = sum(cost for cost in costs if cost is not None)
        n_contexts, wall_setup = len(windows), setup
    return {
        "windows": list(windows),
        "contexts": mode,
        "n_contexts": n_contexts,
        "one_off_s": record,
        "one_off_repeats": repeats,
        "wall_one_off_s": wall_one_off,
        "wall_setup_s": wall_setup,
        "wall_thermal_warmup_s": thermal,
        "wall_dynamics_s": sum(w["dynamics_s"] for w in windows),
        "wall_energy_s": sum(w["energy_s"] for w in windows),
        "wall_total_s": sampling,
        "wall_total_with_setup_s": wall_setup + sampling,
        "wall_time_to_solution_s": wall_setup + sampling + thermal,
        "disturbed_windows": sum(1 for w in windows if w.get("disturbed") is True),
        "quiet_check_unavailable_windows": sum(
            1 for w in windows if w.get("disturbed", False) is None
        ),
        "ns_per_day_median": statistics.median(speeds) if speeds else None,
        "ns_per_day_min": min(speeds) if speeds else None,
        "ns_per_day_max": max(speeds) if speeds else None,
        "clock_mhz_p50_median": _gpu_median(windows, "clock_mhz_p50"),
        "temperature_c_p50_median": _gpu_median(windows, "temperature_c_p50"),
    }


def _save_array(path: str, array: np.ndarray) -> None:
    """把数组存成 .npy：先写临时文件再改名，所以磁盘上的文件要么是旧的、要么是完整的新的。
    Save an array as .npy through a temporary file and a rename, so that the file on disk is
    either the old one or the complete new one.

    path   目标文件；临时文件是 path + ".tmp"。 / the target file; the temporary file is
           path + ".tmp".
    array  要保存的数组。 / the array to save.

    改名遇到 PermissionError 时重试几次（共 5 次尝试，间隔 0.2 s）再放弃：输出目录在 /mnt/c 上时，Windows
    一侧的程序可能正好占着旧文件。与 cc.write_json 的做法相同。
    The rename is retried on PermissionError (5 attempts in all, 0.2 s apart) before giving up:
    with the output directory on /mnt/c a Windows program may be holding the old file open at that
    moment. The same policy as cc.write_json."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, array)
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def _remove_if_present(path: str) -> None:
    """删除一个文件；文件不存在、或被别的程序占用（Windows 盘上常见）都不算错误。
    Delete a file; a missing file, or one held open by another program (common on the Windows
    drive), is not an error."""
    try:
        os.remove(path)
    except OSError:
        pass


def _store_check(data: dict[str, Any], json_path: str, check: Mapping[str, Any]) -> None:
    """把哈密顿量检查的结果写进 data 并存盘（供 hamiltonian_check 的 save 回调和 run_leg 使用）。
    Put the result of the Hamiltonian check into `data` and save it (used as the save callback of
    hamiltonian_check and by run_leg).

    data       结果字典，就地修改。 / the result dict, modified in place.
    json_path  结果 JSON 的路径。 / the path of the result JSON.
    check      hamiltonian_check 的返回值（可以是只完成了采样用的分裂的中间结果）。
               what hamiltonian_check returned (possibly the intermediate result that holds the
               sampled splitting only).

    写进 data 的键 / the keys written into `data`:
      hamiltonian_check              check["rows"]：每个 lambda 状态一行
                                     check["rows"]: one row per lambda state
      hamiltonian_check_method       采样用的分裂；结论只看它 / the sampled splitting, the one the
                                     verdict is judged on
      hamiltonian_check_ok           bool：结论 / bool: the verdict
      hamiltonian_check_coordinates  {"window", "lambda"}：坐标取自哪个窗口 / which window the
                                     coordinates come from
      hamiltonian_check_limits       用到的判据 / the limits that were applied
      hamiltonian_check_errors       {分裂: 错误信息}；只在另一种分裂没有算成时才有
                                     {splitting: error text}; present only when the other
                                     splitting did not complete
    副作用 / side effect: 用 cc.write_json 把 data 写到 json_path。
                          writes `data` to json_path with cc.write_json."""
    data["hamiltonian_check"] = check["rows"]
    data["hamiltonian_check_method"] = check["method"]
    data["hamiltonian_check_ok"] = bool(check["ok"])
    data["hamiltonian_check_coordinates"] = check["coordinates"]
    data["hamiltonian_check_limits"] = check["limits"]
    if check["errors"]:
        data["hamiltonian_check_errors"] = dict(check["errors"])
    cc.write_json(json_path, data)


# ==============================================================================================
# 5. 两路的对比、续跑的判断、退出状态：都是纯函数，不用 GPU，由 tests/test_demo3_comparison.py 检验
#    The comparison of the arms, the resume decision, the exit status: pure functions, no GPU,
#    pinned down by tests/test_demo3_comparison.py
# ==============================================================================================
def window_exclusions(
    off_windows: Sequence[Mapping[str, Any]], on_windows: Sequence[Mapping[str, Any]]
) -> tuple[list[int], list[dict[str, Any]]]:
    """按序号把两路的窗口配对，分成"可用于对比的"和"排除的"；返回 (可用的序号, 排除的列表)。
    Pair the windows of the two arms by index and split them into those the comparison may use and
    those it must not; returns (the usable indices, the list of exclusions).

    off_windows, on_windows  两路各自的窗口记录（run_window 的 info，连同 run_leg 加上的 disturbed）。
                             the window records of the two arms (the info of run_window with the
                             disturbed flag run_leg added).

    一个序号可用，要求两路在这个序号上都满足 / an index is usable when, in BOTH arms, its window:
      * 存在；                                              exists;
      * disturbed 不是 True（None 表示无法判断，不算受干扰）；   is not flagged disturbed (None means
                                                            "cannot tell" and does not exclude);
      * finite 不是 False（约化势都是有限数）。               is finite (all reduced potentials finite).
    排除的每一项是 {"index": 序号, "reason": 原因}；原因逐路列出，例如 "off: disturbed; on: non-finite"。
    Every exclusion is {"index": index, "reason": reason}; the reason names each arm, for example
    "off: disturbed; on: non-finite".

    为什么要成对排除：对比是 OFF 除以 ON。一个窗口只要有一路的计时不可信，这一对的比值就不可信；只去掉坏的
    那一路，两路的合计又会来自不同的一组 lambda。
    Why pairs are excluded: the comparison is OFF divided by ON. When the timing of one arm of a
    window cannot be trusted, neither can the ratio of that pair; dropping the bad arm alone would
    make the totals of the two arms come from different sets of lambda."""
    used: list[int] = []
    excluded: list[dict[str, Any]] = []
    for index in range(max(len(off_windows), len(on_windows))):
        reasons = []
        for arm, windows in (("off", off_windows), ("on", on_windows)):
            if index >= len(windows):
                reasons.append("%s: no such window" % arm)
                continue
            if windows[index].get("disturbed") is True:
                reasons.append("%s: disturbed" % arm)
            if windows[index].get("finite", True) is not True:
                reasons.append("%s: non-finite" % arm)
        if reasons:
            excluded.append({"index": index, "reason": "; ".join(reasons)})
        else:
            used.append(index)
    return used, excluded


def break_even(
    setup_off: float, setup_on: float, rate_off: float, rate_on: float
) -> tuple[float | None, str]:
    """窗口多长时两路的总时间相等：返回 (长度 ps 或 None, 属于哪种情况)。四个参数必须是有限数。
    The window length at which the two arms take the same total time: returns (length in ps or
    None, which case applies). The four arguments have to be finite.

    setup_off, setup_on  每个窗口的启动时间 (s)。 / the set-up time per window (s).
    rate_off, rate_on    每采样 1 ps 的墙钟时间 (s/ps)，动力学加能量重算。
                         the wall time per ps of sampling (s/ps), dynamics plus energy sweeps.

    模型：一个窗口的墙钟时间 T(L) = 启动 + 每 ps 的成本 x L，L 是窗口长度 (ps)；两路各是一条直线。
    The model: the wall time of one window is T(L) = set-up + cost per ps x L, with L the window
    length (ps); each arm is a straight line.

    四种情况 / the four cases:
      "crossover"          ON 每 ps 更便宜而启动更贵（rate_off > rate_on 且 setup_on > setup_off）：两条
                           直线交于 L* = (setup_on - setup_off) / (rate_off - rate_on)，窗口比 L* 长，
                           ON 的总时间才少于 OFF。返回 L*。
                           ON is cheaper per ps and dearer to start (rate_off > rate_on and
                           setup_on > setup_off): the lines cross at
                           L* = (setup_on - setup_off) / (rate_off - rate_on), and only for windows
                           longer than L* does ON take less time in total. L* is returned.
      "on_always_ahead"    setup_on <= setup_off 且 rate_on <= rate_off：ON 在任何长度下都不落后，没有
                           交点（两项都相等的平局也归在这里）。返回 None。
                           setup_on <= setup_off and rate_on <= rate_off: ON is never behind at any
                           length and the lines do not cross (the tie, with both equal, is filed
                           here as well). None is returned.
      "on_never_ahead"     setup_on >= setup_off 且 rate_on >= rate_off，并且不是两项都相等：ON 在任何
                           长度下都不领先。返回 None。
                           setup_on >= setup_off and rate_on >= rate_off, not both equal: ON is
                           never ahead at any length. None is returned.
      "reverse_crossover"  余下的一种：ON 启动更便宜而每 ps 更贵。两条直线也相交，但 ON 只在窗口比交点
                           短的时候领先。返回交点；调用方不能把它当作"超过它 ON 就划算"的平衡点。
                           the one case left: ON is cheaper to start and dearer per ps. The lines
                           cross as well, but ON is ahead only for windows shorter than the
                           crossing. The crossing is returned; a caller must not take it for a
                           break-even length beyond which ON pays off.

    这是用四个实测数做的线性外推，不是测量值：它假设启动时间和每 ps 的成本都不随窗口长度变化。
    A linear extrapolation from four measured numbers, not a measurement: it assumes that neither
    the set-up time nor the cost per ps depends on the window length."""
    if rate_off > rate_on and setup_on > setup_off:
        return (setup_on - setup_off) / (rate_off - rate_on), "crossover"
    if setup_on <= setup_off and rate_on <= rate_off:
        return None, "on_always_ahead"
    if setup_on >= setup_off and rate_on >= rate_off:
        return None, "on_never_ahead"
    return (setup_on - setup_off) / (rate_off - rate_on), "reverse_crossover"


def time_to_solution(
    off: Mapping[str, Any],
    on: Mapping[str, Any],
    used: Sequence[int],
    production_ps_actual: float,
    contexts: str,
) -> dict[str, Any]:
    """ "到拿到结果要等多久"：实测的总时间、它的线性模型，以及两种 Context 用法下各自的平衡点。不用 GPU。
    Time to solution: the measured totals, their linear model, and the break-even length for each
    way of using Contexts. No GPU.

    参数 / parameters:
      off, on               两路的记录：用到 windows；shared 时还用到 one_off_s。
                            the records of the two arms: windows and, with shared, one_off_s.
      used                  参与对比的窗口序号（window_exclusions 的结果）。
                            the indices of the windows the comparison uses (from window_exclusions).
      production_ps_actual  每个窗口实际模拟的长度 (ps)。 / the simulated length of one window (ps).
      contexts              这次运行的 Context 用法："shared" 或 "per-window"。
                            how this run used Contexts: "shared" or "per-window".

    模型（每一路一条直线，L 是窗口长度 ps，n 是窗口数）
    The model (one straight line per arm; L is the window length in ps, n the number of windows):
        wall(L) = one_off_s x (1 if shared else n) + n x (per_window_overhead_s + L x sampling_s_per_ps)
      one_off_s              一个 Context 的一次性开销（ONE_OFF_PARTS）。shared：这一路实测的那一次；
                             per-window：用到的窗口的平均值。
                             the one-off cost of a Context (ONE_OFF_PARTS). shared: the one
                             measurement of the arm; per-window: the mean over the used windows.
      per_window_overhead_s  用到的窗口的 window_overhead_s 的平均值。
                             the mean of window_overhead_s over the used windows.
      sampling_s_per_ps      (dynamics_s + energy_s) 之和 / (n x production_ps_actual)。
                             the summed dynamics_s + energy_s / (n x production_ps_actual).
    这三个数都用平均值，所以在 L = production_ps_actual、Context 用法和本次相同处，模型正好等于 measured。
    All three are means, so at L = production_ps_actual and in the mode this run used, the model
    equals `measured` exactly.

    返回 / returns:
      contexts, n_windows, production_ps_actual
                             这次运行的 Context 用法、用到的窗口数 n、窗口长度。
                             the mode of this run, the number n of used windows, the window length.
      one_off_s_off, one_off_s_on, one_off_parts_off, one_off_parts_on
                             模型里的 one_off_s，以及它的三段。 / one_off_s of the model and its
                             three parts.
      per_window_overhead_s_off, per_window_overhead_s_on, sampling_s_per_ps_off,
      sampling_s_per_ps_on   模型里的另外两个数。 / the other two numbers of the model.
      measured               {"off_s", "on_s", "speedup"}：两路实测的总时间和它们的比（OFF / ON）。包括和
                             不包括什么见 includes / excludes。
                             {"off_s", "on_s", "speedup"}: the measured totals of the two arms and
                             their ratio (OFF / ON). includes / excludes say what is in them.
      break_even_ps_per_window, break_even_reason
                             各有 "shared" 和 "per_window" 两项：在那种 Context 用法下，每个窗口至少多长
                             ON 的总时间才少于 OFF（模型里两条直线的交点），以及属于 break_even 的哪种
                             情况。只有 "crossover" 时长度是一个数，否则是 None。
                             each with the entries "shared" and "per_window": the window length from
                             which ON takes less time in total than OFF in that mode (where the two
                             lines of the model cross), and which case of break_even applies. The
                             length is a number for "crossover" only and None otherwise.
      reverse_crossover_ps_per_window
                             只在某种用法属于 "reverse_crossover" 时出现：ON 只在窗口短于它时领先。
                             present only when a mode is a "reverse_crossover": ON is ahead only for
                             windows shorter than this.
      model, includes, excludes, note
                             模型的公式、measured 的范围，以及"平衡点是外推"的提醒。
                             the formula of the model, the scope of `measured`, and the reminder
                             that the break-evens are extrapolations.
      void_reason            算不出来时出现（没有可用的窗口、窗口长度不是正数、记录不全）；这时上面的数
                             都是 None。
                             present when nothing can be computed (no usable window, a window length
                             that is not positive, incomplete records); the numbers above are all
                             None then.

    两个平衡点用的是同一组实测数，差别只在一次性的开销摊到几个窗口上：shared 是 one_off_s / n，per_window
    是 one_off_s。它们是由这一次运行线性外推出来的，不是测量值。
    Both break-evens use the same measured numbers and differ only in how many windows share the
    one-off cost: one_off_s / n with shared, one_off_s with per_window. They are linear
    extrapolations from this one run, not measurements."""
    n = len(used)
    out: dict[str, Any] = {
        "contexts": contexts,
        "n_windows": n,
        "production_ps_actual": production_ps_actual,
        "one_off_s_off": None,
        "one_off_s_on": None,
        "one_off_parts_off": None,
        "one_off_parts_on": None,
        "per_window_overhead_s_off": None,
        "per_window_overhead_s_on": None,
        "sampling_s_per_ps_off": None,
        "sampling_s_per_ps_on": None,
        "measured": {"off_s": None, "on_s": None, "speedup": None},
        "break_even_ps_per_window": {"shared": None, "per_window": None},
        "break_even_reason": {"shared": None, "per_window": None},
        "model": (
            "wall(L) = one_off_s x (1 if shared else n_windows) + n_windows x "
            "(per_window_overhead_s + L x sampling_s_per_ps)"
        ),
        "includes": TIME_TO_SOLUTION_INCLUDES,
        "excludes": TIME_TO_SOLUTION_EXCLUDES,
        "note": (
            "measured: this run, the windows used by the comparison. The break-evens are linear "
            "extrapolations from this one run, not measurements."
        ),
    }
    if n == 0 or not production_ps_actual > 0.0:
        out["void_reason"] = "no usable window, or a window length that is not positive"
        return out
    numbers: dict[str, dict[str, float]] = {}
    for arm, record in (("off", off), ("on", on)):
        windows = [(record.get("windows") or [])[i] for i in used]
        overheads = [window_overhead_s(w, contexts) for w in windows]
        if contexts == "shared":
            one_off_record = record.get("one_off_s") or {}
            parts = {part: one_off_record.get(part) for part in ONE_OFF_PARTS}
            one_off = one_off_record.get("total_s")
        else:
            costs = [_window_one_off_s(w) for w in windows]
            complete = all(cost is not None for cost in costs)
            parts = {
                part: statistics.fmean(w[part] for w in windows) if complete else None
                for part in ONE_OFF_PARTS
            }
            one_off = statistics.fmean(costs) if complete else None
        if not _is_number(one_off) or any(value is None for value in overheads):
            out["void_reason"] = (
                "the %s arm has no complete record of its one-off cost and per-window overhead"
                % arm.upper()
            )
            return out
        sampling = sum(w["dynamics_s"] + w["energy_s"] for w in windows)
        numbers[arm] = {
            "one_off": one_off,
            "overhead": sum(overheads) / n,
            "rate": sampling / (n * production_ps_actual),
            "measured": one_off * (1 if contexts == "shared" else n) + sum(overheads) + sampling,
        }
        out["one_off_s_" + arm] = one_off
        out["one_off_parts_" + arm] = parts
        out["per_window_overhead_s_" + arm] = numbers[arm]["overhead"]
        out["sampling_s_per_ps_" + arm] = numbers[arm]["rate"]
        out["measured"][arm + "_s"] = numbers[arm]["measured"]
    out["measured"]["speedup"] = _ratio(numbers["off"]["measured"], numbers["on"]["measured"])
    # 每个窗口摊到的固定开销 = 一次性开销摊下来的那一份 + 窗口自己的开销；平衡点就是 break_even 的交点。
    # The fixed cost per window = its share of the one-off cost + the window's own overhead; the
    # break-even is the crossing break_even computes.
    for mode, share in (("shared", 1.0 / n), ("per_window", 1.0)):
        length, reason = break_even(
            numbers["off"]["one_off"] * share + numbers["off"]["overhead"],
            numbers["on"]["one_off"] * share + numbers["on"]["overhead"],
            numbers["off"]["rate"],
            numbers["on"]["rate"],
        )
        out["break_even_reason"][mode] = reason
        if reason == "crossover":
            out["break_even_ps_per_window"][mode] = length
        elif reason == "reverse_crossover":
            out.setdefault("reverse_crossover_ps_per_window", {})[mode] = length
    return out


def build_comparison(
    off: Mapping[str, Any],
    on: Mapping[str, Any],
    production_ps_actual: float,
    cuda_cache_disabled: bool | None = None,
    contexts: str | None = None,
) -> dict[str, Any]:
    """两路的对比（结果 JSON 的 "comparison"），只用两路都干净、数值有限的窗口。不用 GPU，不打印。
    The comparison of the two arms ("comparison" of the result JSON), built only from windows that
    are clean and finite in both arms. No GPU, nothing printed.

    参数 / parameters:
      off, on               两路的记录（data["engines"] 里的 ARM）：用到 windows、one_off_s、n_contexts，
                            以及 MBAR 给出的 dg_kcal_mol、ddg_kcal_mol。
                            the records of the two arms (ARM of data["engines"]): windows,
                            one_off_s, n_contexts and the dg_kcal_mol and ddg_kcal_mol from MBAR
                            are used.
      production_ps_actual  每个窗口实际模拟的长度 (ps)，见 sampling_plan。
                            the simulated length of one window (ps), see sampling_plan.
      cuda_cache_disabled   本次运行是否关着 CUDA 的 JIT 磁盘缓存（CUDA_CACHE_DISABLE=1）；原样记进
                            setup_conditions。
                            whether the JIT disk cache of CUDA was off in this run
                            (CUDA_CACHE_DISABLE=1); recorded as it is in setup_conditions.
      contexts              这次运行的 Context 用法；None = 取 ON 那一路记录里的 "contexts"（旧记录没有，按
                            "per-window"）。
                            how this run used Contexts; None = "contexts" of the ON record
                            ("per-window" for an old record, which has none).

    返回的键（"比" 都是 OFF 除以 ON，大于 1 表示 ON 更快；除了自由能和整步 graph 两项，全部只用
    windows_used 里的窗口）
    the returned keys (every ratio is OFF divided by ON, so above 1 means ON is faster; all but the
    free energy and the whole-step graph entries use the windows of windows_used only):
      n_windows_used, windows_used, windows_excluded
                                      用了几个窗口、它们的序号、被排除的窗口和原因（window_exclusions）。
                                      how many windows were used, their indices, and the excluded
                                      windows with the reasons (window_exclusions).
      n_windows_quiet_check_unavailable
                                      用到的窗口里，有几个的 disturbed 是 None（无法判断，仍然用了）。
                                      how many of the used windows have disturbed None (could not be
                                      judged, used all the same).
      void_reason                     一个可用的窗口都没有时出现；这时下面的比值都是 None。
                                      present when not one window is usable; every ratio below is
                                      None then.
      dynamics_speedup                用到的窗口的 dynamics_s 之和的比。
                                      the ratio of the summed dynamics_s of the used windows.
      dynamics_speedup_per_window     每个用到的窗口各自的比（顺序同 windows_used），以及它们的
      ..._median, ..._min, ..._max    中位数、最小值、最大值。窗口只有十来个，而且 lambda 各不相同，所以给
                                      最小和最大，不给百分位数。
                                      the ratio of every used window (in the order of windows_used)
                                      with their median, minimum and maximum. There are only about
                                      ten windows, and they differ in lambda, hence minimum and
                                      maximum and no percentiles.
      energy_sweep_ratio_off_over_on  energy_s 之和的比（OFF 除以 ON，读法和上面其他的比相同）。
                                      the ratio of the summed energy_s (OFF divided by ON, read like
                                      the other ratios above).
      total_speedup                   (dynamics_s + energy_s) 之和的比，不含启动。
                                      the ratio of the summed dynamics_s + energy_s, the set-up not
                                      included.
      time_to_solution                见 time_to_solution：实测的总时间、模型、两种 Context 用法下的平衡点。
                                      一个可用的窗口都没有时是 None。
                                      see time_to_solution: the measured totals, the model and the
                                      break-evens of the two ways of using Contexts. None when not
                                      one window is usable.
      --- "每个窗口一个 Context" 的读法（上一版的键，保留）---
      --- the per-window reading (the keys of the previous version, kept) ---
      per_window_reading              {"source", "note"}：下面这一组数是怎么来的。source 是 "windows"
                                      （per-window 的运行：直接由各窗口的记录算出）或 "one_off"（shared 的
                                      运行：每个窗口的启动 = 这一路实测一次的 one_off_s + 用到的窗口预热的
                                      平均值，即"如果每个窗口都新建一个 Context，各要付多少"；这种读法是
                                      换算出来的，不是这次运行测到的）。
                                      {"source", "note"}: where the numbers of this group come from.
                                      source is "windows" (a per-window run: computed from the window
                                      records directly) or "one_off" (a shared run: the set-up per
                                      window = one_off_s, measured once for the arm, + the mean
                                      warm-up of the used windows, i.e. what each window would pay if
                                      it built a Context of its own; this reading is a conversion and
                                      not what this run measured).
      setup_parts                     一个窗口的 setup_s 由哪几段组成（SETUP_PARTS）。 / the parts that
                                      make up the setup_s of a window (SETUP_PARTS).
      setup_s_per_window_off, setup_s_per_window_on
                                      每个窗口的启动时间 (s)。per-window：用到的窗口 setup_s 的平均值（合计
                                      除以窗口数，和下面两个比值、平衡点用的是同一个数）；shared：见
                                      per_window_reading。
                                      the set-up time per window (s). per-window: the mean of setup_s
                                      over the used windows (total over count, the number the two
                                      ratios below and the break-even use); shared: see
                                      per_window_reading.
      context_s_median_off, context_s_median_on, first_use_s_median_off, first_use_s_median_on,
      first_sweep_s_median_off, first_sweep_s_median_on, state_switch_s_median_off,
      state_switch_s_median_on, warmup_s_median_off, warmup_s_median_on,
      thermal_warmup_s_median_off, thermal_warmup_s_median_on
                                      启动各段和热身在用到的窗口上的中位数 (s)。shared 时前三项取这一路
                                      one_off_s 里的值（只测了一次，不是中位数）。插件推迟到第一次求力
                                      才做的设备端准备落在 first_use_s 里（见 run_window）。
                                      the medians over the used windows of the parts of the set-up
                                      and of the thermal warm-up (s). With shared the first three are
                                      the values of the arm's one_off_s (one measurement, no median).
                                      The device set-up the plugin defers to the first force
                                      evaluation falls into first_use_s (see run_window).
      sampling_plus_setup_speedup     (每个窗口的启动 x 窗口数 + dynamics_s + energy_s 之和) 的比。
      total_speedup_including_setup   同一个数，保留给旧的读取方。
                                      the ratio of (set-up per window x windows + the summed
                                      dynamics_s + energy_s); the second key holds the same number
                                      for older readers.
      excludes                        上面这个比不包括什么（SPEEDUP_EXCLUDES）。
                                      what that ratio leaves out (SPEEDUP_EXCLUDES).
      sampling_s_per_ps_off, sampling_s_per_ps_on
                                      每采样 1 ps 花的墙钟时间 (s/ps) = (dynamics_s + energy_s) 之和 /
                                      (用到的窗口数 x production_ps_actual)。
                                      wall time per ps of sampling (s/ps) = the summed dynamics_s +
                                      energy_s / (used windows x production_ps_actual).
      break_even_ps_per_window        平衡点 (ps)：每个窗口都新建一个 Context 时，每个窗口实际采样超过它，ON
                                      的总时间（含启动）才少于 OFF。只在 break_even_reason 是 "crossover" 时
                                      是一个数。
                                      the break-even length (ps): with a new Context for every
                                      window, ON takes less total time (set-up included) than OFF
                                      once a window is sampled for longer. A number only when
                                      break_even_reason is "crossover".
      break_even_reason               "crossover"、"on_always_ahead"、"on_never_ahead" 或
                                      "reverse_crossover"，见 break_even。
                                      one of the four cases of break_even.
      break_even_ps_total_one_context 同一个商的另一种读法：每一路只建一个 Context 时启动只付一次，全部窗口
                                      合计采样超过这个长度 ON 才划算。time_to_solution 给出按实测的每窗口
                                      开销算的、更准确的 shared 平衡点。
                                      the same quotient read differently: with one Context per arm
                                      the set-up is paid once, and ON pays off once the sampling of
                                      all windows together exceeds this length. time_to_solution
                                      holds the more exact shared break-even, computed with the
                                      measured overhead per window.
      reverse_crossover_ps_per_window 只在 "reverse_crossover" 时出现：ON 只在窗口短于它时领先。
                                      present with "reverse_crossover" only: ON is ahead only for
                                      windows shorter than this.
      setup_conditions                这些数成立的条件：{"cuda_cache_disabled": 是否关着 JIT 磁盘缓存（打开
                                      缓存会不会改变两路的启动时间，没有测过：本项目一律关着它），
                                      "contexts": 这次运行的 Context 用法, "contexts_per_arm": ON 这一路建了
                                      几个 Context}。
                                      the conditions these numbers hold under:
                                      {"cuda_cache_disabled": whether the JIT disk cache was off
                                      (whether the cache would change the set-up time of either arm
                                      is not measured: this project keeps it off), "contexts": how
                                      this run used Contexts, "contexts_per_arm": the number of
                                      Contexts the ON arm built}.
      clock_mhz_p50_median_off, clock_mhz_p50_median_on, temperature_c_p50_median_off,
      temperature_c_p50_median_on, clock_ratio_on_over_off
                                      计时循环期间 GPU 时钟 (MHz) 和温度 (°C) 的中位数在用到的窗口上的
                                      中位数，以及两路时钟之比。本项目不锁定 GPU 时钟（上游的 benchmark
                                      会锁，见 upstream/tests/gpu_clocks.py），所以两路是否跑在同样的时钟上
                                      要看这几个数。
                                      the medians over the used windows of the median GPU clock (MHz)
                                      and temperature (deg C) during the timed loop, and the ratio of
                                      the two clocks. This project does not lock the GPU clocks
                                      (upstream's benchmarks do, see upstream/tests/gpu_clocks.py),
                                      so these numbers are what shows whether both arms ran at the
                                      same clock.
      whole_step_graph_replays_on     ON 全部窗口 wholeStepGraphReplayCount 之和。
                                      the sum of wholeStepGraphReplayCount over all ON windows.
      dg_difference_kcal_mol          dG(ON) - dG(OFF)；两路的 dG 和误差都是有限数时才有。自由能用的是
                                      全部窗口的样本：别的任务干扰的是计时，不是采样到的构型。
                                      dG(ON) - dG(OFF); present only when dG and its error are finite
                                      in both arms. The free energy uses the samples of every window:
                                      another job disturbs the timing, not the configurations sampled.
      dg_combined_sigma_kcal_mol      sqrt(sigma_ON^2 + sigma_OFF^2)：把两路的统计误差当作相互独立。
                                      sqrt(sigma_ON^2 + sigma_OFF^2): the statistical errors of the
                                      two arms taken as independent.
    report() 再加上 plain_md_npt_speedup_reference 和 plain_md_reference_rejected。
    report() adds plain_md_npt_speedup_reference and plain_md_reference_rejected."""
    off_w = list(off.get("windows") or [])
    on_w = list(on.get("windows") or [])
    mode = contexts or on.get("contexts") or off.get("contexts") or "per-window"
    used, excluded = window_exclusions(off_w, on_w)
    c: dict[str, Any] = {
        "n_windows_used": len(used),
        "windows_used": used,
        "windows_excluded": excluded,
        "n_windows_quiet_check_unavailable": sum(
            1
            for i in used
            if off_w[i].get("disturbed", False) is None or on_w[i].get("disturbed", False) is None
        ),
        "dynamics_speedup": None,
        "dynamics_speedup_per_window": [],
        "dynamics_speedup_per_window_median": None,
        "dynamics_speedup_per_window_min": None,
        "dynamics_speedup_per_window_max": None,
        "energy_sweep_ratio_off_over_on": None,
        "total_speedup": None,
        "time_to_solution": None,
        "per_window_reading": {
            "source": "one_off" if mode == "shared" else "windows",
            "note": (
                "computed from the one-off cost measured once per arm (this run used shared "
                "Contexts): what each window would pay with a Context of its own"
                if mode == "shared"
                else "measured: this run built a Context for every window"
            ),
        },
        "setup_parts": list(SETUP_PARTS),
        "setup_s_per_window_off": None,
        "setup_s_per_window_on": None,
        "sampling_plus_setup_speedup": None,
        "total_speedup_including_setup": None,
        "excludes": SPEEDUP_EXCLUDES,
        "sampling_s_per_ps_off": None,
        "sampling_s_per_ps_on": None,
        "break_even_ps_per_window": None,
        "break_even_reason": None,
        "break_even_ps_total_one_context": None,
        "setup_conditions": {
            "cuda_cache_disabled": cuda_cache_disabled,
            "contexts": mode,
            "contexts_per_arm": (on.get("n_contexts") or 1) if mode == "shared" else len(on_w),
        },
        "clock_ratio_on_over_off": None,
        "whole_step_graph_replays_on": sum(w.get("wholeStepGraphReplayCount", 0) for w in on_w),
    }
    if all(_is_number(arm.get(k)) for arm in (on, off) for k in ("dg_kcal_mol", "ddg_kcal_mol")):
        c["dg_difference_kcal_mol"] = on["dg_kcal_mol"] - off["dg_kcal_mol"]
        c["dg_combined_sigma_kcal_mol"] = (
            on["ddg_kcal_mol"] ** 2 + off["ddg_kcal_mol"] ** 2
        ) ** 0.5
    if not used:
        c["void_reason"] = (
            "no window is clean (not disturbed) and finite in both arms: all %d excluded"
            % len(excluded)
        )
        return c

    def total(windows: Sequence[Mapping[str, Any]], key: str) -> float:
        """用到的窗口在 key 这一项上的合计。 / The sum of `key` over the used windows."""
        return sum(windows[i].get(key, 0.0) for i in used)

    n_used = len(used)
    dynamics_off, dynamics_on = total(off_w, "dynamics_s"), total(on_w, "dynamics_s")
    energy_off, energy_on = total(off_w, "energy_s"), total(on_w, "energy_s")
    sampling_off, sampling_on = dynamics_off + energy_off, dynamics_on + energy_on
    # 逐窗口的比和 windows_used 一一对应；某个窗口的动力学时间不是正数时（实际的计时不会这样）那一项
    # 是 None，不参与中位数和范围。
    # The per-window ratios correspond one to one to windows_used; an entry is None when the
    # dynamics time of that window is not a positive number (a real timing never is), and such an
    # entry takes no part in median and range.
    per_window = [_ratio(off_w[i].get("dynamics_s"), on_w[i].get("dynamics_s")) for i in used]
    valid = [ratio for ratio in per_window if ratio is not None]
    c["dynamics_speedup"] = _ratio(dynamics_off, dynamics_on)
    c["dynamics_speedup_per_window"] = per_window
    if valid:
        c["dynamics_speedup_per_window_median"] = statistics.median(valid)
        c["dynamics_speedup_per_window_min"] = min(valid)
        c["dynamics_speedup_per_window_max"] = max(valid)
    c["energy_sweep_ratio_off_over_on"] = _ratio(energy_off, energy_on)
    c["total_speedup"] = _ratio(sampling_off, sampling_on)
    c["time_to_solution"] = time_to_solution(off, on, used, production_ps_actual, mode)

    # ---- "每个窗口一个 Context" 的读法 / the per-window reading ----
    # 每个窗口的墙钟时间 = 启动 + 每 ps 的采样成本 x 窗口长度，两路各是一条直线。两路的启动和每 ps 的成本
    # 谁高谁低，由这次运行的数决定；两条直线相交时交点怎么读，见 break_even 的四种情况。启动用平均值：合计
    # 除以窗口数，这样平衡点正好是两路总时间相等的地方。
    # Wall time per window = set-up + sampling cost per ps x window length, one straight line per
    # arm. Which arm has the higher set-up and which the higher cost per ps is for the numbers of
    # the run to say; when the two lines cross, the four cases of break_even say how to read the
    # crossing. The set-up enters as its mean, total over count, so that the break-even is exactly
    # where the totals of the two arms are equal.
    for part in (*SETUP_PARTS, "thermal_warmup_s"):
        for arm, windows in (("off", off_w), ("on", on_w)):
            values = [windows[i][part] for i in used if _is_number(windows[i].get(part))]
            c["%s_median_%s" % (part, arm)] = statistics.median(values) if values else None
    setups: dict[str, float | None] = {}
    for arm, record, windows in (("off", off, off_w), ("on", on, on_w)):
        if mode != "shared":
            setups[arm] = total(windows, "setup_s") / n_used
            continue
        # shared：换算成"每个窗口都新建一个 Context"要付的启动 = 实测一次的一次性开销 + 预热的平均值。
        # shared: converted to what each window would pay with a Context of its own = the one-off
        # cost measured once + the mean warm-up.
        one_off = record.get("one_off_s") or {}
        for part in ONE_OFF_PARTS:
            c["%s_median_%s" % (part, arm)] = one_off.get(part)
        setups[arm] = (
            one_off["total_s"] + total(windows, "warmup_s") / n_used
            if _is_number(one_off.get("total_s"))
            else None
        )
    setup_off, setup_on = setups["off"], setups["on"]
    c["setup_s_per_window_off"], c["setup_s_per_window_on"] = setup_off, setup_on
    if setup_off is not None and setup_on is not None:
        c["sampling_plus_setup_speedup"] = _ratio(
            n_used * setup_off + sampling_off, n_used * setup_on + sampling_on
        )
        c["total_speedup_including_setup"] = c["sampling_plus_setup_speedup"]
    if production_ps_actual > 0.0:
        rate_off = sampling_off / (n_used * production_ps_actual)
        rate_on = sampling_on / (n_used * production_ps_actual)
        c["sampling_s_per_ps_off"], c["sampling_s_per_ps_on"] = rate_off, rate_on
        if setup_off is not None and setup_on is not None:
            length, reason = break_even(setup_off, setup_on, rate_off, rate_on)
            c["break_even_reason"] = reason
            if reason == "crossover":
                c["break_even_ps_per_window"] = length
                c["break_even_ps_total_one_context"] = length
            elif reason == "reverse_crossover":
                c["reverse_crossover_ps_per_window"] = length

    # ---- 两路是不是跑在同样的 GPU 状态上 / did both arms run on the same state of the GPU ----
    for key in ("clock_mhz_p50", "temperature_c_p50"):
        for arm, windows in (("off", off_w), ("on", on_w)):
            c["%s_median_%s" % (key, arm)] = _gpu_median([windows[i] for i in used], key)
    c["clock_ratio_on_over_off"] = _ratio(
        c["clock_mhz_p50_median_on"], c["clock_mhz_p50_median_off"]
    )
    return c


def plain_md_reference(
    md: Mapping[str, Any] | None, n_atoms: int, simulate: bool = False
) -> tuple[dict[str, Any] | None, str | None]:
    """从 demo2 的结果里取大小最接近的普通 MD 的 NPT 加速比作对照；返回 (对照, None) 或 (None, 拒绝的原因)。
    Take the NPT speedup of the plain MD system closest in size from a demo2 result as a
    reference; returns (reference, None) or (None, the reason for rejecting it). No GPU.

    md        demo2_md_on_off.json 的内容；None 表示没有这个文件。
              the content of demo2_md_on_off.json; None when there is no such file.
    n_atoms   本 FEP 体系的原子数；对照取原子数最接近的那个体系。
              the atom count of this FEP system; the reference is the system closest to it.
    simulate  本次运行是不是模拟运行。 / whether this run is a simulated one.

    对照只在下面的条件全部满足时才给出，否则说明原因 / the reference is given only when all of
    the following hold; otherwise the reason is stated:
      * 本次运行和 demo2 的文件都不是模拟运行的结果；
        neither this run nor the demo2 file is simulated;
      * demo2 的文件是完整的：没有 "incomplete" 标记（它在 demo2 运行期间一直在，正常结束时才删除）；
        the demo2 file is complete: it carries no "incomplete" marker (present while demo2 runs
        and removed only at its normal end);
      * 不是 --quick 的运行（那只是流程检查）；
        it is not a --quick run (a check of the control flow only);
      * 原子数最接近的那个体系有 NPT 的测量，并且 demo2 给它的结论是 clean（没有任何标记：受干扰、
        不稳定、几次重复不一致、时钟不一致 ...）；
        the system closest in atom count has an NPT measurement, and demo2's verdict on it is
        clean (no flag at all: disturbed, unstable, repeats that disagree, clocks that differ ...);
      * 它的 speedup 是一个有限的数。
        its speedup is a finite number.
    体系按原子数选定，不按是否干净挑选：最接近的那个被标记了，就没有对照，而不是换一个更远的。
    The system is chosen by atom count and not by cleanliness: when the closest one is flagged
    there is no reference, rather than a more distant system in its place.

    对照是 {"system": 名字, "n_atoms": 原子数, "speedup": NPT 加速比}。
    The reference is {"system": name, "n_atoms": atom count, "speedup": NPT speedup}."""
    if simulate:
        return None, "this run is simulated: its speed ratios mean nothing"
    if md is None:
        return None, "no demo2_md_on_off.json in the output directory"
    if (md.get("environment") or {}).get("simulated"):
        return None, "the demo2 file comes from a simulated run"
    if "incomplete" in md:
        return None, "the demo2 file is incomplete (a run in progress or an interrupted one)"
    if (md.get("settings") or {}).get("quick"):
        return None, "the demo2 file comes from a --quick run"
    candidates = [
        system
        for system in md.get("systems") or []
        if _is_number(system.get("n_atoms"))
        and isinstance((system.get("runs") or {}).get("npt"), Mapping)
    ]
    if not candidates:
        return None, "the demo2 file holds no NPT measurement"
    system = min(candidates, key=lambda entry: abs(entry["n_atoms"] - n_atoms))
    run = system["runs"]["npt"]
    label = "%s (%d atoms)" % (system.get("name"), system["n_atoms"])
    if "clean" not in run:
        return None, (
            "the NPT run of %s carries no clean verdict (written by an older demo2)" % label
        )
    if run["clean"] is not True:
        flags = run.get("flags") or {}
        listed = "; ".join(
            "%s: %s" % (part, ", ".join(str(flag) for flag in flags[part]))
            for part in ("off", "on", "run")
            if flags.get(part)
        )
        return None, "the NPT run of %s is flagged (%s)" % (label, listed or "no flag listed")
    if not _is_number(run.get("speedup")):
        return None, "the NPT run of %s has no speedup" % label
    return (
        {"system": system.get("name"), "n_atoms": system["n_atoms"], "speedup": run["speedup"]},
        None,
    )


def run_identity(data: Mapping[str, Any]) -> dict[str, Any]:
    """一个结果字典里"这是哪一个计算"的那些值：IDENTITY_KEYS 和 "settings" 里的 IDENTITY_SETTINGS。
    The values of a result dict that say which calculation it is: IDENTITY_KEYS and the
    IDENTITY_SETTINGS inside "settings".

    data  本次运行的结果字典，或从磁盘读回的 JSON。 / the result dict of this run, or a JSON read
          back from disk.
    返回 / returns: {键: 值}；settings 里的键写成 "settings.<名字>"；没有记录的值是 None。
                    {key: value}; the keys of settings are spelled "settings.<name>"; a value that
                    is not on record is None."""
    settings = data.get("settings") or {}
    identity = {key: data.get(key) for key in IDENTITY_KEYS}
    identity.update({"settings." + key: settings.get(key) for key in IDENTITY_SETTINGS})
    return identity


def resume_plan(
    on_disk: Mapping[str, Any] | None,
    this_run: Mapping[str, Any],
    array_windows: Mapping[str, int | None],
    engines: Sequence[str],
) -> dict[str, Any]:
    """决定能不能从磁盘上的文件续跑，以及每一路已经采完了几个窗口。纯函数：不读文件，不用 GPU。
    Decide whether the files on disk can be resumed from, and how many windows each arm has
    finished. A pure function: it reads no file and uses no GPU.

    参数 / parameters:
      on_disk        磁盘上那个结果 JSON 的内容；None 表示没有文件或读不了。
                     the content of the result JSON on disk; None when there is none or it cannot
                     be read.
      this_run       本次运行的结果字典（已经填好体系、长度、settings 和 environment）。
                     the result dict of this run (system, lengths, settings and environment filled
                     in).
      array_windows  {引擎: 磁盘上那一路的 partial 约化势数组里有几个窗口}；文件不存在、形状不对或含有
                     非有限数时是 None（见 _load_partial_array）。
                     {engine: the number of windows in that arm's partial array of reduced
                     potentials on disk}; None when the file is missing, has the wrong shape or
                     holds non-finite numbers (see _load_partial_array).
      engines        本次运行要采样的引擎。 / the engines this run samples.

    返回 / returns:
      {"resume": bool, "finished": {引擎: 已经采完的窗口数}, "reason": 一句英文的说明}
      {"resume": bool, "finished": {engine: number of finished windows}, "reason": one sentence}
      finished 只列出至少有一个窗口可以读回的引擎；resume 为 False 时它是空的。
      `finished` lists only engines with at least one window to read back; it is empty when
      resume is False.

    续跑要求下面的条件全部成立 / a resume requires all of the following:
      1. 磁盘上是 demo3 的结果，stage 是 RESUME_STAGES 之一（采样中途停下的）；
         the file is a demo3 result whose stage is one of RESUME_STAGES (stopped during sampling);
      2. 它和本次运行是同一个计算：run_identity 的每一项都有记录并且相等。旧版本写的文件没有记录种子
         （没有 "settings"），所以不会被续跑；
         it is the same calculation as this run: every entry of run_identity is on record and
         equal. A file written by an older version records no seed (it has no "settings") and is
         therefore never resumed;
      3. 代码没有变：MEASUREMENT_CODE 里的文件，本次运行有指纹的，磁盘上的指纹必须相同；
         the code is unchanged: for each file of MEASUREMENT_CODE this run has a fingerprint of,
         the fingerprint on disk has to be the same;
      4. 至少有一路既有窗口记录（JSON 的 engines_partial），又有对应的约化势（partial 数组）。
         at least one arm has both window records (engines_partial of the JSON) and the reduced
         potentials that belong to them (the partial array).
    每一路采完的窗口数取 JSON 里的窗口数和数组里的窗口数中较小的一个：每个窗口之后先写数组、再写
    JSON，进程恰好死在两次写盘之间时，数组会多出一个 JSON 还不知道的窗口。
    The number of finished windows of an arm is the smaller of the count in the JSON and the count
    in the array: after every window the array is written first and the JSON second, so a process
    that dies between the two writes leaves one window in the array the JSON does not know of."""

    def refuse(reason: str) -> dict[str, Any]:
        """不续跑，并说明原因。 / No resume, with the reason."""
        return {"resume": False, "finished": {}, "reason": reason}

    if not isinstance(on_disk, Mapping):
        return refuse("no readable result file of an earlier run")
    if on_disk.get("kind") != "fep_on_off":
        return refuse("the file on disk is not a demo3 result")
    if on_disk.get("stage") not in RESUME_STAGES:
        return refuse(
            "the file on disk is at stage %r; only a run that stopped during sampling is resumed"
            % (on_disk.get("stage"),)
        )
    theirs, ours = run_identity(on_disk), run_identity(this_run)
    unrecorded = [key for key, value in theirs.items() if value is None]
    if unrecorded:
        return refuse(
            "the file on disk does not record %s (written by an older version of this script)"
            % ", ".join(unrecorded)
        )
    different = [key for key in ours if ours[key] != theirs[key]]
    if different:
        return refuse(
            "the file on disk is a different calculation: "
            + ", ".join("%s %r -> %r" % (key, theirs[key], ours[key]) for key in different)
        )
    our_code = (this_run.get("environment") or {}).get("code") or {}
    their_code = (on_disk.get("environment") or {}).get("code") or {}
    changed = [
        name
        for name in MEASUREMENT_CODE
        if name in our_code and our_code[name] != their_code.get(name)
    ]
    if changed:
        return refuse("the code changed since the interrupted run: " + ", ".join(changed))
    n_windows = this_run.get("n_windows") or 0
    finished: dict[str, int] = {}
    for engine in engines:
        records = ((on_disk.get("engines_partial") or {}).get(engine) or {}).get("windows")
        in_json = len(records) if isinstance(records, list) else 0
        count = min(in_json, array_windows.get(engine) or 0, n_windows)
        if count > 0:
            finished[engine] = count
    if not finished:
        return refuse("no finished window with its reduced potentials on disk")
    return {
        "resume": True,
        "finished": finished,
        "reason": "same calculation, same code: "
        + ", ".join("%s %d window(s)" % (engine.upper(), n) for engine, n in finished.items()),
    }


def _load_partial_array(path: str, n_samples: int, n_states: int) -> np.ndarray | None:
    """读回一路的 partial 约化势数组；文件不存在、读不了、形状不是 (窗口, n_samples, n_states) 或含有
    非有限数时返回 None。
    Read back the partial array of reduced potentials of one arm; None when the file is missing,
    unreadable, not of shape (windows, n_samples, n_states), or holds non-finite numbers.

    path       这一路的 partial 文件的路径（leg_files 的 "u_kn_partial"）。 / the path of the partial
               file of the arm ("u_kn_partial" of leg_files).
    n_samples  本次运行每个窗口的样本数。 / the number of samples per window of this run.
    n_states   lambda 状态数（= 窗口数）。 / the number of lambda states (= windows)."""
    try:
        array = np.load(path, allow_pickle=False)
    # OSError：文件不存在；ValueError：不是 .npy 文件；EOFError：空文件。
    # OSError: no such file; ValueError: not an .npy file; EOFError: an empty file.
    except (OSError, ValueError, EOFError):
        return None
    if not isinstance(array, np.ndarray):
        return None  # .npz 压缩包之类 / an .npz archive and the like
    if array.ndim != 3 or array.shape[1:] != (n_samples, n_states):
        return None
    if not np.all(np.isfinite(array)):
        return None
    return array


def load_resume_state(
    out_dir: str, this_run: Mapping[str, Any], engines: Sequence[str], n_samples: int
) -> dict[str, Any]:
    """读磁盘上这一支的结果 JSON 和 partial 数组，按 resume_plan 的结论取回已经采完的窗口。不用 GPU，不写文件。
    Read the result JSON and the partial arrays of this leg on disk and, following resume_plan,
    fetch the finished windows. No GPU, no file is written.

    out_dir    输出目录。 / the output directory.
    this_run   本次运行这一支的结果字典，见 resume_plan；它的 "leg" 决定读哪几个文件（leg_files）。
               the result dict of this leg of this run, see resume_plan; its "leg" decides which
               files are read (leg_files).
    engines    本次运行要采样的引擎。 / the engines this run samples.
    n_samples  本次运行每个窗口的样本数（sampling_plan）。 / samples per window of this run
               (sampling_plan).

    返回 / returns:
      {"plan":    resume_plan 的返回值 / what resume_plan returned,
       "windows": {引擎: [窗口记录, ...]}，从 JSON 的 engines_partial 取回
                  {engine: [window record, ...]}, taken from engines_partial of the JSON,
       "samples": {引擎: [形状 (n_samples, 状态数) 的数组, ...]}，从 partial 数组取回
                  {engine: [array of shape (n_samples, n_states), ...]}, taken from the partial
                  array,
       "one_off": {引擎: {"one_off_s": 记录或 None, "one_off_repeats": [记录, ...]}}，上一次运行为这一路
                  记下的 Context 一次性开销（见 file_one_off）；续跑的进程新建的 Context 接着记进
                  one_off_repeats
                  {engine: {"one_off_s": a record or None, "one_off_repeats": [record, ...]}}, the
                  one-off costs of Contexts the earlier run had on record for the arm (see
                  file_one_off); a Context built by the resuming process is added to
                  one_off_repeats}
      不续跑时 windows、samples、one_off 是空的。三个字典只含 plan["finished"] 里的引擎，每一路的窗口和样本
      两个列表等长。
      Without a resume `windows`, `samples` and `one_off` are empty. The three dicts hold the
      engines of plan["finished"] only, and the lists of windows and samples of an arm have the
      same length."""
    files = leg_files(str(this_run.get("leg") or LEGS[-1]))
    try:
        with open(os.path.join(out_dir, files["json"]), encoding="utf-8") as fh:
            on_disk = json.load(fh)
    except (OSError, ValueError):
        on_disk = None
    n_states = int(this_run.get("n_windows") or 0)
    arrays = {
        engine: _load_partial_array(
            os.path.join(out_dir, files["u_kn_partial"][engine]), n_samples, n_states
        )
        for engine in engines
    }
    plan = resume_plan(
        on_disk,
        this_run,
        {engine: None if array is None else len(array) for engine, array in arrays.items()},
        engines,
    )
    state: dict[str, Any] = {"plan": plan, "windows": {}, "samples": {}, "one_off": {}}
    for engine, count in plan["finished"].items():
        partial = on_disk["engines_partial"][engine]
        state["windows"][engine] = list(partial["windows"][:count])
        state["samples"][engine] = [np.array(u) for u in arrays[engine][:count]]
        state["one_off"][engine] = {
            "one_off_s": partial.get("one_off_s") if partial.get("contexts") == "shared" else None,
            "one_off_repeats": list(partial.get("one_off_repeats") or []),
        }
    return state


def reproduce_options(
    args: argparse.Namespace, charges: str, simulate: bool, out_is_default: bool
) -> list[str]:
    """重现本次运行所需的全部命令行选项，逐项写明（包括取默认值的那些）。不用 GPU。
    Every command-line option needed to reproduce this run, spelled out one by one (those at
    their defaults included). No GPU.

    args            parse_args 的结果（--quick 已经展开成具体的数值，--legs 已经写成这条边实际要算的各支）。
                    the result of parse_args (--quick already expanded into its values, --legs
                    already spelled out as the legs of the edge that are computed).
    charges         --charges 实际取的值：苯 -> 甲苯那条边是 build_edge 把 "auto" 解析成的 "am1bcc" 或
                    "nagl"（写解析后的值："auto" 在另一台机器上可能解析成另一种）；TYK2 用数据集的电荷、不看
                    这个选项，这时原样写命令行上的值。不是 --charges 认得的值时，同样原样写命令行上的值。
                    the value --charges really took: for benzene -> toluene what build_edge
                    resolved "auto" to, "am1bcc" or "nagl" (the resolved value is written: "auto"
                    may resolve differently on another machine); TYK2 uses the charges of the
                    dataset and ignores the option, and the value of the command line is written
                    as it is. Anything --charges would not accept is replaced by the value of the
                    command line likewise.
    simulate        本次运行是不是模拟运行（--simulate 或环境变量 CUPO_SIMULATE=1）。
                    whether this run is simulated (--simulate or CUPO_SIMULATE=1).
    out_is_default  --out 是不是还取默认值；不是时才把输出目录写进去。
                    whether --out still has its default; the output directory is listed only when
                    it does not.

    浮点数用 repr 写出，读回来是同一个数。--quick 也照样列出：它除了改数值，还决定输出目录。
    Floats are written with repr and read back as the same number. --quick is listed as well:
    besides changing the values it decides on the output directory."""

    def number(value: float) -> str:
        """浮点数的最短的、能原样读回的写法。 / The shortest text that reads back as this float."""
        return repr(float(value))

    options = [
        "--edge",
        args.edge,
        "--legs",
        args.legs,
        "--contexts",
        args.contexts,
        "--padding-nm",
        number(args.padding_nm),
        "--windows",
        str(args.windows),
        "--equil-ps",
        number(args.equil_ps),
        "--prod-ps",
        number(args.prod_ps),
        "--sample-ps",
        number(args.sample_ps),
        "--warmup",
        str(args.warmup),
        "--thermal-warmup-s",
        number(args.thermal_warmup_s),
        "--engines",
        args.engines,
        "--method",
        args.method,
        "--charges",
        charges if charges in CHARGE_CHOICES else args.charges,
        "--mask",
        args.mask,
        "--seed",
        str(args.seed),
        "--precision",
        args.precision,
        "--wait-quiet-s",
        number(args.wait_quiet_s),
        "--max-total-wait-s",
        number(args.max_total_wait_s),
    ]
    if args.device_index is not None:
        options += ["--device-index", str(args.device_index)]
    if args.openfe_protocol != "none":
        options += [
            "--openfe-protocol",
            args.openfe_protocol,
            "--openfe-prod-ps",
            number(args.openfe_prod_ps),
            "--openfe-equil-ps",
            number(args.openfe_equil_ps),
        ]
    if args.theme != "light":
        options += ["--theme", args.theme]
    if not out_is_default:
        options += ["--out", args.out]
    if args.quick:
        options.append("--quick")
    if simulate:
        options.append("--simulate")
    return options


def run_settings(
    args: argparse.Namespace,
    charges: str,
    engines: Sequence[str],
    sample_steps: int,
    n_samples: int,
    simulate: bool,
    out_is_default: bool,
) -> dict[str, Any]:
    """结果 JSON 的 "settings"：本次运行的全部选项（无论是否在命令行上给出）和重现它的命令。
    "settings" of the result JSON: every option of this run (whether or not it was typed on the
    command line) and the command that reproduces it.

    args, simulate, out_is_default  同 reproduce_options。 / as in reproduce_options.
    charges       这一支的配体电荷是怎么来的：搭建函数给出的 info["charges"]（"am1bcc"、"nagl"，或 TYK2 的
                  "dataset"）。
                  where the ligand charges of this leg come from: info["charges"] of the builder
                  ("am1bcc", "nagl", or "dataset" for TYK2).
    engines       请求的引擎，按采样顺序。 / the requested engines, in sampling order.
    sample_steps  两次能量重算之间的步数。 / steps between two energy sweeps.
    n_samples     每个窗口的样本数。 / samples per window.

    其中 seed、warmup_steps、thermal_warmup_s、equil_ps、padding_nm、charges、mask、precision 是续跑时
    核对的项（IDENTITY_SETTINGS）；setup_parts 写明每个窗口的 setup_s 是哪几段之和（SETUP_PARTS，不含
    thermal_warmup_s），one_off_parts 写明一个 Context 的一次性开销是哪几段（ONE_OFF_PARTS）；reproduce 由
    cc.reproduce_command 拼成，它重现的是整次运行（--legs 列出的每一支），不只是这一支。
    Of these, seed, warmup_steps, thermal_warmup_s, equil_ps, padding_nm, charges, mask and
    precision are what a resume checks (IDENTITY_SETTINGS); setup_parts states which parts add up
    to the setup_s of a window (SETUP_PARTS, which leaves thermal_warmup_s out) and one_off_parts
    which parts make up the one-off cost of a Context (ONE_OFF_PARTS); reproduce is assembled by
    cc.reproduce_command and reproduces the whole run (every leg --legs lists), not this leg
    alone."""
    return {
        "seed": args.seed,
        "edge": args.edge,
        "legs": [leg for leg in args.legs.split(",") if leg],
        "contexts": args.contexts,
        "engines": list(engines),
        "method": args.method,
        "mask": args.mask,
        "charges": charges,
        "padding_nm": args.padding_nm,
        "windows": args.windows,
        "equil_ps": args.equil_ps,
        "prod_ps": args.prod_ps,
        "sample_ps": args.sample_ps,
        "sample_steps": sample_steps,
        "n_samples": n_samples,
        "warmup_steps": args.warmup,
        "thermal_warmup_s": args.thermal_warmup_s,
        "precision": args.precision,
        "device_index": args.device_index,
        "wait_quiet_s": args.wait_quiet_s,
        "max_total_wait_s": args.max_total_wait_s,
        "disturbed_retries": DISTURBED_RETRIES,
        "shared_context_retries": SHARED_CONTEXT_RETRIES,
        "setup_watchdog_s": SETUP_WATCHDOG_S,
        "loop_watchdog_factor": LOOP_WATCHDOG_FACTOR,
        "setup_parts": list(SETUP_PARTS),
        "one_off_parts": list(ONE_OFF_PARTS),
        "openfe_protocol": args.openfe_protocol,
        "quick": bool(args.quick),
        "simulate": bool(simulate),
        "reproduce": cc.reproduce_command(
            "demo3_fep_on_off.py", reproduce_options(args, charges, simulate, out_is_default)
        ),
    }


def recorded_problems(data: Mapping[str, Any], requested: Sequence[str]) -> list[str]:
    """一次已经完成的运行记录了哪些错误或拒绝；返回英文的说明列表，空列表表示没有。不用 GPU。
    The errors and refusals a completed run has on record; returns a list of sentences, empty
    when there is none. No GPU.

    data       结果字典。 / the result dict.
    requested  命令行请求的引擎（--engines）。 / the engines the command line asked for (--engines).

    列表非空，进程就以 EXIT_RECORDED_PROBLEM (3) 结束，否则以 EXIT_COMPLETE (0) 结束。算作问题的有：
    A non-empty list makes the process end with EXIT_RECORDED_PROBLEM (3), an empty one with
    EXIT_COMPLETE (0). What counts as a problem:
      * ON 被拒绝（on_refused）或出错（on_failed）；
        ON was refused (on_refused) or failed (on_failed);
      * 请求的某一路没有结果，或 MBAR 没有给出它的自由能（重叠不足等，原因在那一路的 note 里）；
        a requested arm has no result, or MBAR gave no free energy for it (too little overlap and
        the like; the arm's note has the reason);
      * 两路的对比作废（comparison.void_reason）或算不出来（comparison_error）；
        the comparison of the arms is void (comparison.void_reason) or could not be computed
        (comparison_error);
      * OpenFE 自带协议的某次运行没有成功。
        a run of OpenFE's own protocol did not succeed.
    图画不出来不算：图只是 JSON 的另一种呈现，随时可以重画。
    A figure that could not be drawn does not count: it is another view of the JSON and can be
    redrawn at any time."""
    engines = data.get("engines") or {}
    problems: list[str] = []
    if data.get("on_refused"):
        problems.append("the ON arm was refused: %s" % str(data["on_refused"])[:200])
    if data.get("on_failed"):
        failure = data["on_failed"]
        problems.append(
            "the ON arm failed at %s: %s" % (failure.get("stage"), str(failure.get("error"))[:200])
        )
    for engine in requested:
        if engine not in engines:
            problems.append("no result for the requested %s arm" % engine.upper())
        elif not _is_number(engines[engine].get("dg_kcal_mol")):
            problems.append(
                "no free energy for the %s arm: %s"
                % (engine.upper(), engines[engine].get("note", "no reason recorded"))
            )
    void_reason = (data.get("comparison") or {}).get("void_reason")
    if void_reason:
        problems.append("the comparison of the arms is void: %s" % void_reason)
    if data.get("comparison_error"):
        problems.append("the comparison could not be computed: %s" % data["comparison_error"])
    for engine, result in (data.get("openfe_protocol") or {}).items():
        if not result.get("ok"):
            problems.append(
                "OpenFE's own protocol (%s) did not succeed: %s"
                % (engine.upper(), str(result.get("error", "no error text"))[:200])
            )
    return problems


def draw_figure(json_path: str, png_path: str, theme: str) -> str | None:
    """用已经写盘的 JSON 调用 plot_on_off.plot_fep 出图并返回图的路径；失败时返回 None，绝不抛异常。
    Call plot_on_off.plot_fep on the JSON that is already on disk and return the path of the
    figure; None when drawing fails. Never raises. No GPU.

    json_path  已经写好的结果文件。 / the result file, already written.
    png_path   图的输出路径。 / where the figure goes.
    theme      "light" 或 "dark"。 / "light" or "dark".

    图只是 JSON 的另一种呈现，随时可以重画；而采样只能在 GPU 上重新跑一遍。所以画图里的任何错误都不能把一次
    已经安全写盘的测量变成"失败的运行"：非零的退出状态会让启动脚本把整个 demo 重跑一遍。
    The figure is another view of the JSON and can be redrawn at any time, whereas the sampling
    has to be run again on the GPU. No error in the drawing may therefore turn a measurement
    that is safely on disk into a failed run: a non-zero exit status would make a launcher repeat
    the whole demo.

    为什么从文件读回来再画，而不直接用内存里的字典：cc.write_json 把非有限的数写成 null（例如 MBAR 没有
    给出的 dG），内存里它们还是 nan。读回来画，画出的图就和以后执行 python plot_on_off.py <JSON> 重画的
    一模一样。
    Why the file is read back instead of using the dict in memory: cc.write_json writes non-finite
    numbers as null (a dG that MBAR did not give, for instance) while in memory they are still
    nan. Drawing from the file gives exactly the figure a later python plot_on_off.py <JSON> would
    redraw.

    副作用 / side effects: 写 PNG，以及 plot_fep 同时写出的同名 .svg 和 .csv；失败时打印调用栈和重画的命令。
                 Writes the PNG and the .svg and .csv of the same name that plot_fep writes with
                 it; on failure prints the traceback and the command that redraws."""
    try:
        with open(json_path, encoding="utf-8") as fh:
            on_disk = json.load(fh)
        drawn = plot_on_off.plot_fep(on_disk, png_path, theme)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        cc.say(
            "画图失败（traceback 见上）。测量数据完好无损：%s。修好后单独重画：python plot_on_off.py %s"
            % (json_path, json_path),
            "the figure could not be drawn (traceback above). The measurements are intact in %s. "
            "Redraw on its own with: python plot_on_off.py %s" % (json_path, json_path),
        )
        return None
    return drawn if isinstance(drawn, str) else png_path


# ==============================================================================================
# 6. 结合自由能：两支合在一起 / the binding free energy: the two legs together
#    纯函数由 tests/test_demo3_legs.py 检验 / the pure functions are pinned down by
#    tests/test_demo3_legs.py
# ==============================================================================================
def _depiction(
    mol: Mol, unique: Collection[int], anchor: Mapping[int, tuple[float, float]] | None = None
) -> tuple[str, dict[int, tuple[float, float]]]:
    """画一个配体的二维结构图（SVG），突出显示 unique 里的原子；返回 (SVG 文字, {原子序号: 二维坐标})。
    Draw the 2D depiction of one ligand (SVG) with the atoms of `unique` highlighted; returns (the
    SVG text, {atom index: 2D coordinates}).

    mol     带氢的 RDKit 分子；不会被修改。 / an RDKit molecule with hydrogens; it is not modified.
    unique  要突出显示的原子（mol 里的序号）：这个配体独有、不在原子映射里的原子。
            the atoms to highlight (indices in mol): those of this ligand alone, outside the atom
            map.
    anchor  可选 {mol 里的原子序号: (x, y)}：这些原子画在给定的位置上，其余的由 RDKit 排布。用它让两个配体的
            共有部分朝向相同。
            optional {atom index in mol: (x, y)}: these atoms are drawn at the given places and
            RDKit lays out the rest. Used to give the shared part of two ligands the same
            orientation.

    画的是去掉氢的结构，只留一种氢：它自己独有、而它连着的重原子不是独有的（例如被甲基取代掉的那个氢），
    否则这个差别在图上看不出来。返回的坐标只含画出来的原子，键是 mol 里原来的序号。
    The structure is drawn without hydrogens, except for one kind: a hydrogen that is unique
    itself while the heavy atom it is bonded to is not (the hydrogen a methyl group replaces, for
    instance), a difference that would otherwise be invisible. The coordinates returned cover the
    atoms drawn only and are keyed by the original indices in mol.

    出错时抛异常；调用方（ligand_depictions）负责接住。
    Raises on failure; the caller (ligand_depictions) catches it."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Geometry import Point2D

    unique = {int(i) for i in unique}
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        atom.SetIntProp("_demo3_index", atom.GetIdx())
        keep = (
            atom.GetAtomicNum() == 1
            and atom.GetIdx() in unique
            and all(neighbour.GetIdx() not in unique for neighbour in atom.GetNeighbors())
        )
        # RemoveHs 留下带原子映射编号的氢（removeMapped=False）；编号在去氢之后清掉，图上不显示。
        # RemoveHs keeps hydrogens that carry an atom map number (removeMapped=False); the number
        # is cleared after the removal and does not show in the drawing.
        atom.SetAtomMapNum(1 if keep else 0)
    parameters = Chem.RemoveHsParameters()
    parameters.removeMapped = False
    flat = Chem.RemoveHs(work, parameters)
    original = {atom.GetIdx(): atom.GetIntProp("_demo3_index") for atom in flat.GetAtoms()}
    for atom in flat.GetAtoms():
        atom.SetAtomMapNum(0)
    placed = {
        index: Point2D(*anchor[source])
        for index, source in original.items()
        if anchor is not None and source in anchor
    }
    if placed:
        rdDepictor.Compute2DCoords(flat, coordMap=placed)
    else:
        rdDepictor.Compute2DCoords(flat)
    highlighted = [index for index, source in original.items() if source in unique]
    bonds = [
        bond.GetIdx()
        for bond in flat.GetBonds()
        if bond.GetBeginAtomIdx() in highlighted and bond.GetEndAtomIdx() in highlighted
    ]
    drawer = rdMolDraw2D.MolDraw2DSVG(360, 260)
    # 背景透明：图放在演示页面上，底色由页面决定。
    # A transparent background: the picture sits on the demo page, which decides on the colour
    # behind it.
    drawer.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, flat, highlightAtoms=highlighted, highlightBonds=bonds
    )
    drawer.FinishDrawing()
    conformer = flat.GetConformer()
    coordinates = {
        source: (conformer.GetAtomPosition(index).x, conformer.GetAtomPosition(index).y)
        for index, source in original.items()
    }
    return drawer.GetDrawingText(), coordinates


def ligand_depictions(
    mol_a: Mol, mol_b: Mol, mapping: Mapping[int, int]
) -> tuple[str | None, str | None]:
    """两个配体的二维结构图（SVG 文字），各自突出显示不在原子映射里的原子；画不出来的那一个是 None。
    The 2D depictions (SVG text) of the two ligands, each with its atoms outside the atom map
    highlighted; None for one that cannot be drawn. No GPU.

    mol_a, mol_b  带氢的 RDKit 分子。 / RDKit molecules with hydrogens.
    mapping       {A 的原子序号: B 的原子序号}。 / {atom of A: atom of B}.

    B 的共有原子画在 A 里对应原子的位置上，所以两张图朝向相同，差别一眼可见。
    The shared atoms of B are drawn where their partners sit in A, so both pictures have the same
    orientation and the difference shows at a glance.

    这只是展示用的图：任何一步出错都只打印一行说明并记 None，绝不让运行停下。
    These pictures are for display only: a failure at any step prints one line and stores None,
    and never stops the run."""
    unique_a = [i for i in range(mol_a.GetNumAtoms()) if i not in mapping]
    unique_b = [j for j in range(mol_b.GetNumAtoms()) if j not in set(mapping.values())]
    svg_a = svg_b = None
    anchor: dict[int, tuple[float, float]] | None = None
    try:
        svg_a, placed = _depiction(mol_a, unique_a)
        anchor = {j: placed[i] for i, j in mapping.items() if i in placed}
    except Exception as err:  # noqa: BLE001
        cc.say(
            "配体 A 的结构图没有画出来（%s: %s）；记为 null。"
            % (type(err).__name__, str(err)[:200]),
            "the depiction of ligand A could not be drawn (%s: %s); stored as null."
            % (type(err).__name__, str(err)[:200]),
        )
    try:
        svg_b, _ = _depiction(mol_b, unique_b, anchor)
    except Exception as err:  # noqa: BLE001
        cc.say(
            "配体 B 的结构图没有画出来（%s: %s）；记为 null。"
            % (type(err).__name__, str(err)[:200]),
            "the depiction of ligand B could not be drawn (%s: %s); stored as null."
            % (type(err).__name__, str(err)[:200]),
        )
    return svg_a, svg_b


def ligand_display(
    mol: Mol, name: str, exp_dg_kcal_mol: float, unique: Collection[int], svg: str | None
) -> dict[str, Any]:
    """结合自由能汇总里一个配体的条目（契约里的 LIG）。不用 GPU。
    The entry of one ligand in the binding summary (LIG of the contract). No GPU.

    mol              带氢、带三维坐标的 RDKit 分子（坐标单位 Å，在 protein.pdb 的坐标系里）。
                     an RDKit molecule with hydrogens and 3D coordinates (in Å, in the frame of
                     protein.pdb).
    name             配体的名字。 / the name of the ligand.
    exp_dg_kcal_mol  实验结合自由能 (kcal/mol)。 / the experimental binding free energy (kcal/mol).
    unique           这个配体独有的原子（不在原子映射里）。 / the atoms of this ligand alone (outside
                     the atom map).
    svg              二维结构图（ligand_depictions），或 None。 / the 2D depiction
                     (ligand_depictions), or None.

    返回 / returns:
      {"name", "exp_dg_kcal_mol", "smiles", "svg",
       "atoms": [{"element", "xyz_nm": [x, y, z], "role": "core" | "unique"}, ...],
       "bonds": [[i, j, order], ...]}
      smiles 是去掉氢之后的 SMILES；atoms 按 mol 的原子顺序，坐标换成 nm、保留四位小数；bonds 的 i < j，
      order 是键级（芳香键 1.5）。
      smiles is the SMILES without hydrogens; atoms follow the atom order of mol, with the
      coordinates converted to nm and rounded to four decimals; bonds have i < j, and order is
      the bond order (1.5 for an aromatic bond)."""
    from rdkit import Chem

    unique = {int(i) for i in unique}
    xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=float) / 10.0
    return {
        "name": name,
        "exp_dg_kcal_mol": float(exp_dg_kcal_mol),
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "svg": svg,
        "atoms": [
            {
                "element": atom.GetSymbol(),
                "xyz_nm": [round(float(value), 4) for value in xyz[atom.GetIdx()]],
                "role": "unique" if atom.GetIdx() in unique else "core",
            }
            for atom in mol.GetAtoms()
        ],
        "bonds": sorted(
            [
                *sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())),
                float(bond.GetBondTypeAsDouble()),
            ]
            for bond in mol.GetBonds()
        ),
    }


def binding_edge(edge: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """结合自由能汇总里的 "edge" 和 "experiment" 两块；返回 (edge, experiment)。不用 GPU。
    The blocks "edge" and "experiment" of the binding summary; returns (edge, experiment). No GPU.

    edge  一条边的描述，键同 tyk2_edge 的返回值。 / the description of an edge, with the keys of
          what tyk2_edge returns.

    返回 / returns:
      edge        {"target", "ligand_a": LIG, "ligand_b": LIG, "mapping": {A 的原子序号: B 的原子序号},
                   "n_mapped", "source", "protein_pdb"}；LIG 见 ligand_display。protein_pdb 是蛋白结构
                  文件相对于本项目目录的路径（配体的坐标就在它的坐标系里）；算不出相对路径时是文件名。
                  {"target", "ligand_a": LIG, "ligand_b": LIG, "mapping": {atom of A: atom of B},
                   "n_mapped", "source", "protein_pdb"}; LIG as in ligand_display. protein_pdb is
                  the path of the protein structure relative to the project directory (the ligand
                  coordinates are in its frame), or the bare file name when no relative path
                  exists.
      experiment  {"ddg_bind_kcal_mol": B 的实验结合自由能减去 A 的, "source"}。
                  {"ddg_bind_kcal_mol": the experimental binding free energy of B minus that of A,
                   "source"}."""
    mapping = dict(edge["mapping"])
    mol_a, mol_b = edge["mol_a"], edge["mol_b"]
    svg_a, svg_b = ligand_depictions(mol_a, mol_b, mapping)
    unique_a = [i for i in range(mol_a.GetNumAtoms()) if i not in mapping]
    unique_b = [j for j in range(mol_b.GetNumAtoms()) if j not in set(mapping.values())]
    protein = str(edge.get("protein_pdb") or "")
    try:
        protein = os.path.relpath(protein, cc.HERE).replace(os.sep, "/") if protein else None
    except ValueError:  # Windows：两个路径不在同一个盘上 / Windows: the paths are on two drives
        protein = os.path.basename(protein)
    block = {
        "target": edge["target"],
        "ligand_a": ligand_display(mol_a, edge["name_a"], edge["exp_dg_a"], unique_a, svg_a),
        "ligand_b": ligand_display(mol_b, edge["name_b"], edge["exp_dg_b"], unique_b, svg_b),
        "mapping": {int(i): int(j) for i, j in sorted(mapping.items())},
        "n_mapped": len(mapping),
        "source": edge["source"],
        "protein_pdb": protein,
    }
    experiment = {
        "ddg_bind_kcal_mol": float(edge["exp_dg_b"]) - float(edge["exp_dg_a"]),
        "source": edge["source"],
    }
    return block, experiment


def binding_free_energy(
    complex_arm: Mapping[str, Any] | None, solvent_arm: Mapping[str, Any] | None
) -> dict[str, float] | None:
    """一个引擎的相对结合自由能（契约里的 B）；两支里有一支没有自由能时返回 None。不用 GPU。
    The relative binding free energy of one engine (B of the contract); None when either leg has
    no free energy. No GPU.

    complex_arm, solvent_arm  这个引擎在两支里的记录（各自结果 JSON 的 engines[引擎]）；用到 dg_kcal_mol
                              和 ddg_kcal_mol。None 表示那一支没有这个引擎的结果。
                              the records of this engine in the two legs (engines[engine] of each
                              result JSON); dg_kcal_mol and ddg_kcal_mol are used. None when a leg
                              has no result for the engine.

    热力学循环：ddG_bind = dG(complex) - dG(solvent)，两支都是 A -> B。两支是各自独立的模拟，所以误差按
    平方和开根号合成。
    The thermodynamic cycle: ddG_bind = dG(complex) - dG(solvent), both legs running A -> B. The
    legs are independent simulations, so their errors add in quadrature.

    返回 / returns: {"dg_complex_kcal_mol", "dg_complex_sigma", "dg_solvent_kcal_mol",
                     "dg_solvent_sigma", "ddg_bind_kcal_mol", "ddg_bind_sigma"}，单位都是 kcal/mol。
                    ..., all in kcal/mol."""
    arms = (complex_arm, solvent_arm)
    if any(
        arm is None
        or not (_is_number(arm.get("dg_kcal_mol")) and _is_number(arm.get("ddg_kcal_mol")))
        for arm in arms
    ):
        return None
    dg_complex, sigma_complex = complex_arm["dg_kcal_mol"], complex_arm["ddg_kcal_mol"]
    dg_solvent, sigma_solvent = solvent_arm["dg_kcal_mol"], solvent_arm["ddg_kcal_mol"]
    return {
        "dg_complex_kcal_mol": dg_complex,
        "dg_complex_sigma": sigma_complex,
        "dg_solvent_kcal_mol": dg_solvent,
        "dg_solvent_sigma": sigma_solvent,
        "ddg_bind_kcal_mol": dg_complex - dg_solvent,
        "ddg_bind_sigma": math.hypot(sigma_complex, sigma_solvent),
    }


def binding_comparison(
    engines: Mapping[str, Mapping[str, float]],
    experiment_ddg_kcal_mol: float,
    legs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """结合自由能汇总里的 "comparison"：ON 对 OFF、各自对实验值、两支合计的墙钟时间。不用 GPU。
    "comparison" of the binding summary: ON against OFF, each against experiment, and the wall
    time over both legs. No GPU.

    engines                  {"off" / "on": binding_free_energy 的结果}，只含有结果的引擎。
                             {"off" / "on": what binding_free_energy returned}, holding only the
                             engines that have a result.
    experiment_ddg_kcal_mol  实验的相对结合自由能 (kcal/mol)。
                             the experimental relative binding free energy (kcal/mol).
    legs                     {"complex" / "solvent": 那一支的结果字典}；用到 engines 和 comparison。
                             {"complex" / "solvent": the result dict of that leg}; engines and
                             comparison are used.

    返回的键（没有数的地方是 None）/ the returned keys (None where there is no number):
      on_minus_off_kcal_mol    ddG_bind(ON) - ddG_bind(OFF)。
      on_minus_off_combined_sigma_kcal_mol
                               sqrt(sigma_ON^2 + sigma_OFF^2)：这个差的统计误差。
                               the statistical error of that difference.
      on_minus_off_sigma       上面的差除以它的统计误差，即"相差几个 sigma"（无量纲）。
                               the difference over its statistical error, i.e. how many sigma apart
                               the two are (dimensionless).
      off_minus_experiment_kcal_mol, on_minus_experiment_kcal_mol
                               各自的 ddG_bind 减去实验值。
                               each ddG_bind minus the experimental value.
      off_minus_experiment_sigma, on_minus_experiment_sigma
                               上面的差除以计算值自己的统计误差（无量纲）。实验值的误差这里没有，所以它只
                               说明统计误差能不能解释这个差，不是和实验的显著性检验。
                               that difference over the statistical error of the computed value
                               (dimensionless). The error of the experimental value is not known
                               here, so this only says whether the statistical error can account
                               for the difference; it is no significance test against experiment.
      wall_s_off, wall_s_on    两支采样这一步的墙钟时间之和（各支那一路的 wall_time_to_solution_s：全部
                               窗口，连同重建的 Context）。
                               the wall time of the sampling step summed over both legs
                               (wall_time_to_solution_s of the arm in each leg: every window, rebuilt
                               Contexts included).
      time_to_solution_speedup 两支的 time_to_solution.measured 合计之比（OFF / ON）：只用各支里两路都
                               干净的窗口，和各支自己的对比口径相同。任何一支没有这个数时是 None。
                               the ratio (OFF / ON) of time_to_solution.measured summed over both
                               legs: only the windows clean in both arms of each leg, the basis of
                               each leg's own comparison. None when a leg has no such number.
      time_to_solution_windows {支: {"used", "excluded"}}：上面这个比在每一支里用了、排除了几个窗口。
                               {leg: {"used", "excluded"}}: how many windows of each leg that ratio
                               used and excluded."""
    off, on = engines.get("off"), engines.get("on")
    c: dict[str, Any] = {
        "on_minus_off_kcal_mol": None,
        "on_minus_off_combined_sigma_kcal_mol": None,
        "on_minus_off_sigma": None,
        "off_minus_experiment_kcal_mol": None,
        "on_minus_experiment_kcal_mol": None,
        "off_minus_experiment_sigma": None,
        "on_minus_experiment_sigma": None,
        "wall_s_off": None,
        "wall_s_on": None,
        "time_to_solution_speedup": None,
        "time_to_solution_windows": {},
    }
    if off is not None and on is not None:
        difference = on["ddg_bind_kcal_mol"] - off["ddg_bind_kcal_mol"]
        sigma = math.hypot(on["ddg_bind_sigma"], off["ddg_bind_sigma"])
        c["on_minus_off_kcal_mol"] = difference
        c["on_minus_off_combined_sigma_kcal_mol"] = sigma
        ratio = _ratio(abs(difference), sigma)
        c["on_minus_off_sigma"] = None if ratio is None else math.copysign(ratio, difference)
    for engine, result in (("off", off), ("on", on)):
        if result is None:
            continue
        difference = result["ddg_bind_kcal_mol"] - experiment_ddg_kcal_mol
        c["%s_minus_experiment_kcal_mol" % engine] = difference
        ratio = _ratio(abs(difference), result["ddg_bind_sigma"])
        c["%s_minus_experiment_sigma" % engine] = (
            None if ratio is None else math.copysign(ratio, difference)
        )
        walls = [
            ((legs[leg].get("engines") or {}).get(engine) or {}).get("wall_time_to_solution_s")
            for leg in LEGS
        ]
        if all(_is_number(wall) for wall in walls):
            c["wall_s_%s" % engine] = sum(walls)
    measured = []
    for leg in LEGS:
        comparison = legs[leg].get("comparison") or {}
        solution = (comparison.get("time_to_solution") or {}).get("measured") or {}
        measured.append((solution.get("off_s"), solution.get("on_s")))
        if comparison:
            c["time_to_solution_windows"][leg] = {
                "used": comparison.get("n_windows_used"),
                "excluded": len(comparison.get("windows_excluded") or []),
            }
    if all(_is_number(value) for pair in measured for value in pair):
        c["time_to_solution_speedup"] = _ratio(
            sum(pair[0] for pair in measured), sum(pair[1] for pair in measured)
        )
    return c


def legs_differ_in(legs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """两支的结果在哪些设置上不一样（除了各支本来就不同的体系）；一样时返回空列表。不用 GPU。
    The settings in which the results of the two legs differ (apart from the System, which
    differs by design); an empty list when they agree. No GPU.

    比较 run_identity 的各项，去掉 leg、n_atoms 和只对溶剂那一支有意义的 padding_nm。两支可以分两次运行
    （--legs complex，再 --legs solvent），这时窗口长度之类的设置可能不同；汇总照样给出，但把差别列出来。
    The entries of run_identity are compared, leaving out leg, n_atoms and padding_nm, which
    matters for the solvent leg only. The two legs may come from two runs (--legs complex, then
    --legs solvent), whose window length and the like can differ; the summary is still written,
    with the differences listed."""
    skip = {"leg", "n_atoms", "settings.padding_nm"}
    first, second = (run_identity(legs[leg]) for leg in LEGS)
    return sorted(key for key in first if key not in skip and first[key] != second[key])


def binding_summary(
    edge_block: Mapping[str, Any],
    experiment: Mapping[str, Any],
    legs: Mapping[str, Mapping[str, Any]],
    environment: Mapping[str, Any],
) -> dict[str, Any] | None:
    """结合自由能的汇总（demo3_fep_binding.json 的内容）；没有哪个引擎在两支里都有自由能时返回 None。
    The binding summary (the content of demo3_fep_binding.json); None when no engine has a free
    energy in both legs. No GPU.

    edge_block, experiment  binding_edge 的两个返回值。 / the two results of binding_edge.
    legs                    {"complex" / "solvent": 那一支的结果字典}，两支都要有。
                            {"complex" / "solvent": the result dict of that leg}; both are needed.
    environment             写这份汇总的那次运行的环境记录（cc.environment_report）。
                            the environment record of the run that writes the summary
                            (cc.environment_report).

    返回 / returns:
      kind            "fep_binding"
      environment     见上。 / as above.
      edge, experiment
                      见 binding_edge。 / see binding_edge.
      legs            {"complex": 文件名, "solvent": 文件名}：两支各自的结果 JSON（和本文件在同一个目录里）。
                      {"complex": file name, "solvent": file name}: the result JSON of each leg (in
                      the directory of this file).
      engines         {"off" / "on": binding_free_energy 的结果}，只含两支都有自由能的引擎。
                      {"off" / "on": what binding_free_energy returned}, only for engines with a
                      free energy in both legs.
      comparison      见 binding_comparison。 / see binding_comparison.
      legs_differ_in  见 legs_differ_in；正常是空列表。 / see legs_differ_in; normally empty.
      reproduce       {支: 那一支的 settings["reproduce"]}：重现那一支所属的那次运行的命令（没有记录时
                      是 None）。两支来自同一次运行时，两条命令相同。
                      {leg: settings["reproduce"] of that leg}: the command that reproduces the run
                      the leg belongs to (None when it is not on record). With both legs from one
                      run the two commands are the same.
      windows         {支: {"n_windows", "production_ps_actual", "contexts"}}：每一支的窗口数、每个窗口
                      实际模拟的长度、Context 的用法。
                      {leg: {"n_windows", "production_ps_actual", "contexts"}}: the number of
                      windows of each leg, the simulated length of one window, and the way Contexts
                      were used.
      note            一句话：这个数该怎么读。 / one sentence on how to read the number."""
    engines = {}
    for engine in ("off", "on"):
        result = binding_free_energy(
            *((legs[leg].get("engines") or {}).get(engine) for leg in LEGS)
        )
        if result is not None:
            engines[engine] = result
    if not engines:
        return None
    return {
        "kind": "fep_binding",
        "environment": dict(environment),
        "edge": dict(edge_block),
        "legs": {leg: leg_files(leg)["json"] for leg in LEGS},
        "engines": engines,
        "experiment": dict(experiment),
        "comparison": binding_comparison(engines, experiment["ddg_bind_kcal_mol"], legs),
        "legs_differ_in": legs_differ_in(legs),
        "reproduce": {leg: (legs[leg].get("settings") or {}).get("reproduce") for leg in LEGS},
        "windows": {
            leg: {
                "n_windows": legs[leg].get("n_windows"),
                "production_ps_actual": legs[leg].get("production_ps_actual"),
                "contexts": legs[leg].get("contexts"),
            }
            for leg in LEGS
        },
        "note": (
            "one edge with short windows: a comparison of ON with OFF and a plausibility check "
            "against experiment, not a converged prediction"
        ),
    }


def read_leg_result(out_dir: str, leg: str, edge_id: str, simulate: bool) -> dict[str, Any] | None:
    """读回磁盘上某一支已经完成的结果，给结合自由能的汇总用；不合用时返回 None。不用 GPU。
    Read back the finished result of one leg from disk for the binding summary; None when it does
    not qualify. No GPU.

    out_dir   输出目录。 / the output directory.
    leg       哪一支。 / which leg.
    edge_id   本次运行的边；磁盘上的结果必须属于同一条边。
              the edge of this run; the result on disk has to belong to the same edge.
    simulate  本次运行是不是模拟运行；磁盘上的结果必须是同一种（模拟的和真实的不能合在一起）。
              whether this run is simulated; the result on disk has to be of the same kind
              (simulated and real results are never combined).

    合用的条件：文件读得出来，是 demo3 的结果（kind），已经完成（stage 是 "complete"），边相同，模拟与否
    相同。用途：两支分两次运行时（先 --legs complex，再 --legs solvent），第二次运行结束时也能写出汇总。
    It qualifies when the file can be read, is a demo3 result (kind), is finished (stage
    "complete"), belongs to the same edge and is simulated or real like this run. The purpose:
    when the two legs come from two runs (--legs complex first, --legs solvent second), the second
    run can still write the summary at its end."""
    try:
        with open(os.path.join(out_dir, leg_files(leg)["json"]), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("kind") != "fep_on_off":
        return None
    if data.get("stage") != "complete" or data.get("edge_id") != edge_id:
        return None
    if bool((data.get("environment") or {}).get("simulated")) != bool(simulate):
        return None
    return data


def draw_binding_figure(json_path: str, out_dir: str, png_path: str, theme: str) -> str | None:
    """用已经写盘的汇总调用 plot_on_off.plot_binding 出图并返回图的路径；没有这个函数或画图失败时返回
    None，绝不抛异常。不用 GPU。
    Call plot_on_off.plot_binding on the summary that is already on disk and return the path of
    the figure; None when the function does not exist or drawing fails. Never raises. No GPU.

    json_path  已经写好的 demo3_fep_binding.json。 / demo3_fep_binding.json, already written.
    out_dir    输出目录（两支的结果 JSON 也在里面）。 / the output directory (which holds the result
               JSON of both legs as well).
    png_path   图的输出路径。 / where the figure goes.
    theme      "light" 或 "dark"。 / "light" or "dark".

    和 draw_figure 一样：图只是 JSON 的另一种呈现，画图里的任何错误都不能把已经安全写盘的结果变成"失败的
    运行"。
    As with draw_figure: the figure is another view of the JSON, and no error in the drawing may
    turn a result that is safely on disk into a failed run."""
    plot = getattr(plot_on_off, "plot_binding", None)
    if plot is None:
        cc.say(
            "plot_on_off 里没有 plot_binding，结合自由能的图不画；数据在 %s。" % json_path,
            "plot_on_off has no plot_binding, so the binding figure is not drawn; the data are in "
            "%s." % json_path,
        )
        return None
    try:
        drawn = plot(json_path, out_dir, png_path, theme)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        cc.say(
            "结合自由能的图没有画出来（traceback 见上）。数据完好无损：%s。" % json_path,
            "the binding figure could not be drawn (traceback above). The data are intact in %s."
            % json_path,
        )
        return None
    return drawn if isinstance(drawn, str) else png_path


# ==============================================================================================
# 7. 主流程 / main
# ==============================================================================================
def _engine_list(text: str) -> list[str]:
    """把 --engines 的值（例如 "off,on"）拆成列表，保持顺序、去掉重复；出现别的名字时抛 ValueError。
    Split the value of --engines (e.g. "off,on") into a list, keeping the order and dropping
    repeats; raises ValueError for any other name.

    列表的顺序就是每个窗口里两路的采样顺序。
    The order of the list is the order in which the arms are sampled within every window."""
    engines = list(dict.fromkeys(e.strip() for e in text.split(",") if e.strip()))
    if not engines or any(e not in ("off", "on") for e in engines):
        raise ValueError("--engines takes off, on or off,on (got %r)" % text)
    return engines


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析并检查命令行参数（argv=None 时取 sys.argv[1:]）；--quick 在这里展开成具体的数值。
    Parse and check the command line (sys.argv[1:] when argv is None); --quick is expanded into
    its concrete values here.

    本脚本自己的选项见下面各个 add_argument 的 help。三个 demo 共用的选项（--simulate、--precision、
    --device-index、--seed、--out、--wait-quiet-s、--max-total-wait-s）由 cc.add_common_arguments 加上。
    The options of this script are described by the help texts of the add_argument calls below.
    The options shared by the three demos (--simulate, --precision, --device-index, --seed, --out,
    --wait-quiet-s, --max-total-wait-s) are added by cc.add_common_arguments.

    --legs 在这里换成这条边实际要算的各支（leg_plan），按运行顺序用逗号连起来：没有给时是这条边的全部各支。
    --legs is replaced here by the legs of the edge that are computed (leg_plan), comma separated
    in the order they run: every leg of the edge when the option is not given.

    --quick 把长度改成：5 个窗口，平衡 1 ps，每窗口采样 4 ps、每 0.4 ps 一个样本，预热 50 步，热身 1 s；
    OpenFE 自带协议采样 4 ps、平衡 2 ps。这样的运行只检查流程，它的数字不是测量结果，所以 cc.output_dir
    把它写到 results_quick/。
    --quick sets the lengths to: 5 windows, 1 ps of equilibration, 4 ps of production per window
    with one sample every 0.4 ps, 50 warm-up steps, 1 s of thermal warm-up; 4 ps of production and
    2 ps of equilibration for OpenFE's own protocol. Such a run checks the control flow only and
    its numbers are not measurements, which is why cc.output_dir sends it to results_quick/.

    检查（不通过时 argparse 打印原因并以状态 2 退出）：--legs 是这条边有的支；--windows 至少是 2；--engines
    只能是 off、on 或两者；--prod-ps 和 --sample-ps 大于 0；--thermal-warmup-s 不小于 0；用了
    --openfe-protocol 时，--openfe-prod-ps 至少 1、--openfe-equil-ps 至少 0，并且都是整数 ps。
    Checks (on failure argparse prints the reason and exits with status 2): --legs names legs the
    edge has; --windows is at least 2; --engines names off, on or both; --prod-ps and --sample-ps
    are above 0; --thermal-warmup-s is not below 0; with --openfe-protocol, --openfe-prod-ps is at
    least 1, --openfe-equil-ps at least 0, and both are whole numbers of ps."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--edge",
        default=DEFAULT_EDGE,
        choices=list(EDGES),
        help="算哪条边：tyk2 = TYK2 激酶上的 ejm_31 -> ejm_42（蛋白-配体和溶剂两支）；benzene_toluene = "
        "苯 -> 甲苯（只有溶剂一支的小体系）/ the edge: tyk2 = ejm_31 -> ejm_42 on the TYK2 kinase "
        "(complex and solvent leg); benzene_toluene = the small solvent-only system",
    )
    parser.add_argument(
        "--legs",
        default=None,
        help="算哪几支，逗号分隔：complex、solvent；默认是这条边的全部各支 / the legs to compute, comma "
        "separated: complex, solvent; by default every leg the edge has",
    )
    parser.add_argument(
        "--contexts",
        default=CONTEXT_MODES[0],
        choices=list(CONTEXT_MODES),
        help="shared（默认）：每一路在每一支里只建一个 Context，逐个窗口换状态；per-window：每个窗口新建一个 / "
        "shared (default): one Context per arm and leg, moved from window to window; per-window: "
        "a new Context for every window",
    )
    parser.add_argument(
        "--padding-nm",
        type=float,
        default=1.7,
        help="溶剂那一支的水层厚度 (nm)。1.7 -> 约 3.4 nm 的盒子；3.0 -> 约 6 nm / solvent padding of "
        "the solvent leg (nm); 1.7 -> ~3.4 nm box, 3.0 -> ~6 nm",
    )
    parser.add_argument(
        "--windows", type=int, default=11, help="lambda 窗口数 / number of lambda windows"
    )
    parser.add_argument(
        "--equil-ps",
        type=float,
        default=20.0,
        help="每个窗口在原版 OpenMM 上的平衡 (ps) / per-window equilibration on stock OpenMM",
    )
    parser.add_argument(
        "--prod-ps",
        type=float,
        default=100.0,
        help="每个窗口、每种引擎的采样长度 (ps) / production per window and engine",
    )
    parser.add_argument(
        "--sample-ps",
        type=float,
        default=1.0,
        help="能量重算的间隔 (ps) / interval between energy re-evaluations",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=cc.WARMUP_STEPS,
        help="每个窗口不计时的预热步数 / untimed warm-up steps per window",
    )
    parser.add_argument(
        "--thermal-warmup-s",
        type=float,
        default=THERMAL_WARMUP_S,
        help="计时循环之前两路都跑的、不计时的动力学的长度 (s)，让两路从同样的 GPU 状态起跑；0 = 不跑 / "
        "seconds of untimed dynamics both arms run before the timed loop, so that both start "
        "from the same state of the GPU; 0 = none",
    )
    parser.add_argument("--engines", default="off,on", help="off, on 或两者 / or both")
    parser.add_argument(
        "--method",
        default="prolate",
        choices=["prolate", "pme"],
        help="ON 的静电分裂：prolate（默认）或 pme / electrostatics splitting of the ON arm",
    )
    parser.add_argument(
        "--charges",
        default="auto",
        choices=list(CHARGE_CHOICES),
        help="[只对 --edge benzene_toluene] 配体电荷：auto = 有 AmberTools 用 am1bcc，否则 nagl；tyk2 用"
        "数据集自带的电荷 / [--edge benzene_toluene only] ligand charges: auto = am1bcc when "
        "AmberTools is available, otherwise nagl; tyk2 keeps the charges of the dataset",
    )
    parser.add_argument(
        "--mask",
        default="auto",
        choices=["auto", "flags", "classes"],
        help="融合表达式里相互作用组掩码的写法：auto = 官方转换器的规则 / form of the interaction-group "
        "mask in the fused expression: auto = the rule of the official converter",
    )
    parser.add_argument(
        "--openfe-protocol",
        default="none",
        choices=["none", "off", "on", "both"],
        help="[实验性 / experimental] 溶剂那一支另外跑 OpenFE 自带的副本交换协议 / also run OpenFE's "
        "own replica-exchange protocol for the solvent leg",
    )
    # 下面三个选项没有 help 文字。--openfe-prod-ps 和 --openfe-equil-ps：OpenFE 自带协议的采样长度和平衡
    # 长度（ps，整数；只在 --openfe-protocol 不是 none 时用到）。--theme：图的配色。
    # The next three options have no help text. --openfe-prod-ps and --openfe-equil-ps: production
    # and equilibration length of OpenFE's own protocol (ps, whole numbers; used only when
    # --openfe-protocol is not none). --theme: the colour scheme of the figures.
    parser.add_argument("--openfe-prod-ps", type=float, default=50.0)
    parser.add_argument("--openfe-equil-ps", type=float, default=10.0)
    parser.add_argument("--theme", default="light", choices=["light", "dark"])
    parser.add_argument(
        "--quick", action="store_true", help="极短的运行，只检查流程 / a very short run"
    )
    cc.add_common_arguments(parser)
    args = parser.parse_args(argv)
    if args.quick:
        args.windows, args.equil_ps, args.prod_ps = 5, 1.0, 4.0
        args.sample_ps, args.warmup, args.thermal_warmup_s = 0.4, 50, 1.0
        args.openfe_prod_ps, args.openfe_equil_ps = 4.0, 2.0
    try:
        args.legs = ",".join(leg_plan(args.edge, args.legs))
    except ValueError as err:
        parser.error(str(err))
    if args.windows < 2:
        parser.error("--windows must be at least 2 / 至少需要 2 个窗口")
    if args.prod_ps <= 0.0 or args.sample_ps <= 0.0:
        parser.error("--prod-ps and --sample-ps must be above 0 / 必须大于 0")
    if args.thermal_warmup_s < 0.0:
        parser.error("--thermal-warmup-s must not be below 0 / 不能小于 0")
    try:
        _engine_list(args.engines)
    except ValueError as err:
        parser.error(str(err))
    # OpenFE 的平衡和采样长度必须是一次迭代的整数倍；run_openfe_protocol 把一次迭代设成 1 ps。
    # OpenFE's equilibration and production lengths have to be multiples of one iteration, which
    # run_openfe_protocol sets to 1 ps.
    if args.openfe_protocol != "none":
        for flag, value, low in (
            ("--openfe-prod-ps", args.openfe_prod_ps, 1.0),
            ("--openfe-equil-ps", args.openfe_equil_ps, 0.0),
        ):
            if value < low or abs(value - round(value)) > 1e-9:
                parser.error(
                    "%s must be a whole number of ps (one OpenFE iteration is 1 ps here) / "
                    "必须是整数 ps" % flag
                )
    return args


def leg_environment(environment: Mapping[str, Any], edge_id: str) -> dict[str, Any]:
    """一支的结果 JSON 里的 "environment"：本次运行的环境记录，TYK2 时补上 cupo_targets.py 的指纹。
    "environment" of the result JSON of one leg: the environment record of this run, with the
    fingerprint of cupo_targets.py added for TYK2.

    environment  cc.environment_report 的返回值；不会被修改。 / what cc.environment_report
                 returned; it is not modified.
    edge_id      哪条边。 / which edge.

    cc.code_fingerprints 只认识它自己列出的几个文件；TYK2 的体系由 cupo_targets.py 读入，它变了，测量的就可能
    不是同一个体系，所以续跑也要核对它（MEASUREMENT_CODE）。苯 -> 甲苯那条边不用它，不记。
    cc.code_fingerprints knows only the files it lists itself; the TYK2 systems are read by
    cupo_targets.py, and once that file changes the system measured may be another one, so a
    resume checks it as well (MEASUREMENT_CODE). The benzene -> toluene edge does not use it, and
    nothing is recorded."""
    record = dict(environment)
    code = dict(record.get("code") or {})
    if edge_id == "tyk2":
        code["cupo_targets.py"] = cc.file_fingerprint(os.path.join(cc.HERE, "cupo_targets.py"))
    record["code"] = code
    return record


def source_fingerprints(edge_id: str, leg: str) -> dict[str, str | None]:
    """这一支用到的数据文件的指纹 {相对于 data/ 的路径: sha256 的前 16 位}；读不到的文件是 None。不用 GPU。
    The fingerprints of the data files this leg uses, {path relative to data/: first 16 hex digits
    of the sha256}; None for a file that cannot be read. No GPU.

    苯 -> 甲苯没有输入文件，返回空字典。TYK2：蛋白-配体那一支是冻结体系的两个文件，溶剂那一支是配体的 SDF
    （两支都用它核对电荷）。只是记录，续跑不核对它。
    benzene -> toluene has no input file and gives an empty dict. TYK2: the two files of the
    frozen system for the protein-ligand leg, the SDF of the ligands for the solvent leg (both
    legs check the charges against it). A record only; a resume does not check it."""
    if edge_id != "tyk2":
        return {}
    names = ["tyk2_openfe_benchmarks/ligands_antechamber_am1bcc.sdf"]
    if leg == "complex":
        names += ["tyk2_rbfe/system.xml.gz", "tyk2_rbfe/positions.npz"]
    folder = str(_targets().DATA_DIR)
    return {name: cc.file_fingerprint(os.path.join(folder, *name.split("/"))) for name in names}


def run_leg(
    edge_id: str,
    leg: str,
    args: argparse.Namespace,
    nv: ModuleType,
    plat: cc.Plat,
    simulate: bool,
    out_dir: str,
    environment: Mapping[str, Any],
    out_is_default: bool,
    run_id: str | None = None,
) -> dict[str, Any]:
    """一条边的一支，从头到尾：搭建 -> 平衡 -> 一致性检查 -> 逐窗口采样 -> MBAR -> 报告和出图；返回结果字典。
    用 GPU，写这一支的结果文件。
    One leg of an edge from start to end: set-up, equilibration, Hamiltonian check, sampling
    window by window, MBAR, report and figure; returns the result dict. Uses the GPU and writes
    the result files of the leg.

    参数 / parameters:
      edge_id, leg    哪条边的哪一支（leg_plan 给出的组合）。
                      which leg of which edge (a combination leg_plan gave).
      args            parse_args 的结果。 / the result of parse_args.
      nv, plat        cc.load_plugin 和 cc.pick_platform 的返回值。
                      what cc.load_plugin and cc.pick_platform returned.
      simulate        是不是模拟运行。 / whether this is a simulated run.
      out_dir         输出目录（已经存在）。 / the output directory (it exists).
      environment     cc.environment_report 的返回值，每一支的 JSON 都带一份。
                      what cc.environment_report returned; the JSON of every leg carries a copy.
      out_is_default  --out 是不是还取默认值（写重现命令时用）。
                      whether --out still has its default (needed for the reproduce command).
      run_id          这次运行的标识（run_marker），写进结果 JSON；None = 不记。
                      the identifier of this run (run_marker), stored in the result JSON; None =
                      none is stored.

    各步和负责它的函数见文件开头的流程图。
    The steps and the functions in charge of them are in the flow diagram at the top of this file.

    返回 / returns: 这一支的结果字典，和写到磁盘上的 JSON 内容相同；它的 "recorded_problems" 非空表示这一支
                    记录了错误或拒绝。OFF 出错时不返回：异常照常抛出（OFF 出错说明环境本身有问题）。
                    the result dict of the leg, the content of the JSON on disk; a non-empty
                    "recorded_problems" means the leg recorded an error or a refusal. An OFF
                    failure does not return: the exception propagates (an OFF failure means the
                    environment itself is broken).

    副作用 / side effects:
      * 在所选的平台上创建 Context（真实运行是 CUDA）。
        Creates Contexts on the chosen platform (CUDA in a real run).
      * 向输出目录写这一支的 JSON、PNG / SVG / CSV 和 u_kn 数组（文件名见 leg_files）。JSON 在平衡之后第一次
        写出，此后每到一个阶段、每采完一个窗口都重写一次。第一次写之前，先看磁盘上有没有同一个计算留下的、
        可以续跑的进度（load_resume_state）；没有的话，删掉上一次运行留下的这一支的 PNG、CSV 和 u_kn。
        Writes the JSON, PNG / SVG / CSV and the u_kn arrays of this leg to the output directory
        (leg_files has the names). The JSON is first written after the equilibration and rewritten
        at every stage and after every window. Before that first write the disk is checked for
        progress of the very same calculation that can be resumed (load_resume_state); without it
        the PNG, the CSV and the u_kn files an earlier run left for this leg are removed.
      * ON 被拒绝或出错不会让程序停下：原因记进 JSON，然后只用 OFF 继续。
        ON being refused or failing does not stop the program: the reason goes into the JSON and
        the leg continues with OFF alone.
      * 结尾的顺序：先把 stage 写成 "complete" 并存盘，再算对比、打印摘要（report），再存盘，最后出图。
        report 或出图出错都只是记下来，不改变已经写盘的测量。
        The order at the end: stage becomes "complete" and the JSON is saved, then the comparison
        and the console summary (report), another save, and the figure last. A failure of report
        or of the figure is recorded and leaves the measurement on disk as it is.

    结果 JSON 的顶层键 / the top-level keys of the result JSON:
      kind                "fep_on_off"
      edge_id, leg        哪条边的哪一支："tyk2" 或 "benzene_toluene"；"complex" 或 "solvent"。
                          which leg of which edge: "tyk2" or "benzene_toluene"; "complex" or
                          "solvent".
      contexts            Context 的用法："shared" 或 "per-window"（CONTEXT_MODES）。
                          the way Contexts are used: "shared" or "per-window" (CONTEXT_MODES).
      run_id              这一支属于哪一次运行（run_marker）。一次运行被打断之后再运行同一条命令，是同一个
                          run_id；main 凭它不重算那次运行已经完成的支。
                          the run this leg belongs to (run_marker). The same command run again
                          after an interruption keeps the run_id; main uses it to leave alone the
                          legs that run had finished.
      system_source       一句话：这一支的体系从哪里来；system_source_files 是它用到的数据文件的指纹
                          （source_fingerprints）。
                          one sentence on where the System of the leg comes from;
                          system_source_files holds the fingerprints of the data files it uses
                          (source_fingerprints).
      stage               运行到了哪一步。磁盘上依次出现的值：hamiltonian_check（请求了 ON 时）、sampling、
                          analysis、openfe_protocol（用了 --openfe-protocol 时）、complete。不是 complete 的
                          文件来自还在运行、或中途停下的一次运行。
                          how far the leg got. The values that reach the disk, in order:
                          hamiltonian_check (when ON was requested), sampling, analysis,
                          openfe_protocol (with --openfe-protocol), complete. A file that does not
                          say complete comes from a run in progress or one that stopped early.
      environment         cc.environment_report 的内容：软件版本、GPU、命令行、代码指纹等
                          （leg_environment）。
                          what cc.environment_report gives: software versions, GPU, command line,
                          code fingerprints ... (leg_environment).
      settings            本次运行的全部选项和重现它的命令（"reproduce"），见 run_settings。
                          every option of this run and the command that reproduces it ("reproduce"),
                          see run_settings.
      edge, n_atoms, n_windows, lambdas
                          这一支的名字、原子数、窗口数、每个窗口的 lambda。
                          name of the leg, number of atoms, number of windows, lambda per window.
      box_nm              第一个窗口平衡后的三个盒宽 (nm)。
                          the three box widths of the first window after equilibration (nm).
      temperature_k, pressure_bar, timestep_fs
                          OpenFE 的设置（K、bar、fs）。 / OpenFE's settings (K, bar, fs).
      production_ps, sample_ps, equilibration_ps
                          命令行给的每窗口采样长度（名义值）、能量重算的间隔、平衡长度 (ps)。
                          from the command line: production per window (the nominal value), interval
                          between energy sweeps, equilibration (ps).
      production_ps_actual
                          每个窗口实际模拟的长度 (ps) = 样本数 x 每个样本的步数 x 步长；步数和样本数取整
                          之后它可以和 production_ps 不同（sampling_plan）。每 ps 的成本和平衡点用的是它。
                          the simulated length of one window (ps) = samples x steps per sample x
                          time step; after the rounding of steps and samples it can differ from
                          production_ps (sampling_plan). The cost per ps and the break-even use it.
      openfe              搭建函数返回的 info。 / the info the builder returned.
      ligand              配体的杂化结构，给演示页面用（ligand_block / hybrid_ligand_block）；搭不出来时是
                          None。
                          the hybrid structure of the ligand for the demo page (ligand_block /
                          hybrid_ligand_block); None when it could not be built.
      on_method           ON 的静电分裂："prolate" 或 "pme"。
                          the electrostatics splitting of ON: "prolate" or "pme".
      fused_mask          融合表达式里掩码的写法："classes" 或 "flags"；体系不能融合时为 None。
                          the mask form of the fused expression: "classes" or "flags"; None when
                          the System cannot be fused.
      hamiltonian_check, hamiltonian_check_*
                          见 _store_check。 / see _store_check.
      engines             {"off": ARM, "on": ARM}，只含采完全部窗口的一路。ARM = cupo_alchemy.mbar_estimate
                          的键 + _arm_summary 的键（其中有 one_off_s）+ integrators（用到的积分器）、
                          gpu_memory_mib_max、gpu_temperature_c_max、gpu_throttled。
                          {"off": ARM, "on": ARM}, holding only arms that sampled every window.
                          ARM = the keys of cupo_alchemy.mbar_estimate + those of _arm_summary
                          (one_off_s among them) + integrators (the integrators used),
                          gpu_memory_mib_max, gpu_temperature_c_max, gpu_throttled.
                          ARM["windows"][i] 是 run_window 的 info，再加上：
                          ARM["windows"][i] is the info of run_window plus:
                            gpu              cc.GpuSampler.summary(window=计时循环的起止)：计时循环期间的 GPU
                                             读数的统计。
                                             cc.GpuSampler.summary(window = the timed loop): statistics
                                             of the GPU readings during the timed loop.
                            gpu_quiet_check  {"before", "after"}：采样前（cc.wait_for_quiet_gpu）和采样后
                                             （cc.gpu_quiet_state）两次检查的原始结果。
                                             the raw results of the look before sampling
                                             (cc.wait_for_quiet_gpu) and the look after it
                                             (cc.gpu_quiet_state).
                            disturbed        cc.disturbed_verdict(before, after)：True = 有一次看到别的 GPU
                                             负载；None = 无法判断；False = 两次都安静。
                                             cc.disturbed_verdict(before, after): True = a foreign GPU
                                             load was seen at either look; None = could not tell;
                                             False = quiet at both.
                            host             cc.host_snapshot()：采样前主机的负载和 CPU 探针。
                                             cc.host_snapshot(): the load of the host and the CPU canary
                                             before sampling.
                            attempts         这个窗口采了几次。 / how often the window was sampled.
      engines_partial     采样期间各路的进度（_arm_summary）；分析完成后删除。续跑读的就是它。
                          the progress of each arm during sampling (_arm_summary); removed once the
                          analysis is done. It is what a resume reads.
      shared_context_rebuilds
                          只在共用的 Context 出过错、换了新的重试时有：每次一条 {"engine", "window",
                          "error"}。
                          present only when a shared Context failed and the window was tried again
                          with a fresh one: one {"engine", "window", "error"} per case.
      resumed             只在续跑时有：{"windows": {引擎: 读回的窗口数}, "reason": resume_plan 的说明}。
                          present after a resume only: {"windows": {engine: windows read back},
                          "reason": the sentence of resume_plan}.
      resume_refused      输出目录里原来有这一支的结果文件、但没有从它续跑时：resume_plan 给出的原因。
                          when the output directory held a result file of this leg that was not
                          resumed from: the reason resume_plan gave.
      quiet_wait_budget_exhausted
                          bool：等待 GPU 空闲的总预算是否用完过；用完之后受干扰的窗口不再重采。
                          bool: whether the budget for waiting for a quiet GPU was used up; once it
                          is, a disturbed window is no longer sampled again.
      on_refused          ON 被预检查拒绝时的原因。 / the reason when a pre-check refused ON.
      on_failed           ON 出错时的 {"stage", "error"}。 / {"stage", "error"} when ON failed.
      on_partial          ON 在采样中途出错时，它已经采完的窗口（_arm_summary）。
                          the windows ON had finished when it failed during sampling (_arm_summary).
      openfe_protocol     {"off" / "on": run_openfe_protocol 的返回值}；只在用了 --openfe-protocol、而且
                          这一支是 OpenFE 搭的时候有。冻结体系那一支记 openfe_protocol_skipped（原因）。
                          {"off" / "on": what run_openfe_protocol returned}; only with
                          --openfe-protocol and for a leg OpenFE built. The leg of the frozen
                          fixture records openfe_protocol_skipped (the reason) instead.
      comparison          两路的对比，见 build_comparison 和 report；只在两路都有结果时有。
                          the comparison of the two arms, see build_comparison and report; only
                          when both arms have a result.
      comparison_error    report 出错时的错误信息；这时 comparison 可能没有或不完整。
                          the error text when report failed; comparison may then be missing or
                          incomplete.
      recorded_problems   recorded_problems 的返回值：非空时进程以状态 3 结束。
                          what recorded_problems returned: non-empty means exit status 3."""
    files = leg_files(leg)
    json_path = os.path.join(out_dir, files["json"])
    requested = _engine_list(args.engines)
    engines = list(requested)
    shared_mode = args.contexts == "shared"

    # ---- 1. 搭建 / set-up ----
    if edge_id == "tyk2" and leg == "complex":
        cc.say(
            "读入冻结的 TYK2 蛋白-配体体系，配上 OpenFE 的默认 lambda 日程（第一次导入 OpenFE 需要一些时间）...",
            "loading the frozen TYK2 protein-ligand system and OpenFE's default lambda schedule "
            "(the first OpenFE import takes a while) ...",
        )
    else:
        cc.say(
            "用 OpenFE 搭建杂化拓扑体系（第一次导入 OpenFE 需要一些时间）...",
            "building the hybrid-topology system with OpenFE (the first OpenFE import takes a "
            "while) ...",
        )
    edge = build_leg(edge_id, leg, args, plat.name.lower())
    summary = (
        edge["name"],
        edge["n_atoms"],
        args.windows,
        edge["temperature_k"],
        edge["timestep_fs"],
        edge["info"]["mapped_atoms"],
        edge["info"]["atom_classes"],
    )
    cc.say(
        "%s：%d 原子，%d 个 lambda 窗口，%.2f K，%g fs；映射了 %d 个原子，原子分类 %s" % summary,
        "%s: %d atoms, %d lambda windows, %.2f K, %g fs; %d mapped atoms, atom classes %s"
        % summary,
    )
    system = mm.XmlSerializer.deserialize(edge["system_xml"])
    sample_steps, n_samples, production_ps_actual = sampling_plan(
        args.prod_ps, args.sample_ps, edge["timestep_fs"]
    )
    data: dict[str, Any] = {
        "kind": "fep_on_off",
        "edge_id": edge_id,
        "leg": leg,
        "contexts": args.contexts,
        "run_id": run_id,
        "system_source": edge["system_source"],
        "system_source_files": source_fingerprints(edge_id, leg),
        # 运行到了哪一步；正常结束时是 "complete"。JSON 在平衡之后才第一次写盘，所以 "setup" 和 "equilibration"
        # 不会出现在磁盘上。进程被中止后，磁盘上的 JSON 停在出事的那一步。
        # How far the leg got; "complete" after a normal end. The JSON is first written after the
        # equilibration, so "setup" and "equilibration" never reach the disk. After an aborted
        # process the JSON on disk stays at the step that went wrong.
        "stage": "setup",
        "environment": leg_environment(environment, edge_id),
        "settings": run_settings(
            args,
            edge["info"]["charges"],
            requested,
            sample_steps,
            n_samples,
            simulate,
            out_is_default,
        ),
        "edge": edge["name"],
        "n_atoms": edge["n_atoms"],
        "n_windows": args.windows,
        "temperature_k": edge["temperature_k"],
        "pressure_bar": edge["pressure_bar"],
        "timestep_fs": edge["timestep_fs"],
        "production_ps": args.prod_ps,
        "production_ps_actual": production_ps_actual,
        "sample_ps": args.sample_ps,
        "equilibration_ps": args.equil_ps,
        "lambdas": edge["lambdas"],
        "openfe": edge["info"],
        "ligand": edge["ligand"],
        "on_method": args.method,
        "quiet_wait_budget_exhausted": False,
        "engines": {},
    }
    # 记录融合表达式用的是哪种掩码写法：在 CPU 上建一次定义（不碰插件），从它的名字里读出 "classes" 或 "flags"。
    # 体系不能融合时记 None；之后 ON 会被拒绝，原因在那里给出。
    # Record which mask form the fused expression uses: the definition is built once on the CPU
    # (the plugin is not involved) and "classes" or "flags" is read from its name. None when the
    # System cannot be fused; ON is refused later on, where the reason is given.
    try:
        name = cupo_alchemy.build_fused_definition(
            mm.XmlSerializer.deserialize(edge["system_xml"]), args.mask
        )[0].getName()
        data["fused_mask"] = name.split("mask=")[-1].rstrip("]")
    except cc.CupoRefusal:
        data["fused_mask"] = None

    # ---- 2. 每个窗口的共同起点（原版 OpenMM）/ a common start for every window (stock OpenMM) ----
    cc.say(
        "在原版 OpenMM 上为每个窗口做 %g ps 平衡%s ..."
        % (
            args.equil_ps,
            "（先最小化）" if edge.get("velocities") is None else "（从准备好的状态接着跑）",
        ),
        "equilibrating every window for %g ps on stock OpenMM (%s) ..."
        % (
            args.equil_ps,
            "after a minimisation"
            if edge.get("velocities") is None
            else "carrying on from the prepared state",
        ),
    )
    data["stage"] = "equilibration"
    starts = [prepare_window_start(system, edge, i, plat, args) for i in range(args.windows)]
    # 只记第一个窗口的盒宽 (nm)：各窗口分别做过 NPT 平衡，盒子略有不同。
    # The box widths (nm) of the first window only: every window went through its own NPT
    # equilibration, so the boxes differ slightly.
    data["box_nm"] = starts[0].info["box_nm"]

    # ---- 续跑，还是从头开始 / resume, or start afresh ----
    # 到这里为止本进程还没有写过这一支的结果文件，磁盘上的 JSON 和 partial 数组还是上一次运行留下的。它们属于
    # 同一个计算、而且停在采样中途时（resume_plan 的条件），把已经采完的 (引擎, 窗口) 读回来：samples[arm]
    # 收集各窗口的约化势，windows[arm] 收集各窗口的计时，books[arm] 是这一路 Context 一次性开销的账
    # （file_one_off）。每个窗口的起点上面重新平衡过了：没采完的窗口从新的起点出发，这不影响它们采样的系综。
    # Up to here this process has written no result file of this leg, and the JSON and the partial
    # arrays on disk are still those of the earlier run. When they belong to the same calculation
    # and stopped during sampling (the conditions of resume_plan), the finished (engine, window)
    # pairs are read back: samples[arm] collects the reduced potentials of the windows,
    # windows[arm] their timings, and books[arm] keeps the books of the one-off costs of the arm's
    # Contexts (file_one_off). The start of every window was equilibrated anew above: the windows
    # still to be sampled start from the new starts, which does not change the ensemble they
    # sample.
    had_result_file = os.path.isfile(json_path)
    resume = load_resume_state(out_dir, data, engines, n_samples)
    resumed: dict[str, int] = dict(resume["plan"]["finished"])
    samples: dict[str, list[np.ndarray]] = {e: list(resume["samples"].get(e, [])) for e in engines}
    windows: dict[str, list[dict[str, Any]]] = {
        e: list(resume["windows"].get(e, [])) for e in engines
    }
    books: dict[str, dict[str, Any]] = {
        e: dict(resume["one_off"].get(e) or {"one_off_s": None, "one_off_repeats": []})
        for e in engines
    }

    def arm_record(engine: str, finished: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """这一路到目前为止的合计（_arm_summary），带着它的 Context 一次性开销的账。
        The totals of this arm so far (_arm_summary), with the books of its one-off costs."""
        book = books[engine]
        return _arm_summary(finished, args.contexts, book["one_off_s"], book["one_off_repeats"])

    data["engines_partial"] = {}
    if resumed:
        text = ", ".join("%s %d" % (e.upper(), n) for e, n in resumed.items())
        cc.say(
            "续跑：磁盘上有同一个计算在采样中途留下的进度，读回已经采完的窗口（%s），不再重采。"
            % text,
            "resuming: the disk holds the progress of the same calculation, stopped during "
            "sampling; the finished windows are read back (%s) and not sampled again." % text,
        )
        data["resumed"] = {"windows": resumed, "reason": resume["plan"]["reason"]}
        # 读回的进度马上放回 data：这样，这一次如果又在一致性检查里停下，磁盘上的 JSON 仍然带着这些窗口。
        # The progress read back goes straight into data: should this run stop again during its
        # Hamiltonian check, the JSON on disk still carries these windows.
        data["engines_partial"] = {e: arm_record(e, windows[e]) for e in resumed}
    elif had_result_file:
        # 记进 JSON：以后看结果的人能知道，目录里原来那个文件为什么没有被接着用。
        # Recorded in the JSON: a later reader of the result can see why the file that was in the
        # directory before was not continued.
        data["resume_refused"] = resume["plan"]["reason"]
        cc.say(
            "输出目录里已有这一支的结果文件，但不能从它续跑，这一支从头开始。原因：%s"
            % resume["plan"]["reason"],
            "the output directory holds a result file of this leg, but it cannot be resumed "
            "from; the leg starts afresh. Reason: %s" % resume["plan"]["reason"],
        )
    # 删掉上一次运行留下的这一支的 PNG、CSV 和 u_kn 文件，保证目录里这一支的文件都属于这一次的 JSON；续跑的
    # 那一路的 partial 数组留着，它就是这一次的进度。然后在第一次用到 ON 之前先存一次盘。.svg 不在这个清单里：
    # 上一次运行的 .svg 会留到本次运行结束、plot_fep 覆盖它为止。
    # Remove the PNG, the CSV and the u_kn files an earlier run left for this leg, so that the
    # files of the leg in the directory all belong to this run's JSON; the partial array of a
    # resumed arm stays, it is the progress of this run. Then save once before the ON arm is
    # touched for the first time. The .svg is not in this list: an .svg of an earlier run stays
    # until plot_fep overwrites it at the end of this run.
    stale = [files["png"], files["csv"], *files["u_kn"].values()]
    stale += [files["u_kn_partial"][e] for e in ("off", "on") if e not in resumed]
    for name in stale:
        _remove_if_present(os.path.join(out_dir, name))
    data["stage"] = "hamiltonian_check" if "on" in engines else "sampling"
    cc.write_json(json_path, data)

    # ---- 3. 哈密顿量一致性 / Hamiltonian check ----
    if "on" in engines:
        cc.say(
            "哈密顿量一致性检查（同一组坐标，逐个 lambda 状态比较单点能量和力）：",
            "Hamiltonian check (one set of coordinates; single-point energy and forces at every "
            "lambda state):",
        )
        try:
            # 采样用 NPT，而各窗口平衡后的盒子大小不同：按 NPT 的要求（盒宽 >= 3 x 截断 x 1.03）把每个窗口都查
            # 一遍，不合格的在这里就拒绝，而不是采到那个窗口才发现。on_blockers 读的是 System 的默认盒子，所以
            # 先把它设成平衡后的盒子。
            # Sampling is NPT and the equilibrated boxes differ from window to window: every window
            # is checked against the NPT requirement (width >= 3 x cutoff x 1.03), so that a window
            # that fails is refused here and not when sampling reaches it. on_blockers reads the
            # default box of the System, which is therefore set to the equilibrated box first.
            for i, st in enumerate(starts):
                probe = mm.XmlSerializer.deserialize(st.system_xml)
                probe.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in st.box])
                blockers = cc.on_blockers(probe, "npt", nv)
                if blockers:
                    raise cc.CupoRefusal("window %d: %s" % (i + 1, "; ".join(blockers)))
            check = hamiltonian_check(
                starts, plat, nv, edge, args, save=functools.partial(_store_check, data, json_path)
            )
            # 再存一次：save 回调存的是只有采样用的分裂的中间结果，这一次带上另一种分裂。
            # Saved once more: the save callback stored the intermediate result with the sampled
            # splitting only; this one includes the other splitting.
            _store_check(data, json_path, check)
            if check["ok"]:
                cc.say(
                    "通过：在全部 %d 个 lambda 状态上，ON 与 OFF 的能量和力都在判据之内。"
                    % args.windows,
                    "passed: at all %d lambda states energy and forces of ON and OFF agree within "
                    "the limits." % args.windows,
                )
            else:
                cc.say(
                    "警告：有项目超出判据（上面标了 OUTSIDE LIMITS）。ON 的速度仍然可以看，但它的自由能不可信，请把这段输出反馈回来。",
                    "WARNING: some entries are outside the limits (marked OUTSIDE LIMITS above). The "
                    "ON timings are still meaningful, but its free energy is not to be trusted; "
                    "please report this output.",
                )
        except cc.CupoRefusal as err:
            cc.say_refusal(
                err,
                "cuPotential 不能用于这个体系，ON 这一路不运行",
                "cuPotential cannot take this system; the ON arm is dropped",
            )
            data["on_refused"] = str(err)
            engines = [e for e in engines if e != "on"]
        # 除了上面的 CupoRefusal，真实插件抛的是普通的 Exception 或 OpenMMException。
        # Apart from the CupoRefusal above, the real plugin raises a plain Exception or an
        # OpenMMException.
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            cc.say_refusal(
                "%s: %s" % (type(err).__name__, str(err)[:300]),
                "ON 这条路径出错（traceback 见上），ON 这一路不运行",
                "the ON arm failed (traceback above); the ON arm is dropped",
            )
            data["on_failed"] = {
                "stage": "hamiltonian_check",
                "error": "%s: %s" % (type(err).__name__, str(err)[:800]),
            }
            engines = [e for e in engines if e != "on"]
        if "on" not in engines:
            # ON 这一次不运行了：续跑读回的 ON 窗口不再是"进行中的一路"，改记到 on_partial。
            # ON does not run this time: ON windows read back by the resume are no longer an arm in
            # progress and move to on_partial.
            done = windows.pop("on", [])
            samples.pop("on", None)
            data["engines_partial"].pop("on", None)
            if done:
                data["on_partial"] = arm_record("on", done)
    data["stage"] = "sampling"
    cc.write_json(json_path, data)
    if not engines:
        cc.say(
            "ON 不可用，而且没有请求 OFF（--engines），这一支没有可运行的内容。",
            "ON is unavailable and OFF was not requested (--engines): nothing to run in this leg.",
        )
        # 这一支到此结束，不是被打断：把 stage 写成 complete。拒绝是确定性的，重跑不会有别的结果，所以进程
        # 最后以状态 3 结束。
        # The leg ends here and was not interrupted: stage becomes complete. The refusal is
        # deterministic and a repeat would end the same way, hence status 3 for the process in the
        # end.
        data["stage"] = "complete"
        data.pop("engines_partial", None)
        data["recorded_problems"] = recorded_problems(data, requested)
        cc.write_json(json_path, data)
        return data

    # ---- 4. 采样：OFF 和 ON 逐窗口交替 / sampling: OFF and ON alternate window by window ----
    # 两路逐窗口交替（默认每个窗口先 OFF 后 ON），而不是先跑完一路再跑另一路：两路经历的是同一段时间里的机器
    # 状态（GPU 温度、别的负载）。--contexts shared 时两路各有一个 Context 同时活着，交替着走；它们同时占着
    # 显存，但任何时刻只有一个在算。
    # The two arms alternate window by window (OFF, then ON, by default) instead of one arm running
    # to completion before the other: both arms see the machine over the same stretch of time (GPU
    # temperature, other load). With --contexts shared each arm keeps one Context alive and the two
    # take turns; both hold GPU memory at once, but only one computes at any moment.
    # nvidia-smi 里对应的 GPU 序号。模拟运行不等 GPU 空闲（采样前只看一次），采样后的那次检查也跳过：它的计时
    # 本来就不是测量。
    # The nvidia-smi index of the GPU. A simulated run does not wait for a quiet GPU (one look
    # before sampling, no waiting) and skips the look after sampling: its timings are no
    # measurements anyway.
    gpu_index = cc.smi_index(plat)
    wait_s = 0.0 if simulate else args.wait_quiet_s
    # 不等待（--wait-quiet-s 0，或模拟运行）时也不重采：不先等 GPU 空下来就重采，多半还是受干扰，白付一次开销。
    # Without waiting (--wait-quiet-s 0, or a simulated run) nothing is sampled again either: a
    # repeat that does not wait for a quiet GPU first is most likely disturbed again and pays the
    # overhead for nothing.
    retries = DISTURBED_RETRIES if wait_s > 0.0 else 0
    numbers = (
        args.windows,
        n_samples,
        production_ps_actual,
        args.contexts,
        args.thermal_warmup_s,
        wait_s,
        args.max_total_wait_s,
        SETUP_WATCHDOG_S,
    )
    cc.say(
        "逐窗口采样：%d 个窗口，每个窗口 %d 个样本（实际 %g ps），--contexts %s，计时前热身 %g s。每个窗口采样前"
        "最多等 %g s 让 GPU 空下来，全程最多等 %g s；一个窗口的启动超过 %g s 没有完成就结束进程（同一条命令"
        "再运行一次会续跑）。" % numbers,
        "sampling window by window: %d windows of %d samples each (%g ps simulated), --contexts %s, "
        "%g s of thermal warm-up before the timed loop. Before a window up to %g s are spent "
        "waiting for a quiet GPU, at most %g s over the whole run; a window whose set-up has not "
        "finished after %g s ends the process (the same command again resumes)." % numbers,
    )
    holders: dict[str, SharedContext] = (
        {e: SharedContext(e, plat, nv, edge, args) for e in engines} if shared_mode else {}
    )

    def note_one_off(engine: str, record: dict[str, Any] | None, disturbed: Any) -> None:
        """把一个新建的 Context 的一次性开销记进这一路的账，并打印一行。disturbed 是建它的那一次尝试的结论
        （出错的尝试没有结论，是 None）。
        File the one-off cost of a Context that was just built in the books of the arm and print
        one line. `disturbed` is the verdict of the attempt it was built in (None for an attempt
        that failed, which has no verdict)."""
        if record is None:
            return
        record["disturbed"] = disturbed
        again = books[engine]["one_off_s"] is not None
        file_one_off(books[engine], record)
        values = (
            engine.upper(),
            record["window"] + 1,
            record["context_s"],
            record["first_use_s"],
            record["first_sweep_s"],
            record["total_s"],
        )
        cc.say(
            "%s：这一支共用的 Context 在第 %d 个窗口建好（建 Context %.1f s，第一次使用 %.1f s，第一遍能量"
            "重算 %.1f s，共 %.1f s）%s。"
            % (values + ("；这是重建的，记在 one_off_repeats 里" if again else "",)),
            "%s: the Context this leg shares was built in window %d (Context %.1f s, first use "
            "%.1f s, first energy sweep %.1f s, %.1f s in all)%s."
            % (values + ("; a rebuilt one, filed under one_off_repeats" if again else "",)),
        )

    try:
        for index in range(args.windows):
            # list(engines) 是副本：ON 出错时，循环体里会把它从 engines 里去掉。
            # list(engines) is a copy: the loop body drops ON from engines when it fails.
            for engine in list(engines):
                if index < len(windows[engine]):
                    continue  # 续跑时已经读回 / read back by the resume
                # GPU 上有别的任务在算时，这个窗口的计时没有意义：两个任务分用同一块 GPU，量到的不再是
                # 这一路自己的速度（判断的门槛见 cc.QUIET_GPU_UTILIZATION_PCT）。所以采样前等 GPU 空下来
                # （最多 --wait-quiet-s 秒，等待的时间从全程预算里扣），采完之后再看一眼。前后任何一次发现
                # 别的负载，这个窗口就作废重采，最多重采
                # retries 次；到那时还受干扰、或者全程预算已经用完，就保留它并带上 disturbed 标记 —— 这样的
                # 窗口不进入两路的对比（build_comparison）。恰好在一个窗口中间开始又结束的任务，这两次检查
                # 看不到。
                # While another job computes on the GPU the timing of this window means nothing:
                # two jobs share one GPU, and what is timed is no longer the speed of this arm
                # alone (the threshold of the check is cc.QUIET_GPU_UTILIZATION_PCT).
                # Hence: wait for a quiet GPU before
                # sampling (at most --wait-quiet-s seconds, charged to the budget of the whole run)
                # and look again afterwards. A foreign load at either look voids the window and it
                # is sampled again, at most `retries` times; a window that is still disturbed then,
                # or once the budget is used up, is kept and carries the disturbed flag - such a
                # window stays out of the comparison of the arms (build_comparison). A job that
                # starts and ends inside one window escapes both looks.
                holder = holders.get(engine)
                arm_failed = False
                trial = fresh_retries = 0
                while True:
                    before = cc.wait_for_quiet_gpu(gpu_index, wait_s)
                    budget_used_up = wait_s > 0.0 and cc.quiet_wait_budget_left() <= 0.0
                    if budget_used_up:
                        data["quiet_wait_budget_exhausted"] = True
                    # 主机这一侧的状态（负载、CPU 探针）记在每个窗口上：看结果的人可以由此判断，这个窗口
                    # 开始采样时有没有别的进程在抢 CPU。
                    # The state of the host (load, CPU canary) is recorded with every window: a
                    # reader of the result can then see whether other processes were competing for
                    # the CPU when the window started.
                    host = cc.host_snapshot()
                    served_before = holder.windows_served if holder is not None else 0
                    try:
                        with cc.GpuSampler(gpu_index) as sampler:
                            u, info = run_window(
                                starts[index], engine, plat, nv, edge, index, args, shared=holder
                            )
                        if not info["finite"]:
                            # 模拟发散了：约化势里有非有限数，这个窗口的计时和自由能都没有意义。和别的
                            # 出错一样处理；共用的 Context 停在发散的状态上，丢掉。
                            # The simulation diverged: the reduced potentials hold non-finite
                            # numbers, and neither the timing nor the free energy of this window
                            # means anything. Handled like any other failure; a shared Context is
                            # left in the diverged state and is discarded.
                            if holder is not None:
                                holder.discard()
                            raise FloatingPointError(
                                "non-finite reduced potentials in window %d (%s): the simulation "
                                "diverged" % (index + 1, engine.upper())
                            )
                    except Exception as err:  # noqa: BLE001
                        # 这一次尝试里新建过 Context 的话，它的一次性开销已经付了，照实记下。
                        # A Context built during this attempt has paid its one-off cost, which is
                        # recorded as it is.
                        if holder is not None:
                            note_one_off(engine, holder.take_one_off(), None)
                        if retry_with_fresh_context(shared_mode, served_before, fresh_retries, err):
                            # 共用的 Context 在采完过窗口之后出错：换一个新的，把这个窗口再试一次
                            # （SHARED_CONTEXT_RETRIES）。run_window 已经把出错的那个丢掉了。
                            # A shared Context failed after it had finished windows: this window is
                            # tried once more with a fresh one (SHARED_CONTEXT_RETRIES). run_window
                            # has discarded the one that failed.
                            fresh_retries += 1
                            text = "%s: %s" % (type(err).__name__, str(err)[:300])
                            data.setdefault("shared_context_rebuilds", []).append(
                                {"engine": engine, "window": index, "error": text}
                            )
                            cc.say(
                                "第 %d 个窗口（%s）在共用的 Context 上出错（%s）：丢掉这个 Context，新建一个"
                                "再试一次。" % (index + 1, engine.upper(), text),
                                "window %d (%s) failed on the shared Context (%s): the Context is "
                                "discarded and the window is tried once more with a fresh one."
                                % (index + 1, engine.upper(), text),
                            )
                            cc.write_json(json_path, data)
                            continue
                        if engine != "on":
                            raise  # OFF 出错说明环境本身有问题 / an OFF failure is an environment problem
                        if isinstance(err, cc.CupoRefusal):
                            # 预检查的拒绝，不是崩溃 / a pre-check refusal, not a crash
                            cc.say_refusal(
                                err,
                                "ON 在第 %d 个窗口被拒绝，ON 这一路到此为止" % (index + 1),
                                "ON was refused in window %d; the ON arm stops here" % (index + 1),
                            )
                            data["on_refused"] = str(err)
                        else:
                            traceback.print_exc()
                            cc.say_refusal(
                                "%s: %s" % (type(err).__name__, str(err)[:300]),
                                "ON 在第 %d 个窗口出错（traceback 见上），ON 这一路到此为止"
                                % (index + 1),
                                "ON failed in window %d (traceback above); the ON arm stops here"
                                % (index + 1),
                            )
                            data["on_failed"] = {
                                "stage": "window %d" % (index + 1),
                                "error": "%s: %s" % (type(err).__name__, str(err)[:800]),
                            }
                        engines = [e for e in engines if e != "on"]
                        done = windows.pop("on", [])
                        samples.pop("on", None)
                        data["engines_partial"].pop("on", None)
                        if done or books["on"]["one_off_s"] is not None:
                            # 已经采完的 ON 窗口不丢：它们的约化势已经在这一支的 ON partial 数组里（每个
                            # 窗口后存的）。一个窗口都没采完时，留下的是那个 Context 的一次性开销。
                            # The finished ON windows are kept: their reduced potentials are already
                            # in the ON partial array of this leg (saved after every window). With
                            # no window finished, what stays is the one-off cost of the Context.
                            data["on_partial"] = arm_record("on", done)
                        cc.write_json(json_path, data)
                        arm_failed = True
                        break
                    # 采样器覆盖整个 run_window（启动 + 采样），读的是整块 GPU 的数（nvidia-smi 不区分进程）。
                    # 把计时循环的起止交给 summary()：温度、功耗、时钟、利用率和降频标志的统计就只用计时循环
                    # 期间的读数，启动阶段（不是被测的负载）不会混进来。显存和温度的最大值仍然
                    # 用全部样本。
                    # The sampler spans the whole of run_window (set-up + sampling) and reads
                    # device-wide numbers (nvidia-smi does not tell processes apart). summary() is
                    # given the start and end of the timed loop: the statistics of temperature,
                    # power, clock, utilisation and throttle flags then use the readings of the
                    # timed loop only, and the set-up (which is not the load under test) does not
                    # leak into them. The maxima of memory and temperature still use every sample.
                    info["gpu"] = sampler.summary(window=tuple(info["timed_window_unix"]))
                    # 模拟运行跳过采样后的那一次检查（after 记为 None），结论只看采样前的那一次。
                    # A simulated run skips the look after sampling (after is recorded as None), and
                    # the verdict rests on the look before it alone.
                    after = None if simulate else cc.gpu_quiet_state(gpu_index)
                    info["gpu_quiet_check"] = {"before": before, "after": after}
                    info["disturbed"] = cc.disturbed_verdict(
                        before, before if after is None else after
                    )
                    info["host"] = host
                    info["attempts"] = trial + fresh_retries + 1
                    if holder is not None:
                        note_one_off(engine, holder.take_one_off(), info["disturbed"])
                    if info["disturbed"] is not True or trial == retries:
                        break
                    if budget_used_up:
                        cc.say(
                            "第 %d 个窗口（%s）采样前后 GPU 上有别的任务，但等待的总预算已经用完：保留这一次并标记为"
                            "受干扰，不再重采。" % (index + 1, engine.upper()),
                            "another job used the GPU around window %d (%s), but the wait budget of "
                            "the run is used up: this attempt is kept, flagged as disturbed, and not "
                            "sampled again." % (index + 1, engine.upper()),
                        )
                        break
                    cc.say(
                        "第 %d 个窗口（%s）采样前后 GPU 上有别的任务：这次作废，重采。"
                        % (index + 1, engine.upper()),
                        "another job used the GPU around window %d (%s): discarding it and sampling "
                        "again." % (index + 1, engine.upper()),
                    )
                    trial += 1
                if arm_failed:
                    continue
                samples[engine].append(u)
                windows[engine].append(info)
                # 每个窗口之后存盘（先存这一路的 u_kn，再存 JSON）：原生代码里的错误可以直接结束进程而不抛
                # 异常，这样最多只丢正在跑的那一个窗口，而且续跑能把存下来的窗口读回去。存盘在计时段之外。
                # Save after every window (this arm's u_kn first, the JSON second): a fault in
                # native code can end the process without raising; at most the window in flight
                # is lost, while a resume can read the saved windows back. The saving lies outside
                # every timed section.
                data["engines_partial"][engine] = arm_record(engine, windows[engine])
                _save_array(
                    os.path.join(out_dir, files["u_kn_partial"][engine]), np.array(samples[engine])
                )
                cc.write_json(json_path, data)
            parts = []
            for e in engines:
                if e in windows and index < len(windows[e]):
                    w = windows[e][index]
                    marks = (" DISTURBED" if w.get("disturbed") is True else "") + (
                        " (resumed)" if index < resumed.get(e, 0) else ""
                    )
                    # 窗口自己付的开销里打印出来的那一项：shared 是换窗口，per-window 是第一次使用。
                    # The part of what the window paid itself that is printed here: the state
                    # switch with shared, the first use with per-window.
                    if w.get("contexts") == "shared":
                        own = "switch %5.3f s" % w.get("state_switch_s", float("nan"))
                    else:
                        own = "first use %5.2f s" % w.get("first_use_s", float("nan"))
                    parts.append(
                        "%s %7.1f ns/day (sweep %5.1f ms, %s)%s"
                        % (e.upper(), w["ns_per_day"], w["energy_ms_per_sweep"], own, marks)
                    )
            print(
                "    window %2d/%d  lambda %.2f   "
                % (index + 1, args.windows, edge["lambdas"][index])
                + "   ".join(parts),
                flush=True,
            )
    finally:
        # 采样结束（或中途抛出异常）：释放共用的 Context，后面的 MBAR、下一支都不该和它们挤在一块 GPU 上。
        # Sampling is over (or an exception is on its way): the shared Contexts are released;
        # neither MBAR nor the next leg should share the GPU with them.
        for holder in holders.values():
            holder.discard()

    # ---- 5. MBAR 分析 / MBAR analysis ----
    data["stage"] = "analysis"
    for engine in engines:
        est = cupo_alchemy.mbar_estimate(samples[engine], edge["temperature_k"], edge["lambdas"])
        ws = windows[engine]
        # 三个 GPU 汇总量来自各窗口采样器的统计。显存和温度取各窗口最大值里的最大值（整块 GPU 的读数，不只是
        # 本进程的）；0 表示没有读数，写成 None。gpu_throttled：只要有一个窗口的计时循环里降频标志出现的比例
        # 达到 cc.GpuSampler.summary 的门槛就是 True；没有读到标志的窗口按没有降频算。这个标志说的是
        # 时钟为什么低于它可以达到的值（upstream/tests/gpu_clocks.py 按 nvidia-smi --help-query-gpu 的
        # 叫法列出了各个位），所以它说的是运行所在机器的状态，要和各窗口的时钟一起读，不是哪个窗口测坏了。
        # The three GPU aggregates come from the samplers of the windows. Memory and temperature are
        # the largest of the windows' maxima (device-wide readings, not this process alone); 0
        # means no reading and becomes None. gpu_throttled: True as soon as one window shows throttle
        # flags in a share of its timed loop that reaches the threshold of cc.GpuSampler.summary; a
        # window without a flag reading counts as not throttled. The flag says why the clock is
        # below what it may run at (upstream/tests/gpu_clocks.py lists the bits as nvidia-smi
        # --help-query-gpu names them), so it describes the state of the machine the run was on and
        # is to be read together with the clocks of the windows; it does not mark a window as
        # spoilt.
        gpus = [w.get("gpu") or {} for w in ws]
        data["engines"][engine] = dict(
            est,
            **arm_record(engine, ws),
            integrators=sorted({w["notes"].get("integrator", "?") for w in ws}),
            gpu_memory_mib_max=max([g.get("memory_used_mib_max") or 0 for g in gpus] or [0])
            or None,
            gpu_temperature_c_max=max([g.get("temperature_c_max") or 0 for g in gpus] or [0])
            or None,
            gpu_throttled=any(g.get("throttled") for g in gpus),
        )
        _save_array(os.path.join(out_dir, files["u_kn"][engine]), np.array(samples[engine]))
    # 采样结束，结果都进了 data["engines"]：进度记录不再需要。主要结果在可选部分开始之前先落盘。partial 数组
    # 等到这次存盘之后才删：在那之前磁盘上的 JSON 还停在 sampling，续跑需要它们。
    # Sampling is over and the results are in data["engines"]: the progress record has served its
    # purpose. The main result is on disk before the optional part starts. The partial arrays are
    # removed only after this save: until then the JSON on disk still says sampling, and a resume
    # would need them.
    data.pop("engines_partial", None)
    cc.write_json(json_path, data)
    for engine in engines:
        _remove_if_present(os.path.join(out_dir, files["u_kn_partial"][engine]))

    # ---- 6. 可选：OpenFE 自带协议 / optional: OpenFE's own protocol ----
    if args.openfe_protocol != "none" and edge.get("protocol") is None:
        # 冻结的体系没有 OpenFE 的协议对象（它不是由 OpenFE 的 ChemicalSystem 搭出来的），这一步做不了。
        # 这是这一支本来就没有的功能，不算记录在案的问题。
        # The frozen system has no OpenFE protocol objects (it was not built from OpenFE
        # ChemicalSystems), so this step cannot run. It is something this leg does not have by
        # design, not a problem on record.
        data["openfe_protocol_skipped"] = (
            "OpenFE's own protocol needs the OpenFE objects of a leg built by OpenFE; the %s leg "
            "of %s is a frozen fixture" % (leg, edge_id)
        )
        cc.say(
            "这一支是冻结的体系，没有 OpenFE 的协议对象：跳过 --openfe-protocol。",
            "this leg is a frozen system without OpenFE protocol objects: --openfe-protocol is "
            "skipped.",
        )
    elif args.openfe_protocol != "none":
        data["stage"] = "openfe_protocol"
        data["openfe_protocol"] = {}
        for engine in ["off", "on"] if args.openfe_protocol == "both" else [args.openfe_protocol]:
            if engine == "on" and (data.get("on_refused") or data.get("on_failed")):
                cc.say(
                    "跳过 OpenFE 自带协议的 ON：前面 cuPotential 已被拒绝或出错。",
                    "skipping the ON run of OpenFE's own protocol: cuPotential was refused or "
                    "failed above.",
                )
                data["openfe_protocol"][engine] = {
                    "engine": engine,
                    "ok": False,
                    "error": "skipped: ON refused or failed earlier",
                }
                continue
            cc.say(
                "[实验性] 运行 OpenFE 自带协议（副本交换），cuPotential %s ..." % engine.upper(),
                "[experimental] running OpenFE's own protocol (replica exchange), cuPotential %s ..."
                % engine.upper(),
            )
            cc.write_json(json_path, data)
            try:
                data["openfe_protocol"][engine] = run_openfe_protocol(
                    edge, engine, nv, args, None, plat
                )
            except Exception as err:  # noqa: BLE001
                data["openfe_protocol"][engine] = {
                    "engine": engine,
                    "ok": False,
                    "error": "%s: %s" % (type(err).__name__, str(err)[:800]),
                }
            r = data["openfe_protocol"][engine]
            if edge["info"].get("matched_to_complex_leg", {}).get("lj_switch_distance_nm"):
                # OpenFE 自己再搭一遍体系，那个体系没有本脚本给采样用的体系加上的 LJ switching。
                # OpenFE builds the System once more by itself, and that System lacks the LJ
                # switch this script adds to the System it samples.
                r["note"] = (
                    "OpenFE builds its own System for this run, without the LJ switch that the "
                    "sampled System of this leg carries"
                )
            print(
                "    ok=%s  wall %.1f s  dG %s kcal/mol  %s"
                % (
                    r.get("ok"),
                    r.get("wall_seconds", float("nan")),
                    ("%.2f +- %.2f" % (r["dg_kcal_mol"], r["ddg_kcal_mol"]))
                    if "dg_kcal_mol" in r
                    else "n/a",
                    r.get("error", "")[:300],
                ),
                flush=True,
            )

    # ---- 7. 结论 / conclusions ----
    # 顺序有讲究。测量到这里已经完成，所以先把 stage 写成 complete 并存盘；之后的两步只是对已有数据的加工，
    # 各自包在 try/except 里：report 出错只记下 comparison_error，出图出错只打印说明（draw_figure）。这样，
    # 一个打印格式或画图里的错误不会让进程以"崩溃"的状态退出、被启动脚本整个重跑，再被这次重跑
    # 覆盖掉已经完整的结果。
    # The order matters. The measurement is complete at this point, so stage becomes complete and
    # the JSON is saved first; the two steps that follow only process data that exists, each inside
    # its own try/except: a failing report records comparison_error, a failing figure prints a
    # note (draw_figure). An error in a format string or in the drawing can then no longer make the
    # process exit like a crash, have a launcher repeat the whole run, and let that repeat
    # overwrite a result that was complete.
    data["stage"] = "complete"
    cc.write_json(json_path, data)
    try:
        report(data, simulate, out_dir)
    except Exception as err:  # noqa: BLE001
        traceback.print_exc()
        data["comparison_error"] = "%s: %s" % (type(err).__name__, str(err)[:800])
        cc.say(
            "两路的对比没有算完（traceback 见上）。测量数据完好无损：%s。" % json_path,
            "the comparison of the arms did not complete (traceback above). The measurements are "
            "intact in %s." % json_path,
        )
    data["recorded_problems"] = recorded_problems(data, requested)
    cc.write_json(json_path, data)
    png = draw_figure(json_path, os.path.join(out_dir, files["png"]), args.theme)
    if png is not None:
        cc.say(
            "图已保存：%s（原始数据：%s）" % (png, json_path),
            "figure saved: %s (raw data: %s)" % (png, json_path),
        )
    return data


def run_marker(
    args: argparse.Namespace,
    simulate: bool,
    out_is_default: bool,
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """本次运行的标记（RUN_MARKER_NAME 的内容）：一个新的 run_id，加上"这是哪一次运行"的两项。不用 GPU。
    The marker of this run (the content of RUN_MARKER_NAME): a new run_id plus the two entries that
    say which run this is. No GPU.

    args, simulate, out_is_default  同 reproduce_options。 / as in reproduce_options.
    environment                     leg_environment 的返回值；用到它的 "code" 和 "date"。
                                    what leg_environment returned; "code" and "date" are used.

    返回 / returns:
      kind       "fep_run_in_progress"
      run_id     这次运行的标识：开始的时间加 6 个随机的十六进制数字。每一支的结果 JSON 都带着它。
                 the identifier of this run: its start time plus 6 random hex digits. The result
                 JSON of every leg carries it.
      reproduce  重现本次运行的命令（命令行上的 --charges 原样写，不解析 "auto"）。
                 the command that reproduces this run (--charges as on the command line, "auto"
                 not resolved).
      code       MEASUREMENT_CODE 里各文件的指纹。 / the fingerprints of the files of
                 MEASUREMENT_CODE.
      started    本次运行开始的时间。 / when this run started."""
    code = environment.get("code") or {}
    return {
        "kind": "fep_run_in_progress",
        "run_id": "%s-%s" % (time.strftime("%Y%m%dT%H%M%S"), os.urandom(3).hex()),
        "reproduce": cc.reproduce_command(
            "demo3_fep_on_off.py", reproduce_options(args, args.charges, simulate, out_is_default)
        ),
        "code": {name: code[name] for name in MEASUREMENT_CODE if name in code},
        "started": environment.get("date"),
    }


def continues_interrupted_run(earlier: Any, marker: dict[str, Any]) -> bool:
    """本次运行是不是磁盘上那个标记所属的、被打断的运行的延续；是的话把它的 run_id 接过来。不用 GPU。
    Whether this run continues the interrupted run the marker on disk belongs to; if so its run_id
    is taken over. No GPU.

    earlier  磁盘上的标记文件的内容；None（或任何不是标记的东西）表示没有。标记在运行正常结束时删掉，所以
             它还在就说明那次运行没有走到头。
             the content of the marker file on disk; None (or anything that is no marker) when
             there is none. A marker is removed at the normal end of a run, so one that is still
             there says that run did not reach its end.
    marker   run_marker 给本次运行的标记；是延续时它的 run_id 被就地换成 earlier 的。
             the marker run_marker gave this run; when it is a continuation its run_id is replaced
             in place by that of `earlier`.

    是延续的条件：重现命令相同（同样的边、支、Context 用法、长度、种子、输出目录 ...），并且测量代码的指纹
    相同。为什么要有这一层：各支自己的续跑（resume_plan）只认"停在采样中途"的那一支；两支的运行在第二支里
    被打断时，第一支已经完成，没有这个标记它就会被从头重算一遍。
    It is a continuation when the reproduce command is the same (the same edge, legs, way of using
    Contexts, lengths, seed, output directory ...) and the fingerprints of the measurement code
    are the same. Why this layer exists: the resume of a leg (resume_plan) accepts only a leg that
    stopped during sampling; when a run of two legs is interrupted in its second leg, the first is
    complete already, and without the marker it would be computed all over again."""
    if not isinstance(earlier, Mapping) or earlier.get("kind") != marker["kind"]:
        return False
    if not isinstance(earlier.get("run_id"), str):
        return False
    if earlier.get("reproduce") != marker["reproduce"] or earlier.get("code") != marker["code"]:
        return False
    marker["run_id"] = earlier["run_id"]
    return True


def finished_leg_of_run(
    out_dir: str, leg: str, edge_id: str, simulate: bool, run_id: str
) -> dict[str, Any] | None:
    """磁盘上这一支的结果，如果它是 run_id 这次运行已经完成的；否则 None。不用 GPU。
    The result of this leg on disk when the run `run_id` has finished it; None otherwise. No GPU.

    out_dir, leg, edge_id, simulate  同 read_leg_result。 / as in read_leg_result.
    run_id                           本次运行的标识（延续被打断的运行时，就是那次运行的）。
                                     the identifier of this run (that of the interrupted run when
                                     this run continues it)."""
    result = read_leg_result(out_dir, leg, edge_id, simulate)
    return result if result is not None and result.get("run_id") == run_id else None


def write_binding(
    out_dir: str,
    edge_id: str,
    results: Mapping[str, Mapping[str, Any]],
    environment: Mapping[str, Any],
    simulate: bool,
    theme: str,
) -> dict[str, Any] | None:
    """两支都有自由能时写出结合自由能的汇总、打印它并出图；返回汇总，写不出来时返回 None。不用 GPU。
    Write the binding summary when both legs have a free energy, print it and draw its figure;
    returns the summary, or None when it cannot be written. No GPU.

    out_dir      输出目录。 / the output directory.
    edge_id      本次运行的边；只有两支齐全的边（tyk2）才有汇总。
                 the edge of this run; only an edge with both legs (tyk2) has a summary.
    results      {支: 本次运行里那一支的结果字典}。本次没有运行的那一支从磁盘读回（read_leg_result）。
                 {leg: the result dict of that leg from this run}. A leg this run did not compute is
                 read back from disk (read_leg_result).
    environment  cc.environment_report 的返回值。 / what cc.environment_report returned.
    simulate     是不是模拟运行。 / whether this is a simulated run.
    theme        图的配色。 / the colour scheme of the figure.

    副作用 / side effects: 写 demo3_fep_binding.json 和它的图；写不出汇总时什么文件也不写（旧的汇总在 main
                 开始时已经删掉）。
                 Writes demo3_fep_binding.json and its figure; when there is no summary no file is
                 written (main removed an old summary at its start)."""
    if tuple(EDGES[edge_id]["legs"]) != LEGS:
        return None
    legs: dict[str, Mapping[str, Any]] = {}
    for leg in LEGS:
        result = results.get(leg) or read_leg_result(out_dir, leg, edge_id, simulate)
        if result is None:
            cc.say(
                "结合自由能的汇总需要两支的结果；%s 那一支没有（本次没有运行，输出目录里也没有同一条边的完整"
                "结果）。把它也跑一遍（--legs %s）之后汇总会写出来。" % (leg, leg),
                "the binding summary needs the results of both legs; the %s leg has none (not run "
                "this time, and no complete result of the same edge in the output directory). "
                "Running it as well (--legs %s) writes the summary." % (leg, leg),
            )
            return None
        legs[leg] = result
    edge_block, experiment = binding_edge(tyk2_edge())
    binding = binding_summary(edge_block, experiment, legs, environment)
    if binding is None:
        cc.say(
            "没有哪个引擎在两支里都有自由能：不写结合自由能的汇总。",
            "no engine has a free energy in both legs: the binding summary is not written.",
        )
        return None
    json_path = os.path.join(out_dir, BINDING_JSON_NAME)
    cc.write_json(json_path, binding)
    report_binding(binding, simulate)
    png = draw_binding_figure(json_path, out_dir, os.path.join(out_dir, BINDING_PNG_NAME), theme)
    cc.say(
        "结合自由能的汇总已保存：%s%s" % (json_path, "；图：%s" % png if png else ""),
        "binding summary saved: %s%s" % (json_path, "; figure: %s" % png if png else ""),
    )
    return binding


def main() -> int:
    """demo3 的全部流程：对 --legs 列出的每一支运行 run_leg，两支都有自由能时再写结合自由能的汇总；返回退出
    状态。用 GPU，写结果文件。
    The whole of demo3: run_leg for every leg --legs lists, then the binding summary when both
    legs have a free energy; returns the exit status. Uses the GPU and writes the result files.

    各步和负责它的函数见文件开头的流程图；每一支的结果 JSON 的键见 run_leg，汇总的键见 binding_summary。
    The steps and the functions in charge of them are in the flow diagram at the top of this file;
    run_leg lists the keys of the result JSON of a leg, binding_summary those of the summary.

    返回 / returns:
      EXIT_COMPLETE (0)          正常结束，每一支里请求的每一路都有结果。
                                 complete, with a result for every requested arm in every leg.
      EXIT_RECORDED_PROBLEM (3)  运行完成，但有一支记录了错误或拒绝（那一支 JSON 的 recorded_problems 列出
                                 原因），或者汇总没有写成。磁盘上的结果就是最终结果。
                                 the run completed but a leg recorded an error or a refusal
                                 (recorded_problems of that leg's JSON lists them), or the summary
                                 could not be written. The results on disk are final.
      OFF 出错时不返回：异常照常抛出，Python 以状态 1 结束（OFF 出错说明环境本身有问题）。
      An OFF failure does not return: the exception propagates and Python ends with status 1 (an
      OFF failure means the environment itself is broken).

    副作用 / side effects:
      * 读命令行（parse_args）；在所选的平台上创建 Context（真实运行是 CUDA）。
        Reads the command line (parse_args); creates Contexts on the chosen platform (CUDA in a
        real run).
      * 设置本进程等待 GPU 空闲的总预算（cc.set_quiet_wait_budget，--max-total-wait-s），各支共用。
        Sets the budget this process may spend waiting for a quiet GPU (cc.set_quiet_wait_budget,
        --max-total-wait-s), shared by the legs.
      * 开始时删掉输出目录里上一版留下的文件（LEGACY_FILES）和旧的结合自由能汇总：任何一支重新算过，旧的
        汇总就不再和磁盘上的两支对得上；本次结束时两支齐全的话会重新写出。
        At its start removes the files of the previous version (LEGACY_FILES) and an old binding
        summary from the output directory: once any leg is computed anew an old summary no longer
        matches the two legs on disk; it is written again at the end of this run when both legs
        are there.
      * 运行期间输出目录里有标记文件 RUN_MARKER_NAME，正常结束（退出状态 0 或 3）时删掉。开始时它已经在、
        而且属于同样的命令和代码时，本次运行是那次被打断的运行的延续：那次已经完成的支直接用磁盘上的结果
        （finished_leg_of_run），停在采样中途的支由 run_leg 续跑。
        While the run lasts the output directory holds the marker file RUN_MARKER_NAME, removed at
        a normal end (exit status 0 or 3). When it is there at the start and belongs to the same
        command and code, this run continues that interrupted one: a leg it had finished is taken
        from disk (finished_leg_of_run), and a leg that stopped during sampling is resumed by
        run_leg.
      * 每一支写它自己的文件（run_leg）；最后写 demo3_fep_binding.json 和它的图（write_binding）。
        Every leg writes its own files (run_leg); demo3_fep_binding.json and its figure come last
        (write_binding)."""
    args = parse_args()
    simulate = cc.simulate_requested(args.simulate)
    nv = cc.load_plugin(simulate)
    plat = cc.pick_platform(simulate, args.precision, args.device_index)
    legs = args.legs.split(",")
    if args.edge == "tyk2":
        cc.banner(
            "demo3：TYK2 上的相对结合自由能 FEP（%s），cuPotential ON vs OFF" % " + ".join(legs),
            "demo3: relative binding free energy FEP on TYK2 (%s), cuPotential ON vs OFF"
            % " + ".join(legs),
            nv,
            plat,
            simulate,
        )
    else:
        cc.banner(
            "demo3：OpenFE FEP（苯 -> 甲苯，水相），cuPotential ON vs OFF",
            "demo3: OpenFE FEP (benzene -> toluene in water), cuPotential ON vs OFF",
            nv,
            plat,
            simulate,
        )
    if simulate and args.edge == "tyk2" and "on" in _engine_list(args.engines):
        # 事先说清楚，免得把下面 ON 的出错当成本脚本的毛病：TYK2 的两支都带着表达式尾部修正（冻结体系打开了
        # CustomNonbondedForce 的长程修正），模拟器没有实现它。
        # Said up front, so that the ON failure below is not taken for a fault of this script: both
        # TYK2 legs carry an expression tail correction (the frozen system has the long-range
        # correction of its CustomNonbondedForce on), which the simulator does not implement.
        cc.say(
            "注意：模拟器不模拟 TYK2 两支带的表达式尾部修正，ON 会在一致性检查时出错，每一支只有 OFF 跑完，"
            "退出状态是 %d。要在模拟器上完整地检查流程，请用 --edge benzene_toluene。"
            % EXIT_RECORDED_PROBLEM,
            "note: the simulator does not emulate the expression tail correction the TYK2 legs "
            "carry; ON will fail at the Hamiltonian check, OFF alone completes in each leg, and the "
            "exit status will be %d. For a complete check of the control flow on the simulator use "
            "--edge benzene_toluene." % EXIT_RECORDED_PROBLEM,
        )
    # --out 是否还取默认值，要在 cc.output_dir 把它换成绝对路径（以及 --quick / --simulate 的目录）之前判断；
    # 重现命令只在它不是默认值时才写出输出目录。
    # Whether --out still has its default has to be decided before cc.output_dir replaces it by an
    # absolute path (and by the directory of --quick / --simulate); the reproduce command names
    # the output directory only when it is not the default.
    out_is_default = os.path.abspath(args.out) == os.path.abspath(cc.DEFAULT_OUT)
    # 输出目录：默认 results/；--simulate 时 results_simulated/，--quick 时 results_quick/。真实结果、模拟结果、
    # 流程检查的结果因此不会混在一个目录里（cc.output_dir）。
    # The output directory: results/ by default, results_simulated/ with --simulate, results_quick/
    # with --quick. Real results, simulated results and control-flow checks therefore never share
    # a directory (cc.output_dir).
    out_dir = cc.output_dir(args, simulate)
    # 整个进程等待 GPU 空闲的总预算。没有它，每个窗口每次尝试都可以等 --wait-quiet-s 秒（默认 900）：GPU
    # 一直被别的任务占着时，单是两支、两路、11 个窗口各自的第一次尝试，就可以等 2 x 2 x 11 x 900 s =
    # 11 小时（按默认设置算出来的，不是测出来的），而等到最后结果照样带着受干扰的标记。
    # The budget of the whole process for waiting for a quiet GPU. Without it every attempt of
    # every window may wait --wait-quiet-s seconds (900 by default): with a GPU that another job
    # keeps busy, the first attempts alone of two legs, two arms and 11 windows could wait
    # 2 x 2 x 11 x 900 s = 11 hours (arithmetic on the default settings, not a measurement), only
    # to end with results that carry the disturbed flag anyway.
    cc.set_quiet_wait_budget(args.max_total_wait_s)
    environment = cc.environment_report(nv, plat, simulate)
    # 这次运行的标记：运行期间一直在磁盘上，正常结束时删掉。它在的话，说明上一次运行是被打断的；选项和代码
    # 都相同时，本次就是那一次的延续（continues_interrupted_run），那一次已经完成的支不再重算。
    # The marker of this run: on disk for as long as the run lasts and removed at its normal end.
    # A marker that is there means the earlier run was interrupted; with the same options and the
    # same code this run continues that one (continues_interrupted_run), and a leg that one had
    # finished is not computed again.
    marker_path = os.path.join(out_dir, RUN_MARKER_NAME)
    marker = run_marker(args, simulate, out_is_default, leg_environment(environment, args.edge))
    try:
        with open(marker_path, encoding="utf-8") as fh:
            earlier_marker = json.load(fh)
    except (OSError, ValueError):
        earlier_marker = None
    continued = continues_interrupted_run(earlier_marker, marker)
    cc.write_json(marker_path, marker)
    binding_stem = os.path.splitext(BINDING_PNG_NAME)[0]
    outdated = [*LEGACY_FILES, BINDING_JSON_NAME]
    outdated += [binding_stem + suffix for suffix in (".png", ".svg", ".csv")]
    removed = [name for name in outdated if os.path.isfile(os.path.join(out_dir, name))]
    for name in removed:
        _remove_if_present(os.path.join(out_dir, name))
    if removed:
        cc.say(
            "删掉了输出目录里不再属于本次运行的 demo3 文件（上一版的文件名，或旧的结合自由能汇总）：%s"
            % ", ".join(removed),
            "removed demo3 files of the output directory that do not belong to this run (file "
            "names of the previous version, or an old binding summary): %s" % ", ".join(removed),
        )

    results: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for position, leg in enumerate(legs):
        print("=" * 112, flush=True)
        cc.say(
            "第 %d / %d 支：%s（--edge %s）" % (position + 1, len(legs), leg, args.edge),
            "leg %d of %d: %s (--edge %s)" % (position + 1, len(legs), leg, args.edge),
        )
        finished = (
            finished_leg_of_run(out_dir, leg, args.edge, simulate, marker["run_id"])
            if continued
            else None
        )
        if finished is not None:
            cc.say(
                "这一支在被打断的那次运行里已经完成（%s）：直接用磁盘上的结果，不重算。"
                % leg_files(leg)["json"],
                "the interrupted run had finished this leg (%s): its result on disk is used and "
                "the leg is not computed again." % leg_files(leg)["json"],
            )
            results[leg] = finished
        else:
            results[leg] = run_leg(
                args.edge,
                leg,
                args,
                nv,
                plat,
                simulate,
                out_dir,
                environment,
                out_is_default,
                marker["run_id"],
            )
        problems += [
            "%s leg: %s" % (leg, problem) for problem in results[leg].get("recorded_problems") or []
        ]
    # 汇总只是对两支结果的加工：这里出错不能把已经写盘的两支变成"崩溃的运行"，所以接住、记成一个问题。
    # The summary only processes the results of the two legs: a failure here must not turn two
    # legs that are safely on disk into a crashed run, so it is caught and counted as a problem.
    try:
        write_binding(
            out_dir,
            args.edge,
            results,
            leg_environment(environment, args.edge),
            simulate,
            args.theme,
        )
    except Exception as err:  # noqa: BLE001
        traceback.print_exc()
        problems.append(
            "the binding summary could not be written: %s: %s"
            % (type(err).__name__, str(err)[:200])
        )
    # 运行到头了（无论有没有记录问题）：磁盘上的结果是最终结果，标记不再需要。
    # The run reached its end (with or without recorded problems): the results on disk are final
    # and the marker has served its purpose.
    _remove_if_present(marker_path)
    if not problems:
        return EXIT_COMPLETE
    cc.say(
        "运行完成，但记录了 %d 个问题（见下，各支的也在它的 JSON 的 recorded_problems 里）；退出状态 %d：磁盘上的"
        "结果就是最终结果，不需要重跑。" % (len(problems), EXIT_RECORDED_PROBLEM),
        "the run completed but recorded %d problem(s) (below; those of a leg are in "
        "recorded_problems of its JSON as well); exit status %d: the results on disk are final "
        "and need no repeat." % (len(problems), EXIT_RECORDED_PROBLEM),
    )
    for problem in problems:
        print("    - " + problem, flush=True)
    return EXIT_RECORDED_PROBLEM


def _text(value: Any, pattern: str = "%.2f") -> str:
    """把一个数按 pattern 写成文字；不是有限数（None、nan）时写 "n/a"。
    A number as text in the given pattern; "n/a" when it is not a finite number (None, nan)."""
    return pattern % value if _is_number(value) else "n/a"


def _break_even_text(
    mode: str, reason: str | None, length: float | None, reverse: float | None
) -> tuple[str, str]:
    """把一种 Context 用法下的平衡点写成一句话；返回 (中文, 英文)。不用 GPU。
    One sentence on the break-even of one way of using Contexts; returns (Chinese, English). No
    GPU.

    mode     "shared" 或 "per_window"（time_to_solution 里的键）。
             "shared" or "per_window" (the keys used in time_to_solution).
    reason   break_even 的四种情况之一；None 表示没有算出来。
             one of the four cases of break_even; None when it was not computed.
    length   "crossover" 时的平衡点 (ps)。 / the break-even (ps) of a "crossover".
    reverse  "reverse_crossover" 时的交点 (ps)。 / the crossing (ps) of a "reverse_crossover"."""
    if mode == "shared":
        zh = "一个 Context 走完全部窗口（--contexts shared）"
        en = "one Context for all windows (--contexts shared)"
    else:
        zh = "每个窗口新建一个 Context（--contexts per-window）"
        en = "a new Context for every window (--contexts per-window)"
    if reason == "crossover":
        return (
            "%s：每个窗口实际采样超过约 %.0f ps，ON 的总时间才少于 OFF" % (zh, length),
            "%s: ON takes less time in total than OFF once a window is sampled for more than "
            "about %.0f ps" % (en, length),
        )
    if reason == "on_always_ahead":
        return (
            "%s：没有平衡点，ON 的固定开销不比 OFF 高、每 ps 也不比 OFF 慢，任何窗口长度下都不落后"
            % zh,
            "%s: no break-even: ON has no higher fixed cost than OFF and is no slower per ps, so "
            "ON is not behind at any window length" % en,
        )
    if reason == "on_never_ahead":
        return (
            "%s：没有平衡点，ON 的固定开销不比 OFF 低、每 ps 也不比 OFF 快，任何窗口长度下都不领先"
            % zh,
            "%s: no break-even: ON has no lower fixed cost than OFF and is no faster per ps, so "
            "ON is not ahead at any window length" % en,
        )
    if reason == "reverse_crossover":
        return (
            "%s：ON 的固定开销更低而每 ps 更慢，只有窗口短于约 %.0f ps 时 ON 的总时间才少于 OFF"
            % (zh, reverse),
            "%s: ON has the lower fixed cost and is slower per ps: ON takes less time in total "
            "than OFF only for windows shorter than about %.0f ps" % (en, reverse),
        )
    return ("%s：没有算出来" % zh, "%s: not computed" % en)


def report(data: dict[str, Any], simulate: bool, out_dir: str) -> None:
    """打印一支的结论，并把两路的对比写进 data["comparison"]：FEP 里 ON 与 OFF 的速度之比，以及两路的自由能
    是否一致。
    Print the conclusions of one leg and store the comparison of the two arms in
    data["comparison"]: how the speed of ON compares with that of OFF in FEP, and whether the free
    energies agree.

    参数 / parameters:
      data      run_leg 组装的结果字典。读 engines、contexts、leg、production_ps_actual、n_atoms、
                environment、hamiltonian_check*、on_refused、on_failed；写 comparison。
                the result dict assembled by run_leg. engines, contexts, leg, production_ps_actual,
                n_atoms, environment, hamiltonian_check*, on_refused and on_failed are read;
                comparison is written.
      simulate  是不是模拟运行；是的话，打印时说明速度比没有意义。
                whether this is a simulated run; if so the output says that the speed ratios mean
                nothing.
      out_dir   输出目录。里面有 demo2_md_on_off.json 时，取原子数最接近的体系的 NPT 加速比作对照。
                the output directory. When it holds demo2_md_on_off.json, the NPT speedup of the
                system closest in atom count is quoted for comparison.

    打印的内容 / what is printed:
      每一路一行：dG 及其误差、各窗口动力学速度的中位数和最小 / 最大值、三段墙钟时间、积分器；哈密顿量一致性
      检查的结论；相邻窗口的 MBAR 重叠。两路都有结果时再加：对比用了几个窗口、排除了几个；动力学加速比及其
      逐窗口的中位数和范围；能量重算的比；每一路 Context 的一次性开销（单独列出第一次使用）和每个窗口自己的
      开销；实测的"到拿到结果的时间"和它的比；两种 Context 用法下各自的平衡点及其成立条件；两路的 GPU 时钟；
      两路 dG 之差；整步 graph 的重放次数；demo2 的普通 MD 对照，或不采用它的原因。
      One row per arm: dG with its error, median and min / max of the per-window dynamics
      throughput, the three wall times, the integrator; the verdict of the Hamiltonian check; the
      MBAR overlap of neighbouring windows. With a result from both arms also: how many windows the
      comparison used and excluded; the dynamics speedup with its per-window median and range; the
      ratio of the energy re-evaluation; the one-off cost of a Context per arm (the first use named
      on its own) and the overhead a window pays itself; the measured time to solution and its
      ratio; the break-even length for each way of using Contexts with its conditions; the GPU
      clocks of the two arms; the difference of the two dG; the whole-step graph replay count; the
      plain-MD reference of demo2, or why it is not used.

    data["comparison"]（两路都有结果时才写）= build_comparison 的全部键，再加上
    data["comparison"] (written only when both arms have a result) = every key of build_comparison
    plus:
      plain_md_npt_speedup_reference  {"system", "n_atoms", "speedup"}，或 None（plain_md_reference）。
                                      {"system", "n_atoms", "speedup"}, or None (plain_md_reference).
      plain_md_reference_rejected     对照是 None 时的原因。 / the reason when the reference is None.

    要记住的三点 / three things to keep in mind:
      * 对比只用两路都干净、数值有限的窗口；一个都没有时比值全是 None，并写明 void_reason。
        The comparison uses only windows that are clean and finite in both arms; with none left
        every ratio is None and void_reason says so.
      * 每 ps 的成本和平衡点用 production_ps_actual（实际模拟的长度），不是命令行上的名义值。
        The cost per ps and the break-even use production_ps_actual (the simulated length), not
        the nominal value of the command line.
      * "到拿到结果的时间"包括采样这一步里用户等的全部时间（一次性开销、每个窗口自己的开销连同热身、动力学、
        能量重算），不包括搭建、平衡、哈密顿量检查和 MBAR（TIME_TO_SOLUTION_EXCLUDES）。平衡点是由这一次
        运行线性外推出来的，不是测量值，并且只在 setup_conditions 记下的条件下成立（见 build_comparison）。
        The time to solution covers everything the user waits for in the sampling step (the one-off
        cost, the overhead of every window with its thermal warm-up, dynamics, energy sweeps);
        the set-up of the System, the equilibration, the Hamiltonian check and MBAR are not in it
        (TIME_TO_SOLUTION_EXCLUDES). The break-evens are linear extrapolations from this one run,
        not measurements, and hold only under the conditions recorded in setup_conditions (see
        build_comparison).

    副作用 / side effects: 向终端打印结果表和结论；修改 data；读 out_dir 里的 demo2_md_on_off.json（有的话）。
                 Prints the result table and the conclusions; modifies `data`; reads
                 demo2_md_on_off.json in out_dir when it exists."""
    eng = data["engines"]
    leg = data.get("leg") or "solvent"
    print("=" * 112)
    if data.get("edge"):
        print(
            "%s   [%s leg, --contexts %s]" % (data["edge"], leg, data.get("contexts", "per-window"))
        )
    print(
        "%-7s %15s %30s %13s %11s %11s  %s"
        % (
            "engine",
            "dG kcal/mol",
            "ns/day: median [min - max]",
            "dynamics (s)",
            "energy (s)",
            "set-up (s)",
            "integrator",
        )
    )
    for key in ("off", "on"):
        if key in eng:
            e = eng[key]
            dg = (
                "%.2f +- %.2f" % (e["dg_kcal_mol"], e["ddg_kcal_mol"])
                if _is_number(e["dg_kcal_mol"]) and _is_number(e["ddg_kcal_mol"])
                else "n/a"
            )
            speed = "%.1f [%.1f - %.1f]" % (
                e["ns_per_day_median"],
                e["ns_per_day_min"],
                e["ns_per_day_max"],
            )
            print(
                "%-7s %15s %30s %13.1f %11.1f %11.1f  %s"
                % (
                    key.upper(),
                    dg,
                    speed,
                    e["wall_dynamics_s"],
                    e["wall_energy_s"],
                    e["wall_setup_s"],
                    ", ".join(e["integrators"]),
                )
            )
    print("-" * 112)
    # ---- 哈密顿量一致性检查的结论 / the verdict of the Hamiltonian check ----
    verdict = data.get("hamiltonian_check_ok")
    if verdict is None:
        if data.get("on_refused"):
            why_zh, why_en = "ON 被拒绝", "ON was refused"
        elif data.get("on_failed"):
            why_zh, why_en = "ON 出错", "ON failed"
        else:
            why_zh, why_en = "没有请求 ON", "ON was not requested"
        cc.say(
            "哈密顿量一致性检查：没有结论（%s）。" % why_zh,
            "Hamiltonian check: no verdict (%s)." % why_en,
        )
    else:
        check = (
            data.get("hamiltonian_check_method") or data.get("on_method"),
            len(data.get("hamiltonian_check") or []),
        )
        cc.say(
            "哈密顿量一致性检查（%s 分裂，%d 个 lambda 状态，ON 对 OFF 的单点能量和力）：" % check
            + ("通过。" if verdict else "没有通过，ON 的自由能不可信。"),
            "Hamiltonian check (%s splitting, %d lambda states, single-point energy and forces of "
            "ON against OFF): "
            % check
            + ("passed." if verdict else "FAILED; the ON free energy is not to be trusted."),
        )
    for key in eng:
        if _is_number(eng[key].get("min_neighbour_overlap")):
            print(
                "  MBAR overlap of neighbouring windows (%s): smallest %.3f"
                % (key.upper(), eng[key]["min_neighbour_overlap"])
            )
        if eng[key].get("note"):
            print("  note (%s): %s" % (key.upper(), eng[key]["note"]))
    if "on" not in eng or "off" not in eng:
        return
    on = eng["on"]
    environment = data.get("environment") or {}
    cache_off = environment.get("cuda_cache_disabled")
    if cache_off is None:
        cache_off = os.environ.get("CUDA_CACHE_DISABLE") == "1"
    c = build_comparison(
        eng["off"],
        on,
        float(data.get("production_ps_actual") or 0.0),
        bool(cache_off),
        data.get("contexts"),
    )
    # demo2 的对照：只采用完整、不是 --quick、NPT 那一项干净的文件（plain_md_reference）。
    # The reference of demo2: only a file that is complete, not --quick and clean in its NPT run is
    # used (plain_md_reference).
    demo2_path = os.path.join(out_dir, "demo2_md_on_off.json")
    md, unreadable = None, None
    if os.path.isfile(demo2_path):
        try:
            with open(demo2_path, encoding="utf-8") as fh:
                md = json.load(fh)
        except (OSError, ValueError) as err:
            unreadable = "demo2_md_on_off.json cannot be read (%s)" % type(err).__name__
    if unreadable is None:
        reference, rejected = plain_md_reference(md, data["n_atoms"], simulate)
    else:
        reference, rejected = None, unreadable
    c["plain_md_npt_speedup_reference"] = reference
    if rejected is not None:
        c["plain_md_reference_rejected"] = rejected
    data["comparison"] = c

    # ---- 对比用了哪些窗口 / which windows the comparison used ----
    n_excluded = len(c["windows_excluded"])
    counts = (c["n_windows_used"] + n_excluded, c["n_windows_used"], n_excluded)
    listed = "; ".join(
        "window %d (%s)" % (entry["index"] + 1, entry["reason"])
        for entry in c["windows_excluded"][:6]
    )
    cc.say(
        "对比只用两路都干净（没有受干扰）、数值有限的窗口：%d 个窗口里用了 %d 个，排除 %d 个%s。"
        % (counts + ("（%s）" % listed if listed else "",)),
        "the comparison uses only windows that are clean (not disturbed) and finite in both arms: "
        "of %d windows %d are used and %d excluded%s."
        % (counts + (" (%s)" % listed if listed else "",)),
    )
    if c["n_windows_quiet_check_unavailable"]:
        cc.say(
            "用到的窗口里有 %d 个无法判断是否受干扰（nvidia-smi 没有回答）；它们仍然计入对比。"
            % c["n_windows_quiet_check_unavailable"],
            "for %d of the used windows it could not be told whether they were disturbed "
            "(nvidia-smi did not answer); they are part of the comparison all the same."
            % c["n_windows_quiet_check_unavailable"],
        )
    if c.get("void_reason"):
        cc.say(
            "没有一个窗口可用：速度的对比作废，下面不给加速比（%s）。" % c["void_reason"],
            "not one window is usable: the comparison of the speeds is void and no speedup is "
            "given below (%s)." % c["void_reason"],
        )
    else:
        # ---- 动力学、能量重算、合计 / dynamics, energy re-evaluation, total ----
        ratios = (
            _text(c["dynamics_speedup"]),
            len(c["dynamics_speedup_per_window"]),
            _text(c["dynamics_speedup_per_window_median"]),
            _text(c["dynamics_speedup_per_window_min"]),
            _text(c["dynamics_speedup_per_window_max"]),
            _text(c["energy_sweep_ratio_off_over_on"]),
            _text(c["total_speedup"]),
        )
        cc.say(
            "动力学：ON 是 OFF 的 %s 倍（%d 个窗口各自的比值：中位数 %s，最小 %s，最大 %s）；能量重算：%s 倍；"
            "合计（动力学 + 能量重算，不含启动）：%s 倍。" % ratios,
            "dynamics: ON is %sx OFF (the ratios of the %d windows: median %s, min %s, max %s); "
            "energy re-evaluation: %sx; total (dynamics + re-evaluation, set-up not included): %sx."
            % ratios,
        )
        # ---- 一次性开销和每个窗口自己的开销 / the one-off cost and the overhead of a window ----
        t = c["time_to_solution"]
        shared = t["contexts"] == "shared"
        parts_off, parts_on = t["one_off_parts_off"] or {}, t["one_off_parts_on"] or {}
        costs = (
            _text(t["one_off_s_off"], "%.1f"),
            _text(t["one_off_s_on"], "%.1f"),
            _text(parts_off.get("first_use_s")),
            _text(parts_on.get("first_use_s")),
            _text(parts_off.get("first_sweep_s")),
            _text(parts_on.get("first_sweep_s")),
            _text(t["per_window_overhead_s_off"], "%.1f"),
            _text(t["per_window_overhead_s_on"], "%.1f"),
        )
        if shared:
            paid_zh = "本次每一路只建一个 Context，这笔开销只付了一次"
            paid_en = "this run built one Context per arm and paid it once"
            own_zh = "换窗口 + 预热 + 一遍不计时的能量重算 + 热身"
            own_en = "state switch + warm-up + one untimed energy sweep + thermal warm-up"
        else:
            paid_zh = (
                "本次每个窗口新建一个 Context，这笔开销付了 %d 次，这里是平均值" % t["n_windows"]
            )
            paid_en = (
                "this run built a Context for every window and paid it %d times; the mean is shown"
                % t["n_windows"]
            )
            own_zh, own_en = "预热 + 热身", "warm-up + thermal warm-up"
        cc.say(
            "一个 Context 的一次性开销（建 Context + 第一次使用 + 第一遍能量重算）：OFF %s s，ON %s s；其中第一次"
            "使用（first use，插件推迟的设备端准备在这里做）OFF %s s、ON %s s，第一遍能量重算 OFF %s s、ON %s s。"
            "%s。每个窗口自己的开销（%s）：OFF %s s，ON %s s。"
            % (costs[:6] + (paid_zh, own_zh) + costs[6:]),
            "one-off cost of a Context (Context + first use + first energy sweep): %s s for OFF, "
            "%s s for ON; of this the first use (with the plugin's deferred device set-up) takes "
            "%s s for OFF and %s s for ON, the first energy sweep %s s for OFF and %s s for ON; %s. "
            "Overhead a window pays itself (%s): %s s for OFF, %s s for ON."
            % (costs[:6] + (paid_en, own_en) + costs[6:]),
        )
        # ---- 到拿到结果的时间 / time to solution ----
        measured = t["measured"]
        if _is_number(measured["off_s"]) and _is_number(measured["on_s"]):
            numbers = (
                t["n_windows"],
                measured["off_s"],
                measured["on_s"],
                _text(measured["speedup"]),
            )
            cc.say(
                "到拿到结果的时间（实测，%d 个窗口：一次性开销 + 每个窗口自己的开销 + 动力学 + 能量重算）：OFF "
                "%.1f s，ON %.1f s，ON 是 OFF 的 %s 倍。不包括：搭建、原版 OpenMM 上的平衡、哈密顿量检查、等待 GPU "
                "空闲、作废的尝试、重建的 Context 和 MBAR。" % numbers,
                "time to solution (measured, %d windows: one-off cost + overhead of every window + "
                "dynamics + energy sweeps): %.1f s for OFF, %.1f s for ON; ON is %sx OFF. Not "
                "included: %s." % (numbers + (TIME_TO_SOLUTION_EXCLUDES,)),
            )
            # ---- 平衡点 / the break-even lengths ----
            conditions = c["setup_conditions"]
            if conditions["cuda_cache_disabled"]:
                cache_zh = "关着（CUDA_CACHE_DISABLE=1；打开缓存对启动时间的影响没有测过）"
                cache_en = (
                    "off (CUDA_CACHE_DISABLE=1; the effect of the cache on the set-up times is "
                    "not measured)"
                )
            else:
                cache_zh, cache_en = "开着", "on"
            reverse = t.get("reverse_crossover_ps_per_window") or {}
            texts = [
                _break_even_text(
                    mode,
                    t["break_even_reason"][mode],
                    t["break_even_ps_per_window"][mode],
                    reverse.get(mode),
                )
                for mode in ("shared", "per_window")
            ]
            length = float(data.get("production_ps_actual") or 0.0)
            cc.say(
                "平衡点（由本次实测的一次性开销、每窗口开销和每 ps 成本线性外推，不是测量值；%d 个窗口）。%s；"
                "%s。本次每个窗口实际采样 %g ps，用的是 --contexts %s；CUDA 的 JIT 磁盘缓存%s。"
                % (
                    t["n_windows"],
                    texts[0][0],
                    texts[1][0],
                    length,
                    conditions["contexts"],
                    cache_zh,
                ),
                "break-even (a linear extrapolation from the one-off cost, the overhead per window "
                "and the cost per ps this run measured, not a measurement; %d windows). %s; %s. "
                "This run sampled %g ps per window with --contexts %s; the JIT disk cache of CUDA "
                "is %s."
                % (
                    t["n_windows"],
                    texts[0][1],
                    texts[1][1],
                    length,
                    conditions["contexts"],
                    cache_en,
                ),
            )
        else:
            cc.say(
                "到拿到结果的时间没有算出来：%s。" % t.get("void_reason", "记录不全"),
                "the time to solution could not be computed: %s."
                % t.get("void_reason", "incomplete records"),
            )
        # ---- 两路的 GPU 状态 / the state of the GPU in the two arms ----
        if _is_number(c["clock_ratio_on_over_off"]):
            clocks = (
                c["clock_mhz_p50_median_off"],
                c["clock_mhz_p50_median_on"],
                c["clock_ratio_on_over_off"],
                _text(c["temperature_c_p50_median_off"], "%.1f"),
                _text(c["temperature_c_p50_median_on"], "%.1f"),
            )
            cc.say(
                "GPU 状态（计时循环期间，各窗口中位数的中位数；时钟没有锁定）：图形时钟 OFF %.0f MHz、ON %.0f MHz"
                "（ON/OFF = %.3f）；温度 OFF %s °C、ON %s °C。" % clocks,
                "state of the GPU (during the timed loops, median over the windows of their medians; "
                "the clocks are not locked): graphics clock %.0f MHz for OFF and %.0f MHz for ON "
                "(ON/OFF = %.3f); temperature %s deg C for OFF and %s deg C for ON." % clocks,
            )
    if "dg_difference_kcal_mol" in c:
        sigma = c["dg_combined_sigma_kcal_mol"]
        numbers = (
            c["dg_difference_kcal_mol"],
            sigma,
            abs(c["dg_difference_kcal_mol"]) / max(sigma, 1e-12),
        )
        cc.say(
            "自由能：dG(ON) - dG(OFF) = %+.2f kcal/mol，合并统计误差 %.2f（%.1f 倍 sigma；误差来自去相关后的样本）。"
            "两条路径采样的是同一个哈密顿量，差别应在约 2 sigma 内；每窗口只有几十 ps 时，误差本身也估不准，"
            "读这个倍数时要考虑到这一点。加大 --prod-ps 后应收敛到一起。" % numbers,
            "free energy: dG(ON) - dG(OFF) = %+.2f kcal/mol, combined statistical error %.2f (%.1f "
            "sigma; errors from decorrelated samples). Both arms sample the same Hamiltonian, so the "
            "difference should be within about 2 sigma; with only tens of ps per window the error "
            "itself is poorly estimated, so read the number of sigma with that in mind. With a "
            "larger --prod-ps the two should converge." % numbers,
        )
    if data.get("hamiltonian_check_ok") is False:
        cc.say(
            "再次提醒：哈密顿量一致性检查没有通过，上面 ON 的自由能不可信。",
            "reminder: the Hamiltonian check did not pass; the ON free energy above is not to be "
            "trusted.",
        )
    if simulate:
        cc.say(
            "whole-step graph 重放次数在模拟器里恒为 0，没有意义。",
            "the whole-step graph replay count is always 0 in the simulator and means nothing.",
        )
    elif any(w["notes"].get("integrator") != "nv.LangevinMiddleIntegrator" for w in on["windows"]):
        cc.say(
            "ON 这条路径用的是原版积分器（nv 积分器解不了这个体系的约束），因此没有 whole-step graph 的计数。",
            "the ON arm ran with the stock integrator (the nv integrator cannot solve this System's "
            "constraints), so there is no whole-step graph count.",
        )
    else:
        n_replays = c["whole_step_graph_replays_on"]
        cc.say(
            "ON 路径 whole-step graph 重放次数：%d。按 v0.3.5 的源码，带截断表达式的力不进入整步 graph，预期为 0%s。"
            % (n_replays, "" if n_replays == 0 else "；这里不是 0，与源码的说法不符，请留意"),
            "whole-step graph replays in the ON arm: %d. According to the v0.3.5 source a force with "
            "a cutoff expression stays out of the whole-step graph, so 0 is expected%s."
            % (
                n_replays,
                ""
                if n_replays == 0
                else "; it is not 0 here, which disagrees with the source: worth a look",
            ),
        )
    # ---- demo2 的普通 MD 对照 / the plain-MD reference of demo2 ----
    if reference is None:
        cc.say(
            "没有采用 demo2 的普通 MD 加速比作对照：%s。" % rejected,
            "the plain-MD speedup of demo2 is not quoted for comparison: %s." % rejected,
        )
    elif _is_number(c["dynamics_speedup"]):
        less = c["dynamics_speedup"] < reference["speedup"]
        numbers = (
            reference["system"],
            reference["n_atoms"],
            reference["speedup"],
            c["dynamics_speedup"],
        )
        cc.say(
            "对照：demo2 中大小相近的普通 MD（%s，%d 原子，NPT，测量干净）加速比为 %.2f 倍；本 FEP 的动力学加速比为 "
            "%.2f 倍。本次实测中 FEP 的加速比%s普通 MD。"
            % (numbers + ("低于" if less else "不低于",)),
            "for comparison: plain MD of similar size in demo2 (%s, %d atoms, NPT, a clean "
            "measurement) has a speedup of %.2fx; the dynamics of this FEP has a speedup of %.2fx. "
            "In this run the speedup of FEP is %s that of plain MD."
            % (numbers + ("less than" if less else "no less than",)),
        )
    else:
        numbers = (reference["system"], reference["n_atoms"], reference["speedup"])
        cc.say(
            "对照：demo2 中大小相近的普通 MD（%s，%d 原子，NPT，测量干净）加速比为 %.2f 倍；本次 FEP 没有可用的"
            "动力学加速比。" % numbers,
            "for comparison: plain MD of similar size in demo2 (%s, %d atoms, NPT, a clean "
            "measurement) has a speedup of %.2fx; this FEP run has no usable dynamics speedup."
            % numbers,
        )
    if simulate:
        cc.say(
            "这是模拟运行：以上速度比没有意义；自由能的一致性只说明融合表达式与原体系等价。",
            "this was a simulated run: the speed ratios mean nothing; agreement of the free energies "
            "only shows that the fused expression is equivalent to the original System.",
        )
    else:
        length = float(data.get("production_ps_actual") or 0.0)
        cc.say(
            "说明：这是一条边的 %s 一支、每窗口实际采样 %g ps 的短计算，dG 没有收敛到发表水平；它用来比较 ON 与 "
            "OFF，单独这一支的 dG 不是可以和实验比较的量。" % (leg, length),
            "note: the %s leg of one edge with %g ps simulated per window; dG is not converged to "
            "publication level. It compares ON with OFF, and the dG of a single leg is not a "
            "quantity to compare with experiment." % (leg, length),
        )


def report_binding(binding: Mapping[str, Any], simulate: bool) -> None:
    """打印结合自由能的汇总：两路各自的 ddG_bind、它们的差、各自和实验值的差、两支合计的墙钟时间。
    Print the binding summary: ddG_bind of each arm, their difference, each against experiment,
    and the wall time over both legs.

    binding   binding_summary 的返回值。 / what binding_summary returned.
    simulate  是不是模拟运行；是的话说明时间的比没有意义。
              whether this is a simulated run; if so the output says that the time ratio means
              nothing.

    只打印，不修改 binding。最后明说这个数该怎么读：一条边、短窗口，是 ON 对 OFF 的比较和对实验值的合理性检查，
    不是收敛的预测。
    Prints only and leaves `binding` as it is. The last line says plainly how to read the number:
    one edge with short windows, a comparison of ON with OFF and a plausibility check against
    experiment, not a converged prediction."""
    edge, experiment = binding["edge"], binding["experiment"]
    engines, c = binding["engines"], binding["comparison"]
    names = (edge["target"], edge["ligand_a"]["name"], edge["ligand_b"]["name"])
    print("=" * 112)
    cc.say(
        "相对结合自由能（%s：%s -> %s）：ddG_bind = dG(蛋白-配体一支) - dG(溶剂一支)，单位 kcal/mol，误差是两支的"
        "统计误差按平方和开根号合成。" % names,
        "relative binding free energy (%s: %s -> %s): ddG_bind = dG(complex leg) - dG(solvent "
        "leg) in kcal/mol; the error combines the statistical errors of the two legs in "
        "quadrature." % names,
    )
    print("%-7s %22s %22s %22s" % ("engine", "dG complex", "dG solvent", "ddG_bind = cplx - solv"))
    for key in ("off", "on"):
        if key in engines:
            b = engines[key]
            print(
                "%-7s %22s %22s %22s"
                % (
                    key.upper(),
                    "%+.2f +- %.2f" % (b["dg_complex_kcal_mol"], b["dg_complex_sigma"]),
                    "%+.2f +- %.2f" % (b["dg_solvent_kcal_mol"], b["dg_solvent_sigma"]),
                    "%+.2f +- %.2f" % (b["ddg_bind_kcal_mol"], b["ddg_bind_sigma"]),
                )
            )
    print("-" * 112)
    values = (
        experiment["ddg_bind_kcal_mol"],
        edge["ligand_a"]["name"],
        edge["ligand_a"]["exp_dg_kcal_mol"],
        edge["ligand_b"]["name"],
        edge["ligand_b"]["exp_dg_kcal_mol"],
    )
    cc.say(
        "实验值：ddG_bind = %+.2f kcal/mol（%s %.2f，%s %.2f；出处：%s）。"
        % (values + (experiment["source"],)),
        "experiment: ddG_bind = %+.2f kcal/mol (%s %.2f, %s %.2f; source: %s)."
        % (values + (experiment["source"],)),
    )
    if _is_number(c["on_minus_off_kcal_mol"]):
        numbers = (
            c["on_minus_off_kcal_mol"],
            c["on_minus_off_combined_sigma_kcal_mol"],
            _text(c["on_minus_off_sigma"], "%+.1f"),
        )
        cc.say(
            "ON 对 OFF：ddG_bind(ON) - ddG_bind(OFF) = %+.2f kcal/mol，这个差的统计误差 %.2f，即 %s 倍 sigma。"
            "两路采样的是同一个哈密顿量，差别应在约 2 sigma 内。" % numbers,
            "ON against OFF: ddG_bind(ON) - ddG_bind(OFF) = %+.2f kcal/mol with a statistical error "
            "of %.2f, i.e. %s sigma. Both arms sample the same Hamiltonian, so the difference "
            "should be within about 2 sigma." % numbers,
        )
    for key in ("off", "on"):
        difference = c["%s_minus_experiment_kcal_mol" % key]
        if _is_number(difference):
            numbers = (
                key.upper(),
                difference,
                _text(c["%s_minus_experiment_sigma" % key], "%+.1f"),
            )
            cc.say(
                "%s 对实验：计算值减实验值 = %+.2f kcal/mol（计算值自己的统计误差的 %s 倍；实验值的误差这里"
                "没有）。" % numbers,
                "%s against experiment: computed minus experimental = %+.2f kcal/mol (%s times the "
                "statistical error of the computed value; the error of the experimental value is "
                "not known here)." % numbers,
            )
    if _is_number(c["wall_s_off"]) or _is_number(c["wall_s_on"]):
        numbers = (
            _text(c["wall_s_off"], "%.0f"),
            _text(c["wall_s_on"], "%.0f"),
            _text(c["time_to_solution_speedup"]),
        )
        cc.say(
            "两支采样这一步的墙钟时间合计（全部窗口）：OFF %s s，ON %s s；只用两路都干净的窗口算，到拿到结果的"
            "时间之比 OFF / ON = %s。" % numbers,
            "wall time of the sampling step over both legs (every window): %s s for OFF, %s s for "
            "ON; from the windows clean in both arms alone, the time to solution gives "
            "OFF / ON = %s." % numbers,
        )
    if binding.get("legs_differ_in"):
        cc.say(
            "注意：两支的设置不完全相同（%s）；它们多半来自两次不同的运行。"
            % ", ".join(binding["legs_differ_in"]),
            "note: the two legs do not have the same settings (%s); they most likely come from "
            "two different runs." % ", ".join(binding["legs_differ_in"]),
        )
    if simulate:
        cc.say(
            "这是模拟运行：时间的比没有意义。",
            "this was a simulated run: the ratio of the times means nothing.",
        )
    lengths = sorted(
        {
            entry["production_ps_actual"]
            for entry in (binding.get("windows") or {}).values()
            if _is_number(entry.get("production_ps_actual"))
        }
    )
    length_text = " / ".join("%g" % value for value in lengths) or "n/a"
    cc.say(
        "怎么读这个数：这是一条边、每个窗口只采样 %s ps 的短计算。它是 ON 对 OFF 的比较，以及对实验值的合理性"
        "检查，不是收敛的预测；窗口这么短时，统计误差本身也估不准。" % length_text,
        "how to read this number: one edge, with only %s ps sampled per window. It is a comparison "
        "of ON with OFF and a plausibility check against experiment, not a converged prediction; "
        "with windows this short the statistical error itself is poorly estimated." % length_text,
    )


# 直接运行时把 main 的返回值作为进程的退出状态（见 EXIT_COMPLETE / EXIT_RECORDED_PROBLEM）。
# Run directly, the return value of main becomes the exit status of the process (see
# EXIT_COMPLETE / EXIT_RECORDED_PROBLEM).
if __name__ == "__main__":
    sys.exit(main())
