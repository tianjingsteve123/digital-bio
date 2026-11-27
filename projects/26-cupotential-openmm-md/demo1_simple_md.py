#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
demo1_simple_md.py -- 一段简单的 MD，跑在真实的药物研发体系上：cuPotential 怎么用，一眼看懂
                      A simple MD run on a real drug-discovery system: how cuPotential is used,
                      at a glance
=========================================================================================

[中文]
目的
    用一个最小的例子回答两个问题：(a) 把一段普通的 OpenMM 脚本换成 cuPotential，要改哪几行；
    (b) 换完以后，模拟的还是不是同一个物理。同一个体系、同一个起点，OFF（原版 OpenMM，本项目
    的环境里是 8.4.0）和 ON（NVIDIA cuPotential 的 OpenMM 插件 nv_openmm_plugin v0.3.5）各跑
    一条轨迹，比较温度、密度和势能。本脚本也打印 ns/day，但它不是速度的基准测试（见下面
    "这里的 ns/day"）；严格的速度对比是 demo2 的任务。

体系
    默认是 TIP3P 水里的 TYK2 激酶（--system tyk2）：JACS / FEP+ 基准集（Wang et al., JACS
    2015）的八个蛋白之一，立方盒子，带 Na/Cl 离子，48,940 个原子（一次运行的确切数目是 JSON 里
    的 n_atoms）。已溶剂化的结构随项目放在 data/jacs_set/tyk2/ 里，由
    cupo_targets.build_system() 读入并套上 Amber14 + TIP3P；数据的来源和许可证见
    data/PROVENANCE.md。
    默认体系建不出来时（例如 data/ 没有随项目一起拷过来），脚本打印一行说明，退回原来的默认
    体系：一个苯分子 + TIP3P 水，立方盒子边长 3.2 nm，约 3.2 千个原子。苯用 OpenFF 2.2.1 的
    参数和 AM1-BCC 电荷；AM1-BCC 算不出来时退回 Gasteiger 电荷，实际用的方法写在 JSON 的
    "system" 里。没装 openff-toolkit / openmmforcefields 时再退一步，用同样边长的纯水盒子。
    --system auto 直接选这个小体系。在命令行上明确指定的体系建不出来时不会退回：异常直接抛出。
    demo3 的 FEP 默认算的也是 TYK2，但那是另一个 System（data/tyk2_rbfe/：TYK2 加一个杂化
    配体，菱形十二面体盒子，氢质量 3 amu），和这里不是同一个体系。

两条路径共用的设置（数值是 cupo_common 里的常量）
    PME，截断 0.9 nm，Ewald 容差 5e-4；氢键约束，刚性水，氢质量 1.5 amu；LangevinMiddle
    积分器，步长 4 fs，300 K，摩擦 1/ps，约束容差 1e-5；NPT 时 1 bar、每 25 步尝试一次体积
    移动；每 100 步去一次质心运动；CUDA 平台，mixed 精度（--precision 可改）；同一个随机数
    种子（--seed）。

流程
  1. 建体系：cupo_targets.build_system()（JACS 集的蛋白和 water_100k 读 data/ 里的文件，其余
     的规格原样交给 cc.build_named()）
  2. 共同起点：cc.prepare_start() 在原版 OpenMM 上做能量最小化，再用 2 fs 步长预平衡
     --equil-ps（默认 20 ps）。两条路径都从这一个状态（坐标、速度、盒子）出发
  3. 先 OFF 后 ON，各跑 --ps（默认 200 ps）的 NPT（--ensemble nvt 改成 NVT）。每条路径开跑前
     先等 GPU 空下来，跑完并释放 Context 之后再检查一次；每 --report-ps（默认 1 ps）记录一次
     温度、势能、体积、密度，并在计时之外取一次坐标（给演示网页的帧文件用）
  4. 汇总：每条路径后一半轨迹的平均值和两种标准误（朴素的、块平均的），两条路径之差相当于
     合并的块标准误的多少倍，各记录间隔速度的 p05 / p50 / p95，GPU 状态；写进 JSON 并打印成表
  5. 出图：两条路径的温度、密度随时间的变化及其分布（plot_on_off.plot_validation）

换成 cuPotential 只需要改三处（create_simulation() 里标着 (1)(2)(3) 的地方）：
  (1) openmm.NonbondedForce           -> nv.NonbondedForce(原来的力)
  (2) openmm.LangevinMiddleIntegrator -> nv.LangevinMiddleIntegrator（并删掉 CMMotionRemover）
  (3) openmm.MonteCarloBarostat       -> nv.MonteCarloBarostat（仅 NPT）

"同一个物理"指什么，这里的数字能说明什么、不能说明什么
    两条路径的温度、密度、势能的平均值应在统计误差内一致。两条路径的随机数序列不同，所以
    逐帧并不相同，也不该相同。
    误差怎么算：只用后一半的记录（前一半留给体系适应这条路径自己的积分器和 4 fs 步长）。
    sem_naive 把相邻样本当作互不相关，通常偏小；保留它只是为了和旧的结果文件对照。sem_block
    是块平均：把后一半切成 5 个等长的连续块，取 5 个块平均值的样本标准差除以 sqrt(5)。块比
    相关时间长时，它才是平均值的标准误。JSON 的 "comparison" 给出 ON 减 OFF 的差，以及这个差
    除以合并标准误（两条路径 sem_block 的平方和开方）得到的倍数（*_diff_sigma）。
    它能说明的：倍数的绝对值在 2 左右以内，表示在这段轨迹的长度上分辨不出两条路径的差别。
    它不能说明的：(a) 它不证明两条路径相同，比合并标准误小的差别在这里看不出来；(b) 5 个块
    估出的标准误本身约有三分之一的不确定度（n 个独立的高斯样本是 1/sqrt(2 (n - 1))，n = 5），
    所以这里的"2 倍"比长轨迹上的"2 sigma"弱；(c) 没有检查块是否确实比相关时间长（默认
    设置下一个块是 20 ps）；(d) 每条路径只有一条轨迹。默认的 200 ps 是合理性检查，不是收敛的
    统计量。

这里的 ns/day
    计时的单位是一个记录间隔：一次 step() 调用加一次观测量读取，所以总量的键名叫
    ns_per_day_including_reporting。每个间隔的耗时都留在 JSON 里（interval_ms_per_step），并
    给出各间隔速度的 p05 / p50 / p95。默认设置下每条路径有 200 个间隔，这三个数是真正的
    百分位数；间隔不到 21 个时（例如 --quick 的 10 个），p05 / p95 是在最极端的两个值之间插值
    出来的，实际上就是最小值和最大值（间隔数是 n_intervals）。
    本脚本每个记录间隔调用一次 step()，而插件的整步 CUDA graph 只在一次 step(n) 调用内有效
    （上游出处见 run_production() 里的注释），所以它不能从一个记录间隔带到下一个。demo2 用长的、
    不间断的 step() 块计时；本脚本的 ns/day 不要和 demo2 的数字放在一起比。
    每条路径只跑一次，顺序固定（先 OFF 后 ON）：百分位数描述的是一次运行内部的离散度，不是
    多次运行之间的。所以打印出来和写进 JSON 的 ON/OFF 速度比都带着一句说明：每条路径只跑
    一次，速度的对比请看 demo2。

GPU 上有别的任务时
    另一个任务在用 GPU 时测到的速度没有意义（两个任务分用同一块 GPU，各自分到多少随时在变）。
    所以每条路径开跑前先等 GPU 空下来，最多等
    --wait-quiet-s（默认 900 s）；整个进程的等待合计不超过 --max-total-wait-s（默认
    1800 s），预算用完之后只检查、不再等。等不到就照跑。跑完并释放 Context 之后再检查一次。
    两次检查合成 results[路径].disturbed（cc.disturbed_verdict）：任何一次看到别的任务就是
    true；两次都安静是 false；哪一次都没有看到别的任务、但至少有一次查不了（nvidia-smi 没有
    回答），是 null，表示无法判断。只要有一次查不了，quiet_check_unavailable 就是 true。
    "别的任务" = 本进程没有 Context 时 GPU 利用率仍超过 15 %（cc.gpu_foreign_load）。
    运行过程中不检查：本进程自己在算的时候，分不出负载是谁的；这段时间里唯一的线索是各记录
    间隔的耗时序列（interval_ms_per_step）。这里对受干扰的路径只做标记，不重测；demo2 会重测。

出错时的行为和退出码
    每条路径结束（成功或失败）都重写一次 JSON：ON 出错时 OFF 的结果仍在，原因记在 "errors"
    里。退出码：
      0     要求的路径都跑完了。
      3     运行走到了结尾，但记下了一个错误或一次拒绝（ON 意外出错，插件的预检查拒绝了这个
            体系，或者两条路径的对比算不出来）。磁盘上的结果已经是最终结果，启动脚本不应该
            重跑。
      其他  崩溃。OFF 出错时异常直接抛出（没有基线，就没有可比的东西），退出码是 1。
    观测量不再是有限的数（轨迹发散）也算这条路径出错：它立刻停下，不进统计量，也不进两条路径
    的对比。作图失败、帧文件写不出来，都不改变退出码。

[English]
Purpose
    A minimal example that answers two questions: (a) which lines of an ordinary OpenMM script
    change when it is moved to cuPotential, and (b) whether it still simulates the same physics
    afterwards. One system and one starting point; OFF (stock OpenMM, 8.4.0 in this project's
    environment) and ON (nv_openmm_plugin v0.3.5, the OpenMM plugin of NVIDIA cuPotential) run
    one trajectory each, and temperature, density and potential energy are compared. The script
    prints ns/day as well, but it is not a speed benchmark (see "ns/day in this demo" below);
    the rigorous speed comparison is the job of demo2.

System
    By default the TYK2 kinase in TIP3P water (--system tyk2): one of the eight proteins of the
    JACS / FEP+ benchmark set (Wang et al., JACS 2015), a cubic box with Na/Cl ions, 48,940 atoms
    (the exact count of a run is n_atoms in the JSON). The solvated structure ships with the
    project under data/jacs_set/tyk2/; cupo_targets.build_system() reads it and applies Amber14 +
    TIP3P. Source and licence of the data are in data/PROVENANCE.md.
    When the default system cannot be built (data/ was not copied along with the project, for
    instance), the script says so in one line and falls back to the former default: one benzene
    molecule in TIP3P water, a cubic box of 3.2 nm, about 3.2 thousand atoms. Benzene has OpenFF
    2.2.1 parameters and AM1-BCC charges; when AM1-BCC fails, Gasteiger charges are used instead,
    and the method that was used is part of "system" in the JSON. Without openff-toolkit /
    openmmforcefields the demo falls back once more, to a pure water box of the same edge.
    --system auto selects this small system directly. A system named on the command line is
    never replaced: when it cannot be built, the exception propagates.
    The FEP of demo3 is computed on TYK2 by default as well, but on another System
    (data/tyk2_rbfe/: TYK2 with a hybrid ligand, a rhombic dodecahedron, hydrogen mass 3 amu): it
    is not the System used here.

Settings shared by both arms (the values are constants of cupo_common)
    PME with a 0.9 nm cutoff and an Ewald tolerance of 5e-4; H-bond constraints, rigid water,
    hydrogen mass 1.5 amu; LangevinMiddle integrator with a 4 fs step at 300 K, friction 1/ps,
    constraint tolerance 1e-5; under NPT 1 bar and one volume move attempted every 25 steps;
    centre-of-mass motion removed every 100 steps; the CUDA platform in mixed precision
    (--precision changes it); one random seed (--seed).

Steps
  1. build the system: cupo_targets.build_system() (the proteins of the JACS set and water_100k
     are read from the files under data/; every other spec is passed on to cc.build_named())
  2. the common start: cc.prepare_start() minimises on stock OpenMM and then equilibrates for
     --equil-ps (20 ps by default) with a 2 fs step. Both arms start from this one state
     (positions, velocities, box)
  3. OFF first, then ON: --ps (200 ps by default) of NPT each (--ensemble nvt selects NVT).
     Before it starts, each arm waits for a quiet GPU, and the GPU is checked again once the arm
     has finished and released its Context; every --report-ps (1 ps by default) temperature,
     potential energy, volume and density are recorded and, outside the timed section, the
     positions are read once (for the frame file of the demo page)
  4. summary: for each arm the mean over its second half with two standard errors (naive and
     block-averaged), the difference between the arms in units of the combined block standard
     error, p05 / p50 / p95 of the speed of the report intervals and the state of the GPU; all
     of it goes into the JSON and is printed as a table
  5. the figure: temperature and density of both arms over time, with their distributions
     (plot_on_off.plot_validation)

Moving to cuPotential takes three changes (marked (1)(2)(3) in create_simulation()):
  (1) openmm.NonbondedForce           -> nv.NonbondedForce(the original force)
  (2) openmm.LangevinMiddleIntegrator -> nv.LangevinMiddleIntegrator (and drop CMMotionRemover)
  (3) openmm.MonteCarloBarostat       -> nv.MonteCarloBarostat (NPT only)

What "the same physics" means, and what the numbers here do and do not show
    The mean temperature, density and potential energy of the two arms should agree within
    statistical error. The arms draw different random numbers, so they do not match frame by
    frame and are not meant to.
    How the error is computed: from the records of the second half only (the first half is left
    for the system to adapt to this arm's own integrator and its 4 fs step). sem_naive treats
    successive samples as uncorrelated and is usually too small; it is kept only so that older
    result files can be compared. sem_block is a block average: the second half is cut into 5
    contiguous blocks of equal length, and the sample standard deviation of the 5 block means is
    divided by sqrt(5). It is the standard error of the mean only when a block is long compared
    with the correlation time. "comparison" in the JSON holds the difference ON minus OFF and
    that difference divided by the combined standard error (the root of the sum of the squares of
    the two arms' sem_block): the *_diff_sigma keys.
    What it shows: a ratio of about 2 or less in absolute value means that the two arms cannot be
    told apart at this run length.
    What it does not show: (a) it does not prove the arms equal; a difference smaller than the
    combined standard error is invisible here; (b) a standard error estimated from 5 blocks is
    itself uncertain by about a third (1/sqrt(2 (n - 1)) for n independent Gaussian samples,
    n = 5), so "2" here is weaker evidence than "2 sigma" from a long trajectory; (c) nothing
    checks that a block really is longer than the correlation time (with the defaults a block is
    20 ps); (d) there is one trajectory per arm. The default 200 ps are a sanity check, not
    converged statistics.

ns/day in this demo
    The unit of timing is one report interval: one step() call plus one read-out of the
    observables, hence the key name ns_per_day_including_reporting of the total. The time of
    every interval is kept in the JSON (interval_ms_per_step), together with p05 / p50 / p95 of
    the interval speeds. With the defaults an arm has 200 intervals and the three numbers are
    real percentiles; with fewer than 21 intervals (the 10 of --quick, for instance) p05 / p95
    are interpolated between the two most extreme values and are in effect the minimum and the
    maximum (n_intervals is the number of intervals).
    This demo calls step() once per report interval, and a whole-step CUDA graph of the plugin
    lives for one step(n) call (the upstream source is cited in the comment inside
    run_production()), so it cannot be carried from one report interval to the next. demo2 times
    long uninterrupted step() blocks; the ns/day of this demo is not to be set beside demo2's.
    Each arm runs once, in a fixed order (OFF, then ON): the percentiles describe the spread
    inside one run, not between runs. That is why the ON/OFF speed ratio carries a note wherever
    it is printed or stored: one run per arm; demo2 is the benchmark.

When something else is using the GPU
    A speed measured while another job uses the GPU means nothing (the two jobs share one
    device, and the share of each changes from moment to moment). Before it starts, each arm
    therefore waits for the GPU to become quiet, for at
    most --wait-quiet-s (900 s by default); all waits of the process together are limited to
    --max-total-wait-s (1800 s by default), and once that budget is used up the GPU is checked
    but no longer waited for. If the GPU does not become quiet, the arm runs anyway. The GPU is
    checked again once the arm has finished and released its Context. The two checks give
    results[arm].disturbed (cc.disturbed_verdict): true when either saw another job; false when
    both found the GPU quiet; null, i.e. undecidable, when neither saw another job but at least
    one of them could not be made (nvidia-smi did not answer). quiet_check_unavailable is true
    whenever one of the checks could not be made.
    "Another job" = a GPU utilisation above 15 % while this process holds no Context
    (cc.gpu_foreign_load). Nothing is checked during the run: while this process computes itself,
    a load cannot be attributed; the only evidence from that time is the series of interval times
    (interval_ms_per_step). A disturbed arm is flagged here and not repeated; demo2 repeats it.

Behaviour on failure, and the exit status
    The JSON is rewritten when an arm ends, successfully or not: when ON fails, the OFF result
    survives and the reason is recorded under "errors". Exit status:
      0      every requested arm finished.
      3      the run reached its end but recorded an error or a refusal (ON failed unexpectedly,
             the plugin's pre-check refused the System, or the comparison of the two arms could
             not be computed). The results on disk are final: a launcher must not repeat the run.
      other  a crash. An error in OFF propagates (without the baseline there is nothing to
             compare) and gives exit status 1.
    Observables that are no longer finite (a diverged trajectory) count as an error of that arm
    as well: it stops at once and reaches neither the statistics nor the comparison of the arms.
    A failing figure and a frame file that cannot be written do not change the exit status.

数据流 / data flow

    build_requested_system()     --system (default: TYK2 in TIP3P water, from data/jacs_set/)
      cupo_targets.build_system()                                  -> openmm.System
         |
    cc.prepare_start()           stock OpenMM: minimise + equilibrate (2 fs) -> ONE StartState
         |
         +--------------------------------------+
         |                                      |
    run_arm("off")                         run_arm("on")               OFF runs first, then ON
      cc.wait_for_quiet_gpu()                cc.wait_for_quiet_gpu()   quiet check BEFORE the arm
      create_simulation("off")               create_simulation("on")
        openmm.NonbondedForce                  (1) nv.NonbondedForce(original force)
        openmm.LangevinMiddleIntegrator        (2) nv.LangevinMiddleIntegrator
        + openmm.CMMotionRemover(100)              (removes COM motion itself, every 100 steps)
        openmm.MonteCarloBarostat              (3) nv.MonteCarloBarostat   (NPT only)
      run_production()                       run_production()          timed: step(n) + read-out
        demo1_off.csv                          demo1_on.csv, demo1_final_on.pdb
      Sim.close()                            Sim.close()               the Context is released
      cc.gpu_quiet_state()                   cc.gpu_quiet_state()      quiet check AFTER the arm
         |                                      |                      -> results[arm].disturbed
         +------------------+-------------------+
                            |
          demo1_simple_md.json            rewritten after each arm; "comparison" once both exist
          demo1_frames.json               rewritten after each arm: frames for the demo page
                            |
          print_summary()                 the ON/OFF table and the differences on the terminal
                            |
          plot_on_off.plot_validation()   -> demo1_simple_md.png

运行 / run
    WSL 终端；in_env.sh 负责找到并激活 conda 环境 cupotential。
    A WSL terminal; in_env.sh finds and activates the conda environment cupotential.
        bash in_env.sh python demo1_simple_md.py                      # 默认设置：TYK2
                                                                      # the defaults: TYK2
        bash in_env.sh python demo1_simple_md.py --system mcl1        # JACS 集的另一个蛋白
                                                                      # another protein of the set
        bash in_env.sh python demo1_simple_md.py --system auto        # 原来的小体系：苯 + 水
                                                                      # the former small system:
                                                                      # benzene in water
        bash in_env.sh python demo1_simple_md.py --system water:4.0   # 4 nm 纯水盒子 / pure water
        bash in_env.sh python demo1_simple_md.py --engine off         # 只跑基线 / baseline only
        bash in_env.sh python demo1_simple_md.py --quick              # 4 ps，只检查流程
                                                                      # 4 ps, control flow only
        bash in_env.sh python demo1_simple_md.py --simulate --quick   # 没有 NVIDIA GPU 时
                                                                      # without an NVIDIA GPU
    Windows PowerShell:
        wsl.exe --cd <本目录 / this directory> -- bash in_env.sh python demo1_simple_md.py
    Cursor:
        任务 / task (Terminal > Run Task..., .vscode/tasks.json):
            "cuPotential: demo1 (simple MD, ON vs OFF)"
        调试配置，仅 Cursor 连到 WSL 时可用 / launch configuration, only with Cursor attached to
        WSL (Run and Debug, .vscode/launch.json):
            "cuPotential: demo1_simple_md.py (MD, ON vs OFF, real GPU)"
    全部选项 / every option:
        bash in_env.sh python demo1_simple_md.py --help

用时 / duration
    这里不引用具体的秒数：每次运行都把自己的用时写进 JSON。共同起点是 start.prepare_seconds；
    每条路径是 results[路径] 里的 context_seconds（create_simulation() 用的时间）、
    first_use_seconds（第一步）、warmup_seconds（其余的预热）和 wall_seconds（成品模拟里计时
    的部分之和）。没有记录的：建体系（读 PDB、套力场；苯体系还要算 AM1-BCC 电荷），每个记录
    间隔里计时之外的部分（写 CSV、取坐标），以及每条路径跑完后给帧文件编码的时间。另外，GPU 上
    有别的任务时，每条路径开跑前最多等 --wait-quiet-s 秒（整个进程合计不超过
    --max-total-wait-s 秒）；每条路径跑完后的那次检查要读几次 nvidia-smi。
    No number of seconds is quoted here: every run writes its own durations into the JSON. The
    common start is start.prepare_seconds; for each arm results[arm] holds context_seconds (the
    time create_simulation() took), first_use_seconds (the first step), warmup_seconds (the rest
    of the warm-up) and wall_seconds (the timed parts of production, summed). Not recorded:
    building the system (reading the PDB and applying the force field; AM1-BCC charges as well
    for the benzene system), the untimed part of every report interval (writing the CSV, reading
    the positions) and the time it takes to encode the frame file once an arm has finished. On
    top of that, with another job on the GPU each arm may wait up to --wait-quiet-s seconds
    before it starts (all waits of the process together at most --max-total-wait-s seconds), and
    the check after each arm takes a few readings of nvidia-smi.

输入 / input
    没有需要准备的输入文件：默认体系读随项目提供的 data/jacs_set/tyk2/solvated.pdb.gz。
    --system 可以换成 JACS 集的另一个蛋白（mcl1、thrombin、ptp1b、jnk1、p38、bace、cdk2）、
    water_100k、auto、benzene:EDGE、water:EDGE、dhfr 或 pdb:FILE（EDGE 是盒子边长，单位 nm）。
    前两类读 data/ 里的文件，dhfr 读 OpenMM 安装里自带的 PDB，pdb:FILE 读你给的已溶剂化的 PDB，
    其余的现场搭建。
    No input file has to be prepared: the default system is read from
    data/jacs_set/tyk2/solvated.pdb.gz, which ships with the project. --system takes another
    protein of the JACS set (mcl1, thrombin, ptp1b, jnk1, p38, bace, cdk2), water_100k, auto,
    benzene:EDGE, water:EDGE, dhfr or pdb:FILE instead (EDGE is the box edge in nm). The first
    two kinds are read from the files under data/, dhfr from the PDB that ships with the OpenMM
    installation and pdb:FILE from a solvated PDB of your own; the others are built on the spot.

输出 / output
    目录：默认是本文件旁边的 results/；--quick 时是 results_quick/，--simulate 时是
    results_simulated/；--out 可以另行指定。路径是绝对的，与从哪个目录启动无关。每条路径开跑前
    先删掉它上一次运行留下的同名 CSV / DCD / PDB；上一次运行的帧文件在第一条路径开跑前删掉。
    Directory: results/ next to this file by default; results_quick/ with --quick,
    results_simulated/ with --simulate; --out names another one. The paths are absolute,
    wherever the demo is launched from. Before an arm starts, the CSV / DCD / PDB that an earlier
    run of it left under the same names are removed; the frame file of an earlier run is removed
    before the first arm.
      demo1_off.csv, demo1_on.csv   每个记录间隔一行，列见 CSV_COLUMNS
                                    one row per report interval; the columns are CSV_COLUMNS
      demo1_simple_md.json          汇总，结构见下 / the summary, laid out as shown below
      demo1_frames.json             给演示网页的帧。带蛋白质的体系：非水、非离子的重原子，每条
                                    路径最多 60 帧；小体系：溶质原子和水的氧原子，最多 120 帧。
                                    结构见下
                                    frames for the live demo page. A system with a protein: the
                                    non-water, non-ion heavy atoms, at most 60 frames per arm; a
                                    small system: the solute atoms and the water oxygens, at most
                                    120 frames. Laid out as shown below
      demo1_final_on.pdb            ON 的最后一帧（--engine off 时是 demo1_final_off.pdb）
                                    the last frame of the ON arm (demo1_final_off.pdb with
                                    --engine off)
      demo1_on.dcd                  ON 的轨迹（仅 --trajectory）/ the ON trajectory (--trajectory
                                    only)
      demo1_simple_md.png           图；plot_on_off.plot_validation 同时写出同名的 .svg 和 .csv
                                    the figure; plot_on_off.plot_validation writes an .svg and a
                                    .csv of the same name next to it

demo1_simple_md.json 的结构 / layout of demo1_simple_md.json
    environment   cc.environment_report()：软件版本、GPU、驱动、命令行、代码指纹等；本脚本在
                  code 里补上 cupo_targets.py 的指纹
                  software versions, GPU, driver, command line, code fingerprints and more; this
                  script adds the fingerprint of cupo_targets.py under code
    system        体系的描述（苯体系的还写明电荷方法）
                  description of the system (that of the benzene system names the charge method
                  as well)
    n_atoms       原子数 / number of atoms
    ensemble      "npt" | "nvt"
    start         共同起点 / the common start: ensemble, equil_steps, prepare_seconds, box_nm,
                  potential_energy_kj_mol
    settings      run_settings() 的返回值：实际模拟的长度、决定这次运行的全部选项，以及
                  "reproduce"（能重复这次运行的一条命令）
                  the return value of run_settings(): the lengths actually simulated, every
                  option that defines the run, and "reproduce" (one command that repeats it)
    results       {"off": ARM, "on": ARM}，只含跑完的路径 / the arms that finished only
    comparison    compare_arms() 的返回值，两条路径都跑完才有：ON 减 OFF 的差
                  （temperature_diff_k、density_diff_g_ml、potential_diff_kj_mol），每个差除以
                  合并的块标准误（*_diff_sigma），以及带说明的 speed_ratio
                  the return value of compare_arms(), present once both arms have finished: the
                  differences ON minus OFF (temperature_diff_k, density_diff_g_ml,
                  potential_diff_kj_mol), each of them over the combined block standard error
                  (*_diff_sigma), and speed_ratio with its note
    comparison_error
                  只在 comparison 算不出来时出现：原因 / present only when the comparison could
                  not be computed: the reason
    errors        {路径: 原因}，只在有路径失败或被拒绝时出现
                  {arm: reason}, present only when an arm failed or was refused
    quiet_wait_budget_exhausted
                  true，只在发生时出现：某条路径开跑时 GPU 上还有别的任务，而等待的预算已经用完
                  true, present only when it happened: an arm started with another job on the
                  GPU and with the wait budget used up
  ARM（run_arm() 的返回值 / the return value of run_arm()）
    steps, wall_seconds, ns_per_day_including_reporting
                  步数；计时部分之和 (s)；由这两个数算出的 ns/day
                  steps; the timed parts summed (s); the ns/day that follows from the two
    interval_ms_per_step
                  每个记录间隔的耗时 (ms/步)，按时间顺序 / time of every report interval
                  (ms per step), in order
    ns_per_day_p50, ns_per_day_p05, ns_per_day_p95, n_intervals
                  各间隔速度的百分位数，和算它们用的间隔数
                  percentiles of the interval speeds, and the number of intervals behind them
    timed_window_unix
                  [开始, 结束]，Unix 秒：第一个间隔开始计时到最后一个间隔停表
                  [start, end] in Unix seconds: from the start of the first timed interval to
                  the end of the last
    context_seconds, first_use_seconds, warmup_seconds
                  create_simulation()、第一步、其余预热各用的秒数
                  seconds taken by create_simulation(), by the first step and by the rest of
                  the warm-up
    temperature_k, density_g_ml, potential_kj_mol
                  各是 {"mean", "sem_naive", "sem_block", "n_blocks", "block_samples"}，取自
                  后一半轨迹（mean_and_errors()）
                  {"mean", "sem_naive", "sem_block", "n_blocks", "block_samples"} each, over the
                  second half of the run (mean_and_errors())
    samples       后一半的记录条数 / number of records in the second half
    gpu           cc.GpuSampler.summary(window=timed_window_unix)
    host          cc.host_snapshot()，开跑前取：系统负载和 CPU 探针
                  cc.host_snapshot() taken before the arm: load average and the CPU canary
    gpu_quiet_check
                  {"before", "after"}：两次安静检查的原始结果 / the raw results of the two
                  quiet checks
    disturbed     true | false | null，见上面"GPU 上有别的任务时"
                  true | false | null, see "When something else is using the GPU" above
    quiet_check_unavailable
                  两次检查里是否有一次做不了 / whether one of the two checks could not be made
    csv           这条路径的 CSV 文件名 / file name of this arm's CSV

demo1_frames.json 的结构 / layout of demo1_frames.json
    保留哪些原子由体系决定（frame_selection()）：非水原子多于 200 个的体系（带蛋白质的）用
    schema 2，其余的用 schema 1。两种 schema 的坐标解码方式相同。
    Which atoms are kept depends on the system (frame_selection()): a system with more than 200
    non-water atoms (one with a protein) gets schema 2, every other one schema 1. The coordinates
    of both schemas are decoded in the same way.
    schema        1 | 2
    selection     schema 1: "solute atoms and water oxygens"
                  schema 2: "non-water, non-ion heavy atoms"
    atoms         {"element": [...], "solute": [...]}：保留下来的每个原子的元素符号，以及它是不是
                  溶质（schema 2 里全是 true）；顺序就是拓扑里的顺序。schema 2 另有四个等长的
                  列表，网页靠它们画蛋白质的飘带：
                  element symbol of every kept atom and whether it belongs to the solute (all
                  true in schema 2), in the order of the topology. Schema 2 adds four lists of
                  the same length, from which the page draws the ribbons of a protein:
                    "name"      原子名，例如 "CA" / atom name such as "CA"
                    "resname"   残基名，例如 "LEU" / residue name such as "LEU"
                    "resid"     残基编号（整数，取自输入文件；同一条链里相同的编号是同一个残基）
                                residue number (an integer taken from the input file; within a
                                chain the same number means the same residue)
                    "chain"     链的标识，例如 "A" / chain identifier such as "A"
    bonds_solute  [[i, j], ...]：保留下来的非水原子之间的键，下标指向上面的原子列表
                  the bonds among the kept non-water atoms; the indices point into the atom
                  list above
    arms          {"off": FR, "on": FR}，只含跑完的路径 / the arms that finished only
  FR（encode_frames() 的返回值 / the return value of encode_frames()）
    n_frames, n_atoms
                  schema 1 最多 120 帧，schema 2 最多 60 帧，在轨迹上均匀抽取
                  at most 120 frames in schema 1 and 60 in schema 2, evenly spaced over the
                  trajectory
    time_ps       每一帧的时间 (ps)，从预热结束算起，和 CSV 的 time_ps 是同一条时间轴
                  time of every frame (ps), counted from the end of the warm-up: the time axis of
                  the CSV
    box_nm        [[lx, ly, lz], ...]：每一帧的盒子边长 (nm) / box edges of every frame (nm)
    encoding      xyz 的编码方式的文字说明 / the encoding of xyz, in words
    xyz           base64 字符串：帧 x 原子 x 3 个 int16（小端）；坐标 = 值 / 32767 x 那一帧那个
                  方向的盒子边长，每个坐标都在盒子里。
                  schema 1：溶质的几何中心在盒子中心，每个原子各自折回盒子里。
                  schema 2：每个分子先沿着键接成完整的一个，各个分子再拼回成一个复合物，然后
                  整体平移，让全部保留原子的几何中心落在盒子中心（这样还有原子伸出盒子时，
                  整体再多移刚好够的那一点）；不对单个原子做折回，所以蛋白质不会被盒子的边界
                  切开（centre_whole_molecules()）。
                  a base64 string: frames x atoms x 3 int16 values (little-endian); coordinate =
                  value / 32767 x the box edge of that frame in that direction, and every
                  coordinate lies inside the box.
                  Schema 1: the geometric centre of the solute sits at the centre of the box and
                  every atom is wrapped into the box on its own.
                  Schema 2: every molecule is first made whole along its bonds, the molecules are
                  put back together into one complex, and everything is then moved as one body so
                  that the geometric centre of all kept atoms sits at the centre of the box (and
                  on by just as much as it takes when an atom would still stick out of the box);
                  no single atom is wrapped, so a face of the box never cuts through a protein
                  (centre_whole_molecules()).
"""

from __future__ import annotations

import argparse
import base64
import csv
import math
import os
import statistics
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit

# 导入 cupo_common 有副作用：它在导入时补上几个环境变量（cc.ensure_runtime_environment），其中
# CUDA_CACHE_DISABLE=1 关掉 NVIDIA 驱动的 JIT 磁盘缓存（~/.nv/ComputeCache）：本项目一律在关掉
# 这个缓存的条件下运行插件，请保持这个设置（python check_env.py 会报告它）。
# 这个变量必须在进程的第一个 CUDA Context 之前设好；本文件在导入阶段不创建 Context，所以按
# 常规顺序导入就够了。
# Importing cupo_common has a side effect: at import it fills in a few environment variables
# (cc.ensure_runtime_environment), of which CUDA_CACHE_DISABLE=1 switches the NVIDIA driver's JIT
# disk cache (~/.nv/ComputeCache) off: this project runs the plugin with that cache off
# throughout, so leave the variable set (python check_env.py reports it).
# The variable has to be set before the first CUDA Context of the process; this file creates no
# Context while it is being imported, so the conventional import order is enough.
import cupo_common as cc

# cupo_targets 负责随项目提供的真实体系（data/ 里 JACS / FEP+ 基准集的八个蛋白和 10 万原子的
# 水盒子）；别的规格它原样交给 cc.build_named()。所以本文件建任何体系都只走它这一个入口。
# cupo_targets owns the real systems that ship with the project (under data/: the eight proteins
# of the JACS / FEP+ benchmark set and the 100k-atom water box); every other spec it passes on to
# cc.build_named(). Hence this file builds every system through that one entry point.
import cupo_targets

# 没有给 --system 时用的体系：TIP3P 水里的 TYK2 激酶，JACS / FEP+ 基准集的八个蛋白之一。它建不
# 出来时（数据不在）退回 FALLBACK_SYSTEM，见 build_requested_system()。
# The system used when --system is not given: the TYK2 kinase in TIP3P water, one of the eight
# proteins of the JACS / FEP+ benchmark set. When it cannot be built (the data is missing),
# FALLBACK_SYSTEM takes its place; see build_requested_system().
DEFAULT_SYSTEM = "tyk2"
# 原来的默认值："auto" = benzene:3.2，没装 openff-toolkit / openmmforcefields 时是 water:3.2
# （auto_system_spec()）。它不读 data/ 里的任何文件，体系是现场搭出来的。
# The former default: "auto" = benzene:3.2, or water:3.2 without openff-toolkit /
# openmmforcefields (auto_system_spec()). It reads no file under data/; the system is built on
# the spot.
FALLBACK_SYSTEM = "auto"

# 预平衡的步长 (ps)。cc.prepare_start() 内部固定用 2 fs（刚最小化完的结构，步长取保守值）；
# 这个常量只用来把 --equil-ps 换算成步数，改它并不会改变实际用的步长。
# The time step of the pre-equilibration (ps). cc.prepare_start() itself uses a fixed 2 fs (a
# conservative step for a freshly minimised structure); this constant only converts --equil-ps
# into steps, and changing it would not change the step actually used.
EQUIL_TIMESTEP_PS = 0.002

# CSV 的列（demo1_off.csv / demo1_on.csv），单位就在列名里：ps、K、kJ/mol、nm^3、g/mL。
# 第一列由 run_production() 自己算，其余四列是 cc.observables() 返回的键。plot_on_off.py 和
# 网页的 viz/on_off_dashboard/scripts/collect_results.py 都按这些列名读取，所以不能改名。
# The CSV columns (demo1_off.csv / demo1_on.csv); the units are in the names: ps, K, kJ/mol,
# nm^3, g/mL. run_production() computes the first column itself, the other four are the keys
# returned by cc.observables(). plot_on_off.py and the dashboard's
# viz/on_off_dashboard/scripts/collect_results.py both read them by name, so they must not be
# renamed.
CSV_COLUMNS = ("time_ps", "temperature_k", "potential_kj_mol", "volume_nm3", "density_g_ml")

# 两条路径在终端输出里的名字，键是 engine。
# The names of the two arms in the terminal output, keyed by engine.
ARM_LABELS = {"off": "cuPotential OFF (stock OpenMM)", "on": "cuPotential ON"}

# 块平均标准误用的块数：把后一半轨迹切成这么多个等长的连续块（block_standard_error）。5 是本项目
# 自己取的：默认设置下后一半有 100 条记录，一个块是 20 条、20 ps。块更多，每个块就更短、更可能
# 短于相关时间；块更少，标准误本身的估计就更粗。
# Number of blocks behind the block standard error: the second half of the run is cut into this
# many contiguous blocks of equal length (block_standard_error). 5 is this project's own choice:
# with the defaults the second half has 100 records, so a block is 20 records or 20 ps. More
# blocks would be shorter and more likely shorter than the correlation time; fewer blocks would
# make the estimate of the standard error itself coarser.
SEM_BLOCKS = 5

# 帧文件（给演示网页播放两条路径的轨迹）。文件名、schema 号、选择和编码的文字说明都是数据契约的
# 一部分：网页按它们读取，改动任何一个都要同时改网页。
# 有两种 schema，由体系决定（frame_selection()）：
#   schema 1（不带 _HEAVY 的常量）  小体系：全部溶质原子加每个水分子的氧原子。
#   schema 2（带 _HEAVY 的常量）    非水原子多于 LARGE_SOLUTE_ATOMS 个的体系，也就是带蛋白质的：
#                                   非水、非离子的重原子，外加每个原子的原子名、残基名、残基编号
#                                   和链，网页靠它们画飘带。水不保留。
#   FRAME_LIMIT, FRAME_LIMIT_HEAVY  每条路径最多保留的帧数；更长的轨迹均匀抽取，首尾两帧总是
#                                   保留（frame_indices）。两个上限都是数据契约定的。schema 2 的
#                                   减半，因为它每帧的原子更多：随项目提供的 TYK2 有 2,352 个
#                                   这样的重原子（从 PDB 数出来的），3,183 个原子的苯体系在
#                                   schema 1 下留 12 + 1,057 = 1,069 个。TYK2 的 60 帧是
#                                   60 x 2352 x 6 = 846,720 字节，base64 之后每条路径约 1.1 MB。
#   LARGE_SOLUTE_ATOMS              两种 schema 的分界。200 是数据契约定的：3.2 nm 的苯体系有
#                                   12 个非水原子，JACS 集里最小的蛋白体系有 2,465 个。
#   FRAME_SCALE                     int16 的满刻度：坐标先除以那一帧的盒子边长，再乘以它取整，
#                                   所以一个量化台阶是盒子边长 / 32767（3.2 nm 的盒子约 1e-4 nm，
#                                   TYK2 的 7.86 nm 盒子约 2.4e-4 nm），远小于画一个原子所需的
#                                   精度。
# The frame file (lets the demo page play the trajectories of both arms). File name, schema
# number and the wording of the selection and of the encoding are part of the data contract: the
# page reads by them, so changing any of them means changing the page as well.
# There are two schemas, and the system decides which one applies (frame_selection()):
#   schema 1 (the constants without _HEAVY)  a small system: every solute atom plus the oxygen of
#                                   every water molecule.
#   schema 2 (the constants with _HEAVY)     a system with more than LARGE_SOLUTE_ATOMS non-water
#                                   atoms, i.e. one with a protein: the non-water, non-ion heavy
#                                   atoms, each with its atom name, residue name, residue number
#                                   and chain, from which the page draws ribbons. No water is kept.
#   FRAME_LIMIT, FRAME_LIMIT_HEAVY  the largest number of frames kept per arm; a longer trajectory
#                                   is thinned evenly, and its first and last frame are always
#                                   kept (frame_indices). Both limits are set by the data
#                                   contract. That of schema 2 is half as large because a frame
#                                   of it has more atoms: the TYK2 that ships with the project has
#                                   2,352 such heavy atoms (counted in the PDB), whereas the
#                                   benzene system of 3,183 atoms keeps 12 + 1,057 = 1,069 under
#                                   schema 1. The 60 frames of TYK2 are 60 x 2352 x 6 = 846,720
#                                   bytes, about 1.1 MB per arm after base64.
#   LARGE_SOLUTE_ATOMS              where the two schemas part. 200 is set by the data contract:
#                                   the 3.2 nm benzene system has 12 non-water atoms, the smallest
#                                   protein system of the JACS set 2,465.
#   FRAME_SCALE                     full scale of the int16 values: a coordinate is divided by the
#                                   box edge of its frame, multiplied by this and rounded, so one
#                                   quantisation step is the box edge / 32767 (about 1e-4 nm for a
#                                   3.2 nm box, about 2.4e-4 nm for the 7.86 nm box of TYK2), far
#                                   below what drawing an atom needs.
FRAMES_FILE = "demo1_frames.json"
FRAMES_SCHEMA = 1
FRAMES_SCHEMA_HEAVY = 2
FRAMES_SELECTION = "solute atoms and water oxygens"
FRAMES_SELECTION_HEAVY = "non-water, non-ion heavy atoms"
FRAME_LIMIT = 120
FRAME_LIMIT_HEAVY = 60
LARGE_SOLUTE_ATOMS = 200
FRAME_SCALE = 32767
FRAMES_ENCODING = (
    "int16le-base64; coordinate = value / 32767 x box length; solute centred in the box, "
    "positions wrapped into the box"
)
FRAMES_ENCODING_HEAVY = (
    "int16le-base64; coordinate = value / 32767 x box length; molecules made whole along their "
    "bonds, put together and centred in the box as one body (off the centre only as far as it "
    "takes to keep every atom inside), no atom wrapped on its own"
)

# 跟着 ON/OFF 速度比一起写进 JSON 的说明：每条路径只跑了一次，这个比值不是基准测试的结果。
# The note stored next to the ON/OFF speed ratio in the JSON: each arm ran once, so the ratio is
# not the result of a benchmark.
SPEED_RATIO_NOTE = "one run per arm; demo2 is the benchmark"

# 进程的退出码（三个 demo 共用的约定）。3 表示"运行走到了结尾，但记下了一个错误或一次拒绝"：
# 磁盘上的结果已经是最终结果，启动脚本看到它不应该重跑。0 和 3 之外的退出码都是崩溃。
# Exit statuses of the process (a convention shared by the three demos). 3 means "the run reached
# its end but recorded an error or a refusal": the results on disk are final, and a launcher that
# sees it must not repeat the run. Any status other than 0 and 3 is a crash.
EXIT_COMPLETE = 0
EXIT_RECORDED_PROBLEM = 3


def create_simulation(
    start: cc.StartState,
    engine: str,
    nv: cc.NvModule,
    plat: cc.Plat,
    ensemble: str,
    seed: int,
    stock_deterministic: bool = False,
) -> cc.Sim:
    """从共同起点建好 engine 这条路径的 Context，返回 cc.Sim；本 demo 的教学核心。
    Build the Context of arm `engine` from the common start and return it as a cc.Sim; the teaching
    core of this demo.

    ON 和 OFF 两个分支故意一步一步写开、并排放着，方便逐行对照"换成 cuPotential 要改什么"；
    标着 (1)(2)(3) 的就是那三处改动。demo2 / demo3 用的 cc.make_sim() 做的是同一件事，另外多了
    这里没有的两样：nv 积分器解不了约束时自动改用原版积分器，以及记录实际设置的 notes。
    The ON and OFF branches are deliberately spelled out step by step and kept side by side, so
    that "what changes for cuPotential" can be read line against line; (1)(2)(3) mark the three
    changes. cc.make_sim(), which demo2 / demo3 use, does the same job and adds two things that are
    absent here: an automatic fallback to the stock integrator when the nv integrator cannot solve
    the constraints, and the notes that record the settings really used.

    两条路径相同的东西：start 里的坐标、速度、盒子；从同一份 XML 反序列化出来的 System；温度、
    摩擦、步长、压强、恒压器间隔、约束容差（都是 cupo_common 的常量）；随机数种子；每
    cc.COM_FREQUENCY 步去一次质心运动；平台和精度。默认设置下，除了那三处改动没有别的差别；
    stock_deterministic=True 时 OFF 额外打开 DeterministicForces。
    What the two arms share: positions, velocities and box of `start`; a System deserialised from
    one and the same XML; temperature, friction, time step, pressure, barostat interval and
    constraint tolerance (all constants of cupo_common); the random seed; centre-of-mass removal
    every cc.COM_FREQUENCY steps; platform and precision. With the defaults nothing differs besides
    the three changes; with stock_deterministic=True the OFF arm also runs with DeterministicForces.

    参数 / Args:
        start: cc.prepare_start() 给出的共同起点：坐标 (nm)、速度 (nm/ps)、盒子 (nm)，以及不含
            恒压器的 System 的 XML。不会被修改。
            The common start from cc.prepare_start(): positions (nm), velocities (nm/ps), box (nm)
            and the XML of the System without a barostat. Not modified.
        engine: "off" = 原版 OpenMM，"on" = cuPotential。
            "off" = stock OpenMM, "on" = cuPotential.
        nv: 插件模块 nv_openmm_plugin（--simulate 时是模拟器 cupo_sim）；engine="off" 时不会用到。
            The plugin module nv_openmm_plugin (the simulator cupo_sim with --simulate); unused
            for engine="off".
        plat: cc.pick_platform() 选出的平台及其属性（精度，以及指定了的 DeviceIndex）。
            The platform chosen by cc.pick_platform() with its properties (the precision and, when
            one was given, the DeviceIndex).
        ensemble: "npt"（加恒压器，压强 cc.PRESSURE_BAR）或 "nvt"。
            "npt" (a barostat is added, at cc.PRESSURE_BAR) or "nvt".
        seed: 积分器和恒压器的随机数种子。两条路径拿到同一个值，但各自的随机数序列并不相同。
            Random seed of the integrator and of the barostat. Both arms get the same value, yet
            their random number sequences differ.
        stock_deterministic: True 时给 OFF 打开 CUDA 平台的 DeterministicForces（上游 benchmark
            的做法）；对 ON 没有作用。
            True switches the CUDA platform's DeterministicForces on for OFF, as upstream's
            benchmark does; it has no effect on ON.

    返回 / Returns:
        cc.Sim(context, integrator, system, engine)，notes 为空。Context 已经载入 start 的盒子、
        坐标和速度。用完后由调用者调用 Sim.close()，释放它占的显存。
        cc.Sim(context, integrator, system, engine) with empty notes. The Context already holds the
        box, positions and velocities of `start`. The caller releases its GPU memory with
        Sim.close() when done.

    抛出 / Raises:
        ValueError: engine 不是 "off" / "on"，或 ensemble 不是 "npt" / "nvt"。
            engine is not "off" / "on", or ensemble is not "npt" / "nvt".
        cc.CupoRefusal: 仅 ON。体系超出插件支持的范围（cc.on_blockers），或含有 nv 积分器解不了的
            约束（cc.ccma_constraints）。在创建 Context 之前抛出，文字是中英双语的。
            ON only. The System is outside what the plugin supports (cc.on_blockers), or it has
            constraints the nv integrator cannot solve (cc.ccma_constraints). Raised before any
            Context is created; the text is bilingual.
        Exception: 创建 Context 时插件或 OpenMM 抛出的异常原样传出。
            Whatever the plugin or OpenMM raises while the Context is created propagates unchanged.

    副作用 / Side effects:
        在 plat 的设备上创建一个 Context（编译内核，占用显存）。不写文件。插件的力把它在设备上的
        初始化推迟到第一次使用（上游测试 upstream/plugins/openmm/tests/test_compact_policy.py 的
        注释："Device setup (and backend selection) is deferred to first use"），所以 ON 的这部分
        初始化不在这里做，而在第一步做；run_production() 把第一步单独计时（first_use_seconds）。
        Creates one Context on the device of `plat` (kernel compilation, GPU memory). Writes no
        file. The plugin's force defers its set-up on the device to its first use (a comment in
        upstream/plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend
        selection) is deferred to first use"), so for ON that part of the set-up is not done here
        but at the first step, which run_production() times on its own (first_use_seconds).
    """
    if engine not in ("off", "on"):
        raise ValueError("engine must be 'off' or 'on', got %r" % (engine,))
    if ensemble not in ("npt", "nvt"):
        raise ValueError("ensemble must be 'npt' or 'nvt', got %r" % (ensemble,))

    # 每条路径各用一份全新的 System（从同一份 XML 反序列化），一条路径上的改动不会带到另一条。
    # A fresh System per arm (deserialised from the same XML): what one arm changes never reaches
    # the other.
    system = mm.XmlSerializer.deserialize(start.system_xml)
    # 把默认盒子设成共同起点的盒子：XML 里存的还是建体系时的盒子，而 NPT 下的预平衡已经把
    # 盒子改了；插件按 System 的默认盒子分配它的网格，下面的盒子大小预检查看的也是它。
    # The default box becomes the box of the common start: the XML still carries the box the
    # system was built with, and under NPT the pre-equilibration has changed it since; the plugin
    # sizes its grid from the System's default box, and the box-size pre-check below reads it too.
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in start.box])
    temperature = cc.TEMPERATURE_K * unit.kelvin
    friction = cc.FRICTION_PER_PS / unit.picosecond
    timestep = cc.TIMESTEP_FS * unit.femtoseconds
    pressure = cc.PRESSURE_BAR * unit.bar

    if engine == "off":
        # ======================= OFF：原版 OpenMM / stock OpenMM =======================
        # 质心运动：createSystem() 默认加的 CMMotionRemover() 每一步都去一次质心运动，而 ON 的
        # nv 积分器每 COM_FREQUENCY = 100 步去一次。这里把 OFF 也改成每 100 步一次，两条路径的
        # 设置才相同，测到的差别才是插件带来的，而不是"去质心的频率不同"带来的。
        # Centre-of-mass motion: the CMMotionRemover() that createSystem() adds by default acts on
        # every step, whereas the nv integrator of the ON arm acts every COM_FREQUENCY = 100
        # steps. OFF is given the same interval here, so that both arms are set up alike and the
        # difference measured is the plugin's, not that of two different removal intervals.
        cc.strip_cm_remover(system)
        system.addForce(mm.CMMotionRemover(cc.COM_FREQUENCY))
        if ensemble == "npt":
            barostat = mm.MonteCarloBarostat(pressure, temperature, cc.BAROSTAT_FREQUENCY)
            barostat.setRandomNumberSeed(seed)
            system.addForce(barostat)
        integrator = mm.LangevinMiddleIntegrator(temperature, friction, timestep)
        integrator.setRandomNumberSeed(seed)
        # DeterministicForces 让原版 PME 的电荷铺展改用定点数：结果可复现，但按上游 benchmark
        # 源码里的注释，速度更慢。OpenMM 默认不开，这里也默认不开。它是 CUDA 平台的属性，
        # --simulate 时可能用到的别的平台不一定有，所以先查属性名。
        # DeterministicForces makes stock PME spread its charges in fixed point: reproducible
        # but, according to a comment in upstream's benchmark source, slower. OpenMM leaves it
        # off by default and so does this demo. It is a property of the CUDA platform, which the
        # other platforms a --simulate run may use need not have, hence the look-up of the name.
        properties = dict(plat.properties)
        if stock_deterministic and "DeterministicForces" in plat.platform.getPropertyNames():
            properties["DeterministicForces"] = "true"
    else:
        # ======================= ON：cuPotential =======================
        # 先检查体系是否在插件支持的范围内：恰好一个 NonbondedForce，PME 或 LJPME，Ewald 容差
        # 正好 5e-4，没有手动指定的 PME 网格，盒子每个方向 >= 3 x 截断（NPT 再留 3 % 余量）。
        # 必须事先检查，不能等创建 Context 时报错：按插件测试里的说明，盒子太小时真实插件
        # 会直接中止进程，Python 接不住。
        # First check that the System is inside the plugin's envelope: exactly one NonbondedForce,
        # PME or LJPME, an Ewald tolerance of exactly 5e-4, no pinned PME mesh, every box width
        # >= 3 x cutoff (plus a 3 % margin under NPT). It has to be a pre-check rather than an
        # error at Context creation: according to the plugin's tests the real plugin aborts the
        # process on a box that is too small, which Python cannot catch.
        blockers = cc.on_blockers(system, ensemble, nv)
        # nv 积分器只解两种约束：刚性三点水，和"星形"（一个中心原子连 1 到 3 个外围原子，例如
        # 重原子和它上面的氢）。demo2 / demo3 遇到别的约束会自动改用原版积分器；这里不回退：
        # 本 demo 要展示的正是 nv 积分器，用不了就明说。
        # The nv integrator solves two constraint shapes only: rigid three-site water and "stars"
        # (a central atom with 1 to 3 outer atoms, such as a heavy atom and its hydrogens).
        # demo2 / demo3 fall back to the stock integrator on anything else; this demo does not:
        # the nv integrator is what it sets out to show, so a System it cannot take is refused in
        # plain words.
        n_bad = cc.ccma_constraints(system)
        if n_bad:
            blockers.append(
                "nv 积分器解不了其中 %d 条约束（demo2 / demo3 遇到这种情况会自动改用原版积分器）/ the nv "
                "integrator cannot solve %d of the constraints (demo2 / demo3 fall back to the stock "
                "integrator in this case)" % (n_bad, n_bad)
            )
        if blockers:
            raise cc.CupoRefusal("; ".join(blockers))

        # (1) 非键力：用原来的 NonbondedForce 构造 nv.NonbondedForce，加进去，再删掉原来的。
        #     电荷、LJ 参数、exceptions、截断、switching、色散修正都由构造函数从原来的力复制
        #     过去。只传原来的力，用的就是插件默认的 C2 Prolate 分裂。
        # (1) Nonbonded force: construct nv.NonbondedForce from the original NonbondedForce, add
        #     it, remove the original. The constructor copies charges, LJ parameters, exceptions,
        #     cutoff, switching and the dispersion correction from the original. Given the
        #     original force alone it uses the plugin's default, the C2 Prolate splitting.
        index = cc.stock_nonbonded_indices(system, nv)[0]
        nv_force = nv.NonbondedForce(system.getForce(index))
        # 真实插件下 cc.add_plugin_force() 就是 system.addForce(nv_force)；多做的那一点只服务于
        # 模拟器（它把带表达式的插件力拆成两个原版力；这里的力不带表达式）。
        # With the real plugin cc.add_plugin_force() is system.addForce(nv_force); what it does
        # beyond that serves the simulator only (which splits a plugin force carrying an
        # expression into two stock forces; the force here carries none).
        cc.add_plugin_force(system, nv_force)
        system.removeForce(index)

        # (2) 积分器：nv.LangevinMiddleIntegrator 自己每 comFrequency 步去一次质心运动，
        #     所以要把 System 里的 CMMotionRemover 删掉（否则两者都会执行）。
        # (2) Integrator: nv.LangevinMiddleIntegrator removes centre-of-mass motion itself every
        #     comFrequency steps, so the CMMotionRemover must leave the System (otherwise both
        #     run).
        cc.strip_cm_remover(system)
        if cc.is_simulator(nv):
            # 仅模拟器需要：它的替身积分器不会自己去质心运动。
            # Needed by the simulator only: its stand-in integrator does not remove it itself.
            system.addForce(mm.CMMotionRemover(cc.COM_FREQUENCY))
        integrator = nv.LangevinMiddleIntegrator(
            temperature, friction, timestep, comFrequency=cc.COM_FREQUENCY, seed=seed
        )

        # (3) 恒压器（仅 NPT）：nv.MonteCarloBarostat 是原版的直接替代品。一个 System 里只能有
        #     一个恒压器，原版的和 nv 的不能并存：插件在创建 Context 时会拒绝。共同起点的
        #     System 不含恒压器（cc.prepare_start 的约定），所以这里只需要加，不需要先删。
        # (3) Barostat (NPT only): nv.MonteCarloBarostat is a drop-in for the stock one. A System
        #     may hold one barostat only, never a stock and an nv one together: the plugin refuses
        #     that at Context creation. The System of the common start has no barostat (the
        #     contract of cc.prepare_start), so one is added here and none has to be removed.
        if ensemble == "npt":
            system.addForce(
                nv.MonteCarloBarostat(
                    pressure, temperature, frequency=cc.BAROSTAT_FREQUENCY, seed=seed
                )
            )
        # 平台属性照搬 plat.properties（精度，以及指定了的 DeviceIndex），和 OFF 的出发点相同。
        # The platform properties are plat.properties as they are (the precision and, when one
        # was given, the DeviceIndex): what the OFF arm starts from as well.
        properties = dict(plat.properties)
        if cc.is_simulator(nv):
            # 仅模拟器：真实插件在创建 Context 时会做的检查，模拟器要显式调用才会做。
            # The simulator only: the checks the real plugin makes at Context creation have to
            # be called explicitly on the simulator.
            nv.check_context(system, integrator, precision="mixed")

    integrator.setConstraintTolerance(cc.CONSTRAINT_TOLERANCE)
    # 两条路径都是同一个平台上的普通 Context：插件不需要另一个平台。
    # An ordinary Context on the same platform in both arms: the plugin needs no platform of its
    # own.
    context = mm.Context(system, integrator, plat.platform, properties)
    cc.set_state(context, start)
    return cc.Sim(context, integrator, system, engine)


# ==============================================================================================
# 统计量：只吃数组的纯函数，不需要模拟就能测试（tests/test_demo1_stats.py）
# Statistics: pure functions of arrays, testable without a simulation (tests/test_demo1_stats.py)
# ==============================================================================================
def block_standard_error(
    values: Sequence[float], n_blocks: int = SEM_BLOCKS
) -> dict[str, float | int]:
    """一列按时间排列的样本的块平均标准误：{"sem_block", "n_blocks", "block_samples"}。
    The block-averaged standard error of a time-ordered series: {"sem_block", "n_blocks",
    "block_samples"}.

    做法：把序列切成 n_blocks 个等长的连续块，每块 len(values) // n_blocks 个样本；除不尽时丢掉
    最前面多出来的样本（离平衡阶段最近的那几个），让块覆盖到序列的末尾。sem_block = 各块平均值的
    样本标准差（除以 n_blocks - 1 的那一种）/ sqrt(n_blocks)。
    Method: the series is cut into n_blocks contiguous blocks of equal length, len(values) //
    n_blocks samples each; when the division leaves a remainder, the surplus samples at the very
    beginning (the ones nearest to the equilibration) are dropped, so that the blocks reach the
    end of the series. sem_block = the sample standard deviation of the block means (the one that
    divides by n_blocks - 1) / sqrt(n_blocks).

    为什么用它：MD 的相邻样本是相关的，把它们当作互不相关（sem_naive）会低估平均值的误差。块比
    相关时间长时，块平均值之间近似独立，sem_block 才是平均值的标准误；本函数不检查这个前提。
    n_blocks 个块估出的标准误本身的相对不确定度约为 1/sqrt(2 (n_blocks - 1))（独立高斯样本），
    5 个块时约三分之一。
    Why: successive MD samples are correlated, and treating them as uncorrelated (sem_naive)
    underestimates the error of the mean. Only when a block is long compared with the correlation
    time are the block means nearly independent and is sem_block the standard error of the mean;
    this function does not check that premise. A standard error estimated from n_blocks blocks
    has itself a relative uncertainty of about 1/sqrt(2 (n_blocks - 1)) (independent Gaussian
    samples): about a third for 5 blocks.

    参数 / Args:
        values: 样本，按时间顺序；任何单位。 / The samples in time order; any unit.
        n_blocks: 块数，>= 2。 / Number of blocks, >= 2.

    块平均值和它们的标准差用 statistics 模块算（精确舍入的求和）：一条常数序列（例如 NVT 下的
    密度）得到的正好是 0，而不是一个冒充离散度的舍入误差。
    The block means and their standard deviation are computed with the statistics module
    (exactly rounded sums): a constant series (the density under NVT, for example) gives exactly
    0 and not a rounding error posing as a spread.

    参数 / Args:
        values: 样本，按时间顺序；任何单位。 / The samples in time order; any unit.
        n_blocks: 块数，>= 2。 / Number of blocks, >= 2.

    返回 / Returns:
        sem_block       float，单位同 values；样本数少于 n_blocks（或 n_blocks < 2）时是 nan，
                        用到的样本里有非有限的数时也是 nan
                        float in the unit of `values`; nan with fewer samples than n_blocks (or
                        with n_blocks < 2), and nan as well when a sample that is used is not
                        finite
        n_blocks        int，切出的块数；样本不够切时是 0
                        int, the number of blocks cut; 0 when there are too few samples to cut
        block_samples   int，每块的样本数；样本不够切时是 0
                        int, samples per block; 0 when there are too few samples to cut
    """
    data = [float(v) for v in values]
    size = len(data) // n_blocks if n_blocks >= 2 else 0
    if size < 1:
        return {"sem_block": float("nan"), "n_blocks": 0, "block_samples": 0}
    used = data[len(data) - n_blocks * size :]
    sem = float("nan")
    if all(math.isfinite(v) for v in used):
        means = [statistics.fmean(used[k * size : (k + 1) * size]) for k in range(n_blocks)]
        sem = statistics.stdev(means) / math.sqrt(n_blocks)
    return {"sem_block": sem, "n_blocks": n_blocks, "block_samples": size}


def mean_and_errors(values: Sequence[float]) -> dict[str, float | int]:
    """一列样本的平均值和两种标准误：{"mean", "sem_naive", "sem_block", "n_blocks",
    "block_samples"}。
    Mean and two standard errors of a series: {"mean", "sem_naive", "sem_block", "n_blocks",
    "block_samples"}.

    sem_naive = 样本标准差 / sqrt(样本数)，把相邻样本当作互不相关，所以通常偏小；只有一个样本时是
    nan。它留着是为了和旧的结果文件、以及读这个键的画图脚本保持一致。sem_block、n_blocks、
    block_samples 来自 block_standard_error(values)，两条路径的对比用的是它。
    sem_naive = sample standard deviation / sqrt(number of samples); it treats successive samples
    as uncorrelated and is therefore usually too small; nan for a single sample. It is kept for
    the sake of older result files and of the plotting script that reads this key. sem_block,
    n_blocks and block_samples come from block_standard_error(values); the comparison of the two
    arms uses that one.

    样本里有非有限的数时，平均值和两种标准误都是 nan（statistics 模块遇到这样的数会抛出异常，所以
    这里先检查）。run_production() 在观测量不再有限时就停下来，正常情况下走不到这一步。
    With a sample that is not finite, the mean and both standard errors are nan (the statistics
    module raises on such a number, hence the check here). run_production() stops as soon as an
    observable is no longer finite, so in normal use this branch is not reached.

    参数 / Args:
        values: 至少一个样本，按时间顺序。 / At least one sample, in time order.

    抛出 / Raises:
        statistics.StatisticsError: values 为空。 / values is empty.
    """
    vals = [float(v) for v in values]
    mean = naive = float("nan")
    if not vals or all(math.isfinite(v) for v in vals):
        mean = statistics.fmean(vals)
        if len(vals) > 1:
            naive = statistics.stdev(vals) / math.sqrt(len(vals))
    return {"mean": mean, "sem_naive": naive, **block_standard_error(vals)}


def interval_speed(
    interval_seconds: Sequence[float],
    interval_steps: Sequence[int],
    timestep_fs: float = cc.TIMESTEP_FS,
) -> dict[str, Any]:
    """各记录间隔的耗时序列，和间隔速度的 p05 / p50 / p95。
    The series of interval times, and p05 / p50 / p95 of the interval speeds.

    每个间隔的速度由它自己的耗时和步数算出（最后一个间隔可以比别的短）。三个百分位数都在 ns/day
    这一个空间里求（cc.percentile，线性插值）：分别在 ms/步 和 ns/day 里插值，得到的数互相对不上。
    p05 是慢的那一端，p95 是快的那一端。
    The speed of an interval follows from its own time and its own number of steps (the last
    interval may be shorter than the others). All three percentiles are taken in one space, that
    of ns/day (cc.percentile, linear interpolation): interpolating in ms per step and in ns/day
    separately gives numbers that do not agree with each other. p05 is the slow end, p95 the fast
    one.

    参数 / Args:
        interval_seconds: 每个间隔计时到的秒数（一次 step(n) 加一次观测量读取）。
            Seconds timed for every interval (one step(n) call plus one read-out).
        interval_steps: 每个间隔的步数，和 interval_seconds 一一对应，都 >= 1。
            Steps of every interval, matching interval_seconds one to one, all >= 1.
        timestep_fs: 步长 (fs)。 / The time step (fs).

    返回 / Returns:
        interval_ms_per_step   list[float]，每个间隔的 ms/步，按时间顺序
                               ms per step of every interval, in time order
        n_intervals            int，进入百分位数的间隔数。耗时不是正数的间隔（时钟分辨率不够时
                               才可能出现）算不出速度，不计入
                               number of intervals behind the percentiles. An interval whose time
                               is not positive (possible only below the resolution of the clock)
                               has no speed and is left out
        ns_per_day_p50, ns_per_day_p05, ns_per_day_p95
                               float，ns/day；一个可用的间隔都没有时是 nan。间隔不到 21 个时，
                               p05 / p95 落在最极端的两个值之间，实际上就是最小值和最大值
                               ns/day; nan when no interval is usable. With fewer than 21
                               intervals p05 / p95 lie between the two most extreme values and
                               are in effect the minimum and the maximum

    抛出 / Raises:
        ValueError: 两个序列长度不同。 / The two sequences differ in length.
    """
    ms_per_step = [1000.0 * s / n for s, n in zip(interval_seconds, interval_steps, strict=True)]
    speeds = [cc.ns_per_day(ms, timestep_fs) for ms in ms_per_step if ms > 0.0]
    return {
        "interval_ms_per_step": ms_per_step,
        "n_intervals": len(speeds),
        "ns_per_day_p50": cc.percentile(speeds, 50.0),
        "ns_per_day_p05": cc.percentile(speeds, 5.0),
        "ns_per_day_p95": cc.percentile(speeds, 95.0),
    }


def difference_in_sigma(difference: float, sem_a: float, sem_b: float) -> float:
    """一个差相当于合并标准误的多少倍：difference / sqrt(sem_a^2 + sem_b^2)。
    A difference in units of the combined standard error: difference / sqrt(sem_a^2 + sem_b^2).

    合并标准误把两个平均值的误差当作互相独立（两条路径是两次独立的模拟）。合并标准误不是有限的
    正数时（某个标准误是 nan，或者两个都是 0，例如 NVT 下的密度）返回 nan：这时这个倍数没有定义。
    The combined standard error treats the errors of the two means as independent (the two arms
    are two separate simulations). When it is not a finite positive number (one standard error is
    nan, or both are 0, as for the density under NVT) the result is nan: the ratio is undefined.

    参数 / Args:
        difference: 两个平均值之差，带符号。 / The difference of the two means, signed.
        sem_a, sem_b: 两个平均值各自的标准误，单位同 difference。
            The standard errors of the two means, in the unit of `difference`.
    """
    combined = math.hypot(sem_a, sem_b)
    if not math.isfinite(combined) or combined <= 0.0:
        return float("nan")
    return difference / combined


def compare_arms(off: dict[str, Any], on: dict[str, Any]) -> dict[str, Any]:
    """两条路径的对比，也就是 JSON 里的 "comparison"：平均值之差、它相当于合并标准误的多少倍、速度比。
    The comparison of the two arms, i.e. "comparison" in the JSON: differences of the means, the
    same differences in units of the combined standard error, and the speed ratio.

    所有的差都是 ON 减 OFF，平均值取自各自的后一半轨迹；倍数用的是块平均标准误（sem_block）。
    怎么读这些倍数、它们不能说明什么，见本文件开头"同一个物理"一节。
    Every difference is ON minus OFF, with the means taken over the second half of each run; the
    ratios use the block standard errors (sem_block). How to read the ratios, and what they do
    not show, is explained under "the same physics" in the module header.

    参数 / Args:
        off: OFF 这条路径的结果（run_arm() 的返回值）。只读这几个键：temperature_k、
            density_g_ml、potential_kj_mol（各带 "mean" 和 "sem_block"）和 ns_per_day_p50。
            The result of the OFF arm (the return value of run_arm()). Only these keys are read:
            temperature_k, density_g_ml, potential_kj_mol (each with "mean" and "sem_block") and
            ns_per_day_p50.
        on: ON 这条路径的结果，结构相同。 / The result of the ON arm, laid out the same way.

    返回 / Returns:
        temperature_diff_k, density_diff_g_ml, potential_diff_kj_mol
                            float，ON 减 OFF (K, g/mL, kJ/mol) / ON minus OFF (K, g/mL, kJ/mol)
        temperature_diff_sigma, density_diff_sigma, potential_diff_sigma
                            float，上面的差 / 合并的块标准误（difference_in_sigma）；没有定义时
                            是 nan，写进 JSON 后是 null
                            the differences above over the combined block standard error
                            (difference_in_sigma); nan where undefined, null in the JSON
        speed_ratio         float，ON 的 ns_per_day_p50 除以 OFF 的；OFF 的值不是有限的正数时
                            是 nan
                            ns_per_day_p50 of ON over that of OFF; nan when the OFF value is not
                            a finite positive number
        speed_ratio_basis   str，说明 speed_ratio 是哪两个数之比 / says which two numbers
                            speed_ratio is the ratio of
        speed_ratio_note    str，SPEED_RATIO_NOTE：每条路径只跑一次 / one run per arm
    """
    out: dict[str, Any] = {}
    for key, diff_key, sigma_key in (
        ("temperature_k", "temperature_diff_k", "temperature_diff_sigma"),
        ("density_g_ml", "density_diff_g_ml", "density_diff_sigma"),
        ("potential_kj_mol", "potential_diff_kj_mol", "potential_diff_sigma"),
    ):
        difference = on[key]["mean"] - off[key]["mean"]
        out[diff_key] = difference
        out[sigma_key] = difference_in_sigma(
            difference, off[key]["sem_block"], on[key]["sem_block"]
        )
    slow, fast = off["ns_per_day_p50"], on["ns_per_day_p50"]
    out["speed_ratio"] = fast / slow if math.isfinite(slow) and slow > 0.0 else float("nan")
    out["speed_ratio_basis"] = "ns_per_day_p50 of ON over ns_per_day_p50 of OFF"
    out["speed_ratio_note"] = SPEED_RATIO_NOTE
    return out


# ==============================================================================================
# 给演示网页的帧：选原子、把分子接完整、居中、折回盒子、量化、编码（同样是纯函数）
# Frames for the demo page: atom selection, making molecules whole, centring, wrapping,
# quantisation, encoding (pure functions as well)
# ==============================================================================================
def residue_symbols(residue: Any) -> list[str | None]:
    """一个残基里每个粒子的元素符号，按残基里的顺序；没有元素的粒子（虚拟位点）是 None。
    The element symbol of every particle of a residue, in the order of the residue; None for a
    particle without an element (a virtual site).
    """
    return [atom.element.symbol if atom.element is not None else None for atom in residue.atoms()]


def residue_kind(symbols: Sequence[str | None]) -> str:
    """按组成把一个残基归类："water"、"ion" 或 "other"。
    Classify a residue by its composition: "water", "ion" or "other".

    不看残基名，因为同一种东西在不同的文件里叫法不同（HOH / WAT / TIP3，NA / Na+ / SOD）。
    带元素的原子恰好是一个 O 和两个 H 的是水；恰好只有一个带元素的原子的是（单原子）离子；其余
    都是 "other"。没有元素的粒子（例如四点水模型的虚拟位点）不参与判断。
    Residue names are not consulted, because one and the same thing goes by different names in
    different files (HOH / WAT / TIP3, NA / Na+ / SOD). A residue whose atoms with an element are
    exactly one O and two H is a water; one with exactly one such atom is a (monatomic) ion;
    everything else is "other". Particles without an element (the virtual site of a four-site
    water model, for instance) do not take part in the test.

    参数 / Args:
        symbols: residue_symbols() 的返回值。 / The return value of residue_symbols().
    """
    present = sorted(symbol for symbol in symbols if symbol is not None)
    if present == ["H", "H", "O"]:
        return "water"
    return "ion" if len(present) == 1 else "other"


def kept_bonds(topology: app.Topology, local: dict[int, int]) -> list[list[int]]:
    """拓扑里两端都在 local 里的键，写成保留列表里的下标 [i, j]（i < j）；升序，不重复。
    The bonds of the topology whose two ends are both in `local`, written as indices [i, j]
    (i < j) into the kept list; sorted, without duplicates.

    参数 / Args:
        topology: 体系的拓扑；只读。 / The topology of the system; read only.
        local: {原子在整个体系里的序号: 它在保留列表里的下标}，只含要算键的那些原子。
            {index of an atom in the whole system: its position in the kept list}, holding the
            atoms whose bonds count and no others.
    """
    bonds = set()
    for bond in topology.bonds():
        first, second = bond[0].index, bond[1].index
        if first in local and second in local:
            bonds.add(tuple(sorted((local[first], local[second]))))
    return [list(pair) for pair in sorted(bonds)]


def frame_atoms(topology: app.Topology) -> dict[str, list[Any]]:
    """schema 1 的选择（小体系）：全部溶质原子，加每个水分子的氧原子。
    The selection of schema 1 (a small system): every solute atom plus the oxygen of every water
    molecule.

    水的氢原子不保留：网页上把水画成一个点就够了，而每个水分子三个原子里只留一个，以水为主的
    体系的文件因此小到约三分之一。"水"按组成认定，不按残基名（residue_kind()）；没有元素的粒子
    不影响判断，水里的也不保留。其余残基的原子全算溶质，离子也在内。
    The water hydrogens are dropped: a dot per water is all the page needs, and with one atom
    kept out of the three of every water the file of a system that is mostly water shrinks to
    about a third. "Water" is recognised by composition, not by residue name (residue_kind());
    particles without an element do not affect the test, and those of a water are not kept. The
    atoms of every other residue count as solute, ions included.

    参数 / Args:
        topology: 体系的拓扑；只读。 / The topology of the system; read only.

    返回 / Returns:
        四个列表；前三个等长，按拓扑里的原子序号升序排列 / four lists; the first three have
        equal length and follow the atom index of the topology in ascending order:
            index          list[int]，保留的原子在整个体系里的序号
                           index of each kept atom in the whole system
            element        list[str]，元素符号；溶质里没有元素的粒子记作 "X"
                           element symbol; "X" for a solute particle without an element
            solute         list[bool]，是不是溶质 / whether the atom belongs to the solute
            bonds_solute   list[list[int]]，溶质内部的键 [i, j]（i < j），下标指向上面三个列表；
                           按升序排列，不重复
                           the bonds inside the solute as [i, j] with i < j, indexing the three
                           lists above; sorted, without duplicates
    """
    kept: list[tuple[int, str, bool]] = []
    for residue in topology.residues():
        symbols = residue_symbols(residue)
        is_water = residue_kind(symbols) == "water"
        for atom, symbol in zip(residue.atoms(), symbols, strict=True):
            if is_water and symbol != "O":
                continue
            kept.append((atom.index, symbol or "X", not is_water))
    kept.sort()
    local = {
        atom_index: position
        for position, (atom_index, _, is_solute) in enumerate(kept)
        if is_solute
    }
    return {
        "index": [atom_index for atom_index, _, _ in kept],
        "element": [symbol for _, symbol, _ in kept],
        "solute": [is_solute for _, _, is_solute in kept],
        "bonds_solute": kept_bonds(topology, local),
    }


def frame_heavy_atoms(topology: app.Topology) -> dict[str, list[Any]]:
    """schema 2 的选择（带蛋白质的体系）：非水、非离子的重原子，连同画飘带要用的原子信息。
    The selection of schema 2 (a system with a protein): the non-water, non-ion heavy atoms,
    together with what the page needs to draw ribbons.

    不保留的：水、单原子离子（两者都按组成认定，见 residue_kind()）、氢原子（含氘）和没有元素的
    粒子。一个 4.9 万原子的蛋白体系因此只留下两千多个原子：网页画的是蛋白质（和配体）本身，
    溶剂在这样的体系里只是背景。
    Not kept: water, monatomic ions (both recognised by composition, see residue_kind()),
    hydrogens (deuterium included) and particles without an element. Of a protein system with 49
    thousand atoms a little over two thousand remain: the page draws the protein (and a ligand)
    itself, and in such a system the solvent is mere background.

    参数 / Args:
        topology: 体系的拓扑；只读。 / The topology of the system; read only.

    返回 / Returns:
        八个列表；前七个等长，按拓扑里的原子序号升序排列 / eight lists; the first seven have
        equal length and follow the atom index of the topology in ascending order:
            index          list[int]，保留的原子在整个体系里的序号
                           index of each kept atom in the whole system
            element        list[str]，元素符号 / element symbol
            solute         list[bool]，全是 True：保留下来的都不是水
                           True throughout: nothing that is kept is water
            name           list[str]，原子名，例如 "CA" / atom name such as "CA"
            resname        list[str]，残基名，例如 "LEU" / residue name such as "LEU"
            resid          list[int]，残基编号：拓扑里的 Residue.id（输入文件里的编号）；它不是
                           整数时，用这个残基在它那条链里的位置（从 1 开始）。插入码不在其中
                           residue number: Residue.id of the topology (the number in the input
                           file); when that is not an integer, the position of the residue in its
                           chain (from 1). An insertion code is not part of it
            chain          list[str]，链的标识（Chain.id）/ chain identifier (Chain.id)
            bonds_solute   list[list[int]]，保留的原子之间的键 [i, j]（i < j），下标指向上面的
                           列表；按升序排列，不重复。氢原子不在，所以它们的键也不在
                           the bonds among the kept atoms as [i, j] with i < j, indexing the
                           lists above; sorted, without duplicates. The hydrogens are gone, and
                           their bonds with them
    """
    kept: list[tuple[int, str, str, str, int, str]] = []
    for chain in topology.chains():
        for position, residue in enumerate(chain.residues(), start=1):
            symbols = residue_symbols(residue)
            if residue_kind(symbols) != "other":
                continue
            try:
                number = int(residue.id)
            except (TypeError, ValueError):
                number = position
            for atom, symbol in zip(residue.atoms(), symbols, strict=True):
                if symbol in (None, "H", "D"):
                    continue
                kept.append((atom.index, symbol, atom.name, residue.name, number, str(chain.id)))
    kept.sort()
    local = {row[0]: position for position, row in enumerate(kept)}
    columns = [[row[k] for row in kept] for k in range(6)]
    return {
        "index": columns[0],
        "element": columns[1],
        "solute": [True] * len(kept),
        "name": columns[2],
        "resname": columns[3],
        "resid": columns[4],
        "chain": columns[5],
        "bonds_solute": kept_bonds(topology, local),
    }


def non_water_atom_count(topology: app.Topology) -> int:
    """体系里不属于水的原子数（只数带元素的粒子；离子和氢原子都算）。
    Number of atoms of the system that do not belong to a water (particles with an element only;
    ions and hydrogens count).
    """
    count = 0
    for residue in topology.residues():
        symbols = residue_symbols(residue)
        if residue_kind(symbols) != "water":
            count += sum(symbol is not None for symbol in symbols)
    return count


def frame_selection(topology: app.Topology) -> dict[str, Any]:
    """为一个体系选定帧文件的 schema，并给出这个 schema 下要保留的原子。
    Choose the schema of the frame file for a system and return the atoms that schema keeps.

    非水原子多于 LARGE_SOLUTE_ATOMS 个的体系用 schema 2（frame_heavy_atoms()），其余的用
    schema 1（frame_atoms()）。原因：小体系里水是画面的主体，值得每个分子留一个点；带蛋白质的
    体系里水分子数以千计（随项目提供的 TYK2 有 14,729 个），画出来只会把蛋白质埋住，而蛋白质
    需要原子名和残基信息才能画成飘带。
    非水原子虽然超过界限、却全是离子的体系（一盒盐水）没有重原子可留，也用 schema 1。
    A system with more than LARGE_SOLUTE_ATOMS non-water atoms gets schema 2
    (frame_heavy_atoms()), every other one schema 1 (frame_atoms()). The reason: in a small
    system the water is most of the picture and deserves a dot per molecule; in a system with a
    protein the waters number in the thousands (14,729 in the TYK2 that ships with the project)
    and would only bury the protein, while the protein needs atom names and residues to be drawn
    as ribbons. A system whose non-water atoms exceed the limit but are all ions (a box of brine)
    has no heavy atom to keep and gets schema 1 as well.

    参数 / Args:
        topology: 体系的拓扑；只读。 / The topology of the system; read only.

    返回 / Returns:
        字典 / a dict:
            schema         FRAMES_SCHEMA (1) 或 FRAMES_SCHEMA_HEAVY (2)
            selection      这个 schema 的选择的文字说明 / the selection of that schema, in words
            limit          每条路径最多保留的帧数：FRAME_LIMIT (120) 或 FRAME_LIMIT_HEAVY (60)
                           the largest number of frames kept per arm: FRAME_LIMIT (120) or
                           FRAME_LIMIT_HEAVY (60)
            index          list[int]，保留的原子在整个体系里的序号，升序
                           index of each kept atom in the whole system, ascending
            atoms          帧文件里的 "atoms"：schema 1 是 {"element", "solute"}，schema 2 另有
                           "name"、"resname"、"resid"、"chain"；每个列表都和 index 等长
                           "atoms" of the frame file: {"element", "solute"} in schema 1, with
                           "name", "resname", "resid" and "chain" added in schema 2; every list
                           is as long as index
            bonds_solute   保留的非水原子之间的键，下标指向保留列表
                           the bonds among the kept non-water atoms, indexing the kept list
    """
    if non_water_atom_count(topology) > LARGE_SOLUTE_ATOMS:
        heavy = frame_heavy_atoms(topology)
        if heavy["index"]:
            keys = ("element", "solute", "name", "resname", "resid", "chain")
            return {
                "schema": FRAMES_SCHEMA_HEAVY,
                "selection": FRAMES_SELECTION_HEAVY,
                "limit": FRAME_LIMIT_HEAVY,
                "index": heavy["index"],
                "atoms": {key: heavy[key] for key in keys},
                "bonds_solute": heavy["bonds_solute"],
            }
    small = frame_atoms(topology)
    return {
        "schema": FRAMES_SCHEMA,
        "selection": FRAMES_SELECTION,
        "limit": FRAME_LIMIT,
        "index": small["index"],
        "atoms": {"element": small["element"], "solute": small["solute"]},
        "bonds_solute": small["bonds_solute"],
    }


def frame_indices(n_available: int, limit: int = FRAME_LIMIT) -> list[int]:
    """从 n_available 帧里均匀地挑出至多 limit 帧，返回它们的下标（升序）。
    Pick at most `limit` of n_available frames, evenly spaced, and return their indices in
    ascending order.

    帧数不超过 limit 时全部保留；超过时恰好挑 limit 帧，第一帧和最后一帧总在其中，中间的按
    round(i x (n_available - 1) / (limit - 1)) 取。
    Up to `limit` frames are all kept; beyond that exactly `limit` frames are picked, the first
    and the last always among them, the ones in between at round(i x (n_available - 1) /
    (limit - 1)).

    参数 / Args:
        n_available: 现有的帧数；<= 0 时返回空列表。
            Number of frames at hand; an empty list for <= 0.
        limit: 最多保留几帧；小于 2 时无法同时保留首尾，就取最前面的 limit 帧。
            The largest number of frames to keep; below 2 the first and the last cannot both be
            kept, and the first `limit` frames are taken.
    """
    if n_available <= limit or limit < 2:
        return list(range(max(0, min(n_available, limit))))
    last = limit - 1
    return sorted({round(i * (n_available - 1) / last) for i in range(limit)})


def box_lengths_nm(box_vectors_nm: Any) -> np.ndarray:
    """由三个盒矢量 (nm) 得到长方盒子的三个边长 (nm)；不是长方盒子时抛出 ValueError。
    The three edge lengths (nm) of a rectangular box from its three box vectors (nm); ValueError
    when the box is not rectangular.

    帧文件的编码是"坐标 = 值 / 32767 x 盒子边长"，每个方向一个边长，只对长方盒子成立；三斜盒子
    写不成这种格式，所以拒绝，而不是写出一份解码后位置不对的文件。
    The frame file encodes "coordinate = value / 32767 x box edge" with one edge per direction,
    which holds for a rectangular box only; a triclinic box cannot be written in this format and
    is refused instead of producing a file that decodes to wrong positions.

    参数 / Args:
        box_vectors_nm: 3 x 3，每行一个盒矢量，单位 nm（OpenMM 的约定）。
            3 x 3, one box vector per row, in nm (OpenMM's convention).

    抛出 / Raises:
        ValueError: 非对角元超过最长边的 1e-6，或者有一个边长不是正数。
            An off-diagonal element exceeds 1e-6 of the longest edge, or an edge is not positive.
    """
    box = np.asarray(box_vectors_nm, dtype=float).reshape(3, 3)
    lengths = np.diag(box).copy()
    if np.any(lengths <= 0.0) or np.any(np.abs(box - np.diag(lengths)) > 1e-6 * lengths.max()):
        raise ValueError("the frame file needs a rectangular box, got box vectors %r" % (box,))
    return lengths


def centre_and_wrap(xyz_nm: np.ndarray, box_nm: Sequence[float], solute: np.ndarray) -> np.ndarray:
    """一帧坐标（schema 1）：把溶质的几何中心移到盒子中心，再把每个原子折回盒子里。
    One frame of coordinates (schema 1): move the geometric centre of the solute to the centre
    of the box, then wrap every atom into the box.

    这是小溶质的做法：它要求溶质在每个方向上都比盒子小得多，而且最后对每个原子单独折回。蛋白质
    两条都不满足（它占了盒子的大半，单独折回会把它切开），所以 schema 2 走的是
    centre_whole_molecules()。
    This is the treatment of a small solute: it needs a solute that is much smaller than the box
    in every direction, and it ends by wrapping every atom on its own. A protein meets neither
    condition (it fills most of the box, and wrapping atom by atom would cut it apart), which is
    why schema 2 goes through centre_whole_molecules() instead.

    输入的坐标可以带任意的周期镜像：没有折回过的、按分子折回的、按原子折回的，结果都一样。分两步：
      1. 粗定位。对每个方向，把溶质原子的坐标看成圆周上的角度（2 pi x / L），求平均角度；这个
         "圆周平均"不受周期镜像影响。把它移到盒子中心并折回，溶质就完整地落在盒子中部（溶质在
         每个方向上都比盒子小得多时成立）。
      2. 精定位。溶质此时没有被边界切开，它的算术平均就是几何中心；把它精确地移到盒子中心，
         再折回一次。
    没有溶质原子时（纯水盒子）不平移，只折回。
    The coordinates may come with any periodic images: unwrapped, wrapped by molecule or wrapped
    by atom all give the same result. Two steps:
      1. coarse. For each direction the solute coordinates are read as angles on a circle
         (2 pi x / L) and their mean angle is taken; this circular mean does not depend on the
         periodic images. Moving it to the centre of the box and wrapping puts the whole solute
         in the middle of the box (true when the solute is much smaller than the box in every
         direction).
      2. fine. The solute is not cut by a face of the box now, so its arithmetic mean is its
         geometric centre; it is moved exactly to the centre of the box, and everything is
         wrapped once more.
    Without solute atoms (a pure water box) nothing is shifted and the atoms are only wrapped.

    参数 / Args:
        xyz_nm: (原子数, 3)，单位 nm；不会被修改。 / (n_atoms, 3) in nm; not modified.
        box_nm: 这一帧的三个盒子边长 (nm)，长方盒子。
            The three box edges of this frame (nm); a rectangular box.
        solute: (原子数,) 的布尔数组，True = 溶质原子。
            Boolean array of shape (n_atoms,), True = solute atom.

    返回 / Returns:
        (原子数, 3) 的 float64 数组，每个坐标都在 [0, L] 之内（浮点舍入可以让它恰好等于 L）。
        A float64 array of shape (n_atoms, 3) with every coordinate inside [0, L] (floating-point
        rounding can make it exactly L).
    """
    xyz = np.asarray(xyz_nm, dtype=float)
    box = np.asarray(box_nm, dtype=float)
    mask = np.asarray(solute, dtype=bool)
    if mask.any():
        angle = 2.0 * np.pi * xyz[mask] / box
        circular_mean = np.arctan2(np.sin(angle).mean(axis=0), np.cos(angle).mean(axis=0))
        xyz = xyz - circular_mean * box / (2.0 * np.pi) + 0.5 * box
        xyz = xyz - box * np.floor(xyz / box)
        xyz = xyz - xyz[mask].mean(axis=0) + 0.5 * box
    return xyz - box * np.floor(xyz / box)


@dataclass(frozen=True)
class MoleculePlan:
    """一组保留原子的键图整理成的"施工顺序"：有哪些分子，以及把每个分子接完整时按什么顺序走。
    The bond graph of a set of kept atoms, arranged as a work plan: which molecules there are,
    and in which order each of them is walked when it is made whole.

    由 molecule_plan() 从键的列表算出，只依赖拓扑，所以一条轨迹只算一次，每一帧都用它
    （make_whole()）。
    Computed by molecule_plan() from the list of bonds; it depends on the topology alone, so it
    is computed once per trajectory and used for every frame (make_whole()).
    """

    # 每个分子（键图的一个连通分量）的原子下标，升序；分子按原子数从多到少排列，原子数相同时
    # 最小下标小的在前。第一个就是最大的分子，别的分子都往它身上拼。
    # The atom indices of every molecule (a connected component of the bond graph), ascending;
    # the molecules are ordered by decreasing size, and by their smallest index when equal in
    # size. The first is the largest molecule, around which the others are put together.
    molecules: tuple[np.ndarray, ...]
    # 第 k 项是 (子原子, 父原子) 两个等长的下标数组：离各自分子的起点（分子里下标最小的原子）
    # 恰好 k + 1 根键的全部原子，以及它们各自在上一层里的那个邻居。
    # Item k is a pair (children, parents) of index arrays of equal length: all atoms exactly
    # k + 1 bonds away from the starting atom of their molecule (its atom of lowest index), and
    # for each of them its neighbour in the level before.
    levels: tuple[tuple[np.ndarray, np.ndarray], ...]


def molecule_plan(n_atoms: int, bonds: Sequence[Sequence[int]]) -> MoleculePlan:
    """从键的列表算出 MoleculePlan：键图的连通分量，以及每个分量里按层排好的生成树。
    Work out the MoleculePlan from a list of bonds: the connected components of the bond graph,
    and inside each of them a spanning tree sorted into levels.

    从每个分子下标最小的原子出发做广度优先搜索。没有任何键的原子自己就是一个分子。
    A breadth-first search from the atom of lowest index of every molecule. An atom without any
    bond is a molecule by itself.

    参数 / Args:
        n_atoms: 原子数。 / The number of atoms.
        bonds: [[i, j], ...]，下标在 0 .. n_atoms - 1 之间；重复的键和环都可以有。
            [[i, j], ...] with indices in 0 .. n_atoms - 1; duplicates and rings are fine.

    抛出 / Raises:
        ValueError: 有一根键的下标超出了范围。 / A bond has an index out of range.
    """
    neighbours: list[list[int]] = [[] for _ in range(n_atoms)]
    for first, second in bonds:
        if not (0 <= first < n_atoms and 0 <= second < n_atoms):
            raise ValueError("bond [%r, %r] points outside the %d atoms" % (first, second, n_atoms))
        neighbours[first].append(second)
        neighbours[second].append(first)
    seen = [False] * n_atoms
    molecules: list[list[int]] = []
    levels: list[tuple[list[int], list[int]]] = []
    for root in range(n_atoms):
        if seen[root]:
            continue
        seen[root] = True
        members, frontier, depth = [root], [root], 0
        while frontier:
            children: list[int] = []
            parents: list[int] = []
            for atom in frontier:
                for other in neighbours[atom]:
                    if not seen[other]:
                        seen[other] = True
                        children.append(other)
                        parents.append(atom)
            if children:
                if depth == len(levels):
                    levels.append(([], []))
                levels[depth][0].extend(children)
                levels[depth][1].extend(parents)
            members.extend(children)
            frontier = children
            depth += 1
        molecules.append(sorted(members))
    molecules.sort(key=lambda members: (-len(members), members[0]))
    return MoleculePlan(
        tuple(np.asarray(members, dtype=int) for members in molecules),
        tuple(
            (np.asarray(children, dtype=int), np.asarray(parents, dtype=int))
            for children, parents in levels
        ),
    )


def make_whole(xyz_nm: np.ndarray, box_nm: Sequence[float], plan: MoleculePlan) -> np.ndarray:
    """一帧坐标：把每个分子沿着键接成完整的一个，再把各个分子拼回成一个复合物。
    One frame of coordinates: make every molecule whole along its bonds, then put the molecules
    back together into one complex.

    输入的坐标可以带任意的周期镜像（没有折回过的、按分子折回的、按原子折回的），结果只差一个
    整体的平移。分两步：
      1. 接完整。按 plan.levels 一层一层往外走：每个原子取离它的父原子最近的那个周期镜像。一根
         键比半个盒子短得多，所以这个镜像就是和父原子真正成键的那一个。走完之后，一个分子不管
         原来被盒子的边界切成几段，都重新连成一体；它可以比半个盒子大（蛋白质通常如此）。
      2. 拼起来。从最大的分子开始，其余的分子按从大到小的顺序整个地平移若干个盒子边长，让它的
         几何中心落在离"已经放好的原子"最近的地方（对每个已放好的原子取分子中心离它最近的镜像，
         再在其中取距离最短的）。结合在一起的几条链、蛋白质和它的配体就这样回到彼此身边。这一步
         不是多余的：随项目提供的 JACS 体系里，thrombin、jnk1 和 cdk2 各有一条链存在盒子的另一个
         镜像里（2026-11-26 用这个函数在这八个文件上数出来的）。按"离已放好的原子最近"来放，
         不需要对复合物的大小做任何假设；只比较两个分子的中心，则要求两个中心相距不到半个盒子，
         细长的蛋白质一端结合着一个小分子时这一条可以不成立（这八个文件里没有遇到）。
    The coordinates may come with any periodic images (unwrapped, wrapped by molecule, wrapped by
    atom); the results differ by a translation of the whole only. Two steps:
      1. whole. Walking outwards level by level along plan.levels, every atom takes the periodic
         image nearest to its parent. A bond is far shorter than half a box edge, so that image
         is the one really bonded to the parent. After the walk a molecule is in one piece again,
         however many pieces the faces of the box had cut it into, and it may be larger than half
         the box (a protein usually is).
      2. together. Starting from the largest molecule, the others are moved in order of
         decreasing size, each as a whole and by whole box edges, to where its geometric centre
         is nearest to the atoms already placed (for every placed atom the image of the centre
         nearest to it, and of those the one at the shortest distance). Chains bound to each
         other, or a protein and its ligand, return to each other's side that way. The step is
         not idle: of the JACS systems that ship with the project, thrombin, jnk1 and cdk2 each
         store one chain in another image of the box (counted with this function on the eight
         files, 2026-11-26). Placing by "nearest to the atoms already placed" needs no assumption
         about the size of the complex; comparing the centres of two molecules instead would
         need the two centres to be less than half a box edge apart, which can fail for a small
         molecule bound to one end of an elongated protein (not met in the eight files).

    参数 / Args:
        xyz_nm: (原子数, 3)，单位 nm；不会被修改。 / (n_atoms, 3) in nm; not modified.
        box_nm: 这一帧的三个盒子边长 (nm)，长方盒子。
            The three box edges of this frame (nm); a rectangular box.
        plan: 这些原子的 molecule_plan()。 / The molecule_plan() of these atoms.

    返回 / Returns:
        (原子数, 3) 的 float64 数组：每个原子相对输入只移动了整数个盒子边长；坐标不保证在盒子里
        （那是 centre_whole_molecules() 的事）。
        A float64 array of shape (n_atoms, 3): relative to the input every atom has moved by
        whole box edges only; the coordinates are not guaranteed to lie inside the box (that is
        the job of centre_whole_molecules()).
    """
    xyz = np.array(xyz_nm, dtype=float)
    box = np.asarray(box_nm, dtype=float)
    for children, parents in plan.levels:
        # 父原子在上一层已经定好了位置，所以这里读到的是它最终的坐标。
        # The parents were settled in the level before, so what is read here is their final
        # position.
        delta = xyz[children] - xyz[parents]
        xyz[children] -= box * np.round(delta / box)
    if not plan.molecules:
        return xyz
    placed = plan.molecules[0]
    for molecule in plan.molecules[1:]:
        centre = xyz[molecule].mean(axis=0)
        offset = centre - xyz[placed]
        offset -= box * np.round(offset / box)
        nearest = int(np.argmin(np.einsum("ij,ij->i", offset, offset)))
        xyz[molecule] += xyz[placed[nearest]] + offset[nearest] - centre
        placed = np.concatenate([placed, molecule])
    return xyz


def centre_whole_molecules(
    xyz_nm: np.ndarray, box_nm: Sequence[float], plan: MoleculePlan
) -> np.ndarray:
    """一帧坐标（schema 2）：把分子接完整、拼好（make_whole()），再整体平移到盒子中央。
    One frame of coordinates (schema 2): make the molecules whole and put them together
    (make_whole()), then move everything as one body to the middle of the box.

    整体平移分两步，两步都不改变任何两个原子之间的相对位置：
      1. 让全部原子的几何中心落在盒子中心。
      2. 这时如果还有原子在盒子外面（形状不对称的蛋白质，一条尾巴离几何中心比半个盒子还远），
         就再平移刚好够的那一点，让所有原子都回到盒子里。帧文件的整数只能表示盒子里的坐标，而
         把出界的原子单独折回去正是要避免的事。
    在任何一个方向上，全部原子的跨度超过盒子边长时无解，抛出 ValueError：这样的体系（跨过整个
    盒子的膜或聚合物）写不成这种帧。
    The move has two parts, neither of which changes the position of any atom relative to any
    other:
      1. the geometric centre of all atoms goes to the centre of the box;
      2. if an atom is still outside the box after that (an asymmetric protein whose tail is
         further than half a box edge from the geometric centre), everything is moved on by just
         as much as it takes to bring every atom inside. The integers of the frame file can
         represent coordinates inside the box only, and wrapping the stray atoms on their own is
         the very thing to avoid.
    When the atoms span more than a box edge in some direction there is no solution and
    ValueError is raised: such a system (a membrane or a polymer that crosses the whole box)
    cannot be written as frames of this kind.

    参数 / Args:
        xyz_nm: (原子数, 3)，单位 nm，周期镜像任意；不会被修改。
            (n_atoms, 3) in nm with any periodic images; not modified.
        box_nm: 这一帧的三个盒子边长 (nm)，长方盒子。
            The three box edges of this frame (nm); a rectangular box.
        plan: 这些原子的 molecule_plan()。 / The molecule_plan() of these atoms.

    返回 / Returns:
        (原子数, 3) 的 float64 数组，坐标在 [0, L] 之内（第 2 步平移之后，浮点舍入可以让一个
        坐标比边界多出一个最低有效位；quantise_frame() 会把它截回去）。
        A float64 array of shape (n_atoms, 3) with coordinates inside [0, L] (after part 2 of the
        move, floating-point rounding can leave a coordinate one unit in the last place beyond a
        face; quantise_frame() clips it).

    抛出 / Raises:
        ValueError: 接完整、拼好之后，原子在某个方向上的跨度超过了盒子边长。
            Made whole and put together, the atoms span more than the box edge in some direction.
    """
    box = np.asarray(box_nm, dtype=float)
    xyz = make_whole(xyz_nm, box, plan)
    if not len(xyz):
        return xyz
    xyz += 0.5 * box - xyz.mean(axis=0)
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    if np.any(high - low > box):
        raise ValueError(
            "the kept atoms span %s nm, more than the box edges %s nm: they cannot be shown whole "
            "inside one box" % (np.round(high - low, 3).tolist(), np.round(box, 3).tolist())
        )
    # 一个方向上不可能两头都出界（跨度不超过边长），所以两项里至多一项不为零。
    # In one direction the atoms cannot stick out at both ends (their span does not exceed the
    # edge), so at most one of the two terms is non-zero.
    xyz += np.maximum(0.0, -low) - np.maximum(0.0, high - box)
    return xyz


def quantise_frame(wrapped_nm: np.ndarray, box_nm: Sequence[float]) -> np.ndarray:
    """把一帧已经在盒子里的坐标量化成小端 int16：值 = round(坐标 / 盒子边长 x 32767)。
    Quantise one frame of coordinates that lie inside the box to little-endian int16: value =
    round(coordinate / box edge x 32767).

    解码是 坐标 = 值 / 32767 x 盒子边长，误差不超过半个台阶（盒子边长 / 65534）。结果被限制在
    0 到 32767 之间，所以恰好落在盒子边界上的坐标不会溢出。
    Decoding is coordinate = value / 32767 x box edge, with an error of at most half a step (box
    edge / 65534). The result is clipped to 0 .. 32767, so a coordinate exactly on a face of the
    box cannot overflow.

    参数 / Args:
        wrapped_nm: (原子数, 3)，单位 nm，坐标在 [0, L] 之内（centre_and_wrap() 或
            centre_whole_molecules() 的结果）。
            (n_atoms, 3) in nm with coordinates inside [0, L] (the result of centre_and_wrap() or
            of centre_whole_molecules()).
        box_nm: 这一帧的三个盒子边长 (nm)。 / The three box edges of this frame (nm).

    返回 / Returns:
        (原子数, 3)，dtype "<i2"。 / (n_atoms, 3), dtype "<i2".
    """
    scaled = np.asarray(wrapped_nm, dtype=float) / np.asarray(box_nm, dtype=float) * FRAME_SCALE
    return np.clip(np.rint(scaled), 0, FRAME_SCALE).astype("<i2")


def encode_frames(
    time_ps: Sequence[float],
    box_nm: Sequence[Sequence[float]],
    xyz_nm: Sequence[np.ndarray],
    solute: Sequence[bool],
    limit: int = FRAME_LIMIT,
    bonds: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """把一条路径的帧编码成帧文件里的一条记录（本文件开头"demo1_frames.json 的结构"里的 FR）。
    Encode the frames of one arm as one record of the frame file (FR under "layout of
    demo1_frames.json" in the module header).

    每一帧先放进盒子（用那一帧自己的盒子），再 quantise_frame；全部帧按"帧 x 原子 x 3"的顺序
    连成小端 int16 的字节串，再做 base64。帧数超过 limit 时先用 frame_indices 均匀抽取。
    怎么放进盒子由 bonds 决定：
      * bonds 为 None（schema 1）：centre_and_wrap()，溶质居中，每个原子各自折回。
      * 给了 bonds（schema 2）：centre_whole_molecules()，分子沿着这些键接完整、拼好，再整体
        居中；不对单个原子做折回。
    Every frame is first placed inside the box (the box of that frame) and then goes through
    quantise_frame; all frames are joined in the order frames x atoms x 3 into little-endian
    int16 bytes and base64-encoded. More than `limit` frames are first thinned evenly with
    frame_indices. How a frame is placed inside the box depends on `bonds`:
      * bonds is None (schema 1): centre_and_wrap(), the solute is centred and every atom is
        wrapped on its own.
      * bonds is given (schema 2): centre_whole_molecules(), the molecules are made whole along
        these bonds, put together and centred as one body; no single atom is wrapped.

    参数 / Args:
        time_ps: 每一帧的时间 (ps)。 / Time of every frame (ps).
        box_nm: 每一帧的三个盒子边长 (nm)。 / The three box edges of every frame (nm).
        xyz_nm: 每一帧的坐标，(原子数, 3)，单位 nm，只含保留下来的原子；周期镜像任意。
            Coordinates of every frame, (n_atoms, 3) in nm, kept atoms only; any periodic images.
        solute: 每个保留的原子是不是溶质。 / Whether each kept atom belongs to the solute.
        limit: 最多编码几帧。 / The largest number of frames to encode.
        bonds: 保留的原子之间的键 [[i, j], ...]（帧文件的 bonds_solute），或 None。给了它，
            所有保留的原子都必须是溶质（schema 2 不保留水）。
            The bonds among the kept atoms as [[i, j], ...] (bonds_solute of the frame file), or
            None. With bonds every kept atom has to be a solute atom (schema 2 keeps no water).

    返回 / Returns:
        {"n_frames", "n_atoms", "time_ps", "box_nm", "encoding", "xyz"}；time_ps 保留 6 位小数，
        box_nm 原样保存（量化用的就是这些数），encoding 是 FRAMES_ENCODING（给了 bonds 时是
        FRAMES_ENCODING_HEAVY），xyz 是 base64 字符串。
        {"n_frames", "n_atoms", "time_ps", "box_nm", "encoding", "xyz"}; time_ps is rounded to 6
        decimals, box_nm is stored as it is (the quantisation used exactly these numbers),
        encoding is FRAMES_ENCODING (FRAMES_ENCODING_HEAVY with bonds), xyz is the base64 string.

    抛出 / Raises:
        ValueError: 三个序列长度不一致；某一帧的形状不是 (原子数, 3)；坐标里有非有限的数（发散的
            轨迹不能写成帧）；给了 bonds 而有原子不是溶质，或者有键的下标出界；或者接完整的分子
            在盒子里放不下（见 centre_whole_molecules()）。
            The three sequences differ in length; a frame does not have the shape (n_atoms, 3); a
            coordinate is not finite (a diverged trajectory cannot be written as frames); bonds
            are given and an atom is not a solute atom, or a bond index is out of range; or the
            molecules, once whole, do not fit into the box (see centre_whole_molecules()).
    """
    if not len(time_ps) == len(box_nm) == len(xyz_nm):
        raise ValueError(
            "time_ps, box_nm and xyz_nm must have one entry per frame, got %d, %d and %d"
            % (len(time_ps), len(box_nm), len(xyz_nm))
        )
    mask = np.asarray(solute, dtype=bool)
    plan = None
    if bonds is not None:
        if not mask.all():
            raise ValueError("with bonds, every kept atom has to be a solute atom")
        plan = molecule_plan(len(mask), bonds)
    keep = frame_indices(len(xyz_nm), limit)
    packed = np.empty((len(keep), len(mask), 3), dtype="<i2")
    boxes = []
    for row, index in enumerate(keep):
        frame = np.asarray(xyz_nm[index], dtype=float)
        if frame.shape != (len(mask), 3) or not np.all(np.isfinite(frame)):
            raise ValueError("frame %d is not a finite array of shape (%d, 3)" % (index, len(mask)))
        box = np.asarray(box_nm[index], dtype=float)
        if plan is None:
            inside = centre_and_wrap(frame, box, mask)
        else:
            inside = centre_whole_molecules(frame, box, plan)
        packed[row] = quantise_frame(inside, box)
        boxes.append([float(edge) for edge in box])
    return {
        "n_frames": len(keep),
        "n_atoms": len(mask),
        "time_ps": [round(float(time_ps[index]), 6) for index in keep],
        "box_nm": boxes,
        "encoding": FRAMES_ENCODING if plan is None else FRAMES_ENCODING_HEAVY,
        "xyz": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


@dataclass
class FrameBuffer:
    """一条路径在运行过程中收集到的原始帧；run_production() 往里填，save_frames() 把它编码写盘。
    The raw frames one arm collects while it runs; run_production() fills it and save_frames()
    encodes and writes it.

    只存保留下来的原子（atom_index），坐标用 float32：它的舍入误差（约为坐标的 6e-8）远小于
    帧文件的量化台阶（盒子边长的 3e-5）。帧数由 run_production() 事先按 frame_indices 和 limit
    定好，所以占用的内存有上限。
    Only the kept atoms (atom_index) are stored, as float32: its rounding error (about 6e-8 of
    the coordinate) is far below the quantisation step of the frame file (3e-5 of the box edge).
    run_production() decides on the frames beforehand with frame_indices and `limit`, which
    bounds the memory used.
    """

    # 保留的原子在整个体系里的序号（frame_selection 的 "index"）。
    # Index of each kept atom in the whole system ("index" of frame_selection).
    atom_index: np.ndarray
    # 这条路径最多保留几帧：schema 1 是 FRAME_LIMIT，schema 2 是 FRAME_LIMIT_HEAVY
    # （frame_selection 的 "limit"）。
    # The largest number of frames this arm keeps: FRAME_LIMIT in schema 1, FRAME_LIMIT_HEAVY in
    # schema 2 ("limit" of frame_selection).
    limit: int = FRAME_LIMIT
    time_ps: list[float] = field(default_factory=list)  # 每帧的时间 / time of each frame (ps)
    box_nm: list[np.ndarray] = field(default_factory=list)  # 每帧的盒子边长 / box edges (nm)
    xyz_nm: list[np.ndarray] = field(default_factory=list)  # 每帧 (保留的原子数, 3) / per frame
    # 取帧出过错时的原因；不是 None 就不再取帧，这条路径也不写进帧文件。
    # The reason once reading a frame has failed; when it is not None no further frame is read
    # and the arm is left out of the frame file.
    problem: str | None = None


def record_frame(sim: cc.Sim, frames: FrameBuffer, time_ps: float, keep: bool) -> None:
    """在计时之外读一次坐标；keep 为真时把这一帧存进 frames。永远不抛出异常。
    Read the positions once, outside the timed section; with keep true the frame is stored in
    `frames`. Never raises.

    每个记录间隔都读一次，不管这一帧留不留：这样所有间隔在计时之外做的事完全相同，间隔的耗时
    序列里不会混进"有的间隔后面多读了一次坐标"这种差别。出任何错都只打印一行、记下原因、停止
    取帧：帧文件是给演示网页的，不能让它决定一次测量的成败。
    The positions are read in every report interval, whether or not the frame is kept: all
    intervals then do exactly the same outside the timed section, and the series of interval
    times cannot pick up a difference between intervals that were and were not followed by a
    read. Any error prints one line, records the reason and stops the recording: the frame file
    serves the demo page and must never decide the outcome of a measurement.

    参数 / Args:
        sim: 正在跑的模拟。 / The running simulation.
        frames: 收集帧的缓冲；problem 已经有值时什么都不做。
            The buffer that collects the frames; nothing is done once its problem is set.
        time_ps: 这一帧的时间 (ps)，从预热结束算起。
            Time of this frame (ps), counted from the end of the warm-up.
        keep: 这一帧是否保留。 / Whether this frame is kept.

    副作用 / Side effects:
        从 GPU 取一次坐标；出错时通过 cc.say 打印一条消息。
        Reads the positions from the GPU once; prints one message through cc.say on an error.
    """
    if frames.problem is not None:
        return
    try:
        # 不要求 OpenMM 把分子折回盒子：编码时的 centre_and_wrap() 和 centre_whole_molecules()
        # 对任意的周期镜像都给出同样的结果。
        # OpenMM is not asked to wrap the molecules into the box: centre_and_wrap() and
        # centre_whole_molecules(), which place a frame when it is encoded, give the same result
        # for any periodic images.
        state = sim.context.getState(getPositions=True)
        if not keep:
            return
        box = box_lengths_nm(
            state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        )
        xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        frames.xyz_nm.append(xyz[frames.atom_index].astype(np.float32))
        frames.box_nm.append(box)
        frames.time_ps.append(time_ps)
    except Exception as err:  # noqa: BLE001
        # 所有异常都接住（插件的 SWIG 包装抛出的就是普通的 Exception）。
        # Everything is caught (the plugin's SWIG wrapper raises plain Exception).
        frames.problem = "%s: %s" % (type(err).__name__, err)
        cc.say(
            "取帧失败（%s）：这条路径不再取帧，演示网页的帧文件里不会有它。模拟和计时不受影响。"
            % frames.problem,
            "reading a frame failed (%s): no further frame is read for this arm and the frame "
            "file of the demo page will not contain it. The simulation and its timing are not "
            "affected." % frames.problem,
        )


def run_production(
    sim: cc.Sim,
    topology: app.Topology,
    steps: int,
    report_steps: int,
    csv_path: str,
    dcd_path: str | None = None,
    frames: FrameBuffer | None = None,
) -> dict[str, Any]:
    """在 sim 上跑 steps 步成品模拟，每 report_steps 步记录一次观测量；返回计时和后一半轨迹的统计量。
    Run `steps` production steps on `sim`, recording the observables every `report_steps` steps;
    returns the timing and the statistics over the second half of the run.

    顺序：
      1. 第一步：step(1) 加一次能量读取，单独计时（first_use_seconds）。插件的力把设备上的初始化
         推迟到第一次使用，所以这一步里有它；原版 OpenMM 的这一步照同样的方式计时。
      2. 预热：其余的 cc.WARMUP_STEPS - 1 步加一次能量读取，单独计时（warmup_seconds），不记录。
      3. 成品模拟：循环"step(n) -> 读观测量 -> 写一行 CSV（-> 写一帧 DCD）（-> 取一次坐标）"。
    CSV 的 time_ps 从预热结束算起，第一行在第 report_steps 步之后。
    Order:
      1. first use: step(1) plus one energy read-out, timed on its own (first_use_seconds). The
         plugin's force defers its set-up on the device to its first use, so that set-up happens
         in this step; for stock OpenMM the same step is timed in the same way.
      2. warm-up: the remaining cc.WARMUP_STEPS - 1 steps plus one energy read-out, timed on
         their own (warmup_seconds) and not recorded.
      3. production: the loop "step(n) -> read the observables -> write one CSV row (-> write
         one DCD frame) (-> read the positions once)".
    time_ps in the CSV counts from the end of the warm-up; the first row comes after report_steps
    steps.

    成品模拟里计时的只有 step(n) 和紧跟着的观测量读取；写 CSV、写 DCD、取坐标都不计入。每个间隔
    的耗时都保留下来。这样得到的 ns/day 含记录开销，而且每个记录间隔调用一次 step()（见循环里的
    注释），所以总量的键名带 including_reporting。
    In production only step(n) and the read-out of the observables that follows are timed;
    writing the CSV, writing the DCD and reading the positions are not. The time of every
    interval is kept. The resulting ns/day includes the cost of reporting, with one step() call
    per report interval (see the comment inside the loop), hence "including_reporting" in the key
    of the total.

    参数 / Args:
        sim: create_simulation() 建好的模拟。本函数推进它，但不关闭它。
            The simulation from create_simulation(). It is advanced here, not closed.
        topology: 体系的拓扑，只在写 DCD 时使用。
            The topology of the system; used for the DCD only.
        steps: 成品模拟的步数，>= 1；每步 cc.TIMESTEP_FS fs。
            Number of production steps, >= 1; cc.TIMESTEP_FS fs each.
        report_steps: 相邻两次记录之间的步数，>= 1。steps 不是它的整数倍时，最后一段照剩下的
            步数跑。
            Steps between two records, >= 1. When `steps` is not a multiple of it, the last
            interval runs the steps that remain.
        csv_path: 要写的 CSV 文件；已有的同名文件被覆盖。
            The CSV file to write; an existing file of that name is overwritten.
        dcd_path: 要写的 DCD 轨迹（每次记录一帧，坐标折回盒子内）；None 表示不写。
            The DCD trajectory to write (one frame per record, wrapped into the box); None for
            no trajectory.
        frames: 给演示网页收集帧的缓冲；None 表示不取帧。给了它，每个记录间隔在计时之外读一次
            坐标，其中至多 frames.limit 帧（均匀抽取）存进缓冲。取帧出错不会让本函数失败（见
            record_frame）。
            The buffer that collects frames for the demo page; None for no frames. With it the
            positions are read once per report interval, outside the timed section, and at most
            frames.limit of those frames (evenly spaced) are stored in the buffer. A failing read
            cannot make this function fail (see record_frame).

    返回 / Returns:
        字典 / a dict:
            steps                            int，成品模拟的步数 / production steps
            wall_seconds                     float，各间隔计时到的秒数之和
                                             the seconds timed for the intervals, summed
            ns_per_day_including_reporting   float，steps 步的模拟时间除以 wall_seconds (ns/day)
                                             simulated time of `steps` over wall_seconds (ns/day)
            interval_ms_per_step, n_intervals, ns_per_day_p50, ns_per_day_p05, ns_per_day_p95
                                             interval_speed() 的返回值：每个间隔的耗时和间隔速度的
                                             百分位数
                                             the return value of interval_speed(): the time of
                                             every interval and percentiles of the interval speeds
            timed_window_unix                [开始, 结束]，Unix 秒：第一个间隔开始计时到最后一个
                                             间隔停表。区间里也包含间隔之间不计时的那一小段（写
                                             CSV、取坐标）；它用来在 GPU 采样里划出"负载下"的样本
                                             [start, end] in Unix seconds: from the start of the
                                             first timed interval to the end of the last. The
                                             short untimed stretches between intervals (CSV,
                                             positions) lie inside it; it marks the samples
                                             "under load" in the GPU sampling
            first_use_seconds                float，第一步加一次能量读取用的秒数
                                             seconds of the first step plus one energy read-out
            warmup_seconds                   float，其余预热步加一次能量读取用的秒数
                                             seconds of the remaining warm-up steps plus one
                                             energy read-out
            temperature_k (K), density_g_ml (g/mL), potential_kj_mol (kJ/mol)
                                             各是 mean_and_errors() 的返回值，对后一半的记录求得
                                             the return value of mean_and_errors() each, over the
                                             second half of the records
            samples                          int，后一半的记录条数 / records in the second half

    抛出 / Raises:
        FloatingPointError: 某次记录的观测量不是有限的数，也就是轨迹发散了。立刻停下，不再往下
            跑：这样的一条路径不能进统计量。消息里有时间和那一组观测量。
            An observable of a record is not finite, i.e. the trajectory diverged. The run stops
            at once: such an arm must not reach the statistics. The message carries the time and
            the observables of that record.
        Exception: step() 或 getState() 抛出的异常原样传出。
            Whatever step() or getState() raises propagates unchanged.

    副作用 / Side effects:
        推进 sim（使用 GPU）；写 csv_path，以及给了 dcd_path 时写它；给了 frames 时往里追加帧。
        出错时 DCD 文件也会被关闭，已经写出的 CSV 行留在磁盘上。
        Advances `sim` (uses the GPU); writes csv_path and, when given, dcd_path; appends frames
        to `frames` when given. On an error the DCD file is closed as well, and the CSV rows
        already written stay on disk.
    """
    rows: list[dict[str, float]] = []
    interval_seconds: list[float] = []
    interval_steps: list[int] = []
    # 记录间隔的个数事先就知道，所以保留哪些帧也可以事先定好：缓冲里最多 frames.limit 帧，占用的
    # 内存和轨迹的长度无关。
    # The number of report intervals is known beforehand, and so is the choice of the frames to
    # keep: the buffer holds at most frames.limit frames, whatever the length of the trajectory.
    kept_frames: set[int] = set()
    if frames is not None:
        kept_frames = set(frame_indices(math.ceil(steps / report_steps), frames.limit))
    handle = open(dcd_path, "wb") if dcd_path else None
    try:
        dcd = None
        if handle is not None:
            dcd = app.DCDFile(
                handle, topology, cc.TIMESTEP_FS * unit.femtoseconds, interval=report_steps
            )
        # 第一步单独计时。插件的力把设备上的初始化推迟到第一次使用（上游测试
        # upstream/plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend
        # selection) is deferred to first use"），所以这部分初始化不在"建 Context 用了多久"里，
        # 要把第一步也记下来：每次运行把它记成结果文件里的 first_use_seconds，它在你的 GPU
        # 上是多少，由你自己的结果回答。读一次能量是为了等 GPU 把这一步真正算完再停表。
        # The first step is timed on its own. The plugin's force defers its set-up on the device
        # to its first use (a comment in upstream/plugins/openmm/tests/test_compact_policy.py:
        # "Device setup (and backend selection) is deferred to first use"), so the time to build
        # the Context does not contain that set-up; the first step has to be recorded as well.
        # Every run stores it as first_use_seconds in its results file; what it is on your GPU is
        # for your own results to say. The energy read-out makes the clock wait until the GPU has
        # really finished the step.
        t0 = time.perf_counter()
        sim.integrator.step(1)
        sim.context.getState(getEnergy=True)
        first_use_seconds = time.perf_counter() - t0
        # 预热（其余的 cc.WARMUP_STEPS - 1 步）：越过启动阶段的瞬态和 GPU 升频（"GPU clock ramp" 是
        # 上游自己的说法：upstream/plugins/openmm/samples/solvated_systems/sample.py 给预热的
        # 注释是 "Warmup (GPU clock ramp + JIT)"；另见 cc.WARMUP_STEPS 的注释）。不写进 CSV，CSV 的
        # 时间从预热结束算起。随后读一次能量，等 GPU 把预热真正算完，再开始成品模拟。
        # Warm-up (the remaining cc.WARMUP_STEPS - 1 steps): gets past the start-up transients
        # and the GPU clock ramp ("GPU clock ramp" is upstream's own wording: the comment on the
        # warm-up in upstream/plugins/openmm/samples/solvated_systems/sample.py reads "Warmup
        # (GPU clock ramp + JIT)"; see also the comment on cc.WARMUP_STEPS). It is not written to
        # the CSV, whose time axis starts when it ends. The energy read-out that follows waits
        # for the GPU to really finish the warm-up before production starts.
        t0 = time.perf_counter()
        if cc.WARMUP_STEPS > 1:
            sim.integrator.step(cc.WARMUP_STEPS - 1)
        sim.context.getState(getEnergy=True)
        warmup_seconds = time.perf_counter() - t0
        done = 0
        # time.time() 是墙钟时间，nvidia-smi 给每个样本打的时间戳也是，所以这两个时刻能在 GPU
        # 采样里划出成品模拟的区间；间隔本身用 perf_counter 计时（单调、分辨率高）。
        # time.time() is wall-clock time, and so are the timestamps nvidia-smi puts on its
        # samples; these two instants therefore mark the production section in the GPU sampling.
        # The intervals themselves are timed with perf_counter (monotonic, high resolution).
        window_start = window_end = time.time()
        with open(csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(CSV_COLUMNS)
            while done < steps:
                n = min(report_steps, steps - done)
                # 计时范围：一次 step(n) 加一次观测量读取，不含写 CSV / DCD、取坐标。GPU 是异步
                # 执行的：读观测量（getState(getEnergy=True)）会等它把这 n 步算完，所以停表时这
                # n 步确实做完了。这里每个记录间隔调用一次 step()，而按上游源码（upstream/plugins/
                # openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu 里
                # executeSteps() 上方的注释 "Graphs live for ONE step(n) call"），整步 CUDA graph
                # 只在一次 step(n) 调用内有效：插件用到它的时候，每次调用都要重新捕获。
                # demo2 用长的、不间断的 step() 块计时，才是严格的速度对比。
                # Timed: one step(n) call plus one read-out of the observables; writing the CSV /
                # DCD and reading the positions are outside. The GPU runs asynchronously: the
                # read-out (getState(getEnergy=True)) waits for it to finish these n steps, so
                # they are really done when the clock is read. step() is called once per report
                # interval here, and according to the upstream source (the comment "Graphs live
                # for ONE step(n) call" above executeSteps() in upstream/plugins/openmm/cpp/
                # platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu) a whole-step CUDA
                # graph lives for one step(n) call: where the plugin uses one, it is captured
                # anew in every call. demo2 times long uninterrupted step() blocks and is the
                # rigorous speed comparison.
                t0 = time.perf_counter()
                sim.integrator.step(n)
                obs = cc.observables(sim)
                interval_seconds.append(time.perf_counter() - t0)
                window_end = time.time()
                interval_steps.append(n)
                done += n
                time_ps = done * cc.TIMESTEP_FS * 1e-3
                # 发散的轨迹到此为止：非有限的观测量不能进统计量，更不能进两条路径的对比。
                # A diverged trajectory stops here: an observable that is not finite must not
                # reach the statistics, let alone the comparison of the two arms.
                if not all(math.isfinite(value) for value in obs.values()):
                    raise FloatingPointError(
                        "the trajectory diverged: non-finite observables at %.3f ps (%s)"
                        % (time_ps, ", ".join("%s=%r" % item for item in sorted(obs.items())))
                    )
                rows.append(obs)
                writer.writerow(["%.3f" % time_ps] + ["%.6f" % obs[key] for key in CSV_COLUMNS[1:]])
                if dcd is not None:
                    # 每一帧都带上当时的盒子：NPT 下盒子逐帧变化。
                    # Every frame carries its own box: under NPT the box changes frame by frame.
                    state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
                    dcd.writeModel(
                        state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors()
                    )
                if frames is not None:
                    record_frame(sim, frames, time_ps, keep=len(rows) - 1 in kept_frames)
    finally:
        # 出错时也要关掉 DCD 文件，否则已写的帧可能留在缓冲区里。
        # Close the DCD file on an error as well; frames already written could otherwise stay in
        # the buffer.
        if handle is not None:
            handle.close()

    # 只用后一半做平均：共同起点是在原版 OpenMM 上用 2 fs 步长平衡出来的，前一半留给体系适应
    # 这条路径自己的积分器和 4 fs 步长。"一半"是这里取的惯例，不是从数据里测出来的平衡时间；
    # 记录条数为奇数时，多出的一条算在后一半。
    # Average over the second half only: the common start was equilibrated on stock OpenMM with a
    # 2 fs step, and the first half is left for the system to adapt to this arm's own integrator
    # and its 4 fs step. "Half" is a convention chosen here, not an equilibration time measured
    # from the data; with an odd number of records the extra one falls into the second half.
    half = rows[len(rows) // 2 :]
    wall = sum(interval_seconds)
    return {
        "steps": steps,
        "wall_seconds": wall,
        "ns_per_day_including_reporting": steps * cc.TIMESTEP_FS * 1e-6 / wall * 86400.0,
        **interval_speed(interval_seconds, interval_steps),
        "timed_window_unix": [window_start, window_end],
        "first_use_seconds": first_use_seconds,
        "warmup_seconds": warmup_seconds,
        "temperature_k": mean_and_errors([row["temperature_k"] for row in half]),
        "density_g_ml": mean_and_errors([row["density_g_ml"] for row in half]),
        "potential_kj_mol": mean_and_errors([row["potential_kj_mol"] for row in half]),
        "samples": len(half),
    }


def run_arm(
    engine: str,
    start: cc.StartState,
    nv: cc.NvModule,
    plat: cc.Plat,
    topology: app.Topology,
    args: argparse.Namespace,
    steps: int,
    report_steps: int,
    out_dir: str,
    save_final_pdb: bool,
    frames: FrameBuffer | None = None,
) -> dict[str, Any]:
    """跑完一条路径并返回它的结果：等 GPU 空闲 -> 建 Context -> 成品模拟（同时采样 GPU）-> 存最后
    一帧 -> 释放 Context -> 再检查一次 GPU。
    Run one arm and return its result: wait for a quiet GPU, build the Context, run production
    while sampling the GPU, save the last frame, release the Context, check the GPU once more.

    参数 / Args:
        engine: "off" 或 "on"。 / "off" or "on".
        start: 两条路径共用的起点。 / The start shared by both arms.
        nv: 插件模块、模拟器，或只跑 OFF 时的占位对象。
            The plugin module, the simulator, or the stand-in object of an OFF-only run.
        plat: 平台及其属性。 / The platform and its properties.
        topology: 体系的拓扑，写 DCD 和 PDB 时使用。
            The topology of the system, for the DCD and the PDB.
        args: 命令行选项；这里用到 ensemble、seed、stock_deterministic、trajectory、wait_quiet_s。
            The command-line options; ensemble, seed, stock_deterministic, trajectory and
            wait_quiet_s are used here.
        steps: 成品模拟的步数。 / Number of production steps.
        report_steps: 记录间隔（步）。 / Report interval in steps.
        out_dir: 输出目录，绝对路径，必须已经存在。
            The output directory: an absolute path that must exist already.
        save_final_pdb: 是否把最后一帧存成 demo1_final_<engine>.pdb。
            Whether the last frame is saved as demo1_final_<engine>.pdb.
        frames: 给演示网页收集帧的缓冲，原样交给 run_production()；None 表示不取帧。
            The buffer that collects frames for the demo page, handed to run_production() as it
            is; None for no frames.

    返回 / Returns:
        run_production() 的字典，另加这些键 / the dict of run_production() plus these keys:
            context_seconds   float，create_simulation() 用的秒数：反序列化 System、预检查、创建
                              Context、载入起点。插件推迟到第一步的那部分初始化不在这里，在
                              first_use_seconds 里
                              seconds create_simulation() took: deserialising the System, the
                              pre-checks, creating the Context and loading the start state. The
                              part of the set-up the plugin defers to the first step is not in
                              it but in first_use_seconds
            gpu               cc.GpuSampler.summary(window=timed_window_unix)：整块 GPU 的显存、
                              温度、功耗、利用率、时钟和降频标志，"负载下"的统计取自成品模拟的
                              区间；没有 nvidia-smi 时是 {}
                              memory, temperature, power, utilisation, clock and throttle flags
                              of the whole GPU, with the "under load" statistics taken from the
                              production section; {} without nvidia-smi
            host              cc.host_snapshot()，建 Context 之前取：系统负载和 CPU 探针
                              cc.host_snapshot() taken before the Context is built: load average
                              and the CPU canary
            gpu_quiet_check   {"before": cc.wait_for_quiet_gpu() 的返回值, "after":
                              cc.gpu_quiet_state() 的返回值}
                              {"before": the return value of cc.wait_for_quiet_gpu(), "after":
                              that of cc.gpu_quiet_state()}
            disturbed         bool | None，cc.disturbed_verdict(before, after)：任何一次检查看到
                              别的任务是 True；两次都安静是 False；无法判断是 None。运行过程中
                              不检查
                              cc.disturbed_verdict(before, after): True when either check saw
                              another job, False when both found the GPU quiet, None when that
                              cannot be told. Nothing is checked during the run
            quiet_check_unavailable
                              bool，两次检查里是否有一次做不了（nvidia-smi 没有回答）
                              whether one of the two checks could not be made (nvidia-smi did
                              not answer)
            csv               这条路径的 CSV 文件名，相对于 JSON 所在的目录
                              file name of this arm's CSV, relative to the directory of the JSON

    抛出 / Raises:
        create_simulation() 和 run_production() 的任何异常都原样抛出。Context 已经建好的话，抛出
        之前会先释放它。
        Every exception of create_simulation() and run_production() propagates unchanged. A Context
        that was already built is released first.

    副作用 / Side effects:
        先删掉 out_dir 里这条路径上一次运行留下的 CSV / DCD / PDB，再写新的；最多等待
        args.wait_quiet_s 秒（受整个进程的等待预算限制）；使用 GPU；跑完后的检查要读几次
        nvidia-smi。
        Removes the CSV / DCD / PDB that an earlier run of this arm left in out_dir, then writes
        the new ones; waits for up to args.wait_quiet_s seconds (within the wait budget of the
        whole process); uses the GPU; the check after the run takes a few readings of nvidia-smi.
    """
    csv_name = "demo1_%s.csv" % engine
    csv_path = os.path.join(out_dir, csv_name)
    want_dcd = bool(args.trajectory) and engine == "on"
    dcd_path = os.path.join(out_dir, "demo1_on.dcd") if want_dcd else None
    pdb_path = os.path.join(out_dir, "demo1_final_%s.pdb" % engine) if save_final_pdb else None
    # 先删掉这条路径上一次运行留下的同名文件。它们本来就会被这次运行覆盖；提前删掉，是为了
    # 这次运行中途失败时，目录里不会留着上一次的文件冒充这一次的结果。
    # Remove what an earlier run of this arm left under the same names. This run would overwrite
    # those files anyway; removing them first means that a run failing half-way cannot leave the
    # previous run's files posing as this run's results.
    for stale in (csv_path, dcd_path, pdb_path):
        if stale and os.path.exists(stale):
            os.remove(stale)

    # GPU 上有别的任务时测到的速度没有意义（两个任务分用同一块 GPU，各自分到多少随时在变）。
    # 所以先等它空下来；等不到就照跑，结果由下面的
    # disturbed 标记。检查必须放在创建 Context 之前：nvidia-smi 的利用率是整块 GPU 的，本进程
    # 一旦有了自己的 Context，就分不清负载是谁的。等待的时间记在整个进程的预算上（main() 里的
    # cc.set_quiet_wait_budget），预算用完之后这里只检查、不再等。模拟器只检查一次、不等待：
    # 模拟运行本来就不是测量。
    # A speed measured while another job uses the GPU means nothing (the two jobs share one
    # device, and the share of each changes from moment to moment). So wait for a quiet GPU
    # first; if it does not become quiet, run anyway and let
    # `disturbed` below flag the result. The check has to precede the Context creation:
    # nvidia-smi reports the utilisation of the whole device, and once this process holds a
    # Context of its own the load can no longer be attributed. The time waited is charged to the
    # budget of the whole process (cc.set_quiet_wait_budget in main()); with the budget used up
    # the GPU is checked here but no longer waited for. The simulator is checked once without
    # waiting: a simulated run is not a measurement in the first place.
    gpu_index = cc.smi_index(plat)
    wait_s = 0.0 if cc.is_simulator(nv) else args.wait_quiet_s
    before = cc.wait_for_quiet_gpu(gpu_index, wait_s)
    # CPU 一侧的状态也在开跑前记一次：别的进程占着 CPU 时，Python 一侧的开销（每个记录间隔一次
    # step() 调用和一次读取）会变慢，而这在 GPU 的读数里看不出来。
    # The state of the CPU side is recorded before the run as well: with other processes on the
    # CPU the Python side of an interval (one step() call and one read-out) gets slower, which
    # the GPU readings cannot show.
    host = cc.host_snapshot()
    t0 = time.perf_counter()
    sim = create_simulation(
        start, engine, nv, plat, args.ensemble, args.seed, args.stock_deterministic
    )
    context_seconds = time.perf_counter() - t0
    try:
        # 采样器包住第一步、预热和成品模拟。summary() 拿到成品模拟的区间（timed_window_unix），
        # "负载下"的统计只用落在区间里的样本，所以第一步和预热期间的读数不会混进去。按利用率
        # 门槛（cc.GpuSampler.LOAD_UTILIZATION_PCT）划分只是 summary() 的后备：利用率的读数说明
        # 不了一个样本属于哪个阶段，成品模拟的区间可以。
        # The sampler spans the first step, the warm-up and production. summary() is given the
        # production section (timed_window_unix) and takes its "under load" statistics from the
        # samples inside it, so the readings taken during the first step and the warm-up stay
        # out. Splitting by the utilisation threshold (cc.GpuSampler.LOAD_UTILIZATION_PCT) is
        # only the fallback of summary(): a utilisation reading does not say which phase a sample
        # belongs to, the production section does.
        with cc.GpuSampler(gpu_index) as sampler:
            summary = run_production(sim, topology, steps, report_steps, csv_path, dcd_path, frames)
        summary["context_seconds"] = context_seconds
        summary["gpu"] = sampler.summary(window=tuple(summary["timed_window_unix"]))
        summary["host"] = host
        summary["csv"] = csv_name
        if pdb_path:
            # 最后一帧先折回盒子里（enforcePeriodicBox 把每个分子的中心移进同一个盒子），用看图
            # 软件打开时分子不会散落在各个周期镜像里。
            # The last frame is wrapped into the box first (enforcePeriodicBox moves the centre of
            # every molecule into one and the same cell), so that a viewer does not show the
            # molecules scattered over periodic images.
            state = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
            with open(pdb_path, "w") as fh:
                app.PDBFile.writeFile(topology, state.getPositions(), fh)
    finally:
        # 无论成功还是失败都释放 Context：下一条路径需要这块显存。
        # Release the Context on success and on failure alike: the next arm needs the GPU memory.
        sim.close()
    # 跑完后的检查，必须等 Context 释放之后再做（理由同开跑前的检查）。一个在这条路径跑到一半时
    # 才启动的任务，开跑前的检查看不到；只要它到这时还在算，这一次就能看到。
    # cc.gpu_quiet_state() 从不抛出异常，nvidia-smi 答不上来时它的 "quiet" 是 None。
    # The check after the run, made only once the Context is released (for the reason given at
    # the check before the run). A job that started half-way through this arm is invisible to the
    # check before the run; this one sees it, provided it is still computing by now.
    # cc.gpu_quiet_state() never raises; its "quiet" is None when nvidia-smi cannot answer.
    after = cc.gpu_quiet_state(gpu_index)
    summary["gpu_quiet_check"] = {"before": before, "after": after}
    summary["disturbed"] = cc.disturbed_verdict(before, after)
    summary["quiet_check_unavailable"] = before.get("quiet") is None or after.get("quiet") is None
    return summary


def start_frames_document(
    path: str, topology: app.Topology
) -> tuple[dict[str, Any], np.ndarray] | None:
    """为这次运行准备帧文件：删掉上一次运行留下的文件，返回还没有任何路径的文档和要保留的原子。
    Prepare the frame file of this run: remove the file an earlier run left and return the
    document, still without any arm, together with the atoms to keep.

    先删旧文件，是为了这次运行写不出帧文件时，目录里不会留着上一次的帧冒充这一次的。永远不抛出
    异常：出任何错都只打印一行并返回 None，这次运行就不取帧。
    The old file is removed first, so that a run that cannot write its frame file does not leave
    the previous run's frames posing as its own. Never raises: any error prints one line and
    returns None, and the run then records no frames.

    参数 / Args:
        path: 帧文件的路径（输出目录里的 FRAMES_FILE）。
            The path of the frame file (FRAMES_FILE in the output directory).
        topology: 体系的拓扑。 / The topology of the system.

    返回 / Returns:
        (文档, 原子序号)。文档带着 schema、selection、atoms、bonds_solute 和空的 arms（结构见
        本文件开头）；用哪个 schema 由 frame_selection() 按体系决定。原子序号是它的 "index"，
        一维整数数组。失败时是 None。
        (document, atom index). The document carries schema, selection, atoms, bonds_solute and an
        empty arms (see the layout in the module header); frame_selection() chooses the schema
        from the system. The atom index is its "index" as a one-dimensional integer array. None
        on failure.

    副作用 / Side effects:
        删除 path（如果存在）；失败时通过 cc.say 打印一条消息。
        Removes path when it exists; prints one message through cc.say on failure.
    """
    try:
        if os.path.exists(path):
            os.remove(path)
        selection = frame_selection(topology)
        document = {
            "schema": selection["schema"],
            "selection": selection["selection"],
            "atoms": selection["atoms"],
            "bonds_solute": selection["bonds_solute"],
            "arms": {},
        }
        return document, np.asarray(selection["index"], dtype=int)
    except Exception as err:  # noqa: BLE001
        cc.say(
            "帧文件准备失败（%s: %s）：这次运行不给演示网页取帧。模拟和计时不受影响。"
            % (type(err).__name__, err),
            "preparing the frame file failed (%s: %s): this run records no frames for the demo "
            "page. The simulation and its timing are not affected." % (type(err).__name__, err),
        )
        return None


def frame_limit_of(document: dict[str, Any]) -> int:
    """一份帧文档每条路径最多保留几帧：schema 2 是 FRAME_LIMIT_HEAVY，其余是 FRAME_LIMIT。
    The largest number of frames per arm of a frame document: FRAME_LIMIT_HEAVY for schema 2,
    FRAME_LIMIT otherwise.

    参数 / Args:
        document: start_frames_document() 返回的文档；只读它的 "schema"。
            The document returned by start_frames_document(); only its "schema" is read.
    """
    return FRAME_LIMIT_HEAVY if document.get("schema") == FRAMES_SCHEMA_HEAVY else FRAME_LIMIT


def save_frames(path: str, document: dict[str, Any], engine: str, frames: FrameBuffer) -> bool:
    """把一条路径的帧编码进文档并重写帧文件；返回这条路径是否写进去了。永远不抛出异常。
    Encode the frames of one arm into the document and rewrite the frame file; returns whether the
    arm went in. Never raises.

    每条路径跑完就调用一次，所以只跑完 OFF 时文件里只有 OFF，网页已经可以播放它。取帧中途出过错
    （frames.problem）或一帧都没有时不写这条路径；编码或写盘出错时打印一行，文档里也不留这条
    路径的半成品。文档是 schema 2 时，把它的 bonds_solute 交给 encode_frames()：分子沿着这些键
    接完整，而不是逐个原子折回。
    Called as each arm finishes, so with OFF alone finished the file holds OFF alone and the page
    can already play it. An arm whose recording failed half-way (frames.problem) or that has no
    frame is not written; an error while encoding or writing prints one line, and no half-made
    record of the arm stays in the document. For a schema-2 document its bonds_solute goes to
    encode_frames(): the molecules are made whole along these bonds instead of being wrapped atom
    by atom.

    参数 / Args:
        path: 帧文件的路径。 / The path of the frame file.
        document: start_frames_document() 返回的文档；它的 "arms" 在这里被更新。
            The document returned by start_frames_document(); its "arms" is updated here.
        engine: "off" 或 "on"。 / "off" or "on".
        frames: 这条路径收集到的帧。 / The frames this arm collected.

    副作用 / Side effects:
        用 cc.write_json() 原子地重写 path；出错时通过 cc.say 打印一条消息。
        Rewrites path atomically with cc.write_json(); prints one message through cc.say on an
        error.
    """
    if frames.problem is not None or not frames.xyz_nm:
        return False
    try:
        whole = document["schema"] == FRAMES_SCHEMA_HEAVY
        document["arms"][engine] = encode_frames(
            frames.time_ps,
            frames.box_nm,
            frames.xyz_nm,
            document["atoms"]["solute"],
            limit=frames.limit,
            bonds=document["bonds_solute"] if whole else None,
        )
        cc.write_json(path, document)
        return True
    except Exception as err:  # noqa: BLE001
        document["arms"].pop(engine, None)
        cc.say(
            "%s 的帧没有写进帧文件（%s: %s）。模拟结果不受影响。"
            % (ARM_LABELS[engine], type(err).__name__, err),
            "the frames of %s were not written to the frame file (%s: %s). The results of the "
            "simulation are not affected." % (ARM_LABELS[engine], type(err).__name__, err),
        )
        return False


def auto_system_spec() -> str:
    """ "auto" 代表的体系规格：benzene:3.2；没装 openff-toolkit / openmmforcefields 时是 water:3.2。
    The system spec "auto" stands for: benzene:3.2, or water:3.2 without openff-toolkit /
    openmmforcefields.

    两个 import 只用来探测这两个包在不在：苯需要它们来参数化，纯水盒子只需要 OpenMM。
    The two imports only probe for the packages: benzene needs them for its parameters, a pure
    water box needs nothing beyond OpenMM.

    副作用 / Side effects:
        退到纯水盒子时通过 cc.say 打印一条消息。
        Prints one message through cc.say when it falls back to the pure water box.
    """
    try:
        import openff.toolkit  # noqa: F401
        import openmmforcefields  # noqa: F401
    except ImportError:
        cc.say(
            "没有找到 openff-toolkit / openmmforcefields，改用纯水盒子。",
            "openff-toolkit / openmmforcefields not found; using a pure water box.",
        )
        return "water:3.2"
    return "benzene:3.2"


def build_requested_system(requested: str | None) -> tuple[str, cc.Built]:
    """按 --system 建体系，返回 (实际用的规格, 建好的体系)。
    Build the system --system asks for; returns (the spec really used, the system that was built).

    三种情况：
      * requested 是 None（命令行上没有给 --system）：先试 DEFAULT_SYSTEM。它建不出来时（最常见
        的原因是 data/ 里的文件不在）打印一行说明，原因也在里面，然后改用 FALLBACK_SYSTEM。
        这里接住所有异常：默认值的作用是让 demo 在任何一台机器上都能跑起来，而实际用了哪个体系
        总是打印出来、写进 JSON（system、settings.system_spec 和 reproduce 命令）。
      * requested 是 "auto"：auto_system_spec() 给出的小体系。
      * 其他：原样交给 cupo_targets.build_system()。用户点名要的体系不会被悄悄换掉，建不出来时
        异常直接抛出。
    Three cases:
      * requested is None (--system was not given): DEFAULT_SYSTEM is tried first. When it
        cannot be built (most often because the files under data/ are missing), one line says so
        and gives the reason, and FALLBACK_SYSTEM is used instead. Every exception is caught
        here: the point of a default is that the demo starts on any machine, and which system
        was really used is always printed and written to the JSON (system, settings.system_spec
        and the reproduce command).
      * requested is "auto": the small system auto_system_spec() names.
      * anything else goes to cupo_targets.build_system() as it is. A system the user asked for
        by name is never silently replaced; when it cannot be built, the exception propagates.

    参数 / Args:
        requested: --system 的值；None 表示没有给。 / The value of --system; None when not given.

    返回 / Returns:
        (spec, built)：spec 是能重建这个体系的规格（不会是 None 或 "auto"），built 是
        cupo_targets.build_system(spec) 的返回值。
        (spec, built): spec is the spec that rebuilds this system (never None or "auto"), built
        the return value of cupo_targets.build_system(spec).

    抛出 / Raises:
        cupo_targets.build_system() 的任何异常，默认体系的那一次尝试除外。
        Whatever cupo_targets.build_system() raises, except for the attempt at the default
        system.

    副作用 / Side effects:
        读 data/ 里的文件或现场搭建体系（只用 CPU）；退回时通过 cc.say 打印一条消息。
        Reads the files under data/ or builds the system on the spot (CPU only); prints one
        message through cc.say on a fallback.
    """
    if requested is None:
        try:
            return DEFAULT_SYSTEM, cupo_targets.build_system(DEFAULT_SYSTEM)
        except Exception as err:  # noqa: BLE001
            reason = "%s: %s" % (type(err).__name__, str(err)[:300])
            cc.say(
                "默认体系 %s 建不出来（%s），改用原来的默认体系（--system %s）。"
                % (DEFAULT_SYSTEM, reason, FALLBACK_SYSTEM),
                "the default system %s cannot be built (%s); falling back to the former default "
                "(--system %s)." % (DEFAULT_SYSTEM, reason, FALLBACK_SYSTEM),
            )
            requested = FALLBACK_SYSTEM
    spec = auto_system_spec() if requested == "auto" else requested
    return spec, cupo_targets.build_system(spec)


def reproduce_options(
    args: argparse.Namespace, spec: str, simulate: bool, out_given: bool
) -> list[str]:
    """能重复这次运行的命令行选项：决定运行的选项全部明确写出，不依赖默认值。
    The command-line options that repeat this run: every option that defines the run is spelled
    out, independent of the defaults.

    总是写出：--system（实际用的规格；不写 "auto"，也不省略：两者的含义都取决于这台机器上有什么）、
    --engine、--ensemble、--ps、--report-ps、--equil-ps、--seed、--precision、--wait-quiet-s、
    --max-total-wait-s。用到了才写：--device-index、--stock-deterministic、--trajectory、--quick、
    --simulate，以及不是默认值的 --out。预热步数、步长这些不是选项，它们是 cupo_common 的常量，
    记在 JSON 的 settings 和 environment.code（代码指纹）里。
    Always written: --system (the spec really used; never "auto" and never left out, because
    what either means depends on what this machine has), --engine, --ensemble, --ps, --report-ps,
    --equil-ps, --seed, --precision, --wait-quiet-s, --max-total-wait-s. Written when used:
    --device-index, --stock-deterministic, --trajectory, --quick, --simulate and an --out that is
    not the default. The number of warm-up steps and the time step are not options; they are
    constants of cupo_common, recorded under settings and environment.code (the code
    fingerprints) in the JSON.

    参数 / Args:
        args: 解析后的命令行选项。--quick 的覆盖已经生效，所以写出的是实际用的值。
            The parsed command line. The --quick overrides are applied already, so the values
            written are the ones really used.
        spec: 实际用的体系规格（build_requested_system() 返回的那一个）。
            The system spec really used (the one build_requested_system() returned).
        simulate: 是否是模拟运行（--simulate 或 CUPO_SIMULATE=1）。
            Whether this is a simulated run (--simulate or CUPO_SIMULATE=1).
        out_given: 用户是否给了不同于默认值的 --out；为真时写出 args.out（此时已是绝对路径）。
            Whether the user gave an --out other than the default; when true args.out (an
            absolute path by now) is written.

    返回 / Returns:
        选项的列表，交给 cc.reproduce_command("demo1_simple_md.py", ...) 拼成一条命令。
        The list of options, for cc.reproduce_command("demo1_simple_md.py", ...) to join into one
        command.
    """
    options = ["--system", spec, "--engine", args.engine, "--ensemble", args.ensemble]
    options += ["--ps", repr(float(args.ps)), "--report-ps", repr(float(args.report_ps))]
    options += ["--equil-ps", repr(float(args.equil_ps))]
    options += ["--seed", str(args.seed), "--precision", str(args.precision)]
    options += ["--wait-quiet-s", repr(float(args.wait_quiet_s))]
    options += ["--max-total-wait-s", repr(float(args.max_total_wait_s))]
    if args.device_index is not None:
        options += ["--device-index", str(args.device_index)]
    if args.stock_deterministic:
        options.append("--stock-deterministic")
    if args.trajectory:
        options.append("--trajectory")
    if args.quick:
        options.append("--quick")
    if simulate:
        options.append("--simulate")
    if out_given:
        options += ["--out", str(args.out)]
    return options


def run_settings(
    args: argparse.Namespace,
    spec: str,
    steps: int,
    report_steps: int,
    equil_steps: int,
    reproduce: str,
    frame_limit: int = FRAME_LIMIT,
) -> dict[str, Any]:
    """写进 JSON 的 "settings"：实际模拟的长度，和决定这次运行的全部设置。
    The "settings" block of the JSON: the lengths actually simulated and every setting that
    defines this run.

    参数 / Args:
        args: 解析后的命令行选项（--quick 的覆盖已经生效）。
            The parsed command line (with the --quick overrides applied).
        spec: 实际用的体系规格。 / The system spec really used.
        steps: 成品模拟的步数。 / Number of production steps.
        report_steps: 记录间隔（步）。 / Report interval in steps.
        equil_steps: 预平衡的步数（每步 EQUIL_TIMESTEP_PS）。
            Steps of the pre-equilibration (EQUIL_TIMESTEP_PS each).
        reproduce: 能重复这次运行的命令（cc.reproduce_command 的返回值）。
            The command that repeats this run (the return value of cc.reproduce_command).
        frame_limit: 这次运行的帧文件每条路径最多保留几帧（frame_limit_of()）：小体系是
            FRAME_LIMIT，带蛋白质的体系是 FRAME_LIMIT_HEAVY。
            The largest number of frames per arm in the frame file of this run
            (frame_limit_of()): FRAME_LIMIT for a small system, FRAME_LIMIT_HEAVY for one with a
            protein.

    返回 / Returns:
        字典 / a dict:
            ps, report_ps, equil_ps    由整数步数换算回来的长度 (ps)：实际模拟的长度，--ps 不是
                                       步长的整数倍时和选项的值不同
                                       lengths (ps) converted back from the integer step counts:
                                       what was really simulated, which differs from the option
                                       when --ps is not a multiple of the time step
            timestep_fs, com_removal_every_steps, warmup_steps
                                       cupo_common 的常量 / constants of cupo_common
            system_spec, engine, seed, stock_deterministic, quick
                                       决定运行的选项 / the options that define the run
            wait_quiet_s, max_total_wait_s
                                       安静检查的两个上限 (s) / the two limits of the quiet check
            sem_blocks, frame_limit    SEM_BLOCKS，和参数 frame_limit / SEM_BLOCKS, and the
                                       argument frame_limit
            reproduce                 一条命令，在本项目目录里执行 / one command, to be run in
                                       this project's directory
    """
    return {
        "ps": steps * cc.TIMESTEP_FS / 1000.0,
        "report_ps": report_steps * cc.TIMESTEP_FS / 1000.0,
        "equil_ps": equil_steps * EQUIL_TIMESTEP_PS,
        "timestep_fs": cc.TIMESTEP_FS,
        "com_removal_every_steps": cc.COM_FREQUENCY,
        "warmup_steps": cc.WARMUP_STEPS,
        "system_spec": spec,
        "engine": args.engine,
        "seed": args.seed,
        "stock_deterministic": bool(args.stock_deterministic),
        "quick": bool(args.quick),
        "wait_quiet_s": args.wait_quiet_s,
        "max_total_wait_s": args.max_total_wait_s,
        "sem_blocks": SEM_BLOCKS,
        "frame_limit": frame_limit,
        "reproduce": reproduce,
    }


def wait_budget_exhausted(results: dict[str, dict[str, Any]]) -> bool:
    """是否有一条路径因为等待的预算用完而带着别的任务开跑。
    Whether an arm started with another job on the GPU because the wait budget was used up.

    判据：某条路径开跑前的检查说 GPU 不安静（quiet 为 False），同时返回的 budget_left_s 不大于
    0。只是等满了 --wait-quiet-s 而预算还有剩，不算；检查做不了（quiet 为 None）也不算。
    The criterion: the check before an arm reports a GPU that is not quiet (quiet is False) and
    a budget_left_s of 0 or less. Having waited the full --wait-quiet-s with budget left does
    not count, and neither does a check that could not be made (quiet is None).

    参数 / Args:
        results: {engine: run_arm() 的返回值}；只读每条路径的 gpu_quiet_check["before"]。
            {engine: return value of run_arm()}; only gpu_quiet_check["before"] of each arm is
            read.
    """
    for arm in results.values():
        before = arm.get("gpu_quiet_check", {}).get("before") or {}
        left = before.get("budget_left_s")
        if before.get("quiet") is False and left is not None and left <= 0.0:
            return True
    return False


def build_report(
    environment: dict[str, Any],
    built: cc.Built,
    ensemble: str,
    start: cc.StartState,
    settings: dict[str, Any],
    results: dict[str, dict[str, Any]],
    errors: dict[str, str],
) -> dict[str, Any]:
    """组装 demo1_simple_md.json 的内容（各键的含义见本文件开头"结构"一节）。
    Assemble the content of demo1_simple_md.json (the keys are explained under "layout" in the
    module header).

    每条路径结束后都调用一次，所以 results 里只有已经跑完的路径：ON 还没跑、被拒绝或失败时，
    results 里只有 "off"。有条件的键："comparison" 只在两条路径都跑完时出现（算不出来时换成
    "comparison_error"，里面是原因）；"errors" 只在 errors 非空时出现；
    "quiet_wait_budget_exhausted" 只在发生时出现。返回的字典直接引用 results 和 errors，没有
    复制。
    Called after every arm, so `results` holds the arms that have finished only: while ON has not
    run yet, or when it was refused or failed, `results` has "off" alone. Conditional keys:
    "comparison" appears only once both arms have finished (when it cannot be computed,
    "comparison_error" with the reason takes its place); "errors" only when `errors` is not
    empty; "quiet_wait_budget_exhausted" only when it happened. The returned dict refers to
    `results` and `errors` themselves; nothing is copied.

    参数 / Args:
        environment: cc.environment_report() 的返回值。
            The return value of cc.environment_report().
        built: 建好的体系；取它的 description 和 n_atoms。
            The system that was built; its description and n_atoms are used.
        ensemble: "npt" 或 "nvt"。 / "npt" or "nvt".
        start: 共同起点；取它的 info。 / The common start; its info is used.
        settings: run_settings() 的返回值。 / The return value of run_settings().
        results: {engine: run_arm() 的返回值}。 / {engine: return value of run_arm()}.
        errors: {engine: 原因}；空字典表示没有路径失败。
            {engine: reason}; an empty dict means no arm failed.

    返回 / Returns:
        可以直接交给 cc.write_json() 的字典。 / A dict ready for cc.write_json().
    """
    report: dict[str, Any] = {
        "environment": environment,
        "system": built.description,
        "n_atoms": built.n_atoms,
        "ensemble": ensemble,
        "start": start.info,
        "settings": settings,
        "results": results,
    }
    if "off" in results and "on" in results:
        # 对比算不出来也不能连累两条路径的结果：它们得先写进 JSON。原因记在 comparison_error 里。
        # A comparison that cannot be computed must not take the results of the two arms down
        # with it: they have to reach the JSON first. The reason goes into comparison_error.
        try:
            report["comparison"] = compare_arms(results["off"], results["on"])
        except Exception as err:  # noqa: BLE001
            report["comparison_error"] = "%s: %s" % (type(err).__name__, err)
    if errors:
        report["errors"] = errors
    if wait_budget_exhausted(results):
        report["quiet_wait_budget_exhausted"] = True
    return report


def sigma_text(value: float | None) -> str:
    """把一个"相当于合并标准误的多少倍"印成文字：有限的数印成带符号的一位小数，否则印 "n/a"。
    Format a "difference in units of the combined standard error" for printing: a finite number
    as a signed value with one decimal, anything else as "n/a".
    """
    if value is None or not math.isfinite(value):
        return "n/a"
    return "%+.1f" % value


def print_summary(
    results: dict[str, dict[str, Any]],
    report_ps: float,
    simulate: bool,
    comparison: dict[str, Any] | None = None,
) -> None:
    """在终端打印 ON/OFF 汇总表和两条脚注；给了 comparison 时再打印两条路径的差和速度比。
    Print the ON/OFF table and its two footnotes to the terminal; with `comparison` also the
    differences between the arms and the speed ratio.

    表的列：ns/day，写成"间隔速度的 p50 (p05 .. p95)"（含记录开销）；温度 (K) 和密度 (g/mL)，
    写成"平均值 +- 块平均标准误"，取自后一半轨迹；GPU 显存峰值 (MiB)，是整块 GPU 的用量。
    Columns: ns/day as "p50 (p05 .. p95) of the interval speeds" (reporting included);
    temperature (K) and density (g/mL) as "mean +- block standard error" over the second half of
    the run; peak GPU memory (MiB), which is device-wide.

    参数 / Args:
        results: {engine: run_arm() 的返回值}；为空时只打印表头和脚注。
            {engine: return value of run_arm()}; when empty, only the header and the footnotes
            are printed.
        report_ps: 实际的记录间隔 (ps)，写进脚注。
            The report interval actually used (ps); quoted in the footnote.
        simulate: True 时在速度比后面提醒：模拟运行的速度比没有意义。
            True adds the reminder that the speed ratio of a simulated run means nothing.
        comparison: compare_arms() 的返回值（JSON 里的 "comparison"）；None 表示没有两条路径可比。
            The return value of compare_arms() ("comparison" in the JSON); None when there are no
            two arms to compare.
    """
    print(
        "\n%-16s %34s %22s %24s %14s"
        % (
            "engine",
            "ns/day* p50 (p05 .. p95)",
            "temperature (K)**",
            "density (g/mL)**",
            "GPU mem (MiB)",
        )
    )
    for engine, r in results.items():
        # nvidia-smi 的 memory.used 是整块 GPU 上所有进程的用量（WSL2 下还包括 Windows 一侧的
        # 程序），不是本进程自己的；没有采到样时显示 n/a。
        # nvidia-smi's memory.used is what every process on the device holds (under WSL2 the
        # programs on the Windows side included), not this process alone; n/a without a sample.
        memory = r["gpu"].get("memory_used_mib_max")
        speed = "%.1f (%.1f .. %.1f)" % (
            r["ns_per_day_p50"],
            r["ns_per_day_p05"],
            r["ns_per_day_p95"],
        )
        print(
            "%-16s %34s %12.2f +- %-6.2f %14.4f +- %-7.4f %14s"
            % (
                "cuPotential ON" if engine == "on" else "OFF (stock)",
                speed,
                r["temperature_k"]["mean"],
                r["temperature_k"]["sem_block"],
                r["density_g_ml"]["mean"],
                r["density_g_ml"]["sem_block"],
                ("%.0f" % memory) if memory else "n/a",
            )
        )
    # 第一条脚注解释表里的 ns/day 为什么不能和 demo2 的数字直接比。它说的是插件源码里的机制（见
    # run_production() 里计时处的注释），不是推测。
    # The first footnote explains why the ns/day of this table cannot be compared with demo2's
    # numbers directly. It states a mechanism read from the plugin's source (see the comment at
    # the timed section of run_production()), not a guess.
    cc.say(
        "* ns/day：每 %g ps 一个记录间隔，每个间隔计时一次 step() 调用加一次能量读取；表里是各间隔"
        "速度的中位数和 p05、p95。插件的整步 CUDA graph 只在一次 step(n) 调用内有效，所以它不能从"
        "一个记录间隔带到下一个；再加上每个间隔一次的能量读取，这里的 ns/day 不能和 demo2 的数字"
        "直接比。严格的速度对比请看 demo2（长的、不间断的 step() 计时块）。" % report_ps,
        "* ns/day: one report interval every %g ps, each timed as one step() call plus one energy "
        "read-out; the table shows the median and p05, p95 of the interval speeds. A whole-step "
        "CUDA graph of the plugin lives for one step(n) call, so it cannot be carried from one "
        "report interval to the next; with one energy read-out per interval on top, the ns/day "
        "of this table is not comparable with demo2's. demo2 is the rigorous speed comparison "
        "(long uninterrupted step() blocks)." % report_ps,
    )
    cc.say(
        "** +- 后面是块平均标准误：后一半轨迹切成 %d 个等长的块，取块平均值的标准差除以 sqrt(%d)。"
        % (SEM_BLOCKS, SEM_BLOCKS),
        "** the value after +- is the block standard error: the second half of the run is cut "
        "into %d blocks of equal length, and the standard deviation of the block means is divided "
        "by sqrt(%d)." % (SEM_BLOCKS, SEM_BLOCKS),
    )
    if comparison is None:
        return
    numbers = (
        comparison["temperature_diff_k"],
        sigma_text(comparison["temperature_diff_sigma"]),
        comparison["density_diff_g_ml"],
        sigma_text(comparison["density_diff_sigma"]),
        comparison["potential_diff_kj_mol"],
        sigma_text(comparison["potential_diff_sigma"]),
    )
    cc.say(
        "ON 减 OFF（括号里是这个差相当于合并的块标准误的多少倍）：温度 %+.2f K (%s)，密度 %+.4f g/mL "
        "(%s)，势能 %+.1f kJ/mol (%s)。" % numbers,
        "ON minus OFF (in brackets: the difference in units of the combined block standard error): "
        "temperature %+.2f K (%s), density %+.4f g/mL (%s), potential energy %+.1f kJ/mol (%s)."
        % numbers,
    )
    # 标准误本身的相对不确定度：n 个独立高斯样本的标准差估计是 1/sqrt(2 (n - 1))。
    # Relative uncertainty of the standard error itself: 1/sqrt(2 (n - 1)) for a standard
    # deviation estimated from n independent Gaussian samples.
    caveat = (SEM_BLOCKS, 100.0 / math.sqrt(2.0 * (SEM_BLOCKS - 1)))
    cc.say(
        "怎么读：倍数的绝对值在 2 左右以内，表示在这段轨迹的长度上分辨不出两条路径的差别。它不证明"
        "两条路径相同（比合并标准误小的差别在这里看不出来），而且 %d 个块估出的标准误本身约有 "
        "%.0f %% 的不确定度。这是合理性检查，不是收敛的统计量。" % caveat,
        "How to read it: a ratio of about 2 or less in absolute value means that the two arms "
        "cannot be told apart at this run length. It does not prove them equal (a difference "
        "smaller than the combined standard error is invisible here), and a standard error "
        "estimated from %d blocks is itself uncertain by about %.0f %%. A sanity check, not "
        "converged statistics." % caveat,
    )
    cc.say(
        "ON/OFF 速度比 %.2fx（两条路径各自的间隔速度中位数之比）。每条路径只跑了一次：这不是基准"
        "测试的结果，速度的对比请看 demo2。" % comparison["speed_ratio"],
        "ON/OFF speed ratio %.2fx (the ratio of the two arms' median interval speeds). One run "
        "per arm, see demo2: this is not the result of a benchmark." % comparison["speed_ratio"],
    )
    if simulate:
        cc.say(
            "这是模拟运行：速度比没有意义。",
            "this was a simulated run: the speed ratio means nothing.",
        )


def main() -> int:
    """命令行入口：建体系 -> 共同起点 -> 依次跑 OFF 和 ON -> 汇总 -> 出图；返回进程的退出码。
    Command-line entry point: build, common start, run OFF then ON, summarise, draw; returns the
    process exit status.

    退出码 / exit status:
        0  （EXIT_COMPLETE）要求的路径都跑完了。
           (EXIT_COMPLETE) Every requested arm finished.
        3  （EXIT_RECORDED_PROBLEM）运行走到了结尾，但 JSON 里记下了一个错误或一次拒绝："errors"
           里是 ON 的意外错误，或者 ON 被预检查拒绝（体系超出插件的范围）；"comparison_error"
           里是两条路径的对比算不出来的原因。OFF 的汇总和 JSON 都在，磁盘上的结果已经是最终
           结果，启动脚本不应该重跑。
           (EXIT_RECORDED_PROBLEM) The run reached its end, but the JSON records an error or a
           refusal: "errors" holds an unexpected failure of ON or its refusal by the pre-check
           (the System is outside the plugin's envelope); "comparison_error" holds the reason why
           the comparison of the two arms could not be computed. The OFF summary and the JSON are
           there and the results on disk are final: a launcher must not repeat the run.
    其他退出码都是崩溃。建体系、准备共同起点或 OFF 这条路径出错时，异常直接抛出（退出码 1）：
    没有基线，就没有可比的东西。唯一的例外是没有给 --system 时默认体系建不出来：那时退回原来的
    小体系，运行照常进行（build_requested_system()）。
    Every other status is a crash. An error while building the system, preparing the common start
    or running OFF propagates (exit status 1): without the baseline there is nothing to compare.
    The one exception is a default system that cannot be built when --system was not given: the
    former small system takes its place and the run goes on (build_requested_system()).
    其他结束方式：命令行写错时 argparse 以退出码 2 结束；插件加载不了、没有可用的 CUDA 平台，
    或者输出目录里混着模拟结果和真实结果时，cupo_common 以 SystemExit 结束并说明原因。
    Other ways to end: argparse exits with status 2 on a wrong command line; cupo_common ends
    with SystemExit and an explanation when the plugin cannot be loaded, when no CUDA platform is
    usable, or when the output directory would mix simulated and real results.

    副作用 / Side effects:
        使用 GPU；在输出目录里写文件（见本文件开头"输出"一节）。
        Uses the GPU; writes the files listed under "output" in the module header.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    # 默认值是 None 而不是 DEFAULT_SYSTEM：这样才分得清"没有给 --system"（默认体系建不出来时可以
    # 退回）和"点名要 tyk2"（建不出来就报错）。见 build_requested_system()。
    # The default is None, not DEFAULT_SYSTEM: only so can "--system was not given" (a default
    # that cannot be built may be replaced) be told from "tyk2 was asked for by name" (which fails
    # when it cannot be built). See build_requested_system().
    parser.add_argument(
        "--system",
        default=None,
        help="%s |\n"
        "water_100k | auto | benzene:EDGE | water:EDGE | dhfr | pdb:FILE\n"
        "（EDGE 为盒子边长 nm / box edge in nm）\n"
        "不给时用 %s（TIP3P 水里的 TYK2 激酶）；data/ 里没有它时退回 auto /\n"
        "%s when not given (the TYK2 kinase in TIP3P water); auto when data/ lacks it\n"
        "auto = benzene:3.2，没有 openff-toolkit 时为 water:3.2 / water:3.2 without openff-toolkit"
        % (" | ".join(cupo_targets.JACS_TARGETS), DEFAULT_SYSTEM, DEFAULT_SYSTEM),
    )
    parser.add_argument(
        "--engine",
        default="both",
        choices=["both", "on", "off"],
        help="both = 先 OFF 再 ON（默认）/ OFF then ON (default)",
    )
    parser.add_argument("--ensemble", default="npt", choices=["npt", "nvt"])
    parser.add_argument(
        "--ps",
        type=float,
        default=200.0,
        help="每条路径的模拟长度 (ps) / production length per arm (ps)",
    )
    parser.add_argument(
        "--report-ps", type=float, default=1.0, help="记录间隔 (ps) / report interval (ps)"
    )
    parser.add_argument(
        "--equil-ps",
        type=float,
        default=20.0,
        help="原版 OpenMM 上的预平衡长度 / pre-equilibration on stock OpenMM",
    )
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="保存 ON 路径的 DCD 轨迹 / save a DCD of the ON arm",
    )
    parser.add_argument(
        "--stock-deterministic",
        action="store_true",
        help="给 OFF 打开 DeterministicForces（官方 benchmark 的做法）/ "
        "DeterministicForces for OFF, as the official benchmark does",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="极短的运行，只检查流程 / a very short run to check the control flow",
    )
    cc.add_common_arguments(parser)
    args = parser.parse_args()
    if args.quick:
        # 4 ps、每 0.4 ps 记录一次 = 10 条记录：够把后一半的统计和出图都走一遍。这些数字不是
        # 测量结果，所以 cc.output_dir() 把它们写到 results_quick/，不和真实结果放在一起。
        # 4 ps with a record every 0.4 ps = 10 records: enough to exercise the second-half
        # statistics and the figure. These numbers are not measurements, which is why
        # cc.output_dir() sends them to results_quick/, away from the real results.
        args.ps, args.equil_ps, args.report_ps = 4.0, 1.0, 0.4
    # 整个进程等 GPU 安静的时间合计不超过 --max-total-wait-s：没有这个上限，一个一直在算的别的
    # 任务会让无人值守的运行在每条路径前都等满 --wait-quiet-s。预算用完之后照常检查，只是不再等。
    # All waits for a quiet GPU together are limited to --max-total-wait-s for the whole process:
    # without that limit a foreign job that keeps computing makes an unattended run wait the full
    # --wait-quiet-s before every arm. With the budget used up the GPU is still checked, only no
    # longer waited for.
    cc.set_quiet_wait_budget(args.max_total_wait_s)

    simulate = cc.simulate_requested(args.simulate)
    if args.engine == "off" and not simulate:
        # 只跑 OFF 时不加载插件：这样没装插件的机器也能跑出基线。占位对象只带一个
        # __version__，供横幅和环境记录读取。
        # OFF alone does not load the plugin, so a machine without it can still produce the
        # baseline. The stand-in object carries a __version__ and nothing else, for the banner and
        # the environment record to read.
        nv = type("NoPlugin", (), {"__version__": "not loaded"})()
    else:
        nv = cc.load_plugin(simulate)
    plat = cc.pick_platform(simulate, args.precision, args.device_index)
    cc.banner(
        "demo1：一段简单的 MD，跑在真实的药物研发体系上（cuPotential ON 与 OFF）",
        "demo1: a simple MD run on a real drug-discovery system (cuPotential ON and OFF)",
        nv,
        plat,
        simulate,
    )
    # cc.output_dir() 返回绝对路径并建好目录：默认是本文件旁边的 results/，--simulate 时是
    # results_simulated/，--quick 时是 results_quick/。下面所有输出路径都从它拼出来，所以从
    # Cursor 任务、wsl.exe 或别的工作目录启动，结果都落在同一处。
    # cc.output_dir() returns an absolute path and creates the directory: results/ next to this
    # file by default, results_simulated/ with --simulate, results_quick/ with --quick. Every
    # output path below is built from it, so a launch from a Cursor task, from wsl.exe or from
    # another working directory lands in the same place.
    # cc.output_dir() 会改写 args.out，所以"用户有没有自己指定 --out"要在它之前判断；重放这次运行
    # 的命令只在指定过时才带上 --out。
    # cc.output_dir() rewrites args.out, so whether the user chose an --out has to be decided
    # before it; the command that replays this run carries --out only when one was chosen.
    out_given = os.path.abspath(args.out) != os.path.abspath(cc.DEFAULT_OUT)
    out_dir = cc.output_dir(args, simulate)

    # ---- 1. 建体系 / build the system ----
    # spec 是实际用的规格：没有给 --system 时是 DEFAULT_SYSTEM，它建不出来时是退回的那个小体系。
    # 下面的 settings 和 reproduce 命令记的都是它，而不是命令行上写的（或没写的）那个值。
    # spec is the spec really used: DEFAULT_SYSTEM when --system was not given, or the small
    # system fallen back to when that cannot be built. The settings and the reproduce command
    # below record it, not what the command line said (or left unsaid).
    spec, built = build_requested_system(args.system)
    cc.say(
        "体系：%s，%d 个原子" % (built.description, built.n_atoms),
        "system: %s, %d atoms" % (built.description, built.n_atoms),
    )

    # ---- 2. 共同起点：在原版 OpenMM 上最小化 + 平衡 / common start on stock OpenMM ----
    equil_steps = int(round(args.equil_ps / EQUIL_TIMESTEP_PS))
    start = cc.prepare_start(
        built,
        built.positions,
        plat,
        ensemble=args.ensemble,
        equil_steps=equil_steps,
        seed=args.seed,
    )

    # ---- 3. 跑 OFF 和 ON / run OFF and ON ----
    steps = max(1, int(round(args.ps / (cc.TIMESTEP_FS * 1e-3))))
    report_steps = max(1, int(round(args.report_ps / (cc.TIMESTEP_FS * 1e-3))))
    # settings 里的 ps / report_ps / equil_ps 由整数步数换算回来，记录的是实际模拟的长度（--ps
    # 不是步长的整数倍时两者不同）；reproduce 是能重复这次运行的一条命令。
    # ps / report_ps / equil_ps in the settings are converted back from the integer step counts:
    # they record the lengths actually simulated (which differ from --ps when it is not a
    # multiple of the time step); reproduce is one command that repeats this run.
    reproduce = cc.reproduce_command(
        "demo1_simple_md.py", reproduce_options(args, spec, simulate, out_given)
    )
    # 帧文件（给演示网页）：和 JSON 一样，每条路径跑完就重写一次。保留哪些原子、最多几帧由体系
    # 决定（frame_selection()），所以要在写 settings 之前准备好：settings.frame_limit 记的是这次
    # 运行实际用的上限。准备失败时 prepared 是 None，这次运行就不取帧，别的一切照常；
    # frame_limit 这时记的是 FRAME_LIMIT，而帧文件根本不会有。
    # The frame file (for the demo page): rewritten as each arm finishes, like the JSON. Which
    # atoms are kept and how many frames at most depends on the system (frame_selection()), so it
    # is prepared before the settings are written: settings.frame_limit records the limit this
    # run really uses. When preparing it fails, `prepared` is None and the run records no frames
    # while everything else goes on as usual; frame_limit then reads FRAME_LIMIT, and there is no
    # frame file at all.
    frames_path = os.path.join(out_dir, FRAMES_FILE)
    prepared = start_frames_document(frames_path, built.topology)
    frame_limit = frame_limit_of(prepared[0]) if prepared else FRAME_LIMIT
    settings = run_settings(args, spec, steps, report_steps, equil_steps, reproduce, frame_limit)
    engines = ["off", "on"] if args.engine == "both" else [args.engine]
    # 环境信息在两条路径开跑之前取一次：两条路径的 Context 都还没有创建，所以记下的显存用量
    # 和温度是成品模拟给 GPU 加负载之前的状态（其中仍然包含别的进程占用的部分），JSON 里的
    # 日期也就是成品模拟开始的时间。
    # The environment is read once before the arms start: neither arm's Context exists yet, so
    # the memory in use and the temperature recorded describe the GPU before the production runs
    # load it (what other processes hold is still part of them), and the date in the JSON is the
    # moment the production runs begin.
    environment = cc.environment_report(nv, plat, simulate)
    # 体系现在由 cupo_targets.py 建出来，它也是产生这份结果的代码之一。cc.environment_report() 的
    # 指纹表里没有它（那张表在 cupo_common 里，这一轮不改），所以在这里补上；键和别的文件一样是
    # 不带目录的文件名。随项目提供的数据文件不用另记：cupo_targets 每次读它们都核对 SHA-256。
    # The system is now built by cupo_targets.py, which makes it part of the code behind this
    # result. The fingerprint table of cc.environment_report() does not have it (the table lives
    # in cupo_common, which is not touched in this round), hence the entry added here; its key
    # is the file name without a directory, like those of the other files. The data files that
    # ship with the project need no entry of their own: cupo_targets verifies their SHA-256
    # whenever it reads them.
    environment.setdefault("code", {})["cupo_targets.py"] = cc.file_fingerprint(
        cupo_targets.__file__
    )
    json_path = os.path.join(out_dir, "demo1_simple_md.json")
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for engine in engines:
        label = ARM_LABELS[engine]
        cc.say(
            "运行 %s：%g ps %s ..." % (label, settings["ps"], args.ensemble.upper()),
            "running %s: %g ps %s ..." % (label, settings["ps"], args.ensemble.upper()),
        )
        frames = FrameBuffer(atom_index=prepared[1], limit=frame_limit) if prepared else None
        try:
            results[engine] = run_arm(
                engine,
                start,
                nv,
                plat,
                built.topology,
                args,
                steps,
                report_steps,
                out_dir,
                # 只留一份最后一帧：两条路径都跑时留 ON 的，只跑一条时留那一条的。
                # One last frame is kept: ON's when both arms run, the only arm's otherwise.
                save_final_pdb=(engine == "on" or len(engines) == 1),
                frames=frames,
            )
        except cc.CupoRefusal as err:
            # 预检查的拒绝是有解释的预期结果（体系超出插件的范围），不是程序错误：不打印调用栈。
            # 它仍然记进 errors，退出码因此是 EXIT_RECORDED_PROBLEM：要求的路径没有全部跑完。
            # A refusal by the pre-check is an expected, explained outcome (the System is outside
            # the plugin's envelope), not a program error: no traceback. It still goes into
            # `errors`, which makes the exit status EXIT_RECORDED_PROBLEM: not every requested arm
            # finished.
            cc.say_refusal(err)
            errors[engine] = "CupoRefusal: %s" % err
        except Exception as err:  # noqa: BLE001
            # 必须捕获 Exception 本身：插件的 SWIG 包装（upstream/plugins/openmm/cpp/swig/NvPlugin.i
            # 的 %exception）把 C++ 异常转成普通的 Exception，没有更具体的类型可以捕获。
            # 只对 ON 这样做；OFF 出错说明基线本身坏了，直接抛出。
            # Exception itself has to be caught: the plugin's SWIG wrapper (%exception in
            # upstream/plugins/openmm/cpp/swig/NvPlugin.i) turns C++ exceptions into plain
            # Exception, so there is no narrower type to catch. Done for ON only; an error in OFF
            # means the baseline itself is broken and propagates.
            if engine != "on":
                raise
            # 打印调用栈、记下原因，然后继续：OFF 的汇总和 JSON 不能跟着 ON 的错误一起丢掉。
            # Print the traceback, record the reason and carry on: the OFF summary and the JSON
            # must not be lost together with the ON error.
            sys.stdout.flush()
            traceback.print_exc()
            sys.stderr.flush()
            errors[engine] = "%s: %s" % (type(err).__name__, err)
            cc.say(
                "%s 失败（%s）；出错前已经写出的 CSV 行（如果有）保留在 %s 里。继续做汇总。"
                % (label, type(err).__name__, out_dir),
                "%s failed (%s); CSV rows written before the error, if any, stay in %s. Carrying "
                "on to the summary." % (label, type(err).__name__, out_dir),
            )
        else:
            r = results[engine]
            numbers = (
                label,
                r["ns_per_day_p50"],
                r["n_intervals"],
                r["ns_per_day_p05"],
                r["ns_per_day_p95"],
                r["temperature_k"]["mean"],
                r["density_g_ml"]["mean"],
            )
            cc.say(
                "%s 完成：间隔速度的中位数 %.1f ns/day（%d 个记录间隔，p05 %.1f，p95 %.1f；含记录"
                "开销），温度 %.2f K，密度 %.4f g/mL。" % numbers,
                "%s done: median interval speed %.1f ns/day (%d report intervals, p05 %.1f, p95 "
                "%.1f; reporting included), temperature %.2f K, density %.4f g/mL." % numbers,
            )
            if r["disturbed"]:
                cc.say(
                    "注意：这条路径开跑前或跑完后，GPU 上有别的任务在算（JSON 里 disturbed = true）；"
                    "它的 ns/day 不是干净的计时。这里不重测。",
                    "note: another job was computing on the GPU before or after this arm "
                    "(disturbed = true in the JSON); its ns/day is not a clean timing. It is not "
                    "repeated here.",
                )
            elif r["quiet_check_unavailable"]:
                cc.say(
                    "注意：安静检查做不了（nvidia-smi 没有回答），不知道这条路径跑的时候 GPU 上有没有"
                    "别的任务（JSON 里 quiet_check_unavailable = true）。",
                    "note: the quiet check could not be made (nvidia-smi did not answer), so "
                    "whether another job used the GPU during this arm is unknown "
                    "(quiet_check_unavailable = true in the JSON).",
                )
        # 每条路径结束（成功或失败）就写一次 JSON：下一条路径开跑之前，已经跑完的结果就已经在
        # 磁盘上了。进程级的中止（原生代码里的 abort()）Python 拦不住，所以不能等到最后才写盘。
        # The JSON is written as soon as an arm ends (success or failure): by the time the next
        # arm starts, what has finished is already on disk. Python cannot catch a process-level
        # abort (abort() in native code), so writing cannot wait until the end.
        report = build_report(environment, built, args.ensemble, start, settings, results, errors)
        cc.write_json(json_path, report)
        # 帧文件排在 JSON 之后：先让测量结果落盘。save_frames() 从不抛出异常。
        # The frame file comes after the JSON: the measurement goes to disk first. save_frames()
        # never raises.
        if engine in results and prepared and frames is not None:
            save_frames(frames_path, prepared[0], engine, frames)

    # ---- 4. 汇总 / summary ----
    # 结果这时已经完整地写在磁盘上。打印汇总表出错不能把一次跑完的运行变成"崩溃"：启动脚本会把
    # 崩溃的 demo 重跑一遍，而重跑会覆盖这份结果。所以和出图一样，这里把所有异常都接住。
    # The results are complete on disk by now. A failure while printing the summary must not turn
    # a finished run into a "crash": a launcher repeats a crashed demo, and the repeat would
    # overwrite these results. Hence everything is caught here, as for the figure.
    try:
        print_summary(results, settings["report_ps"], simulate, report.get("comparison"))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        cc.say(
            "打印汇总表失败（数据不受影响）；数字都在 %s 里。" % json_path,
            "printing the summary failed (the data is intact); every number is in %s." % json_path,
        )
    for engine, message in errors.items():
        cc.say(
            "%s 没有结果：%s" % (ARM_LABELS[engine], message),
            "no result for %s: %s" % (ARM_LABELS[engine], message),
        )
    if "comparison_error" in report:
        cc.say(
            "两条路径的对比没有算出来：%s。两条路径各自的结果都在 JSON 里。"
            % report["comparison_error"],
            "the comparison of the two arms could not be computed: %s. The results of both arms "
            "are in the JSON." % report["comparison_error"],
        )
    if report.get("quiet_wait_budget_exhausted"):
        cc.say(
            "等待 GPU 安静的预算（--max-total-wait-s = %g s）用完了：至少有一条路径是带着别的任务"
            "开跑的（JSON 里 quiet_wait_budget_exhausted = true）。" % args.max_total_wait_s,
            "the budget for waiting for a quiet GPU (--max-total-wait-s = %g s) was used up: at "
            "least one arm started with another job on the GPU (quiet_wait_budget_exhausted = "
            "true in the JSON)." % args.max_total_wait_s,
        )
    cc.say("结果已保存到 %s/" % out_dir, "results saved in %s/" % out_dir)

    # ---- 5. 出图 / the figure ----
    # 两条路径的温度、密度随时间的变化及其分布，也就是"是不是同一个物理"的那张图。数据这时
    # 已经安全落盘，所以作图出错不能改变退出码；之后随时可以用
    # python plot_on_off.py <结果目录> 重画。一条路径都没有跑完时没有东西可画。
    # Temperature and density of both arms over time, with their distributions: the "is it the
    # same physics" figure. The data is safely on disk by now, so a plotting error must not change
    # the exit status; python plot_on_off.py <results directory> redraws the figure at any time.
    # When no arm finished there is nothing to draw.
    if results:
        try:
            # 到这里才导入：前面的动力学部分不需要 matplotlib。
            # Imported only here: the dynamics above need no matplotlib.
            import plot_on_off

            png = plot_on_off.plot_validation(
                json_path, out_dir, os.path.join(out_dir, "demo1_simple_md.png")
            )
            cc.say("图已保存：%s" % png, "figure saved: %s" % png)
        except Exception:  # noqa: BLE001
            # 所有异常都接住：图不能决定一次测量的成败。
            # Everything is caught: the figure must never decide the outcome of a measurement.
            traceback.print_exc()
            cc.say(
                "作图失败（数据不受影响）；可用 python plot_on_off.py %s 重画。" % out_dir,
                "drawing the figure failed (the data is intact); redraw with python "
                "plot_on_off.py %s." % out_dir,
            )
    # 记下过错误或拒绝的运行以 EXIT_RECORDED_PROBLEM 结束：结果已经完整地写在磁盘上，启动脚本
    # 看到这个退出码就知道不该重跑（重跑只会把这份结果覆盖掉）。
    # A run that recorded an error or a refusal ends with EXIT_RECORDED_PROBLEM: its results are
    # complete on disk, and a launcher that sees this status knows not to repeat the run (a
    # repeat would only overwrite them).
    recorded_problem = bool(errors) or "comparison_error" in report
    return EXIT_RECORDED_PROBLEM if recorded_problem else EXIT_COMPLETE


if __name__ == "__main__":
    sys.exit(main())
