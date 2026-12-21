#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""
demo2_md_on_off.py -- cuPotential ON 与 OFF 的 MD 速度对比，并出图
                      MD throughput with cuPotential ON versus OFF, with a figure
=================================================================================

[中文]
目的
    对一组真实的药物研发体系，测量 OFF（原版 OpenMM）和 ON（cuPotential 的 OpenMM 插件
    nv_openmm_plugin）的 MD 速度 (ns/day)，算出加速比，给每个结果一个判定（干净，或者带着标记
    和原因），写成 JSON 并画成图。三个 demo 里，MD 的速度以本脚本的结果为准。

体系
    默认测 11 个体系，分两组（结果文件里每个体系的 "group"）：
      * "JACS / FEP+ benchmark set"：JACS / FEP+ 基准集（Wang et al., JACS 2015）的八个蛋白，
        溶剂化后的结构随项目放在 data/jacs_set/ 里，按原子数从小到大：mcl1（20,303）、thrombin
        （38,106）、tyk2（48,940）、ptp1b（50,415）、jnk1（61,471）、p38（64,242）、bace
        （69,983）、cdk2（96,009）。
      * "reference"：用来对照的体系。最前面是一个约 3 千原子的小体系 benzene:3.2（没装
        openff-toolkit / openmmforcefields 时换成 water:3.2）；后面是 OpenMM 自带的 DHFR（本机
        的 OpenMM 安装里有它的 PDB 时才测）和随项目提供的 10 万原子纯水盒子 water_100k。
    默认只测 NPT：按数据契约，这是 NVIDIA 公布的速度图用的条件。--ensembles nvt,npt 两个都测。
    所有体系都由 cupo_targets.build_system() 建出来；--systems 可以另选。

数字在哪里
    本文件不抄录任何测量结果。速度、加速比和它们的判定都在本脚本写出的 JSON 里
    （results/demo2_md_on_off.json，结构见本说明的末尾）；终端上的汇总表和图都从它生成。只有
    "clean" 为 true 的结果才可以不加说明地引用。带标记的结果照样打印、照样保存，从不丢弃，也从不
    脱离它的标记单独出现。

计时纪律（NVIDIA 官方 benchmark upstream/plugins/openmm/tests/test_bench_plugin.py 的方法，
与它不同的地方列在下一节）
  * 体系设置同官方：PME，截断 0.9 nm，Ewald 容差 5e-4，氢键约束，刚性水，氢质量 1.5 amu，
    LangevinMiddle 积分器 4 fs，约束容差 1e-5，mixed 精度，300 K，摩擦 1/ps，恒压器 1 bar、
    每 25 步一次。力场：JACS 集的蛋白、DHFR 和纯水用 amber14 + TIP3P，苯用 OpenFF 2.2.1
  * 共同起点：每个体系先在原版 OpenMM 上最小化并预平衡（NPT，2 fs 步长，--equil-ps），
    两条路径（以及要求了的每个系综）都从这一个状态出发
  * 每次测量都新建 Context，重复之间互不影响。启动开销不计入速度，分两段单独记录：
    context_seconds（cc.make_sim 建 Context 用的时间）和 first_use_seconds（第一步加一次取能量）。
    分开记的原因：插件把设备端的初始化（连同后端的选择）推迟到第一次使用（上游测试
    upstream/plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend
    selection) is deferred to first use"），所以只看 context_seconds 说明不了 ON 的启动开销。
    每次重复都把两段各自记下；它们在你的 GPU 上是多少，由你自己的结果文件回答
  * 预热：一共 500 步不计时（--warmup），第一次使用的那一步算在里面（官方给的理由：让 GPU 时钟
    升上去）
  * 同步：每个计时块以 getState(getEnergy=True) 结尾。GPU 是异步执行的，取回能量才说明这一块
    真的算完了，之后才读表
  * 计时块：每块是一次不间断的 step(n) 调用，n 至少 3000 步（--block），并且大约持续 2 s
    （--min-block-s）：预热后先不计时地试跑一小段，估出每步耗时，把 n 加大到够用；然后不计时地
    跑一个 n 步的校准块，它如果短于 0.9 x --min-block-s，就按它的实际用时重新定 n。校准块从不
    进入统计。要求最短时长的原因：GPU 遥测要靠 nvidia-smi 在一个块里给出几个样本；固定步数的块
    持续多久没有保证（取决于体系和 GPU），可能在采样器给出这些样本之前就结束，遥测就没有东西
    可用。所以 OFF 和 ON 的块可以不一样长；每次重复的 block_steps 和 probe_ms_per_step 都记在
    JSON 里
  * 块数：固定，每次测量 --min-blocks 块（默认 8）。没有停止规则，所以每次重复放进池子的块数
    相同、权重相同。"stable"（最后两块相差不超过 5 %）照样逐次记录，但不再决定何时停止
  * 统计：官方只取"最后一块"；这里把一条路径所有重复的所有计时块合在一个池子里。ns_per_day 是
    池子的中位数；池子不足 40 块时（默认 4 x 8 = 32 块）ns_per_day_low / ns_per_day_high 是池子
    的最小值和最大值，达到 40 块时是第 5 / 第 95 百分位数，bounds_kind 写明是哪一种
    （"min-max" 或 "p05-p95"）。不足 40 个数时，"第 5 百分位数"其实就是换了个名字的最小值。
    ms_per_step 由 ns_per_day 换算而来。加速比 = ON 中位数 / OFF 中位数；speedup_low =
    ON 下界 / OFF 上界，speedup_high = ON 上界 / OFF 下界，两者构成一个包络，不是置信区间
    （两条路径的计时块不是成对的）。speedup_per_repeat 把 ON 的第 i 次重复和 OFF 的第 i 次重复
    配对（两者在测量顺序里相邻），并给出它的最小值和最大值
  * 重复与顺序：每个体系、每个系综测 --repeats 对（默认 4），顺序 OFF, ON, ON, OFF, OFF, ON,
    ON, OFF（ABBA），这样单调的温度漂移不会总落在同一条路径上；偶数对时，随测量序号线性变化的
    漂移正好抵消。顺序记在 settings.order 里，每次重复的位置记在它的 order_position 里
  * 最大的默认体系有 10 万个原子；--max-atoms（默认 450,000）之上的体系直接跳过
  * 冷却：每次测量前停 --cooldown-s（默认 3 s）
  * 安静的 GPU 和安静的主机：见下面"机器上有别的任务时"
  * 每个结果都有判定：见下面"标记"
  * 元数据：environment（cc.environment_report）里有 GPU、驱动、CUDA 运行库、OpenMM、插件的
    版本、命令行、代码的指纹和 GPU 的限额。每次重复都记下计时区间内 GPU 的温度、功耗、时钟、
    利用率和降频标志（不含曲线；每条路径另存代表性那一次重复的曲线）、主机的负载，以及插件在
    第一次使用时选了哪个倒空间后端（plugin_convolution；自动模式下插件在每个 Context 第一次
    使用时调整这个选择，见 upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/
    CudaNonbondedKernels.cu 里的 cupo_kspace_tune_convolution，它打印的那一行带着两种后端各自
    的计时；所以这个选择属于一个 Context，各次重复不必相同）
  * 复现：JSON 的 settings.reproduce 是一条把本次运行的全部选项写出的命令，运行结束时也打印

与官方做法的不同（相关的设置都写进了结果文件）
  * 官方不做能量最小化、初速度为零；这里先在原版 OpenMM 上最小化 + 平衡，两条路径从同一个
    已平衡的状态出发，更接近真实使用
  * 官方给原版 OpenMM 打开了 DeterministicForces；这里默认不开（OpenMM 的默认值）。官方源码的
    注释说不开时原版更快，所以这样得到的加速比偏保守；本机没有单独测过这一项的影响。
    --stock-deterministic 改成官方的设置
  * 官方让原版保留每步一次的 CMMotionRemover（它的炼金体系除外），只有插件的积分器每 100 步
    去一次质心运动；这里 cc.make_sim 让两条路径都每 100 步去一次，两边做同样多的这项工作
    （它对 OFF 速度的影响没有实测）
  * 官方的计时块对两条路径都固定为 3000 步，特意不按墙钟时间校准；这里的块还要持续大约
    --min-block-s，所以两条路径的块可以不一样长（每次 step(n) 调用有一笔固定开销 —— 对 nv
    积分器是一步普通步加一次 graph 捕获 —— 快的那条路径把它摊在更多的步上）。
    --min-block-s 0 回到官方的固定长度
  * 官方取 2 到 6 块、报告最后一块，最后两块相差超过 5 % 就抛异常；这里取固定的块数，全部报告
  * 官方用 sudo nvidia-smi -lgc / -lmc 锁定 GPU 时钟后再计时（upstream/tests/gpu_clocks.py）；
    这里不锁（environment.gpu_clocks_locked 为 false），改为记录每次重复的时钟，两条路径的时钟
    不一致的结果会带上说明 clock_mismatch（说明不是标记，不影响 clean）
  * 官方 benchmark 的 DHFR 用 amber99sb.xml + tip3p.xml；这里用 amber14-all.xml +
    amber14/tip3p.xml（和官方示例 sample.py 相同）

GPU 的时钟和降频标志
    功耗上限或温度上限把时钟压低时，驱动报告降频原因（clocks_event_reasons.active；各个原因的
    含义见 nvidia-smi --help-query-gpu）。降频标志说的是 GPU 当时在哪个上限下运行，不是某一次
    测量出了问题，所以单凭降频标志不给结果打标记。每次重复记下的是：时钟（p05、p50、最大值）、
    功耗、温度、原样的降频标志，以及计时区间内带降频标志的样本所占的比例
    （cc.GpuSampler.summary；比例达到 0.1 时 "throttled" 为 true）。会改变加速比含义的是 ON 和
    OFF 在不同的时钟下运行：这时加速比里还含着时钟的差别（官方锁定了时钟，它的两条路径用的是
    同一个时钟）。clock_ratio_on_over_off 是两条路径时钟中位数之比，它偏离 1 超过 5 % 时这个
    结果带上一条说明 clock_mismatch（记在 runs[ens].notes 里；说明不是标记，不影响 clean）。
    时钟之比偏离 1 说的是这个加速比是在什么条件下得到的：那是读数时要知道的事，不是测量的缺陷，
    所以它是说明而不是标记。两条路径的时钟在你的 GPU 上各是多少，每次重复都记在结果文件里。

机器上有别的任务时
    另一个任务在 GPU 上计算时测到的速度没有意义：两个任务分用同一块 GPU，各自分到多少随时在变。
    所以：
      * 每次测量前先等 GPU 空下来（cc.wait_for_quiet_gpu：每次测量最多等 --wait-quiet-s，默认
        900 s；整个运行合计最多等 --max-total-wait-s，默认 1800 s），测量一结束再查一次
        （cc.gpu_quiet_state）。两次检查都在本进程不持有 Context 的时候做。"不安静" = 一次检查的
        读数里有 GPU 利用率超过 cc.QUIET_GPU_UTILIZATION_PCT 的
      * 前后任何一次发现别的负载，这次测量就是"受干扰"的：作废重测，最多重测 2 次，而且只在等待
        预算还有剩余时才重测（--wait-quiet-s 0 时完全不重测）。之后仍受干扰的测量保留下来并打上
        标记
      * nvidia-smi 答不上来时，结论是"不知道"（disturbed = null），标记为
        quiet_check_unavailable，绝不当成"安静"
      * 预算用完之后不再等待也不再重测：查一次、测量、打标记。这时 JSON 里有
        quiet_wait_budget_exhausted = true。这样，不管别的任务怎么占用 GPU，无人值守的运行都在
        有限的时间内结束
      * 前后两次检查看不到测量过程中来了又走的负载；而一个持续的外来负载让每一块同样变慢，
        "最后两块一致"的稳定性判据看不出它。发现它们要靠计时块本身：repeats_disagree 比较一条
        路径的各次重复，noisy 看一次重复内部的离散度
      * CPU 也有影响（积分器在主机上的那部分、WSL2 的调度、Windows 一侧的程序）：每次测量前
        cc.host_snapshot 记下 1 分钟平均负载和一个固定的纯 Python 循环的用时（canary）；某次
        重复的 canary 超过本进程到那时为止最快的 canary 的 1.3 倍，就标记为 cpu_contention

标记（一个结果的判定）
    每个结果（一个体系在一个系综下）都带着 flags = {"off": [...], "on": [...], "run": [...]} 和
    clean（一个标记都没有时为 true）。
    路径的标记：
      disturbed                 有一次重复测量的前后 GPU 上有别的负载
      quiet_check_unavailable   有一次重复的安静检查给不出结论（nvidia-smi 没有回答）
      unstable                  有一次重复的最后两块相差超过 5 %
      repeats_disagree          各次重复的中位数的 100 x (最大 - 最小) / 中位数 超过 10
      noisy                     有一次重复内各块每步耗时的 100 x (最大 - 最小) / 中位数 超过 10
      cpu_contention            有一次重复开始时 canary 的比值超过 1.3
      non_finite                有一次重复结束时势能不是有限值，或者有一个计时块不是有限值
    结果的标记：
      missing_arm               两条路径只有一条有数据（这时没有加速比）
    结果的说明（runs[ens].notes，不影响 clean）：
      clock_mismatch            |clock_ratio_on_over_off - 1| > 0.05
    阈值记在 settings.flag_thresholds 里。它们是本项目自己取的值，不是测出来的量。
    带标记的结果怎么办：标记不改动数字，它说的是这个数字是在什么条件下测到的。有结果带标记时，
    收尾报告打印一条只重测这些体系的命令（--systems 名字 --repeats N，--out 指向另一个目录，
    这样本次的结果文件不会被覆盖）；等机器安静下来（GPU 和 CPU 上都没有别的程序在算）再运行
    它。哪些结果带了哪些标记，由你自己这次运行的收尾报告列出。

出错时的行为
  * 每测完一次就把 JSON 原子地写盘（先写 .tmp 再换名），进程被中止时最多丢掉正在进行的那一次
    测量。原生代码里的 abort() 是 Python 接不住的中止。cupo_common 在导入时设置
    CUDA_CACHE_DISABLE=1，关掉驱动的 JIT 磁盘缓存：请保持这个设置（python check_env.py 会报告
    它）。于是每个 Context 都重新 JIT，发生在计时之外
  * 运行过程中 JSON 里有一个 "incomplete" 字段（记着最后完成的一步），正常结束时删除。文件里
    还留着它，就说明这次运行被打断或进程中止了，里面不是完整的结果
  * 插件拒绝一个体系（超出它支持的范围）对整个运行来说不是错误：原因记在 skipped 或 refusals
    里，其余照常测
  * ON 抛出异常，或者某次测量结束时势能不是有限值，是错误，不是结果：记在 errors 里，这条
    路径在这个系综里已有的重复全部作废；这个结果只剩一条路径，带着标记 missing_arm
  * OFF（原版 OpenMM）自己发散，说明环境或体系有问题：该体系被放弃。OFF 抛出异常则直接向上抛
    （进程崩溃）
  * 对收敛参考值的单点对比（accuracy.reference）是附加信息：它失败时原因记在
    accuracy.reference_error 里，运行照常进行
  * 画图失败或收尾报告出错都不会改变退出码：数据已经在 JSON 里，可以用
    python plot_on_off.py <JSON> 重画
  * 退出码：0 = 运行完成，要求的每个体系、每个系综的两条路径都有数据（包括带标记的结果：标记是
    判定，不是失败）；3 = 运行完成，但要求的东西缺了一部分，原因已经记录（skipped、errors、
    refusals），盘上的文件就是最终结果，启动脚本不应重跑；其他 = 运行没有完成（进程崩溃，或者
    命令行被拒绝），它写过的文件里还留着 "incomplete"

--quick
    只用来检查流程：预热 50 步、每次测量 2 块、每块 200 步（不加长）、2 对重复、预平衡 1 ps、
    不冷却，没给 --systems 时只测两个小体系，结果写到 results_quick/。它打印和保存的数字不是
    测量结果，JSON 里标着 settings.quick = true。

分享结果之前
    cuPotential 是预发布软件。按它的许可证（upstream/LICENSE-cupo.txt）2.12 条，未经 NVIDIA
    事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据；真实运行结束时脚本也会
    提醒这一点。

[English]
Purpose
    For a series of real drug-discovery systems, measure the MD throughput (ns/day) of OFF (stock
    OpenMM) and ON (nv_openmm_plugin, the OpenMM plugin of cuPotential), derive the speedup, give
    every result a verdict (clean, or flagged together with the reasons), write everything to a
    JSON file and draw it. Of the three demos, this is the one whose MD speeds count.

Systems
    By default 11 systems are measured, in two groups ("group" of every system in the results
    file):
      * "JACS / FEP+ benchmark set": the eight proteins of the JACS / FEP+ benchmark set (Wang et
        al., JACS 2015), whose solvated structures ship with the project under data/jacs_set/,
        ordered by atom count: mcl1 (20,303), thrombin (38,106), tyk2 (48,940), ptp1b (50,415),
        jnk1 (61,471), p38 (64,242), bace (69,983), cdk2 (96,009).
      * "reference": systems to compare with. First a small one of about 3 thousand atoms,
        benzene:3.2 (water:3.2 without openff-toolkit / openmmforcefields); at the end OpenMM's
        own DHFR (measured only when its PDB ships with the local OpenMM installation) and the
        100k-atom box of pure water that ships with the project, water_100k.
    By default only NPT is measured: according to the data contract that is the condition of the
    chart NVIDIA published. --ensembles nvt,npt measures both.
    Every system is built by cupo_targets.build_system(); --systems selects other ones.

Where the numbers are
    This file quotes no result. Speeds, speedups and their verdicts are in the JSON this script
    writes (results/demo2_md_on_off.json, laid out at the end of this text); the table on the
    terminal and the figure are generated from it. Only a result whose "clean" is true may be
    quoted without a caveat. A flagged result is still printed and still stored; it is never
    dropped and never shown without its flags.

Benchmark discipline (the method of NVIDIA's benchmark,
upstream/plugins/openmm/tests/test_bench_plugin.py; where this script departs from it is listed
in the next section)
  * system settings as upstream: PME with a 0.9 nm cutoff, Ewald tolerance 5e-4, H-bond
    constraints, rigid water, hydrogen mass 1.5 amu, LangevinMiddle at 4 fs, constraint
    tolerance 1e-5, mixed precision, 300 K, friction 1/ps, barostat at 1 bar every 25 steps.
    Force fields: amber14 + TIP3P for the proteins of the JACS set, DHFR and pure water, OpenFF
    2.2.1 for benzene
  * common start: every system is first minimised and equilibrated on stock OpenMM (NPT, 2 fs
    step, --equil-ps); both arms (and every ensemble that was asked for) start from that one
    state
  * every measurement builds a fresh Context, so the repeats do not influence each other. The
    start-up cost is not part of the speed and is recorded in two parts: context_seconds (the
    time cc.make_sim takes to build the Context) and first_use_seconds (the first step plus one
    energy read-out). They are kept apart because the plugin defers its device set-up (and the
    choice of its back end) to the first use (a comment in upstream's test
    upstream/plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend selection)
    is deferred to first use"), so context_seconds alone does not hold the start-up cost of ON.
    Every repeat records both parts; what they are on your GPU is for your own results file to
    say
  * warm-up: 500 untimed steps in all (--warmup), the first-use step among them (upstream's
    stated reason: let the GPU clocks ramp up)
  * synchronisation: every timed block ends with getState(getEnergy=True). The GPU runs
    asynchronously; only when the energy has come back is the block really finished, and only
    then is the clock read
  * timed blocks: each block is one uninterrupted step(n) call with n of at least 3000 steps
    (--block) that also lasts about 2 s (--min-block-s): after the warm-up a short untimed
    probe estimates the time per step and n is raised as far as needed; then one untimed
    calibration block of n steps is run, and when it lasted less than 0.9 x --min-block-s, n is
    set anew from the time it really took. The calibration block never enters the statistics.
    The reason for a minimum duration: the GPU telemetry needs nvidia-smi to deliver a few
    samples inside a block, and a block of a fixed number of steps has no guaranteed duration
    (that depends on the system and the GPU) and can end before the sampler has delivered them,
    which leaves the telemetry with nothing to work on. The blocks of OFF and ON may therefore
    differ in length; block_steps and probe_ms_per_step of every repeat are in the JSON
  * number of blocks: fixed, --min-blocks per measurement (8 by default). There is no stopping
    rule, so every repeat puts the same number of blocks into the pool and has the same weight.
    "stable" (the last two blocks agree within 5 %) is still recorded for every repeat, but it
    no longer decides when to stop
  * statistics: upstream reports the last block only; here all timed blocks of all repeats of
    an arm go into one pool. ns_per_day is the median of the pool; ns_per_day_low /
    ns_per_day_high are its minimum and maximum while the pool holds fewer than 40 blocks (the
    default is 4 x 8 = 32) and its 5th / 95th percentile from 40 blocks on, and bounds_kind says
    which ("min-max" or "p05-p95"). With fewer than 40 values a "5th percentile" is in effect
    the minimum under another name. ms_per_step is derived from ns_per_day. Speedup = ON median
    / OFF median; speedup_low = ON low / OFF high and speedup_high = ON high / OFF low form an
    envelope, not a confidence interval (the blocks of the two arms are not paired).
    speedup_per_repeat pairs the i-th repeat of ON with the i-th repeat of OFF (neighbours in
    the order of the measurements) and comes with its minimum and maximum
  * repeats and order: --repeats pairs per system and ensemble (4 by default) in the order OFF,
    ON, ON, OFF, OFF, ON, ON, OFF (ABBA), so that a monotonic thermal drift does not always land
    on the same arm; with an even number of pairs a drift that is linear in the measurement
    index cancels exactly. The order is recorded as settings.order and the position of every
    repeat as its order_position
  * the largest default system has 100 thousand atoms; a system above --max-atoms (450,000 by
    default) is skipped outright
  * cool-down: a pause of --cooldown-s (3 s by default) before every measurement
  * a quiet GPU and a quiet host: see "When something else is using the machine" below
  * a verdict for every result: see "Flags" below
  * metadata: environment (cc.environment_report) holds the versions of GPU, driver, CUDA
    runtime, OpenMM and plugin, the command line, a fingerprint of the code and the limits of
    the GPU. Every repeat records the temperature, power, clock, utilisation and throttle flags
    of the GPU inside its timed section (without the trace; each arm keeps the trace of its
    representative repeat), the load of the host, and which reciprocal-space back end the
    plugin picked at first use (plugin_convolution; in automatic mode the plugin tunes this
    choice at the first use of every Context, see cupo_kspace_tune_convolution in
    upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu, and the
    line it prints carries its timings of both back ends; the choice therefore belongs to one
    Context and need not be the same in every repeat)
  * reproduction: settings.reproduce in the JSON is one command with every option of this run
    spelled out; it is also printed when the run ends

Deliberate differences from the official procedure (the settings concerned are all recorded in
the results file)
  * the official run does not minimise and starts from zero velocities; here the system is
    minimised and equilibrated on stock OpenMM first and both arms start from that one
    equilibrated state, which is closer to real use
  * the official run switches DeterministicForces on for stock OpenMM; here it is off by
    default (OpenMM's default). A comment in the upstream source says stock is faster without
    it, which makes the speedup reported here the conservative one; the size of that effect was
    not measured on this machine. --stock-deterministic selects the official setting
  * the official run leaves stock OpenMM its every-step CMMotionRemover (except for its
    alchemical systems) while the plugin's integrator removes centre-of-mass motion every 100
    steps; here cc.make_sim gives both arms one removal every 100 steps, so both do the same
    amount of this work (its effect on the speed of OFF was not measured)
  * the official timed block is fixed at 3000 steps for both arms and on purpose not calibrated
    by wall-clock time; here a block also has to last about --min-block-s, so the blocks of the
    two arms may differ in length (every step(n) call has a fixed cost - for the nv
    integrator one ordinary step and one graph capture - which the faster arm spreads over
    more steps). --min-block-s 0 goes back to the official fixed length
  * the official run takes 2 to 6 blocks, reports the last one and raises when the last two
    differ by more than 5 %; here a fixed number of blocks is taken and all of them are
    reported
  * the official run locks the GPU clocks with sudo nvidia-smi -lgc / -lmc before timing
    (upstream/tests/gpu_clocks.py); here they are not locked (environment.gpu_clocks_locked is
    false). The clock of every repeat is recorded instead, and a result whose two arms ran at
    different clocks carries the note clock_mismatch (a note is not a flag and does not touch
    clean)
  * the official benchmark parameterises DHFR with amber99sb.xml + tip3p.xml; here it is
    amber14-all.xml + amber14/tip3p.xml (as in the official sample.py)

GPU clocks and throttle flags
    The driver reports throttle reasons (clocks_event_reasons.active; nvidia-smi
    --help-query-gpu explains each of them) while a power cap or a thermal limit holds the
    clocks down. A throttle flag says under which limit the GPU was running at that moment, not
    that one measurement went wrong, so a throttle flag alone does not flag a result.
    What every repeat records is the clock (p05, p50, maximum), power, temperature, the throttle
    flags as they are, and the share of the samples inside the timed section that carry a
    throttle flag (cc.GpuSampler.summary; "throttled" is true from a share of 0.1 on). What
    changes the meaning of a speedup is ON and OFF running at different clocks: the speedup then
    contains the difference of the clocks as well (the official run locks the clocks, so its two
    arms share one). clock_ratio_on_over_off is the ratio of the two arms' median clocks; when it is
    more than 5 % away from 1 the result carries the note clock_mismatch (in runs[ens].notes; a
    note is not a flag and does not touch clean). A clock ratio away from 1 says under which
    conditions the speedup was obtained: that is something to know when reading the number, not
    a defect of the measurement, hence a note and not a flag. What the clocks of the two arms
    are on your GPU is recorded for every repeat in the results file.

When something else is using the machine
    A speed measured while another job computes on the GPU means nothing: the two jobs share
    one device, and the share of each changes from moment to moment. Therefore:
      * before every measurement the script waits for the GPU to become quiet
        (cc.wait_for_quiet_gpu: at most --wait-quiet-s per measurement, 900 s by default, and at
        most --max-total-wait-s over the whole run, 1800 s by default), and it looks again as
        soon as the measurement has ended (cc.gpu_quiet_state). Both checks are made while this
        process holds no Context. "Not quiet" = one of the readings of a check shows a GPU
        utilisation above cc.QUIET_GPU_UTILIZATION_PCT
      * a foreign load found by either check makes the measurement "disturbed": it is voided and
        taken again, at most 2 more times and only while some of the wait budget is left (never
        with --wait-quiet-s 0). A measurement that is still disturbed after that is kept and
        flagged
      * when nvidia-smi cannot answer, the verdict is "unknown" (disturbed = null), flagged as
        quiet_check_unavailable and never taken for "quiet"
      * once the budget is used up there is no more waiting and no more repeating: one check,
        the measurement, the flag. The JSON then carries quiet_wait_budget_exhausted = true. An
        unattended run thus ends in bounded time whatever another job does to the GPU
      * the two checks cannot see a load that comes and goes during the measurement, and a
        steady foreign load slows every block alike, so the "last two blocks agree" stability
        test cannot see it. Those are caught by the timed blocks themselves: repeats_disagree
        compares the repeats of an arm with each other, noisy looks at the spread inside one
        repeat
      * the CPU matters as well (the host side of the integrator, WSL2 scheduling, programs on
        the Windows side): before every measurement cc.host_snapshot records the 1-minute load
        average and the duration of a fixed pure-Python loop (the canary); a repeat whose canary
        took more than 1.3 times the fastest canary of this process up to then is flagged
        cpu_contention

Flags (the verdict of a result)
    Every result (one system under one ensemble) carries flags = {"off": [...], "on": [...],
    "run": [...]} and clean (true when there is not one flag).
    Flags of an arm:
      disturbed                 a repeat had a foreign load on the GPU before or after it
      quiet_check_unavailable   the quiet check of a repeat could not tell (no answer from
                                nvidia-smi)
      unstable                  the last two blocks of a repeat differ by more than 5 %
      repeats_disagree          100 x (max - min) / median of the repeats' medians is above 10
      noisy                     100 x (max - min) / median of the time per step over the blocks
                                of one repeat is above 10
      cpu_contention            a repeat started with a canary ratio above 1.3
      non_finite                a repeat ended with a non-finite potential energy, or a timed
                                block is not a finite number
    Flags of the result:
      missing_arm               only one of the two arms has data (there is no speedup then)
    Notes of the result (runs[ens].notes, without effect on clean):
      clock_mismatch            |clock_ratio_on_over_off - 1| > 0.05
    The thresholds are recorded in settings.flag_thresholds. They are values this project chose,
    not measured quantities.
    What to do about a flagged result: a flag changes no number; it says under which conditions
    the number was measured. When results are flagged, the closing report prints one command
    that measures just those systems again (--systems NAME --repeats N, with --out pointing at
    another directory so that the results file of this run is not overwritten); run it once the
    machine is quiet (no other program computing on the GPU or on the CPU). Which results carry
    which flags is listed by the closing report of your own run.

Behaviour on failure
  * the JSON is written atomically (to .tmp, then renamed) after every single measurement, so
    an aborted process loses at most the measurement in flight. An abort() in native code is
    an end Python cannot catch. cupo_common sets CUDA_CACHE_DISABLE=1 at import, which switches
    the driver's JIT disk cache off: leave it set (python check_env.py reports it). Every
    Context therefore runs a fresh JIT, outside the timed sections
  * while the run is in progress the JSON carries an "incomplete" entry (naming the last
    finished step); it is removed when the run ends normally. A file that still has it comes
    from a run that was interrupted or whose process aborted: it is not a complete result
  * a refusal by the plugin (the System is outside what it supports) is not an error for the
    run as a whole: the reason goes under skipped or refusals and everything else is still
    measured
  * an exception from ON, or a measurement that ends with a non-finite potential energy, is an
    error, not a result: it goes under errors and the repeats that arm already has in that
    ensemble are discarded; the result is left with one arm and the flag missing_arm
  * if OFF (stock OpenMM) itself diverges, the environment or the system is at fault: that
    system is abandoned. An exception from OFF propagates (the process crashes)
  * the single-point comparison with a converged reference (accuracy.reference) is extra
    information: when it fails, the reason is stored as accuracy.reference_error and the run
    goes on
  * neither a failing figure nor an error in the closing report can change the exit status:
    the data is in the JSON and python plot_on_off.py <JSON> redraws it
  * exit status: 0 = the run is complete and both arms of every requested system and ensemble
    have data (flagged results included: a flag is a verdict, not a failure); 3 = the run is
    complete, but part of what was requested is missing and the reason is recorded (skipped,
    errors, refusals); the file on disk is final and a launcher must not run it again;
    anything else = the run did not complete (the process crashed, or the command line was
    refused), and a file it wrote still carries "incomplete"

--quick
    Checks the control flow and nothing else: 50 warm-up steps, 2 blocks of 200 steps (not
    lengthened) per measurement, 2 repeats, 1 ps of equilibration, no cool-down, two small
    systems only unless --systems is given, and results_quick/ as the output directory. The
    numbers it prints and saves are NOT measurements; the JSON marks them with
    settings.quick = true.

Before sharing results
    cuPotential is pre-release software. Under section 2.12 of its licence
    (upstream/LICENSE-cupo.txt) its performance, benchmark, accuracy or functionality data must
    not be distributed or disclosed to third parties without NVIDIA's prior written permission;
    the script prints a reminder at the end of a real run.

数据流 / data flow

    parse_options()                command line -> options, system specs, ensembles (no GPU yet)
    measurement_order()            the plan of one ensemble: off, on, on, off, ...   (ABBA)
    cc.set_quiet_wait_budget()     the whole run may wait --max-total-wait-s for a quiet GPU
    estimate_duration()            an estimate of the wall time, printed before the first system
         |
    for each system ......................................................... measure_system()
      cupo_targets.system_group()  spec -> "group" of the system in the results file
      cupo_targets.build_system()  spec -> openmm.System (a vendored target from data/, any
                                   other spec through cc.build_named())
      cc.prepare_start()           stock OpenMM: minimise + equilibrate (NPT, 2 fs) -> ONE start
      off_single_point()           energy and forces of OFF at the start
      accuracy()                   ON (Prolate) and ON (PME) against OFF at the same coordinates,
                                   then OFF and both ON against one converged reference
      for each ensemble ................................................... measure_ensemble()
        for each arm of the plan
          sleep --cooldown-s
          cc.wait_for_quiet_gpu()  wait (within the budget) for a quiet GPU       -> "before"
          cc.host_snapshot()       load average and CPU canary of the host
          attempt() -> measure()   fresh Context -> cc.time_md(): first use, warm-up, probe,
                                   calibration block, timed blocks -> release
          cc.gpu_quiet_state()     one more look at the GPU                       -> "after"
          cc.disturbed_verdict()   disturbed? void and repeat while retry_disturbed() allows
          aggregate_run()          repeats -> ARM (pooled median, bounds), speedup with its
                                   envelope and per repeat, flags, clean
          checkpoint()             JSON on disk, marked "incomplete"
         |
    cc.write_json()                the complete JSON, "incomplete" removed
    closing_report()               table with groups and flags, verdict, the command that measures
                                   flagged systems again, plot_on_off.plot_md() -> figure,
                                   reproducer command
    exit_status()                  0, or 3 when something requested is missing

运行 / run
    WSL 终端；in_env.sh 负责找到并激活 conda 环境 cupotential。
    A WSL terminal; in_env.sh finds and activates the conda environment cupotential.
        bash in_env.sh python demo2_md_on_off.py                      # 11 个默认体系，NPT
                                                                      # the 11 default systems, NPT
        bash in_env.sh python demo2_md_on_off.py --systems tyk2,cdk2  # 只测这两个蛋白
                                                                      # these two proteins only
        bash in_env.sh python demo2_md_on_off.py --ensembles nvt,npt  # 两个系综都测
                                                                      # both ensembles
        bash in_env.sh python demo2_md_on_off.py --systems water:3.2,water:5,water:8
        bash in_env.sh python demo2_md_on_off.py --repeats 5          # 5 x 8 = 40 块：上下界改用
                                                                      # p05 / p95
                                                                      # 5 x 8 = 40 blocks: the
                                                                      # bounds become p05 / p95
        bash in_env.sh python demo2_md_on_off.py --min-block-s 0      # 官方的固定 3000 步的块
                                                                      # upstream's fixed blocks of
                                                                      # 3000 steps
        bash in_env.sh python demo2_md_on_off.py --quick              # 只检查流程
                                                                      # control flow only
        bash in_env.sh python demo2_md_on_off.py --simulate --quick   # 没有 NVIDIA GPU 时
                                                                      # without an NVIDIA GPU
    Windows PowerShell:
        wsl.exe --cd <本目录 / this directory> -- bash in_env.sh python demo2_md_on_off.py
    Cursor:
        任务 / task (Terminal > Run Task..., .vscode/tasks.json):
            "cuPotential: demo2 (MD ON/OFF benchmark)"
        调试配置，仅 Cursor 连到 WSL 时可用 / launch configuration, only with Cursor attached to
        WSL (Run and Debug, .vscode/launch.json):
            "cuPotential: demo2_md_on_off.py (MD ON/OFF benchmark, real GPU)"
        要测速度时用任务或 Run Without Debugging，不要带调试器（带调试器会不会改变 ns/day，
        本机没有测过）。
        For a speed measurement use the task or Run Without Debugging and keep the debugger out
        (whether the debugger changes ns/day was not measured on this machine).
    全部选项 / every option:
        bash in_env.sh python demo2_md_on_off.py --help

用时 / duration
    默认设置的总用时还没有在本机实测。脚本在开始时打印一个估计值（estimate_duration()），它只
    用选项算：测量的次数，乘以每次测量里从选项就能知道的那几段。默认选项下是 11 个体系 x 1 个
    系综 x 2 条路径 x 4 次重复 = 88 次测量，每次冷却 3 s、前后两次安静检查各 2 s、不计时的校准
    块约 2 s、计时 8 块 x 约 2 s，合计每次 25 s，总共约 37 分钟。没有算进去的：建体系、预平衡、
    单点对比、建 Context、第一次使用、预热和试跑；3000 步跑不进 2 s 的体系，块会比 2 s 长；
    等待 GPU 空闲（整个运行合计不超过 --max-total-wait-s）和受干扰后重测的测量。这些都只会让
    实际用时比估计值长。
    --min-block-s 0 时一块要多少秒事先不知道，脚本照实说估计不出来。
    The wall time of the defaults has not been measured on this machine. At its start the script
    prints an estimate (estimate_duration()) computed from the options alone: the number of
    measurements times the parts of a measurement that the options determine. With the default
    options that is 11 systems x 1 ensemble x 2 arms x 4 repeats = 88 measurements, each with 3 s
    of cool-down, two quiet checks of 2 s, an untimed calibration block of about 2 s and 8 timed
    blocks of about 2 s, i.e. 25 s per measurement and about 37 minutes in all. Not counted:
    building the systems, the pre-equilibration, the single-point checks, Context creation,
    first use, warm-up and the probe; blocks longer than 2 s for a system that cannot do 3000
    steps in 2 s; the wait for a quiet GPU (which --max-total-wait-s bounds for the whole run)
    and every measurement repeated because it was disturbed. All of these can only make the real
    duration longer than the estimate. With --min-block-s 0 the duration of a block is not known
    beforehand, and the script says that it has no estimate.

输入 / input
    没有需要准备的输入文件：JACS 集的八个蛋白和 water_100k 读随项目提供的 data/ 里的文件。
    --systems 是逗号分隔的规格：mcl1、thrombin、tyk2、ptp1b、jnk1、p38、bace、cdk2、water_100k、
    benzene:EDGE、water:EDGE、dhfr、apoa1、pdb:FILE（EDGE 是盒子边长，单位 nm）；不给时用
    default_systems() 的列表。dhfr 和 apoa1 读 OpenMM 安装里自带的 PDB，pdb:FILE 读你给的
    已溶剂化的 PDB，benzene 和 water 现场搭建。
    No input file has to be prepared: the eight proteins of the JACS set and water_100k are read
    from the files under data/, which ship with the project. --systems is a comma-separated list
    of specs: mcl1, thrombin, tyk2, ptp1b, jnk1, p38, bace, cdk2, water_100k, benzene:EDGE,
    water:EDGE, dhfr, apoa1, pdb:FILE (EDGE is the box edge in nm); without it the list of
    default_systems() is used. dhfr and apoa1 read the PDB that ships with the OpenMM
    installation, pdb:FILE a solvated PDB of your own; benzene and water are built on the spot.

输出 / output
    目录：默认是本文件旁边的 results/；--quick 时是 results_quick/，--simulate 时是
    results_simulated/；--out 可以另行指定。
    Directory: results/ next to this file by default; results_quick/ with --quick,
    results_simulated/ with --simulate; --out names another one.
      demo2_md_on_off.json   全部结果，结构见下；每测完一次重写一次
                             all results, laid out as shown below; rewritten after every
                             measurement
      demo2_md_on_off.png    图；plot_on_off.plot_md 同时写出同名的 .svg 和 .csv（表格）
                             the figure; plot_on_off.plot_md writes an .svg and a .csv (the
                             table) of the same name next to it

demo2_md_on_off.json 的结构 / layout of demo2_md_on_off.json
    kind          "md_on_off"
    environment   cc.environment_report()：软件版本、GPU、驱动、命令行、代码指纹等；本脚本在
                  code 里补上 cupo_targets.py 的指纹
                  software versions, GPU, driver, command line, code fingerprint and more; this
                  script adds the fingerprint of cupo_targets.py under code
    settings      run_settings()：物理设置、计时设置、测量顺序、标记的阈值、复现命令
                  physical and timing settings, the order of the measurements, the thresholds of
                  the flags, the reproducer
    summary       run_summary()：{"n_requested", "n_runs", "n_clean", "n_flagged"}
    quiet_wait_budget_exhausted
                  true；只在等待预算用完的运行里出现
                  true; present only when the wait budget was used up during the run
    systems       [SYSTEM, ...]，顺序同 --systems / in the order of --systems
    incomplete    {"last_step", "note"}；只在运行过程中、或被打断的运行留下的文件里出现
                  present only while the run is in progress, or in the file an interrupted run
                  left behind
  SYSTEM（measure_system() 填写 / filled in by measure_system()）
    spec, name, description, n_atoms
    group         cupo_targets.system_group(spec)："JACS / FEP+ benchmark set" 或 "reference"；
                  建体系失败的体系也有
                  "JACS / FEP+ benchmark set" or "reference"; present for a system whose build
                  failed as well
    start         共同起点 / the common start: ensemble, equil_steps, prepare_seconds, box_nm,
                  potential_energy_kj_mol
    accuracy      {"prolate": A, "pme": A, "reference": R | null}，见 accuracy()；reference 为
                  null 时另有 "reference_error"
                  as described in accuracy(); with a null reference there is "reference_error"
                  as well
    runs          {系综: RUN}，每个测了的系综一项：默认只有 "npt"，--ensembles nvt,npt 时两项
                  {ensemble: RUN}, one item per ensemble measured: "npt" alone by default, both
                  with --ensembles nvt,npt
    skipped      整个体系被跳过的原因 / why the whole system was skipped
    errors        {系综: 错误} / {ensemble: error}
    refusals      {系综: 插件拒绝的原因} / {ensemble: why the plugin refused}
  RUN（aggregate_run()：一个体系在一个系综下的结果 / the result of one system under one ensemble）
    off, on       ARM，见 aggregate_arm()；失败的路径没有这个键
                  ARM as described in aggregate_arm(); absent for an arm that failed
    speedup, speedup_low, speedup_high, speedup_per_repeat, speedup_per_repeat_min,
    speedup_per_repeat_max, clock_ratio_on_over_off
                  只在两条路径都有数据时出现 / present only when both arms have data
    flags, clean  判定，总是出现 / the verdict, always present
  ARM（aggregate_arm()）
    ns_per_day, ns_per_day_low, ns_per_day_high, bounds_kind, ns_per_day_min, ns_per_day_max,
    ms_per_step, n_blocks, n_repeats, blocks_ns_per_day, ns_per_day_per_repeat,
    repeats_disagreement_pct, repeats ([REPEAT, ...]), steps_timed, stable, finite,
    disturbed_repeats, throttled_any, gpu, clock_mhz_p50_median, power_w_p50_median,
    temperature_c_p50_median, ns_per_day_per_gpu_board_watt, context_seconds,
    first_use_seconds, block_steps, probe_ms_per_step, notes, plugin_convolution,
    wholeStepGraphReplayCount
  REPEAT（repeat_record()：一次测量 / one measurement）
    order_position, attempts, blocks_ns_per_day, block_steps, n_blocks, ns_per_day, spread_pct,
    stable, finite, disturbed, gpu_quiet_check, host, context_seconds, first_use_seconds,
    warmup_seconds, probe_ms_per_step, calibration_block_seconds, timed_window_unix, gpu,
    ns_per_day_per_gpu_board_watt, plugin_convolution
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import statistics
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import Any

import numpy as np

import cupo_common as cc

# cupo_targets 负责随项目提供的真实体系（data/ 里 JACS / FEP+ 基准集的八个蛋白和 10 万原子的
# 水盒子），别的规格它原样交给 cc.build_named()；它还说得出每个体系在结果文件里属于哪一组。
# cupo_targets owns the real systems that ship with the project (under data/: the eight proteins
# of the JACS / FEP+ benchmark set and the 100k-atom water box) and passes every other spec on
# to cc.build_named(); it also knows to which group of the results file a system belongs.
import cupo_targets
import plot_on_off

# 一条 JSON 记录：一次测量、一条路径的汇总、一个系综、一个体系，或者整个结果文件。各自的键见
# 本文件开头"结构"一节和相应函数的文档。
# One JSON record: a measurement, the aggregate of an arm, an ensemble, a system, or the whole
# results file. Their keys are listed under "layout" in the module header and in the docstrings
# of the functions concerned.
Record = dict[str, Any]

ENSEMBLES = ("nvt", "npt")  # make_sim 只接受这两个 / the only two make_sim accepts
ARMS = ("off", "on")  # off = 原版 OpenMM / stock OpenMM, on = cuPotential

# 计时纪律的下限（本工作区的 benchmark 规则）：预热不少于 50 步，计时不少于 200 步。低于这个数的
# 设置给不出可以叫"测量"的结果，所以在碰 GPU 之前就拒绝。
# Lower limits of the benchmark discipline (the house rules of this workspace): at least 50 warm-up
# steps and at least 200 timed steps. Settings below them cannot produce anything that deserves the
# name measurement, so they are refused before the GPU is touched.
MIN_WARMUP_STEPS = 50
MIN_TIMED_STEPS = 200

# "最后两块相差多少以内算稳定"（相对值）。和官方 _stabilize() 的阈值相同；写成常量是为了让传给
# time_md 的值、写进 JSON 的值和终端提示里的值是同一个。
# How closely the last two blocks must agree to count as stable (a relative difference). The
# threshold of upstream's _stabilize(); a constant so that the value passed to time_md, the value
# written to the JSON and the value quoted on the terminal are one and the same.
BLOCK_TOLERANCE = 0.05

# 每次测量的计时块数（--min-blocks 的默认值）。块数是固定的：传给 cc.time_md 的 min_blocks 和
# max_blocks 是同一个数，所以没有停止规则，每次重复放进池子的块数相同。早先的做法是"5 到 8 块，
# 直到最后两块一致"：不稳定的重复跑满 8 块，在池子里的权重就比只跑 5 块的稳定重复大。
# The number of timed blocks per measurement (the default of --min-blocks). The number is fixed:
# cc.time_md receives one and the same value as min_blocks and max_blocks, so there is no stopping
# rule and every repeat puts the same number of blocks into the pool. The earlier rule was "5 to 8
# blocks, until the last two agree": an unstable repeat ran all 8 and so weighed more in the pool
# than a stable repeat with 5.
DEFAULT_BLOCKS = cc.MAX_BLOCKS

# 池子里的计时块达到这个数，上下界才用第 5 / 第 95 百分位数；不足时用最小值和最大值，并照实叫
# "min-max"。按线性插值，n 个数的第 5 百分位数落在第 1 和第 2 小的数之间的条件是
# 0.05 x (n - 1) < 1，也就是 n < 21；到 n = 40 时它落在第 2 和第 3 小的数之间，才不再由那一个
# 最极端的值决定。40 这个界限是本项目取的。
# From this many pooled blocks on the bounds are the 5th / 95th percentile; below it they are
# the minimum and the maximum and are called "min-max", which is what they are. With linear
# interpolation the 5th percentile of n values lies between the smallest and the second
# smallest while 0.05 x (n - 1) < 1, i.e. for n < 21; at n = 40 it lies between the second and
# the third smallest and no longer hangs on the single most extreme value. The limit of 40 is
# this project's choice.
PERCENTILE_MIN_BLOCKS = 40

# 标记的阈值（都是本项目取的值，不是测出来的量；原样写进 settings.flag_thresholds）。
#   REPEATS_DISAGREE_PCT        一条路径各次重复的中位数的 100 x (最大 - 最小) / 中位数 超过它，就是
#                               repeats_disagree。这个标记管的是别的判据漏掉的情形：同一条路径
#                               的两次重复速度相差悬殊时（比如其中一次测量期间 GPU 上有别的
#                               任务），合并后的中位数可以是两次都没有测到过的值，而每一次重复
#                               自己都能通过稳定性判据。
#   NOISY_SPREAD_PCT            一次重复内部 spread_pct（各块每步耗时的 100 x (最大 - 最小) /
#                               中位数）超过它，就是 noisy。
#   CLOCK_MISMATCH_TOLERANCE    两条路径 GPU 时钟中位数之比偏离 1 超过它，结果带上说明 clock_mismatch
#                               （说明不是标记，见 aggregate_run() 里的注释）。
# cpu_contention 的阈值是 cc.CPU_CONTENTION_RATIO，unstable 的阈值是 BLOCK_TOLERANCE。
# The thresholds of the flags (all of them values this project chose, not measured quantities;
# written to settings.flag_thresholds as they are).
#   REPEATS_DISAGREE_PCT        repeats_disagree: 100 x (max - min) / median of the medians of an
#                               arm's repeats is above it. The flag covers the case the other
#                               tests miss: when two repeats of one arm give speeds far apart
#                               (another job on the GPU during one of them, for example), the
#                               pooled median can be a value neither repeat measured, while
#                               each repeat passes the stability test by itself.
#   NOISY_SPREAD_PCT            noisy: spread_pct inside one repeat (100 x (max - min) / median
#                               of the time per step over its blocks) is above it.
#   CLOCK_MISMATCH_TOLERANCE    clock_mismatch: the ratio of the two arms' median GPU clocks is
#                               further than this from 1; the result then carries the NOTE
#                               clock_mismatch (a note is not a flag, see aggregate_run()).
# The threshold of cpu_contention is cc.CPU_CONTENTION_RATIO, that of unstable is BLOCK_TOLERANCE.
REPEATS_DISAGREE_PCT = 10.0
NOISY_SPREAD_PCT = 10.0
CLOCK_MISMATCH_TOLERANCE = 0.05

# 每个标记的一句话解释（中文，英文），收尾报告只打印出现过的那些。键的顺序就是标记在列表里的
# 顺序：先是路径的标记，最后两个是整个结果的标记。
# One sentence per flag (Chinese, English); the closing report prints those that occurred. The
# order of the keys is the order of the flags in a list: the flags of an arm first, the last two
# are the flags of the result as a whole.
FLAG_MEANING: dict[str, tuple[str, str]] = {
    "disturbed": (
        "有一次重复测量的前后，GPU 上有别的任务在计算",
        "another job was computing on the GPU before or after a repeat",
    ),
    "quiet_check_unavailable": (
        "有一次重复的安静检查给不出结论（nvidia-smi 没有回答）",
        "the quiet check of a repeat could not tell (no answer from nvidia-smi)",
    ),
    "unstable": (
        "有一次重复的最后两个计时块相差超过 %g %%" % (100 * BLOCK_TOLERANCE),
        "the last two timed blocks of a repeat differ by more than %g %%" % (100 * BLOCK_TOLERANCE),
    ),
    "repeats_disagree": (
        "各次重复的中位数相差超过 %g %%（(最大 - 最小) / 中位数）" % REPEATS_DISAGREE_PCT,
        "the medians of the repeats differ by more than %g %% ((max - min) / median)"
        % REPEATS_DISAGREE_PCT,
    ),
    "noisy": (
        "有一次重复内部各计时块相差超过 %g %%（(最大 - 最小) / 中位数）" % NOISY_SPREAD_PCT,
        "the timed blocks inside a repeat differ by more than %g %% ((max - min) / median)"
        % NOISY_SPREAD_PCT,
    ),
    "cpu_contention": (
        "有一次重复开始时，主机 CPU 的 canary 用时超过本进程到那时为止最快一次的 %g 倍"
        % cc.CPU_CONTENTION_RATIO,
        "at the start of a repeat the host's CPU canary took more than %g times as long as the "
        "fastest one of this process up to then" % cc.CPU_CONTENTION_RATIO,
    ),
    "non_finite": (
        "有一次重复结束时势能不是有限值，或者有一个计时块不是有限值",
        "a repeat ended with a non-finite potential energy, or a timed block is not finite",
    ),
    "clock_mismatch": (
        "ON 和 OFF 的 GPU 时钟中位数相差超过 %g %%" % (100 * CLOCK_MISMATCH_TOLERANCE),
        "the median GPU clocks of ON and OFF differ by more than %g %%"
        % (100 * CLOCK_MISMATCH_TOLERANCE),
    ),
    "missing_arm": (
        "两条路径只有一条有数据，没有加速比",
        "only one of the two arms has data; there is no speedup",
    ),
}

# 值得"等机器安静下来再测一次"的标记：它们说的都是测量当时的状况（GPU 或 CPU 上有别的程序、
# 块与块或重复与重复之间不一致），换一个时候测，状况可以不同。其余的标记不在此列，因为再测一次
# 改变不了它们的原因：quiet_check_unavailable（nvidia-smi 答不上来）、non_finite 和
# missing_arm（原因在 errors / refusals 里）。clock_mismatch 不是标记，是说明（runs[ens].notes）：
# 它记的是两条路径的 GPU 时钟中位数之比偏离 1 超过 CLOCK_MISMATCH_TOLERANCE，这说的是加速比是在
# 什么条件下得到的，不是测量的缺陷，见本文件开头"GPU 的时钟和降频标志"一节；它同样不会引出重测。
# 收尾报告只为带着这里的标记的结果打印重测的命令（recheck_targets()）。
# The flags for which "measure again once the machine is quiet" makes sense: each of them
# describes the circumstances of the moment (another program on the GPU or the CPU, blocks or
# repeats that disagree), and at another moment the circumstances can differ. The other flags
# are not on the list because measuring again does not touch their cause:
# quiet_check_unavailable (nvidia-smi cannot answer), non_finite and missing_arm (the reason is
# under errors / refusals). clock_mismatch is not a flag but a note (runs[ens].notes): it records
# that the ratio of the two arms' median GPU clocks is further than CLOCK_MISMATCH_TOLERANCE from
# 1, which says under which conditions the speedup was obtained and is not a defect of the
# measurement, see "GPU clocks and throttle flags" in the module header; it does not ask for a
# second measurement either. The closing report prints the command that measures again only for
# results carrying one of the flags listed here (recheck_targets()).
RECHECKABLE_FLAGS = ("disturbed", "unstable", "repeats_disagree", "noisy", "cpu_contention")

# 输出文件名。run_all.sh 的状态表和网页的 collect_results.py 都按 JSON_NAME 找结果；图存成
# PNG_NAME，plot_on_off.plot_md 另外写出同名的 .svg 和 .csv。
# The output file names. The status table of run_all.sh and the dashboard's collect_results.py
# look for the results under JSON_NAME; the figure is saved as PNG_NAME, and
# plot_on_off.plot_md writes an .svg and a .csv of the same name next to it.
JSON_NAME = "demo2_md_on_off.json"
PNG_NAME = "demo2_md_on_off.png"

# 写进 JSON 的 incomplete.note：给日后打开这个文件的人看的一句解释，所以随数据一起保存。
# The text of incomplete.note in the JSON: one sentence of explanation for whoever opens the file
# later, which is why it is stored with the data.
INCOMPLETE_NOTE = (
    "written while the run is in progress; if this entry is still in the file after the run "
    "ended, the run was interrupted or the process aborted after last_step"
)

# attempt() 返回的失败原因之一；measure_ensemble 靠它认出"OFF 发散，放弃这个体系"。
# One of the failure reasons attempt() returns; measure_ensemble recognises "OFF diverged, abandon
# the system" by it.
NON_FINITE = "non-finite potential energy"
# 一次测量因为 GPU 上有别的任务而作废后，最多再重测几次：一次测量最多做 1 + DISTURBED_RETRIES
# 遍（还要等待预算有剩余，见 retry_disturbed），最后一遍仍受干扰就保留并打上标记。2 是这里定的
# 上限，不是测出来的数。
# How often a measurement that another job on the GPU disturbed is repeated at most: one
# measurement is taken at most 1 + DISTURBED_RETRIES times (and only while some wait budget is
# left, see retry_disturbed), and when the last attempt is still disturbed it is kept and flagged.
# 2 is a limit chosen here, not a measured number.
DISTURBED_RETRIES = 2

# 精度对比用的收敛参考值：原版 PME，Ewald 容差比计时用的 5e-4 严 500 倍，双精度。两条路径的名义
# 容差相同，但 ON（Prolate 分裂）和 OFF（PME）是对同一个库仑求和的两种不同分解；只有把两者都和
# 一个收敛得多的结果相比，才看得出谁的力误差更大。说明文字原样写进 JSON。
# The converged reference of the accuracy comparison: stock PME with an Ewald tolerance 500 times
# tighter than the 5e-4 of the timed runs, in double precision. Both arms have the same nominal
# tolerance, but ON (Prolate splitting) and OFF (PME) are two different decompositions of the same
# Coulomb sum; only against a much better converged result does it show whose force error is the
# larger. The description goes into the JSON as it is.
REFERENCE_EWALD_TOLERANCE = 1e-6
REFERENCE_DESCRIPTION = "stock PME, Ewald tolerance 1e-6, double precision"

# 进程的退出码（三个 demo 共同的约定）。0：运行完成，要求的每条路径都有数据。3：运行完成，但
# 缺了一部分，原因已经记录；盘上的文件就是最终结果，启动脚本不应重跑。其他的数：进程崩溃。
# The exit status of the process (a convention the three demos share). 0: the run is complete and
# every requested arm has data. 3: the run is complete but part of it is missing and the reason is
# recorded; the file on disk is final and a launcher must not run it again. Any other number: the
# process crashed.
EXIT_COMPLETE = 0
EXIT_RECORDED_PROBLEM = 3

# 汇总表的表头和行格式（两者的列宽必须一致），以及表上下的分隔线。
# Header and row format of the summary table (their column widths must match), and the rule
# printed above and below it.
TABLE_HEADER = "%-18s %7s %-3s  %-27s  %-27s  %-7s  %-22s  %-13s  %s" % (
    "system",
    "atoms",
    "ens",
    "OFF ns/day med [low - high]",
    "ON ns/day med [low - high]",
    "bounds",
    "speedup [envelope]",
    "per repeat",
    "flags",
)
TABLE_ROW = "%-18s %7d %-3s  %-27s  %-27s  %-7s  %-22s  %-13s  %s"
RULE = "=" * 150


# ==============================================================================================
# 1. 运行计划与参数检查 / the plan of a run and the checks on its options
# ==============================================================================================
def measurement_order(repeats: int) -> list[str]:
    """返回 repeats 对 OFF/ON 测量的先后顺序（ABBA）：off, on, on, off, off, on, ...
    Return the order of `repeats` OFF/ON pairs (ABBA): off, on, on, off, off, on, ...

    为什么不用简单的 off, on, off, on：如果 GPU 在连续负载下越来越热、越来越慢（单调漂移），简单
    交替时 ON 永远排在 OFF 后面，漂移全算在 ON 头上。相邻两对交换先后以后，偶数对时（默认 4 对：
    off, on, on, off, off, on, on, off）随测量序号线性变化的漂移在两条路径上正好抵消；奇数对时
    两条路径的平均位置还差 1 / repeats 个测量位（简单交替总是差 1 个）。
    Why not plain off, on, off, on: if the GPU gets hotter and slower under sustained load (a
    monotonic drift), plain alternation always measures ON after OFF and charges the whole drift
    to ON. With every second pair swapped, a drift that is linear in the measurement index cancels
    exactly between the arms for an even number of pairs (the default of 4: off, on, on, off, off,
    on, on, off); for an odd number the mean positions of the two arms still differ by
    1 / repeats of a slot (always a whole slot when alternating).

    第 i 对的两次测量在顺序里相邻，所以 aggregate_run() 把 ON 的第 i 次重复和 OFF 的第 i 次重复
    配成一对算 speedup_per_repeat。
    The two measurements of pair i are neighbours in the order, which is why aggregate_run() pairs
    the i-th repeat of ON with the i-th repeat of OFF for speedup_per_repeat.

    参数 / Args:
        repeats: 每条路径测几次（OFF/ON 的对数）。命令行要求 >= 1；0 得到空列表。
            Measurements per arm (the number of OFF/ON pairs). The command line requires >= 1;
            0 gives an empty list.

    返回 / Returns:
        长度为 2 x repeats 的列表，元素是 "off" 或 "on"，两者各出现 repeats 次。
        A list of length 2 x repeats holding "off" and "on", `repeats` times each.
    """
    order: list[str] = []
    for pair in range(repeats):
        order.extend(("off", "on") if pair % 2 == 0 else ("on", "off"))
    return order


def parse_ensembles(text: str) -> list[str]:
    """把 --ensembles 的值拆成系综名的列表：小写、去重、保持给出的先后顺序。
    Split the --ensembles value into a list of ensemble names: lower case, de-duplicated, in the
    order given.

    参数 / Args:
        text: 逗号分隔的系综名，例如 "nvt,npt"。大小写和两边的空格不计，空项忽略。
            Comma-separated ensemble names such as "nvt,npt". Case and surrounding blanks do not
            matter; empty items are ignored.

    返回 / Returns:
        由 "nvt" 和 "npt" 组成的非空列表，例如 ["nvt", "npt"]。
        A non-empty list made of "nvt" and "npt", for example ["nvt", "npt"].

    抛出 / Raises:
        ValueError: 出现 nvt / npt 以外的名字，或者一个名字都没有。文字是中英双语的，调用者把它
            交给 parser.error。
            A name other than nvt / npt, or no name at all. The text is bilingual; the caller
            hands it to parser.error.
    """
    names: list[str] = []
    for raw in text.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in ENSEMBLES:
            raise ValueError(
                "--ensembles 只接受 nvt 和 npt（逗号分隔），这里出现了 %r / "
                "--ensembles takes nvt and npt only (comma separated), got %r"
                % (raw.strip(), raw.strip())
            )
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("--ensembles 不能为空 / --ensembles must not be empty")
    return names


def timing_problems(args: argparse.Namespace) -> list[str]:
    """列出计时选项里违反 benchmark 纪律或没有意义的地方；空列表表示可以开始。
    List what is wrong with the timing options (against the benchmark discipline, or meaningless);
    an empty list means the run may start.

    检查的是 repeats、min_blocks、warmup、block、cooldown_s 和 equil_ps。--min-block-s、
    --wait-quiet-s 和 --max-total-wait-s 不检查：零或负值只是把"加长计时块"、"等待 GPU 空闲"和
    "受干扰后重测"关掉。这里不碰 GPU。
    Checked: repeats, min_blocks, warmup, block, cooldown_s and equil_ps. --min-block-s,
    --wait-quiet-s and --max-total-wait-s are not checked: zero or a negative value merely switches
    off the lengthening of blocks, the wait for a quiet GPU, or the repeating of disturbed
    measurements. The GPU is not touched here.

    参数 / Args:
        args: 解析后的命令行选项；--quick 的覆盖必须已经生效。
            The parsed command-line options; the --quick overrides must have been applied already.

    返回 / Returns:
        中英双语的问题说明，每个问题一条。
        Bilingual descriptions of the problems, one item each.
    """
    problems: list[str] = []
    if args.repeats < 1:
        problems.append("--repeats 至少为 1 / --repeats must be at least 1")
    if args.min_blocks < 2:
        # 少于 2 块就无法判断"最后两块是否一致"。没有上限：块数是固定的，要多少块就跑多少块。
        # Fewer than 2 blocks cannot be judged for agreement. There is no upper limit: the number
        # of blocks is fixed, and as many are run as are asked for.
        problems.append("--min-blocks 至少为 2 / --min-blocks must be at least 2")
    if args.warmup < MIN_WARMUP_STEPS:
        problems.append(
            "--warmup 至少为 %d 步 / --warmup must be at least %d steps"
            % (MIN_WARMUP_STEPS, MIN_WARMUP_STEPS)
        )
    if args.block < 1 or args.block * args.min_blocks < MIN_TIMED_STEPS:
        problems.append(
            "--block x --min-blocks 至少为 %d 个计时步 / "
            "--block x --min-blocks must give at least %d timed steps"
            % (MIN_TIMED_STEPS, MIN_TIMED_STEPS)
        )
    if args.cooldown_s < 0 or args.equil_ps < 0:
        problems.append(
            "--cooldown-s 和 --equil-ps 不能为负 / --cooldown-s and --equil-ps must not be negative"
        )
    return problems


def default_systems(quick: bool) -> list[str]:
    """返回没有给 --systems 时要测的体系（cupo_targets.build_system 的规格字符串）。
    Return the systems measured when --systems is not given (spec strings for
    cupo_targets.build_system).

    完整的默认列表按这个顺序（数据契约定的）：
      1. benzene:3.2：约 3 千原子的小体系，作为最小的一个参照点；没有 openff-toolkit /
         openmmforcefields 时换成 water:3.2。
      2. JACS / FEP+ 基准集的八个蛋白，按原子数从小到大（cupo_targets.JACS_TARGETS）：mcl1、
         thrombin、tyk2、ptp1b、jnk1、p38、bace、cdk2，从 2 万到 9.6 万个原子。
      3. dhfr：OpenMM 自带的 DHFR；本机的 OpenMM 安装里没有它的 PDB 时不列入，不下载。
      4. water_100k：随项目提供的 10 万原子纯水盒子。
    JACS 集的蛋白和 water_100k 不看文件在不在就列入：data/ 里缺了哪个文件，那个体系在结果里
    记为 skipped 并写明原因，而不是从列表里悄悄消失。
    The full default list, in this order (set by the data contract):
      1. benzene:3.2: a small system of about 3 thousand atoms as the smallest point of
         reference; water:3.2 without openff-toolkit / openmmforcefields.
      2. the eight proteins of the JACS / FEP+ benchmark set by atom count
         (cupo_targets.JACS_TARGETS): mcl1, thrombin, tyk2, ptp1b, jnk1, p38, bace, cdk2, from 20
         to 96 thousand atoms.
      3. dhfr: OpenMM's own DHFR; left out when its PDB is not in the local OpenMM installation.
         Nothing is downloaded.
      4. water_100k: the 100k-atom box of pure water that ships with the project.
    The proteins of the JACS set and water_100k are listed without a look at the disk: when a
    file is missing under data/, that system is recorded as skipped together with the reason
    instead of vanishing from the list unnoticed.

    参数 / Args:
        quick: True 时只给两个小体系（3.2 nm 的苯或水，加 4.0 nm 的纯水），供 --quick 检查流程。
            True gives two small systems only (benzene or water at 3.2 nm, plus pure water at
            4.0 nm), for the control-flow check of --quick.

    返回 / Returns:
        规格字符串的列表；完整的默认列表有 11 项（没有 DHFR 的 PDB 时 10 项）。
        A list of spec strings; the full default list has 11 items (10 without the PDB of DHFR).
    """
    try:
        import openff.toolkit  # noqa: F401
        import openmmforcefields  # noqa: F401

        kind = "benzene"
    except ImportError:
        kind = "water"
    if quick:
        # 只检查流程：两个小体系就够了。
        # A control-flow check: two small systems are enough.
        return ["%s:3.2" % kind, "water:4.0"]
    # 小体系排在最前面：3.2 nm 的苯体系有 3,183 个原子（建好的体系里数出来的），比 JACS 集里
    # 最小的蛋白体系小六倍多。
    # The small system comes first: the 3.2 nm benzene system has 3,183 atoms (counted in the
    # built system), more than six times fewer than the smallest protein system of the JACS
    # set.
    specs = ["%s:3.2" % kind, *cupo_targets.JACS_TARGETS]
    # DHFR（23,558 原子）的 PDB 取自本地的 OpenMM 安装，没有就不加，不下载。
    # The PDB of DHFR (23,558 atoms) comes from the local OpenMM installation and is
    # left out when absent. Nothing is downloaded.
    if cc.find_openmm_benchmark("dhfr"):
        specs.append("dhfr")
    specs.append("water_100k")
    return specs


def explicit_out(out: str) -> str | None:
    """用户自己指定了 --out 时返回它的绝对路径；还是默认值时返回 None。
    Return the absolute path of --out when the user chose a directory; None while it still has its
    default.

    必须在 cc.output_dir() 之前调用：那个函数会把 args.out 改成最终的目录（--quick 和 --simulate 时
    是另一个默认目录），之后就分不清这个目录是用户给的还是默认的了。绝对路径是为了让复现命令从
    哪个目录执行都指向同一个地方。
    Has to be called before cc.output_dir(): that function replaces args.out by the final directory
    (another default one with --quick or --simulate), after which a directory the user chose can no
    longer be told from a default. The path is absolute so that the reproducer points at the same
    place whatever directory it is run from.

    参数 / Args:
        out: 命令行解析出来的 --out，尚未被 cc.output_dir() 改过。
            --out as parsed from the command line, not yet touched by cc.output_dir().
    """
    chosen = os.path.abspath(out)
    return None if chosen == os.path.abspath(cc.DEFAULT_OUT) else chosen


def reproducer_command(
    args: argparse.Namespace,
    specs: list[str],
    ensembles: list[str],
    simulate: bool,
    out: str | None = None,
) -> str:
    """返回一条能重复本次运行的 shell 命令，全部选项都明确写出（不依赖默认值）。
    Return one shell command that repeats this run, with every option spelled out (independent of
    the defaults).

    写出的选项：--systems --ensembles --repeats --warmup --block --min-blocks --min-block-s
    --equil-ps --cooldown-s --wait-quiet-s --max-total-wait-s --max-atoms --seed --precision，
    以及用到了的 --device-index、--out（用户指定了目录时）、--theme（不是默认的 light 时）、
    --stock-deterministic、--quick、--simulate。浮点数用 repr 写出，重新解析后得到的是同一个数。
    命令以 bash in_env.sh python demo2_md_on_off.py 开头（cc.reproduce_command），要在本项目目录里
    执行。
    Spelled out: --systems --ensembles --repeats --warmup --block --min-blocks --min-block-s
    --equil-ps --cooldown-s --wait-quiet-s --max-total-wait-s --max-atoms --seed --precision and,
    where they were used, --device-index, --out (when the user chose a directory), --theme (when it
    is not the default light), --stock-deterministic, --quick, --simulate. Floats are written with
    repr, so parsing them again gives the very same number. The command starts with
    bash in_env.sh python demo2_md_on_off.py (cc.reproduce_command) and has to be run in this
    project's directory.

    参数 / Args:
        args: 解析后的命令行选项。--quick 的覆盖已经生效，所以写出的是实际用的值。
            The parsed command-line options. The --quick overrides are applied already, so the
            values written are the ones really used.
        specs: 实际要测的体系规格；默认列表在这里已经展开。
            The system specs actually measured; a default list is expanded by now.
        ensembles: 实际要测的系综。 / The ensembles actually measured.
        simulate: 是否是模拟运行（--simulate 或 CUPO_SIMULATE=1）。
            Whether this is a simulated run (--simulate or CUPO_SIMULATE=1).
        out: explicit_out() 的返回值：用户指定的输出目录，或 None（默认目录）。
            The return value of explicit_out(): the output directory the user chose, or None (the
            default directory).

    返回 / Returns:
        一行命令，可以直接粘贴到 shell 里。
        One line, ready to be pasted into a shell.
    """
    options = ["--systems", ",".join(specs), "--ensembles", ",".join(ensembles)]
    options += ["--repeats", str(args.repeats), "--warmup", str(args.warmup)]
    options += ["--block", str(args.block), "--min-blocks", str(args.min_blocks)]
    options += ["--min-block-s", repr(float(args.min_block_s))]
    options += ["--equil-ps", repr(float(args.equil_ps))]
    options += ["--cooldown-s", repr(float(args.cooldown_s))]
    options += ["--wait-quiet-s", repr(float(args.wait_quiet_s))]
    options += ["--max-total-wait-s", repr(float(args.max_total_wait_s))]
    options += ["--max-atoms", str(args.max_atoms), "--seed", str(args.seed)]
    options += ["--precision", str(args.precision)]
    if args.device_index is not None:
        options += ["--device-index", str(args.device_index)]
    if out is not None:
        options += ["--out", out]
    if args.theme != "light":
        options += ["--theme", str(args.theme)]
    if args.stock_deterministic:
        options.append("--stock-deterministic")
    if args.quick:
        options.append("--quick")
    if simulate:
        options.append("--simulate")
    return cc.reproduce_command("demo2_md_on_off.py", options)


def flag_thresholds() -> Record:
    """返回各个标记的阈值，写进 settings.flag_thresholds。
    Return the thresholds of the flags, for settings.flag_thresholds.

    键 / keys:
        unstable_block_tolerance    BLOCK_TOLERANCE：最后两块的相对差 / relative difference of the
                                    last two blocks
        repeats_disagree_pct        REPEATS_DISAGREE_PCT (%)
        noisy_spread_pct            NOISY_SPREAD_PCT (%)
        cpu_contention_ratio        cc.CPU_CONTENTION_RATIO
        clock_mismatch_tolerance    CLOCK_MISMATCH_TOLERANCE：时钟之比与 1 的差 / distance of the
                                    clock ratio from 1
        percentile_min_blocks       PERCENTILE_MIN_BLOCKS：从多少块起上下界用 p05 / p95 /
                                    the number of blocks from which the bounds are p05 / p95
    """
    return {
        "unstable_block_tolerance": BLOCK_TOLERANCE,
        "repeats_disagree_pct": REPEATS_DISAGREE_PCT,
        "noisy_spread_pct": NOISY_SPREAD_PCT,
        "cpu_contention_ratio": cc.CPU_CONTENTION_RATIO,
        "clock_mismatch_tolerance": CLOCK_MISMATCH_TOLERANCE,
        "percentile_min_blocks": PERCENTILE_MIN_BLOCKS,
    }


def quiet_check_parameters() -> Record:
    """返回一次"GPU 是否安静"检查的参数，写进 settings.quiet_check。
    Return the parameters of one quiet-GPU check, for settings.quiet_check.

    数值直接读自 cc.gpu_foreign_load() 的签名（它的默认参数），不是在这里另抄一份：本脚本从不给
    这个检查传别的值，所以文件里记的一定是检查实际用的值，那个函数以后增减参数也跟着变。
    The values are read from the signature of cc.gpu_foreign_load() (its default arguments) instead
    of being copied here: this script never passes the check any other value, so the file is
    certain to record what the check really uses, and it follows when that function gains or loses
    a parameter.

    返回 / Returns:
        {参数名: 默认值}，包括除 GPU 序号 index 以外的每一个参数。按约定至少有
        utilization_limit_pct（利用率门槛，%）、samples（一次检查读几次）和 pause_s（两次读数之间
        的秒数）。
        {parameter: default} for every parameter except the GPU index. By contract there are at
        least utilization_limit_pct (the utilisation limit, %), samples (readings per check) and
        pause_s (seconds between two readings).
    """
    parameters = inspect.signature(cc.gpu_foreign_load).parameters
    return {
        name: parameter.default
        for name, parameter in parameters.items()
        if name != "index" and parameter.default is not inspect.Parameter.empty
    }


def quiet_check_seconds() -> float:
    """返回一次安静检查里两次读数之间等待的秒数之和，由 quiet_check_parameters() 算出。
    Return the seconds one quiet check spends pausing between its readings, worked out from
    quiet_check_parameters().

    算法是 cc.gpu_foreign_load() 文档里写的那一条：max(pause_s, settle_s) + (samples - 2) x
    pause_s（第一次和第二次读数之间至少隔 settle_s，之后每两次之间隔 pause_s）。nvidia-smi 自己
    每次调用的用时不在其中，所以这是一次检查用时的下限；nvidia-smi 答不上来时检查提前结束，那时
    连这个数也用不到。只用来估计总用时（estimate_duration()），不参与任何测量。
    The rule is the one in the docstring of cc.gpu_foreign_load(): max(pause_s, settle_s) +
    (samples - 2) x pause_s (at least settle_s between the first and the second reading, pause_s
    between any two after that). The time of the nvidia-smi calls themselves is not in it, which
    makes it a lower limit of what one check takes; a check that nvidia-smi cannot answer ends
    early and does not even take this long. Used for the estimate of the wall time only
    (estimate_duration()); it takes part in no measurement.
    """
    parameters = quiet_check_parameters()
    pause = float(parameters.get("pause_s", 0.0))
    settle = float(parameters.get("settle_s", pause))
    samples = max(2, int(parameters.get("samples", 2)))
    return max(pause, settle) + (samples - 2) * pause


def estimate_duration(
    n_systems: int,
    n_ensembles: int,
    repeats: int,
    n_blocks: int,
    min_block_s: float,
    cooldown_s: float,
    quiet_check_s: float,
) -> Record:
    """只用选项估计整个运行的用时：测量的次数，乘以一次测量里从选项就能知道的那几段。
    Estimate the wall time of the whole run from the options alone: the number of measurements
    times the parts of one measurement that the options determine.

    一次测量算进去的：冷却 cooldown_s；测量前后各一次安静检查，每次 quiet_check_s；min_block_s
    大于 0 时，再加 1 个不计时的校准块和 n_blocks 个计时块，每块按 min_block_s 算（cc.time_md
    把每块加长到大约这么久）。
    没有算进去的，因为从选项算不出来：建体系、预平衡、单点对比、建 Context、第一次使用、预热和
    试跑；--block 步本身就超过 min_block_s 的体系，块比 min_block_s 长；等待 GPU 空闲和受干扰后
    的重测。这几项都不会是负的，所以它们只会让实际用时比估计值长。被跳过的体系则让实际用时变短。
    min_block_s 不大于 0 时，每块是固定的 --block 步，一块要多少秒取决于体系的速度，事先不知道：
    这时 blocks_counted 为 False，seconds 里只有冷却和安静检查，不能当成总用时的估计。
    这是估计值，不是测量：只在开始时打印（duration_message()），不写进结果文件。
    Counted for one measurement: the cool-down cooldown_s; one quiet check before and one after
    it, quiet_check_s each; and, when min_block_s is above 0, 1 untimed calibration block plus
    n_blocks timed blocks at min_block_s each (cc.time_md lengthens every block to about that).
    Not counted, because the options do not determine it: building the systems, the
    pre-equilibration, the single-point checks, Context creation, first use, warm-up and the
    probe; blocks longer than min_block_s for a system whose --block steps alone exceed it; the
    wait for a quiet GPU and measurements repeated after a disturbance. None of these can be
    negative, so they can only make the real duration longer than the estimate. A system that is
    skipped, on the other hand, makes it shorter.
    With min_block_s not above 0 a block has a fixed --block steps, and how many seconds that
    takes depends on the speed of the system, which is not known beforehand: blocks_counted is
    then False and seconds holds cool-down and quiet checks only, which must not pass for an
    estimate of the total.
    This is an estimate, not a measurement: it is printed at the start (duration_message()) and
    not written to the results file.

    参数 / Args:
        n_systems: 要测的体系数。 / Number of systems to measure.
        n_ensembles: 每个体系测几个系综。 / Ensembles measured per system.
        repeats: 每个体系、每个系综测几对 OFF/ON（--repeats）。
            OFF/ON pairs per system and ensemble (--repeats).
        n_blocks: 每次测量的计时块数（--min-blocks）。
            Timed blocks per measurement (--min-blocks).
        min_block_s: 每块大约持续的秒数（--min-block-s）；不大于 0 表示每块固定 --block 步。
            About how long a block lasts in seconds (--min-block-s); not above 0 means a fixed
            --block steps per block.
        cooldown_s: 每次测量前的冷却时间 (s)（--cooldown-s）。
            The pause before every measurement in seconds (--cooldown-s).
        quiet_check_s: 一次安静检查的用时 (s)，见 quiet_check_seconds()。
            The duration of one quiet check in seconds, see quiet_check_seconds().

    返回 / Returns:
        字典 / a dict:
            n_systems, n_ensembles, repeats, n_blocks, min_block_seconds, cooldown_seconds,
            quiet_check_seconds     原样记下的七个参数 / the seven arguments as they came
            measurements            测量的次数 = 体系数 x 系综数 x 2 条路径 x 重复数
                                    number of measurements = systems x ensembles x 2 arms x
                                    repeats
            blocks_counted          bool，计时块和校准块有没有算进去（min_block_s > 0）
                                    whether the timed blocks and the calibration block are
                                    counted (min_block_s > 0)
            seconds_per_measurement 一次测量算进去的秒数 / seconds counted for one measurement
            seconds                 measurements x seconds_per_measurement
    """
    measurements = n_systems * n_ensembles * len(ARMS) * repeats
    blocks_counted = min_block_s > 0.0
    per_measurement = cooldown_s + 2.0 * quiet_check_s
    if blocks_counted:
        per_measurement += (1 + n_blocks) * min_block_s
    return {
        "n_systems": n_systems,
        "n_ensembles": n_ensembles,
        "repeats": repeats,
        "n_blocks": n_blocks,
        "min_block_seconds": min_block_s,
        "cooldown_seconds": cooldown_s,
        "quiet_check_seconds": quiet_check_s,
        "measurements": measurements,
        "blocks_counted": blocks_counted,
        "seconds_per_measurement": per_measurement,
        "seconds": measurements * per_measurement,
    }


def duration_text(seconds: float) -> str:
    """把一段秒数写成给人看的文字：两分钟以内写秒，两小时以内写分钟，再长写小时。
    Write a number of seconds for people: seconds below two minutes, minutes below two hours,
    hours beyond that.

    参数 / Args:
        seconds: 秒数，不为负。 / A number of seconds, not negative.
    """
    if seconds < 120.0:
        return "%.0f s" % seconds
    if seconds < 7200.0:
        return "%.0f min" % (seconds / 60.0)
    return "%.1f h" % (seconds / 3600.0)


def duration_message(
    estimate: Record, block_steps: int, max_total_wait_s: float
) -> tuple[str, str]:
    """把 estimate_duration() 的结果写成开始时打印的那条消息，返回 (中文, 英文)。
    Turn the result of estimate_duration() into the message printed at the start; returns
    (Chinese, English).

    消息明说这是估计值，写出它是怎么算的、没有算进去什么。计时块没有算进去时
    （blocks_counted 为 False）不给总数，而是说明为什么估计不出来。
    The message says in so many words that this is an estimate, how it is computed and what it
    leaves out. When the timed blocks are not counted (blocks_counted is False) it gives no total
    and says why there is no estimate instead.

    参数 / Args:
        estimate: estimate_duration() 的返回值。 / The return value of estimate_duration().
        block_steps: --block，每块至少的步数；只用在文字里。
            --block, the least number of steps per block; used in the text only.
        max_total_wait_s: --max-total-wait-s，整个运行等待 GPU 空闲的上限 (s)；只用在文字里。
            --max-total-wait-s, the limit of the whole run's wait for a quiet GPU in seconds; used
            in the text only.
    """
    counts = (
        estimate["measurements"],
        estimate["n_systems"],
        estimate["n_ensembles"],
        len(ARMS),
        estimate["repeats"],
    )
    if not estimate["blocks_counted"]:
        numbers = (
            block_steps,
            *counts,
            duration_text(estimate["seconds"]),
            estimate["cooldown_seconds"],
            estimate["quiet_check_seconds"],
        )
        return (
            "预计用时：估计不出来。--min-block-s 不大于 0 时每块固定 --block = %d 步，一块要多少秒"
            "取决于每个体系的速度，事先不知道。从选项能算出的只有：%d 次测量（%d 个体系 x %d 个"
            "系综 x %d 条路径 x %d 次重复），它们的冷却和安静检查合计约 %s（每次 %g s + 2 x %g s）。"
            % numbers,
            "estimated duration: no estimate. With --min-block-s not above 0 a block has a fixed "
            "--block = %d steps, and how many seconds that takes depends on the speed of each "
            "system, which is not known beforehand. All the options determine is: %d measurements "
            "(%d systems x %d ensemble(s) x %d arms x %d repeats), whose cool-down and quiet "
            "checks alone come to about %s (%g s + 2 x %g s each)." % numbers,
        )
    numbers = (
        duration_text(estimate["seconds"]),
        *counts,
        estimate["seconds_per_measurement"],
        estimate["cooldown_seconds"],
        estimate["quiet_check_seconds"],
        estimate["n_blocks"],
        estimate["min_block_seconds"],
        block_steps,
        max_total_wait_s,
    )
    return (
        "预计用时（估计值，不是测量）：约 %s。算法：%d 次测量（%d 个体系 x %d 个系综 x %d 条路径 x "
        "%d 次重复），每次按 %g s 计 = 冷却 %g s + 前后两次安静检查各 %g s + 1 个不计时的校准块和 "
        "%d 个计时块、每块约 %g s。没有算进去的：建体系、预平衡、单点对比、建 Context、第一次"
        "使用、预热和试跑；--block = %d 步本身就超过这个时长的体系，块会更长；等待 GPU 空闲"
        "（整个运行最多 %g s）和受干扰后的重测。没有算进去的这几项只会让实际用时更长。" % numbers,
        "estimated duration (an estimate, not a measurement): about %s. How it is computed: %d "
        "measurements (%d systems x %d ensemble(s) x %d arms x %d repeats), each counted as %g s "
        "= %g s of cool-down + two quiet checks of %g s + 1 untimed calibration block and %d "
        "timed blocks of about %g s. Not counted: building the systems, the pre-equilibration, "
        "the single-point checks, Context creation, first use, warm-up and the probe; longer "
        "blocks for a system whose --block = %d steps alone exceed that duration; the wait for a "
        "quiet GPU (at most %g s over the whole run) and measurements repeated after a "
        "disturbance. What is not counted can only add to the real duration." % numbers,
    )


def run_settings(
    args: argparse.Namespace,
    specs: list[str],
    ensembles: list[str],
    order: list[str],
    reproduce: str,
) -> Record:
    """返回写进 JSON 的 "settings"：物理设置、计时设置、判定的阈值和决定本次运行的全部选项。
    Return the "settings" block of the JSON: the physical settings, the timing settings, the
    thresholds of the verdict and every option that defines this run.

    键 / keys:
        物理设置（cupo_common 的常量）/ physical settings (constants of cupo_common):
            timestep_fs, cutoff_nm, ewald_tolerance, hydrogen_mass_amu, temperature_k,
            friction_per_ps, pressure_bar, barostat_frequency（步 / steps）, constraint_tolerance,
            com_removal_every_steps
        计时设置 / timing settings:
            warmup_steps, block_steps（即 --block；实际用的步数在每次重复的 block_steps 里 /
            --block as given; the steps actually used are block_steps of every repeat）,
            n_blocks（每次测量固定的计时块数 / the fixed number of timed blocks per measurement）,
            min_blocks, max_blocks（都等于 n_blocks，留给旧的读者 / both equal to n_blocks, kept
            for older readers）, min_block_seconds, block_tolerance, repeats,
            order（"off,on,on,off,..."）, statistic（文字说明 / a sentence）
        安静检查与判定 / quiet check and verdict:
            wait_quiet_s, max_total_wait_s, disturbed_retries, quiet_check
            （quiet_check_parameters()）, flag_thresholds（flag_thresholds()）
        运行的定义 / definition of the run:
            stock_deterministic_forces, start（文字说明 / a sentence）, reference_single_point
            （收敛参考值的定义 / the definition of the converged reference）, system_specs,
            ensembles, equil_ps, cooldown_s, max_atoms, seed, quick, reproduce

    参数 / Args:
        args: 解析后的命令行选项（--quick 的覆盖已经生效）。
            The parsed command-line options (with the --quick overrides applied).
        specs: 实际要测的体系规格。 / The system specs actually measured.
        ensembles: 实际要测的系综。 / The ensembles actually measured.
        order: 测量循环实际使用的那个列表，所以 settings.order 记的是真正执行的顺序。
            The very list the measurement loop iterates over, so settings.order records the order
            that was actually run.
        reproduce: reproducer_command() 的返回值。 / The return value of reproducer_command().

    返回 / Returns:
        只含 JSON 能表示的值的字典。 / A dict of JSON-representable values only.
    """
    return {
        "timestep_fs": cc.TIMESTEP_FS,
        "cutoff_nm": cc.CUTOFF_NM,
        "ewald_tolerance": cc.EWALD_TOLERANCE,
        "hydrogen_mass_amu": cc.HYDROGEN_MASS_AMU,
        "temperature_k": cc.TEMPERATURE_K,
        "friction_per_ps": cc.FRICTION_PER_PS,
        "pressure_bar": cc.PRESSURE_BAR,
        "barostat_frequency": cc.BAROSTAT_FREQUENCY,
        "constraint_tolerance": cc.CONSTRAINT_TOLERANCE,
        "com_removal_every_steps": cc.COM_FREQUENCY,
        "warmup_steps": args.warmup,
        "block_steps": args.block,
        "n_blocks": args.min_blocks,
        "min_blocks": args.min_blocks,
        "max_blocks": args.min_blocks,
        "min_block_seconds": args.min_block_s,
        "block_tolerance": BLOCK_TOLERANCE,
        "repeats": args.repeats,
        "order": ",".join(order),
        "statistic": "ns_per_day = median over all timed blocks of all repeats of an arm; "
        "ns_per_day_low / ns_per_day_high = minimum / maximum of that pool below %d blocks, "
        "5th / 95th percentile from %d blocks on (bounds_kind says which); speedup_low / "
        "speedup_high = an envelope from opposite bounds, not a confidence interval"
        % (PERCENTILE_MIN_BLOCKS, PERCENTILE_MIN_BLOCKS),
        "wait_quiet_s": args.wait_quiet_s,
        "max_total_wait_s": args.max_total_wait_s,
        "disturbed_retries": DISTURBED_RETRIES,
        "quiet_check": quiet_check_parameters(),
        "flag_thresholds": flag_thresholds(),
        "stock_deterministic_forces": bool(args.stock_deterministic),
        "start": "minimised and equilibrated on stock OpenMM (NPT, 2 fs), shared by both arms",
        "reference_single_point": {
            "description": REFERENCE_DESCRIPTION,
            "ewald_tolerance": REFERENCE_EWALD_TOLERANCE,
        },
        "system_specs": specs,
        "ensembles": ensembles,
        "equil_ps": args.equil_ps,
        "cooldown_s": args.cooldown_s,
        "max_atoms": args.max_atoms,
        "seed": args.seed,
        "quick": bool(args.quick),
        "reproduce": reproduce,
    }


# ==============================================================================================
# 2. 单次测量 / one measurement
# ==============================================================================================
def measure(
    start: cc.StartState,
    engine: str,
    plat: cc.Plat,
    nv: ModuleType,
    ensemble: str,
    args: argparse.Namespace,
) -> Record:
    """做一次测量并返回它的记录：建 Context -> 第一次使用、预热、计时 -> 释放 Context。
    One measurement and its record: build the Context; first use, warm-up and timing; release the
    Context.

    每次测量都新建 Context，所以每一次都从同一个起点、带着完整的预热开始，重复之间互不影响。
    计时块的个数是固定的 args.min_blocks（min_blocks 和 max_blocks 传同一个值）。
    Every measurement builds a fresh Context, so each one starts from the same state with a full
    warm-up and the repeats do not influence each other. The number of timed blocks is fixed at
    args.min_blocks (one and the same value is passed as min_blocks and max_blocks).

    参数 / Args:
        start: 这个体系的共同起点。 / The common start of this system.
        engine: "off" 或 "on"。 / "off" or "on".
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块（--simulate 时是模拟器）。 / The plugin module (the simulator with --simulate).
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        args: 命令行选项；这里用到 seed、stock_deterministic、warmup、block、min_blocks、
            min_block_s。
            The command-line options; seed, stock_deterministic, warmup, block, min_blocks and
            min_block_s are used here.

    返回 / Returns:
        cc.time_md() 的字典，另加 notes 和 gpu 两个键：
        The dict of cc.time_md() plus the two keys notes and gpu:
            blocks_ns_per_day, blocks_ms_per_step   每个计时块 / every timed block
            ns_per_day, ms_per_step                 各块的中位数 / median over the blocks
            spread_pct                              100 x (最大 - 最小) / 中位数，按每步耗时算
                                                    100 x (max - min) / median of the time per step
            stable                                  最后两块相差不超过 BLOCK_TOLERANCE
                                                    the last two blocks agree within BLOCK_TOLERANCE
            finite                                  结束时势能是有限值
                                                    the final potential energy is finite
            block_steps, n_blocks, steps_timed      每块的步数、块数、计时的总步数
                                                    steps per block, blocks, steps timed in all
            timed_window_unix                       计时区间的起止（Unix 秒）
                                                    start and end of the timed section (Unix s)
            final_potential_kj_mol                  结束时的势能 (kJ/mol)
                                                    the final potential energy (kJ/mol)
            first_use_seconds                       第一步加一次取能量的用时 (s)；插件的设备端
                                                    初始化发生在这里
                                                    the first step plus one energy read-out (s);
                                                    this is where the plugin sets up its device side
            warmup_seconds                          其余预热步的用时 (s)
                                                    the rest of the warm-up (s)
            probe_ms_per_step                       试跑估出的每步耗时 (ms)；没有试跑时为 None
                                                    time per step estimated by the probe (ms);
                                                    None without a probe
            calibration_block_seconds, blocks_discarded
                                                    不计时的校准块的用时 (s)，以及它不进入统计
                                                    （1 块）
                                                    duration of the untimed calibration block (s),
                                                    and that it is left out of the statistics
                                                    (1 block)
            plugin_convolution                      插件在第一次使用时选的倒空间后端（解析自它的
                                                    stderr）；没有这一行时为 None（OFF 总是 None）
                                                    the reciprocal-space back end the plugin picked
                                                    at first use (parsed from its stderr); None
                                                    without such a line (always None for OFF)
            notes   cc.make_sim() 的说明：这条路径实际用的力、积分器、恒压器、精度，以及
                    context_seconds（建 Context 用的秒数；不含推迟到第一次使用的那部分）
                    the notes of cc.make_sim(): the force, integrator, barostat and precision this
                    arm really uses, and context_seconds (the seconds it took to build the
                    Context; the part deferred to the first use is not in it)
            gpu     cc.GpuSampler.summary(window=计时区间)：计时区间内的温度、功耗、时钟、利用率
                    和降频标志，整个采样期间的显存峰值，以及曲线
                    cc.GpuSampler.summary(window=the timed section): temperature, power, clock,
                    utilisation and throttle flags inside the timed section, the peak memory of
                    the whole sampling period, and the trace
        cc.time_md() 还返回 ms_per_step_p95、ns_per_day_last_block；用了 nv 积分器时还有
        wholeStepGraphCaptureCount 和 wholeStepGraphReplayCount。
        cc.time_md() also returns ms_per_step_p95 and ns_per_day_last_block and, with the nv
        integrator, wholeStepGraphCaptureCount and wholeStepGraphReplayCount.

    抛出 / Raises:
        cc.CupoRefusal: 仅 ON：体系超出插件支持的范围。
            ON only: the System is outside what the plugin supports.
        Exception: cc.make_sim() 或 cc.time_md() 抛出的异常原样传出；Context 已经建好的话先释放。
            Whatever cc.make_sim() or cc.time_md() raises propagates unchanged; a Context that was
            already built is released first.

    副作用 / Side effects:
        使用 GPU；后台启动一个 nvidia-smi 进程采样，返回之前结束它。不写文件。
        Uses the GPU; starts one background nvidia-smi process for the sampling and ends it before
        returning. Writes no file.
    """
    # 采样器故意把建 Context 的阶段也包进来：memory_used_mib_max 因此覆盖这个 Context 的整个
    # 生命期。温度、功耗、时钟、利用率的统计和降频标志只取落在计时区间（time_md 返回的
    # timed_window_unix）里的样本，并且跳过其中的第一个 —— 那个样本报告的还是区间开始之前的一段。
    # 所以建 Context、第一次使用（插件在这里做设备端的初始化）、预热、
    # 试跑和校准块都不算在内；它们各自的用时记在 notes["context_seconds"]、first_use_seconds、
    # warmup_seconds 和 calibration_block_seconds 里。
    # The sampler deliberately spans the Context creation as well: memory_used_mib_max thus covers
    # the whole life of this Context. The statistics of temperature, power, clock and utilisation
    # and the throttle flags use only the samples inside the timed section (timed_window_unix of
    # time_md), without the first of them - that sample still reports a period before the section
    # began. Context creation, the first use (where the plugin sets up its device side), the
    # warm-up, the probe and the calibration block are therefore all left out; their own
    # durations are recorded as notes["context_seconds"], first_use_seconds, warmup_seconds and
    # calibration_block_seconds.
    with cc.GpuSampler(cc.smi_index(plat)) as sampler:
        sim = cc.make_sim(
            start,
            engine,
            plat,
            nv,
            ensemble=ensemble,
            seed=args.seed,
            stock_deterministic=args.stock_deterministic,
        )
        try:
            timing = cc.time_md(
                sim,
                warmup_steps=args.warmup,
                block_steps=args.block,
                min_blocks=args.min_blocks,
                max_blocks=args.min_blocks,
                tolerance=BLOCK_TOLERANCE,
                min_block_seconds=args.min_block_s,
            )
            timing["notes"] = sim.notes
        finally:
            # 出错时也要释放：Context 占着显存，而一次测量不应当带着上一次留下的 Context 进行。
            # Release on failure too: the Context holds GPU memory, and a measurement is meant to
            # run without a Context left over from an earlier one.
            sim.close()
    timing["gpu"] = sampler.summary(window=tuple(timing["timed_window_unix"]))
    return timing


def off_single_point(
    start: cc.StartState, plat: cc.Plat, nv: ModuleType, args: argparse.Namespace
) -> tuple[float, np.ndarray]:
    """返回 OFF 在起点坐标上的势能和力：accuracy() 拿 ON 和它相比。
    Return potential energy and forces of OFF at the starting coordinates: what accuracy() compares
    ON with.

    这是计时用的那条 OFF 路径（PME，容差和精度都和计时的运行相同），不是收敛的参考值；后者由
    cc.reference_single_point() 另算，OFF 自己也要和它相比（见 accuracy()）。
    This is the OFF arm as it is timed (PME at the tolerance and precision of the timed runs), not
    the converged reference; that one is computed separately by cc.reference_single_point(), and
    OFF itself is compared with it too (see accuracy()).

    参数 / Args:
        start: 这个体系的共同起点。 / The common start of this system.
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块；OFF 用不到它，只是原样传给 cc.make_sim()。
            The plugin module; OFF does not use it, it is merely passed on to cc.make_sim().
        args: 命令行选项；这里用到 seed。 / The command-line options; seed is used here.

    返回 / Returns:
        (势能，kJ/mol；力，形状 (n_atoms, 3) 的数组，kJ/mol/nm)。
        (potential energy in kJ/mol; forces as an array of shape (n_atoms, 3) in kJ/mol/nm).

    抛出 / Raises:
        原版 OpenMM 的异常原样传出。调用者故意不接：OFF 出错说明环境有问题。
        Whatever stock OpenMM raises propagates. The caller deliberately does not catch it: a
        failing OFF arm means the environment is broken.

    副作用 / Side effects:
        在 GPU 上创建并释放一个 NVT 的 OFF Context。
        Creates and releases one NVT Context of the OFF arm on the GPU.
    """
    off = cc.make_sim(start, "off", plat, nv, ensemble="nvt", seed=args.seed)
    try:
        e_off, f_off = cc.energy_and_forces(off)
    finally:
        off.close()  # 出错时也释放 Context / the Context is released on failure too
    return e_off, f_off


def reference_comparison(
    singles: dict[str, tuple[float, np.ndarray]], reference: tuple[float, np.ndarray]
) -> Record:
    """把每个引擎的单点和同一个收敛参考值相比，返回 accuracy["reference"] 这条记录。
    Compare the single point of every engine with one converged reference and return the record
    stored as accuracy["reference"].

    纯计算，不碰 GPU。两个量的定义和 cc.compare_energy_forces() 相同，只是参考换成了收敛的那一个：
    相对力 RMSE = 逐原子力差的均方根 / 参考力的均方根；相对能量差 = |E - E_ref| /
    max(|E_ref|, 1 kJ/mol)。
    Pure arithmetic, no GPU. Both quantities are defined as in cc.compare_energy_forces(), with
    the converged result as the reference: relative force RMSE = RMS of the per-atom force
    difference / RMS of the reference forces; relative energy difference = |E - E_ref| /
    max(|E_ref|, 1 kJ/mol).

    参数 / Args:
        singles: {引擎名: (势能 kJ/mol, 力 (n_atoms, 3) kJ/mol/nm)}；accuracy() 传进来的是
            "off"、"on_prolate"、"on_pme" 三项。
            {engine: (potential energy in kJ/mol, forces of shape (n_atoms, 3) in kJ/mol/nm)};
            accuracy() passes the three entries "off", "on_prolate" and "on_pme".
        reference: 参考值的 (势能, 力)，单位同上，来自 cc.reference_single_point()。
            (potential energy, forces) of the reference, in the same units, from
            cc.reference_single_point().

    返回 / Returns:
        {"description": REFERENCE_DESCRIPTION, "energy_reference_kj_mol": 参考势能 / the reference
        energy, "<引擎>_rel_force_rmse", "<引擎>_rel_energy_diff"（每个引擎各一对，无量纲 / one
        pair per engine, dimensionless）}
    """
    e_ref, f_ref = reference
    block: Record = {"description": REFERENCE_DESCRIPTION, "energy_reference_kj_mol": e_ref}
    for name, (energy, forces) in singles.items():
        compared = cc.compare_energy_forces(energy, forces, e_ref, f_ref)
        block[name + "_rel_force_rmse"] = compared["rel_force_rmse"]
        block[name + "_rel_energy_diff"] = compared["rel_energy_diff"]
    return block


def reference_accuracy(
    start: cc.StartState, plat: cc.Plat, singles: dict[str, tuple[float, np.ndarray]]
) -> Record:
    """算出收敛参考值并和各引擎相比；任何失败都只记录原因，绝不抛异常。
    Compute the converged reference and compare the engines with it; any failure is recorded with
    its reason and nothing is ever raised.

    参考值是附加信息：它回答"两条路径速度上的差别有没有伴随力误差上的差别"，但没有它，速度的
    测量照样成立。所以这里把一切异常都接住 —— 一次算不出来的参考值不能让无人值守的运行停下来。
    The reference is extra information: it answers whether a difference in speed between the arms
    comes with a difference in force error, but the speed measurements stand without it. Every
    exception is therefore caught here: a reference that cannot be computed must not stop an
    unattended run.

    参数 / Args:
        start: 这个体系的共同起点；参考值就在它的坐标和盒子上计算。
            The common start of this system; the reference is computed at its coordinates and box.
        plat: 平台及其属性。 / The platform and its properties.
        singles: 各引擎的单点，见 reference_comparison()。
            The single points of the engines, see reference_comparison().

    返回 / Returns:
        成功：{"reference": reference_comparison() 的记录}。
        失败：{"reference": None, "reference_error": 原因（英文，写进 JSON）}。
        On success: {"reference": the record of reference_comparison()}.
        On failure: {"reference": None, "reference_error": the reason (English, it goes into the
        JSON)}.

    副作用 / Side effects:
        cc.reference_single_point() 在 GPU 上创建并释放一个双精度的原版 Context；失败时打印原因。
        cc.reference_single_point() creates and releases one double-precision stock Context on the
        GPU; a failure is printed with its reason.
    """
    try:
        reference = cc.reference_single_point(
            start, plat, ewald_tolerance=REFERENCE_EWALD_TOLERANCE
        )
        if reference is None:
            # cc.reference_single_point() 自己已经打印了原因；这里只记下"没有参考值"。
            # cc.reference_single_point() has printed the reason itself; what is recorded here is
            # that there is no reference.
            return {
                "reference": None,
                "reference_error": "cc.reference_single_point() returned no result; it printed "
                "the reason to the log",
            }
        return {"reference": reference_comparison(singles, reference)}
    except Exception as err:  # noqa: BLE001
        # 故意接住一切：见上面的说明。调用栈照样打印，方便事后查原因。
        # Everything is caught on purpose, as explained above. The traceback is still printed so
        # that the cause can be found afterwards.
        traceback.print_exc()
        cc.say(
            "对收敛参考值的单点对比没有算成（%s: %s）；速度的测量不受影响，继续。"
            % (type(err).__name__, str(err)[:300]),
            "the single-point comparison with the converged reference failed (%s: %s); the speed "
            "measurements are not affected and the run goes on."
            % (type(err).__name__, str(err)[:300]),
        )
        return {
            "reference": None,
            "reference_error": "%s: %s" % (type(err).__name__, str(err)[:500]),
        }


def accuracy(
    start: cc.StartState,
    plat: cc.Plat,
    nv: ModuleType,
    args: argparse.Namespace,
    e_off: float,
    f_off: np.ndarray,
) -> Record:
    """在同一组坐标上比较 ON 与 OFF 的势能和力（单点），再把三者和一个收敛的参考值相比。
    Compare potential energy and forces of ON with OFF at identical coordinates (single point),
    then compare all three with one converged reference.

    * prolate: 插件默认的 C2 Prolate 分裂，也就是计时用的那条 ON 路径。它和原版 PME 是对同一个
      库仑求和的两种不同分解，各有各的截断误差（两者的名义容差都是 5e-4），所以这里的差别是
      "两种误差之差"，不是谁对谁错。
      The plugin's default C2 Prolate splitting, i.e. the ON arm that is timed. It and stock PME
      are two different decompositions of the same Coulomb sum, each with its own truncation error
      (both at a nominal tolerance of 5e-4), so this number is the difference of two errors, not a
      verdict on either.
    * pme: 让插件也用 Ewald 分裂，数值上与原版对齐。这条路径不计时。
      The plugin with Ewald splitting, numerically aligned with stock. This arm is not timed.
    * reference: OFF、ON(Prolate)、ON(PME) 三者分别和同一个收敛得多的结果相比（原版 PME，Ewald
      容差 1e-6，双精度；cc.reference_single_point）。有了它，读者才看得出哪条路径的力误差更大，
      也就是速度上的差别有没有伴随精度上的差别。它算不出来时只记录原因（见
      reference_accuracy()）。
      OFF, ON (Prolate) and ON (PME), each against one much better converged result (stock PME
      with an Ewald tolerance of 1e-6 in double precision; cc.reference_single_point). Only with
      it can a reader see which arm has the larger force error, i.e. whether a difference in speed
      comes with a difference in accuracy. When it cannot be computed, the reason alone is
      recorded (see reference_accuracy()).
    本次运行的实际数值写在 JSON 的 systems[i].accuracy 里，收尾报告也逐个体系打印。用模拟器时
    "ON" 其实是原版 PME。
    The values of the run at hand are in systems[i].accuracy of the JSON, and the closing report
    prints them system by system. With the simulator "ON" is in fact stock PME.

    参数 / Args:
        start: 这个体系的共同起点；比较就在它的坐标和盒子上进行。
            The common start of this system; its coordinates and box are where the comparison is
            made.
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块（--simulate 时是模拟器）。 / The plugin module (the simulator with --simulate).
        args: 命令行选项；这里用到 seed。 / The command-line options; seed is used here.
        e_off: OFF 的势能 (kJ/mol)，来自 off_single_point()。
            The potential energy of OFF (kJ/mol), from off_single_point().
        f_off: OFF 的力，形状 (n_atoms, 3)，kJ/mol/nm，来自 off_single_point()。
            The forces of OFF, shape (n_atoms, 3), kJ/mol/nm, from off_single_point().

    返回 / Returns:
        {"prolate": A, "pme": A, "reference": R | None}，reference 为 None 时另有
        "reference_error"。A 是 cc.compare_energy_forces() 的结果：
        {"prolate": A, "pme": A, "reference": R | None}, plus "reference_error" when reference is
        None. A is the result of cc.compare_energy_forces():
            rel_energy_diff     |E_on - E_off| / max(|E_off|, 1)，无量纲 / dimensionless
            rel_force_rmse      逐原子力差的均方根 / OFF 的力的均方根，无量纲
                                RMS of the per-atom force difference / RMS of the OFF forces,
                                dimensionless
            energy_on_kj_mol, energy_off_kj_mol   两个势能 (kJ/mol) / the two energies (kJ/mol)
        R 是 reference_comparison() 的记录：off_、on_prolate_、on_pme_ 各有 rel_force_rmse 和
        rel_energy_diff，都以收敛参考值为基准。
        R is the record of reference_comparison(): rel_force_rmse and rel_energy_diff for each of
        off_, on_prolate_ and on_pme_, all relative to the converged reference.

    抛出 / Raises:
        cc.CupoRefusal: 体系超出插件支持的范围。
            The System is outside what the plugin supports.
        Exception: 真实插件在创建 Context 或求力时抛出的任何异常。参考值那一步不会抛异常。
            Whatever the real plugin raises while a Context is created or forces are computed. The
            reference step raises nothing.

    副作用 / Side effects:
        在 GPU 上依次创建并释放两个 NVT 的 ON Context 和一个双精度的原版 Context。
        Creates and releases two NVT Contexts of the ON arm and one double-precision stock Context
        on the GPU, one after the other.
    """
    out: Record = {}
    singles: dict[str, tuple[float, np.ndarray]] = {"off": (e_off, f_off)}
    for method in ("prolate", "pme"):
        # 单点计算不走动力学，用不到恒压器，所以建 NVT 的 Context。log=None：make_sim 的提示
        # （例如积分器回退）留给后面计时的测量去打印，这里不重复。
        # A single point runs no dynamics and needs no barostat, hence an NVT Context. log=None:
        # the notices of make_sim (an integrator fallback, for instance) are left to the timed
        # measurements that follow instead of being printed here as well.
        on = cc.make_sim(
            start, "on", plat, nv, ensemble="nvt", seed=args.seed, method=method, log=None
        )
        try:
            e_on, f_on = cc.energy_and_forces(on)
        finally:
            on.close()  # 出错时也释放 Context / the Context is released on failure too
        out[method] = cc.compare_energy_forces(e_on, f_on, e_off, f_off)
        singles["on_" + method] = (e_on, f_on)
    out.update(reference_accuracy(start, plat, singles))
    return out


# ==============================================================================================
# 3. 汇总与判定：从多次重复到一条路径、一个结果 / aggregation and verdict: from repeats to an arm
#    and a result
# ==============================================================================================
def finite_number(value: object) -> float | None:
    """value 是有限的数值时把它作为 float 返回，否则返回 None。
    Return value as a float when it is a finite number, None otherwise.

    None、nan、inf、bool 和非数值类型都返回 None。遥测量可能缺失（nvidia-smi 不支持某个字段、计时
    区间内没有样本时是 nan），汇总时一律按"没有这个数"处理，而不是让 nan 混进中位数。
    None, nan, inf, bool and non-numeric types all give None. Telemetry can be missing (a field
    nvidia-smi does not support, nan when no sample fell into the timed section); the aggregation
    treats all of that as "no such number" instead of letting a nan into a median.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def median_of(values: Iterable[object]) -> float | None:
    """返回 values 里有限数值的中位数；一个都没有时返回 None。
    Return the median of the finite numbers among values; None when there is none.

    参数 / Args:
        values: 任意对象；不是有限数值的（见 finite_number()）被跳过。
            Any objects; those that are not finite numbers (see finite_number()) are skipped.
    """
    numbers = [number for number in map(finite_number, values) if number is not None]
    return statistics.median(numbers) if numbers else None


def ratio(numerator: float, denominator: float) -> float:
    """返回 numerator / denominator；分母不是正的有限数时返回 nan（写进 JSON 时成为 null）。
    Return numerator / denominator; nan (null in the JSON) when the denominator is not a positive
    finite number.

    真实的测量不会出现零或负的速度；这里只是保证汇总本身在任何输入下都不抛异常，因为它在每次测量
    之后都要运行，一个异常会丢掉后面所有的测量。
    A real measurement has no zero or negative speed; this merely guarantees that the aggregation
    itself raises on no input, because it runs after every measurement and an exception would lose
    all the measurements still to come.
    """
    if not (math.isfinite(denominator) and denominator > 0.0):
        return float("nan")
    return numerator / denominator


def pool_bounds(pool: Sequence[float]) -> tuple[float, float, str]:
    """返回一个计时块池子的 (下界, 上界, 界的种类)。
    Return (low, high, kind of bounds) of a pool of timed blocks.

    池子不足 PERCENTILE_MIN_BLOCKS 块时，界是最小值和最大值，种类是 "min-max"；达到这个数时是
    第 5 和第 95 百分位数（cc.percentile，线性插值），种类是 "p05-p95"。为什么这样分，见
    PERCENTILE_MIN_BLOCKS 的注释。
    Below PERCENTILE_MIN_BLOCKS blocks the bounds are the minimum and the maximum and the kind is
    "min-max"; from that number on they are the 5th and 95th percentile (cc.percentile, linear
    interpolation) and the kind is "p05-p95". The comment at PERCENTILE_MIN_BLOCKS says why.

    参数 / Args:
        pool: 池中每个计时块的速度 (ns/day)，至少一个。
            The speed of every pooled block (ns/day), at least one.
    """
    if len(pool) < PERCENTILE_MIN_BLOCKS:
        return min(pool), max(pool), "min-max"
    return cc.percentile(pool, 5.0), cc.percentile(pool, 95.0), "p05-p95"


def ms_per_step_of(ns_per_day: float) -> float:
    """把速度 (ns/day) 换算成每步耗时 (ms)，时间步长取 cc.TIMESTEP_FS。
    Convert a speed (ns/day) into the time per step (ms) at the time step cc.TIMESTEP_FS.

    结果文件里的 ms_per_step 由 ns_per_day 换算而来，而不是对每步耗时另取一次中位数：两个空间里
    分别插值得到的数互相对不上（中位数是插值出来的，而插值和取倒数不能交换）。cc.ns_per_day(x, dt) =
    86.4 x dt / x 是它自己的逆运算，所以同一个函数两个方向都能用。
    ms_per_step of the results file is derived from ns_per_day instead of being a second median
    over the times per step: values interpolated separately in the two spaces do not agree (a
    median is an interpolation, and interpolating does not commute with taking the reciprocal).
    cc.ns_per_day(x, dt) = 86.4 x dt / x is its own inverse, which is why the same function
    serves both directions.

    参数 / Args:
        ns_per_day: 速度 (ns/day)。不是正的有限数时返回 nan。
            The speed (ns/day). nan is returned when it is not a positive finite number.
    """
    if not (math.isfinite(ns_per_day) and ns_per_day > 0.0):
        return float("nan")
    return cc.ns_per_day(ns_per_day, cc.TIMESTEP_FS)


def repeats_disagreement_pct(per_repeat: Sequence[float]) -> float:
    """返回各次重复的中位数之间的离散度：100 x (最大 - 最小) / 中位数（%）。
    Return the scatter between the medians of the repeats: 100 x (max - min) / median (%).

    只有一次重复时是 0。它是 repeats_disagree 这个标记背后的数，随路径一起写进 JSON。
    0 for a single repeat. It is the number behind the flag repeats_disagree and is written to the
    JSON with the arm.

    参数 / Args:
        per_repeat: 每次重复自己的中位数 (ns/day)，至少一个。
            Each repeat's own median (ns/day), at least one.
    """
    return 100.0 * ratio(max(per_repeat) - min(per_repeat), statistics.median(per_repeat))


def repeat_record(result: Record) -> Record:
    """把一次测量的记录整理成结果文件里的 REPEAT 记录。
    Turn the record of one measurement into the REPEAT record of the results file.

    纯计算，不碰 GPU。必需的键是 blocks_ns_per_day、stable 和 finite；其余的键缺了就记为 None，
    这样一条不完整的记录（例如没有 nvidia-smi 的机器）也能汇总。
    Pure arithmetic, no GPU. blocks_ns_per_day, stable and finite are required; every other key is
    recorded as None when it is missing, so that an incomplete record (on a machine without
    nvidia-smi, for instance) can still be aggregated.

    参数 / Args:
        result: measure() 的记录，measure_ensemble() 另加了 order_position、attempts、disturbed、
            gpu_quiet_check 和 host。
            The record of measure(), to which measure_ensemble() has added order_position,
            attempts, disturbed, gpu_quiet_check and host.

    返回 / Returns:
        REPEAT 记录 / the REPEAT record:
            order_position          这次测量在本系综的顺序里排第几（从 1 开始）
                                    position of this measurement in the order of its ensemble
                                    (from 1)
            attempts                这次测量一共做了几遍（1 = 没有因为受干扰而重测）
                                    how many times this measurement was taken (1 = never repeated
                                    because of a disturbance)
            blocks_ns_per_day       每个计时块 (ns/day)，按时间顺序 / every timed block (ns/day),
                                    in order
            block_steps, n_blocks   每块的步数、块数 / steps per block, number of blocks
            ns_per_day              这次重复各块的中位数 / median over the blocks of this repeat
            spread_pct              各块每步耗时的 100 x (最大 - 最小) / 中位数
                                    100 x (max - min) / median of the time per step over the
                                    blocks
            stable, finite          见 measure() / see measure()
            disturbed               True：前后有一次检查发现别的负载；False：两次都安静；None：
                                    检查给不出结论
                                    True: one of the two checks found a foreign load; False: both
                                    were quiet; None: the check could not tell
            gpu_quiet_check         {"before": cc.wait_for_quiet_gpu() 的结果, "after":
                                    cc.gpu_quiet_state() 的结果} / the two raw results
            host                    cc.host_snapshot()：测量开始前主机的负载和 CPU canary
                                    the load of the host and its CPU canary before the measurement
            context_seconds, first_use_seconds, warmup_seconds
                                    启动开销的三段 (s)，都在计时区间之外
                                    the three parts of the start-up cost (s), all outside the
                                    timed section
            probe_ms_per_step, calibration_block_seconds
                                    试跑估出的每步耗时 (ms) 和校准块的用时 (s)
                                    time per step from the probe (ms), duration of the calibration
                                    block (s)
            timed_window_unix       计时区间的起止（Unix 秒）/ the timed section (Unix s)
            gpu                     cc.GpuSampler.summary() 去掉曲线（cc.strip_trace）
                                    cc.GpuSampler.summary() without its trace (cc.strip_trace)
            ns_per_day_per_gpu_board_watt
                                    ns_per_day / gpu.power_w_p50；没有可用的功耗读数时为 None。
                                    功耗是整块显卡的 power.draw：含空闲功耗，不含 CPU
                                    ns_per_day / gpu.power_w_p50; None without a usable power
                                    reading. The power is power.draw of the whole board: idle draw
                                    included, the CPU not
            plugin_convolution      插件在第一次使用时选的倒空间后端 / the reciprocal-space back
                                    end the plugin picked at first use
    """
    blocks = list(result["blocks_ns_per_day"])
    median = statistics.median(blocks)
    gpu = cc.strip_trace(result.get("gpu") or {})
    # power_w_p50 可能没有（nvidia-smi 不支持 power.draw）或是 nan（计时区间内一个可用的功耗读数
    # 都没有）。这两种情况下每瓦性能都写 None，而不是编一个数。
    # power_w_p50 may be absent (nvidia-smi without power.draw) or nan (not one usable power
    # reading inside the timed section). In both cases the per-watt figure is None instead of an
    # invented number.
    watts = finite_number(gpu.get("power_w_p50"))
    return {
        "order_position": result.get("order_position"),
        "attempts": result.get("attempts"),
        "blocks_ns_per_day": blocks,
        "block_steps": result.get("block_steps"),
        "n_blocks": len(blocks),
        "ns_per_day": median,
        "spread_pct": result.get("spread_pct"),
        "stable": bool(result["stable"]),
        "finite": bool(result["finite"]),
        "disturbed": result.get("disturbed"),
        "gpu_quiet_check": result.get("gpu_quiet_check"),
        "host": result.get("host"),
        "context_seconds": (result.get("notes") or {}).get("context_seconds"),
        "first_use_seconds": result.get("first_use_seconds"),
        "warmup_seconds": result.get("warmup_seconds"),
        "probe_ms_per_step": result.get("probe_ms_per_step"),
        "calibration_block_seconds": result.get("calibration_block_seconds"),
        "timed_window_unix": result.get("timed_window_unix"),
        "gpu": gpu,
        "ns_per_day_per_gpu_board_watt": (
            median / watts if watts is not None and watts > 0.0 else None
        ),
        "plugin_convolution": result.get("plugin_convolution"),
    }


def aggregate_arm(repeats: list[Record]) -> Record:
    """把一条路径各次重复合成结果文件里的 ARM 记录。
    Combine the repeats of one arm into the ARM record of the results file.

    所有重复的所有计时块放进一个池子（每次重复的块数相同，所以权重相同）：ns_per_day 是池子的
    中位数，上下界取自同一个池子（pool_bounds()）。"gpu"（含曲线）、"notes"、block_steps、
    probe_ms_per_step、plugin_convolution 和整步 graph 的重放次数取自"自身中位数最接近总中位数"的
    那一次重复，这样随结果保存的记录对应的是一次有代表性的测量，而不是最好或最差的一次。纯计算，
    不碰 GPU。
    All timed blocks of all repeats go into one pool (every repeat has the same number of blocks
    and hence the same weight): ns_per_day is the median of the pool and the bounds come from the
    same pool (pool_bounds()). "gpu" (with its trace), "notes", block_steps, probe_ms_per_step,
    plugin_convolution and the whole-step graph replay count are taken from the repeat whose own
    median is nearest the pooled median, so what is stored with the result belongs to a
    representative measurement, not to the best or the worst one. Pure arithmetic, no GPU.

    参数 / Args:
        repeats: 这条路径各次重复的记录，按测量的先后：measure() 的返回值加上 measure_ensemble()
            补的几个键（见 repeat_record()）。至少一条。
            The records of this arm's repeats in the order measured: return values of measure()
            plus the keys measure_ensemble() adds (see repeat_record()). At least one.

    返回 / Returns:
        ARM 记录 / the ARM record:
            ns_per_day              池中所有计时块的中位数 (ns/day) / median of all pooled blocks
            ns_per_day_low, ns_per_day_high, bounds_kind
                                    池子的下界、上界，以及它们是哪一种："min-max" 或 "p05-p95"
                                    lower and upper bound of the pool and which kind they are:
                                    "min-max" or "p05-p95"
            ns_per_day_min, ns_per_day_max
                                    池子的最小值和最大值，任何块数下都是这个意思
                                    minimum and maximum of the pool, whatever the number of blocks
            ms_per_step             由 ns_per_day 换算的每步耗时 (ms)，见 ms_per_step_of()
                                    time per step (ms) derived from ns_per_day, see
                                    ms_per_step_of()
            n_blocks, n_repeats     池中的块数、重复的次数 / pooled blocks, number of repeats
            blocks_ns_per_day       池中每个计时块 (ns/day)，按重复的先后
                                    every pooled block (ns/day), in the order of the repeats
            ns_per_day_per_repeat   每次重复自己的中位数 / each repeat's own median
            repeats_disagreement_pct
                                    见 repeats_disagreement_pct() / see repeats_disagreement_pct()
            repeats                 [REPEAT, ...]，见 repeat_record() / see repeat_record()
            steps_timed             所有重复计时的总步数 / steps timed over all repeats
            stable                  每次重复的最后两块都相差不超过 BLOCK_TOLERANCE
                                    the last two blocks of every repeat agree within
                                    BLOCK_TOLERANCE
            finite                  每次重复结束时势能都是有限值，并且每个计时块都是有限的数
                                    every repeat ended with a finite potential energy and every
                                    timed block is a finite number
            disturbed_repeats       重测之后仍受别的任务干扰的重复数
                                    repeats still disturbed by another job after retrying
            throttled_any           是否有某次重复的 gpu.throttled 明确为 True（降频标志说的是 GPU
                                    当时在哪个上限下运行，不是某一次测量出了问题，见文件开头；
                                    它本身不是标记）
                                    whether gpu.throttled of some repeat is explicitly True (a
                                    throttle flag says under which limit the GPU was running at
                                    that moment, not that one measurement went wrong, see the top
                                    of the file; not a flag by itself)
            gpu                     代表性那一次的 cc.GpuSampler.summary()，含曲线
                                    cc.GpuSampler.summary() of the representative repeat, with its
                                    trace
            clock_mhz_p50_median, power_w_p50_median, temperature_c_p50_median
                                    各次重复在计时区间内的中位数（时钟 MHz、功耗 W、温度 °C）再取
                                    中位数；没有读数时为 None
                                    the median over the repeats of each repeat's median inside its
                                    timed section (clock in MHz, power in W, temperature in deg C);
                                    None without readings
            ns_per_day_per_gpu_board_watt
                                    各次重复的每瓦性能（见 repeat_record()）的中位数，只算有功耗
                                    读数的重复；一次都没有时为 None
                                    the median of the repeats' per-watt figures (see
                                    repeat_record()), over the repeats that have a power reading;
                                    None when none has
            context_seconds, first_use_seconds
                                    各次重复的中位数 (s)；都在计时区间之外
                                    medians over the repeats (s); both outside the timed section
            block_steps, probe_ms_per_step
                                    代表性那一次的每块步数和试跑估出的每步耗时
                                    steps per block and the probe's time per step of the
                                    representative repeat
            notes                   代表性那一次的 cc.make_sim() 说明
                                    the cc.make_sim() notes of the representative repeat
            plugin_convolution      代表性那一次的倒空间后端；各次重复的在 repeats 里
                                    the reciprocal-space back end of the representative repeat;
                                    those of all repeats are under repeats
            wholeStepGraphReplayCount
                                    只在用了 nv 积分器时出现：代表性那一次整步 CUDA graph 的重放次数
                                    present with the nv integrator only: whole-step CUDA graph
                                    replays of the representative repeat
    """
    records = [repeat_record(rep) for rep in repeats]
    pool = [value for rec in records for value in rec["blocks_ns_per_day"]]
    per_repeat = [rec["ns_per_day"] for rec in records]
    median = statistics.median(pool)
    low, high, kind = pool_bounds(pool)
    typical = repeats[min(range(len(records)), key=lambda i: abs(per_repeat[i] - median))]
    arm: Record = {
        "ns_per_day": median,
        "ns_per_day_low": low,
        "ns_per_day_high": high,
        "bounds_kind": kind,
        "ns_per_day_min": min(pool),
        "ns_per_day_max": max(pool),
        "ms_per_step": ms_per_step_of(median),
        "n_blocks": len(pool),
        "n_repeats": len(records),
        "blocks_ns_per_day": pool,
        "ns_per_day_per_repeat": per_repeat,
        "repeats_disagreement_pct": repeats_disagreement_pct(per_repeat),
        "repeats": records,
        "steps_timed": sum((rec["block_steps"] or 0) * rec["n_blocks"] for rec in records),
        "stable": all(rec["stable"] for rec in records),
        "finite": all(rec["finite"] for rec in records) and all(map(math.isfinite, pool)),
        # 只数明确的 True：None 表示检查给不出结论，另有标记 quiet_check_unavailable。
        # An explicit True only: None means the check could not tell, which has its own flag,
        # quiet_check_unavailable.
        "disturbed_repeats": sum(1 for rec in records if rec["disturbed"] is True),
        # 只认明确的 True：计时区间内没有读到标志时 GpuSampler 给的是 None，不能当成"降频了"。
        # An explicit True only: GpuSampler reports None when no flag was read inside the timed
        # section, and that must not pass for throttling.
        "throttled_any": any(rec["gpu"].get("throttled") is True for rec in records),
        "gpu": typical.get("gpu") or {},
        "clock_mhz_p50_median": median_of(rec["gpu"].get("clock_mhz_p50") for rec in records),
        "power_w_p50_median": median_of(rec["gpu"].get("power_w_p50") for rec in records),
        "temperature_c_p50_median": median_of(
            rec["gpu"].get("temperature_c_p50") for rec in records
        ),
        "ns_per_day_per_gpu_board_watt": median_of(
            rec["ns_per_day_per_gpu_board_watt"] for rec in records
        ),
        "context_seconds": median_of(rec["context_seconds"] for rec in records),
        "first_use_seconds": median_of(rec["first_use_seconds"] for rec in records),
        # 每个计时块实际的步数：time_md 可能把 --block 加长到大约持续 --min-block-s 秒。各次
        # 重复可以不同（都在 repeats 里），这里记的是有代表性的那一次的。
        # Steps per timed block actually used: time_md may have lengthened --block to last about
        # --min-block-s seconds. The repeats may differ (all of them are under repeats); this is
        # the representative one's.
        "block_steps": typical.get("block_steps"),
        "probe_ms_per_step": typical.get("probe_ms_per_step"),
        "notes": typical.get("notes") or {},
        "plugin_convolution": typical.get("plugin_convolution"),
    }
    if "wholeStepGraphReplayCount" in typical:  # 只有 nv 积分器有 / the nv integrator only
        arm["wholeStepGraphReplayCount"] = typical["wholeStepGraphReplayCount"]
    return arm


def arm_flags(arm: Record) -> list[str]:
    """返回一条路径的标记（判定），顺序固定；没有标记时是空列表。
    Return the flags (the verdict) of one arm in a fixed order; an empty list when there is none.

    每个标记的条件 / the condition of each flag:
        disturbed                 有重复的 disturbed 为 True / a repeat has disturbed = True
        quiet_check_unavailable   有重复的 disturbed 为 None / a repeat has disturbed = None
        unstable                  arm["stable"] 为假 / arm["stable"] is false
        repeats_disagree          repeats_disagreement_pct > REPEATS_DISAGREE_PCT
        noisy                     有重复的 spread_pct > NOISY_SPREAD_PCT
                                  a repeat has spread_pct > NOISY_SPREAD_PCT
        cpu_contention            有重复的 host.cpu_canary_ratio > cc.CPU_CONTENTION_RATIO
                                  a repeat has host.cpu_canary_ratio > cc.CPU_CONTENTION_RATIO
        non_finite                arm["finite"] 为假 / arm["finite"] is false
    比较都是严格的"大于"；缺失的数（None、nan）不触发标记。降频不在其中：降频标志说的是 GPU 当时在
    哪个上限下运行，不是某一次测量出了问题；两条路径的时钟不一致时，结果带上说明 clock_mismatch
    （runs[ens].notes，不影响 clean，见 aggregate_run()）。
    Every comparison is a strict "greater than"; a missing number (None, nan) raises no flag.
    Throttling is not among the flags: a throttle flag says under which limit the GPU was running
    at that moment, not that one measurement went wrong; when the two arms ran at different clocks
    the result carries the note clock_mismatch (runs[ens].notes, without effect on clean, see
    aggregate_run()).

    参数 / Args:
        arm: ARM 记录（aggregate_arm()）。 / An ARM record (aggregate_arm()).
    """

    def exceeds(value: object, limit: float) -> bool:
        """value 是有限的数并且严格大于 limit。 / value is a finite number strictly above limit."""
        number = finite_number(value)
        return number is not None and number > limit

    repeats = arm["repeats"]
    flags: list[str] = []
    if any(rep["disturbed"] is True for rep in repeats):
        flags.append("disturbed")
    if any(rep["disturbed"] is None for rep in repeats):
        flags.append("quiet_check_unavailable")
    if not arm["stable"]:
        flags.append("unstable")
    if exceeds(arm["repeats_disagreement_pct"], REPEATS_DISAGREE_PCT):
        flags.append("repeats_disagree")
    if any(exceeds(rep["spread_pct"], NOISY_SPREAD_PCT) for rep in repeats):
        flags.append("noisy")
    if any(
        exceeds((rep["host"] or {}).get("cpu_canary_ratio"), cc.CPU_CONTENTION_RATIO)
        for rep in repeats
    ):
        flags.append("cpu_contention")
    if not arm["finite"]:
        flags.append("non_finite")
    return flags


def aggregate_run(samples: dict[str, list[Record]]) -> Record:
    """把 {"off": [各次重复], "on": [...]} 合成结果文件里一个系综的 RUN 记录，并给出判定。
    Combine {"off": [repeats], "on": [...]} into the RUN record of one ensemble, verdict included.

    纯计算，不碰 GPU；每测完一次就调用一次，所以它对任何输入都不应抛异常。
    Pure arithmetic, no GPU; it is called after every measurement, so it should raise on no input.

    参数 / Args:
        samples: {路径: 各次重复的记录}；空列表表示这条路径没有数据，或者它的数据已经作废。
            {arm: records of its repeats}; an empty list means the arm has no data, or its data
            has been discarded.

    返回 / Returns:
        RUN 记录；两条路径都没有数据时是空字典。
        The RUN record; an empty dict when neither arm has data.
            off, on         有数据的路径各一条 ARM（aggregate_arm()）
                            one ARM (aggregate_arm()) for every arm that has data
            以下七个键只在两条路径都有数据时出现 / the next seven keys exist only when both arms
            have data:
            speedup         ON 中位数 / OFF 中位数 / ON median / OFF median
            speedup_low     ON 下界 / OFF 上界 / ON low / OFF high
            speedup_high    ON 上界 / OFF 下界 / ON high / OFF low
            speedup_per_repeat, speedup_per_repeat_min, speedup_per_repeat_max
                            ON 第 i 次重复的中位数 / OFF 第 i 次重复的中位数，以及它们的最小值和
                            最大值
                            median of the i-th ON repeat / median of the i-th OFF repeat, and the
                            minimum and maximum of those ratios
            clock_ratio_on_over_off
                            两条路径 clock_mhz_p50_median 之比；任何一边没有时钟读数时为 None
                            ratio of the two arms' clock_mhz_p50_median; None when either arm has
                            no clock reading
            flags           {"off": [...], "on": [...], "run": [...]}：路径的标记见 arm_flags()；
                            run 的标记是 missing_arm（只有一条路径有数据）
                            the flags of the arms as in arm_flags(); the flag of the run is
                            missing_arm (only one arm has data)
            notes           说明的列表，不影响 clean：clock_mismatch（时钟之比偏离 1 超过
                            CLOCK_MISMATCH_TOLERANCE）
                            the list of notes, without effect on clean: clock_mismatch (the clock
                            ratio is further than CLOCK_MISMATCH_TOLERANCE from 1)
            clean           一个标记都没有 / there is not one flag
    """
    run: Record = {engine: aggregate_arm(samples[engine]) for engine in ARMS if samples.get(engine)}
    if not run:
        return {}
    flags: dict[str, list[str]] = {
        engine: arm_flags(run[engine]) if engine in run else [] for engine in ARMS
    }
    flags["run"] = []
    # 说明（notes）和标记（flags）的区别：标记说的是"这个数是在有问题的条件下测到的"，会让 clean 变成
    # false；说明只是读这个数时该知道的事实，不影响 clean。两条路径的时钟不同属于后者：本项目不锁定
    # GPU 时钟（官方锁定，见 upstream/tests/gpu_clocks.py），两条路径的时钟也就不必相同。GPU 给
    # 两种负载定了不同的时钟时（例如在功耗上限下），那是那台机器跑它们的方式，不是某一次测量出了
    # 问题，测到的加速比就是用户在那台机器上得到的加速比。你的 GPU 上会不会这样，由你自己的结果
    # 来说：每次运行的时钟和它们的比记在结果文件里（clock_mhz_p50_median、
    # clock_ratio_on_over_off）。
    # Notes versus flags: a flag says "this number was measured under conditions that are wrong" and
    # makes clean false; a note is a fact to know when reading the number and leaves clean alone.
    # Different clocks in the two arms are the latter: this project does not lock the GPU clocks
    # (upstream does, see upstream/tests/gpu_clocks.py), so the two arms need not run at the same
    # clock. When a GPU sets different clocks for the two workloads (under a power cap, for
    # instance), that is how the machine runs them, not a fault of one measurement, and the speedup
    # measured is the speedup a user gets on that machine. Whether that happens on your GPU is for
    # your own results to say: every run stores its clocks and their ratio in its results file
    # (clock_mhz_p50_median, clock_ratio_on_over_off).
    notes: list[str] = []
    if "off" in run and "on" in run:
        off, on = run["off"], run["on"]
        run["speedup"] = ratio(on["ns_per_day"], off["ns_per_day"])
        # 两条路径的计时块不是成对测的，没法逐块相除，所以用"相反的界相除"给出一个包络：最慢的
        # ON 对最快的 OFF 是下界，反过来是上界。它不是置信区间。
        # The blocks of the two arms are not measured in pairs and cannot be divided block by
        # block, so opposite bounds give an envelope: slow ON over fast OFF is the lower end, the
        # reverse the upper end. It is not a confidence interval.
        run["speedup_low"] = ratio(on["ns_per_day_low"], off["ns_per_day_high"])
        run["speedup_high"] = ratio(on["ns_per_day_high"], off["ns_per_day_low"])
        # 重复却是成对的：ABBA 顺序里第 i 对的两次测量相邻，所以第 i 次 ON 除以第 i 次 OFF 比的是
        # 前后脚测出来的两个数，机器状态的慢漂移在这个比值里基本抵消。运行到一半时两条路径的重复
        # 数可以不同，这时只配到较短的那一边（strict=False）。
        # The repeats, however, are paired: the two measurements of pair i are neighbours in the
        # ABBA order, so the i-th ON over the i-th OFF compares two numbers taken one right after
        # the other, and a slow drift of the machine largely cancels in that ratio. While a run
        # is in progress the arms may hold different numbers of repeats; pairing then stops at
        # the shorter one (strict=False).
        per_repeat = [
            ratio(fast, slow)
            for slow, fast in zip(
                off["ns_per_day_per_repeat"], on["ns_per_day_per_repeat"], strict=False
            )
        ]
        run["speedup_per_repeat"] = per_repeat
        run["speedup_per_repeat_min"] = min(per_repeat)
        run["speedup_per_repeat_max"] = max(per_repeat)
        clock_off, clock_on = off["clock_mhz_p50_median"], on["clock_mhz_p50_median"]
        clocks = ratio(clock_on, clock_off) if None not in (clock_off, clock_on) else None
        run["clock_ratio_on_over_off"] = clocks
        if clocks is not None and abs(clocks - 1.0) > CLOCK_MISMATCH_TOLERANCE:
            notes.append("clock_mismatch")
    else:
        flags["run"].append("missing_arm")
    run["flags"] = flags
    run["notes"] = notes
    run["clean"] = not any(flags.values())
    return run


def run_summary(systems: list[Record], n_requested: int) -> Record:
    """数出结果文件顶层的 "summary"：有多少个结果，其中多少个是干净的。
    Count the top-level "summary" of the results file: how many results there are and how many of
    them are clean.

    参数 / Args:
        systems: 结果文件的 systems 列表（可以还没有填完）。
            The `systems` list of the results file (it may still be incomplete).
        n_requested: 本次运行要求的结果数 = 体系数 x 系综数。
            The number of results this run was asked for = systems x ensembles.

    返回 / Returns:
        {"n_requested": 要求的结果数 / results requested,
         "n_runs": 有数据的结果数（至少一条路径）/ results with data (at least one arm),
         "n_clean": 其中 clean 为 true 的 / those whose clean is true,
         "n_flagged": 其中带标记的 = n_runs - n_clean / those with a flag = n_runs - n_clean}
        n_requested - n_runs 个结果完全没有数据；原因在各体系的 skipped / errors / refusals 里。
        n_requested - n_runs results have no data at all; the reasons are under skipped / errors /
        refusals of the systems.
    """
    runs = [run for entry in systems for run in (entry.get("runs") or {}).values()]
    n_clean = sum(1 for run in runs if run.get("clean") is True)
    return {
        "n_requested": n_requested,
        "n_runs": len(runs),
        "n_clean": n_clean,
        "n_flagged": len(runs) - n_clean,
    }


def exit_status(systems: list[Record], ensembles: list[str]) -> int:
    """根据最终的结果决定进程的退出码：EXIT_COMPLETE 或 EXIT_RECORDED_PROBLEM。
    Decide on the exit status of the process from the final results: EXIT_COMPLETE or
    EXIT_RECORDED_PROBLEM.

    EXIT_COMPLETE (0)：每个体系在每个要求的系综下两条路径都有数据。带标记的结果也算：标记是对
    测量质量的判定，不是失败。EXIT_RECORDED_PROBLEM (3)：有体系被跳过、被插件拒绝，或者有路径
    出错而缺失；原因都已写进 JSON，文件是最终结果。
    EXIT_COMPLETE (0): both arms of every system have data under every requested ensemble. Flagged
    results count as well: a flag is a verdict on the quality of a measurement, not a failure.
    EXIT_RECORDED_PROBLEM (3): a system was skipped or refused by the plugin, or an arm failed and
    is missing; the reasons are all in the JSON and the file is final.

    参数 / Args:
        systems: 结果文件的 systems 列表，每个要求的体系一项。
            The `systems` list of the results file, one entry per requested system.
        ensembles: 本次运行要求的系综。 / The ensembles this run was asked for.
    """
    for entry in systems:
        runs = entry.get("runs") or {}
        for ensemble in ensembles:
            run = runs.get(ensemble) or {}
            if not all(run.get(engine) for engine in ARMS):
                return EXIT_RECORDED_PROBLEM
    return EXIT_COMPLETE


def record_error(entry: Record, ensemble: str, message: str) -> None:
    """把一条错误记到 entry["errors"][ensemble]；该系综已有错误时用 "; " 接在后面。
    Record an error under entry["errors"][ensemble]; appended with "; " when the ensemble already
    has one.

    参数 / Args:
        entry: 一个体系的记录，就地修改。 / The record of one system; modified in place.
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        message: 错误说明；它会写进 JSON，所以用英文。
            The description of the error; it goes into the JSON, hence English.
    """
    errors = entry.setdefault("errors", {})
    errors[ensemble] = "%s; %s" % (errors[ensemble], message) if errors.get(ensemble) else message


# ==============================================================================================
# 4. 终端输出 / terminal output
# ==============================================================================================
def fmt_or_na(value: object, spec: str = "%.0f") -> str:
    """把一个可能缺失的数值格式化成文字；不是有限的数值时返回 "n/a"。
    Format a number that may be missing; "n/a" when it is not a finite number.

    None、nan、inf、bool 和非数值类型都算"不是有限的数值"。nan 是会出现的：计时区间内一个样本都
    没有时，cc.GpuSampler 给出的温度、功耗、利用率的百分位数就是 nan。
    None, nan, inf, bool and non-numeric types all count as "not a finite number". nan does occur:
    when not one sample falls inside the timed section, the temperature, power and utilisation
    percentiles of cc.GpuSampler are nan.

    参数 / Args:
        value: 要显示的值。 / The value to show.
        spec: printf 风格的格式，例如 "%.1f"。 / A printf-style format such as "%.1f".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return spec % value


def progress_line(
    position: int, total: int, ensemble: str, engine: str, repeat: int, result: Record
) -> str:
    """返回一次测量刚结束时打印的那一行。
    Return the line printed right after one measurement.

    内容：第几个 / 共几个、系综、路径、第几次重复、ns/day（这次测量各计时块的中位数）、块数、
    离散度 spread_pct、是否稳定、第一次使用的用时，计时区间内 GPU 的温度 (C)、功耗 (W)、利用率 (%)
    和时钟 (MHz) 的中位数，以及安静检查的结论。
    Content: position / total, ensemble, arm, repeat, ns/day (median over the timed blocks of this
    measurement), the number of blocks, their spread_pct, stable or not, the duration of the first
    use, the medians of GPU temperature (C), power (W), utilisation (%) and clock (MHz) inside the
    timed section, and the outcome of the quiet check.

    参数 / Args:
        position: 这次测量在本系综的计划里排第几，从 1 开始。
            Position of this measurement in the plan of the ensemble, starting at 1.
        total: 本系综计划的测量总数（2 x --repeats）。
            Number of measurements planned for the ensemble (2 x --repeats).
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        engine: "off" 或 "on"。 / "off" or "on".
        repeat: 这条路径的第几次重复，从 1 开始。 / Repeat number of this arm, starting at 1.
        result: measure() 的记录，measure_ensemble() 已经补上 "disturbed"。
            The record from measure(), with "disturbed" added by measure_ensemble().

    返回 / Returns:
        一行英文，不带换行符。 / One line of English without a newline.
    """
    gpu = result.get("gpu") or {}
    blocks = result["blocks_ns_per_day"]
    # 只有明确的 False 才写 "quiet"：没有判定（None 或缺失）一律写 "unavailable"。
    # "quiet" is written for an explicit False only: no verdict (None, or missing) reads
    # "unavailable".
    quiet = {True: "DISTURBED", False: "quiet"}.get(result.get("disturbed"), "unavailable")
    return (
        "    [%d/%d] %s %-3s repeat %d: %8.1f ns/day  (median of %d blocks, spread %s %%, %s; "
        "first use %s s)   GPU under load: %s C, %s W, %s %% util, %s MHz   quiet check: %s"
        % (
            position,
            total,
            ensemble.upper(),
            engine.upper(),
            repeat,
            statistics.median(blocks),
            len(blocks),
            fmt_or_na(result.get("spread_pct"), "%.1f"),
            "stable" if result["stable"] else "NOT stable",
            fmt_or_na(result.get("first_use_seconds"), "%.1f"),
            fmt_or_na(gpu.get("temperature_c_p50")),
            fmt_or_na(gpu.get("power_w_p50")),
            fmt_or_na(gpu.get("utilization_pct_p50")),
            fmt_or_na(gpu.get("clock_mhz_p50")),
            quiet,
        )
    )


def arm_text(arm: Record | None) -> str:
    """把一条路径写成 "中位数 [下界 - 上界]"（ns/day）；没有数据时写 "not measured"。
    Write one arm as "median [low - high]" in ns/day; "not measured" when there is no data.

    上下界是哪一种（min-max 还是 p05-p95）由 bounds_text() 写在同一行的 bounds 一栏里。
    Which kind the bounds are (min-max or p05-p95) is stated by bounds_text() in the bounds column
    of the same line.

    参数 / Args:
        arm: ARM 记录（aggregate_arm()），或 None / 空字典。
            An ARM record (aggregate_arm()), or None / an empty dict.
    """
    if not arm:
        return "not measured"
    return "%7.1f [%7.1f - %7.1f]" % (
        arm["ns_per_day"],
        arm["ns_per_day_low"],
        arm["ns_per_day_high"],
    )


def bounds_text(run: Record) -> str:
    """返回汇总表 bounds 一栏的文字：这一行的上下界是哪一种。
    Return the text of the bounds column of the table: which kind the bounds of this line are.

    两条路径的种类相同时就是那个种类（"min-max" 或 "p05-p95"）；不同时（只有两条路径的重复数
    不同时才会出现）写 "mixed"，各自的种类在 JSON 的 bounds_kind 里。
    The kind itself ("min-max" or "p05-p95") when both arms have the same; "mixed" when they
    differ (possible only when the arms hold different numbers of repeats), in which case
    bounds_kind of each arm in the JSON tells them apart.

    参数 / Args:
        run: RUN 记录（aggregate_run()）。 / The RUN record (aggregate_run()).
    """
    kinds = {run[key]["bounds_kind"] for key in ARMS if run.get(key)}
    if not kinds:
        return "n/a"
    return kinds.pop() if len(kinds) == 1 else "mixed"


def flags_text(run: Record) -> str:
    """把一个结果的判定写成一段文字："clean"，或者 "OFF: ... | ON: ... | run: ..."。
    Write the verdict of a result as text: "clean", or "OFF: ... | ON: ... | run: ...".

    只有 run["clean"] 明确为 True 时才写 "clean"。一条没有判定的记录（例如旧版本写的文件）写成
    "no verdict"，绝不默认当成干净的。
    "clean" is written only when run["clean"] is explicitly True. A record without a verdict (a
    file written by an older version, for instance) reads "no verdict" and is never taken for
    clean by default.

    参数 / Args:
        run: RUN 记录（aggregate_run()）。 / The RUN record (aggregate_run()).
    """
    # 说明（run["notes"]，例如 clock_mismatch）跟在判定后面，写在括号里：它不改变判定。
    # Notes (run["notes"], clock_mismatch for instance) follow the verdict in brackets: they do not
    # change it.
    notes = run.get("notes") or []
    tail = " (note: %s)" % ", ".join(notes) if notes else ""
    if run.get("clean") is True:
        return "clean" + tail
    flags = run.get("flags") or {}
    parts = [
        "%s: %s" % (label, ", ".join(flags[key]))
        for key, label in (("off", "OFF"), ("on", "ON"), ("run", "run"))
        if flags.get(key)
    ]
    return (" | ".join(parts) if parts else "no verdict") + tail


def both_arms(run: Record, pick: Callable[[Record], object], spec: str = "%.0f") -> str:
    """把两条路径的同一个量写成 "OFF x / ON y"；缺失的路径或缺失的数写 "n/a"。
    Write the same quantity of both arms as "OFF x / ON y"; "n/a" for a missing arm or a missing
    number.

    参数 / Args:
        run: RUN 记录（aggregate_run()）。 / The RUN record (aggregate_run()).
        pick: 从 ARM 记录里取出要显示的那个量的函数。
            The function that takes the quantity to show out of an ARM record.
        spec: 数值的 printf 格式；字符串原样显示。
            The printf format of a number; a string is shown as it is.
    """
    texts = []
    for key in ARMS:
        value = pick(run[key]) if run.get(key) else None
        texts.append(value if isinstance(value, str) else fmt_or_na(value, spec))
    return "OFF %s / ON %s" % tuple(texts)


def convolution_text(arm: Record) -> str:
    """把 ON 各次重复里插件选的倒空间后端写成一段文字。
    Write the reciprocal-space back ends the plugin picked in the repeats of ON as text.

    每次重复一项，格式是 "potential/energy/both"（插件 stderr 里 "convolution selection" 一行的
    三个选择），项之间用 " | " 隔开；某次重复没有这一行时写 "n/a"。这个选择是插件在每个 Context
    第一次使用时做的（见文件开头"元数据"一条），各次重复不必相同，所以逐次列出，而不是只写一个。
    One item per repeat in the form "potential/energy/both" (the three choices of the
    "convolution selection" line on the plugin's stderr), separated by " | "; "n/a" for a repeat
    without such a line. The plugin makes this choice at the first use of every Context (see
    "metadata" at the top of the file), so it need not be the same in every repeat, which is why
    every repeat is listed instead of a single one.

    参数 / Args:
        arm: ON 的 ARM 记录（aggregate_arm()）。 / The ARM record of ON (aggregate_arm()).
    """
    items = []
    for rep in arm.get("repeats") or []:
        chosen = rep.get("plugin_convolution") or {}
        if chosen:
            items.append(
                "/".join(str(chosen.get(key, "?")) for key in ("potential", "energy", "both"))
            )
        else:
            items.append("n/a")
    return " | ".join(items) if items else "n/a"


def run_lines(name: str, n_atoms: int, ensemble: str, run: Record) -> list[str]:
    """返回汇总表里一个体系、一个系综的三行文字。
    Return the three table lines of one system and ensemble.

    第一行是数字和判定：体系名、原子数、系综、OFF 和 ON 的"中位数 [下界 - 上界]"（ns/day）、界的
    种类、加速比 [包络]、逐次重复的加速比的范围，最后是标记（没有标记时是 "clean"）。一个带标记
    的结果照样打印，但它的标记总在同一行里。
    第二行是 GPU 在计时区间内的状态：两条路径的时钟中位数和它们的比、功耗、代表性那次重复的降频
    标志（原样的十六进制值），以及每块的步数。
    第三行是 ON 实际用的积分器、整步 graph 的重放次数和插件选的倒空间后端。
    The first line holds the numbers and the verdict: system, atoms, ensemble, "median [low -
    high]" of OFF and of ON (ns/day), the kind of the bounds, speedup [envelope], the range of the
    per-repeat speedups and finally the flags ("clean" when there is none). A flagged result is
    printed all the same, but its flags are always on the same line.
    The second line is the state of the GPU inside the timed sections: the median clocks of the
    two arms and their ratio, the power, the throttle flags of the representative repeat (the hex
    value as it is) and the steps per block.
    The third line names the integrator the ON arm really used, its whole-step graph replay count
    and the reciprocal-space back ends the plugin picked.

    参数 / Args:
        name: 体系名。 / Name of the system.
        n_atoms: 原子数。 / Number of atoms.
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        run: RUN 记录（aggregate_run()）；可以只有一条路径。
            The RUN record (aggregate_run()); it may hold one arm only.
    """
    off, on = run.get("off"), run.get("on")
    if "speedup" in run:
        speedup = "%5.2fx [%5.2f - %5.2f]" % (
            run["speedup"],
            run["speedup_low"],
            run["speedup_high"],
        )
        per_repeat = "%5.2f - %5.2f" % (
            run["speedup_per_repeat_min"],
            run["speedup_per_repeat_max"],
        )
    else:
        speedup = per_repeat = "n/a"
    lines = [
        TABLE_ROW
        % (
            name,
            n_atoms,
            ensemble.upper(),
            arm_text(off),
            arm_text(on),
            bounds_text(run),
            speedup,
            per_repeat,
            flags_text(run),
        )
    ]
    lines.append(
        "    GPU under load: clock %s MHz (ON/OFF %s); power %s W; throttle flags %s; "
        "steps per block %s"
        % (
            both_arms(run, lambda arm: arm.get("clock_mhz_p50_median")),
            fmt_or_na(run.get("clock_ratio_on_over_off"), "%.3f"),
            both_arms(run, lambda arm: arm.get("power_w_p50_median")),
            both_arms(
                run, lambda arm: (arm.get("gpu") or {}).get("throttle_flags_under_load_hex", "n/a")
            ),
            both_arms(run, lambda arm: arm.get("block_steps"), "%d"),
        )
    )
    if on:
        lines.append(
            "    ON integrator: %s; whole-step graph replays: %s; convolution back end per repeat "
            "(potential/energy/both): %s"
            % (
                on["notes"].get("integrator", "n/a"),
                on.get("wholeStepGraphReplayCount", "n/a"),
                convolution_text(on),
            )
        )
    else:
        lines.append("    ON: not measured (the reason is listed with the errors / refusals)")
    return lines


def group_heading(group: str) -> str:
    """返回汇总表里一组体系上方的那一行，例如 "---- JACS / FEP+ benchmark set ----"。
    Return the line above a group of systems in the summary table, for example
    "---- JACS / FEP+ benchmark set ----".

    参数 / Args:
        group: 组名（体系记录的 "group"）。 / Name of the group ("group" of a system record).
    """
    return "---- %s ----" % group


def print_table(systems: list[Record]) -> None:
    """打印汇总表：每个体系、每个系综三行，随后是被跳过的体系以及各系综的错误和拒绝原因。
    Print the summary table: three lines per system and ensemble, followed by skipped systems and
    the errors and refusals of each ensemble.

    体系按列表里的顺序打印；一个体系的组（"group"）和上一个体系不同时，先打印一行组名
    （group_heading()），所以表里看得出哪些行属于 JACS / FEP+ 基准集、哪些是对照的体系。没有
    "group" 的记录（旧版本写的文件）不打印组名。原因的文字在表里截到 100 个字符，完整的在
    JSON 里。
    The systems are printed in the order of the list; when the group ("group") of a system
    differs from that of the system before it, a line with the name of the group comes first
    (group_heading()), so the table shows which lines belong to the JACS / FEP+ benchmark set and
    which are systems to compare with. A record without "group" (a file written by an older
    version) gets no such line. The reasons are cut to 100 characters in the table; the JSON has
    them in full.

    参数 / Args:
        systems: 结果文件的 systems 列表。 / The `systems` list of the results file.
    """
    print(RULE)
    print(TABLE_HEADER)
    shown_group = None
    for entry in systems:
        name = entry.get("name", entry["spec"])
        group = entry.get("group")
        if group and group != shown_group:
            print(group_heading(group))
            shown_group = group
        for ensemble, run in (entry.get("runs") or {}).items():
            for line in run_lines(name, entry["n_atoms"], ensemble, run):
                print(line)
        if entry.get("skipped"):
            print("%-18s skipped: %s" % (name, entry["skipped"][:100]))
        for key, word in (("errors", "error"), ("refusals", "refusal")):
            for ensemble, message in (entry.get(key) or {}).items():
                print("%-18s %s %s: %s" % (name, ensemble.upper(), word, message[:100]))
    print(RULE)
    sys.stdout.flush()


def report_ensemble(name: str, n_atoms: int, ensemble: str, run: Record) -> None:
    """一个系综测完后打印它在汇总表里的那三行；结果带标记时再加一条说明。
    Print the three table lines of an ensemble once it is finished, plus a note when the result is
    flagged.

    说明里列出标记和每次重复的中位数，让读者自己看差别有多大；各个标记的含义在运行结束时的收尾
    报告里。
    The note lists the flags and the median of every repeat, so that the reader can see how large
    the scatter is; what each flag means is explained in the closing report at the end of the run.

    参数 / Args:
        name: 体系名。 / Name of the system.
        n_atoms: 原子数。 / Number of atoms.
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        run: 这个系综的 RUN 记录，至少有一条路径。
            The RUN record of this ensemble, with at least one arm.
    """
    print(TABLE_HEADER)
    for line in run_lines(name, n_atoms, ensemble, run):
        print(line)
    sys.stdout.flush()
    if run.get("clean") is True:
        return
    medians = {key: "n/a" for key in ARMS}
    for key in ARMS:
        if key in run:
            medians[key] = ", ".join("%.1f" % value for value in run[key]["ns_per_day_per_repeat"])
    cc.say(
        "注意：这个结果带标记（%s），引用它时必须带上标记。各次重复的中位数：OFF %s / ON %s ns/day。"
        % (flags_text(run), medians["off"], medians["on"]),
        "note: this result is flagged (%s) and must not be quoted without its flags. Medians of "
        "the repeats: OFF %s / ON %s ns/day." % (flags_text(run), medians["off"], medians["on"]),
    )


def accuracy_report(systems: list[Record], simulate: bool) -> None:
    """在汇总表下面说明两条路径比的是什么，并逐个体系打印实测的力误差。
    State below the summary table what the two arms compare, and print the measured force errors
    system by system.

    加速比比的是 ON 的 Prolate 分裂和 OFF 的 PME：名义容差相同，但不是同一个数值方法。所以紧挨着
    加速比打印两者在起点坐标上实测的差别，以及（算出来了的话）它们各自相对收敛参考值的力误差 ——
    读者据此把速度的差别和精度的差别放在一起看。数字全部取自各体系的 accuracy 记录。
    The speedup compares the Prolate splitting of ON with the PME of OFF: the same nominal
    tolerance, but not the same numerical method. Hence, right next to the speedups, the measured
    difference of the two at the starting coordinates and (where it was computed) the force error
    of each against the converged reference - what a reader needs to set the difference in speed
    against the difference in accuracy. Every number comes from the accuracy record of its system.

    参数 / Args:
        systems: 结果文件的 systems 列表。 / The `systems` list of the results file.
        simulate: 是否是模拟运行（那时 "ON" 其实是原版 PME）。
            Whether this was a simulated run ("ON" is stock PME then).
    """
    measured = [entry for entry in systems if entry.get("accuracy")]
    if not measured:
        return
    if simulate:
        cc.say(
            "精度：这是模拟运行，ON 其实是原版 PME，下面的差别不代表 cuPotential。",
            "accuracy: this is a simulated run, ON is in fact stock PME and the differences below "
            "say nothing about cuPotential.",
        )
    else:
        cc.say(
            "精度：上面的加速比比的是 ON（Prolate 分裂）和 OFF（PME），两者的名义 Ewald 容差相同"
            "（%g），但不是同一个数值方法。下面是在起点坐标上实测的相对力 RMSE：ON 对 OFF，以及三者"
            "各自对收敛参考值（%s）。" % (cc.EWALD_TOLERANCE, REFERENCE_DESCRIPTION),
            "accuracy: the speedups above compare ON (Prolate splitting) with OFF (PME) at the "
            "same nominal Ewald tolerance (%g), which are not the same numerical method. Below, "
            "the relative force RMSE measured at the starting coordinates: ON against OFF, and "
            "each of the three against the converged reference (%s)."
            % (cc.EWALD_TOLERANCE, REFERENCE_DESCRIPTION),
        )
    # 模拟器里计时的那条 "ON" 路径不是 Prolate，所以每一行也照实写。
    # In the simulator the timed "ON" arm is not Prolate, and every line says so as well.
    timed = "ON(simulator)" if simulate else "ON(Prolate)"
    for entry in measured:
        record = entry["accuracy"]
        reference = record.get("reference")
        if reference:
            numbers = tuple(
                fmt_or_na(reference.get(key + "_rel_force_rmse"), "%.1e")
                for key in ("off", "on_prolate", "on_pme")
            )
            against = "vs reference: OFF %s, %s %s, ON(PME) %s" % (
                numbers[0],
                timed,
                numbers[1],
                numbers[2],
            )
        else:
            against = (
                "vs reference: not available (%s)"
                % str(record.get("reference_error", "no reason recorded"))[:80]
            )
        print(
            "    %-18s %s vs OFF(PME) %s, ON(PME) vs OFF(PME) %s;  %s"
            % (
                entry.get("name", entry["spec"]),
                timed,
                fmt_or_na((record.get("prolate") or {}).get("rel_force_rmse"), "%.1e"),
                fmt_or_na((record.get("pme") or {}).get("rel_force_rmse"), "%.1e"),
                against,
            )
        )
    sys.stdout.flush()


def verdict_report(data: Record) -> None:
    """打印整个运行的判定：多少个结果是干净的，带标记的逐个列出，再解释出现过的标记。
    Print the verdict of the whole run: how many results are clean, every flagged one by name, and
    an explanation of the flags that occurred.

    参数 / Args:
        data: 完整的结果；读它的 summary 和 systems。
            The complete results; its summary and systems are read.
    """
    summary = data["summary"]
    cc.say(
        "判定：%d 个结果里有 %d 个是干净的，%d 个带标记；要求的是 %d 个。"
        % (summary["n_runs"], summary["n_clean"], summary["n_flagged"], summary["n_requested"]),
        "verdict: %d of %d results are clean and %d are flagged; %d were requested."
        % (summary["n_clean"], summary["n_runs"], summary["n_flagged"], summary["n_requested"]),
    )
    seen: list[str] = []
    for entry in data["systems"]:
        for ensemble, run in (entry.get("runs") or {}).items():
            if run.get("clean") is True:
                continue
            print(
                "    FLAGGED  %-18s %-3s  %s"
                % (entry.get("name", entry["spec"]), ensemble.upper(), flags_text(run))
            )
            for flags in (run.get("flags") or {}).values():
                seen.extend(flag for flag in flags if flag not in seen)
    for flag in FLAG_MEANING:  # 按固定的顺序解释 / explained in a fixed order
        if flag in seen:
            zh, en = FLAG_MEANING[flag]
            cc.say("%s：%s" % (flag, zh), "%s: %s" % (flag, en))
    if summary["n_flagged"]:
        cc.say(
            "带标记的结果只能连同标记一起引用；只有 clean 的结果可以不加说明地使用。",
            "a flagged result may be quoted only together with its flags; only a clean one can be "
            "used without a caveat.",
        )
    if data.get("quiet_wait_budget_exhausted"):
        cc.say(
            "等待 GPU 空闲的预算（--max-total-wait-s）在运行中用完了：之后的测量不再等待，受干扰的"
            "也不再重测，只打标记。",
            "the budget for waiting for a quiet GPU (--max-total-wait-s) was used up during the "
            "run: later measurements did not wait and disturbed ones were not repeated, only "
            "flagged.",
        )
    sys.stdout.flush()


def recheck_targets(systems: list[Record]) -> tuple[list[str], list[str]]:
    """找出值得在安静的机器上再测一次的结果，返回 (体系规格的列表, 系综的列表)。
    Find the results worth measuring again on a quiet machine; returns (list of system specs,
    list of ensembles).

    一个结果只要带着 RECHECKABLE_FLAGS 里的任何一个标记（不管在哪条路径上）就算。只带别的标记的
    结果不算：再测一次改变不了那些标记的原因（见 RECHECKABLE_FLAGS 的注释）。
    A result counts as soon as it carries one of the flags of RECHECKABLE_FLAGS (on either arm).
    A result with other flags only does not: measuring again leaves the cause of those flags
    untouched (see the comment at RECHECKABLE_FLAGS).

    参数 / Args:
        systems: 结果文件的 systems 列表。 / The `systems` list of the results file.

    返回 / Returns:
        (specs, ensembles)：specs 按 systems 里的顺序，不重复；ensembles 是这些结果涉及的系综，
        按 ENSEMBLES 的顺序。没有这样的结果时是两个空列表。
        (specs, ensembles): specs in the order of `systems`, without duplicates; ensembles are the
        ensembles those results belong to, in the order of ENSEMBLES. Two empty lists when there
        is no such result.
    """
    specs: list[str] = []
    found: set[str] = set()
    for entry in systems:
        for ensemble, run in (entry.get("runs") or {}).items():
            carried = {flag for flags in (run.get("flags") or {}).values() for flag in flags}
            if carried.intersection(RECHECKABLE_FLAGS):
                if entry["spec"] not in specs:
                    specs.append(entry["spec"])
                found.add(ensemble)
    return specs, [ensemble for ensemble in ENSEMBLES if ensemble in found]


def recheck_message(
    systems: list[Record], args: argparse.Namespace, simulate: bool, json_path: str
) -> tuple[str, str] | None:
    """返回"带标记的结果怎么办"那一条消息 (中文, 英文)；没有值得重测的结果时返回 None。
    Return the message on what to do about a flagged result as (Chinese, English); None when no
    result is worth measuring again.

    消息里的命令由 reproducer_command() 生成：和本次运行的选项完全相同（--repeats 等都明确
    写出），只有三处不同：--systems 只列 recheck_targets() 找出的体系，--ensembles 只列它们涉及
    的系综，--out 指向本次输出目录旁边的 "<目录>_recheck"，这样重测不会覆盖本次的结果文件。
    The command in the message comes from reproducer_command(): it has exactly the options of
    this run (--repeats and the others spelled out) with three differences: --systems lists the
    systems recheck_targets() found and nothing else, --ensembles the ensembles concerned, and
    --out names "<directory>_recheck" next to the output directory of this run, so that the
    repeat cannot overwrite the results file of this run.

    为什么要有这条消息：RECHECKABLE_FLAGS 里的标记（例如 noisy：一次重复内部各计时块之间的差别
    超过 NOISY_SPREAD_PCT）说的是测量当时的状况，不是体系本身。标记是如实的，不该去掉；读者
    需要知道的是下一步能做什么。
    Why the message exists: a flag of RECHECKABLE_FLAGS (noisy, for instance: the timed blocks
    inside one repeat spread further apart than NOISY_SPREAD_PCT allows) describes the
    circumstances of a measurement, not the system. The flag is honest and must stay; what the
    reader needs to know is what can be done next.

    参数 / Args:
        systems: 结果文件的 systems 列表。 / The `systems` list of the results file.
        args: 本次运行解析后的命令行选项，原样交给 reproducer_command()。
            The parsed command-line options of this run, passed on to reproducer_command().
        simulate: 本次是否是模拟运行。 / Whether this was a simulated run.
        json_path: 本次结果文件的路径；它所在的目录决定重测的输出目录。
            Path of the results file of this run; its directory determines the output directory
            of the repeat.
    """
    specs, ensembles = recheck_targets(systems)
    if not specs:
        return None
    out = os.path.dirname(os.path.abspath(json_path)) + "_recheck"
    numbers = (
        ", ".join(RECHECKABLE_FLAGS),
        reproducer_command(args, specs, ensembles, simulate, out),
    )
    return (
        "带标记的结果怎么办：%s 这几个标记说的是测量当时的状况（GPU 或 CPU 上有别的程序，块与块或"
        "重复与重复之间不一致）。等机器安静下来（GPU 和 CPU 上都没有别的程序在算），单独重测这些"
        "体系：%s 。这条命令的 --out 指向另一个目录，本次的结果文件不会被覆盖；重测的结果仍带标记"
        "时，连同标记一起引用。" % numbers,
        "what to do about a flagged result: the flags %s describe the circumstances of the "
        "measurement (another program on the GPU or the CPU, blocks or repeats that disagree). "
        "Once the machine is quiet (no other program computing on the GPU or on the CPU), "
        "measure just those systems again: %s . The --out of this command names another "
        "directory, so the results file of this run is not overwritten; if the repeat is flagged "
        "again, quote it together with its flags." % numbers,
    )


# ==============================================================================================
# 5. 一个系综、一个体系 / one ensemble, one system
# ==============================================================================================
def attempt(
    entry: Record,
    start: cc.StartState,
    plat: cc.Plat,
    nv: ModuleType,
    ensemble: str,
    engine: str,
    repeat: int,
    args: argparse.Namespace,
) -> tuple[Record | None, str]:
    """做一次测量，并把失败记进 entry；成功返回 (记录, "")，失败返回 (None, 原因)。
    Run one measurement and record a failure in `entry`; returns (record, "") on success and
    (None, reason) on failure.

    三种失败和它们的去向 / the three kinds of failure and where they go:
        "refused"         ON 被拒绝（cc.CupoRefusal）-> entry["refusals"][ensemble]
                          ON was refused (cc.CupoRefusal) -> entry["refusals"][ensemble]
        "raised <类型>"   ON 抛出异常 -> 打印调用栈，记进 entry["errors"][ensemble]
                          ON raised -> the traceback is printed, entry["errors"][ensemble]
        NON_FINITE        结束时势能不是有限值（两条路径都可能）-> entry["errors"][ensemble]
                          a non-finite final potential energy (either arm) ->
                          entry["errors"][ensemble]
    OFF 抛出的异常不在这里处理，直接向上抛：原版 OpenMM 都跑不了，说明环境本身有问题，继续测
    下去没有意义。
    An exception raised by OFF is not handled here and propagates: if stock OpenMM cannot run, the
    environment itself is broken and there is no point in measuring on.

    参数 / Args:
        entry: 这个体系的记录；失败时就地修改。必须已有 "name"。
            The record of this system; modified in place on failure. It must have "name".
        start: 这个体系的共同起点。 / The common start of this system.
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块（--simulate 时是模拟器）。 / The plugin module (the simulator with --simulate).
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        engine: "off" 或 "on"。 / "off" or "on".
        repeat: 这条路径的第几次重复，从 1 开始；只用在消息里。
            Repeat number of this arm, starting at 1; used in the messages only.
        args: 命令行选项，原样交给 measure()。 / The command-line options, passed on to measure().

    返回 / Returns:
        (measure() 的记录, "")，或 (None, 失败原因)。
        (the record from measure(), ""), or (None, reason of the failure).

    抛出 / Raises:
        OFF 抛出的任何异常。 / Whatever OFF raises.

    副作用 / Side effects:
        使用 GPU；失败时修改 entry，并在终端打印说明。
        Uses the GPU; on failure modifies `entry` and prints an explanation.
    """
    name = entry["name"]
    try:
        result = measure(start, engine, plat, nv, ensemble, args)
    except cc.CupoRefusal as err:
        # 只有 ON 会拒绝：体系超出了插件的限制（cc.on_blockers）。
        # Only ON refuses: the System is outside the plugin's limits (cc.on_blockers).
        entry.setdefault("refusals", {})[ensemble] = str(err)
        cc.say_refusal(
            err,
            "%s 下 cuPotential 不能用于这个体系" % ensemble.upper(),
            "cuPotential cannot take this system under %s" % ensemble.upper(),
        )
        return None, "refused"
    except Exception as err:  # noqa: BLE001
        # 真实插件抛的是普通 Exception：它的 SWIG 包装（upstream/plugins/openmm/cpp/swig/
        # NvPlugin.i 的 %exception）把 C++ 异常都转成 Exception，没有更具体的类型可以接。
        # The real plugin raises plain Exception: its SWIG wrapper (%exception in
        # upstream/plugins/openmm/cpp/swig/NvPlugin.i) turns every C++ exception into Exception,
        # so there is no narrower type to catch.
        if engine != "on":
            raise
        traceback.print_exc()
        record_error(entry, ensemble, "ON arm: %s: %s" % (type(err).__name__, str(err)[:500]))
        cc.say_refusal(
            "%s: %s" % (type(err).__name__, str(err)[:300]),
            "%s 下 ON 这条路径出错（traceback 见上）" % ensemble.upper(),
            "the ON arm failed under %s (traceback above)" % ensemble.upper(),
        )
        return None, "raised %s" % type(err).__name__
    if result["finite"]:
        return result, ""
    # 势能成了 NaN / inf：模拟已经发散，计时块里测到的"速度"没有意义。
    # The potential energy is NaN / inf: the simulation has diverged and the "speed" of its
    # timed blocks means nothing.
    record_error(
        entry,
        ensemble,
        "%s arm: %s (%r kJ/mol) in repeat %d after %d timed steps; the arm is left out"
        % (
            engine.upper(),
            NON_FINITE,
            result.get("final_potential_kj_mol"),
            repeat,
            result["steps_timed"],
        ),
    )
    cc.say(
        "%s %s：%s 第 %d 次重复结束时势能不是有限值，这条路径记为错误，不参与加速比。"
        % (name, ensemble.upper(), engine.upper(), repeat),
        "%s %s: the potential energy of %s is not finite at the end of repeat %d; the arm is "
        "recorded as an error and stays out of the speedup."
        % (name, ensemble.upper(), engine.upper(), repeat),
    )
    return None, NON_FINITE


def retry_disturbed(
    disturbed: bool | None, attempts: int, wait_s: float, budget_left_s: float
) -> bool:
    """刚做完的一次测量要不要作废重测。
    Whether the measurement that was just taken is voided and taken again.

    四个条件都满足才重测：
      1. 判定明确是"受干扰"（True）。None（检查给不出结论）不重测：再测一遍也得不到结论。
      2. 这次测量还没有做满 1 + DISTURBED_RETRIES 遍。
      3. 启用了等待（wait_s > 0）。--wait-quiet-s 0 的意思就是"不等，只打标记"；模拟运行也不等。
      4. 整个运行的等待预算还有剩余。预算用完说明 GPU 一直被别的任务占着，再重测只是白白延长
         一次无人值守的运行；这时保留结果、打上标记。
    A repeat needs all four conditions:
      1. the verdict is an explicit "disturbed" (True). None (the check could not tell) is not
         repeated: another attempt would not tell either.
      2. the measurement has not been taken 1 + DISTURBED_RETRIES times yet.
      3. waiting is switched on (wait_s > 0). --wait-quiet-s 0 means "do not wait, only flag"; a
         simulated run does not wait either.
      4. some of the run's wait budget is left. A budget that is used up means another job has
         held the GPU all along, and repeating would only prolong an unattended run; the result
         is kept and flagged instead.

    参数 / Args:
        disturbed: cc.disturbed_verdict() 的结果：True、False 或 None。
            The result of cc.disturbed_verdict(): True, False or None.
        attempts: 这次测量已经做了几遍（含刚做完的这一遍），从 1 开始。
            How many times this measurement has been taken (the one just finished included),
            starting at 1.
        wait_s: 每次测量前最多等 GPU 空闲多少秒（--wait-quiet-s；模拟运行时是 0）。
            The longest wait for a quiet GPU before a measurement (--wait-quiet-s; 0 in a
            simulated run).
        budget_left_s: 整个运行剩余的等待预算，秒（cc.quiet_wait_budget_left()）。
            What is left of the run's wait budget in seconds (cc.quiet_wait_budget_left()).
    """
    return (
        disturbed is True and attempts <= DISTURBED_RETRIES and wait_s > 0.0 and budget_left_s > 0.0
    )


def measure_ensemble(
    entry: Record,
    start: cc.StartState,
    plat: cc.Plat,
    nv: ModuleType,
    ensemble: str,
    order: list[str],
    args: argparse.Namespace,
    checkpoint: Callable[[str], None],
) -> bool:
    """按 order 的顺序测完一个系综，每测一次就更新 entry["runs"][ensemble] 并调用 checkpoint 写盘。
    Measure one ensemble in the given order; after every measurement entry["runs"][ensemble] is
    updated and checkpoint() writes the file.

    每次测量的步骤：冷却 args.cooldown_s 秒 -> 等 GPU 空闲 -> 记下主机的负载 -> attempt() -> 测完
    再查一次 GPU -> 判定是否受干扰。受干扰的测量作废重测，条件见 retry_disturbed()；细节见循环里
    的注释。
    The steps of one measurement: a pause of args.cooldown_s seconds, the wait for a quiet GPU, a
    snapshot of the host's load, attempt(), one more look at the GPU, and the verdict on whether
    it was disturbed. A disturbed measurement is voided and repeated under the conditions of
    retry_disturbed(); the comment inside the loop has the details.

    一条路径一旦失败（被拒绝、抛异常、势能非有限），它在这个系综里已有的重复全部作废，也不再
    重试：失败的路径是错误，不是结果，不能拿它的一部分去算加速比。另一条路径照常测完。
    Once an arm fails (refused, raised, or non-finite), the repeats it already has in this ensemble
    are discarded and it is not tried again: a failed arm is an error, not a result, and no part of
    it may enter a speedup. The other arm is still measured to the end.

    参数 / Args:
        entry: 这个体系的记录，就地修改（runs、errors、refusals）。必须已有 name、n_atoms 和
            runs。
            The record of this system, modified in place (runs, errors, refusals). It must have
            name, n_atoms and runs.
        start: 这个体系的共同起点。 / The common start of this system.
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块（--simulate 时是模拟器）。 / The plugin module (the simulator with --simulate).
        ensemble: "nvt" 或 "npt"。 / "nvt" or "npt".
        order: measurement_order() 给出的顺序。 / The order from measurement_order().
        args: 命令行选项；这里用到 cooldown_s、wait_quiet_s 和 repeats，其余的交给 measure()。
            The command-line options; cooldown_s, wait_quiet_s and repeats are used here, the rest
            goes to measure().
        checkpoint: 写盘的回调；参数是一句话，说明刚完成的是哪一步。
            The callback that writes the file; its argument is a sentence naming the step just
            finished.

    返回 / Returns:
        False：OFF（原版 OpenMM）的势能不是有限值，调用者应放弃这个体系。其余情况返回 True，
        包括 ON 失败的情况。
        False: the potential energy of OFF (stock OpenMM) was not finite and the caller should
        abandon the system. True in every other case, a failing ON arm included.

    抛出 / Raises:
        OFF 抛出的异常（见 attempt()）。 / Whatever OFF raises (see attempt()).

    副作用 / Side effects:
        使用 GPU；打印进度；通过 checkpoint 写盘。等待 GPU 空闲的时间从整个运行的预算里扣
        （cc.set_quiet_wait_budget），所以所有测量的等待合计不超过 --max-total-wait-s。
        Uses the GPU; prints progress; writes the file through checkpoint. The time spent waiting
        for a quiet GPU is charged to the budget of the whole run (cc.set_quiet_wait_budget), so
        all measurements together wait for at most --max-total-wait-s.
    """
    name = entry["name"]
    samples: dict[str, list[Record]] = {"off": [], "on": []}
    failed: set[str] = set()
    repeat_of = {"off": 0, "on": 0}
    gpu_index = cc.smi_index(plat)
    # 模拟运行不是测量：不为它等待 GPU 空闲，受干扰了也不重测。安静检查照常做，这样检查流程时走的
    # 是和真实运行同一条路。
    # A simulated run is not a measurement: it does not wait for a quiet GPU and is not repeated
    # when disturbed. The quiet checks are still made, so that a control-flow check takes the very
    # path of a real run.
    wait_s = 0.0 if cc.is_simulator(nv) else args.wait_quiet_s
    for position, engine in enumerate(order, start=1):
        # 重复序号照常往前数，即使这条路径已经失败：它表示"计划里的第几次"，不是"成功了几次"。
        # The repeat number advances even when the arm has failed already: it is the position in
        # the plan, not a count of successes.
        repeat_of[engine] += 1
        if engine in failed:
            continue
        time.sleep(args.cooldown_s)  # 让 GPU 在两次测量之间降一点温 / let the GPU cool a little
        # GPU 上有别的任务时测出来的速度没有意义（两个任务分用同一块 GPU，各自分到多少随时在
        # 变）。所以每次测量前先等 GPU 空下来（before），测完再查
        # 一次（after）。两次检查都在本进程没有 Context 的时候做（测量自己的 Context 这时已经
        # 释放），否则分不清负载是谁的。cc.disturbed_verdict() 把两次检查合成一个判定：任何一次
        # 发现别的负载就是 True；否则任何一次给不出结论就是 None（绝不当成"安静"）；两次都安静才是
        # False。判定为 True 的测量作废重测，条件见 retry_disturbed()；不再重测时保留最后一遍，
        # 它带着 disturbed = True，汇总时成为标记 "disturbed"。
        # 主机的负载（cc.host_snapshot：1 分钟平均负载和 CPU canary）在测量开始前记一次；canary
        # 明显变慢的重复在汇总时成为标记 "cpu_contention"。
        # A speed measured while another job uses the GPU means nothing (the two jobs share one
        # device, and the share of each changes from moment to moment). So every measurement
        # first waits for a quiet GPU (before) and looks again
        # when it is done (after). Both checks are made while this process holds no Context (the
        # measurement's own Context is released by then); the load could not be attributed
        # otherwise. cc.disturbed_verdict() turns the two checks into one verdict: True when
        # either found a foreign load; otherwise None when either could not tell (never taken
        # for "quiet"); False only when both were quiet. A measurement with the verdict True is
        # voided and repeated under the conditions of retry_disturbed(); when it is not repeated
        # any more the last attempt is kept, carrying disturbed = True, which becomes the flag
        # "disturbed" in the aggregate.
        # The load of the host (cc.host_snapshot: 1-minute load average and CPU canary) is
        # recorded once before the measurement starts; a repeat with a clearly slower canary
        # becomes the flag "cpu_contention" in the aggregate.
        attempts = 0
        while True:
            attempts += 1
            before = cc.wait_for_quiet_gpu(gpu_index, wait_s)
            host = cc.host_snapshot()
            result, failure = attempt(
                entry, start, plat, nv, ensemble, engine, repeat_of[engine], args
            )
            if result is None:
                break
            after = cc.gpu_quiet_state(gpu_index)
            disturbed = cc.disturbed_verdict(before, after)
            result.update(
                order_position=position,
                attempts=attempts,
                disturbed=disturbed,
                gpu_quiet_check={"before": before, "after": after},
                host=host,
            )
            if disturbed is not True:
                break
            if retry_disturbed(disturbed, attempts, wait_s, cc.quiet_wait_budget_left()):
                cc.say(
                    "这次测量前后 GPU 上有别的任务：作废重测。",
                    "another job used the GPU around this measurement: it is voided and repeated.",
                )
                continue
            # 不再重测的原因只有三种，按 retry_disturbed() 的条件依次判断。
            # There are three reasons for not repeating; they are told apart in the order of the
            # conditions of retry_disturbed().
            if attempts > DISTURBED_RETRIES:
                why_zh = "已经重测了 %d 次" % DISTURBED_RETRIES
                why_en = "it has been repeated %d times already" % DISTURBED_RETRIES
            elif wait_s <= 0.0:
                why_zh = "没有启用等待（--wait-quiet-s 0，或者是模拟运行）"
                why_en = "waiting is switched off (--wait-quiet-s 0, or a simulated run)"
            else:
                why_zh = "等待预算（--max-total-wait-s）已经用完"
                why_en = "the wait budget (--max-total-wait-s) is used up"
            cc.say(
                "这次测量前后 GPU 上有别的任务；%s，所以保留结果并标记为受干扰。" % why_zh,
                "another job used the GPU around this measurement; %s, so the result is kept and "
                "flagged as disturbed." % why_en,
            )
            break
        if result is None:
            # 失败的路径：已有的重复全部作废，这个系综里也不再测它（理由见本函数的文档）。
            # A failed arm: the repeats it already has are discarded and it is not measured again
            # in this ensemble (the docstring says why).
            failed.add(engine)
            samples[engine] = []
        else:
            samples[engine].append(result)
            print(progress_line(position, len(order), ensemble, engine, repeat_of[engine], result))
            sys.stdout.flush()
        # 每测完一次就重新汇总并写盘，文件里始终是到目前为止的完整汇总和判定；两条路径都没有数据
        # 时不留空记录。
        # Aggregated and written again after every measurement, so the file always holds the
        # complete aggregate and verdict so far; no empty record is left when neither arm has
        # data.
        run = aggregate_run(samples)
        if run:
            entry["runs"][ensemble] = run
        else:
            entry["runs"].pop(ensemble, None)
        step = "%s %s %s repeat %d of %d" % (
            name,
            ensemble.upper(),
            engine.upper(),
            repeat_of[engine],
            args.repeats,
        )
        checkpoint("%s (%s)" % (step, failure) if failure else step)
        if failure == NON_FINITE and engine == "off":
            cc.say(
                "原版 OpenMM 自己发散，说明环境或这个体系有问题：放弃体系 %s。" % name,
                "stock OpenMM diverged on its own, which points at the environment or at this "
                "system: abandoning %s." % name,
            )
            return False
    if entry["runs"].get(ensemble):
        report_ensemble(name, entry["n_atoms"], ensemble, entry["runs"][ensemble])
    return True


def measure_system(
    spec: str,
    entry: Record,
    plat: cc.Plat,
    nv: ModuleType,
    simulate: bool,
    ensembles: list[str],
    order: list[str],
    args: argparse.Namespace,
    checkpoint: Callable[[str], None],
) -> bool:
    """处理一个体系：建体系 -> 共同起点 -> 单点精度对比 -> 逐个系综计时；一切结果都写进 entry。
    Handle one system: build it, prepare the common start, compare single points, then time every
    ensemble; everything is recorded in `entry`.

    entry 里记下的不只是数字，还有"为什么没有数字"：建体系失败、原子数超过 --max-atoms、被插件
    拒绝或 ON 在单点检查里出错时写 skipped，各系综的拒绝和错误写 refusals / errors。entry 的键见
    本文件开头"结构"一节的 SYSTEM。
    `entry` records not only numbers but also why a number is missing: skipped when the build
    failed, when the system has more atoms than --max-atoms, when the plugin refused it or when ON
    failed in the single-point check; refusals / errors for what happened in an ensemble. The keys
    of `entry` are listed as SYSTEM under "layout" in the module header.

    参数 / Args:
        spec: 体系的规格字符串（cupo_targets.build_system）：随项目提供的体系的名字，或者
            cc.build_named 认识的任何规格。
            The spec string of the system (cupo_targets.build_system): the name of a system that
            ships with the project, or any spec cc.build_named knows.
        entry: 这个体系的记录，进来时只有 "spec"；就地填写。最先写进去的是 "group"
            （cupo_targets.system_group(spec)），所以建体系失败的体系也有它。
            The record of this system, holding "spec" alone on entry; filled in place. "group"
            (cupo_targets.system_group(spec)) is written first, so that a system whose build
            fails has it as well.
        plat: 平台及其属性。 / The platform and its properties.
        nv: 插件模块（--simulate 时是模拟器）。 / The plugin module (the simulator with --simulate).
        simulate: 是否是模拟运行；只影响打印的文字。
            Whether this is a simulated run; it only changes the text printed.
        ensembles: 要测的系综，按这个顺序测。 / The ensembles to measure, in this order.
        order: measurement_order() 给出的顺序，每个系综都用它。
            The order from measurement_order(), used for every ensemble.
        args: 命令行选项；这里用到 max_atoms、equil_ps 和 seed，其余的交给下游。
            The command-line options; max_atoms, equil_ps and seed are used here, the rest is
            passed on.
        checkpoint: 写盘的回调（见 measure_ensemble()）。
            The callback that writes the file (see measure_ensemble()).

    返回 / Returns:
        False：OFF（原版 OpenMM）出现了非有限势能，这个体系被放弃。其余情况都返回 True，包括
        体系被跳过的情况。
        False: the OFF arm (stock OpenMM) produced a non-finite potential energy and the system was
        abandoned. True in every other case, a skipped system included.

    抛出 / Raises:
        原版 OpenMM 这一侧的异常原样传出：cc.prepare_start()（预平衡发散时是 RuntimeError）、
        off_single_point() 和 OFF 的测量。
        Whatever the stock OpenMM side raises propagates: cc.prepare_start() (RuntimeError when the
        pre-equilibration diverges), off_single_point() and the OFF measurements.

    副作用 / Side effects:
        使用 GPU；打印进度；通过 checkpoint 写盘。
        Uses the GPU; prints progress; writes the file through checkpoint.
    """
    # 组只由规格决定（JACS / FEP+ 基准集的八个蛋白，或者 "reference"），所以在建体系之前就能
    # 写下来；图和网页按它给体系分组。
    # The group follows from the spec alone (the eight proteins of the JACS / FEP+ benchmark set,
    # or "reference"), so it can be written before the system is built; the figure and the page
    # group the systems by it.
    entry["group"] = cupo_targets.system_group(spec)
    # 搭建体系（读文件或加溶剂、参数化）只用 CPU，期间没有别的输出；先打一行，日志里才看得出
    # 进程这时在做什么。
    # Building a system (reading a file or solvating, then parameterising) runs on the CPU alone
    # and prints nothing else meanwhile; this line is what tells a reader of the log what the
    # process is doing.
    cc.say(
        "正在搭建体系 %s（%s）..." % (spec, entry["group"]),
        "building system %s (%s) ..." % (spec, entry["group"]),
    )
    try:
        built = cupo_targets.build_system(spec)
    except Exception as err:  # noqa: BLE001
        # 建体系可能以互不相关的各种异常失败（规格写错、文件找不到、工具包报错）；不管哪一种，
        # 都只跳过这个体系，其余体系照常测。
        # Building can fail with unrelated exception types (a mistyped spec, a missing file, an
        # error inside a toolkit); whichever it is, only this system is skipped and the others are
        # still measured.
        entry.update(name=spec, skipped="build failed: %s: %s" % (type(err).__name__, err))
        cc.say(
            "跳过 %s：建体系失败（%s）" % (spec, err),
            "skipping %s: build failed (%s)" % (spec, err),
        )
        return True
    entry.update(name=built.name, description=built.description, n_atoms=built.n_atoms)
    if built.n_atoms > args.max_atoms:
        entry["skipped"] = "more than --max-atoms"
        cc.say(
            "跳过 %s：%d 原子，超过 --max-atoms %d" % (built.name, built.n_atoms, args.max_atoms),
            "skipping %s: %d atoms, more than --max-atoms %d"
            % (built.name, built.n_atoms, args.max_atoms),
        )
        return True
    cc.say(
        "体系 %s：%s，%d 原子" % (built.name, built.description, built.n_atoms),
        "system %s: %s, %d atoms" % (built.name, built.description, built.n_atoms),
    )
    # 要测的系综（默认只有 NPT）共用一个起点，而且它总是在 NPT 下平衡出来的：要求了 NVT 时，
    # NVT 的测量就在这个平衡后的盒子里进行，所以每个系综、两条路径测的都是同一个构型。预平衡
    # 固定用 2 fs 步长（cc.prepare_start），所以步数 = ps / 0.002。
    # One start serves every ensemble that is measured (NPT alone by default), and it is always
    # equilibrated under NPT: when NVT is asked for, its measurement runs in that equilibrated
    # box, so every ensemble and both arms are timed on one and the same configuration. The
    # pre-equilibration uses a fixed 2 fs step (cc.prepare_start), hence steps = ps / 0.002.
    start = cc.prepare_start(
        built,
        built.positions,
        plat,
        ensemble="npt",
        equil_steps=int(args.equil_ps / 0.002),
        seed=args.seed,
    )
    entry["start"] = start.info
    # OFF 出错说明环境有问题，所以不放进下面的 try 里。
    # An OFF failure is an environment problem, hence outside the try below.
    e_off, f_off = off_single_point(start, plat, nv, args)
    # 下面第一次为这个体系创建 ON 的 Context：插件的原生代码第一次为这个体系运行。进程若在原生
    # 代码里结束，Python 接不住，所以先写一次盘：那样的话，文件说的是这一次运行停在了哪里，而不是
    # 留着上一次运行的旧结果冒充新结果。
    # The first ON Context of this system is created next: the plugin's native code runs for this
    # system for the first time. Python cannot catch a process that ends inside native code, so
    # the file is written beforehand: in that case it says where THIS run stopped instead of
    # leaving the results of an earlier run in place of the new ones.
    checkpoint("%s: common start prepared on stock OpenMM" % built.name)
    try:
        entry["accuracy"] = accuracy(start, plat, nv, args, e_off, f_off)
    except cc.CupoRefusal as err:
        # 单点检查用的是 NVT 的 Context：在这里被拒绝，说明体系本身超出了插件的范围，两个系综
        # 都测不了，整个体系跳过。只在 NPT 下才被拒绝的情况由 attempt() 记在 refusals 里。
        # The single-point check uses an NVT Context: a refusal here means the System itself is
        # outside the plugin's envelope, neither ensemble can be measured and the whole system is
        # skipped. A refusal that arises under NPT only is recorded by attempt() under refusals.
        entry["skipped"] = "cuPotential refused: %s" % err
        cc.say_refusal(err)
        checkpoint("%s: single-point check (refused)" % built.name)
        return True
    except Exception as err:  # noqa: BLE001
        # 真实插件抛的是普通 Exception（见 attempt() 里的说明）。ON 连单点都算不出来，也就谈不上
        # 计时：跳过这个体系，继续下一个。
        # The real plugin raises plain Exception (see the note in attempt()). An ON arm that cannot
        # even compute a single point cannot be timed either: this system is skipped and the run
        # goes on with the next one.
        traceback.print_exc()
        entry["skipped"] = "ON failed in the single-point check: %s: %s" % (
            type(err).__name__,
            str(err)[:500],
        )
        cc.say_refusal(
            "%s: %s" % (type(err).__name__, str(err)[:300]),
            "ON 这条路径出错（traceback 见上），跳过这个体系",
            "the ON arm failed (traceback above); skipping this system",
        )
        checkpoint("%s: single-point check (failed)" % built.name)
        return True
    # 打印放在 try 之外：这几行文字出错，不应被当成"ON 在单点检查里出错"而跳过整个体系。
    # 模拟器里的"prolate"其实是原版 PME，所以打印时照实说。
    # The printing is outside the try: an error in these lines must not pass for "ON failed in the
    # single-point check" and skip the whole system. In the simulator "prolate" is in fact stock
    # PME, and the message says so.
    tag = "simulator = stock PME" if simulate else "Prolate"
    compared = entry["accuracy"]["prolate"]
    numbers = (
        tag,
        fmt_or_na(compared.get("rel_energy_diff"), "%.1e"),
        fmt_or_na(compared.get("rel_force_rmse"), "%.1e"),
    )
    cc.say(
        "单点对比 ON(%s) vs OFF：相对能量差 %s，相对力 RMSE %s" % numbers,
        "single point ON(%s) vs OFF: relative energy difference %s, relative force RMSE %s"
        % numbers,
    )
    reference = entry["accuracy"].get("reference")
    if reference:
        numbers = (
            REFERENCE_DESCRIPTION,
            fmt_or_na(reference.get("off_rel_force_rmse"), "%.1e"),
            tag,
            fmt_or_na(reference.get("on_prolate_rel_force_rmse"), "%.1e"),
            fmt_or_na(reference.get("on_pme_rel_force_rmse"), "%.1e"),
        )
        cc.say(
            "对收敛参考值（%s）的相对力 RMSE：OFF %s，ON(%s) %s，ON(PME) %s" % numbers,
            "relative force RMSE against the converged reference (%s): OFF %s, ON(%s) %s, "
            "ON(PME) %s" % numbers,
        )
    else:
        cc.say(
            "没有收敛参考值，所以看不出哪条路径的力误差更大；速度的测量不受影响。原因：%s"
            % entry["accuracy"].get("reference_error"),
            "there is no converged reference, so it cannot be seen which arm has the larger force "
            "error; the speed measurements are not affected. Reason: %s"
            % entry["accuracy"].get("reference_error"),
        )
    entry["runs"] = {}
    for ensemble in ensembles:
        if not measure_ensemble(entry, start, plat, nv, ensemble, order, args, checkpoint):
            return False
    return True


# ==============================================================================================
# 6. 出图与主程序 / the figure and the main program
# ==============================================================================================
def draw_figure(json_path: str, png_path: str, theme: str) -> str | None:
    """用已经写盘的 JSON 调用 plot_on_off.plot_md 出图并返回图的路径；失败时返回 None，绝不抛异常。
    Call plot_on_off.plot_md on the JSON that is already on disk and return the path of the figure;
    None when drawing fails. Never raises.

    图只是 JSON 的另一种呈现，随时可以重画；而测量只有在 GPU 上从头再跑一遍才能重新得到。所以
    画图里的任何错误都不能把一次已经安全写盘的测量变成"失败的运行"：非零退出码会让 run_all.sh 的
    状态表把这个 demo 记成失败。
    The figure is another view of the JSON and can be redrawn at any time, whereas the measurement
    can only be had again by running all of it on the GPU once more. No error in the drawing may
    therefore turn a measurement that is safely on disk into a failed run: a non-zero exit status
    would make the status table of run_all.sh report this demo as failed.

    为什么从文件读回来再画，而不直接用内存里的字典：cc.write_json 把非有限的数写成 null（例如
    计时区间内没有功耗读数时的功耗中位数），内存里它们还是 nan。读回来画，画出的图就和以后执行
    python plot_on_off.py <JSON> 重画的一模一样。
    Why the file is read back instead of using the dict in memory: cc.write_json writes non-finite
    numbers as null (the median power when the timed section holds no power reading, for instance)
    while in memory they are still nan. Drawing from the file gives exactly the figure a later
    python plot_on_off.py <JSON> would redraw.

    参数 / Args:
        json_path: 已经写好的结果文件。 / The results file, already written.
        png_path: 图的输出路径。 / Where the figure goes.
        theme: "light" 或 "dark"。 / "light" or "dark".

    返回 / Returns:
        图的路径：plot_md 返回的那个，它没有返回字符串时就是 png_path；出图失败时是 None。
        The path of the figure: the one plot_md returns, or png_path when it returns no string;
        None when drawing failed.

    副作用 / Side effects:
        写 PNG，以及 plot_md 同时写出的同名 .svg 和 .csv；失败时打印调用栈和重画的命令。不用 GPU。
        Writes the PNG and the .svg and .csv of the same name that plot_md writes with it; on
        failure prints the traceback and the command that redraws. Uses no GPU.
    """
    try:
        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
        drawn = plot_on_off.plot_md(data, png_path, theme)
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


def build_parser() -> argparse.ArgumentParser:
    """返回本脚本的命令行解析器（含三个 demo 共有的选项）。
    Return the command-line parser of this script (including the options all three demos share).

    --help 开头的说明取自本文件文档字符串的第一段（标题那几行），所以那一段是程序输出的一部分。
    本脚本自己的选项：--systems --ensembles --repeats --warmup --block --min-blocks --min-block-s
    --equil-ps --cooldown-s --stock-deterministic --max-atoms --theme --quick；
    cc.add_common_arguments() 再加上 --simulate --precision --device-index --seed --out
    --wait-quiet-s --max-total-wait-s。各选项的含义、单位和默认值写在它们的 help 文字里。
    reproducer_command() 必须把这里的每一个选项都写出来；tests/test_demo2_aggregation.py 检查
    这一点。
    The description that opens --help is the first paragraph of this file's docstring (the title
    lines), which makes that paragraph part of the program's output. Options of this script:
    --systems --ensembles --repeats --warmup --block --min-blocks --min-block-s --equil-ps
    --cooldown-s --stock-deterministic --max-atoms --theme --quick; cc.add_common_arguments() adds
    --simulate --precision --device-index --seed --out --wait-quiet-s --max-total-wait-s. Meaning,
    unit and default of each option are in its help text. reproducer_command() has to spell out
    every option defined here; tests/test_demo2_aggregation.py checks that.
    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0],
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--systems",
        default=None,
        help="逗号分隔 / comma separated: %s,\n"
        "water_100k, benzene:EDGE, water:EDGE, dhfr, apoa1, pdb:FILE\n"
        "（EDGE 为盒子边长 nm / box edge in nm）；不给时用 default_systems() 的列表 /\n"
        "the list of default_systems() when not given" % ", ".join(cupo_targets.JACS_TARGETS),
    )
    # 默认只测 NPT：按数据契约，这是 NVIDIA 公布的速度图用的条件。NVT 仍然可以要求。
    # NPT alone by default: according to the data contract that is the condition of the chart
    # NVIDIA published. NVT can still be asked for.
    parser.add_argument(
        "--ensembles",
        default="npt",
        help="nvt、npt 或两者（逗号分隔）；默认 npt / nvt, npt or both (comma separated); npt by default",
    )
    # 默认 4 对：偶数对时 ABBA 顺序正好抵消线性漂移，而且 4 x DEFAULT_BLOCKS 给每条路径 32 个
    # 计时块。
    # 4 pairs by default: with an even number the ABBA order cancels a linear drift exactly, and
    # 4 x DEFAULT_BLOCKS gives every arm 32 timed blocks.
    parser.add_argument(
        "--repeats",
        type=int,
        default=4,
        help="每个体系、每个系综测几对 OFF/ON（ABBA 顺序，偶数对时线性漂移正好抵消；所有计时块\n"
        "合在一起取中位数）/ OFF/ON pairs per system and ensemble (ABBA order, an even number\n"
        "cancels a linear drift exactly; the median is over the pooled blocks)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=cc.WARMUP_STEPS,
        help="不计时的预热步数（至少 %d）/ untimed warm-up steps (at least %d)"
        % (MIN_WARMUP_STEPS, MIN_WARMUP_STEPS),
    )
    parser.add_argument(
        "--block", type=int, default=cc.BLOCK_STEPS, help="每个计时块的步数 / steps per timed block"
    )
    # 选项名里的 "min" 是历史遗留：块数现在是固定的，这个数既是下限也是上限（见 DEFAULT_BLOCKS）。
    # 名字保留不改，已有的命令行和启动脚本才不会失效。
    # The "min" in the name is historical: the number of blocks is fixed now and this value is the
    # lower and the upper limit at once (see DEFAULT_BLOCKS). The name stays so that existing
    # command lines and launchers keep working.
    parser.add_argument(
        "--min-blocks",
        type=int,
        default=DEFAULT_BLOCKS,
        help="每次测量的计时块数，固定不变（至少 2）。一条路径的池子有 --repeats x --min-blocks 块，\n"
        "达到 %d 块时上下界用 p05 / p95，不足时用最小值 / 最大值 /\n"
        "timed blocks per measurement, a fixed number (at least 2). The pool of an arm holds\n"
        "--repeats x --min-blocks blocks; from %d blocks on its bounds are p05 / p95, below\n"
        "that the minimum / maximum" % (PERCENTILE_MIN_BLOCKS, PERCENTILE_MIN_BLOCKS),
    )
    parser.add_argument(
        "--min-block-s",
        type=float,
        default=2.0,
        help="每个计时块大约持续的秒数（步数不够时自动加大；0 = 固定 --block 步，即官方的做法）。\n"
        "要求最短时长，是为了让 GPU 遥测在一个计时块里读得到几个样本 /\n"
        "about how long a timed block lasts, in seconds (the block is lengthened when needed;\n"
        "0 = a fixed --block steps, as upstream does). The minimum duration is there so that\n"
        "the GPU telemetry gets a few samples inside a timed block",
    )
    parser.add_argument(
        "--equil-ps",
        type=float,
        default=20.0,
        help="原版 OpenMM 上的预平衡 (ps) / pre-equilibration on stock OpenMM (ps)",
    )
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=3.0,
        help="每次测量之前的冷却时间 (s) / pause before every measurement (s)",
    )
    parser.add_argument(
        "--stock-deterministic",
        action="store_true",
        help="给 OFF 打开 DeterministicForces（官方 benchmark 的设置）/ as in the official benchmark",
    )
    parser.add_argument(
        "--max-atoms", type=int, default=450000, help="跳过更大的体系 / skip larger systems"
    )
    parser.add_argument("--theme", default="light", choices=["light", "dark"])
    parser.add_argument(
        "--quick",
        action="store_true",
        help="只检查流程：预热 50 步、每次测量 2 块、每块 200 步、2 对重复、预平衡 1 ps、不冷却。\n"
        "它给出的数字不是测量结果。/\n"
        "control-flow check only: 50 warm-up steps, 2 blocks of 200 steps per measurement,\n"
        "2 repeats, 1 ps of equilibration, no cool-down. Its numbers are NOT measurements.",
    )
    cc.add_common_arguments(parser)
    return parser


def parse_options() -> tuple[argparse.Namespace, list[str], list[str]]:
    """解析并检查命令行，返回 (args, 体系列表, 系综列表)。
    Parse and check the command line; returns (args, system specs, ensembles).

    --quick 的覆盖先生效，然后才检查。任何一项不对都以 parser.error 结束（退出码 2）。这里不创建
    CUDA Context，所以写错的选项在碰 GPU 之前就被发现。
    The --quick overrides are applied first and the checks come after. Anything wrong ends through
    parser.error (exit status 2). No CUDA Context is created here, so a mistyped option is caught
    before the GPU is touched.

    返回 / Returns:
        (args, specs, ensembles)：args 是解析后的选项；specs 是 cupo_targets.build_system 的规格
        字符串（没给 --systems 时是 default_systems() 的列表）；ensembles 是 parse_ensembles() 的
        结果。
        (args, specs, ensembles): args are the parsed options; specs are spec strings for
        cupo_targets.build_system (the list of default_systems() when --systems is not given);
        ensembles is the result of parse_ensembles().
    """
    parser = build_parser()
    args = parser.parse_args()
    if args.quick:
        # --quick 把运行压到最短：预热取纪律允许的最小值 50 步，每次测量 2 个 200 步的块，
        # 2 对重复，预平衡 1 ps，不冷却，也不把块加长（min_block_s = 0）。这些选项即使在命令行
        # 上另外给了值，也以这里的为准。
        # --quick makes the run as short as it can be: the 50 warm-up steps the discipline allows
        # as a minimum, 2 blocks of 200 steps per measurement, 2 repeats, 1 ps of equilibration,
        # no cool-down and no lengthening of blocks (min_block_s = 0). These values win even over
        # the same options given on the command line.
        args.warmup, args.block, args.min_blocks, args.repeats = 50, 200, 2, 2
        args.equil_ps, args.cooldown_s, args.min_block_s = 1.0, 0.0, 0.0
    try:
        ensembles = parse_ensembles(args.ensembles)
    except ValueError as err:
        parser.error(str(err))
    problems = timing_problems(args)
    if problems:
        parser.error("\n  ".join(problems))
    if args.systems is None:
        specs = default_systems(args.quick)
    else:
        specs = [spec.strip() for spec in args.systems.split(",") if spec.strip()]
        if not specs:
            parser.error("--systems 不能为空 / --systems must not be empty")
    return args, specs, ensembles


def closing_report(
    data: Record,
    json_path: str,
    png_path: str,
    args: argparse.Namespace,
    simulate: bool,
    abandoned: list[str],
    status: int,
) -> None:
    """结果写盘之后的收尾：汇总表、精度说明、判定、带标记的结果怎么办、出图、复现命令和各种提醒。
    不改变任何测量数据。
    What happens after the results are on disk: the summary table, the note on accuracy, the
    verdict, what to do about flagged results, the figure, the reproducer command and the
    reminders. Changes no measurement.

    参数 / Args:
        data: 完整的结果（已经写盘）。 / The complete results (already on disk).
        json_path: 结果文件的路径。 / Path of the results file.
        png_path: 图的输出路径。 / Where the figure goes.
        args: 命令行选项；这里用到 theme 和 quick，重测的命令（recheck_message()）要用全部选项。
            The command-line options; theme and quick are used here, and the command that
            measures again (recheck_message()) needs all of them.
        simulate: 是否是模拟运行。 / Whether this was a simulated run.
        abandoned: 因 OFF 发散而被放弃的体系名。
            Names of the systems abandoned because OFF diverged.
        status: exit_status() 给出的退出码；是 EXIT_RECORDED_PROBLEM 时在最后解释它的含义。
            The exit status from exit_status(); when it is EXIT_RECORDED_PROBLEM its meaning is
            explained at the end.

    副作用 / Side effects:
        打印；只有至少一个体系同时测到了 OFF 和 ON 时才出图（draw_figure()）。不用 GPU。
        Prints; the figure (draw_figure()) is drawn only when at least one system has both an OFF
        and an ON measurement. Uses no GPU.
    """
    print_table(data["systems"])
    cc.say(
        "表中 [low - high] 取自一条路径所有重复的所有计时块，bounds 一栏写明它是最小值到最大值"
        "（min-max）还是第 5 到第 95 百分位数（p05-p95）。speedup 的 [envelope] 从 ON 下界 / OFF "
        "上界到 ON 上界 / OFF 下界，是包络，不是置信区间。per repeat 是把 ON 和 OFF 的第 i 次重复"
        "配对相除后的最小值到最大值。",
        "[low - high] is taken over all timed blocks of all repeats of an arm, and the bounds "
        "column says whether it runs from the minimum to the maximum (min-max) or from the 5th "
        "to the 95th percentile (p05-p95). [envelope] of the speedup runs from ON low / OFF high "
        "to ON high / OFF low: an envelope, not a confidence interval. per repeat is the minimum "
        "to the maximum of the ratios of the i-th repeat of ON to the i-th repeat of OFF.",
    )
    accuracy_report(data["systems"], simulate)
    verdict_report(data)
    # 标记说了哪里不对，这一行说接下来能做什么：等机器安静下来，只重测带标记的那些体系。
    # The flags say what is wrong; this line says what can be done next: measure just the flagged
    # systems again once the machine is quiet.
    again = recheck_message(data["systems"], args, simulate, json_path)
    if again:
        cc.say(*again)
    cc.say("原始数据：%s" % json_path, "raw data: %s" % json_path)
    runs = [run for entry in data["systems"] for run in (entry.get("runs") or {}).values()]
    if any("speedup" in run for run in runs):
        png = draw_figure(json_path, png_path, args.theme)
        if png:
            cc.say("图已保存：%s" % png, "figure saved: %s" % png)
    else:
        cc.say(
            "没有任何体系同时测到 OFF 和 ON，所以没有画图。",
            "no system has both an OFF and an ON measurement, so no figure was drawn.",
        )
    reproduce = data["settings"]["reproduce"]
    cc.say("复现本次运行的命令：%s" % reproduce, "command that repeats this run: %s" % reproduce)
    if args.quick:
        cc.say(
            "这是 --quick 运行：以上数字只说明流程走得通，不是测量结果。",
            "this was a --quick run: the numbers above show that the control flow works; they are "
            "NOT measurements.",
        )
    if simulate:
        cc.say(
            "这是模拟运行：ON 这条路径其实是原版 OpenMM，图上的加速比没有任何意义。",
            "this was a simulated run: the ON arm is stock OpenMM and the speedup in the figure "
            "means nothing.",
        )
    else:
        cc.say(
            "提醒：按 cuPotential 许可证 2.12 条，未经 NVIDIA 事先书面许可，不得向第三方分发或披露"
            "它的性能、基准、精度或功能数据；分享前请先确认。",
            "reminder: under section 2.12 of the cuPotential licence its performance, benchmark, "
            "accuracy or functionality data must not be distributed or disclosed to third "
            "parties without NVIDIA's prior written permission; check before sharing.",
        )
    if abandoned:
        cc.say(
            "原版 OpenMM 在这些体系上发散：%s。请先运行 python check_env.py。"
            % ", ".join(abandoned),
            "stock OpenMM diverged on: %s. Run python check_env.py first." % ", ".join(abandoned),
        )
    if status == EXIT_RECORDED_PROBLEM:
        cc.say(
            "要求的结果缺了一部分（见表里的 skipped / error / refusal）。原因都已写进 JSON，盘上的"
            "文件就是最终结果：退出码为 %d，意思是运行已经完成、不需要重跑。" % status,
            "part of what was requested is missing (see skipped / error / refusal in the table). "
            "The reasons are all in the JSON and the file on disk is final: the exit status is %d, "
            "which means the run is complete and need not be repeated." % status,
        )


def main() -> int:
    """运行整个 benchmark 并返回进程的退出码。
    Run the whole benchmark and return the exit status of the process.

    退出码（exit_status()）/ exit status (exit_status()):
        0  运行完成并已写盘，要求的每个体系、每个系综的两条路径都有数据。带标记的结果也是 0：
           标记是判定，写在 JSON 和汇总表里。
           The run is complete and on disk, and both arms of every requested system and ensemble
           have data. Also 0 with flagged results: a flag is a verdict and is in the JSON and in
           the summary table.
        3  运行完成并已写盘，但缺了一部分：有体系被跳过或被插件拒绝、ON 出错，或者 OFF（原版
           OpenMM）的势能不是有限值。原因都在 JSON 和汇总表里；文件是最终结果，启动脚本不应重跑。
           The run is complete and on disk, but part of it is missing: a system was skipped or
           refused by the plugin, ON failed, or the potential energy of OFF (stock OpenMM) was
           non-finite. The reasons are in the JSON and in the summary table; the file is final and
           a launcher must not run it again.
    其他结束方式（都算崩溃）：命令行有误时 argparse 以退出码 2 结束；插件加载不了、没有可用的 CUDA
    平台，或者输出目录里混着模拟结果和真实结果时，cupo_common 以 SystemExit 结束并说明原因；OFF
    抛出异常、或最终结果写不了盘时，异常直接抛出，文件里留着 "incomplete" 标记。
    Other ways to end (all of them count as a crash): argparse exits with status 2 on a wrong
    command line; cupo_common ends with SystemExit and an explanation when the plugin cannot be
    loaded, when no CUDA platform is usable, or when the output directory would mix simulated and
    real results; an exception from OFF, or a final write that fails, propagates and leaves the
    "incomplete" marker in the file.

    副作用 / Side effects:
        使用 GPU；在输出目录里写 JSON 和图（见本文件开头"输出"一节）。
        Uses the GPU; writes the JSON and the figure listed under "output" in the module header.
    """
    args, specs, ensembles = parse_options()
    order = measurement_order(args.repeats)

    simulate = cc.simulate_requested(args.simulate)
    # 整个运行等待 GPU 空闲的总预算。没有它，一个整夜占着 GPU 的任务能让每次测量都等满
    # --wait-quiet-s，一次无人值守的运行就要多花几十个小时。
    # The budget of the whole run for waiting for a quiet GPU. Without it a job that holds the GPU
    # all night makes every single measurement wait for the full --wait-quiet-s, and an unattended
    # run takes tens of hours longer.
    cc.set_quiet_wait_budget(args.max_total_wait_s)
    nv = cc.load_plugin(simulate)
    plat = cc.pick_platform(simulate, args.precision, args.device_index)
    cc.banner(
        "demo2：cuPotential ON vs OFF 的 MD 速度对比",
        "demo2: MD throughput, cuPotential ON vs OFF",
        nv,
        plat,
        simulate,
    )
    if args.quick:
        cc.say(
            "--quick：只检查流程。下面打印和保存的数字不是测量结果。",
            "--quick: control-flow check only. The numbers printed and saved below are NOT "
            "measurements.",
        )
    # 开跑之前先说这次运行大约要多久。它只是从选项算出来的估计值（算了什么、没算什么，消息里都
    # 写着），不写进结果文件：每次测量实际用了多久，结果文件里都有记录。
    # Before anything is measured, say roughly how long this run will take. It is no more than an
    # estimate worked out from the options (the message says what is counted and what is not) and
    # does not go into the results file, which records how long every measurement really took.
    estimate = estimate_duration(
        len(specs),
        len(ensembles),
        args.repeats,
        args.min_blocks,
        args.min_block_s,
        args.cooldown_s,
        quiet_check_seconds(),
    )
    cc.say(*duration_message(estimate, args.block, args.max_total_wait_s))
    # 先记下用户有没有自己指定 --out，再让 cc.output_dir() 改写 args.out（见 explicit_out()）。
    # cc.output_dir() 返回绝对路径并建好目录：默认是本文件旁边的 results/；模拟运行写到
    # results_simulated/，--quick 写到 results_quick/，都不和真实的测量结果混在一起。
    # Whether the user chose --out is noted before cc.output_dir() rewrites args.out (see
    # explicit_out()). cc.output_dir() returns an absolute path and creates the directory:
    # results/ next to this file by default; a simulated run goes to results_simulated/ and a
    # --quick run to results_quick/, neither of them next to real measurements.
    chosen_out = explicit_out(args.out)
    out_dir = cc.output_dir(args, simulate)
    json_path = os.path.join(out_dir, JSON_NAME)
    reproduce = reproducer_command(args, specs, ensembles, simulate, chosen_out)
    n_requested = len(specs) * len(ensembles)
    # 结果文件的骨架。kind 让 plot_on_off.py 认出这是 demo2 的结果；环境信息在任何测量开始之前
    # 取一次；systems 在测量过程中逐个填入，summary 随之更新。
    # The skeleton of the results file. `kind` is what plot_on_off.py recognises a demo2 result
    # by; the environment is read once, before any measurement starts; `systems` is filled in
    # system by system as the measurements proceed, and `summary` follows it.
    environment = cc.environment_report(nv, plat, simulate)
    # 体系现在由 cupo_targets.py 建出来，它也是产生这份结果的代码之一。cc.environment_report() 的
    # 指纹表里没有它（那张表在 cupo_common 里，这一轮不改），所以在这里补上；键和别的文件一样是
    # 不带目录的文件名。随项目提供的数据文件不用另记：cupo_targets 每次读它们都核对 SHA-256。
    # The systems are now built by cupo_targets.py, which makes it part of the code behind this
    # result. The fingerprint table of cc.environment_report() does not have it (the table lives
    # in cupo_common, which is not touched in this round), hence the entry added here; its key is
    # the file name without a directory, like those of the other files. The data files that ship
    # with the project need no entry of their own: cupo_targets verifies their SHA-256 whenever
    # it reads them.
    environment.setdefault("code", {})["cupo_targets.py"] = cc.file_fingerprint(
        cupo_targets.__file__
    )
    data: Record = {
        "kind": "md_on_off",
        "environment": environment,
        "settings": run_settings(args, specs, ensembles, order, reproduce),
        "summary": run_summary([], n_requested),
        "systems": [],
    }

    def refresh_status() -> None:
        """更新顶层的 summary，并在等待预算用完时记下 quiet_wait_budget_exhausted。
        Bring the top-level summary up to date and record quiet_wait_budget_exhausted once the
        wait budget is used up.
        """
        data["summary"] = run_summary(data["systems"], n_requested)
        if cc.quiet_wait_budget_left() <= 0.0:
            # 只写 true、从不写 false：这个键存在就表示"从某一刻起不再等待、不再重测"。
            # Only ever true, never false: the presence of the key means that from some moment on
            # the run no longer waited or repeated.
            data["quiet_wait_budget_exhausted"] = True

    def checkpoint(last_step: str) -> None:
        """把目前的结果原子地写盘，并标明运行尚未结束；写盘失败只警告，不中断测量。
        Write the results so far atomically, marked as an unfinished run; a failed write only warns
        and does not stop the measurements.

        参数 / Args:
            last_step: 一句话，说明刚完成的是哪一步；写进 incomplete.last_step。
                One sentence naming the step just finished; stored as incomplete.last_step.
        """
        refresh_status()
        data["incomplete"] = {"last_step": last_step, "note": INCOMPLETE_NOTE}
        try:
            cc.write_json(json_path, data)
        except OSError as err:
            # 例如 Windows 一侧的程序一直占着旧文件（cc.write_json 已经重试过）。为一次存盘失败
            # 丢掉后面还没做的测量不值得；下一次测量完会再写，结束时的最后一次写盘失败才是错误。
            # A Windows program may keep the old file locked (cc.write_json has already retried).
            # Losing the measurements still to come over one failed save is not worth it: the
            # next measurement writes again, and only the final write at the end is fatal.
            cc.say(
                "警告：中间结果没能写盘（%s: %s），继续测量。" % (type(err).__name__, err),
                "warning: the intermediate results could not be written (%s: %s); continuing."
                % (type(err).__name__, err),
            )

    abandoned: list[str] = []
    for spec in specs:
        # 先把 entry 挂进 data 再开始测：这样 checkpoint() 每次写盘，文件里都有这个体系到目前
        # 为止的内容。
        # The entry joins `data` before its measurements start, so that every checkpoint() write
        # carries what this system has so far.
        entry: Record = {"spec": spec}
        data["systems"].append(entry)
        print("-" * 96)
        if not measure_system(spec, entry, plat, nv, simulate, ensembles, order, args, checkpoint):
            abandoned.append(entry.get("name", spec))

    # 先把完整结果写盘，再做其余的事：之后的表格和画图即使出错，测量也已经安全了。
    # The complete results go to disk before anything else: whatever goes wrong in the table or
    # the figure afterwards, the measurements are safe.
    data.pop("incomplete", None)  # 正常结束：去掉"未完成"标记 / a normal end: the marker goes
    refresh_status()
    try:
        cc.write_json(json_path, data)
    except PermissionError as err:
        # 这一次不能吞掉：没有写成，就不能说测量已经安全。但要告诉用户数据在哪里 —— 按
        # cc.write_json 的约定，被拒绝的如果是最后的换名，完整的新内容留在 .tmp 里。
        # Not to be swallowed this time: without the file the measurements are not safe. But the
        # user must learn where the data is: by cc.write_json's contract the complete new content
        # stays in .tmp when it is the final rename that is refused.
        cc.say(
            "最终结果没能写到 %s（%s）。被拒绝的如果是换名（旧文件被别的程序占着），完整的结果在 "
            "%s.tmp 里：关掉那个程序后把它改名即可。" % (json_path, err, json_path),
            "the final results could not be written to %s (%s). If it was the rename that was "
            "refused (another program holds the old file), the complete results are in %s.tmp: "
            "close that program and rename it." % (json_path, err, json_path),
        )
        raise
    # 退出码只由已经写盘的结果决定。收尾报告（表格、图、提醒）只是这些结果的另一种呈现：它出错
    # 不能把一次完成了的运行变成"崩溃"，否则启动脚本会把整个运行重跑一遍、覆盖掉盘上完整的文件。
    # The exit status depends on nothing but the results that are on disk. The closing report
    # (table, figure, reminders) is merely another view of them: an error in it must not turn a
    # finished run into a "crash", or a launcher would run everything again and overwrite the
    # complete file on disk.
    status = exit_status(data["systems"], ensembles)
    try:
        closing_report(
            data, json_path, os.path.join(out_dir, PNG_NAME), args, simulate, abandoned, status
        )
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        cc.say(
            "收尾报告出错（traceback 见上）。测量数据完好无损：%s；退出码不受影响。" % json_path,
            "the closing report failed (traceback above). The measurements are intact in %s and "
            "the exit status is not affected." % json_path,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
