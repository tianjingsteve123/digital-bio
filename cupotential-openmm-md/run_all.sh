#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================================
# run_all.sh -- 先体检，再依次运行三个 demo，重画图，写结果报告，最后打印一张状态表
#               check the environment, run the three demos in order, redraw the figures, write the
#               results report, finish with a status table
# ==============================================================================================
# [中文]
# 用途：一条命令做完"体检 + demo1 + demo2 + demo3 + 重画图 + 结果报告"，并在最后用一张表回答：每个
#   demo 是完成了、跑完但记录了错误或拒绝、还是崩溃了，以及它的结果文件里写了什么结论。默认就是真实测量：
#   ON 用真实的 cuPotential 插件，体系是药物研发里真实的体系 —— JACS / FEP+ 基准集的八个蛋白，和
#   TYK2 上一条相对结合自由能的边（ejm_31 -> ejm_42）。这些体系的输入文件都在项目的 data/ 里。
#
# 启动方式（两种都可以）：
#     bash in_env.sh bash run_all.sh     不需要先激活环境；Cursor 任务 "cuPotential: run all"
#                                        （也是 Ctrl+Shift+B 的默认 build 任务）用的就是它
#     bash run_all.sh                    在已激活的 conda 环境 cupotential 里
#   如果直接 bash run_all.sh，而当前的 python 导入不了 OpenMM（环境没激活），脚本会自己改经
#   in_env.sh 重新启动一次。in_env.sh 负责找到并激活 conda 环境 cupotential。
#
# 流程：
#
#     bash in_env.sh bash run_all.sh [选项]
#          |
#     解释器      python 导入不了 openmm -> 经 in_env.sh 重新启动一次；还不行 -> 退出码 1
#          |
#     选项        只接受三个 demo 共有的选项；不认识的选项 -> 退出码 2，什么都还没运行。
#          |      同一步按 demo 的规则算出输出目录并建好它
#     0  check_env.py          退出码非 0 -> 停在这里，退出码 1（--simulate 时继续）
#          |
#     1  demo1_simple_md.py    一条路径一条 MD 轨迹（默认体系：水里的 TYK2）："是不是同一个物理"
#     2  demo2_md_on_off.py    MD 速度基准：ON 对 OFF；默认的体系里有 JACS / FEP+ 基准集的八个蛋白
#     3  demo3_fep_on_off.py   蛋白-配体的相对结合自由能（TYK2，ejm_31 -> ejm_42）：复合物和溶剂
#          |                   两条腿，各自都跑 OFF 和 ON，用 MBAR 估计
#          |                   三个 demo 互相独立：前一个没跑成，后一个照常运行。每个的退出码都记下：
#          |                   0 = 完成；3 = 跑完，但记录了错误或拒绝；其他 = 崩溃
#     4  plot_on_off.py <输出目录>    从磁盘上的结果 JSON 把图重画一遍
#          |
#     5  report_results.py <输出目录>    把结果 JSON 写成一份文字报告 <输出目录>/REPORT.md。真实
#          |                   运行、输出目录又是默认的 results/ 时，在项目根目录再留一份一模一样的
#          |                   RESULTS.local.md；--quick、--simulate 的运行只写它自己的输出目录。
#          |                   这一步失败只打印一行，不改变退出码
#     6  状态表                读本次运行写出的结果 JSON（demo1 两个、demo2 一个、demo3 三个）
#          |
#     7  提示                  PATH 上有 node、本次运行有结果时，给出构建交互式演示页面的那一条命令
#          |                   （本脚本不构建）
#     退出码 0 / 3 / 1（见下面"退出码"）
#
# demo 的退出码（三个 demo 的共同约定）：
#     0     完成，要求的每条路径（OFF 和 ON）都有结果。
#     3     跑完了，但记录了一个错误或一次拒绝（例如插件拒绝了某个体系）。磁盘上的结果是最终
#           结果：原因写在它的 JSON 和输出里，自动化的启动脚本不应该因为这个退出码重跑。
#     其他  崩溃。128 以上是被信号杀死（128 + 信号编号；134 = SIGABRT，也就是 abort()）。结果文件
#           可能不完整。
#
# 输入：命令行选项（见下）；环境变量 PYTHON（指定解释器）和 CUPO_SIMULATE=1（等同于 --simulate）。
# 输出：本脚本自己只写标准输出，外加三个副作用：建好输出目录（demo 本来也会建）；在输出目录里
#   建一个空文件 .run_all_stamp.<进程号> 并立刻删掉（见"起始时刻"）；在临时目录（$TMPDIR，没有设置
#   就是 /tmp）里留一份 demo2 输出的副本，脚本结束时删掉（见"demo2 的输出副本"）。结果文件是三个
#   demo、plot_on_off.py 和 report_results.py 写的，都在同一个输出目录里：
#     results/              默认：真实测量
#     results_quick/        加 --quick 时（极短的运行，只检查流程，里面的数字不是测量结果）
#     results_simulated/    加 --simulate 时（ON 由原版 OpenMM 冒充，不是 cuPotential 的数据）
#     <DIR>                 给了 --out DIR 时
#   唯一写在输出目录之外的文件是项目根目录的 RESULTS.local.md：results/REPORT.md 的一份一模一样的
#   副本，只有真实运行、输出目录又是默认的 results/ 时才写（见"结果报告"一步）。两份报告里全是
#   实测值，两个位置都被 .gitignore 排除。
#   状态表读的是其中的六个文件，并列出本次运行写出的 demo*.png；其余文件（表格、轨迹等）见各 demo
#   文件开头的说明：
#     demo1_simple_md.json       demo1 的结果
#     demo1_frames.json          demo1 给交互式演示页面准备的帧
#     demo2_md_on_off.json       demo2 的结果
#     demo3_fep_complex.json     demo3 复合物那条腿（蛋白 + 配体）
#     demo3_fep_solvent.json     demo3 溶剂那条腿（水里的配体）
#     demo3_fep_binding.json     demo3 的结合自由能汇总：复合物减溶剂，以及实验值
#   demo3_fep_on_off.json 是 demo3 只有一条腿时的结果文件，现在没有 demo 再写它；输出目录里还留着
#   这个文件时，状态表会提一句，它的内容不会被读。
#
# 状态表：每个 demo 一行，下面缩进的几行是从它的结果 JSON 里读出来的。表里的数只有三种来历，没有
# 一个是本脚本推算出来的：JSON 里的一个字段（用 JSON 里的键名来称呼它，含义见各 demo 文件开头）；
# 对 JSON 里的条目数出来的个数；本脚本自己用时钟量的每一步的墙上时间。
#     exit          该 demo 的退出码
#     result file   written = 本次运行写的；from an earlier run = 文件比本次运行旧；missing；
#                   unreadable = 读不出来。demo3 有三个结果文件，这一栏写的是"三个里有几个是本次
#                   运行写的"，每个文件各自的状态在缩进的行里
#     outcome       complete（退出码 0）/ completed, error or refusal recorded（退出码 3）/
#                   CRASH（其他）
#     demo1 的几行   results 里有没有 "on"；两条路径各自的 disturbed；comparison 里的温度差、密度差
#                   和它们各是几个 sigma；demo1_frames.json 的状态和它的 schema
#     demo2 的几行   summary 的 n_runs / n_clean / n_flagged；有几个 run 记下了加速比的数值（OFF 和
#                   ON 都测了）；group 是 "JACS / FEP+ benchmark set" 的体系里，有几个的 NPT 加速比
#                   是干净的（runs.npt.clean 为 true，且 runs.npt.speedup 是有限的数），并逐个列出；
#                   demo2 开头自己打印的用时估计（原样重复，见"用时"）
#     demo3 的几行   每条腿一组：stage、contexts；comparison 的 n_windows_used、dynamics_speedup、
#                   time_to_solution.measured 的 speedup / off_s / on_s（以及 void_reason）；两种
#                   引擎的 dG 和它的标准误差。再加一组结合自由能的汇总：两种引擎的
#                   ddg_bind_kcal_mol 和 ddg_bind_sigma，实验值 experiment.ddg_bind_kcal_mol，以及
#                   comparison 的 on_minus_off_kcal_mol 和 time_to_solution_speedup
#     共有的几行     JSON 顶层有这些标记时各写一行：quiet_wait_budget_exhausted、incomplete、
#                   resumed、comparison_error
#     wall time     本脚本量的墙上时间（整秒）：体检、三个 demo、重画图各用了多久，以及脚本启动到
#                   打印状态表一共多久
#   结果文件不是本次运行写的时，不读它的内容：以前的结果不能冒充这一次的。
#
# 退出码：
#     0   三个 demo 的退出码都是 0，并且各自的结果文件是本次运行写的、里面有 ON 的结果。对 demo3
#         来说，这指的是它不带选项时要写的三个文件都在：两条腿的文件里 ON 的 dG 都是有限的数，
#         汇总文件里 ON 的 ddg_bind_kcal_mol 也是。
#     3   没有 demo 崩溃，但至少一个以 3 结束（跑完，记录了错误或拒绝）。结果是最终的，不要重跑。
#     1   其他情况：解释器不可用、体检没过、输出目录被拒绝、某个 demo 崩溃，或者某个 demo 以 0
#         结束而结果文件里没有本次运行的 ON 结果（这和 demo 的退出码约定矛盾，按失败处理）。
#     2   选项不认识（argparse 的退出码）。
#   重画图那一步失败只打印出来、写进状态表，不改变退出码：测量结果已经在 JSON 里了。写报告那一步
#   失败只打印一行，同样不改变退出码，也不进状态表：报告是从 JSON 生成的，随时可以重新生成。
#
# 选项：只接受三个 demo 共有的选项，而且一开始就检查，免得跑到一半才报错：
#     --simulate --quick --precision mixed|single --device-index N --seed N --out DIR
#     --wait-quiet-s 秒数       每次测量前，GPU 上有别的任务时最多等多久（默认 900；0 = 不等，只标记）
#     --max-total-wait-s 秒数   一个 demo 进程里所有等待合计的上限（默认 1800）。三个 demo 是三个
#                               进程，各有各的额度，所以整套流程花在等待上的时间最多是它的三倍
#   它们原样传给每个 demo。其他选项（例如 demo2 的 --repeats、--stock-deterministic，demo3 的
#   --edge、--legs、--contexts）请直接运行对应的 demo。--simulate 和 --quick 都不是测量。
#   选项表不写在本脚本里，而是取自 cupo_common.add_common_arguments（见下面"选项"一步）。
#
# 用时：默认设置下整套流程的总用时还没有在本机上量过（体系换成真实的蛋白体系之后，整套流程还没有
#   从头到尾跑过一遍），所以这里不给数字；脚本开头也照实打印这句话。它还取决于 GPU 是否空闲（见
#   上面两个等待选项）。现在能给的是三样：
#   * demo2 开始时自己打印一条用时估计，并标明是估计。本脚本不另算一个：它留一份 demo2 输出的
#     副本，把那一行原样重复在状态表里。
#   * 本脚本用时钟量出每一步实际用了多久，写在状态表的末尾。所以完整跑完一遍之后，总用时就有了
#     实测值 —— 它只对那一次的选项和当时的 GPU 成立，并且包括等待 GPU 空闲的时间。
#   * 有一类开销按设计不在任何计时区间里：插件的力把设备端的准备推迟到 Context 第一次使用时才做
#     （upstream/plugins/openmm/tests/test_compact_policy.py 的注释："Device setup (and backend
#     selection) is deferred to first use"），所以各 demo 把第一次使用单独计时。demo3 把每条路径的
#     一次性开销拆成几项（创建 Context、第一次使用、第一次扫过 11 个 lambda 状态的能量）分别记录。
#     demo3 默认每条路径、每条腿只用一个 Context（--contexts shared），一次性开销每条腿只付一次；
#     --contexts per-window 时每个窗口都要付。每次运行都把两条路径的这几项写进 results/ 的结果
#     文件（demo3 的 one_off_s、first_use_s、first_sweep_s）；它们在你的 GPU 上是多少，由你自己的
#     结果说了算（results/ 不进 git：见 README 里关于许可的说明）。
#
# [English]
# Purpose: one command for "check + demo1 + demo2 + demo3 + redraw the figures + the results
#   report", ending with a table that answers, for every demo, whether it completed, completed
#   with a recorded error or refusal, or crashed, and what verdict its result file holds. The
#   default is a real
#   measurement: ON is the real cuPotential plugin, and the systems are real drug-discovery
#   systems -- the eight proteins of the JACS / FEP+ benchmark set and one relative binding
#   free-energy edge of TYK2 (ejm_31 -> ejm_42). Their input files are in data/ of the project.
#
# Two ways to start it:
#     bash in_env.sh bash run_all.sh     no activation needed; the Cursor task "cuPotential: run all"
#                                        (also the default build task of Ctrl+Shift+B) does exactly
#                                        this
#     bash run_all.sh                    inside the activated conda environment cupotential
#   Started as plain `bash run_all.sh` with a python that cannot import OpenMM (no environment
#   active), the script restarts itself once through in_env.sh. in_env.sh finds and activates the
#   conda environment cupotential.
#
# Flow:
#
#     bash in_env.sh bash run_all.sh [options]
#          |
#     interpreter   python cannot import openmm -> restart once through in_env.sh; still not
#          |        -> exit status 1
#     options       only the options all three demos share; an unknown option -> exit status 2,
#          |        before anything has run. The same step derives the output directory by the
#          |        rule of the demos and creates it
#     0  check_env.py          non-zero exit -> stop here with exit status 1 (carry on with
#          |                   --simulate)
#     1  demo1_simple_md.py    one MD trajectory per arm (default system: TYK2 in water): "is it
#          |                   the same physics"
#     2  demo2_md_on_off.py    the MD throughput benchmark, ON against OFF; its default systems
#          |                   include the eight proteins of the JACS / FEP+ benchmark set
#     3  demo3_fep_on_off.py   a protein-ligand relative binding free energy (TYK2, ejm_31 ->
#          |                   ejm_42): the complex leg and the solvent leg, each with OFF and
#          |                   with ON, estimated with MBAR
#          |                   the three demos are independent: when one does not make it the next
#          |                   one still runs. Every exit status is kept: 0 = complete; 3 =
#          |                   completed, with an error or refusal recorded; anything else = crash
#     4  plot_on_off.py <output directory>    redraws the figures from the result JSON on disk
#          |
#     5  report_results.py <output directory>    writes the result JSON up as a report,
#          |                   <output directory>/REPORT.md. For a real run whose output directory
#          |                   is the default results/ an identical copy goes to RESULTS.local.md
#          |                   in the project root; a --quick or --simulate run writes into its
#          |                   own output directory only. A failure of this step is one printed
#          |                   line and does not change the exit status
#     6  status table          reads the result JSON files written by this run (two of demo1,
#          |                   one of demo2, three of demo3)
#          |
#     7  hint                  with node on PATH and a result of this run, the one command that
#          |                   builds the interactive demo page (this script does not build it)
#     exit status 0 / 3 / 1 (see "Exit status" below)
#
# Exit status of a demo (the convention all three demos share):
#     0      complete, with a result for every requested arm (OFF and ON).
#     3      the run completed but recorded an error or a refusal (the plugin refused a system,
#            for instance). The results on disk are final: the reason is in its JSON and its
#            output, and an automatic launcher must not repeat the run because of this status.
#     other  a crash. 128 and above means killed by a signal (128 + the signal number; 134 =
#            SIGABRT, i.e. abort()). The result files may be incomplete.
#
# Inputs: the command-line options (below); the environment variables PYTHON (names the
#   interpreter) and CUPO_SIMULATE=1 (the same as --simulate).
# Outputs: the script itself writes standard output only, with three side effects: the output
#   directory is created (the demos would create it anyway); an empty file .run_all_stamp.<pid>
#   is created in it and deleted at once (see "when this run started"); and a copy of demo2's
#   output is kept in the temporary directory ($TMPDIR, or /tmp when that is unset) and deleted
#   when the script ends (see "a copy of demo2's output"). The result files are written by the
#   three demos, by plot_on_off.py and by report_results.py into one output directory:
#     results/              the default: a real measurement
#     results_quick/        with --quick (a very short run that checks the control flow only; the
#                           numbers in it are not measurements)
#     results_simulated/    with --simulate (stock OpenMM stands in for ON; not cuPotential data)
#     <DIR>                 with --out DIR
#   The one file written outside the output directory is RESULTS.local.md in the project root: an
#   identical copy of results/REPORT.md, written only for a real run whose output directory is the
#   default results/ (see the step "the results report"). Both reports consist of measured values,
#   and .gitignore excludes both places.
#   The status table reads six files from it and lists the demo*.png files written by this run;
#   for the other files (tables, trajectories, ...) see the header of each demo:
#     demo1_simple_md.json       the result of demo1
#     demo1_frames.json          the frames demo1 prepares for the interactive demo page
#     demo2_md_on_off.json       the result of demo2
#     demo3_fep_complex.json     the complex leg of demo3 (protein + ligand)
#     demo3_fep_solvent.json     the solvent leg of demo3 (the ligand in water)
#     demo3_fep_binding.json     the binding summary of demo3: complex minus solvent, and the
#                                experimental value
#   demo3_fep_on_off.json was the result file of demo3 while it had one leg; no demo writes it any
#   more. When that file is still in the output directory the status table says so in one line,
#   and its content is not read.
#
# The status table: one row per demo, and the indented lines below it are read from its result
# JSON. The numbers in the table have three origins and none of them is derived by this script: a
# field of the JSON (called by its key in the JSON; the header of each demo says what it means);
# a count of entries of the JSON; the wall time of each step, which this script takes itself.
#     exit          the exit status of that demo
#     result file   written = by this run; from an earlier run = the file is older than this run;
#                   missing; unreadable. demo3 has three result files, so its column says how many
#                   of the three this run wrote, and the state of each file is in the indented
#                   lines
#     outcome       complete (exit status 0) / completed, error or refusal recorded (exit status
#                   3) / CRASH (anything else)
#     demo1 lines   whether "on" is present under results; disturbed of each arm; the temperature
#                   and density differences of comparison and how many sigma each is; the state
#                   of demo1_frames.json and its schema
#     demo2 lines   n_runs / n_clean / n_flagged of summary; for how many runs a speedup value was
#                   recorded (OFF and ON both measured); among the systems whose group is
#                   "JACS / FEP+ benchmark set", how many have a clean NPT speedup (runs.npt.clean
#                   is true and runs.npt.speedup is a finite number), each of them listed; the
#                   duration estimate demo2 printed at its start (repeated as it was printed, see
#                   "Duration")
#     demo3 lines   one group per leg: stage, contexts; n_windows_used, dynamics_speedup and
#                   speedup / off_s / on_s of time_to_solution.measured of comparison (and
#                   void_reason); dG of both engines with its standard error. Then one group for
#                   the binding summary: ddg_bind_kcal_mol and ddg_bind_sigma of both engines, the
#                   experimental value experiment.ddg_bind_kcal_mol, and on_minus_off_kcal_mol and
#                   time_to_solution_speedup of comparison
#     shared lines  one line for each of these top-level markers the JSON carries:
#                   quiet_wait_budget_exhausted, incomplete, resumed, comparison_error
#     wall time     the wall time this script measured, in whole seconds: how long the check, each
#                   of the three demos and the redraw took, and how long the script had been
#                   running when it printed the table
#   The content of a result file that this run did not write is not read: an earlier result must
#   not pass for this one.
#
# Exit status:
#     0   all three demos exited with 0, and each result file was written by this run and holds
#         an ON result. For demo3 that means the three files it writes without options are all
#         there: dG of ON is a finite number in the file of each leg, and so is
#         ddg_bind_kcal_mol of ON in the binding summary.
#     3   no demo crashed, but at least one ended with 3 (completed, with an error or refusal
#         recorded). The results are final; do not repeat the run.
#     1   anything else: no usable interpreter, the check failed, the output directory was
#         refused, a demo crashed, or a demo ended with 0 while its result file holds no ON result
#         of this run (which contradicts the exit-status convention of the demos and counts as a
#         failure).
#     2   an unknown option (the exit status of argparse).
#   A failure of the redraw step is printed and shown in the status table and does not change the
#   exit status: the measurements are in the JSON files by then. A failure of the report step is
#   one printed line; it does not change the exit status either and is not in the status table:
#   the report is generated from the JSON files and can be generated again at any time.
#
# Options: only the options all three demos share are accepted, and they are checked up front
#   instead of failing half-way:
#     --simulate --quick --precision mixed|single --device-index N --seed N --out DIR
#     --wait-quiet-s SECONDS       before every measurement, how long to wait at most while
#                                  another job is on the GPU (default 900; 0 = do not wait, only
#                                  flag the result)
#     --max-total-wait-s SECONDS   the limit on all waiting of one demo process together (default
#                                  1800). The three demos are three processes with a budget each,
#                                  so the whole sequence can spend up to three times that waiting
#   They are passed to every demo as they are. For others (demo2's --repeats and
#   --stock-deterministic, demo3's --edge, --legs and --contexts, ...) run that demo directly.
#   Neither --simulate nor --quick is a measurement.
#   The option table is not written out in this script: it comes from
#   cupo_common.add_common_arguments (see the "options" step below).
#
# Duration: the total run time of the default settings has not been measured on this machine yet
#   (since the systems became real protein systems the whole sequence has not been run end to
#   end), so no number is given here, and the script prints that very statement when it starts.
#   The duration also depends on whether the GPU is free (see the two waiting options above).
#   What can be given today:
#   * demo2 prints an estimate of its own duration when it starts and labels it as an estimate.
#     This script does not compute one of its own: it keeps a copy of demo2's output and repeats
#     that line in the status table as it was printed.
#   * This script takes the wall time of every step and prints it at the end of the status table.
#     One complete run therefore yields the measured total -- valid for the options of that run
#     and for the GPU as it was then, and including the time spent waiting for a quiet GPU.
#   * One kind of cost lies outside every timed section by design: the plugin force defers its
#     device set-up to the first use of a Context (the comment in
#     upstream/plugins/openmm/tests/test_compact_policy.py: "Device setup (and backend selection)
#     is deferred to first use"), so the demos time the first use on its own. demo3 records the
#     one-off cost of each arm in separate items (creating the Context, its first use, its first
#     sweep over the energies of the 11 lambda states). By default demo3 uses one Context per arm
#     and leg (--contexts shared), so the one-off cost is paid once per leg; with --contexts
#     per-window every window pays it. Every run writes these items for both arms to its result
#     files in results/ (one_off_s, first_use_s and first_sweep_s of demo3); what they are on
#     your GPU is for your own results to say (results/ is kept out of git: see the licence note
#     in the README).
# ==============================================================================================
# -e：任何一步出错就停；-u：用到未定义的变量算错；pipefail：管道里有一段失败就算失败。demo 失败时
# 本脚本要接着往下走（三个 demo 互相独立，每个的退出码都记下），所以调用 demo 的地方都用
# "|| 记下退出码" 的写法，不会触发 -e。
# -e: stop at the first failing step; -u: an unset variable is an error; pipefail: a pipeline fails
# when any stage fails. A failing demo must not end this script (the three demos are independent
# and every exit status is kept), so every call of a demo is written as "|| keep the exit status",
# which does not trigger -e.
set -euo pipefail
# 切到脚本所在的目录：下面的 check_env.py、demo*.py、plot_on_off.py、report_results.py、in_env.sh
# 都按相对路径找。
# Change into the directory of this script: check_env.py, demo*.py, plot_on_off.py,
# report_results.py and in_env.sh below are found by relative paths.
cd "$(dirname "${BASH_SOURCE[0]}")"

# Python 的输出不缓冲：stdout 不是终端时（被别的程序捕获、接了管道、重定向到日志文件），Python 默认按块
# 缓冲 —— 进度迟迟不出现，而且进程被 abort() 时缓冲区里的内容全丢（in_env.sh 也设了它；这里再设一次
# 是为了"在已激活的环境里直接启动"这种用法）。
# Unbuffered Python output: whenever stdout is not a terminal (captured by another program, piped,
# redirected to a log file) Python block-buffers it -- progress shows up late, and an abort()ed
# process loses what is in the buffer. (in_env.sh sets it too; it is repeated here for the
# activated-environment way of starting.)
export PYTHONUNBUFFERED=1

# PYTHON=... 可以指定解释器；没指定就用 PATH 上的 python（激活环境后就是环境里的那个）。
# PYTHON=... names the interpreter; without it the `python` on PATH is used (the environment's own
# once the environment is active).
PY="${PYTHON:-python}"
# 把全部参数存成数组，之后原样传给每个 demo。下面一律写成 ${ARGS[@]+"${ARGS[@]}"}：没有参数时它
# 展开成"什么都没有"。直接写 "${ARGS[@]}" 的话，bash 4.4 之前的版本在 set -u 下会把空数组当成
# 未定义的变量而报错。
# All arguments are kept in an array and later handed to every demo unchanged. Throughout the
# script the array is expanded as ${ARGS[@]+"${ARGS[@]}"}: with no arguments that expands to
# nothing at all. A plain "${ARGS[@]}" would make a bash older than 4.4 report an unbound variable
# for the empty array under set -u.
ARGS=("$@")

# 本脚本自己只关心三个选项：--simulate 和 --quick 决定后面打印哪些提醒、体检失败后是否继续；
# -h / --help 打印用法后直接结束。这里按字面逐个比较，不解析：完整的解析在下面"选项"一步交给
# argparse。
# The script itself cares about three options only: --simulate and --quick decide which reminders
# are printed below and whether a failed check stops the run; -h / --help prints the usage and
# ends. The comparison here is literal, not a parse: the real parsing is left to argparse in the
# "options" step below.
SIMULATE=0
QUICK=0
if [ "${CUPO_SIMULATE:-}" = "1" ]; then SIMULATE=1; fi
for arg in ${ARGS[@]+"${ARGS[@]}"}; do
    case "$arg" in
        --simulate) SIMULATE=1 ;;
        --quick)    QUICK=1 ;;
        -h|--help)
            echo "usage: bash in_env.sh bash run_all.sh [--simulate] [--quick] [--precision mixed|single]"
            echo "                                      [--device-index N] [--seed N] [--out DIR]"
            echo "                                      [--wait-quiet-s SECONDS] [--max-total-wait-s SECONDS]"
            echo "[中] 只接受三个 demo 共有的选项；其他选项请直接运行对应的 demo（python demoN_*.py --help）。"
            echo "     退出码：0 = 三个 demo 都完成；3 = 没有崩溃，但至少一个记录了错误或拒绝（结果是最终的）；"
            echo "     1 = 其他失败；2 = 选项不认识。"
            echo "[EN] Only the options all three demos share are accepted; for the others run that demo"
            echo "     directly (python demoN_*.py --help)."
            echo "     Exit status: 0 = all three demos complete; 3 = no crash, but at least one recorded an"
            echo "     error or refusal (the results are final); 1 = any other failure; 2 = unknown option."
            exit 0 ;;
    esac
done

# ---- 解释器 / the interpreter ----
# 没有激活环境时改经 in_env.sh 重新启动一次（RUN_ALL_VIA_IN_ENV 防止反复重启）。用户用 PYTHON=...
# 指定了解释器时不这样做：悄悄换成另一个解释器比报错更糟。
# Without an active environment, restart once through in_env.sh (RUN_ALL_VIA_IN_ENV prevents a loop).
# Not when the user chose an interpreter with PYTHON=...: silently switching to another one would be
# worse than an error.
if ! command -v "$PY" >/dev/null 2>&1 || ! "$PY" -c 'import openmm' >/dev/null 2>&1; then
    if [ -z "${PYTHON:-}" ] && [ -z "${RUN_ALL_VIA_IN_ENV:-}" ] && [ -f in_env.sh ]; then
        echo "[中] 当前的 python 导入不了 OpenMM（环境没有激活）：改经 in_env.sh 重新启动。"
        echo "[EN] this python cannot import OpenMM (no environment active): restarting through in_env.sh."
        export RUN_ALL_VIA_IN_ENV=1
        exec bash in_env.sh bash run_all.sh ${ARGS[@]+"${ARGS[@]}"}
    fi
    echo "[中] $PY 不存在或导入不了 OpenMM。请这样启动：bash in_env.sh bash run_all.sh（环境还没建好就先 bash setup_env.sh）。"
    echo "[EN] $PY is missing or cannot import OpenMM. Start it as: bash in_env.sh bash run_all.sh (no environment yet: bash setup_env.sh first)."
    exit 1
fi
echo "python: $("$PY" -c 'import sys; print("%s (Python %s)" % (sys.executable, sys.version.split()[0]))')"

# ---- 选项和输出目录 / the options and the output directory ----
# 只接受三个 demo 都认识的选项，否则要跑到一半才报错。allow_abbrev=False：不接受 --sim 这样的缩写，
# 这样上面按字面找 --simulate / --quick 的循环才不会漏判。
# 选项表不在这里重写一遍，而是直接调用 demo 用的 cc.add_common_arguments()，再加上三个 demo 各自
# 定义的 --quick：demo 的共用选项变了（例如 --wait-quiet-s、--max-total-wait-s），这里自动跟着变。
# 出错时 argparse 以退出码 2 结束，set -e 让本脚本也以 2 结束。
# 同一段程序再用 demo 的规则（cc.output_dir）算出输出目录，打印在最后一行，由 shell 接住：后面的
# 起始时刻、重画图、状态表都要用它。cc.output_dir 会把目录建好；真实运行指向装着 --simulate 结果
# 的目录（或者反过来）时它直接拒绝，本脚本以退出码 1 结束 —— 三个 demo 反正也都会这样拒绝。
# "$PY" - 表示程序从标准输入（下面的 here-document）读入；定界符加了引号（'PYCHECK'），所以 shell
# 不会改动其中的 $ 和反引号。
# Accept only options all three demos know, instead of failing half-way. allow_abbrev=False: no
# abbreviations such as --sim, so that the literal scan for --simulate / --quick above misses nothing.
# The option table is not written out a second time here: the demos' own
# cc.add_common_arguments() is called, plus --quick, which each of the three demos defines itself.
# When the demos' shared options change (--wait-quiet-s and --max-total-wait-s, for instance), this
# check follows by itself. On an error argparse exits with status 2 and set -e ends this script
# with 2 as well.
# The same program derives the output directory by the rule of the demos (cc.output_dir) and
# prints it as its last line, which the shell picks up: the start time, the redraw and the status
# table below all need it. cc.output_dir creates the directory; when a real run points at a
# directory of --simulate results (or the other way round) it refuses, and this script ends with
# exit status 1 -- each of the three demos would refuse in the same way anyway.
# `"$PY" -` reads the program from standard input (the here-document below); its delimiter is
# quoted ('PYCHECK'), so the shell leaves every $ and backquote inside alone.
OPTIONS_OUT="$("$PY" - ${ARGS[@]+"${ARGS[@]}"} <<'PYCHECK'
import argparse

import cupo_common as cc

parser = argparse.ArgumentParser(
    prog="run_all.sh",
    allow_abbrev=False,
    description="options accepted by all three demos / 三个 demo 共有的选项",
)
parser.add_argument("--quick", action="store_true")
cc.add_common_arguments(parser)
args = parser.parse_args()
print(cc.output_dir(args, cc.simulate_requested(args.simulate)))
PYCHECK
)"
# 只取最后一行：导入 cupo_common 时万一有别的东西打印到标准输出，也不会混进目录名里。
# The last line only: should importing cupo_common ever print something else on standard output,
# it cannot end up inside the directory name.
OUT_DIR="${OPTIONS_OUT##*$'\n'}"
if [ ! -d "$OUT_DIR" ]; then
    # 走到这里说明上面的程序正常结束，却没有给出一个存在的目录：不带着一个错的目录往下跑。
    # Getting here means that the program above ended normally without naming an existing
    # directory: do not carry on with a wrong one.
    echo "[中] 没能确定输出目录（得到的是 '$OUT_DIR'）。"
    echo "[EN] The output directory could not be determined (got '$OUT_DIR')."
    exit 1
fi
echo "output directory / 输出目录: $OUT_DIR"

if [ "$SIMULATE" -eq 1 ]; then
    echo "!! [中] --simulate：这不是测量。ON 由原版 OpenMM 冒充，结果默认写到 results_simulated/。"
    echo "!! [EN] --simulate: this is NOT a measurement. Stock OpenMM stands in for ON; by default output goes to results_simulated/."
fi
if [ "$QUICK" -eq 1 ]; then
    echo "!! [中] --quick：极短的运行，只检查流程，得到的数字不能当作测量结果。"
    echo "!! [EN] --quick: a very short run that checks the control flow only; its numbers are not a measurement."
fi

# ---- 用时 / duration ----
# 开头就照实说：总用时还没有量过。能给的两样东西（demo2 自己的估计、本脚本量的每一步的墙上时间）
# 都要等跑起来才有，所以这里只说它们会出现在哪里。理由见文件开头"用时"。
# Said up front, as it is: the total run time has not been measured yet. The two things that can be
# given (demo2's own estimate, and the wall time this script takes of every step) only exist once
# the run is under way, so all this says is where they will show up. See "Duration" at the top.
echo "[中] 用时：默认设置下整套流程的总用时还没有在本机上量过，所以这里不给数字。demo2 开始时会打印它自己的"
echo "     用时估计（只是估计）；最后的状态表会把那一行重复一遍，并列出本脚本量到的每一步的墙上时间。"
echo "[EN] Duration: the total run time of the default settings has not been measured on this machine yet, so no"
echo "     number is given here. demo2 prints an estimate of its own duration when it starts (an estimate only); the"
echo "     status table at the end repeats that line and lists the wall time this script measured for every step."

# ---- 本次运行的起始时刻 / when this run started ----
# 状态表要区分"这次运行写的结果"和"以前留下的结果"，办法是比较文件的修改时间和起始时刻。结果目录
# 默认在 /mnt/c 上，那里的时间戳由 Windows 写，而 date 读的是 WSL 的时钟；所以起始时刻也从输出目录
# 里的一个文件上读，不去比较两个时钟。放在输出目录里（而不是本脚本旁边），--out 指向另一个文件系统
# 时这一点同样成立。
# 建不了这个文件时（目录只读）退回到 date：这时比较的是两个时钟，但总比没有起始时刻好。
# The status table has to tell results written by this run from results left by an earlier one; it
# compares each file's modification time with the start time. By default the results live on /mnt/c,
# where Windows writes the timestamps, while `date` reads the WSL clock; so the start time is read
# from a file inside the output directory rather than comparing two clocks. Inside the output
# directory (and not next to this script), so that the same holds when --out points at another
# file system.
# When the file cannot be created (a read-only directory) `date` is the fallback: two clocks are
# compared then, which is still better than having no start time.
STAMP="$OUT_DIR/.run_all_stamp.$$"
if : > "$STAMP" 2>/dev/null; then
    RUN_STARTED="$(stat -c %Y "$STAMP")"
    rm -f "$STAMP"
else
    RUN_STARTED="$(date +%s)"
fi

# ---- 0. 体检 / the environment check ----
# check_env.py 的退出码：0 = 真实的 ON/OFF 对比可以跑，1 = 还不能。128 以上说明它是被信号杀死的
# （128 + 信号编号；134 = 128 + 6，SIGABRT，也就是 abort()）—— Python 之下的原生代码调用 abort() 时
# 就是这样，这时 Python 来不及打印任何错误，所以在这里替它解释一句。
# The exit status of check_env.py: 0 = a real ON/OFF comparison can run, 1 = not yet. A status of
# 128 or more means that it was killed by a signal (128 + the signal number; 134 = 128 + 6,
# SIGABRT, i.e. abort()) -- that is what a call of abort() in native code below Python looks
# like, and Python gets to print no error then, hence the explanation given here on its behalf.
# 每一步的墙上时间用 bash 的 SECONDS 量：它是本 shell 启动以来经过的整秒数，由 bash 自己维护，不用
# 另起进程。一步的用时 = 这一步前后两次读数之差，所以精度是 1 秒 —— 对状态表来说够用；它也不参与
# 任何性能数字（那些都在 demo 里用各自的计时器量）。
# The wall time of every step is taken with bash's SECONDS: the whole seconds since this shell
# started, kept by bash itself, with no extra process. The time of a step is the difference of
# two readings around it, so the resolution is 1 s -- enough for the status table, and it enters
# no performance number (those are all taken inside the demos, with their own timers).
echo
echo "########## 0/3  check_env.py"
CHECK_RC=0
STEP_BEGAN=$SECONDS
"$PY" check_env.py || CHECK_RC=$?
CHECK_S=$((SECONDS - STEP_BEGAN))
if [ "$CHECK_RC" -ne 0 ]; then
    if [ "$CHECK_RC" -ge 128 ]; then
        echo "[中] check_env.py 被信号 $((CHECK_RC - 128)) 杀死（134 = abort()）。如果最后一行是 free(): invalid pointer，请看它输出里 CUDA JIT 缓存那一行。"
        echo "[EN] check_env.py was killed by signal $((CHECK_RC - 128)) (134 = abort()). If its last line is free(): invalid pointer, see the CUDA JIT cache line of its output."
    fi
    if [ "$SIMULATE" -eq 1 ]; then
        # 模拟器不需要 NVIDIA GPU 和插件，所以 --simulate 时体检失败不拦截。
        # The simulator needs neither an NVIDIA GPU nor the plugin, so a failed check does not stop --simulate.
        echo "[中] 体检没有通过；因为是 --simulate（不需要 GPU 和插件），继续运行。"
        echo "[EN] The check failed; continuing because of --simulate (it needs neither the GPU nor the plugin)."
    else
        echo
        echo "[中] 体检没有通过（check_env.py 的退出码是 $CHECK_RC），所以不运行 demo：体检不过，demo 也跑不起来。"
        echo "     请先解决上面的 FAIL 行，然后重新运行本脚本。"
        echo "[EN] The environment check failed (check_env.py exit status $CHECK_RC), so no demo is run: with a"
        echo "     failed check the demos cannot work. Fix the FAIL lines above, then run this script again."
        exit 1
    fi
fi

# ---- 1-3. 三个 demo / the three demos ----
# 某个 demo 没跑成时记下退出码继续跑后面的：三个 demo 互相独立，一个出事不该让另外两个的结果也没有。
# 退出码放在全局变量 LAST_RC 里，由调用方取走：函数的返回值留给 "|| LAST_RC=$?" 这种写法用，
# 才不会触发 set -e。
# 三种退出码分开说（含义见文件开头"demo 的退出码"）：3 不是崩溃，它的结果是最终的，所以措辞不同。
# A demo that does not make it has its exit status recorded and the next one still runs: the three
# are independent, and one mishap should not cost the results of the other two.
# The exit status is left in the global LAST_RC for the caller to pick up: the "|| LAST_RC=$?" form
# is what keeps set -e from firing.
# The three kinds of exit status are announced separately (see "Exit status of a demo" at the top):
# 3 is not a crash and its results are final, hence the different wording.
#
# 第四个参数（可选）是一个文件名：给了它，demo 的输出在照常显示的同时，也抄一份到这个文件里
# （tee）。只有 demo2 用它，见下面"demo2 的输出副本"。这种写法有三点要说明：
#   * 2>&1：标准错误并进同一条管道，两路输出才保持原来的先后顺序。进程被 abort() 时 glibc 的那一行
#     （例如 free(): invalid pointer）是写到标准错误的；不并进来的话，它会跑到最后几行标准输出的前面。
#   * 退出码取 PIPESTATUS[0]，也就是 demo 自己的退出码，而不是整条管道的：tee 写不了文件（临时
#     目录满了）不能被记成 demo 崩溃。"||" 右边之所以会执行，靠的是文件开头的 pipefail —— 没有
#     它，demo 失败而 tee 成功时整条管道算成功，退出码就丢了。
#   * demo 的标准输出这时是管道而不是终端。Python 的输出仍然逐行出现，因为设了
#     PYTHONUNBUFFERED=1。
# 墙上时间留在全局变量 LAST_S 里（整秒，从启动 demo 的进程到它结束），和 LAST_RC 一样由调用方取走。
# The fourth argument (optional) is a file name: when given, the output of the demo is shown as
# usual and also copied into that file (tee). Only demo2 uses it, see "a copy of demo2's output"
# below. Three things about this form:
#   * 2>&1: standard error joins the same pipe, which is what keeps the two streams in their
#     original order. When a process is abort()ed, glibc writes its line (free(): invalid
#     pointer, for instance) to standard error; left out of the pipe it would overtake the last
#     lines of standard output.
#   * The exit status is PIPESTATUS[0], i.e. that of the demo itself and not of the pipeline: a
#     tee that cannot write its file (a full temporary directory) must not be recorded as a
#     crashed demo. That the right-hand side of "||" runs at all is owed to pipefail at the top
#     of the file -- without it a failed demo with a successful tee would count as a successful
#     pipeline and the exit status would be lost.
#   * The standard output of the demo is a pipe then, not a terminal. Python's output still
#     appears line by line because PYTHONUNBUFFERED=1 is set.
# The wall time is left in the global LAST_S (whole seconds, from starting the process of the demo
# to its end), for the caller to pick up like LAST_RC.
LAST_RC=0
LAST_S=0
run_demo() {    # run_demo <序号 / index> <脚本 / script> <标题 / title> [<输出副本 / copy of the output>]
    local began=$SECONDS
    echo
    echo "########## $1/3  $2   -- $3"
    LAST_RC=0
    if [ -n "${4:-}" ]; then
        "$PY" "$2" ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee "$4" || LAST_RC=${PIPESTATUS[0]}
    else
        "$PY" "$2" ${ARGS[@]+"${ARGS[@]}"} || LAST_RC=$?
    fi
    LAST_S=$((SECONDS - began))
    if [ "$LAST_RC" -eq 3 ]; then
        echo "[中] $2 跑完了，但记录了错误或拒绝（退出码 3）：磁盘上的结果是最终的。继续运行后面的 demo。"
        echo "[EN] $2 completed but recorded an error or refusal (exit status 3): the results on disk are final. Continuing with the next demo."
    elif [ "$LAST_RC" -ge 128 ]; then
        echo "[中] $2 崩溃：被信号 $((LAST_RC - 128)) 杀死（退出码 $LAST_RC；134 = abort()）。继续运行后面的 demo。"
        echo "[EN] $2 crashed: killed by signal $((LAST_RC - 128)) (exit status $LAST_RC; 134 = abort()). Continuing with the next demo."
    elif [ "$LAST_RC" -ne 0 ]; then
        echo "[中] $2 崩溃（退出码 $LAST_RC）。继续运行后面的 demo。"
        echo "[EN] $2 crashed (exit status $LAST_RC). Continuing with the next demo."
    fi
}

# ---- demo2 的输出副本 / a copy of demo2's output ----
# demo2 开始时自己打印一条用时估计。本脚本不重算它，也不去调用 demo2 内部的函数（那会把本脚本和
# demo2 的内部绑在一起），而是留一份 demo2 输出的副本，由状态表把带"估计"字样的那几行原样重复
# 一遍：重复的一定就是 demo2 说的那句话。
# 副本放在临时目录里而不是输出目录里：它不是结果。脚本无论怎样结束（包括中途出错），EXIT 陷阱都会
# 把它删掉。建不了临时文件时 DEMO2_LOG 是空的：demo2 照常运行，只是状态表里没有那一行，并说明原因。
# demo2 prints an estimate of its own duration when it starts. This script neither recomputes it
# nor calls a function inside demo2 (which would tie this script to demo2's internals): it keeps a
# copy of demo2's output, and the status table repeats the lines that carry the word "estimate"
# as they were printed -- so what is repeated is bound to be what demo2 said.
# The copy lives in the temporary directory, not in the output directory: it is not a result. The
# EXIT trap deletes it however the script ends (an error half-way included). When no temporary
# file can be created DEMO2_LOG is empty: demo2 runs as usual, and the status table just lacks
# that line and says why.
DEMO2_LOG="$(mktemp "${TMPDIR:-/tmp}/run_all_demo2.XXXXXX" 2>/dev/null || true)"
trap '[ -z "$DEMO2_LOG" ] || rm -f "$DEMO2_LOG"' EXIT

run_demo 1 demo1_simple_md.py "一条路径一条 MD 轨迹：同一个物理吗 / one MD trajectory per arm: the same physics?"
RC1=$LAST_RC
S1=$LAST_S
run_demo 2 demo2_md_on_off.py "MD 速度基准，ON 对 OFF / the MD throughput benchmark, ON against OFF" "$DEMO2_LOG"
RC2=$LAST_RC
S2=$LAST_S
run_demo 3 demo3_fep_on_off.py "相对结合自由能，ON 对 OFF / relative binding free energy, ON against OFF"
RC3=$LAST_RC
S3=$LAST_S

# ---- 4. 重画图 / redraw the figures ----
# 每个 demo 结束时自己画过图，但那一步出错只会被记录下来，不让 demo 失败（免得一个画图错误毁掉已经
# 完成的测量）。所以这里统一再画一遍：plot_on_off.py 只读输出目录里的 JSON，不用 GPU，画出来的图
# 一定对应磁盘上最终的 JSON。它失败时只打印、只记进状态表，不改变退出码。
# 注意：目录里以前的运行留下的 JSON 也会被重画；状态表在列图的时候会标出这种图。
# Every demo draws its figure when it ends, but an error in that step is only recorded and does not
# fail the demo (a plotting error must not ruin a finished measurement). Hence one more pass here:
# plot_on_off.py only reads the JSON files in the output directory, uses no GPU, and what it draws
# is bound to match the final JSON on disk. Its failure is printed and noted in the status table
# and does not change the exit status.
# Note: a JSON left in the directory by an earlier run is redrawn as well; the status table marks
# such a figure where it lists the figures.
echo
echo "########## figures  plot_on_off.py $OUT_DIR"
PLOT_RC=0
STEP_BEGAN=$SECONDS
"$PY" plot_on_off.py "$OUT_DIR" || PLOT_RC=$?
PLOT_S=$((SECONDS - STEP_BEGAN))
if [ "$PLOT_RC" -ne 0 ]; then
    echo "[中] 重画图没有成功（plot_on_off.py 的退出码是 $PLOT_RC）；demo 的结果 JSON 不受影响。"
    echo "[EN] Redrawing the figures did not succeed (plot_on_off.py exit status $PLOT_RC); the result JSON files of the demos are not affected."
fi

# ---- 5. 结果报告 / the results report ----
# report_results.py 把输出目录里的结果 JSON 写成一份从头读到尾的 Markdown 报告（中英双语），放在输出
# 目录里：<输出目录>/REPORT.md。它只读 JSON，只用标准库，不用 GPU；成功时它自己打印报告写到了哪里，
# 再打印几行小结。
# 只有一种情况再多写一份：真实的运行（既不是 --simulate 也不是 --quick）、输出目录又是项目默认的
# results/ 时，加 --also RESULTS.local.md，在项目根目录留一份一模一样的 —— 打开项目目录第一眼就看得
# 到。--quick 和 --simulate 的运行、--out 指到别处的运行，报告只留在它自己的输出目录里：
# RESULTS.local.md 只属于默认目录里的那一次真实测量，不能被一次试跑盖掉。
# "是不是默认的 results/"用 -ef 判断（两个路径是不是同一个目录），所以 --out results 这种写法、
# 路径里的符号链接都算。
# 两个位置都被 .gitignore 排除（报告里全是实测值）。report_results.py 自己还会再问一遍 git：输出目录
# 是项目里一个 git 不忽略的位置时（--out 指到了那里），它拒绝写。
# 它的退出码：0 = 写出了报告；3 = 输出目录里一个结果文件都没有（什么都不写）；1 = 有结果但没有写
# （原因它自己会打印）。不是 0 时这里只打印一行，然后继续：报告是从 JSON 生成的读物，随时可以用
# 同一条命令重新生成；它成不成都不改变本脚本的退出码（那由下面的状态表按三个 demo 的结果决定），
# 也不进状态表。
# 和重画图一样，它读的是输出目录里现有的全部结果文件：以前的运行留下的 JSON 也会被写进报告。哪些
# 文件是本次运行写的，看下面的状态表。
# report_results.py writes the result JSON files of the output directory up as one Markdown report
# to be read from top to bottom (bilingual), inside the output directory:
# <output directory>/REPORT.md. It only reads the JSON files, uses the standard library only and no
# GPU; on success it prints where the report went, followed by a few summary lines.
# One case gets a second copy: for a real run (neither --simulate nor --quick) whose output
# directory is the project's default results/, --also RESULTS.local.md leaves an identical copy in
# the project root, where it is the first thing seen when the folder is opened. A --quick or
# --simulate run, and a run whose --out points elsewhere, keeps its report inside its own output
# directory: RESULTS.local.md belongs to the real measurement in the default directory alone, and a
# trial run must not replace it.
# "Is it the default results/" is decided with -ef (do the two paths name the same directory), so
# --out results and a symbolic link in the path count as well.
# .gitignore excludes both places (the report consists of measured values). report_results.py asks
# git once more itself: when the output directory is a place inside the project that git does not
# ignore (--out pointed there), it refuses to write.
# Its exit status: 0 = a report was written; 3 = the output directory holds no result file at all
# (nothing is written); 1 = there are results but no report was written (it prints the reason
# itself). Anything but 0 is one printed line here, and the script carries on: the report is a
# document generated from the JSON files and can be generated again with the same command at any
# time; whether it succeeds changes neither the exit status of this script (the status table below
# decides that from the results of the three demos) nor the status table.
# Like the redraw it reads every result file that is in the output directory now: a JSON left by
# an earlier run is written up as well. Which files this run wrote is in the status table below.
echo
REPORT_ARGS=("$OUT_DIR")
if [ "$SIMULATE" -eq 0 ] && [ "$QUICK" -eq 0 ] && [ "$OUT_DIR" -ef "$PWD/results" ]; then
    REPORT_ARGS+=(--also RESULTS.local.md)
fi
echo "########## report   report_results.py ${REPORT_ARGS[*]}"
REPORT_RC=0
"$PY" report_results.py "${REPORT_ARGS[@]}" || REPORT_RC=$?
if [ "$REPORT_RC" -ne 0 ]; then
    echo "report / 报告: not written (report_results.py exit status $REPORT_RC); the exit status of run_all.sh is not affected / 没有写出（report_results.py 的退出码是 $REPORT_RC），不影响 run_all.sh 的退出码"
fi

# ---- 6. 状态表 / the status table ----
# 退出码说明不了全部，所以再读一遍结果 JSON：表里的结论（有没有 ON 的结果、几个 run 是干净的、
# 用了几个窗口、加速比、dG、结合自由能）都是 demo 自己写进 JSON 的字段，本脚本不重新计算任何一个；
# 它自己只数个数，再加上前面量的每一步的墙上时间。
# 输出目录、起始时刻、三个退出码、重画图的退出码、是否模拟运行、是否 --quick、各步的墙上时间、
# demo2 输出副本的位置，都经由环境变量交给下面的 Python。
# 它只用标准库，不导入 cupo_common：就算项目的模块出了问题，状态表也打印得出来。
# 它的退出码就是本脚本的退出码（0 / 3 / 1，见文件开头"退出码"）。
# The exit status does not tell everything, so the result JSON files are read as well: the verdicts
# in the table (is there an ON result, how many runs are clean, how many windows were used, the
# speedups, dG, the binding free energy) are fields the demos themselves wrote into the JSON, and
# this script recomputes none of them; all it adds is counts, and the wall time of every step
# taken above.
# The output directory, the start time, the three exit statuses, the exit status of the redraw,
# whether this is a simulated run, whether it is a --quick run, the wall times of the steps and the
# place of the copy of demo2's output reach the Python below through environment variables. It
# uses the standard library only and does not import cupo_common: the status table can be printed
# even when a module of the project is broken.
# Its exit status is the exit status of this script (0 / 3 / 1, see "Exit status" at the top).
echo
SUMMARY_RC=0
OUT_DIR="$OUT_DIR" RUN_STARTED="$RUN_STARTED" DEMO_RCS="$RC1 $RC2 $RC3" PLOT_RC="$PLOT_RC" \
    SIMULATE="$SIMULATE" QUICK="$QUICK" STEP_SECONDS="$CHECK_S $S1 $S2 $S3 $PLOT_S $SECONDS" \
    DEMO2_LOG="$DEMO2_LOG" "$PY" - <<'PYSUMMARY' || SUMMARY_RC=$?
import glob
import itertools
import json
import math
import os
import re
import sys

out = os.environ["OUT_DIR"]
started = float(os.environ["RUN_STARTED"])
codes = [int(x) for x in os.environ["DEMO_RCS"].split()]
plot_rc = int(os.environ["PLOT_RC"])
simulate = os.environ["SIMULATE"] == "1"
quick = os.environ["QUICK"] == "1"
# 六个整数（秒），由 shell 量好：体检、demo1、demo2、demo3、重画图，以及脚本启动到此刻。
# Six whole numbers of seconds taken by the shell: the check, demo1, demo2, demo3, the redraw, and
# from the start of the script to this moment.
step_seconds = [int(x) for x in os.environ["STEP_SECONDS"].split()]
# demo2 输出的副本；空串 = 没有留副本（建不了临时文件）。
# The copy of demo2's output; an empty string = no copy was kept (no temporary file could be made).
demo2_log = os.environ["DEMO2_LOG"]

# demo2 给每个体系记的 "group"。JACS / FEP+ 基准集的八个蛋白记的是下面这个值（它由
# cupo_targets.system_group 给出），其余体系记的是 "reference"。
# The "group" demo2 records for every system. The eight proteins of the JACS / FEP+ benchmark set
# carry the value below (it comes from cupo_targets.system_group), every other system "reference".
JACS_GROUP = "JACS / FEP+ benchmark set"

# demo3 不带 --edge / --legs 运行时写的结果文件：每条腿一个，外加结合自由能的汇总。本脚本只把三个
# demo 共有的选项传给 demo3，所以它在这里总是按默认的边运行（TYK2，复合物和溶剂两条腿）。
# The result files demo3 writes when run without --edge / --legs: one per leg, plus the binding
# summary. This script hands demo3 only the options all three demos share, so here it always runs
# its default edge (TYK2, the complex and the solvent leg).
DEMO3_LEGS = ("complex", "solvent")
DEMO3_BINDING = "demo3_fep_binding.json"
# demo3 只有一条腿时的结果文件。现在没有 demo 再写它；目录里还留着它时只提一句。
# The result file of demo3 while it had one leg. No demo writes it any more; when it is still in
# the directory it gets one line and nothing else.
DEMO3_LEGACY = "demo3_fep_on_off.json"

# 怎样在 demo2 的输出里找到它开头打印的用时估计：约定只说"在开头打印，并标明是估计"，没有规定
# 措辞，所以按"估计"这个词来找（英文 estimate / estimated，中文的几种说法）。取的是输出的前
# ESTIMATE_SEARCH_LINES 行里第一处带这个词的地方：第一行带这个词的，加上紧跟着它、同样带这个词的
# 几行（demo 的消息是中文一行、英文一行挨着打印的），最多 ESTIMATE_MAX_LINES 行。只取第一处、只看
# 开头，是因为后面的测量输出里也可能出现这个词，而那些不是用时估计。
# How the duration estimate that demo2 prints at its start is found in its output: the contract
# only says "printed at the start and labelled as an estimate" and fixes no wording, so the search
# goes by that word (estimate / estimated, and the Chinese ways of saying it). What is taken is the
# first place that carries the word within the first ESTIMATE_SEARCH_LINES lines of the output: the
# first line with the word plus the lines right after it that carry it too (a message of a demo is
# printed as a Chinese line and an English line next to each other), ESTIMATE_MAX_LINES at most.
# Only the first place, and only the start, because the word may also turn up in the measurement
# output further down, where it is no duration estimate.
ESTIMATE_WORDS = re.compile(r"estimat|估计|估算|预计|预估", re.IGNORECASE)
ESTIMATE_SEARCH_LINES = 300
ESTIMATE_MAX_LINES = 4

# 和 cupo_common.ensure_utf8_console 做的是同一件事（这里不导入 cupo_common，原因见 shell 部分）：
# 下面的输出有中文，标准输出被接到一个不是 UTF-8 的地方时，不能因此以 UnicodeEncodeError 结束。
# The same thing cupo_common.ensure_utf8_console does (cupo_common is not imported here, see the
# shell part): the output below contains Chinese, and a standard output connected to something
# that is not UTF-8 must not end this program with a UnicodeEncodeError.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def fresh(path: str) -> bool:
    """文件存在，并且是本次运行写的（不是以前留下的）时为 True。
    True when the file exists and was written by this run (not left by an earlier one).

    "本次运行写的"指：修改时间不早于 RUN_STARTED（自 epoch 起的秒数，取自输出目录里的一个文件，
    见 shell 部分）。
    "Written by this run" means: modified at or after RUN_STARTED (seconds since the epoch, read
    from a file in the output directory, see the shell part).
    """
    return os.path.exists(path) and os.path.getmtime(path) >= started


def load(name: str) -> tuple[dict | None, str]:
    """读本次运行的一个结果文件，返回 (内容或 None, 状态)。
    Read one result file of this run and return (data or None, state).

    name 是输出目录里的文件名。状态是 "written"（内容是解析好的 JSON 对象）、"missing"、
    "from an earlier run" 或 "unreadable (<原因>)" 之一；后三种的内容都是 None，所以不是本次运行
    写的文件，它的内容根本不会被读到。
    name is a file name inside the output directory. state is one of "written" (data is the
    parsed JSON object), "missing", "from an earlier run" or "unreadable (<reason>)"; data is None
    for the last three, so the content of a file this run did not write is never read at all.
    """
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None, "missing"
    if not fresh(path):
        return None, "from an earlier run"
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as err:
        return None, "unreadable (%s)" % type(err).__name__
    if not isinstance(data, dict):
        return None, "unreadable (not a JSON object)"
    return data, "written"


def number(x: object) -> bool:
    """x 是有限的 int / float 时为 True（缺失的结果在 JSON 里是 null，或者干脆没有这个键）。
    True for a finite int / float (a missing result is null or absent in the JSON).

    有意把 bool 排除在外：Python 里 True 也是 int，而一个标记不是测量值。
    bool is excluded on purpose: in Python True is an int, and a flag is not a measurement.
    """
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def shown(x: object, spec: str = "%.2f") -> str:
    """把 JSON 里的一个数按 spec 写成文字；键不存在、是 null 或不是有限数时写成 "n/a"。
    A number of the JSON formatted with spec; "n/a" when the field is absent, null or not finite.
    """
    return spec % x if number(x) else "n/a"


def flag(record: dict, key: str) -> str:
    """把 record[key]（JSON 的 true / false / null）写成 "yes" / "no" / "unknown"。
    record[key] (a JSON true / false / null) as "yes" / "no" / "unknown".

    键不存在，或者值不是这三者之一时写成 "not recorded"：没有记录和"不知道"不是一回事。
    "not recorded" when the key is absent or holds anything else: no record is not the same as
    "unknown".
    """
    if key not in record:
        return "not recorded"
    value = record[key]
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "not recorded"


def section(data: dict | None, key: str) -> dict:
    """data[key] 是 JSON 对象时返回它，否则返回空字典（data 是 None 时也是）。
    data[key] when it is a JSON object, otherwise an empty dict (also when data is None).
    """
    value = (data or {}).get(key)
    return value if isinstance(value, dict) else {}


def outcome(code: int) -> str:
    """把一个 demo 的退出码说成文字（约定见 run_all.sh 开头"demo 的退出码"）。
    The exit status of a demo in words (the convention is under "Exit status of a demo" at the
    top of run_all.sh).
    """
    if code == 0:
        return "complete / 完成"
    if code == 3:
        return "completed, error or refusal recorded / 跑完，但记录了错误或拒绝"
    if code >= 128:
        return "CRASH (signal %d) / 崩溃（信号 %d）" % (code - 128, code - 128)
    return "CRASH / 崩溃"


def common_lines(data: dict | None) -> list[str]:
    """三个 demo 都可能带、读者不该漏看的顶层标记，各占一行；JSON 里没有的不写。
    One line for each top-level marker any of the demos may carry and a reader must not miss; a
    marker that is not in the JSON gives no line.

    quiet_wait_budget_exhausted  等待 GPU 空闲的额度（--max-total-wait-s）用完了
                                 the budget for waiting on a quiet GPU (--max-total-wait-s) ran out
    incomplete / resumed / comparison_error
                                 运行中途停下、是续跑的、对比那一步出了错（值照 JSON 原样写，最多
                                 200 个字符）
                                 the run stopped half-way, was resumed, or its comparison step
                                 failed (the value as it stands in the JSON, 200 characters at most)
    """
    data = data or {}
    lines = []
    if data.get("quiet_wait_budget_exhausted"):
        lines.append(
            "quiet_wait_budget_exhausted: true (--max-total-wait-s ran out / 等待额度用完)"
        )
    for key in ("incomplete", "resumed", "comparison_error"):
        if data.get(key):
            lines.append("%s: %s" % (key, str(data[key])[:200]))
    return lines


def estimate_lines(path: str) -> list[str] | None:
    """demo2 在开头打印的用时估计：从它输出的副本里原样取出的几行；没有副本可读时返回 None。
    The duration estimate demo2 printed at its start: the lines taken as they are from the copy
    of its output; None when there is no copy to read.

    path 是副本的路径；空串（没有留副本）或文件读不了时返回 None。读得了时，在前
    ESTIMATE_SEARCH_LINES 行里找第一行带"估计"字样（ESTIMATE_WORDS）的，返回它和紧跟着它、同样带
    这个词的行，最多 ESTIMATE_MAX_LINES 行，每行去掉首尾空白、最多 200 个字符；一行都没有时返回
    空列表。两种"没有"要分开：None 是本脚本没看到 demo2 的输出，空列表是看到了、但里面没有
    这样的行。
    path is the path of the copy; None is returned for an empty string (no copy was kept) and for
    a file that cannot be read. Otherwise the first line among the first ESTIMATE_SEARCH_LINES
    that carries the word "estimate" (ESTIMATE_WORDS) is looked up and returned together with the
    lines right after it that carry the word too, ESTIMATE_MAX_LINES at most, each stripped and
    cut to 200 characters; an empty list when there is none. The two kinds of "nothing" are kept
    apart: None means that this script did not see demo2's output, an empty list that it did and
    found no such line.
    """
    if not path:
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = list(itertools.islice(fh, ESTIMATE_SEARCH_LINES))
    except OSError:
        return None
    # dropwhile 跳到第一行带这个词的，takewhile 取到第一行不带这个词的为止。
    # dropwhile skips to the first line with the word, takewhile stops at the first line without it.
    first = itertools.dropwhile(lambda line: not ESTIMATE_WORDS.search(line), head)
    block = itertools.takewhile(ESTIMATE_WORDS.search, first)
    return [line.strip()[:200] for line in itertools.islice(block, ESTIMATE_MAX_LINES)]


# 每个 demo 一行：(脚本名, 结果文件的状态, 有没有 ON 的结果, 缩进显示的几行)。"有没有 ON 的结果"
# 的判据按各自 JSON 的结构来定；缩进的几行里的名字都是 JSON 的键，数值照 JSON 原样取用。
# file_states 记下读过的每个结果文件的状态（文件名 -> 状态），后面列图的时候用。
# One row per demo: (script, state of the result file, whether there is an ON result, the indented
# lines). What counts as "an ON result" follows the structure of each JSON; the names in the
# indented lines are keys of the JSON and the values are taken from it as they stand.
# file_states keeps the state of every result file that was looked at (file name -> state); the
# list of figures further down needs it.
rows = []
file_states = {}

# demo1：results 下有 "on" 这个键，说明 ON 这条路径跑完并写了汇总。comparison 是 demo1 自己算的：
# 温度差、密度差，以及它们各是合并的块标准误差的几倍（*_sigma）。速度比不放进这张表：demo1 每条
# 路径只跑一次，做基准的是 demo2。
# demo1: the key "on" under results means that the ON arm finished and wrote its summary.
# comparison is computed by demo1 itself: the temperature and density differences and how many
# combined block standard errors each of them is (*_sigma). The speed ratio is kept out of this
# table: demo1 runs each arm once, and the benchmark is demo2.
# demo1_frames.json 是 demo1 给交互式演示页面准备的帧（两条路径的坐标），不是测量结果，所以它不
# 参与"有没有 ON 的结果"的判定；这里只报告它的状态、schema 和它自己写的 selection（选了哪些原子）。
# demo1_frames.json holds the frames demo1 prepares for the interactive demo page (coordinates of
# both arms). It is not a measurement and has no say in "an ON result"; all that is reported is
# its state, its schema and the selection it names itself (which atoms were kept).
data, state = load("demo1_simple_md.json")
file_states["demo1_simple_md.json"] = state
results = section(data, "results")
on = "on" in results
lines = []
if data is not None:
    lines.append(
        "ON result: %s; disturbed: OFF %s, ON %s"
        % (
            "yes" if on else "no",
            flag(section(results, "off"), "disturbed"),
            flag(section(results, "on"), "disturbed"),
        )
    )
    comparison = section(data, "comparison")
    if comparison:
        lines.append(
            "comparison: temperature_diff_k %s (temperature_diff_sigma %s), "
            "density_diff_g_ml %s (density_diff_sigma %s)"
            % (
                shown(comparison.get("temperature_diff_k"), "%+.2f"),
                shown(comparison.get("temperature_diff_sigma"), "%.1f"),
                shown(comparison.get("density_diff_g_ml"), "%+.4f"),
                shown(comparison.get("density_diff_sigma"), "%.1f"),
            )
        )
    else:
        lines.append("comparison: not in the JSON")
lines += common_lines(data)
frames, frames_state = load("demo1_frames.json")
frames_line = "demo1_frames.json (frames for the demo page / 演示页面用的帧): %s" % frames_state
if frames is not None:
    frames_line += ", schema %s, selection: %s" % (
        shown(frames.get("schema"), "%d"),
        str(frames.get("selection", "not recorded"))[:80],
    )
lines.append(frames_line)
rows.append(("demo1_simple_md.py", state, on, lines))

# demo2：systems[i].runs 按系综（nvt / npt）给出一条记录；speedup 是有限的数，说明这个 run 的 OFF 和
# ON 两边都有结果。summary 是 demo2 自己的判定：n_clean 个 run 没有任何标记，n_flagged 个带标记
# （受干扰、不稳定、重复之间不一致……见 demo2 文件开头）。
# demo2: systems[i].runs holds one record per ensemble (nvt / npt); a finite speedup means that
# both OFF and ON of that run have a result. summary is demo2's own verdict: n_clean runs carry no
# flag at all and n_flagged carry one (disturbed, unstable, repeats that disagree, ...; see the
# header of demo2).
# JACS / FEP+ 基准集那一行回答的是这次运行最要紧的问题：这八个蛋白里，有几个得到了一个能直接引用
# 的 NPT 加速比。"能直接引用"照 demo2 自己的两个字段来定：runs.npt.clean 为 true（没有任何标记），
# 并且 runs.npt.speedup 是有限的数。分母是 JSON 里 group 等于 JACS_GROUP 的体系数，不是写死的 8：
# 被跳过或没有列进 --systems 的体系，表里看得出来。NPT 是 demo2 默认的系综。
# The JACS / FEP+ benchmark set line answers the question that matters most about this run: for
# how many of the eight proteins is there an NPT speedup that can be quoted as it stands. "Can be
# quoted" is decided by two fields of demo2 itself: runs.npt.clean is true (no flag at all) and
# runs.npt.speedup is a finite number. The denominator is the number of systems in the JSON whose
# group equals JACS_GROUP, not a hard-wired 8: a system that was skipped, or left out of
# --systems, shows in the table. NPT is demo2's default ensemble.
data, state = load("demo2_md_on_off.json")
file_states["demo2_md_on_off.json"] = state
systems = [item for item in (data or {}).get("systems") or [] if isinstance(item, dict)]
runs = [run for item in systems for run in section(item, "runs").values() if isinstance(run, dict)]
n_speedup = sum(number(run.get("speedup")) for run in runs)
lines = []
if data is not None:
    summary = section(data, "summary")
    if summary:
        lines.append(
            "summary: n_runs %s, n_clean %s, n_flagged %s"
            % tuple(shown(summary.get(key), "%d") for key in ("n_runs", "n_clean", "n_flagged"))
        )
    else:
        lines.append("summary: not in the JSON")
    lines.append(
        "speedup (OFF and ON both measured) recorded for %d of %d run(s) in %d system(s)"
        % (n_speedup, len(runs), len(systems))
    )
    # 体系的称呼：demo2 建好体系后记 "name"，在那之前只有命令行上的写法 "spec"。
    # What a system is called: demo2 records "name" once the system is built; before that there
    # is only "spec", the way it was written on the command line.
    jacs = [
        (str(item.get("name") or item.get("spec") or "?"), section(section(item, "runs"), "npt"))
        for item in systems
        if item.get("group") == JACS_GROUP
    ]
    clean = [
        (name, run) for name, run in jacs if run.get("clean") is True and number(run.get("speedup"))
    ]
    if jacs:
        lines.append(
            'group "%s": clean NPT speedup (runs.npt.clean is true and runs.npt.speedup is a '
            "number) for %d of %d system(s) of this group" % (JACS_GROUP, len(clean), len(jacs))
        )
        if clean:
            lines.append(
                "    runs.npt.speedup: "
                + ", ".join("%s %s" % (name, shown(run.get("speedup"))) for name, run in clean)
            )
        if len(clean) < len(jacs):
            taken = {name for name, _run in clean}
            lines.append(
                "    without a clean NPT speedup / 没有干净的 NPT 加速比: "
                + ", ".join(name for name, _run in jacs if name not in taken)
            )
    else:
        lines.append('group "%s": no system of this group in the JSON' % JACS_GROUP)
lines += common_lines(data)
# demo2 自己的用时估计：原样重复，不改写、不换算。它是估计，不是测量；这次运行实际用了多久，在
# 表末尾的墙上时间里。
# demo2's own duration estimate: repeated as it was printed, neither reworded nor converted. It is
# an estimate, not a measurement; how long this run really took is in the wall times at the end of
# the table.
estimate = estimate_lines(demo2_log)
if estimate is None:
    lines.append(
        "duration estimate of demo2: its output was not kept by this script (no temporary file), "
        "see the output of demo2 above / 没有留下 demo2 输出的副本，请看上面 demo2 自己的输出"
    )
elif estimate:
    # 标题说的是"取了哪几行"，而不是断言这几行就是用时估计：demo2 万一没有打印估计，取到的会是
    # 别的带这个词的行，标题这样写在那种情况下也不说错话。
    # The heading says which lines were taken instead of asserting that they are the duration
    # estimate: should demo2 print no estimate, some other line with the word is what gets taken,
    # and a heading worded this way is still true then.
    lines.append(
        'the first line(s) of demo2\'s output that say "estimate", repeated as printed (demo2 '
        "prints an estimate of its own duration when it starts; an estimate, not a measurement) "
        "/ demo2 输出里最先带“估计”字样的行，原样重复（demo2 开始时打印它自己的用时估计；是估计，"
        "不是测量）:"
    )
    lines.extend("    " + text for text in estimate)
else:
    lines.append(
        'duration estimate of demo2: no line saying "estimate" among the first %d lines of its '
        "output / demo2 输出的前 %d 行里没有带“估计”字样的行"
        % (ESTIMATE_SEARCH_LINES, ESTIMATE_SEARCH_LINES)
    )
rows.append(("demo2_md_on_off.py", state, n_speedup > 0, lines))

# demo3 的每条腿各有一个结果文件，格式相同：engines.<off|on>.dg_kcal_mol 是 MBAR 给出的这条腿的
# 自由能，ddg_kcal_mol 是它的标准误差 (kcal/mol)；算不出来时是 null（原因记在该引擎的 note 字段
# 里）。comparison 只用两边都干净、数值有限的窗口：n_windows_used 是用上的窗口数，一个都不剩时
# 比值是 null，原因在 void_reason 里。表里取两个加速比：
#   dynamics_speedup                     只算动力学本身（用上的窗口里，OFF 的动力学时间之和除以 ON 的）
#   time_to_solution.measured.speedup    这条腿里一条路径等过的全部时间之比（off_s / on_s）：一次性
#                                        开销、每个窗口的开销、动力学、能量扫描都算在内
# 两者算的不是同一件事：后者还包含每条路径的一次性开销和每个窗口的开销，而一次性开销付几次由
# --contexts 决定（shared 时每条腿一次，per-window 时每个窗口一次）；所以 contexts
# （shared / per-window）也写在同一行。
# "有没有 ON 的结果"：两条腿的文件里 ON 的 dG 都是有限的数，并且汇总文件里 ON 的
# ddg_bind_kcal_mol 也是。demo3 以 0 结束就是说要求的每条腿、每条路径都完成了，这时三个文件都该
# 在；缺一个就和退出码的约定矛盾（在下面按失败处理）。OFF 缺结果会显示在这里，但不改变判定。
# Each leg of demo3 has a result file of its own, all in one format: engines.<off|on>.dg_kcal_mol
# is the free energy of that leg from MBAR and ddg_kcal_mol its standard error (kcal/mol); null
# when it could not be computed (the reason is in the note field of that engine). comparison is
# built only from windows that are clean and finite in both arms: n_windows_used is how many were
# used, and when none is left the ratios are null and void_reason says why. Two speedups go into
# the table:
#   dynamics_speedup                     the dynamics alone (over the windows used: the summed
#                                        dynamics time of OFF divided by that of ON)
#   time_to_solution.measured.speedup    the ratio of everything an arm waited for in this leg
#                                        (off_s / on_s): the one-off cost, the per-window
#                                        overhead, the dynamics and the energy sweeps
# The two count different things: the second also holds the one-off cost and the per-window
# overhead of each arm, and --contexts decides how often an arm pays the one-off cost (once per
# leg with shared, in every window with per-window); hence contexts (shared / per-window) is
# printed on the same line.
# "An ON result": dG of ON is a finite number in the file of each leg, and so is
# ddg_bind_kcal_mol of ON in the binding summary. An exit status of 0 from demo3 says that every
# requested leg and arm completed, and then all three files have to be there; a missing one
# contradicts the exit-status convention (and counts as a failure below). A missing OFF result
# shows here but does not change the verdict.
lines = []
have_on = True
n_written = 0
for leg in DEMO3_LEGS:
    name = "demo3_fep_%s.json" % leg
    data, state = load(name)
    file_states[name] = state
    n_written += state == "written"
    engines = section(data, "engines")
    have_on = have_on and number(section(engines, "on").get("dg_kcal_mol"))
    lines.append("%s leg (%s): %s" % (leg, name, state))
    if data is None:
        continue
    stage = data.get("stage")
    detail = [
        "stage %s%s; contexts %s"
        % (
            stage,
            "" if stage == "complete" else " (the run did not reach its end / 没有跑到底)",
            data.get("contexts", "not recorded"),
        )
    ]
    comparison = section(data, "comparison")
    if comparison:
        measured = section(section(comparison, "time_to_solution"), "measured")
        detail.append(
            "comparison: n_windows_used %s (n_windows %s), dynamics_speedup %s, "
            "time_to_solution.measured: speedup %s (off_s %s, on_s %s)"
            % (
                shown(comparison.get("n_windows_used"), "%d"),
                shown(data.get("n_windows"), "%d"),
                shown(comparison.get("dynamics_speedup")),
                shown(measured.get("speedup")),
                shown(measured.get("off_s"), "%.0f"),
                shown(measured.get("on_s"), "%.0f"),
            )
        )
        if comparison.get("void_reason"):
            detail.append("void_reason: %s" % str(comparison["void_reason"])[:200])
    else:
        detail.append("comparison: not in the JSON")
    detail.append(
        "dG +- its standard error, kcal/mol (dg_kcal_mol +- ddg_kcal_mol): "
        "OFF %s +- %s, ON %s +- %s"
        % tuple(
            shown(section(engines, arm).get(key))
            for arm in ("off", "on")
            for key in ("dg_kcal_mol", "ddg_kcal_mol")
        )
    )
    lines.extend("    " + text for text in detail + common_lines(data))

# 结合自由能的汇总：engines.<off|on>.ddg_bind_kcal_mol 是复合物那条腿的 dG 减去溶剂那条腿的 dG，
# ddg_bind_sigma 是两条腿的标准误差按平方和开方合成的 (kcal/mol)；experiment.ddg_bind_kcal_mol 是
# 两个配体实验结合自由能之差，来源写在 experiment.source 里。这些都是 demo3 算好写进文件的，这里
# 只是照抄。demo3 只在一种引擎的两条腿都完成时才写这个文件。
# The binding summary: engines.<off|on>.ddg_bind_kcal_mol is dG of the complex leg minus dG of the
# solvent leg and ddg_bind_sigma the standard errors of the two legs added in quadrature
# (kcal/mol); experiment.ddg_bind_kcal_mol is the difference of the experimental binding free
# energies of the two ligands, with its source in experiment.source. demo3 computed all of them and
# wrote them into the file; they are only copied here. demo3 writes this file only when both legs
# finished for an engine.
data, state = load(DEMO3_BINDING)
file_states[DEMO3_BINDING] = state
n_written += state == "written"
engines = section(data, "engines")
have_on = have_on and number(section(engines, "on").get("ddg_bind_kcal_mol"))
lines.append("binding summary (%s): %s" % (DEMO3_BINDING, state))
if data is not None:
    edge = section(data, "edge")
    experiment = section(data, "experiment")
    detail = [
        "edge: %s, %s -> %s"
        % (
            edge.get("target", "not recorded"),
            section(edge, "ligand_a").get("name", "not recorded"),
            section(edge, "ligand_b").get("name", "not recorded"),
        ),
        "ddG of binding +- its standard error, kcal/mol (ddg_bind_kcal_mol +- ddg_bind_sigma; "
        "complex minus solvent): OFF %s +- %s, ON %s +- %s"
        % tuple(
            shown(section(engines, arm).get(key))
            for arm in ("off", "on")
            for key in ("ddg_bind_kcal_mol", "ddg_bind_sigma")
        ),
        "experiment.ddg_bind_kcal_mol: %s (experiment.source: %s)"
        % (
            shown(experiment.get("ddg_bind_kcal_mol")),
            str(experiment.get("source", "not recorded"))[:120],
        ),
    ]
    comparison = section(data, "comparison")
    if comparison:
        detail.append(
            "comparison: on_minus_off_kcal_mol %s (on_minus_off_sigma %s), "
            "off_minus_experiment_kcal_mol %s, on_minus_experiment_kcal_mol %s"
            % (
                shown(comparison.get("on_minus_off_kcal_mol"), "%+.2f"),
                shown(comparison.get("on_minus_off_sigma"), "%.1f"),
                shown(comparison.get("off_minus_experiment_kcal_mol"), "%+.2f"),
                shown(comparison.get("on_minus_experiment_kcal_mol"), "%+.2f"),
            )
        )
        detail.append(
            "comparison: time_to_solution_speedup %s (wall_s_off %s, wall_s_on %s)"
            % (
                shown(comparison.get("time_to_solution_speedup")),
                shown(comparison.get("wall_s_off"), "%.0f"),
                shown(comparison.get("wall_s_on"), "%.0f"),
            )
        )
    else:
        detail.append("comparison: not in the JSON")
    lines.extend("    " + text for text in detail + common_lines(data))

# 旧的结果文件还在目录里时提一句：重画图那一步可能照旧把它画出来，读者应该知道那张图不是这次的。
# 它的内容不读；它的状态记进 file_states，是为了下面列图的时候能把它的图标出来。
# One line when the former result file is still in the directory: the redraw step may well draw it
# as before, and a reader should know that such a figure is not of this run. Its content is not
# read; its state goes into file_states so that the list of figures below can mark its figure.
legacy = os.path.join(out, DEMO3_LEGACY)
if os.path.exists(legacy):
    file_states[DEMO3_LEGACY] = "written" if fresh(legacy) else "from an earlier run"
    lines.append(
        "note: %s is in this directory (%s). No demo writes that file any more (it was the result "
        "of demo3 while it had one leg); it is not read / 目录里还有这个旧文件，现在没有 demo 再写它，"
        "这里不读它" % (DEMO3_LEGACY, file_states[DEMO3_LEGACY])
    )
state = "%d of %d written" % (n_written, len(DEMO3_LEGS) + 1)
rows.append(("demo3_fep_on_off.py", state, have_on, lines))

print("=" * 96)
print(
    "summary / 汇总%s"
    % ("   !! SIMULATED: not a cuPotential measurement / 模拟运行，不是实测 !!" if simulate else "")
)
print("output directory / 输出目录: %s" % os.path.abspath(out))
print("%-20s %-5s %-30s %s" % ("demo", "exit", "result file", "outcome / 结局"))
for (name, state, _on, lines), code in zip(rows, codes, strict=True):
    print("%-20s %-5d %-30s %s" % (name, code, state, outcome(code)))
    for line in lines:
        print("      " + line)

# 只列本次运行写出的图。重画那一步会把目录里所有认得的 JSON 都画一遍，所以一张"新"图也可能来自
# 以前的运行留下的 JSON：这种图单独标出来，免得被当成这次的结果。图和 JSON 按文件名的开头对应
# （demo2_md_on_off*.png 来自 demo2_md_on_off.json，demo3_fep_complex*.png 来自
# demo3_fep_complex.json）。开头对不上任何一个已知结果文件的图，照原样列出，不加标记。
# Only figures written by this run are listed. The redraw step draws every JSON it recognises in
# the directory, so a "new" figure can still come from a JSON an earlier run left behind: such a
# figure is marked, so that it is not taken for a result of this run. A figure belongs to the JSON
# its file name starts with (demo2_md_on_off*.png comes from demo2_md_on_off.json,
# demo3_fep_complex*.png from demo3_fep_complex.json). A figure whose name starts like none of the
# known result files is listed as it is, without a mark.
states = {name[: -len(".json")]: state for name, state in file_states.items()}
figures = []
for path in sorted(glob.glob(os.path.join(out, "demo*.png"))):
    if not fresh(path):
        continue
    name = os.path.basename(path)
    source = next((s for stem, s in states.items() if name.startswith(stem)), "written")
    figures.append(name if source == "written" else "%s (!! its JSON: %s)" % (name, source))
if figures:
    print("figures / 图: %s" % ", ".join(figures))
if plot_rc != 0:
    print(
        "figures / 图: the redraw step failed (plot_on_off.py exit status %d) / 重画图那一步失败了"
        % plot_rc
    )

# 墙上时间是本脚本自己量的（shell 的 SECONDS，整秒），不是从 JSON 里读的。每个 demo 从它的进程启动
# 量到进程结束，所以包括它做的一切，等待 GPU 空闲的时间也在内。它只对这一次的选项和当时的 GPU
# 成立；--quick 或 --simulate 的运行量到的不是默认设置的用时。
# The wall times are taken by this script itself (the shell's SECONDS, whole seconds), not read
# from a JSON. Each demo is timed from the start of its process to its end, i.e. over everything it
# does, any waiting for a quiet GPU included. They hold for the options of this run and for the GPU
# as it was; what a --quick or --simulate run takes is not the duration of the default settings.
labels = ("check_env.py", "demo1", "demo2", "demo3", "figures")
*steps, total = step_seconds
print(
    "wall time of each step, whole seconds, measured by run_all.sh (process start to exit, "
    "waiting for a quiet GPU included) / 每一步的墙上时间（整秒，本脚本量的，含等待 GPU 空闲）:"
)
print("      " + ", ".join("%s %d" % pair for pair in zip(labels, steps, strict=True)))
print("      since the script started / 脚本启动至今: %d s (%.1f min)" % (total, total / 60.0))
if simulate or quick:
    print(
        "      !! --simulate / --quick: this is not the duration of the default settings / "
        "这不是默认设置的用时"
    )
print("=" * 96)

# 三种情况分开报告，再定退出码：有 demo 崩溃，或者以 0 结束却没有本次运行的 ON 结果（和 demo 的
# 退出码约定矛盾）-> 1；没有这两种、但有 demo 以 3 结束 -> 3；三个都完成 -> 0。
# The three cases are reported separately and then decide the exit status: a demo crashed, or
# ended with 0 without an ON result of this run (which contradicts the exit-status convention of
# the demos) -> 1; neither of these but a demo that ended with 3 -> 3; all three complete -> 0.
named = [(name, on, code) for (name, _state, on, _lines), code in zip(rows, codes, strict=True)]
crashed = ", ".join(
    "%s (exit %d)" % (name, code) for name, _on, code in named if code not in (0, 3)
)
recorded = ", ".join(name for name, _on, code in named if code == 3)
no_on = ", ".join(name for name, on, code in named if code == 0 and not on)
if crashed:
    print("[中] 崩溃的 demo（退出码既不是 0 也不是 3）：%s。它们的结果文件可能不完整。" % crashed)
    print(
        "[EN] crashed demos (exit status neither 0 nor 3): %s. Their result files may be "
        "incomplete." % crashed
    )
if recorded:
    print(
        "[中] 跑完但记录了错误或拒绝的 demo（退出码 3）：%s。磁盘上的结果是最终的，原因在它们的 "
        "JSON 和输出里；不要因为这个退出码自动重跑。" % recorded
    )
    print(
        "[EN] demos that completed with a recorded error or refusal (exit status 3): %s. The "
        "results on disk are final and the reason is in their JSON and output; do not repeat the "
        "run automatically because of this status." % recorded
    )
if no_on:
    print(
        "[中] 以 0 结束、结果文件里却没有本次运行的 ON 结果的 demo：%s（缺的是哪个文件、哪个数，"
        "见上面的表）。这和退出码的约定矛盾，按失败处理。" % no_on
    )
    print(
        "[EN] demos that ended with 0 although their result files hold no complete ON result of "
        "this run: %s (the table above shows which file or number is missing). This contradicts "
        "the exit-status convention and counts as a failure." % no_on
    )
if crashed or no_on:
    sys.exit(1)
if recorded:
    sys.exit(3)
print("[中] 全部完成：三个 demo 的退出码都是 0，并且都有本次运行的 ON 结果。")
print("[EN] All done: the three demos exited with 0 and each has an ON result of this run.")
PYSUMMARY

# ---- 7. 交互式演示页面的提示 / a hint for the interactive demo page ----
# 本脚本不构建页面：构建要用 Node 的工具链，第一次还要联网装依赖，这些都不该夹在一次测量后面
# 自动发生。PATH 上有 node、并且本次运行至少写出了一个结果 JSON 时，只告诉用户那一条命令（一个
# 结果都没有时，构建出来的只会是合成样例的页面）。输出目录不是默认的 results/ 时，命令里带上
# --results，页面读的才是这次的结果。
# This script does not build the page: the build needs the Node toolchain and, the first time,
# network access to install its dependencies, none of which should happen automatically on the
# heels of a measurement. With node on PATH, and at least one result JSON written by this run, the
# user is told the one command (without any result the build would only produce the page of the
# synthetic sample). When the output directory is not the default results/ the command carries
# --results, so that the page reads the results of this run.
HAVE_RESULT=0
for name in demo1_simple_md.json demo2_md_on_off.json demo3_fep_complex.json demo3_fep_solvent.json demo3_fep_binding.json; do
    if [ -f "$OUT_DIR/$name" ] && [ "$(stat -c %Y "$OUT_DIR/$name")" -ge "$RUN_STARTED" ]; then
        HAVE_RESULT=1
    fi
done
if [ "$HAVE_RESULT" -eq 1 ] && command -v node >/dev/null 2>&1 && [ -f viz/on_off_dashboard/build.sh ]; then
    BUILD_CMD="bash viz/on_off_dashboard/build.sh"
    if [ "$OUT_DIR" != "$PWD/results" ]; then
        BUILD_CMD="$BUILD_CMD --results \"$OUT_DIR\""
    fi
    echo
    echo "[中] 交互式演示页面（本脚本不构建它）。一条命令就能构建，写出 viz/on_off_dashboard/bundle.html，双击即可打开："
    echo "[EN] The interactive demo page (not built by this script). One command builds it and writes viz/on_off_dashboard/bundle.html, which opens by double-click:"
    echo "         $BUILD_CMD"
    if [ "$SIMULATE" -eq 1 ] || [ "$QUICK" -eq 1 ]; then
        echo "!! [中] 这次运行不是测量（--simulate 或 --quick）：用它构建的页面上的数字也不是测量结果。"
        echo "!! [EN] This run was not a measurement (--simulate or --quick): the numbers on a page built from it are not measurements either."
    fi
fi
exit "$SUMMARY_RC"
