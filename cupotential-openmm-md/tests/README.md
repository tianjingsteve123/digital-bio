# tests/ —— 纯 CPU 的测试 / the CPU-only tests

这个目录里是项目自己的 pytest 测试。它们全部只用 CPU：不创建 CUDA Context，不需要 NVIDIA GPU，也不需要
cuPotential 插件（用到 OpenMM 的地方只用它的 Reference / CPU 平台）。输入要么是测试里现造的合成数据，
要么是 `data/` 里随项目提供的文件；不联网，也不拿 `results/` 里的测量结果当输入（唯一读它的是一个只做
比较的测试，见下面"运行"里"被跳过的测试"）。所以它们能证明的是"逻辑对不对"
（表达式、统计量、标记规则、汇总、图画得出来、自带数据没有被换掉），证明不了任何关于速度或插件数值的事——
那些由 `check_env.py` 的功能测试和三个 demo 在真实 GPU 上回答。测试里出现的 ns/day、秒、瓦、自由能都是
编造的数，不是测量结果。

This folder holds the project's own pytest tests. All of them are CPU only: no CUDA Context is created and
neither an NVIDIA GPU nor the cuPotential plugin is needed (where OpenMM is used at all it is its Reference /
CPU platforms). An input is either synthetic data built inside the test or a file that ships with the project
under `data/`; nothing is downloaded and no measurement in `results/` serves as an input (the one test that
reads it only compares, see "the one skipped test" under "How to run" below). What they can prove is that the
logic is right (the expression, the statistics, the flag rules, the aggregation, that the figures can be
drawn, that the vendored data is still the data it claims to be); they prove nothing about speed or about the
plugin's numerics. Those questions are answered on a real GPU by the functional test of `check_env.py` and by
the three demos. Every ns/day, second, watt or free energy that appears in a test is invented and no
measurement.

## 运行 / How to run

```bash
bash in_env.sh python -m pytest tests -q                         # 全部 / everything
bash in_env.sh python -m pytest tests/test_cupo_targets.py -q    # 一个文件 / one file
bash in_env.sh python -m pytest tests --collect-only -q          # 只列出测试，最后一行是总数 / list them; the last line is the count
bash in_env.sh python -m pytest tests -q -rs                     # 全部，并打印每个跳过的测试和原因 / everything, with every skipped test and its reason
```

- 成功的样子：一串 `.`，最后一行是 `N passed, 1 skipped in ...s`（刚解压出来、`results/` 里还没有任何结果
  文件的副本里）或 `N passed in ...s`（`results/` 里有了 demo 的结果文件之后，例如做完一次完整的测量）。
  任何 `F` 或 `E` 都是失败。
  Success looks like rows of `.` and a last line `N passed, 1 skipped in ...s` (in a copy that was just
  unpacked and has no result file in `results/` yet) or `N passed in ...s` (once `results/` holds a result
  file of a demo, after a full measurement for instance). Any `F` or `E` is a failure.
- **那一个被跳过的测试**是 `test_report_results.py` 里的
  `test_invented_numbers_stay_far_from_any_local_measurement`，`-rs` 打印的原因是
  `no local measurement to compare the invented numbers with`。它把测试文件里编造的数和**运行测试的那台机器上的
  测量结果**（`results/`，以及 `results_archive/` 的每个子目录）在同一个位置上逐个比较：测试文件进 git，测量值留在
  git 之外，所以编造的数不能"碰巧"和实测值差不多。机器上还没有测量结果时没有东西可比，它就跳过；`results_quick/`
  和 `results_simulated/` 不算测量结果。
  **The one skipped test** is `test_invented_numbers_stay_far_from_any_local_measurement` in
  `test_report_results.py`, and the reason `-rs` prints is
  `no local measurement to compare the invented numbers with`. It compares the invented numbers of the test
  file, place by place, with **the measurements of the machine it runs on** (`results/` and every folder under
  `results_archive/`): the test file is tracked by git and measured values are kept out of it, so an invented
  number must not "happen" to be about a measured one. On a machine without a measurement there is nothing to compare
  and the test is skipped; `results_quick/` and `results_simulated/` do not count as measurements.
- **`results/` 里有了结果文件之后**（做完一次完整的测量）这个测试不再跳过。这时它在你的机器上有可能失败，报
  `invented numbers within 20 % of a local measurement`：意思只是你测到的某个数碰巧落在测试文件里某个编造的
  数的 20 % 以内（例如显卡功耗相近）。这不是代码的问题，也不是你的测量的问题，其余的测试不受影响；想让
  整套测试不带着它跑，用下面这一条。其他情况下的 `skipped`：缺 RDKit 或缺某个数据文件时，对应的测试会跳过。
  **Once `results/` holds result files** (after a full measurement) the test is no longer skipped. On your
  machine it may then fail with
  `invented numbers within 20 % of a local measurement`: all this says is that one of your measured values
  happens to lie within 20 % of an invented number of the test file (a similar board power, for instance).
  It is no defect of the code and none of your measurement, and no other test is affected; to run the suite
  without it, use the command below. Any other `skipped` means that RDKit or one of the data files is
  missing.

  ```bash
  bash in_env.sh python -m pytest tests -q --deselect tests/test_report_results.py::test_invented_numbers_stay_far_from_any_local_measurement
  ```
- 用时：整套在开发用的笔记本上大约两分钟（纯 CPU）；大部分花在 `test_cupo_targets.py` 把九个自带体系各建
  一遍，以及 `test_demo3_legs.py` 让 OpenFE 在 CPU 上搭一次溶剂那一支。
  Duration: about two minutes for the whole suite on the development laptop (CPU only); most of it goes into
  building each of the nine vendored systems once (`test_cupo_targets.py`) and into letting OpenFE set up the
  solvent leg once on the CPU (`test_demo3_legs.py`).
- 不碰 GPU，但会占用 CPU：测量进行的时候不要跑测试（demo2 会把 CPU 被抢占时做的测量标记为
  `cpu_contention`）。
  The GPU is left alone but the CPU is loaded: do not run the tests next to a measurement (demo2 flags a
  measurement taken under CPU contention as `cpu_contention`).
- Cursor / VS Code：任务 `cuPotential: run tests`（默认的 test 任务），或运行配置
  `cuPotential: pytest tests (CPU only)`。
  Cursor / VS Code: the task `cuPotential: run tests` (the default test task), or the launch configuration
  `cuPotential: pytest tests (CPU only)`.
- `pytest.ini` 把收集范围限定在本目录，并把 `upstream/`、`results*/`、`viz/` 和其余没有测试的目录
  （`notes_measured/`、`plans/`、`docs/`、`scripts/`）挡在外面；它的开头说明了原因。
  `pytest.ini` limits collection to this folder and keeps `upstream/`, `results*/`, `viz/` and the other
  folders without tests (`notes_measured/`, `plans/`, `docs/`, `scripts/`) out; its header says why.

## 文件 / Files

每个文件的开头都写着它为什么存在、检查什么、不检查什么。
The header of every file states why it exists, what it checks and what it does not.

| 文件 / file | 测的是谁 / what it exercises | 它证明什么 / what it proves |
|---|---|---|
| `test_cupo_common.py` | `cupo_common.py` | 计时和判定的规则一条一条成立：百分位数、GPU 遥测的窗口规则和降频判定、安静检查及其等待预算、`disturbed_verdict` 的真值表、CPU 探针、JSON 里的非有限数、截获插件的 stderr、`time_md` 的步骤顺序（第一次使用、预热、试跑、校准块、计时块）。 / Every rule around the timing holds, one by one: the percentile, the window rule and the throttle verdict of the GPU telemetry, the quiet check with its wait budget, the truth table of `disturbed_verdict`, the CPU canary, non-finite numbers in the JSON, the capture of the plugin's stderr, and the sequence of `time_md` (first use, warm-up, probe, calibration block, timed blocks). |
| `test_cupo_targets.py` | `cupo_targets.py`, `data/` | 自带数据就是代码说的那份数据：每个文件的 SHA-256、九个体系的原子数、冻结的 TYK2 体系和清单一致、16 个配体及其实验值、这条边的原子映射；文件被换掉、内容被改动时会报错；`data/PROVENANCE.md` 和 `data/README.md` 列全了每个文件。 / The vendored data is the data the code says it is: the SHA-256 of every file, the atom counts of the nine systems, the frozen TYK2 system against its manifest, the 16 ligands with their experimental values, the atom map of the edge; a replaced or altered file raises; `data/PROVENANCE.md` and `data/README.md` list every file. |
| `test_demo1_stats.py` | `demo1_simple_md.py` | demo1 写进 JSON 的每个统计量名副其实（块标准误、各记录间隔速度的百分位数、两条路径之差是合并标准误的多少倍），帧文件按文字说明的编码能原样解回来（两种 schema、整分子、周期边界）。 / Every statistic demo1 writes is what its name says (the block standard error, the percentiles of the interval speeds, the difference between the arms in combined standard errors), and the frame file decodes back by the encoding as described in words (both schemas, whole molecules, the periodic boundary). |
| `test_demo2_aggregation.py` | `demo2_md_on_off.py` | 一个测到的数怎样变成结果文件里的数：合并各次重复、上下界的名字（min-max 或 p05-p95）、每个标记只在它的条件成立时出现、加速比及其包络的方向、ABBA 顺序、默认的体系列表、开头打印的用时估计、复现命令列全了每个选项、退出码。 / How a measured number becomes a number of the results file: pooling the repeats, the name of the bounds (min-max or p05-p95), every flag appearing exactly when its condition holds, the orientation of the speedup envelope, the ABBA order, the default list of systems, the duration estimate printed at the start, a reproducer that spells out every option, the exit status. |
| `test_demo3_comparison.py` | `demo3_fep_on_off.py` | FEP 的两路对比只用干净的成对窗口；盈亏平衡点的四种情况；只引用完整、不是 `--quick`、而且干净的 demo2 文件；续跑只接受同一次计算；退出码 0 和 3 的分界；看门狗。 / The FEP comparison uses clean pairs of windows only; the four cases of the break-even; a demo2 file is quoted only when it is complete, not `--quick` and clean; a resume accepts the very same calculation only; where exit status 0 ends and 3 begins; the watchdog. |
| `test_demo3_legs.py` | `demo3_fep_on_off.py`, `cupo_targets.py` | 两支和共享 Context 这一层：两支的文件名不会互相覆盖；一次性开销只记一次；失败后重建的 Context 单独记账；`ddG_bind = 复合物 − 溶剂`，误差按平方和合成；只有两支都有数时才写汇总；用真实数据文件搭出的两支都带着数据集的配体电荷；`run_leg` 在 ON 出错、窗口作废、中断后续跑时都走得通。 / The layer of the two legs and the shared Context: the files of the legs never overwrite each other; the one-off cost is recorded once; a rebuilt Context is booked apart; `ddG_bind = complex − solvent` with errors added in quadrature; the summary is written only when both legs have a number; both legs built from the real data files carry the ligand charges of the dataset; `run_leg` copes with an ON failure, a voided window and a resume after an abort. |
| `test_fused_expression.py` | `cupo_alchemy.py` | 在双精度的 Reference 平台上，融合后的一个表达式和 OpenFE 杂化体系原来的两个力在每个 lambda 状态、两种掩码写法下一致到 1e-10（能量、全体原子的力、配体原子的力）；故意清空一个 interaction group 时判据必须发现。 / On the double-precision Reference platform the one fused expression equals the two original forces of an OpenFE hybrid System to 1e-10 at every lambda state and for both forms of the mask (energy, forces on all atoms, forces on the ligand atoms); with one interaction group emptied on purpose the criterion has to notice. |
| `test_mbar_estimate.py` | `cupo_alchemy.py` | `mbar_estimate` 在有解析解的体系（一维谐振子）上给出正确的自由能差，误差在它自己报告的标准误之内；相关样本的误差更大；相邻窗口没有重叠时不给数。 / `mbar_estimate` returns the right free-energy difference on a system with an analytic solution (one-dimensional harmonic oscillators), within the standard error it reports itself; correlated samples give a larger error; without overlap between neighbouring windows it returns no number. |
| `test_plot_on_off.py` | `plot_on_off.py` | 四个作图函数在各种形状的数据上都画得出来并写出 PNG、SVG、CSV：正常的、旧格式的、只有 OFF 的、没跑完的、缺一支或缺汇总的、空的；标题由数据算出（被标记的结果会写明）；结构子图的叠合和周期边界处理是对的。 / The four figure functions draw and write PNG, SVG and CSV for data of every shape: regular, the older format, OFF only, interrupted, a leg or the summary missing, empty; the title is computed from the data (a flagged result is named as such); the superposition and the handling of the periodic boundary of the structural panels are right. |
| `test_report_results.py` | `report_results.py` | 文字报告只说文件里有的话：一个结果文件都没有时退出码是 3、什么都不写；有结果而目标不该写时退出码是 1、什么都不写——git 不忽略的位置（除非加 `--allow-unignored`）、结果文件的名字、已经存在而不是报告的文件；干净的和带标记的运行各有各的范围和个数，说明不算标记；demo1、demo2、demo3 的每张表和每个算出来的数（sigma、ddG、离实验值的距离、到拿到结果的时间、盈亏平衡点旁边的“外推”）；缺文件、缺块、`null`、NaN、被中断的 demo2、模拟运行都用文字写明而不抛异常；`--compare`、`--out`、`--also`、`--lang`、`--quiet` 各自起作用；只用标准库；`.gitignore` 里有报告会写到的位置；测试里编造的数和运行测试的那台机器上的测量结果逐个比较，落在 20 % 以内就算失败（没有测量结果的机器上这一项跳过，见上面"运行"）。 / The written report says only what the files hold: without a single result file the exit status is 3 and nothing is written; with results but a target that must not be written the exit status is 1 and nothing is written -- a place git does not ignore (unless `--allow-unignored` is given), the name of a result file, a file that exists and is not a report; clean and flagged runs each get their own range and count, and a note is not a flag; every table and every computed number of demo1, demo2 and demo3 (sigma, ddG, the distance from experiment, the time to solution, the word "extrapolated" next to a break-even); a missing file or block, `null`, NaN, an interrupted demo2 and a simulated run are said in words and none raises; `--compare`, `--out`, `--also`, `--lang` and `--quiet` each do their job; standard library only; `.gitignore` lists the places a report goes to; the invented numbers of the tests are compared with the measurements of the machine the test runs on, and one that lies within 20 % of a measurement fails (skipped on a machine without a measurement, see "How to run" above). |

## 不在这里的测试 / Tests that live elsewhere

- 演示页面的数据收集器有它自己的自测，只用标准库：
  The collector of the demo page has a self-test of its own that needs the standard library only:

  ```bash
  bash in_env.sh python viz/on_off_dashboard/scripts/test_collect_results.py
  ```

- 构建好的页面由无头浏览器检查（需要 Node.js 22 或更新，以及 Chrome、Chromium 或 Edge），见
  [`viz/on_off_dashboard/README.md`](../viz/on_off_dashboard/README.md) 的 "Checking the page"。
  The built page is checked in a headless browser (Node.js 22 or newer and a Chrome, Chromium or Edge), see
  "Checking the page" in [`viz/on_off_dashboard/README.md`](../viz/on_off_dashboard/README.md).
- 需要 GPU 的检查不是 pytest：`bash in_env.sh python check_env.py`（插件的功能测试），以及各 demo 自己的
  预检查和单点对比。
  The checks that need a GPU are not pytest: `bash in_env.sh python check_env.py` (the functional test of the
  plugin) and the pre-checks and single-point comparisons inside each demo.
