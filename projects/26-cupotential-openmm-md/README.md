# cuPotential + OpenMM：ON / OFF 对比（MD 与 FEP）<br>cuPotential + OpenMM: ON versus OFF, for MD and FEP

> **先读这一条 / Read this first**
>
> **[中]** 这个目录里**没有任何测量结果**：你自己建环境、自己跑、得到**你自己机器上的数字**。cuPotential 是
> 预发布软件，它的许可（NVIDIA Software License Agreement for cuPotential Runtime，第 2.12 条）规定：未经
> NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。**你的结果可以自己留着、在
> 自己的单位内部用；未经 NVIDIA 事先书面许可，不能发表、转发给第三方或贴到公开的地方。** 细节见[第 14 节](#licence)。
>
> **[EN]** This folder holds **no measurement at all**: you create the environment, you run it, and you get
> **the numbers of your own machine**. cuPotential is pre-release software, and its licence (NVIDIA Software
> License Agreement for cuPotential Runtime, section 2.12) says that its performance, benchmark, accuracy or
> functionality data must not be distributed or disclosed to third parties without NVIDIA's prior written
> permission. **Your results are yours to keep and to use inside your own organisation; without NVIDIA's prior
> written permission they are not yours to publish, to forward to third parties or to post in public.** Details
> are in [section 14](#licence).

## 目录 / Contents

| # | 中文 | English |
|---:|---|---|
| 1 | [这是什么，跑完能得到什么](#what) | [What this is, and what you get](#what) |
| 2 | [快速开始：从一台新机器到第一个结果](#quick-start) | [Quick start: from a fresh machine to a first result](#quick-start) |
| 3 | [运行要求，以及每一条怎么检查](#requirements) | [Requirements, and how to check each](#requirements) |
| 4 | [安装：一步一步](#install) | [Installation, step by step](#install) |
| 5 | [环境体检 `check_env.py`](#check) | [The environment check `check_env.py`](#check) |
| 6 | [运行三个 demo](#run) | [Running the three demos](#run) |
| 7 | [看结果：图、Workbench 页面和文字报告](#results) | [Looking at results: figures, the Workbench page and the written report](#results) |
| 8 | [在 Cursor / VS Code 里运行](#cursor) | [Running from Cursor or VS Code](#cursor) |
| 9 | [工作原理](#how) | [How it works](#how) |
| 10 | [输入数据](#inputs) | [The inputs](#inputs) |
| 11 | [测试](#tests) | [Tests](#tests) |
| 12 | [排错](#troubleshooting) | [Troubleshooting](#troubleshooting) |
| 13 | [验证过什么，没有验证什么](#verified) | [What was verified, and what was not](#verified) |
| 14 | [许可与分享](#licence) | [Licence and sharing](#licence) |
| 15 | [把项目交给别人](#handover) | [Handing the project over](#handover) |
| 16 | [文件地图](#map) | [A map of every file and folder](#map) |
| 17 | [常见问题，以及向谁反馈](#faq) | [FAQ, and where to report problems](#faq) |

本文的写法：每一节先中文、后英文；命令只写一遍，两种语言共用。命令都假定你在项目目录里（`README.md`
所在的目录），在 Linux 或 WSL 的 bash 里。

How this document is written: every section comes in Chinese first and in English second; commands appear
once and serve both. Every command assumes that you are in the project folder (the one that holds this
`README.md`), in bash on Linux or inside WSL.

---

<a id="what"></a>

## 1. 这是什么，跑完能得到什么 / What this is, and what you get

**[中]**

1. 这是对 **NVIDIA cuPotential 的 OpenMM 插件 v0.3.5**（PyPI 上的 `nv-openmm-plugin` 0.3.5）的一次复现：
   它到底快不快、算得对不对，由你在自己的 GPU 上量。
2. 方法只有一个：**同一个体系、同一个起点、同样的设置，跑两遍**。**OFF** 是原版 OpenMM 8.4；**ON** 把
   非键力、积分器、恒压器换成插件的。然后比较。
3. 三个 demo，全部在真实的 NVIDIA GPU 上运行：
   - `demo1_simple_md.py`：水里的 TYK2 激酶（48,940 个原子），每条路径 200 ps 的 NPT 轨迹——"换了插件，
     模拟的还是不是同一个物理？"
   - `demo2_md_on_off.py`：MD 速度基准。JACS / FEP+ 基准集的八个蛋白加三个参照体系，NPT，ON 和 OFF 按
     平衡的顺序重复测量，每个结果都带着判定（干净，或被标记及原因），并和一个收敛的参考比精度。
   - `demo3_fep_on_off.py`：TYK2 上一条蛋白-配体相对结合自由能的边（配体 ejm_31 → ejm_42），复合物和溶剂
     两支，各跑 OFF 和 ON，每支 11 个 lambda 窗口，用 MBAR 估计，再和实验值比较。
4. 周边的工具：建环境（`setup_env.sh`）、体检（`check_env.py`）、一条命令全跑（`run_all.sh`）、静态图
   （`plot_on_off.py`）、文字报告（`report_results.py`）、交互页面（`viz/on_off_dashboard/`）、纯 CPU 的
   测试（`tests/`）。
5. 输入数据都随项目提供（`data/`），不需要下载任何体系；不需要 CUDA Toolkit、编译器、Docker 或任何账号。

**跑完你会得到：**

- **三组结果文件**，在 `results/` 里：每个 demo 的 JSON（全部数字、运行环境、能原样重跑的命令）和 CSV；
  demo3 还有约化势的 `.npy`。
- **静态图**：每个结果一张 PNG（另有同名的 SVG 和 CSV 表格视图）。一次运行只写出**浅色主题**的那一套；
  深色主题的要另外画一遍：`plot_on_off.py <结果目录> --theme dark`（[7.1](#results)）。
- **交互页面 "cuPotential Workbench"**：一个自包含的 `viz/on_off_dashboard/bundle.html`，双击即可在浏览器
  里打开，不需要服务器，也不需要网络。三个模式：工作台（三栏的分子工作区）、演示（七幕讲解）、报告
  （九节的基准报告）。页面要你自己构建一次（[7.2](#results)）。
- **一份文字报告**：`run_all.sh` 最后用 `report_results.py` 把结果文件写成一份从头读到尾的 Markdown
  （`results/REPORT.md`，中英双语），并在项目根目录留一份一模一样的 `RESULTS.local.md`（[7.3](#results)）。

**[EN]**

1. This is a reproduction of **the OpenMM plugin of NVIDIA cuPotential, v0.3.5** (`nv-openmm-plugin` 0.3.5 on
   PyPI): whether it is fast and whether it is right is measured by you, on your own GPU.
2. There is one method: **the same system, the same start and the same settings are run twice**. **OFF** is
   stock OpenMM 8.4; **ON** swaps in the plugin's nonbonded force, integrator and barostat. Then the two are
   compared.
3. Three demos, all on a real NVIDIA GPU:
   - `demo1_simple_md.py`: the TYK2 kinase in water (48,940 atoms), a 200 ps NPT trajectory per arm: "with
     the plugin swapped in, is it still the same physics?"
   - `demo2_md_on_off.py`: the MD throughput benchmark. The eight proteins of the JACS / FEP+ benchmark set
     plus three reference systems, NPT, ON and OFF measured repeatedly in a balanced order, every result with
     a verdict (clean, or flagged together with the reasons), and the accuracy against a converged reference.
   - `demo3_fep_on_off.py`: one protein-ligand relative binding free energy edge of TYK2 (ligand ejm_31 →
     ejm_42), the complex leg and the solvent leg, each with OFF and with ON, 11 lambda windows per leg,
     estimated with MBAR and compared with experiment.
4. The tools around them: the environment set-up (`setup_env.sh`), the environment check (`check_env.py`),
   everything in one command (`run_all.sh`), static figures (`plot_on_off.py`), a written report
   (`report_results.py`), the interactive page (`viz/on_off_dashboard/`) and CPU-only tests (`tests/`).
5. Every input ships with the project (`data/`); no system has to be downloaded. No CUDA Toolkit, no
   compiler, no Docker and no account are needed.

**After running it you have:**

- **Three result sets** under `results/`: for every demo a JSON (every number, the environment, and the
  command that repeats the run as it was) and CSV files; demo3 adds the reduced potentials as `.npy`.
- **Static figures**: one PNG per result (with an SVG and a CSV table view of the same name). A run writes
  the **light-theme** set only; the dark set takes one more pass: `plot_on_off.py <results directory>
  --theme dark` ([7.1](#results)).
- **The interactive page "cuPotential Workbench"**: one self-contained `viz/on_off_dashboard/bundle.html` that
  opens by double-click in a browser, without a server and without a network. Three modes: Workbench (a
  three-pane molecular workspace), Story (seven presenter scenes) and Report (a benchmark report in nine
  sections). You build the page once yourself ([7.2](#results)).
- **A written report**: at its end `run_all.sh` has `report_results.py` write the result files up as one
  Markdown document to be read from top to bottom (`results/REPORT.md`, bilingual), with an identical copy,
  `RESULTS.local.md`, in the project root ([7.3](#results)).

**页面长什么样（合成样例，数字都是编造的）/ What the page looks like (the synthetic sample: every number is invented)**

![cuPotential Workbench，合成样例：在工作台里选中一个基准蛋白，图里的数字都是编造的 / cuPotential Workbench, synthetic sample: a benchmark protein selected in the Workbench; every number shown is invented](docs/img/workbench_sample_system.png)

![cuPotential Workbench，合成样例：FEP 的那条边，配体在结合口袋里，图里的数字都是编造的 / cuPotential Workbench, synthetic sample: the FEP edge with the ligand in the binding site; every number shown is invented](docs/img/workbench_sample_fep_edge.png)

**[中]** 这两张图拍的是用**合成样例**构建的页面，不是任何一次测量：上面一张是在工作台里选中一个基准蛋白
（三维结构和它的结果卡片），下面一张是 FEP 的那条边（配体在结合口袋里）。**图里的每一个数字都是编造的**，
页面上的横幅也写明它显示的是样例数据。想自己打开这个页面：按[快速开始](#quick-start)的第 6 步用合成样例
构建一次（只需要 Node.js，不需要 GPU，也不需要先跑任何 demo）。用你自己的结果构建之后，横幅消失，数字
换成你测到的。本文不带任何用真实结果拍的图。

**[EN]** The two pictures show the page built from the **synthetic sample**, not any measurement: the upper
one has a benchmark protein selected in the Workbench (the 3D structure with its result card), the lower one
the FEP edge (the ligand in the binding site). **Every number in them is invented**, and the banner on the
page says that it shows sample data. To open that page yourself, build it once from the synthetic sample
as step 6 of the [quick start](#quick-start) does (Node.js is all it needs: no GPU, and no demo has to run
first). Built from your own results, the banner is gone and the numbers are the ones you measured. This
document carries no picture taken from real results.

---

<a id="quick-start"></a>

## 2. 快速开始 / Quick start

**[中]** 下面是从一台新机器到"第一个结果 + 打开页面"的最短路径。命令可以一条一条粘贴；每条命令后面写着
**成功是什么样子**（写的是该出现的行，不是数字——数字是你的机器量出来的）。哪一步的输出不一样，就到
[第 12 节](#troubleshooting)按症状查。两条路径：**(a) Windows 11 + WSL2**，**(b) 原生 Linux**。

**[EN]** This is the shortest path from a fresh machine to a first result and an open page. The commands can
be pasted one by one; after each of them you find **what success looks like** (the lines to expect, not
numbers: the numbers are what your machine measures). When a step prints something else, look the symptom up
in [section 12](#troubleshooting). Two paths: **(a) Windows 11 + WSL2** and **(b) native Linux**.

### 2a. Windows 11 + WSL2

**第 0 步：在 Windows 的 PowerShell 里看驱动和 WSL / Step 0: driver and WSL, in Windows PowerShell**

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
wsl -l -v
```

- **[中]** 第一条打印一行：GPU 名字、驱动版本、显存。**驱动版本的第一段必须是 615 或更大**（例如
  `6xx.yy`）。WSL2 里用的就是 Windows 这一侧的驱动，所以驱动旧了要升级的是 Windows 的 NVIDIA 驱动
  （<https://www.nvidia.com/Download/index.aspx>），升级后在 PowerShell 里执行 `wsl --shutdown`，再重新进
  WSL。第二条列出 WSL 的发行版：需要一个 `VERSION` 为 `2` 的 Ubuntu 24.04（名字通常是 `Ubuntu-24.04` 或
  `Ubuntu`）。一个都没有时执行 `wsl --install -d Ubuntu-24.04`，按提示重启并设置用户名和密码。装了不止
  一个发行版时注意：名字前面带 `*` 的是默认发行版，不带参数的 `wsl` 进入的就是它，而它不一定是 24.04。
- **[EN]** The first command prints one line: the name of the GPU, the driver version and its memory. **The
  first part of the driver version has to be 615 or higher** (`6xx.yy`, for instance). WSL2 runs on this
  Windows driver, so when it is too old it is the Windows NVIDIA driver that has to be updated
  (<https://www.nvidia.com/Download/index.aspx>); afterwards run `wsl --shutdown` in PowerShell and enter WSL
  again. The second command lists the WSL distributions: you need an Ubuntu 24.04 whose `VERSION` is `2` (it
  is usually called `Ubuntu-24.04` or `Ubuntu`). With none at all, run `wsl --install -d Ubuntu-24.04`,
  reboot when asked and choose a user name and a password. Mind this when more than one distribution is
  installed: the one marked with `*` is the default, a bare `wsl` enters that one, and it need not be the
  24.04.

**第 1 步：把项目放好，在 WSL 里进入它 / Step 1: put the project in place and enter it inside WSL**

打开 WSL 的终端：开始菜单里的 "Ubuntu"，或者在 PowerShell 里执行 `wsl`（进入默认发行版）或
`wsl -d <发行版名>`（进入指定的那个，例如 `wsl -d Ubuntu-24.04`）。先确认进的是 24.04，再把收到的压缩包
解开，进入解出来的目录。下面的例子把它放在 `C:\work` 下，也就是 WSL 里的 `/mnt/c/work`；`<...>` 换成你
自己的路径和文件名。

Open a WSL terminal: "Ubuntu" in the start menu, or in PowerShell `wsl` (the default distribution) or
`wsl -d <distribution>` (a specific one, `wsl -d Ubuntu-24.04` for instance). Make sure that it is the 24.04,
then unpack the archive you received and change into the folder it contains. The example puts it under
`C:\work`, which is `/mnt/c/work` inside WSL; replace `<...>` by your own path and file name.

**[中] 从 git 仓库拿到本项目的读者**没有压缩包可解：`git clone <仓库地址>`，进入仓库里的本项目目录
（`projects/26-cupotential-openmm-md`），从下面的 `ls` 一步接着做，之后的步骤完全相同。

**[EN] If you got this project from a git repository** there is no archive to unpack:
`git clone <repository URL>`, change into this project's folder inside it
(`projects/26-cupotential-openmm-md`) and carry on from the `ls` step below; everything after that is
the same.

```bash
lsb_release -ds
mkdir -p /mnt/c/work && cd /mnt/c/work
tar -xzf "<下载目录 / download folder>/26-cupotential-openmm-md-handover-<日期 / date>.tar.gz"
cd 26-cupotential-openmm-md
ls
```

- **[中]** `lsb_release -ds` 应该打印 `Ubuntu 24.04...`。打印的是别的版本（例如 `Ubuntu 22.04...`）：你进
  的不是 24.04，`exit` 退出，用 `wsl -d Ubuntu-24.04` 重新进入（22.04 的 glibc 太旧，插件装不上；
  `setup_env.sh` 也会在一开始就停下并说明）。**下载目录在 WSL 里怎么写**：Windows 的盘符 `C:\` 在 WSL
  里是 `/mnt/c/`，所以 Windows "下载"文件夹里的文件是
  `/mnt/c/Users/<你的 Windows 用户名>/Downloads/26-cupotential-openmm-md-handover-<日期>.tar.gz`。`ls`
  应该列出 `README.md`、`setup_env.sh`、`in_env.sh`、`run_all.sh`、`check_env.py`、三个 `demo*.py`、
  `data`、`tests`、`viz` 等。收到的是 `.zip` 时：在资源管理器里右键"全部解压缩"到 `C:\work`，再
  `cd /mnt/c/work/26-cupotential-openmm-md`。路径请保持简短、不带空格。
- **[EN]** `lsb_release -ds` should print `Ubuntu 24.04...`. If it prints another version
  (`Ubuntu 22.04...`, for instance) you are not in the 24.04: leave with `exit` and enter again with
  `wsl -d Ubuntu-24.04` (the glibc of 22.04 is too old for the plugin; `setup_env.sh` would stop right at
  its start and say so). **What the download folder is called inside WSL**: the Windows drive `C:\` is
  `/mnt/c/` inside WSL, so a file in the Windows "Downloads" folder is
  `/mnt/c/Users/<your Windows user name>/Downloads/26-cupotential-openmm-md-handover-<date>.tar.gz`. `ls`
  should list `README.md`, `setup_env.sh`, `in_env.sh`, `run_all.sh`, `check_env.py`, the three `demo*.py`,
  `data`, `tests`, `viz` and more. If you received a `.zip`: right-click it in the Windows Explorer,
  "Extract All" to `C:\work`, then `cd /mnt/c/work/26-cupotential-openmm-md`. Keep the path short and free
  of blanks.

**第 2 步：在 WSL 里确认看得到 GPU / Step 2: make sure WSL sees the GPU**

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
```

- **[中]** 和第 0 步一样的一行。报 `command not found` 或出错：见[第 12 节](#troubleshooting)。
- **[EN]** The same line as in step 0. `command not found` or an error: see
  [section 12](#troubleshooting).

**第 3 步：建环境（只做一次）/ Step 3: create the environment (once)**

```bash
bash setup_env.sh
```

- **[中]** 它下载约 4 GB 的 conda 包和约 0.9 GB 的 wheel，建出约 11 GB 的 conda 环境 `cupotential`；用时取决
  于网络，通常是十几分钟到几十分钟。机器上没有 conda 也没关系：它会自己取一个 `micromamba`。成功的样子，
  依次出现：
  - 一行 GPU 信息；`conda tool: ...`；
  - `==> create .../envs/cupotential  (python 3.12, openmm 8.4.0, CUDA 13.4, openfe; about 4 GB of downloads)`；
  - `==> pip install nv-openmm-plugin==0.3.5  (inside the environment; about 600 MB)`，随后 `OpenMM 8.4 (ok)`；
  - `==> bash in_env.sh python check_env.py`，接着是体检的输出，它的最后几行是
    `PASS <n>   WARN 0   FAIL 0   NOTE <n>` 和三行 `READY / 可以运行`；
  - 接近结尾有一行 `[EN] Done. Three equivalent ways to run from here on:`，后面跟着那三种方式（十来行）。

  中间夹着的这两行是预期的，可以忽略：micromamba 的
  `warning  libmamba Security Warning: This transaction includes executing package scripts ...`，和 pip 的
  `WARNING: openmm 8.4.0 does not provide the extra 'cuda13'`。一开始就停下、打印
  `glibc <版本> is older than 2.38 ... Nothing was installed.`：你不在 Ubuntu 24.04 里（回到第 1 步）。
- **[EN]** It downloads about 4 GB of conda packages and about 0.9 GB of wheels and creates the conda
  environment `cupotential` of about 11 GB; how long that takes depends on the network, typically between ten
  minutes and a few tens of minutes. A machine without conda is fine: the script fetches a `micromamba` for
  itself. Success shows, in this order:
  - one line about the GPU; `conda tool: ...`;
  - `==> create .../envs/cupotential  (python 3.12, openmm 8.4.0, CUDA 13.4, openfe; about 4 GB of downloads)`;
  - `==> pip install nv-openmm-plugin==0.3.5  (inside the environment; about 600 MB)`, then `OpenMM 8.4 (ok)`;
  - `==> bash in_env.sh python check_env.py`, followed by the output of the check, whose last lines are
    `PASS <n>   WARN 0   FAIL 0   NOTE <n>` and three lines `READY / 可以运行`;
  - near the end a line `[EN] Done. Three equivalent ways to run from here on:`, followed by those three
    ways (a dozen lines).

  Two lines in between are expected and can be ignored: micromamba's
  `warning  libmamba Security Warning: This transaction includes executing package scripts ...` and pip's
  `WARNING: openmm 8.4.0 does not provide the extra 'cuda13'`. A stop right at the start with
  `glibc <version> is older than 2.38 ... Nothing was installed.` means that you are not inside Ubuntu 24.04
  (back to step 1).

**第 4 步：体检 / Step 4: the environment check**

```bash
bash in_env.sh python check_env.py
```

- **[中]** 每项检查两行（中文一行、英文一行），第一行以 `[PASS]`、`[WARN]`、`[FAIL]` 或 `[NOTE]` 开头。成功的
  样子：倒数第四行是
  `PASS <n>   WARN 0   FAIL 0   NOTE <n>`，最后三行是三个 demo 各一行 `READY / 可以运行`。只要有 `[FAIL]`
  就先解决它（[第 5 节](#check)逐项解释）。`[NOTE]` 不是问题。另外有几行不以状态开头，也是预期的：以
  `[nv-plugin cupo] convolution` 开头的行（插件自己打印的，[第 5 节](#check)说明它们是什么）和一行
  `Warning on use of the timeseries module: ...`（pymbar 打印的）；都不是错误。
- **[EN]** Two lines per check (one Chinese, one English), the first starting with `[PASS]`, `[WARN]`,
  `[FAIL]` or `[NOTE]`. Success: the fourth line from the end is `PASS <n>   WARN 0   FAIL 0   NOTE <n>`, and
  the last three lines are one `READY / 可以运行` per demo. Fix any `[FAIL]` first ([section 5](#check)
  explains every line). A `[NOTE]` is not a problem. A few more lines do not start with a status and are
  expected as well: lines starting with `[nv-plugin cupo] convolution` (printed by the plugin itself;
  [section 5](#check) says what they are) and one line `Warning on use of the timeseries module: ...`
  (printed by pymbar); none of them is an error.

**第 5 步：第一眼——把整条流程极短地走一遍 / Step 5: a first look -- the whole pipeline, very short**

```bash
bash in_env.sh bash run_all.sh --quick
```

- **[中]** 用时由三个 demo 最短的设置决定（demo1 每条路径 4 ps；demo2 两个小体系；demo3 5 个窗口、每个窗口
  采样 4 ps）；在你的 GPU 上是多久，由你自己的运行来说：结尾的状态表列出每一步在你的机器上实际用了多久。它依次
  运行体检、三个 demo、重画图、写文字报告，全部写到 `results_quick/`（报告是 `results_quick/REPORT.md`）。
  **`--quick` 得到的数字不是测量结果**（预热和采样都短到没有统计意义），它只证明整条流程在你的机器上
  走得通。成功的样子：状态表之前有一行 `[EN] report written to <...>/results_quick/REPORT.md` 和几行小结；
  接近结尾有一张 `summary / 汇总` 表，三个 demo 的 `outcome` 都是 `complete / 完成`，随后一行
  `[EN] All done: the three demos exited with 0 and each has an ON result of this run.`。PATH 上有 `node`
  时后面还有几行：构建页面的那一条命令，以及（因为是 `--quick`）一句以 `!!` 开头的提醒——这次运行不是
  测量，用它构建的页面上的数字也不是测量结果。demo3 运行期间成串的
  `Failed to reach a solution to within tolerance with hybr: trying next method` 是 pymbar 的提示，不是错误
  （[6.1](#conventions) 的"可以忽略的输出"）。
- **[EN]** Duration: set by the shortest settings of the three demos (4 ps per arm in demo1; two small
  systems in demo2; 5 windows sampled for 4 ps each in demo3); how long that is on your GPU is for your own
  run to say: the status table at the end
  lists how long every step took on your machine. It runs the check, the three demos, the redraw of the
  figures and the written report in turn, and everything goes to `results_quick/` (the report is
  `results_quick/REPORT.md`). **The numbers of `--quick` are not measurements** (warm-up and sampling are far
  too short to mean anything); all it proves is that the whole pipeline works on your machine. Success:
  ahead of the status table a line `[EN] report written to <...>/results_quick/REPORT.md` with a few summary
  lines; then a table `summary / 汇总` near the end in which the `outcome` of all three demos is
  `complete / 完成`, followed by the line
  `[EN] All done: the three demos exited with 0 and each has an ON result of this run.` With `node` on PATH
  a few more lines follow: the one command that builds the page and (this being `--quick`) a reminder
  starting with `!!` that this run was not a measurement, so the numbers on a page built from it are not
  measurements either. The long runs of
  `Failed to reach a solution to within tolerance with hybr: trying next method` while demo3 is running
  come from pymbar and are no error ("Lines you can ignore" in [6.1](#conventions)).

**第 6 步：打开页面（先用合成样例）/ Step 6: open the page (from the synthetic sample first)**

```bash
node --version
bash viz/on_off_dashboard/build.sh --sample
```

- **[中]** 页面的构建需要 Node.js（建议 22 或更新；没有 `node` 时见[第 3 节](#requirements)）。**第一次
  构建**会联网安装约 480 个 npm 包：项目在 `/mnt/c` 下时需要 5 到 15 分钟（往 Windows 文件系统上写几万个
  小文件很慢）；之后每次两到三分钟。这期间的输出里：
  - 在代理后面，成百行 `WARN GET https://registry.npmjs.org/... error (ECONNRESET). Will retry in 10 seconds.`
    是正常的——它在重试；
  - 用 Node 20 时的 `[WARN] Unsupported engine for molstar@...: wanted: {"node":">=22.0.0"}`，以及项目在
    `/mnt/c` 下时的 `[WARN] The store at ... is not used because packages cannot be hard linked from it ...`
    可以忽略，构建照样完成；
  - **以 `[build] ERROR: the dependencies could not be installed ...` 结束（退出码 1）：把同一条命令再运行
    一次。** 第一次安装被网络打断是常见的，第二次会接着装完（细节见[第 12 节](#troubleshooting)）。

  成功的样子：最后几行里有
  `[build] done: <...>/viz/on_off_dashboard/bundle.html  (<n> KiB, data source: sample)`。然后在 Windows 的
  资源管理器里找到 `C:\work\26-cupotential-openmm-md\viz\on_off_dashboard\bundle.html`，双击它。页面顶部有
  一条黄色横幅，写着这是样例数据——这正是预期的。
- **[EN]** Building the page needs Node.js (22 or newer is recommended; without a `node` see
  [section 3](#requirements)). **The first build** installs about 480 npm packages from the network: with
  the project under `/mnt/c` that takes 5 to 15 minutes (writing tens of thousands of small files to the
  Windows file system is slow); every later build takes two to three minutes. In the output meanwhile:
  - behind a proxy, hundreds of lines
    `WARN GET https://registry.npmjs.org/... error (ECONNRESET). Will retry in 10 seconds.` are normal: it
    is retrying;
  - `[WARN] Unsupported engine for molstar@...: wanted: {"node":">=22.0.0"}` (with Node 20) and
    `[WARN] The store at ... is not used because packages cannot be hard linked from it ...` (with the
    project under `/mnt/c`) can be ignored; the build completes all the same;
  - **an end with `[build] ERROR: the dependencies could not be installed ...` (exit status 1): run the same
    command again.** A first install cut short by the network is common, and the second run completes it
    ([section 12](#troubleshooting) has the details).

  Success: among the last lines there is
  `[build] done: <...>/viz/on_off_dashboard/bundle.html  (<n> KiB, data source: sample)`. Then find
  `C:\work\26-cupotential-openmm-md\viz\on_off_dashboard\bundle.html` in the Windows Explorer and
  double-click it. The page carries a yellow banner saying that this is sample data, which is exactly what is
  expected.

**第 7 步：真正的测量，然后用你自己的结果构建页面 / Step 7: the real measurement, then the page from your own results**

```bash
bash in_env.sh bash run_all.sh
bash viz/on_off_dashboard/build.sh
```

- **[中]** 第一条是完整的测量：体检 + 三个 demo（默认设置）+ 重画图 + 文字报告，结果写到 `results/`。它是
  一个**无人值守的任务**：用时由默认设置的模拟长度和测量次数决定（[第 6 节](#run)每个 demo 的"用时"一项），
  在你的 GPU 上是多久，由你自己的运行来说（demo2 开始时会打印它按选项算出的用时下限；结尾的状态表列出每
  一步在你的机器上实际用了多久）。运行期间**不要用这块 GPU 做别的事**，最好也别在这台机器上跑别的重活
  （原因见 [6.6](#quiet)）。成功的样子和第 5 步相同，只是输出目录是 `results/`，报告写了两份：
  `results/REPORT.md`，和项目根目录里一模一样的 `RESULTS.local.md`——想从头到尾读一遍结果，打开它。退出码
  `3` 不是崩溃，含义见 [6.1](#conventions)。第二条用 `results/` 里你自己的结果重新构建页面（两到三分钟；
  `[build] done: ...` 那一行的结尾是 `data source: measured`）：这一次没有黄色横幅，页脚写着数据的来历和
  许可的提醒。**从这一刻起，`results/`、`RESULTS.local.md` 和 `bundle.html` 里就是受许可约束的数据了**
  （[第 14 节](#licence)）。
- **[EN]** The first command is the full measurement: the check, the three demos with their default
  settings, the redraw and the written report, written to `results/`. It is an **unattended job**: its
  duration is set by the simulated lengths and the number of measurements of the default settings (the
  "Duration" item of each demo in [section 6](#run)), and how long that is on your GPU is for your own run
  to say (demo2 prints, when it starts, a lower bound of its own duration computed from the options, and the
  status table at the end lists how long every step really took on your machine). While it runs, **do not
  use this GPU for anything else**, and preferably run nothing heavy on the machine at all ([6.6](#quiet)
  says why). Success looks as in step 5, with `results/` as the output directory and the report written
  twice: `results/REPORT.md` and an identical `RESULTS.local.md` in the project root, which is the file to
  open for reading the results from top to bottom. An exit status of `3` is not a crash;
  [6.1](#conventions) explains it. The second command builds the page again from your own results in
  `results/` (two to three minutes; the `[build] done: ...` line ends in `data source: measured`): this time
  there is no yellow banner, and the footer states where the data comes from and repeats the licence note.
  **From this moment on `results/`, `RESULTS.local.md` and `bundle.html` hold data the licence restricts**
  ([section 14](#licence)).

### 2b. 原生 Linux / Native Linux

**[中]** 和 2a 的第 1 到第 7 步完全相同，只有三点不同：(1) 没有第 0 步，驱动就是这台 Linux 机器自己的
NVIDIA 驱动，同样要求 R615 或更新；(2) 路径是普通的 Linux 路径，例如 `~/work`；(3) 页面用这台机器上的
浏览器打开（在文件管理器里双击 `viz/on_off_dashboard/bundle.html`，或把它拖进浏览器窗口）。发行版需要 glibc 2.38 或
更新（Ubuntu 24.04 满足；Ubuntu 22.04 的 glibc 是 2.35，不满足）。**原生 Linux 这条路径在开发机上没有跑过**
（开发机是 Windows 11 + WSL2），见[第 13 节](#verified)。

**[EN]** Exactly steps 1 to 7 of 2a, with three differences: (1) there is no step 0, the driver is the NVIDIA
driver of the Linux machine itself, and it has to be R615 or newer just the same; (2) the paths are ordinary
Linux paths such as `~/work`; (3) the page is opened in the browser of that machine
(double-click `viz/on_off_dashboard/bundle.html` in the file manager, or drag it into a browser window). The distribution needs
glibc 2.38 or newer (Ubuntu 24.04 qualifies; Ubuntu 22.04 has glibc 2.35 and does not). **The native Linux
path was not run on the development machine** (which is Windows 11 + WSL2); see [section 13](#verified).

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
ldd --version | head -n 1
mkdir -p ~/work && cd ~/work
tar -xzf "<下载目录 / download folder>/26-cupotential-openmm-md-handover-<日期 / date>.tar.gz"
cd 26-cupotential-openmm-md
bash setup_env.sh
bash in_env.sh python check_env.py
bash in_env.sh bash run_all.sh --quick
bash viz/on_off_dashboard/build.sh --sample
bash in_env.sh bash run_all.sh
bash viz/on_off_dashboard/build.sh
```

---

<a id="requirements"></a>

## 3. 运行要求，以及每一条怎么检查 / Requirements, and how to check each

**[中]** 下表每一行是一条要求、检查它的命令、以及不满足时怎么办。命令都在 Linux / WSL 的 bash 里执行
（标了 PowerShell 的除外）。`setup_env.sh` 的第 0 步和 `check_env.py` 也会替你检查其中的大部分。

**[EN]** Every row of the table is one requirement, the command that checks it and what to do when it is not
met. The commands run in bash on Linux / inside WSL (except where PowerShell is named). Step 0 of
`setup_env.sh` and `check_env.py` check most of them for you as well.

| 要求 / requirement | 检查 / check | 不满足时 / when it fails |
|---|---|---|
| **NVIDIA GPU**，架构在插件支持的列表里：SM 75、80、86、89、90、100、103 或 120（NVIDIA 安装页 <https://docs.nvidia.com/cuda/cupotential/install> 的说法）。开发机是 RTX 5000 Ada 笔记本 GPU（SM 89，16 GB）；别的 GPU 没有试过。 / **An NVIDIA GPU** whose architecture is on the plugin's list: SM 75, 80, 86, 89, 90, 100, 103 or 120 (according to NVIDIA's install page <https://docs.nvidia.com/cuda/cupotential/install>). The development machine has an RTX 5000 Ada laptop GPU (SM 89, 16 GB); no other GPU was tried. | `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader`（`compute_cap` 的 `8.9` 就是 SM 89 / a `compute_cap` of `8.9` is SM 89） | 不在列表里的 GPU 不受插件支持，本项目帮不上忙。显存小于 16 GB 的卡能不能跑完默认的体系（最大的是 10 万原子）没有验证过；可以先用 `--systems` 只测小体系。 / A GPU that is not on the list is not supported by the plugin, and this project cannot change that. Whether a card with less than 16 GB completes the default systems (the largest has 100 thousand atoms) was not verified; start with small systems through `--systems`. |
| **NVIDIA 驱动 R615 或更新**（版本号的第一段 ≥ 615）：插件用的 CUDA 13.4 运行库需要它。**WSL2 下算数的是 Windows 一侧的驱动。** / **NVIDIA driver R615 or newer** (the first part of the version ≥ 615): the CUDA 13.4 runtime the plugin uses needs it. **On WSL2 it is the WINDOWS driver that counts.** | `nvidia-smi --query-gpu=driver_version --format=csv,noheader`（WSL 里和 Windows 的 PowerShell 里结果相同 / the same answer inside WSL and in Windows PowerShell） | 升级驱动（<https://www.nvidia.com/Download/index.aspx>）。WSL2：升级 Windows 的 NVIDIA 驱动，然后在 PowerShell 里 `wsl --shutdown`，再重新进入 WSL。**唯一的例外**（NVIDIA 安装页 <https://docs.nvidia.com/cuda/cupotential/install> 写的做法；本项目没有测过；WSL2 不适用）：只限原生 Linux，只限数据中心 GPU 和专业 RTX GPU，驱动是 R535、R570、R580、R590、R595 或 R610 分支（GeForce 必须 R615）。这时从 NVIDIA 的 CUDA 软件源安装 `cuda-compat-13-4`，执行 `export LD_LIBRARY_PATH=/usr/local/cuda-13.4/compat:$LD_LIBRARY_PATH`，再 `CUPO_ALLOW_OLD_DRIVER=1 bash setup_env.sh`；之后运行 demo 的终端里也要有这个 `LD_LIBRARY_PATH`，驱动升到 R615 以后把它去掉。 / Update the driver (<https://www.nvidia.com/Download/index.aspx>). WSL2: update the Windows NVIDIA driver, run `wsl --shutdown` in PowerShell and enter WSL again. **The one exception** (the route NVIDIA's install page <https://docs.nvidia.com/cuda/cupotential/install> documents; not tested by this project; it does not apply to WSL2): native Linux only, and only for data-centre GPUs and professional RTX GPUs on a driver of the R535, R570, R580, R590, R595 or R610 branch (GeForce needs R615). Install `cuda-compat-13-4` from NVIDIA's CUDA repository, `export LD_LIBRARY_PATH=/usr/local/cuda-13.4/compat:$LD_LIBRARY_PATH`, then `CUPO_ALLOW_OLD_DRIVER=1 bash setup_env.sh`; the terminals that run the demos need that `LD_LIBRARY_PATH` as well, and it comes off again once the driver is R615 or newer. |
| **Linux x86-64，glibc ≥ 2.38**（插件的 wheel 标签是 `manylinux_2_38_x86_64`，而且只有 Python 3.12 的）。Ubuntu 24.04 的 glibc 是 2.39，可用；Ubuntu 22.04 是 2.35，不可用。 / **Linux x86-64 with glibc ≥ 2.38** (the plugin wheel is tagged `manylinux_2_38_x86_64` and exists for Python 3.12 only). Ubuntu 24.04 has glibc 2.39 and works; Ubuntu 22.04 has 2.35 and does not. | `uname -sm`<br>`lsb_release -ds`<br>`ldd --version \| head -n 1` | 换用 Ubuntu 24.04。WSL 里可以并存多个发行版：`wsl --install -d Ubuntu-24.04`（PowerShell），旧的发行版不受影响；之后用 `wsl -d Ubuntu-24.04` 进入它。glibc 低于 2.38 时 `setup_env.sh` 在下载任何东西之前就停下（`glibc <版本> is older than 2.38 ... Nothing was installed.`）。 / Use Ubuntu 24.04. Several distributions coexist under WSL: `wsl --install -d Ubuntu-24.04` (PowerShell) leaves an older one untouched; enter it with `wsl -d Ubuntu-24.04` from then on. With a glibc below 2.38 `setup_env.sh` stops before it downloads anything (`glibc <version> is older than 2.38 ... Nothing was installed.`). |
| **Windows 上：WSL2**（不是 WSL1），以及一个较新的 WSL。开发机是 Windows 11、WSL 2.5.9、内核 6.6。 / **On Windows: WSL2** (not WSL1) and a reasonably recent WSL. The development machine runs Windows 11 with WSL 2.5.9 and kernel 6.6. | PowerShell：`wsl -l -v`（`VERSION` 一栏是 `2`）<br>PowerShell：`wsl --version` | `wsl --update`（PowerShell）；WSL1 的发行版用 `wsl --set-version <名字 / name> 2` 转换。 / `wsl --update` (PowerShell); convert a WSL1 distribution with `wsl --set-version <name> 2`. |
| **磁盘：家目录所在的文件系统约 20 GB 可用**。环境本身约 11 GB，加上 conda / pip 的下载缓存；页面的依赖和构建缓存（`node_modules`、`.parcel-cache`）约 0.5 GB；结果文件是几十 MB。 / **Disk: about 20 GB free on the file system of your home directory.** The environment itself takes about 11 GB, plus the download caches of conda / pip; the dependencies and the build cache of the page (`node_modules`, `.parcel-cache`) are about 0.5 GB; the result files are a few tens of MB. | `df -h ~` | 腾出空间，或者把环境建到别的盘上：`CUPO_ENV_PREFIX=/别的盘/cupotential bash setup_env.sh`（[第 4 节](#install)）。不足 20 GB 时 `setup_env.sh` 只警告，不停下。 / Free some space, or create the environment on another disk: `CUPO_ENV_PREFIX=/other/disk/cupotential bash setup_env.sh` ([section 4](#install)). Below 20 GB `setup_env.sh` only warns and carries on. |
| **网络（只在安装和第一次构建页面时需要）**：conda-forge（`conda.anaconda.org`，约 4 GB）；PyPI（`pypi.org` 和 `files.pythonhosted.org`，约 0.9 GB：插件的 wheel 约 600 MB，四个 CUDA 运行库 wheel 合计约 260 MB）；没有 conda 时还有 `micro.mamba.pm`（micromamba，约 7 MB）；构建页面时是 `registry.npmjs.org`。**三个 demo 运行时不联网，不下载任何东西。** / **Network (for the installation and the first build of the page only)**: conda-forge (`conda.anaconda.org`, about 4 GB); PyPI (`pypi.org` and `files.pythonhosted.org`, about 0.9 GB: the plugin wheel of about 600 MB and four CUDA runtime wheels of about 260 MB together); without a conda also `micro.mamba.pm` (micromamba, about 7 MB); for the page `registry.npmjs.org`. **The three demos never go online and download nothing.** | `curl -fsS -o /dev/null -w "%{http_code}\n" https://pypi.org/simple/nv-openmm-plugin/`<br>`curl -fsS -o /dev/null -w "%{http_code}\n" https://conda.anaconda.org/conda-forge/linux-64/current_repodata.json`<br>`curl -fsS -o /dev/null -w "%{http_code}\n" https://registry.npmjs.org/parcel`<br>（每条都应该打印 `200` / each should print `200`） | 在代理后面：`export https_proxy=http://<主机 / host>:<端口 / port> http_proxy=http://<主机 / host>:<端口 / port>`，然后重试；conda、micromamba、pip、npm、pnpm、curl 都认这两个变量。较新的 WSL 会自动把 Windows 的代理设置带进来（开发机上就是这样）。 / Behind a proxy: `export https_proxy=http://<host>:<port> http_proxy=http://<host>:<port>` and try again; conda, micromamba, pip, npm, pnpm and curl all honour the two variables. A recent WSL carries the proxy settings of Windows over by itself (as it does on the development machine). |
| **conda：不需要事先安装。** 机器上已有 conda、mamba 或 micromamba 时 `setup_env.sh` 就用它；一个都没有时它把 micromamba 下载到 `~/.local/bin`（需要 `curl` 或 `wget`，以及 `bzip2`）。 / **conda: none is needed beforehand.** `setup_env.sh` uses an existing conda, mamba or micromamba; with none at all it downloads micromamba to `~/.local/bin` (which needs `curl` or `wget`, and `bzip2`). | `command -v curl wget bzip2 tar` | `sudo apt install -y curl bzip2` |
| **Node.js：只有构建交互页面才需要。** `build.sh` 要求 18 或更新；实际跑过的是 20.20.1（WSL）和 24.14.0（Windows）；**建议装 22 或更新**（页面的自动检查 `check_page.mjs` 要求 22+，较新的 pnpm 也要求 22+）。另需任意一个 Python ≥ 3.8 来收集结果（Ubuntu 自带的 `python3` 即可）。 / **Node.js: needed for building the interactive page only.** `build.sh` asks for 18 or newer; what was actually run is 20.20.1 (WSL) and 24.14.0 (Windows); **22 or newer is recommended** (the automated page check `check_page.mjs` needs 22+, and so does a recent pnpm). Any Python ≥ 3.8 is needed as well to collect the results (the `python3` of Ubuntu will do). | `node --version`<br>`python3 --version` | 装 Node.js 22（开发机的 Node 来自 NodeSource 的软件源）：`curl -fsSL https://deb.nodesource.com/setup_22.x \| sudo -E bash -`，然后 `sudo apt install -y nodejs`。没有页面也不影响三个 demo 和静态图。 / Install Node.js 22 (the Node of the development machine comes from the NodeSource repository): `curl -fsSL https://deb.nodesource.com/setup_22.x \| sudo -E bash -`, then `sudo apt install -y nodejs`. The three demos and the static figures do not depend on the page. |
| **浏览器：看交互页面用。** 三维视图需要 WebGL。自动检查用的是 Chrome（也认 Edge 和 Chromium）。 / **A browser, for the interactive page.** The 3D views need WebGL. The automated check drives Chrome (Edge and Chromium are accepted as well). | 打开页面，三维视图里有分子 / open the page: the 3D views show molecules | 见[第 12 节](#troubleshooting)"三维视图是空的"。 / See "the 3D view is blank" in [section 12](#troubleshooting). |

**不需要的东西 / What is NOT needed**

- **[中]** 不需要 CUDA Toolkit（`nvcc`）：CUDA 13.4 的运行库随 conda 环境和插件的 wheel 一起装进环境里，
  只有驱动来自系统。不需要 C/C++ 编译器：没有任何东西要编译。不需要 Docker。不需要 NGC 账号、API key 或
  任何登录：conda-forge、PyPI 和 npm 都是匿名访问。除了可选的 `apt install`（装 Node.js 等），不需要 `sudo`：
  环境建在你的家目录里。
- **[EN]** No CUDA Toolkit (`nvcc`): the CUDA 13.4 runtime comes into the environment with the conda packages
  and the plugin wheel, and only the driver is the system's. No C/C++ compiler: nothing is compiled. No
  Docker. No NGC account, no API key and no login of any kind: conda-forge, PyPI and npm are accessed
  anonymously. No `sudo` except for the optional `apt install` (Node.js and the like): the environment is
  created in your home directory.

---

<a id="install"></a>

## 4. 安装：一步一步 / Installation, step by step

### 4.1 `setup_env.sh`：建环境 / creating the environment

```bash
bash setup_env.sh
```

**[中]** 没有命令行选项；每一步开始前打印一行以 `==>` 开头的说明。它做四步，外加一步前置检查：

| 步 | 做什么 | 失败时 |
|---:|---|---|
| 0 | 前置检查：是不是 Linux x86-64，glibc 是不是 2.38 或更新（读 `ldd --version` 的第一行），`nvidia-smi` 能不能用，驱动是不是 R615 或更新。磁盘不足 20 GB 只警告。成功时这一步只打印一行 GPU 信息。 | 退出码 1，什么都还没装。按打印出来的 `[中]` / `[EN]` 提示做。 |
| 1 | 找 conda 工具，按这个顺序：已激活的 conda（`CONDA_EXE`）→ `PATH` 上的 `conda` / `mamba` / `micromamba` → 家目录下常见的安装（`~/miniconda3`、`~/miniforge3`、`~/mambaforge`、`~/anaconda3`、`~/.local/bin/micromamba`）→ 都没有就下载 micromamba 到 `~/.local/bin`。打印 `conda tool: <路径> (<版本>), root: <根目录>`。 | 下载失败时打印一段说明并以退出码 1 结束：再运行一次即可。 |
| 2 | 建环境：`python=3.12 openmm=8.4.0 cuda-version=13.4 openfe matplotlib pytest pip`，只用 conda-forge。约 440 个包、4 GB 下载。环境已经存在并且可用（里面的 python 能导入 OpenMM 8.4、找得到 openfe）→ 跳过；存在但不可用 → 停下，**不往里装任何东西**，并告诉你怎么删掉它或换个名字。 | conda / micromamba 自己的报错和退出码。 |
| 3 | 在环境里 `pip install nv-openmm-plugin==0.3.5`（已装 → 跳过），再确认 pip 没有另装一份 OpenMM。打印 `OpenMM 8.4 (ok)`。pip 的一行 `WARNING: openmm 8.4.0 does not provide the extra 'cuda13'` 是预期的，可以忽略。 | pip 自己的报错。`No matching distribution found` 见[第 12 节](#troubleshooting)。 |
| 4 | 把环境目录写进项目目录下的 `.cupo_env`（一行），然后经由 `in_env.sh` 运行 `check_env.py`。 | 体检的结论只打印，不改变本脚本的退出码：看它的 `[FAIL]` 行。 |

- **它创建了什么**：conda 环境（默认在 `<conda 根目录>/envs/cupotential`；用 micromamba 时是
  `~/micromamba/envs/cupotential`），约 11 GB；conda / pip 的下载缓存；没有 conda 时的
  `~/.local/bin/micromamba`；项目目录下的 `.cupo_env`。它不改 `~/.bashrc`，不装任何系统级的东西。
- **两个环境变量**：`ENV_NAME=<名字>` 换一个环境名（默认 `cupotential`）；`CUPO_ENV_PREFIX=<目录>` 直接
  指定环境目录（例如建到另一块盘上）。**建议保持默认的名字**：`in_env.sh` 在没有 `.cupo_env` 时只会去找
  名叫 `cupotential` 的环境。**用了别的名字或目录的话，以后每次重新运行 `setup_env.sh` 都要带上同一个
  变量**：不带变量运行（Cursor 的任务 `cuPotential: set up the environment` 就是这样，它总是用默认的名字）
  会另建一个约 11 GB、名叫 `cupotential` 的环境，并把 `.cupo_env` 改成指向它。
- **用时**：取决于网络，通常十几分钟到几十分钟。环境建在 WSL 的 Linux 文件系统里（默认就是）比建在
  `/mnt/c` 下快得多：一次把环境建在 `/mnt/c` 下的试验用了一个多小时，几乎全花在往 Windows 文件系统上
  写几十万个小文件。所以**不要把 `CUPO_ENV_PREFIX` 指到 `/mnt/c/...`**。
- **重新运行**：随时可以再运行一次。环境已经建好时第 2、3 步自动跳过，只重写 `.cupo_env` 并再体检一遍。
  安装中途断了（网络、Ctrl+C）：再运行一次；如果它说环境"已存在，但里面没有 OpenMM 8.4 + OpenFE"，
  就按它打印的命令删掉那个半成品再运行。
- **版本**：只有 python、openmm、cuda-version 钉了版本，其余由求解器在安装当天决定。开发机的环境是
  python 3.12.16、openmm 8.4.0、openfe 1.13.0、openmmtools 0.26.0、pymbar 4.2.0、matplotlib 3.11.2、
  cuda-nvrtc 13.4.92、nv-openmm-plugin 0.3.5；2026-11-27 重新求解得到的也是这一组。`check_env.py` 要求
  openfe ≥ 1.13；demo3 用到的 OpenFE 内部接口只在 1.13.0 上核对过。**如果你那天解出了更新的 openfe 而
  demo3 报错**，把 openfe 钉在 1.13.0 重建环境，三步：(1) 先删掉已经建好的环境（[4.4](#install) 的
  `env remove` 命令）——环境还在的话，`setup_env.sh` 会认为它"已存在且可用"而跳过第 2 步，改动就不起作用；
  (2) 执行本节末尾第二个代码块里的 `sed` 那一行：第 2 步的 create 命令在 `setup_env.sh` 里占两行，第二行以
  `"python=3.12" "openmm=8.4.0" "cuda-version=13.4"` 开头，是要装的包；`sed` 把其中的 `openfe` 换成
  `"openfe=1.13.0"`，随后的 `grep` 应该正好打印这一行；(3) 再运行 `bash setup_env.sh`。这个钉了版本的
  包列表今天解得出来（见[第 13 节](#verified)）。

**[EN]** There are no command-line options; a line starting with `==>` announces every step. The script
takes four steps after a preflight:

| step | what it does | on failure |
|---:|---|---|
| 0 | Preflight: is this Linux x86-64, is glibc 2.38 or newer (read from the first line of `ldd --version`), does `nvidia-smi` work, is the driver R615 or newer. Less than 20 GB of disk is a warning only. On success this step prints one line about the GPU and nothing else. | Exit status 1 with nothing installed. Follow the `[中]` / `[EN]` lines it prints. |
| 1 | Finds a conda tool, in this order: the active conda (`CONDA_EXE`) → `conda` / `mamba` / `micromamba` on `PATH` → the usual installs in the home directory (`~/miniconda3`, `~/miniforge3`, `~/mambaforge`, `~/anaconda3`, `~/.local/bin/micromamba`) → with none of them, a micromamba download to `~/.local/bin`. Prints `conda tool: <path> (<version>), root: <root>`. | A failed download prints an explanation and ends with exit status 1: run the script again. |
| 2 | Creates the environment: `python=3.12 openmm=8.4.0 cuda-version=13.4 openfe matplotlib pytest pip`, from conda-forge only. About 440 packages and 4 GB of downloads. An environment that exists and is usable (its python imports OpenMM 8.4 and finds openfe) → skipped; one that exists and is not usable → the script stops, **installs nothing into it**, and tells you how to remove it or to pick another name. | The error and exit status of conda / micromamba itself. |
| 3 | `pip install nv-openmm-plugin==0.3.5` inside the environment (installed → skipped), then makes sure that pip brought no second OpenMM. Prints `OpenMM 8.4 (ok)`. The pip line `WARNING: openmm 8.4.0 does not provide the extra 'cuda13'` is expected and can be ignored. | The error of pip itself. For `No matching distribution found` see [section 12](#troubleshooting). |
| 4 | Writes the environment directory to `.cupo_env` in the project folder (one line) and runs `check_env.py` through `in_env.sh`. | The verdict of the check is printed and does not change the exit status of this script: read its `[FAIL]` lines. |

- **What it creates**: the conda environment (by default `<conda root>/envs/cupotential`; with micromamba
  that is `~/micromamba/envs/cupotential`), about 11 GB; the download caches of conda / pip;
  `~/.local/bin/micromamba` when there was no conda; `.cupo_env` in the project folder. It does not touch
  `~/.bashrc` and installs nothing system-wide.
- **Two environment variables**: `ENV_NAME=<name>` chooses another environment name (the default is
  `cupotential`); `CUPO_ENV_PREFIX=<directory>` names the environment directory outright (on another disk,
  for instance). **Keeping the default name is recommended**: without a `.cupo_env`, `in_env.sh` only looks
  for an environment called `cupotential`. **If you chose another name or directory, give the same variable
  every time you run `setup_env.sh` again**: a run without it (which is what the Cursor task
  `cuPotential: set up the environment` does; it always uses the default name) creates a second environment
  of about 11 GB called `cupotential` and repoints `.cupo_env` at it.
- **Duration**: it depends on the network, typically between ten minutes and a few tens of minutes. An
  environment inside the Linux file system of WSL (the default) is created far faster than one under
  `/mnt/c`: a trial that put the environment under `/mnt/c` took over an hour, nearly all of it spent
  writing some hundred thousand small files to the Windows file system. So **do not point
  `CUPO_ENV_PREFIX` at `/mnt/c/...`**.
- **Running it again**: any time. With the environment in place steps 2 and 3 are skipped; `.cupo_env` is
  written again and the check runs once more. After an installation that was cut short (the network,
  Ctrl+C): run it again; if it says that the environment "exists without OpenMM 8.4 + OpenFE", remove that
  half-built environment with the command it prints and run it once more.
- **Versions**: only python, openmm and cuda-version are pinned; everything else is what the solver decides
  on the day. The environment of the development machine has python 3.12.16, openmm 8.4.0, openfe 1.13.0,
  openmmtools 0.26.0, pymbar 4.2.0, matplotlib 3.11.2, cuda-nvrtc 13.4.92 and nv-openmm-plugin 0.3.5, and a
  fresh solve on 2026-11-27 gave the same set. `check_env.py` requires openfe ≥ 1.13, and the OpenFE
  internals demo3 relies on were checked for 1.13.0 only. **Should your solve bring a newer openfe and
  demo3 fail**, pin openfe to 1.13.0 and create the environment anew, in three steps: (1) remove the
  environment that exists (the `env remove` commands of [4.4](#install)) -- as long as it is there,
  `setup_env.sh` takes it for "exists and usable", skips step 2, and the change has no effect; (2) run the
  `sed` line of the second code block at the end of this section: the create command of step 2 takes two
  lines of `setup_env.sh`, the second of which starts with `"python=3.12" "openmm=8.4.0"
  "cuda-version=13.4"` and names the packages to install; `sed` turns the `openfe` in it into
  `"openfe=1.13.0"`, and the `grep` after it should print exactly that line; (3) run `bash setup_env.sh`
  again. This pinned package list resolves today (see [section 13](#verified)).

```bash
ENV_NAME=cupo2 bash setup_env.sh                        # 换一个环境名 / another environment name
CUPO_ENV_PREFIX=/data/envs/cupotential bash setup_env.sh  # 指定环境目录 / an explicit environment directory
cat .cupo_env                                           # 环境到底建在哪里 / where the environment really is
```

只在需要把 openfe 钉在 1.13.0 时（见上面的"版本"）/ Only when openfe has to be pinned to 1.13.0 (see
"Versions" above):

```bash
sed -i 's/"cuda-version=13.4" openfe matplotlib/"cuda-version=13.4" "openfe=1.13.0" matplotlib/' setup_env.sh
grep -n '"openfe=1.13.0"' setup_env.sh                  # 应该正好打印一行 / should print exactly one line
```

### 4.2 `in_env.sh`：为什么每条命令都经过它 / why every command goes through it

```bash
bash in_env.sh <命令 / command> [参数 / arguments ...]
bash in_env.sh python check_env.py
```

**[中]** `in_env.sh` 做三件事：找到环境（按顺序：环境变量 `CUPO_ENV_PREFIX` → `.cupo_env` 的第一行 →
`~/miniconda3`、`~/miniforge3`、`~/mambaforge`、`~/anaconda3`、`~/micromamba` 下名叫 `cupotential` 的环境），
激活它（设置 `CONDA_PREFIX`、`PATH`，执行环境里的 `etc/conda/activate.d/*.sh`），切到项目目录，然后执行
你给的命令。为什么不直接 `conda activate`：

- Cursor 的任务、Windows 一侧的 `wsl.exe -- ...` 这类非交互的启动方式不会执行 `conda activate`；
  `in_env.sh` 替它们把激活该做的事做了（`CONDA_PREFIX`、`PATH`、激活脚本）。项目自己的模块在导入时也会把
  环境的 `bin` 目录补到 `PATH` 上、把 `AMBERHOME` 设好（AmberTools 给配体算 AM1-BCC 电荷时要用），所以
  直接调用环境里的 `python`（`<环境目录>/bin/python demo1_simple_md.py`）也能跑；但只有经由 `in_env.sh`
  才保证用的一定是这个环境的 Python。
- 机器上有多个 conda 时，"当前是哪个 conda"会让同一个环境名解析到不同的地方；`in_env.sh` 用的是完整路径。
- 命令的工作目录总是项目目录，所以 `python check_env.py`、`results/...` 这样的相对路径总是对的，从哪里
  启动都一样。命令的退出码原样返回。
- 它自己的退出码只有两个：`2` = 没有给命令；`1` = 找不到环境（提示你运行 `bash setup_env.sh`）。

在已经激活了这个环境的交互终端里也可以直接 `python demo1_simple_md.py`。激活的命令不用自己拼：
`setup_env.sh` 结尾的第 2 种方式打印了一条可以原样粘贴的，按你机器上实际用的工具写好——

- micromamba（`setup_env.sh` 自己下载的那个不在 `PATH` 上，直接敲 `micromamba activate` 会报
  `Shell not initialized`）：
  `eval "$(~/.local/bin/micromamba shell hook --shell bash)" && micromamba activate "<环境目录>"`
- conda：`source "<conda 根目录>/etc/profile.d/conda.sh" && conda activate "<环境目录>"`

本文的命令一律写成经过 `in_env.sh` 的形式，因为它在任何情况下都成立。

**[EN]** `in_env.sh` does three things: it finds the environment (in this order: the environment variable
`CUPO_ENV_PREFIX` → the first line of `.cupo_env` → an environment called `cupotential` under `~/miniconda3`,
`~/miniforge3`, `~/mambaforge`, `~/anaconda3` or `~/micromamba`), activates it (`CONDA_PREFIX`, `PATH` and the
environment's `etc/conda/activate.d/*.sh`), changes into the project folder and runs the command you gave.
Why not simply `conda activate`:

- Non-interactive launchers (a Cursor task, `wsl.exe -- ...` from Windows) do not run `conda activate`;
  `in_env.sh` does for them what an activation does (`CONDA_PREFIX`, `PATH`, the activation scripts). The
  project's own modules also put the environment's `bin` on `PATH` and set `AMBERHOME` when they are
  imported (AmberTools needs both for the AM1-BCC ligand charges), so calling the environment's `python`
  directly (`<environment directory>/bin/python demo1_simple_md.py`) works too; but only `in_env.sh`
  guarantees that the Python in use is the one of this environment.
- With several condas on one machine an environment name resolves differently depending on which conda is
  active; `in_env.sh` uses the full path.
- The working directory of the command is always the project folder, so relative paths such as
  `python check_env.py` or `results/...` are right wherever the launcher was started from. The exit status of
  the command comes back unchanged.
- Its own exit statuses are two: `2` = no command given; `1` = no environment found (it tells you to run
  `bash setup_env.sh`).

In an interactive terminal in which this environment is activated, a plain `python demo1_simple_md.py` works
too. You need not assemble the activation command yourself: the second of the three ways `setup_env.sh`
prints at its end is one line that can be pasted as it is, written for the tool your machine really uses:

- micromamba (the one `setup_env.sh` downloaded is not on `PATH`, and a bare `micromamba activate` ends in
  `Shell not initialized`):
  `eval "$(~/.local/bin/micromamba shell hook --shell bash)" && micromamba activate "<environment directory>"`
- conda: `source "<conda root>/etc/profile.d/conda.sh" && conda activate "<environment directory>"`

This document writes every command through `in_env.sh` because that form holds in every situation.

### 4.3 从 Windows 一侧启动 / Starting from the Windows side

```powershell
wsl.exe --cd "C:\work\26-cupotential-openmm-md" -- bash in_env.sh python check_env.py
```

**[中]** 在 PowerShell 里，`wsl.exe --cd "<项目的 Windows 路径>" -- <命令>` 在默认的 WSL 发行版里执行同一条
命令。默认发行版不是装了环境的那个时，在 `--cd` 前面加 `-d <发行版名>`。从 Git Bash 启动时在最前面加
`MSYS_NO_PATHCONV=1`，不让它改写参数里的路径。不要写 `wsl.exe -- bash -c '... $VAR ...'`：`$` 变量到了 WSL
里已经是空的；多步的 shell 逻辑请写进脚本文件再启动那个文件。

**[EN]** In PowerShell, `wsl.exe --cd "<Windows path of the project>" -- <command>` runs the same command in
the default WSL distribution. When the default distribution is not the one that holds the environment, put
`-d <distribution>` before `--cd`. From Git Bash put `MSYS_NO_PATHCONV=1` in front, so that it does not
rewrite the paths inside the arguments. Do not write `wsl.exe -- bash -c '... $VAR ...'`: a `$` variable
arrives empty inside WSL; put multi-step shell logic into a script file and start that file.

### 4.4 卸载 / Removing it again

**[中]** 环境是一个目录，项目不往别处写东西。删掉环境、缓存和项目目录，机器就回到原样：

**[EN]** The environment is one directory, and the project writes nowhere else. Remove the environment, the
caches and the project folder, and the machine is as it was:

```bash
cat .cupo_env                                                                           # 环境目录：先看清楚它 / the environment directory: read it first
~/.local/bin/micromamba env remove -y -p "<上面打印的目录 / the directory printed above>"   # 用 micromamba 建的环境 / an environment created with micromamba
conda env remove -y -p "<上面打印的目录 / the directory printed above>"                     # 用 conda 建的环境 / an environment created with conda
rm -f .cupo_env
```

- **[中]** 两条 `env remove` 用哪一条，看 `setup_env.sh` 当时打印的 `conda tool: <路径> ...` 那一行。
  `setup_env.sh` 自己下载的 micromamba 在 `~/.local/bin` 里，不在 `PATH` 上，所以要写完整路径（只写
  `micromamba` 会得到 `command not found`）；`conda` 找不到时同理，用那一行打印的完整路径（例如
  `~/miniconda3/bin/conda`）。请把 `cat` 打印
  出来的目录**原样填进去**，不要写成"删掉 `.cupo_env` 里写的任何东西"那种命令：先看一眼它确实是那个环境
  目录。环境只是一个目录，用别的办法把那个目录删掉效果相同；在 `/mnt/c` 下的环境删起来很慢。还可以清掉
  的：conda / micromamba 的包缓存（`<conda 根目录>/pkgs`，micromamba 是 `~/micromamba/pkgs`）；
  `setup_env.sh` 下载的 `~/.local/bin/micromamba`；页面的 `viz/on_off_dashboard/node_modules`、`dist`、
  `.parcel-cache`；项目在 `/mnt/c` 上时 pnpm 放在盘根目录的缓存 `/mnt/c/.pnpm-store`；`results*/`
  （删之前想清楚：那是你的测量结果）。
- **[EN]** Which of the two `env remove` lines applies is told by the line `conda tool: <path> ...` that
  `setup_env.sh` printed. A micromamba that `setup_env.sh` downloaded lives in `~/.local/bin`, which is not
  on `PATH`, hence the full path (a bare `micromamba` gives `command not found`); should `conda` not be
  found, use the full path of that line in the same way (`~/miniconda3/bin/conda`, for instance). Put the
  directory that `cat` printed into the command **as it is**, and do not use a command of
  the kind "delete whatever `.cupo_env` holds": look first that it really is that environment directory. The
  environment is nothing but a directory, so removing that directory in any other way has the same effect; an
  environment under `/mnt/c` takes long to delete. What else can go: the package cache of conda / micromamba
  (`<conda root>/pkgs`, `~/micromamba/pkgs` for micromamba); the `~/.local/bin/micromamba` that
  `setup_env.sh` downloaded; `viz/on_off_dashboard/node_modules`, `dist` and `.parcel-cache` of the page; the
  cache `/mnt/c/.pnpm-store` that pnpm puts at the root of the drive when the project lives under `/mnt/c`;
  and `results*/` (think before you delete: those are your measurements).

---

<a id="check"></a>

## 5. 环境体检 `check_env.py` / The environment check `check_env.py`

```bash
bash in_env.sh python check_env.py
```

**[中]** 它回答一个问题：这台机器**现在**能不能做真实的 ON/OFF 对比？结论不是看版本号得出的，而是真的做
一遍：真的创建 CUDA Context，真的用插件算一个 3.2 nm 的小水盒子，再和原版 OpenMM 比较能量和力。没有命令行
选项；只写标准输出，不写文件；在 GPU 上只建几个很小的 Context。`run_all.sh` 的第 0 步和
`setup_env.sh` 的最后一步调用的也是它。

每项检查打印两行（中文一行，英文一行），以状态开头：`[PASS]` 通过；`[WARN]` 能跑但要注意；`[FAIL]` 不行；
`[NOTE]` 只是说明，不算问题。功能测试进行时有一行 `[....]`。结尾是四种状态各自的条数，和三个 demo 各一行
`READY / 可以运行` 或 `NOT READY / 还不能运行`。

**不以状态开头的几行是预期的，都不是错误**：

- `[nv-plugin cupo] convolution mesh=... mode=auto` 和 `[nv-plugin cupo] convolution selection ...` 这样的行，
  出现在 `[....]` 那一行和功能测试的结果之间。它们是插件自己打印的
  （`upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu` 的 `setupDevice`，在一个
  ON Context 第一次求值时执行一次）：第一行报告倒空间卷积的网格和模式；第二行只在插件的自动选择运行过之后
  打印，报告它为倒空间选了哪种卷积后端。三个 demo 建 ON Context 时，打印它们的是同一段代码。这些行里带着
  计时，属于[第 14 节](#licence)说的"输出"。
- 一行 `Warning on use of the timeseries module: If the inherent timescales of the system are long ...`，
  出现在 `pymbar` 那一项之前。它是 pymbar 自己的一般性提醒，和你的机器无关。

**退出码**：`0` = 可以做真实的对比（CUDA Context 建得起来，并且插件的功能测试通过）；`1` = 还不能。只有
这两项决定退出码，其余各项的 `[FAIL]` 只打印、只计数。被信号杀死时退出码在 128 以上（`134` = 进程被
`abort()` 中止，见[第 12 节](#troubleshooting)）。

**[EN]** It answers one question: can this machine run a real ON/OFF comparison **right now**? The verdict
does not come from version numbers but from doing the thing: a CUDA Context is really created, and the plugin
really evaluates a small 3.2 nm water box whose energy and forces are compared with stock OpenMM. There are no
command-line options; it writes standard output only and no file; on the GPU it builds only a few very small
Contexts. Step 0 of `run_all.sh` and the last step of `setup_env.sh` call this same script.

Every check prints two lines (one Chinese, one English) that start with a status: `[PASS]`; `[WARN]` it works
but mind this; `[FAIL]` it does not; `[NOTE]` information, not a problem. While the functional test runs there
is a line `[....]`. At the end come the count of each of the four statuses and one line per demo,
`READY / 可以运行` or `NOT READY / 还不能运行`.

**Lines that do not start with a status are expected, and none of them is an error**:

- Lines such as `[nv-plugin cupo] convolution mesh=... mode=auto` and
  `[nv-plugin cupo] convolution selection ...`, between the `[....]` line and the result of the functional
  test. The plugin prints them itself (`setupDevice` in
  `upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu`, which runs once, at
  the first evaluation of an ON Context): the first line reports the mesh and the mode of the
  reciprocal-space convolution; the second is printed only after the plugin's automatic selection has run
  and reports which convolution back end it chose for reciprocal space. The same code prints them for the
  ON Contexts the three demos build. These lines carry timings and are "output" in the sense of
  [section 14](#licence).
- One line `Warning on use of the timeseries module: If the inherent timescales of the system are long ...`
  before the `pymbar` item. It is a general reminder of pymbar itself and has nothing to do with your
  machine.

**Exit status**: `0` = a real comparison can run (a CUDA Context can be created and the functional test of
the plugin passes); `1` = not yet. These two results alone decide the exit status; a `[FAIL]` of any other
item is printed and counted, nothing more. A status of 128 or more means killed by a signal (`134` = the
process was ended by `abort()`, see [section 12](#troubleshooting)).

| 检查（英文那一行的开头）/ check (the start of its English line) | 它的意思 / what it means | 失败时的样子和办法 / what a failure looks like, and what to do |
|---|---|---|
| `operating system: Linux x86-64` | 插件只支持 Linux x86-64。 / The plugin supports Linux x86-64 only. | `[FAIL] the operating system is Windows AMD64; ...`：你用 Windows 的 Python 运行了它。请经由 WSL：`wsl.exe --cd "<项目目录>" -- bash in_env.sh python check_env.py`。 / You ran it with a Windows Python. Go through WSL: `wsl.exe --cd "<project folder>" -- bash in_env.sh python check_env.py`. |
| `glibc <版本 / version> (the pip wheel is tagged manylinux_2_38 and needs >= 2.38)` | 发行版够不够新。 / Whether the distribution is new enough. | `[FAIL] glibc 2.35 ...`：换 Ubuntu 24.04。 / Use Ubuntu 24.04. |
| `WSL2: this project was developed and tested on WSL2 ...`（`[NOTE]`） | 只在 WSL 里出现：提醒这里的驱动就是 Windows 的驱动。 / On WSL only: a reminder that the driver here is the Windows driver. | 不是问题。 / Not a problem. |
| `Python 3.12.x (the plugin wheel exists for cp312 only): <解释器 / interpreter>` | 用的是不是环境里的 Python 3.12。 / Whether the Python 3.12 of the environment is in use. | `[FAIL] Python 3.1x ...`：没有经过 `in_env.sh`，或者 `in_env.sh` 找到了别的环境。看这一行末尾的解释器路径，和 `cat .cupo_env` 对一下。 / Not started through `in_env.sh`, or `in_env.sh` found another environment. Compare the interpreter path at the end of the line with `cat .cupo_env`. |
| `GPU: <名字 / name>, <n> MiB memory (...), <t> C` | `nvidia-smi` 列出的第 0 块 GPU。 / GPU 0 as `nvidia-smi` lists it. | `[FAIL]`：`nvidia-smi` 不可用或没有列出 GPU。先让 `nvidia-smi` 在这个终端里工作。 / `nvidia-smi` is unavailable or lists no GPU. Make `nvidia-smi` work in this terminal first. |
| `driver <版本 / version> (R615 or newer is needed for CUDA 13.4)` | 驱动分支 ≥ 615。 / The driver branch is ≥ 615. | `[FAIL] driver <版本> is below R615: ...`：升级驱动（WSL2：Windows 的驱动，然后 `wsl --shutdown`）。 / Update the driver (WSL2: the Windows driver, then `wsl --shutdown`). |
| `the CUDA JIT disk cache is off (CUDA_CACHE_DISABLE=1, set by cupo_common at import)...` | 让驱动的 JIT 磁盘缓存保持关闭：`cupo_common` 在导入时设好 `CUDA_CACHE_DISABLE=1`，不要改它（要认的症状见[第 12 节](#troubleshooting)）。 / Leave the driver's JIT disk cache off: `cupo_common` sets `CUDA_CACHE_DISABLE=1` at import, and it should stay that way (the symptom to recognise is in [section 12](#troubleshooting)). | `[WARN] the CUDA JIT disk cache is NOT off (CUDA_CACHE_DISABLE='0') ...`：你自己把这个变量设成了别的值。`unset CUDA_CACHE_DISABLE` 再运行。 / You set the variable to another value yourself. `unset CUDA_CACHE_DISABLE` and run again. |
| `the GPU is quiet right now ...`（`[NOTE]`） | 本进程用 GPU 之前看了一眼：现在有没有别的任务在算（门槛：利用率 15 %）。 / A look before this process uses the GPU: is another job computing right now (threshold: 15 % utilisation). | 写的是 "another job is computing" 时不算失败；但开始测量之前请先让 GPU 空下来（[6.6](#quiet)）。 / "another job is computing" is no failure; but free the GPU before you start a measurement ([6.6](#quiet)). |
| `OpenMM 8.4 (the plugin requires >= 8.4, < 8.5)` | OpenMM 的版本。 / The version of OpenMM. | `[FAIL] OpenMM 8.x ...`：环境不是 `setup_env.sh` 建的那个，或者被改动过。重建环境。 / This is not the environment `setup_env.sh` created, or it was changed. Create it anew. |
| `the OpenMM CUDA platform creates a Context (mixed precision)` | **决定退出码的第一项**：原版 OpenMM 能不能在这块 GPU 上建 Context。 / **The first item that decides the exit status**: can stock OpenMM create a Context on this GPU. | `[FAIL] creating a Context on the CUDA platform failed: ... CUDA_ERROR_UNSUPPORTED_PTX_VERSION ...`：驱动太旧。`[FAIL] OpenMM has no CUDA platform ...`：环境不完整，重建。 / The driver is too old. `[FAIL] OpenMM has no CUDA platform ...`: the environment is incomplete; create it anew. |
| `the cuPotential plugin is loaded: nv_openmm_plugin 0.3.5` | 插件能导入。 / The plugin imports. | `[FAIL] the cuPotential plugin nv_openmm_plugin does not load: ...`：`bash setup_env.sh`（第 3 步会补装）。 / `bash setup_env.sh` (its step 3 installs it). |
| `functional test (3.2 nm water box): ON vs OFF relative energy difference <x> (limit 1e-03), relative force RMSE <y> (limit 1e-02), energy after 200 steps <E> kJ/mol` | **决定退出码的第二项**：插件在同一组坐标上算出的能量和力，与原版的差别在本脚本的宽松上限之内，并且能积分 200 步。两个上限只用来发现"力算错了"，不是精度指标。 / **The second item that decides the exit status**: energy and forces of the plugin at identical coordinates differ from stock by less than this script's loose limits, and 200 steps integrate. The two limits only catch a force that is plainly wrong; they are no accuracy figures. | `[FAIL] the functional test failed: ...`：把整段输出反馈回来（[第 17 节](#faq)）。进程在 `[....]` 那一行之后以 `free(): invalid pointer` 中止：见[第 12 节](#troubleshooting)。 / Report the whole output ([section 17](#faq)). A process that aborts with `free(): invalid pointer` right after the `[....]` line: see [section 12](#troubleshooting). |
| `matplotlib ...`、`pymbar ...`、`openff.toolkit ...`、`openmmforcefields ...`、`openfe ...` | 各 demo 需要的 Python 包。 / The Python packages the demos need. | `[WARN]` 或 `[FAIL]`：缺的包只影响用到它的 demo 的 `READY`。重建环境最省事。 / A missing package only changes `READY` of the demo that needs it. Creating the environment anew is the simplest fix. |
| `AmberTools is available: AM1-BCC ligand charges` | 能不能给配体算 AM1-BCC 电荷（demo1 / demo2 的苯体系、demo3 的 `--edge benzene_toluene` 用）。 / Whether AM1-BCC ligand charges can be computed (used by the benzene system of demo1 / demo2 and by `--edge benzene_toluene` of demo3). | `[WARN] no AmberTools: ligand charges fall back to NAGL / Gasteiger`：`antechamber` 不在 `PATH` 上，也就是用的不是这个环境的 Python（见[第 12 节](#troubleshooting)）。 / `antechamber` is not on `PATH`, which means that the Python in use is not the one of this environment (see [section 12](#troubleshooting)). |
| `vendored data data/jacs_set: ...`、`data/water_100k`、`data/tyk2_rbfe`、`data/tyk2_openfe_benchmarks`（四行 / four lines） | 自带的输入文件都在、不是空的、开头像它该有的格式。 / The vendored input files are there, are not empty and start like their format. | `[WARN]`：`data/` 没有随项目一起拷过来，或者文件被当成文本改过。重新解压压缩包。对应的 demo 记为 `NOT READY`。 / `data/` was not copied along with the project, or a file was rewritten as if it were text. Unpack the archive again. The demo concerned is `NOT READY`. |
| `cupo_targets imports; available_targets() lists 9 system(s): ...` | 读自带数据的模块可用。 / The module that reads the vendored data works. | `[WARN]`：同上。 / As above. |
| `PASS <n>   WARN <n>   FAIL <n>   NOTE <n>` 和三行 `READY` / and three `READY` lines | 汇总。`READY` 说的是这个 demo 不带选项运行（默认设置）的条件齐不齐。 / The summary. `READY` is about running that demo without options (its default settings). | `NOT READY`：往上找 `[FAIL]` 和 `[WARN]`。 / Look for the `[FAIL]` and `[WARN]` lines above it. |

**[中] 体检不检查的**：测量会不会被别的任务干扰（那由每个 demo 在每次测量前后自己把关）；多 GPU（只报告第 0
块）；GPU 架构在不在支持列表里；性能；自带数据的内容（SHA-256 由 `cupo_targets.py` 在读文件时核对，也由
`tests/test_cupo_targets.py` 核对）。

**[EN] Not checked by it**: whether a measurement is disturbed by another job (each demo guards every one of
its measurements itself); several GPUs (only GPU 0 is reported); whether the architecture of the GPU is on
the supported list; performance; the content of the vendored data (the SHA-256 is verified by
`cupo_targets.py` when a file is read, and by `tests/test_cupo_targets.py`).

---

<a id="run"></a>

## 6. 运行三个 demo / Running the three demos

<a id="conventions"></a>

### 6.1 三个 demo 共同的约定 / What the three demos have in common

**[中]**

- **启动方式**：`bash in_env.sh python demoN_*.py [选项]`。每个 demo 的全部选项：加 `--help`。
- **输出目录**（都是项目目录下的子目录，路径与从哪里启动无关）：

  | 目录 | 什么时候 | 里面的数字是什么 |
  |---|---|---|
  | `results/` | 默认 | **真实的测量结果**（受许可约束，见[第 14 节](#licence)） |
  | `results_quick/` | 加 `--quick` | 真实插件上的极短运行，只检查流程；**不是测量结果** |
  | `results_simulated/` | 加 `--simulate` | ON 由原版 OpenMM 冒充；**不是 cuPotential 的数据** |
  | `<DIR>` | 加 `--out DIR` | 由你决定；真实结果和模拟结果不能放进同一个目录，demo 会拒绝 |

  这几个目录都被 `.gitignore` 排除在 git 之外。`--out` 请指到 `results/` 下面的子目录（例如
  `--out results/tyk2_only`）或项目之外：指到项目里别的目录，结果文件就不受 `.gitignore` 保护了。
- **退出码**（三个 demo 和 `run_all.sh` 都遵守）：

  | 退出码 | 含义 | 该怎么办 |
  |---:|---|---|
  | `0` | 完成；要求的每条路径（OFF 和 ON）都有结果。被标记（flagged）的结果也算完成：标记是判定，不是失败。 | 看结果。 |
  | `3` | 跑完了，但记录了一个错误或一次拒绝（例如插件的预检查拒绝了某个体系，或 ON 中途出错）。**磁盘上的结果是最终结果**，原因写在 JSON（`errors`、`refusals`、`skipped`、`recorded_problems`）和终端输出里。 | 读原因。**不要因为这个退出码自动重跑。** |
  | 其他 | 崩溃，或被你打断。`1` 通常是 Python 异常；`2` 是命令行写错；128 以上是被信号杀死（`134` = `abort()`）。用 Ctrl+C 打断的 demo 以退出码 `130` 结束，通常先打印一段 Python 的 Traceback，最后一行是 `KeyboardInterrupt`：这是预期的，不是故障。结果文件可能不完整（demo2 的文件带着 `incomplete`，demo3 那一支的 `stage` 不是 `complete`）。 | 见[第 12 节](#troubleshooting)。demo3 用同一条命令再运行一次即续跑。 |
- **每个结果文件都能自己说清来历**：JSON 的 `environment` 记录软件版本、GPU、驱动、命令行和代码指纹；
  `settings.reproduce` 是一条能原样重跑这次运行的完整命令。
- **可以忽略的输出**（都不是错误）：

  | 你会看到 | 谁打印的，为什么不用管 |
  |---|---|
  | `[nv-plugin cupo] convolution mesh=...` 和 `[nv-plugin cupo] convolution selection ... setup_ms=...` | 插件自己打印到 stderr 的（`upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu` 的 `setupDevice`，在 ON 的 Context 第一次 `execute()` 时运行）：第一行报告它配置的倒空间网格；第二行只在它做过自动选择之后才打印，报告选了哪种卷积后端。体检和 demo 每建一个 ON Context 都会经过这一段代码。 |
  | `Warning on use of the timeseries module: If the inherent timescales of the system are long ...` | pymbar 的一般性提醒，出现在体检里（`run_all.sh` 的第 0 步就是体检，所以那里也有一次）。 |
  | `GPU under load: n/a C, n/a W, n/a % util, n/a MHz`（demo2 加 `--quick` 时） | GPU 遥测每 0.5 s 读一次（`cupo_common.py` 的 `GpuSampler`），统计要求计时窗口里至少落进两次读数；`--quick` 每次测量只计时 2 个 200 步的块，窗口里读数不够时这几项就是 `n/a`。默认设置下每个计时块至少约 2 s（`--min-block-s`），这里是读数。 |
  | `Failed to reach a solution to within tolerance with hybr: trying next method`、`WARNING: Did not converge to within specified tolerance.`、`No solution found to within tolerance.`、`Please exercise caution with this solution and consider alternative methods or a different tolerance.`（demo3 加 `--quick` 时，成串出现） | pymbar 的求解器自己打印的：`--quick` 每个窗口只采 4 ps，样本太少，MBAR 的方程解不到它的容差之内，它就换一种方法再试。demo3 照常跑完；`--quick` 的自由能本来就不是结果。 |
  | `warning  libmamba Security Warning: This transaction includes executing package scripts ...`（`setup_env.sh`，用 micromamba 时） | micromamba 对任何带安装脚本的包都打印这一行；这里的包全部来自 conda-forge。 |
  | `[WARN] Unsupported engine for molstar@...: wanted: {"node":">=22.0.0"}`（构建页面，Node 20 时） | 页面的一个依赖声明自己要 Node 22；用 Node 20 构建照样完成。装 Node 22 之后这一行消失。 |
  | `[WARN] The store at ... is not used because packages cannot be hard linked from it into this project. Using the store at /mnt/c/.pnpm-store/... instead.`（构建页面，项目在 `/mnt/c` 下时） | pnpm 把包的缓存放到了和项目同一个盘上（跨文件系统做不了硬链接）。只是告知；那个缓存目录可以在卸载时删掉（[4.4](#install)）。 |
- **三个 demo 共用的选项**（`run_all.sh` 也只接受这几个，外加 `--quick`）：

  | 选项 | 默认值 | 作用 |
  |---|---|---|
  | `--precision {mixed,single}` | `mixed` | CUDA 精度；插件只支持这两种（不支持 double）。 |
  | `--device-index N` | 不设（OpenMM 自己选） | 多 GPU 时选哪一块。要和 `nvidia-smi` 的编号一致，需要设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。 |
  | `--seed N` | `2026` | 随机数种子。 |
  | `--out DIR` | `results/` | 输出目录（见上表）。 |
  | `--wait-quiet-s 秒` | `900` | 每次测量前，GPU 上有别的任务时最多等多久；`0` = 不等，只标记。 |
  | `--max-total-wait-s 秒` | `1800` | 一个 demo 进程里所有等待合计的上限；用完之后不再等。 |
  | `--quick` | 关 | 极短的运行，只检查流程，写到 `results_quick/`。 |
  | `--simulate` | 关 | 用模拟器代替插件（没有 NVIDIA GPU 的机器上检查流程用），写到 `results_simulated/`。环境变量 `CUPO_SIMULATE=1` 等效。 |

**[EN]**

- **How to start one**: `bash in_env.sh python demoN_*.py [options]`. Every option of a demo: add `--help`.
- **Output directories** (all of them subfolders of the project folder; the paths do not depend on where the
  demo was launched from):

  | directory | when | what its numbers are |
  |---|---|---|
  | `results/` | the default | **real measurements** (restricted by the licence, see [section 14](#licence)) |
  | `results_quick/` | with `--quick` | a very short run on the real plugin that checks the control flow; **not measurements** |
  | `results_simulated/` | with `--simulate` | stock OpenMM stands in for ON; **not cuPotential data** |
  | `<DIR>` | with `--out DIR` | your choice; real and simulated results cannot share a directory, the demos refuse |

  All of these are kept out of git by `.gitignore`. Point `--out` at a subfolder of `results/`
  (`--out results/tyk2_only`, for instance) or outside the project: anywhere else inside the project the
  result files are not protected by `.gitignore`.
- **Exit status** (the convention of the three demos and of `run_all.sh`):

  | status | meaning | what to do |
  |---:|---|---|
  | `0` | Complete, with a result for every requested arm (OFF and ON). A flagged result counts as complete too: a flag is a verdict, not a failure. | Look at the results. |
  | `3` | The run completed but recorded an error or a refusal (the plugin's pre-check refused a system, for instance, or ON failed on the way). **The results on disk are final**, and the reason is in the JSON (`errors`, `refusals`, `skipped`, `recorded_problems`) and in the terminal output. | Read the reason. **Do not repeat the run automatically because of this status.** |
  | other | A crash, or an interruption by you. `1` is usually a Python exception; `2` a wrong command line; 128 and above means killed by a signal (`134` = `abort()`). A demo interrupted with Ctrl+C ends with exit status `130`, usually after a Python traceback whose last line is `KeyboardInterrupt`: that is expected and no fault. The result files may be incomplete (the file of demo2 carries `incomplete`; `stage` of a demo3 leg is not `complete`). | See [section 12](#troubleshooting). For demo3 the same command again resumes the run. |
- **Every result file states its own provenance**: `environment` in the JSON holds the software versions, the
  GPU, the driver, the command line and fingerprints of the code; `settings.reproduce` is one complete command
  that repeats the run as it was.
- **Lines you can ignore** (none of them is an error):

  | what you see | who prints it, and why it does not matter |
  |---|---|
  | `[nv-plugin cupo] convolution mesh=...` and `[nv-plugin cupo] convolution selection ... setup_ms=...` | The plugin itself, on stderr (`setupDevice` in `upstream/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu`, which runs at the first `execute()` of an ON Context): the first line reports the reciprocal-space mesh it configured; the second is printed only once its automatic selection has run and reports which convolution back end it selected. The check and the demos pass through this code for every ON Context they build. |
  | `Warning on use of the timeseries module: If the inherent timescales of the system are long ...` | A general reminder of pymbar that shows up in the check (step 0 of `run_all.sh` is the check, so it appears there once as well). |
  | `GPU under load: n/a C, n/a W, n/a % util, n/a MHz` (demo2 with `--quick`) | The GPU telemetry is read every 0.5 s (`GpuSampler` in `cupo_common.py`), and its statistics need at least two readings inside the timed window; `--quick` times only 2 blocks of 200 steps per measurement, and a window that holds fewer leaves these fields `n/a`. With the default settings every timed block lasts about 2 s or more (`--min-block-s`), and these are readings. |
  | `Failed to reach a solution to within tolerance with hybr: trying next method`, `WARNING: Did not converge to within specified tolerance.`, `No solution found to within tolerance.`, `Please exercise caution with this solution and consider alternative methods or a different tolerance.` (demo3 with `--quick`, in long runs of lines) | The solver of pymbar prints them itself: with the 4 ps per window of `--quick` there are too few samples, the MBAR equations cannot be solved to its tolerance, and it tries its next method. demo3 completes all the same, and a free energy of `--quick` is no result anyway. |
  | `warning  libmamba Security Warning: This transaction includes executing package scripts ...` (`setup_env.sh` with micromamba) | micromamba prints this for any package that carries an install script; every package here comes from conda-forge. |
  | `[WARN] Unsupported engine for molstar@...: wanted: {"node":">=22.0.0"}` (the page build with Node 20) | One dependency of the page declares that it wants Node 22; with Node 20 the build completes all the same. The line goes away with Node 22. |
  | `[WARN] The store at ... is not used because packages cannot be hard linked from it into this project. Using the store at /mnt/c/.pnpm-store/... instead.` (the page build with the project under `/mnt/c`) | pnpm puts its package cache on the drive of the project (hard links do not cross file systems). Information only; that cache folder can go when you uninstall ([4.4](#install)). |
- **The options all three demos share** (`run_all.sh` accepts exactly these, plus `--quick`):

  | option | default | effect |
  |---|---|---|
  | `--precision {mixed,single}` | `mixed` | The CUDA precision; the plugin supports these two only (no double). |
  | `--device-index N` | unset (OpenMM chooses) | Which GPU, on a machine with several. It matches the numbering of `nvidia-smi` only with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. |
  | `--seed N` | `2026` | The random seed. |
  | `--out DIR` | `results/` | The output directory (see the table above). |
  | `--wait-quiet-s SECONDS` | `900` | Before every measurement, how long to wait at most while another job is on the GPU; `0` = no waiting, the result is only flagged. |
  | `--max-total-wait-s SECONDS` | `1800` | The limit on all waiting of one demo process together; once it is used up there is no more waiting. |
  | `--quick` | off | A very short run that checks the control flow only, written to `results_quick/`. |
  | `--simulate` | off | The simulator instead of the plugin (for checking the control flow on a machine without an NVIDIA GPU), written to `results_simulated/`. `CUPO_SIMULATE=1` in the environment does the same. |

### 6.2 demo1：一段简单的 MD——"是不是同一个物理" / a simple MD run: "is it the same physics"

```bash
bash in_env.sh python demo1_simple_md.py                 # 完整：TYK2，每条路径 200 ps NPT / full: TYK2, 200 ps NPT per arm
bash in_env.sh python demo1_simple_md.py --quick         # 试跑：每条路径 4 ps，写到 results_quick/ / trial: 4 ps per arm, to results_quick/
bash in_env.sh python demo1_simple_md.py --system auto   # 小体系：苯 + 水，约 3 千原子 / the small system: benzene in water, about 3 thousand atoms
bash in_env.sh python demo1_simple_md.py --system mcl1   # JACS 集的另一个蛋白 / another protein of the JACS set
bash in_env.sh python demo1_simple_md.py --engine off    # 只跑基线 / the baseline only
bash in_env.sh python demo1_simple_md.py --help
```

**[中]**

- **目的**：用最小的例子回答两个问题：(a) 把一段普通的 OpenMM 脚本换成 cuPotential 要改哪几行（三处，见
  [第 9 节](#how)）；(b) 换完之后模拟的还是不是同一个物理。同一个体系、同一个起点，OFF 和 ON 各跑一条
  轨迹，比较温度、密度和势能。它也打印 ns/day，但**它不是速度基准**（每条路径只跑一次，顺序固定）：速度看
  demo2。
- **体系**：默认是 TIP3P 水里的 TYK2 激酶（JACS / FEP+ 基准集的八个蛋白之一，48,940 个原子），从
  `data/jacs_set/tyk2/` 读入。
- **流程**：建体系 → 在原版 OpenMM 上最小化并预平衡 20 ps（两条路径的共同起点）→ 先 OFF 后 ON，各跑 200 ps
  NPT，每 1 ps 记录一次温度、势能、体积、密度 → 用后一半轨迹算平均值和块标准误（5 个块）→ 出图。每条路径
  开跑前等 GPU 空下来，跑完再查一次。
- **用时**：由模拟长度决定（默认每条路径 200 ps，另加 20 ps 预平衡；`--quick` 每条路径 4 ps，另加 1 ps
  预平衡）；在你的 GPU 上是多久，由你自己的运行来说。每次运行把自己的用时写进 JSON。
- **它打印什么**：开头的横幅（版本、GPU、驱动、JIT 缓存设置）；`system: ...`、`prepared: ...`；每条路径一行
  `running ...` 和一行 `... done: median interval speed ... ns/day ..., temperature ... K, density ... g/mL`；
  一张 OFF / ON 的对照表；`ON minus OFF (in brackets: the difference in units of the combined block standard
  error): ...` 和怎么读它的说明；`ON/OFF speed ratio ... One run per arm, see demo2: this is not the result of
  a benchmark.`；最后是 `results saved in ...` 和 `figure saved: ...`。
- **怎么读**：`ON minus OFF` 括号里的数是"差值是合并块标准误的多少倍"。绝对值在 2 左右以内，表示在这段
  轨迹的长度上分辨不出两条路径的差别。它不证明两者相同；默认的 200 ps 是合理性检查，不是收敛的统计量。
  两条路径的随机数序列不同，逐帧不相同是正常的。
- **重跑**：直接再运行一次；每条路径开跑前会删掉它上一次留下的同名文件，JSON 重写。

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--system SPEC` | `tyk2` | `mcl1`、`thrombin`、`tyk2`、`ptp1b`、`jnk1`、`p38`、`bace`、`cdk2`、`water_100k`（读 `data/`）；`auto`（= `benzene:3.2`，约 3 千原子）；`benzene:EDGE`、`water:EDGE`（现场搭建，`EDGE` 是盒子边长 nm）；`dhfr`（OpenMM 自带的 PDB）；`pdb:FILE`（你自己的已溶剂化的 PDB）。 |
| `--engine {both,on,off}` | `both` | `both` = 先 OFF 再 ON；`off` 只跑基线（不加载插件）。 |
| `--ensemble {npt,nvt}` | `npt` | 系综。 |
| `--ps PS` | `200` | 每条路径的模拟长度 (ps)。 |
| `--report-ps PS` | `1` | 记录间隔 (ps)。 |
| `--equil-ps PS` | `20` | 在原版 OpenMM 上的预平衡长度 (ps)。 |
| `--trajectory` | 关 | 另存 ON 路径的 DCD 轨迹（`demo1_on.dcd`）。 |
| `--stock-deterministic` | 关 | 给 OFF 打开 `DeterministicForces`（NVIDIA 官方 benchmark 的设置）。 |
| `--quick` | 关 | 4 ps、每 0.4 ps 记录一次、预平衡 1 ps。 |

**[EN]**

- **Purpose**: a minimal example that answers two questions: (a) which lines of an ordinary OpenMM script
  change when it is moved to cuPotential (three, see [section 9](#how)), and (b) whether it still simulates
  the same physics afterwards. One system and one starting point; OFF and ON run one trajectory each, and
  temperature, density and potential energy are compared. It prints ns/day as well, but **it is not a speed
  benchmark** (one run per arm in a fixed order): for speed see demo2.
- **System**: by default the TYK2 kinase in TIP3P water (one of the eight proteins of the JACS / FEP+
  benchmark set, 48,940 atoms), read from `data/jacs_set/tyk2/`.
- **Steps**: build the system → minimise and equilibrate for 20 ps on stock OpenMM (the common start of both
  arms) → OFF first, then ON, 200 ps of NPT each, with temperature, potential energy, volume and density
  recorded every 1 ps → means and block standard errors (5 blocks) over the second half → the figure. Each arm
  waits for a quiet GPU before it starts and checks again afterwards.
- **Duration**: set by the simulated lengths (200 ps per arm plus 20 ps of equilibration by default; 4 ps
  per arm plus 1 ps with `--quick`); how long that takes on your GPU is for your own run to say. Every run
  writes its own durations into the JSON.
- **What it prints**: the banner (versions, GPU, driver, the JIT cache setting); `system: ...` and
  `prepared: ...`; for each arm a line `running ...` and a line
  `... done: median interval speed ... ns/day ..., temperature ... K, density ... g/mL`; a table of OFF against
  ON; `ON minus OFF (in brackets: the difference in units of the combined block standard error): ...` with a
  note on how to read it; `ON/OFF speed ratio ... One run per arm, see demo2: this is not the result of a
  benchmark.`; finally `results saved in ...` and `figure saved: ...`.
- **How to read it**: the bracketed numbers after `ON minus OFF` say how many combined block standard errors
  the difference is. About 2 or less in absolute value means that the two arms cannot be told apart at this
  run length. That does not prove them equal, and the default 200 ps are a sanity check, not converged
  statistics. The arms draw different random numbers, so they do not match frame by frame and are not meant
  to.
- **Repeating it**: simply run it again; before an arm starts, the files an earlier run of it left under the
  same names are removed, and the JSON is rewritten.

| option | default | effect |
|---|---|---|
| `--system SPEC` | `tyk2` | `mcl1`, `thrombin`, `tyk2`, `ptp1b`, `jnk1`, `p38`, `bace`, `cdk2`, `water_100k` (read from `data/`); `auto` (= `benzene:3.2`, about 3 thousand atoms); `benzene:EDGE`, `water:EDGE` (built on the spot, `EDGE` is the box edge in nm); `dhfr` (the PDB that ships with OpenMM); `pdb:FILE` (a solvated PDB of your own). |
| `--engine {both,on,off}` | `both` | `both` = OFF, then ON; `off` runs the baseline alone (the plugin is not loaded). |
| `--ensemble {npt,nvt}` | `npt` | The ensemble. |
| `--ps PS` | `200` | Production length per arm (ps). |
| `--report-ps PS` | `1` | Report interval (ps). |
| `--equil-ps PS` | `20` | Pre-equilibration on stock OpenMM (ps). |
| `--trajectory` | off | Also save a DCD trajectory of the ON arm (`demo1_on.dcd`). |
| `--stock-deterministic` | off | `DeterministicForces` for OFF (the setting of NVIDIA's official benchmark). |
| `--quick` | off | 4 ps with a record every 0.4 ps and 1 ps of pre-equilibration. |

**demo1 写出的文件 / the files demo1 writes**

| 文件 / file | 内容 / content |
|---|---|
| `demo1_simple_md.json` | 汇总：环境、体系、设置、每条路径的统计量（后一半轨迹的平均值、两种标准误）、各记录间隔的速度、GPU 状态、`disturbed`、`comparison`（ON 减 OFF 的差及其倍数）。 / The summary: environment, system, settings, the statistics of each arm (means over the second half with two standard errors), the interval speeds, the state of the GPU, `disturbed`, and `comparison` (ON minus OFF with its ratios). |
| `demo1_off.csv`, `demo1_on.csv` | 每个记录间隔一行，列是 `time_ps`、`temperature_k`、`potential_kj_mol`、`volume_nm3`、`density_g_ml`。 / One row per report interval, with the columns `time_ps`, `temperature_k`, `potential_kj_mol`, `volume_nm3` and `density_g_ml`. |
| `demo1_frames.json` | 给交互页面用的轨迹帧（蛋白体系：非水、非离子的重原子，每条路径最多 60 帧）。 / The trajectory frames for the interactive page (a protein system: the non-water, non-ion heavy atoms, at most 60 frames per arm). |
| `demo1_final_on.pdb` | ON 的最后一帧（`--engine off` 时是 `demo1_final_off.pdb`）。 / The last frame of the ON arm (`demo1_final_off.pdb` with `--engine off`). |
| `demo1_on.dcd` | ON 的轨迹，只在加了 `--trajectory` 时。 / The ON trajectory, with `--trajectory` only. |
| `demo1_simple_md.png`, `.svg`, `.csv` | 图，以及它的表格视图。 / The figure and its table view. |

### 6.3 demo2：MD 速度基准 / the MD throughput benchmark

```bash
bash in_env.sh python demo2_md_on_off.py                                         # 完整：11 个体系，NPT / full: 11 systems, NPT
bash in_env.sh python demo2_md_on_off.py --quick                                 # 试跑：两个小体系，只检查流程 / trial: two small systems, control flow only
bash in_env.sh python demo2_md_on_off.py --systems tyk2 --out results/tyk2_only  # 一次真实的小测量：只测一个蛋白 / a small real measurement: one protein
bash in_env.sh python demo2_md_on_off.py --systems tyk2,cdk2                     # 只测这两个蛋白 / these two proteins only
bash in_env.sh python demo2_md_on_off.py --ensembles nvt,npt                     # 两个系综都测 / both ensembles
bash in_env.sh python demo2_md_on_off.py --repeats 5                             # 5 x 8 = 40 块：上下界改用 p05 / p95 / 40 blocks: the bounds become p05 / p95
bash in_env.sh python demo2_md_on_off.py --help
```

**[中]**

- **目的**：三个 demo 里**速度以它为准**。对一系列真实的药物研发体系测 OFF 和 ON 的 MD 速度（ns/day），
  算出加速比，给每个结果一个判定（`clean`，或被标记并写明原因），全部写进 JSON 并画出来。
- **体系**：默认 11 个，分两组。`JACS / FEP+ benchmark set`：八个蛋白，按原子数从小到大——mcl1（20,303）、
  thrombin（38,106）、tyk2（48,940）、ptp1b（50,415）、jnk1（61,471）、p38（64,242）、bace（69,983）、
  cdk2（96,009）。`reference`：约 3 千原子的 `benzene:3.2`、OpenMM 自带的 DHFR（本机的 OpenMM 安装里有它的
  PDB 时才测）、随项目提供的 10 万原子纯水盒子 `water_100k`。默认只测 NPT。
- **怎么测的**：见[第 9 节](#how)。一句话：每个体系在原版 OpenMM 上准备一个共同起点；OFF 和 ON 按
  OFF、ON、ON、OFF、OFF、ON、ON、OFF 的顺序各测 4 次；每次测量新建 Context、预热、再计时 8 个块；所有块合在
  一起取中位数。
- **用时**：脚本开始时打印一行 `estimated duration (an estimate, not a measurement): about ... min. How it is
  computed: ...`，它只用选项算（测量的次数乘以每次测量里由选项决定的那几段）：默认选项下是 88 次测量
  （11 个体系 × 1 个系综 × 2 条路径 × 4 次重复），每次按 25 s 计（3 s 冷却、前后两次各 2 s 的安静检查、
  约 2 s 的校准块、8 个约 2 s 的计时块），合计约 37 分钟。**这是下限**：建体系、预平衡、单点对比、建
  Context、预热、等待 GPU 空闲和受干扰后的重测都没有算进去。实际用时比这个下限长多少取决于你的 GPU：
  `run_all.sh` 结尾的状态表列出每一步在你的机器上实际用了多久。`--systems tyk2` 这样的单体系测量只有 8 次
  测量，相应地更短。
- **它打印什么**：横幅；上面那行用时估计；每个体系一段——`building system ...`、`prepared: ...`、
  两行单点对比（`single point ON(Prolate) vs OFF: ...` 和
  `relative force RMSE against the converged reference ...`），然后每次测量一行
  `[i/n] NPT OFF repeat k: ... ns/day (median of 8 blocks, spread ... %, stable; first use ... s) ... quiet check: quiet`；
  被标记的结果后面跟一行 `note: this result is flagged (...) and must not be quoted without its flags.`。
  结尾是按组排的汇总表、精度一段、`verdict: <n> of <n> results are clean and <n> are flagged; <n> were requested.`、
  每个出现过的标记的解释、被标记的体系怎么重测的一条命令、`raw data: ...`、`figure saved: ...`、
  `command that repeats this run: ...`，以及一行关于许可的提醒。
- **怎么读**：只有 `clean` 为 true 的结果可以不加说明地引用；被标记的结果照样打印、照样保存，但必须连同
  标记一起看。标记和说明的含义见 [6.6](#quiet)。
- **重跑 / 补测**：没有续跑。JSON 在每次测量之后原子地重写；被打断的运行留下的文件带着 `incomplete`，不是
  完整的结果——用同一条命令从头再跑。只想重测被标记的体系：用结尾打印的那条命令（`--systems <名字>
  --repeats <N> --out <另一个目录>`），在机器安静的时候跑。
- **`--quick` 时**：预热 50 步、每次测量 2 块、每块 200 步、2 对重复、预平衡 1 ps、不冷却，只测两个小体系。
  `unstable`、`noisy` 这两条规则是按默认的块长定的，这里判的却是两个 200 步的块，所以 `--quick` 的结果带不带
  标记都不说明什么；不管有没有标记，它们都不是测量结果，JSON 里 `settings.quick` 为 true。`--quick` 时开头的
  那一行不是用时估计，而是 `estimated duration: no estimate. With --min-block-s not above 0 ...`；每次测量那
  一行里可能是 `GPU under load: n/a C, n/a W, n/a % util, n/a MHz`（计时窗口里落进的遥测读数不到两次时）。

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--systems LIST` | 上面的 11 个 | 逗号分隔：`mcl1`、`thrombin`、`tyk2`、`ptp1b`、`jnk1`、`p38`、`bace`、`cdk2`、`water_100k`、`benzene:EDGE`、`water:EDGE`、`dhfr`、`apoa1`、`pdb:FILE`。 |
| `--ensembles LIST` | `npt` | `nvt`、`npt` 或两者（逗号分隔）。 |
| `--repeats N` | `4` | 每个体系、每个系综测几对 OFF/ON（ABBA 顺序；偶数对时线性漂移正好抵消）。 |
| `--warmup N` | `500` | 不计时的预热步数（至少 50）。 |
| `--block N` | `3000` | 每个计时块的最少步数。 |
| `--min-blocks N` | `8` | 每次测量的计时块数（固定；至少 2）。一条路径的池子有 `--repeats` × `--min-blocks` 块：达到 40 块时上下界用 p05 / p95，不足时用最小值 / 最大值。 |
| `--min-block-s 秒` | `2` | 每个计时块大约持续多久（步数不够时自动加大）；`0` = 固定 `--block` 步，即官方的做法。 |
| `--equil-ps PS` | `20` | 在原版 OpenMM 上的预平衡 (ps)。 |
| `--cooldown-s 秒` | `3` | 每次测量之前的停顿。 |
| `--stock-deterministic` | 关 | 给 OFF 打开 `DeterministicForces`（官方 benchmark 的设置）。 |
| `--max-atoms N` | `450000` | 跳过更大的体系。 |
| `--theme {light,dark}` | `light` | 图的主题。 |
| `--quick` | 关 | 见上。 |

**[EN]**

- **Purpose**: of the three demos, this is **the one whose speeds count**. For a series of real
  drug-discovery systems it measures the MD throughput (ns/day) of OFF and of ON, derives the speedup, gives
  every result a verdict (`clean`, or flagged together with the reasons), writes everything into a JSON and
  draws it.
- **Systems**: 11 by default, in two groups. `JACS / FEP+ benchmark set`: the eight proteins by atom count --
  mcl1 (20,303), thrombin (38,106), tyk2 (48,940), ptp1b (50,415), jnk1 (61,471), p38 (64,242), bace (69,983),
  cdk2 (96,009). `reference`: `benzene:3.2` of about 3 thousand atoms, OpenMM's own DHFR (measured only when
  its PDB ships with the local OpenMM installation) and `water_100k`, the 100k-atom box of pure water that
  ships with the project. Only NPT is measured by default.
- **How it is measured**: see [section 9](#how). In one sentence: every system gets one common start prepared
  on stock OpenMM; OFF and ON are measured 4 times each in the order OFF, ON, ON, OFF, OFF, ON, ON, OFF; every
  measurement builds a fresh Context, warms up and then times 8 blocks; all blocks are pooled and the median
  is taken.
- **Duration**: when it starts, the script prints a line `estimated duration (an estimate, not a
  measurement): about ... min. How it is computed: ...`, computed from the options alone (the number of
  measurements times the parts of a measurement that the options determine): with the default options that
  is 88 measurements (11 systems × 1 ensemble × 2 arms × 4 repeats), each counted as 25 s (3 s of cool-down,
  two quiet checks of 2 s, a calibration block of about 2 s and 8 timed blocks of about 2 s), about 37
  minutes in all. **It is a lower bound**: building the systems, the pre-equilibration, the single-point
  comparisons, Context creation, warm-up, any waiting for a quiet GPU and every measurement repeated because
  it was disturbed are not in it. How far the real duration exceeds this lower bound depends on your GPU: the
  status table at the end of `run_all.sh` lists how long every step really took on your machine. A
  single-system measurement such as `--systems tyk2` has 8 measurements only and is correspondingly shorter.
- **What it prints**: the banner; the estimate line above; one section per system -- `building system ...`,
  `prepared: ...`, two single-point lines (`single point ON(Prolate) vs OFF: ...` and
  `relative force RMSE against the converged reference ...`), then one line per measurement,
  `[i/n] NPT OFF repeat k: ... ns/day (median of 8 blocks, spread ... %, stable; first use ... s) ... quiet check: quiet`;
  a flagged result is followed by `note: this result is flagged (...) and must not be quoted without its flags.`
  At the end: the summary table by group, the accuracy paragraph,
  `verdict: <n> of <n> results are clean and <n> are flagged; <n> were requested.`, an explanation of every
  flag that occurred, one command that measures the flagged systems again, `raw data: ...`,
  `figure saved: ...`, `command that repeats this run: ...` and one line reminding you of the licence.
- **How to read it**: only a result whose `clean` is true may be quoted without a caveat; a flagged result is
  still printed and still stored, and has to be read together with its flags. [6.6](#quiet) explains flags and
  notes.
- **Repeating it**: there is no resume. The JSON is rewritten atomically after every measurement; the file an
  interrupted run leaves behind carries `incomplete` and is not a complete result -- start over with the same
  command. To measure only the flagged systems again, use the command printed at the end
  (`--systems <names> --repeats <N> --out <another directory>`) at a time when the machine is quiet.
- **With `--quick`**: 50 warm-up steps, 2 blocks of 200 steps per measurement, 2 repeats, 1 ps of
  equilibration, no cool-down, two small systems only. The rules `unstable` and `noisy` are made for the
  default block length and here judge two blocks of 200 steps, so on a result of `--quick` a flag, or the
  lack of one, says nothing. Flagged or not,
  they are not measurements; the JSON marks them with `settings.quick` = true. With `--quick` the line at
  the start is not an estimate but `estimated duration: no estimate. With --min-block-s not above 0 ...`,
  and the line of a measurement may show `GPU under load: n/a C, n/a W, n/a % util, n/a MHz` (when fewer
  than two telemetry readings fall inside its timed window).

| option | default | effect |
|---|---|---|
| `--systems LIST` | the 11 above | Comma separated: `mcl1`, `thrombin`, `tyk2`, `ptp1b`, `jnk1`, `p38`, `bace`, `cdk2`, `water_100k`, `benzene:EDGE`, `water:EDGE`, `dhfr`, `apoa1`, `pdb:FILE`. |
| `--ensembles LIST` | `npt` | `nvt`, `npt` or both (comma separated). |
| `--repeats N` | `4` | OFF/ON pairs per system and ensemble (ABBA order; an even number cancels a linear drift exactly). |
| `--warmup N` | `500` | Untimed warm-up steps (at least 50). |
| `--block N` | `3000` | The least number of steps of a timed block. |
| `--min-blocks N` | `8` | Timed blocks per measurement (a fixed number; at least 2). The pool of an arm holds `--repeats` × `--min-blocks` blocks: from 40 blocks on its bounds are p05 / p95, below that the minimum / maximum. |
| `--min-block-s SECONDS` | `2` | About how long a timed block lasts (the block is lengthened when needed); `0` = a fixed `--block` steps, as upstream does. |
| `--equil-ps PS` | `20` | Pre-equilibration on stock OpenMM (ps). |
| `--cooldown-s SECONDS` | `3` | The pause before every measurement. |
| `--stock-deterministic` | off | `DeterministicForces` for OFF (the setting of the official benchmark). |
| `--max-atoms N` | `450000` | Skip larger systems. |
| `--theme {light,dark}` | `light` | The theme of the figure. |
| `--quick` | off | See above. |

**demo2 写出的文件 / the files demo2 writes**

| 文件 / file | 内容 / content |
|---|---|
| `demo2_md_on_off.json` | 全部结果：`environment`、`settings`（含测量顺序、标记的阈值、复现命令）、`summary`（`n_requested`、`n_runs`、`n_clean`、`n_flagged`）、`systems`（每个体系：`group`、`n_atoms`、共同起点、`accuracy`、每个系综一项 `runs`，其中有 `off`、`on`、`speedup` 及其包络、`flags`、`notes`、`clean`）。运行中或被打断时另有 `incomplete`。 / Every result: `environment`, `settings` (with the order of the measurements, the thresholds of the flags and the reproducer), `summary` (`n_requested`, `n_runs`, `n_clean`, `n_flagged`) and `systems` (for each: `group`, `n_atoms`, the common start, `accuracy`, and one item per ensemble under `runs` holding `off`, `on`, `speedup` with its envelope, `flags`, `notes` and `clean`). While running, or after an interruption, also `incomplete`. |
| `demo2_md_on_off.png`, `.svg`, `.csv` | 图，以及它的表格视图。 / The figure and its table view. |

### 6.4 demo3：蛋白-配体相对结合自由能 / a protein-ligand relative binding free energy

```bash
bash in_env.sh python demo3_fep_on_off.py                          # 完整：TYK2，两支，11 窗口 x 100 ps / full: TYK2, both legs, 11 windows x 100 ps
bash in_env.sh python demo3_fep_on_off.py --quick                  # 试跑：5 窗口 x 4 ps，只检查流程 / trial: 5 windows x 4 ps, control flow only
bash in_env.sh python demo3_fep_on_off.py --quick --edge benzene_toluene --out results_quick/toy_edge   # 最小的试跑：苯 -> 甲苯 / the smallest trial: benzene -> toluene
bash in_env.sh python demo3_fep_on_off.py --legs solvent           # 只算溶剂那一支 / the solvent leg only
bash in_env.sh python demo3_fep_on_off.py --legs complex           # 只算复合物那一支 / the complex leg only
bash in_env.sh python demo3_fep_on_off.py --prod-ps 500            # 每窗口 500 ps / 500 ps per window
bash in_env.sh python demo3_fep_on_off.py --help
```

**[中]**

- **目的**：demo2 量的是普通 MD 的速度。药物研发真正要算的是两个配体对同一个蛋白的相对结合自由能
  （FEP）：用了插件，自由能还一样吗？从开始到拿到结果要等多久？
- **体系**：TYK2 激酶上的 ejm_31 → ejm_42（乙酰胺变成丙酰胺：一个氢换成一个甲基），FEP+ / JACS 基准集里的
  一条边。相对结合自由能来自热力学循环的两支：`ddG_bind = dG(complex) − dG(solvent)`。
  - **complex（蛋白-配体）**：`data/tyk2_rbfe/` 里冻结的体系，34,082 个原子，菱形十二面体盒子，随
    cuPotential v0.3.5 的源码发布；本脚本不重建它，只配上 OpenFE 默认的 lambda 日程。
  - **solvent（水里的配体）**：用 OpenFE 把同一个数据集的两个配体搭进水盒子（坐标、AM1-BCC 电荷、原子映射
    都用数据集自带的），约 3.7 千个原子。
  - 两支都用 OpenFE 的默认值：298.15 K、1 bar、4 fs、11 个 lambda 窗口。实验值：
    `−9.78 − (−9.54) = −0.24 kcal/mol`（数据集 `openfe-benchmarks` 自带的实验结合自由能）。
- **流程**（每一支）：搭建 → 每个窗口在原版 OpenMM 上平衡 20 ps（两路共用的起点）→ **哈密顿量检查**：同一
  组坐标、全部 lambda 状态上比较 ON 和 OFF 的单点能量和力 → 采样：两路逐窗口交替，每个窗口 100 ps，每 1 ps
  把构型在全部 11 个状态下重算一遍能量 → MBAR（dG、重叠矩阵、自由能剖面、前向 / 反向收敛性）→ 报告和图。
  两支都有自由能时再写结合自由能的汇总并和实验比较。
- **用时**：三个 demo 里采样最多的一个（两支 × 两路 × 11 个窗口）。组成：每一路在每一支里的一次性开销
  （建 Context、第一次使用、第一遍能量重算）、两路各窗口的热身（`--thermal-warmup-s`，默认每窗口 10 s）、
  采样和能量重算，以及哈密顿量检查（它另建 ON Context）。每次运行把两路各部分的用时写进 JSON 的
  `time_to_solution`；每一部分在你的 GPU 上有多大，看你自己的结果。
- **它打印什么**：横幅；每一支一段——`leg 1 of 2: complex (--edge tyk2)`、体系的一行描述（原子数、窗口数、
  映射的原子数）、`equilibrating every window ...`、哈密顿量检查的表（每个 lambda 一行，行尾是 `ok` 或
  `OUTSIDE LIMITS`）、`ON: the Context this leg shares was built in window 1 (...)`、每个窗口一行
  `window i/11  lambda ...   OFF ... ns/day (...)   ON ... ns/day (...)`、MBAR 的结果和两路对比；最后是结合
  自由能的汇总（两路的 `ddG_bind`、实验值、ON 减 OFF）。
- **怎么读**：这是**一条边**、默认每个窗口只采 100 ps。它是 ON 和 OFF 的对比，加上和实验值的合理性检查，
  **不是收敛的预测**。哈密顿量检查的行尾出现 `OUTSIDE LIMITS` 时：ON 的速度仍然可以看，但它的自由能不可信
  （见[第 12 节](#troubleshooting)）。自由能显示为 `n/a` / JSON 里是 `null`：MBAR 给不出数（相邻窗口没有
  重叠，或样本太少——`--quick` 每个窗口只采 4 ps）。
- **中断之后**：**用同一条命令再运行一次即续跑**。每个窗口之后都存盘；输出目录里的 `demo3_fep.running` 是
  "一次运行进行中"的标记，同一条命令凭它认出自己是那次运行的延续，已经采完的（引擎，窗口）不再重采，已经
  完成的那一支也不再重算。正常结束的运行不留标记，同一条命令再运行就是一次新的测量。
- **怎么停下一次运行**：按 Ctrl+C。平衡和采样期间它照常停下运行（退出码 130），结尾通常是一段 Python 的
  Traceback，最后一行是 `KeyboardInterrupt`——这是预期的。**哈密顿量检查期间，请等那张表打印完**（每个
  lambda 一行，最后一行是 lambda 1.00）再按 Ctrl+C；或者在另一个终端里执行
  `pkill -INT -f demo3_fep_on_off.py`（也在表打印完之后），还不停时用
  `pkill -KILL -f demo3_fep_on_off.py`。之后用同一条命令再运行：已经采完的窗口不重采；一个
  窗口都还没采完的那一支从头开始，并打印一行说明（`... it cannot be resumed from; the leg starts afresh`）。
- **`--contexts`**：`shared`（默认）每一路在每一支里只建一个 Context，逐个窗口换上那个窗口的 lambda 参数、
  坐标、速度和盒子，一次性开销只付一次；`per-window` 每个窗口新建一个（每个窗口都付一次）。原因见
  [第 9 节](#how)。

| 选项 | 默认值 | 作用 |
|---|---|---|
| `--edge {tyk2,benzene_toluene}` | `tyk2` | 算哪条边。`benzene_toluene` 是苯 → 甲苯的小体系（只有溶剂一支，约 3.7 千原子），用来在小体系上把流程走一遍；它没有结合自由能。 |
| `--legs LIST` | 这条边的全部各支 | `complex`、`solvent`，逗号分隔。只算一支时，另一支的结果已经在输出目录里的话，汇总照样写出。 |
| `--contexts {shared,per-window}` | `shared` | Context 的用法（见上）。 |
| `--windows N` | `11` | lambda 窗口数（至少 2）。 |
| `--equil-ps PS` | `20` | 每个窗口在原版 OpenMM 上的平衡 (ps)。 |
| `--prod-ps PS` | `100` | 每个窗口、每种引擎的采样长度 (ps)。 |
| `--sample-ps PS` | `1` | 能量重算的间隔 (ps)。 |
| `--warmup N` | `500` | 每个窗口不计时的预热步数。 |
| `--thermal-warmup-s 秒` | `10` | 计时循环之前两路都跑的、不计时的动力学的长度，让两路从同样的 GPU 状态起跑；`0` = 不跑。 |
| `--engines LIST` | `off,on` | `off`、`on` 或两者。 |
| `--method {prolate,pme}` | `prolate` | ON 的静电分裂：`prolate`（插件的默认）或 `pme`。 |
| `--padding-nm NM` | `1.7` | 溶剂那一支的水层厚度；1.7 → 约 3.4 nm 的盒子。 |
| `--charges {auto,am1bcc,nagl}` | `auto` | 只对 `--edge benzene_toluene`：配体电荷的算法。`tyk2` 用数据集自带的电荷。 |
| `--mask {auto,flags,classes}` | `auto` | 融合表达式里相互作用组掩码的写法；`auto` = 官方转换器的规则。 |
| `--openfe-protocol {none,off,on,both}` | `none` | 实验性：溶剂那一支另外跑 OpenFE 自带的副本交换协议（`--openfe-prod-ps` 默认 50，`--openfe-equil-ps` 默认 10）。 |
| `--theme {light,dark}` | `light` | 图的主题。 |
| `--quick` | 关 | 5 个窗口、平衡 1 ps、采样 4 ps、每 0.4 ps 重算一次、预热 50 步、热身 1 s。 |

**[EN]**

- **Purpose**: demo2 measures the throughput of plain MD. What drug discovery really computes is the relative
  binding free energy of two ligands to one protein (FEP): is the free energy still the same with the plugin,
  and how long does one wait from start to result?
- **System**: ejm_31 → ejm_42 on the TYK2 kinase (an acetamide becomes a propanamide: one hydrogen is
  replaced by a methyl group), an edge of the FEP+ / JACS benchmark set. The relative binding free energy
  comes from the two legs of a thermodynamic cycle: `ddG_bind = dG(complex) − dG(solvent)`.
  - **complex (protein-ligand)**: the frozen system in `data/tyk2_rbfe/`, 34,082 atoms in a rhombic
    dodecahedron, which ships with the cuPotential v0.3.5 source; the script does not rebuild it and only adds
    OpenFE's default lambda schedule.
  - **solvent (the ligand in water)**: OpenFE sets the two ligands of the same dataset up in a water box
    (coordinates, AM1-BCC charges and atom map are those of the dataset), about 3.7 thousand atoms.
  - Both legs use OpenFE's defaults: 298.15 K, 1 bar, 4 fs, 11 lambda windows. The experimental value is
    `−9.78 − (−9.54) = −0.24 kcal/mol` (the experimental binding free energies that come with the dataset
    `openfe-benchmarks`).
- **Steps** (for each leg): build → every window is equilibrated for 20 ps on stock OpenMM (the start both
  arms share) → **the Hamiltonian check**: single-point energy and forces of ON against OFF at one set of
  coordinates in every lambda state → sampling: the two arms alternate window by window, 100 ps per window,
  and every 1 ps the configuration is re-evaluated in all 11 states → MBAR (dG, overlap matrix, free energy
  profile, forward / reverse convergence) → the report and the figure. When both legs have a free energy, the
  binding summary is written and compared with experiment.
- **Duration**: the demo with the most sampling of the three (two legs × two arms × 11 windows). It is made
  up of the one-off cost of each arm in each leg (Context creation, first use, first energy sweep), the
  thermal warm-up of both arms in every window (`--thermal-warmup-s`, 10 s per window by default), the
  sampling with its energy sweeps, and the Hamiltonian check (which builds ON Contexts of its own). Every run
  writes the duration of each part, for both arms, into `time_to_solution` of the JSON; how large each part
  is on your GPU is for your own results to say.
- **What it prints**: the banner; one section per leg -- `leg 1 of 2: complex (--edge tyk2)`, a one-line
  description of the system (atoms, windows, mapped atoms), `equilibrating every window ...`, the table of the
  Hamiltonian check (one row per lambda, ending in `ok` or `OUTSIDE LIMITS`),
  `ON: the Context this leg shares was built in window 1 (...)`, one line per window
  `window i/11  lambda ...   OFF ... ns/day (...)   ON ... ns/day (...)`, the MBAR results and the comparison
  of the two arms; finally the binding summary (`ddG_bind` of both arms, the experimental value, ON minus
  OFF).
- **How to read it**: this is **one edge**, with only 100 ps sampled per window by default. It is a comparison
  of ON with OFF plus a plausibility check against experiment, **not a converged prediction**. When a row of
  the Hamiltonian check ends in `OUTSIDE LIMITS`: the speed of ON can still be looked at, but its free energy
  cannot be trusted (see [section 12](#troubleshooting)). A free energy shown as `n/a` / `null` in the JSON:
  MBAR could not give a number (no overlap between neighbouring windows, or too few samples; `--quick`
  samples only 4 ps per window).
- **After an interruption**: **run the same command again and it resumes**. Progress is saved after every
  window; `demo3_fep.running` in the output directory marks a run in progress, by which the same command
  recognises itself as the continuation of that run; the (engine, window) pairs that are finished are not
  sampled again, and a leg that was finished is not computed again. A run that ended normally leaves no
  marker, and the same command again is a measurement of its own.
- **How to stop a run**: press Ctrl+C. During equilibration and sampling it stops the run as usual (exit
  status 130), usually ending in a Python traceback whose last line is `KeyboardInterrupt`, which is
  expected. **During the Hamiltonian check, press Ctrl+C once its table is complete** (one row per lambda,
  the last one being lambda 1.00), or stop the run from
  another terminal with `pkill -INT -f demo3_fep_on_off.py` (likewise after the table is complete) and with
  `pkill -KILL -f demo3_fep_on_off.py` if it still runs. Then run the same command again: windows that
  are finished are not sampled again; a leg without a single finished window starts afresh and says so in
  one line (`... it cannot be resumed from; the leg starts afresh`).
- **`--contexts`**: with `shared` (the default) an arm builds one Context per leg and gives it, window by
  window, that window's lambda parameters, positions, velocities and box, so the one-off cost is paid once;
  with `per-window` every window gets a new Context (and pays it every time). [Section 9](#how) says why.

| option | default | effect |
|---|---|---|
| `--edge {tyk2,benzene_toluene}` | `tyk2` | The edge. `benzene_toluene` is the small benzene → toluene system (a solvent leg only, about 3.7 thousand atoms), for taking the procedure through on a small system; it has no binding free energy. |
| `--legs LIST` | every leg of the edge | `complex`, `solvent`, comma separated. With one leg alone the summary is still written when the result of the other leg is in the output directory already. |
| `--contexts {shared,per-window}` | `shared` | How Contexts are used (see above). |
| `--windows N` | `11` | Number of lambda windows (at least 2). |
| `--equil-ps PS` | `20` | Per-window equilibration on stock OpenMM (ps). |
| `--prod-ps PS` | `100` | Production per window and engine (ps). |
| `--sample-ps PS` | `1` | Interval between energy re-evaluations (ps). |
| `--warmup N` | `500` | Untimed warm-up steps per window. |
| `--thermal-warmup-s SECONDS` | `10` | Untimed dynamics both arms run before the timed loop, so that both start from the same state of the GPU; `0` = none. |
| `--engines LIST` | `off,on` | `off`, `on` or both. |
| `--method {prolate,pme}` | `prolate` | The electrostatics splitting of the ON arm: `prolate` (the plugin's default) or `pme`. |
| `--padding-nm NM` | `1.7` | Solvent padding of the solvent leg; 1.7 → a box of about 3.4 nm. |
| `--charges {auto,am1bcc,nagl}` | `auto` | `--edge benzene_toluene` only: how the ligand charges are computed. `tyk2` keeps the charges of the dataset. |
| `--mask {auto,flags,classes}` | `auto` | The form of the interaction-group mask in the fused expression; `auto` = the rule of the official converter. |
| `--openfe-protocol {none,off,on,both}` | `none` | Experimental: also run OpenFE's own replica-exchange protocol for the solvent leg (`--openfe-prod-ps` defaults to 50, `--openfe-equil-ps` to 10). |
| `--theme {light,dark}` | `light` | The theme of the figure. |
| `--quick` | off | 5 windows, 1 ps of equilibration, 4 ps of production, a re-evaluation every 0.4 ps, 50 warm-up steps, 1 s of thermal warm-up. |

**demo3 写出的文件 / the files demo3 writes**（`<leg>` = `complex` 或 / or `solvent`）

| 文件 / file | 内容 / content |
|---|---|
| `demo3_fep_<leg>.json` | 这一支的全部结果和运行环境：`stage`、`contexts`、每一路每个窗口的记录、哈密顿量检查、MBAR 的结果、`comparison`（只用两路都干净的窗口；其中 `time_to_solution` 是实测的总时间和两种 Context 用法下的盈亏平衡点）、`recorded_problems`。 / Every result of the leg and the environment: `stage`, `contexts`, the record of every window of each arm, the Hamiltonian check, the MBAR results, `comparison` (built from windows that are clean in both arms only; its `time_to_solution` holds the measured totals and the break-evens of both ways of using Contexts) and `recorded_problems`. |
| `demo3_u_kn_<leg>_off.npy`, `demo3_u_kn_<leg>_on.npy` | 约化势，float64，形状（窗口，样本，状态），单位 kT：可以拿去自己做 MBAR。 / The reduced potentials, float64, shape (windows, samples, states), in units of kT: the input for an MBAR analysis of your own. |
| `demo3_fep_<leg>.png`, `.svg`, `.csv` | 这一支的图和它的表格视图。 / The figure of the leg and its table view. |
| `demo3_fep_binding.json` | 两支都有自由能时：两路各自的 `ddg_bind_kcal_mol` 及其标准误、实验值、ON 减 OFF、两个配体的结构。 / When both legs have a free energy: `ddg_bind_kcal_mol` of each arm with its standard error, the experimental value, ON minus OFF, and the structures of the two ligands. |
| `demo3_fep_binding.png`, `.svg`, `.csv` | 结合自由能汇总的图和表格视图。 / The figure and the table view of the binding summary. |
| `demo3_fep.running`, `demo3_u_kn_<leg>_<off\|on>_partial.npy` | 只在运行中或被打断之后存在：进行中的标记，和已采完窗口的约化势。续跑靠它们；正常结束时标记被删掉。 / Present only while a run is in progress or after an interruption: the marker of a run in progress and the reduced potentials of the finished windows. A resume relies on them; the marker is removed at a normal end. |

<a id="run-all"></a>

### 6.5 `run_all.sh`：一条命令全部跑完 / everything in one command

```bash
bash in_env.sh bash run_all.sh               # 完整的测量，写到 results/ / the full measurement, to results/
bash in_env.sh bash run_all.sh --quick       # 极短的流程检查，写到 results_quick/ / the very short control-flow check, to results_quick/
bash in_env.sh bash run_all.sh --help
```

**[中]** 它依次做：(0) `check_env.py`（退出码非 0 就停在这里，不运行 demo）→ (1) demo1 → (2) demo2 → (3)
demo3 → (4) `plot_on_off.py <输出目录>` 把图重画一遍 → (5) `report_results.py <输出目录>` 把结果写成文字
报告 `<输出目录>/REPORT.md`；完整的测量（输出目录是默认的 `results/`，不加 `--quick` / `--simulate`）另外在
项目根目录留一份一模一样的 `RESULTS.local.md`（[7.3](#results)）→ (6) 一张状态表 → (7) PATH 上有 `node`、
并且这次运行至少写出了一个结果文件时，给出构建页面的那一条命令（它自己不构建页面；`--quick` /
`--simulate` 时再加两行以 `!!` 开头的提醒）。三个 demo 互相独立：前一个没跑成，后一个照常运行。它只接受
三个 demo 共有的选项（6.1 的那张表）；别的选项（demo2 的 `--repeats`、demo3 的 `--prod-ps` 等）请直接运行
对应的 demo。

**状态表**每个 demo 一行：`exit`（退出码）、`result file`（`written` = 本次运行写的；
`from an earlier run` = 文件比本次运行旧；`missing`；`unreadable`）、`outcome`（`complete` /
`completed, error or refusal recorded` / `CRASH`），下面缩进的几行是从它的结果 JSON 里读出来的字段。表的末尾
是本脚本量到的每一步的墙上时间（整秒），这就是完整流程在**你的机器上**的实测用时。表里没有一个数是
`run_all.sh` 自己算出来的。

**`run_all.sh` 的退出码**：`0` = 三个 demo 都以 0 结束，并且各自的结果文件是本次运行写的、里面有 ON 的结果；
`3` = 没有 demo 崩溃，但至少一个以 3 结束（结果是最终的，不要重跑）；`1` = 其他失败（解释器不可用、体检
没过、某个 demo 崩溃……）；`2` = 选项不认识。重画图和写报告这两步不参与退出码：哪一步没成只打印出来
（写报告没成时是一行 `report / 报告: not written ...`），测量结果已经在 JSON 里了，图和报告随时可以用
[第 7 节](#results)的命令重新生成。

**[EN]** In order it runs: (0) `check_env.py` (a non-zero exit stops it right there, without any demo) → (1)
demo1 → (2) demo2 → (3) demo3 → (4) `plot_on_off.py <output directory>`, which redraws the figures → (5)
`report_results.py <output directory>`, which writes the results up as the report
`<output directory>/REPORT.md`; the full measurement (the default `results/` as output directory, neither
`--quick` nor `--simulate`) also leaves an identical copy, `RESULTS.local.md`, in the project root
([7.3](#results)) → (6) a status table → (7) with `node` on PATH and at least one result file written by
this run, the one command that builds the page (it does not build the page itself; with `--quick` /
`--simulate` two reminder lines starting with `!!` follow). The three demos are independent: when one does
not make it, the next one still runs. Only the options all three demos share are accepted (the table in
6.1); for the others (`--repeats` of demo2, `--prod-ps` of demo3 and so on) run that demo directly.

**The status table** has one row per demo: `exit` (the exit status), `result file` (`written` = by this run;
`from an earlier run` = the file is older than this run; `missing`; `unreadable`), `outcome` (`complete` /
`completed, error or refusal recorded` / `CRASH`), and the indented lines below it are fields read from its
result JSON. The table ends with the wall time this script measured for every step (whole seconds), which is
the measured duration of the complete sequence **on your machine**. No number of the table is computed by
`run_all.sh` itself.

**Exit status of `run_all.sh`**: `0` = all three demos exited with 0, and each result file was written by
this run and holds an ON result; `3` = no demo crashed but at least one ended with 3 (the results are final;
do not repeat the run); `1` = any other failure (no usable interpreter, the check failed, a demo crashed,
...); `2` = an unknown option. The redraw and the report have no part in the exit status: when one of them
does not succeed it is only printed (for the report that is one line, `report / 报告: not written ...`); the
measurements are in the JSON files by then, and figures and report can be produced again at any time with
the commands of [section 7](#results).

<a id="quiet"></a>

### 6.6 测量时要注意的：安静的 GPU、标记和说明 / What to watch out for: a quiet GPU, flags and notes

**[中]**

- **为什么 GPU 必须安静**：另一个任务在同一块 GPU 上计算时测到的速度没有意义——两个任务分享同一块 GPU，
  量到的就不再是这个体系自己的速度。所以测量期间不要用这块 GPU 做别的事：不要同时跑另一个 demo、训练任务、带 GPU 加速的
  视频或游戏；浏览器里的 WebGL 页面（包括本项目的 Workbench 页面）也请先关掉。CPU 也算：不要同时跑测试套件
  或别的重活。笔记本请接上电源，并且不要让 Windows 在运行期间睡眠。
- **安静检查和等待**：每次测量之前，demo 在本进程没有 Context 的时候读几次 `nvidia-smi`；GPU 利用率超过
  15 % 就算"有别的任务"。这时它等，一次最多 `--wait-quiet-s`（默认 900 s，即 15 分钟），一个 demo 进程合计
  最多 `--max-total-wait-s`（默认 1800 s，即 30 分钟）。**所以开头看起来"卡住"不一定是出了问题**：终端里会有
  一行 `something else is using the GPU (... MiB in use, ... % utilisation); waiting up to ... s for it to
  become quiet (... s left in the wait budget of this process) ...`。预算用完之后不再等，测量照常进行并被
  标记。测量结束、Context 释放之后再查一次。不想等：`--wait-quiet-s 0`（只标记）。
- **受干扰的测量怎么处理**：demo1 只标记（`disturbed`）；demo2 把这次测量作废重测，最多再测 2 次；demo3 把
  这个窗口重采，最多再采 2 次。等待预算用完之后都不再重测，只标记。
- **demo2 的标记（flags）**：每个结果带 `flags = {"off": [...], "on": [...], "run": [...]}` 和 `clean`（一个
  标记都没有时为 true）。**标记不改变任何数字；它说的是这个数是在什么条件下测到的。**

  | 标记 | 条件（阈值是代码里的常数，也写在 JSON 的 `settings.flag_thresholds` 里） |
  |---|---|
  | `disturbed` | 某次重复的前后检查看到 GPU 上有别的任务（利用率 > 15 %）。 |
  | `quiet_check_unavailable` | 安静检查做不了（`nvidia-smi` 没有回答）。 |
  | `unstable` | 某次重复的最后两个计时块相差超过 5 %。 |
  | `repeats_disagree` | 各次重复的中位数之间，(最大 − 最小) / 中位数 超过 10 %。 |
  | `noisy` | 一次重复内部各计时块之间，(最大 − 最小) / 中位数 超过 10 %。 |
  | `cpu_contention` | 某次重复开始时，主机的 CPU 探针比本进程此前最快的一次慢了 1.3 倍以上。 |
  | `non_finite` | 某次重复结束时势能不是有限的数，或某个计时块不是有限的数。 |
  | `missing_arm`（结果的标记） | 两条路径只有一条有数据（这时没有加速比）。 |
- **demo2 的说明（notes）**：`clock_mismatch`——ON 和 OFF 的 GPU 时钟中位数之比偏离 1 超过 5 %。**说明不是
  标记**，不影响 `clean`；它提醒你这个加速比里含有两条路径时钟不同的成分。
- **笔记本上这些标记和说明是为什么准备的**：处在功耗或温度上限的 GPU，负载下的时钟会低于设定值
  （`upstream/tests/gpu_clocks.py` 的说法："A lock is a ceiling, not a floor: under load a card at its power or
  temperature limit runs below it"）；ON 和 OFF 是不同的负载，两条路径的时钟也就可能不同，`clock_mismatch`
  这条说明就是为此设的。后台程序、Windows 一侧的活动、WSL2 的调度也可能让计时块彼此不一致，`noisy`、
  `unstable`、`cpu_contention` 就是用来指出这种情况的。官方的 benchmark 用 `sudo nvidia-smi -lgc / -lmc` 锁住
  GPU 时钟，本项目没有锁，而是把每次重复的时钟、功耗、温度和降频标志位都记录下来。你的机器上会不会被标记、
  有多少，看你自己的结果；本项目只在一台笔记本上开发，没有在别的机器上运行过。
- **被标记了怎么办**：先读标记。`disturbed`、`unstable`、`repeats_disagree`、`noisy`、`cpu_contention` 说的是
  测量时的环境，换一个安静的时刻重测可能就干净了：demo2 结尾打印了只重测这些体系的命令。`missing_arm`、
  `non_finite` 说的是那一路没有可用的数：看 JSON 里的 `errors` / `refusals`。

**[EN]**

- **Why the GPU has to be quiet**: a speed measured while another job computes on the same GPU means nothing
  -- two jobs share the GPU, and what is measured is no longer the speed of this system alone. So do not
  use this GPU for anything else during a measurement: no second demo, no training job, no GPU-accelerated
  video or game; close WebGL pages in the browser as well (the Workbench page of this project included). The
  CPU counts too: do not run the test suite or other heavy work next to it. Keep a laptop on mains power and
  keep Windows from going to sleep while it runs.
- **The quiet check and the wait**: before every measurement, while the process holds no Context, a demo
  takes a few readings of `nvidia-smi`; a GPU utilisation above 15 % counts as "another job". It then waits,
  for at most `--wait-quiet-s` at a time (900 s by default, i.e. 15 minutes) and for at most
  `--max-total-wait-s` per demo process in total (1800 s by default, i.e. 30 minutes). **A start that looks
  stuck is therefore not necessarily a problem**: the terminal shows a line
  `something else is using the GPU (... MiB in use, ... % utilisation); waiting up to ... s for it to become
  quiet (... s left in the wait budget of this process) ...`. Once the budget is used up there is no more
  waiting; measurements go ahead and are flagged. The GPU is checked again when a measurement has ended and
  its Context is released. To skip the waiting: `--wait-quiet-s 0` (flag only).
- **What happens to a disturbed measurement**: demo1 only flags it (`disturbed`); demo2 voids it and measures
  again, at most 2 more times; demo3 samples the window again, at most 2 more times. With the wait budget used
  up nothing is repeated any more, only flagged.
- **The flags of demo2**: every result carries `flags = {"off": [...], "on": [...], "run": [...]}` and `clean`
  (true when there is not one flag). **A flag changes no number; it says under which conditions the number was
  measured.**

  | flag | condition (the thresholds are constants of the code and are recorded in `settings.flag_thresholds` of the JSON) |
  |---|---|
  | `disturbed` | A repeat had a foreign load on the GPU before or after it (utilisation > 15 %). |
  | `quiet_check_unavailable` | The quiet check could not be made (no answer from `nvidia-smi`). |
  | `unstable` | The last two timed blocks of a repeat differ by more than 5 %. |
  | `repeats_disagree` | (max − min) / median of the repeats' medians is above 10 %. |
  | `noisy` | (max − min) / median over the timed blocks of one repeat is above 10 %. |
  | `cpu_contention` | A repeat started with a CPU canary more than 1.3 times slower than the fastest one of this process up to then. |
  | `non_finite` | A repeat ended with a non-finite potential energy, or a timed block is not a finite number. |
  | `missing_arm` (a flag of the result) | Only one of the two arms has data (there is no speedup then). |
- **The notes of demo2**: `clock_mismatch` -- the ratio of the median GPU clocks of ON and OFF is more than 5 %
  away from 1. **A note is not a flag** and does not touch `clean`; it tells you that the speedup contains the
  difference of the two arms' clocks as well.
- **What these flags and the note are there for on a laptop**: a GPU at its power or temperature limit runs
  below its set clock under load (`upstream/tests/gpu_clocks.py`: "A lock is a ceiling, not a floor: under
  load a card at its power or temperature limit runs below it"); ON and OFF are different loads, so the
  clocks of the two arms can differ, and the note `clock_mismatch` exists to say so. Background programs,
  activity on the Windows side and the scheduling of WSL2 can make timed blocks disagree, which is what
  `noisy`, `unstable` and `cpu_contention` are there to point out. The official benchmark locks the GPU
  clocks with `sudo nvidia-smi -lgc / -lmc`, which this project does not do; instead the clock, power,
  temperature and throttle bits of every repeat are recorded. Whether your machine is flagged, and how often,
  is for your own results to say; this project was developed on one laptop and was not run on another
  machine.
- **What to do about a flagged result**: read the flags first. `disturbed`, `unstable`, `repeats_disagree`,
  `noisy` and `cpu_contention` describe the circumstances of the measurement, and a repeat at a quiet moment
  may well come out clean: demo2 prints, at its end, the command that measures just those systems again.
  `missing_arm` and `non_finite` say that an arm has no usable number: look at `errors` / `refusals` in the
  JSON.

### 6.7 模拟器和 `--quick`：它们是什么，不是什么 / The simulator and `--quick`: what they are and are not

```bash
bash in_env.sh python demo1_simple_md.py --simulate --quick
bash in_env.sh python demo2_md_on_off.py --simulate --quick
bash in_env.sh python demo3_fep_on_off.py --simulate --quick --edge benzene_toluene
```

**[中]**

- **`--quick`** 用**真实的插件**做一次极短的运行，写到 `results_quick/`。用处：在做完整的测量之前，先确认
  整条流程在这台机器上走得通（环境、数据、插件、出图、文字报告、状态表）；它用最短的设置把每一步都走一遍。
  **它的数字不是测量结果**：预热、块长、采样长度都短到没有
  统计意义，demo2 的结果带不带标记、demo3 的自由能是不是 `n/a`，都不说明什么。不要把 `results_quick/` 里的任何数当作
  性能或精度的结论。
- **`--simulate`** 用 `cupo_sim.py` **冒充插件**：它模仿 `nv_openmm_plugin` 0.3.5 的 Python 接口（构造函数、
  方法名、拒绝条件），而所有数值都由原版 OpenMM 计算。用处：在**没有 NVIDIA GPU 的机器上**（例如一台 Mac，
  只装了 OpenMM）检查脚本的控制流。模拟器里的"ON"就是原版 OpenMM，速度和"OFF"相同——**它写出的任何数都
  不是 cuPotential 的数据**。它的产物处处带标记：默认写到 `results_simulated/`（里面有
  `SIMULATED_NOT_CUPOTENTIAL.txt`），JSON 里 `environment.simulated` 为 true，图上有 "SIMULATED" 水印。它
  从不悄悄启用：只有命令行加 `--simulate`、或设置 `CUPO_SIMULATE=1` 时才用。模拟器不模拟 TYK2 两支带的
  表达式尾部修正，所以 `--simulate` 时请用 `--edge benzene_toluene`；`--edge tyk2` 在模拟器里只有 OFF 能跑完。

**[EN]**

- **`--quick`** makes a very short run **with the real plugin**, written to `results_quick/`. Its use: to
  confirm, before the full measurement, that the whole pipeline works on this machine (environment, data,
  plugin, figures, written report, status table); it exercises every step with the shortest settings.
  **Its numbers are not measurements**: warm-up, block length and sampling
  are far too short to mean anything; a flag on a result of demo2 or an `n/a` free energy of demo3 means
  nothing either. Take no number in `results_quick/` for a statement about performance or accuracy.
- **`--simulate`** lets `cupo_sim.py` **stand in for the plugin**: it mirrors the Python surface of
  `nv_openmm_plugin` 0.3.5 (constructors, method names, refusals) while stock OpenMM does all the numerics.
  Its use: checking the control flow of the scripts **on a machine without an NVIDIA GPU** (a Mac with nothing
  but OpenMM, for example). A simulated "ON" arm IS stock OpenMM, with the speed of "OFF" -- **nothing it
  writes is cuPotential data**. Everything it produces is marked: output goes to `results_simulated/` by
  default (which holds `SIMULATED_NOT_CUPOTENTIAL.txt`), `environment.simulated` is true in the JSON, and the
  figures carry a "SIMULATED" watermark. It never switches on silently: only `--simulate` on the command line
  or `CUPO_SIMULATE=1` selects it. The simulator does not emulate the expression tail correction the TYK2 legs
  carry, so use `--edge benzene_toluene` with `--simulate`; with `--edge tyk2` only OFF completes in the
  simulator.

---

<a id="results"></a>

## 7. 看结果：图、Workbench 页面和文字报告 / Looking at results: figures, the Workbench page and the written report

### 7.1 静态图 / The static figures

```bash
bash in_env.sh python plot_on_off.py results_quick                 # 重画一个结果目录里每个认得的 JSON / redraw every JSON it recognises in a results directory
bash in_env.sh python plot_on_off.py                               # 不给目录 = results/（完整运行之后才有）/ no directory = results/ (which exists after a full run)
bash in_env.sh python plot_on_off.py results --theme dark          # 深色主题 / the dark theme
bash in_env.sh python plot_on_off.py results/demo2_md_on_off.json  # 只画一张（demo2 默认运行之后）/ one figure only (after a default run of demo2)
```

**[中]** 每个 demo 跑完时会自己画图；`plot_on_off.py` 可以随时从 JSON **重画**——不重跑模拟，不需要 GPU。
每张图写出三个文件：`.png`（200 dpi）、`.svg`、`.csv`（图的"表格视图"：图里的每个数都在里面）。成功时
每张图打印一行 `wrote <路径>.png (+ .svg, .csv)`。给的目录或 JSON 不存在时它打印
`[EN] <路径> does not exist: run a demo first, or pass a results folder / JSON file.` 并以退出码 1 结束——
只做完快速开始第 5 步的时候，`results/` 还不存在，后三条命令就是这个结果；先用第一条看 `results_quick/`。

| 图（浅色主题的文件名） | 来自 | 各子图是什么 |
|---|---|---|
| `demo1_simple_md.png` | `demo1_simple_md.json`（加 `demo1_off.csv`、`demo1_on.csv`、`demo1_frames.json`） | 两条路径的温度、密度随时间的变化，以及它们后半段的分布；ON − OFF 是合并块标准误的多少倍；含输出的速度（p50，p05 到 p95；每条路径只跑一次）；有帧文件时再加两个结构子图：C-alpha 的 RMSD（叠合到第一帧）随时间的变化、每个残基的 C-alpha RMSF。 |
| `demo2_md_on_off.png` | `demo2_md_on_off.json` | 体系按组排（JACS / FEP+ 基准集、参照体系），组内按原子数排。每个测过的系综一个速度子图：中位数、上下界、加速比及其包络和各次重复的范围，标记和说明写在数的旁边；每瓦速度；加速比随原子数的变化；每个 Context 的启动时间；ON 对 OFF 的单点能量 / 力的一致性；三种算法相对收敛参考的力误差。 |
| `demo3_fep_complex.png`、`demo3_fep_solvent.png` | `demo3_fep_<leg>.json` | 每一支一张。到拿到结果要等多久：每条路径实测的总时间拆成一次性开销、每个窗口的开销、动力学、能量重算；`time_to_solution` 的模型和两种 Context 用法的盈亏平衡点（线性外推，图里写明）；每个窗口的速度和加速比；自由能及其差值；沿 lambda 的自由能曲线；MBAR 重叠矩阵；正向 / 反向收敛曲线；每个 lambda 状态上的哈密顿量检查，对着限值。 |
| `demo3_fep_binding.png` | `demo3_fep_binding.json` | 这条边（两个配体、改变的原子）；两个引擎的 `ddG_bind` 和实验值；每一支的 ΔG；ON − OFF（以合成标准误为单位）；每个引擎离实验值多远；两支合计的墙钟时间。图里总是写明：这是一条边、窗口有多长、不是收敛的预测。 |

读图时要知道的：

- **颜色只表示一件事**：OFF = 蓝，ON = 绿。**空心的标记 = 被标记的测量**（受干扰、不干净、超出限值、没跑完、
  模拟运行）；被标记的数从不在不说明的情况下出现在标题里。
- demo2 的"加速比随原子数"子图里有一个**虚线框**：那是 NVIDIA **公开发布**的范围，作为中性的背景，不是要达到
  的目标——OpenMM 8.4.0 加 cuPotential 相对原版的加速比，NPT、混合精度、6 个 2.4 万到 40.9 万原子的体系、
  7 种 GPU（RTX PRO 6000 Blackwell Server、L40S、A10、T4、B200、H100 PCIe、A100 PCIe），每种 GPU 上最大的
  加速比在 2.64x 到 3.99x 之间。出处：<https://github.com/NVIDIA/cuPotential>（标签 v0.3.5）的 README 里
  那张柱状图的说明文字。
- 图里的文字全部是英文（matplotlib 的默认字体没有中文字形）。图里的每个数、每句标题都由数据算出，换一份
  结果文件，句子跟着变；缺了哪一块数据，对应的子图就写明缺什么。
- 深色主题的 `.png` 和 `.svg` 在文件名里加 `_dark`（`demo2_md_on_off_dark.png`、`demo2_md_on_off_dark.svg`），
  所以两种主题的图可以并存。表格视图 `.csv` 对两种主题是同一份，保持不带 `_dark` 的名字
  （`demo2_md_on_off.csv`）。

**[EN]** Every demo draws its figure when it finishes; `plot_on_off.py` **redraws** from the JSON at any time
-- no simulation is repeated and no GPU is needed. Every figure is written as three files: `.png` (200 dpi),
`.svg` and `.csv` (the "table view" of the figure: every number of the figure is in it). On success one line
`wrote <path>.png (+ .svg, .csv)` is printed per figure. When the directory or the JSON does not exist it
prints `[EN] <path> does not exist: run a demo first, or pass a results folder / JSON file.` and ends with
exit status 1; after only step 5 of the quick start there is no `results/` yet, which is what the last three
commands then report. Look at `results_quick/` with the first one for now.

| figure (file name in the light theme) | drawn from | what the panels are |
|---|---|---|
| `demo1_simple_md.png` | `demo1_simple_md.json` (with `demo1_off.csv`, `demo1_on.csv` and `demo1_frames.json`) | Temperature and density of both arms against time, with their distributions over the second half; ON − OFF in combined block standard errors; throughput including reporting (p50, p05 to p95; one run per arm); with a frame file two structural panels as well: the C-alpha RMSD (after superposition on the first frame) against time and the C-alpha RMSF of every residue. |
| `demo2_md_on_off.png` | `demo2_md_on_off.json` | The systems in groups (JACS / FEP+ benchmark set, reference systems) and by atom count inside a group. One throughput panel for every ensemble measured: median, bounds, the speedup with its envelope and the per-repeat range, flags and notes next to the numbers; throughput per watt; the speedup against the number of atoms; the start-up time per Context; the single-point agreement of energy and forces of ON with OFF; the force error of the three engines against a converged reference. |
| `demo3_fep_complex.png`, `demo3_fep_solvent.png` | `demo3_fep_<leg>.json` | One per leg. The time to solution: the measured total of each arm split into the one-off cost, the per-window overhead, the dynamics and the energy re-evaluation; the model of `time_to_solution` with the break-evens of both ways of using Contexts (a linear extrapolation, labelled as one); throughput and speedup per window; the free energy and its difference; the profile along lambda; the MBAR overlap matrices; the forward / reverse convergence curves; the Hamiltonian check at every lambda state against its limits. |
| `demo3_fep_binding.png` | `demo3_fep_binding.json` | The edge (the two ligands and the atoms that change); `ddG_bind` of both engines with the experimental value; the ΔG of each leg; ON − OFF (in combined standard errors); the distance of each engine from experiment; the wall time of both legs. The figure always states that this is one edge, how long its windows are, and that it is not a converged prediction. |

What to know when reading them:

- **Colour means one thing only**: OFF = blue, ON = green. **A hollow marker = a flagged measurement**
  (disturbed, not clean, outside its limit, interrupted, a simulated run); a flagged number never appears in a
  title without being named as such.
- The "speedup against the number of atoms" panel of demo2 has a **dashed box**: the range NVIDIA
  **published**, as neutral context and not as a target -- the speedup of OpenMM 8.4.0 with cuPotential over
  stock, NPT in mixed precision, six systems of 24 thousand to 409 thousand atoms on seven GPUs (RTX PRO 6000
  Blackwell Server, L40S, A10, T4, B200, H100 PCIe, A100 PCIe), where the largest speedup on each GPU lies
  between 2.64x and 3.99x. Source: the alt text of the bar chart in the README of
  <https://github.com/NVIDIA/cuPotential> (tag v0.3.5).
- All text inside a figure is English (matplotlib's default font has no CJK glyphs). Every number and every
  title is computed from the data, so with another result file the sentences follow; whatever part of the data
  is missing, the panel concerned says what is missing.
- The dark theme adds `_dark` to the names of the `.png` and the `.svg` (`demo2_md_on_off_dark.png`,
  `demo2_md_on_off_dark.svg`), so the figures of both themes can coexist. The table view `.csv` is the same
  for both themes and keeps the plain name (`demo2_md_on_off.csv`).

### 7.2 交互页面 "cuPotential Workbench" / The interactive page

```bash
node --version                                                   # 需要 Node.js，建议 22 或更新 / Node.js is needed, 22 or newer recommended
bash viz/on_off_dashboard/build.sh                               # 用 results/ 里你的结果构建 / build from your results in results/
bash viz/on_off_dashboard/build.sh --sample                      # 用合成样例构建 / build from the synthetic sample
bash viz/on_off_dashboard/build.sh --results "$PWD/results_quick"   # 用另一个结果目录 / from another results directory
bash viz/on_off_dashboard/build.sh --help
```

**[中]**

- **构建做了什么**：`scripts/collect_results.py` 读结果目录（默认是项目的 `results/`）和 `data/` 里的结构，
  写出 `src/data/results.json`；Parcel 把页面打包；`html-inline` 把 JS 和 CSS 内联进一个文件。得到
  `viz/on_off_dashboard/bundle.html`（几 MB）。构建只用 CPU，不碰 GPU，不需要 conda 环境；除了 Node.js，
  收集结果还需要任意一个 Python ≥ 3.8（`--sample` 不需要）。
- **第一次构建**会联网安装约 480 个 npm 包到 `viz/on_off_dashboard/node_modules`（`build.sh` 依次尝试
  `pnpm`、`corepack pnpm`、`npx pnpm@10`）。项目在 `/mnt/c` 下时这需要 5 到 15 分钟（往 Windows 文件系统上
  写几万个小文件很慢）；之后的构建每次两到三分钟。在代理后面，输出里成百行
  `WARN GET https://registry.npmjs.org/... error (ECONNRESET). Will retry in 10 seconds.` 是正常的。
  安装没有装全时 `build.sh` 自己会再装一次（`the install did not complete ...; trying once more ...`）。
  **如果它还是以 `[build] ERROR: the dependencies could not be installed ...` 结束，把同一条命令再运行
  一次**：安装被网络打断之后，再来一次通常就完成了；还不行就先
  `rm -rf viz/on_off_dashboard/node_modules` 再运行（[第 12 节](#troubleshooting)）。
  `node_modules` 是按平台安装的：在 WSL 里装的不能在 Windows 的 Git Bash 里用，反之亦然，`build.sh` 发现
  平台变了会自动重装一次。
- **成功的样子**：最后几行里有
  `[build] done: <...>/bundle.html  (<n> KiB, data source: measured)`（用合成样例时是 `data source: sample`）。
  结果目录里**一个结果文件都没有**时，`build.sh` 打印一个醒目的框（`No result file found: run the demos
  first.`）并退回合成样例——页面会一直挂着"样例数据"的横幅。
- **`--results` 后面的目录**：绝对路径（例如 `"$PWD/results_quick"`）在哪里都成立；相对路径从你敲命令时
  所在的目录算起。`run_all.sh` 结尾打印的那条构建命令用的是绝对路径。目录不存在时 `build.sh` 打印一行
  `[build] note: --results names no directory: ...`，然后退回合成样例。
- **打开**：双击 `bundle.html`。它是一个自包含的文件（字体、数据、结构、轨迹帧都嵌在里面），从 `file://`
  打开，不需要服务器，不需要网络。项目在 WSL 的 `/mnt/c/...` 下时，它在 Windows 里就是
  `C:\...\viz\on_off_dashboard\bundle.html`（`wslpath -w viz/on_off_dashboard/bundle.html` 打印这个路径）。
  自动检查用的是 Chrome（Edge、Chromium 也被它接受）；按页面自己的 README，Cursor 的 Simple Browser 也能
  打开它。三维视图需要 WebGL。
- **三个模式**（顶栏右侧切换；顶栏还有一个语言开关"中文 / EN"和一个主题开关）：
  - **Workbench（工作台）**：三栏的分子工作区。左边是项目列表（八个基准蛋白和参照体系、demo1 的轨迹、
    demo3 的边和它的两支），中间是所选对象的三维舞台和图表，右边是检查器（结果卡片、逐项的验证、"没有检查
    什么"、这次运行的环境和复现命令、下载）。
  - **Story（演示）**：七幕全屏的讲解，每一幕一句由数据算出来的话；方向键翻页。
  - **Report（报告）**：九节、可滚动、可打印的基准报告，带表格视图。
  地址栏参数：`?mode=workbench|story|report`、`?theme=dark|light`、`?lang=zh|en`。其余的（每一栏的内容、
  键盘操作、验证行的限值从哪里来、三维引擎）见
  [`viz/on_off_dashboard/README.md`](viz/on_off_dashboard/README.md)。
- **页面对数字的承诺**：页面上的每一句话、每一个判定都由结果文件里的数字算出来；被标记的结果在数字出现的
  地方带着标记；合成样例、模拟运行、没跑完的 demo 各有横幅或提示。结果文件里的命令行和路径中的家目录会被
  换成 `~`，页面里不带用户名。
- **页面和结果一样受许可约束**：用真实结果构建的 `bundle.html` 把这些结果嵌在了文件里。它和
  `src/data/results.json` 都被 `.gitignore` 排除在外；未经 NVIDIA 事先书面许可，不要把它分发或披露给第三方
  （[第 14 节](#licence)）。
- **检查构建好的页面**（可选）：`node viz/on_off_dashboard/scripts/check_page.mjs --quick` 用无头浏览器把
  页面从头到尾用一遍，全部通过时最后一行是 `check_page: all checks passed`。用任何一次**完整的运行**构建的
  页面都应该以这一行结束：`run_all.sh --quick` 的结果也好，完整的测量也好。命令里的 `--quick` 是检查脚本
  自己的选项（只看一种主题、一种语言、一种窗口大小），和 demo 的 `--quick` 不是一回事。需要 Node.js 22 或更新，以及
  Chrome、Chromium 或 Edge（在 Windows 一侧运行最省事；WSL 里只有 Node 20、没有 Chrome 时它跑不了）。
  `build.sh` 结尾也会打印检查命令（写的是完整路径，不带 `--quick`），在哪个目录里都可以照抄。加 `--shots <目录>`
  会把看到的每一屏存成图片：对着
  用真实结果构建的页面拍的图带着实测数字，和结果一样受许可约束，请把目录放在 `results/` 下面或项目之外。

**[EN]**

- **What the build does**: `scripts/collect_results.py` reads the results directory (the project's `results/`
  by default) and the structures under `data/` and writes `src/data/results.json`; Parcel bundles the page;
  `html-inline` inlines JS and CSS into one file. The result is `viz/on_off_dashboard/bundle.html` (a few MB).
  The build is CPU only, never touches the GPU and does not need the conda environment; besides Node.js,
  collecting the results needs any Python ≥ 3.8 (`--sample` does not).
- **The first build** installs about 480 npm packages from the network into
  `viz/on_off_dashboard/node_modules` (`build.sh` tries `pnpm`, `corepack pnpm` and `npx pnpm@10` in turn).
  With the project under `/mnt/c` that takes 5 to 15 minutes (writing tens of thousands of small files to
  the Windows file system is slow); every later build takes two to three minutes. Behind a proxy, hundreds
  of lines `WARN GET https://registry.npmjs.org/... error (ECONNRESET). Will retry in 10 seconds.` in the
  output are normal. When an install comes out incomplete `build.sh` installs once more by itself
  (`the install did not complete ...; trying once more ...`). **If it still ends with
  `[build] ERROR: the dependencies could not be installed ...`, run the same command again**: after an
  install the network cut short, one more run usually completes; if it does not,
  `rm -rf viz/on_off_dashboard/node_modules` first and run it again ([section 12](#troubleshooting)).
  `node_modules` is installed per platform: an install made inside WSL does not run from Git Bash on Windows
  and vice versa, and `build.sh` reinstalls once when it sees that the platform changed.
- **Success**: among the last lines there is
  `[build] done: <...>/bundle.html  (<n> KiB, data source: measured)` (`data source: sample` for the synthetic
  sample). With **not a single result file** in the results directory, `build.sh` prints a conspicuous box
  (`No result file found: run the demos first.`) and falls back to the synthetic sample -- the page then
  carries the "sample data" banner throughout.
- **The directory after `--results`**: an absolute path (`"$PWD/results_quick"`, for instance) holds
  wherever you are; a relative path is taken from the folder in which you type the command. The build
  command `run_all.sh` prints at its end uses an absolute path. When the directory does not exist `build.sh`
  prints a line `[build] note: --results names no directory: ...` and falls back to the synthetic sample.
- **Opening it**: double-click `bundle.html`. It is one self-contained file (fonts, data, structures and
  trajectory frames are embedded) that opens from `file://`, with no server and no network. With the project
  under `/mnt/c/...` of WSL it is `C:\...\viz\on_off_dashboard\bundle.html` on the Windows side
  (`wslpath -w viz/on_off_dashboard/bundle.html` prints that path). The automated check drives Chrome (it
  accepts Edge and Chromium as well); according to the page's own README it also opens in Cursor's Simple
  Browser. The 3D views need WebGL.
- **Three modes** (switched at the right of the top bar, next to one language switch "中文 / EN" and one theme
  switch):
  - **Workbench**: a three-pane molecular workspace. On the left the project list (the eight benchmark
    proteins and the reference systems, the trajectory of demo1, the edge of demo3 with its two legs), in the
    centre the 3D stage and the charts of the selection, on the right the inspector (the result card, the
    validation row by row, what was not checked, the environment and the reproducer of this run, downloads).
  - **Story**: seven full-screen presenter scenes with one sentence each, computed from the data; the arrow
    keys turn the pages.
  - **Report**: a scrolling, printable benchmark report in nine sections, with table views.
  Address parameters: `?mode=workbench|story|report`, `?theme=dark|light`, `?lang=zh|en`. Everything else
  (what each pane holds, the keyboard, where the limits of the validation rows come from, the 3D engine) is in
  [`viz/on_off_dashboard/README.md`](viz/on_off_dashboard/README.md).
- **What the page promises about its numbers**: every sentence and every verdict on the page is computed from
  the numbers of the result files; a flagged result shows its flags where the number is; a synthetic sample, a
  simulated run and an unfinished demo each carry a banner or a notice. Home directories in the command lines
  and paths recorded by the result files become `~`, and no user name reaches the page.
- **The page is restricted like the results**: a `bundle.html` built from real results has those results
  embedded in the file. It and `src/data/results.json` are kept out of git by `.gitignore`; do not distribute
  or disclose it to third parties without NVIDIA's prior written permission ([section 14](#licence)).
- **Checking a built page** (optional): `node viz/on_off_dashboard/scripts/check_page.mjs --quick` uses the
  page from start to end in a headless browser; when everything holds, the last line is
  `check_page: all checks passed`. A page built from any **complete run** is expected to end with that
  line, be it the results of `run_all.sh --quick` or the full measurement. The `--quick` of this command is
  an option of the check itself (one theme, one language and one window size only) and has nothing to do
  with the `--quick` of the demos. It needs Node.js 22 or newer and a Chrome, Chromium or Edge (running it on
  the Windows side is the easiest; inside a WSL that has Node 20 and no Chrome it cannot run). `build.sh`
  prints the check command at its end as well (with the full path and without `--quick`), so it can be
  copied in whatever folder you are. `--shots <directory>` saves a picture of every screen it looks at:
  pictures of a page built from real results show measured numbers and are restricted like the results, so
  put that directory under `results/` or outside the project.

### 7.3 文字报告 `report_results.py` / The written report

```bash
bash in_env.sh python report_results.py results_quick                                           # 读 results_quick/，写 results_quick/REPORT.md / reads results_quick/, writes results_quick/REPORT.md
bash in_env.sh python report_results.py                                                         # 不给目录 = results/（完整运行之后才有）/ no directory = results/ (which exists after a full run)
bash in_env.sh python report_results.py results_quick --lang en --out results_quick/REPORT_en.md  # 只要英文，另起文件名 / English only, under another name
bash in_env.sh python report_results.py results_quick --compare "<另一次运行的结果目录 / the results directory of another run>"   # 加一节两次运行的对照 / adds a run-to-run section
bash in_env.sh python report_results.py results --also RESULTS.local.md                         # 完整的测量之后 run_all.sh 执行的就是这一条 / what run_all.sh runs after the full measurement
bash in_env.sh python report_results.py --help
```

**[中]** `report_results.py` 把一个结果目录里的 JSON 写成一份**从头读到尾的 Markdown 报告**：先是结论，
然后是每个 demo 的表、标记和说明是什么意思、什么时候在什么机器上测的、文件都在哪里。它不测量、不画图、
不改结果文件、不联网，也不需要 GPU；只用 Python 标准库（3.10 或更新），所以不经过 `in_env.sh`、直接用
`python3 report_results.py ...` 也可以。成功时它打印 `[EN] report written to <路径>`（每写一份一行）和几行
小结。

- **`run_all.sh` 替你写一份**：三个 demo 跑完、图重画完之后，`run_all.sh` 自己调用它一次，报告写进那次
  运行的输出目录——完整的测量是 `results/REPORT.md`，`--quick` 是 `results_quick/REPORT.md`，`--simulate`
  是 `results_simulated/REPORT.md`。**完整的测量**（不加 `--quick` / `--simulate`，输出目录是默认的
  `results/`）另外在项目根目录留一份一模一样的 `RESULTS.local.md`，打开项目目录第一眼就看得到；`--quick`、
  `--simulate` 的运行和 `--out` 指到别处的运行不写这一份。这一步没写成时，`run_all.sh` 只打印一行
  `report / 报告: not written (report_results.py exit status <n>) ...`，它自己的退出码不变。和重画图一样，
  报告读的是输出目录里现有的全部结果文件：以前的运行留在那里的也会写进去，哪些是这一次写的，看状态表。
  单独运行过某个 demo 之后，或者想换语言、加对照时，自己运行上面的命令。
- **写到哪里**：默认是结果目录里的 `REPORT.md`；`--out FILE` 换一个位置，`--also FILE` 再写一份一模一样的
  （同一份文本写两遍）。写之前先检查全部目标：只要有一个不能写，就一份都不写。默认中英双语（每个标题、
  每句话两种语言，表格只有一份）；`--lang zh` 或 `--lang en` 只要一种。
- **两次运行的对照**：`--compare <另一个结果目录>` 在报告里加一节：两次运行各自什么时候开始、什么时候
  写出，环境和代码指纹哪里不同，demo2 逐个体系的对照，以及 demo1、demo3 两次的数。那个目录里没有结果
  文件时，这一节照实写明，不算错误。
- **不完整的输入**：缺文件、缺一支、被打断的 demo2、`--quick` 或 `--simulate` 的运行，报告里都用文字写明，
  缺的数写成 `n/a` 并说明原因，从不编造。
- **它不会覆盖什么**：报告只替换它自己以前写的报告。目标是一个结果文件的名字、一个目录，或者是一个已经
  存在而不是报告的文件时，它拒绝写（退出码 1）。
- **退出码**：`0` = 写出了报告；`3` = 目录里一个认得的结果文件都没有（什么都不写）；`1` = 有结果但没有
  写报告，终端上说明是哪一种原因（目标位置 git 不忽略、目标不是报告、写不了盘）。
- **报告里全是你的测量数字**，和结果文件一样受许可约束（[第 14 节](#licence)）；它打印在终端上的那几行
  小结也是（`--quiet` 不打印小结）。让报告留在结果目录里（默认就是）。项目目录在 git 里的时候，脚本拒绝
  把报告写到 git 不忽略的位置（退出码 1；确实要写，加 `--allow-unignored`）；解压出来的目录不是 git
  仓库，它判断不了，照常写——位置请自己留意。`make_handover.sh` 拒绝打包名叫 `REPORT.md` 或
  `RESULTS.local.md` 的文件、`results*/` 下的任何文件，以及另起了名字的报告（它凭第一行的标题认出来）。

**[EN]** `report_results.py` writes the JSON files of one results directory up as **a Markdown report to be
read from top to bottom**: the headline first, then the tables of each demo, what the flags and notes mean,
when and on which machine it was measured, and where every file is. It does not measure, draw, change a
result file or go online, and it needs no GPU; it uses the Python standard library only (3.10 or newer),
so a plain `python3 report_results.py ...` without `in_env.sh` works as well. On success it prints
`[EN] report written to <path>` (one line per copy) and a few summary lines.

- **`run_all.sh` writes one for you**: once the three demos have run and the figures are redrawn,
  `run_all.sh` calls it once itself, and the report goes into the output directory of that run:
  `results/REPORT.md` for the full measurement, `results_quick/REPORT.md` with `--quick`,
  `results_simulated/REPORT.md` with `--simulate`. **The full measurement** (neither `--quick` nor
  `--simulate`, and the default `results/` as its output directory) also leaves an identical copy,
  `RESULTS.local.md`, in the project root, where it is the first thing you see when you open the folder; a
  `--quick` or `--simulate` run and a run whose `--out` points elsewhere do not write that copy. When the
  step does not succeed, `run_all.sh` prints the one line
  `report / 报告: not written (report_results.py exit status <n>) ...` and its own exit status stays what
  it was. Like the redraw, the report reads every result file that is in the output directory: one left
  there by an earlier run is written up as well, and the status table tells which files this run wrote.
  After running a single demo, or for another language or a comparison, run the commands above yourself.
- **Where it goes**: `REPORT.md` inside the results directory by default; `--out FILE` chooses another
  place, and `--also FILE` writes a second, identical copy (the same text written twice). Every target is
  checked before anything is written: when one of them may not be written, none is. Bilingual by default
  (every heading and sentence in both languages, the tables only once); `--lang zh` or `--lang en` for one
  language.
- **Run against run**: `--compare <another results directory>` adds one section: when each of the two runs
  started and was written, where their environments and code fingerprints differ, demo2 system by system,
  and the numbers of demo1 and demo3 in both runs. When that directory holds no result file the section
  says so; it is not an error.
- **Incomplete input**: a missing file, a missing leg, an interrupted demo2, a `--quick` or `--simulate`
  run are all said in words in the report; a value that is not there is written `n/a` with the reason and
  never invented.
- **What it never overwrites**: a report replaces only a report it wrote before. When the target is the
  name of a result file, a folder, or a file that exists and is not a report, it refuses to write (exit
  status 1).
- **Exit status**: `0` = a report was written; `3` = the directory holds none of the known result files
  (nothing is written); `1` = there are results but no report was written, and the terminal says which of
  the reasons applies (the target is a place git does not ignore, the target is not a report, the file
  cannot be written).
- **The report consists of your measured numbers** and is restricted like the result files
  ([section 14](#licence)); so are the few summary lines it prints on the terminal (`--quiet` prints none).
  Leave the report inside the results directory (the default). While the project folder is under git, the
  script refuses to write a report to a place git does not ignore (exit status 1; `--allow-unignored`
  writes it there all the same); an unpacked archive is no git repository, the script cannot tell there
  and writes as usual, so mind the place yourself. `make_handover.sh` refuses to pack a file called
  `REPORT.md` or `RESULTS.local.md`, any file under `results*/`, and a report under another name (which it
  tells by the title in its first line).

---

<a id="cursor"></a>

## 8. 在 Cursor / VS Code 里运行 / Running from Cursor or VS Code

**[中]** 项目带着 `.vscode/` 里的四个文件：`tasks.json`（任务）、`launch.json`（运行 / 调试配置）、
`settings.json`、`extensions.json`（推荐的扩展）。打开项目目录有两种方式，两种都能用：

| | 方式 (a)：Cursor 连到 WSL | 方式 (b)：直接打开 Windows 上的目录 |
|---|---|---|
| 怎么打开 | 先装 WSL 扩展（Cursor 里叫 `anysphere.remote-wsl`，VS Code 里叫 `ms-vscode-remote.remote-wsl`），连到 WSL（窗口左下角显示 `WSL: ...`），再 File > Open Folder 打开 `/mnt/c/work/26-cupotential-openmm-md`。原生 Linux 上直接打开目录就是这种方式。 | File > Open Folder 打开 `C:\work\26-cupotential-openmm-md`。 |
| 任务（Terminal > Run Task...） | 能用：直接在 WSL 里执行 `bash in_env.sh ...`。 | 能用：经由 `wsl.exe --cd <项目目录> -- bash in_env.sh ...` 在**默认的** WSL 发行版里执行同一条命令。默认发行版不是装了环境的那个时，要在 `tasks.json` 里每个 `"windows"` 段的 `"--cd"` 前面加上 `"-d", "<发行版名>"`。 |
| 运行 / 调试配置（F5） | 能用（需要 Python 和 debugpy 扩展）。 | **不能用**：解释器在 WSL 里，Windows 上不存在。请用任务。 |
| 需要的扩展 | `ms-python.python`、`ms-python.debugpy`、`charliermarsh.ruff` 和 WSL 扩展（打开目录时编辑器会提示安装）。 | 不需要任何扩展。 |

**任务**（名字和它在菜单里显示的完全一样；除了第一个和最后一个，都经过 `in_env.sh`）：

| 任务名 | 它运行什么 | 用 GPU |
|---|---|---|
| `cuPotential: set up the environment` | `bash setup_env.sh`，不带任何环境变量：总是用默认的环境名 `cupotential`。环境是用 `ENV_NAME` 或 `CUPO_ENV_PREFIX` 建的话，不要用这个任务，在终端里带上同一个变量运行（[4.1](#install)）。 | 是（最后一步的体检） |
| `cuPotential: check environment` | `python check_env.py` | 是 |
| `cuPotential: demo1 (simple MD, ON vs OFF)` | `python demo1_simple_md.py` | 是 |
| `cuPotential: demo2 (MD ON/OFF benchmark)` | `python demo2_md_on_off.py` | 是 |
| `cuPotential: demo3 (OpenFE FEP ON/OFF)` | `python demo3_fep_on_off.py` | 是 |
| `cuPotential: demo3, complex leg only (--legs complex)` | `python demo3_fep_on_off.py --legs complex` | 是 |
| `cuPotential: demo3, solvent leg only (--legs solvent)` | `python demo3_fep_on_off.py --legs solvent` | 是 |
| `cuPotential: demo3, toy edge (--edge benzene_toluene)` | `python demo3_fep_on_off.py --edge benzene_toluene --out results/toy_edge` | 是 |
| `cuPotential: run all` | `bash run_all.sh`（默认的 build 任务：`Ctrl+Shift+B`） | 是 |
| `cuPotential: redraw MD figure (demo2)` | `python plot_on_off.py results/demo2_md_on_off.json`（需要 `results/` 里有 demo2 默认运行的结果） | 否 |
| `cuPotential: redraw FEP figure (demo3, complex leg)` | `python plot_on_off.py results/demo3_fep_complex.json`（需要 `results/` 里有 demo3 默认运行的结果） | 否 |
| `cuPotential: redraw FEP figure (demo3, solvent leg)` | `python plot_on_off.py results/demo3_fep_solvent.json`（需要 `results/` 里有 demo3 默认运行的结果） | 否 |
| `cuPotential: redraw figures` | `python plot_on_off.py results`（需要 `results/` 存在）| 否 |
| `cuPotential: run tests` | `python -m pytest tests -q`（默认的 test 任务） | 否 |
| `cuPotential: open the demo page` | `bash viz/on_off_dashboard/build.sh`（只构建并打印 `bundle.html` 的位置，不替你打开浏览器） | 否 |

**运行 / 调试配置**（Run and Debug 下拉列表里的名字；只在方式 (a) 下能用）：

| 配置名 | 它运行什么 |
|---|---|
| `cuPotential: check_env.py (environment check)` | `check_env.py` |
| `cuPotential: demo1_simple_md.py (MD, ON vs OFF, real GPU)` | `demo1_simple_md.py` |
| `cuPotential: demo2_md_on_off.py (MD ON/OFF benchmark, real GPU)` | `demo2_md_on_off.py` |
| `cuPotential: demo3_fep_on_off.py (OpenFE FEP ON/OFF, real GPU)` | `demo3_fep_on_off.py` |
| `cuPotential: demo3_fep_on_off.py --legs complex (TYK2 complex leg only, real GPU)` | `demo3_fep_on_off.py --legs complex` |
| `cuPotential: demo3_fep_on_off.py --legs solvent (TYK2 solvent leg only, real GPU)` | `demo3_fep_on_off.py --legs solvent` |
| `cuPotential: demo3_fep_on_off.py --edge benzene_toluene (toy edge, real GPU)` | `demo3_fep_on_off.py --edge benzene_toluene --out results/toy_edge` |
| `cuPotential: plot_on_off.py (redraw the MD figure from results/)` | `plot_on_off.py results/demo2_md_on_off.json`（需要 `results/` 里有 demo2 默认运行的结果） |
| `cuPotential: plot_on_off.py (redraw the FEP figure of the complex leg from results/)` | `plot_on_off.py results/demo3_fep_complex.json`（需要 `results/` 里有 demo3 默认运行的结果） |
| `cuPotential: plot_on_off.py (redraw the FEP figure of the solvent leg from results/)` | `plot_on_off.py results/demo3_fep_solvent.json`（需要 `results/` 里有 demo3 默认运行的结果） |
| `cuPotential: pytest tests (CPU only)` | `python -m pytest tests -q` |
| `Python: current file` | 当前打开的文件 |

要知道的三件事：

1. **运行配置里写死了解释器的路径** `~/miniconda3/envs/cupotential/bin/python`（开发机的环境在那里）。你的
   环境在别处时（`cat .cupo_env` 看得到；用 micromamba 建的是 `~/micromamba/envs/cupotential`），F5 会报找不到
   解释器。在项目目录里执行下面这一条命令，把 `launch.json` 和 `settings.json` 里的路径换成你的环境；
   **任务不受影响**，它们经由 `in_env.sh` 自己找环境。

   ```bash
   sed -i "s|\${env:HOME}/miniconda3/envs/cupotential|$(cat .cupo_env)|g" .vscode/launch.json .vscode/settings.json
   ```

2. **要测速度时不要带调试器**：用任务，或 Run Without Debugging（`Ctrl+F5`）。
3. 这里没有 `--simulate` 或 `--quick` 的任务和配置：需要时在终端里给 demo 加这两个选项。GPU 上有别的任务时
   demo 会在每次测量前等待（[6.6](#quiet)），所以任务开头看起来"卡住"不一定是出了问题。

**[EN]** The project ships four files in `.vscode/`: `tasks.json` (tasks), `launch.json` (run / debug
configurations), `settings.json` and `extensions.json` (recommended extensions). There are two ways to open
the project folder, and both work:

| | Mode (a): Cursor attached to WSL | Mode (b): the Windows folder opened directly |
|---|---|---|
| How to open | Install the WSL extension (`anysphere.remote-wsl` in Cursor, `ms-vscode-remote.remote-wsl` in VS Code), connect to WSL (the lower-left corner shows `WSL: ...`), then File > Open Folder on `/mnt/c/work/26-cupotential-openmm-md`. On native Linux, opening the folder is this mode. | File > Open Folder on `C:\work\26-cupotential-openmm-md`. |
| Tasks (Terminal > Run Task...) | Work: `bash in_env.sh ...` runs right there in WSL. | Work: the same command runs in the **default** WSL distribution through `wsl.exe --cd <project folder> -- bash in_env.sh ...`. When the default distribution is not the one that holds the environment, add `"-d", "<distribution>"` before `"--cd"` in every `"windows"` block of `tasks.json`. |
| Run / debug configurations (F5) | Work (the Python and debugpy extensions are needed). | **Do not work**: the interpreter lives inside WSL and does not exist on Windows. Use the tasks. |
| Extensions needed | `ms-python.python`, `ms-python.debugpy`, `charliermarsh.ruff` and the WSL extension (the editor offers to install them when the folder is opened). | None. |

**The tasks** (the names are exactly what the menu shows; all but the first and the last go through
`in_env.sh`):

| task | what it runs | uses the GPU |
|---|---|---|
| `cuPotential: set up the environment` | `bash setup_env.sh` without any environment variable: always the default environment name `cupotential`. If you created the environment with `ENV_NAME` or `CUPO_ENV_PREFIX`, do not use this task; run the script in a terminal with the same variable ([4.1](#install)). | yes (the check in its last step) |
| `cuPotential: check environment` | `python check_env.py` | yes |
| `cuPotential: demo1 (simple MD, ON vs OFF)` | `python demo1_simple_md.py` | yes |
| `cuPotential: demo2 (MD ON/OFF benchmark)` | `python demo2_md_on_off.py` | yes |
| `cuPotential: demo3 (OpenFE FEP ON/OFF)` | `python demo3_fep_on_off.py` | yes |
| `cuPotential: demo3, complex leg only (--legs complex)` | `python demo3_fep_on_off.py --legs complex` | yes |
| `cuPotential: demo3, solvent leg only (--legs solvent)` | `python demo3_fep_on_off.py --legs solvent` | yes |
| `cuPotential: demo3, toy edge (--edge benzene_toluene)` | `python demo3_fep_on_off.py --edge benzene_toluene --out results/toy_edge` | yes |
| `cuPotential: run all` | `bash run_all.sh` (the default build task: `Ctrl+Shift+B`) | yes |
| `cuPotential: redraw MD figure (demo2)` | `python plot_on_off.py results/demo2_md_on_off.json` (needs the results of a default demo2 run in `results/`) | no |
| `cuPotential: redraw FEP figure (demo3, complex leg)` | `python plot_on_off.py results/demo3_fep_complex.json` (needs the results of a default demo3 run in `results/`) | no |
| `cuPotential: redraw FEP figure (demo3, solvent leg)` | `python plot_on_off.py results/demo3_fep_solvent.json` (needs the results of a default demo3 run in `results/`) | no |
| `cuPotential: redraw figures` | `python plot_on_off.py results` (needs `results/` to exist) | no |
| `cuPotential: run tests` | `python -m pytest tests -q` (the default test task) | no |
| `cuPotential: open the demo page` | `bash viz/on_off_dashboard/build.sh` (it builds and prints where `bundle.html` is; it does not open a browser) | no |

**The run / debug configurations** (the names in the drop-down list of Run and Debug; mode (a) only):

| configuration | what it runs |
|---|---|
| `cuPotential: check_env.py (environment check)` | `check_env.py` |
| `cuPotential: demo1_simple_md.py (MD, ON vs OFF, real GPU)` | `demo1_simple_md.py` |
| `cuPotential: demo2_md_on_off.py (MD ON/OFF benchmark, real GPU)` | `demo2_md_on_off.py` |
| `cuPotential: demo3_fep_on_off.py (OpenFE FEP ON/OFF, real GPU)` | `demo3_fep_on_off.py` |
| `cuPotential: demo3_fep_on_off.py --legs complex (TYK2 complex leg only, real GPU)` | `demo3_fep_on_off.py --legs complex` |
| `cuPotential: demo3_fep_on_off.py --legs solvent (TYK2 solvent leg only, real GPU)` | `demo3_fep_on_off.py --legs solvent` |
| `cuPotential: demo3_fep_on_off.py --edge benzene_toluene (toy edge, real GPU)` | `demo3_fep_on_off.py --edge benzene_toluene --out results/toy_edge` |
| `cuPotential: plot_on_off.py (redraw the MD figure from results/)` | `plot_on_off.py results/demo2_md_on_off.json` (needs the results of a default demo2 run in `results/`) |
| `cuPotential: plot_on_off.py (redraw the FEP figure of the complex leg from results/)` | `plot_on_off.py results/demo3_fep_complex.json` (needs the results of a default demo3 run in `results/`) |
| `cuPotential: plot_on_off.py (redraw the FEP figure of the solvent leg from results/)` | `plot_on_off.py results/demo3_fep_solvent.json` (needs the results of a default demo3 run in `results/`) |
| `cuPotential: pytest tests (CPU only)` | `python -m pytest tests -q` |
| `Python: current file` | the file that is open |

Three things to know:

1. **The run configurations name the interpreter by a fixed path**,
   `~/miniconda3/envs/cupotential/bin/python` (where the environment of the development machine is). When
   yours is elsewhere (`cat .cupo_env` shows it; one created with micromamba is
   `~/micromamba/envs/cupotential`), F5 reports that the interpreter cannot be found. Run the one command
   above (in the project folder) to put the path of your environment into `launch.json` and `settings.json`.
   **The tasks are not affected**: they find the environment themselves through `in_env.sh`.
2. **Keep the debugger out of a speed measurement**: use a task, or Run Without Debugging (`Ctrl+F5`).
3. There is no `--simulate` or `--quick` task or configuration: add the two options to a demo in a terminal
   when you need them. While another job is on the GPU a demo waits before every measurement
   ([6.6](#quiet)), so a task whose start looks stuck is not necessarily in trouble.

---

<a id="how"></a>

## 9. 工作原理 / How it works

### 9.1 ON 和 OFF 分别是什么 / What ON and OFF are

| | **OFF** = 原版 OpenMM 8.4 / stock OpenMM 8.4 | **ON** = cuPotential 插件 / the cuPotential plugin（`import nv_openmm_plugin as nv`） |
|---|---|---|
| 非键力 / nonbonded force | `openmm.NonbondedForce` | `nv.NonbondedForce(原来的力 / the original force)` |
| 积分器 / integrator | `openmm.LangevinMiddleIntegrator`，另加每 100 步一次的 `openmm.CMMotionRemover` / plus an `openmm.CMMotionRemover` acting every 100 steps | `nv.LangevinMiddleIntegrator`（它自己每 100 步去一次质心运动，所以 System 里的 `CMMotionRemover` 要先去掉 / it removes centre-of-mass motion itself every 100 steps, so the System's `CMMotionRemover` is taken out first） |
| 恒压器，仅 NPT / barostat, NPT only | `openmm.MonteCarloBarostat` | `nv.MonteCarloBarostat` |
| 平台 / platform | OpenMM 的 CUDA 平台，`mixed` 精度 / OpenMM's CUDA platform in `mixed` precision | 同一个 CUDA 平台、同样的精度 / the same CUDA platform and precision |
| 静电的长程部分 / long-range electrostatics | PME | Prolate 分裂（插件的默认），或 PME（demo2 的精度对比里两种都算；demo3 的 `--method pme`）/ the Prolate splitting (the plugin's default), or PME (demo2's accuracy comparison evaluates both; `--method pme` of demo3) |
| FEP 的杂化体系 / the FEP hybrid system | OpenFE 的三个力：`NonbondedForce` + 带 interaction group 的 `CustomNonbondedForce` + `CustomBondForce` / OpenFE's three forces: `NonbondedForce` + a `CustomNonbondedForce` with interaction groups + a `CustomBondForce` | 前两个力**融合**成一个带截断表达式的 `nv.NonbondedForce`；`CustomBondForce` 留在原版 OpenMM 里 / the first two **fused** into one `nv.NonbondedForce` that carries a cutoff expression; the `CustomBondForce` stays with stock OpenMM |

**[中]** 把一段普通的 OpenMM 脚本换成 cuPotential 只改三处（`demo1_simple_md.py` 的 `create_simulation()` 里
标着 (1)(2)(3) 的地方）：

**[EN]** Moving an ordinary OpenMM script to cuPotential takes three changes (marked (1)(2)(3) in
`create_simulation()` of `demo1_simple_md.py`):

```python
import openmm as mm
import nv_openmm_plugin as nv

# (1) 非键力 / the nonbonded force
nv_force = nv.NonbondedForce(system.getForce(index))     # index: 原来那个 openmm.NonbondedForce / the stock force
system.addForce(nv_force)
system.removeForce(index)

# (2) 积分器；先去掉 System 里的 CMMotionRemover / the integrator; the System's CMMotionRemover goes first
integrator = nv.LangevinMiddleIntegrator(temperature, friction, timestep, comFrequency=100, seed=seed)

# (3) 恒压器，仅 NPT / the barostat, NPT only
system.addForce(nv.MonteCarloBarostat(pressure, temperature, frequency=25, seed=seed))
```

### 9.2 两条路径共用什么 / What both arms share

**[中]** `check_env.py` 和三个 demo 都经由 `cupo_common.py` 建体系、建模拟、计时、记录环境、写结果文件，
所以两条路径用的是：

- 同样的力场参数；**同一个起点**——坐标、速度、盒子都来自在**原版 OpenMM** 上做的最小化和预平衡
  （`prepare_start`，2 fs 步长），两条路径都从这一个状态出发；
- 同样的设置（数值是 `cupo_common.py` 里的常量，取自 NVIDIA 官方 benchmark 的设置）：PME，截断 0.9 nm，
  Ewald 容差 5e-4（插件只接受这个值）；氢键约束，刚性水，氢质量 1.5 amu；LangevinMiddle，步长 4 fs，300 K，
  摩擦 1/ps，约束容差 1e-5；NPT 时 1 bar、每 25 步尝试一次体积移动；每 100 步去一次质心运动；CUDA 平台，
  `mixed` 精度；同一个随机数种子。demo3 的两支用 OpenFE 的默认值（298.15 K、1 bar、4 fs）。
- 除了插件本身，还剩两点不同，都记录在结果文件里：(1) ON 默认用 Prolate 分裂而 OFF 用 PME——名义上的容差
  相同，但不是同一种数值方法，所以 demo2 另外把 OFF、ON(Prolate)、ON(PME) 三者都和**一个收敛的参考**（原版
  PME，Ewald 容差 1e-6，双精度）比较力的误差；(2) OFF 默认不开 CUDA 平台的 `DeterministicForces`（NVIDIA
  官方的 benchmark 给原版 OpenMM 打开了它），`--stock-deterministic` 可以打开。

**插件的硬性限制**（依据 <https://docs.nvidia.com/cuda/cupotential/nonbonded-force> 和 v0.3.5 的源码），
以及本项目在创建 Context 之前做的预防：

| 限制 | 本项目怎么处理 |
|---|---|
| 只支持 CUDA 平台的 `single` / `mixed` 精度，不支持 double。 | `--precision` 只提供这两个选项。 |
| 源力必须是 PME 或 LJPME，Ewald 容差必须正好是 5e-4，PME 网格不能手动指定。 | 预检查（`on_blockers`）；不满足时这个体系被拒绝，原因写进结果。 |
| 盒子每个方向的宽度 ≥ 3 × 截断（0.9 nm 时是 2.7 nm；`upstream/plugins/openmm/tests/test_plugin_vs_stock.py`："Box must be > 3*cutoff in each dimension"）。更小的盒子不在插件支持的范围内。 | 预检查：太小的盒子在创建 Context 之前就被拒绝；NPT 时多留 3 % 的余量（下限 2.781 nm），给盒子的涨落留出空间。 |
| nv 积分器只解 SETTLE（刚性三点水）和 SHAKE"星形"约束。 | 预先数一遍（`ccma_constraints`）；有别的约束时回退到"原版积分器 + nv 的力"，并在结果的 `notes` 里写明。 |
| 用 nv 积分器时 System 里不能留着 `CMMotionRemover`。 | 建模拟时先去掉它。 |

**[EN]** `check_env.py` and the three demos build their systems and simulations, take their timings, record
the environment and write their result files through `cupo_common.py`, so both arms get:

- the same force-field parameters and **one starting point** -- positions, velocities and box come from a
  minimisation and equilibration on **stock OpenMM** (`prepare_start`, 2 fs step), and both arms start from
  that one state;
- the same settings (the values are constants of `cupo_common.py`, taken from the settings of NVIDIA's
  official benchmark): PME with a 0.9 nm cutoff and an Ewald tolerance of 5e-4 (the only value the plugin
  takes); H-bond constraints, rigid water, hydrogen mass 1.5 amu; LangevinMiddle with a 4 fs step at 300 K,
  friction 1/ps, constraint tolerance 1e-5; under NPT 1 bar and one volume move attempted every 25 steps;
  centre-of-mass motion removed every 100 steps; the CUDA platform in `mixed` precision; one random seed. The
  two legs of demo3 use OpenFE's defaults (298.15 K, 1 bar, 4 fs).
- Apart from the plugin itself two differences remain, and both are recorded in the result files: (1) by
  default ON uses the Prolate splitting and OFF uses PME -- the same nominal tolerance, yet not the same
  numerical method, which is why demo2 also compares the force error of OFF, ON(Prolate) and ON(PME) with
  **one converged reference** (stock PME, Ewald tolerance 1e-6, double precision); (2) by default OFF runs
  without the CUDA platform's `DeterministicForces` (NVIDIA's official benchmark switches it on for stock
  OpenMM); `--stock-deterministic` switches it on.

**The hard limits of the plugin** (according to <https://docs.nvidia.com/cuda/cupotential/nonbonded-force>
and the v0.3.5 source), and what this project does about each before a Context is created:

| limit | how this project handles it |
|---|---|
| The CUDA platform in `single` or `mixed` precision only; no double. | `--precision` offers these two choices only. |
| The source force has to use PME or LJPME, an Ewald tolerance of exactly 5e-4 and a PME mesh that is not pinned. | A pre-check (`on_blockers`); a system that does not qualify is refused and the reason goes into the results. |
| Every box width ≥ 3 × cutoff (2.7 nm at 0.9 nm; `upstream/plugins/openmm/tests/test_plugin_vs_stock.py`: "Box must be > 3*cutoff in each dimension"). A smaller box is outside what the plugin supports. | The pre-check: a box that is too small is refused before a Context is created; under NPT it asks for 3 % more (a lower bound of 2.781 nm), which leaves room for the fluctuations of the box. |
| The nv integrator solves SETTLE (rigid three-site water) and SHAKE "star" constraints only. | Counted beforehand (`ccma_constraints`); with any other constraint the arm falls back to the stock integrator with the nv force, and the `notes` of the result say so. |
| With the nv integrator no `CMMotionRemover` may remain in the System. | It is removed when the simulation is built. |

### 9.3 速度基准是怎么测的 / How the benchmark is measured

**[中]** demo2 沿用 NVIDIA 官方 benchmark（cuPotential 源码里的 `plugins/openmm/tests/test_bench_plugin.py`）
的方法，规则如下（括号里是代码里的常数或选项的默认值）：

1. **共同起点**：每个体系先在原版 OpenMM 上最小化并预平衡（NPT，2 fs，`--equil-ps` 20 ps），两条路径都从
   这一个状态出发。
2. **每次测量新建一个 Context**，各次重复互不影响。启动的开销不算进速度，分两部分单独记录：
   `context_seconds`（建 Context）和 `first_use_seconds`（第一步加一次能量读取）——分开记是因为插件把设备端
   的准备推迟到第一次使用。
3. **预热**：共 500 步不计时（`--warmup`）。
4. **同步**：每个计时块以 `getState(getEnergy=True)` 结束。GPU 是异步执行的，能量取回来这一块才真的算完，
   这时才停表。
5. **计时块**：一块是一次不间断的 `step(n)`，`n` 至少 3000 步（`--block`），并且大约持续 2 s
   （`--min-block-s`）：预热后先用一段不计时的试跑估出每步用时，再跑一个不计时的校准块，必要时按它实际的
   用时重新定 `n`。校准块不进统计。
6. **块数固定**：每次测量 8 块（`--min-blocks`），没有"提前停止"的规则，所以每次重复的权重相同。
7. **统计**：一条路径全部重复的全部计时块合成一个池子（默认 4 × 8 = 32 块）。`ns_per_day` 是池子的中位数；
   上下界在不足 40 块时是最小值 / 最大值，达到 40 块时是 p05 / p95（`bounds_kind` 写明是哪一种）。
   加速比 = ON 的中位数 / OFF 的中位数；它的"包络"是 ON 下界 / OFF 上界 到 ON 上界 / OFF 下界——是包络，
   不是置信区间。另有逐次重复配对的加速比及其最小、最大值。
8. **重复和顺序**：每个体系、每个系综 4 对（`--repeats`），顺序是 OFF、ON、ON、OFF、OFF、ON、ON、OFF
   （ABBA）：单调的热漂移不会总落在同一条路径上，偶数对时线性漂移正好抵消。
9. **冷却**：每次测量前停 3 s（`--cooldown-s`）。
10. **安静的 GPU 和主机**：每次测量前后各查一次（[6.6](#quiet)）；受干扰的测量作废重测。
11. **每个结果都有判定**：标记、说明和 `clean`（[6.6](#quiet)）。
12. **元数据和复现**：`environment` 记录 GPU、驱动、CUDA 运行库、OpenMM、插件的版本、命令行、代码指纹；
    每次重复记录计时区间内 GPU 的温度、功耗、时钟、利用率和降频标志位；`settings.reproduce` 是一条把这次
    运行的每个选项都写出来的命令。

**和官方做法有意不同的地方**（都记录在结果文件里）：官方不做最小化、从零速度出发，这里两条路径都从一个
平衡好的状态出发；官方给原版 OpenMM 打开 `DeterministicForces`，这里默认不开（`--stock-deterministic` 可选）；
官方的计时块固定 3000 步，这里还要求一块大约持续 2 s（`--min-block-s 0` 回到官方的做法）；官方取 2 到 6 块、
报告最后一块，这里固定块数、全部报告；官方在计时前锁住 GPU 时钟，这里不锁，而是记录每次重复的时钟，两条
路径时钟不同的结果带 `clock_mismatch` 的说明。

**[EN]** demo2 follows the method of NVIDIA's official benchmark
(`plugins/openmm/tests/test_bench_plugin.py` in the cuPotential source). The rules (in parentheses: the
constant of the code or the default of the option):

1. **A common start**: every system is first minimised and equilibrated on stock OpenMM (NPT, 2 fs,
   `--equil-ps` 20 ps), and both arms start from that one state.
2. **Every measurement builds a fresh Context**, so the repeats do not influence each other. The start-up
   cost is not part of the speed and is recorded in two parts: `context_seconds` (building the Context) and
   `first_use_seconds` (the first step plus one energy read-out) -- kept apart because the plugin defers its
   device set-up to the first use.
3. **Warm-up**: 500 untimed steps in all (`--warmup`).
4. **Synchronisation**: every timed block ends with `getState(getEnergy=True)`. The GPU runs asynchronously;
   only when the energy has come back is the block really finished, and only then is the clock read.
5. **Timed blocks**: a block is one uninterrupted `step(n)` with `n` of at least 3000 steps (`--block`) that
   also lasts about 2 s (`--min-block-s`): after the warm-up an untimed probe estimates the time per step,
   then one untimed calibration block is run, and `n` is set anew from the time it really took when needed.
   The calibration block never enters the statistics.
6. **A fixed number of blocks**: 8 per measurement (`--min-blocks`), with no stopping rule, so every repeat
   has the same weight.
7. **Statistics**: all timed blocks of all repeats of an arm go into one pool (4 × 8 = 32 blocks by default).
   `ns_per_day` is the median of the pool; its bounds are the minimum / maximum below 40 blocks and p05 / p95
   from 40 blocks on (`bounds_kind` says which). The speedup is the ON median over the OFF median; its
   "envelope" runs from ON low / OFF high to ON high / OFF low -- an envelope, not a confidence interval. The
   per-repeat speedups, paired in the order of the measurements, come with their minimum and maximum.
8. **Repeats and order**: 4 pairs per system and ensemble (`--repeats`) in the order OFF, ON, ON, OFF, OFF,
   ON, ON, OFF (ABBA): a monotonic thermal drift does not always land on the same arm, and with an even number
   of pairs a linear drift cancels exactly.
9. **Cool-down**: a pause of 3 s before every measurement (`--cooldown-s`).
10. **A quiet GPU and a quiet host**: checked before and after every measurement ([6.6](#quiet)); a disturbed
    measurement is voided and taken again.
11. **A verdict for every result**: flags, notes and `clean` ([6.6](#quiet)).
12. **Metadata and reproduction**: `environment` holds the versions of GPU, driver, CUDA runtime, OpenMM and
    plugin, the command line and fingerprints of the code; every repeat records the temperature, power,
    clock, utilisation and throttle bits of the GPU inside its timed section; `settings.reproduce` is one
    command with every option of this run spelled out.

**Deliberate differences from the official procedure** (all recorded in the results file): the official run
does not minimise and starts from zero velocities, here both arms start from one equilibrated state; the
official run switches `DeterministicForces` on for stock OpenMM, here it is off by default
(`--stock-deterministic` selects it); the official timed block is fixed at 3000 steps, here a block also has
to last about 2 s (`--min-block-s 0` goes back to the official way); the official run takes 2 to 6 blocks and
reports the last one, here the number is fixed and all are reported; the official run locks the GPU clocks
before timing, here they are not locked, the clock of every repeat is recorded instead, and a result whose
two arms ran at different clocks carries the note `clock_mismatch`.

### 9.4 FEP：融合的力和共用的 Context / FEP: the fused force and the shared Context

**[中]**

- **为什么自己写采样循环，而不用 OpenFE 的副本交换**：公平的 ON/OFF 对比要求两路用同一套采样代码，而 OpenFE
  的采样器没有可以换上插件的力和积分器的入口。所以用的是"互相独立的窗口 + MBAR"——OpenFE 的协议自己也提供
  这种模式。体系的搭建、lambda 日程、原子映射、电荷都来自 OpenFE 和数据集，没有另起炉灶。
- **为什么要"融合"**：OpenFE 的杂化拓扑把原子对相互作用分在三个力里：`NonbondedForce`（PME 静电 + 环境原子
  之间的普通 LJ + exceptions）、带 interaction group 的 `CustomNonbondedForce`（凡是涉及配体原子的 softcore
  LJ）、`CustomBondForce`（少量 1-4 对）。插件不接受带 interaction group 的 `CustomNonbondedForce`；而给
  插件的力挂上截断表达式之后，表达式会取代插件自己的普通 LJ。所以按官方的做法（cuPotential 源码里的
  `data/tyk2_alchemical.py`），把前两个力里的 LJ 写进**一个表达式**，交给一个 `nv.NonbondedForce`：
  interaction group 变成表达式里的逐原子掩码；库仑、exceptions、电荷随 lambda 的变化保持插件的原生实现；
  `lambda_*` 仍然是活的全局参数，`context.setParameter()` 就能切换窗口。用的是"保持原版哈密顿量"的版本，
  所以 ON 和 OFF 采样的是同一个哈密顿量，两路的自由能才可比。这部分在 `cupo_alchemy.py` 里。
- **正确性分三层验证**：(1) 表达式本身——`tests/test_fused_expression.py` 在双精度的 Reference 平台上，对每个
  lambda 窗口、两种掩码写法，比较融合前后的能量和力，一致到 1e-10；(2) 真实插件上的单点——demo3 的哈密顿量
  检查在全部 lambda 状态上比较 ON 和 OFF，判据是（相对能量差，全体原子的相对力差，配体原子的相对力差）：
  Prolate 分裂 `(1e-4, 1e-3, 2e-3)`，PME 分裂 `(1e-5, 2e-4, 2e-4)`；(3) 自由能——两路各自的 dG 及其标准误。
- **为什么每一路在每一支里只建一个 Context（`--contexts shared`，默认）**：每个 Context 在第一个计时样本
  之前都有一笔一次性开销，由三项组成：建 Context、**第一次使用**（插件把设备端的准备推迟到这时；
  `upstream/plugins/openmm/tests/test_compact_policy.py` 的注释："Device setup (and backend selection) is
  deferred to first use"）、第一遍扫过全部 lambda 状态的能量。而 lambda 是活的全局参数：给同一个 Context 换上
  另一个窗口的参数、坐标、速度和盒子，它**就是**那个窗口，换窗口不需要新建 Context。所以默认每一路在每一支里
  共用一个 Context，一次性开销只付一次；`--contexts per-window` 保留了每个窗口新建一个的做法，用来对照。
  每次运行都把两路的一次性开销逐项记下来，并把两种用法下"到拿到结果的时间"和它们的盈亏平衡点写进 JSON 的
  `time_to_solution`（另一种用法的数是按实测的各部分线性外推的，图和页面里都写明）；这笔开销在你的 GPU 上
  有多大，看你自己的结果。
- **公平和稳健**：两路逐窗口交替采样；计时循环之前两路都先跑 10 s 不计时的动力学（`--thermal-warmup-s`），
  让两路从同样的 GPU 状态起跑；动力学和能量重算分开计时；每个窗口前后检查 GPU 是否安静，受干扰的窗口重采；
  两路的对比（JSON 的 `comparison`）只用在两路里都干净、都有限的窗口；每个窗口之后存盘，中断后可以续跑；
  启动阶段和计时循环各有看门狗（启动阶段的上限是 900 s），卡死的进程不会让无人值守的运行一直等下去。
- **性能上要知道的一点**（依据插件 v0.3.5 的源码
  `upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu`，那里的注释：
  "Custom mode and attached cutoff expressions ... Keep their ordinary execution path"）：按源码的条件，带截断
  表达式的 `nv.NonbondedForce` 不启用插件的"整步 CUDA graph"，FEP 的 ON 用的是普通执行路径。所以不要把 demo2 里
  普通 MD 的加速比当成 FEP 的加速比来读：两者各是多少，以你自己的结果为准。

**[EN]**

- **Why a sampling loop of its own instead of OpenFE's replica exchange**: a fair ON/OFF comparison needs one
  sampling code for both arms, and OpenFE's sampler has no setting that selects the plugin's force or
  integrator. Hence independent windows + MBAR, a mode the OpenFE protocol offers itself. The construction of
  the system, the lambda schedule, the atom map and the charges all come from OpenFE and from the dataset;
  nothing is reinvented.
- **Why "fuse"**: OpenFE's hybrid topology spreads the pair interactions over three forces: a
  `NonbondedForce` (PME electrostatics + ordinary LJ among the environment atoms + exceptions), a
  `CustomNonbondedForce` with interaction groups (the soft-core LJ of every pair that involves a ligand atom)
  and a `CustomBondForce` (a few 1-4 pairs). The plugin refuses a `CustomNonbondedForce` with interaction
  groups, and once a cutoff expression is attached to a plugin force, the expression replaces the plugin's
  own ordinary LJ. Following the official route (`data/tyk2_alchemical.py` in the cuPotential source), the LJ
  of the first two forces is therefore written into **one expression** and handed to one
  `nv.NonbondedForce`: the interaction groups become a per-particle mask inside the expression; Coulomb, the
  exceptions and the lambda dependence of the charges stay with the plugin's native code; `lambda_*` remain
  live global parameters, so `context.setParameter()` changes the window. This is the Hamiltonian-preserving
  variant, so ON and OFF sample the same Hamiltonian, which is what makes the free energies of the two arms
  comparable. The code is in `cupo_alchemy.py`.
- **Correctness is checked on three levels**: (1) the expression itself -- on the double-precision Reference
  platform `tests/test_fused_expression.py` compares energy and forces before and after fusing for every
  lambda window and both forms of the mask; they agree to 1e-10; (2) single points on the real plugin -- the
  Hamiltonian check of demo3 compares ON with OFF in every lambda state, with the limits (relative energy
  difference, relative force difference over all atoms, relative force difference on the ligand atoms)
  `(1e-4, 1e-3, 2e-3)` for the Prolate splitting and `(1e-5, 2e-4, 2e-4)` for PME; (3) the free energy -- dG
  of each arm with its standard error.
- **Why an arm builds one Context per leg (`--contexts shared`, the default)**: every Context has a one-off
  cost before its first timed sample, made up of three items: creating the Context, its **first use** (the
  plugin defers its device set-up to that moment; the comment in
  `upstream/plugins/openmm/tests/test_compact_policy.py`: "Device setup (and backend selection) is deferred
  to first use") and the first energy sweep over all lambda states. And lambda is a live global parameter:
  given the parameters, positions, velocities and box of another window, the same Context **is** that window,
  and no new Context has to be built for the switch. By default an arm therefore shares one Context within a
  leg and pays the one-off cost once; `--contexts per-window` keeps the way of a new Context for every
  window, for comparison. Every run records the one-off cost of both arms item by item and writes the time to
  solution of both ways and their break-evens into `time_to_solution` of the JSON (the numbers of the way
  that was not run are a linear extrapolation from the measured parts, labelled as such in the figure and on
  the page); how large that cost is on your GPU is for your own results to say.
- **Fairness and robustness**: the two arms alternate window by window; before the timed loop both run 10 s
  of untimed dynamics (`--thermal-warmup-s`), so that both start from the same state of the GPU; dynamics and
  energy re-evaluation are timed apart; the GPU is checked before and after every window and a disturbed
  window is sampled again; the comparison of the two arms (`comparison` in the JSON) is built only from
  windows that are clean and finite in both arms; progress is saved after every window, so an interrupted run
  resumes; the set-up and the timed loop each have a watchdog (900 s for the set-up), so a stuck process does
  not keep an unattended run waiting for ever.
- **One thing to know about performance** (according to the source of the plugin, v0.3.5,
  `upstream/plugins/openmm/cpp/platforms/cuda/src/integrator/CudaLangevinMiddleKernel.cu`, whose comment
  reads "Custom mode and attached cutoff expressions ... Keep their ordinary execution path"): by the
  condition in that source the plugin's "whole-step CUDA graph" is not enabled for an `nv.NonbondedForce`
  that carries a cutoff expression, and the ON arm of an FEP uses the ordinary execution path. So do not read
  the speedup of plain MD in demo2 as the speedup of an FEP: what each of them is on your GPU is for your own
  results to say.

### 9.5 页面的数据从哪里来 / How the page gets its data

```
results/*.json, *.csv ──collect_results.py──▶ src/data/results.json ──Parcel──▶ dist/ ──html-inline──▶ bundle.html
data/jacs_set, data/tyk2_openfe_benchmarks ───────────┘  （三维视图画的结构 / the structures the 3D views draw）
```

**[中]** `build.sh` 跑的就是这条链。收集器把三个 demo 的 JSON、demo1 的帧和 `data/` 里的结构合成一个 JSON；
页面是一个 React 应用，三维部分用 Mol\*；数据、字体和脚本最后都内联进一个 HTML。数据对象里的每一块都是
可选的：缺了哪一块（一支、汇总、帧、结构），页面就把这种状态画出来、说出来，而不是崩溃。没有任何结果时
用的合成样例 `src/data/sample.json` 由 `scripts/make_sample.py` 生成，是确定的、标明是样例的。

**[EN]** `build.sh` runs exactly this chain. The collector merges the JSON files of the three demos, the
frames of demo1 and the structures under `data/` into one JSON; the page is a React application whose 3D
part uses Mol\*; data, fonts and scripts end up inlined in one HTML file. Every block of the data object is
optional: whatever is missing (a leg, the summary, the frames, the structures), the page draws and words that
state instead of crashing. The synthetic sample used when there is no result at all, `src/data/sample.json`,
is generated by `scripts/make_sample.py`; it is deterministic and says that it is a sample.

---

<a id="inputs"></a>

## 10. 输入数据 / The inputs

**[中]** 三个 demo 的默认设置用到的体系都在 `data/` 里，随项目提供，**不需要下载**。这些文件都是从别处
原样取来的，本项目没有改动其中任何一个的内容；读它们的代码只有 `cupo_targets.py`，读之前先核对每个文件的
SHA-256。完整的说明在 [`data/README.md`](data/README.md)（每个目录、每个文件是什么，九个体系的原子数和
盒子，TYK2 的 FEP 输入）和 [`data/PROVENANCE.md`](data/PROVENANCE.md)（每个文件的来源路径、许可证、
SHA-256）。

| 目录 | 内容 | 谁用 | 取自 | 来源声明的许可证 |
|---|---|---|---|---|
| `data/jacs_set/<name>/solvated.pdb.gz` | JACS / FEP+ 基准集（Wang et al., JACS 2015）的八个蛋白，各一个已溶剂化的体系（水、Na+、Cl-、立方盒），20,303 到 96,009 个原子 | demo1（`tyk2`）、demo2 | NVIDIA cuPotential v0.3.5 的 `data/<name>/`；其中的蛋白来自 OpenFreeEnergy 的 openfe-benchmarks | 上游数据集表："MIT (openfe-benchmarks)" |
| `data/water_100k/solvated.pdb.gz` | 100,002 个原子的纯水盒子 | demo2 | cuPotential v0.3.5 的 `data/water_100k/` | Apache-2.0 |
| `data/tyk2_rbfe/` | 冻结的 TYK2 相对结合自由能体系：TYK2 激酶 + 杂化配体 ejm_31 → ejm_42，34,082 个原子（System 的 XML、坐标 / 速度 / 盒子、上游的清单和说明） | demo3 的复合物一支 | cuPotential v0.3.5 的 `data/tyk2_alchemical/`（其中的 `rbfe`） | 上游为这些衍生的体系保留了 openfe-benchmarks 的 MIT 声明 |
| `data/tyk2_openfe_benchmarks/` | TYK2 的蛋白和 16 个配体（坐标、AM1-BCC 电荷、实验结合自由能） | demo3 的溶剂一支、和实验的对比 | openfe-benchmarks 的 `jacs_set/tyk2/` | MIT（Copyright (c) 2022 Irfan Alibay） |
| `data/LICENSE-apache.cuPotential.txt` | Apache License 2.0 的全文 | — | cuPotential 仓库的 `LICENSE-apache.txt` | — |

版本：cuPotential 的文件取自标签 `v0.3.5`（提交 `fbfc4cb6`），openfe-benchmarks 的取自提交 `f85850eb`。不在
`data/` 里的两个体系 `dhfr` 和 `apoa1` 来自你机器上的 OpenMM 安装自带的 PDB，不下载。`--edge
benzene_toluene` 和 `benzene:EDGE` / `water:EDGE` 没有输入文件，是现场搭建的。**不要编辑 `data/` 里的文件**：
改动任何一个字节，`cupo_targets.py` 都会因为 SHA-256 不符而拒绝它。

**[EN]** Every system the default settings of the three demos use is under `data/` and ships with the
project; **nothing has to be downloaded**. Every file was taken over unchanged from elsewhere, and this
project changed the content of none of them; one place of the code reads them, `cupo_targets.py`, and it
verifies the SHA-256 of a file before reading it. The full account is in [`data/README.md`](data/README.md)
(what every folder and file is, atom counts and boxes of the nine systems, the FEP inputs of TYK2) and
[`data/PROVENANCE.md`](data/PROVENANCE.md) (the source path, the licence and the SHA-256 of every file).

| folder | content | used by | taken from | licence the source states |
|---|---|---|---|---|
| `data/jacs_set/<name>/solvated.pdb.gz` | The eight proteins of the JACS / FEP+ benchmark set (Wang et al., JACS 2015), one solvated system each (water, Na+, Cl-, a cubic box), 20,303 to 96,009 atoms | demo1 (`tyk2`), demo2 | `data/<name>/` of NVIDIA cuPotential v0.3.5; the proteins in them come from openfe-benchmarks of OpenFreeEnergy | Upstream's dataset table: "MIT (openfe-benchmarks)" |
| `data/water_100k/solvated.pdb.gz` | A box of pure water, 100,002 atoms | demo2 | `data/water_100k/` of cuPotential v0.3.5 | Apache-2.0 |
| `data/tyk2_rbfe/` | The frozen TYK2 relative-binding FEP system: TYK2 kinase + the hybrid ligand ejm_31 → ejm_42, 34,082 atoms (the XML of the System, positions / velocities / box, upstream's manifest and documents) | the complex leg of demo3 | `data/tyk2_alchemical/` of cuPotential v0.3.5 (its `rbfe` case) | Upstream retains the MIT notice of openfe-benchmarks for these derived systems |
| `data/tyk2_openfe_benchmarks/` | The TYK2 protein and 16 ligands (coordinates, AM1-BCC charges, experimental binding free energies) | the solvent leg of demo3 and the comparison with experiment | `jacs_set/tyk2/` of openfe-benchmarks | MIT (Copyright (c) 2022 Irfan Alibay) |
| `data/LICENSE-apache.cuPotential.txt` | The full text of the Apache License 2.0 | -- | `LICENSE-apache.txt` of the cuPotential repository | -- |

Versions: the cuPotential files come from tag `v0.3.5` (commit `fbfc4cb6`), those of openfe-benchmarks from
commit `f85850eb`. Two systems that are not under `data/`, `dhfr` and `apoa1`, are read from the PDB files
that ship with the OpenMM installation of your machine; nothing is downloaded. `--edge benzene_toluene` and
`benzene:EDGE` / `water:EDGE` have no input file and are built on the spot. **Do not edit the files under
`data/`**: with a single byte changed, `cupo_targets.py` refuses the file because its SHA-256 no longer
matches.

---

<a id="tests"></a>

## 11. 测试 / Tests

```bash
bash in_env.sh python -m pytest tests -q                         # 全部 / everything
bash in_env.sh python -m pytest tests/test_cupo_targets.py -q    # 一个文件 / one file
bash in_env.sh python -m pytest tests --collect-only -q          # 只列出；最后一行是总数 / list only; the last line is the count
```

**[中]** `tests/` 里的测试**全部只用 CPU**：不创建 CUDA Context，不需要 GPU，也不需要插件（用到 OpenMM 的
地方只用它的 Reference / CPU 平台）；输入是测试里现造的合成数据，或 `data/` 里随项目提供的文件。成功的
样子：一串 `.`，最后一行 `N passed, 1 skipped in ...s`。**刚解压出来的副本里有一个测试被跳过**：它要把测试
文件里编造的数和本机的测量结果比较（保证进 git 的测试文件里没有和实测值相近的数），而这时还没有测量
结果。`results/` 里有了完整测量的结果之后它不再跳过，最后一行变成 `N passed in ...s`；这时它在你的机器上
也可能因为数字碰巧相近而失败——那不是代码的问题，是哪个测试、怎么看原因、怎么不带着它跑，见
[`tests/README.md`](tests/README.md)。整套在开发用的笔记本上大约两分钟。它们覆盖的是能用测试钉住的
东西——每个文件证明什么，也见 [`tests/README.md`](tests/README.md)：

- 融合后的表达式和原来的两个力一致（`test_fused_expression.py`）；MBAR 的估计在有解析解的体系上是对的
  （`test_mbar_estimate.py`）；
- 计时和判定的规则、安静检查和等待预算（`test_cupo_common.py`）；demo1 的统计量和帧文件
  （`test_demo1_stats.py`）；demo2 的合并、标记、加速比、退出码（`test_demo2_aggregation.py`）；demo3 的
  两路对比、续跑、两支和共用的 Context、结合自由能（`test_demo3_comparison.py`、`test_demo3_legs.py`）；
- 自带数据没有被换掉、九个体系建得出来（`test_cupo_targets.py`）；图在各种形状的数据下都画得出来
  （`test_plot_on_off.py`）；文字报告在各种形状的数据下都写得出来，并且只写文件里有的数
  （`test_report_results.py`）。

它们证明不了任何关于速度或插件数值的事：那由 `check_env.py` 的功能测试和三个 demo 在真实 GPU 上回答。跑
测试会占用 CPU：**测量进行的时候不要跑**。

**[EN]** Every test in `tests/` is **CPU only**: no CUDA Context is created and neither a GPU nor the plugin
is needed (where OpenMM is used at all it is its Reference / CPU platforms); an input is synthetic data built
inside the test or a file that ships with the project under `data/`. Success: rows of `.` and a last line
`N passed, 1 skipped in ...s`. **In a copy that was just unpacked one test is skipped**: it compares the
invented numbers of the test file with the measurements of this machine (so that the test file, which goes
into git, holds nothing close to a measured value), and at that point there is no measurement yet. Once
`results/` holds the results of a full measurement it is no longer skipped and the last line reads
`N passed in ...s`; on your machine it may then also fail because two numbers happen to be close, which is
no defect of the code -- which test it is, how to read the reason and how to run the suite without it is in
[`tests/README.md`](tests/README.md). The whole suite takes about two minutes on the development laptop.
They cover what a test can pin down -- what each file proves is in [`tests/README.md`](tests/README.md) as
well:

- the fused expression equals the two original forces (`test_fused_expression.py`); the MBAR estimate is
  right on a system with an analytic solution (`test_mbar_estimate.py`);
- the rules around the timing and the verdicts, the quiet check and its wait budget (`test_cupo_common.py`);
  the statistics and the frame file of demo1 (`test_demo1_stats.py`); the pooling, the flags, the speedup
  and the exit status of demo2 (`test_demo2_aggregation.py`); the comparison of the two arms, the resume, the
  two legs with the shared Context and the binding free energy of demo3 (`test_demo3_comparison.py`,
  `test_demo3_legs.py`);
- the vendored data is still the data it claims to be and the nine systems build (`test_cupo_targets.py`);
  the figures can be drawn from data of every shape (`test_plot_on_off.py`); the written report can be
  written from data of every shape and states only numbers the files hold (`test_report_results.py`).

They prove nothing about speed or about the plugin's numerics: those questions are answered on a real GPU by
the functional test of `check_env.py` and by the three demos. The tests load the CPU: **do not run them next
to a measurement**.

---

<a id="troubleshooting"></a>

## 12. 排错 / Troubleshooting

**[中]** 先做两件事：(1) 重新运行 `bash in_env.sh python check_env.py`，看有没有 `[FAIL]`；(2) 看出错的那条
命令最后几十行输出——本项目的报错都是中英双语的，并且写着下一步该做什么。下表按症状查。

**[EN]** Two things first: (1) run `bash in_env.sh python check_env.py` again and look for a `[FAIL]`; (2)
read the last few dozen lines of the command that failed -- the errors of this project are bilingual and say
what to do next. The table is ordered by symptom.

| 症状 / symptom | 原因 / cause | 怎么办 / what to do |
|---|---|---|
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`（体检里 `creating a Context on the CUDA platform failed: ...`），或 `setup_env.sh` 一开始就停下：`driver branch <n> is below 615` | **驱动太旧。** NVIDIA 的安装页（<https://docs.nvidia.com/cuda/cupotential/install>）要求 R615 或更新。机制：驱动不认识 CUDA 13.4 的运行库生成的 PTX 版本时，就以这个错误拒绝它；这个环境里原版 OpenMM 的 CUDA 平台和插件用的都是 CUDA 13.4 的运行库，所以两条路径都需要这个驱动。 / **The driver is too old.** NVIDIA's install page (<https://docs.nvidia.com/cuda/cupotential/install>) asks for R615 or newer. The mechanism: a driver that does not know the PTX version the CUDA 13.4 runtime generates refuses it with this error; in this environment the CUDA platform of stock OpenMM and the plugin both use the CUDA 13.4 runtime, so both arms need that driver. | 把 NVIDIA 驱动升级到 R615 或更新。**WSL2：要升级的是 Windows 的驱动**，然后在 PowerShell 里 `wsl --shutdown`，重新进入 WSL，再 `nvidia-smi` 确认。 / Update the NVIDIA driver to R615 or newer. **WSL2: it is the Windows driver that needs updating**; then `wsl --shutdown` in PowerShell, enter WSL again and confirm with `nvidia-smi`. |
| 进程在创建 ON 的 Context 时中止，最后一行是 `free(): invalid pointer`，退出码 134 | **检查 `CUDA_CACHE_DISABLE`。** 本项目让驱动的 JIT 磁盘缓存（`~/.nv/ComputeCache`）保持关闭：它的模块在导入时自己设置 `CUDA_CACHE_DISABLE=1`。你把这个变量设成了别的值、或者绕开本项目的模块直接用插件时，这个设置就不在了。 / **Check `CUDA_CACHE_DISABLE`.** This project keeps the driver's JIT disk cache (`~/.nv/ComputeCache`) off: its modules set `CUDA_CACHE_DISABLE=1` at import. The setting is gone when you set that variable to another value yourself, or use the plugin without going through the project's modules. | `unset CUDA_CACHE_DISABLE`（或 `export CUDA_CACHE_DISABLE=1`）再运行。每个 demo 开头的横幅和体检都会打印这个设置（`CUDA JIT cache: disabled (CUDA_CACHE_DISABLE=1)`）。缓存关着时每个 Context 都重新编译内核，这段时间不在任何计时区间之内。 / `unset CUDA_CACHE_DISABLE` (or `export CUDA_CACHE_DISABLE=1`) and run again. The banner of every demo and the check print the setting (`CUDA JIT cache: disabled (CUDA_CACHE_DISABLE=1)`). With the cache off every Context compiles its kernels anew, outside every timed section. |
| 机器上有多个 conda：体检里 `Python 3.x` 一行是 `[FAIL]`，或解释器路径不是你以为的那个环境；`conda activate cupotential` 进了别的环境 | 环境名会因为"当前是哪个 conda"而解析到不同的地方。 / An environment name resolves differently depending on which conda is active. | 一律经由 `bash in_env.sh ...`（它用完整路径）。`cat .cupo_env` 看 `setup_env.sh` 记录的环境目录；要强制指定：`CUPO_ENV_PREFIX=<环境目录> bash in_env.sh python check_env.py`。 / Always go through `bash in_env.sh ...` (it uses the full path). `cat .cupo_env` shows the environment directory `setup_env.sh` recorded; to force one: `CUPO_ENV_PREFIX=<environment directory> bash in_env.sh python check_env.py`. |
| 体检里 `[WARN] no AmberTools: ligand charges fall back to NAGL / Gasteiger`；或苯体系的描述里电荷方法不是 `am1bcc` | **`antechamber` 不在 `PATH` 上：用的 Python 不是这个环境的。** 项目的模块在导入时会自己把所用 Python 的 `bin` 目录补到 `PATH` 上、把 `AMBERHOME` 设好，所以光是"没有激活环境"不会出这个警告（直接调用 `<环境目录>/bin/python check_env.py` 这一项照样是 `[PASS]`）。出现它说明那个 Python 属于另一个环境：里面有 openff-toolkit，却没有 AmberTools。 / **`antechamber` is not on `PATH`: the Python in use is not the one of this environment.** The project's modules put the `bin` directory of the Python in use on `PATH` and set `AMBERHOME` themselves at import, so merely "not activated" does not produce this warning (with `<environment directory>/bin/python check_env.py` called directly the item is still `[PASS]`). It means that this Python belongs to another environment, one that has openff-toolkit but no AmberTools. | 经由 `bash in_env.sh ...` 启动；看体检里 `Python 3.12.x ...: <解释器>` 那一行的解释器路径是不是 `cat .cupo_env` 打印的环境。另外：终端里已有的、指向别处的 `AMBERHOME` 不会表现为这个警告（经由 `in_env.sh` 它会被改成本环境的）；直接调用环境里的 `python` 时请先 `unset AMBERHOME`。默认的 TYK2 体系不受影响（电荷来自数据集）；受影响的是苯体系和 `--edge benzene_toluene`。 / Start through `bash in_env.sh ...`, and check that the interpreter at the end of the line `Python 3.12.x ...: <interpreter>` of the check is inside the environment `cat .cupo_env` prints. Besides: an `AMBERHOME` that the terminal already carries and that points elsewhere does not show up as this warning (through `in_env.sh` it is replaced by the one of this environment); `unset AMBERHOME` first when you call the environment's `python` directly. The default TYK2 systems are not affected (their charges come from the dataset); the benzene system and `--edge benzene_toluene` are. |
| demo 一启动就是一段 Traceback，最后一行是 `ModuleNotFoundError: No module named 'numpy'`（或 `'openmm'`） | **用了环境之外的 Python**：直接敲了 `python3 demo1_simple_md.py ...`，或者在一个没有激活环境的终端里敲了 `python ...`。Ubuntu 自带的 `python3` 里没有这些包。 / **A Python outside the environment was used**: a plain `python3 demo1_simple_md.py ...`, or `python ...` in a terminal without the environment. The `python3` of Ubuntu has none of these packages. | 经由 `in_env.sh`：`bash in_env.sh python demo1_simple_md.py ...`。（同样的错误用在 `check_env.py` 上不会是 Traceback：它打印几行 `[FAIL]` 和 `fix the FAIL lines above first (no environment yet: bash setup_env.sh)`。）/ Go through `in_env.sh`: `bash in_env.sh python demo1_simple_md.py ...`. (The same mistake with `check_env.py` gives no traceback: it prints a few `[FAIL]` lines and `fix the FAIL lines above first (no environment yet: bash setup_env.sh)`.) |
| demo 开头或每次测量前停着不动，终端里是 `something else is using the GPU (... MiB in use, ... % utilisation); waiting up to ... s for it to become quiet ...` | **等 GPU 安静**：本进程没有用 GPU 的时候，GPU 利用率仍然超过 15 %——有别的程序在用它。 / **The wait for a quiet GPU**: while this process is not using the GPU, its utilisation is still above 15 % -- another program is using it. | 找出并关掉那个程序：`nvidia-smi` 看利用率（WSL 里看不到 Windows 一侧的进程名，请用 Windows 的任务管理器 > 性能 > GPU）；常见的是浏览器里的视频或 WebGL 页面（包括 Workbench 页面）、游戏、另一个训练任务或另一个 demo。等待是有上限的：每次最多 `--wait-quiet-s`，一个 demo 进程合计最多 `--max-total-wait-s`，之后测量照常进行并被标记。不想等：`--wait-quiet-s 0`（结果会带 `disturbed`）。 / Find and close that program: `nvidia-smi` shows the utilisation (inside WSL it cannot name processes of the Windows side; use the Windows Task Manager > Performance > GPU); the usual suspects are a video or a WebGL page in a browser (the Workbench page included), a game, another training job or another demo. The wait is bounded: `--wait-quiet-s` at a time and `--max-total-wait-s` per demo process in total, after which measurements go ahead and are flagged. To skip it: `--wait-quiet-s 0` (the results then carry `disturbed`). |
| Windows 的控制台里中文是乱码，或 `UnicodeEncodeError: 'charmap' codec can't encode ...`；或体检第一行就是 `[FAIL] the operating system is Windows AMD64; ...`（后面可能还跟着一段 Traceback） | 你用 **Windows 的 Python** 运行了脚本。cuPotential 只支持 Linux；本项目的脚本会把输出改成 UTF-8，但 Windows 上没有这个环境，跑不了。 / You ran a script with a **Windows Python**. cuPotential supports Linux only; the scripts of this project switch their output to UTF-8, but the environment does not exist on Windows and nothing can run there. | 经由 WSL 运行：`wsl.exe --cd "<项目的 Windows 路径>" -- bash in_env.sh python check_env.py`，或用 Cursor 的任务。显示中文请用 Windows Terminal。那段 Traceback 可以忽略。 / Run it through WSL: `wsl.exe --cd "<Windows path of the project>" -- bash in_env.sh python check_env.py`, or use the Cursor tasks. Use Windows Terminal to see the Chinese text. The traceback can be ignored. |
| `pip` 报 `ERROR: Could not find a version that satisfies the requirement nv-openmm-plugin==0.3.5 (from versions: none)` / `ERROR: No matching distribution found for nv-openmm-plugin==0.3.5` | **没有匹配的 wheel。** 插件只发布了一个 wheel：Python 3.12（`cp312`）、`manylinux_2_38_x86_64`。Python 不是 3.12，或 glibc 低于 2.38（例如 Ubuntu 22.04），或不是 x86-64，pip 就找不到它。 / **No matching wheel.** The plugin is published as one wheel: Python 3.12 (`cp312`), `manylinux_2_38_x86_64`. With another Python, a glibc below 2.38 (Ubuntu 22.04, for instance) or another architecture pip cannot find it. | 用 `setup_env.sh` 建的环境（它钉了 `python=3.12`），在 Ubuntu 24.04 上。检查：`ldd --version \| head -n 1`、`bash in_env.sh python --version`、`uname -m`。随项目提供的 `setup_env.sh` 在 glibc 低于 2.38 时一开始就停下（见下一行），所以这条 pip 报错现在只会出现在手工安装的时候。 / Use the environment `setup_env.sh` creates (it pins `python=3.12`), on Ubuntu 24.04. Check with `ldd --version \| head -n 1`, `bash in_env.sh python --version` and `uname -m`. The `setup_env.sh` that ships with the project stops right at its start when glibc is below 2.38 (next row), so this pip error now shows up with a manual installation only. |
| `setup_env.sh` 一开始就停下：`[EN] glibc <版本> is older than 2.38: the plugin is published only as a manylinux_2_38_x86_64 wheel ... Nothing was installed.`（退出码 1） | **发行版太旧**（例如 Ubuntu 22.04 的 glibc 是 2.35）。WSL 里装了不止一个发行版时，不带参数的 `wsl` 进的是默认的那个，不一定是 24.04。 / **The distribution is too old** (Ubuntu 22.04 has glibc 2.35, for instance). With more than one distribution under WSL a bare `wsl` enters the default one, which need not be the 24.04. | PowerShell 里 `wsl -l -v` 看有哪些发行版；没有 24.04 就 `wsl --install -d Ubuntu-24.04`；用 `wsl -d Ubuntu-24.04` 进入，`lsb_release -ds` 确认，再运行 `bash setup_env.sh`。 / `wsl -l -v` in PowerShell lists the distributions; without a 24.04 run `wsl --install -d Ubuntu-24.04`; enter it with `wsl -d Ubuntu-24.04`, confirm with `lsb_release -ds` and run `bash setup_env.sh` again. |
| `setup_env.sh` 的第 2 步报 `cuda-version =13.4 * is not installable because it requires __cuda >=13`，或 `micromamba create` 以 `Segmentation fault` 结束（退出码 139） | conda 工具把这台机器的 CUDA 版本探测错了（WSL2 下的 micromamba 2.10.0 就可能这样）。现在的 `setup_env.sh` 已经自己设置 `CONDA_OVERRIDE_CUDA=13.4`，不依赖工具的探测。 / The conda tool detects the CUDA version of the machine wrongly (micromamba 2.10.0 under WSL2 can do that). The present `setup_env.sh` sets `CONDA_OVERRIDE_CUDA=13.4` itself and does not rely on the detection of the tool. | 确认用的是随项目提供的 `setup_env.sh`。手工执行 create 命令时先 `export CONDA_OVERRIDE_CUDA=13.4`。 / Make sure you run the `setup_env.sh` that ships with the project. When you run the create command by hand, `export CONDA_OVERRIDE_CUDA=13.4` first. |
| `setup_env.sh` 打印 `Downloading or unpacking micromamba failed ...`（前面有 `bzip2: Compressed file ends unexpectedly`） | 下载 micromamba 时网络断了，或代理不通。 / The network dropped while micromamba was downloaded, or a proxy does not answer. | 再运行一次 `bash setup_env.sh`。一直不行：设置 `https_proxy`，或者自己先装好 conda / miniforge 再运行。 / Run `bash setup_env.sh` again. If it keeps failing: set `https_proxy`, or install conda / miniforge yourself first. |
| `[EN] the conda environment cupotential was not found. Run: bash setup_env.sh ...`（`in_env.sh` 的退出码 1） | 环境还没建，或建在了 `in_env.sh` 找不到的地方而 `.cupo_env` 又不在（例如只拷了项目目录）。 / The environment does not exist yet, or it lives where `in_env.sh` does not look while `.cupo_env` is missing (the project folder was copied alone, for instance). | `bash setup_env.sh`（环境已经在时它只重写 `.cupo_env`），或 `CUPO_ENV_PREFIX=<环境目录> bash in_env.sh ...`。 / `bash setup_env.sh` (with the environment in place it only writes `.cupo_env` again), or `CUPO_ENV_PREFIX=<environment directory> bash in_env.sh ...`. |
| `in_env.sh: line <n>: set: pipefail: invalid option name`（退出码 2），或 `bash: $'\r': command not found`，或脚本一开头就报奇怪的语法错误 | 脚本被存成了 Windows 的换行符（CRLF），例如在 Windows 的编辑器里改过并保存。 / A script was saved with Windows line endings (CRLF), after an edit in a Windows editor for instance. | `sed -i 's/\r$//' <那个文件 / that file>`，或重新解压压缩包。在 Cursor 里编辑没有问题（`.vscode/settings.json` 把换行符设成了 LF）。 / `sed -i 's/\r$//' <that file>`, or unpack the archive again. Editing in Cursor is safe (`.vscode/settings.json` sets the line endings to LF). |
| 输出里有 `[中/EN] cuPotential 不能用于这个体系 / cuPotential cannot take this system:`，后面是 `the Ewald tolerance must be exactly 5e-4 (is ...)`、`the PME mesh must not be pinned; call setPMEParameters(0,0,0,0)` 或 `the nonbonded method must be PME or LJPME`；退出码 3 | **插件对 Ewald 容差和 PME 网格的限制**：源力必须是 PME 或 LJPME，容差必须正好是 5e-4，网格不能手动指定。预检查在创建 Context 之前就拒绝了这个体系。自带的体系都满足；这通常出现在 `pdb:FILE` 或你自己改过的 System 上。 / **The plugin's limits on the Ewald tolerance and the PME mesh**: the source force has to use PME or LJPME, a tolerance of exactly 5e-4 and a mesh that is not pinned. The pre-check refused the system before a Context was created. The vendored systems all qualify; this usually shows up with `pdb:FILE` or with a System you changed yourself. | 让 System 满足要求：`force.setEwaldErrorTolerance(5e-4)`，`force.setPMEParameters(0, 0, 0, 0)`，非键方法用 PME。退出码 3 表示结果是最终的：OFF 的结果仍然在。 / Make the System qualify: `force.setEwaldErrorTolerance(5e-4)`, `force.setPMEParameters(0, 0, 0, 0)`, PME as the nonbonded method. Exit status 3 means that the results are final: the OFF result is there. |
| 同样的拒绝，原因是 `smallest box width ... nm < 2.781 nm (3 x cutoff with the 3 % NPT margin); ...`；或 NPT 运行中途插件报 `box shrank below the direct-space cell-grid minimum` | **盒子太小。** 插件要求盒子每个方向的宽度 ≥ 3 × 截断（0.9 nm 时是 2.7 nm）；NPT 下盒子会涨落，所以预检查多留 3 %。 / **The box is too small.** The plugin needs every box width ≥ 3 × cutoff (2.7 nm at 0.9 nm); under NPT the box fluctuates, hence the extra 3 % of the pre-check. | 用大一点的盒子：`water:EDGE` / `benzene:EDGE` 的 `EDGE` 取 3.2 或更大（项目的默认值）；demo3 溶剂那一支用 `--padding-nm`（默认 1.7，约 3.4 nm 的盒子）。 / Use a larger box: an `EDGE` of 3.2 or more for `water:EDGE` / `benzene:EDGE` (the project's default); `--padding-nm` for the solvent leg of demo3 (1.7 by default, a box of about 3.4 nm). |
| 结果的 `notes` 里说 ON 用的是"原版积分器 + nv 的力"（`... constraint(s) need CCMA ...`）；demo1 则直接拒绝：`the nv integrator cannot solve <n> of the constraints` | **约束求解器的回退。** nv 积分器只解刚性水（SETTLE）和 SHAKE"星形"约束；体系里有别的约束（例如约束了全部键或键角）时，demo2 / demo3 改用"原版积分器 + 插件的力"，并把原因写进 `notes`；demo1 作为教学例子不回退。 / **The constraint-solver fallback.** The nv integrator solves rigid water (SETTLE) and SHAKE "star" constraints only; with any other constraint in the System (all bonds or angles constrained, for instance) demo2 / demo3 switch to the stock integrator with the plugin's force and record the reason in `notes`; demo1, being the teaching example, does not fall back. | 这不是错误，但这样的 ON 测到的不是 nv 积分器。要测完整的 ON，请像自带体系那样只约束含氢的键（`HBonds`）。 / It is not an error, but such an ON arm does not measure the nv integrator. For the complete ON path constrain bonds to hydrogen only (`HBonds`), as the vendored systems do. |
| demo3 的哈密顿量检查里有的行以 `OUTSIDE LIMITS` 结尾，随后是 `WARNING: some entries are outside the limits ...` | 在同一组坐标上，ON 和 OFF 的单点能量或力的差别超出了判据（[9.4](#how)）。 / At identical coordinates the single-point energy or forces of ON and OFF differ by more than the limits ([9.4](#how)). | ON 的速度仍然可以看，但**它的自由能不可信**。可以用 `--method pme` 再跑一次：这时 ON 用的是和原版 PME 同一种库仑分解，对照的是 PME 的那一组判据；把这段输出连同 `check_env.py` 的输出反馈回来（[第 17 节](#faq)）。 / The speed of ON can still be looked at, but **its free energy cannot be trusted**. You can run again with `--method pme`, with which ON uses the same Coulomb decomposition as stock PME and is held to the PME limits; report this output together with that of `check_env.py` ([section 17](#faq)). |
| demo3 的自由能显示为 `n/a`（JSON 里是 `null`），或没有写出 `demo3_fep_binding.json` | MBAR 给不出数：相邻窗口之间没有重叠，或样本太少（`--quick` 每个窗口只采 4 ps）；或者某一支、某一路没有结果（看那一支 JSON 的 `recorded_problems`）。两支都有自由能时才写结合自由能的汇总。 / MBAR could not give a number: no overlap between neighbouring windows, or too few samples (`--quick` samples only 4 ps per window); or a leg or an arm has no result (see `recorded_problems` in the JSON of that leg). The binding summary is written only when both legs have a free energy. | 用默认的长度运行（不加 `--quick`）。只补一支：`--legs complex` 或 `--legs solvent`。 / Run with the default lengths (without `--quick`). To add one leg only: `--legs complex` or `--legs solvent`. |
| demo2 的 JSON 里有 `incomplete`；demo3 某一支的 `stage` 不是 `complete`，目录里留着 `demo3_fep.running` | 运行被打断了（Ctrl+C、关机、Windows 睡眠、进程中止）。这些文件不是完整的结果。 / The run was interrupted (Ctrl+C, a shutdown, Windows going to sleep, an aborted process). These files are not complete results. | demo3：用**同一条命令**再运行一次，它会续跑。demo2、demo1：从头再跑。长时间运行前请关掉 Windows 的自动睡眠。被 Ctrl+C 打断的运行以退出码 130 结束，通常先有一段 Traceback，最后一行是 `KeyboardInterrupt`：这是预期的。 / demo3: run **the same command** again and it resumes. demo2 and demo1: start over. Switch off automatic sleep in Windows before a long run. A run interrupted with Ctrl+C ends with exit status 130, usually after a traceback whose last line is `KeyboardInterrupt`; that is expected. |
| demo3 按了 Ctrl+C 没有停下来 | 哈密顿量检查那张表正在计算的时候不要指望 Ctrl+C（SIGINT）；别的阶段（平衡、采样）里它照常停下运行。 / While the table of the Hamiltonian check is being computed, do not count on Ctrl+C (SIGINT); in the other phases (equilibration, sampling) it stops the run as usual. | 等这张表打印完（最后一行是 lambda 1.00）再按 Ctrl+C；或者在另一个终端里 `pkill -INT -f demo3_fep_on_off.py`（也在表打印完之后），还不停时 `pkill -KILL -f demo3_fep_on_off.py`。之后用同一条命令再运行（[6.4](#run)）。 / Press Ctrl+C once the table is complete (its last row is lambda 1.00), or stop the run from another terminal with `pkill -INT -f demo3_fep_on_off.py` (likewise after the table is complete) and with `pkill -KILL -f demo3_fep_on_off.py` if it still runs. Then run the same command again ([6.4](#run)). |
| `[EN] <目录> holds the results of a --simulate run; choose another --out directory for a real run.`（或反过来 / or the other way round） | 真实结果和模拟结果不能放进同一个目录，demo 拒绝这样做。 / Real and simulated results cannot share a directory; the demos refuse. | 换一个 `--out`，或者不给 `--out`（默认目录本来就是分开的）。 / Choose another `--out`, or give none (the default directories are separate anyway). |
| `run_all.sh: error: unrecognized arguments: ...`（退出码 2） | `run_all.sh` 只接受三个 demo 共有的选项。 / `run_all.sh` accepts only the options all three demos share. | 别的选项请直接运行对应的 demo（[6.5](#run-all)）。 / For other options run that demo directly ([6.5](#run-all)). |
| 构建页面：`[build] ERROR: node was not found on PATH. ...` 或 `[build] ERROR: Node.js 18 or newer is needed; found ...` | 没有 Node.js，或版本太旧。 / Node.js is missing or too old. | 装 Node.js 22 或更新（[第 3 节](#requirements)）。直接调用较新的 pnpm 时它的警告 `This version of pnpm requires at least Node.js v22.13` 也是同一个原因（开发机上用 Node 20 仍然构建成功了）。 / Install Node.js 22 or newer ([section 3](#requirements)). The warning `This version of pnpm requires at least Node.js v22.13` that a recent pnpm prints when it is called directly has the same cause (with Node 20 the build still completed on the development machine). |
| 构建页面：成百行 `WARN GET https://registry.npmjs.org/... error (ECONNRESET). Will retry in 10 seconds.`，随后可能是 `ECONNRESET request to https://registry.npmjs.org/... failed, reason: Client network socket disconnected before secure TLS connection was established` 或 `ERR_PNPM_EACCES ... EACCES: permission denied, rename '.../node_modules/.pnpm/..._tmp_<n>' -> '...'`，最后是 `[build] ERROR: the dependencies could not be installed (node_modules/.bin/parcel or html-inline is missing), twice in a row.`（退出码 1），后面跟着两行原因和办法 | 第一次构建要从 `registry.npmjs.org` 下载约 480 个包。`WARN ... Will retry` 本身是正常的（它在重试，代理后面尤其多）；一次下载最终失败时安装中断，`build.sh` 自己再装一次，还装不全才报这个错。`ERR_PNPM_EACCES ... rename` 是随后的后果：Windows 文件系统（`/mnt/c`）上留下了装到一半的 `node_modules`，再次安装在它上面改名失败。 / The first build downloads about 480 packages from `registry.npmjs.org`. `WARN ... Will retry` by itself is normal (it is retrying; behind a proxy there are many); the install breaks off when one download fails for good, `build.sh` installs once more by itself and reports this error only when that is incomplete too. `ERR_PNPM_EACCES ... rename` is the consequence: a half-finished `node_modules` on the Windows file system (`/mnt/c`), on which the next install fails to rename a folder. | **把同一条命令再运行一次**：已下载的包不会重下，再来一次通常就完成了。还是同样的错误：`rm -rf viz/on_off_dashboard/node_modules`，再运行一次。完全连不上：设置 `https_proxy` / `http_proxy`（[第 3 节](#requirements)有检查网络的命令）。 / **Run the same command again**: packages that are downloaded already are not fetched twice, and the second run usually completes. With the same error again: `rm -rf viz/on_off_dashboard/node_modules` and run it once more. With no connection at all: set `https_proxy` / `http_proxy` ([section 3](#requirements) has the commands that check the network). |
| `plot_on_off.py`（或 Cursor 里 "redraw ..." 的任务和配置）打印 `[EN] <路径> does not exist: run a demo first, or pass a results folder / JSON file.`（退出码 1） | 要画的结果文件还不存在：`results/` 是完整运行（不加 `--quick`）才写的目录，`--quick` 的结果在 `results_quick/` 里。 / The result file to draw does not exist yet: `results/` is written by a full run (without `--quick`), and the results of `--quick` are in `results_quick/`. | 先跑对应的 demo；或者把目录写出来：`bash in_env.sh python plot_on_off.py results_quick`。 / Run the demo concerned first, or name the directory: `bash in_env.sh python plot_on_off.py results_quick`. |
| 构建页面：`[build] ERROR: no working python (3.8 or newer) on PATH; ...` | 收集结果需要一个 Python。 / Collecting the results needs a Python. | 装 `python3`，或先用 `--sample` 构建。 / Install `python3`, or build with `--sample` for now. |
| 在 Windows 的 Git Bash 里构建页面：Parcel 报 `ENOENT: no such file or directory, open '...\node_modules\.pnpm\@parcel+config-default...\index.json'` | 项目的路径太长，`node_modules` 里的文件超过了 Windows 的 260 个字符的路径上限。 / The path of the project is so long that files inside `node_modules` exceed the 260-character path limit of Windows. | 把项目放到短路径下（例如 `C:\work\...`），或在 WSL 里构建。删掉 `node_modules` 再运行 `build.sh`。 / Put the project under a short path (`C:\work\...`, for instance) or build inside WSL. Remove `node_modules` and run `build.sh` again. |
| 页面构建成功，但页面上挂着"样例数据"的横幅，明明已经有结果了 | `build.sh` 在结果目录里没有找到任何结果文件，退回了合成样例（它打印了 `No result file found: run the demos first.`）。常见原因：demo 的结果在别的目录里（`results_quick/`、`--out` 指定的目录），或者 `--results` 后面的目录写错了（这时前面还有一行 `[build] note: --results names no directory: ...`）。 / `build.sh` found no result file in the results directory and fell back to the synthetic sample (it printed `No result file found: run the demos first.`). The usual reasons: results that are in another directory (`results_quick/`, the directory `--out` named), or a mistyped directory after `--results` (a line `[build] note: --results names no directory: ...` precedes the box then). | 把结果所在的目录交给 `--results`，例如：`bash viz/on_off_dashboard/build.sh --results "$PWD/results_quick"`。 / Hand the directory that holds the results to `--results`, for instance: `bash viz/on_off_dashboard/build.sh --results "$PWD/results_quick"`. |
| 页面打开了，但三维视图是空的，或视图的位置上是一段文字 | **WebGL 不可用**：浏览器关闭了硬件加速，或者在远程桌面 / 虚拟机里只有软件渲染。视图会用文字写明原因。 / **WebGL is not available**: hardware acceleration is switched off in the browser, or a remote desktop / virtual machine offers software rendering only. The view states the reason in words. | Chrome / Edge：设置 > 系统 > 打开"使用图形加速功能（如果可用）"，重启浏览器；`chrome://gpu` 里看 WebGL 的状态。有两块显卡的笔记本上浏览器默认用**集成显卡**，这对这个页面是够用的，不需要改。软件渲染也能显示，只是慢。页面的其他部分（图表、报告）不依赖 WebGL。 / Chrome / Edge: Settings > System > switch on "Use graphics acceleration when available" and restart the browser; `chrome://gpu` shows the state of WebGL. On a laptop with two GPUs a browser uses the **integrated GPU** by default, which is enough for this page and needs no change. Software rendering shows the views as well, only slowly. The rest of the page (charts, report) does not depend on WebGL. |
| WSL 里 `nvidia-smi: command not found` | WSL 没有拿到 GPU：Windows 的 NVIDIA 驱动没有装，或 WSL 太旧，或发行版是 WSL1。 / WSL did not get the GPU: the Windows NVIDIA driver is missing, WSL is too old, or the distribution is WSL1. | 装 / 升级 Windows 的 NVIDIA 驱动；PowerShell 里 `wsl --update`、`wsl --shutdown`；`wsl -l -v` 确认 `VERSION` 是 2。 / Install / update the Windows NVIDIA driver; `wsl --update` and `wsl --shutdown` in PowerShell; make sure with `wsl -l -v` that `VERSION` is 2. |
| GPU 显存不够（`CUDA_ERROR_OUT_OF_MEMORY` 之类） | 体系太大，或 GPU 上还有别的程序占着显存。开发机是 16 GB；更小的显存没有试过。 / The system is too large, or another program holds GPU memory. The development GPU has 16 GB; less was not tried. | 关掉别的 GPU 程序；demo2 用 `--systems` 只测小一些的体系，或用 `--max-atoms N` 跳过大的。 / Close other GPU programs; in demo2 measure smaller systems only with `--systems`, or skip the large ones with `--max-atoms N`. |

---

<a id="verified"></a>

## 13. 验证过什么，没有验证什么 / What was verified, and what was not

**[中]** 开发和测量用的机器：**Windows 11 + WSL2 Ubuntu 24.04，NVIDIA RTX 5000 Ada Generation 笔记本 GPU
（16 GB，SM 89），Windows 驱动 621.40，conda 环境 `cupotential`（Python 3.12，OpenMM 8.4.0，CUDA 13.4，
OpenFE 1.13.0，nv-openmm-plugin 0.3.5）。** 下面只写"运行过什么"：插件、驱动和 GPU 在这台机器上的表现
（通过与否、数值、用时）属于[第 14 节](#licence)说的数据，不写在这里；它们在你的机器上怎样，由你自己的运行
回答。

**在这台机器上运行过的：**

- 三个 demo 都用真实的插件、在默认的体系上运行过；`check_env.py` 也是。
- **从交付压缩包出发的整条路径**（2026-11-27）：用 `scripts/make_handover.sh` 打包 → 解压到另一个目录 →
  在解压出来的副本里 `bash in_env.sh python check_env.py` → `bash in_env.sh python -m pytest tests -q`
  （`N passed, 1 skipped`；被跳过的那一个见[第 11 节](#tests)）→ `bash in_env.sh bash run_all.sh --quick`
  （文字报告 `results_quick/REPORT.md` 是它自己写出来的）→ 重画图（浅色、
  深色）→ 用这些结果构建页面。本文的命令，除了下面"没有验证的"里列出的那些，都在这样的副本里运行过；
  默认设置的长时间命令是启动之后再中断的。
- **由别人照着本文做一遍**（2026-11-27）：一位没有参与编写的人拿着交付压缩包，在一个干净的副本里从快速
  开始做到用自己的结果构建页面；另一位逐条对照代码核对本文。他们遇到的每一个问题，现在要么写在本文里，
  要么已经在脚本里改掉：第一次构建页面被网络打断（`build.sh` 现在自己重装一次，还不行时照本文再运行
  一遍）；`build.sh --help` 用相对路径调用报错（已经改好，现在从哪个目录调用都打印帮助）；demo3 的
  哈密顿量检查期间怎么停下一次运行（[6.4](#run) 和[第 12 节](#troubleshooting)的表里各有一处）；Ubuntu 22.04
  上要早点停下。
- **这一轮新增或改动的命令**（2026-11-27）：`setup_env.sh` 的 glibc 检查在本机的 Ubuntu 22.04 发行版
  （glibc 2.35）里运行过——第 0 步就停下，退出码 1，什么都没装；它结尾打印的两种激活命令（conda 的和
  micromamba 的）都原样粘贴运行过；[4.4](#install) 的两条 `env remove` 命令在临时建的空环境上运行过；
  `pkill -INT -f demo3_fep_on_off.py` 在一次正在运行的 demo3（`--quick --edge benzene_toluene`）上试过
  两个时机（哈密顿量检查的表计算期间，和表打印完之后），随后用同一条命令续跑。
- **`setup_env.sh` 从零开始**（2026-11-27）：在一个没有任何 conda 的临时家目录里从头到尾运行了一遍。它下载了
  micromamba 2.10.0，求解并装好 444 个 conda 包，用 pip 装上插件，写出 `.cupo_env`，并运行了最后的体检；
  得到的版本和开发机的环境相同（见[第 4 节](#install)）。随后在这个
  micromamba 建的环境里用真实插件运行了 `demo1_simple_md.py --quick`，并确认了重新运行 `setup_env.sh` 时
  第 2、3 步被跳过。这次运行暴露并修掉了脚本的两个问题：micromamba 把这台机器的 CUDA 版本读错，导致求解
  失败；下载 micromamba 失败时的报错让人看不出原因。那个临时目录在 `/mnt/c` 上，所以整个过程用了一个多
  小时；环境建在默认位置（WSL 自己的文件系统）没有这个问题。
- **页面**：用合成样例和用 `--quick` 的结果各构建过（WSL 里的 Node 20.20.1，项目在 `/mnt/c` 下：第一次
  构建 10 分钟上下，其中一次被网络打断、重跑后完成；之后每次约 3 分钟）；`check_page.mjs --quick` 在
  Windows 上用 Node 24.14.0 和 Chrome 运行（软件渲染）：用任何一次完整的运行——`--quick` 的结果或完整的
  测量——构建的页面，它都应该以 `check_page: all checks passed` 结束。
- **纯 CPU 的测试套件**：在开发机的项目目录里和刚解压出来的副本里都运行过；在副本里最后一行是
  `N passed, 1 skipped`（[第 11 节](#tests)）。约两分钟。把
  `results_quick/`、`results_archive/`、`notes_measured/`、`plans/`、`docs/`、`scripts/` 加进 `pytest.ini` 的
  `norecursedirs` 前后，收集到的测试是同一批。
- **`run_all.sh` 写报告的那一步和周边**（2026-11-27）：真实的 `bash in_env.sh bash run_all.sh --quick` 在项目
  目录里和一份刚解压出来的副本里各跑过一遍（写出 `results_quick/REPORT.md`；项目目录里的
  `results/` 和 `RESULTS.local.md` 一个字节都没有动，副本里没有出现 `results/` 或 `RESULTS.local.md`）。
  其余的情况在一份把体检、三个 demo 和重画图换成几秒钟的替身的副本里逐个走过：完整的测量写两份
  （`results/REPORT.md` 和 `RESULTS.local.md`，逐字节相同）；`--quick`、`--simulate`、`--out` 指到别处时只写
  输出目录里的一份；一个结果文件都没有、或者 `--out` 指到 git 不忽略的位置时只打印那一行，`run_all.sh` 的
  退出码仍然是三个 demo 给出的那个。[7.3](#results) 的每条命令都照原样运行过（读 `results/` 的两条是在
  那份副本里）。**完整的测量加上写报告这一步，还没有从头到尾跑过。** `make_handover.sh` 的第二道锁在一个
  临时的 git 仓库里试过：`RESULTS.local.md`、`results_archive/` 下的文件（包括用 `git add -f` 强行加进去的）
  和另起了名字的报告都被拒绝。[4.1](#install) 里钉住 openfe 的做法：钉了 `openfe=1.13.0` 的包列表用 conda 25.11.1 做过一次
  不创建环境的求解（解得出来，得到的还是[第 4 节](#install)的那一组版本），`sed` 那一行在 `setup_env.sh`
  的副本上运行过（正好改动一行）；按那三步把环境真的重建一遍没有做。

**没有验证的（请把它们当作未知）：**

- **别的 GPU**：只有这一块 RTX 5000 Ada 笔记本 GPU。台式机 / 服务器 GPU、别的架构（SM 75 到 120 里的其他
  几种）、显存更小的卡、多 GPU 的机器（`--device-index`）都没有试过。
- **原生 Linux**：全部工作都在 WSL2 上做的。脚本没有 WSL 专用的逻辑（除了几句提示），但原生 Linux 这条路径
  没有跑过。**旧驱动的例外**也没有测过：`CUPO_ALLOW_OLD_DRIVER=1` 加上 NVIDIA 安装页写的做法（只限原生
  Linux 上的数据中心 GPU 和专业 RTX GPU，驱动是 R535 到 R610 的那几个分支，装 `cuda-compat-13-4` 并把
  `/usr/local/cuda-13.4/compat` 放到 `LD_LIBRARY_PATH` 上）——[第 3 节](#requirements)里写的是 NVIDIA 文档的
  说法，不是本项目试出来的。
- **锁住的 GPU 时钟**：官方的 benchmark 在计时前锁住 GPU 时钟，本项目没有锁；处在功耗或温度上限的 GPU 在
  负载下的时钟会低于设定值（`upstream/tests/gpu_clocks.py`），ON 和 OFF 又是不同的负载，所以两条路径的时钟
  可能不同；demo2 把每次重复的时钟都记下来，两路时钟的中位数相差超过 5 % 的结果带 `clock_mismatch` 的说明
  （[6.6](#quiet)）。在锁了时钟的机器上加速比是多少，没有测过。
- **收敛的自由能**：demo3 默认每个窗口只采 100 ps，每一路一次运行，没有重复。它是 ON 和 OFF 的对比和对实验
  的合理性检查，不是收敛的预测。
- **不止一条边**：只算了 TYK2 的 ejm_31 → ejm_42 这一条边（和苯 → 甲苯的小体系）。别的靶点、别的配体对、
  带电荷变化的变换都没有算过。
- OpenFE 自带的副本交换协议（`--openfe-protocol`）是实验性的入口；`--contexts per-window` 下的完整运行；
  用 conda channel（而不是 pip）安装插件；Ubuntu 24.04 之外的发行版；Node.js 18（`build.sh` 的下限）；
  除 Chrome 之外的浏览器；在 Cursor 里按 F5 调试（任务和配置的命令行都在终端里验证过，界面上的点击没有）。
- **会改动系统的命令没有在开发机上执行**，它们是照各自的官方用法写的：`wsl --install -d Ubuntu-24.04`
  （只用 `wsl --list --online` 确认过这个发行版名存在）、`wsl --update`、`wsl --shutdown`、
  `wsl --set-version`、`sudo apt install ...`，以及 NodeSource 的安装脚本（只确认过它的网址能访问）。
  快速开始里的 `/mnt/c/work`、`~/work` 是示例路径：同样的解压和进入目录的命令是在别的目录里执行的。

**[EN]** The machine everything was developed and measured on: **Windows 11 + WSL2 Ubuntu 24.04, an NVIDIA
RTX 5000 Ada Generation laptop GPU (16 GB, SM 89), Windows driver 621.40, the conda environment `cupotential`
(Python 3.12, OpenMM 8.4.0, CUDA 13.4, OpenFE 1.13.0, nv-openmm-plugin 0.3.5).** What follows says what was
run. How the plugin, the driver and the GPU behaved on this machine (what passed, any value, any duration)
is data in the sense of [section 14](#licence) and is not stated here; what they do on your machine is for
your own runs to answer.

**Run on this machine:**

- All three demos were run with the real plugin on their default systems, and so was `check_env.py`.
- **The whole path from the hand-over archive** (2026-11-27): packed with `scripts/make_handover.sh` →
  unpacked into another folder → in the unpacked copy `bash in_env.sh python check_env.py` →
  `bash in_env.sh python -m pytest tests -q` (`N passed, 1 skipped`; [section 11](#tests) says which one is
  skipped) → `bash in_env.sh bash run_all.sh --quick` (the
  written report `results_quick/REPORT.md` is written by it) → the figures redrawn (light and dark) → the
  page built from those results. The commands of this document, apart from those listed under "not
  verified" below, were run in such a copy; the long commands with default settings were started and then
  interrupted.
- **Somebody else following this document** (2026-11-27): a person who had no part in writing it took the
  hand-over archive and went, in a clean copy, from the quick start to a page built from their own results;
  another one checked this document against the code line by line. Everything they ran into is by now
  either written down here or fixed in the scripts: a first page build that the network cut short
  (`build.sh` now installs once more by itself, and this document says to run it again if that is not
  enough); `build.sh --help` failing when the script was called by a relative path (fixed: the help now
  prints from whatever folder it is called); how to stop a run during the Hamiltonian check of demo3
  ([6.4](#run) and a row of the table in [section 12](#troubleshooting)); the early stop that Ubuntu 22.04
  needs.
- **Commands that are new or changed in this round** (2026-11-27): the glibc check of `setup_env.sh` was run
  inside the Ubuntu 22.04 distribution of this machine (glibc 2.35): it stops in step 0 with exit status 1
  and nothing installed; both activation commands it prints at its end (the conda one and the micromamba
  one) were pasted and run as printed; the two `env remove` commands of [4.4](#install) were run on empty
  throw-away environments; `pkill -INT -f demo3_fep_on_off.py` was tried on a running demo3 (`--quick
  --edge benzene_toluene`) at two moments (while the table of the Hamiltonian check was being computed, and
  after the table was complete), and the run was then resumed with the same command.
- **`setup_env.sh` from scratch** (2026-11-27): run from start to finish in a throw-away home directory
  without any conda. It downloaded micromamba 2.10.0, resolved and installed 444 conda packages, installed
  the plugin with pip, wrote `.cupo_env` and ran its final check; the
  versions are those of the environment of the development machine (see [section 4](#install)). After that,
  `demo1_simple_md.py --quick` was run with the real plugin in this micromamba-built environment, and a second
  `setup_env.sh` was confirmed to skip steps 2 and 3. The run exposed two problems of the script, which are
  fixed: micromamba misreading the CUDA version of the machine, which made the solve fail, and an error that
  hid the cause when the download of micromamba failed. The throw-away directory was on `/mnt/c`, which is
  why the whole run took over an hour; an environment in the default place (the file system of WSL itself)
  does not have that problem.
- **The page**: built from the synthetic sample and from the results of `--quick` (Node 20.20.1 inside WSL,
  the project under `/mnt/c`: a first build takes around 10 minutes, and one of them was cut short by the
  network and completed when run again; every later build takes about 3 minutes); `check_page.mjs --quick`
  runs on Windows with Node 24.14.0 and Chrome (software rendering): on a page built from any complete run,
  be it the results of `--quick` or the full measurement, it is expected to end with
  `check_page: all checks passed`.
- **The CPU-only test suite**: run in the project folder of the development machine and in a copy that was
  just unpacked; in the copy the last line is `N passed, 1 skipped` ([section 11](#tests)). About two
  minutes. The same tests are
  collected before and after `results_quick/`, `results_archive/`, `notes_measured/`, `plans/`, `docs/` and
  `scripts/` were added to `norecursedirs` in `pytest.ini`.
- **The report step of `run_all.sh` and what surrounds it** (2026-11-27): a real
  `bash in_env.sh bash run_all.sh --quick` was run once in the project folder and once in a copy that had
  just been unpacked (`results_quick/REPORT.md` written; in the project folder not a byte of
  `results/` or `RESULTS.local.md` changed, and in the copy neither `results/` nor `RESULTS.local.md`
  appeared). The other cases were taken one by one in a copy in which the check, the three demos and the
  redraw are stand-ins that take seconds: the full measurement writes two copies (`results/REPORT.md` and `RESULTS.local.md`,
  byte for byte the same); `--quick`, `--simulate` and an `--out` that points elsewhere write the one copy
  in the output directory; without a single result file, or with `--out` at a place git does not ignore,
  only that one line is printed, and the exit status of `run_all.sh` is still the one the three demos
  produced. Every command of [7.3](#results) was run as written (the two that read `results/` in that
  copy). **The full measurement followed by the report step has not been run from start to end.** The
  second lock of `make_handover.sh` was tried in a throw-away git repository: `RESULTS.local.md`, files
  under `results_archive/` (also when they were forced in with `git add -f`) and a report under another name
  are refused. The openfe pin of
  [4.1](#install): the package list with `openfe=1.13.0` was resolved once with conda 25.11.1 without
  creating an environment (it resolves, to the same set of versions as in [section 4](#install)), and the
  `sed` line was run on a copy of `setup_env.sh` (it changes exactly one line); creating the environment
  anew by those three steps was not done.

**Not verified (treat these as unknown):**

- **Other GPUs**: there was this one RTX 5000 Ada laptop GPU. Desktop or server GPUs, other architectures
  (the rest of SM 75 to 120), cards with less memory and machines with several GPUs (`--device-index`) were
  not tried.
- **Native Linux**: all work was done on WSL2. The scripts have no WSL-specific logic (apart from a few
  hints), but the native Linux path was never run. **The exception for an older driver** was not tested
  either: `CUPO_ALLOW_OLD_DRIVER=1` together with the route NVIDIA's install page documents (data-centre
  and professional RTX GPUs on native Linux only, a driver of one of the branches R535 to R610,
  `cuda-compat-13-4` installed and `/usr/local/cuda-13.4/compat` on `LD_LIBRARY_PATH`). What
  [section 3](#requirements) says about it is NVIDIA's documentation, not something this project tried.
- **Locked GPU clocks**: the official benchmark locks the GPU clocks before timing, and this project does
  not; a GPU at its power or temperature limit runs below its set clock under load
  (`upstream/tests/gpu_clocks.py`) and ON and OFF are different loads, so the clocks of the two arms can
  differ; demo2 records the clock of every repeat, and a result whose two arms' median clocks differ by
  more than 5 % carries the note `clock_mismatch` ([6.6](#quiet)). What the speedup is on a machine with
  locked clocks was not measured.
- **Converged free energies**: by default demo3 samples only 100 ps per window, once per arm, without
  repeats. It is a comparison of ON with OFF and a plausibility check against experiment, not a converged
  prediction.
- **More than one edge**: only the edge ejm_31 → ejm_42 of TYK2 was computed (and the small benzene →
  toluene system). Other targets, other ligand pairs and transformations that change the net charge were not.
- OpenFE's own replica-exchange protocol (`--openfe-protocol`), which is an experimental entry; a complete
  run with `--contexts per-window`; installing the plugin from the conda channel instead of pip;
  distributions other than Ubuntu 24.04; Node.js 18 (the lower limit of `build.sh`); browsers other than
  Chrome; debugging with F5 inside Cursor (the command lines of the tasks and configurations were verified in
  a terminal, the clicks in the user interface were not).
- **Commands that change the system were not executed on the development machine**; they are written as
  their own documentation gives them: `wsl --install -d Ubuntu-24.04` (only the name of that distribution
  was confirmed, with `wsl --list --online`), `wsl --update`, `wsl --shutdown`, `wsl --set-version`,
  `sudo apt install ...` and the set-up script of NodeSource (only its URL was confirmed to answer). The
  paths `/mnt/c/work` and `~/work` of the quick start are examples: the same commands for unpacking and
  entering the folder were run in another directory.

---

<a id="licence"></a>

## 14. 许可与分享 / Licence and sharing

### 14.1 三样东西，三种许可 / Three things under three kinds of licence

| 什么 / what | 许可 / licence | 在哪里看 / where to read it |
|---|---|---|
| **本项目自己的代码**：项目根目录和 `tests/` 下的 Python、shell 脚本，`scripts/make_handover.sh`，以及页面的构建、收集和检查脚本（`viz/on_off_dashboard/build.sh` 和 `scripts/` 下的四个文件）/ **This project's own code**: the Python and shell scripts in the project root and in `tests/`, `scripts/make_handover.sh`, and the build, collection and check scripts of the page (`viz/on_off_dashboard/build.sh` and the four files under its `scripts/`) | 这些文件开头都有 `SPDX-License-Identifier: Apache-2.0`。`cupo_alchemy.py` 里有两个函数改编自 cuPotential v0.3.5 的 `data/tyk2_alchemical.py`（Apache-2.0，Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES），文件开头写明了改动。 / Each of these files starts with `SPDX-License-Identifier: Apache-2.0`. Two functions of `cupo_alchemy.py` are adapted from `data/tyk2_alchemical.py` of cuPotential v0.3.5 (Apache-2.0, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES); the top of the file lists the changes. | Apache License 2.0 的全文：`data/LICENSE-apache.cuPotential.txt`。项目根目录没有单独的 LICENSE 文件；没有 SPDX 行的文件（页面的 TypeScript 源码、`scripts/scrub_check/ast_logic_equiv.py`、配置文件、文档）没有单独的许可声明，转发前请向交给你这个目录的人确认。 / The full text of the Apache License 2.0: `data/LICENSE-apache.cuPotential.txt`. The project root has no LICENSE file of its own; files without an SPDX line (the TypeScript sources of the page, `scripts/scrub_check/ast_logic_equiv.py`, configuration files, documents) carry no licence statement of their own -- ask whoever gave you this folder before passing them on. |
| **自带的输入数据** `data/` / **The vendored inputs** `data/` | 来源各自声明的许可：openfe-benchmarks 的文件和由它衍生的体系是 MIT；cuPotential 的水盒子和文档是 Apache-2.0。 / What each source states: MIT for the files of openfe-benchmarks and the systems derived from them; Apache-2.0 for the water box and the documents of cuPotential. | [`data/PROVENANCE.md`](data/PROVENANCE.md) 第 4 节（含 MIT 声明的全文）、`data/tyk2_openfe_benchmarks/LICENSE.openfe-benchmarks`、`data/LICENSE-apache.cuPotential.txt`。 / Section 4 of [`data/PROVENANCE.md`](data/PROVENANCE.md) (with the full MIT notice), `data/tyk2_openfe_benchmarks/LICENSE.openfe-benchmarks` and `data/LICENSE-apache.cuPotential.txt`. |
| **插件的运行库**：`setup_env.sh` 从 PyPI 装进环境的 `nv-openmm-plugin` 0.3.5，里面捆着 cuPotential 的运行库 `libcupo` / **The runtime of the plugin**: `nv-openmm-plugin` 0.3.5, which `setup_env.sh` installs from PyPI into the environment and which bundles the cuPotential runtime `libcupo` | **专有许可**：NVIDIA Software License Agreement for cuPotential Runtime。插件的 Python / C++ 源码部分是 Apache-2.0；运行库不是。它**不随本项目分发**：是你自己从 PyPI 下载的，安装和使用即表示你接受它的许可。cuPotential 处于 early access 阶段，是预发布软件。 / **A proprietary licence**: the NVIDIA Software License Agreement for cuPotential Runtime. The Python / C++ source part of the plugin is Apache-2.0; the runtime is not. It is **not distributed with this project**: you download it from PyPI yourself, and by installing and using it you accept its licence. cuPotential is in early access, i.e. pre-release software. | 装好之后，许可的全文就在你的环境里。下面的命令打印它的位置和第 2.12 条；也见 <https://github.com/NVIDIA/cuPotential>。 / Once installed, the full text is inside your environment. The commands below print where it is and its section 2.12; see also <https://github.com/NVIDIA/cuPotential>. |

```bash
bash in_env.sh python -c "import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec('nv_openmm_plugin').origin).parent / 'notices' / 'LICENSE-cupo.txt')"
grep -n "^2.12 " "<上一条命令打印的路径 / the path the command above printed>"
```

**[中] 源码里写的 `upstream/...` 指什么。** `check_env.py`、`cupo_common.py`、`plot_on_off.py` 和三个 demo
的注释里，有些地方引用了 `upstream/` 下的文件（例如 `upstream/plugins/openmm/tests/test_bench_plugin.py`、
`upstream/tests/gpu_clocks.py`、`upstream/README.md`）；`demo2_md_on_off.py` 和 `demo3_fep_on_off.py` 的
文件开头还把许可写成 `upstream/LICENSE-cupo.txt`。`upstream/` 是开发机上的一份本地副本：
<https://github.com/NVIDIA/cuPotential> 标签 `v0.3.5`（提交 `fbfc4cb6`）的克隆，被 `.gitignore` 排除，
**你收到的目录里没有它**。这些文件都是公开的——去掉路径开头的 `upstream/`，剩下的就是它在那个仓库、
那个标签里的路径。许可不必去仓库里找：`upstream/LICENSE-cupo.txt` 和上面第一条命令打印的那个文件（装在
你环境里的 `notices/LICENSE-cupo.txt`）是同一份文本；在开发机上逐行对过，两者只有换行符不同。

**[EN] What `upstream/...` in the sources refers to.** Comments in `check_env.py`, `cupo_common.py`,
`plot_on_off.py` and the three demos cite files under `upstream/` here and there
(`upstream/plugins/openmm/tests/test_bench_plugin.py`, `upstream/tests/gpu_clocks.py` and
`upstream/README.md`, for instance), and the headers of `demo2_md_on_off.py` and `demo3_fep_on_off.py` name
the licence as `upstream/LICENSE-cupo.txt`. `upstream/` is a local copy on the development machine: a clone
of <https://github.com/NVIDIA/cuPotential> at tag `v0.3.5` (commit `fbfc4cb6`), which `.gitignore` excludes
and which **the folder you received does not have**. All of these files are public: drop the leading
`upstream/` and what remains is the path of the file in that repository at that tag. For the licence you
need not go to the repository: `upstream/LICENSE-cupo.txt` and the file the first command above prints
(`notices/LICENSE-cupo.txt` inside your environment) are one and the same text; compared line by line on
the development machine, they differ in their line endings only.

另外：OpenMM、OpenFE、AmberTools 等由 conda 装进环境的软件各有各的开源许可（在环境的
`conda-meta/` 和各包自己的文件里）；页面打包进去的前端库（React、Mol\* 等）的许可在它们各自的 npm 包里。

Besides: OpenMM, OpenFE, AmberTools and the other software conda installs into the environment come under
their own open-source licences (in `conda-meta/` of the environment and in the files of each package); the
licences of the front-end libraries bundled into the page (React, Mol\* and others) are in their npm
packages.

### 14.2 第 2.12 条，用大白话说 / Section 2.12 in plain words

**[中]** 许可的第 2 节列的是"不得做的事"，其中第 2.12 条（原文是英文，以原文为准）：

> 2.12 Distribute or disclose to third parties the output of the Software where the output reveals
> functionality or performance data pertinent to NVIDIA hardware or software products, results of
> benchmarking, competitive analysis, or regression or performance data relating to the Software or NVIDIA
> GPUs without the prior written permission from NVIDIA.

大白话：**未经 NVIDIA 事先书面许可，不得向第三方分发或披露 cuPotential 的输出所反映的性能、基准、精度或
功能数据——基准测试的结果、对比分析、回归或性能数据，不论说的是这个软件本身还是 NVIDIA GPU。**

**这对你意味着什么：**

- **你的结果是你的**：你可以自己留着，在自己的单位内部看、内部讨论、据此做内部的决定。许可的第 3 节允许
  你单位的员工和承包商在你的授权下使用这个软件。
- **未经 NVIDIA 事先书面许可，你不能把它们给第三方**。具体说，下面这些都是"输出"：`results/`、`results_quick/`
  里的任何文件（JSON、CSV、`.npy`、图、`REPORT.md`）和项目根目录的 `RESULTS.local.md`；用它们构建的
  `bundle.html` 和 `src/data/results.json`；终端输出和
  日志（里面有 ns/day、加速比、能量和力的差、自由能、GPU 的时钟和功耗读数）；`check_env.py` 打印的功能测试
  那一行；以及这些东西的截图、照片、转述的数字和用文字转述的结果。"披露"包括：论文、预印本、海报、报告、
  博客、社交媒体、公开的 git 仓库、公开的 issue、发给供应商或客户的邮件。
- **想给第三方看或用**（发表、写进给客户的材料、公开比较）：先拿到 NVIDIA 的事先书面许可——找把这个目录交给你的
  NVIDIA 联系人。
- **向 NVIDIA 反馈问题时把输出发给 NVIDIA 的联系人**是可以的（NVIDIA 不是"第三方"）；未经 NVIDIA 事先书面
  许可，不要把输出（数字或用文字转述的结果）贴到公开的 issue 里。
- `--simulate` 的输出不是 cuPotential 的数据，但其中 OFF 的数字仍然是原版 OpenMM 在 NVIDIA GPU 上的性能
  数据（如果你是在有 NVIDIA GPU 的机器上跑的）；保险起见，同样对待。
- 这不是法律意见：有疑问以许可原文和你单位法务的意见为准。

**[EN]** Section 2 of the licence lists what you may not do. Its item 2.12 reads (the English original is
authoritative):

> 2.12 Distribute or disclose to third parties the output of the Software where the output reveals
> functionality or performance data pertinent to NVIDIA hardware or software products, results of
> benchmarking, competitive analysis, or regression or performance data relating to the Software or NVIDIA
> GPUs without the prior written permission from NVIDIA.

In plain words: **the performance, benchmark, accuracy or functionality data that the output of cuPotential
reveals -- benchmark results, competitive analysis, regression or performance data, about the software
itself or about NVIDIA GPUs -- must not be distributed or disclosed to third parties without NVIDIA's prior
written permission.**

**What this means for you:**

- **Your results are yours**: keep them, look at them and discuss them inside your own organisation, and
  base internal decisions on them. Section 3 of the licence lets the employees and contractors of your
  organisation use the software on your behalf.
- **You may not give them to third parties without NVIDIA's prior written permission.** Concretely, all of the
  following is "output": every file in `results/` and `results_quick/` (JSON, CSV, `.npy`, figures,
  `REPORT.md`) and `RESULTS.local.md` in the project root; a
  `bundle.html` built from them and `src/data/results.json`; terminal output and logs (they hold ns/day,
  speedups, energy and force differences, free energies, clock and power readings of the GPU); the
  functional-test line `check_env.py` prints; and screenshots or photographs of any of these, numbers quoted
  from them and results retold in words.
  "Disclosing" includes papers, preprints, posters, reports, blog posts, social media, public git
  repositories, public issues, and e-mail to vendors or customers.
- **To show or give them to third parties** (to publish, to put them into material for customers, to compare
  in public): get NVIDIA's prior written permission first -- ask the NVIDIA contact who gave you this folder.
- **Sending output to your NVIDIA contact when you report a problem** is fine (NVIDIA is not a third party);
  without NVIDIA's prior written permission do not paste output, in numbers or retold in words, into a
  public issue.
- The output of `--simulate` is not cuPotential data, but its OFF numbers are still performance data of stock
  OpenMM on an NVIDIA GPU (when you ran it on a machine that has one); to be on the safe side, treat it the
  same way.
- This is not legal advice: in doubt, the text of the licence and the opinion of your organisation's counsel
  decide.

### 14.3 哪些东西有意不进 git、不进交付压缩包，为什么 / What is deliberately kept out of git and out of the hand-over archive, and why

| 路径 / path | 是什么 / what it is | 为什么不进 git、也不进交付压缩包 / why it stays out of git and out of the hand-over archive |
|---|---|---|
| `results/`、`results_quick/` | 你的测量结果，和 `--quick` 的结果 / your measurements, and the results of `--quick` | 第 2.12 条：未经 NVIDIA 事先书面许可，不得向第三方分发或披露性能、基准、精度或功能数据。`--quick` 的数字虽然不是测量结果，也是插件在 GPU 上的输出。 / Section 2.12: performance, benchmark, accuracy or functionality data must not be distributed or disclosed to third parties without NVIDIA's prior written permission. The numbers of `--quick` are no measurements, yet they are output of the plugin on a GPU all the same. |
| `results_simulated/` | `--simulate` 的输出 / the output of `--simulate` | 不是 cuPotential 的数据，但也不该和任何东西混在一起。 / Not cuPotential data, but it should not get mixed with anything either. |
| `viz/on_off_dashboard/bundle.html`、`viz/on_off_dashboard/src/data/results.json` | 构建出的页面，和页面收集到的结果 / the built page and the results it collected | 用真实结果构建时，它们把那些结果原样带在里面。提交进 git 的是合成样例 `src/data/sample.json`。 / Built from real results, they carry those results inside. What is committed instead is the synthetic sample `src/data/sample.json`. |
| `notes_measured/`、`plans/` | 开发机上的测量笔记和本地的工作流脚本 / measurement notes and local workflow scripts of the development machine | 里面引用了实测数字和本机路径。你收到的目录里没有它们。 / They quote measured numbers and local paths. The folder you received does not have them. |
| `upstream/` | 开发机上 cuPotential 上游仓库的本地克隆（<https://github.com/NVIDIA/cuPotential>，标签 `v0.3.5`），只读，只作 API 参考。源码注释和 demo2、demo3 的文件开头里写的 `upstream/...` 路径指的就是它。 / the local clone of the upstream cuPotential repository on the development machine (<https://github.com/NVIDIA/cuPotential>, tag `v0.3.5`), read-only and for API reference only. It is what the `upstream/...` paths in source comments and in the headers of demo2 and demo3 point into. | 它是别人的仓库，不属于本项目。**你收到的目录里没有它**，运行也不需要它：那些路径引用的文件都在上面那个公开仓库的同一个标签里（去掉开头的 `upstream/`），许可的全文在你自己的环境里（[14.1](#licence) 的命令打印它的位置）。 / It is somebody else's repository and no part of this project. **The folder you received does not have it**, and nothing needs it to run: every file those paths cite is in the public repository above at the same tag (drop the leading `upstream/`), and the full licence text is inside your own environment (the command in [14.1](#licence) prints where). |
| `results/REPORT.md`、`RESULTS.local.md`、`results_archive/` | `report_results.py` 写的报告（在结果目录里；完整的测量之后 `run_all.sh` 还在项目根目录留一份一模一样的 `RESULTS.local.md`）；你自己留存的以前的运行（一次一个子目录）/ the report `report_results.py` writes (inside the results directory; after the full measurement `run_all.sh` also leaves an identical copy, `RESULTS.local.md`, in the project root); earlier runs you keep (one subfolder per run) | 全是实测数字，同上。 / Measured numbers throughout, as above. |
| 项目目录里的日志和截图（`*.log`、`nohup.out`、图片）/ logs and screenshots inside the project folder (`*.log`, `nohup.out`, pictures) | 你自己存下来的终端输出、页面截图 / terminal output and screenshots of the page that you saved yourself | **`.gitignore` 管不到它们**：请放在 `results/` 下面或项目之外。`make_handover.sh` 拒绝打包日志和没有登记过的图片（[第 15 节](#handover)）。 / **`.gitignore` does not cover them**: keep them under `results/` or outside the project. `make_handover.sh` refuses to pack a log or a picture that was not registered ([section 15](#handover)). |
| `.cupo_env` | 一行：本机 conda 环境的目录（`setup_env.sh` 写的）/ one line: the directory of this machine's conda environment (written by `setup_env.sh`) | 只对本机有意义，还带着你的用户名。和上面几行一样由 `.gitignore` 排除；`make_handover.sh` 另外再把它从清单里去掉一次。 / It means something on this machine only and carries your user name. `.gitignore` excludes it like the rows above, and `make_handover.sh` takes it off its list once more. |
| `node_modules/`、`dist/`、`.parcel-cache/`、`__pycache__/`、`.pytest_cache/`、`.ruff_cache/` | 依赖、构建的中间产物、缓存 / dependencies, intermediate build output, caches | 可以重新生成。 / They can be regenerated. |

**[中]** 出于同一个原因，**你收到的源文件里没有任何实测数字**：注释、文档字符串、帮助文本和这份 README 里
出现的数只有四类——代码用到的阈值和默认值、NVIDIA 公开材料里的数（注明出处）、大小和个数（原子数、窗口数、
下载量）、版本和要求。测试里的夹具数据是编造的。

**[EN]** For the same reason **the source files you received hold no measured number**: the numbers in
comments, docstrings, help texts and in this README are of four kinds only -- thresholds and defaults the
code uses, numbers from NVIDIA's public material (with their source), sizes and counts (atoms, windows,
download sizes), and versions and requirements. The fixture data of the tests is invented.

---

<a id="handover"></a>

## 15. 把项目交给别人 / Handing the project over

```bash
bash scripts/make_handover.sh --list                                  # 先看会打包哪些文件 / first look at what would be packed
bash scripts/make_handover.sh                                         # 写到项目旁边 / written next to the project: ../<folder>-handover-<date>.tar.gz
bash scripts/make_handover.sh /path/to/26-cupotential-openmm-md.zip   # 或者指定路径，.tar.gz / .tgz / .zip / or an explicit path
```

**[中]** `scripts/make_handover.sh` 把项目打成一个可以交出去的压缩包（需要在 git 检出里运行，只用 `git`、
`tar` 或 `zip`、`bash`）：

- **打包什么**：正好是 git 跟踪的、或者会跟踪的文件——在项目根目录执行 `git ls-files -co
  --exclude-standard` 得到的那些（去掉工作区里已经删除的文件；`.cupo_env` 被 `.gitignore` 排除，本来就不在
  其中）。也就是：全部源码、`data/`、`tests/`、`docs/`、`.vscode/`、`scripts/`、页面的源码和合成样例。约 170
  个文件，解压后约 18 MB，压缩包约 12 MB。里面的图片**只有 `docs/img/` 下那两张合成样例的图**
  （[第 1 节](#what)用的，数字都是编造的）；没有任何对着真实结果拍的图。
- **不打包什么**：所有被 `.gitignore` 排除的东西（[14.3](#licence) 的那张表）——`results*/`、
  `notes_measured/`、`plans/`、`upstream/`、构建出的 `bundle.html`、`node_modules/`、缓存。所以收到的人
  **没有任何结果，也没有构建好的页面**：他们自己建环境、自己跑、自己构建。
- **它会拒绝**（退出码 1，不留下压缩包），只要清单里有：
  - 被 git 忽略的文件；名字以 `results` 开头的目录（`results/`、`results_quick/`、`results_simulated/`、
    `results_archive/` ...）、`notes_measured/`、`plans/`、`upstream/` 下的文件；
  - `bundle.html` 或 `src/data/results.json`；名字是 demo 输出的文件（例如你曾经用 `--out` 把结果写到了
    项目里的别的目录）；`report_results.py` 的报告（名叫 `REPORT.md`、`RESULTS.local.md` 的文件，以及第一行
    是报告标题的任何 `.md` / `.txt`，也就是另起了名字的报告）；
  - **日志和存下来的终端输出**：`*.log`、`nohup.out`、`*.out`、`*.err`（例如
    `bash in_env.sh bash run_all.sh | tee run.log` 留在项目根目录的 `run.log`——里面全是实测数字，而
    `.gitignore` 管不到它）；
  - **没有登记过的图片或视频**（png、jpg、svg、pdf、mp4 ...）：截图改个名字就认不出来了，所以规则反过来
    ——图片必须先登记在 `scripts/handover_pictures.sha256` 里（路径加 SHA-256），并且内容和登记时一样，
    才能外传。`docs/img/` 下那两张合成样例的图也不例外：它们各要有一行。换图或加图之前要做什么，见
    [`scripts/README.md`](scripts/README.md)。

  它会列出这些文件；把它们移出项目再运行。
- **存成别的名字的终端输出它认不出来**（例如 `tee run.txt`）。所以 `--list` 在清单后面把**还没有提交**的
  文件一个一个列出来（`not committed / 未提交: ...`）：交出去之前逐个看一眼。
- **它打印**：压缩包的路径、文件数（其中有多少还没有提交）、解压后和压缩后的大小、SHA-256、核对的结果，
  以及一段提醒：哪些东西不能加进这个压缩包、也不能和它一起发出去。
- **收到的人怎么开始**：解压得到一个目录 `26-cupotential-openmm-md/`，进入它，按本文的
  [快速开始](#quick-start)做。收到压缩包的一方没有 `.git`，不能再用这个脚本打包：要转交，请直接转发收到的
  那个压缩包。

**交出去之前的检查清单：** (1) `bash scripts/make_handover.sh --list` 看一眼清单，确认没有随手放进项目的
东西；(2) 不要把 `results/`、截图、日志、`bundle.html` 另外附上；(3) 邮件正文里也不要引用实测的数字，
也不要用文字转述测量的结果；(4) 提醒对方读本文开头的那一条和[第 14 节](#licence)。

**[EN]** `scripts/make_handover.sh` packs the project into one archive that can be handed over (it has to run
inside a git checkout and uses `git`, `tar` or `zip`, and `bash` only):

- **What it packs**: exactly the files git tracks or would track -- what `git ls-files -co
  --exclude-standard` lists in the project root (minus files deleted from the working tree; `.cupo_env` is
  excluded by `.gitignore` and never among them). That is: all sources, `data/`, `tests/`, `docs/`,
  `.vscode/`, `scripts/` and the sources of the page with the synthetic sample. About 170 files, about 18 MB
  unpacked and about 12 MB as an archive. **The only pictures in it are the two of the synthetic sample
  under `docs/img/`** (the ones [section 1](#what) uses; every number in them is invented); there is no
  picture taken from real results.
- **What it leaves out**: everything `.gitignore` excludes (the table in [14.3](#licence)) -- `results*/`,
  `notes_measured/`, `plans/`, `upstream/`, a built `bundle.html`, `node_modules/` and the caches. Whoever
  receives it therefore has **no results and no built page**: they create the environment, run and build for
  themselves.
- **It refuses** (exit status 1, no archive left behind) as soon as the list holds:
  - a git-ignored file; a file under a folder whose name starts with `results` (`results/`,
    `results_quick/`, `results_simulated/`, `results_archive/` ...), under `notes_measured/`, `plans/` or
    `upstream/`;
  - a `bundle.html` or a `src/data/results.json`; a file named like an output of a demo (results you once
    wrote into another folder of the project with `--out`, for instance); a report of `report_results.py`
    (a file called `REPORT.md` or `RESULTS.local.md`, and any `.md` / `.txt` whose first line is the title
    of a report, i.e. a report under another name);
  - **a log or saved terminal output**: `*.log`, `nohup.out`, `*.out`, `*.err` (the `run.log` that
    `bash in_env.sh bash run_all.sh | tee run.log` leaves in the project root, for instance: it is full of
    measured numbers, and `.gitignore` does not cover it);
  - **a picture or video that was not registered** (png, jpg, svg, pdf, mp4 ...): a renamed screenshot
    cannot be told by its name, so the rule is turned round -- a picture leaves only when
    `scripts/handover_pictures.sha256` lists it (path and SHA-256) and its content is still what was
    registered. The two pictures of the synthetic sample under `docs/img/` are no exception: each needs its
    line. What has to be done before a picture is replaced or added is in
    [`scripts/README.md`](scripts/README.md).

  It lists those files; move them out of the project and run it again.
- **Terminal output saved under another name is not recognised** (`tee run.txt`, for instance). This is why
  `--list` names, after the list, every file that is **not committed yet** (`not committed / 未提交: ...`):
  look at each of them before you hand anything over.
- **It prints** the path of the archive, the number of files (and how many of them are not committed yet),
  the size unpacked and packed, the SHA-256, the outcome of its verification, and a reminder of what must not
  be added to the archive or sent along with it.
- **How the receiver starts**: unpacking gives one folder `26-cupotential-openmm-md/`; change into it and
  follow the [quick start](#quick-start) of this document. Whoever received the archive has no `.git` and
  cannot pack again with this script: to pass the project on, forward the archive as it was received.

**A checklist before handing over:** (1) look at the list with `bash scripts/make_handover.sh --list` and
make sure nothing is in it that was merely dropped into the project; (2) do not attach `results/`,
screenshots, logs or a `bundle.html` separately; (3) quote no measured number and retell no measured result
in words in the accompanying e-mail either; (4) point the receiver to the note at the top of this document
and to [section 14](#licence).

---

<a id="map"></a>

## 16. 文件地图 / A map of every file and folder

**[中]** 你收到的目录里的每一个文件和目录，一行一个。标 ★ 的是入口（你会直接运行的）。运行之后才出现的
目录列在后面。

**[EN]** Every file and folder of what you received, one line each. A ★ marks an entry point (something you
run yourself). The folders that appear only after running are listed further down.

**项目根目录 / the project root**

| 路径 / path | 是什么 / what it is |
|---|---|
| `README.md` | 本文件 / this file |
| ★ `setup_env.sh` | 建 conda 环境 `cupotential`，最后体检一遍（[第 4 节](#install)）/ creates the conda environment `cupotential` and checks it ([section 4](#install)) |
| ★ `in_env.sh` | 在环境里运行一条命令：找到环境、激活、切到项目目录 / runs one command inside the environment: finds it, activates it, changes into the project folder |
| ★ `check_env.py` | 环境体检：这台机器现在能不能做真实的 ON/OFF 对比（[第 5 节](#check)）/ the environment check: can this machine run a real ON/OFF comparison right now ([section 5](#check)) |
| ★ `demo1_simple_md.py` | demo1：一条路径一条 MD 轨迹，"是不是同一个物理" / demo1: one MD trajectory per arm, "is it the same physics" |
| ★ `demo2_md_on_off.py` | demo2：MD 速度基准，带标记和精度对比 / demo2: the MD throughput benchmark, with flags and the accuracy comparison |
| ★ `demo3_fep_on_off.py` | demo3：TYK2 上的蛋白-配体相对结合自由能，两支，MBAR / demo3: the protein-ligand relative binding free energy on TYK2, two legs, MBAR |
| ★ `run_all.sh` | 体检 + 三个 demo + 重画图 + 文字报告 + 状态表（[6.5](#run-all)）/ the check, the three demos, the redraw, the written report and a status table ([6.5](#run-all)) |
| ★ `plot_on_off.py` | 从结果 JSON 画静态图；也可以单独运行来重画（[7.1](#results)）/ draws the static figures from the result JSON; runs on its own to redraw ([7.1](#results)) |
| ★ `report_results.py` | 把一个结果目录写成一份文字报告 `REPORT.md`（[7.3](#results)）；`run_all.sh` 在最后调用它，也可以单独运行；只用标准库，不需要 GPU / writes one results directory up as a report, `REPORT.md` ([7.3](#results)); `run_all.sh` calls it at its end, and it runs on its own as well; standard library only, no GPU |
| `cupo_common.py` | 引擎：ON / OFF 两条路径的建法、预检查、计时、安静检查、GPU 遥测、环境记录、结果文件、共用的命令行选项 / the engine: building the ON and OFF arms, the pre-checks, the timing, the quiet check, GPU telemetry, the environment record, result files and the shared command-line options |
| `cupo_alchemy.py` | FEP：把 OpenFE 杂化体系的非键力融合成插件能接受的一个力；约化势和 MBAR 分析 / FEP: fuses the nonbonded forces of an OpenFE hybrid System into one force the plugin accepts; reduced potentials and the MBAR analysis |
| `cupo_targets.py` | 读 `data/` 里的自带体系（核对 SHA-256 和原子数），交给 demo / reads the vendored systems under `data/` (verifying SHA-256 and atom counts) for the demos |
| `cupo_sim.py` | 模拟器：在没有 NVIDIA GPU 的机器上冒充插件的 Python 接口，只用来检查流程（[6.7](#run)）；不是 NVIDIA 的软件 / the simulator: stands in for the plugin's Python interface on a machine without an NVIDIA GPU, for control-flow checks only ([6.7](#run)); not NVIDIA software |
| `pytest.ini` | pytest 的设置：只收集 `tests/`，把 `upstream/`、`results*/`、`viz/` 和其余没有测试的目录挡在外面 / the pytest settings: collects `tests/` only and keeps `upstream/`, `results*/`, `viz/` and the other folders without tests out |
| `.gitignore` | 把测量结果、上游副本、缓存和只对本机有意义的 `.cupo_env` 排除在 git 之外（[14.3](#licence)）/ keeps measurements, the upstream copy, caches and the machine-local `.cupo_env` out of git ([14.3](#licence)) |
| `.gitattributes` | 强制文本文件用 LF 换行（脚本在 Linux 里运行）/ forces LF line endings for text files (the scripts run on Linux) |

**`.vscode/` —— Cursor / VS Code 的配置（[第 8 节](#cursor)）/ the Cursor / VS Code configuration ([section 8](#cursor))**

| 路径 / path | 是什么 / what it is |
|---|---|
| `.vscode/tasks.json` | 15 个 `cuPotential: ...` 任务，两种打开方式都能用 / the 15 `cuPotential: ...` tasks, which work in both ways of opening the folder |
| `.vscode/launch.json` | 12 个运行 / 调试配置，只在连到 WSL 时能用 / the 12 run / debug configurations, for a window attached to WSL only |
| `.vscode/settings.json` | 解释器、测试、换行符、格式化的设置 / interpreter, testing, line-ending and formatting settings |
| `.vscode/extensions.json` | 推荐安装的扩展 / the recommended extensions |

**`data/` —— 随项目提供的输入（[第 10 节](#inputs)）/ the vendored inputs ([section 10](#inputs))**

| 路径 / path | 是什么 / what it is |
|---|---|
| `data/README.md` | 每个目录和文件是什么；九个体系的原子数和盒子；TYK2 的 FEP 输入 / what every folder and file is; atom counts and boxes of the nine systems; the FEP inputs of TYK2 |
| `data/PROVENANCE.md` | 每个文件从哪里来、许可证、SHA-256、没有改动什么 / where each file comes from, its licence, its SHA-256, and what was not changed |
| `data/LICENSE-apache.cuPotential.txt` | Apache License 2.0 的全文（取自 cuPotential 仓库）/ the full text of the Apache License 2.0 (from the cuPotential repository) |
| `data/jacs_set/<name>/solvated.pdb.gz` | 八个已溶剂化的蛋白：`mcl1`、`thrombin`、`tyk2`、`ptp1b`、`jnk1`、`p38`、`bace`、`cdk2` / the eight solvated proteins |
| `data/jacs_set/PROVENANCE.upstream.md` | 上游对这些数据集来历的说明 / upstream's account of where its datasets come from |
| `data/water_100k/solvated.pdb.gz` | 100,002 个原子的纯水盒子 / the box of pure water, 100,002 atoms |
| `data/tyk2_rbfe/system.xml.gz`, `positions.npz`, `manifest.upstream.json` | 冻结的 TYK2 FEP 体系：System、坐标 / 速度 / 盒子、上游的清单（demo3 的复合物一支读这三个）/ the frozen TYK2 FEP system: the System, positions / velocities / box and upstream's manifest (the three files the complex leg of demo3 reads) |
| `data/tyk2_rbfe/expressions.json`, `preparation.json`, `README.upstream.md`, `PROVENANCE.upstream.md` | 上游对冻结体系的记录和说明（代码不读）/ upstream's records and documents of the frozen system (not read by the code) |
| `data/tyk2_openfe_benchmarks/protein.pdb`, `ligands_antechamber_am1bcc.sdf` | TYK2 的蛋白和 16 个配体（坐标、电荷、实验值）/ the TYK2 protein and 16 ligands (coordinates, charges, experimental values) |
| `data/tyk2_openfe_benchmarks/PREPARATION_DETAILS.md`, `LICENSE.openfe-benchmarks` | 数据集的说明和它的 MIT 许可证 / the dataset's note and its MIT licence |

**`tests/` —— 纯 CPU 的测试（[第 11 节](#tests)）/ the CPU-only tests ([section 11](#tests))**

| 路径 / path | 是什么 / what it is |
|---|---|
| `tests/README.md` | 每个测试文件证明什么，怎么运行 / what each test file proves and how to run them |
| `tests/test_cupo_common.py` | 计时和判定的规则、安静检查、等待预算 / the rules around the timing and the verdicts, the quiet check, the wait budget |
| `tests/test_cupo_targets.py` | 自带数据和代码说的一致；九个体系建得出来 / the vendored data is what the code says it is; the nine systems build |
| `tests/test_demo1_stats.py` | demo1 的统计量和帧文件 / the statistics and the frame file of demo1 |
| `tests/test_demo2_aggregation.py` | demo2 的合并、标记、加速比、退出码、复现命令 / pooling, flags, speedup, exit status and reproducer of demo2 |
| `tests/test_demo3_comparison.py` | demo3 的两路对比、盈亏平衡点、续跑 / the comparison of the arms, the break-even and the resume of demo3 |
| `tests/test_demo3_legs.py` | demo3 的两支、共用的 Context、结合自由能 / the two legs, the shared Context and the binding free energy of demo3 |
| `tests/test_fused_expression.py` | 融合后的表达式等于原来的两个力（Reference 平台）/ the fused expression equals the two original forces (Reference platform) |
| `tests/test_mbar_estimate.py` | MBAR 的估计在有解析解的体系上是对的 / the MBAR estimate is right on a system with an analytic solution |
| `tests/test_plot_on_off.py` | 图在各种形状的数据下都画得出来 / the figures can be drawn from data of every shape |
| `tests/test_report_results.py` | 文字报告在各种形状的数据下都写得出来，并且只写文件里有的数 / the written report can be written from data of every shape and states only numbers the files hold |

**`scripts/` —— 管理项目用的脚本 / helpers for managing the project**

| 路径 / path | 是什么 / what it is |
|---|---|
| `scripts/README.md` | 这个目录的说明 / the description of this folder |
| ★ `scripts/make_handover.sh` | 打交付压缩包，带安全检查（[第 15 节](#handover)）/ builds the hand-over archive, with its safety checks ([section 15](#handover)) |
| `scripts/handover_pictures.sha256` | 批准随项目外传的图片清单（路径加 SHA-256）：要外传的每一张图都得在这里有一行，`docs/img/` 下的两张也一样；`make_handover.sh` 拒绝打包不在其中的图片 / the list of pictures approved to leave with the project (path and SHA-256): every picture that is to leave needs a line here, the two under `docs/img/` included, and `make_handover.sh` refuses a picture that is not on it |
| `scripts/scrub_check/README.md` | 核对"许可清理没有改动逻辑"的说明 / how the claim "the licence scrub changed no logic" is checked |
| `scripts/scrub_check/ast_logic_equiv.py` | 核对工具：比较一个 Python 文件的两个版本，除字符串文字之外的语法树必须相同 / the checker: compares two versions of a Python file, whose syntax trees have to be identical apart from the text of string literals |
| `scripts/scrub_check/pre_scrub_snapshot.sha256`, `ast_check_20261127.txt`, `words_scrub_snapshot.sha256`, `ast_check_words_20261127.txt`, `fingerprints_20261127.txt` | 两次许可清理各自的快照校验值和核对工具的输出，以及第二次清理前后八个模块的指纹对照 / for each of the two licence scrubs the checksums of the snapshot taken before it and the output of the checker, plus the fingerprints of the eight modules before and after the second scrub |

**`docs/` —— 本文用的图片 / the pictures this document uses**

| 路径 / path | 是什么 / what it is |
|---|---|
| `docs/README.md` | 这个目录的说明：两张图各是什么，怎么换图 / the description of this folder: what the two pictures are and how a picture is replaced |
| `docs/img/workbench_sample_system.png` | 页面的图：工作台里选中一个基准蛋白。拍的是**合成样例**的页面，图里的数字都是编造的 / a picture of the page: a benchmark protein selected in the Workbench. It shows the page of the **synthetic sample**; every number in it is invented |
| `docs/img/workbench_sample_fep_edge.png` | 页面的图：FEP 的那条边，配体在结合口袋里。同样是合成样例，数字都是编造的 / a picture of the page: the FEP edge with the ligand in the binding site. The synthetic sample again; every number is invented |

**`viz/on_off_dashboard/` —— 交互页面 "cuPotential Workbench"（[7.2](#results)）/ the interactive page ([7.2](#results))**

| 路径 / path | 是什么 / what it is |
|---|---|
| `viz/on_off_dashboard/README.md` | 页面的完整说明：三个模式、每一栏、键盘、验证行、三维引擎、每个源文件 / the full description of the page: the three modes, every pane, the keyboard, the validation rows, the 3D engine and every source file |
| ★ `viz/on_off_dashboard/build.sh` | 收集结果、打包、内联成 `bundle.html` / collects the results, bundles and inlines into `bundle.html` |
| `viz/on_off_dashboard/scripts/collect_results.py` | 收集器：结果和结构合成一个 JSON，家目录写成 `~` / the collector: results and structures into one JSON, home directories written as `~` |
| `viz/on_off_dashboard/scripts/make_sample.py` | 生成合成样例 `src/data/sample.json` / generates the synthetic sample `src/data/sample.json` |
| `viz/on_off_dashboard/scripts/test_collect_results.py` | 收集器和样例的自测（只用标准库）/ the self-test of the collector and the sample (standard library only) |
| `viz/on_off_dashboard/scripts/check_page.mjs` | 用无头浏览器检查构建好的页面 / the automated look at a built page in a headless browser |
| `viz/on_off_dashboard/index.html`, `src/main.tsx`, `src/App.tsx` | 页面的入口 / the entry of the page |
| `viz/on_off_dashboard/src/workbench/` | 工作台模式：外壳、三栏、各种舞台、检查器、验证、下载 / the Workbench mode: the shell, the three panes, the stages, the inspector, validation, downloads |
| `viz/on_off_dashboard/src/demo/` | 演示模式的七幕 / the seven scenes of the Story mode |
| `viz/on_off_dashboard/src/sections/` | 报告模式的各节 / the sections of the Report mode |
| `viz/on_off_dashboard/src/components/` | 图表的基本部件和表单控件 / chart primitives and form controls |
| `viz/on_off_dashboard/src/lib/` | 从数据算出来的东西：类型、导出量、判定和句子、数据质量、格式 / everything computed from the data: types, derived numbers, verdicts and sentences, data quality, formats |
| `viz/on_off_dashboard/src/mol/`, `src/mol-molstar/` | 三维视图：与引擎的约定、React 封装，和 Mol\* 引擎（`src/mol-molstar/README.md` 有细节）/ the 3D view: the contract with the engine, its React wrapper and the Mol\* engine (`src/mol-molstar/README.md` has the details) |
| `viz/on_off_dashboard/src/i18n/` | 中英两种语言 / the two languages |
| `viz/on_off_dashboard/src/data/sample.json` | 合成样例（提交进 git 的那一份数据）/ the synthetic sample (the one data file that is committed) |
| `viz/on_off_dashboard/src/index.css`, `src/fonts.css`, `tailwind.config.cjs` | 样式、两种主题的设计变量、嵌入的字体 / styles, the design tokens of both themes, the embedded fonts |
| `viz/on_off_dashboard/package.json`, `pnpm-lock.yaml`, `pnpm-workspace.yaml` | 依赖的清单和锁定的版本 / the dependencies and their locked versions |
| `viz/on_off_dashboard/.parcelrc`, `.postcssrc`, `.oxlintrc.json`, `components.json`, `tsconfig*.json`, `vite.config.ts`, `.gitignore` | 打包器、样式、lint、TypeScript、开发服务器的配置，以及这个目录自己的忽略规则 / the configuration of the bundler, the styles, the linter, TypeScript and the development server, and this folder's own ignore rules |

**运行之后才出现的 / What appears only after running**（都被 `.gitignore` 排除，所以既不进 git，也不进交付压缩包 / all of them are excluded by `.gitignore` and therefore reach neither git nor the hand-over archive）

| 路径 / path | 谁写的 / written by | 是什么 / what it is |
|---|---|---|
| `.cupo_env` | `setup_env.sh` | 一行：环境的目录 / one line: the directory of the environment |
| `results/` | 三个 demo、`plot_on_off.py`、`report_results.py` | **你的测量结果**（文件见 6.2 到 6.4），以及文字报告 `REPORT.md` / **your measurements** (the files are listed in 6.2 to 6.4) and the written report `REPORT.md` |
| `RESULTS.local.md` | `run_all.sh`（经由 `report_results.py --also`）/ `run_all.sh` (through `report_results.py --also`) | `results/REPORT.md` 的一份一模一样的副本，放在项目根目录；只有完整的测量（默认的 `results/`）才写（[7.3](#results)）/ an identical copy of `results/REPORT.md` in the project root; written for the full measurement (the default `results/`) only ([7.3](#results)) |
| `results_quick/`, `results_simulated/` | 加了 `--quick` / `--simulate` 的 demo、`plot_on_off.py`、`report_results.py` / the demos with `--quick` / `--simulate`, `plot_on_off.py`, `report_results.py` | 不是测量结果的输出；经由 `run_all.sh` 运行时，里面也有一份它自己的 `REPORT.md` / output that is not a measurement; after a run through `run_all.sh` it holds a `REPORT.md` of its own as well |
| `viz/on_off_dashboard/bundle.html`, `src/data/results.json` | `build.sh` | 构建出的页面，和它收集到的结果 / the built page and the results it collected |
| `viz/on_off_dashboard/node_modules/`, `dist/`, `.parcel-cache/` | `build.sh` | 依赖和构建的中间产物 / dependencies and intermediate build output |
| `__pycache__/`, `.pytest_cache/` | Python、pytest | 缓存 / caches |

**各目录自己的 README / The per-folder READMEs**：[`data/README.md`](data/README.md)、
[`data/PROVENANCE.md`](data/PROVENANCE.md)、[`tests/README.md`](tests/README.md)、
[`docs/README.md`](docs/README.md)、
[`scripts/README.md`](scripts/README.md)、[`scripts/scrub_check/README.md`](scripts/scrub_check/README.md)、
[`viz/on_off_dashboard/README.md`](viz/on_off_dashboard/README.md)、
[`viz/on_off_dashboard/src/mol-molstar/README.md`](viz/on_off_dashboard/src/mol-molstar/README.md)。每个
Python 和 shell 文件的开头也有一段完整的说明（用途、流程、输入输出、退出码）。

Besides, every Python and shell file starts with a full header of its own (purpose, flow, inputs and outputs,
exit status).

---

<a id="faq"></a>

## 17. 常见问题，以及向谁反馈 / FAQ, and where to report problems

**1. 我没有 NVIDIA GPU，能看个大概吗？ / I have no NVIDIA GPU; can I get an impression?**

- **[中]** 能看页面：`bash viz/on_off_dashboard/build.sh --sample` 只需要 Node.js，构建出的是合成样例的页面
  （数字是编造的）。能检查脚本的流程：在装了 OpenMM 的机器上给 demo 加 `--simulate`（[6.7](#run)）。但得不到
  任何关于 cuPotential 的数字。
- **[EN]** You can look at the page: `bash viz/on_off_dashboard/build.sh --sample` needs Node.js only and
  builds the page of the synthetic sample (with invented numbers). You can check the control flow of the
  scripts: add `--simulate` to a demo on a machine that has OpenMM ([6.7](#run)). You get no number about
  cuPotential that way.

**2. 完整跑一遍要多久？ / How long does the full run take?**

- **[中]** 由默认设置的模拟长度和测量次数决定：demo1 每条路径 200 ps，另加 20 ps 预平衡；demo2 是 88 次
  测量；demo3 是两支 × 两路 × 11 个窗口，每个窗口在原版 OpenMM 上平衡 20 ps、每一路采样 100 ps。在你的 GPU
  上是多久，由你自己的运行来说。它是一个放着不管的任务。demo2 开始时打印它按选项算出的估计（下限）；
  `run_all.sh` 结尾的状态表列出每一步在你的机器上实际用了多久。想先知道个大概：先跑 `bash in_env.sh bash
  run_all.sh --quick`，它用最短的设置把每一步都走一遍，确认流程；再单独跑 `demo2_md_on_off.py --systems
  tyk2 --out results/tyk2_only`（8 次测量）得到一个体系的真实测量。
- **[EN]** That is set by the simulated lengths and the number of measurements of the default settings:
  200 ps per arm plus 20 ps of equilibration in demo1; 88 measurements in demo2; two legs × two arms × 11
  windows in demo3, every window equilibrated for 20 ps on stock OpenMM and sampled for 100 ps per arm. How
  long that is on your GPU is for your own run to say. It is a job to leave alone. demo2 prints its own
  estimate (a lower bound computed from the options) when it starts, and the status table at the end of
  `run_all.sh` lists how long every step really took on your machine. For a first idea: run
  `bash in_env.sh bash run_all.sh --quick` first, which exercises every step with the shortest settings and
  confirms the pipeline; then `demo2_md_on_off.py --systems tyk2 --out results/tyk2_only` (8 measurements)
  gives a real measurement of one system.

**3. 我的加速比应该落在 NVIDIA 公布的范围里吗？ / Should my speedup fall inside the range NVIDIA published?**

- **[中]** 不一定。NVIDIA 公布的范围（[7.1](#results)）是在另外七种 GPU、另外六个体系上测的，图里把它画成
  背景，不是要达到的目标。先看你的结果是不是 `clean`、有没有 `clock_mismatch` 的说明（[6.6](#quiet)），再看
  体系：你测的体系不是那次发布里的六个体系，加速比不必落在那个范围里。
- **[EN]** Not necessarily. The range NVIDIA published ([7.1](#results)) was measured on seven other GPUs
  and six other systems; the figure draws it as context, not as a target. Check first whether your result is
  `clean` and whether it carries the note `clock_mismatch` ([6.6](#quiet)), then look at the systems: yours
  are not the six systems of that publication, and a speedup need not fall into that range.

**4. ON 和 OFF 的自由能之间的差别怎么判断？ / How do I read a difference between the free energies of ON and OFF?**

- **[中]** 两路的随机数序列不同，默认每个窗口只采 100 ps，所以差别要和它的统计误差比：看
  `demo3_fep_binding.json` 的 `comparison` 里 ON 减 OFF 是合成标准误的多少倍，以及哈密顿量检查有没有
  `OUTSIDE LIMITS`。要更小的误差，用 `--prod-ps` 加长采样。
- **[EN]** The two arms draw different random numbers and sample only 100 ps per window by default, so the
  difference has to be read against its statistical error: look at how many combined standard errors ON
  minus OFF is (`comparison` in `demo3_fep_binding.json`), and at whether the Hamiltonian check shows
  `OUTSIDE LIMITS`. For a smaller error lengthen the sampling with `--prod-ps`.

**5. 可以测我自己的体系吗？ / Can I measure a system of my own?**

- **[中]** 普通 MD 可以：demo1 的 `--system pdb:<文件>` 和 demo2 的 `--systems pdb:<文件>` 读一个已溶剂化的
  PDB（带周期盒，Amber14 + TIP3P 认得的残基）。体系要满足插件的限制（[9.2](#how)）：盒子每个方向 ≥ 2.781 nm
  （NPT）。FEP 的边目前只有内置的两条。这条路径只用一个 PDB 试过（把自带的 `mcl1` 解压出来再用 `pdb:` 读入，`--quick`）；
  别的 PDB 没有试过。
- **[EN]** For plain MD, yes: `--system pdb:<file>` of demo1 and `--systems pdb:<file>` of demo2 read a
  solvated PDB (with a periodic box, and residues Amber14 + TIP3P know). The system has to respect the limits
  of the plugin ([9.2](#how)): every box width ≥ 2.781 nm (NPT). For FEP only the two built-in edges exist.
  This path was tried with one PDB only (the vendored `mcl1` structure, decompressed and read back through
  `pdb:`, with `--quick`); no other PDB was tried.

**6. 可以同时跑两个 demo，或者一边跑一边用这台机器吗？ / May I run two demos at once, or use the machine meanwhile?**

- **[中]** 不要。两个 demo 会互相干扰对方的测量（并且互相等待对方让出 GPU）；浏览器里的视频、WebGL 页面、
  编译、测试套件都会让结果被标记。测量期间让机器闲着。
- **[EN]** Please do not. Two demos disturb each other's measurements (and wait for each other to leave the
  GPU); a video or a WebGL page in a browser, a compilation or the test suite all get results flagged. Leave
  the machine idle while it measures.

**7. 结果可以发给同事吗？ / May I send the results to a colleague?**

- **[中]** 同一个单位内部、被授权使用这个软件的同事：可以。单位之外的任何人：未经 NVIDIA 事先书面许可不可以
  （[第 14 节](#licence)）。
- **[EN]** To a colleague inside your own organisation who is authorised to use the software: yes. To anybody
  outside it: not without NVIDIA's prior written permission ([section 14](#licence)).

**8. 页面可以放到内部网站上吗？ / May I put the page on an internal web site?**

- **[中]** `bundle.html` 是一个自包含的静态文件，放到任何静态文件服务上都能打开。但它里面嵌着你的实测结果：
  只能放在第 14 节允许的范围内（单位内部、有访问控制）。
- **[EN]** `bundle.html` is one self-contained static file and opens from any static file server. But it has
  your measured results embedded: keep it within what section 14 allows (inside your organisation, behind
  access control).

**向谁反馈 / Where to report problems**

- **[中]** 关于这个项目（脚本报错、文档哪一步不对、结果看不懂）：找**把这个目录交给你的 NVIDIA 联系人**。
  请附上：(1) 出错的那条完整命令；(2) `bash in_env.sh python check_env.py` 的完整输出；(3) 出错命令最后
  约 50 行输出；(4) 对应结果 JSON 里的 `environment` 一块（里面有版本、GPU、驱动、命令行和代码指纹）。这些
  内容带着你机器上的测量数字：**发给 NVIDIA 的联系人；未经 NVIDIA 事先书面许可，不要贴到公开的地方，也不要
  发给别的第三方**。
- 关于 cuPotential 插件本身（不经过本项目也能重现的问题）：上游在 <https://github.com/NVIDIA/cuPotential>，
  文档在 <https://docs.nvidia.com/cuda/cupotential>。未经 NVIDIA 事先书面许可，不要在公开的 issue 里贴性能、
  基准、精度或功能数据。
- **[EN]** About this project (a script fails, a step of this document is wrong, a result is unclear): go to
  **the NVIDIA contact who gave you this folder**. Please attach (1) the complete command that failed; (2)
  the complete output of `bash in_env.sh python check_env.py`; (3) about the last 50 lines of output of the
  failing command; (4) the `environment` block of the result JSON concerned (it holds the versions, the GPU,
  the driver, the command line and fingerprints of the code). All of this carries numbers measured on your
  machine: **send it to your NVIDIA contact, and neither post it in public nor pass it to any other third
  party without NVIDIA's prior written permission**.
- About the cuPotential plugin itself (a problem that can be reproduced without this project): upstream is
  at <https://github.com/NVIDIA/cuPotential>, its documentation at <https://docs.nvidia.com/cuda/cupotential>.
  Do not paste performance, benchmark, accuracy or functionality data into a public issue without NVIDIA's
  prior written permission.

---

**参考 / References**

- cuPotential：<https://github.com/NVIDIA/cuPotential>（本项目对应标签 / this project matches tag `v0.3.5`）；
  文档 / documentation：<https://docs.nvidia.com/cuda/cupotential>（`/install`、`/nonbonded-force`）；
  PyPI：`nv-openmm-plugin` 0.3.5
- OpenMM：<https://openmm.org>；OpenFE（Open Free Energy）：<https://openfree.energy>；
  openfe-benchmarks：<https://github.com/OpenFreeEnergy/openfe-benchmarks>
- JACS / FEP+ 基准集 / the JACS / FEP+ benchmark set：L. Wang et al., *J. Am. Chem. Soc.* **2015**, 137,
  2695–2703
- MBAR：M. R. Shirts, J. D. Chodera, *J. Chem. Phys.* **2008**, 129, 124105；`pymbar`
