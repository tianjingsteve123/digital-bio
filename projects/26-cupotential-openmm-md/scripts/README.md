# scripts/ —— 管理项目用的辅助脚本 / helpers for managing the project

这里放的是管理这个项目本身用的脚本，不是测量代码：`make_handover.sh` 把项目打成一个可以交给合作方的压缩包，
里面只有 git 跟踪的或会跟踪的文件，不带任何测量结果、日志或没有登记过的图片；`handover_pictures.sha256` 是
批准外传的图片清单（要随项目外传的每一张图都得在里面，主 README 用的那两张也一样）；`scrub_check/` 是一小套
核对工具，证明两次许可清理（2026-11-26 拿掉注释里的实测数字，2026-11-27 拿掉用文字写的结果）都没有碰任何逻辑。这几样都不用 GPU，也不需要
conda 环境。三个 demo、体检和建环境的脚本都在项目根目录，不在这里。

This folder holds helpers for managing the project itself, not measurement code: `make_handover.sh` packs the
project into one archive that can be handed to a partner, holding only the files git tracks or would track and
no measurement, no log and no picture that was not registered; `handover_pictures.sha256` is the list of
pictures approved to leave (every picture that is to leave with the project has to be on it, the two the main
README uses included); `scrub_check/` is a small verification kit which shows that the two licence scrubs
(2026-11-26: measured numbers taken out of the comments; 2026-11-27: results stated in words taken out)
touched no logic. None of them needs a GPU or the conda
environment. The three demos, the environment check and the environment set-up live in the project root, not
here.

| 路径 / path | 是什么 / what it is | 怎么用 / how to use it |
|---|---|---|
| `make_handover.sh` | 打交付压缩包。清单就是在项目根目录执行 `git ls-files -co --exclude-standard` 得到的文件（去掉工作区里已删除的，和只对本机有意义的 `.cupo_env`）。它拒绝打包的东西见下面"它拒绝什么"。打完后把压缩包列一遍核对条目数，打印文件数、大小和 SHA-256，并提醒哪些东西不能和它混在一起。只用 `git`、`tar`（`.zip` 用 `zip`，没有时用 Windows 自带的 `tar.exe`）、`sha256sum` 和 `bash`。 / Builds the hand-over archive. The list is what `git ls-files -co --exclude-standard` gives in the project root (minus files deleted from the working tree and the machine-local `.cupo_env`). What it refuses to pack is under "What it refuses" below. Afterwards it lists the archive to verify the number of entries, prints the number of files, the size and the SHA-256, and reminds what must not be mixed with the archive. Uses `git`, `tar` (`zip` for a `.zip`, or the `tar.exe` that ships with Windows when there is no `zip`), `sha256sum` and `bash` only. | `bash scripts/make_handover.sh --list`（列出清单、做全部检查、逐个列出还没有提交的文件，不写任何东西 / lists, runs every check, names each file that is not committed yet, writes nothing）<br>`bash scripts/make_handover.sh`（默认写到项目旁边 / by default next to the project: `../<项目目录名 / folder>-handover-<日期 / date>.tar.gz`）<br>`bash scripts/make_handover.sh /path/name.tar.gz`<br>`bash scripts/make_handover.sh /path/name.zip`<br>`bash scripts/make_handover.sh --help` |
| `handover_pictures.sha256` | 批准随项目外传的图片：一行一张，写法和 `sha256sum` 的输出相同（校验值，两个空格，相对项目根目录的路径）；`#` 开头的行是说明。主 README 用的两张图（`docs/img/workbench_sample_system.png`、`docs/img/workbench_sample_fep_edge.png`，拍的是合成样例的页面）各要有一行；**清单里只要有一张没有登记的图片，`make_handover.sh` 就拒绝打包**。 / The pictures approved to leave with the project: one line each, in the form `sha256sum` prints (checksum, two blanks, the path relative to the project root); lines starting with `#` are comments. The two pictures the main README uses (`docs/img/workbench_sample_system.png` and `docs/img/workbench_sample_fep_edge.png`, both of the page of the synthetic sample) need a line each; **with a single unregistered picture on the list `make_handover.sh` refuses to pack**. | 见下面"图片" / see "Pictures" below |
| `scrub_check/` | 核对"两次许可清理都没有改动逻辑"的工具和记录，说明见 [`scrub_check/README.md`](scrub_check/README.md)。重复这项核对需要 `notes_measured/` 里的两份快照，那个目录不外传，所以只有做测量的那台机器上能重复。 / The tools and records that show the two licence scrubs changed no logic; see [`scrub_check/README.md`](scrub_check/README.md). Repeating the check needs the two snapshots in `notes_measured/`, a folder that never leaves the machine, so it can be repeated only where the measurements were made. | 见它自己的 README / see its own README |

## 它拒绝什么 / What it refuses

清单里只要有下面任何一种文件，`make_handover.sh` 就列出它们并以退出码 1 结束，不留下压缩包。原因都是同一个：
cuPotential 的许可（第 2.12 条）规定，未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。
这些文件大多已经被 `.gitignore` 排除，本来就不在清单里；这里的检查是**第二道锁**：忽略规则被改掉、或者
文件被 `git add -f` 强行加进 git 时，它照样拦得住。

As soon as the list holds a file of one of the following kinds, `make_handover.sh` names them and ends with
exit status 1, leaving no archive behind. The reason is always the same: the cuPotential licence (section 2.12)
says that its performance, benchmark, accuracy or functionality data must not be distributed or disclosed to
third parties without NVIDIA's prior written permission. Most of these files are excluded by `.gitignore` already and never reach
the list; the checks here are **the second lock**, which still holds when an ignore rule was changed or a file
was forced into git with `git add -f`.

| 被拒绝的 / refused | 为什么 / why |
|---|---|
| 被 `.gitignore` 忽略的文件（已跟踪却又匹配忽略规则的）/ a git-ignored file (tracked although it matches an ignore rule) | 忽略规则说它不该外传。 / The ignore rules say that it must not leave. |
| 项目根目录下名字以 `results` 开头的目录（`results/`、`results_quick/`、`results_simulated/`、`results_archive/` ...）里的文件；任何一层里名叫 `results`、`results_quick`、`results_simulated`、`results_archive`、`notes_measured`、`plans`、`upstream` 的目录里的文件 / a file under a folder of the project root whose name starts with `results` (`results/`, `results_quick/`, `results_simulated/`, `results_archive/` ...); a file under a folder called `results`, `results_quick`, `results_simulated`, `results_archive`, `notes_measured`, `plans` or `upstream` at any depth | 测量结果、留存的以前的运行、测量笔记、引用了实测数字的本地脚本、别人的仓库。 / Measurements, earlier runs that were kept, measurement notes, local scripts that quote measured numbers, somebody else's repository. |
| `bundle.html`、`src/data/results.json` | 构建出的页面把结果嵌在文件里。 / A built page has the results embedded. |
| 名字是 demo 输出的文件（`demo1_*.json`、`demo2_md_on_off.csv`、`demo3_u_kn_*.npy`、`demo3_fep.running` ...）/ a file named like an output of a demo (`demo1_*.json`, `demo2_md_on_off.csv`, `demo3_u_kn_*.npy`, `demo3_fep.running` ...) | `--out` 指到项目里别的目录时，结果文件就是这样混进来的。 / That is how result files get in when `--out` pointed somewhere else inside the project. |
| `report_results.py` 的报告：名叫 `REPORT.md` 或 `RESULTS.local.md` 的文件，在哪个目录里都算；以及第一行是报告标题（`# cuPotential ON / OFF ...`）的任何 `.md`、`.markdown`、`.txt` 文件，也就是另起了名字的报告 / a report of `report_results.py`: a file called `REPORT.md` or `RESULTS.local.md`, in whatever folder; and any `.md`, `.markdown` or `.txt` file whose first line is the title of a report (`# cuPotential ON / OFF ...`), i.e. a report under another name | 报告里全是实测数字。`run_all.sh` 在完整的测量之后把 `RESULTS.local.md` 写在项目根目录，那里除了 `.gitignore` 的一条规则没有别的东西挡着；`report_results.py --out <别的名字> --allow-unignored` 写出的报告，名字是认不出来的，所以按第一行来认。 / A report consists of measured numbers. After the full measurement `run_all.sh` writes `RESULTS.local.md` into the project root, where nothing but one rule of `.gitignore` stands in its way; a report written with `report_results.py --out <another name> --allow-unignored` cannot be told by its name, which is why it is told by its first line. |
| 日志和存下来的终端输出：`*.log`、`*.log.<n>`、`nohup.out`、`*.out`、`*.err`（不分大小写）/ a log or saved terminal output: `*.log`, `*.log.<n>`, `nohup.out`, `*.out`, `*.err` (in any case) | demo 和 `run_all.sh` 的终端输出里是 ns/day、加速比、能量和力的差、自由能；`.gitignore` 管不到项目根目录里的一份 `run.log`。 / The terminal output of the demos and of `run_all.sh` holds ns/day, speedups, energy and force differences and free energies, and `.gitignore` does not cover a `run.log` in the project root. |
| 没有登记在 `handover_pictures.sha256` 里的图片或视频（png、jpg、jpeg、gif、webp、bmp、tif、tiff、avif、heic、svg、pdf、mp4、webm、mov、mkv），以及登记之后内容变了的 / a picture or video that `handover_pictures.sha256` does not list (png, jpg, jpeg, gif, webp, bmp, tif, tiff, avif, heic, svg, pdf, mp4, webm, mov, mkv), or one whose content changed after it was registered | 脚本读不懂图片里画的是什么，截图改个名字就认不出来；所以图片一律要先由人看过、再登记。 / A script cannot read what a picture shows, and a renamed screenshot cannot be told by its name; hence every picture has to be looked at by a person and registered first. |
| 文件名里有换行符 / a file name that contains a newline | 清单按行处理不了它。 / The list cannot carry it. |

**它认不出来的**：存成别的名字的终端输出（例如 `tee run.txt`）、去掉了第一行标题或者换了扩展名的报告、
手工抄进文档里的数字。所以 `--list` 在清单后面把还没有提交的文件逐个列出来——交出去之前请逐个看一眼。

**What it cannot recognise**: terminal output saved under another name (`tee run.txt`, for instance), a report
whose title line was removed or whose extension was changed, and numbers copied into a document by hand. This
is why `--list` names every file that is not committed yet after the list: look at each of them before you
hand anything over.

## 图片 / Pictures

主 README 的第 1 节带两张图，都在 `docs/img/` 下，拍的都是用**合成样例**构建的页面：
`workbench_sample_system.png`（工作台里选中一个基准蛋白）和 `workbench_sample_fep_edge.png`（FEP 的那条边）。
图里的数字都是编造的，主 README 的图注和 [`docs/README.md`](../docs/README.md) 都写明了这一点。压缩包里的
图片只有登记过的这些。要换掉其中一张、或者再加一张，按下面的顺序做，一步都不能省：

Section 1 of the main README carries two pictures, both under `docs/img/` and both of the page built from the
**synthetic sample**: `workbench_sample_system.png` (a benchmark protein selected in the Workbench) and
`workbench_sample_fep_edge.png` (the FEP edge). Every number in them is invented, which the captions in the
main README and [`docs/README.md`](../docs/README.md) both say. The archive holds no picture besides the
registered ones. To replace one of them or to add another, take these steps in this order and skip none:

1. **只拍合成样例的页面。** 在一份项目的副本里构建并截图（免得盖掉你用真实结果构建的页面；截图需要
   Node.js 22 或更新，以及 Chrome、Chromium 或 Edge）：
   **Photograph the page of the synthetic sample only.** Build and take the screenshots in a copy of the
   project (so that a page you built from real results is not overwritten; the screenshots need Node.js 22 or
   newer and a Chrome, Chromium or Edge):

   ```bash
   cd viz/on_off_dashboard
   bash build.sh --sample
   node scripts/check_page.mjs --quick --shots shots
   ```

   截图存在 `viz/on_off_dashboard/shots/` 里（那个目录被 `.gitignore` 排除）。对着用**真实结果**构建的页面
   拍的图、demo 画的图，永远不登记。
   The screenshots land in `viz/on_off_dashboard/shots/` (a folder `.gitignore` excludes). A picture of a page
   built from **real results**, or a figure a demo drew, is never registered.
2. **等样例定稿。** `viz/on_off_dashboard/src/data/sample.json` 还在改的时候拍的图，很快就和页面对不上。
   **Wait until the sample is final.** A picture taken while `viz/on_off_dashboard/src/data/sample.json` is
   still being changed soon no longer matches the page.
3. **把图里看得见的每一个数和实测值对一遍**：加速比、ns/day、GPU 的时钟和功耗、自由能、每个窗口的长度，
   对着本机 `results/` 里的结果文件。只要有一个数和实测值相等或者相近，这张图就不能用——
   先改样例，再重拍。合成样例里的数是编造的，但"编得太像"同样是把测量值的近似交了出去。
   **Compare every number visible in the picture with the measured values**: speedups, ns/day, clock and
   power of the GPU, free energies, the length of a window, against the result files in `results/` of this
   machine. One number that equals a measured value or lies close to one rules the picture out: change the
   sample first and take it again. The numbers of the synthetic sample are invented, but
   invented too close to the truth they hand over an approximation of a measurement all the same.
4. **放进项目并登记。** 把图放到 `docs/img/` 下，在主 README 里引用它，图注里写明"图里的数字都是编造的"，
   然后在项目根目录执行：
   **Put it into the project and register it.** Place the picture under `docs/img/`, refer to it from the
   main README with a caption saying that every number in it is invented, then run in the project root:

   ```bash
   sha256sum docs/img/<名字 / name>.png >> scripts/handover_pictures.sha256
   bash scripts/make_handover.sh --list
   ```

   图片事后被换掉、被重新导出时，校验值就对不上，`make_handover.sh` 会拒绝：重新做第 3 步，再把那一行换成
   新的校验值。
   When the picture is replaced or exported again later the checksum no longer matches and
   `make_handover.sh` refuses: repeat step 3 and replace the line by the new checksum.

## 要点 / Things to know

- `make_handover.sh` 必须在 git 检出里运行，输出路径必须在项目目录之外。收到压缩包的一方没有 `.git`，不能
  再用它打包：要转交，请直接转发收到的那个压缩包。
  `make_handover.sh` has to run inside a git checkout, and the output path has to lie outside the project
  folder. Whoever received the archive has no `.git` and cannot pack again with it: to pass the project on,
  forward the archive as it was received.
- 清单包括"还没提交、但没有被忽略"的文件。打包前先用 `--list` 看一眼，确认里面没有随手放进项目目录的
  东西。
  The list includes files that are not committed yet but not ignored. Look at `--list` before packing and make
  sure nothing is in it that was merely dropped into the project folder.
- `.cupo_env`（`setup_env.sh` 写的本机环境目录）不进压缩包：`.gitignore` 忽略它，所以它本来就不在清单里；
  本脚本另外再把它从清单里去掉一次（忽略规则被改掉时仍然管用）。
  `.cupo_env` (the environment directory of this machine, written by `setup_env.sh`) stays out of the
  archive: `.gitignore` ignores it, so it never reaches the list, and this script takes it off the list once
  more (which still holds when the ignore rule was changed).
- 压缩包解开是一个目录（项目目录的名字）。收到的一方进入这个目录，按主 README 的"快速开始"做。
  The archive unpacks into one folder (the name of the project folder). The receiver changes into it and
  follows "Quick start" of the main README.
