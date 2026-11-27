#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ==============================================================================================
# make_handover.sh -- 把项目打成一个可以交给合作方的压缩包
#                     pack the project into one archive that can be handed to a partner
# ==============================================================================================
# [中文]
# 用途：把"git 跟踪的、或者会跟踪的"文件（在项目根目录执行 git ls-files -co --exclude-standard
#   得到的那些）打成一个 .tar.gz 或 .zip。测量结果不在其中：results/、results_archive/、
#   RESULTS.local.md、notes_measured/、plans/、upstream/ 和构建出来的 bundle.html 都被 .gitignore
#   挡在外面，本脚本再检查一遍（第二道锁：忽略规则被改掉或文件被强行加进 git 时仍然管用），发现
#   任何一个就拒绝打包。原因：cuPotential 的许可（第 2.12 条）规定，未经 NVIDIA 事先书面许可，
#   不得向第三方分发或披露它的性能、基准、精度或功能数据。
#
# 做的事：
#     1  清单      git ls-files -co --exclude-standard，去掉工作区里已经删除的文件，去掉 .cupo_env
#        |         （它只是本机 conda 环境的路径；.gitignore 也忽略它，这里是第二道锁）
#     2  检查      下面任何一条成立就停下，退出码 1，不写压缩包：
#        |           * 清单里有被 .gitignore 忽略的文件（git check-ignore --no-index）
#        |           * 有文件在名字以 results 开头的目录（results/、results_quick/、
#        |             results_simulated/、results_archive/ ...）、notes_measured/、plans/ 或
#        |             upstream/ 下面（列出名字的这几个目录在更深的一层里也算）
#        |           * 有文件叫 bundle.html，或者是页面收集到的 src/data/results.json
#        |           * 有文件的名字是 demo 的输出（demo1_*.json、demo2_md_on_off.csv、
#        |             demo3_u_kn_*.npy ...）：--out 指到项目里别的目录时，结果文件就是这样
#        |             混进来的；或者是 report_results.py 的报告：名叫 REPORT.md、RESULTS.local.md
#        |             的文件，以及第一行是报告标题的任何 .md / .txt（另起名字的报告）
#        |           * 有日志或存下来的终端输出（*.log、nohup.out、*.out、*.err）：demo 的终端
#        |             输出里全是实测数字
#        |           * 有图片或视频（png、jpg、svg、pdf、mp4 ...）不在批准清单
#        |             scripts/handover_pictures.sha256 里，或者内容和批准时的校验值不一样：截图
#        |             改个名字就认不出来了，所以图片一律要先看过、再登记，才能外传
#        |           * 文件名里有换行符
#     3  打包      压缩包里只有一个顶层目录（项目目录的名字）；先写临时文件，成功后再改名
#     4  核对      把压缩包列出来，数目要和清单一致
#     5  报告      文件数、未压缩的字节数、压缩包的大小和 SHA-256，以及不要和它混在一起的东西
#
# 需要：bash（4 或更新）、git、tar（.tar.gz）；.zip 需要 zip，没有 zip 时退而使用 Windows 自带的
#   tar.exe（bsdtar，在 Git Bash 和 WSL 里都找得到）。两者都没有就报错，请改用 .tar.gz。sha256sum
#   用来核对登记过的图片和打印压缩包的校验值；没有它时，清单里有图片就拒绝打包。
# 输入：命令行（见"用法"）。必须在 git 检出里运行：收到压缩包的一方没有 .git，不能再用本脚本
#   打包，转交时请直接转发原来的压缩包。
# 输出：一个压缩包。默认在项目目录的旁边（项目之外）：
#   ../<项目目录名>-handover-<日期>.tar.gz。输出路径不能在项目目录里面（否则下一次打包会把它
#   自己打进去）。除了这个文件，本脚本不写、不改任何东西；不用 GPU。
# 退出码：0 = 压缩包已写好；1 = 被拒绝或出错（没有留下压缩包）；2 = 命令行写错。
#
# [English]
# Purpose: packs the files git tracks or would track (what git ls-files -co --exclude-standard
#   lists when run in the project root) into one .tar.gz or .zip. Measurements are not among
#   them: results/, results_archive/, RESULTS.local.md, notes_measured/, plans/, upstream/ and a
#   built bundle.html are kept out by .gitignore, and this script checks once more (the second
#   lock: it still holds when an ignore rule was changed or a file was forced into git) and
#   refuses to pack when it finds one. The reason: the cuPotential licence (section 2.12) says
#   that its performance, benchmark, accuracy or functionality data must not be distributed or
#   disclosed to third parties without NVIDIA's prior written permission.
#
# Steps:
#     1  list      git ls-files -co --exclude-standard, minus files deleted from the working tree,
#        |         minus .cupo_env (nothing but the path of the conda environment of this machine;
#        |         .gitignore ignores it as well, this is the second lock)
#     2  check     any of the following stops the script with exit status 1 and no archive:
#        |           * a listed file is ignored by .gitignore (git check-ignore --no-index)
#        |           * a file lies under a folder whose name starts with results (results/,
#        |             results_quick/, results_simulated/, results_archive/ ...), under
#        |             notes_measured/, plans/ or upstream/ (the folders named here count at any
#        |             depth)
#        |           * a file is called bundle.html, or is the src/data/results.json the page
#        |             collects
#        |           * a file is named like an output of a demo (demo1_*.json,
#        |             demo2_md_on_off.csv, demo3_u_kn_*.npy ...): that is how result files get in
#        |             when --out pointed somewhere else inside the project; or it is a report of
#        |             report_results.py: a file called REPORT.md or RESULTS.local.md, and any .md /
#        |             .txt whose first line is the title of a report (a report under another name)
#        |           * a file is a log or saved terminal output (*.log, nohup.out, *.out, *.err):
#        |             the terminal output of a demo is full of measured numbers
#        |           * a picture or video (png, jpg, svg, pdf, mp4 ...) is not on the approved list
#        |             scripts/handover_pictures.sha256, or its content differs from the checksum
#        |             it was approved with: a renamed screenshot cannot be told by its name, so
#        |             every picture has to be looked at and registered before it may leave
#        |           * a file name contains a newline
#     3  pack      the archive holds one top-level folder (the name of the project folder); it is
#        |         written to a temporary file first and renamed on success
#     4  verify    the archive is listed, and the number of entries has to equal the list
#     5  report    number of files, uncompressed bytes, size and SHA-256 of the archive, and what
#                  the archive must not be mixed with
#
# Needs: bash (4 or newer), git and tar (.tar.gz); a .zip needs zip, and without zip the tar.exe
#   that ships with Windows (bsdtar; found from Git Bash and from WSL alike) is used instead. With
#   neither the script says so: use .tar.gz then. sha256sum verifies the registered pictures and
#   prints the checksum of the archive; without it a list that holds a picture is refused.
# Inputs: the command line (see "usage"). It has to run inside a git checkout: whoever received
#   the archive has no .git and cannot pack again with this script; to pass the project on,
#   forward the archive as it was received.
# Output: one archive. By default next to the project folder, outside it:
#   ../<project folder>-handover-<date>.tar.gz. The output path must not lie inside the project
#   folder (the next run would pack the archive into itself). Nothing else is written or changed;
#   no GPU is used.
# Exit status: 0 = the archive is written; 1 = refused or failed (no archive is left behind);
#   2 = a wrong command line.
#
# 用法 / usage:
#     bash scripts/make_handover.sh                      默认 / default: ../<folder>-handover-<date>.tar.gz
#     bash scripts/make_handover.sh /path/to/name.tar.gz 指定路径 / an explicit path (.tar.gz or .tgz)
#     bash scripts/make_handover.sh /path/to/name.zip    写成 zip / as a zip
#     bash scripts/make_handover.sh --list               只列出会打包的文件 / only list what would be packed
#     bash scripts/make_handover.sh --help
# ==============================================================================================
set -euo pipefail

# 项目根目录 = 本脚本所在目录的上一层；用 pwd -P 去掉符号链接，后面才能可靠地比较路径。
# The project root = the parent of this script's directory; pwd -P resolves symbolic links, which
# is what makes the path comparisons below reliable.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
NAME="$(basename "$ROOT")"
PARENT="$(dirname "$ROOT")"

say() { printf '[handover] %s\n' "$*"; }
die() { printf '[handover] REFUSED / 拒绝: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<EOF
usage: bash scripts/make_handover.sh [--list] [OUTPUT]
  OUTPUT   the archive to write, ending in .tar.gz, .tgz or .zip; it must lie outside the project
           folder. Default: $PARENT/$NAME-handover-<YYYYMMDD>.tar.gz
           要写出的压缩包，以 .tar.gz、.tgz 或 .zip 结尾，必须在项目目录之外。
  --list   print the files that would be packed, run every check, write nothing
           只列出会打包的文件并做全部检查，什么都不写
Packs exactly what git tracks or would track (git ls-files -co --exclude-standard). It refuses when
a file to be packed is git-ignored, lies under results*/ (results/, results_quick/,
results_archive/ ...), notes_measured/, plans/ or upstream/, is a built bundle.html, is named like
an output of a demo, is a results report (REPORT.md, RESULTS.local.md, or any .md / .txt whose
first line is the title of a report), is a log (*.log, nohup.out, *.out, *.err), or is a picture
that scripts/handover_pictures.sha256 does not list with its present checksum.
只打包 git 跟踪的或会跟踪的文件；清单里出现被忽略的文件、测量结果（results*/ 下的任何文件、结果
报告 REPORT.md 和 RESULTS.local.md、第一行是报告标题的 .md / .txt）、构建出的页面、日志，或者没有
登记在 scripts/handover_pictures.sha256 里的图片时拒绝打包。
EOF
}

LIST_ONLY=0
OUTPUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --list) LIST_ONLY=1 ;;
        -*) usage >&2; printf '[handover] unknown option / 不认识的选项: %s\n' "$1" >&2; exit 2 ;;
        *)
            if [ -n "$OUTPUT" ]; then
                usage >&2
                printf '[handover] only one OUTPUT is accepted / 只能给一个输出路径\n' >&2
                exit 2
            fi
            OUTPUT="$1" ;;
    esac
    shift
done

command -v git >/dev/null 2>&1 || die "git was not found on PATH / 找不到 git"
cd "$ROOT"
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    die "$ROOT is not inside a git checkout, so what git would track cannot be listed. Whoever \
received the project as an archive passes that same archive on. / 这里不是 git 检出，列不出 git \
会跟踪的文件；拿到压缩包的一方请直接转发原来的压缩包。"
fi

# ---- 1. 清单 / the list ----
# 临时目录放清单；脚本无论怎样结束都删掉它（以及写到一半的压缩包）。
# A temporary directory holds the lists; it is removed however the script ends, and so is a
# half-written archive.
WORK="$(mktemp -d "${TMPDIR:-/tmp}/make_handover.XXXXXX")"
PARTIAL=""
cleanup() {
    rm -rf "$WORK"
    if [ -n "$PARTIAL" ] && [ -e "$PARTIAL" ]; then rm -f "$PARTIAL"; fi
}
trap cleanup EXIT

# -c 已跟踪的，-o 未跟踪且没有被忽略的（"会跟踪的"）；-z 用 NUL 分隔，文件名里有空格或非 ASCII
# 字符也不会被改写。-d 列出索引里有、工作区里已经删除的文件：它们打不了包，要从清单里去掉。
# -c the tracked files, -o the untracked ones that are not ignored ("would track"); -z separates
# with NUL, so names with blanks or non-ASCII characters come through unchanged. -d lists files
# that are in the index but deleted from the working tree: they cannot be packed and leave the
# list.
git ls-files -co --exclude-standard -z -- . > "$WORK/all.z"
git ls-files -d -z -- . > "$WORK/deleted.z"
git ls-files -o --exclude-standard -z -- . > "$WORK/untracked.z"

FILES=()
N_DELETED=0
N_UNTRACKED=0
UNTRACKED=()
SKIPPED_LOCAL=()
declare -A DELETED=()
while IFS= read -r -d '' path; do
    DELETED["$path"]=1
done < "$WORK/deleted.z"
declare -A SEEN=()
while IFS= read -r -d '' path; do
    # 同一个路径只算一次（有未合并的冲突时 git 会把它列出多次）。
    # A path counts once (git lists it several times while it has unmerged entries).
    if [ -n "${SEEN["$path"]:-}" ]; then continue; fi
    SEEN["$path"]=1
    if [ -n "${DELETED["$path"]:-}" ] && [ ! -e "$path" ]; then
        N_DELETED=$((N_DELETED + 1))
        continue
    fi
    case "$path" in
        .cupo_env)
            # setup_env.sh 写的一行：本机 conda 环境的目录。对别的机器没有意义，还带着本机的用户名。
            # The one line setup_env.sh writes: the directory of this machine's conda environment.
            # It means nothing on another machine and carries the local user name.
            SKIPPED_LOCAL+=("$path")
            continue ;;
    esac
    FILES+=("$path")
done < "$WORK/all.z"
# 还没有提交的文件（未跟踪、也没有被忽略）单独记下来：随手放进项目目录的东西（一份存成 .txt 的终端
# 输出，一张图）只会出现在这一组里，--list 把它们一个一个列出来给人看。
# The files that are not committed yet (untracked and not ignored) are kept apart: whatever was
# merely dropped into the project folder (terminal output saved as a .txt, a picture) can only be
# in this group, and --list names them one by one for a person to look at.
while IFS= read -r -d '' path; do
    [ "$path" = ".cupo_env" ] && continue
    N_UNTRACKED=$((N_UNTRACKED + 1))
    UNTRACKED+=("$path")
done < "$WORK/untracked.z"

[ "${#FILES[@]}" -gt 0 ] || die "git lists no file under $ROOT / git 在这里没有列出任何文件"

# ---- 2. 检查 / the checks ----
# 批准外传的图片：scripts/handover_pictures.sha256，一行一张，写法和 sha256sum 的输出相同
# （"<64 位十六进制>  <相对项目根目录的路径>"），# 开头的行和空行不算。文件不存在 = 一张都没有批准。
# 为什么图片要逐张登记：对着用真实结果构建的页面拍的截图、demo 画的图，里面都是实测数字，而图片的
# 内容脚本读不懂，改个名字就认不出来。所以规则反过来：没有登记的图片一律不外传；登记时写下校验值，
# 图片事后被换掉也会被发现。
# The pictures approved for hand-over: scripts/handover_pictures.sha256, one line each in the form
# sha256sum prints ("<64 hex digits>  <path relative to the project root>"); lines starting with #
# and empty lines do not count. No such file = no picture is approved.
# Why pictures are registered one by one: a screenshot of a page built from real results and a
# figure a demo drew are full of measured numbers, a script cannot read what a picture shows, and
# a renamed picture cannot be told by its name. Hence the rule is turned round: a picture that is
# not registered does not leave, and the checksum written down at registration also catches a
# picture that was replaced afterwards.
APPROVED_LIST="scripts/handover_pictures.sha256"
declare -A APPROVED=()
if [ -f "$APPROVED_LIST" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        case "$line" in ''|'#'*) continue ;; esac
        sum="${line%%[[:space:]]*}"
        rest="${line#"$sum"}"
        # sha256sum 在校验值和文件名之间写两个空格，二进制方式下写 " *"；两种都接受。
        # sha256sum puts two blanks between checksum and name, or " *" in binary mode; both are read.
        rest="${rest#"${rest%%[![:space:]]*}"}"
        rest="${rest#\*}"
        [ -n "$sum" ] && [ -n "$rest" ] && APPROVED["$rest"]="${sum,,}"
    done < "$APPROVED_LIST"
fi

PROBLEMS=()
for path in "${FILES[@]}"; do
    base="${path##*/}"
    lower="${base,,}"
    case "$path" in
        *$'\n'*)
            PROBLEMS+=("a newline in a file name / 文件名里有换行符: ${path//$'\n'/\\n}")
            continue ;;
    esac
    # 不外传的目录。项目根目录下名字以 results 开头的目录（results/、results_quick/、
    # results_simulated/、results_archive/ ...），以及任何一层里叫 results、results_quick、
    # results_simulated、results_archive、notes_measured、plans、upstream 的目录：.gitignore 的规则
    # 也是在任何一层都生效的，第二道锁不能比它窄。前面补一个 "/"，根目录下的和更深处的才能用同一组
    # 模式来比。
    # The folders that never leave. A folder of the project root whose name starts with results
    # (results/, results_quick/, results_simulated/, results_archive/ ...), and a folder called
    # results, results_quick, results_simulated, results_archive, notes_measured, plans or upstream
    # at any depth: the rules of .gitignore apply at any depth too, and the second lock must not be
    # narrower than the first. The "/" put in front lets one set of patterns serve the project root
    # and the deeper levels alike.
    case "/$path" in
        /results*/*|*/results/*|*/results_quick/*|*/results_simulated/*|*/results_archive/*|\
        */notes_measured/*|*/plans/*|*/upstream/*)
            PROBLEMS+=("under a folder that never leaves this machine / 在不外传的目录下: $path")
            continue ;;
    esac
    case "$base" in
        bundle.html|bundle.html.tmp)
            PROBLEMS+=("a built page (it embeds the results it was built from) / 构建出的页面: $path")
            continue ;;
        REPORT.md|RESULTS.local.md)
            # report_results.py 写出的报告（默认叫 REPORT.md；--also 常用的名字是 RESULTS.local.md）：
            # 里面全是实测数字。
            # The report report_results.py writes (REPORT.md by default; RESULTS.local.md is the usual
            # name for --also): it consists of measured numbers.
            PROBLEMS+=("a results report of report_results.py / report_results.py 写出的结果报告: $path")
            continue ;;
    esac
    case "$lower" in
        *.md|*.markdown|*.txt)
            # 另起名字的报告（report_results.py --out 别的文件名）：每一份报告的第一行都以
            # "# cuPotential ON / OFF" 开头，report_results.py 自己也凭这一点认出它以前写的报告。这里读
            # 第一行来认，所以改了文件名的报告照样被拒绝。只看文本文档（.md、.markdown、.txt）。
            # read 在文件没有换行符时返回非零，但内容已经读进来了，所以用 "|| true"。
            # A report under another name (report_results.py --out some other file): the first line of
            # every report begins with "# cuPotential ON / OFF", which is also how report_results.py
            # recognises a report it wrote earlier. The first line is read here, so a renamed report is
            # refused all the same. Text documents only (.md, .markdown, .txt). read returns non-zero for
            # a file without a newline although the text was read, hence "|| true".
            first=""
            IFS= read -r first < "$path" || true
            first="${first#$'\xef\xbb\xbf'}"
            case "$first" in
                "# cuPotential ON / OFF"*)
                    PROBLEMS+=("a results report of report_results.py under another name (told by its first line) / 另起名字的结果报告（凭第一行认出）: $path")
                    continue ;;
            esac ;;
    esac
    case "$path" in
        */src/data/results.json|src/data/results.json)
            PROBLEMS+=("the results the page collected / 页面收集到的结果: $path")
            continue ;;
    esac
    case "$base" in
        demo[123]_*.json|demo[123]_*.csv|demo[123]_*.npy|demo[123]_*.png|demo[123]_*.svg|\
        demo[123]_*.pdb|demo[123]_*.dcd|demo[123]_*.tmp|demo3_fep.running|\
        SIMULATED_NOT_CUPOTENTIAL.txt)
            PROBLEMS+=("named like an output of a demo / 名字是 demo 的输出: $path")
            continue ;;
    esac
    case "$lower" in
        *.log|*.log.[0-9]*|nohup.out|*.out|*.err)
            # demo 和 run_all.sh 的终端输出里是 ns/day、加速比、能量和力的差、自由能。
            # The terminal output of the demos and of run_all.sh holds ns/day, speedups, energy and
            # force differences and free energies.
            PROBLEMS+=("a log or saved terminal output / 日志或存下来的终端输出: $path")
            continue ;;
        *.png|*.jpg|*.jpeg|*.gif|*.webp|*.bmp|*.tif|*.tiff|*.avif|*.heic|*.svg|*.pdf|\
        *.mp4|*.webm|*.mov|*.mkv)
            want="${APPROVED["$path"]:-}"
            if [ -z "$want" ]; then
                PROBLEMS+=("a picture that $APPROVED_LIST does not list / 没有登记在批准清单里的图片: $path")
            elif ! command -v sha256sum >/dev/null 2>&1; then
                PROBLEMS+=("a picture whose checksum cannot be verified (no sha256sum) / 没有 sha256sum，无法核对校验值的图片: $path")
            else
                have="$(sha256sum < "$path" | cut -d ' ' -f 1)"
                if [ "$have" != "$want" ]; then
                    PROBLEMS+=("a picture that changed since it was approved / 批准之后内容变了的图片: $path")
                fi
            fi ;;
    esac
done

# 清单里不该有被忽略的文件：未跟踪的那一半本来就排除了它们，这里查的是"已跟踪、却又匹配忽略规则"
# 的文件。--no-index 让 check-ignore 不看索引，只按规则判断。退出码：0 = 至少一个被忽略，
# 1 = 一个都没有，其他 = git 自己出错。
# No listed file may be ignored: the untracked half excludes ignored files already, so what this
# catches is a file that is tracked and matches an ignore rule all the same. --no-index makes
# check-ignore judge by the rules alone, without looking at the index. Exit status: 0 = at least
# one path is ignored, 1 = none is, anything else = git itself failed.
printf '%s\0' "${FILES[@]}" > "$WORK/files.z"
IGNORE_RC=0
git check-ignore --no-index -z --stdin < "$WORK/files.z" > "$WORK/ignored.z" || IGNORE_RC=$?
case "$IGNORE_RC" in
    0)
        while IFS= read -r -d '' path; do
            PROBLEMS+=("git-ignored / 被 .gitignore 忽略: $path")
        done < "$WORK/ignored.z" ;;
    1) ;;
    *) die "git check-ignore failed with exit status $IGNORE_RC / git check-ignore 出错" ;;
esac

if [ "${#PROBLEMS[@]}" -gt 0 ]; then
    printf '[handover] %d file(s) must not be handed over / 有 %d 个文件不能外传:\n' \
        "${#PROBLEMS[@]}" "${#PROBLEMS[@]}" >&2
    for problem in "${PROBLEMS[@]}"; do printf '    %s\n' "$problem" >&2; done
    die "nothing was packed. Move these files out of the project (or let .gitignore cover them) \
and run again. A picture leaves only after it was looked at and registered: scripts/README.md says \
how. / 没有打包。请把这些文件移出项目目录（或者让 .gitignore 管住它们）再运行。图片要先看过、\
登记之后才能外传，做法见 scripts/README.md。"
fi

# shell 和 Python 源文件里的 CR：在 Windows 上被编辑器存成 CRLF 的脚本，到了 Linux 上 bash 会报
# $'\r': command not found。这里只警告，不拒绝。
# A CR inside a shell or Python source: a script an editor on Windows saved with CRLF makes bash
# on Linux fail with $'\r': command not found. A warning only, not a refusal.
# 做法：去掉 CR 之后字节数变了，就说明文件里有 CR。不用 grep：Git Bash 里的 grep 按文本方式读文件，会先
# 把 CRLF 的 CR 去掉，于是什么也找不到。
# How: a file holds a CR when its byte count changes once the CRs are removed. Not grep: the grep of
# Git Bash reads files as text and drops the CR of a CRLF first, so it would find nothing.
CRLF=()
for path in "${FILES[@]}"; do
    case "$path" in
        *.sh|*.py)
            if [ "$(tr -d '\r' < "$path" | wc -c)" -ne "$(wc -c < "$path")" ]; then
                CRLF+=("$path")
            fi ;;
    esac
done

if [ "$LIST_ONLY" -eq 1 ]; then
    printf '%s\n' "${FILES[@]}"
    say "$((${#FILES[@]})) files would be packed (every check passed) / 会打包 ${#FILES[@]} 个文件，检查全部通过"
    if [ "$N_UNTRACKED" -gt 0 ]; then
        say "$N_UNTRACKED of them are not committed yet; look at each: is it meant to be handed over? / 其中 $N_UNTRACKED 个还没有提交，请逐个看一眼：它是不是该交出去的东西？"
        for path in "${UNTRACKED[@]}"; do printf '[handover]   not committed / 未提交: %s\n' "$path"; done
    fi
    exit 0
fi

# ---- 输出路径 / the output path ----
if [ -z "$OUTPUT" ]; then
    OUTPUT="$PARENT/$NAME-handover-$(date +%Y%m%d).tar.gz"
fi
case "$OUTPUT" in
    *.tar.gz|*.tgz) FORMAT="tar.gz" ;;
    *.zip) FORMAT="zip" ;;
    *)
        usage >&2
        printf '[handover] OUTPUT has to end in .tar.gz, .tgz or .zip / 输出路径要以 .tar.gz、.tgz 或 .zip 结尾: %s\n' "$OUTPUT" >&2
        exit 2 ;;
esac
OUT_DIR="$(dirname "$OUTPUT")"
[ -d "$OUT_DIR" ] || die "the folder of OUTPUT does not exist / 输出路径所在的目录不存在: $OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd -P)"
OUT="$OUT_DIR/$(basename "$OUTPUT")"
case "$OUT/" in
    "$ROOT"/*)
        die "OUTPUT lies inside the project folder; the next run would pack the archive into \
itself. Choose a path outside $ROOT. / 输出路径在项目目录里面，下一次打包会把它自己打进去。" ;;
esac

# ---- 3. 打包 / pack ----
# 压缩包里的名字都带上项目目录名这一层，所以解压出来是一个目录，不会把文件撒在当前目录里。
# Every name in the archive starts with the project folder, so unpacking gives one folder and
# never scatters files over the current directory.
: > "$WORK/names.z"
for path in "${FILES[@]}"; do printf '%s\0' "$NAME/$path" >> "$WORK/names.z"; done

if [ "$FORMAT" = "tar.gz" ]; then
    command -v tar >/dev/null 2>&1 || die "tar was not found on PATH / 找不到 tar"
    PARTIAL="$OUT.partial.$$"
    # --no-recursion：清单里都是文件，一个一个列出来的，不让 tar 自己再往目录里走。
    # --no-recursion: the list names files one by one, and tar must not descend on its own.
    tar -czf "$PARTIAL" -C "$PARENT" --no-recursion --null -T "$WORK/names.z"
else
    PARTIAL="${OUT%.zip}.partial.$$.zip"
    tr '\0' '\n' < "$WORK/names.z" > "$WORK/names.txt"
    if command -v zip >/dev/null 2>&1; then
        # -X 不存额外的文件属性；-@ 从标准输入读文件名，一行一个。
        # -X stores no extra file attributes; -@ reads the names from standard input, one per line.
        ( cd "$PARENT" && zip -q -X "$PARTIAL" -@ < "$WORK/names.txt" )
    else
        # Windows 自带的 tar.exe 是 bsdtar，-a 按扩展名选格式，能写 zip。它是 Windows 程序，所以
        # 路径要换成 Windows 的写法：Git Bash 用 cygpath，WSL 用 wslpath。
        # The tar.exe that ships with Windows is bsdtar, whose -a picks the format by the extension
        # and can write a zip. Being a Windows program it needs Windows paths: cygpath in Git Bash,
        # wslpath in WSL.
        WINTAR=""
        for candidate in /c/Windows/System32/tar.exe /mnt/c/Windows/System32/tar.exe; do
            if [ -x "$candidate" ]; then WINTAR="$candidate"; break; fi
        done
        [ -n "$WINTAR" ] || die "a .zip needs the zip program (sudo apt install zip), and no \
Windows tar.exe was found to stand in for it. Write a .tar.gz instead. / 写 .zip 需要 zip 程序；\
也没有找到可以代替它的 Windows tar.exe。请改用 .tar.gz。"
        # Windows 的 tar.exe 按系统的 ANSI 代码页读文件名清单，UTF-8 写的非 ASCII 名字它找不到
        # （2026-11-27 实测：bsdtar 3.8.9 报 "Couldn't visit directory"）。本项目的文件名都是 ASCII；
        # 出现别的名字时照实说，不写一个缺文件的压缩包。
        # The Windows tar.exe reads the list of names in the ANSI code page of the system and does not
        # find a non-ASCII name written in UTF-8 (seen on 2026-11-27: bsdtar 3.8.9 reports "Couldn't
        # visit directory"). Every file name of this project is ASCII; with any other name the script
        # says so instead of writing an archive that lacks files.
        if LC_ALL=C grep -q '[^ -~]' "$WORK/names.txt"; then
            die "a file name with non-ASCII characters cannot go through the Windows tar.exe. \
Install zip (sudo apt install zip) or write a .tar.gz instead. / 文件名里有非 ASCII 字符，Windows 的 \
tar.exe 处理不了；请安装 zip，或改用 .tar.gz。"
        fi
        if command -v cygpath >/dev/null 2>&1; then
            to_win() { cygpath -w "$1"; }
        elif command -v wslpath >/dev/null 2>&1; then
            to_win() { wslpath -w "$1"; }
        else
            die "neither cygpath nor wslpath is available to hand paths to $WINTAR. Write a \
.tar.gz instead. / 没有 cygpath 或 wslpath，无法把路径交给 Windows 的 tar.exe。请改用 .tar.gz。"
        fi
        # MSYS_NO_PATHCONV：路径已经换好，不让 Git Bash 再改写一遍参数。
        # MSYS_NO_PATHCONV: the paths are converted already; Git Bash must not rewrite them again.
        MSYS_NO_PATHCONV=1 "$WINTAR" -a -c -f "$(to_win "$PARTIAL")" -C "$(to_win "$PARENT")" \
            -n -T "$(to_win "$WORK/names.txt")"
    fi
fi
[ -s "$PARTIAL" ] || die "the archive came out empty / 写出的压缩包是空的"

# ---- 4. 核对 / verify ----
# 把压缩包列出来数一遍：条目数必须等于清单的文件数。列不了 zip 时（没有 unzip）照实说没有核对。
# The archive is listed and counted: the number of entries has to equal the number of files of the
# list. When a zip cannot be listed (no unzip) the script says that it was not verified.
N_PACKED=""
if [ "$FORMAT" = "tar.gz" ]; then
    N_PACKED="$(tar -tzf "$PARTIAL" | wc -l | tr -d ' ')"
elif command -v unzip >/dev/null 2>&1; then
    N_PACKED="$(unzip -Z1 "$PARTIAL" | grep -vc '/$' | tr -d ' ')"
fi
if [ -n "$N_PACKED" ] && [ "$N_PACKED" -ne "${#FILES[@]}" ]; then
    die "the archive lists $N_PACKED entries but ${#FILES[@]} files were to be packed / 压缩包里的\
条目数和清单不一致"
fi
mv -f "$PARTIAL" "$OUT"
PARTIAL=""

# ---- 5. 报告 / report ----
TOTAL_BYTES=0
for path in "${FILES[@]}"; do
    size="$(wc -c < "$path" | tr -d ' ')"
    TOTAL_BYTES=$((TOTAL_BYTES + size))
done
ARCHIVE_BYTES="$(wc -c < "$OUT" | tr -d ' ')"
mib() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1048576 }'; }

say "archive / 压缩包: $OUT"
say "files / 文件数: ${#FILES[@]}  (not committed yet / 其中尚未提交的: $N_UNTRACKED; --list names them / --list 会逐个列出)"
say "size / 大小: $(mib "$TOTAL_BYTES") MiB unpacked / 解压后, $(mib "$ARCHIVE_BYTES") MiB as $FORMAT / 压缩后"
if command -v sha256sum >/dev/null 2>&1; then
    say "sha256: $(sha256sum "$OUT" | cut -d ' ' -f 1)"
fi
if [ -n "$N_PACKED" ]; then
    say "verified: the archive lists $N_PACKED entries, as many as the list / 已核对：条目数与清单一致"
else
    say "not verified: no unzip on PATH to list the zip / 没有核对：PATH 上没有 unzip，列不了 zip"
fi
if [ "$N_DELETED" -gt 0 ]; then
    say "note: $N_DELETED tracked file(s) are deleted from the working tree and were left out / 有 $N_DELETED 个已跟踪的文件在工作区里已经删除，没有打包"
fi
if [ "${#SKIPPED_LOCAL[@]}" -gt 0 ]; then
    say "note: left out as machine-local / 只对本机有意义、没有打包: ${SKIPPED_LOCAL[*]}"
fi
if [ "${#CRLF[@]}" -gt 0 ]; then
    say "WARNING: CRLF line endings in / 警告：这些文件是 CRLF 换行，在 Linux 上 bash 会报错: ${CRLF[*]}"
fi
cat <<EOF
[handover] ---------------------------------------------------------------------------------------
[handover] [中] 这个压缩包里没有任何测量结果。请不要把下面这些东西加进去，也不要和它一起发出去：
[handover]      results/、results_quick/、results_simulated/、results_archive/、结果报告
[handover]      （REPORT.md、RESULTS.local.md）、notes_measured/、plans/、upstream/，
[handover]      viz/on_off_dashboard/bundle.html 和 src/data/results.json，以及任何带着实测数字的
[handover]      图、表、截图或日志。cuPotential 是预发布软件，它的许可（第 2.12 条）规定：未经
[handover]      NVIDIA 事先书面许可，不得向第三方分发或披露它的性能、基准、精度或功能数据。
[handover] [EN] This archive holds no measurement. Do not add any of the following to it, and do
[handover]      not send them along with it: results/, results_quick/, results_simulated/,
[handover]      results_archive/, a results report (REPORT.md, RESULTS.local.md), notes_measured/,
[handover]      plans/, upstream/, viz/on_off_dashboard/bundle.html and src/data/results.json, or any
[handover]      figure, table, screenshot or log that carries measured numbers. cuPotential is
[handover]      pre-release software, and its licence (section 2.12) says that its performance,
[handover]      benchmark, accuracy or functionality data must not be distributed or disclosed to
[handover]      third parties without NVIDIA's prior written permission.
[handover] [中] 收到的一方：解压后进入 $NAME/，按 README.md 的"快速开始"做。
[handover] [EN] The receiver unpacks it, changes into $NAME/ and follows "Quick start" of README.md.
EOF
