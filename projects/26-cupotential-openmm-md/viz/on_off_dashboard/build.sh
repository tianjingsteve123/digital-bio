#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# build.sh -- 收集实测结果，把 cuPotential Workbench 打包成一个文件 bundle.html
#             Collect the measured results and bundle the cuPotential Workbench into one file, bundle.html
#
# [中文]
#   1. scripts/collect_results.py 读 ../../results（或 --results 指定的目录），写 src/data/results.json；
#      一个结果文件都没有时才退回到合成样例 src/data/sample.json（页面会一直挂着"样例数据"的横幅）。
#   2. Parcel 把 React 应用（工作台、演示、报告和三维引擎）打包，html-inline 把 JS / CSS 内联进一个 HTML。
#   3. 得到 bundle.html：双击即可在浏览器或 Cursor 预览里打开，不需要服务器，也不需要网络。
#   页面上关于 demo3 的每一句话都是从结果文件算出来的：demo3 重新测完之后，只要再跑一次
#   "bash build.sh --results DIR"，页面就跟着更新，不需要改任何源码。
#   Git Bash（Windows）和 WSL 里的 bash 都能跑。本脚本只用 CPU，不碰 GPU。
#   第一次构建要联网安装依赖（几百个 npm 包）。项目放在 WSL 的 /mnt/c 下面时这一步很慢：是几分钟，
#   不是几秒钟。安装被打断时脚本会自己再装一次；还不行，就把同一条命令再跑一遍。
#
# [English]
#   1. scripts/collect_results.py reads ../../results (or the directory given with --results) and
#      writes src/data/results.json; only when no result file exists does the build fall back to the
#      synthetic sample src/data/sample.json (the page then carries a "sample data" banner).
#   2. Parcel bundles the React app (workbench, story, report and the 3D engine), html-inline
#      inlines the JS and CSS into one HTML file.
#   3. The result is bundle.html: it opens by double-click in a browser or in Cursor's preview,
#      with no server and no network.
#   Every sentence the page says about demo3 is computed from the result files: after demo3 has
#   been measured again, "bash build.sh --results DIR" is all it takes; no source file changes.
#   Runs from Git Bash on Windows and from bash inside WSL. CPU only: the GPU is never touched.
#   The first build installs the dependencies from the network (a few hundred npm packages). With
#   the project under /mnt/c inside WSL that step is slow: minutes, not seconds. An install that
#   was cut short is tried once more by the script; if that fails too, run the same command again.
#
# 用法 / usage（从哪个目录调用都可以 / from any folder）:
#   bash build.sh                    # measured results from ../../results
#   bash build.sh --results DIR      # measured results from DIR; 相对路径从调用时所在的目录算起 /
#                                    #   a relative DIR is taken from the folder the command is run in
#   bash build.sh --sample           # force the synthetic sample (layout work, demonstrations)
#   bash build.sh --help             # this text
# 退出码 / exit code: 0 写出了 bundle.html / bundle.html written; 1 出错 / an error
set -euo pipefail

# 调用时所在的目录先记下来：下面要切到脚本自己的目录，--results 的相对路径和 --help 都不能依赖它。
# The folder the command was run in is recorded first: the script changes into its own folder
# below, and neither a relative --results nor --help may depend on where it was called from.
CALLER_DIR="$PWD"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"

say() { printf '[build] %s\n' "$*"; }
die() { printf '[build] ERROR: %s\n' "$*" >&2; exit 1; }
# 帮助就是本文件开头的说明：第 3 行起，到 "set -euo pipefail" 之前，去掉行首的 "# "。按解析后的
# 路径读自己，所以用相对路径、从别的目录调用也能打印。
# The help is the header of this file: from line 3 to the line before "set -euo pipefail", without
# the leading "# ". The script reads itself through its resolved path, so the help prints however
# and from wherever the script was called.
usage() { awk 'NR >= 3 { if (/^set -euo pipefail/) exit; sub(/^# ?/, ""); print }' "$SELF"; }

FORCE_SAMPLE=0
RESULTS_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --sample) FORCE_SAMPLE=1 ;;
    --results) [ $# -ge 2 ] || die "--results needs a directory"; RESULTS_DIR="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see bash build.sh --help)" ;;
  esac
  shift
done

# --results 的相对路径：先按调用时所在的目录找；那里没有，再按本脚本的目录找（旧版一直这样解析）。
# A relative --results: looked for in the folder the command was run in, and, when it is not
# there, in this script's folder (how earlier versions read it). Both ways of writing it work.
if [ -n "$RESULTS_DIR" ]; then
  case "$RESULTS_DIR" in
    /*|[A-Za-z]:[\\/]*) ;;  # 绝对路径，含 Windows 盘符 / absolute, a Windows drive path included
    *)
      if [ ! -d "$CALLER_DIR/$RESULTS_DIR" ] && [ -d "$HERE/$RESULTS_DIR" ]; then
        RESULTS_DIR="$HERE/$RESULTS_DIR"
      else
        RESULTS_DIR="$CALLER_DIR/$RESULTS_DIR"
      fi
      ;;
  esac
  [ -d "$RESULTS_DIR" ] || say "note: --results names no directory: $RESULTS_DIR"
fi

# ---- 1. 数据 / data ---------------------------------------------------------------------------
# Windows 上 python3 / python 可能只是应用商店的占位程序，所以先试着真的跑一下再用。
# On Windows python3 / python can be a Microsoft Store stub, so each candidate is run before use.
PYTHON=""
for candidate in python3 python py; do
  if command -v "$candidate" >/dev/null 2>&1 \
     && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done

DATA="src/data/results.json"
use_sample() {
  cp src/data/sample.json "$DATA"
  say "############################################################################"
  say "#  $1"
  say "#  The page is built from the SYNTHETIC SAMPLE (src/data/sample.json).     #"
  say "#  It will carry a banner: sample data, not a measurement.                 #"
  say "############################################################################"
}

if [ "$FORCE_SAMPLE" -eq 1 ]; then
  use_sample "--sample was given.                                                      #"
else
  [ -n "$PYTHON" ] || die "no working python (3.8 or newer) on PATH; it is needed to collect the results. \
Install one, or build the synthetic sample with: bash build.sh --sample"
  set +e
  if [ -n "$RESULTS_DIR" ]; then
    "$PYTHON" scripts/collect_results.py "$RESULTS_DIR" --out "$DATA"
  else
    "$PYTHON" scripts/collect_results.py --out "$DATA"
  fi
  status=$?
  set -e
  case "$status" in
    0) ;;
    # 退出码 3 = 一个结果文件都没有 / exit code 3 = not a single result file
    3) use_sample "No result file found: run the demos first.                              #" ;;
    *) die "scripts/collect_results.py failed with exit code $status" ;;
  esac
fi

# ---- 2. Node 工具链 / the Node toolchain ---------------------------------------------------------
command -v node >/dev/null 2>&1 || die "node was not found on PATH. The bundler needs Node.js 18 or newer \
(https://nodejs.org; inside WSL for example: sudo apt install nodejs npm). Nothing was built."
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
[ "$NODE_MAJOR" -ge 18 ] || die "Node.js 18 or newer is needed; found $(node --version)."

# node_modules 里有按平台编译的二进制（Parcel、SWC、lmdb）。Windows 装的不能在 WSL 里用，反之亦然，
# 所以记下是哪个平台装的；换了平台就重装一次。
# node_modules holds platform-specific binaries (Parcel, SWC, lmdb). An install made on Windows
# does not run inside WSL and vice versa, so the installing platform is recorded and a switch
# triggers one reinstall.
PLATFORM="$(node -p 'process.platform + "-" + process.arch')"
STAMP="node_modules/.installed-for"
# 打包要用的两个程序都在，才算装好了。 / The install is complete when both tools of the bundle step are there.
have_tools() { [ -e node_modules/.bin/parcel ] && [ -e node_modules/.bin/html-inline ]; }
if [ ! -d node_modules ] || [ "$(cat "$STAMP" 2>/dev/null || true)" != "$PLATFORM" ]; then
  # pnpm 优先；没有就通过 corepack 或 npx 临时取一个。 / pnpm first; otherwise through corepack or npx.
  if pnpm --version >/dev/null 2>&1; then
    PNPM=(pnpm)
  elif corepack pnpm --version >/dev/null 2>&1; then
    PNPM=(corepack pnpm)
  elif command -v npx >/dev/null 2>&1; then
    PNPM=(npx --yes pnpm@10)
  else
    die "neither pnpm, corepack nor npx was found; install pnpm with: npm install -g pnpm"
  fi
  # CI=true：换平台后 pnpm 要清空并重建 node_modules，这里不让它停下来等人确认。
  # 新版 pnpm 遇到没有批准的依赖构建脚本会以非零退出，但包已经装好：所以不看它的退出码，只看打包器在不在。
  # CI=true: after a platform switch pnpm purges and rebuilds node_modules; do not stop to ask.
  # A newer pnpm exits non-zero over a dependency build script nobody approved although the
  # packages are in place, so its exit code is not what counts: the tools being there is.
  install_once() { CI=true "${PNPM[@]}" install --frozen-lockfile || CI=true "${PNPM[@]}" install || true; }
  # 另一个平台装的 node_modules：它留下的两个启动脚本不能算作"这个平台已经装好"，先删掉；pnpm 重装完会再建。
  # A node_modules of another platform: the two launchers it left must not pass for a complete
  # install on this one, so they go first; pnpm creates them again when its reinstall is through.
  if [ -f "$STAMP" ] && [ "$(cat "$STAMP" 2>/dev/null || true)" != "$PLATFORM" ]; then
    rm -f node_modules/.bin/parcel node_modules/.bin/html-inline
  fi
  rm -f "$STAMP"
  say "installing dependencies for $PLATFORM (needs network access to the npm registry; with the project under /mnt/c inside WSL this takes minutes) ..."
  install_once
  if ! have_tools; then
    # 最常见的原因是网络中途断开：装到一半的 node_modules 再装一次通常就能补齐。
    # The usual cause is a connection that was cut: a second install completes what the first left half done.
    say "the install did not complete (node_modules/.bin/parcel or html-inline is missing); trying once more ..."
    install_once
  fi
  have_tools || die "the dependencies could not be installed (node_modules/.bin/parcel or html-inline is missing), twice in a row.
[build]   Usual causes: the connection to the npm registry was cut (a proxy, a timeout), or the install was interrupted; under /mnt/c inside WSL it is slow, minutes not seconds.
[build]   Remedy: run the same command again. If it ends the same way: rm -rf \"$HERE/node_modules\" and run it again."
  printf '%s\n' "$PLATFORM" > "$STAMP"
fi
have_tools || die "node_modules/.bin/parcel or html-inline is missing; remove node_modules (rm -rf \"$HERE/node_modules\") and run build.sh again"

# ---- 3. 打包 / bundle ---------------------------------------------------------------------------
# 直接调用 node_modules 里的程序，不经过 "pnpm exec"：后者每次都会先检查依赖状态，可能因此失败。
# The tools of node_modules are called directly, not through "pnpm exec", which checks the state of
# the dependencies first and can fail over it.
say "bundling with Parcel ($(node --version), $PLATFORM) ..."
rm -rf dist bundle.html
# 每个平台各用一个缓存目录：Parcel 的缓存是 lmdb 文件，不能跨平台共用。
# One cache directory per platform: Parcel's cache is an lmdb file and is not portable.
# --no-autoinstall：Parcel 找不到某个插件时（node_modules 不完整，或 Windows 上路径太长）默认会自己调用
# 包管理器去装，并改写 package.json 和 pnpm-lock.yaml。构建不应该改动提交进 git 的文件：宁可报错。
# --no-autoinstall: when Parcel cannot find one of its plugins (an incomplete node_modules, a path
# too long for Windows) it would by default call the package manager itself and rewrite
# package.json and pnpm-lock.yaml. A build must not change tracked files: it fails instead.
node_modules/.bin/parcel build index.html --dist-dir dist --no-source-maps --no-autoinstall --cache-dir ".parcel-cache/$PLATFORM"
node_modules/.bin/html-inline dist/index.html > bundle.html.tmp
mv bundle.html.tmp bundle.html

SOURCE="$(node -p 'JSON.parse(require("fs").readFileSync("src/data/results.json", "utf8")).source')"
BYTES="$(wc -c < bundle.html | tr -d ' ')"
say "done: $HERE/bundle.html  ($((BYTES / 1024)) KiB, data source: $SOURCE)"
say "open it by double-click; no server and no network are needed."
# 检查命令写成绝对路径：在项目根目录、在本目录、在别处都能照抄。
# The check command is printed with the full path, so it can be copied in the project root, in
# this folder or anywhere else.
say "check it (optional; a headless browser uses every mode and selection; add --quick for a short look):"
say "    node \"$HERE/scripts/check_page.mjs\""
if [ "$NODE_MAJOR" -ge 22 ]; then
  say "  the check needs Node.js 22 or newer (this is $(node --version)) and Chrome or Edge."
else
  say "  the check needs Node.js 22 or newer and Chrome or Edge; this Node.js is $(node --version), which builds the page but cannot run the check."
fi
if [ "$SOURCE" = "measured" ]; then
  say "reminder: this page holds your results. Under the cuPotential licence (section 2.12), its performance, benchmark, accuracy or"
  say "  functionality data must not be distributed or disclosed to third parties without NVIDIA's prior written permission."
fi
