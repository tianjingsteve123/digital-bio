#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""weigh_official.py —— 只读 safetensors 头部，把官方参数量真正数出来
================================================================================

**为什么有这个脚本。** 本仓库长期把 ``435,622,465`` 标成「转录的上游事实」，因为
那次读取发生在仓库之外，没有任何提交的代码能复现它。``src/rfd4lab/constants.py``
自己写着：

    要让它可复现，需要提交一个读 safetensors 头部的脚本、并把它的输出入库，
    而不是改这句话的措辞。

这就是那个脚本。跑完 ``--write`` 之后，那两个总数不再是抄来的。

**不下载权重。** safetensors 的布局是：前 8 字节 = 小端 ``u64`` 头部长度 N，
随后 N 字节 UTF-8 JSON，每个张量在里面写明了 ``dtype`` / ``shape`` /
``data_offsets``。参数量只取决于 ``shape``，所以两次 HTTP Range 请求就够了 ——
官方那三个文件加起来 **4.7 GB**，这里只取其中几十 KB。

    weighs counts, not bits: a parameter count comes from the shape alone, so this
    never needs the tensor data. Two ranged GETs per file, tens of KB in total.

**失败就失败。** 网络不通、文件被门禁挡住、头部不是合法 JSON —— 一律非零退出并
说清楚，绝不回退到任何「内置的已知值」。一个在离线时还能打印 435,622,465 的脚本
什么也没证明，那正是它要取代的那种「抄来的数字」。
A fallback to a built-in value would reproduce nothing; this fails closed instead.

用法 / usage::

    python scripts/weigh_official.py              # 称重并与 constants.py 对账
    python scripts/weigh_official.py --write      # 另把结果写进 outputs/official_435m/
    python scripts/weigh_official.py --json       # 机器可读
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

for _s in (sys.stdout, sys.stderr):
    with contextlib.suppress(Exception):
        _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rfd4lab import constants as K  # noqa: E402

#: 报告的落点。`outputs/official_435m/` 已被 .gitignore 显式放行，和那里的
#: inference_metrics / inference_samples 一样属于「官方模型的证据」。
REPORT = PROJECT_ROOT / "outputs" / "official_435m" / "weights_census.json"

#: 通用 UA：不带任何可以识别到人的信息 / a generic agent, carrying no identity.
USER_AGENT = "rfd4lab-weigh/1.0 (safetensors header reader)"

HF = "https://huggingface.co"

#: 要称的文件。两份产物各自的构成，正是 21,609 那个差值的来源。
#: The two artifacts whose totals differ by 21,609, and where that difference lives.
TARGETS: tuple[dict[str, Any], ...] = (
    {
        "artifact": "official_checkpoint",
        "repo": K.HF_MODEL_REPO,
        "revision": K.HF_MODEL_REVISION,
        "files": {"whole_model": "model.safetensors"},
        # 原生 checkpoint 是**一个文件装两个模型**，所以要再按张量名前缀拆开，
        # 否则只能验总数、验不了「21,609 全在 autoencoder 上」那句话。
        # One file holds both models; splitting by tensor-name prefix is what lets this
        # script check WHERE the 21,609 sits, not merely that the total is right.
        "split": {"transformer": "nn.", "autoencoder": "autoencoder."},
    },
    {
        "artifact": "diffusers_port",
        "repo": K.HF_DIFFUSERS_REPO,
        "revision": "main",
        "files": {
            "transformer": "transformer/diffusion_pytorch_model.safetensors",
            "autoencoder": "vae/diffusion_pytorch_model.safetensors",
        },
    },
)


class WeighError(RuntimeError):
    """称重失败 —— 调用方必须让它冒出去，不要吞掉换成默认值。"""


def _get(url: str, *, start: int | None = None, end: int | None = None) -> bytes:
    """取一段字节；``start``/``end`` 都给了就发 Range 请求（闭区间，和 HTTP 一致）。"""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start is not None and end is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        hint = "（可能需要在 huggingface.co 上接受模型许可）" if exc.code in (401, 403) else ""
        raise WeighError(f"HTTP {exc.code} {exc.reason} —— {url} {hint}") from exc
    except urllib.error.URLError as exc:
        raise WeighError(f"连不上 / cannot reach {url}: {exc.reason}") from exc


def resolve_revision(repo: str, revision: str) -> str:
    """把 ``main`` 之类的可变引用解析成具体 commit sha，好让报告自带出处。"""
    raw = _get(f"{HF}/api/models/{repo}/revision/{revision}")
    try:
        sha = json.loads(raw)["sha"]
    except (ValueError, KeyError) as exc:
        raise WeighError(f"解析不出 {repo}@{revision} 的 sha / cannot resolve") from exc
    if not isinstance(sha, str) or not sha:
        raise WeighError(f"{repo}@{revision} 返回的 sha 不是字符串 / bad sha")
    return sha


def read_header(repo: str, sha: str, path: str) -> tuple[dict[str, Any], int]:
    """读一个 safetensors 的头部，返回 (头部 JSON, 读了多少字节)。

    只发两次 Range：先 8 字节拿长度，再按长度取头部本身。
    """
    url = f"{HF}/{repo}/resolve/{sha}/{path}"
    prefix = _get(url, start=0, end=7)
    if len(prefix) != 8:
        raise WeighError(
            f"{path}: 期待 8 字节长度前缀，拿到 {len(prefix)} —— 服务器可能忽略了 Range"
        )
    n = int.from_bytes(prefix, "little")
    if not 0 < n < 512 * 1024 * 1024:
        raise WeighError(f"{path}: 头部长度 {n} 不合理 / implausible header length")
    body = _get(url, start=8, end=8 + n - 1)
    if len(body) != n:
        raise WeighError(f"{path}: 头部要 {n} 字节，只拿到 {len(body)}")
    try:
        header = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WeighError(f"{path}: 头部不是合法 JSON / header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise WeighError(f"{path}: 头部不是对象 / header is not an object")
    return header, 8 + n


def count_params(header: dict[str, Any], prefix: str = "") -> tuple[int, int]:
    """数参数量，返回 (参数总数, 张量条数)；给了 ``prefix`` 就只数该前缀下的张量。

    ⚠️ ``__metadata__`` 必须排除 ⚠️ 它是 safetensors 的保留键，值是字符串字典，
    没有 ``shape``。把它当张量会在这里抛错而不是悄悄算错 —— 那正是我们要的。
    Counts come from `shape` alone, so this is dtype-independent: these are parameter
    counts, never a statement about the bits.
    """
    total, tensors = 0, 0
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict) or "shape" not in spec:
            raise WeighError(f"张量 {name!r} 的头部条目里没有 shape / entry has no shape")
        if prefix and not name.startswith(prefix):
            continue
        total += math.prod(spec["shape"])
        tensors += 1
    if not tensors:
        raise WeighError(f"没有张量匹配前缀 {prefix!r} / no tensor matches the prefix")
    return total, tensors


def weigh_all() -> dict[str, Any]:
    """把 TARGETS 全部称一遍，返回可入库的报告。"""
    report: dict[str, Any] = {
        "what": "parameter counts read from the safetensors headers of the official weights",
        "method": "two ranged GETs per file; tensor data is never downloaded",
        "artifacts": {},
    }
    for target in TARGETS:
        repo, revision = target["repo"], target["revision"]
        sha = resolve_revision(repo, revision)
        files: dict[str, Any] = {}
        components: dict[str, Any] = {}
        subtotal, header_bytes = 0, 0
        for role, path in target["files"].items():
            header, nbytes = read_header(repo, sha, path)
            params, tensors = count_params(header)
            files[role] = {"path": path, "params": params, "tensors": tensors}
            subtotal += params
            header_bytes += nbytes
            for comp, prefix in target.get("split", {}).items():
                cparams, ctensors = count_params(header, prefix)
                components[comp] = {"prefix": prefix, "params": cparams, "tensors": ctensors}
        # 没有 split 的产物，每个文件本身就是一个部件 / one file == one component
        if not components:
            components = {
                r: {"params": f["params"], "tensors": f["tensors"]} for r, f in files.items()
            }
        covered = sum(c["params"] for c in components.values())
        if covered != subtotal:
            raise WeighError(
                f"{target['artifact']}: 部件合计 {covered:,} ≠ 文件合计 {subtotal:,} —— "
                "拆分漏掉了张量 / the split does not cover every tensor"
            )
        report["artifacts"][target["artifact"]] = {
            "repo": repo,
            "revision_requested": revision,
            "revision_sha": sha,
            "files": files,
            "components": components,
            "total_params": subtotal,
            "header_bytes_read": header_bytes,
        }
    return report


def gap_report(report: dict[str, Any]) -> dict[str, Any]:
    """两份产物逐部件相减 —— 这才是「21,609 全在 autoencoder 上」那句话的依据。"""
    arts = report["artifacts"]
    if set(arts) != {"official_checkpoint", "diffusers_port"}:
        return {}
    native, port = arts["official_checkpoint"], arts["diffusers_port"]
    per_component = {
        comp: native["components"][comp]["params"] - port["components"][comp]["params"]
        for comp in native["components"]
        if comp in port["components"]
    }
    return {
        "total": native["total_params"] - port["total_params"],
        "per_component": per_component,
    }


def reconcile(report: dict[str, Any]) -> list[str]:
    """拿称出来的数去对 constants.py，返回对不上的条目（空列表 = 全对上）。"""
    problems: list[str] = []
    for name, measured in report["artifacts"].items():
        claimed = K.PARAM_SOURCES.get(name)
        if not isinstance(claimed, dict):
            problems.append(f"{name}: constants.PARAM_SOURCES 里没有这一项")
            continue
        if measured["total_params"] != claimed["total"]:
            problems.append(
                f"{name}: 称得 {measured['total_params']:,}，constants.py 写 {claimed['total']:,}"
            )
        for role, got in measured["components"].items():
            want = claimed.get(role)
            if want is not None and got["params"] != want:
                problems.append(f"{name}.{role}: 称得 {got['params']:,}，constants.py 写 {want:,}")

    # ★ 这三条才是文档里那段话的全部内容 ★ 只验总数的话，「两边 denoiser 参数量相同、
    # 差值 21,609 整个落在 autoencoder 上」仍然是没有依据的断言。
    gap = gap_report(report)
    if gap:
        if gap["per_component"].get("transformer") != 0:
            problems.append(
                f"两边 denoiser 参数量应当相同，实测差 {gap['per_component'].get('transformer'):,}"
            )
        if gap["per_component"].get("autoencoder") != gap["total"]:
            problems.append(
                f"差值应当整个落在 autoencoder 上：总差 {gap['total']:,}，"
                f"autoencoder 差 {gap['per_component'].get('autoencoder'):,}"
            )
    return problems


def _print(report: dict[str, Any], problems: list[str]) -> None:
    read = sum(a["header_bytes_read"] for a in report["artifacts"].values())
    print("官方权重称重 / official weight census —— 只读头部，不下载张量\n")
    for name, a in report["artifacts"].items():
        print(f"  {name}  ({a['repo']} @ {a['revision_sha'][:12]})")
        for role, c in a["components"].items():
            print(f"    {role:<12} {c['params']:>13,} 参数 / params   ({c['tensors']} tensors)")
        print(f"    {'总计 total':<12} {a['total_params']:>13,}\n")
    gap = gap_report(report)
    if gap:
        print("  两份产物逐部件相减 / the gap, per component:")
        for comp, delta in gap["per_component"].items():
            note = "  ← 完全相同 / identical" if delta == 0 else ""
            print(f"    {comp:<12} {delta:>13,}{note}")
        print(f"    {'总计 total':<12} {gap['total']:>13,}\n")
    print(f"  共读取 {read:,} B 的头部 / header bytes read (tensor data: 0 B)")
    if problems:
        print("\n  ⚠️ 与 constants.py 对不上 / disagrees with constants.py:")
        for p in problems:
            print(f"    - {p}")
    else:
        print("  ✅ 与 constants.py 的 PARAM_SOURCES 逐项一致 / every figure reconciles")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--write", action="store_true", help=f"把报告写到 {REPORT.relative_to(PROJECT_ROOT)}"
    )
    p.add_argument("--json", action="store_true", help="只打印 JSON / machine-readable")
    args = p.parse_args(argv)

    try:
        report = weigh_all()
    except WeighError as exc:
        print(f"称重失败 / census failed: {exc}", file=sys.stderr)
        print("没有内置回退值：一个离线也能打印答案的脚本什么都没证明。", file=sys.stderr)
        return 2

    problems = reconcile(report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print(report, problems)

    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        if not args.json:
            print(f"\n  已写出 / wrote {REPORT.relative_to(PROJECT_ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
