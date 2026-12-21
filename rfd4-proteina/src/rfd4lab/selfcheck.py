# -*- coding: utf-8 -*-
"""
rfd4lab.selfcheck —— 「这台机器上能不能跑」的端到端自检
                     the end-to-end "does this actually run here" check
================================================================================

和 ``doctor`` 的区别 / How this differs from ``doctor``
--------------------------------------------------------
``doctor`` 回答的是「能不能跑**官方** RFD4-Proteina」—— 它要 Linux x86_64、
Python 3.12、NVIDIA GPU、1.7 GB 权重。在 Windows 上它会（正确地）报阻断项。

``selfcheck`` 回答的是另一个问题：「**本仓库**在你现在这个解释器下能不能跑通」。
它不检查环境**应该**长什么样，而是真的把每一层各跑一遍：

    导入 → 常量恒等式 → 几何 → 调度器 → 网络前向 → LoRA → 训练 2 步
    → 采样 5 步 → 写 PDB/CIF → 渲染 HTML

全部在临时目录里做，不碰 ``outputs/``，不碰 ``viz/``，跑完自己清理。
几十秒内给出一个明确的「能跑 / 不能跑，以及下一步做什么」。

``doctor`` asks whether the OFFICIAL model can run (Linux, Python 3.12, a GPU,
1.7 GB of weights) and correctly reports blockers on Windows. ``selfcheck`` asks
whether THIS repository runs under the interpreter you actually have, by running
every layer once in a temporary directory and cleaning up after itself.

用法 / Usage
-------------
.. code-block:: bash

    python -m rfd4lab selfcheck          # 几十秒 / tens of seconds
    python -m rfd4lab selfcheck --json   # 机器可读 / machine-readable
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .console import C, err, info, ok, rule

__all__ = ["Stage", "run_stages", "selfcheck"]

#: 迷你配置：只为证明每一层都通，不追求任何设计质量。
#: A deliberately tiny configuration: this proves the wiring, not the science.
_N_TOKENS = 24
_TRAIN_STEPS = 2
_SAMPLE_STEPS = 5


@dataclass
class Stage:
    """一层自检的结果 / one layer's result."""

    name: str
    passed: bool
    detail: str
    seconds: float = 0.0
    fix: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    #: 缺**可选**依赖而没跑 —— 不是失败 / not run because an OPTIONAL dep is absent.
    #: 跳过和失败必须分开：把「没装 torch」记成红的，会让一条宣传「不需要 GPU」的
    #: 命令在任何干净机器上都退出 1。A skip is not a failure.
    skipped: bool = False


def _torch_or_none() -> Any:
    """导入 torch，没有就返回 None / import torch, or None. 纯函数之外无副作用."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


# ==============================================================================================
# 各层 / the layers
# ==============================================================================================


def _stage_imports() -> Stage:
    """工具箱层：纯标准库，任何机器都该通过 / the stdlib-only toolbox layer."""
    t0 = time.perf_counter()
    mods = [
        "constants",
        "console",
        "doctor",
        "install",
        "spec",
        "native_cli",
        "diffusers_cli",
        "dataset",
        "cli",
    ]
    missing: list[str] = []
    for m in mods:
        try:
            importlib.import_module(f"rfd4lab.{m}")
        except Exception as exc:
            missing.append(f"{m} ({type(exc).__name__}: {exc})")
    dt = time.perf_counter() - t0
    if missing:
        return Stage(
            "工具箱层导入 / toolbox imports",
            False,
            "; ".join(missing),
            dt,
            fix="这一层只依赖标准库，失败通常是 rfd4lab 没装 / "
            "stdlib only — usually means rfd4lab is not installed: pip install -e .",
        )
    return Stage("工具箱层导入 / toolbox imports", True, f"{len(mods)} 个模块 / modules", dt)


def _stage_identities() -> Stage:
    """两条精确恒等式 —— 本复现最硬的声明 / the two exact identities."""
    t0 = time.perf_counter()
    from . import constants as K

    total = K.ARCH["transformer"]["params"] + K.ARCH["vae"]["params"]
    lora = K.official_lora_param_count()
    okay = total == K.ARCH["total_params"] and lora == 2_752_512
    return Stage(
        "精确恒等式 / exact identities",
        okay,
        f"{total:,} == {K.ARCH['total_params']:,}  ·  LoRA {lora:,} == 2,752,512",
        time.perf_counter() - t0,
        fix="" if okay else "constants.py 被改动过 / constants.py has been altered",
        extra={"total_params": total, "lora_params": lora},
    )


def _stage_numpy() -> Stage:
    """几何层：numpy / the geometry layer."""
    t0 = time.perf_counter()
    try:
        from .model import geometry as G
    except ImportError as exc:
        return Stage(
            "几何层 / geometry (numpy)",
            False,
            str(exc),
            time.perf_counter() - t0,
            fix='几何层需要 numpy / the geometry layer needs numpy: pip install -e ".[model]"',
            skipped=True,
        )
    helix = G.ideal_helix(24)
    bond = float(G.ca_ca_distances(helix).mean())
    ss = G.assign_secondary_structure(helix)
    frac_h = sum(1 for c in ss if c == "H") / len(ss)
    okay = abs(bond - G.CA_CA_DISTANCE_NM) < 0.01 and frac_h > 0.6
    return Stage(
        "几何层 / geometry (numpy)",
        okay,
        f"理想螺旋 CA-CA {bond:.3f} nm  ·  {frac_h:.0%} 判为 H / classified H",
        time.perf_counter() - t0,
        fix="" if okay else "几何基元不自洽 / the geometry primitives disagree",
    )


def _stage_torch() -> Stage:
    """torch 在不在、用什么设备 / is torch here, and on what device."""
    t0 = time.perf_counter()
    torch = _torch_or_none()
    if torch is None:
        return Stage(
            "PyTorch",
            False,
            "未安装 / not installed",
            time.perf_counter() - t0,
            fix="模型层需要 torch；工具箱层不需要 / the model layer needs torch: "
            'pip install -e ".[model]"  （或在 WSL 里用带 CUDA 的环境 / or the CUDA env in WSL）',
            skipped=True,
        )
    cuda = bool(torch.cuda.is_available())
    if cuda:
        i = torch.cuda.current_device()
        cc = torch.cuda.get_device_capability(i)
        detail = (
            f"{torch.__version__}  ·  {torch.cuda.get_device_name(i)}  ·  "
            f"sm_{cc[0]}{cc[1]}  ·  CUDA {torch.version.cuda}"
        )
    else:
        detail = f"{torch.__version__}  ·  CPU（CUDA 不可用 / CUDA unavailable）"
    return Stage(
        "PyTorch",
        True,
        detail,
        time.perf_counter() - t0,
        extra={"cuda": cuda, "version": torch.__version__},
    )


def _stage_forward() -> Stage:
    """网络前向 + LoRA 目标名 / a forward pass and the LoRA target names."""
    t0 = time.perf_counter()
    torch = _torch_or_none()
    if torch is None:
        return Stage(
            "网络前向 / forward + LoRA",
            False,
            "跳过：没有 torch / skipped: no torch",
            0.0,
            skipped=True,
        )

    from . import constants as K
    from .model.config import tiny
    from .model.lora import inject_lora
    from .model.transformer import RFD4ProteinaTransformer

    cfg = tiny()
    net = RFD4ProteinaTransformer(cfg.transformer).eval()
    n = _N_TOKENS
    with torch.no_grad():
        out = net(
            bb_ca=torch.zeros(1, n, 3),
            local_latents=torch.zeros(1, n, cfg.transformer.latent_dim),
            t_bb_ca=torch.full((1,), 0.5),
            t_local_latents=torch.full((1,), 0.5),
            mask=torch.ones(1, n, dtype=torch.bool),
            recycle_depth=1,
        )
    shapes_ok = out["bb_ca"].shape == (1, n, 3)

    # ★ 上游最危险的坑：用错一套目标名，PEFT 匹配 0 个模块而且不报错 ★
    # 本仓库的 strict=True 必须抛错。自检要证明这条防线真的在。
    # ★ Upstream's worst footgun: the wrong target set matches zero modules silently ★
    # strict=True must raise, and the self-check proves that guard is live.
    hits = len(inject_lora(net, targets=K.DIFFUSERS_LORA_TARGETS, r=4, alpha=8.0).matched)
    guard_fired = False
    try:
        inject_lora(
            RFD4ProteinaTransformer(cfg.transformer),
            targets=K.NATIVE_LORA_TARGETS,
            r=4,
            alpha=8.0,
            strict=True,
        )
    except ValueError:
        # ★ 只接 ValueError ★ 裸 except 会把 ImportError、TypeError、拼错的属性名
        # 统统当成"防线生效了"，于是防线坏掉的那一天，自检反而给你一个绿勾。
        # 一个会把自己的失效报成成功的检查，比没有检查更糟。
        # ★ ValueError only ★ a bare except would count ImportError, TypeError or a typo'd
        # attribute as "the guard fired", so on the day the guard breaks the self-check
        # would hand you a green tick. A check that reports its own failure as success is
        # worse than no check.
        guard_fired = True

    expect = 4 * cfg.transformer.nlayers
    okay = shapes_ok and hits == expect and guard_fired
    return Stage(
        "网络前向 / forward + LoRA",
        okay,
        f"前向 {tuple(out['bb_ca'].shape)}  ·  LoRA 命中 {hits}/{expect}  ·  "
        f"错误目标名{'已拦截 / refused' if guard_fired else '未拦截 / NOT refused'}",
        time.perf_counter() - t0,
        fix="" if okay else "模型层接线不对 / the model layer is miswired",
    )


def _stage_pipeline(out_root: Path) -> Stage:
    """端到端：训练 → 采样 → 写结构 → 渲染页面 / the whole pipeline, in a temp dir."""
    t0 = time.perf_counter()
    torch = _torch_or_none()
    if torch is None:
        return Stage(
            "端到端流程 / end-to-end",
            False,
            "跳过：没有 torch / skipped: no torch",
            0.0,
            skipped=True,
        )

    from .model import geometry as G
    from .model import io_struct as IO
    from .model.config import tiny
    from .model.sampler import sample
    from .model.train import train

    cfg = tiny()
    model, ae, _ = train(
        config=cfg,
        steps=_TRAIN_STEPS,
        batch_size=2,
        n_samples=4,
        seed=0,
        device="cpu",
        crop=_N_TOKENS,
        n_min=_N_TOKENS,
        progress=False,
    )
    traj = sample(
        model,
        n_tokens=_N_TOKENS,
        config=cfg,
        autoencoder=ae,
        num_steps=_SAMPLE_STEPS,
        seed=0,
        record_every=_SAMPLE_STEPS,
        device="cpu",
    )
    pdb = out_root / "selfcheck.pdb"
    cif = out_root / "selfcheck.cif"
    IO.write_pdb(traj.final, pdb)
    IO.write_cif(traj.final, cif, name="selfcheck")

    # 渲染一页真的 HTML，证明可视化这条路也是通的（不写进 viz/，用临时目录）。
    # Render a real page to prove the viz path works too — into the temp dir, not viz/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import build_viz  # type: ignore[import-not-found]  # 运行期才上 sys.path / added to sys.path at runtime

    payload = {
        "meta": {
            "model": "selfcheck",
            "params": {"transformer": model.num_parameters(), "autoencoder": ae.num_parameters()},
            "train": {"steps": _TRAIN_STEPS, "seconds": 0.0, "loss_first": 0.0, "loss_last": 0.0},
            "upstream": {},
            "scope_note": "selfcheck",
        },
        "schedules": {},
        "recycle_depths": [],
        "training": {"steps": [], "loss": []},
        "designs": [
            {
                "id": "selfcheck",
                "n_tokens": _N_TOKENS,
                "seed": 0,
                "times": list(traj.times),
                "coords": traj.coords.tolist(),
                "rg_nm": list(traj.rg_nm),
                "clashes": [int(c) for c in traj.clashes],
                "velocity_norm": list(traj.velocity_norm),
                "secondary_structure": "".join(traj.secondary_structure),
                "final_metrics": {},
            }
        ],
    }
    html = build_viz.build(payload, out=out_root / "selfcheck.html")

    finite = bool(__import__("numpy").isfinite(traj.final).all())
    okay = finite and pdb.is_file() and cif.is_file() and html.is_file()
    return Stage(
        "端到端流程 / end-to-end",
        okay,
        f"训练 {_TRAIN_STEPS} 步 → 采样 {_SAMPLE_STEPS} 步 → "
        f"PDB {pdb.stat().st_size}B · CIF {cif.stat().st_size}B · "
        f"HTML {html.stat().st_size // 1024}KB  ·  Rg {G.radius_of_gyration(traj.final):.2f} nm",
        time.perf_counter() - t0,
        fix="" if okay else "流程某一环断了，看上面的报错 / a link in the chain broke",
    )


# ==============================================================================================
# 编排 / orchestration
# ==============================================================================================


def _guarded(name: str, run: Callable[[], Stage]) -> Stage:
    """跑一层；它自己抛异常就记成红的 / run a layer; turn a raised exception into a red stage.

    半装的 CUDA、ABI 不匹配的 torch 在 WSL 上很常见。自检工具碰上这种情况必须给
    一行红字加修复建议，而不是把一屏 traceback 甩给对方 —— 它存在的意义就是**代替**
    traceback。注意这里不标 skipped：抛异常是坏了，不是没装。
    A half-installed CUDA is common; a self-check must report that, not crash on it.
    """
    try:
        return run()
    except Exception as exc:
        return Stage(
            name,
            False,
            f"{type(exc).__name__}: {exc}",
            fix="这一层抛了异常，不是「没装」/ the layer raised; this is breakage, not absence",
        )


def _failures(stages: list[Stage]) -> list[Stage]:
    """真正红的层：跳过的不算 / the layers that actually failed; skips do not count."""
    return [s for s in stages if not s.passed and not s.skipped]


def run_stages() -> list[Stage]:
    """跑完全部自检层，返回结果列表；临时产物自动清理 / run every layer; temp output is cleaned up."""
    stages: list[Stage] = [
        _guarded("工具箱层导入 / toolbox imports", _stage_imports),
        _guarded("精确恒等式 / exact identities", _stage_identities),
        _guarded("几何层 / geometry (numpy)", _stage_numpy),
        _guarded("PyTorch", _stage_torch),
        _guarded("网络前向 / forward + LoRA", _stage_forward),
    ]
    tmp = Path(tempfile.mkdtemp(prefix="rfd4lab_selfcheck_"))
    try:
        stages.append(_guarded("端到端流程 / end-to-end", lambda: _stage_pipeline(tmp)))
    finally:
        # 自检不该留下任何东西 —— 包括失败的时候。
        # A self-check must leave nothing behind, failures included.
        shutil.rmtree(tmp, ignore_errors=True)
    return stages


def selfcheck(as_json: bool = False) -> int:
    """打印自检报告；全部通过返回 0，否则返回 1 / print the report; 0 when everything passed."""
    stages = run_stages()

    if as_json:
        print(
            json.dumps(
                [
                    {
                        "name": s.name,
                        "passed": s.passed,
                        "detail": s.detail,
                        "seconds": round(s.seconds, 3),
                        "skipped": s.skipped,
                        "fix": s.fix,
                        **s.extra,
                    }
                    for s in stages
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if not _failures(stages) else 1

    print()
    rule("rfd4lab 自检 / self-check")
    print()
    info(f"解释器 / interpreter  {sys.executable}")
    info(f"Python {platform.python_version()}  ·  {platform.system()} {platform.machine()}")
    info(f"包位置 / package      {Path(__file__).resolve().parent}")
    print()

    for s in stages:
        if s.skipped:
            mark = f"{C.DIM}–{C.OFF}"
        elif s.passed:
            mark = f"{C.GREEN}✓{C.OFF}"
        else:
            mark = f"{C.RED}✗{C.OFF}"
        print(f"  {mark} {C.BOLD}{s.name}{C.OFF}  {C.DIM}{s.seconds:.1f}s{C.OFF}")
        print(f"      {s.detail}")
        if s.fix and not s.passed:
            print(f"      {C.DIM}→ {s.fix}{C.OFF}")
        print()

    failed = _failures(stages)
    skipped = [s for s in stages if s.skipped]
    rule("结论 / verdict")
    if failed:
        err(f"{len(failed)} 层未通过 / {len(failed)} layer(s) failed")
        print()
        info("先解决上面的 → 建议，再跑 / fix the hints above, then re-run:")
        info("    python -m rfd4lab selfcheck")
    else:
        if skipped:
            # 跳过了一半还说「全部通过」，和一条永远不红的测试是同一种错误：
            # 报告出来的信心超过了实际验到的东西。
            # Claiming 'all clear' while half the layers never ran is the same
            # error as a test that can never fail: more confidence than was earned.
            ok(
                f"没有失败项；{len(stages) - len(skipped)}/{len(stages)} 层通过，"
                f"{len(skipped)} 层因缺可选依赖跳过 / "
                f"nothing failed; {len(skipped)} layer(s) skipped (optional deps absent)"
            )
            print()
            info("工具箱层在这台机器上是好的。要把模型层也验一遍 / to check the model layer too:")
            info('    pip install -e ".[model]"')
        else:
            ok("全部通过 —— 本仓库在这个解释器下可以跑 / all clear: this repo runs here")
        print()
        torch = _torch_or_none()
        if torch is not None and torch.cuda.is_available():
            info("下一步 / next —— 真实 GPU 从头设计 + 可视化:")
            info("    python run_demo.py")
        else:
            # 没装 torch 就别推荐 run_demo.py —— 它正需要 torch。上一句刚说完缺依赖，
            # 下一句就给一条必然报错的命令，是同一种「建议在干净机器上跑不通」。
            # Do not suggest run_demo.py when torch is absent: it needs torch.
            if torch is not None:
                info("下一步 / next —— CPU 上跑通全流程（设计质量会差很多）:")
                info("    python run_demo.py --allow-cpu --preset tiny")
                print()
            info("要真实 GPU 结果，带 CUDA 的 torch 在 WSL 里 / the CUDA build lives in WSL:")
            info("    wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py")
        print()
        info("官方 CLI 的环境自检（和本自检不是一回事）/ the OFFICIAL model's preflight:")
        info("    python -m rfd4lab doctor")
    print()
    return 1 if failed else 0


#: 让 cli.py 不必关心内部结构 / so cli.py needs no knowledge of the internals.
_ENTRY: Callable[[bool], int] = selfcheck
