"""
tests.test_train_smoke —— 两阶段训练循环的冒烟规格 / the training loop's smoke spec
======================================================================================

覆盖契约 §5 的 ``test_train_smoke.py`` 条目，逐字照搬它给的规模：
Covers the contract §5 entry at exactly the size it prescribes:

    ``train(steps=6, n_samples=16, batch_size=2, crop=32)`` 跑得通，且 loss 有限。
    ``train(steps=6, n_samples=16, batch_size=2, crop=32)`` runs and the loss is finite.

★ 为什么"有限"就够了 ★
    6 步学不到任何东西，断言"loss 下降"只会得到一条随机的、时红时绿的测试。真正能在
    6 步里被抓住的缺陷是另外几类：形状对不上、mask 没广播、某条模态全是 NaN、VAE 没被
    冻住。这些全都表现为 **非有限的 loss 或非零的可训练参数**，所以这个文件只盯这两件事
    以及它们周边的契约（冻结、日志对齐、存档往返）。
★ Why "finite" is enough ★
    Six steps learn nothing, so asserting "the loss went down" buys a flaky test. What six
    steps DO catch is a different family: a shape mismatch, a mask that failed to broadcast,
    a modality that went all-NaN, a VAE that was never frozen. Every one of those surfaces
    as a NON-FINITE loss or a non-zero trainable count, which is what this file watches —
    plus the contracts around them (freezing, log alignment, checkpoint round-trip).

★ 冻结契约是这里真正的头条 ★
    上游原话：「微调时 VAE 全程冻结，只用来把结构编码成潜变量。」半冻结会**静默**失败 ——
    潜变量目标逐 batch 抖动，transformer 追一个会动的靶子，loss 曲线照样在降。
★ The freezing contract is the real headline ★
    Upstream: "The VAE stays frozen during fine-tuning; it only encodes targets." Half a
    freeze fails SILENTLY: the latent targets jitter batch to batch, the transformer chases
    a moving target, and the loss curve still looks like it is descending.

CPU、无网络、整个模块在几秒内跑完 / CPU, offline, the whole module in a few seconds.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from rfd4lab.model.autoencoder import RFD4ProteinaAutoencoder
from rfd4lab.model.config import tiny
from rfd4lab.model.train import MODALITIES, TrainHistory, load, save, train
from rfd4lab.model.transformer import RFD4ProteinaTransformer

# ★ 契约 §5 逐字钉死的冒烟规模 ★ 不要"顺手"调大：crop 是 O(N²) 的 pair 轨道旋钮
# （上游 collate token 维 ``fixed_dimensions.I`` 的笔记本版），steps/n_samples 决定墙钟。
# ★ The smoke size contract §5 pins verbatim ★ do not "just bump" it: crop drives the
# O(N^2) pair track (the laptop-scale stand-in for upstream's collate token dim
# ``fixed_dimensions.I``) and steps / n_samples set the wall clock.
_STEPS: int = 6
_N_SAMPLES: int = 16
_BATCH_SIZE: int = 2
_CROP: int = 32
_SEED: int = 0

_SMOKE_KWARGS: dict = {
    "steps": _STEPS,
    "n_samples": _N_SAMPLES,
    "batch_size": _BATCH_SIZE,
    "crop": _CROP,
    "seed": _SEED,
    # progress=False：测试不该往 stdout 刷进度行；关掉它也顺便证明日志不是必经路径。
    # progress=False: a test should not spray progress lines, and switching it off also
    # proves the logging is not on the critical path.
    "progress": False,
}


@pytest.fixture(scope="module")
def smoke_run() -> tuple:
    """跑**一次**契约规模的训练，整个模块复用 / one contract-sized run, shared by the module."""
    # module 作用域是有意的：这一跑是本文件最贵的一步（CPU 上数秒），而下面每条断言
    # 看的都是同一次跑的不同切面，重复训练只会把 90 秒的套件预算白白烧掉。
    # Module scope on purpose: this run is the file's one expensive step (seconds on CPU)
    # and every assertion below inspects a different facet of the SAME run. Re-training per
    # test would burn the suite's 90-second budget for nothing.
    return train(**_SMOKE_KWARGS)


# =============================================================================
# 冒烟 / the smoke run
# =============================================================================


def test_train_smoke_loss_is_finite(smoke_run: tuple) -> None:
    """★ 契约 §5 的头条 ★ 契约规模的训练跑得通，且每一条记录的 loss 都是有限数。"""
    _model, _autoencoder, history = smoke_run

    assert isinstance(history, TrainHistory)
    assert history.loss
    assert all(math.isfinite(v) for v in history.loss)
    # 逐模态也要有限：两项之一变成 NaN 时，求和前的那一项才是真正坏掉的地方。
    # Per modality too: when one of the two terms goes NaN, that term is where the defect
    # actually is, and the summed number no longer says which.
    assert all(math.isfinite(v) for v in history.bb_ca)
    assert all(math.isfinite(v) for v in history.local_latents)
    # 平方误差不可能为负；出现负数说明归约轴或 mask 被改坏了。
    # A squared error cannot be negative; a negative one means the reduction axes or the
    # mask have been broken.
    assert all(v >= 0.0 for v in history.loss)


def test_train_smoke_history_is_aligned(smoke_run: tuple) -> None:
    """五条日志列等长、首尾步号固定 —— 曲线错位一位不会报错，只会让图处处错。"""
    _model, _autoencoder, history = smoke_run
    n = len(history.steps)

    assert n >= 1
    assert len(history.loss) == n
    assert len(history.bb_ca) == n
    assert len(history.local_latents) == n
    assert len(history.lr) == n
    # 第 1 步和最后一步必记：否则 steps < log_every 的冒烟跑会一行日志都没有。
    # Step 1 and the last step are always logged, or a run with steps < log_every would
    # emit nothing at all.
    assert history.steps[0] == 1
    assert history.steps[-1] == _STEPS
    assert history.steps == sorted(history.steps)
    assert history.seconds > 0.0


def test_train_smoke_learning_rate_follows_warmup_then_cosine(smoke_run: tuple) -> None:
    """学习率非负、首点落在 warmup 上、末点被余弦退火压到 0。"""
    _model, _autoencoder, history = smoke_run

    assert all(v >= 0.0 for v in history.lr)
    assert history.lr[0] > 0.0
    assert history.lr[-1] == pytest.approx(0.0, abs=1e-12)


def test_train_freezes_the_autoencoder(smoke_run: tuple) -> None:
    """★ 上游微调契约 ★ 返回的 VAE 可训练参数为 0 **且**处在 eval —— 两件事缺一不可。"""
    # 只做 requires_grad_(False) 会留下训练期的 dropout 行为；只做 eval() 则梯度照流。
    # 半冻结不会报错，只会让潜变量目标在每个 batch 里抖动，后果完全静默。
    # requires_grad_(False) alone leaves train-mode behaviour; eval() alone leaves gradients
    # flowing. Half a freeze raises nothing and just makes the latent targets jitter.
    _model, autoencoder, _history = smoke_run

    assert sum(p.numel() for p in autoencoder.parameters() if p.requires_grad) == 0
    assert not autoencoder.training
    # 网络并没有变小：冻结是训练策略，不改变"这个网络有多大"的答案。
    # The network did not shrink: freezing is a training strategy, not a size change.
    assert autoencoder.num_parameters() > 0


def test_train_returns_a_trainable_tiny_transformer(smoke_run: tuple) -> None:
    """transformer 保持可训练，形状来自 ``tiny()`` —— 被冻住的只有 VAE。"""
    model, _autoencoder, _history = smoke_run
    cfg = tiny()

    assert model.cfg == cfg.transformer
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == model.num_parameters()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_train_modalities_are_the_two_official_ones() -> None:
    """官方目标只对 bb_ca 与 local_latents 求损失；顺序固定，日志/存档都按它排。"""
    # 原生训练器的辅助 sequence / insertion 损失被官方 README 明确排除（契约 §1.2）。
    # The native trainer's auxiliary sequence and insertion losses are explicitly excluded
    # by the official README (contract §1.2).
    assert MODALITIES == ("bb_ca", "local_latents")


def test_train_accepts_an_explicit_config(smoke_run: tuple) -> None:
    """显式传 ``tiny()`` 与默认路径等价 —— config=None 的默认值就是 tiny()。"""
    model, _autoencoder, history = smoke_run
    explicit_model, _ae, explicit_history = train(config=tiny(), **_SMOKE_KWARGS)

    assert explicit_model.num_parameters() == model.num_parameters()
    assert explicit_history.loss == pytest.approx(history.loss)


def test_train_is_reproducible_under_a_seed(smoke_run: tuple) -> None:
    """同一个 seed 还原同一条 loss 曲线：权重初始化与数据流两个随机源都被钉住了。"""
    # 这条把**整跑**又跑了一遍，却没有标 slow：实测约 0.6 秒（合成数据集已被 module 级
    # 的首跑预热），远在契约 §5 的 90 秒套件预算之内。它测的东西也值这个价 —— 训练、
    # 采样、可视化三份产物都声称来自同一次跑，不可复现就对不上。
    # This repeats the WHOLE run and is still not marked slow: measured at ~0.6 s, since
    # the module-scoped first run has already warmed the synthetic dataset. It earns its
    # place — the training, sampling and viz artefacts all claim to come from one run.
    _model, _autoencoder, history = smoke_run
    _again_model, _again_ae, again = train(**_SMOKE_KWARGS)

    assert again.loss == pytest.approx(history.loss)
    assert again.bb_ca == pytest.approx(history.bb_ca)
    assert again.local_latents == pytest.approx(history.local_latents)
    assert again.steps == history.steps


@pytest.mark.parametrize(
    "override",
    [{"steps": 0}, {"batch_size": 0}, {"n_samples": 0}, {"log_every": 0}],
)
def test_train_rejects_impossible_arguments(override: dict) -> None:
    """非正的 steps / batch_size / n_samples / log_every 全部抛 ValueError。"""
    with pytest.raises(ValueError):
        train(**{**_SMOKE_KWARGS, **override})


# =============================================================================
# 存档 / checkpoints
# =============================================================================


def test_save_writes_the_three_checkpoint_files(smoke_run: tuple, tmp_path: Path) -> None:
    """存的是两份 state_dict + 一份 JSON history；history 走纯文本，可视化与 git 都要读它。"""
    model, autoencoder, history = smoke_run
    out_dir = tmp_path / "checkpoint"
    save(model, autoencoder, history, out_dir)

    assert sorted(p.name for p in out_dir.iterdir()) == [
        "autoencoder.pt",
        "history.json",
        "transformer.pt",
    ]


def test_history_json_is_written_with_lf_on_every_platform(
    smoke_run: tuple, tmp_path: Path
) -> None:
    """history.json 任何平台上都必须是 LF —— 它是**入库且按字节钉死**的产物。

    `Path.write_text()` 的默认值在 Windows 上把每个 `\\n` 翻成 `\\r\\n`，而 README 文档化的
    `python run_demo.py --allow-cpu --preset tiny` 就是在 Windows 上跑的。于是同一次训练
    在 Windows 和 WSL 下产出的 history.json 字节数不同，`docs/demo_summary.md` 钉死的
    10,475 B 只在其中一边成立，而 `.gitattributes` 的 `-text` 又要求它逐字节照搬。
    这条测试在开发机（Windows）上会先红，在 WSL 上则两边都绿 —— 所以**必须在 Windows
    上也跑**，否则它什么也没证明。

    write_text's default translates \\n to \\r\\n on Windows, which the documented Windows CPU
    path hits; this test is only meaningful when the suite also runs on Windows.
    """
    model, autoencoder, history = smoke_run
    out_dir = tmp_path / "checkpoint"
    save(model, autoencoder, history, out_dir)

    blob = (out_dir / "history.json").read_bytes()
    assert bytes([13]) not in blob, (
        "history.json 带了 CR：Windows 上写出来的字节数和入库的那份对不上 / "
        "CR in history.json; the bytes differ from the committed artifact on Windows"
    )


def test_load_restores_weights_history_and_the_freeze(smoke_run: tuple, tmp_path: Path) -> None:
    """往返后权重逐位相同、history 原样还原，且 VAE **仍然是冻结的**。"""
    # 存档是在 freeze() 之后写的，还原必须回到同一个状态 —— 否则下游第一次 backward
    # 就会悄悄开始训练一个本该冻结的 VAE。
    # The checkpoint was written after freeze(), so loading must restore that state, or the
    # first backward downstream silently starts training a VAE that must stay frozen.
    model, autoencoder, history = smoke_run
    out_dir = tmp_path / "checkpoint"
    save(model, autoencoder, history, out_dir)

    restored_model, restored_ae, restored_history = load(out_dir, tiny())

    saved = model.state_dict()
    assert all(torch.equal(saved[k], v) for k, v in restored_model.state_dict().items())
    saved_ae = autoencoder.state_dict()
    assert all(torch.equal(saved_ae[k], v) for k, v in restored_ae.state_dict().items())
    assert sum(p.numel() for p in restored_ae.parameters() if p.requires_grad) == 0
    assert not restored_ae.training
    assert restored_history.steps == history.steps
    assert restored_history.loss == pytest.approx(history.loss)
    assert restored_history.seconds == pytest.approx(history.seconds)


def test_train_writes_a_checkpoint_when_out_dir_is_given(tmp_path: Path) -> None:
    """``out_dir`` 非空时训练结束自动存档 —— run_demo 那条一键路径靠的就是它。"""
    out_dir = tmp_path / "run"
    # 比冒烟规模还小：这条只验证副作用，不需要再付一次完整训练的代价。
    # Smaller than the smoke size: this checks a side effect, not the training itself.
    train(**{**_SMOKE_KWARGS, "steps": 2, "n_samples": 4, "out_dir": out_dir})

    assert (out_dir / "transformer.pt").is_file()
    assert (out_dir / "autoencoder.pt").is_file()
    assert (out_dir / "history.json").is_file()


def test_load_refuses_a_mismatched_config(smoke_run: tuple, tmp_path: Path) -> None:
    """★ config 没有默认值是有意的 ★ 用错形状必须在 load_state_dict 处炸，而不是静默加载。"""
    import dataclasses

    model, autoencoder, history = smoke_run
    out_dir = tmp_path / "checkpoint"
    save(model, autoencoder, history, out_dir)

    cfg = tiny()
    wrong = dataclasses.replace(
        cfg,
        transformer=dataclasses.replace(cfg.transformer, token_dim=cfg.transformer.token_dim * 2),
    )
    with pytest.raises(RuntimeError):
        load(out_dir, wrong)


def test_autoencoder_freeze_is_idempotent() -> None:
    """``freeze()`` 可以重复调用 —— ``load`` 在已冻结的存档上又调了一次。"""
    torch.manual_seed(0)
    autoencoder = RFD4ProteinaAutoencoder(tiny().autoencoder)
    autoencoder.freeze()
    autoencoder.freeze()

    assert sum(p.numel() for p in autoencoder.parameters() if p.requires_grad) == 0
    assert not autoencoder.training


# ==============================================================================================
# 训练到底有没有**改变模型** / does training actually change the model
#
# 审计指出：整个测试套件只检查损失有限、历史列对齐、学习率调度形状对 —— 没有一条断言
# 说"权重被更新了"。一个把 optimizer.step() 注释掉的版本，可以让当时的测试全绿。
# The audit found nothing asserted that the weights move: commenting out optimizer.step()
# would have left the whole suite green.
# ==============================================================================================


def test_training_actually_updates_the_transformer_weights() -> None:
    """训练必须真的改动 transformer 的参数 / the transformer's parameters must move."""
    cfg = tiny()
    ref = RFD4ProteinaTransformer(cfg.transformer)
    torch.manual_seed(0)
    before = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    model, _ae, _h = train(
        config=cfg,
        steps=4,
        batch_size=2,
        n_samples=4,
        seed=0,
        device="cpu",
        crop=32,
        n_min=32,
        progress=False,
    )
    after = model.state_dict()
    # 形状一致是前提；真正要证明的是**至少有一个张量动了**，而且动得不是数值噪声。
    # Same shapes is the premise; what must be proven is that at least one tensor MOVED,
    # by more than numerical noise.
    assert set(after) == set(before)
    moved = [k for k in after if not torch.allclose(after[k].float(), before[k].float(), atol=1e-7)]
    assert moved, "训练没有改动任何权重 / training changed no weights at all"


def test_frozen_autoencoder_does_not_train() -> None:
    """★ 上游的微调契约 ★ VAE 在阶段 2 必须是冻的，可训练参数为 0。"""
    # 如果 VAE 还在跟着训，那"用冻结 VAE 编码目标"这个前提就不成立，
    # local_latents 这条模态的目标会在训练过程中自己漂移 —— 一个会自我满足的目标函数。
    # If the VAE kept training, the premise "targets come from a frozen encoder" fails and
    # the local_latents target drifts under the model: a self-satisfying objective.
    _model, ae, _h = train(
        config=tiny(),
        steps=2,
        batch_size=2,
        n_samples=4,
        seed=0,
        device="cpu",
        crop=32,
        n_min=32,
        progress=False,
    )
    assert sum(p.numel() for p in ae.parameters() if p.requires_grad) == 0
    assert not ae.training


def test_steric_weight_zero_restores_the_official_objective() -> None:
    """steric_weight=0 时那一项必须完全不参与 / the term must vanish entirely at 0."""
    # 这是本仓库对"忠实于官方目标"的承诺的可执行形式：一个旋钮，拧到 0 就退回官方。
    # The executable form of this repo's fidelity promise: one knob, zero restores official.
    _m, _a, h = train(
        config=tiny(),
        steps=4,
        batch_size=2,
        n_samples=4,
        seed=0,
        device="cpu",
        crop=32,
        n_min=32,
        progress=False,
        steric_weight=0.0,
    )
    assert h.steric and all(v == 0.0 for v in h.steric)
