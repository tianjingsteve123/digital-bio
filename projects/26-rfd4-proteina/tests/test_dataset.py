"""
tests.test_dataset — 微调数据集脚手架 / the fine-tuning dataset scaffold
====================================================================================

契约 §5 要求断言：``example_id`` 的唯一性与 ``/`` → ``__`` 替换；``path`` 列**保留
``.cif`` 后缀**（加载器逐字拼 ``base_path/path``，不补后缀）；``is_repo_configs_dir``
拒绝随便一个目录；渲染出来的三份 YAML 都能解析。

Contract §5: ``example_id`` uniqueness and the ``/`` -> ``__`` substitution; the ``.cif``
suffix surviving on ``path`` (the loader concatenates verbatim); ``is_repo_configs_dir``
rejecting an arbitrary directory; and all three rendered YAMLs parsing.

★ pandas 不在目标解释器里 ★ 所以本文件额外证明一件事：``import rfd4lab.dataset``
**不会**把 pandas 拉进来 —— 那是契约里的硬性要求，不是风格偏好。
★ pandas is absent from the target interpreter ★ so this file also proves that importing
the module does not pull pandas in, which the contract requires outright.
"""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from rfd4lab import dataset as dataset_mod
from rfd4lab.constants import COLLATE_TOKEN_DIM
from rfd4lab.dataset import (
    STRUCTURE_PATTERNS,
    build_index_rows,
    collect_structures,
    is_repo_configs_dir,
    render_configs,
    scaffold,
    write_parquet,
)

#: tests/ 的兄弟目录 src/ —— 子进程里要自己放进 sys.path / src/ for the subprocess check.
_SRC = Path(__file__).resolve().parents[1] / "src"


def _touch(path: Path) -> Path:
    """建一个空文件连同父目录 / create an empty file and its parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data_\n", encoding="utf-8")
    return path


def _repo_configs(root: Path) -> Path:
    """造一个带标记文件的假 configs/ 目录 / a fake repo configs/ carrying a marker file."""
    cfg = root / "configs"
    _touch(cfg / "training_proteina.yaml")
    return cfg


# ==============================================================================================
# 1. configs/ 目录识别 / recognising the repo's configs/
# ==============================================================================================


def test_is_repo_configs_dir_rejects_an_arbitrary_directory(tmp_path: Path) -> None:
    """写进随便一个 configs/，Hydra 永远找不到，而且**不报错** / silent until rfd4-train."""
    assert is_repo_configs_dir(tmp_path) is False
    _touch(tmp_path / "some_other.yaml")
    assert is_repo_configs_dir(tmp_path) is False


@pytest.mark.parametrize("marker", ["training_proteina.yaml", "datasets/train/backend_pandas.yaml"])
def test_is_repo_configs_dir_accepts_either_marker(tmp_path: Path, marker: str) -> None:
    """任意一个标记文件在就算数 / either marker is enough to identify the repo configs/."""
    _touch(tmp_path / marker)
    assert is_repo_configs_dir(tmp_path) is True


# ==============================================================================================
# 2. 收集结构文件 / collecting structures
# ==============================================================================================


def test_collect_structures_is_recursive_sorted_and_cif_only(tmp_path: Path) -> None:
    """只收 *.cif / *.cif.zst；PDB 是一条必然失败的索引行，所以不收 / CIF only, recursively."""
    assert STRUCTURE_PATTERNS == ("*.cif", "*.cif.zst")
    _touch(tmp_path / "b.cif")
    _touch(tmp_path / "sub" / "a.cif")
    _touch(tmp_path / "c.cif.zst")
    _touch(tmp_path / "d.pdb")
    _touch(tmp_path / "notes.txt")

    found = collect_structures(tmp_path)
    # .pdb 和 .txt 必须落在外面：加载器不转换格式，一条 .pdb 记录就是一次必然的失败。
    # .pdb and .txt must stay out: the loader converts nothing, so a .pdb row is a
    # guaranteed failure rather than an unsupported-yet feature.
    assert {p.name for p in found} == {"a.cif", "b.cif", "c.cif.zst"}
    # 去重 + 排序保证索引顺序可复现 / dedupe and sort keep the index reproducible.
    assert found == sorted(set(found))


def test_collect_structures_on_an_empty_tree(tmp_path: Path) -> None:
    """空目录返回空列表，不抛异常 / an empty tree yields an empty list, never an error."""
    assert collect_structures(tmp_path) == []


# ==============================================================================================
# 3. 索引行 / index rows —— 两列，两个坑
# ==============================================================================================


def test_index_rows_keep_the_cif_suffix_and_flatten_subdirs(tmp_path: Path) -> None:
    """★ path 必须带 .cif 后缀 ★ 加载器逐字拼 base_path/path，不会自动补后缀."""
    _touch(tmp_path / "a.cif")
    _touch(tmp_path / "sub" / "deep" / "b.cif")
    _touch(tmp_path / "z.cif.zst")

    rows, dupes = build_index_rows(tmp_path, collect_structures(tmp_path))

    assert dupes == 0
    by_id = {r["example_id"]: r["path"] for r in rows}
    assert by_id["a"] == "a.cif"
    # 子目录用 "/" -> "__" 压平，所以不同目录下的同名文件不会撞 id。
    # Subdirectories flatten with "/" -> "__", so same-named files cannot collide.
    assert by_id["sub__deep__b"] == "sub/deep/b.cif"
    assert by_id["z"] == "z.cif.zst"
    # 路径列一律 posix：Windows 的反斜杠会写出一条 Linux 加载器读不了的记录。
    # The path column is posix: Windows backslashes make a row no Linux loader resolves.
    assert all("\\" not in r["path"] for r in rows)
    assert all(set(r) == {"example_id", "path"} for r in rows)


def test_index_rows_skip_duplicate_ids(tmp_path: Path) -> None:
    """★ PandasDataset 用 verify_integrity=True ★ 重复 id 会在训练开始前就抛异常."""
    _touch(tmp_path / "x.cif")
    _touch(tmp_path / "x.cif.zst")  # 剥掉后缀后同为 "x" / both reduce to "x"

    rows, dupes = build_index_rows(tmp_path, collect_structures(tmp_path))

    assert dupes == 1
    assert len(rows) == 1
    assert rows[0] == {"example_id": "x", "path": "x.cif"}


def test_index_ids_are_unique_across_a_mixed_tree(tmp_path: Path) -> None:
    """唯一性是这张表唯一的硬约束 / uniqueness is the one hard constraint on this table."""
    for rel in ("a.cif", "d1/a.cif", "d1/d2/a.cif", "d1_a.cif"):
        _touch(tmp_path / rel)
    rows, _ = build_index_rows(tmp_path, collect_structures(tmp_path))
    ids = [r["example_id"] for r in rows]
    assert len(ids) == len(set(ids)) == len(rows)


# ==============================================================================================
# 4. 三份 YAML / the three rendered configs
# ==============================================================================================


def test_render_configs_emits_three_files_at_the_expected_paths() -> None:
    """路径就是 Hydra 的 config group 键，错一个字 Hydra 就找不到 / the paths are the keys."""
    rendered = render_configs("mydata", "idx.parquet", "cifs")
    assert set(rendered) == {
        "datasets/sources/mydata.yaml",
        "datasets/train/mydata.yaml",
        "experiment/tutorial/finetune_mydata.yaml",
    }


def test_every_rendered_config_parses() -> None:
    """三份都要能 safe_load —— 这些文件是给 Hydra 读的，解析失败等于白搭 / all must parse."""
    rendered = render_configs("mydata", "idx.parquet", "cifs")
    for rel, text in rendered.items():
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict) and parsed, rel


def test_source_config_points_at_the_index_and_base_path() -> None:
    """路径一律 as_posix：这些配置最终给 Linux/WSL 上的 Hydra 读 / forward slashes everywhere."""
    text = render_configs("mydata", r"C:\out\mydata\mydata_systems.parquet", r"C:\src\cifs")[
        "datasets/sources/mydata.yaml"
    ]
    parsed = yaml.safe_load(text)
    assert parsed["name"] == "mydata_train"
    assert parsed["data"] == "C:/out/mydata/mydata_systems.parquet"
    assert parsed["loader"]["base_path"] == "C:/src/cifs"
    assert "\\" not in text


# 这条测试当初是以 xfail 记录下来的一个真实缺口：render_configs 把 data /
# loader.base_path 裸写成 YAML plain scalar，含 ': ' 的路径解析报错，含 ' #' 的路径
# 被当成注释**静默截断**。缺口已经补上（两处都过 spec.yaml_scalar），所以标记撤掉。
# Logged as xfail when found: both paths were bare plain scalars, so ': ' raised and
# ' #' was SILENTLY truncated as a comment. Fixed by routing both through
# spec.yaml_scalar, so the marker is gone and this is now a regular regression test.
@pytest.mark.parametrize("weird", [r"C:\data\a b: c", r"C:\data\a #b"])
def test_render_configs_survives_a_punctuated_source_path(weird: str) -> None:
    """路径里带 ': ' 或 ' #' 时，base_path 应当原样还原 / the path must round-trip verbatim."""
    # 期望值**不能**写成 Path(weird).as_posix()：pathlib 在 Linux 上是 PurePosixPath，
    # 一个 Windows 路径对它来说就是一个文件名，反斜杠会原样留着 —— 于是这条测试在
    # Windows 上绿、在 WSL 上红，而被测的 render_configs 两边输出是一样的。
    # 契约是「一律正斜杠，给 Linux 上的 Hydra 读」，所以直接把契约写死在这里。
    # The expectation must NOT be Path(weird).as_posix(): on Linux pathlib is
    # PurePosixPath, so a Windows path is one filename and its backslashes survive —
    # green on Windows, red under WSL, while render_configs emits the same thing on both.
    # The contract is "always forward slashes, for Hydra on Linux", so pin that literally.
    expected = weird.replace("\\", "/")
    text = render_configs("mydata", "idx.parquet", weird)["datasets/sources/mydata.yaml"]
    assert yaml.safe_load(text)["loader"]["base_path"] == expected


def test_train_config_wires_the_backend_and_the_task_preset() -> None:
    """照搬官方 test_dataset.yaml 的 defaults 结构 / mirrors the official defaults block."""
    parsed = yaml.safe_load(
        render_configs("mydata", "idx.parquet", "cifs", tasks="plinder_tasks")[
            "datasets/train/mydata.yaml"
        ]
    )
    assert "/datasets/train/backend_pandas@dataset" in parsed["defaults"]
    assert "/datasets/sources/mydata@dataset" in parsed["defaults"]
    assert {"/design_tasks/presets@dataset.transform.design_tasks": "plinder_tasks"} in parsed[
        "defaults"
    ]
    assert parsed["probability"] == 1.0


def test_experiment_config_sets_the_collate_token_dim_not_crop_size() -> None:
    """★ 训练显存的头号旋钮 ★ 改的是 fixed_dimensions.I；crop_size 只许出现在注释里."""
    text = render_configs("mydata", "idx.parquet", "cifs", crop=64, batch_size=2, workers=1)[
        "experiment/tutorial/finetune_mydata.yaml"
    ]
    parsed = yaml.safe_load(text)
    loaders = parsed["dataloaders"]
    assert loaders["train"]["dataloader_params"]["collate_fn"]["fixed_dimensions"]["I"] == 64
    assert loaders["batch_size"] == 2 and loaders["num_workers"] == 1
    # crop_size 只能作为注释出现 —— 它是从 I 派生的，单独设没有任何作用。
    # crop_size may appear only in a comment: it derives from I and setting it does nothing.
    live = [ln for ln in text.splitlines() if "crop_size" in ln and not ln.strip().startswith("#")]
    assert live == []
    # 注释里要把那个派生关系写全，用的就是 constants 里的那把键。
    # The comment must spell the derivation out, using the key from constants.
    assert COLLATE_TOKEN_DIM in text


def test_experiment_config_keeps_the_container_free_validation_metrics() -> None:
    """验证集只算 design 类指标：refolding 需要 AF3 容器，笔记本上没有 / design tags only."""
    parsed = yaml.safe_load(
        render_configs("mydata", "idx.parquet", "cifs", epochs=5, steps=7)[
            "experiment/tutorial/finetune_mydata.yaml"
        ]
    )
    val = parsed["datasets"]["val"]["unconditional"]
    assert val["compute_loss"] is False
    assert val["dataset"]["transform"]["metrics_tags"] == ["design"]
    assert parsed["opt"] == {"max_epochs": 5, "steps_per_epoch": 7, "val_every_n_epochs": 1}
    assert parsed["nn"]["use_torch_compile"] is False


# ==============================================================================================
# 5. pandas 的惰性 / pandas stays lazy
# ==============================================================================================


def test_importing_the_module_does_not_import_pandas() -> None:
    """★ 目标解释器里没有 pandas ★ 顶层 import 会把所有纯函数一起拖下水 / lazy or bust."""
    code = (
        "import sys;"
        f"sys.path.insert(0, r'{_SRC}');"
        "import rfd4lab.dataset;"
        "sys.exit(1 if 'pandas' in sys.modules else 0)"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], check=False, timeout=120)
    assert proc.returncode == 0, "rfd4lab.dataset 在导入时拉进了 pandas / pandas imported eagerly"


def test_write_parquet_reports_a_missing_pandas_with_an_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺 pandas 时要给出可执行的下一步，而不是一个裸 ModuleNotFoundError / actionable error."""
    real_import = builtins.__import__

    def _no_pandas(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pandas":
            raise ImportError("blocked by the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pandas)
    # ⚠️ 钉的是「**本项目定义的那个 extra**」，不是裸 `pip install pandas` ⚠️
    # 裸装法绕过 pyproject 里 `data = ["pandas>=2.0", "pyarrow>=15.0"]` 的版本下界，
    # 而且那个 extra 在文档里一次都没出现过 —— 用户根本无从发现它存在。
    # Pin the project's own extra rather than a bare install, which bypasses the declared
    # lower bounds and leaves the extra undiscoverable.
    with pytest.raises(ImportError, match=r'pip install -e "\.\[data\]"'):
        write_parquet([{"example_id": "a", "path": "a.cif"}], tmp_path / "idx.parquet")
    # 失败必须发生在落盘之前，不留半个文件 / it must fail before touching the disk.
    assert not (tmp_path / "idx.parquet").exists()


# ==============================================================================================
# 6. scaffold 端到端 / the scaffold end to end
# ==============================================================================================


@pytest.fixture()
def _ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """一个有 CIF 的源目录 + 一个真 configs/，并把 parquet 写盘换成 no-op / a ready workspace."""
    src = tmp_path / "cifs"
    _touch(src / "a.cif")
    _touch(src / "sub" / "b.cif")
    cfg = _repo_configs(tmp_path)
    # pandas 不在目标解释器里，而 scaffold 的 YAML 分支与 parquet 无关 —— 换掉它，
    # 这样这个测试验的是脚手架本身，不是 pandas 装没装。
    # pandas is absent here and the YAML branch does not depend on it; swapping the writer
    # keeps this test about the scaffold rather than about the environment.
    monkeypatch.setattr(dataset_mod, "write_parquet", lambda rows, path: None)
    return src, cfg


def test_scaffold_writes_three_parsable_configs(_ready: tuple[Path, Path]) -> None:
    """成功路径：返回 0，三份 YAML 落到 configs/ 下并且都能解析 / the happy path."""
    src, cfg = _ready
    assert scaffold(src=src, name="mydata", out=src.parent / "data_path", configs=cfg, crop=64) == 0
    for rel in (
        "datasets/sources/mydata.yaml",
        "datasets/train/mydata.yaml",
        "experiment/tutorial/finetune_mydata.yaml",
    ):
        assert yaml.safe_load((cfg / rel).read_text(encoding="utf-8"))


def test_scaffold_does_not_clobber_without_force(_ready: tuple[Path, Path]) -> None:
    """已存在就跳过，除非显式 force —— 别无声无息吃掉用户改过的配置 / no silent clobber."""
    src, cfg = _ready
    target = cfg / "datasets" / "train" / "mydata.yaml"
    scaffold(src=src, name="mydata", out=src.parent / "dp", configs=cfg)
    target.write_text("# 用户改过 / hand-edited\n", encoding="utf-8")

    scaffold(src=src, name="mydata", out=src.parent / "dp", configs=cfg)
    assert target.read_text(encoding="utf-8") == "# 用户改过 / hand-edited\n"

    scaffold(src=src, name="mydata", out=src.parent / "dp", configs=cfg, force=True)
    assert "backend_pandas" in target.read_text(encoding="utf-8")


def test_scaffold_print_only_writes_nothing(_ready: tuple[Path, Path]) -> None:
    """print_only 只打印 / print_only writes no file at all."""
    src, cfg = _ready
    assert (
        scaffold(src=src, name="mydata", out=src.parent / "dp", configs=cfg, print_only=True) == 0
    )
    assert not (cfg / "datasets" / "train" / "mydata.yaml").exists()


@pytest.mark.parametrize("name", ["my-data", "2data", "my data", ""])
def test_scaffold_rejects_a_name_hydra_cannot_use(_ready: tuple[Path, Path], name: str) -> None:
    """数据集名是 Hydra 的 config group 键，必须是合法标识符 / must be an identifier."""
    src, cfg = _ready
    assert scaffold(src=src, name=name, out=src.parent / "dp", configs=cfg) == 2


def test_scaffold_refuses_a_missing_source(tmp_path: Path) -> None:
    """源目录不存在 → 2，不是异常 / a missing source directory returns 2."""
    assert scaffold(src=tmp_path / "nope", name="mydata", configs=tmp_path) == 2


def test_scaffold_refuses_a_foreign_configs_dir(tmp_path: Path) -> None:
    """不是仓库的 configs/ 就拒绝写：否则 Hydra 永远找不到这些文件 / refuse, don't guess."""
    src = tmp_path / "cifs"
    _touch(src / "a.cif")
    assert (
        scaffold(src=src, name="mydata", out=tmp_path / "dp", configs=tmp_path / "elsewhere") == 2
    )


def test_scaffold_reports_an_empty_source_and_mentions_pdb_conversion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """只有 PDB 时要说清楚「先用 gemmi convert」/ PDB-only input gets the conversion hint."""
    src = tmp_path / "cifs"
    _touch(src / "a.pdb")
    assert (
        scaffold(src=src, name="mydata", out=tmp_path / "dp", configs=_repo_configs(tmp_path)) == 2
    )
    out = capsys.readouterr().out
    assert "gemmi convert" in out
