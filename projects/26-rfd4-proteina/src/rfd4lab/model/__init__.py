# -*- coding: utf-8 -*-
"""
rfd4lab.model —— RFD4-Proteina 参考实现 / reference reimplementation
===================================================================

子模块在被使用时按需导入（torch 是重依赖，工具箱层不应该被它拖慢）。
Submodules are imported on demand: torch is heavy and the toolbox layer must not
pay for it.
"""

from __future__ import annotations

__all__ = [
    "attention",
    "autoencoder",
    "config",
    "geometry",
    "io_struct",
    "lora",
    "losses",
    "sampler",
    "scheduler",
    "synthetic",
    "train",
    "transformer",
]
