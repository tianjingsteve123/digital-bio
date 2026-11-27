# -*- coding: utf-8 -*-
"""
rfd4lab —— RFD4-Proteina 复现工具包 / a reproduction of RFD4-Proteina
====================================================================

两层 / two layers:

  1. **工具箱层 / toolbox**  —— 对官方 Linux CLI (``rfd4-generate`` / ``rfd4-train``)
     与 Diffusers 路径的忠实移植：环境自检、输入规格、命令构造、数据集脚手架。
     纯标准库，Windows / macOS / Linux 都能跑。
     A faithful port of the official Linux CLI drivers. Pure stdlib, runs anywhere.

  2. **模型层 / model**  —— 按公开架构与训练目标重新实现的参考实现：
     双模态 flow matching、pair-bias attention、冻结 VAE、LoRA。
     CPU 上可训练、可采样、可可视化。
     A reference reimplementation of the documented architecture and objective.
     Trains, samples and visualises on CPU.

⚠️ 本包**不加载**官方 435M 权重，参数量也不与上游逐位一致。
   只有 ``docs/reproduction_notes.md`` 里列出的两条恒等式是精确复现的。
⚠️ This package does NOT load the official 435M weights and its parameter count is
   not bit-identical to upstream. Only the two identities in the reproduction notes
   are exact.
"""

from __future__ import annotations

# ★ 导入 console 是有副作用的，而且是故意的 ★
# 它在导入时把 stdout/stderr 切到 UTF-8。本包的输出是中英双语的，而 Windows
# 控制台（包括 Cursor 的集成终端）默认代码页是 cp1252/cp936 —— 第一个中文字符
# 就会抛 UnicodeEncodeError 把程序打断。把它挂在包的导入上，意味着任何
# `import rfd4lab.*` 都自动修好，调用方不需要知道这件事。
# console 只依赖标准库，导入成本可以忽略。
# ★ Importing console has a side effect, deliberately ★ it switches stdout/stderr
# to UTF-8 at import. This package prints bilingual text, and a Windows console
# (Cursor's integrated terminal included) defaults to cp1252/cp936, where the
# first Chinese character raises UnicodeEncodeError and kills the run. Hanging it
# off the package import means any `import rfd4lab.*` is fixed automatically.
# console is stdlib-only, so the cost is nil.
from . import console as console

__version__ = "0.1.0"
__all__ = ["__version__", "console"]
