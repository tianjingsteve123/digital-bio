# -*- coding: utf-8 -*-
"""pytest 引导：把 src/ 放进 sys.path，免去安装步骤 / put src/ on sys.path."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# scripts/ 不是包，但 build_viz 是交付链路的一环（run_demo 调它生成那一页），
# 所以它也必须可测。放进 sys.path 而不是改成包：它是脚本，不是库。
# scripts/ is not a package, but build_viz is part of the delivery chain and must be
# testable. Put it on sys.path rather than packaging it: it is a script, not a library.
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
