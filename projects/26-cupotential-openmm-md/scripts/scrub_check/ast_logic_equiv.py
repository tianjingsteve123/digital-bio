"""Prove that two versions of a Python file differ only in comments and in text: docstrings and
the contents of string literals. Everything else (names, numbers, control flow, calls, the number
and position of the string literals themselves) must be identical.

usage: python ast_logic_equiv.py BASELINE_DIR NEW_DIR file1.py [file2.py ...]
exit status 0 when every file is equivalent; 1 otherwise. For each file it also prints how many
string literals changed their text, so that those can be reviewed as prose.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path


class _Blank(ast.NodeTransformer):
    """Replace the text of every string literal by a placeholder and collect the originals."""

    def __init__(self) -> None:
        self.strings: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            self.strings.append(node.value)
            return ast.copy_location(ast.Constant(value="S"), node)
        return node


def _shape(path: Path) -> tuple[str, list[str]]:
    """The syntax tree with string texts blanked (as a dump) and the list of string texts."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    blank = _Blank()
    tree = blank.visit(tree)
    return ast.dump(tree, include_attributes=False), blank.strings


def main() -> int:
    base, new = Path(sys.argv[1]), Path(sys.argv[2])
    worst = 0
    for name in sys.argv[3:]:
        try:
            old_shape, old_strings = _shape(base / name)
            new_shape, new_strings = _shape(new / name)
        except (OSError, SyntaxError) as error:
            print("%-34s ERROR %s" % (name, error))
            worst = 1
            continue
        if old_shape != new_shape:
            print(
                "%-34s LOGIC DIFFERS (syntax tree changed beyond string texts)" % name
            )
            worst = 1
            continue
        changed = sum(1 for a, b in zip(old_strings, new_strings) if a != b)
        print(
            "%-34s logic identical; %d of %d string literals changed their text"
            % (name, changed, len(old_strings))
        )
    return worst


if __name__ == "__main__":
    sys.exit(main())
