#!/usr/bin/env python3
"""Render TikZ illustrations for the GitHub guide using the booklet's fonts.

Run with no arguments for figures/*.tex, or pass stems such as hinge gradient.
Requires Tectonic, PyMuPDF and Poppler's pdftoppm. No source PNG is read.
"""

import argparse
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import fitz


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "assets" / "explainer"
WIDTH_PX = 1680
PADDING_PT = 5 * 72 / 25.4  # five millimetres on each side


def compile_figures(paths, directory):
    """Use a single TeX run with one isolated figure per page."""
    parts = [
        (HERE / "preamble.tex").read_text(encoding="utf-8"),
        r"\begin{document}\pagestyle{empty}",
    ]
    for path in paths:
        parts.extend([
            r"\begin{center}",
            path.read_text(encoding="utf-8"),
            r"\end{center}\clearpage",
        ])
    parts.append(r"\end{document}")
    source = directory / "illustrations.tex"
    source.write_text("\n".join(parts), encoding="utf-8")
    subprocess.run(["tectonic", "--keep-logs", source.name], cwd=directory, check=True)
    log = source.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
    warnings = [line for line in log.splitlines() if "Missing character:" in line]
    if warnings:
        raise RuntimeError("\n".join(warnings))
    return source.with_suffix(".pdf")


def render_page(pdf, page, name):
    """Compute the crop from vector marks before rasterizing with Poppler."""
    bounds = fitz.Rect()
    for kind, box in page.get_bboxlog():
        if kind != "ignore-text":
            bounds.include_rect(box)
    if bounds.is_empty:
        raise ValueError(f"No visible artwork for {name}")
    bounds += (-PADDING_PT, -PADDING_PT, PADDING_PT, PADDING_PT)
    if not page.rect.contains(bounds):
        raise ValueError(f"Artwork in {name} is too close to the page edge")
    scale = WIDTH_PX / bounds.width
    height = math.ceil(bounds.height * scale)
    output = pdf.parent / name
    subprocess.run([
        "pdftoppm", "-png", "-singlefile", "-f", str(page.number + 1),
        "-r", f"{72 * scale:.6f}",
        "-x", str(math.floor(bounds.x0 * scale)),
        "-y", str(math.floor(bounds.y0 * scale)),
        "-W", str(WIDTH_PX), "-H", str(height), str(pdf), str(output),
    ], check=True)
    print(f"{name}.png  {WIDTH_PX} x {height} px")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="figure stems, e.g. hinge gradient")
    args = parser.parse_args()
    available = {p.stem: p for p in sorted((HERE / "figures").glob("*.tex"))}
    names = list(dict.fromkeys(args.names or available))
    unknown = [name for name in names if name not in available]
    if unknown or not names:
        parser.error("Choose from: " + ", ".join(available))

    with TemporaryDirectory(prefix="rfd4-figures-") as work:
        directory = Path(work)
        pdf = compile_figures([available[name] for name in names], directory)
        with fitz.open(pdf) as document:
            if len(document) != len(names):
                raise RuntimeError("Expected one page per figure. Check figure sizes.")
            for page, name in zip(document, names):
                render_page(pdf, page, name)
        # Only replace the selected assets after the entire batch rendered.
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name in names:
            file = f"{name}.png"
            (OUTPUT / file).write_bytes((directory / file).read_bytes())


if __name__ == "__main__":
    main()
