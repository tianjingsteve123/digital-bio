"""Regenerate the standalone illustrations with an installed visualize renderer.

Usage:
    python3 export.py --renderer /path/to/visualize/scripts/render.py

The checked-in fragments remain unchanged. The generic renderer supplies its
theme, accessible controls and local state bridge; this export removes unused
network loaders and restricts both documents to embedded resources.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path


TITLES = {
    "pairs": "RFD4-Proteina · 关系表示与显存",
    "recycling": "RFD4-Proteina · 同一步内的循环细化",
    "chirality": "RFD4-Proteina · 手性与有向体积",
    "exploration": "RFD4-Proteina · 探索训练的梯度选择",
}


def offline_csp(*, outer: bool) -> str:
    """Return the resource policy for the wrapper or its sandboxed diagram."""
    frame_source = "'self'" if outer else "'none'"
    return (
        "default-src 'none'; script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; img-src data: blob:; "
        "font-src data:; media-src 'none'; worker-src 'none'; "
        f"connect-src 'none'; frame-src {frame_source}; "
        "object-src 'none'; base-uri 'none'; form-action 'none'"
    )


def replace_csp(document: str, *, outer: bool) -> str:
    """Replace one generated CSP without altering application markup."""
    pattern = r'(<meta http-equiv="Content-Security-Policy" content=")[^"]*(">)'
    document, count = re.subn(
        pattern,
        lambda match: match[1] + html.escape(offline_csp(outer=outer), quote=True) + match[2],
        document,
        count=1,
    )
    if count != 1:
        raise ValueError("Expected one generated Content-Security-Policy meta tag")
    return document


def harden_export(path: Path) -> None:
    """Remove optional CDN loaders and keep every diagram fully offline."""
    document = path.read_text(encoding="utf-8")
    match = re.search(r' data-srcdoc="([\s\S]*?)"></iframe>', document)
    if match is None:
        raise ValueError("Expected the renderer's sandboxed data-srcdoc iframe")
    inner = html.unescape(match[1])
    class FeatureScanner(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if any(name in {"data-tooltip", "data-lucide"} for name, _ in attrs):
                raise ValueError("An added tooltip or icon needs a bundled offline implementation")

    FeatureScanner().feed(inner)

    def keep_required_script(script_match: re.Match[str]) -> str:
        block = script_match[0]
        if "let positioningReady = window.FloatingUIDOM" in block:
            return ""
        if 'id="codex-visualization-lucide"' in block:
            return ""
        if 'getElementById("codex-visualization-lucide")' in block:
            return ""
        return block

    inner = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", keep_required_script, inner)
    inner = replace_csp(inner, outer=False)
    inner = inner.replace('<html lang="en"', '<html lang="zh-CN"')
    inner = inner.replace("position-visibility: anchors-visible", "position-visibility: anchor-visible")
    document = document[: match.start(1)] + html.escape(inner, quote=True) + document[match.end(1) :]
    document = replace_csp(document, outer=True)
    document = document.replace('<html lang="en"', '<html lang="zh-CN"')
    document = document.replace("height:calc(100vh - 2rem)", "height:1px;min-height:1px")
    document = document.replace("</head>", "<style>html[data-rfd4-embedded] > body{padding:0}</style>\n</head>")
    resize_bridge = """<script>
(() => {
  if (window.parent === window) return;
  document.documentElement.dataset.rfd4Embedded = '';
  let lastHeight = -1;
  let scheduled = false;
  const report = () => {
    scheduled = false;
    const height = Math.ceil(document.body.getBoundingClientRect().height);
    if (!Number.isFinite(height) || height < 1 || height > 10000 || height === lastHeight) return;
    lastHeight = height;
    window.parent.postMessage({type: 'rfd4-explainer-size', name: __NAME__, height}, '*');
  };
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(report);
  };
  new ResizeObserver(schedule).observe(document.body);
  window.addEventListener('resize', schedule);
  window.addEventListener('load', schedule);
  schedule();
})();
</script>
""".replace("__NAME__", json.dumps(path.stem))
    document = document.replace("</body>", resize_bridge + "</body>")
    if re.search(r'<script\b[^>]*\bsrc=', inner):
        raise ValueError("The export must not contain externally loaded scripts")
    path.write_text(document, encoding="utf-8")


def main() -> None:
    """Render and harden the four checked-in diagram sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", required=True, type=Path)
    args = parser.parse_args()
    source_dir = Path(__file__).resolve().parent
    for name, title in TITLES.items():
        output = source_dir.parent / f"{name}.html"
        subprocess.run(
            [sys.executable, str(args.renderer), str(source_dir / f"{name}.html"), str(output), "--title", title, "--force"],
            check=True,
        )
        harden_export(output)
        print(f"{name}.html: {output.stat().st_size:,} bytes; embedded resources only")


if __name__ == "__main__":
    main()
