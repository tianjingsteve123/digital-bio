#!/usr/bin/env python3
"""Check the published booklet, its references and its teaching examples."""
import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import fitz

SOURCE = Path(__file__).resolve().parent.parent / 'model-explained.md'
FIGURE_PAGES = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)  # cover is PDF index 0


def triple(points):
    a, b, c = (tuple(x - y for x, y in zip(p, points[3])) for p in points[:3])
    cross = (b[1]*c[2] - b[2]*c[1], b[2]*c[0] - b[0]*c[2], b[0]*c[1] - b[1]*c[0])
    return sum(x*y for x, y in zip(a, cross))


def distances(points):
    return [math.dist(a, b) for a, b in itertools.combinations(points, 2)]


def math_checks(text):
    p = [(1, 0, 0), (0, 1, 0), (1, 0, 1), (0, 0, 0)]
    mirrored = [(-x, y, z) for x, y, z in p]
    flat = [(x, y, 0) for x, y, z in p]
    v = triple(p) / math.prod(math.dist(a, p[3]) for a in p[:3])
    sizes = (1024, 2048)
    depths = (15, 16, 13, 11, 10, 5)
    passes = sum(i*n for i, n in enumerate(depths, start=1))
    intervals = 50 + 2*10
    lx = [.2, .5, .9, .7]
    ll = [1, .25, .1, .8]
    totals = [x+y for x, y in zip(lx, ll)]
    dot = sum(x*y for x, y in zip((.8, -.3, .5), (.6, .4, -.6)))
    return {
        'attention_bias': math.isclose(1 / (1 + math.exp(math.log(3))), .25)
                          and '25%' in text[2] and '75%' in text[2],
        'dot_product': math.isclose(dot, .06) and '0.06' in text[3],
        'pair_BF16': [n**2 * 384 * 2 for n in sizes] == [768*2**20, 3*2**30]
                     and '768MiB' in text[4] and '3GiB' in text[4],
        'bias_BF16': sizes[0]**2 * 12 * 2 == 24*2**20 and '24MiB' in text[2],
        'temporary_BF16': sizes[0]**3 * 2 == 2*2**30 and '2GiB' in text[4],
        'scaling': [(sizes[1]/sizes[0])**k for k in (1, 2, 3)] == [2, 4, 8]
                   and all(f'{2*n**3/1e9:.3f}GFLOP' in text[4] for n in sizes),
        'intervals_and_nodes': sum(depths) == intervals == 70
                               and f'模型前向{intervals+1}次' in text[7],
        'trunk_calls': passes == 210 and passes + len(depths) == 216
                       and '210+6=216' in text[7] and '未使用GPU计时' in text[7],
        'mirror_distances_unchanged': distances(p) == distances(mirrored),
        'volume_sign_flips': triple(mirrored) == -triple(p),
        'normalized_volume': math.isclose(v, 1/math.sqrt(2)),
        'flat_penalty': triple(flat) == 0 and math.isclose(.2**2, .04) and '0.0400' in text[9],
        'mirrored_penalty': round((.2 + v)**2, 4) == .8228 and '0.8228' in text[9],
        'best_step': math.isclose(.65 - .2*2*(.65-1), .79) and '0.79' in text[10],
        'mean_step': math.isclose(.65 - .2*2*(.65-1)/4, .685) and '0.685' in text[10],
        'joint_minimum': totals.index(min(totals)) == 1 and min(totals) == .75
                         and '0.75' in text[11],
        'separate_minima': math.isclose(min(lx) + min(ll), .3) and min(totals) > .3
                           and '0.30' in text[11],
    }


def validate(pdf, doc):
    text = [''.join(page.get_text().split()) for page in doc]
    links = [link for page in doc for link in page.get_links()]
    uris = {link['uri'] for link in links if 'uri' in link}
    refs = set(re.findall(r'^\[.*?\]: (https://\S+)$', SOURCE.read_text(encoding='utf8'), re.M))
    fonts = {f[0] for page in doc for f in page.get_fonts()}
    internal = [link.get('page') for link in doc[0].get_links() if 'uri' not in link]
    outside = []
    for page in doc:
        for block in page.get_text('blocks'):
            if not page.rect.contains(fitz.Rect(block[:4])):
                outside.append((page.number + 1, block[:4]))
    checks = {
        '15_pages': len(doc) == 15,
        'selectable_chinese': all(s in ''.join(text) for s in (
            '关系与张量', '循环与计算量', '几何与手性', '损失与梯度', '源码与证据',
            '分配', '雅可比矩阵', '读到detach时', '参考资料与版本')),
        'no_replacement_glyphs': not any('\ufffd' in s for s in text),
        'fonts_embedded': bool(fonts) and all(doc.extract_font(ref)[-1] for ref in fonts),
        'numbered_body': all(s.endswith(f'{i}/14') for i, s in enumerate(text[1:], 1)),
        'cover_destinations': internal == [2, 5, 8, 10, 13],
        'chapter_bookmarks': [p for level, _, p in doc.get_toc() if level == 1] == list(range(2, 16)),
        'no_text_outside_page': not outside,
        'eleven_captions': all(p < len(doc) and re.search(rf'图{i}(?!\d)', text[p])
                               for i, p in enumerate(FIGURE_PAGES, 1)),
        'vector_figures': all(not p.get_images() for p in doc)
                          and all(i < len(doc) and len(doc[i].get_drawings()) > 5 for i in FIGURE_PAGES),
        'all_manuscript_references': bool(refs) and refs <= uris,
        'public_destinations': all(link.get('uri', '').startswith('https://')
                                   or 0 <= link.get('page', -1) < len(doc) for link in links),
        'source_line_links': sum(bool(re.search(r'/blob/[0-9a-f]{40}/.*#L\d+-L\d+$', u))
                                 for u in uris) >= 17,
    }
    if len(doc) == 15:
        checks.update(math_checks(text))
    return {
        'pdf': pdf.name,
        'sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(),
        'pages': len(doc), 'bytes': pdf.stat().st_size,
        'link_annotations': len(links), 'unique_urls': len(uris),
        'embedded_font_count': len(fonts), 'out_of_bounds': outside,
        'checks': checks, 'passed': all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    args = parser.parse_args()
    with fitz.open(args.pdf) as doc:
        result = validate(args.pdf, doc)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
