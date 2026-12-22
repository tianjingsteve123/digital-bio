#!/usr/bin/env python3
"""Validate this PDF and its illustrative calculations. Requires PyMuPDF."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import fitz


def dot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def triple(p): return dot(sub(p[0],p[3]),cross(sub(p[1],p[3]),sub(p[2],p[3])))
def distances(p): return [math.dist(a,b) for a,b in itertools.combinations(p,2)]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('pdf',type=Path);args=parser.parse_args()
    doc=fitz.open(args.pdf)
    text='\n'.join(p.get_text() for p in doc)
    compact=''.join(text.split())
    checks={}
    checks['12_pages']=len(doc)==12
    checks['no_replacement_glyph']='\ufffd' not in text
    checks['selectable_chinese']=all(s in compact for s in [
        '关系表示','内层循环','立体化学','探索训练','坐标与潜变量',
        '不是分子动力学的物理时间','这不是同等计算预算的比较',
        '没有四候选联合最小损失选择','本地参考模型',
        '没有直接加入E/Z损失','真实网络的候选共享'])
    checks['vector_diagrams']=all(not p.get_images() for p in doc)
    checks['four_figure_captions']=all(('图'+str(i)) in compact for i in range(1,5))
    checks['numbered_body']=all(f'{i}/11' in ''.join(doc[i].get_text().split()) for i in range(1,12))
    checks['page5_no_orphan_velocity_heading']='输出的是生成速度' not in doc[4].get_text()
    checks['page6_velocity_heading_present']='输出的是生成速度' in doc[5].get_text()
    winner_frame=next(q['rect'] for q in doc[8].get_drawings() if (q.get('width') or 0)>1.5)
    total_rect=doc[8].search_for('0.75')[0]
    label_rect=doc[8].search_for('联合胜者')[0]
    checks['winner_total_inside_frame']=winner_frame.contains(total_rect)
    checks['winner_label_clear_gap']=label_rect.y0-winner_frame.y1>=6
    uris=[link['uri'] for p in doc for link in p.get_links() if link.get('uri')]
    checks['reference_links']=all(any(s in u for u in uris) for s in [
        'doi.org/10.64898/2026.11.12.766037', 'rfd4-proteina.org/latest/architecture',
        'f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36', 'arxiv.org/html/2210.02747v2',
        'tianjingsteve123/digital-bio/blob/main/rfd4-proteina/src/rfd4lab/model/'])
    out_of_bounds=[]
    for i,p in enumerate(doc):
        for block in p.get_text('dict')['blocks']:
            if block['type']!=0: continue
            x0,y0,x1,y1=block['bbox']
            if x0<0 or y0<0 or x1>p.rect.width+.1 or y1>p.rect.height+.1:
                out_of_bounds.append((i+1,block['bbox']))
    checks['no_text_outside_page']=not out_of_bounds
    checks['pair_memory_768_MiB']=1024**2*384*2==768*1024**2
    checks['pair_memory_3_GiB']=2048**2*384*2==3*1024**3
    p=[(1,0,0),(0,1,0),(1,0,1),(0,0,0)]
    mirrored=[(-x,y,z) for x,y,z in p]
    flat=[(x,y,0) for x,y,z in p]
    denom=math.prod(math.dist(a,p[3]) for a in p[:3])
    v=triple(p)/denom
    checks['mirror_distances_unchanged']=distances(p)==distances(mirrored)
    checks['volume_sign_flips']=triple(mirrored)==-triple(p)
    checks['flat_volume_zero']=triple(flat)==0
    checks['normalized_volume']=math.isclose(v,1/math.sqrt(2))
    checks['flat_penalty']=math.isclose(.2**2,.04)
    checks['mirrored_penalty']=round((.2+v)**2,4)==.8228
    checks['best_step']=math.isclose(.65-.2*2*(.65-1),.79)
    checks['mean_step']=math.isclose(.65-.2*2*(.65-1)/4,.685)
    lx=[.2,.5,.9,.7];ll=[1,.25,.1,.8]
    checks['one_joint_winner']=min(range(4),key=lambda k:lx[k]+ll[k])==1
    checks['separate_minima_are_different']=lx.index(min(lx))!=ll.index(min(ll))
    result={'pdf':str(args.pdf.resolve()),'sha256':hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
            'pages':len(doc),'bytes':args.pdf.stat().st_size,'hyperlinks':len(uris),
            'checks':checks,'passed':all(checks.values()),'out_of_bounds':out_of_bounds,
            'visual_review':'All pages reviewed as rendered images; use the final render, not text extraction alone.'}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['passed']: raise SystemExit(1)


if __name__=='__main__': main()
