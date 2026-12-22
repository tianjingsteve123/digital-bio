#!/usr/bin/env python3
"""Build the Chinese RFD4-Proteina booklet from its preserved Markdown source.

Requires: Python 3, mistune>=3, Tectonic (or xelatex), macOS CJK fonts.
Run `python3 build.py`; it emits explained.tex next to this file.
The TeX file can then be compiled with `tectonic explained.tex`.
"""
from pathlib import Path
import re
from urllib.parse import urljoin
import mistune

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "model-explained.md"
BASE = "https://github.com/tianjingsteve123/digital-bio/blob/main/rfd4-proteina/docs/"


def esc(s):
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    s = s.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    table.update({"→": r"$\rightarrow$", "↗": r"$\nearrow$"})
    return "".join(table.get(c, c) for c in s)


def inline(ts):
    out=[]
    for t in ts:
        kind=t["type"]
        if kind=="text": out.append(esc(t["raw"]))
        elif kind=="inline_math": out.append("$"+t["raw"]+"$")
        elif kind=="strong": out.append(r"\textbf{"+inline(t["children"])+"}")
        elif kind=="emphasis": out.append(r"\emph{"+inline(t["children"])+"}")
        elif kind=="codespan":
            val=t["raw"]
            if len(val)>26:
                val = r"\allowbreak{}".join(esc(c) for c in val)
            else: val=esc(val)
            out.append(r"{\small\ttfamily "+val+"}")
        elif kind=="link":
            url=urljoin(BASE,t["attrs"]["url"])
            url=url.replace("%","\\%").replace("#","\\#")
            out.append(r"\href{"+url+"}{"+inline(t["children"])+"}")
        elif kind in ("softbreak","linebreak"): out.append(" ")
        elif kind=="image": out.append(figure(t["attrs"]["url"]))
        else: raise ValueError((kind,t))
    return "".join(out)


def figure(url):
    stem=Path(url).stem
    labels={"pairs":("图 1", "关系的传递与 pair 张量的存储"), "recycling":("图 2", "同一步内循环与跨步求解器"), "chirality":("图 3", "镜像保持距离，却翻转有向体积"), "exploration":("图 4", "四个候选只选一个联合胜者")}
    number,title=labels[stem]
    return r"\begin{figure}[H]\centering\input{figures/"+stem+r".tex}\caption*{\sffamily\small\color{teal}\textbf{"+number+" · "+title+r"}}\end{figure}"+"\n"


def table(t):
    heads=t["children"][0]["children"]
    rows=t["children"][1]["children"]
    n=len(heads)
    if n==2: widths=[r"0.27\linewidth",r"0.67\linewidth"]
    elif len(rows)==9: widths=[r"0.19\linewidth",r"0.28\linewidth",r"0.45\linewidth"]
    else: widths=[r"0.25\linewidth",r"0.30\linewidth",r"0.37\linewidth"]
    spec="@{}"+"".join(r">{\raggedright\arraybackslash}p{"+w+"}" for w in widths)+"@{}"
    head=" & ".join(r"\textbf{"+inline(c["children"])+"}" for c in heads)+r" \\\midrule"+"\n"
    out=r"\begingroup\small\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.25}"+"\n"+r"\begin{longtable}{"+spec+"}\n"+r"\toprule"+"\n"+head+r"\endfirsthead"+"\n"+r"\toprule"+"\n"+head+r"\endhead"+"\n"
    for i,row in enumerate(rows):
        out += " & ".join(inline(c["children"]) for c in row["children"])+r" \\"+"\n"
        if i+1<len(rows): out+=r"\addlinespace[3pt]"+"\n"
    return out+r"\bottomrule\end{longtable}\endgroup"+"\n"


SECTION = {
    "阅读范围与符号":("范围与符号","scope"),
    "关系表示：每个位置与每对位置分别保存什么":("关系表示","pairs"),
    "Recycling：生成状态不动，隐藏特征再处理几轮":("内层循环","recycling"),
    "立体化学：距离相同，朝向仍可能相反":("立体化学","chirality"),
    "探索训练：让一个联合候选贡献当前损失":("探索训练","exploration"),
    "三种计算预算要分别衡量":("计算预算","budget"),
    "对照本仓库代码：哪些已实现，哪些只在本文解释":("实现边界","implementation"),
    "参考资料与版本":("参考资料","references"),
}


def blocks(tokens):
    out=[]
    for t in tokens:
        kind=t["type"]
        if kind=="heading":
            title="".join(x.get("raw","") for x in t["children"])
            lv=t["attrs"]["level"]
            if lv==1: continue
            if lv==2:
                short,label=SECTION[title]
                breaker=r"\vspace{12pt}\Needspace{14\baselineskip}" if label=="references" else r"\clearpage"
                out.append(breaker+r"\section{"+esc(title)+r"}\label{sec:"+label+"}"+"\n"+r"\markright{"+short+"}")
            else: out.append(r"\Needspace{7\baselineskip}\subsection{"+inline(t["children"])+"}")
        elif kind=="paragraph":
            val=inline(t["children"])
            val=val.replace("旋转控制只改变观察视角", "配套交互图的旋转控制只改变观察视角")
            # Web-only controls are replaced by the booklet's cover and reading map.
            if any(s in val for s in ("下载排版版 PDF","GitHub 会把 HTML", "English overview.")): continue
            if not out: continue
            if val.endswith("："):
                val=r"\Needspace{5\baselineskip}"+val+r"\nopagebreak[4]"
            out.append(val+"\n")
        elif kind=="block_math":
            val=t["raw"]
            # Split the two longest display equations without changing their terms.
            if val.startswith("(s^{(r)},z^{(r)})"):
                val = r"""\begin{aligned}
(s^{(r)},z^{(r)})&=\operatorname{Trunk}_\theta\Bigl(s_0+P_s(s^{(r-1)}),\;
z_0+P_z(z^{(r-1)});\;c_r\Bigr),\\[3pt]
&\hspace{6mm}r=1,\ldots,R_t.
\end{aligned}"""
            if val.startswith("D="):
                val=r"\begin{gathered}"+"\n"+val.replace(r",\qquad",r",\\[4pt]",1)+"\n"+r"\end{gathered}"
            out.append("\\[\n"+val+"\n\\]\n")
        elif kind=="table": out.append(table(t))
        elif kind=="list":
            env="enumerate" if t["attrs"].get("ordered") else "itemize"
            items=[]
            for row in t["children"]:
                txt=" ".join(inline(x["children"]) for x in row["children"] if x["type"] in ("block_text","paragraph"))
                items.append(r"\item "+txt)
            out.append(r"\begin{"+env+"}\n"+"\n".join(items)+"\n"+r"\end{"+env+"}")
        elif kind=="block_code":
            if t.get("attrs",{}).get("info")=="mermaid":
                out.append(r"\input{figures/overview.tex}")
        elif kind=="blank_line": pass
        else: raise ValueError((kind,t))
    return "\n".join(out)


def main():
    md=mistune.create_markdown(renderer="ast",plugins=["table","math"])
    tokens=md(SOURCE.read_text())
    # Put implementation audit before the closing budget/reference pages.
    # The preserved Markdown remains unchanged; no claim or formula is removed.
    starts=[i for i,t in enumerate(tokens) if t["type"]=="heading" and t["attrs"]["level"]==2]
    groups=[tokens[starts[i]:starts[i+1] if i+1<len(starts) else len(tokens)] for i in range(len(starts))]
    tokens=tokens[:starts[0]]+sum([groups[i] for i in [0,1,2,3,4,6,5,7]],[])
    body=blocks(tokens)
    pre=(HERE/"preamble.tex").read_text()
    cover=(HERE/"cover.tex").read_text()
    (HERE/"explained.tex").write_text(pre+"\n\\begin{document}\n"+cover+body+"\n\\label{LastPage}\n\\end{document}\n")
    print(HERE/"explained.tex")


if __name__=="__main__": main()
