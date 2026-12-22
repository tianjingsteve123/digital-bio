#!/usr/bin/env python3
"""Build the Chinese RFD4-Proteina booklet from the GitHub guide.

Requires: Python 3, mistune>=3, Tectonic (or xelatex), macOS CJK fonts.
Run `python3 build.py`; it emits explained.tex next to this file.
The TeX file can then be compiled with `tectonic explained.tex`.
"""
from pathlib import Path
import re
from urllib.parse import urljoin
import mistune

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "model-explained.md"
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


# Figure order follows the reading order. The HTML alt texts are longer.
FIGURES = {
    "overview": "从同一个速度预测，分出生成和训练两条路径",
    "attention": "分数相同的两个位置，加入关系偏置后权重不同",
    "pairs": "两行按 k 对齐，逐项相乘，沿 k 求和",
    "scaling": "长度翻倍时，三个计算对象的增长倍数",
    "recycling": "一次求解步中的三轮前向与末轮反向传播",
    "counts": "本地默认调度的区间深度和末节点读数",
    "chirality": "固定点的编号，比较距离与三重积",
    "hinge": "沿同一条损失曲线读取镜像、压平和原构型",
    "gradient": "同一个标量在两种目标下的单步位移",
    "exploration": "先将两种损失相加，再比较四行的合计",
    "branch": "日志读取分离后的值，求和仍保留原始张量",
}


def figure(url):
    stem = Path(url).stem
    number = list(FIGURES).index(stem) + 1
    return (r"\begin{figure}[H]\centering\input{figures/" + stem
            + r".tex}\caption*{\sffamily\small\color{teal}\textbf{图 "
            + str(number) + r"\quad " + FIGURES[stem] + r"}}\end{figure}" + "\n")


def table(t):
    heads=t["children"][0]["children"]
    rows=t["children"][1]["children"]
    n=len(heads)
    if n==2: widths=[r"0.22\linewidth",r"0.72\linewidth"]
    elif len(rows)==9: widths=[r"0.20\linewidth",r"0.25\linewidth",r"0.47\linewidth"]
    else: widths=[r"0.25\linewidth",r"0.30\linewidth",r"0.37\linewidth"]
    spec="@{}"+"".join(r">{\raggedright\arraybackslash}p{"+w+"}" for w in widths)+"@{}"
    head=" & ".join(r"\textbf{"+inline(c["children"])+"}" for c in heads)+r" \\\midrule"+"\n"
    out=r"\begingroup\small\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.25}"+"\n"+r"\begin{longtable}{"+spec+"}\n"+r"\toprule"+"\n"+head+r"\endfirsthead"+"\n"+r"\toprule"+"\n"+head+r"\endhead"+"\n"
    for i,row in enumerate(rows):
        out += " & ".join(inline(c["children"]) for c in row["children"])+r" \\"+"\n"
        if i+1<len(rows): out+=r"\addlinespace[3pt]"+"\n"
    return out+r"\bottomrule\end{longtable}\endgroup"+"\n"


# Each spread has its own running title and a stable PDF destination.
SECTIONS = [
    ("overview", "OVERVIEW", "计算图"),
    ("attention", "ATTENTION", "关系与张量"),
    ("pairs", "TENSOR CONTRACTION", "关系与张量"),
    ("scaling", "COMPUTE / MEMORY", "计算量与存储"),
    ("recycling", "RECYCLING", "内层循环"),
    ("solver", "STATE / TIME", "生成时间"),
    ("counts", "EXECUTION COUNTS", "代码计数"),
    ("chirality", "GEOMETRY", "几何与手性"),
    ("hinge", "SIGNED VOLUME", "几何与手性"),
    ("gradient", "GRADIENTS", "损失与梯度"),
    ("exploration", "JOINT LOSS", "损失与梯度"),
    ("branch", "AUTOGRAD", "梯度路径"),
    ("implementation", "SOURCE MAP", "源码对照"),
    ("budget", "COST / EVIDENCE", "运行比较"),
    ("references", "REFERENCES", "资料与版本"),
]


def blocks(tokens):
    out=[]
    section_no = 0
    for t in tokens:
        kind=t["type"]
        if kind=="heading":
            title="".join(x.get("raw","") for x in t["children"])
            lv=t["attrs"]["level"]
            if lv==1: continue
            if lv==2:
                label,code,group=SECTIONS[section_no]
                section_no += 1
                if label=="references":
                    out.append(r"\vspace{4pt}\subsection{"+esc(title)+r"}\label{sec:references}")
                else:
                    out.append(r"\chapterhead{"+code+"}{"+group+"}{"+esc(title)+r"}\label{sec:"+label+"}")
            else:
                out.append(r"\Needspace{5\baselineskip}\subsection{"+inline(t["children"])+"}")
        elif kind=="paragraph":
            if not section_no:
                continue  # the PDF cover replaces the web-only introduction
            out.append(inline(t["children"])+"\n")
        elif kind=="block_math":
            val=t["raw"]
            # Preserve the manuscript formula, breaking only before its index range.
            if val.startswith("(s^{(r)},z^{(r)})"):
                body, indices = val.split(r"\quad r=", 1)
                first = body.replace("=", "&=", 1).rstrip()
                val = (r"\begin{aligned}" + "\n" + first + r"\\[3pt]" + "\n"
                       + r"&\hspace{6mm}r=" + indices + "\n" + r"\end{aligned}")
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
            raise ValueError("Unhandled code block")
        elif kind=="blank_line": pass
        else: raise ValueError((kind,t))
    if section_no != len(SECTIONS):
        raise ValueError("Review the chapter map after adding or removing sections")
    return "\n".join(out)


def main():
    # Restore protected GitHub math before parsing. Use one manuscript for both editions.
    source = SOURCE.read_text(encoding="utf-8")
    source = re.sub(r"(?ms)^```math\n(.*?)\n```$", lambda m: "$$\n"+m[1]+"\n$$", source)
    source = re.sub(r"\$`([^`]+)`\$", lambda m: "$"+m[1]+"$", source)
    # The print column can fit these two short adjacent equations on one line.
    source = source.replace("b_i=W_b u_i,\n$$\n\n$$\n", r"b_i=W_b u_i,\qquad ")
    parse = mistune.create_markdown(renderer="ast",plugins=["table","math"])
    body = blocks(parse(source))
    pre = (HERE/"preamble.tex").read_text(encoding="utf-8")
    cover = (HERE/"cover.tex").read_text(encoding="utf-8")
    result = pre+"\n\\begin{document}\n"+cover+body+"\n\\label{LastPage}\n\\end{document}\n"
    (HERE/"explained.tex").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
