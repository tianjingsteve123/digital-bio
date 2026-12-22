# RFD4-Proteina 中文图解：可复现排版源码

正文快照来自 `rfd4-proteina/docs/model-explained.md`，核对日期 2026-12-22。
正文内容与公式完整保留。PDF 将代码对照放在计算预算和参考资料之前；网页专用下载控件和 HTML 打开说明由封面项目链接替代。

这里的正文快照保留 TeX 排版语法。GitHub 阅读版改用受保护的数学围栏与行内代码包装，以避免网页把星号、反斜杠或中文标点误作 Markdown；两版公式含义一致。

## 重建

需要 Python 3、`mistune>=3` 和 Tectonic 0.17（或提供同等宏包的 XeLaTeX）。

```sh
python3 -m pip install 'mistune>=3,<4'
python3 build.py
tectonic --keep-logs explained.tex
```

`explained.pdf` 是输出文件。图形全部由 `figures/*.tex` 内的 TikZ 矢量路径绘制，不需要截图、网络图片或外部图形转换器。`model-explained.md` 是保留的正文快照，`build.py` 将其转换成 `explained.tex`。

字体使用 macOS 已提供的 Songti SC、Hiragino Sans GB、STIXGeneral、STIX Two Math、Arial 和 Menlo。操作系统字体不在此分发。其他系统可在 `preamble.tex` 改用 Noto Serif/Sans CJK SC、STIX Two、DejaVu Sans/Mono；更换字体后需重新检查分页。Tectonic 第一次运行需要下载 TeX 宏包并缓存。

## 内容与排版验证

- 12 页：无页码封面、11 页连续编号正文。
- 四幅机制矢量图与一幅总览流程图。
- 原生方法与本地参考实现逐项分开；引用链接固定到适用来源。
- `qa.py <PDF 路径>` 检查文字、引用链接、页码、数学示例与页面边界，输出 JSON。
- 最终版已逐页渲染目检；同时以 PyMuPDF 和 Poppler 检查中文、公式、图形和表格。

数学示例为教学计算。可交互版本在项目的 `viz/model_explainer/index.html`；PDF 不执行模型、不生成分子结构，也不增加新的模型基准。
