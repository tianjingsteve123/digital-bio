# 《看懂 RFD4-Proteina 的计算图》排版源码

[图解正文](../model-explained.md)和 [PDF](../rfd4-proteina-explained.pdf) 共用一份稿件。修改正文或公式时，只改上一级的 `model-explained.md`。`build.py` 读取 GitHub 数学语法，处理表格、公式换行、图注和分页。`explained.tex` 由脚本生成。

## 重建 PDF

在本目录运行以下命令。需要 Python 3、Tectonic 0.17 和 Poppler 的 `pdftoppm`。Tectonic 第一次运行会下载并缓存宏包。

```sh
python3 -m pip install 'mistune>=3,<4' pymupdf
python3 build.py
tectonic --keep-logs explained.tex
python3 qa.py explained.pdf
pdftoppm -png -scale-to 1300 explained.pdf proof
```

正文采用 Songti SC，标题与图注采用 Hiragino Sans GB。拉丁字母、数学和代码字体见 `preamble.tex`。仓库不分发字体。在其他系统替换字体后，请重新核对换行、图注和页码。

## 图与交互实验

`figures/*.tex` 里的 TikZ 图直接排入 PDF。运行 `python3 render_figures.py` 可将同一组图导出为宽 1,680 像素的 GitHub 插图。也可以运行 `python3 render_figures.py pairs scaling`，只更新这两幅图。

下载仓库后，用浏览器打开[交互实验](../../viz/model_explainer/index.html#tensor-cost)。点选矩阵中的输出格可追踪点积的各项，切换长度可比较存储量和运算量。网页和 PDF 使用的都是教学算例。循环计数来自固定版本的源码，实际耗时和显存峰值需要单独测量。

## 发布前检查

本版含封面、14 页正文和 11 幅矢量图。封面目录跳到正文对应章节，左侧书签可进一步定位小节。`qa.py` 核对文字、图注、链接、字体、页面边界与算例，失败时返回非零状态。检查渲染后的各页，尤其是公式上下标、图中标记与分页。确认无误后，用以下命令更新发布文件和检查记录。

```sh
cp explained.pdf ../rfd4-proteina-explained.pdf
python3 qa.py ../rfd4-proteina-explained.pdf > QA.json
```
