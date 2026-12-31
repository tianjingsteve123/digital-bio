# Demo / 在线演示

## ▶ 打开结果页 / open the result page

**[`viz/denovo_design/index.html`](viz/denovo_design/index.html)**

这是一次**真实 GPU 运行**的结果页，**已经入库**：克隆下来双击就能转、能播去噪轨迹、
能存图。零网络、零依赖、零安装，离线也能开。
A tracked single-file page from one real GPU run — clone it and double-click.
No network, no install; it works offline.

[在线回放 / Public replay](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0) · [完整查看器](https://tianjingsteve123.github.io/demos/rfd4/) · [环肽证据图 / Cyclic peptide evidence](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence)

点击“环肽研究”，可以阅读[本轮 CADD 筛选的结果和下一轮尝试 SARP 的计划](docs/cyclic-peptide-evidence.md)。送测的环肽与三维回放中的 6 条轨迹来自不同研究。

Open “Cyclic peptides” for our CADD results and plans to try SARP. The six trajectories in the replay are separate from the six peptides we tested.

## 本地打开 / Open locally

不想依赖链接，仓库里就有同一页：
The same page ships in the repo:

```
viz/denovo_design/index.html      ← 双击 / double-click
```

**单文件 · 零网络 · 零依赖**：没有 CDN、没有 npm、没有外部字体。离线也能开，
在 Cursor 的 Simple Browser 里也能开。

Single file, no network, no dependencies.

## 页面上能做什么 / What you can do on it

| 操作 / action | 效果 / effect |
|---|---|
| 拖拽 / drag | 旋转（松手有惯性）/ rotate, with inertia |
| 滚轮 / wheel | 缩放 / zoom |
| **拖滑块 / 空格** | ★ 看链从 t=0 的高斯噪声凝聚成 t=1 的折叠主链 |
| `←` `→` | 上一帧 / 下一帧 |
| 左栏点击 | 切换 6 个设计 / switch between the six designs |
| 悬停残基 | 高亮 + 坐标，接触图与序列条同步 / linked highlight |
| 表示 / repr | Cartoon（缎带+箭头+管）· 统一管状 · 主链线 · 球棍 |
| 着色 / color | 二级结构 · 残基序号 N→C · 深度 |
| 存 PNG | 导出当前视角 / export the current view |
| **下载 PDB / mmCIF** | ★ 从内联坐标直接生成结构文件，离线可用，格式与 `outputs/designs/` 逐列一致 |
| 左栏 · **验证** | ★ 6 条判据的 PASS/FAIL，以及每条相对**模型自己训练分布**的位置 |
| 左栏 · **未检验** | 本页没有检查的四项，以及为什么 CA-only 坐标做不到 |
| 右栏 · **本次运行** | ★ 输入 · 采样预算（并排显示官方默认）· 权重文件与大小 · 结构产物 · 复现命令 |
| 右栏 · **等价请求** | ★ 这一次运行照官方 `DesignRequest` 的字段名写出来的样子；对不上的字段**空着并说明**，不编 |
| 右栏 · **官方模型** | RFD4-Proteina 1.1.0 的版本 / 许可 / 长度上限 / recycle 三档，以及官方 7 个任务里本页只做哪一个 |
| 右栏 · **参数量** | ★ 两份权重产物各自精确却差 **21,609**，并排显示，不合成一个数 |

## 这一页展示的是什么 / What it shows

一次在 **RTX 5000 Ada Laptop (16 GB, sm_89)** 上的真实运行：

- 从零训练 **285.7 s**（1500 步，loss **13.45 → 0.554**，峰值 5.25 GB）
- 从**纯高斯噪声**采出 6 个 96 残基主链设计
- 完整去噪轨迹、两条流匹配噪声调度、接触图、每帧几何指标
- 上游官方数字 + 两条精确复现的恒等式

> ⚠️ 设计应读作「**几何上像蛋白**」，不是可折叠的真实蛋白 —— 而且按页面自己的
> 验证面板，**连这一点也只做到了一部分**：36 项判据过了 6 项，唯一全过的是紧致度。
> 模型是在**声明过的合成分布**上从零训练的，**没有**加载官方 435M 权重。
>
> **一页纸看懂这个 demo：** [`docs/demo_summary.md`](docs/demo_summary.md)
> （输入 · 权重 · 产物 · 结果 · 验证判决 · 复现命令 · 诚实边界）。
> 完整的诚实边界见 [`docs/reproduction_notes.md`](docs/reproduction_notes.md)，
> 全部实测数字见 [`docs/results.md`](docs/results.md)。

## 自己重跑一遍 / Reproduce it

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py      # 训练 + 采样 + 重建这一页
python scripts/build_viz.py                          # 只重建页面（需要上一条产出的 outputs/run.json）
```

> 第二条**不能单独跑在一个新克隆的仓库上**：`outputs/run.json` 不入库，得先跑一次
> 第一条把它生成出来。没有它时 `build_viz.py` 不会崩，会打印「先跑 python run_demo.py」
> 并以退出码 2 结束。已入库的 `index.html` 本身是完整的，双击即可看，不需要重建。
> The second command needs `outputs/run.json`, which is not tracked — run the first once
> to produce it. Without it `build_viz.py` exits 2 with a hint instead of failing messily.
