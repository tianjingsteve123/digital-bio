# Demo / 在线演示

## 交互式回放 / Interactive replay

[离线查看器](viz/denovo_design/index.html)记录了一次 GPU 运行，支持旋转结构、回放去噪轨迹和保存图像。

The offline viewer displays a recorded GPU run and supports interactive rotation, trajectory playback and image export.

[在线回放 / Public replay](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0) · [完整查看器](https://tianjingsteve123.github.io/demos/rfd4/) · [环肽证据图 / Cyclic peptide evidence](https://tianjingsteve123.github.io/demos/rfd4/?embed=1&autoplay=0#cyclic-evidence)

“环肽研究”收录[本轮 CADD 筛选结果与下一轮 SARP 研究计划](docs/cyclic-peptide-evidence.md)。受测环肽与三维回放中的 6 条轨迹来自不同研究。

The cyclic peptide study reports the CADD screening results and outlines a proposed study using SARP. The six replay trajectories come from a separate study.

## 本地查看 / Offline access

```
viz/denovo_design/index.html      ← 双击 / double-click
```

浏览器和 Cursor 的 Simple Browser 均可打开该文件，无需联网、安装 npm 或加载外部字体。

Open the self-contained HTML file in a browser or in Cursor’s Simple Browser. All required resources are available offline.

## 交互功能 / Viewer controls

| 操作 / action | 效果 / effect |
|---|---|
| 拖拽 / drag | 旋转（松手有惯性）/ rotate, with inertia |
| 滚轮 / wheel | 缩放 / zoom |
| **拖滑块 / 空格** | 回放从 t=0 的高斯噪声到 t=1 的主链结构的变化 |
| `←` `→` | 上一帧 / 下一帧 |
| 左栏点击 | 切换 6 个设计 / switch between the six designs |
| 悬停残基 | 高亮 + 坐标，接触图与序列条同步 / linked highlight |
| 表示 / repr | Cartoon（缎带+箭头+管）· 统一管状 · 主链线 · 球棍 |
| 着色 / color | 二级结构 · 残基序号 N→C · 深度 |
| 存 PNG | 导出当前视角 / export the current view |
| **下载 PDB / mmCIF** | 从内联坐标直接生成结构文件，离线可用，格式与 `outputs/designs/` 逐列一致 |
| 左栏 · **验证** | 6 条判据的 PASS/FAIL 结果及各指标在训练分布中的位置 |
| 左栏 · **未检验** | 仅凭 CA 坐标无法检验的四个项目及其原因 |
| 右栏 · **本次运行** | 输入 · 采样预算（并排显示官方默认）· 权重文件与大小 · 结构产物 · 复现命令 |
| 右栏 · **等价请求** | 本次运行与官方 `DesignRequest` 字段的对应关系，无法对应的字段留空并注明原因 |
| 右栏 · **官方模型** | RFD4-Proteina 1.1.0 的版本 / 许可 / 长度上限 / recycle 三档，以及本次运行对应的官方任务（共 7 项） |
| 右栏 · **参数量** | 分别列出两份权重的参数量，差值为 **21,609** |

## 运行记录 / Run record

本次运行使用 **RTX 5000 Ada Laptop (16 GB, sm_89)**。

- 从零训练 **285.7 s**（1500 步，loss **13.45 → 0.554**，峰值 5.25 GB）
- 从**纯高斯噪声**采出 6 个 96 残基主链设计
- 完整去噪轨迹、两条流匹配噪声调度、接触图、每帧几何指标
- 上游官方数字 + 两条精确复现的恒等式

> 参考模型使用合成数据从零训练，未加载官方 435M 权重。6 个设计共接受 36 项几何检查，其中 6 项通过，均为紧致度指标。现有结果不足以判断这些设计能否实际折叠。
>
> [演示摘要](docs/demo_summary.md)列出输入、权重、输出、验证结果和复现命令。适用范围见[复现说明](docs/reproduction_notes.md)，完整数据见[实测结果](docs/results.md)。

## 复现说明 / Reproduction

```powershell
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py      # 训练 + 采样 + 重建这一页
python scripts/build_viz.py                          # 只重建页面（需要上一条产出的 outputs/run.json）
```

> 第二条命令依赖第一条命令生成的 `outputs/run.json`。仓库未收录该文件。若文件缺失，`build_viz.py` 将显示提示并以状态码 2 退出。查看仓库中的 `index.html` 无需重新构建。
>
> The second command requires `outputs/run.json` from the first run. If the file is absent, `build_viz.py` displays a hint and exits with status 2. The included HTML file can be viewed without rebuilding.
