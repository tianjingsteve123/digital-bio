# 从头设计可视化 / De novo design viewer

一次**真实 GPU 运行**的全部结果：训练曲线、去噪轨迹、成品主链、几何打分。
Everything from one real GPU run: training curves, the denoising trajectory, the
finished backbones and their geometric scorecards.

| 文件 / file | 作用 / purpose |
|---|---|
| `index.html` | ★ 构建产物。双击打开，或在 Cursor 里打开。**单文件、零网络、零依赖**。 |
| `template.html` | 模板。数据占位符是 `__RFD4_DATA__`；没注入数据时会渲染一份内置示例，不会白屏。 |
| `README.md` | 本文件 / this file |

## 为什么不是 React / 不走 CDN

页面要能在三个地方打开：Windows 资源管理器双击、普通浏览器、Cursor 的
Simple Browser。任何 CDN、npm 构建步骤或外部字体，在离线或受限网络下都会变成
白屏。所以：数据内联在 `<script type="application/json">` 里，样式内嵌，
三维渲染器手写。

The page must open by double-click, in a browser and inside Cursor. Any CDN, npm
build step or webfont becomes a blank page offline. So the data is inlined, the
styles are embedded, and the 3D renderer is hand-written.

## 三维渲染是怎么做的 / How the 3D works

没有 WebGL，没有 three.js。一条手写的 Canvas-2D 管线：

```
旋转矩阵 (yaw/pitch)  →  透视除法  →  画家算法深度排序  →  朗伯着色 + 深度雾
rotation              →  perspective divide  →  painter's algorithm  →  shading + fog
```

主链用 **Catmull-Rom 样条**加密，再用**平行传输坐标架**（parallel-transport
frames，沿曲线搬运一个不扭转的法向）挤出成管状四边形。拖拽时自动降采样保帧率。

## 面板 / Panels

| 面板 | 看什么 |
|---|---|
| 主视图 / main | 成品主链。着色可切二级结构 / 残基序号(N→C) / 深度；样式可切管状 / 主链线 / 球棍 |
| **去噪轨迹 / trajectory** | ★ 核心。拖动滑块或按播放，看链从 t=0 的高斯噪声凝聚成 t=1 的折叠主链 |
| 调度曲线 / schedules | 两条模态的噪声调度（bb_ca `1/t·log` vs local_latents `tan·power`），ODE 区间加底色 |
| R<sub>g</sub> / ‖v‖ | 每帧回旋半径与速度场范数，当前帧有游标 |
| 接触图 / contact map | CA–CA < 0.8 nm。**对角线外的亮块 = 三级接触**，是真折叠的证据 |
| 验证 / validation | 6 条判据的 PASS/FAIL，每条都对照**模型自己的训练分布**（p05–p95 灰带、中位数、阈值、本设计）；旁边还列出**没有检查**的四项与原因 |
| **等价请求 / API call** | ★ 本次运行照官方 `DesignRequest` 的字段名写出来。`input` 与 `recycle_strategy` **故意空着并说明**：本页是纯噪声无条件生成，没有条件化输入，自己的 recycle 调度也不等于任何一档 `thinking_*`。这段 JSON **不发送到任何地方** |
| **官方模型 / model card** | NVIDIA 托管的 RFD4-Proteina 1.1.0：版本 · 许可 · 1024 token 上限 · recycle 三档（110 / 185 / 295 次 trunk 前向）。官方 7 个任务全列，只点亮本页真正做的 `generation` |
| **参数量 / param sources** | ★ 两份权重产物：Diffusers 移植版 435,600,856 与官方原生 checkpoint 435,622,465。各自都是精确恒等式，却差 **21,609**（全在 autoencoder）。并排显示，不合成一个数 |
| 架构事实 / facts | Diffusers 移植版的架构数字 + 「这是缩放版复现」的明确声明 |

## 控制 / Controls

| 操作 | 效果 |
|---|---|
| 拖拽 / drag | 旋转 |
| 滚轮 / wheel | 缩放 |
| `←` `→` | 上一帧 / 下一帧 |
| `空格` / space | 播放 / 暂停 |
| 左栏点击 | 切换设计 |

## 重建 / Rebuild

```powershell
# 完整重跑（训练 + 采样 + 构建）/ full rerun
wsl.exe -- bash scripts/wsl_gpu.sh run_demo.py

# 只重建页面 / rebuild the page only —— 需要上一条产出的 outputs/run.json
python scripts/build_viz.py
```

> `outputs/run.json` **不入库**（1.38 MB，每跑一次整份重写），所以新克隆的仓库跑不了
> 第二条 —— 必须先跑一次完整重跑。缺文件时 `build_viz.py` 以退出码 2 提示，不会崩。
> 本页 `index.html` 已入库且自包含，看结果不需要重建。
> `run.json` is not tracked, so a fresh clone must do the full rerun first; `build_viz.py`
> exits 2 with a hint when it is missing. The tracked `index.html` needs no rebuild to read.

## 设计约束 / Design constraints

本页遵守三条硬约束：**不用紫色渐变、不以居中卡片为主布局、不用 Inter 字体**
—— 这三样是 "AI slop" 的典型特征。本页用深色技术配色、
左栏+主画布布局、系统等宽/无衬线字体栈。

No purple gradients, no centered-card layout, no Inter — the three AI-slop tells.
