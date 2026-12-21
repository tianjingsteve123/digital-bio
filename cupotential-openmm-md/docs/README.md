# docs/ —— 主 README 用的图片 / the pictures the main README uses

这个目录里只有主 README 第 1 节引用的两张图。它们拍的是用**合成样例**构建的 "cuPotential Workbench" 页面
（`bash viz/on_off_dashboard/build.sh --sample`），页面上的横幅写明它显示的是样例数据：**图里的每一个数字都是
编造的**，不是任何机器上的测量结果。对着用真实结果构建的页面拍的图、demo 画的图，永远不放进这里：
cuPotential 是预发布软件，它的许可（第 2.12 条）规定，未经 NVIDIA 事先书面许可，不得向第三方分发或披露它的
性能、基准、精度或功能数据。

This folder holds nothing but the two pictures that section 1 of the main README refers to. They show the
"cuPotential Workbench" page built from the **synthetic sample** (`bash viz/on_off_dashboard/build.sh
--sample`), whose banner says that it shows sample data: **every number in them is invented** and is no
measurement of any machine. A picture of a page built from real results, or a figure a demo drew, never goes
in here: cuPotential is pre-release software, and its licence (section 2.12) says that its performance,
benchmark, accuracy or functionality data must not be distributed or disclosed to third parties without
NVIDIA's prior written permission.

| 路径 / path | 是什么 / what it is |
|---|---|
| `img/workbench_sample_system.png` | 工作台模式，选中一个基准蛋白：三维结构和它的结果卡片。合成样例，数字都是编造的。 / The Workbench mode with a benchmark protein selected: the 3D structure with its result card. Synthetic sample; every number is invented. |
| `img/workbench_sample_fep_edge.png` | 工作台模式，FEP 的那条边：配体在结合口袋里。合成样例，数字都是编造的。 / The Workbench mode on the FEP edge: the ligand in the binding site. Synthetic sample; every number is invented. |

## 换图或加图 / Replacing or adding a picture

图片是交付压缩包里唯一一类必须逐张登记的文件：`scripts/make_handover.sh` 拒绝打包没有登记在
`scripts/handover_pictures.sha256` 里的图片，也拒绝登记之后内容变了的图片。所以每换一张图、每加一张图，都要
按 [`scripts/README.md`](../scripts/README.md) 的"图片"一节从头做一遍：只拍合成样例的页面 → 把图里看得见的
每一个数和本机的实测值对一遍 → 放进 `docs/img/` → 登记校验值。主 README 里引用它的地方，图注要写明图里的
数字都是编造的。

Pictures are the one kind of file in the hand-over archive that has to be registered one by one:
`scripts/make_handover.sh` refuses to pack a picture that `scripts/handover_pictures.sha256` does not list,
and one whose content changed after it was registered. Whenever a picture is replaced or added, go through
"Pictures" in [`scripts/README.md`](../scripts/README.md) from the start: photograph the page of the
synthetic sample only → compare every number visible in the picture with the values measured on this machine
→ put it into `docs/img/` → register its checksum. Where the main README refers to it, the caption has to
say that every number in the picture is invented.
