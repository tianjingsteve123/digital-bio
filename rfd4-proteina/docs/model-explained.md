# 看懂 RFD4-Proteina：关系、循环、手性与探索

这份说明把 RFD4-Proteina 的四个核心问题连成一条计算链：分子关系怎样表示，每个生成步骤怎样分配计算，立体化学怎样保持，以及训练怎样给不同解留下探索空间。每一部分都配有公式、可操作的教学图和原始来源。

**[下载排版版 PDF](rfd4-proteina-explained.pdf)** · [交互图解源文件](../viz/model_explainer/index.html) · [方法与本地复现](method.md) · [真实运行结果](results.md) · [返回项目](../README.md)

GitHub 会把 HTML 显示成代码，不会在文件页面执行交互。下载或克隆仓库后，用浏览器打开 `rfd4-proteina/viz/model_explainer/index.html`。本页的公式和静态图可直接在 GitHub 阅读。

**English overview.** A visual guide to single/pair communication, within-step recycling, stereochemical conditioning and best-of-four explorative training. The equations describe the published native RFD4-Proteina method; the interactive examples isolate individual mechanisms. The local `rfd4lab.model` is a smaller reference reconstruction with a narrower feature set. The implementation map below records those differences rather than presenting the tutorial as evidence that every method is implemented locally.

## 阅读范围与符号

本文以原论文补充材料 S2.1.3、S3.1、S4.2、Table S13 和公开原生实现为依据，核对日期为 **2026-12-22**。已有的 [`method.md`](method.md) 主要记录本仓库参考模型及其采用的 Diffusers 路径。两者的训练目标和循环实现并不完全相同。

| 符号 | 含义 |
|---|---|
| $`N`$ | Token 数；token 可以对应残基、核苷酸或原子化的小分子原子 |
| $`s_i\in\mathbb R^{c_s}`$ | 第 $`i`$ 个 token 的 single 特征 |
| $`z_{ij}\in\mathbb R^{c_p}`$ | 第 $`i,j`$ 对 token 的 pair 特征 |
| $`\ell_i`$ | 化学与局部构象潜变量；不要与 pair 特征 $`z`$ 混用 |
| $`X_t`$ | 当前带噪坐标与潜变量的合称 |
| $`C`$ | 已给定的分子条件，例如固定部分、序列或相互作用条件 |
| $`r,R_t`$ | 当前生成步骤内的循环编号、主干总执行轮数 |
| $`k,K`$ | 独立加噪候选的编号与数量；不是生成时间步 |
| $`\theta`$ | 模型共享参数 |

```mermaid
flowchart LR
    A[带噪坐标、潜变量与分子条件] --> B[Single / pair 表征]
    B --> C[固定本步输入，循环更新隐藏特征]
    C --> D[预测坐标与潜变量速度]
    D --> E[求解器推进生成状态]
    E --> B
    F[理想立体几何与手性监督] -.-> B
    G[训练：四个加噪候选中选择联合损失最低者] -.-> C
```

图中虚线表示条件或训练监督。它不是“对一条新序列执行四次训练”的推理流程。

## 关系表示：每个位置与每对位置分别保存什么

模型需要同时理解每个位置的状态，以及位置之间的关系。Single 轨道保存 $`s_i`$，pair 轨道保存 $`z_{ij}`$。后者包含学习到的关系特征，不能把其中某一通道直接当成距离、结合能或物理力。

### Pair 信息怎样进入 attention

对一个注意力头，权重的核心形式是：

```math
\alpha_{ij}
=\mathrm{softmax}_{j}\left(
\frac{q_i^\top k_j}{\sqrt d}+b(z_{ij})
\right).
```

$`q_i,k_j`$ 来自 single 特征的投影，$`d`$ 是头维度。$`b(z_{ij})`$ 把 pair 信息投影为该注意力头的加性偏置。论文中的 query/key 还经过归一化；式子把它包含在 $`q,k`$ 的定义中。

特征匹配项 $`q_i^\top k_j`$ 与 pair 偏置共同决定位置 $`i`$ 要从位置 $`j`$ 读取多少信息。Softmax 将分数变成权重，再用于 value 的加权求和；之后还有门控、投影和残差更新。

自适应归一化则把时间与其他条件传入计算。示意地写成：

```math
\mathrm{AdaNorm}(s;c)
=\gamma(c)\odot\mathrm{Norm}(s)+\beta(c).
```

$`\gamma,\beta`$ 随条件 $`c`$ 改变，$`\odot`$ 是逐元素乘法。这是解释条件调制的通用写法；具体归一化与门控以对应版本源码为准。

### Single 信息怎样写回 pair

补充材料 S3.1.1 给出逐通道乘法更新：

```math
u_i=\mathrm{LayerNorm}(s_i),\qquad
a_i=W_a u_i,\quad b_i=W_b u_i,
```

```math
z_{ij}\leftarrow z_{ij}+a_i\odot b_j.
```

它允许两个位置相互门控。在一个通道上，若 $`b_j=0`$，无论 $`a_i`$ 多大，该通道的乘法贡献都是零。相应的导数为：

```math
\frac{\partial(a_i b_j)}{\partial a_i}=b_j,
\qquad
\frac{\partial(a_i+b_j)}{\partial a_i}=1.
```

因此，乘法表达的条件依赖不同于简单相加。

### Triangle multiplication：经过第三个位置收集证据

一个方向的 triangle 更新可用下面的核心收缩解释：

```math
\Delta z_{ij,c}=\sum_k a_{ik,c}\,b_{jk,c}.
```

此处 $`a,b`$ 是从 **pair 特征** 投影出的中间量，$`c`$ 是通道编号。它们与上一节由 single 投影得到的 $`a_i,b_j`$ 不是同一组张量。

更新 $`i,j`$ 的关系时，模型逐个查看它们与第三个位置 $`k`$ 的关系，再把这些贡献加起来。真实模块还包括 incoming/outgoing 两种方向、门控、归一化、投影及残差；上式只保留最重要的乘法与求和结构。

![通过第三个 token 更新 pair 关系，并查看单个 pair 张量的存储量](assets/explainer/pairs.png)

交互图可改变某一条投影特征，观察不同 $`k`$ 的贡献和总和。它使用单通道教学数值，不是从模型提取的真实激活。Triangle multiplication 提供整合三方关系的路径，不会自动保证三角不等式或全部化学约束。

### 扩容的四个方向，成本并不相同

| 参数 | 增加的能力 | 主要代价 |
|---|---|---|
| `token_width` | 每个位置的表示容量 | token 投影与前馈网络更贵 |
| `pair_width` | 每对位置的关系容量 | pair 激活随 $`N^2c_p`$ 增长 |
| `triangle_width` | 三方关系计算的中间容量 | 稠密三角收缩计算昂贵 |
| `n_blocks` | 每次主干调用的处理深度 | 单次前向计算与训练激活增加 |

单个 pair 张量的存储量是：

```math
M_{\rm pair}=N^2c_p b.
```

$`b`$ 是每个元素的字节数，BF16 为 2。以 $`N=1024,c_p=384`$ 为例，一个张量占 768 MiB；将 $`N`$ 翻倍，存储量变为 3 GiB。这里未计入 batch 维度、其他激活、梯度、优化器状态和运行时缓冲。

三角收缩在朴素稠密实现中涉及 $`i,j,k`$ 三个 token 轴，算术复杂度可达 $`O(N^3c_{\rm tri})`$。分块或专用内核能改变实际显存与吞吐，不能仅凭这个渐近式预测墙钟时间。

原始演示图的容量曲线应逐任务解读：酶支架任务中，token 加宽后的收益趋于平台；小分子结合任务仍有收益；pair 过窄会明显损害表现。这些观察支持按计算部件分配容量，不能外推为无限扩容必然有效。图中横轴是去噪器参数量，不能与包含 autoencoder 的整套模型参数量混用；solve-rate AUC 也不是湿实验成功率。

来源：[补充材料 S3.1.1–S3.1.3、Table S13][supp]；[官方架构图][architecture]。

## Recycling：生成状态不动，隐藏特征再处理几轮

首先分清两个时间尺度：求解器向前推进一个生成时间步；在这个时间步内，共享主干可以运行多轮。

### Self-conditioning 的反馈是什么

一种常见的 self-conditioning 训练形式先得到干净状态估计，再把它作为额外条件读取：

```math
\widetilde X_1=f_\theta(X_t,t,C),
```

```math
\widehat X_1=f_\theta\left(X_t,t,C,
\mathrm{sg}(\widetilde X_1)\right).
```

两次读取相同的带噪状态。$`\mathrm{sg}`$ 表示 stop-gradient：第二次前向可以使用这个值，但反向传播不沿反馈路径进入第一次计算。这里的 $`f`$ 用干净状态估计作说明，不意味着所有模型都直接输出干净坐标。

生成时，也可以把前一求解步的干净状态估计带到下一步。原始演示截图下半部分画出了 `solver step` 和这种跨步反馈。补充材料将其归入 self-conditioning；它不能直接充当 RFD4 同一步内 recycling 的实现图。

### 原生 RFD4 的内循环

Algorithm S1 先嵌入当前状态，并初始化循环状态：

```math
(s_0,z_0)=\mathrm{Embed}(X_t,t,C),
\qquad (s^{(0)},z^{(0)})=(0,0).
```

然后重复执行共享主干：

```math
(s^{(r)},z^{(r)})=\mathrm{Trunk}_\theta
\left(s_0+P_s(s^{(r-1)}),\;
z_0+P_z(z^{(r-1)});\;c_r\right),
\quad r=1,\ldots,R_t.
```

每一轮都读取原始嵌入与上一轮的隐藏特征。$`P_s,P_z`$ 包含归一化和线性投影，$`R_t`$ **包含第一轮**。带噪坐标、潜变量、生成时间与分子条件 $`C`$ 固定；轮次相关的 recycle indicator 可改变，因此不能说所有条件通道都完全相同。

最后一轮的 single 特征才进入 flow heads，得到坐标与潜变量速度。进入下一个求解步时，循环隐藏状态重新清零，重新计算原始嵌入。

![固定本步输入，在内层循环更新 single/pair，完成后由输出头预测速度并推进求解器](assets/explainer/recycling.png)

在交互图中逐轮点击主干按钮，可以看到输入保持固定、执行次数累加；末轮后才能推进求解器。四个外层步和几何标记只是教学示意，不是模型实际生成的轨迹。

### 输出的是生成速度，不是物理速度

最简单的欧拉步为：

```math
X_{t+\Delta t}=X_t+\Delta t\,v_\theta(X_t,t,C).
```

时间从噪声端 $`t=0`$ 向数据端 $`t=1`$ 推进。这里是生成过程的时间，**不是分子动力学的物理时间**。真实采样还含随机性与 TSR 等处理，上式只解释基本推进关系。

在线性插值约定下，速度也可以换算成干净状态估计：

```math
\widehat X_1=X_t+(1-t)v_\theta.
```

因此，干净状态估计、速度预测和求解器更新相互关联，但不是同一个对象。

### 多跑几轮，参数量与训练梯度怎样变化

Recycling 重复使用同一组 $`\theta`$，增加执行次数，不按轮数复制主干参数。原生训练只通过末轮主干反传；较早轮次产生的隐藏状态 detach。共享参数仍通过末轮得到更新，不能把早期轮次理解成另一套永久冻结的模型。普通推理则不执行这套训练反传。

论文另有序列与 motif correspondence 辅助头，它们读取 detach 后的最终 single 特征；其辅助损失训练这些头，不更新主干。这与循环中截断早期轮次是两个不同的梯度边界。

原始演示图中蛋白结合 clustered pass rate 为 1.86% → 4.32%。补充材料对应设置中，self-conditioning 使用 100 个求解步、100 次主干调用，recycling 使用 60 个求解步、185 次主干调用。**这不是同等计算预算的比较。** 评估具体设计任务时，应同时看独立通过结构数、生成与评分成本，以及每 GPU 小时的有效产出。

来源：[补充材料 S3.1.4–S3.1.6、Algorithm S1 与 Table S8][supp]。

## 立体化学：距离相同，朝向仍可能相反

对全部坐标施加同一个正交变换与平移：

```math
r_i'=Qr_i+b,\qquad Q^\top Q=I.
```

任意两点距离保持不变：

```math
\|r_i'-r_j'\|=\|r_i-r_j\|.
```

正交变换既包括旋转，也包括镜像。因此，整体距离不能单独确定镜像朝向。这里说的是**整个坐标集合一起镜像**；只镜像配体而保持蛋白口袋不动，通常会改变配体—蛋白的交叉距离。

### 用有向体积区分朝向

对固定顺序的四个点，定义：

```math
T=(r_1-r_4)\cdot\left[(r_2-r_4)\times(r_3-r_4)\right].
```

$`T`$ 是标量三重积，为几何有向四面体体积的六倍。它的变换规律是：

```math
T'=\det(Q)T.
```

旋转的 $`\det(Q)=+1`$，符号不变；镜像的 $`\det(Q)=-1`$，符号翻转；共面时 $`T=0`$。交换两个点的编号也会翻转符号，因此不能直接把正负号当作 R/S、L/D 或旋光方向。

![比较旋转、镜像和压平对归一化有向体积、六对距离与手性损失的影响](assets/explainer/chirality.png)

图中的四邻点不是某个真实分子，邻点顺序固定为 A、B、C、D。旋转控制只改变观察视角；镜像和压平分别改变几何。镜像保持六对距离，却翻转有向体积；压平使它趋近于零。

### 为什么先理想化，再旋转对齐

RFD4 为指定的立体化学类型构造理想局部几何，例如四面体或 E/Z 几何，然后中心化、旋转对齐到当前带噪坐标，再把结果作为原子级特征。

对理想坐标 $`q_a`$，其核心对齐问题可概括为：

```math
(R^*,b^*)=
\arg\min_{R\in SO(3),\,b}\sum_a
\|Rq_a+b-r_{a,t}\|^2.
```

$`SO(3)`$ 要求 $`R^\top R=I`$ 且 $`\det(R)=+1`$，只允许旋转，不允许用镜像把相反构型对齐过去。理想化让特征主要表达立体构型，避免把参考构象的其他细节也直接提供给模型。对齐则让这个几何提示与当前坐标朝向相容。

一个原子可能参与多个立体中心，因此原生特征保留多个 chirality tracks。它不是仅给网络一个 R/S 标签。

### Signed-volume loss 约束什么

先用参考边长定义归一化分母：

```math
D=\prod_{a=1}^{3}
\max\bigl(\|r_a^{\rm ref}-r_4^{\rm ref}\|,\;0.01\ {\rm nm}\bigr),
\qquad
\widehat v=\frac{T_{\rm pred}}{D},\quad
v_{\rm ref}=\frac{T_{\rm ref}}{D}.
```

然后使用平方 hinge：

```math
s=\mathrm{sign}(v_{\rm ref}),\qquad
m=\min\left(0.2,\frac{|v_{\rm ref}|}{2}\right),
```

```math
\ell_\chi=\left[\max(0,m-s\widehat v)\right]^2.
```

$`s`$ 给出参考朝向，$`m`$ 要求结构保留一定非平面程度。方向正确且超过余量时损失为零；镜像或过度压平会受罚。分母取自参考边长，因此对任意预测形变，$`\widehat v`$ 不一定被限制在 $`[-1,1]`$。

公开实现只处理满足坐标监督条件且 $`|v_{\rm ref}|\ge0.1`$ 的 atomized ligand tetrahedra。四顶点可能来自四个重原子邻居，也可能来自三个重原子邻居加中心。交互图省略了这些资格掩码、批次平均和训练权重，展示一个合格四面体的几何与惩罚。

这个损失不精确匹配参考体积，也不能单独保证键长、键角、结合能力或可开发性。补充材料明确说明它**没有直接加入 E/Z 损失**；E/Z 仍由对应几何特征等路径约束。原图中的 PoseBusters 通过率属于另一组几何合理性检查，不是实验结合成功率。

来源：[补充材料 S2.1.3][supp]；[固定版本手性特征源码][chirality-code]；[固定版本有向体积损失源码][volume-code]。

## 探索训练：让一个联合候选贡献当前损失

当相同可见条件允许多个解，单一确定预测可能落在不属于任何解的中间位置。假设目标 $`Y`$ 等概率为 $`-1`$ 或 $`+1`$，模型只能预测一个标量 $`a`$，则：

```math
\mathbb E[(a-Y)^2]
=\tfrac12(a+1)^2+\tfrac12(a-1)^2
=a^2+1.
```

最优值为 $`a=0`$，尽管零不是任何一个真实答案。这解释了“把不同构型混成平均答案”的直觉困难，但不能据此推导出“flow matching 必然生成平均蛋白”。Flow matching 学的是给定噪声状态和时间的局部速度场；使用这种条件平均，仍可以生成多峰的终点分布。

### 先看梯度选择的最小例子

候选为 $`y_k`$、本次真值为 $`y^*`$，定义平方误差：

```math
\ell_k=(y_k-y^*)^2,
\qquad
L_{\rm mean}=\frac1K\sum_{k=1}^{K}\ell_k,
\qquad
L_{\rm best}=\min_k\ell_k.
```

当最优候选 $`k^*`$ 唯一时：

```math
\frac{\partial L_{\rm mean}}{\partial y_k}
=\frac{2(y_k-y^*)}{K},
\qquad
\frac{\partial L_{\rm best}}{\partial y_k}
=\mathbf1[k=k^*]\,2(y_k-y^*).
```

平均目标让所有候选向本次真值移动；最小损失目标把本次直接监督集中到较接近真值的那个候选。

![同一组候选在平均损失与最小候选损失下的梯度、目标贡献和单步位置变化](assets/explainer/exploration.png)

图中使用独立候选槽、标量平方误差与单步梯度下降。以 $`y_2=0.65,y^*=1,K=4,\eta=0.2`$ 为例，best 梯度为 $`-0.7`$，一步到 $`0.79`$；mean 梯度为 $`-0.175`$，一步到 $`0.685`$。这是目标权重不同造成的步长差异，不能解释成训练速度提高四倍。

真实网络的候选共享 $`\theta`$。未选候选的直接输出梯度为零，不代表更新共享权重后其输出保持不变。一阶近似为：

```math
\Delta y_j\approx
-\eta J_jJ_{k^*}^{\top}
\nabla_{y_{k^*}}\ell_{k^*},
\qquad J_j=\frac{\partial y_j}{\partial\theta}.
```

只要两个候选依赖共同的参数方向，胜者产生的更新就可能影响另一个候选。图里的“其他槽保持固定”来自独立槽教学假设。

### RFD4 实际选的是坐标与潜变量的联合损失

补充材料 S4.2 明确写出：正式发布模型使用 $`K=4`$，同一个干净训练样本生成四份独立加噪候选，在相同的本次时间设置下评估，优化坐标与潜变量合计 flow loss 最低者。

令 $`m\in\{x,\ell\}`$ 表示坐标或化学潜变量，$`u_1^m`$ 是该模态的干净目标。候选 $`k`$ 的状态为：

```math
u_{t_m}^{m,(k)}
=(1-t_m)\epsilon_m^{(k)}+t_m u_1^m.
```

四个候选共享干净目标和时间设置，但噪声 $`\epsilon_m^{(k)}`$ 独立。坐标时间 $`t_x`$ 与潜变量时间 $`t_\ell`$ 独立采样，不能把“相同时间设置”理解为两种模态必须处于同一时间。

对应的条件路径速度目标是 $`u_1^m-\epsilon_m^{(k)}`$，所以四个候选的**干净目标相同，速度目标却随噪声变化**。

由预测速度换算干净状态：

```math
\widehat u_1^{m,(k)}
=u_{t_m}^{m,(k)}+(1-t_m)v_{\theta,m}^{(k)}.
```

Table S13 给出的核心模态损失为：

```math
L_m^{(k)}=
\frac{A_m\left[\|\widehat u_1^{m,(k)}-u_1^m\|^2\right]}
{(1-t_m)^2+10^{-5}}.
```

$`A_m`$ 表示特征维度求和，以及受监督 token 的掩码、权重与平均。分母补偿不同时间下干净状态误差的尺度，$`10^{-5}`$ 提供数值稳定性。代入真实条件路径速度后，该项相当于速度平方误差再乘以 $`(1-t_m)^2/[(1-t_m)^2+10^{-5}]`$，因此不宜省略稳定项后称它是完全相同的纯速度 MSE。

选择一个联合胜者：

```math
k^*=\arg\min_{k=1,\ldots,4}
\left(L_x^{(k)}+L_\ell^{(k)}\right),
\qquad
L_{\rm explore}=L_x^{(k^*)}+L_\ell^{(k^*)}.
```

它不等于 $`\min_k L_x^{(k)}+\min_k L_\ell^{(k)}`$；后者可能分别选中两个不同候选。以上是探索选择的 flow 核心项，不是包含所有辅助损失的完整训练目标。交互图中的 $`K=8`$ 只是观察候选数量的教学选项，正式发布设置是 $`K=4`$。

增加 $`K`$ 也不能保证所有模式都被覆盖。即使固定模型、独立同分布采样、每次命中某事件概率为 $`p`$，$`1-(1-p)^K`$ 也仅表示“至少一次命中”的概率，不等于多样性、训练效果或湿实验成功保证。

来源：[补充材料 S4.2 与 Table S12–S13][supp]；[Flow Matching 原论文 §3.1–3.2][flow-matching]。

## 三种计算预算要分别衡量

| 预算 | 花算力的位置 | 改变什么 |
|---|---|---|
| 训练候选数 $`K`$ | 同一训练样本尝试多份噪声 | 哪条候选贡献当前探索损失 |
| 每步循环轮数 $`R_t`$ | 固定带噪输入，多次执行共享主干 | 单条轨迹内部的处理深度 |
| 推理候选数或搜索分支数 | 生成、评估、保留更多轨迹 | 为具体设计任务探索更多候选 |

对于一条生成轨迹，粗略的前向成本可写为：

```math
C_{\rm trajectory}\approx
\sum_{t}\left(R_t C_{\rm trunk}+C_{\rm heads}+C_{\rm solver}\right)
+C_{\rm decode}.
```

这是成本分解，不是硬件计时模型。搜索还需计入分支生成、评分与重折叠等成本；批处理、内核效率及序列长度也会改变实际吞吐。比较方案时，应同时报告生成预算、评分预算、独立通过结构数和实际墙钟时间。

## 对照本仓库代码：哪些已实现，哪些只在本文解释

下面核对的是 `digital-bio` 提交 `531511b8521f0f29a92d2c3a32f790b7a21c16ce` 中的本地参考模型。本文增加解释与教学可视化，**不把原生方法的完整能力归给本地缩放模型**。

| 机制 | 本地入口 | 当前范围 |
|---|---|---|
| Pair-bias attention | [`attention.py`](../src/rfd4lab/model/attention.py) 的 `PairBiasedAttention` | 有加性 pair bias 和门控输出；该 forward 未实现论文中的 query/key normalization |
| Single → pair 乘法 | 同文件的 `PairUpdate` | 有两路投影的逐通道乘法及逐 pair transition |
| Triangle multiplication | 同文件的 `PairUpdate` | 没有沿第三个 token $`k`$ 收缩的 triangle update；不能把 single → pair 乘法当成它 |
| Recycling | [`transformer.py`](../src/rfd4lab/model/transformer.py) 的 `RFD4ProteinaTransformer.forward` | 每轮重置 single 到原始嵌入，只把 pair 经 LayerNorm 回灌；不同于本文原生算法的 single/pair 双路投影回灌 |
| Recycling 训练 | [`train.py`](../src/rfd4lab/model/train.py) 的 `train` | 当前固定 `recycle_depth=1`；没有原生随机循环深度与仅末轮反传的完整训练路径 |
| 干净状态估计与两模态损失 | [`losses.py`](../src/rfd4lab/model/losses.py) 的 `clean_estimate`、`modality_loss` | 有干净估计与掩码重建损失；没有本文原生损失的时间倒数权重 |
| Best-of-four 训练 | [`train.py`](../src/rfd4lab/model/train.py) | 每个样本、每种模态生成一份噪声；没有四候选联合最小损失选择 |
| 原子级立体化学输入与 signed-volume loss | [`geometry.py`](../src/rfd4lab/model/geometry.py)、[`losses.py`](../src/rfd4lab/model/losses.py) | 参考模型没有上述原子级手性条件与四面体损失；CA 二面角/handedness 是几何评价，steric penalty 是另一种约束 |
| 生成时间与调度 | [`sampler.py`](../src/rfd4lab/model/sampler.py)、[`scheduler.py`](../src/rfd4lab/model/scheduler.py) | 保留 $`t=0`$ 噪声、$`t=1`$ 数据；本地调度公式明确标记为重构 |

要运行官方权重，使用项目中已有的官方运行路径，见 [`laptop_16gb.md`](laptop_16gb.md)。要理解本地演示实际训练了什么、测到了什么，见 [`demo_summary.md`](demo_summary.md)、[`results.md`](results.md) 和 [`reproduction_notes.md`](reproduction_notes.md)。交互教学图不执行蛋白设计，也不产生新的模型基准或实验结果。

## 参考资料与版本

- [Corley et al.，Biomolecular design through latent reasoning with RFD4-Proteina][paper]：论文主文。
- [原始补充材料][supp]：立体化学 S2.1.3；single/pair 与 recycling S3.1、Algorithm S1；explorative modeling S4.2；原生训练设置 Table S13。
- [官方交互架构图][architecture]：查看模型各层、轴与张量的对应关系。网页可能随版本更新。
- [手性特征构造][chirality-code]和[有向体积损失][volume-code]：链接固定在上游提交 `f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36`。
- [Lipman et al.，Flow Matching for Generative Modeling][flow-matching]：条件路径与边际向量场，§3.1–3.2。

原始演示截图、论文消融配置、发布模型和不同服务版本可能采用不同预算或参数口径。本文不把它们拼成一个统一 benchmark；涉及对比时保留对应设置。图中的单通道乘法、四步循环、理想四面体和独立候选槽均为教学计算。

[paper]: https://doi.org/10.64898/2026.11.12.766037
[supp]: https://www.biorxiv.org/content/biorxiv/early/2026/11/15/2026.11.12.766037/DC1/embed/media-1.pdf?download=true
[architecture]: https://rfd4-proteina.org/latest/architecture/index.html
[chirality-code]: https://github.com/RosettaCommons/RFD4-Proteina/blob/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/src/rfproteina/transforms/chirality_feature.py
[volume-code]: https://github.com/RosettaCommons/RFD4-Proteina/blob/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/src/rfproteina/flow_matching/signed_volume_loss.py
[flow-matching]: https://arxiv.org/html/2210.02747v2#S3.SS1
