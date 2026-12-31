# 看懂 RFD4-Proteina 的计算图

长度从 1,024 增至 2,048，示例中一个 BF16 pair 张量从 768 MiB 变成 3 GiB。与此同时，稠密三角乘法的核心运算量增至八倍。差别来自一个求和下标 $`k`$。顺着这个下标读代码，还能看清模型每一步读了什么、算了几次、哪些值会收到梯度。

**[阅读或下载图解 PDF](rfd4-proteina-explained.pdf)** · [交互实验](../viz/model_explainer/index.html) · [复现方法](method.md) · [实测结果](results.md) · [项目主页](../README.md)

GitHub 可直接阅读下文的公式和配图。下载仓库后，用浏览器打开 `rfd4-proteina/viz/model_explainer/index.html`。试着点选输出矩阵第 1 行、第 4 列，算出 0.06，再把长度从 1,024 切换到 2,048。后面的实验还可以逐轮推进循环、镜像四面体和比较两种梯度。

**English overview.** Follow a pair of tokens through attention, tensor contractions and repeated trunk calls. The diagrams also explain which information distances discard and how a joint loss routes gradients. The final code map distinguishes the published RFD4-Proteina method from the smaller reference model in this repository.

**延伸阅读** · [环肽筛选与生物活性评估](cyclic-peptide-evidence.md)汇总了本轮 CADD 筛选结果、下一轮 SARP 研究计划和 Diffusers 独立发布的结构评估数据。

## 从一次前向计算读起

一次前向计算从带噪状态开始。模型为每个位置和每对位置建立特征，在同一个时间点反复更新它们，最后输出速度。**生成时**，求解器根据速度推进状态。**训练时**，预测值参与损失计算。

![输入先经过嵌入、共享主干和输出头。生成用预测推进状态，训练用预测计算损失。](assets/explainer/overview.png)

本文用[论文补充材料][supp]解释原生算法，用[本仓库固定版本][repo]追踪参考实现。两者的循环与训练目标有差异。读每张图时，请区分教学算例、源码推算和原始实验记录。

### 读公式时，先找出哪些轴会保留下来

| 符号 | 从程序里看 |
|---|---|
| $`B,N,H`$ | 批量大小、token 数和注意力头数。一个 token 可对应残基、核苷酸或小分子中的一个原子 |
| $`s_i\in\mathbb R^{c_s}`$ | 第 $`i`$ 个位置的 single 特征，宽度为 $`c_s`$ |
| $`z_{ij}\in\mathbb R^{c_p}`$ | 位置 $`i`$ 与 $`j`$ 的 pair 特征，宽度为 $`c_p`$ |
| $`\ell_i`$ | 第 $`i`$ 个位置的化学与局部构象潜变量 |
| $`X_t,C`$ | 当前带噪坐标和潜变量，以及固定部分、序列等已知条件 |
| $`r,R_t`$ | 当前时间点内的循环编号和主干总轮数 |
| $`k,K`$ | 三角乘法中 $`k`$ 指第三个位置。探索训练中 $`k`$ 指候选，$`K`$ 是候选总数 |
| $`\theta`$ | 多轮主干计算共用的参数 |

## 一个位置怎样读取另一个位置

假设位置 $`i`$ 可以读取两个位置，初始分数都是零。两者各占一半权重。如果两对关系提供的偏置分别是 $`0`$ 和 $`\ln 3`$，softmax 会把权重改成 $`1/4`$ 和 $`3/4`$。**关系特征改变了信息的分配。** 它的单个通道没有预先约定的距离、结合能或力的含义。

### 从四维张量到一行注意力权重

对一个注意力头，$`q_i`$ 是查询向量，$`k_j`$ 是键向量，$`d`$ 是头维度。原生方法对查询和键做了归一化，下面把这一步包含在向量定义中。

```math
\alpha_{ij}
=\mathrm{softmax}_{j}\left(
\frac{q_i^\top k_j}{\sqrt d}+b(z_{ij})
\right).
```

![从 pair 张量投影到每头一个偏置，再与注意力分数相加。两个相同分数在加入偏置后，权重变为四分之一和四分之三。](assets/explainer/attention.png)

在 [PairBiasedAttention.forward][attn] 中，`to_bias` 将每个 $`c_p`$ 维关系向量投影为 $`H`$ 个标量。`permute` 把头轴移到第二位，让偏置与分数都按 $`[B,H,N,N]`$ 索引。固定样本、头和查询 $`i`$ 后，最后一轴 $`j`$ 就是 softmax 的归一化范围。计算出的权重对 value 加权求和，参考代码再将投影结果乘以门控值，交给外层做残差更新。

以 $`B=1,N=1024,c_p=384,H=12`$、两个张量都用 BF16 为例。投影输出只有 24 MiB，原 pair 张量却有 768 MiB。通道数从 384 减到 12，正好相差 32 倍。`permute` 返回共享存储的[视图][views]，改变索引顺序本身无需再分配一份 24 MiB 的数据。

### 条件信息从哪里进入

自适应归一化让时间等条件 $`c`$ 决定各通道的缩放 $`\gamma`$ 与偏移 $`\beta`$。下式中 $`\odot`$ 表示逐元素乘法，具体归一化与门控取决于实现版本。

```math
\mathrm{AdaNorm}(s;c)
=\gamma(c)\odot\mathrm{Norm}(s)+\beta(c).
```

## 两种乘法，差在一个求和下标

### 从 single 写入 pair

每个位置产生两组投影。取位置 $`i`$ 的第一组和位置 $`j`$ 的第二组，按通道相乘，再加到原关系特征上。

```math
u_i=\mathrm{LayerNorm}(s_i),\qquad
a_i=W_a u_i,\quad b_i=W_b u_i,
```

```math
z_{ij}\leftarrow z_{ij}+a_i\odot b_j.
```

[PairUpdate.forward][pair] 中，两组形状为 $`[B,N,c_p]`$ 的输入各插入一个长度为 1 的轴，得到 $`[B,N,1,c_p]`$ 与 $`[B,1,N,c_p]`$。广播相乘后，结果保留 $`i,j`$ 两个位置轴。每个输出格只需要这两个位置的值。

只看一个通道。若 $`b_j=0`$，改变 $`a_i`$ 不会影响乘积。下面两个导数说明了原因。

```math
\frac{\partial(a_i b_j)}{\partial a_i}=b_j,
\qquad
\frac{\partial(a_i+b_j)}{\partial a_i}=1.
```

### 从 pair 更新 pair

原生方法的三角乘法还读取第三个位置 $`k`$。只看一个方向、一个通道，令 $`A_c,B_c`$ 为从 pair 特征投影出的两张矩阵。固定 $`i,j`$，取 $`A_c`$ 的第 $`i`$ 行和 $`B_c`$ 的第 $`j`$ 行做点积。

```math
\Delta z_{ij,c}=\sum_k a_{ik,c}\,b_{jk,c}.
```

![按相同 k 对齐两行数，三个乘积为 0.48、负 0.12 和负 0.30，相加得到 0.06，写入第 1 行第 4 列。](assets/explainer/pairs.png)

图中只保留三个非零项，其和为 $`0.48-0.12-0.30=0.06`$。对所有 $`i,j`$ 重复点积，就得到 $`A_c B_c^\top`$。广播相乘与三角收缩的输出形状相同，只有后者沿 $`k`$ 求和。

[原生模块][supp]还有另一方向、门控、归一化、投影与残差。参考模型只实现了广播相乘和逐对变换。三方信息有助于表示几何关系，具体约束仍需单独检验。

## 长度翻倍，存储增至四倍，运算增至八倍

一个稠密 pair 张量要保存 $`N^2`$ 个位置对。若批量为 $`B`$、每个位置对有 $`c_p`$ 个通道、每个元素占 $`b`$ 字节，它占用的字节数为

```math
M_{\rm pair}=B N^2c_p b.
```

代入 $`B=1,c_p=384,b=2`$，长度 1,024 时有 $`1{,}024^2\times384\times2=805{,}306{,}368`$ 字节，即 768 MiB。长度 2,048 时，两个位置轴各翻一倍，变成 3 GiB。

![同一长度翻倍时，按位置存储增至两倍，按位置对存储增至四倍，按三个位置计算的浮点运算增至八倍。](assets/explainer/scaling.png)

### 第三个因子从哪里来

每个输出格都要沿 $`k`$ 做一次长度为 $`N`$ 的点积。单方向、单通道的稠密矩阵乘法需要 $`N^3`$ 次乘法和 $`N^2(N-1)`$ 次加法。按矩阵乘法常用的计数约定，一次乘加计 2 FLOP，因此常写成 $`2N^3`$。用这个口径，两种长度分别约为 2.147 和 17.180 GFLOP。

**运算量增至八倍，临时存储也要增至八倍吗？** 若把 $`1{,}024^3`$ 个乘积全部存成 BF16，仅这份中间结果就占 2 GiB。矩阵乘法可以边乘边累加，省去这份三维张量。FLOP 计工作量，FLOP/s 计运算速率。实际耗时还取决于数据搬运、缓存和并行效率。

### 读容量曲线时，先看横轴

| 变大的参数 | 它改变什么 | 主要成本 |
|---|---|---|
| `token_width` | 每个位置的表示宽度 | 投影与前馈计算 |
| `pair_width` | 每对位置的关系宽度 | pair 存储与 $`N^2c_p`$ 成正比 |
| `triangle_width` | 三角收缩的中间通道数 | 稠密计算量随 $`N^3c_{\rm tri}`$ 增长 |
| `n_blocks` | 每次主干执行的深度 | 每次前向计算与训练激活 |

原演示中的容量曲线以去噪器参数量为横轴，整套模型还包括自动编码器。酶支架任务上，增加 token 宽度的收益趋缓，小分子结合任务仍有收益。pair 过窄时表现明显下降。这些观察限于图中任务和区间，solve-rate AUC 也不能当作湿实验成功率。可对照[官方架构图][architecture]与[补充材料 Table S13][supp]。

## 三次主干计算，一次状态更新

假设当前生成时间为 $`t`$，这一轮要执行三次主干。第一次读取初始特征，第二次把第一次的结果也读进去，第三次再读第二次的结果。这期间，带噪坐标、潜变量和分子条件保持不变。第三轮结束，输出头才给出速度。

### 把一次 recycling 展开看

用 $`s_0,z_0`$ 表示本步的原始嵌入，上标表示第几轮。进入新时间点时，上一时间点的循环状态清零。

```math
(s_0,z_0)=\mathrm{Embed}(X_t,t,C),
\qquad (s^{(0)},z^{(0)})=(0,0).
```

每轮将上一次得到的两组特征归一化并投影，再加回对应的原始嵌入。用 $`P_s,P_z`$ 表示这两组变换，$`R_t`$ 包含第一轮。轮次标记包含在 $`c_r`$ 中，它可以随轮次改变。

```math
(s^{(r)},z^{(r)})=\mathrm{Trunk}_\theta
\left(s_0+P_s(s^{(r-1)}),\;
z_0+P_z(z^{(r-1)});\;c_r\right),
\quad r=1,\ldots,R_t.
```

![同一个时间点共享三次主干，原始嵌入每轮都可见。训练时梯度通过末轮主干，到前一轮隐藏状态处截断。](assets/explainer/recycling.png)

### 权重共享和梯度截断可以同时成立

三轮使用同一组参数 $`\theta`$，因此主干的参数量保持不变。原生训练会把前几轮的隐藏状态从反向图中分离。末轮依然能读取前几轮算出的数值，损失也能通过末轮更新共享参数。推理时只执行前向计算。

论文中的序列与 motif correspondence 辅助头还有另一处梯度截断。它们读取已经分离的最终 single 特征，辅助损失只更新这些头。

[本地参考模型][trunk] 每轮都从 `x_init` 重新读取 single，仅把归一化后的 pair 传到下一轮。上图画的是[原生 Algorithm S1][supp] 的两路反馈。两种实现都重复使用主干，能跨轮保留下来的信息不同。

## 跨过时间步，模型还记得什么

### 两种反馈传递的对象不同

Recycling 在同一个求解步内传递隐藏特征。另一种机制 self-conditioning 会把对干净状态的估计作为额外输入。用 $`f_\theta`$ 表示输出干净状态估计的函数，一种常见的训练写法如下。

```math
\widetilde X_1=f_\theta(X_t,t,C),
```

```math
\widehat X_1=f_\theta\left(X_t,t,C,
\mathrm{sg}(\widetilde X_1)\right).
```

两次前向读取相同的 $`X_t`$。$`\mathrm{sg}`$ 表示停止梯度，第二次前向可以读取第一次的估计值，反向传播在此处停下。生成时也可以把前一步得到的干净估计带到下一步。读图时，先看回传的量是隐藏特征还是干净估计，再看反馈线有没有跨过求解器。

### 哪一步真正改变了坐标

令 $`v_\theta`$ 表示预测速度。用最简单的欧拉步演示，求解器把速度乘以步长，加到当前状态上。

```math
X_{t+\Delta t}=X_t+\Delta t\,v_\theta(X_t,t,C).
```

在线性插值约定下，同一个速度还可以换算为对终点的估计。

```math
\widehat X_1=X_t+(1-t)v_\theta.
```

两式相差的是乘数。假设一个标量分量 $`X_t=2`$、$`t=0.6`$、$`v_\theta=3`$，步长为 $`0.1`$。求解器走一步得到 $`2.3`$，用同一个速度外推到终点则得到 $`3.2`$。下一步模型会重新估计速度，所以 $`3.2`$ 仍是当前预测。

这里的时间从噪声端 $`t=0`$ 走向数据端 $`t=1`$，没有分子动力学的物理时间单位。真实采样还包含随机项及 TSR 等处理。这个算例只解释两种读数的区别。

### 怎样读一组看起来更好的结果

原演示中，蛋白结合任务的 clustered pass rate 从 1.86% 升至 4.32%，相差 **2.46 个百分点**。对照[补充材料 S3.1.4 至 S3.1.6 和 Table S8][supp]，self-conditioning 使用 100 个求解步、100 次主干调用，recycling 使用 60 个求解步、185 次主干调用。第二组少走了 40 步，却多执行了 85 次主干。这组数据无法单独回答相同计算预算下哪一种方法更好。

## 为什么配置写着 60 步，主干却运行 216 次

沿着本仓库参考模型的默认路径，可以数出三个不同的量。**求解器推进 70 次，模型前向 71 次，主干累计执行 216 次。** 这些数字由源码和整数分配规则推算，未使用 GPU 计时。

![60 个名义步细分为 70 个区间，区间的主干深度之和为 210，末节点另读 6 次，合计 216 次。](assets/explainer/counts.png)

### 先数区间，再数节点

[默认配置][config] 的 60 个名义步中，前 50 个区间保持原样，[最后 10 个区间][tail]各一分为二。于是有 $`50+10\times2=70`$ 个区间。相邻区间共用端点，70 个区间由 71 个节点界定。

采样循环在每个节点调用一次模型。最后的节点已经到达 $`t=1`$，只读取速度范数，状态停在原处。因此两个输出头各运行 71 次，求解器只推进 70 次。

### 再把每次前向内部的循环加起来

[参考实现][budget-code] 采用 $`180/60=3`$ 的平均深度，给 70 个区间分配了 210 次主干计算。[整数分配结果][allocation] 中，深度从 1 到 6 的区间数依次为 15、16、13、11、10、5。用每组的深度乘以区间数，再求和就能复核这个总数。

```math
15+2\times16+3\times13+4\times11+5\times10+6\times5=210.
```

[末节点读数][terminal] 复用最后一个区间的深度 6，日志因此报告 $`210+6=216`$。只数模型调用会漏掉每次前向内部的重复工作，只数区间则会漏掉末节点。

### 三个数字对应三种计数范围

[版本常量测试][tiers] 分别记录了 Diffusers 配置中的深度总和 **180** 和 NIM 中档的 **185** 次主干调用。这里的 **216** 包含本地参考模型的区间细分与末节点读数。三者使用不同的调度或统计范围，不能直接用来比较运行速度。

## 六个距离都相同，为什么仍能分出镜像

把四个有编号的点整体照一次镜子。对程序而言，六对距离构成的数组没有一个元素改变。只读取这组距离的确定性函数，对两个构型必然给出相同的值。要找出丢失了哪条信息，可以从矩阵运算看起。

### 距离留下了什么

对每个点施加相同的正交变换 $`Q`$ 和平移 $`b`$。平移会在两点相减时消去，正交变换保持向量长度。

```math
r_i'=Qr_i+b,\qquad Q^\top Q=I.
```

```math
\|r_i'-r_j'\|=\|r_i-r_j\|.
```

把从第四点出发的三条边作为矩阵 $`E`$ 的三列。它们的内积组成 Gram 矩阵 $`G=E^\top E`$。镜像后，$`(QE)^\top(QE)=G`$。再取行列式，$`\det(G)=\det(E)^2`$，就能看到正负号恰好消失在平方里。

### 有向体积把符号保留下来

固定四个点的顺序。三条边的标量三重积 $`T=\det(E)`$，等于有向四面体体积的六倍。

```math
T=(r_1-r_4)\cdot\left[(r_2-r_4)\times(r_3-r_4)\right].
```

```math
T'=\det(Q)T.
```

![同一组带编号的四点经过整体镜像，六对距离相同，标量三重积反号。压平后四点共面，三重积归零。](assets/explainer/chirality.png)

旋转的行列式为 $`+1`$，镜像的行列式为 $`-1`$。交换任意两个点的编号也会翻转符号，因此比较前必须固定顺序。正负号本身无法直接给出 R/S、L/D 或旋光方向。

这里镜像了整个坐标集合。如果只镜像配体，保持口袋位置不动，跨分子距离通常会改变。交互图中的四点用于说明几何关系，旋转控件只改变观看角度。

## 从有向体积到一条损失曲线

### 怎样把朝向作为输入

原生方法先为指定的四面体或 E/Z 构型构造理想局部几何，再中心化并对齐到当前带噪坐标。令 $`q_a`$ 为理想位置，$`r_{a,t}`$ 为当前坐标，核心对齐问题可写成

```math
(R^*,b^*)=
\arg\min_{R\in SO(3),\,b}\sum_a
\|Rq_a+b-r_{a,t}\|^2.
```

约束 $`R\in SO(3)`$ 要求 $`R^\top R=I`$ 且 $`\det R=+1`$。对齐只能旋转，无法靠一次反射消掉构型差异。理想化减少了参考构象中其他细节的影响。由于一个原子可能属于多个立体中心，原生实现保留多组手性特征。

### 怎样读出方向错误和过度压平

公开实现用参考边长的乘积归一化。分母固定在参考构型，所以预测值 $`\widehat v`$ 可以超出 $`[-1,1]`$。

```math
D=\prod_{a=1}^{3}
\max\bigl(\|r_a^{\rm ref}-r_4^{\rm ref}\|,\;0.01\ {\rm nm}\bigr),
\qquad
\widehat v=\frac{T_{\rm pred}}{D},\quad
v_{\rm ref}=\frac{T_{\rm ref}}{D}.
```

令 $`s`$ 为参考符号，$`m`$ 为所需余量。只有带符号的预测值低于余量时，平方铰链损失才大于零。

```math
s=\mathrm{sign}(v_{\rm ref}),\qquad
m=\min\left(0.2,\frac{|v_{\rm ref}|}{2}\right),
```

```math
\ell_\chi=\left[\max(0,m-s\widehat v)\right]^2.
```

![参考符号为正、余量为 0.2 时，镜像损失约 0.8228，压平为 0.04，原构型为零。](assets/explainer/hinge.png)

四点算例中 $`D=\sqrt2`$，参考值为 $`1/\sqrt2`$。沿曲线向右，从镜像到压平，损失逐渐减小。超过 $`0.2`$ 后曲线保持水平，说明这个损失只要求越过余量，无须精确复原参考体积。

## 四个输出，哪些能收到梯度

假设同一个输入对应两个等概率答案 $`-1`$ 和 $`+1`$，而函数只能返回一个标量 $`a`$。它的平均平方误差为

```math
\mathbb E[(a-Y)^2]
=\tfrac12(a+1)^2+\tfrac12(a-1)^2
=a^2+1.
```

最优预测是 $`a=0`$，恰好落在两个答案之间。这个例子展示了确定性回归的局限。Flow matching 则学习给定噪声状态和时间的局部速度。即便每处使用条件平均速度，从不同初始状态出发的轨迹仍可能形成多峰的终点分布。

### 同一个起点，两种目标

先把四个候选当作彼此独立的标量。用 $`y^*`$ 表示本次真值，$`\ell_k`$ 表示第 $`k`$ 个候选的平方误差。一个目标取平均，另一个只取最小值。

```math
\ell_k=(y_k-y^*)^2,
\qquad
L_{\rm mean}=\frac1K\sum_{k=1}^{K}\ell_k,
\qquad
L_{\rm best}=\min_k\ell_k.
```

当最优候选 $`k^*`$ 唯一时，分别对第 $`k`$ 个输出求导。

```math
\frac{\partial L_{\rm mean}}{\partial y_k}
=\frac{2(y_k-y^*)}{K},
\qquad
\frac{\partial L_{\rm best}}{\partial y_k}
=\mathbf1[k=k^*]\,2(y_k-y^*).
```

右式中的指示函数在 $`k=k^*`$ 时取 1，其余位置取 0。平均目标让每个有误差的候选都向真值移动。最小值目标只把直接梯度传给获选的候选。

![独立标量的教学例中，平均损失让 0.65 移到 0.685，最小损失让它移到 0.79。](assets/explainer/gradient.png)

设距离真值 1 最近的候选为 $`y_2=0.65`$，步长 $`\eta=0.2`$。取平均时，它的梯度为 $`-0.175`$，更新后得到 $`0.65-0.2(-0.175)=0.685`$。只取最小值时，它的梯度为 $`-0.7`$，更新后为 $`0.79`$。这里相差四倍的是这一个输出的位移，训练耗时和收敛速度都无法由此推断。

## 坐标和潜变量必须选中同一行

[补充材料 S4.2][supp] 说明了原生模型的做法。一个干净样本对应四份独立噪声。四个候选共享本次的时间设置 $`(t_x,t_\ell)`$，其中坐标时间与潜变量时间分别独立采样。

用 $`m\in\{x,\ell\}`$ 标记模态，$`u_1^m`$ 为干净目标。第 $`k`$ 个候选在时刻 $`t_m`$ 的状态，以及由预测速度换算的干净估计分别为

```math
u_{t_m}^{m,(k)}
=(1-t_m)\epsilon_m^{(k)}+t_m u_1^m.
```

```math
\widehat u_1^{m,(k)}
=u_{t_m}^{m,(k)}+(1-t_m)v_{\theta,m}^{(k)}.
```

四个候选的干净目标相同，但条件路径速度 $`u_1^m-\epsilon_m^{(k)}`$ 随噪声而变。按 [Table S13][supp] 的约定，$`A_m`$ 对特征维度求和，再按受监督位置的掩码与权重取平均。该模态的核心损失为

```math
L_m^{(k)}=
\frac{A_m\left[\|\widehat u_1^{m,(k)}-u_1^m\|^2\right]}
{(1-t_m)^2+10^{-5}}.
```

分母补偿接近终点时干净状态误差的缩小。代回线性路径后，速度平方误差前还保留 $`(1-t_m)^2/[(1-t_m)^2+10^{-5}]`$ 这个因子。稳定项会在靠近终点时影响权重。

### 先沿模态轴求和，再沿候选轴取最小值

```math
k^*=\arg\min_{k=1,\ldots,4}
\left(L_x^{(k)}+L_\ell^{(k)}\right),
\qquad
L_{\rm explore}=L_x^{(k^*)}+L_\ell^{(k^*)}.
```

![四行合计依次为 1.20、0.75、1.00、1.50。坐标一列的最小值 0.20 与潜变量一列的最小值 0.10 在不同行，只有 0.75 是能取到的最小合计。](assets/explainer/exploration.png)

这是一组独立的双模态算例。把损失排成 $`[B,4,2]`$，先加每一行的两列得到 $`[B,4]`$，再为每个样本选一行，得到 $`[B]`$。把不同候选的两列最小值相加，会得到没有任何一行实现的 $`0.30`$。选择只针对这里的 flow 损失，完整训练还有辅助项。

## 梯度在哪里停下

### 直接梯度为零，下一次输出仍可能变化

上一节的选择决定了哪个输出直接收到梯度。模型的各个候选共享参数 $`\theta`$。设 $`J_j`$ 为输出 $`y_j`$ 对参数的雅可比矩阵。在一次足够小的普通梯度下降更新中，另一个候选的变化可近似写成

```math
\Delta y_j\approx
-\eta J_jJ_{k^*}^{\top}
\nabla_{y_{k^*}}\ell_{k^*},
\qquad J_j=\frac{\partial y_j}{\partial\theta}.
```

从右向左读。先把选中输出的梯度传回共享参数，再看这次参数更新怎样影响另一个输出。乘积 $`J_jJ_{k^*}^{\top}`$ 描述两个输出对参数变化的响应有多大重叠。如果它在当前梯度方向上为零，第 $`j`$ 个输出的一阶变化也为零。若两个输出都依赖同一个标量参数，导数又同为 1，它们就会一起变化。

例如，令 $`y_1=\theta`$、$`y_2=\theta+1`$。若只有 $`y_1`$ 收到直接梯度，参数从 $`0.2`$ 变到 $`0.3`$，那么 $`y_2`$ 也从 $`1.2`$ 变成 $`1.3`$。独立标量图里其他点保持不动，是因为图中的每个点各有一个独立参数。

### 读到 detach 时，先看谁拿到了返回值

在参考实现的 [losses.py][log] 中，`term` 分成两条路径。原始张量进入 `terms`，参与求和。`term.detach()` 只用于把一个数写进日志。随后 [train.py][backward] 对总损失调用 `backward()`，原始张量仍在反向图中。

![同一个损失项一支进入求和与反向传播，另一支分离为仅供日志读取的数值。](assets/explainer/branch.png)

对比原生 recycling，那里分离的是下一轮要读取的隐藏特征，梯度确实会在轮次之间停下。两处都能看到 `detach`，理解差别的关键是沿着返回值找到下一个使用它的操作。

### 候选数量还能说明什么

正式发布的训练设置为 $`K=4`$。交互图提供 $`K=8`$ 供比较。若固定模型并独立采样，每次命中某事件的概率为 $`p`$，则 $`1-(1-p)^K`$ 是至少命中一次的概率。它无法直接说明覆盖了多少种模式，或预测实验成功率。相关理论见 [Flow Matching 原论文][flow-matching]。

## 在仓库里找到对应的计算

以下对照以 [digital-bio 的 15b0bd3 版本][repo] 为准。链接指向具体行。前文按论文解释各项机制，本仓库的缩小版模型实现了其中一部分。

| 机制 | 参考实现入口 | 代码中可以确认的行为 |
|---|---|---|
| Pair 偏置 | [`attention.py`][attn] | 按头加入关系偏置，输出带门控。此处没有原生方法中的查询与键归一化 |
| Single 写入 pair | [`PairUpdate`][pair] | 两路投影广播相乘，再逐对变换 |
| 三角乘法 | [`PairUpdate`][pair] | 此处没有沿第三个位置 $`k`$ 的矩阵收缩 |
| 循环反馈 | [`transformer.py`][trunk] | 每轮重置 single，仅把归一化后的 pair 传入下一轮 |
| 循环训练 | [`train.py`][train] | 固定 `recycle_depth=1`，没有原生多轮训练下的末轮反向路径 |
| 干净状态估计 | [`losses.py`][loss] | 用掩码计算重建损失，未采用原生损失的时间倒数权重 |
| 四候选选择 | [`train.py`][train] | 每个样本、每种模态只有一份噪声，没有四候选联合最小损失选择 |
| 立体化学 | [`geometry.py`][geom] 与 [`losses.py`][steric] | 用主链 Cα 二面角等做几何评价，另有空间冲突惩罚。没有原子级手性输入及四面体体积损失 |
| 生成时间 | [`sampler.py`][terminal] 与 [`scheduler.py`][scheduler] | 从 $`t=0`$ 的噪声端走向 $`t=1`$ 的数据端。本地调度公式属于重构 |

### 手性约束的适用范围

[手性特征][chirality-code]和[有向体积损失][volume-code]有各自的适用范围。后者只计入满足坐标监督条件且 $`|v_{\rm ref}|\ge0.1`$ 的原子化配体四面体。四个顶点可由四个重原子邻居组成，或由三个重原子邻居加中心组成。损失曲线省略掩码、批次平均和训练权重。

[补充材料 S2.1.3][supp] 未直接加入 E/Z 损失，相关信息由几何特征等路径提供。单项损失无法验证键长、键角、结合能力或可开发性。PoseBusters 检查几何合理性，实验结合能力需要独立证据。

### 选一个问题回到代码

若要核对 216 次主干调用，从[默认配置][config]读到[区间预算][budget-code]，再到[末节点][terminal]和[最终日志][counter]。若要核对损失如何参与反向传播，沿着[模态损失的求和][log]走到[反向传播][backward]。

已有实测数据见[演示摘要](demo_summary.md)和[运行结果](results.md)。[复现范围](reproduction_notes.md)、[方法记录](method.md)与[官方权重运行记录](laptop_16gb.md)分别说明各自采用的实现和条件。

## 怎样比较两次运行

| 预算 | 计算发生在哪里 | 能回答的问题 |
|---|---|---|
| 训练候选数 $`K`$ | 同一训练样本对应多份噪声 | 哪条候选贡献当前探索损失 |
| 每步循环轮数 $`R_t`$ | 同一输入多次通过共享主干 | 每个时间点执行了多少轮计算 |
| 推理候选数或分支数 | 生成并评估多条轨迹 | 总共检查了多少条轨迹 |

对一条轨迹，若每个区间都执行一次输出头和求解器，前向工作量可以近似分成以下几部分。最后的 $`C_{\rm readout}`$ 单独计入可选的末端读数，$`C_{\rm decode}`$ 表示可选的解码成本。

```math
C_{\rm trajectory}\approx
\sum_{t}\left(R_t C_{\rm trunk}+C_{\rm heads}+C_{\rm solver}\right)
+C_{\rm readout}+C_{\rm decode}.
```

比较运行时间时，还要说明长度、批量、数值精度、硬件和计时范围。多分支搜索还会发生评分与重折叠等额外开销。若关心单位算力的产出，可以同时报告总 GPU 小时、独立通过的结构数与评分成本。几何评分不能替代实验验证。

### 一个核对结果的例子

观察到 pair 张量占 768 MiB 时，可以根据形状和元素宽度复算。若观察到整次运行的显存峰值恰好也是 768 MiB，还需要知道当时哪些张量同时存活、哪些视图共享存储，以及统计的是已分配内存还是分配器保留的内存。这也解释了为什么显存监控读数会高于单个张量的大小。参见 [PyTorch 的显存统计说明][memory]。

## 参考资料与版本

- [Corley 等，Biomolecular design through latent reasoning with RFD4-Proteina][paper]。原论文主文。
- [原始补充材料][supp]。立体化学见 S2.1.3，主干结构与循环见 S3.1、Algorithm S1 和 Table S8，探索训练与目标函数见 S4.2、Table S12 和 Table S13。
- [官方交互架构图][architecture]展示模型各层与张量轴的关系，网页会随版本更新。
- 上游实现的[手性特征][chirality-code]和[有向体积损失][volume-code]固定在 `f9c7483` 版本。
- [Lipman 等，Flow Matching for Generative Modeling][flow-matching]。条件路径与边际向量场见第 3.1 至 3.2 节。
- PyTorch 文档中的[张量视图][views]、[梯度分离][detach]和[显存统计][memory]分别说明本文涉及的存储与梯度语义。

[paper]: https://doi.org/10.64898/2026.11.12.766037
[supp]: https://www.biorxiv.org/content/biorxiv/early/2026/11/15/2026.11.12.766037/DC1/embed/media-1.pdf?download=true
[architecture]: https://rfd4-proteina.org/latest/architecture/index.html
[chirality-code]: https://github.com/RosettaCommons/RFD4-Proteina/blob/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/src/rfproteina/transforms/chirality_feature.py
[volume-code]: https://github.com/RosettaCommons/RFD4-Proteina/blob/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/src/rfproteina/flow_matching/signed_volume_loss.py
[flow-matching]: https://arxiv.org/html/2210.02747v2#S3.SS1
[repo]: https://github.com/tianjingsteve123/digital-bio/tree/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/
[attn]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/attention.py#L155-L205
[pair]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/attention.py#L360-L382
[trunk]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/transformer.py#L339-L370
[config]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/config.py#L286-L287
[budget-code]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/sampler.py#L386-L406
[allocation]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/sampler.py#L138-L184
[terminal]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/sampler.py#L455-L500
[tiers]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/tests/test_constants.py#L173-L193
[counter]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/sampler.py#L537-L544
[log]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/losses.py#L189-L208
[backward]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/train.py#L576-L587
[train]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/train.py#L539-L562
[loss]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/losses.py#L112-L157
[geom]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/geometry.py#L390-L444
[steric]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/losses.py#L237-L258
[scheduler]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/scheduler.py#L207-L292
[views]: https://docs.pytorch.org/docs/stable/tensor_view.html
[detach]: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html
[memory]: https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management
[tail]: https://github.com/tianjingsteve123/digital-bio/blob/15b0bd3e90592733a614cb3dfdacd0c9d77cf537/rfd4-proteina/src/rfd4lab/model/config.py#L107-L113
