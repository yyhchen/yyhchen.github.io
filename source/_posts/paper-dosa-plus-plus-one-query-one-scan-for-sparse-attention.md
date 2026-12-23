---
title: "Paper精读｜DoSA++: One Query, One Scan for Sparse Attention"
date: '2026-12-23T14:24:30+08:00'
updated: '2026-12-23T14:24:30+08:00'
paper_reading: true
tags:
- Paper精读
- 稀疏注意力
- 推理加速
- 模型架构
categories:
- 模型架构与推理效率
- Paper
banner_img: /img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_02dc7fcbf668ac6c46a96fce9ec97578d9f70df4286f5c511b2711e369ade49c.png
banner_img_height: 30
excerpt: "把 DSA 索引器「每个 key 对 H 个头各算一次点积、按 ReLU 门控加权」折叠成「每个 query 一次点积」，再让四个相邻 query 用全局/局部两套方向共享候选：三个模型 1M 上下文下索引器加速 14.17×–17.50×、TTFT 降 2.72×–6.04×，原生 top-K 平均召回 >99.5%。撑住召回的是「折叠会漏、邻居捡回」的互补结构——单看折叠方向，原始分排第一的 key 也可能被筛掉。"
math: true
---

# Paper精读｜DoSA++: One Query, One Scan for Sparse Attention

> [!abstract] 一句话结论
> 把 DSA 索引器「每个 key 对 H 个头各算一次点积、按 ReLU 门控加权」折叠成「每个 query 一次点积」，再让四个相邻 query 用全局/局部两套方向共享候选：三个模型 1M 上下文下索引器加速 <span class="mark-number">14.17×–17.50×</span>、TTFT 降 <span class="mark-number">2.72×–6.04×</span>，原生 top-K 平均召回 ><span class="mark-number">99.5%</span>。撑住召回的是<span class="mark-strong">「折叠会漏、邻居捡回」的互补结构</span>——单看折叠方向，原始分排第一的 key 也可能被筛掉。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：DoSA++: One Query, One Scan for Sparse Attention
> - **链接**：[https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attention](https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attention)
> - **arXiv**：无 arXiv 编号（alphaXiv-only technical report，2026-12-22）
> - **作者**：Taosong Fang, Zhixin Pan, Fanxu Meng（共同一作；Fanxu Meng 为通讯作者）
> - **机构**：Dots Studio, Xiaohongshu Inc. / Beijing Institute of Technology
> - **代码**：https://github.com/llm-sys/flash-indexer
> - **日期**：2026-12-22
> - **阅读范围**：正文 §1–§7 + 附录 A–D 全文；Fig. 1–7、Table 1–9（16 页 PDF）

---

## 1️⃣ 论文想解决什么问题

DSA（DeepSeek Sparse Attention）的索引器（lightning indexer）要在每个 query 的可见前缀里挑出 top-K 个 key，注意力才只在这 K 个 key 上算。它的账很直白：对 N 个 token，注意力最多算 $N K$ 对 query–key，索引器却要给每个 query–key 对在 H 个 head 上各算一次点积，合计 $N(N+1)/2 \cdot H$ 次。论文把这笔账量到 GPU 上：1M token 时索引器占 GLM-5.2 prefill GPU 时间的 <span class="mark-number">73.0%</span>、DeepSeek-V3.2 的 <span class="mark-number">90.8%</span>——<span class="mark-strong">找 key 已经贵过用 key</span>。

拿一个具体 query 走一遍：前缀 1M 个 key、64 个 head、每个 head 128 维；按式 (1)，每个 key 要先算 64 个 128 维点积、过 ReLU 门，再按带符号权重汇总。仅一个 query 就要对 1M 个 key 各做一次全 head 打分。真正贵的是「每个 key × 每个 head」这一步，不是 top-K 之后的注意力。

已有两条修补都只走到一半。<span class="mark-entity">DoSA</span>（Meng and Fang, 2026）用认证上界（certified upper bound）剪掉不可能进 top-K 的 key：负权 head 先用三角不等式合成一条方向，正权 head 逐个打分、其余用 residual 范数包住，因此能给出严格上界，代价是每个 key 往往要算好几次点积。上界还偏松：Figure 1(a) 的四头玩具（权重 $(1,1,-1,-1)$、单位尺度、9 个 key）里，DoSA 合并后两个 head 仍需 3 次点积，key 3、4、8、9 的原始分低于阈值 $\tau$，上界却高过 $\tau$，一个也剪不掉。<span class="mark-entity">LISA</span>（Pan et al., 2026）的线性预测反过来只算一次点积，但它把门控当常数：当 $w_h<0$ 且 $x_{hi}<0$ 时，ReLU 本该给 0，线性式却贡献 $a_i w_h x_{hi}>0$，把负点积变成正奖励。后果同样落在 Figure 1 里：折叠后 key 5 的原始分排第一，预测分数却跌到阈值 $\theta$ 以下。

论文要回答的是：能不能让每个 key 只算一次点积，还保住 top-K 的召回？ 答案押在两头：把 H 个头折成一个方向；不让任何 query 单独承担折叠的漏检。后面会反复回到这个四头玩具——4 个 head、权重 $(1,1,-1,-1)$、原始分第一的 key 5 被折叠筛掉——看它怎么被邻居救回。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **门控是 key 的条件函数，但可以按高分样本平均**：同一激活模式的 key 共享一个打分方向 $g_i$；用高分探针估计每个 head 的激活频率 $\hat p_h$，把 H 个头折成 $\tilde{\mathbf q}$ 一个向量，一次点积近似 $g_i$。
> 2. **折叠只保证「在探针尾部上平均最优」，不保证不漏**：漏掉的高分 key 交给同组相邻 query 的另一个方向补——global 与 local 用不同粒度拟合，候选在四个 query 之间共享。
> 3. **一次扫描 + 一次共享 gather 是算法与 GPU 的联合约束**：每个 query 只扫一遍并同时产 keep-bit，按位 OR 决定要共享加载的 key；一次加载服务四个 query 的 4H 个头重排。

### 洞察一：门控是 key 的函数，不能当常数

每个 head 的门 $A_{hi}=\mathbf 1[x_{hi}>0]$ 把 key 空间切成两个半空间；激活模式相同的 key 共享同一个打分方向 $g_i=\sum_h w_h A_{hi}\mathbf q_h$，分数就是 $a_i g_i^\top \mathbf k_i$（式 3）。要精确知道一个 key 的激活模式，仍得算完 H 个点积——这正是想省掉的开销。作者的转向是：高分 key 的激活模式在统计上集中，取一小撮探针 key、算原始分、只保留高分那一段尾部，用它们的平均方向当 $\tilde{\mathbf q}$。在 Figure 1(b) 的四头玩具里，四个探针上最后一个 head 只在其中一个激活，$\hat p_4=0.25$，它在折叠查询里的权重就从 1 缩到 0.25——负权 head 的虚假奖励也被一并压小。这个「按激活频率折权重」很便宜：只要一次点积的扫描，而不需要每个 key 的 H 次。

![Figure 1：四头查询的两种筛选——(a) DoSA 的认证上界要 3 次点积，(b) DoSA++ 折叠成 1 次，但 key 5 会跌破阈值](/img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_02dc7fcbf668ac6c46a96fce9ec97578d9f70df4286f5c511b2711e369ade49c.png)

*图注：权重 $(1,1,-1,-1)$、单位尺度；粉色菱形为原始分数，蓝色空心圆为代理分数，横线/竖线为上界与阈值。黄色柱是 key 5：原始分排第一，在 (b) 的折叠查询下代理分跌破 $\theta$，留给 Figure 2(b) 的相邻 query 捡回。*

### 洞察二：折叠的漏，用邻居的两种粒度补

折叠方向是在「探针尾部」上、最小化均方距离的最优平均（命题 1），它天生只对平均模式负责。图 2(a) 给了一个具体反例：一个长前缀里，四个最高分探针全落在第二段 $B_2$，于是全局折叠押在 $B_2$ 的方向上，其余段的高分 key 就被代表错了。作者的办法不增加扫描次数：把四个相邻 query 编一组，前两个用全局折叠（整个可见前缀一个方向），后两个用局部折叠（把前缀切成 $L=4$ 段，每段各拟一个方向；即每个 local query 同时带 4 条分段方向）。四个 query 共享在公共可见前缀内的候选提案——只有 $r_3$ 提议的 key 5，也能进入 $r_1$ 的候选集并由 $r_1$ 用自己的多 head 分数重新排序。这里的共享不是「投票」：每个 query 仍用自己的原始分数做终选，提案只会扩大候选，不会替它改分。

### 洞察三：两种数据复用一个朝外、一个朝内

screening 阶段是「一个折叠 query 服务很多 key」；refinement 阶段相反，是「一个 gather 上来的 key 服务四个 query 的 4H 个头」。两端由一张 keep-bit 位图接起来：阈值比较每位产一个 0/1，四个 query 的行打包后按位 OR，哪一列有 1 就共享加载哪个 key。这个账在 §4.2 说得很具体：一个 key 被 $c$ 个 query 提议时，共享比四次独立重排省下 $c-1$ 次 gather，代价是补算 $4-c$ 次 multi-head 分数；$c=4$ 时一次加载顶四次，$c=1$ 时另外三个 query 白得一次重算机会（也是捡回漏检的机制）。<span class="mark-strong">这套设计省的不是「少算」，而是把同一份数据算一次给四个 query 用</span>——这一点决定了它只在 head 多、query 长时划算。

> [!ed-quote] 这套设计真正的取舍
> 单看折叠方向，它只是探针尾部的均方平均，离群 key 必漏；使 99% 召回成立的是四个 query 共享候选后的二次重排。收益是把 H 次点积换成 1 次、把 4 次 gather 换成 1 次；成本是固定的 2g2l 配额和那一类「原始分第一却漏掉」的 key。

---

## 3️⃣ 方法解读

这一节按「索引器是什么 → 怎么折叠 → 怎么共享 → GPU 上怎么跑」拆。四头玩具在每一步都能对上号。

### 组件1：多 head 门控索引器（式 1）

先看它是什么。DSA 给每个 query 出 H 个 head 向量 $\mathbf q_h\in\mathbb R^D$ 和带符号权重 $w_h$；每个可见 key $i$ 有向量 $\mathbf k_i$ 与正尺度 $a_i$。单个 head 的点积 $x_{hi}=\mathbf q_h^\top\mathbf k_i$，门 $A_{hi}=\mathbf 1[x_{hi}>0]$，key 的总分 $s_i=a_i\sum_h w_h A_{hi}x_{hi}$。注意力只在 $s$ 的 top-K 上做。

为什么需要它。没有门，负权 head 对任何 key 都无差别地贡献负分——LISA 的偏差就出在这里。有了门，负权 head 只在与该 key 方向一致时才起作用，等于一个「按 key 开关」的符号。问题是这个开关要按 key 算：H 个 $\mathbf q_h$ 都要和 $\mathbf k_i$ 点积，M 个 query、N 个 key 就是 $M N H D$ 次乘加；论文实测 1M 时它占 prefill 的七到九成。

怎么做。就是式 (1)：每个 head 算点积 → ReLU → 乘 $w_h$ 求和 → 乘 key 尺度 $a_i$。训练好的索引器向量与权重存 FP8，$a_i$ 等 scale 存 FP32（附录 B）。

它的代价。逐 key 的 H 次点积就是全部开销；省钱必须从「H 次」里省。DoSA 的上界、LISA 的线性化、本文的折叠，都是在这个位置动刀。

### 组件2：查询折叠（Query Folding，式 3–5）

先看它是什么。把每个 key 的 H 个 head 合成为一条方向 $g_i=\sum_h w_h A_{hi}\mathbf q_h$，分数写成 $s_i=a_i g_i^\top\mathbf k_i$。折叠用一个 $\tilde{\mathbf q}$ 代替 $g_i$：$\tilde{\mathbf q}=\sum_h w_h\hat p_h\mathbf q_h$，其中 $\hat p_h$ 是在高分探针上的经验激活频率。

为什么需要它。知道 $g_i$ 要先把 H 个门都算出来；而折叠只用一次点积。作者估计的是「高分 key 群体平均长什么样」：在一组探针 key 上算原始分，取分数最高的 2% 作为上尾校准集 $T$，$\hat p_h$ 就是 $A_{hj}$ 在 $T$ 上的均值。命题 1 说明这样得到的 $\tilde{\mathbf q}$ 恰好是 $T$ 上所有 active 方向 $g_j$ 的均方最近点：$\frac1\lvert T\rvert\sum_{j\in T}\lVert g_j-v\rVert^2$ 在 $v=\tilde{\mathbf q}$ 处最小，代价等于 $v$ 到均值的距离平方。这是个干净的「平均方向」论证，不是保证。

怎么做。探针怎么取写在附录 A：全局预测取 512 个等距行；局部预测把可见前缀分四段、每段 512 个 strata，每层抽一个 token，共 2,048 个探针；每个 fit 取 $\lceil 0.02m\rceil$ 个最高分（含并列）；随机种子 2027。得到 $\tilde{\mathbf q}$ 后，扫描时每个 key 只算 $\tilde s_i=a_i\tilde{\mathbf q}^\top\mathbf k_i$。

它的代价。探针本身要按原式打分：H 个 head × 每个探针一次点积。按式 (8)，H=64、$m_a=512$、L=4 时，平均每个 query 的 gate 估计要 $64\times512\times2.5=81\,920$ 次点积——在 1M 扫描（约 $10^6$ 次）面前只占 8%，但在 32K 前缀上已经超过扫描本身（约 32K 次），这解释了为什么 kernel 加速在短上下文接近 1×、到 1M 才涨到十几倍。另一个代价是偏差：$\tilde{\mathbf q}$ 只对探针尾部的最优，像 key 5 这种「激活模式罕见但原始分第一」的 key 会被系统性低估，必须靠邻居补。

### 组件3：全局/局部互补与候选共享（式 6–7）

先看它是什么。四个相邻 query 一组：前两个跑全局折叠（整条可见前缀一个方向），后两个跑局部折叠（每条可见前缀切 $L=4$ 段，每段一条自己的方向 $\tilde{\mathbf q}_r^{(b)}$）。每个 query 另外估计一个目标提案数 $B$ 对应的截断 $\theta_r$（从第二组代理分样本做 512 桶直方图，$m_r=4\,096$ 个位置），扫描时凡代理分 $\ge\theta_r$ 的非 seed key 进提案集 $P_r^+$；单 query 提案上限 $C_{\max}=16\,384$，超了按式 (10) 等距抽稀。最后在共同可见前缀 $V$ 内共享：$C_r=P_r^+\cup(V\cap\bigcup_{t\ne r}P_t^+)$。

为什么需要它。图 2(a) 的四个最高分探针全挤在 $B_2$：一个全局方向代表不了每段的模式。局部折叠给每段一条独立方向，但代价是每段单独探针、单独拟方向；于是让一半 query 跑全局、一半跑局部，组内共享提案——不需要为「覆盖每段」而让每个 query 都做 4 次拟合，也用不着额外扫描。这就是 key 5 能被救回的机制：$r_3$ 用局部方向提议了它，$r_1$ 的候选集里因此多了它。

怎么做。先拿 seed 集合 $S=12\,288$ 个 key 算原始分，对每个 query 取 $B_r=\mathrm{TopK}_{s_r}(S)$ 与阈值 $\tau_r=\min_{j\in B_r}s_{r,j}$；再扫全部可见 key 得提案，组内共享成 $C_r$；最后只对 $C_r$ 中越阈值的 key 算原始多 head 分并并入 top-K：$O_r=\mathrm{TopK}_{s_r}(B_r\cup\{i\in C_r:s_{ri}\ge\tau_r\})=\mathrm{TopK}_{s_r}(S\cup C_r)$。每个 chunk 的 seed 由最多 1,536 个近期 query 投票、跨张量并行 rank 汇总取前 12,288 个（并列按 key index）；解码时每层缓存前三个 query 的投影 head、权重与因果端点，四个 query 共享候选。

它的代价。固定 2 全局 + 2 局部的配额：GLM-5.2 上全局单独就能拿回 99.87%（1M），局部带来的增量很小；DeepSeek-V3.2 上则相反——12K 预算下全局单独 90.31%，均分后 98.91%。配比不是免费的最优解，而是模型相关的调参。局部查询每个要走 4 条方向，平均 gate 探针数从 1,280 涨到 1,664（+30%）。另外只有四个 query 都能看见的 key 才能共享（$V$ 的限定），短前缀和 chunk 交界处的候选覆盖会弱一些。

![Figure 2：全局与局部预测覆盖不同的 key，四个 query 共享一次 gather](/img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_4aa6511f989e8d94c108aecf11969a772e7d490ed773169b2146ba461c4d42c5.png)

*图注：(a) 柱高为探针分数、彩色格为 active head，全局探针（圆圈）集中在 $B_2$，局部拟合则从每段取探针（菱形）；(b) 每个 query 只扫一遍，只有 $r_3$ 提议 key 5（金色），四个 query 共享一次 gather。*

### 组件4：GPU 上的折叠扫描与共享重排（图 3）

先看它是什么。一次 query group 的计算被拆成两段：扫描用 FP8 矩阵乘把折叠 query 乘到 key tile 上、同时出 keep-bit；重排按位图把被提议的 key gather 一次，然后对四个 query 的 4H 个 head 一起算原始分。

为什么需要它。screening 的错位在「一个 query 对很多 key」，refinement 的错位在「一个 key 对很多 query」；如果不做位图和共享，同一个 key 会被每个 query 各自 gather 一次。作者把两段流水接在一张 bit 位图上：一位 triggered 就共享加载该列（图 3(a)），一个 key 被 $c$ 个 query 提议时省 $c-1$ 次 gather；四个 query 的行打包后按位 OR，决定要 gather 的联合列集合 $U$。

怎么做。扫描在 TMA（Tensor Memory Accelerator）生产 warp、Tensor Cores、消费 warp 间流水：生产者把 key tile 搬进 shared memory，Tensor Cores 用 folded query 乘当前 key tile，消费 warp 同时把上一块分数缩放并与每个 query 的 cutoff 比较（query 的缩放并入 cutoff，保留一列一个 key scale）；每位比较产一个 bit，掩掉不可见 key，四个 query 打包，每行 cap 后按位 OR。重排把 $U$ 按块（每块至多 128 个 key）gather，算 $X_U=Q_{\text{group}}K_U^\top\in\mathbb R^{4H\times|U|}$；每个 query 用自己的 H 行还原门控 $A_{hi}$、按式 (1) 组出原始分，越 $\tau_r$ 的写进 5 字节记录（20-bit key index + 20-bit monotone score code）。解码时靠按 code 排序与 rank 所在桶重算找 top-K。

它的代价。对「没提议该 key」的 query 也要补算它的 H 个头，即 $4-c$ 次重算；4 个 query 的分组与 128-key 块大小是硬件相关的选择；局部 query 要在段边界替换 FP8 tile 的对应行；位图/记录格式的位宽都是定死的。这些细节都写在附录 A，且作者声明 GPU kernel 用了 AI 助手调优（AI Use）——可复现性因此依赖于 `llm-sys/flash-indexer` 的实现。

![Figure 3：一次提案服务多个 query——折叠扫描流水与共享 refinement 记录](/img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_c71262761212f8318ffac724700c5a4b59353dc483a5996499f059deee27c9f1.png)

*图注：(a) TMA / Tensor cores / SIMT 三级流水重叠 key 搬运、点积与阈值比较，第 5 列唯一的 1（$r_3$）触发一次共享加载；(b) 加载上来的 $\mathbf k_5$ 供四个 query 重排原始多 head 分，$r_1$ 与 $r_3$ 的记录越过各自 $\tau_r$，写入最终 top-K。*

### 组件之间怎么连

回到开头的四头玩具（权重 $(1,1,-1,-1)$、9 个 key、key 5 原始分第一），完整走一遍：

1. **Seed 与阈值**：先从 12,288 个 seed key 算原始分，定出各 query 的 $\tau_r$ 与 seed top-K $B_r$。
2. **探针校准**：取探针（全局 512 / 局部 4×512），算原始头分，取上尾 2% 得 $\hat p_h$ 和 $\tilde{\mathbf q}$；四个头折成一个方向。
3. **连续扫描**：每个 query 对每个可见 key 只算一次 $\tilde s_i$（一次点积），与 $\theta_r$ 比较；超过阈值的记入 $P_r^+$。玩具里 key 5 的代理分跌破 $\theta$，被 $r_1$ 漏掉；$r_3$ 用另一条局部方向把它提进 $P_3^+$。
4. **共享与位图**：$r_1$ 的候选集取 $P_1^+\cup(V\cap P_3^+)$，拿到 key 5；四行 keep-bit 打包、按位 OR，第 5 列有 1，触发一次共享 gather。
5. **重排**：gather 上来的 key 5 在 $X_U$ 里对四个 query 的 4H 个头各算一次原始分；$r_1$ 与 $r_3$ 的分数都过 $\tau$，写进最终 top-K。其余 $r_2$、$r_4$ 没过，不写记录。

### 关键公式与推导

**公式一：索引器分数（式 1）**

$$
x_{hi}=\mathbf q_h^\top\mathbf k_i,\quad A_{hi}=\mathbf 1[x_{hi}>0],\quad s_i=a_i\sum_{h=1}^{H}w_h A_{hi}x_{hi}
$$

符号：$\mathbf q_h$ 是第 h 个 head 的 query（D 维），$\mathbf k_i$ 是第 i 个 key，$w_h$ 可正可负，$a_i>0$ 是 key 尺度，$A_{hi}$ 是 ReLU 门。$s_i$ 是进入 top-K 的分数。

> 人话：每个 head 先算一次点积，正了就开门、按 $w_h$ 记分，$a_i$ 把 key 的尺度领出来；门是 key 自己的，不是常数。

**公式二：DoSA 的认证上界（式 2）**

$$
\sum_{h:\,w_h<0} w_h A_{hi}x_{hi}\le -A_{\star i}x_{\star i},\qquad \mathbf q_\star=\sum_{h:\,w_h<0}\lvert w_h\rvert\,\mathbf q_h
$$

符号：$\mathbf q_\star$ 把全部负权 head 压成一条方向；$x_{\star i}=\mathbf q_\star^\top\mathbf k_i$、$A_{\star i}=\mathbf 1[x_{\star i}>0]$。负权项被上界包住后，正权 head 还需逐个打分；每多一条方向，多花 N 次点积。

> 人话：ReLU 的次可加性让「先合再算」永远大于等于「各自算」，这就是安全上界的来源；合得越多省得越多，上界也越松。

**公式三：折叠查询与命题 1（式 3–5）**

$$
g_i=\sum_{h=1}^{H}w_h A_{hi}\mathbf q_h,\qquad s_i=a_i\,g_i^\top\mathbf k_i
$$

$$
\tilde{\mathbf q}=\sum_{h=1}^{H}w_h\hat p_h\mathbf q_h,\qquad \hat p_h=\frac{1}\lvert T\rvert\sum_{j\in T}A_{hj}
$$

$$
\frac{1}\lvert T\rvert\sum_{j\in T}\lVert g_j-v\rVert^2
=\frac{1}\lvert T\rvert\sum_{j\in T}\lVert g_j-\tilde{\mathbf q}\rVert^2+\lVert\tilde{\mathbf q}-v\rVert^2
$$

推导：把 $g_j$ 的求和互换得 $\tilde{\mathbf q}=|T|^{-1}\sum_{j\in T}g_j$；再展开 $g_j-v=(g_j-\tilde{\mathbf q})+(\tilde{\mathbf q}-v)$，交叉项求和为零（因为 $\sum (g_j-\tilde{\mathbf q})=0$），于是第二项只剩 $\lVert\tilde{\mathbf q}-v\rVert^2$。

> 人话：折叠方向就是上尾这组 active 方向的质心；它对「平均方向」最优，离群 key 的误差不会被这项惩罚。

**公式四：候选共享与重排（式 6–7）**

$$
C_r=P_r^{+}\cup\Big(V\cap\bigcup_{t\neq r}P_t^{+}\Big)
$$

$$
O_r=\operatorname{TopK}_{s_r}\Big(B_r\cup\{\,i\in C_r: s_{r,i}\ge\tau_r\,\}\Big)
=\operatorname{TopK}_{s_r}(S\cup C_r)
$$

符号：$P_r^+$ 是 query r 自己提案的 key 集；$V$ 是四个 query 都看得见的 key 集；$B_r=\mathrm{TopK}_{s_r}(S)$；$\tau_r$ 是 $B_r$ 中最低的原始分。第一个等号把邻居提案并进来，第二个等号说明重排等价于在 seed 加共享候选上重新选 top-K。

> 人话：$\theta_r$ 决定「扫到多少 key 值得向上提」，$\tau_r$ 决定「值得写进结果几条」；代理分只管把候选叫进来，最终排序仍用原始多 head 分。

**公式五：乘加成本账本（式 8）**

$$
\text{work}=MD\Big(
\underbrace{Hm_a\tfrac{1+L}{2}}_{\text{gate estimation}}
+\underbrace{m_r}_{\text{cutoff}}
+\underbrace{\bar N-S}_{\text{scan}}
+\underbrace{HS}_{\text{seeds}}
+\underbrace{H\bar C}_{\text{refinement}}
\Big)
$$

符号：M 个 query、D 维；$m_a$ 每个 fit 的探针数（512）；L 是局部段数（4）；$m_r=4\,096$；$\bar N$ 平均可见 key 数；S=12,288；$\bar C$ 平均共享候选数。半全局半局部时，平均 gate 探针数是 $m_a(1+L)/2$。

> 人话：这份账把「省」写在明面上——扫描项每个 key 只需 1 次乘加（原来 H 次）；但探针、阈值、seed、重排各有一笔，短上下文时探针与重排是主成本。

---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型与规模**：<span class="mark-entity">GLM-5.2</span>（32 heads；21 层算索引、57 层复用）、<span class="mark-entity">dots3-note Preview</span>（64 heads；13 个 sparse global 层与 33 个 sliding-window 层交替）、<span class="mark-entity">DeepSeek-V3.2</span>（64 heads；61 层全算索引）。$D=128$，$K=2\,048$。索引器向量与权重 FP8、scale FP32。
- **基线**：native DSA；LISA†（线性预测 + 重排 8K keys）；HiSA（1,024 个 8-key block）；ResMiSA（每 1,024-key block 1 条线性 + 7 条残差通道）；IndexCache（仅两个 64-head 模型，跨层共享 key；G=2/4）。每个模型按各自最强近似基线比较。
- **服务与计时**：<span class="mark-entity">SGLang</span>，8 张 GPU 跨两节点，8 路 TP/EP；默认 prefill chunk 16K（消融 4K/8K/32K）。延迟测未缓存 prompt，FP8 KV cache，输入 32K–1M token 来自 Project Gutenberg 与 SQLite；dots3-note 做上下文外推、DeepSeek-V3.2 加 YaRN。TTFT 取中位数；单 GPU kernel 计时覆盖 gather、selection 与 history update。
- **评测**：RULER 13 个任务、greedy decoding；LongBench v2 的 short/medium/long/全量 accuracy；SWE-bench Verified（mini-swe-agent）的 resolved 数、resolution rate；SWE 用双侧 exact McNemar 检验。检索指标 $R_{\text{set}}$、$R_{\text{mass}}$ 按式 (11)，$R_{\text{mass}}$ 以每个 attention head 的 dense 权重为分母。
- **重复与随机性**：延迟取中位数；正文未报告重复次数、方差或置信区间；除 SWE 的 McNemar p 值外没有显著性检验。探针采样种子为 2027（附录 A）。

### 核心结果

先看效率（图 4、图 5）。条件是 1M token、16K chunk、8 GPU 两节点、未缓存 prompt。

| **模型** | **1M TTFT：native DSA** | **1M TTFT：DoSA++** | **端到端加速** | **完整索引器加速** | **原文位置** |
|---|---|---|---|---|---|
| GLM-5.2（32 heads） | 136.39 s | 50.06 s | 2.72× | 14.17× | Fig. 4(a)、§5.1 |
| dots3-note Preview（64 heads） | 102.12 s | 24.63 s | 4.15× | 15.33× | Fig. 4(b)、§5.1 |
| DeepSeek-V3.2（64 heads） | 470.65 s | 77.97 s | 6.04× | 17.50× | Fig. 4(c)、§5.1 |

读这张表先钉住条件：所有值都是 1M 未缓存 prompt、16K chunk、单次延迟测量的中位数；加速比的分母是 native DSA。<span class="mark-strong">2.72×–6.04× 是相对 native 的数，不是相对同赛道最好的近似方法</span>。论文自己在 §5.1 补了一句：1M token 下跨全部 12 个模型×chunk 组合，DoSA++ 只比 LISA†/HiSA 中较快者再降低 TTFT <span class="mark-number">6.0–15.1%</span>。这句话与表格同样重要——它才是「跟已有加速器同台」的差距。

> [!ed-warning] 先把两个分母分开再读「加速」
> 2.72×–6.04× 的分母是 native DSA；对同赛道 LISA†/HiSA，作者自己在 §5.1 数字里只给出 <span class="mark-number">6.0–15.1%</span> 的 TTFT 降幅。前者是「替换索引器」的上限，不是它领先所有近似索引器的幅度；而且默认 12K proposals 与 LISA† 的 8K 重排预算并未对齐。

单 GPU kernel 的另一组数在 1M 处随之抬高：16K chunk 下，上下文从 256K 扩到 1M，32-head 模型从 4.98× 涨到 15.78×，64-head 从 5.17× 涨到 18.17×；到 1M 时完整索引器加速 14.17×–17.50×。上下文从 256K 到 1M，DeepSeek-V3.2 的 native TTFT 涨 15.6 倍，DoSA++ 只涨 4.5 倍——长前缀摊薄了校准与 seed 的固定成本（式 8），也与「索引全部 61 层」的 DeepSeek-V3.2 收益最大相符（Amdahl 律）。

![Figure 4：三种模型的 TTFT 与上下文长度；上排 16K chunks 下 32K–1M 的对比，下排固定 1M 比较 4K–32K chunk 与 LISA†/HiSA](/img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_87f4f4eabffad7b581b56473192e36d0e756f9195932c342d86c932f31242ee8.png)

*图注：上排（a–c）横轴 32K–1M、纵轴 TTFT 秒，虚线 native DSA、实线 DoSA++，箭头标出 1M 处加速比（2.72× / 4.15× / 6.04×）；下排（d–f）固定 1M、横轴 chunk 4K–32K，比较 LISA†、HiSA、DoSA++，阴影 16K 为默认配置。*

再看检索保真度（图 6、表 3–5）。在 RULER 上，DoSA++ 的 set recall 全均值 99.48%–99.92%，质量召回（mass recall）全均值与 native 的差不超过 0.04 个百分点。最坏长度上：

| **模型（最长评测长度）** | **DoSA++ set recall** | **最佳 prior（方法）** | **差（pp）** | **mass recall 全均值 vs native** |
|---|---|---|---|---|
| GLM-5.2（1M） | 99.88% | 91.40%（LISA†） | +8.48 | 0.00 pp |
| dots3-note Preview（512K） | 98.54% | 66.38%（LISA†） | +31.50 | 0.00 pp |
| DeepSeek-V3.2（1M） | 98.87% | 77.88%（LISA†） | +20.99 | −0.04 pp |

在 DeepSeek-V3.2 上，对最强近似的领先随长度从 128K 的 8.00 pp 扩到 1M 的 <span class="mark-number">20.99 pp</span>（约等于每个 query 多找回 430 个 native top-K key）；三家最长输入时，DoSA++ 把 miss rate 相对最佳近似压低 <span class="mark-number">94.9–98.6%</span>。逐层更敏感：512K 最后一个 token 上，GLM-5.2 有 21 个索引层中的 20 个落到 99% 以上，最低 98.08%（LISA† 最低 69.66%）；dots3-note 的 13 层最低 92.32%（LISA† 28.64%），7/13 层高于 99%。这组数比均值更能说明「折叠的平均方向在哪失手」：失手集中在少数层的特定模式，而共享候选把最低点抬了上来。

![Figure 6：RULER 检索保真度——上排 set recall，下排 mass recall 与 native DSA 的差值](/img/dosa-plus-plus-one-query-one-scan-for-sparse-attention/img_c6ffbbf5ef97859ecead3dbfeabaae171c5880fcc78fe7fbd9dd20cb04200ac1.png)

*图注：三列分别是 GLM-5.2、dots3-note Preview、DeepSeek-V3.2；上排纵轴 set recall（40–100%），下排纵轴为 mass − native（−16 至 0 pp）；阴影为相对最强近似基线的 set recall 增益。*

**下游（表 1）**：

| **模型** | **基准** | **native DSA** | **最佳 prior（方法）** | **DoSA++** | **vs native（pp）** | **vs prior（pp）** |
|---|---|---|---|---|---|---|
| GLM-5.2 | RULER 均分 | 94.17 | 94.06（LISA†） | 94.18 | +0.01 | +0.12 |
| dots3-note Preview | RULER 均分 | 89.79 | 89.19（IndexCache G=2） | 89.60 | −0.19 | +0.41 |
| DeepSeek-V3.2 | RULER 均分 | 93.50 | 92.92（ResMiSA） | 93.09 | −0.41 | +0.17 |
| GLM-5.2 | LongBench v2 acc | 53.28 | 52.88（LISA†） | 53.88 | +0.60 | +1.00 |
| dots3-note Preview | LongBench v2 acc | 48.55 | 49.86（HiSA） | 49.30 | +0.75 | −0.56 |
| GLM-5.2 | SWE-bench Verified | 79.40 | 78.60（LISA†） | 79.20 | −0.20 | +0.60 |
| dots3-note Preview | SWE-bench Verified | 73.40 | 74.60（HiSA） | 75.60 | +2.20 | +1.00 |

读法：RULER 均分上三个模型是「一胜两负」，且都在 0.5 分以内；LongBench v2 两模型都比 native 高 0.6–0.75 分，但 dots3-note 上 HiSA 的 49.86 仍高于 DoSA++ 的 49.30；SWE-bench Verified 上 GLM 略低于 native（79.20 vs 79.40，p=1.000），dots3-note 则 378 题对 native 367 题（p=0.152），「DoSA++ 解出 396 题、比最佳近似多 3 题（GLM）/ 378 题、多 5 题（dots3-note）」。「SOTA downstream」在单项上不成立。LongBench 的 long split 上，它比近似方法高 1.85（GLM）和 1.11（dots3-note）分——这部分支持「长输入下更稳」的说法。

### 消融与公平性

- **预算：6K 还是 12K**：DeepSeek-V3.2 在 1M、16K chunk 下，均分配置从 6K 提到 12K，set recall 96.99%→98.91%，TTFT 70.98→77.97 s；GLM-5.2 的 RULER 消融分从 80.42→82.26。论文自己把这层取舍摆出来了：多买 2 个点的召回，要多付约 7 秒。
- **全局/局部配比**：DeepSeek-V3.2 1M、12K 下，全局单独 90.31%、3g1l 98.06%、2g2l 98.91%、1g3l 99.26%；6K 全局单独 85.83%、2g2l 96.99%（Table 2）。GLM-5.2 1M、12K 下，全局单独已经 99.87%，均分 99.90%，增益只有 0.03 pp——<span class="mark-strong">局部的收益是模型相关的，不是普适的</span>。论文 §5.4 也承认 1g3l 再加 0.35 pp 的代价是平均 gate 探针 +30%（1,280→1,664）。
- **同预算比较缺失**：DoSA++ 默认 12K proposals，LISA† 只重排 8K keys，HiSA 是 1,024×8-key block 重排；各家预算不同，论文没有给出「同为 8K 或 6K 候选」的横向 TTFT-召回曲线。因此跨方法的「14.17–17.50× 对 LISA†/HiSA」没有对齐预算的证据，能直接比的只是 native DSA 分母与作者自选的默认配置。
- **单次运行与显著性**：主表与曲线未报告重复次数或方差；SWE 给了 McNemar p 值，GLM 的 79.20 vs native 79.40 得到 p=1.000，dots3-note 的 75.60 vs native 73.40 得到 p=0.152——两处都不能拒绝「无差异」。RULER 的 +0.01/−0.19/−0.41 分没有置信区间可判断。
- **数据/污染**：RULER、LongBench v2、SWE-bench Verified 均为公开基准；论文未报告污染检查，也未说明测试样本是否与探针/种子选择隔离（探针来自当前请求的可见 key，影响面待验证）。

### 训练细节

本文方法不需要训练：它是 training-free 的前向索引器替换，折叠方向每层在前向时用探针现场估计。可复现要收的 inference-time 超参（附录 A）：探针 $m_a=512$（全局）或 4×512（局部），校准集取探针 top 2%（含并列），cutoff 直方图 512 桶、$m_r=4\,096$ 个等距位置，seed 集 12,288 个 key（每 chunk 由最多 1,536 个近期 query 投票，跨 TP rank 汇总），单 query 提案上限 $C_{\max}=16\,384$；方向先 FP32 累积再存成 FP8 E4M3（除以 $\gamma=\lVert v\rVert_\infty/448$），5 字节记录 = 20-bit key index + 20-bit score code；探针采样种子 2027。论文未报告：GPU 型号/功耗/时钟、基线的调参预算、重复测量方差、评测随机种子。

---

## 5️⃣ 学术评价

**主张—证据索引**：

| **主张** | **原文位置** | **证据** | **支持到哪一步** |
|---|---|---|---|
| 1M 上下文全索引器加速 14.17×–17.50× | §5.1、Fig. 5 | 三模型、16K chunk、单 GPU kernel 与服务端 TTFT | 相对 native DSA 成立；跨模型一致 |
| TTFT 降 2.72×–6.04× | Fig. 4 | 1M 未缓存、8 GPU | 相对 native 成立；对最快基线只有 6.0–15.1% |
| 原生 top-K 平均召回 >99.5% | Fig. 6、Table 3–4 | RULER set recall 99.48–99.92% | dots3-note 全长均值 99.48% 略低于 99.5%，1M 处 98.87% |
| 下游性能 SOTA | Table 1 | RULER / LongBench v2 / SWE-bench Verified | 部分成立：RULER 两个 64-head 模型低于 native，LongBench dots3-note 低于 HiSA |
| 训练-free 的索引器替换 | §1、§5 | 无训练、前向探针估计 | 成立，代价是推理时探针与硬件内核耦合 |

**优点：**

1. 攻击的是被量化的真瓶颈：prefill 上 73.0%（GLM-5.2）/90.8%（DeepSeek-V3.2）的时间花在索引器，而 1M 端到端仍拿到 2.72×–6.04×、索引器 14.17×–17.50×。这个「问题—收益」的对应是全文最硬的证据。
2. 算法与 kernel 的协同有可验算的账：式 (8) 把探针、cutoff、scan、seed、refinement 五项分别列出来，§4.2 的 $c-1$ 次 gather 与 $4-c$ 次 extra re-eval 也是可复算的交换率；图 3 的位图 OR 机制能直接解释为什么一个 key 只需一次加载。
3. 命题 1 说清折叠究竟优化什么（探针尾部的均方最近方向），并且作者不把它包装成「保召回」：文中直接给出 key 5 被漏的图，再用邻居补——诚实且有解释力。
4. 实验覆盖面在同类系统论文里算扎实：三家模型（32/64 heads）、三层级评测（RULER 检索、LongBench v2 下游、SWE-bench Verified）、逐层 recall 与 SWE 的 McNemar 检验都有；附录 A 给了采样、直方图、抽稀的完整流程，代码开源。

**局限：**

1. **作者承认**：每个 query 仍要扫它的整个可见前缀，总扫描成本随前缀长度二次增长（§7）；作者把出路指向 causal inverted index 与「学习折叠向量」的训练式方案。局部预测的收益因模型而异（GLM 上全局单独已 99.87%），固定 2g2l 只是调参选择，不是理论最优。
2. **证据暴露**：头条的 2.72×–6.04× 只对 native DSA；对 LISA†/HiSA 的 TTFT 优势按作者自己的数只有 6.0–15.1%，而 12K proposals 对 LISA† 的 8K 重排 key 数并未预算对齐（§5.1、附录 B）。缺同预算的「TTFT–召回」前沿，跨方法的头对头结论不能成立。
3. **证据暴露**：下游「SOTA」是选择性的：RULER 均分低于 native 两次（−0.19、−0.41），LongBench v2 在 dots3-note 上低于 HiSA（−0.56），SWE-bench Verified 的 GLM 差值为 −0.20 且 p=1.000。所有主表没有重复次数/方差或置信区间，唯一做显著性检验的 SWE 也不显著。摘要说「平均召回 >99.5%」，但 Table 3 里 dots3-note 的全长均值是 99.48%、1M 处是 98.87%——按单个模型看并非都过线，摘要的均值口径没有交代。
4. **分析者疑问**：折叠是探针尾部的平均方向，论文没有给任何最坏情况保证或漏检概率上界。四头玩具本身就是一个反例：原始分第一的 key 在折叠后跌破阈值。探针取 top 2%、全局 512/局部 4×512 这个采样率在「分数尾部集中在某一小段、激活模式罕见」的输入下是否仍成立，论文没有压力测试，也没有 head 数（只有 32/64）与分布外的检验。
5. **分析者疑问**：在短上下文（32K）上，式 (8) 的探针开销可能超过扫描本身，Fig. 5 的 kernel 加速在 32K 也贴近 1×；论文的 14–17× 只在 1M 成立，适用边界需要显式说明。同时基线是否与 DoSA++ 用同一套 SGLang 实现、是否同等调优、GPU 型号是什么，正文均未报告，复现者无法核对绝对可比性。

---

## 6️⃣ 局限与可扩展方向

- 假设：固定「2 全局 + 2 局部」不是各层最优。变量：按层设配比（4g0l / 3g1l / 2g2l / 1g3l / 0g4l），固定总探针预算。指标：RULER set recall、1M TTFT、每层低于 99% 的层数。判据：若层内最优配比与 2g2l 的差 >0.5 pp 或 >0.5 s，统一配额就是可省的成本；若差异 <0.1，则 2g2l 足够稳。
- 假设：折叠加乘的「尾部 2% 探针」是主要敏感项。变量：$\rho\in\{0.5\%,1\%,2\%,5\%\}$、$m_a$ 减半或翻倍。指标：1M set recall、探针开销占比（式 8 第一项）。判据：若 recall 随 $\rho$ 变化 <0.2 pp，则探针便宜可复现；若降到 1% 就掉 2 pp 以上，说明折叠依赖「高分尾部很长」的模型假设。
- 假设：与基线的差距主要来自候选预算。变量：把 DoSA++ 的 proposal 目标降到 8K 对齐 LISA†，并让 LISA† 重排同样的 12K key。指标：同 recall 下的 TTFT、同 TTFT 下的 set recall。判据：若 DoSA++ 的优势从 14× 缩到 <2×，则「one scan」的收益被候选预算解释；若仍 >5×，才支持「折叠扫描」本身是主因。
- 假设：折叠只对 64-head 模型值回票价。变量：head 数 $H\in\{4,8,16,32,64\}$（或小模型蒸馏后的索引器），固定 1M 上下文。指标：每 token 成本、recall。判据：若 H<16 时探针开销让每 token 的净成本高于原式，那么该方法应定位为「大 head 数才适用的加速」，而非通用索引器。
- **作者提出的延伸**：把「query 无关的索引构建」与「query 相关的检索」分开——离线建一个 causal inverted index，query 只对列表质心打分、只访问排名最高的列表（§7 引 Park and Hwu, 2026）；或在 continued pretraining 里让 DSA 冻结索引器先给 top-K 目标、再联合适配。前者能改掉「每个 query 仍扫全前缀」的二次增长；后者能把折叠方向从行为的估计变成学到的参数——这两条都与本文的负结果（离群 key 被折叠漏）直接相对。

---

## 7️⃣ 最后总结

DoSA++ 的贡献不在新数学：命题 1 只是对探针尾部求一个均方最优的平均方向。它的价值在于把「折叠成一次点积」与「四个相邻 query 用全局/局部两套方向共享候选」「GPU 上 bit 位图触发一次共享 gather」拧成一个闭环，把每个 key 原本 H 次点积的索引器压到 1 次点积 + 每四个 query 一次 gather——1M 上索引器 14.17×–17.50×、TTFT 2.72×–6.04×，代价是折叠必漏、靠邻居兜底。证据最硬的是 1M 的索引器加速、RULER 逐层最低点（98.08%/92.32%）与三家模型的跨模型一致性；最虚的是「下游 SOTA」与「对 LISA†/HiSA 也只快一个量级」的叙事——对最快近似方法，作者自己的数只给到 6–15% 的 TTFT 优势，且非全胜、无方差。适用边界很窄：长上下文、head 多（64 头最划算）、query 密度高；短上下文下探针成本会反噬，head 少时探针也不省钱。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. DSA 索引器贵在「每个 key 对 H 个 head 各算一次点积」：1M 时占 prefill 的 73.0%–90.8%；DoSA 的认证上界要多次点积，LISA 的线性预测忽略门控会奖励负点积。
> 2. DoSA++ 用高分探针估计 head 激活频率，把 H 个头折成一个 $\tilde{\mathbf q}$（命题 1 的均方最优平均方向）；四个相邻 query 两全局两局部（4 段）互提候选，keep-bit 位图按位 OR 后共享一次 gather，重排用原始多 head 分。
> 3. 1M 上索引器加速 14.17×–17.50×、TTFT 降 2.72×–6.04×（均对 native DSA）；RULER set recall 99.48%–99.92%，但下游并非全胜，对最快近似基线只有 6–15% TTFT 优势。
