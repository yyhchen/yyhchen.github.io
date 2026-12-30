---
title: "Paper精读｜ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models"
date: '2026-12-30T13:42:00+08:00'
updated: '2026-12-30T13:42:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 强化学习
  - 循环 Transformer
  - On-Policy Distillation
categories: [强化学习与后训练, Paper]
banner_img: /img/redapt-recurrent-depth-adaptation-for-large-reasoning-models/img_6c685ee4fe8d10657b662bb5e56997518bcd46015928355248ff416523bc4e11.png
banner_img_height: 30
excerpt: "ReDAPT 把已经完成全部后训练的推理模型改成\"前 1/4 层 + 中间两层块循环 3 遍 + 后 1/4 层\"的循环结构，先用 SFT 让模型真正学会走完三遍，再用双锚点 DOPD 放大教师相对基座的后训练偏好；六个模型上竞赛数学平均 +13.4、代码 +19.3 个百分点，同配方非循环对照在全部 34 个 model–benchmark 对上被超过。"
math: true
---


# Paper精读｜ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models

> [!abstract] 一句话结论
> ReDAPT 把已经完成全部后训练的推理模型改成"前 1/4 层 + 中间两层块循环 3 遍 + 后 1/4 层"的循环结构，<span class="mark-strong">先用 SFT 让模型真正学会走完三遍，再用双锚点 DOPD 放大教师相对基座的后训练偏好</span>；六个模型上竞赛数学平均 <span class="mark-number">+13.4</span>、代码 <span class="mark-number">+19.3</span> 个百分点，同配方非循环对照在全部 <span class="mark-number">34</span> 个 model–benchmark 对上被超过。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models
> - **arXiv**：[https://arxiv.org/abs/2612.44397](https://arxiv.org/abs/2612.44397)
> - **作者**：Yecheng Wu, Song Han, Han Cai
> - **机构**：Massachusetts Institute of Technology / NVIDIA
> - **日期**：2026-12-28
> - **代码**：https://github.com/jet-ai-projects/ReDAPT
> - **阅读范围**：正文 §1–§6 + 附录 A–H；Table 1–24、Figure 1–7 全部核对，Figure 1–4 已嵌入

---

## 1️⃣ 论文想解决什么问题

循环 Transformer（looped Transformer）的想法很直接：每个 token 在预测下一个 token 之前，把同一组中间层跑多遍，后一遍在前一遍的表示上继续加工，等于给每个 token 更多计算。已有的两条路都不从"已经完全后训练好的推理模型"出发：一条在预训练阶段就带循环（Geiping et al., 2025；Zhu et al., 2026），另一条把 base 模型在推理轨迹的 SFT 中改造成循环模型（<span class="mark-entity">LoopRes</span>，Zhao et al., 2026b）。问题因此落在标题上：怎样用后训练把一个已经会解题的推理模型转成循环模型，并让它更强？

作者先试了最省事的一条：只做在策略蒸馏（OPD, On-Policy Distillation）——学生在自己生成的轨迹上接收教师 token 级的反馈。在 HMMT25 上，原始 Qwen3-4B 用 OPD 能到 51.35%，但换成 LoopRes 循环结构后，同样的 OPD 让它在三个竞赛数学基准上的均分只有 <span class="mark-number">0.07%</span>（Qwen3-8B 也只有 1.46%，Table 3a）。失败发生在哪一步，Table 3b 给了答案：OPD-only 的循环学生推理时只用 1 遍最好（4B 36.49%），2 遍掉到 7.92%，3 遍只剩 0.07%——<span class="mark-strong">它学会了绕开循环</span>。OPD 只在模型自己采样出来的轨迹上调整 next-token 分布，没有任何一项梯度负责"建立一种新的计算模式"；刚改完结构的模型还没学会第三遍里该算什么，OPD 自然也无从监督。

SFT 能补上这一课：监督信号直接落在"三遍都跑完"的最终输出上，交叉熵梯度穿过三遍回传到共享权重，模型被迫让后一遍接住前一遍的信息。但 SFT 自己也有上限：Qwen3-8B 循环模型 SFT 后数学均分 72.99%，已在非循环对照 SFT+OPD 的 72.67% 之上，可再加 OPD 才能升到 80.00%；反过来，SFT-only 让非循环模型从 60.31% 掉到 56.85%。两条路各有缺口，作者因此把它们串成两阶段：SFT 负责建立对循环深度的使用，OPD 负责在已经会用的模型上继续推高。

后面反复用一道题当例子：HMMT25 的网格路径计数（Figure 4）——4×4 网格从 (0,0) 到 (3,3)，只允许 →、↑、↖、↘ 四种单位步，且不能重复经过任何点，问路径数。正确做法要把每个格子的贡献按关联边数分类（内部点 4 次、边点 3 次、角点 2 次），再把 1–32 与 33–64 分给两色，答案 2,304；同配方非循环模型答 126，循环 SFT 模型答 144，两者都错。这道题属于后文 90 道竞赛题里按参考正确率切出的 26 道 hard 题之一，可以同时说明：单遍模型缺的不是知识，而是把多步组合论证走完的算力；多一遍循环让它有机会把策略改对。

---

## 2️⃣ 核心洞察

这篇论文的新东西不在循环结构（骨架直接借 LoopRes），而在"把循环深度当成一种要教的行为"来设计后训练。三个发现各自都有一组可检验的对照。

> [!important] 三条核心洞察
> 1. **递归深度要先被 SFT 教会，OPD 才能接手。** OPD-only 的两个学生崩到 0.07%/1.46%，而且推理时 1 遍最好（4B 36.49%）；SFT 之后 1 遍、2 遍分别只剩 0.17%/3.75%（4B），三遍才回到 67.22%。激活幅度同步换峰：$A_3/A_1$ 从 0.74 升到 1.13（Table 4）。
> 2. **递归把 OPD 的增益推向难题。** 90 道竞赛数学按参考正确率切出 26 道 hard（≤25%），循环模型的 OPD 增益在 hard 上是 4B +12.02、8B +12.74、30B +14.54，非循环对照是 +9.13 / +12.02 / +7.81；easy 题上循环模型只涨 +4.59 / +4.69 / +2.25，因为 SFT 后已经会做（Table 5）。8B 上 106 个净增正确回答里 104 个来自 SFT 后至少做对过一次的 18 道难题（Table 15）。
> 3. **共享核心的 OPD 更新主要在后两遍起作用。** Qwen3-4B 上只把 OPD 后的核心放进第一遍，三科均分 70.83→71.46；只放第二遍 75.31，只放第三遍 73.79，全放 73.96（Table 6）。在缓存轨迹上重算全 8 种赋值，后两遍至少占 $000\to111$ 损失下降的 89.19%（4B）/90.47%（8B）（Table 9）。

![Figure 1：三种配置在竞赛数学、代码生成与 BFCL 多轮工具调用上的对比](/img/redapt-recurrent-depth-adaptation-for-large-reasoning-models/img_6c685ee4fe8d10657b662bb5e56997518bcd46015928355248ff416523bc4e11.png)

*图注：Figure 1。灰=起点模型，浅红=同配方非循环 SFT+OPD，深红=ReDAPT；横轴模型为 Qwen3-8B、Qwen3-30B-A3B、OLMo-3-7B、Ministral-3-8B（BFCL 只画两个 Qwen3 模型）。数学与代码为各子基准均值，数值取自 Table 1。*

这张图里有一个容易被略过的细节：<span class="mark-entity">Ministral-3-8B</span> 的浅红柱把数学从起点 73.5 拉到 67.1，代码则从 28.7 升到 61.7；深红柱把数学拉回 75.8。同一条后训练配方在非循环结构上会毁掉原有数学能力，在循环结构上不会——循环不是锦上添花，而是让后训练配方从"有损"变成"可用"的前提。

---

## 3️⃣ 方法解读

三个组件按训练顺序排列：架构改造（组件 1）→ SFT（组件 2）→ OPD（组件 3）。先交代它们各自在补什么洞，再走一遍端到端数据流。

![Figure 2：ReDAPT 的两阶段流水线与循环结构](/img/redapt-recurrent-depth-adaptation-for-large-reasoning-models/img_fcf7c21f0ba7fcd57b911c73eb17876cb3e86cebafb450a88813cab9410728d7.png)

*图注：Figure 2。上方：把后训练模型的中间层改成共享权重跑 3 遍（Prelude P → Pass 1/2/3 → Readout → Coda C）；左下 Stage 1 SFT 在解前缀 $y_1\ldots y_{t-1}$ 上预测 $y_t$ 并更新循环核心；右下 Stage 2 OPD 用学生 rollout 与策略 $b$ 经冻结教师得到目标 $q$，再匹配 $q$。*

### 组件1：三遍共享的循环核心（LoopRes 结构）

是什么。 把一个 $L$ 层的 Transformer 切成三份：前 $\lfloor L/4\rfloor$ 层做 prelude $P$，后 $\lfloor L/4\rfloor$ 层做 coda $C$，中间剩下的层平均分成两个 block，合起来是 recurrent core；每个 token 的中间计算按同样的权重跑 3 遍。三遍共享 $W$，但每遍有一组自己的残差向量 $\phi_s$ 和按遍数不同的读出参数。

为什么需要。 起点模型已经会解题，目标不是重学一遍，而是给每个 token 加算力又不丢掉原有能力。只循环中间层、首尾各走一次，把新增计算集中在"加工"上，prelude/coda 保留原模型的编码与解码；共享权重让参数量不变。每个 pass 的 residual read 让模型自己决定"这一遍该多读输入、还是多读上一遍"，而不是硬性规定 $B_s$ 只依赖 $B_{s-1}$——这个设计决定了第三遍仍能读到 prelude，也决定了三遍退出会丢掉对 $B_1$ 的直接访问（后文理论只把这当条件，不当缺陷）。

怎么做。 设 $x$ 是嵌入序列、$h=P(x)$，$B_s$ 是第 $s$ 遍两个 block 的输出（$B_0=\varnothing$），则

$$
B_s = F(h, B_{s-1}; W, \phi_s),\quad s=1,2,3,
\qquad
z = C\bigl(\mathrm{Read}(h, B_2, B_3)\bigr).
$$

（原文 Eq (1)(2)。）$F$ 是两层 block 组成的循环体，$W$ 是三遍共享的原核心权重，$\phi_s$ 是可学的残差向量。第 $s$ 个退出点的读入是 $\mathrm{Read}(h,B_{s-1},B_s)$：一遍读 $(h,B_1)$，两遍读 $(h,B_1,B_2)$，三遍读 $(h,B_2,B_3)$。读出 $\mathrm{Read}$ 是对来源向量的 softmax 加权（原文 Eq (16)）：

$$
e_i = k_i^\top q + \frac{(g\odot c)^\top x_i}{\sqrt{d^{-1}\lVert x_i\rVert_2^2+\epsilon}},\qquad
\mathrm{Read}(\{x_i\})=\sum_i\frac{\exp(e_i)}{\sum_j\exp(e_j)}\,x_i .
$$

> 人话：每个来源的分数分两部分——学习到的 key 与结构 query 的内积决定"这类来源该不该看"，带门控的内容项决定"这个来源的内容与当前需求有多匹配"；分母是 RMS 归一化，$\epsilon=10^{-6}$，$d$ 是隐藏宽度。

每个 attention/FFN 子层都从 prelude、上一遍的两个 block（若有）、当前遍已完成的 block 读；每个子层对每一遍有独立的 $q,c$，$g$ 跨遍共享；初始化 $q,c=0$、$g=1$、key 取标准正态，此时 $e_i=0$，读出退化成对所有来源的均匀平均。读出在 FP32 里算完再 cast 回 hidden 精度。MoE 模型（Qwen3-30B-A3B）的路由器在每一遍用当前 hidden state 重新选 expert。

代价。 层评估数从 $L$ 变成 $L+2L_{\mathrm{core}}$：Qwen3-1.7B 28→56，Qwen3-4B/8B 36→72，Qwen3-30B-A3B 48→96，OLMo-3-7B 32→64，Ministral-3-8B 34→70（Table 11）。解码时每层每一遍要独立的 KV cache；MoE 每遍重路由。这是后文"没有等算力对照"的根源：三遍的推理成本大致是原来的两倍。

### 组件2：SFT——用示范把三遍"用起来"

是什么。 在示范解的前缀上做 next-token 交叉熵：给定 $y_1\ldots y_{t-1}$，要求三遍都跑完后的最终输出预测 $y_t$；损失穿过三遍反传，同时更新原权重与新的残差向量 $\phi_s$。

为什么需要。 反事实直接写在 Table 3b：把同样三遍结构的模型直接拿去做 OPD，推理时 1 遍 36.49%、2 遍 7.92%、3 遍 0.07%（Qwen3-4B）——模型不是没用上循环，而是主动绕开它。SFT 之后曲线翻转：1 遍 0.17%、2 遍 3.75%、3 遍 67.22%。没有 SFT，后面的 OPD 就没有可加强的循环行为。

怎么做。 数据 96,000 条：67,200 条 Logics-STEM（数学，70%）、24,000 条 TESSY-Code-80K（代码，25%）、4,800 条 EnvFactory（多轮工具，5%）；工具示范由 Qwen3-30B-A3B-Thinking-2507 生成，只保留成功执行、有最终答案、参考调用或最终状态匹配的 episode。两个 epoch，每 epoch 6,000 次更新（共 12,000 步），序列打包到 16,384 token，batch 16，学习率 $3\times10^{-5}$ 余弦降到 $3\times10^{-6}$、3% warmup，weight decay 0.01，梯度裁剪 1.0，数据顺序 seed 42/43；损失只算 assistant token。训练用 8 张（1.7B）或 16 张（其余）GB300。

代价。 示范数据本身不白给：非循环对照在 0→3,000 步时从 60.31% 掉到 43.30%，到 12,000 步也只回到 61.28%；循环模型从 0.00 爬到 58.65→63.37→72.99。按 Table 3c，只有走满 12,000 步，循环的优势才拉开。12,000 次更新加 96k 示范，是这套方法的主要训练开销；论文没有报告 GPU 小时。

### 组件3：OPD——用两个锚点的 log 差给 token 加权

是什么。 学生在自己的 rollout 上接受 token 级监督；两个冻结锚点：参考模型 $T^-$（base 版本）和后训练教师 $T^+$。对候选 token $v$，记 $r(v)=\log T^+(v)-\log T^-(v)$。候选集 $K$ 是学生分布 $b$ 下概率最高的 16 个 token，其余概率质量并成 $\bot$（令 $r(\bot)=0$）；倾斜目标（tilted target）是

$$
q(v)=\frac{b(v)\exp(r(v)/\alpha)}{\sum_{u\in A}b(u)\exp(r(u)/\alpha)},\quad v\in A=K\cup\{\bot\},\ \alpha=2 .
$$

（原文 Eq (3)。）训练损失是加权的 log-概率平方差：

$$
\ell(\theta)=\frac{\alpha}{2m_b}\sum_{v\in A}b(v)\bigl(\log p_\theta(v)-\log q(v)\bigr)^2,\qquad m_b=\sum_{v\in K}b(v).
$$

（原文 Eq (4)。）

> 人话：$r$ 量的不是"教师说了什么"，而是"后训练让教师比它的 base 版本更偏爱哪个 token"；$q$ 把这份偏好按 $\alpha$ 放大后乘回学生自己的分布 $b$，只在学生本来就在考虑的 17 个选项里挪概率质量；损失用 $b$ 加权，学生越不确定的位置权重越小。

为什么需要。 SFT 之后模型已经会用三遍，但它的输出分布还是示范数据的平均；OPD 用学生自己生成的轨迹提供反馈，让模型在真正会遇到的中间状态上被纠正。用双锚点而不是单 teacher 的 KL：如果要对齐 teacher 的全词表分布，学生会在 teacher 并没有改进的地方也被拉走；这里 $r=0$ 的 token 不受影响，只有后训练"改变了偏好"的 token 获得额外质量。Table 24 的对照支持这一点：OPD 之后学生与教师的全词表 KL 反而上升（4B 循环 0.6681→0.7012），projection loss 也上升，而 $r$ 最大那个 token 的概率涨了 2.49 个百分点，teacher 的 top token 只涨 0.75——它放大的是教师的"增量"，不是模仿教师的全部。

从 Eq (4) 还能直接看出第一步更新的方向（分析者推导）：在第一个缓存块上学生分布 $p$ 就是生成样本的 $b$，把 $p=b$ 代入附录 Eq (7) 的梯度 $a_x(v)=\alpha b_x(v)\bigl(\log q_x(v)-\log p_x(v)\bigr)/(N m_{b_x}p_x(v))$，得 $a_x(v)=r_x(v)/(N m_{b_x})-\alpha\log Z_x/(N m_{b_x})$，后一项对同位置的 $v$ 是常数、被 $\sum_v p=1$ 消掉——第一步就是把 $\log p$ 沿 $r(v)$ 的方向推，推多快由 $\alpha$ 与 $m_b$ 定。

怎么做。 每 200 次更新为一个 block：每 block 用 3,200 个 prompt、每个采 4 条响应（共 12,800 条轨迹，200 步内每步取 64 条），缓存每个位置上学生的 top-16 概率，两个锚点对同一批候选打分；200 步后学生重新采样、锚点重新打分。数学 400 步、代码 200 步、工具（仅 Qwen3 四模型）200 步，共 600/800 步；batch 64，学习率 $10^{-6}$ 恒定；采样温度 1.0、top-$p$ 1.0、每条 2,048 token 预算（工具任务多轮共享该预算、上下文 18,432）。掩码细节：长度超过 48 个可训练 token 的轨迹，前 48 个不算损失；工具调用闭合标签后的那一个位置不算；$\phi$ 不加 weight decay；Qwen3-30B-A3B 的路由器加 $10^{-3}$ 辅助负载均衡。OLMo-3 用 Qwen3 锚点，候选 token 按字节串匹配，任何候选无法单 token 匹配的位置直接 mask。

代价。 需要两个锚点模型和候选重打分；锚点选择（同族或跨族、规模大小）是外生决定。Table 7 里，在两个锚点本来就一致的 token 上，OPD 让学生与教师的一致率下降 1.5–3.2 个百分点——它用一部分"原本就对"的一致性换取锚点分歧处的偏好。

### 组件之间怎么连

一个样本的端到端路径：token id（长度 $T$）→ embedding $(T,d)$ → prelude 一次得到 $h=P(x)$；然后三遍循环，每遍把当前 hidden 送进两个 block，读入来源包括 $h$、上一遍的两个 block、当前遍已完成的 block，输出 $B_s$（两个 $(T,d)$ 向量）；在退出点取 $\mathrm{Read}(h,B_{s-1},B_s)$ 得 $r_s$（$(T,d)$，5 个来源的 softmax 加权和），coda $C(r_s)$ 接 LM head 得到下一个 token 的分布。SFT 只在这个最终分布上与 $y_t$ 算交叉熵，梯度穿过三遍传回 $W,P,C,\phi$。OPD 换成从 $b$ 采样、用 $T^\pm$ 构造 $q$、在 top-16 加 $\bot$ 上最小化 $\ell(\theta)$，仍然更新除锚点外的全部参数。

回到那道网格题：SFT 之前，循环模型和普通模型一样只有一遍的有效路径；SFT 之后三遍都参与，$\phi_2,\phi_3$ 让第二、三遍能读 $h$ 与上一遍；OPD 之后核心权重在后两遍的更新让"先按格点度数分类、再分配数字"这条策略更稳（Table 6 里只换第二遍核心就最好）。同样三道题，只有 ReDAPT 写出 2,304，这个例子把三个组件的分工串在了一起。

### 公式之外的两个理论结论（附录 A）

A.1 量化三遍相对两遍的预测价值。两遍退出读 $(h,B_1,B_2)$，三遍退出读 $(h,B_2,B_3)$，多了 $B_3$ 少了直接的 $B_1$。作者固定公共读出 $\bar r=\mathrm{Read}(h,B_2)$，则 $r_2=\bar r+\alpha_1(\mu_1-\bar r)$、$r_3=\bar r+\alpha_3(\mu_3-\bar r)$（$\mu_j$ 是 $B_j$ 两块的 softmax 平均，$\alpha_j$ 是它们的总权重）。Proposition A.1 说：任何在窗口开始时选一个先验、再按贝叶斯更新的"混合退出"预测器，其平均损失与三遍退出损失之差有下界 $\Gamma=\mathbb{E}_w[\min_e L_e(w)-L_3(w)]$，即三遍胜过任何事后混合的早退。Table 8 在 Qwen3-8B 上给出：初始化时丢掉 $B_1$ 的代价是 0.817 nats/token，SFT 12,000 步后降到 ≤0.058，且三遍平均比 per-window oracle 好 0.025（SFT 后）/0.035（OPD 后）。

A.2 解释共享权重的 OPD 更新为何主要落在后两遍。设 $\mathcal F(W'_1,W'_2,W'_3)$ 是把三遍核心拆成三个副本时的平均 OPD 损失，$g_s$ 是各副本的负梯度、$g=\sum_s g_s$。Theorem A.2：若 $\lVert g_1\rVert\le\tau\lVert g_2+g_3\rVert$（$0\le\tau<1$），$G=\langle g,d\rangle>0$，$\gamma=G/(\lVert g\rVert\lVert d\rVert)$，$L$ 是 $\nabla f$ 的 Lipschitz 常数、$\epsilon=L/G<2/3$，则按任意顺序把三遍权重从 SFT 切到 OPD，后两遍贡献的损失下降满足

$$
\frac{I_2+I_3}{I}\ \ge\ 1-\frac{\tau(\gamma^{-1}-\tau)/(1-\tau^2)+\sqrt{3}\,\epsilon}{1-3\epsilon/2}.
$$

> 人话：只要第一遍自己的梯度比后两遍合起来小（$\tau$ 小），共享更新把损失降下去的份额就至少是 $1/(1+\tau)$——$\tau\to0$ 时几乎全部由后两遍贡献；$\tau\to1$ 时下限退到 1/2。Theorem 还给了一个可检验的条件：若 $\lVert J_2^\top w_2\rVert\le\rho\lVert w_2\rVert$、$\lVert U_1\rVert_{\mathrm{op}}\le M$、$\lVert U_2^\top w_2\rVert\ge m\lVert w_2\rVert$、$\langle g_2,g_3\rangle\ge0$，则 $\lVert g_1\rVert\le(\rho M/m)\lVert g_2+g_3\rVert$，即 $\rho M/m$ 可以当作 $\tau$ 的估计。

A.3 用缓存轨迹直接测。Table 9 在 64 条轨迹、约 12 万个位置上重算 8 种核心赋值，定义

$$
\lambda_{\min}=1-\frac{\max_{S\subseteq\{2,3\}}(\mathcal{L}_S-\mathcal{L}_{S\cup\{1\}})}{I},\qquad I=\mathcal{L}_{000}-\mathcal{L}_{111},
$$

（原文 Eq (10)。）

> 人话：把"后两遍起多大作用"写成"在任何一个把第一遍插进来的顺序里，后两遍至少解释了多少损失下降"；论文实测 $\lambda_{\min}$ 至少 89.19%（4B）/90.47%（8B），且逐轨迹不低于 71.28% / 80.03%。

A.4 直接路径与经第三遍的路径高度正交互补：在 logits 上把两种恢复分别做、一起做，联合损失增加远大于两者之和（4B 6.83+4.59 vs 15.94；8B 5.92+5.74 vs 17.71，Table 10a），任何固定权重的混合都漏掉 ≥34.0%（4B）/35.9%（8B）的联合变化——两遍不冗余。

### 与近邻方法的关系

| 方法 | 起点 | 循环结构 | 训练方式 | 对应的证据 |
|---|---|---|---|---|
| 从零训练的循环模型（Geiping et al., 2025 等） | 随机初始化 | 共享中间层 | 预训练 + SFT | 本文只在 §2 引用，未比较 |
| LoopRes（Zhao et al., 2026b） | 预训练 base 模型 | 两 block + residual read | SFT（在推理轨迹上） | 本文的骨架来源；Table 1 有 LoopRes+SFT 行 |
| DOPD / Lightning Weave（Feng et al., 2026；Wu et al., 2026c） | 通用后训练 | 无循环 | 双锚点 log 差 + tilted target | 本文的 OPD 目标函数直接沿用 |
| ReDAPT | 完全后训练的推理模型 | 同 LoopRes | SFT → OPD | 新增点：两阶段适配 + 三遍共享更新分析 |

---

## 4️⃣ 实验部分怎么读

### 实验设置

模型是 Qwen3-1.7B、4B、8B、30B-A3B（稠密与 MoE），OLMo-3-7B-Think，Ministral-3-8B-Reasoning；范围从 1.7B 稠密到 30B MoE。每个模型跑六个配置：起点；非循环 + OPD；非循环 + SFT；非循环 + SFT + OPD；循环 + SFT；循环 + SFT + OPD（ReDAPT）。六者共享同一批 SFT 示范、OPD prompt 与锚点对，但每个学生生成自己的 OPD 轨迹。指标是竞赛数学三套（AIME25、AIME26、HMMT25，各 30 题）的 Avg@32、代码两套（LiveCodeBench v5/v6，279/131 题）的 Avg@4、BFCL v3 多轮 800 段对话的成功率；评测温度 0.6、top-$p$ 0.95、top-$k$ 20，最大生成 81,920 token。未报告：训练随机种子（只给数据顺序 seed 42/43）、误差条、GPU 小时、OPD 总生成 token 数。

### 核心结果

| **模型** | **起点（数学/代码/工具）** | **同配方非循环 SFT+OPD** | **ReDAPT** | **数学/代码差值** |
|---|---|---|---|---|
| Qwen3-1.7B | 31.6 / 32.0 / 12.9 | 30.4 / 34.1 / 30.9 | **47.7 / 46.1 / 38.6** | +16.0 / +14.1 |
| Qwen3-4B | 58.5 / 50.8 / 32.9 | 65.7 / 61.4 / 44.3 | **74.0 / 64.2 / 46.4** | +15.5 / +13.3 |
| Qwen3-8B | 60.3 / 52.8 / 41.5 | 72.7 / 66.8 / 50.6 | **80.0 / 71.4 / 51.9** | +19.7 / +18.5 |
| Qwen3-30B-A3B | 66.1 / 58.6 / 32.6 | 78.7 / 71.4 / 49.6 | **85.0 / 75.2 / 51.4** | +18.9 / +16.6 |
| OLMo-3-7B-Think | 61.8 / 52.1 / — | 63.0 / 55.8 / — | **69.9 / 63.9 / —** | +8.0 / +11.7 |
| Ministral-3-8B-Reasoning | 73.5 / 28.7 / — | 67.1 / 61.7 / — | **75.8 / 68.5 / —** | +2.3 / +39.7 |

*表注：数学 = AIME25/AIME26/HMMT25 平均，代码 = LiveCodeBench v5/v6 平均，工具 = BFCL 多轮成功率；数值由 Table 1 三科/两科均值算出。*

论文口径是 34 个 model–benchmark 对全部胜过起点与同配方非循环对照；平均增益 <span class="mark-number">13.4</span>（数学）、<span class="mark-number">19.3</span>（代码）、17.1（BFCL，仅四个 Qwen3）。我按 Table 1 复算：数学均增益 13.40，代码 19.0，BFCL 17.09——代码那 0.3 个点的差来自论文各自的平均口径，主表数字本身无冲突。另有两句作者反复引用的事实：六个循环模型在 SFT-only 时的数学均分都高于非循环 SFT+OPD 对照（如 8B 72.99 vs 72.67），差距只有 0.32 个百分点且无种子方差；Table 2 里 2/3/4 遍的均分是 75.66 / 76.54 / 75.69，第 4 遍让代码变好（v5 76.52、v6 69.66）但数学和工具回落，3 遍是实测最优而非推导结论。

![Figure 3：LiveCodeBench v6 上不同生成预算的对比](/img/redapt-recurrent-depth-adaptation-for-large-reasoning-models/img_e938a46e6e9a8bffbb1b734154f13fbfc79142337aca7aa6c945fb34e898a230.png)

*图注：Figure 3。三个模型（Qwen3-8B、Qwen3-30B-A3B、Ministral-3-8B-Reasoning）在 8K–82K 生成预算下的 LiveCodeBench v6 准确率；六条线为 Original、OPD only、SFT only、SFT+OPD、LoopRes+SFT、ReDAPT（深红）。32K 以上 ReDAPT 领先全部五个基线；32K→64K 对最强基线的均值领先从 4.45 扩大到 5.85 个百分点；8K 处不保证领先（Ministral 上 LoopRes+SFT 在 8K 更高）。*

预算曲线给的是另一条信息：ReDAPT 的优势在 32K 以上才稳定拉开，32K→64K 反而继续扩大。作者的解释是 SFT 让模型更好吸收长链思维里的推理模式，但这个解释没有单独实验；曲线能支持的只是"更长生成时相对优势不减"。

难题上的收益是全文最实的部分。90 道竞赛题用四个起点模型各采 16 条回应、共 64 条的参考正确率定难度，26 道 ≤25% 算 hard。Table 5 的分解是：4B 循环 hard +12.02 / 其他 +4.59，8B +12.74 / +4.69，30B +14.54 / +2.25；非循环分别是 4B +9.13 / +13.82、8B +12.02 / +11.13、30B +7.81 / +4.83。30B 上 hard 增益几乎翻倍（7.81→14.54），三个规模的循环模型在 easy 题上的增益都小于非循环——因为 SFT 后 easy 题已经做得差不多了。Table 15 把"净增 106 个正确回答"拆开：8B 的 104 个来自 SFT 后至少做对过一次的 18 道难题，30B 是 121 个里的 120 个；OPD 主要<span class="mark-strong">把"偶尔做对"变成"稳定做对"</span>，而不是从零覆盖新题。pass@32 在 1.7B（72.22→83.33）、4B（86.67→90.00）、30B（94.44→95.56）上也涨，8B 则保持 91.11 不变，主效应是"做对的频率"。

![Figure 4：HMMT25 网格路径题的三栏案例](/img/redapt-recurrent-depth-adaptation-for-large-reasoning-models/img_ad7da52b9ca75d33257ca4fb78a0142f24dbc4602eb0fcc93a9e842147bbe1dd.png)

*图注：Figure 4。Qwen3-30B-A3B 在 HMMT25 上一道题的案例：非循环 + SFT + OPD 答 126、循环 + SFT 答 144、ReDAPT 答 2,304（正确）。三栏都给出推理摘要与判定。*

### 消融与公平性

SFT 的作用（Table 3）：3a 是架构×训练的 2×2，OPD-only 的两个循环学生为 0.07%/1.46%、SFT+OPD 为 73.96%/80.00%；3b 是推理时 pass 数消融，SFT 后 1 遍/2 遍的崩塌（4B 0.17%/3.75%，8B 0.07%/4.10%）支持"模型真的在用三遍"而不只是"多了两次计算"；3c 是 SFT 步数，0/3k/6k/12k 上循环与非循环同时改善但循环升得更快。这三组只改了一个因素（有无 SFT、推理 pass 数、SFT 步数），能支持机制归因；但 SFT 数据与评测集的重叠没有审计（只在附录 D.2 排除了 2 道 Skywork 题）。

OPD 的作用位置（Table 6、Table 20、Table 21、Table 22）：Table 6 改变的是推理时"哪几遍用 OPD 核心"，其余参数固定为 OPD 后值；数学最好的是只换第二遍（75.31 vs 全换 73.96），代码按两套均值最好的是全换（68.19/60.11，第二遍 64.61/60.50 在 v6 上略高）。附录 Table 20 给出全部 8 种赋值：数学峰值在 `010`（75.31，hard math 32.81），代码峰值在 `111`（pass@4 77.56）；`000`→`010` 在 26 道 hard 上的正确回应从 214 增到 273（832 次尝试）。Table 21 的边际贡献 $M_1/M_2/M_3$ 是 −0.39/+2.37/+1.00（数学）与 +0.34/+5.18/+5.30（代码），第一遍的边际贡献在数学上还是负的。Table 22 在固定前缀上看 next-token TV 距离：去掉第一遍的 OPD 更新在 496/500（4B）与 498/500（8B）题上影响最小。注意 Table 6 有一个论文没强调的张力：三遍全换的数学（73.96）比只换第二遍（75.31）低——"后两遍重要"支持得不错，"全换最好"只在代码上成立。

难题收益的稳健性（Table 16/17/18、Table 19）：Table 16 用每题 32 次尝试在循环 SFT 与非循环 SFT+OPD 之间挑更好的（per-problem oracle），ReDAPT 在四个规模都赢过 oracle（+3.44 到 +10.24 总均值；8B 难题 +11.54）；Table 17 逐竞赛去掉一个仍保持"增益更偏难题"；Table 18 三个难度阈值上 4B 以上都成立。反面证据在 Table 19：<span class="mark-entity">LiveCodeBench</span> 上，在两个 SFT 模型都 0/4 的题上循环学生从 OPD 多得 5.15–7.41 点，但在任一 SFT 模型解出过的题上非循环学生追回更多（8B v6 的 24 题里非循环 13.54→53.13，循环 41.67→62.50）。所以"递归更擅长难题"在代码上也成立，只是优势集中在双方都不会的题。

公平性与预算：所有对照共享同一批 SFT 数据、OPD prompts、锚点对，学生各自采样自己的轨迹，评测协议一致——这部分匹配得干净。没有匹配的是推理算力：循环模型每 token 层评估是原来的约 2 倍（Table 11），论文的"同配方"不含算力项；也没有训练随机种子、误差条、多种子重复。BFCL 只对四个 Qwen3 模型做（OLMo 与 Ministral 不支持多轮工具）。锚点不是学生自己：Qwen3 学生统一用 Qwen3-8B-Base / Klear-Reasoner-8B（数学代码）和 Qwen3-30B-A3B-Base / Thinking-2507（工具），OLMo 用 Qwen3 锚点，Ministral 用同族 14B 锚点；跨族匹配靠字节串并 mask 不匹配位置，这套工程选择没有消融。

### 训练细节

Table 12 的超参：SFT 用 AdamW（$\beta_1,\beta_2=0.9,0.95$），batch 16 序列，学习率 $3\times10^{-5}$ 到 $3\times10^{-6}$ 余弦、3% warmup，weight decay 0.01，梯度裁剪 1.0，8/16 张 GB300；OPD 用 AdamW（0.9, 0.999），batch 64 轨迹，学习率 $10^{-6}$ 恒定，weight decay 0.01（只对原权重矩阵，$\phi$ 不 decay），8/16 张。OPD 每 200 步刷新一次缓存：3,200 prompt × 4 条、温度 1.0、每条 2,048 token，候选 top-16 加尾部、$\alpha=2$；工具任务走 18,432 token 上下文并共享 2,048 token 预算；训练位置掩掉每条轨迹前 48 个可训练 token（长轨迹）与工具闭合 tag 后一位。复现缺口：锚点模型的具体版本号与获取方式、OPD prompt 的构造、评测时 math 的 "Please reason step by step..." 模板（附录 C 提到但非全文）、以及总 GPU 小时未给；代码已在 GitHub 公开。

---

## 5️⃣ 学术评价

论文没有独立的 Limitations 章节；它明确承认的只有 OLMo-3/Ministral 不支持多轮工具因而未做该任务、以及第 4 遍循环平均收益下降两点。下面把"作者承认的"、"证据直接暴露的"、"分析者的疑问"分开说。

**优点：**

1. 机制证据链是三层的，不是单点涨点。SFT 必要性有行为层（Table 3b 的 pass 消融）、激活层（Table 4 的 $A_3/A_1$ 由 0.74 翻到 1.13）、理论层（Table 8 的三遍 vs oracle）三个独立视角；后两遍的作用有干预（Table 6 只换某遍核心）、缓存重算（Table 9 的 $\lambda_{\min}$）和固定前缀 TV（Table 22）互相印证。
2. 对照铺得宽。六个模型跨 Qwen3/OLMo/Ministral 与稠密/MoE，34 个 model–benchmark 对全胜，且同配方非循环对照在全部对上也输给循环版；Table 16 里还超过了 per-problem oracle（8B 难题 +11.54），这比单纯超过起点强。
3. 理论不是装饰。Theorem A.2 的假设 $\lVert g_1\rVert\le\tau\lVert g_2+g_3\rVert$ 有可检验的充分条件（$\rho M/m$），Table 9 的 $\lambda_{\min}$ 直接按 Eq (10) 从真实缓存算；读者能复算它为什么成立、在什么条件下会失效。
4. 负面结果写得干净。OPD 后 teacher KL 与 projection loss 上升、anchors 一致位置的一致率下降 1.5–3.2 个点、LiveCodeBench 上非递归在"已解出题"组追回更多、4 遍深度收益转负——这些都指向前者不是万灵药，读起来比只报最好数字可信。

**局限：**

1. （证据直接暴露）推理算力没有对齐。3 遍让每 token 层评估翻倍（Qwen3-8B 36→72），而"同配方对照"只匹配了数据、prompt 与优化设置，没有匹配 FLOPs；因此"递归结构更好"与"2× 计算更好"两个解释尚未分开。至少需要同 FLOPs 的非循环对照（更宽模型或 2× token 预算）。
2. （作者未报告）没有训练种子与误差条。每个配置单次训练；Avg@32 / Avg@4 只是采样平均，不是训练方差。像 8B 上 72.99 vs 72.67 这种 0.32 个点的差，支撑不了"六个循环模型全部超过"的全称判断。
3. （分析者疑问）锚点是外生依赖，且没消融。所有 Qwen3 学生共用 Qwen3-8B-Base/Klear-Reasoner-8B，OLMo 跨族用 Qwen3 锚点并用字节串匹配、mask 掉不可单 token 对齐的位置，Ministral 用同族 14B。教师强弱、同族/跨族、$T^-$ 选 base 还是中间 checkpoint，会不会改变结论，论文没测。
4. （证据直接暴露）评测面偏窄。只有竞赛数学、LiveCodeBench、BFCL，BFCL 还只覆盖四个 Qwen3；没有通用能力（PPL、指令遵循）、长上下文、agentic coding，也没有"循环 + 更多任务"的负面检查。因此"更强的推理模型"严格说只在这三域成立。
5. （分析者疑问）深度与预算的解释缺位。3 遍是 Qwen3-8B 上的经验峰值（Table 2），4 遍在数学掉 2.3 个点；论文没说这是数据量、优化步数还是循环的归纳偏置造成，也没和自适应深度方法（如按 token 分配递归次数的路线）比较。当前"3 遍最优"更像预算约束下的选择。
6. （分析者疑问）SFT 数据与评测污染未审计。附录 D.2 只排除了 2 道 Skywork 题（因归一化 prompt 命中 SFT 数据），没有对 AIME25/26、HMMT25 与 Logics-STEM 做重叠检查；在竞赛数学 +13.4 这类增益上，这一点需要显式排除。

> [!ed-warning] 最需要补的对照
> 三遍循环每 token 层评估翻倍（36→72），论文的"同配方"只匹配数据、prompt 与优化，没有匹配推理 FLOPs。没有等算力对照，"递归结构更好"这个结论就还缺一块；它目前能支持的是"给定约 2× 推理计算，循环改造比非循环后训练更好"。

---

## 6️⃣ 局限与可扩展方向

1. **算力对齐**：假设增益来自递归结构而非 2× 层评估。做法是固定评测 FLOPs/生成预算，比较等算力的非循环模型（同参数更宽、或 2× 生成预算）；看数学/代码 Avg@k 与 hard 子集。若差距消失，"递归结构优于同等算力"被推翻，只剩"同配方下更好"。
2. **SFT 必要性的条件**：变量是 SFT 数据量（0/3k/6k/12k）与模型家族；看 1/2/3 遍推理的准确率曲线。若某个模型在 OPD-only 下也能学会三遍，说明必要性依赖模型或数据配比，而不是普遍规律。
3. **共享权重是否为"后两遍受益"的原因**：把三遍核心解绑（三个独立副本）或交叉冻结，重跑 Table 6/9 的 $\lambda_{\min}$ 与边际贡献。若 un-tied 也出现同样分配，Theorem A.2 的"共享把更新集中到后两遍"解释要修正。
4. **锚点选择**：换同族更大教师、弱教师、或只用 $T^+$；看 hardest 26 题增益与 teacher KL。若换锚后难题增益消失，说明 DOPD 的 $\delta$ 质量决定上限，当前结果依赖 Klear-Reasoner-8B 这类强锚。
5. **深度与任务宽度**：把 3 遍扩到 4/5 遍并相应增加 SFT/OPD 预算；在非竞赛数学与 agentic coding 上测。若 4 遍在加预算后反超 3 遍，当前"3 遍最优"是预算伪影。
6. **污染核查**：对 AIME/HMMT/LiveCodeBench 与 SFT 数据做 n-gram 或题目级去重，重算 hard 26 题与总分。若重叠比例高，难题增益的解释要回到记忆而非推理容量。

---

## 7️⃣ 最后总结

ReDAPT 把"循环深度"从架构问题变成后训练问题：权重不动，先把中间层折成三遍，再用 SFT 让模型学会走满三遍、用双锚点 DOPD 把教师相对基座的后训练偏好放大。比 +13.4 的数学均值更有价值的，是 Table 3b 的 pass 消融——OPD-only 的循环学生用 1 遍最好、SFT 后用 1 遍几乎归零，这两个数字把"装了循环"与"会用循环"彻底分开。它的边界同样清楚：每 token 层评估翻倍、单次训练没有方差、锚点是对外依赖，所以这是一篇"证明两阶段路线可行"的论文，还不是"证明递归在等算力下更优"的论文。按可信度排序，机制证据（pass 消融 + 激活 + 理论 + 缓存重算）比主表数字更硬；最该补的实验是 compute-matched 对照，其次才是锚点消融与污染核查。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **两阶段**：先 SFT 教会三遍循环（OPD-only 会崩到 0.07%/1.46%），再用 DOPD 放大 teacher−base 的 log 差偏好。
> 2. **难者更受益**：26 道 hard 题上循环模型 OPD 增益翻倍（30B +7.81→+14.54），easy 题因 SFT 已会而空间小。
> 3. **后两遍最值钱**：OPD 更新只放第一遍几乎无效（70.83→71.46），第二遍 75.31；缓存轨迹重算 $\lambda_{\min}\ge89\%$。
