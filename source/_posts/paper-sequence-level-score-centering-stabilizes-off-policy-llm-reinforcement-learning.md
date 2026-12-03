---
title: "Paper精读｜Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning"
date: '2026-12-03T14:22:00+08:00'
updated: '2026-12-03T14:42:36+08:00'
paper_reading: true
tags:
  - Paper精读
  - 强化学习
  - Off-Policy RL
categories: [强化学习与后训练, Paper]
banner_img: /img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_88e3870f9f249f23e4e9cc530fe6171fc63258b865eba92d48295aa5945d3b8b.png
banner_img_height: 30
excerpt: "SeqSC 把 token 级 score centering 推广到序列级：用 mean-one running ratio 加 optional stopping，让每个候选 token 的期望序列权重在每个前缀处都有闭式解，减掉的是\"期望加权 score\"而非\"权重乘期望 score\"，在任意策略、任意采样器下把训练-推理不一致的 drift 精确清零。15 个 mismatch 设置上，Seq-TIS、GSPO、TOPR 的平均评测准确率相对 token 级 SC 分别抬高 14.6 / 12.7 / 6.6 点，30B MoE 不重放路由时达到 SC 最终精度所需步数降到 4"
math: true
---


# Paper精读｜Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning

> [!abstract] 一句话结论
> SeqSC 把 token 级 score centering 推广到序列级：用 <span class="mark-strong">mean-one running ratio 加 optional stopping</span>，让每个候选 token 的期望序列权重在每个前缀处都有闭式解，减掉的是"期望加权 score"而非"权重乘期望 score"，在任意策略、任意采样器下把训练-推理不一致的 drift 精确清零。15 个 mismatch 设置上，Seq-TIS、GSPO、TOPR 的平均评测准确率相对 token 级 SC 分别抬高 <span class="mark-number">14.6 / 12.7 / 6.6 点</span>，30B MoE 不重放路由时达到 SC 最终精度所需步数降到 <span class="mark-number">49%–58%</span>。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning
> - **arXiv**：[https://arxiv.org/abs/2612.02448](https://arxiv.org/abs/2612.02448)（alphaXiv slug：2612.seqsc）
> - **作者**：Ruixiang Zhang（单作者）
> - **机构**：Apple
> - **日期**：2026-12-01
> - **阅读范围**：正文 §1–§7 + 附录 A–F；Table 1–11、Figure 1–10 全部核对

---

## 1️⃣ 论文想解决什么问题

LLM 的 RL 后训练把生成和更新拆在两个引擎里：推理引擎批量采样 rollout，训练引擎重算 log-prob 并更新参数。两边的 token 分布从来不完全一致——量化权重、低精度 KV cache、kernel 与精度差异、MoE 专家路由分叉、异步训练的 policy staleness，任何一项都会让采样器 $q$ 偏离训练策略 $p_\theta$。

Marek & Ryabinin (2026) 把这种不一致造成的训练不稳定归因于 **drift**：一种与奖励无关的期望梯度偏置。对任意一条 rollout 的 advantage $A$，把第 $t$ 步的期望更新按前缀 $y_{<t}$ 拆开：

$$
\mathbb{E}_{q}\!\big[A\,s_{t}(y_{t})\mid y_{<t}\big]=\underbrace{\mathbb{E}_{q}[A\mid y_{<t}]\,\bar{s}_{t}}_{\text{drift}}+\underbrace{\mathrm{Cov}_{q}\!\big(A,\,s_{t}(y_{t})\mid y_{<t}\big)}_{\text{signal}}.
$$

第二项才是"这个 token 是否让奖励变好"的学习信号；第一项只反映 $q$ 与 $p$ 的差异。常数 advantage 下信号为零，于是"常数 advantage 下期望更新是否为零"成了检验 drift 的干净判据。Score centering（SC）每步减掉采样器下的期望 score $\bar{s}_{t}=\sum_v q_t(v)s_t(v)$，使中心化 score 在 $q_t$ 下均值为零。

问题出在序列级方法上。<span class="mark-entity">GSPO</span>、TOPR、Seq-TIS 给一条 response 里所有 token 乘同一个权重 $w(y)$，权重由整条序列的重要性比率 $r(y)=\prod_t r_t(y_t)$ 构造（GSPO 用几何平均并做区间 mask，TOPR 只裁负 rollout，Seq-TIS 统一裁到 2）。这类权重让 MoE 训练可以不重放路由，代价是：选第 $t$ 个 token 时，不只改变它自己的 score，还会改变整条序列最终的 $w(y)$。把 token 级 SC 直接套上去（记作 X + SC，即 $c_t=w(y)\bar{s}_t$），残留的正是 $\mathrm{Cov}_q(W_t(y_t),s_t(y_t))$，其中 $W_t(v)=\mathbb{E}_q[w(y)\mid y_t=v]$ 是"选了候选 $v$ 之后整条序列的期望权重"。这个协方差一般不为零。

现有修补各有各的缺口。per-token TIS clipping 只裁单 token 比率，管不住序列级的 bound，还引入截断偏差；MoE routing replay 要在训练时重放推理端的专家路由，通信和显存开销大，还改变训练目标；把 kernel 和精度对齐能减小 mismatch，但没法穷尽量化、异步和路由的所有组合。真正缺的是一个<span class="mark-strong">对序列级权重也精确的中心化规则</span>。

用一个具体例子把失败机制钉住。Qwen3-30B-A3B 在 FP4 KV cache 下，早期训练每个 token 的 KL 约 <span class="mark-number">0.061 nats</span>。GSPO 的比率尺度是 $a=1/L$，长度平均后的 log ratio 大致是 $-0.061$，而 GSPO 的下界是 $\log 0.9997\approx-3\times10^{-4}$。PPO 的单边规则只在 $A<0$ 时检查下界，于是负 rollout 上 <span class="mark-number">99%–100% 的 token</span>被 mask，正 rollout 只有 0.2%。模型不是学错了，是根本没在从错误答案里学——这是 §6.1 用 Figure 7a 量化的现象，也是 SeqSC 把负 rollout mask 率降到 <span class="mark-number">14%</span> 所针对的靶子。

![Figure 2：序列级权重如何破坏 token 级 SC](/img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_88e3870f9f249f23e4e9cc530fe6171fc63258b865eba92d48295aa5945d3b8b.png)

*图注：Figure 2。(a) 在 tabular MDP 中，token 级 SC 能把 REINFORCE 和 TIS 的 drift 清零，但序列级方法即使加了 SC 仍保留大块 drift；(b) 根源是 token 级权重在 $t$ 步就固定，而后验 bound 让 $W_t(v)$ 依赖尚未采样的未来 continuation。*

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **序列 bound 不必等到生成结束再施加，可以沿前缀做 optional stopping。** 未截断的序列比率是 mean-one token 因子的乘积，在采样器下构成 martingale：给定前缀和当前候选，未来所有 continuation 的期望比率等于更新后的前缀比率。一旦把 bound 放到生成结束之后，某一步是否越界就取决于未来 token，闭式期望被破坏。改成"从左往右扫，第一次越界就停"，Doob 的 optional stopping 定理保证停住的过程仍保留条件期望，每个候选的期望权重在停点之前都成了已知量。
> 2. **把 running ratio 归一化成 mean-one，是让任意比率尺度都保持 martingale 的关键。** 序列方法用 $r_t^a$ 累积，$a=1$ 时每个因子本来均值为一；$a=1/L$（GSPO 的长度归一化）时因子均值小于一，log ratio 会被 $-\mathrm{KL}$ 一路往下推。除以 $\mu_t=\mathbb{E}_{q_t}[r_t^a]=\sum_v q_t(v)^{1-a}p_t(v)^a$ 之后，每一步的条件均值严格等于一，$a$ 取任何值都成立。这一步同时解释了 GSPO + SeqSC 为什么不再把负 rollout 全部 mask：它把几何平均比率的下移抵消掉了。
> 3. **精确性是逐前缀成立的，不是整条序列的平均性质。** Theorem 1 证明在 stop-and-mask 和 stop-and-clip 两种边界规则下，中心化项 $c_t$ 都等于 $\mathbb{E}_q[w_t s_t(y_t)\mid y_{<t}]$，所以对任意 $p_\theta$、任意 $q$、任意常数 advantage，整个 rollout 的期望更新为零。$a=0$ 时退化成标准 SC，$p=q$ 时退化成 REINFORCE，两个退化情形都对得上，说明这套构造不是为某个 baseline 定制的补丁。

![Figure 1：SeqSC 的三项主结果](/img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_fc81a86621c6dec41c1daf6515864dc5df0086d46aea960f1c2ac5cb793fa159.png)

*图注：Figure 1。(a) Qwen3-0.6B 在 $\sigma=0.01$ 权重噪声下，GSPO + SC 与 TOPR + SC 分别有 73% 和 20% 的运行崩溃，SeqSC 稳定训练；(b) 15 个 mismatch 设置的平均评测准确率，三种方法加 SeqSC 后分别比加 SC 高 14.6、12.7、6.6 点；(c) 30B MoE 在 INT4 KV 下，GSPO + SeqSC 用 55% 的步数达到 GSPO + SC 的最终训练精度。*

---

## 3️⃣ 方法解读

### 组件1：Mean-one running ratio（$M_t$）

一条沿 token 位置递推的比率，$M_t=\prod_{u=1}^{t}f_u(y_u)$，每一步的因子是 $f_t(v)=r_t(v)^a/\mu_t$，其中 $r_t(v)=p_t(v)/q_t(v)$，$\mu_t=\sum_v q_t(v)^{1-a}p_t(v)^a$ 是采样器下 $r_t^a$ 的期望，初始化 $M_0=1$。

直接拿序列比率做前缀统计有两个毛病。$a=1$ 时 $M_t$ 就是前缀重要性比率，本身是 martingale，但完整乘积 $r(y)$ 在典型长度上会集中到 $\exp(-\mathrm{KL}\cdot T)$：强 mismatch 下 $\mathrm{KL}\times T$ 能到 6–212 nats，比值衰减到接近零，Seq-TIS 的更新被冻住。$a=1/L$ 时更糟，每个 token 的 log ratio 期望是 $-\mathrm{KL}$，长度平均后整条序列的比率被系统性压到下界以下，就是开头那个"负 rollout 全被 mask"的例子。除以 $\mu_t$ 把每步因子的条件均值拉回一，$M_t$ 重新变成 mean-one martingale；$a=1/L$ 时 $\mu_t\le 1$（Jensen），这个除法正好抵消 $-\mathrm{KL}$ 下移。作者在 Proposition 2(c) 里给了展开：$\mathbb{E}_{q_t}[\log f_t]=-a^2\mathrm{KL}(q_t\|p_t)+O(\epsilon^3)$，$a$ 越小下移越弱，$a=0$ 时完全消失。

输入是每个位置采样器记录的 top-$k$ 概率和训练端的 $p_t$；对每个位置算 $\mu_t$，再逐 token 累乘。$a$ 由基方法决定：Seq-TIS 与 TOPR 用 $a=1$，GSPO 用 $a=1/L$（$L$ 是固定的最大长度，因为第 $t$ 步还不知道真实长度 $T$），token 级方法 $a=0$。

代价有三处：每个位置多一次 $O(k)$ 的 $\mu_t$ 计算；比率尺度被改写后，原来为完整序列校准的 bound 不能照搬（GSPO 的窄带需要按前缀加宽）；$\mu_t$ 只能从 top-$k$ 近似，$0<a<1$ 时这一步会带来非负的单步均值缺口，$a=1$ 时 $\mu_t=1$ 没有这个问题。

### 组件2：Optional stopping（$\tau$ 与 $\mathcal{B}_t$）

从第一个 token 开始扫描，记 $\tau=\min\{t\le T:M_t\notin\mathcal{B}_t\}$ 为第一次越界的位置；如果全程不越界则 $\tau=T+1$，停住的值记 $M_{\mathrm{stop}}=M_{\min(\tau,T)}$。$\mathcal{B}_t$ 是基方法在第 $t$ 步的 bound，只依赖前缀 $y_{<t}$ 和 advantage 的符号（GSPO 的单边带按 $A$ 的正负选上下界）。

这是<span class="mark-strong">整篇论文的支点</span>。只要 $\tau$ 是前缀可判定的停止时刻，Doob 定理给出 $\mathbb{E}_q[M_{\mathrm{stop}}\mid y_{\le t}]=M_t$，停住之后的期望权重不会因为"未来可能越界"而改变。反过来，后验 bound 让 $W_t(v)$ 依赖未采样的 $y_{>t}$——对没被选中的候选 $v$，那些未来根本不存在，闭式期望无从谈起。换成前缀停止后，两种边界处理都能写出闭式：

- **stop-and-mask**（GSPO + SeqSC）：$t<\tau$ 时 $w_t=M_{\mathrm{stop}}$，$t\ge\tau$ 时 $w_t=0$；候选权重 $W_t(v)=M_{t-1}f_t(v)$ 若更新后仍在带内，否则为零。
- **stop-and-clip**（Seq-TIS + SeqSC、TOPR + SeqSC）：所有位置 $w_t=M_{\mathrm{stop}}$；$t\le\tau$ 时 $W_t(v)=M_{t-1}f_t(v)$，$t>\tau$ 时冻结在 $M_\tau$。

两种规则的差别不只是实现细节。mask 会丢掉停点之后的整个后缀，clip 保留后缀但把权重冻结在停点值。<span class="mark-entity">TOPR</span> 的负 rollout 上界是 $c=1$，等于初始值 $M_0=1$，所以 85%–98% 的负 rollout 在最初几个 token 就撞线；这时 stop-and-clip 能让后面的 token 继续以单位权重参与，stop-and-mask 会把它们全丢掉。附录 E.3 的消融显示 TOPR 上 clip 比 mask 高 4–7 个点，原因就在这里。

代价：扫描是顺序的，虽然可以用 cumulative product 和 sequence-parallel chunking 摊到每个 token 上，但它打破了"先算完整序列比率再统一加权"的简单并行结构；bound 必须 predictable，任何依赖整条序列的统计量都不能进 $\mathcal{B}_t$；stop-and-mask 有信息损失，stop-and-clip 要额外处理单步 overshoot。

![Figure 3：两种停止后处理](/img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_07c9deb6e57c312b034a99d1123c3b018524ba60ee71877435f08a221898d39a.png)

*图注：Figure 3。(a) stop-and-mask 在 $\tau$ 处停住并把后缀 mask 掉，候选权重在带外直接置零；(b) stop-and-clip 在 $\tau$ 处锁定比率，后缀继续以 $M_{\mathrm{stop}}$ 参与。两种规则都保证停点之前的候选期望权重有闭式。*

### 组件3：闭式候选权重与中心化项

把组件2 得到的 $(w_t,W_t(v))$ 代进统一的中心化项：

$$
c_t=\sum_{v}q_t(v)\,W_t(v)\,s_t(v),
$$

更新式则是 $\hat{g}_{\mathrm{SeqSC}}=A\sum_t(w_t s_t(y_t)-c_t)$。token 级 SC 减的是 $\bar{s}_t=\sum_v q_t(v)s_t(v)$，它假设权重与候选无关；序列级权重要求把每个候选自己的期望权重乘进去。

差别可以手算出来。设某步 $q=(0.3,0.7)$，两个候选的 token 比率是 $r_A=2$、$r_B=0.571$，对应的 $p=(0.6,0.4)$；TOPR 在负 rollout 上把序列比率截到 1。若后续因子的乘积为 1，则 $W_A=\min(2,1)=1$，$W_B=\min(0.571,1)=0.571$。正确的中心化项是 $0.3s_A+0.4s_B$；token 级 SC 的期望则是 $(0.3\times1+0.7\times0.571)\bar{s}=0.7\bar{s}=0.21s_A+0.49s_B$。两者相差 $0.09(s_A-s_B)$，不为零，这就是 Eq. (4) 里那个协方差的具体形态。（此段为分析者示例，数字按定义手算。）

$W_t(v)$ 在 top-$k$ 头上逐候选算，尾部用一个共享的尾部比率 $\beta_t=\bar{q}_t/\bar{p}_t$ 折算；$c_t$ 化成头部的加权和，复杂度 $O(k)$。整个中心化项用 stop-gradient 包住，作为标量 surrogate loss 的一部分，不回传权重本身。代价是每个 token 多 $O(k)$ 次向量运算；精确性依赖全词表，top-$k$ 只是近似，$0<a<1$ 时有非负的单步均值缺口，$a=1$ 且不设 overshoot cap 时才严格。

### 组件4：三种基方法怎么映射

**GSPO + SeqSC** 沿用 GSPO 的长度归一化尺度 $a=1/L$ 和单边带（$A<0$ 查 $\ell=0.9997$，$A\ge0$ 查 $h=1.0004$，负向还有 verl 实现的 dual clip 3），边界规则用 stop-and-mask。因为短前缀的 token 少、波动大，直接套完整序列的窄带会过早停止，所以按剩余步数把 log 带加宽一个标准差：

$$
\mathcal{B}_t=\big[\ell e^{-\delta_t},\,h e^{\delta_t}\big],\qquad \delta_t=z\,a\sqrt{(L-n_t)_+ S_t/n_t},
$$

其中 $n_t$ 是已生成 token 数，$S_t=\sum_{u\le t}\mathrm{Var}_{q_u}(\log r_u)$ 是前缀上的方差和，$z=1$。这个配置在四个模型上不调参。

**TOPR + SeqSC** 用 $a=1$，负 rollout 的上界 $c=1$，正 rollout 不加权（等价于 $a=0$），边界规则用 stop-and-clip。$a=1$ 时单步因子可能从 $M_{t-1}\le c$ 一步跳到远大于 $c$，所以要把每步因子截到 $c/M_{t-1}$，再把被截掉的概率质量作为可预测的平移加回去：

$$
\tilde{f}_t(v)=\min\!\big(r_t(v),\,c/M_{t-1}\big)+\eta_t,\qquad \eta_t=1-\mathbb{E}_{q_t}\!\big[\min(r_t,\,c/M_{t-1})\big].
$$

这样 $\mathbb{E}_{q_t}[\tilde{f}_t]=1$ 仍然成立，且 $M_{\mathrm{stop}}\le 2c$（TOPR 最多 2，Seq-TIS 最多 4）。

**Seq-TIS + SeqSC** 用 $a=1$，所有 rollout 统一裁到 $c=2$，同样用 stop-and-clip 加 overshoot cap。三种方法的完整映射在 Table 1 与附录 Table 5，$g_t(v)=\min(r_t(v),2)$ 的 per-token TIS clipping 可以按 Proposition 2(g) 组合进来而不破坏精确性。

代价：每个基方法都要重新校准 bound（GSPO 的 $z$、TOPR 的 $c$、Seq-TIS 的 $c$ 和边界规则），论文给的是一组在特定模型上选定的配置，不是自动搜索出来的；GSPO 的 band widening 用到了 $L$ 和前缀方差，$L$ 变了要重算。

### 组件5：top-$k$ 实现与单步开销

推理端照旧只记录 top-$k$（主实验 $k=128$）的 next-token log-prob，训练端用尾部模型补全词表：头内用真实 $q_t(v)$，尾部的每个 token 共享建模比率 $1/\beta_t$，于是

$$
\widehat{\mu}_t=\sum_{v\in H_t}q_t(v)r_t(v)^a+\bar{q}_t^{\,1-a}\bar{p}_t^{\,a},\qquad \widehat{c}_t=\sum_{v\in H_t}\big(q_t(v)\widehat{u}_t(v)-\alpha_t p_t(v)\big)s_t(v),
$$

其中 $\widehat{u}_t(v)=\widehat{W}_t(v)\widehat{g}_t(v)$，$\alpha_t=\beta_t\widehat{u}_t(\text{tail})$。实际被采样 token 的因子始终用精确的 $q_t(y_t)$ 计算，即使它落在尾部。

全词表求和要记录所有采样概率，显存和带宽都吃不消；只记 top-$k$ 是现有 SC 实现已经在做的事，SeqSC 沿用同一份日志，不增加推理端负担。所有量在 $[T,k]$ 的张量上向量化，一次前向之后做前缀 scan、停止判定和中心化求和；附录 B.3 给了带 padding mask 和 chunking 的完整 JAX 实现。作者报告的 step time 比值是 0.97（0.6B int8）、1.01（30B FP4 KV）、1.01（30B INT4 KV），与 SC 基本同速。

代价：top-$k$ 尾部是近似，$k=32$ 时已经与全词表在噪声内（Table 6：67.5±0.7 vs 67.7±0.6），但这是经验结论，没有误差界；尾部模型在 $\bar{q}_t$ 下溢时要特殊处理；$O(k)$ 虽小，仍要在每个 token 上多做几次乘加。

> [!ed-warning] 定理的精确性与实现之间隔着一层近似
> Theorem 1 假设全词表、正支撑、$T$ 有界、$a_t$ 与 $\mathcal{B}_t$ 可预测；代码里跑的是 top-$k$ 尾部模型、overshoot cap 的 $\widehat{\eta}_t$、以及按实际 token 数归一化的 batch。论文给了单步均值缺口的公式，却没给端到端误差界。我会把 15 个设置上的结论当作"在 $k=128$ 下成立"，而不是"定理保证"。

### 公式链：从 drift 到闭式中心化

**Eq. (1)：drift 与 signal 的分解。** 对前缀 $y_{<t}$ 取条件期望，$\mathbb{E}_q[A s_t(y_t)\mid y_{<t}]=\mathbb{E}_q[A\mid y_{<t}]\mathbb{E}_{q_t}[s_t]+\mathrm{Cov}_q(A,s_t\mid y_{<t})$，而 $\mathbb{E}_{q_t}[s_t]=\bar{s}_t$。第一项在常数 advantage 下不为零，方向由 $\bar{s}_t=-\nabla_\theta\mathcal{H}(q_t,p_t)$ 决定：正 advantage 的前缀把 $p_\theta$ 往 $q$ 拉，负 advantage 的前缀把它推离 $q$。分组减均值（GRPO 式）消不掉这一项，因为固定前缀后 $\mathbb{E}_q[A\mid y_{<t}]$ 一般不为零。

> 人话：模型在"该学"和"不该学"之外，还被一股与奖励无关的力推着走，这股力只来自采样器和训练器的分布差。

**Eq. (3)：统一更新式。** $\hat{g}=A\sum_t(w_t s_t(y_t)-c_t)$。基方法决定 $w_t$，$c_t=0$ 是不做中心化，$c_t=w_t\bar{s}_t$ 是 token 级 SC，$c_t=\sum_v q_t(v)W_t(v)s_t(v)$ 是 SeqSC。判断一个中心化规则是否精确，就看 $\mathbb{E}_q[w_t s_t\mid y_{<t}]=c_t$ 是否在每个前缀成立。

**Eq. (4)：token 级 SC 在序列权重下的残留。** $\mathbb{E}_q[w(y)(s_t-\bar{s}_t)\mid y_{<t}]=\mathrm{Cov}_{q_t}(W_t(y_t),s_t(y_t))$。推导只用两步：先对 $\mathcal{F}_t$ 取条件把 $w(y)$ 换成 $W_t(y_t)$，再用 $\bar{s}_t$ 的可预测性把第二项拆成 $\mathbb{E}[W_t]\mathbb{E}[s_t]$。对未截断的 $r(y)$，这个协方差等于 $-M_{t-1}\bar{s}_t$——正好是 REINFORCE drift 的相反数，量级相当，所以"加个 SC 就好了"在序列方法上不成立。

**Eq. (5)：精确中心化的目标。** $c_t=\mathbb{E}_q[w_t s_t(y_t)\mid y_{<t}]=\sum_v q_t(v)W_t(v)s_t(v)$。难点全在 $W_t(v)$：它是对未来 continuation 的期望。token 级权重下 $W_t(v)=g(r_t(v))$ 当场可算；未截断序列比率下 $W_t(v)=M_{t-1}r_t(v)$ 也可算（未来因子的条件均值为一）；只有后验 bound 让它不可算。

**Eq. (7)：mean-one 因子。** $\mu_t=\sum_v q_t(v)^{1-a}p_t(v)^a$，$f_t(v)=r_t(v)^a/\mu_t$。推导：$\mathbb{E}_{q_t}[r_t^a]=\sum_v q_t(v)(p_t(v)/q_t(v))^a=\sum_v q_t^{1-a}p_t^a$，所以 $\mathbb{E}_{q_t}[f_t]=1$。$a=1$ 时 $\mu_t=\sum_v p_t(v)=1$，$f_t=r_t$，回到精确前缀比率；$a=0$ 时 $\mu_t=1$，$f_t=1$，$M_t\equiv1$。

**Eq. (8)：停止时刻。** $\tau=\min\{t\le T:M_t\notin\mathcal{B}_t\}$，全程不越界取 $T+1$。因为 $\mathcal{B}_t$ 只依赖前缀，$\tau$ 是 stopping time，Doob 定理适用：$\mathbb{E}_q[M_{\mathrm{stop}}\mid y_{\le t}]=M_t$。

**Eq. (9)：两种边界规则的权重。** stop-and-mask 下 $w_t=M_{\mathrm{stop}}\mathbf{1}\{t<\tau\}$，$W_t(v)=M_{t-1}f_t(v)$ 若在带内否则 0；stop-and-clip 下 $w_t=M_{\mathrm{stop}}$，$t\le\tau$ 时 $W_t(v)=M_{t-1}f_t(v)$，$t>\tau$ 时 $W_t(v)=M_\tau$。

**Theorem 1（精确性）。** 固定 advantage 的符号，假设每步的 $a\ge0$ 和 $\mathcal{B}_t$ 只依赖前缀、$T\le L$。在两种边界规则下，$c_t=\mathbb{E}_q[w_t s_t(y_t)\mid y_{<t}]$ 对每个前缀成立，因此 $\mathbb{E}_{y\sim q}[\hat{g}_{\mathrm{SeqSC}}]=0$。证明主线：先证前缀恒等式（Eq. 10），再用 optional stopping 把 $M_{\mathrm{stop}}$ 换成 $M_t$ 或 $M_\tau$，最后对候选求和；stop-and-mask 在 $\tau$ 处 $w_\tau=0$ 但 $c_\tau$ 可以非零，这一点在证明里单独处理。

> 人话：停在前缀上，未来的不确定性被 martingale 性质吸收掉，剩下的期望都能当场算出来。

**Corollary 1（符号分解）。** advantage 同时取正负时，$\mathbb{E}_q[\hat{g}_t\mid\mathcal{F}_{t-1}]=\mathrm{Cov}_q(A^+,X_t^+)-\mathrm{Cov}_q(A^-,X_t^-)$，其中 $X_t^\pm$ 是按固定符号规则算出的中心化 score。即使 GSPO/TOPR 的 bound 依赖 $A$ 的符号，残留的也只是奖励相关的协方差，不再有 reward-independent 的漂移。

**Eq. (12)：前缀带加宽。** $\delta_t=z a\sqrt{(L-n_t)_+S_t/n_t}$。推导：$\log M$ 在剩余 $L-n_t$ 步上的方差约等于 $a^2(L-n_t)S_t/n_t$，开方就是一个标准差；$S_t$ 用前缀上 $\log r_u$ 的方差和估计，并且只用前缀的候选分布，所以 $\mathcal{B}_t$ 可预测。

**Eq. (13)：overshoot cap。** 把单步因子截到 $c/M_{t-1}$，再加回被截掉的均值 $\eta_t$。$\eta_t$ 只依赖前缀，所以 $\mathbb{E}[\tilde{f}_t]=1$ 保持不变；$M_{\mathrm{stop}}\le 2c$ 的推导是：未越界时 $M_T\le c$，越界那一步 $M_{\tau-1}\le c$ 且 $\tilde{f}_\tau\le c/M_{\tau-1}+\eta_\tau$，所以 $M_\tau\le c+M_{\tau-1}\eta_\tau\le2c$。

**Eq. (14)–(15)：top-$k$ 尾部。** 头部用真实 $q_t$，尾部按 $\beta_t=\bar{q}_t/\bar{p}_t$ 折算，$\widehat{\mu}_t=\sum_{H_t}q r^a+\bar{q}^{1-a}\bar{p}^a$；中心化项利用 $\sum_{v\notin H_t}p_t(v)s_t(v)=-\sum_{v\in H_t}p_t(v)s_t(v)$ 把尾部并回头部，得到 $\widehat{c}_t=\sum_{H_t}(q_t\widehat{u}_t-\alpha_t p_t)s_t$。

**Eq. (16)：surrogate loss。** $\mathcal{L}_{\mathrm{SeqSC}}=-A\sum_t(\mathrm{sg}[w_t g_t]\log p_t(y_t)-\sum_v\mathrm{sg}[q_t W_t g_t]\log p_t(v))$。所有系数被 stop-gradient 固定，梯度只经过 $\log p$，与 REINFORCE 的 score-function 估计保持一致。

### 组件之间怎么连

一个训练步的端到端数据流：

1. **采样**：推理引擎采样一组 rollout，记录每条序列每个位置的 top-$k$ 采样概率 $q_t$ 和采样 token 的 log-prob，不做提前终止，也不重放 MoE 路由。
2. **前向**：训练引擎对同一批 $(y,A)$ 做一次并行前向，得到每个位置的 $p_t(v)$ 和 token 比率 $r_t(v)$，形状 $[T,k]$。
3. **前缀统计**：逐位置算 $\mu_t$（$[T,1]$）和 $f_t$，沿 $T$ 做累乘得到 $M_t$；用 $\mathcal{B}_t$ 扫出 $\tau$，得到 $w_t$ 和 $W_t(v)$（$[T,k]$）。
4. **中心化与损失**：用 $W_t$ 算 $c_t$（$[T]$），组装成标量 loss：$-A\sum_t(\mathrm{sg}[w_t]\log p_t(y_t)-\sum_v \mathrm{sg}[q_t(v)W_t(v)]\log p_t(v))$。
5. **反向**：梯度只经过 $\log p_t$，权重和中心化系数都被 stop-gradient 固定。

整条链里只有第 3、4 步是新的，第 1、2 步与标准 GSPO/TOPR/Seq-TIS 完全一致。

---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型与任务**：Qwen3-0.6B、4B、8B 三个 dense 模型在 Countdown 上训练；<span class="mark-entity">Qwen3-30B-A3B</span>（MoE）在 INTELLECT-2 的数学子集上训练。所有方法共用同一组 group-centered advantage 和普通 SGD（学习率 $10^{-2}$，每个 batch 一步），每个 prompt 8 条 rollout，只有 mismatch 修正项不同。
- **15 个 mismatch 设置**：0.6B 上三档权重噪声（$\sigma=0.01/0.02/0.05$）、int8 量化、64 步刷新的 stale sampler；4B 与 8B 上 KL 校准的 mild/strong 噪声、int8、stale；30B 上 FP4 KV 与 INT4 KV 两种量化。早期 per-token KL 从 0.002 到 0.27 nats，跨度超过两个数量级。
- **基线**：Seq-TIS、GSPO、TOPR 各自单独跑、加 token 级 SC、加 SeqSC，共 9 种组合。
- **指标**：用训练后的 bf16 策略在留出 prompt 上算评测准确率，报告最终中位数（崩溃时分布双峰，中位数比均值稳）；训练准确率是采样 rollout 的均值；"崩溃"定义为最后 5% 步的平均训练准确率低于峰值的一半。
- **运行数**：每个设置 3–80 次独立运行，随机种子同时固定采样器噪声和 prompt 顺序；0.6B 的 $\sigma=0.01/0.02$ 各 30 次，$\sigma=0.05$ 80 次，int8 10 次，stale 20 次，4B/8B 每个设置 10 次，30B 每个设置 20 次。

### 核心结果

| **方法** | **0.6B 平均** | **4B 平均** | **8B 平均** | **30B 平均** | **15 设置总平均** |
|---|---|---|---|---|---|
| Seq-TIS | 52.9 | 66.6 | 69.3 | 45.9 | 60.0 |
| Seq-TIS + SC | 45.6 | 65.6 | 69.0 | 46.5 | 57.3 |
| **Seq-TIS + SeqSC** | **65.3** | **80.5** | **80.9** | **53.2** | **71.9（+14.6）** |
| GSPO | 17.6 | 41.8 | 25.6 | 4.6 | 24.5 |
| GSPO + SC | 49.2 | 64.8 | 74.4 | 49.5 | 60.1 |
| **GSPO + SeqSC** | **64.3** | **82.4** | **82.8** | **54.8** | **72.8（+12.7）** |
| TOPR | 20.7 | 52.3 | 34.2 | 4.3 | 30.6 |
| TOPR + SC | 54.9 | 78.1 | 77.4 | 52.5 | 66.8 |
| **TOPR + SeqSC** | **67.2** | **81.9** | **81.9** | **54.6** | **73.4（+6.6）** |

*数据来自 Table 2，单位为最终评测准确率（%），每列是该模型 4–5 个 mismatch 设置的平均；最后一列是 15 个设置的总体平均，括号内为相对同方法 + SC 的差值。*

三个读法分开说。第一，加 SeqSC 之后三种方法收敛到同一水平（<span class="mark-number">71.9–73.4</span>），而它们加 SC 时分散在 57.3–66.8——差距主要来自"中心化是否精确"，而不是基方法的 clip 形状。第二，<span class="mark-entity">Seq-TIS</span> + SC 比 Seq-TIS 单独还低（57.3 vs 60.0），这是全文最直接的反例：在序列级权重上套 token 级 SC 不是"没帮助"，而是主动注入 drift；§3 的 tabular 计算预测了这一点（未截断比率加 SC 后 drift 达到 REINFORCE 的 0.93–0.99），LLM 实验对上了。第三，GSPO 的增益最大（+12.7），TOPR 最小（+6.6），但 TOPR 的起点也最高（+SC 已经 66.8）。TOPR + SeqSC 的 73.4 是总体最高，GSPO + SeqSC 在 30B 上最高（54.8 vs 49.5），两者的差别在噪声范围内。

崩溃率方面，pooled 15 个设置：GSPO 从 66% 降到 9.3%（+SC）再降到 <span class="mark-number">0.7%</span>（+SeqSC）；TOPR 从 54% 降到 2.8% 再降到 2.1%；Seq-TIS 是 5.1%、3.1%、3.1%——但 Seq-TIS 的低崩溃率是假象，强 mismatch 下它的后验截断比率衰减到 0.02 以下，更新被冻住，评测准确率停在初始化附近 2 个点内，看起来"没崩"其实是"没学"。SeqSC 的停止比率把 batch 均值维持在 1.00–1.01，四个停滞设置全部恢复。

30B MoE 不重放路由时，GSPO + SeqSC 达到 GSPO + SC 最终训练精度所需步数是 FP4 下 <span class="mark-number">49%</span>、INT4 下 55%；TOPR + SeqSC 是 45% 和 58%。单步耗时与 SC 的比值是 0.97–1.01，所以步数减少基本能兑现成墙钟时间。

![Figure 6：30B MoE 的训练步数](/img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_ffc6bb64f5289405048a08451ab687bf2fb991b7428cc45234a61ce4fdc1b01a.png)

*图注：Figure 6。Qwen3-30B-A3B 在 FP4（a）与 INT4（b）KV cache 下，GSPO/TOPR 加 SC 与加 SeqSC 的训练准确率曲线；竖线标出 GSPO + SeqSC 与 GSPO + SC 达到 GSPO + SC 最终精度的位置，对应 49% 与 55% 的步数。*

### 消融与公平性

**Table 3 把 GSPO 的改动拆成两步**，这是理解全文分量最关键的一张表。在 $\sigma=0.01$ 的 0.6B 上：GSPO 本身 7.1 分、70% 崩溃；加 token 级 SC 到 15.0 分、73% 崩溃；把后验 mask 换成 stopped mean-one ratio（仍用 token 级 SC）后跳到 65.3 分、0% 崩溃；再换成 SeqSC 的精确中心化，66.6 分、0% 崩溃。$\sigma=0.02$ 的走势相同（4.4/73% → 48.5/7% → 65.7/0% → 66.3/0%）。

这张表说明两件事。<span class="mark-strong">稳定性主要来自 optional stopping</span>：只换停止规则就把崩溃从 73% 打到 0，分数从 15 拉到 65。精确中心化在 GSPO 上只再加约 1 分（训练 +0.9±0.1，评测 +0.5±0.4）。作者没有回避这一点，正文明确写"$a=1/L$ 让单 token 的 $W_t(v)$ 变化很小"。标题里的 centering 更像是理论保证，真正救训练的是前缀停止。

在 $a=1$ 的 Seq-TIS 上，中心化的分量重得多：只停止、仍用 token 级 SC，tabular MDP 里还残留 REINFORCE drift 的 0.80–0.98；换成 SeqSC 才降到 $<10^{-14}$。这解释了为什么 Seq-TIS + SeqSC 比 + SC 高 14.6 点，而 GSPO 只高 12.7 点——GSPO 的 SC 基线已经被停止规则救活了。

**Table 10 是反向对照**：只做 optional stopping、不做任何中心化（$c_t=0$），在量化和 staleness 设置下 100% 崩溃；不做序列 bound、只用无权重 REINFORCE + SC（$a=0$）在量化下稳定，但在 0.6B 的 64 步 staleness 下崩 65%。两者缺一不可。

**Table 11 拆 TOPR/Seq-TIS 的边界规则**：TOPR 的负 rollout 上界等于 1，85%–98% 的负 rollout 很早就撞线，stop-and-clip 比 stop-and-mask 在噪声/量化列高 4.5–7.1 点（67.0/82.2/54.6 vs 62.5/75.1/51.9）；再加 per-token TIS clipping 能把 staleness 崩溃清零（0.6B 75.8，4B/8B 85.9），代价是 dense 噪声下掉 1.6–1.9 点，30B 上则干脆不用（54.6 vs 52.2）。Seq-TIS 的结论类似：stop-and-clip + TIS 在 4B/8B 最强，stop-and-mask 在 0.6B/30B 更强。

公平性上，所有方法共享同一批 rollout、同一 SGD、同一学习率、同一 batch 大小，只有 mismatch 修正项不同，这一点做得干净。运行数在设置间不齐（10–80），但 paired 比较用同一随机种子配对，Table 9 给了 bootstrap 置信区间和 Wilcoxon $p$ 值：Seq-TIS 在 14/15 个设置 $p<0.01$（15 个全 $p<0.05$），GSPO 13/15 个 $p<0.01$，TOPR 11/15 个 $p<0.01$。例外也如实报告：TOPR 在 0.6B int8 上 −2.1 分（$p=0.004$），作者归因于固定的 per-token TIS clipping，没有给自适应方案。

没对齐的地方：论文没有把 SeqSC 与 routing replay 做墙钟对比，也没有和 DeepSeek-V3.2 的 negative-rollout 过滤、SAPO 的平滑门控同台；"不用 routing replay"的收益只以训练步数呈现，缺少端到端吞吐和显存数据。

![Figure 7：机制诊断](/img/paper-sequence-level-score-centering-stabilizes-off-policy-llm-reinforcement-learning/img_cb8a6f1fcf492a787db2c652088314e0dffcf40775f2054821416a5ce23e41df.png)

*图注：Figure 7。(a) 除以 $\mu_t$ 抵消 GSPO 长度平均 log ratio 的 $-\mathrm{KL}$ 下移，负 rollout 的 mask 率从 99%–100% 降到 14%；(b) $a=1$ 时 Seq-TIS + SC 的完整比率随 $\mathrm{KL}\times T$ 衰减到零，optional stopping 把 Seq-TIS + SeqSC 的平均权重维持在 1 附近，并救回四个停滞设置。*

### 训练细节

- 优化器：plain SGD，学习率 $10^{-2}$，每个 rollout batch 一次梯度步；没有 Adam，没有学习率调度。
- Batch：0.6B 为 64 prompt × 8 rollout = 512 条，最大长度 512；4B/8B 同样 512 条，最大长度 1024；30B 为 16 prompt × 8 = 128 条，最大长度 1024，TP=4。
- 训练步数：0.6B/4B/8B 的噪声设置 300 步，int8 与 stale 1200 步；30B 两种 KV 设置各 800 步。
- 日志：推理端记录 top-128 的采样 log-prob；主实验 $k=128$，Table 6 比较 $k=32$ 与全词表。
- 未报告：GPU 型号与数量（只说"single 8-GPU nodes"）、总 GPU 小时、代码仓库链接、30B 的专家并行切分细节。

---

## 5️⃣ 学术评价

**优点：**

1. **Theorem 1 是真的普适，不是为某个 baseline 凑的。** 它允许任意 $a\ge0$、任意依赖前缀的 bound、任意策略与采样器、advantage 的两种符号，还把 $a=0$ 与 $p=q$ 两个退化情形收进 Proposition 2。一个中心化规则能同时覆盖 REINFORCE、TIS、Seq-TIS、GSPO、TOPR，这种覆盖面本身就是贡献。
2. **"bound 改成前缀停止"是结构性的一步，不是调参。** 后验 bound 让 $W_t(v)$ 依赖未采样的未来，这是死结；optional stopping 把"未来是否越界"换成"现在是否越界"，martingale 性质才保得住。Figure 2b 把这一点画得很清楚，读者不需要读证明也能明白为什么要这么改。
3. **实验做得实。** 4 个模型、15 个 mismatch、3 个基方法 × 3 种中心化、3–80 次运行、paired 统计、崩溃用运行级定义而不是只看均值；Table 3 和 Table 10 把"停止"和"中心化"分开，没有把两个改动混在一起报一个总数。
4. **代价写得诚实。** $O(k)$、step time 0.97–1.01、top-$k$ 的均值缺口、batch 按实际 token 数归一化会引入 $\mathrm{Cov}(G,N^{-1})$，这些都在正文或附录里，没有藏。

**局限：**

1. **标题的重心与实际增益的重心不完全一致。** Table 3 显示 GSPO 上从 15.0 到 65.3 靠的是 optional stopping，精确中心化只再加 0.9 训练分、0.5 评测分。作者自己在 §6.2 承认 $a=1/L$ 时 $W_t(v)$ 的候选间差异很小。论文的贡献是"停止 + 精确中心化"的组合，但读者若只看标题，会以为 centering 是稳定性的主因。我的判断：在 $a=1$ 的 Seq-TIS 上 centering 确实是主角（残留 drift 0.80–0.98 → $<10^{-14}$），在 $a=1/L$ 的 GSPO 上主角是停止。
2. **单作者、无代码。** 只有 Algorithm 1–3 和一个 JAX 片段，没有仓库链接；8-GPU、SGD、Countdown/INTELLECT-2 的复现门槛不低，Table 6 的 $k=32$ 结论也没有脚本可查。
3. **基线选择偏窄。** 只跟 token 级 SC 比，没有跟 routing replay（系统级方案）、DeepSeek-V3.2 的负 rollout 阈值过滤、SAPO 的 smooth gate 比。"不用 routing replay"是论文的卖点之一，但缺少与 routing replay 的直接对照，读者无法判断省下的通信/显存在墙钟上值多少。
4. **任务面窄。** dense 模型全在 Countdown（合成算术），30B 只用 INTELLECT-2 数学子集；没有代码生成、工具调用、多轮 agent、长上下文。序列级 RL 恰恰在 agent 场景最常用，这部分没有证据。
5. **固定配置的边界。** TOPR + SeqSC 在 0.6B int8 上退步 2.1 分（$p=0.004$），说明 per-token TIS clipping 的"全模型统一开/关"不是最优；GSPO 的 $z=1$ 在 0.6B 上校准后直接套到 30B，虽然附录 E.2 显示 $z\in\{1.65,3\}$ 和更宽的带在 0.6B 上不敏感，但 30B 上没有做同样的敏感性扫描。
6. **理论假设与实现之间有缝。** Theorem 1 要求全词表、正支撑、$T$ 有界、$a_t$ 与 $\mathcal{B}_t$ 可预测；实际实现用 top-$k$ 尾部模型、overshoot cap 的 $\widehat{\eta}_t$ 近似、batch 按实际 token 数归一化。论文给了单步均值缺口的公式，但没有端到端的误差界，也没有量化这些近似对 15 个设置结论的影响。

> [!ed-quote] 我对这篇的分量判断
> 理论贡献在"停止时刻"这一层，不在"减掉期望"这一层。减期望是 SC 已经做过的事；把序列 bound 变成前缀 stopping time，才让闭式期望重新存在。这也是为什么 GSPO 上停止贡献 50 分、中心化只贡献 1 分，而 Seq-TIS 上中心化不可替代——$a$ 越接近 1，候选权重的差异越大，精确中心化越值钱。

---

## 6️⃣ 局限与可扩展方向

- **把 SeqSC 用到多轮 agentic RL。** 多轮轨迹的长度本身就是 stopping time，Theorem 1 的设定天然适配；值得看的是工具调用失败、环境奖励稀疏时，前缀停止会不会过早截断关键的后半段。指标：长 horizon 任务的 pass@1、崩溃率、平均轨迹长度。
- **与 routing replay 做墙钟对比。** 假设：SeqSC 省下的通信/显存能抵消前缀 scan 的开销；改变变量为是否重放路由；看端到端 step time、显存峰值、达到同精度所需 GPU 小时。若 30B 上 SeqSC 的墙钟优势消失，论文的工程卖点就要打折。
- **自适应 band。** 现在 $z=1$ 是 0.6B 校准后全局沿用；可以按前缀方差和模型规模自适应，检验 30B 上是否还能保持 0% 崩溃和 54.8 的精度。
- **把 top-$k$ 缺口纳入 bound 校准。** 既然 $0<a<1$ 时有非负的单步均值缺口，可以把它作为 $\mathcal{B}_t$ 的修正项，看能否在 $k=32$ 时进一步逼近全词表。
- **与 SAPO 的平滑门控组合。** SAPO 用平滑 gate 替代硬 bound，SeqSC 的停止规则依赖硬 bound；两者能否拼成一个既有平滑梯度又有闭式期望的版本，是一个具体的理论问题。
- **代码生成与工具调用上的验证。** 若序列级 RL 在 agent 场景的收益主要来自长序列权重，SeqSC 应该在 SWE 类任务上比 Countdown 更明显；反之若没有增益，说明 drift 不是那些场景的主要瓶颈。

---

## 7️⃣ 最后总结

这篇论文解决的问题很具体：序列级 RL 的权重让 token 级 score centering 失效，残留的协方差 drift 能把训练推崩。它的解法也具体：把后验 bound 换成前缀 optional stopping，用 mean-one running ratio 保住 martingale 性质，于是每个候选的期望权重在前缀处可算，中心化项可以精确减掉。<span class="mark-strong">Theorem 1 是全文最硬的部分</span>，实验则诚实地显示"停止"负责稳定性、"中心化"负责在 $a=1$ 时清掉最后那点 drift——两者合起来，才让 GSPO/TOPR/Seq-TIS 在 15 个 mismatch 设置上从 57–67 分抬到 72–73 分，并让 30B MoE 不重放路由也能把步数减半。

它的边界同样清楚：单作者、无代码、任务集中在算术与数学、没有和 routing replay 或 SAPO 同台，GSPO 上精确中心化的边际增益只有约 1 分。我会把它当作"序列级 off-policy 修正"的基准论文来读，而不是"SC 万能"的证明。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **序列级权重让 token 级 SC 失效**：一条 response 共用一个 $w(y)$，选 token 会改变最终权重，残留 $\mathrm{Cov}(W_t(y_t),s_t(y_t))$ 就是 drift。
> 2. **optional stopping 是解结的关键**：mean-one running ratio 是 martingale，停在前缀上保住条件期望，$W_t(v)$ 才有闭式，$c_t=\sum_v q_t(v)W_t(v)s_t(v)$ 才能逐前缀精确。
> 3. **实验分量要拆开看**：稳定性主要来自停止（GSPO 15.0→65.3），精确中心化在 $a=1$ 的 Seq-TIS 上才是主角（残留 drift 0.80–0.98 → $<10^{-14}$）；总体 +14.6/12.7/6.6 点，30B 步数减半。
