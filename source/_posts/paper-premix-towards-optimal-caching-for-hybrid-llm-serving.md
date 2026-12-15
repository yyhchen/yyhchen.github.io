---
title: "Paper精读｜Premix: Towards Optimal Caching for Hybrid LLM Serving"
date: '2026-12-15T14:05:00+08:00'
updated: '2026-12-15T14:11:31+08:00'
paper_reading: true
tags:
  - Paper精读
  - KV Cache
  - 推理系统
  - Agent
categories: [模型架构与推理效率, Paper]
banner_img: /img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_5a2053f2ac1cfb1c738cbe38dd6a1654658171a826756097991e04f924ecf55e.png
excerpt: "把混合注意力模型的全部缓存——全注意力 KV、线性注意力 recurrent state、滑窗 KV——放进一张 RadixGraph，用 requires 与 derives 两类边记录哪些缓存必须凑齐才可用和丢掉一个要重算多久，再用由此算出的价格驱动淘汰、分层、调度与路由。在三个混合模型、…"
math: true
---

# Paper精读｜Premix: Towards Optimal Caching for Hybrid LLM Serving

> [!abstract] 一句话结论
> 把混合注意力模型的全部缓存——全注意力 KV、线性注意力 recurrent state、滑窗 KV——放进一张 <span class="mark-entity">RadixGraph</span>，用 requires 与 derives 两类边记录"哪些缓存必须凑齐才可用"和"丢掉一个要重算多久"，再用由此算出的价格驱动淘汰、分层、调度与路由。<span class="mark-strong">在三个混合模型、三条 agent 轨迹上，平均吞吐是 SGLang / vLLM / Marconi 的 7.1× / 2.8× / 3.3×</span>，并把 vLLM 与离线最优缓存之间的 miss 代价缺口补上 <span class="mark-number">59–99%</span>。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Premix: Towards Optimal Caching for Hybrid LLM Serving
> - **arXiv**：[https://arxiv.org/abs/2612.17776](https://arxiv.org/abs/2612.17776)
> - **作者**：Yi Pan, Yibo Wu, Kan Zhu, Ziming Mao, Shu Liu, Hanfei Yu, Yiyu Liu, William X. Zheng, Ziyun Chen, Xingyang Li, Hongtao Zhang, Yichuan Wang, Yibo Peng, Kunjun Li, Baris Kasikci, Ion Stoica
> - **机构**：UC Berkeley / University of Washington / Harvard University / MIT / Perplexity AI
> - **日期**：2026-12-10
> - **阅读范围**：正文 §1–§9 + 附录 A–F（定理证明、离线最优 ILP、接口表、仿真器对齐表）；未获取外部代码仓库

---

## 1️⃣ 论文想解决什么问题

先看贯穿全文的一个例子。一个 coding agent 在 5 万 token 的仓库上下文里改了一行代码，调工具，14 秒后发出下一次请求：这一轮只多出 1K 个新 token，其余 59K 全在上一轮的缓存里。对混合注意力模型（hybrid LLM，把大部分层换成线性注意力或滑窗注意力），要复用这 59K，必须同时有三样东西——全注意力层的 KV cache（可复用任意前缀）、线性注意力在恢复点上的一份 recurrent state（循环状态，只认精确位置）、滑窗层最后 $W$ 个 token 的 KV。缺任何一样，prefill 只能退到上一次三样都齐的位置重来。

![Figure 1：三类层恢复请求所需的缓存](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_5a2053f2ac1cfb1c738cbe38dd6a1654658171a826756097991e04f924ecf55e.png)

*图注：原文 Figure 1。恢复位置 $p$ 处三类层各需要什么：全注意力要 $[0,p)$ 的 KV，线性注意力要恰在 $p$ 的一份 state，滑窗注意力要 $[p-W, p)$ 的窗口 KV；$p$ 之后的 token 才逐层新算。*

作者在论文里反复用的最小例子是一个 6 块的 agent context：KV 块 $k_1 \dots k_6$，循环状态的检查点落在块 2、4、6 之后（记作 $\sigma_2, \sigma_4, \sigma_6$），另有一个子 agent 在 $k_4$ 之后 fork 出去。旧系统在哪一步失败：vLLM 与 SGLang 把 KV 与 state 放进同一个内存池，却仍按各自的 LRU 淘汰。池子一起分配、淘汰却分开决策，后果就是这个例子里最常见的一幕——LRU 先丢掉块 4 之后的 $\sigma_4$ 和最后两块 KV，于是 $k_1, k_2$ 留着的 KV 无人可用，下一个请求要重算 4 个块（Figure 2）。

这里其实叠着两个性质不同的依赖：

1. **复用依赖（reuse dependency）**：state 与它前面的 KV 必须同时存在才可用，二者互补。只留 KV 不留 state，或者只留 state 不留 KV，都等于没留。
2. **价值依赖（value dependency）**：一个请求只会从"最新的可用恢复点"恢复，所以 $\sigma_4$ 在的时候 $\sigma_2$ 一文不值；$\sigma_4$ 被淘汰后，$\sigma_2$ 才突然值钱。原文用超模与次模来刻画这两条：互补让价值超模（一起才值钱），可替代让价值次模（越多越不值钱），因此 KV 缓存那套"每块按重算成本独立计价"的结论在这里从根上失效。

这不是纸上谈兵。作者用自家 computer-use agent 的生产轨迹（18.9 万次模型调用、8.9K 个会话，只收 metadata）和两条公开轨迹（TraceLab、AgentX）量化了这一点：中位请求带 59K 上下文却只有 1K 新 token，<span class="mark-number">96.4%</span> 的 prompt token 可复用；中位复用间隔 14 秒，16.8% 的复用隔了一分钟以上；中位会话发 10 次调用、90 分位 57 次，只保留每个 context 的最新 state 会重算 53% 的 prefill token，而 Qwen3.8-27B 的一份 state 就顶 2350 个 token 的 KV。

![Figure 4：SGLang 在生产轨迹上的前缀缓存](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_0b51d18246cde3372d8ccb1001036b162515cd97a1c36ed4d6bdd8de56bad0a6.png)

*图注：原文 Figure 4。(a) P99 TTFT 的构成随请求率上升：重算与"等别人重算"合计吃掉 66–88%；(b) GLM-5.3-Flash 上重算的成因，缺 state 占 62%；(c) 内存构成：state 占 SGLang GPU 内存的 46%，而其中 95% 再没被用过。*

数字更直接：在第一个违反 10 秒 P99 TTFT SLO 的请求率上，SGLang 在 Qwen3.8-27B 上重算了 <span class="mark-number">79%</span> 的 prefill token；同样内存下，离线最优缓存可以省掉至少 54% 的重算与加载时间，把 P99 TTFT 压到 1/2.5。更关键的一条对照是——把 KV 与 state 分开、但给每一类"各自最优"的离线策略（并搜索最优内存切分），P99 TTFT 仍比联合最优高 28–123%。<span class="mark-strong">这说明浪费不是"没调好"，而是"分开定价"这件事本身错了。</span>

现有的修补都在各自的一类上做文章：Marconi 决定循环状态存哪里、怎么随前缀一起淘汰，HYPIC 让缓存位置无关，Tail-Replay 靠重放补回线性注意力的失配，DASC 压缩状态，SGLang 的统一内存池与 Jenga 只管分配。它们都还没有回答"这两类缓存应该放在一起估多少价"。本文的答案是 RadixGraph，以及建在它上面的服务系统 <span class="mark-entity">PREMIX</span>。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **缓存的价值是依赖感知的，不能逐个对象估**：state 与它前面的 KV 互补（凑齐才可用），同一条路径上的多个 state 互相替代（只会用最新那个）。前者让价值超模、后者让价值次模，KV 缓存"每块独立计价"的整套结论因此失效——论文用 Theorem 1 证明，带单位重算成本的离线混合缓存已经是强 NP-hard。
> 2. **把 restore point 当成对象，问题就退回 KV 缓存的形状**：令 $\pi(u)$ 为"$u$ 加上它沿 requires 能到达的所有对象"，则互补性被封进单个点内部，剩下的只是 derives 边上的可加距离。于是"取最新可用恢复点"等价于 KV 缓存的"取最长前缀"，成本感知缓存里成熟的 Landlord 策略可以直接搬过来（Theorem 2）。
> 3. **理论的三个前提在真实系统里都不成立**：单层内存 vs GPU+host 分层、单请求 vs 队列与 batching、单缓存 vs 多副本与 NVLink。PREMIX 的三块设计分别补这三个口子，而且每一块都能在消融里找到一个对应的大数——去掉分层 0.53–0.73×、去掉协调调度 0.64–0.98×、去掉缓存感知路由 0.32–0.74×。

![Figure 6：RadixGraph 与 PREMIX 总览](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_b8bcfbd2662075be6ec1ea4f1716ad919aded521be3c64b39e5d40b15f295134.png)

*图注：原文 Figure 6。(a) 6 块 context 的 RadixGraph：橙色 KV 块、蓝色 state、灰色虚线 requires、粉色虚线 derives（权重 $w_{2,4}$ 等），右上角是 fork 出去的子 agent；(b) PREMIX 结构：Router 分发请求，Scheduler 与 RadixGraph 互相交换 plan 与价格，GPU 与共享 host 内存之间 demote / load。*

这张图值得对照着读：左半边是把"依赖"画成边，右半边是把这张图接到真实引擎的四个动作上——Router 决定请求去哪个 rank，Scheduler 决定谁先算，RadixGraph 决定谁留谁走、谁从 host 加载。

> [!ed-quote] 这篇论文真正想说的话
> 缓存不是一个个可以独立估价的块，而是一组有依赖的对象：一个对象的价钱只有在知道"它还和谁一起被用"之后才定得下来。把这一点写进定价规则，比再加一层缓存、再压一次 state 都更值钱——后者只是在错误的价格上继续做优化。

---

## 3️⃣ 方法解读

### 组件1：RadixGraph——一张记录依赖与代价的图

**是什么**

把混合模型的所有缓存对象（KV 块、state 检查点）作为节点，加两类边。requires 边 $u \to v$ 表示"$u$ 只有在 $v$ 也在缓存里时才可用"：每个 KV 块 requires 它的父块，每个 state $\sigma_p$ requires 前 $p$ 个块。derives 边更微妙，它记的是"从更早的恢复点重算到这个对象要花多久"：

$$
w_{u,v} = f(\pi(u), v) \quad \text{if } f(\pi(u), v) < f(\pi(u)\setminus\{u\}, v)
$$

> 人话：拿掉 $u$ 之后，算 $v$ 变慢了，说明 $u$ 正好是 $v$ 的一个恢复点，这条边的权重就是"有它时算到 $v$ 要多久"；算出来没变化，就不画这条边（这条 shortcut 没有价值）。

其中 $f(S, v)$ 是"缓存状态为 $S$ 时算出对象 $v$ 的时间"，$\pi(u)$ 是 $u$ 的恢复点集合（$u$ 自己加上它沿 requires 能到达的全部对象）。

**为什么需要**

KV 缓存里每个块只 requires 父块，价值可以独立算，于是 LRU 就够了（Proposition 1：离线最优可在多项式时间内求出，LRU 拿到确定性在线算法的最优竞争比 $k/(k-h+1)$）。混合模型里多了两件事：state 与前面的 KV 互补，多个 state 之间又互相替代。这时 $f$ 不再是树上的距离，任何"逐对象估值"的策略都会算错。

**怎么做**

还是那 6 块 context：每个 state $\sigma_q$ 都有一条 derives 边指向更晚的 $\sigma_p$，权重 $w_{q,p} = f(\pi_q, \sigma_p)$（从 $q$ 重算到 $p$ 的时间），另有从空集出发的 $w_{0,p} = f(\varnothing, \sigma_p)$。一个请求在图上找一个位置：沿着 KV 路径走到第一个缺失的块，它之前的最后一个"state 还在"的位置就是恢复点。

**代价**

图要随每次 prefill 的产出增量维护，并且任何 restore point 的可用性变化都会改变周围一带对象的权重——所以论文把定价更新局部化（UPDATE 只重算相邻段），但没有给规模的解析上界，只在 §6.4 报告了调度步耗时。

### 组件2：把 restore point 变成对象（Theorem 2）

**是什么**

一个把原问题整体搬家的变换 $\varphi(O, C, f) = (O_\pi, C_\pi, f_\pi)$：新对象集是全部恢复点 $\pi(V)$，新缓存状态 $C_\pi = \{\pi(u) : \pi(u) \subseteq C\}$，新代价

$$
f_{\pi}(S, \pi(v)) = \min\Big(\{f(\varnothing, v)\} \cup \{w_{u,v} : u \Rightarrow v,\ \pi(u) \in S\}\Big)
$$

> 人话：恢复点被当成一个不可分割的大对象之后，要算出 $\pi(v)$，要么从头算，要么从某个"已经整块在缓存里的更早恢复点"顺势算下来——取其中最快的那条路。

**为什么需要**

原问题强 NP-hard（Theorem 1，从一般化缓存归约，即使每个块成本为 1），没有一般算法可谈。变换之后，恢复点之间没有 requires 边（互补性被封进了点内部），$f_\pi$ 沿 derives 边变成距离，"取最新可用恢复点"就等价于"取最长前缀"——Theorem 2 证明了这一点：对每个请求，$f_\pi(C_\pi, \pi(P_x)) = w_{q, P_x}$，其中 $q$ 是 $\Pi_x(C)$ 里最晚的顶点。

**怎么做**

能这么做全靠 Lemma 1：(a) derives 边是 DAG，只指向更晚的位置；(b) 若 $a \Rightarrow v$、$q \Rightarrow v$ 且 $a$ 在 $q$ 之前，则 $a \Rightarrow q$ 且 $w_{a,v} = w_{a,q} + w_{q,v}$。可加性让"节省的时间"可以按相邻恢复点之间的段切分，各段互不重叠，于是每一段的价值可独立定价。

**代价**

Theorem 2 的陈述要求 $\pi(P_x) \not\subseteq C$（请求确实 miss 时）；它依赖两个建模假设——prefill 从单一位置恢复、块成本可加。到了分层内存，被淘汰的对象可以"降级"而不是消失，代价结构变了，必须用下一节的 Eq. (1) 重新推一遍。

### 组件3：定价与 Landlord 淘汰

**是什么**

<span class="mark-entity">Landlord</span> 是一个按"信用/价格"记账的在线缓存算法（Young 2002）：每个对象带一份 credit，内存紧张时所有候选按大小成比例扣 credit，先归零者被淘汰。本节把 credit 换成 RadixGraph 算出来的价格。

**为什么需要**

这是把"依赖感知"变成一个真正能跑的在线算法的接口：只要价格算得对，Landlord 的竞争比分析就可以沿着 Theorem 2 搬过来。

**怎么做**

定价按段：$\pi(q)$ 相对它前面最近的可用的 $\pi(a)$ 省下 $w_{a,q}$，这笔钱摊到 $\pi(q) \setminus \pi(a)$ 的每个对象上；不在任何可用恢复点里的对象价格为 0，优先丢弃。Proposition 2 给了定价正确性的两句：淘汰 $o$ 只在 $o \in \pi(q)$ 时让请求 $x$ 的代价上升 $w_{a,q}$，否则不变；而损失函数对"被淘汰的顶点集合"是超模的。Figure 7 把这四种情况画得很清楚：

![Figure 7：恢复点与淘汰一个对象的损失](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_6c2819238395a7d2fb671a48e1f82a28a1345e65719d8b95b7067944c67b200b.png)

*图注：原文 Figure 7。(a) 缓存完整时从 $\pi_x^4$ 恢复，四块全复用；(b) 淘汰 $k_3$，$\pi_x^4$ 失效、退回 $\pi_x^2$，损失 $w_{2,4}$；(c) 淘汰 $k_1$，两个恢复点同时失效，全部重算；(d) 淘汰 $\sigma_2$ 什么都不损失，因为 $\pi_x^4$ 仍可用。*

淘汰时还要保护"近期可能 rewind 的位置"：附录 B 给每个 context 维护一个覆盖集，覆盖窗口 $[y - r(L-y), y]$，贪心覆盖至多 $2\lambda(L)$ 个位置，$\lambda(L) = \lceil \log_{1+r}(L/(1+r)) \rceil^+$。这套机制换来 Theorem 3：该淘汰算法的竞争比在最优确定性在线算法的 9/8 以内——但用的是竞争比之比（自己的比值不超过最优确定性在线比值的 9/8 倍），且成立条件必须写清楚：

$$
r = \frac{h - S - 1}{k_G - h + 1}, \qquad k - h \ge 9\Lambda + 16S
$$

> 人话：在线算法要额外拿出 $\Lambda$ 块内存放被保护的状态，还要比离线最优多出 $9\Lambda + 16S$ 块的余量，这个 9/8 才成立；内存越紧，定理越不覆盖。

**代价**

数学上的好性质建立在"单位成本、单层内存、请求是上下文级别的浅回退"这三条之上（附录 B 的工作负载假设：每次非深回退的落点不低于上一次回退目标）。这个条件在真实 trace 上大致成立，但在内存被压到极限时——恰好是论文主打的场景——定理并不作数，只能看实验。

> [!ed-warning] 定理的适用面
> 9/8 说的是"竞争比不超过最优确定性在线的 9/8 倍"，不是"离离线最优只差 12.5%"；而且它要求在线的内存比离线最优多出 $9\Lambda + 16S$ 块。§2.2 用"内存是瓶颈"立论，Theorem 3 却在内存宽裕时成立，两者之间留了一个没有讨论的缺口。

### 组件4：分层缓存——GPU 与 host 各按自己的代价定价

**是什么**

真实引擎用 host 内存给 GPU 兜底，淘汰下来的对象是"降级"而不是"消失"。PREMIX 的做法是：每个对象在它所在的那一层定价，同一套价格同时决定谁留 GPU、谁下 host、谁直接丢。

**为什么需要**

被降级的对象还能加载回来，所以 GPU 里一个对象的损失不是"重算时间"而是"加载时间"；host 里的对象丢了才是重算。不区分这一点，梯度就会偏：作者用 LRU + vLLM 的 host offloading 替换掉这套策略，吞吐掉 27–47%。

**怎么做**

一个请求在有 host 层时的恢复代价变成

$$
\mathrm{cost}(u) = \sum_{v \in \pi(u)} \mathrm{load}(v) + w_{u, P_x}
$$

> 人话：从恢复点 $u$ 恢复，要么把该点里不在 GPU 的对象从 host 读回来（$\mathrm{load}$ 那一项，在 GPU 里则为 0），要么接受从 $u$ 重算到请求位置的时间；两者之和最小的点才是真正的恢复点。

于是 Algorithm 1 的 PLAN 只走一遍路径（前缀和累加 $\mathrm{load}$，边扫边取最小），PRICE 则给 GPU 里的对象定价 $\mathrm{load}(o)$（demote 的损失）、host 里的对象定价 $w_{a,q}$（drop 的损失）。Algorithm 2 的 ENSURESPACE 在内存紧张时：先丢价格为 0 的；有排队信息时按最晚下一次使用淘汰（Belady 规则）；否则用 Landlord 的降信用。host 只能丢"没有任何在缓存对象 requires 它"的对象，这就保证了最后一段 state 先走、KV 跟着降价清零，与 §3.2 的理论一致。

**代价**

多维护一层状态需要信息：checkpoint 的放置（引擎一个 chunk 只能写几份）被降级成"提议"而非承诺——写得不准，最多损失一次从更早检查点重算的时间；此外还要主动回收（把 price 归零的对象清掉）与 staging（按服务顺序从 host 预取），不做这两件事分别损失 29% 与 6%（半内存时）。

### 组件5：协调调度——把队列当成可以看的未来

**是什么**

缓存知道队列里即将发生什么，调度器也知道每个请求要付多少代价，两个方向交换信息。

**为什么需要**

理论一次只服务一个请求且不知道未来；真实系统有队列，队列既是一部分"已知的未来"，也让服务顺序变成一个决策。只看缓存的调度会把排队请求需要的对象淘汰掉；只看队列的调度会让一个长重算挡住后面全命中的请求。

**怎么做**

两个方向。hints：调度器把排队请求的 plan 交给缓存，plan 里的对象打上 reference；有引用的时候只淘汰"下一次使用最晚"的那个（Belady）。cache-aware batching（Algorithm 3，附录 E）：在 chunk 边界上，如果一个请求的 plan 要重算、而队列里有全命中的请求，就让它让路；被暂停的 prefill 保留 chunk 边界上的循环状态，下次接着算不再重算。让路有条件：必须保证任意排队请求的预测 TTFT 不超过 FCFS 下的上界，因此不会饿死。

**代价**

这套"让路"依赖对每个请求剩多少 token、要重算多少的预测；预测不准会白白损失批效率。实验里它在 SLO 之内几乎不改变吞吐（去掉 hints 是 0.98×），一旦超出 SLO 才显出作用。

### 组件6：缓存感知路由——按"最新可用恢复点"而不是"匹配前缀"选副本

**是什么**

每个 rank 有自己的 GPU 内存、共享 host 内存，用 NVLink 相连。Router 为每个 rank 算一次"这个请求在它这里能省多少时间"，减去该 rank 的 backlog，选亲和度最高的。

**为什么需要**

现有路由（llm-d、SGLang Router、Preble）按"匹配到多长前缀"估复用——但混合模型只复用到最新可用恢复点为止，匹配长度会高估命中。此外，把整条会话钉在一个 rank 上会把长会话的 rank 压垮。

**怎么做**

从某个 rank 的视角给对象定价：本 rank GPU = 0，共享 host = PCIe 传输时间，别的 rank 的 GPU = NVLink 时间，缺失 = 重算。亲和度 = 这个 plan 相对从零计算的节省 − backlog。当请求的前缀恰在别处、但那个 rank 拥塞时，迁移"所选恢复点的那几个对象"而不是整个上下文，传输按目标 rank 的服务顺序发起，与前面的批次重叠。

**代价**

迁移要带宽、要遵循顺序，错误的迁移会让流量翻倍（round-robin 路由就出现"命中率只掉 1 个百分点、迁移流量 3 倍"的情形）。论文用实测 NVLink 带宽给迁移定价，只有比从 host 加载或重算更便宜时才迁。

### 组件7：实现与接口

**是什么**

RadixGraph 是一个独立的 Rust 库（约 4.3K 行 + Python 绑定），模型只需声明自己的对象种类与 requires 边；引擎通过约 10 个函数调用它（declare_model / plan / schedule / commit / complete / ensure_space / prefetch / route_summary / check_invariants）。PREMIX 集成进 vLLM 0.34，约 3.0K 行 Python：vLLM 保留物理内存分配，block pool 缺页时问库"该 demote 还是 drop 谁"。

**为什么需要**

把图逻辑从引擎里剥出来，才能同时被 vLLM 与仿真器共用（§5），也才能让"换一个引擎只需要一层薄适配"成立。

**代价**

论文坦承接入需要替换 serving 系统的 cache manager（§7 的动机）；为此他们把整套决策蒸馏成三条不依赖图与价格的规则（主动卸载 state、稀疏 state 检查点 $p-q \ge (T-p)/2$、组级 Landlord），在 vLLM 上只拿回 1.12–1.22× 的吞吐与 PREMIX 70–83% 的平均 TTFT 降幅，仍明显不如 PREMIX 自己（1.32–2.04×）。开发过程用了 Claude Code 辅助，配人工 review 与 CI/CD。

---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型与并行**：<span class="mark-entity">Qwen3.8-27B</span>（48 层 GDN + 16 层全注意力，Setup A：TP=2）、GLM-5.3-Flash（MoE，激活 18B/总 320B；34 层 KDA + 11 层稀疏注意力，Setup B：DEP=4）、Muse Spark Open（MoE，激活 42B/总 816B；46 层滑窗 $W=2048$ + 16 层全注意力，无循环状态，Setup C：DP=4、TP=2、EP=8）。硬件为 NVIDIA B200，每 GPU 配 190GB host（8 卡共 1.5TB），prefill–decode 分离、TTFT 在 prefill 节点上测。
- **负载**：生产轨迹 Prod（18.9 万次调用 / 8.9K 会话）与 TraceLab、AgentX 两条公开 agent 轨迹；论文只拿到长度，因此用合成的 token 保留每条轨迹的前缀关系，通过缩放会话到达间隔调节负载。
- **基线**：SGLang v0.5.23（前缀缓存 + HiCache + 统一内存）、vLLM v0.34.0（APC + 混合模型支持 + CPU offloading）、Marconi（跑在 vLLM 上，取带 FLOP-aware 淘汰的最好配置）。四者同硬件、同并行度、同精度、同块大小、同内存切分。
- **指标**：TTFT 的均值与 P99（P99 SLO 取 10 秒）、吞吐（每秒完成的 prompt token）、cache miss penalty（重算 + 加载总时间）、以及相对离线最优的缺口闭合比例。未报告：随机种子与方差（回放是确定性的，未给重复次数）、真实文本负载、decode 侧指标。

### 核心结果

主结果在 Figure 10：横轴吞吐、纵轴 P99 / mean TTFT，覆盖 3 个模型 × 3 条轨迹 × 2 个指标共 18 个子图。

![Figure 10：各系统的 P99 与 mean TTFT 随吞吐变化](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_0fac29e952bc610b7cf408bba39ab315dd3d2c68e60faf8e202b3f3a25e23d62.png)

*图注：原文 Figure 10。左半是 P99 TTFT、右半是 mean TTFT；每块为 3 行模型 × 3 列轨迹；红线是 10 秒 P99 SLO；粉色菱形为 PREMIX。*

| 对比对象（3 setup × 3 轨迹） | 平均吞吐 | 平均 mean TTFT | 平均 P99 TTFT | 10s P99 SLO 内最高吞吐 | 原文位置 |
|---|---|---|---|---|---|
| SGLang v0.5.23 | **7.1×** | 1.9× 低 | 3.5× 低 | **25.6×** | Fig. 10, §6.2 |
| vLLM v0.34.0 | **2.8×** | 1.9× 低 | 2.2× 低 | **4.1×** | Fig. 10, §6.2 |
| Marconi (vLLM) | **3.3×** | 2.0× 低 | 2.3× 低 | **4.7×** | Fig. 10, §6.2 |

几处需要看清的条件：25.6× / 4.1× / 4.7× 是"直到违反 10 秒 P99 SLO 之前能撑住的最高吞吐"之比，不是全程平均；均值那三列才是论文摘要里 2.8–7.1× 的来源。在 SLO 以下，mean TTFT 最多降 5.2× / 4.1× / 4.1×、P99 最多降 7.5× / 3.8× / 4.3×。Setup A 是单副本，低负载时所有系统都把上下文留在缓存里，PREMIX 与基线打平；它的 1.3–2.0× 优势出现在负载上来之后。Setup B/C 从最低负载就领先，原因是路由把请求送到了持有所需恢复点的那个副本。Marconi 比 vLLM 略差，论文的解释是它的 FLOP-aware 淘汰偏好长序列、压低了可用命中率 1.4–8.3 个百分点——这算是一句对基线不利的说明，读的时候要记住。

作者还用仿真器算了离线最优（Appendix C 的 ILP：变量 $y_{v,k,\tau}$ 表示对象 $v$ 在第 $k$ 个区间是否留在层 $\tau$、$z_{x,u}$ 表示请求 $x$ 是否从 $\pi(u)$ 恢复；对全量轨迹用拉格朗日松弛求下界、再舍入得上界，除最饱和的点外上下界差小于 2 个百分点）。结论是 PREMIX 补上了 vLLM 与离线最优之间 <span class="mark-number">59–99%</span> 的缺口。那剩下的一点是什么？作者做了一个很硬的归因实验：让 PREMIX 预先看见后面 $H$ 个请求，$H=256$ 时它补掉自己剩余缺口的 80%，$H=1024$ 时补到 95%。<span class="mark-strong">也就是说，剩下的缺口主要来自"还没到的请求"，不是策略不够好。</span>

### 消融与公平性

先看整块摘掉三个扩展（Figure 12 的四组曲线）：

| 去掉的部分 | 吞吐（相对 PREMIX） | 原文位置 |
|---|---|---|
| 分层缓存 | 0.53–0.73× | Fig. 12, §6.3 |
| 协调调度 | 0.64–0.98× | Fig. 12, §6.3 |
| 缓存感知路由 | 0.32–0.74× | Fig. 12, §6.3 |

再看每个扩展内部的单点消融（Figure 13 的三联柱状图，纵轴是相对 PREMIX 的吞吐，1.0 为基准线）：

![Figure 13：组件级消融](/img/premix-towards-optimal-caching-for-hybrid-llm-serving/img_92e78c9eee2ab6bd01eb6ba52efc29cd9635863a77451d01656acd530990d3c3.png)

*图注：原文 Figure 13。每根柱子是"去掉某一组件"后的吞吐（相对 PREMIX）：(a) 缓存 0.96 / 0.94 / 0.78 / 0.71，(b) 调度 0.98 / 0.59，(c) 路由 0.80 / 0.66 / 0.64 / 0.52。*

- **缓存**：去掉"精确价格"（用同一套流程但把价格换成常数）掉到 <span class="mark-number">0.78</span>，去掉 checkpoint 放置（只在 chunk 末尾写）0.96，去掉 staging 0.94（半内存时 6%），去掉 reclaim 0.71（host 里对 GPU 对象留副本会占掉 64% 的 host 内存）。
- **调度**：去掉 hints 0.98——在 SLO 内几乎没差别；但作者补了压力条件：半 GPU 内存、负载超出 SLO 13% 时，去 hints 让 mean TTFT 涨 4.9×、P99 涨 3.1×。改成 FCFS 掉到 0.59。
- **路由**：前缀亲和路由（把会话钉在持有前缀的 rank）0.80，round-robin 0.66，去掉迁移 0.64，去掉共享 host 池 0.52；换成 vLLM 自带 balancer 会多算 5.9 倍的 token。

敏感性与开销：GPU 内存从 0.5× 加到 1.15× 时，PREMIX 相对 vLLM 的增益从 1.22× 涨到 1.50×；host 内存的作用更大——vLLM 加了一倍 host 也拿不到增益（write-through 层只是 GPU 内容的副本），而 PREMIX 用一半 host 就超过 vLLM 用全部 host，用两倍 host 时达到 vLLM 的 1.53×。调度步耗时（含 plan、淘汰、排序）在 953 个活跃请求下中位 <span class="mark-number">0.42 ms</span>、P99 1.4 ms。

公平性要打折扣的地方：SGLang 的配置是"每条 workload 取其各配置里的最好表现"（脚注 1 说评估中发现它不稳定）；Marconi 明显弱于 vLLM（论文归因于策略偏好）；PREMIX 改了三层（缓存管理器 + 调度器 + 路由），基线只改了一层，所以 2.8× 是系统级差异——好在消融把三层分别拆开，能看出增益里有多少来自"缓存理论"（分层 + 协调调度）与多少来自"路由"（0.32–0.74× 说明相当大的份额在后两者）。被暂停 prefill 保留状态、迁移按顺序发起、共享 host 池这些机制之间也有协同：把某一层去掉时其余两层会跟着失效一部分，这使"去掉某层损失多少"更像联合措施，而不是干净的单因素对照。

> [!ed-warning] 基线没有调到最好
> SGLang 按每条 workload 各取最优配置（作者自己说它不稳定），Marconi 的 FLOP-aware 淘汰导致命中率低于 vLLM，论文只给了解释没有给修补。真有一个同样会算恢复点的强基线，2.8–7.1× 这个区间会收到哪里，没有答案。

### 复现所需的最小要件

论文给出了：接口表（附录 D，10 个函数）、Algorithm 1–3 的伪码（正文与附录 E）、离线最优的 ILP 形式与求解方法（附录 C）、仿真器与 SGLang 的对齐误差（Table 2：A 的 step latency 90 分位 2.5–7.8%、P99 TTFT 12/12 格在 10% 内；B 逐个 rank 的检查 147/160 通过；C 63/64 格）。没有公开的：代码仓库（论文说 RadixGraph 库与 vLLM 集成都是内部实现）、三条轨迹的原始数据（Prod 只有 metadata，TraceLab/AgentX 是公开数据集）、以及预训练模型的访问方式。复现要自己用公开的两条轨迹 + 一个 DP 副本的配置起步，先复现"去掉缓存感知路由"的 0.32–0.74× 这一档。

---

## 5️⃣ 学术评价

**优点：**

1. **把动机写成了结构性论证**：不是"现有方法在浪费"，而是用三组对照把浪费定位到"分开定价"——per-kind 离线最优仍差 28–123%（§2.2）、离线最优可省 54%（§2.2）、miss 代价占 P99 TTFT 的 66–88%（Fig. 4a）。这三条分别排除了"内存不够""策略没调好""这只是吞吐问题"三种解释。
2. **理论—系统闭环，而且把条件摆在明面上**：Theorem 2 的变换给出的是可实现的化简（restore point 作为对象、段定价、Landlord），Appendix B 把竞争比成立的前提（agentic 负载、$k-h \ge 9\Lambda+16S$）逐条写出来，没有用"near-optimal"糊过去。这种写法让读者能判断该定理能用在哪。
3. **消融能支持机制归因**：No exact prices → 0.78 这条直接打在"价格"这个机制本身，不是"某个模块有用"的泛泛说法。
4. **对余量做了归因实验**：lookahead $H$ 的实验把"与离线最优的剩余差距"归结到未来不可知，这是对自己方法最严格的一种对照。
5. **诚实交代工程边界**：§7 承认必须换 cache manager，并给了蒸馏规则作退路（1.12–1.22×），没有把"要做完整版"包装成"即插即用"。

**局限：**

1. **竞争比的强度要打折**：Theorem 3 说的是"竞争比不超过最优确定性在线的 9/8 倍"，不是"离离线最优 9/8"；且成立条件 $k-h \ge 9\Lambda+16S$、$\Lambda$ 随 $\log L$ 增长，内存越紧越不覆盖——而 §2.2 正是用"内存是瓶颈"来论证动机的。定理与卖点之间留了一个缺口，论文没有讨论 $k-h$ 很小时会怎样（只有实验）。
2. **两个基线都没有调到最好**：SGLang 按 workload 各取最优配置（作者自己说它不稳定），Marconi 的 FLOP-aware 淘汰导致命中率低于 vLLM，论文只给了解释没有给修补。
3. **三条轨迹都是"长度"合成的 token**：前缀关系保住了，但真实内容的块共享模式、分词边界、以及"同一前缀被不同会话复用的概率"都是合成出来的；96.4% 可复用的比例恰是论文收益的来源，这个数字在真实文本上的稳健性未测。
4. **只报 prefill 侧 TTFT**：在 prefill–decode 分离的设定下只测 prefill 节点，既不报 decode 的 TBT/吞吐，也不报整体 goodput；2.8–7.1× 是"prompt token/秒"和"首个 token 的时间"，把它换算成服务成本需要额外假设。
5. **单节点、单一共享域**：8 卡一个 NVLink 域、共享 host 内存，跨节点、跨租户共享缓存（Mooncake 那类全局池）不在范围内；路由的"affinity − backlog"在跨网络的延迟与带宽下是否还成立，没测。
6. **一个待验证的反问**：§2.2 用"95% 的 state 再没被用过"来论证 SGLang 的 state 不该占 46% 内存，但这个"没被用过"是在 SGLang 现有的分开淘汰策略下的统计；换用 PREMIX 的策略后，保留与淘汰的分布会变，这个数字自证地偏高。

---

## 6️⃣ 局限与可扩展方向

- **假设**：state 的大小固定、加载时间可预测。改变：对 state 做压缩（DASC 类）或换 PCIe/NVLink 带宽。看：价格的预测值与实测节省的偏差、吞吐。若偏差在负载变化时超过 2×，该层的定价需要从"单一常数"改成随负载估计的模型。推翻条件：当 $k-h$ 很小时定理条件已不满足，这条实验能直接检验"价格驱动的淘汰在紧内存下是否仍优于 LRU"。
- **假设**：agentic 负载的回退是浅的（附录 B）。改变：构造深回退、随机 rewind 的合成负载。看：保护集占用 $\Lambda$、竞争比实验、吞吐。若 $\Lambda$ 超过内存裕度、吞吐掉到 LRU 以下，保护策略需要重设计（比如按需重建而非预留）。
- **假设**：单节点共享 host 内存。改变：扩到多节点 cache 池（类似 Mooncake）。看：跨节点迁移的代价、以及 affinity 是否仍能胜过"本地重算"。若跨节点传输比重新 prefill 还贵，路由会退化成"本地优先"，整套集群层逻辑需要另一种抽象。
- **假设**：合成 token 保留了前缀复用。改变：用真实 prompt 与真实会话。看：命中率、miss 代价、以及收益随"真实复用率"的衰减。若命中率从 96% 掉到 60% 以下，2.8× 这类数字会向 1.x 收敛。
- **假设**：调度与淘汰可以精确交换信息（hints）。改变：降低 hint 的精度或频率（比如每秒刷新而非每步）。看：调度步耗时（当前中位 0.42 ms）与吞吐。若精度降一档就丢掉大半收益，说明这套机制只在紧耦合的引擎里成立。

---

## 7️⃣ 最后总结

这篇论文做的事情可以一句话概括：混合注意力模型的前缀缓存不是"很多对象的缓存"，而是一张有依赖的图——requires 决定"凑不凑得齐"，derives 决定"丢了要赔多少"，把 restore point 当成对象之后，这套依赖结构就退化成了 KV 缓存熟悉的样子。它最硬的部分是把损失函数的重构（Theorem 2）真的落进了一个能跑的在线算法，并且用离线最优与 lookahead 两个对照把"还差多少"交代清楚；最虚的部分是 9/8 那个竞争比——它依赖 $k-h \ge 9\Lambda+16S$ 这样一条在紧内存场景下未必成立的假设，而紧内存恰恰是它用来说服你的场景。工程师能直接拿走的东西反而在 §7：那三条不依赖图的蒸馏规则（先卸 state、稀疏检查点、组级 Landlord）就能在 vLLM 上拿到 1.12–1.22×。如果只记一个数字，记 66–88%——那是重算与等别人重算在 P99 TTFT 里的占比，也是"缓存策略"这个看似工程细节的问题为什么值得一篇 SOSP 级论文的全部理由。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **依赖要建图**：requires 决定能不能用，derives 决定值多少钱；KV 缓存那套"每块独立定价"在混合模型里从根上失效（离线即 NP-hard）。
> 2. **restore point 当对象**：主对象换成恢复点之后，问题退化成 KV 缓存的形状，Landlord 式价格淘汰拿到 9/8 的竞争比——条件是 $k-h \ge 9\Lambda+16S$。
> 3. **三个层级都要改**：GPU/host 各按自己的代价定价、调度器把队列当未来、路由器按"最近可用恢复点"而不是"匹配前缀"选副本；三者分别对应 0.53–0.73×、0.64–0.98×、0.32–0.74× 的消融。
