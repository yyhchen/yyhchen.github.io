---
title: "Paper精读｜Neural Network of Transformers"
date: '2026-12-26T14:27:52+08:00'
updated: '2026-12-26T14:27:52+08:00'
paper_reading: true
tags:
  - Paper精读
  - 模型架构
  - 长度泛化
  - Looped Transformer
categories: [模型架构与推理效率, Paper]
banner_img: /img/neural-network-of-transformers/img_f508d2e3fadf9dd9947ad4d2bdeda269c5b9916277e9dc48378f7f7c2ceb7706.png
banner_img_height: 30
excerpt: "把 looped Transformer 的那一个状态拆成 64 个各自更新、用固定线性通道互相通信的状态，同时让 64 个 cell 共享同一个 Transformer block：在 sorting / binary addition / list reversal（训练 4–16 项、测到 50 项）上，8×8 NNT 用 56,628 参数（LT-12 的 24%）达到 93.3% / 93.4% / 89.7% bit accuracy，对 LT-12 的 +13.0 / +20.6 / +3.9 个点（前两项在新种子上可分辨，reversal 不显著），并让逐 token 读入的 8×2 NNT 把 parity 从训练长度 40 外推到 1,000。语言模型上这条优势有前提：只有加 cross-layer skips 才成立，94M 规模与同 skip 的 21 层 Transformer 打平（3.1563 vs 3.1528 nats）。"
math: true
---

# Paper精读｜Neural Network of Transformers

> [!abstract] 一句话结论
> <span class="mark-strong">把 looped Transformer 的那一个状态拆成 64 个各自更新、用固定线性通道互相通信的状态</span>，同时让 64 个 cell 共享同一个 Transformer block：在 sorting / binary addition / list reversal（训练 4–16 项、测到 50 项）上，8×8 NNT 用 <span class="mark-number">56,628 参数</span>（LT-12 的 24%）达到 <span class="mark-number">93.3% / 93.4% / 89.7%</span> bit accuracy，对 LT-12 的 <span class="mark-number">+13.0 / +20.6 / +3.9</span> 个点（前两项在新种子上可分辨，reversal 不显著），并让逐 token 读入的 8×2 NNT 把 parity 从训练长度 40 外推到 1,000。语言模型上这条优势有前提：只有加 cross-layer skips 才成立，94M 规模与同 skip 的 21 层 Transformer 打平（3.1563 vs 3.1528 nats）。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Neural Network of Transformers
> - **来源**：[https://www.alphaxiv.org/abs/2612.nnt](https://www.alphaxiv.org/abs/2612.nnt)（alphaXiv，无 arXiv 编号；29 页 PDF）
> - **作者**：Abderrahmene Hamdi, Ryohei Sasano
> - **机构**：名古屋大学情報学研究科（Graduate School of Informatics, Nagoya University）
> - **日期**：2026-12-24
> - **阅读范围**：正文 §1–§6 + 附录 A–G 全部（29 页 PDF，Table 1–15、Figure 1–11）；References 只作核对，未逐条读

---

## 1️⃣ 论文想解决什么问题

这一节要回答：为什么把一个 block 反复用在一个状态上，长度外推只能走到这里；把计算摊到多个状态，补的是哪个具体的洞。

长度泛化（length generalisation）指模型处理比训练时更长的输入。Transformer 在这件事上失败得很普遍，而 <span class="mark-entity">looped Transformer</span>——把同一个 block 或同一叠 block 反复应用到一个承载全部计算的状态上——是已知较可靠的改进方向（Universal Transformer、Giannou 等 2023、Yang 等 2024、Fan 等 2025、Geiping 等 2025）。本文盯住这套做法的一个结构事实：“Everything such a model computes must pass through that one state.” 每层只有一条宽度 40 的状态向量；不论循环多少次，所有中间结果都要挤在它里面。

用论文的主任务把这个洞说具体。排序任务给一张 N 项的清单，每项有一个标量优先级和一个 4-bit 值，模型要按优先级找出最低的 4 项、照顺序输出它们的值（共 16 位）。训练只给 4–16 项，测试给 20–50 项（§4.1）。在 16 项以内，LT-12 与 NNT 的 bit accuracy 都在 99% 上下；到 50 项，LT-12 掉到 <span class="mark-number">80.3%</span>，共享 block 的 NNT 还有 <span class="mark-number">93.3%</span>（Table 1）。失败不是从第 17 项突然发生的，而是在训练长度之外随 N 逐渐拉开（Figure 2）；问题也不在 block 不够深：LT-12 有 12 个 block、18 个 pass 的 LS-18 仍然只有 79.7（Table 1）。

作者给出的解释是一个容量论证：清单变长时，模型要在同一个状态里同时存下「每一项的优先级」「每一项的 4-bit 值」「当前最小的 4 项」三组量，单条状态的读写带宽不够。这个解释没有被理论证明；论文用两个对照把它变成可检验的架构问题——给循环增加算力（LS-18、更宽的 LT-12）和给状态加通道（Hyperloop 的多 stream）都不能补上缺口（§5.1、Appendix C）。于是问题变成：<span class="mark-strong">把同一个 Transformer block 应用到多个各有自己状态、彼此交换信息的 cell 上，能不能改善长度泛化？</span>

脑科学给的是设计灵感，不是证据：树突能做非线性整合（London & Häusser 2005；Gidon 等 2020），单个皮层神经元可以看成一个小深网（Beniaguev 等 2021），皮层区间各自保留活动、又共享一个低维的「通信子空间」（Semedo 等 2019）。论文由此设想：单元本身是深的（每个 cell 一个 Transformer block），各有状态，只交换其中一部分。作者自己也写明「训练出来的通道是否真的像皮层通信，尚未检验」（§3.3）。

与最接近的几条路线对比：

| 路线 | 状态怎么放 | 状态之间怎么通信 | 与 NNT 的差别 |
|---|---|---|---|
| Looped Transformer（UT、LT-12、LS-18） | 每个 token 一条状态，循环 B 个 block | 没有其他状态 | NNT 保留 64 条状态，所有 cell 共用一个 block |
| Hyperloop / Hyper-connections | 每个 token 多条 stream，block 作用在学到的混合上 | 每层一次可学习混合 | NNT 每个 cell 各自过一个 block，不是先混再算；通道是静态线性映射 |
| RIM / TIM / global workspace | 多个模块各有自己的动力学 | 稀疏 attention / attention 通信 | NNT 用无 softmax 的同位标量副本加 rank-1 修正，成本随 T 线性 |
| Grid LSTM / Neural GPU | 网格中的 LSTM / 卷积状态 | 网格邻居 | NNT 的单元是覆盖所有 token 的 Transformer block，不是卷积或 LSTM |
| CMM / DNC | 外接矩阵记忆 | 读/写地址 | NNT 用的是每个 token 的内部状态，没有外部读写 |

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **把「计算」复用，把「状态」复制。** 8×8 网格有 64 个 cell，每个 cell 在每个 pass 都拿一份 T×d 的状态过一遍 Transformer block；block 的权重 64 个 cell 共享（总参数 56,628），状态不共享（64 份 T×16 的张量）。这使它既可读作 looped Transformer（同一个 block 循环 12 个 pass），又不是：一个 loop 只有一条状态。反事实很直接：如果 64 个 cell 也共用一条状态，就退回 LT-12；如果每个 cell 用自己的 block，参数从 57K 涨到 252K，sorting 反而只有 89.9（Table 1）。共享买来的是 4.4 倍参数节省，精度上没有代价，在这三个算术任务上还略好。
> 2. **通道是静态线性的，只看同一个 token 位置。** 对接收方 j，message 是其他 cell 在同一 token 位置 t 上状态的标量缩放，再加上同层或相邻层的 rank-1 修正；没有 attention、没有 softmax，接收方不能按内容挑选发送方。它为什么够用：共享 block 时，同一层的 8 个 cell 第一 pass 的输入相同、block 相同，除了 dropout mask 没有区别；通道给每个接收方一套自己的 $a_{ji}$ 与 $V_{ji}U_{ji}$，让它们从第一 pass 之后分化出不同状态。代价是通道本身就是参数大头——8×8 网格里 1,344 条有向边、每条 2dr=32 个参数，合 43,008，占 56,628 的 76%；共享 block 省下来的参数，很大一部分又还给了通道。
> 3. **收益不能由「更多算力 / 更多状态 / 更多参数」单独解释。** LS-18（18 passes、232K、310 MFLOP/例）三任务 79.7 / 72.5 / 85.0；HL-26（26 条 stream、每个 token 1,040 个数、314.6K、321 MFLOP）68.0 / 63.3 / 76.9；拿 LT-12 的权重再套上 NNT 的逐 pass 归一化，sorting 还要再掉 9.0 个点；8×8 的 cross-attention 通道版用 2,845 MFLOP（8.6 倍于通道版）只拿到 84.6 的 sorting。Table 11 与 Table 14 把这几种「更贵的替代品」逐一摆在一起，缺口仍在。

![Figure 1：NNT 的整体架构与 cell 内部](/img/neural-network-of-transformers/img_f508d2e3fadf9dd9947ad4d2bdeda269c5b9916277e9dc48378f7f7c2ceb7706.png)

*图注：NNT 架构。(a) 一个 cell：把自身上一 pass 状态 $a_c$、下层状态 $b_c$、输入（仅底层）与通道消息相加，过 pre-norm Transformer block（自注意力 + MLP，各带残差），再逐 token 归一化到单位 RMS；学习标量 $a_c,b_c$ 在原文 Eq 1。(b) 整张 8×8 网格：输入每个 pass 注入底层，顶层均值读出；虚线是通道。(c) 两个特例：looped Transformer 是一个 cell 里叠 B 个 block；flat layout 是只有一层的多个 cell。(d) 三种通信方式：同位 attention（在 cell 间做 softmax）、通信子空间（同位置标量副本 + rank-r 映射）、cross-attention（读所有位置 ≤t）。*

| 主张 | 证据 | 支持到哪一步（尚未验证什么） |
|---|---|---|
| 分布式状态提升长度泛化 | Table 1；Figure 2；新种子 +13.0 / +20.6 / +3.9 | 三个合成任务、一种训练分布 4–16；reversal 不显著；模型规模 57K |
| 收益不只来自更多参数、算力或状态数 | LS-18、HL-4/HL-26、逐 pass 归一化、attention 通道、六个其他架构 | 约 70 个 loop 是搜索后挑最好的，有选择偏差；Hyperloop 是本文自己重写的小模型版；规模只做到 13M |
| 共享一个 block 在算术任务上无损失 | 252K → 57K，置信区间排除 3.8 / 3.7 / 0.7 点以上的损失（§5.4） | 只在 sorting / addition / reversal；parity 上共享掉 36.0 点；共享模型的通道消融没有做 |
| 通道帮助长度泛化 | 去掉通道：sorting −5.6、addition −9.0、parity −45.3（Figure 5） | 消融做在 separate-block NNT 上，主模型是 shared-block |
| 语言模型上 loss 更低 | Figure 4；Table 13；94M 时 3.1563 对同 skip 的 12 层 3.1788 | 只在加 cross-layer skips 后成立；对同 skip 的 21 层是打平；吞吐低 5–13 倍 |

> [!ed-quote] 我读这篇最看重的一句
> 共享让参数变便宜，通道让状态变有用；两者都不是免费的，论文把这两笔账都摆了出来。

---

## 3️⃣ 方法解读

这一节按「cell → 网格与共享 → 通道 → passes / 归一化 / 门」拆。每个组件回答是什么、为什么需要、怎么做、代价，最后用那张 50 项清单走一遍端到端。

### 组件1：cell——一个带自己状态的 Transformer block

是什么：一个 cell 是一个有自己状态的 Transformer block。第 p 个 pass 时，cell c 持有 $H_c^p\in\mathbb{R}^{T\times d}$（T 个 token、每个 d 维），它的输入由四份东西相加：自己的上一 pass 状态乘一个学习标量 $a_c$、正下方 cell 的状态乘 $b_c$、输入嵌入 E(x)（只给底层 cell）、以及来自通道的 message $m_c^p$；过 pre-norm、bias-free 的 Transformer block $F_c$（RMSNorm → 带 RoPE 的因果自注意力 → RMSNorm → GELU MLP，MLP 宽度 4d），再由参数无关的 N 把每个 token 的向量缩放到单位 RMS。写成式就是原文 Eq 1。

为什么需要：它是「单元本身是深网」这句话的落点：一个 cell 不是一层 MLP，而是能跨 token 做注意力的完整 Transformer block。这样每个状态都能独立地读写整个序列，而不必把跨位置的运算集中在一个 pass 的固定层里。反事实：把 block 换成逐 token 的 MLP，cell 之间只剩同位点的标量副本，排序这种需要比较不同位置优先级的任务就无法在单个 cell 内完成。

怎么做：每 pass 所有 cell 同步：大家从 pass p 的状态读，写 pass p+1 的状态。所有状态初始为 0（$H_c^0$ = 0），于是 pass 0 只有底层收到非零输入；$b_c$ 在所有 cell 初值为 1，$a_c$ 初值也是 1（§3.4）。每个 cell 的 block 都是整段序列上的因果自注意力，因此每个 token t 的输出能看到 ≤t 的所有位置。训练时 pass 数从 9–12 均匀采样，测试用 12；损失只取最后 pass 的读出，梯度穿过所有 pass 回传（§3.1）。

代价：每个 pass 都要跑 64 个 cell 的完整 block；好在 64 个 cell 可以按 batch 并行（同一 block 权重，输入不同），所以 wall-clock 比 12 个 block 顺序跑的 LT-12 快 8 倍（437.7 → 54.9 ms/step，Table 6），但每例的 FLOPs 是 330.4 对 203.2（<span class="mark-number">1.63 倍</span>），训练峰值显存 2,079 对 674 MB（3.1 倍）。$H_c^0$=0 时如果某 cell 的输入恰好为 0，RMSNorm 在 0 点的 Jacobian 是 1/√ε，数值会炸；论文加了一个 zero-state guard（见组件4）。

### 组件2：分层网格与共享 block

是什么：L 层 × W 个 cell 的网格。底层每个 cell 都收到 E(x)，更高层的 cell 收到正下方 cell 的状态。8×8 的主模型把 12 个 pass 走完后，把顶层 8 个 cell 的状态按 token 求平均，过 RMSNorm，再接输出头（§3.2）。Looped Transformer 是它的退化情形：L=1、W=1，唯一的 cell 里叠 B 个 block，每 pass 收到输入、跨 pass 共享权重。标准 Transformer 则是这套 block 只跑一遍、不循环。

为什么需要：共享 block 是参数的省法：64 个 cell 各有状态但不各养一份权重，57K 对 252K。作者强调共享后的 NNT 仍可读作「保持很多状态的 looped Transformer」（§1），这是全文最像概念突破的一步——循环的深度（pass 数）和状态的宽度（cell 数）被拆成两个独立的轴，而过去一个 loop 只有一条状态。反事实：不共享（separate blocks）时参数 4.5 倍，精度没有更好（sorting 89.9 对 93.3，Table 1）；共享是近乎免费的“状态扩容”。

怎么做：主模型 8 层 × 8 cell，每 cell 宽 16，每 pass 12 次。同层 8 个 cell 的初始输入相同（都来自正下方的同一个 cell 或同一个 E(x)），同一 block、同一 pass 的运算相同，只有 dropout mask 按 cell 独立采样，以及通道消息按接收方不同（$V_{ji}$ 随机初始化、$U_{ji}$ 零初始化）使它们分开（§3.4、Appendix A）。这正是通道不能省的机制原因：没有通道，同层 cell 会一直保持相同状态，8×8 网格退化成 8 个 cell 的串行链，等价于一个 8 层的循环网络。

代价：状态数随 cell 数线性涨：每个 token 64 条状态，推理 batch 256 时峰值显存 1,154 MB，而 LT-12 只有 72 MB（Table 6）。并行度也换来显存换时间：训练 step 快 8 倍，但 batch 256 的推理反而慢 1.38 倍（186.0 对 134.5 ms）；batch 1 时快 9.4 倍（14.2 对 134.0 ms）。更宽或更深的网格不是白拿：13M 规模下优势在 addition 上消失（Appendix D）。

### 组件3：channel——静态线性的 cell 间通信

是什么：对每个接收 cell j，通道把其他 cell 在同一 token 位置 t 的状态加权求和（原文 Eq 2）：每条有向边 i → j 有一个学习标量 $a_{ji}$，把发送方的整个状态 $h_i^p(t)$ 乘上；若 i 在 j 的同层或相邻层，再加一个 rank-r 线性修正 $h_i^p(t)V_{ji}U_{ji}$。NNT 里 r=1；$V_{ji}\in\mathbb{R}^{d\times r}$ 随机初始化，$U_{ji}\in\mathbb{R}^{r\times d}$ 零初始化，于是修正项起初为 0。自己与正下方的副本已经在 Eq 1 里（$a_j$ 与 $b_j$），Eq 2 的第一项只数其余 cell。通道不含 attention、不含 softmax，所有系数与 token 内容无关。

为什么需要：除了上面说的“给同层 cell 分化的来源”，通道还承担跨层混合：每个 receiver 可以在一个 pass 内取到所有其他 cell 的状态（标量副本覆盖所有有序对），rank-1 修正再补一点方向性。对照实验（§5.4）：在 separate-block NNT 上把通道整个拿掉，sorting 掉 5.6 点、addition 掉 9.0 点（95% CI 分别为 [+2.7, +8.6] 与 [+2.4, +15.6]，按种子配对、Holm 校正后 p=0.0056 与 0.026），reversal 没有可分辨差别；在 parity 上掉 45.3 点（10 个种子里只剩 1 个能解）。把通道换成同样位置做 softmax 的 attention，sorting 86.4 对 87.1，没有更好，计算 304 对 330 MFLOP 相近；换成 cross-attention，计算 2,845 MFLOP，sorting 84.6，反而更差（Table 5）。

怎么做：一个 pass 内，通道先算出所有 $m_j^p(t)$，加到各 cell 的 Eq 1 输入里；然后各 cell 的 block 只处理自己拼好的输入——同步网格里，cell 只在 pass 与 pass 之间通过输入交换信息，pass 内部不互相看（§3.3）。参数上，每条 rank-1 边 2dr=32 个；8×8 中同层有向对 8×7×8=448，相邻层有向对 7×2×8×8=896，共 1,344 条，合 43,008 个参数。这是我把 §3.3 与 §3.4 的规则相乘算出的（论文没有给这张分解表）：56,628 的总参数里，block 本身约 3,072（4d² 注意力 + 8d² MLP = 12×16²），通道映射约 43,008，其余约 1 万是输入嵌入、输出头与 gate 参数。

代价：通道是参数大头，也是“不是严格低维瓶颈”的原因：只要 $a_{ji}$ ≠ 0，发送方的整个状态就过去了，r 只限制修正项的秩。名字叫“<span class="mark-entity">通信子空间</span>”（Semedo 2019），实际实现与那个概念只共享“两个区域只交换一部分活动”的直觉；作者自己写明「通道因此不是严格的低维瓶颈」（§3.3）。此外它不能让接收方按内容选发送方，遇到“该看哪个 cell 取决于 token 内容”的任务，这个静态结构可能不够——论文没有做这类任务。

### 组件4：passes、门、归一化与 zero-state guard

是什么：训练时 P 从 {9,…,12} 均匀采样，测试固定 12；每个 pass 后 N 把每个 cell 每个 token 的向量除以自己的 RMS（无可学习 gain）；所有 cell 与通道边的门固定为 1（open gates），模型直接学 $a_{ji}$ 与 rank-1 映射。对照组用 hard-concrete 门（Louizos 等 2018）：训练时采样、评估时取期望值，cell 间门初始关闭，L0 惩罚系数 λ=0.01 或 0.03 在开发集上选（Appendix A）。<span class="mark-entity">zero-state guard</span> 是个布尔指示器：若某 cell 在该例该 pass 的输入全为 0，就把 block 输出乘 0 且不传梯度；它不改前向值，只挡 RMSNorm 在 0 点的 1/√ε 爆炸（Appendix A）。

为什么需要：P 的采样让读出见过几个不同深度的状态，测试取最大深度；逐 pass 归一化控制状态范数，避免 12 个 pass 后数值漂移；门控对照用来检查“是不是学一个稀疏连接就够了”。反事实（Table 12b 的 2×2 因子实验）：learned gates + 无归一化在 parity 3/3 解出；open gates + 无归一化也 3/3；但 learned gates + 归一化 0/3，open gates + 归一化 2/3。归一化对 recall 有利（learned gates 的 recall loss 从 0.0068–0.0737 降到 0.0247–0.0796，open gates 从 0.0011–0.0018 降到 0.0005–0.0008），却与 learned gates 在 parity 上互相拖累。论文的报告把这两件事分开了，没有给一个统一的解释。

代价：12 个 pass 串行、每个 pass 64 个 block 的 batch，训练显存 3 倍于 LT-12；zero-state guard 是带不可导指示器的技巧，改变了梯度路径（通过零状态的 cell 不拿梯度），属于实现细节但影响可复现性。更根本的代价是：逐 pass 归一化与门控的交互没有被机制性解释，读者不知道换一个任务该用哪种组合。

### 组件之间怎么连（走一遍那张 50 项清单）

1. **输入**：50 项清单被编码成 token 序列 x；E(x) 进入 8×8 网格的底层 8 个 cell，每个 pass 都注入一次。pass 0 时所有 H=0，8 个底层 cell 的输入只有 E(x)，它们各自过一个共享 block 得到 $H_c^1$；其余 56 个 cell 输入为 0，被 zero-state guard 挡住（或输出 0）。
2. **pass 1**：底层 cell 的输入是 $a_c$ $H_c^0$ + E(x) + $m_c^0$；第二层 cell 的输入是 $b_c$ $H_{\mathrm{below}}^0$ + $m^0$；每个 cell 再从其他 63 个 cell 在同一 token 位置取标量副本与相邻层 rank-1 修正。所有 cell 过 block、归一化。同一层 8 个 cell 的输入此时开始不同：它们的 m 来自不同的接收权重，dropout mask 也不同。
3. **pass 2–11**：重复同样的「读其他 cell 状态 → 加自己的旧状态与下层状态 → 过 block → 归一化」。每个 token 位置独立走通道（同一 t 上 64 个 cell 的向量互相线性混合），每个 cell 内部再沿序列做因果自注意力——两个方向的信息流是分开的。
4. **读出**：第 12 个 pass 后，取顶层 8 个 cell 的状态，按 token 平均，过 RMSNorm，接输出头；排序任务的输出是 16 位，逐位算 bit accuracy。
5. **训练**：前向时 P 从 9–12 采样，损失只用最后 pass 的读出头；反向穿过 12 个 pass 回传到共享 block、所有 $a_{ji}$、$V_{ji}$、$U_{ji}$。那条 50 项清单在测试时 N=50，NNT 93.3% 的 bit accuracy，LT-12 80.3%。

### 关键公式与推导

论文的数学主干只有三个式子：Eq 1 定义一个 cell 的更新，Eq 2 定义通道，Eq 3 是同位置 attention 的对照。逐条拆开。

**1. Eq 1：一个 cell 的一步**

$$
H_c^{p+1} = N\!\big(F_c(u_c^p)\big),\qquad
u_c^p = a_c H_c^p + b_c H_{\mathrm{below}(c)}^p + \mathbf{1}[c\in\mathrm{bottom}]\,E(x) + m_c^p
$$

- $H_c^p\in\mathbb{R}^{T\times d}$：cell c 在 pass p 的状态，T 为 token 数、d 为宽度（主模型 d=16）。
- $a_c,b_c$：学习标量，初值都为 1；$H_{\mathrm{below}(c)}$ 是正下方 cell 的上一 pass 状态，底层 cell 的这一项为 0。
- $E(x)$：输入嵌入；只在底层 cell 加入，且每个 pass 都加（Bansal 等 2022 的输入重注入）。
- $m_c^p$：通道 message（Eq 2）。
- $F_c$：cell 的 pre-norm、bias-free Transformer block；$N$ 是无参数的逐 token RMS 归一化；$H_c^0=0$。

> 人话：每个 pass，每个 cell 把自己的旧状态、下层 cell 的状态、外部输入（只在底层）和其他 cell 的消息加起来，过一个 Transformer block，再缩放到单位 RMS。第一 pass 时旧状态是零，所以只有底层收到输入。

> 为什么重注入输入？论文跟的是 Bansal 等 (2022) 的 recall 架构；它没有做“去掉每 pass 重注入”的消融，因此这一项对长度泛化的贡献在本文里是未测的。

**2. Eq 2：通道 message**

$$
m_j^p(t)=\sum_{i\notin\{j,\mathrm{below}(j)\}} a_{ji}\,h_i^p(t)
+\sum_{i\in R(j)} h_i^p(t)\,V_{ji}U_{ji}
$$

- $h_i^p(t)\in\mathbb{R}^{d}$：发送方 cell i 在 token 位置 t 的状态；<span class="mark-strong">只取同一个 t</span>，不做跨位置通信。
- $a_{ji}$：每条有向边的学习标量；对所有不在 $\{j,\mathrm{below}(j)\}$ 的 i 求和，所以自己与正下方的副本不重复计（它们在 Eq 1 里分别是 $a_j,b_j$）。
- $R(j)$：给 j 送 rank-r 修正的发送方集合；NNT 里只限同层或相邻层的 cell，r=1。
- $V_{ji}\in\mathbb{R}^{d\times r}$，$U_{ji}\in\mathbb{R}^{r\times d}$；$U_{ji}$ 零初始化，所以初始时修正为 0；每条映射新增 $2dr=32$ 个参数。

> 人话：在同一个 token 位置，接收方把其他每个 cell 的状态乘一个学好的标量加上来，再对同层或相邻层的 cell 多乘一个秩一矩阵。没有 attention，也没有 softmax。

这个式子有两个值得说明的点。第一，第一项不是低秩的：只要 $a_{ji}\neq 0$，整个 d 维状态都传过去了；所谓“通信子空间”只体现在秩 r 的修正项上。第二，$U_{ji}$ 零初始化保证初始模型就是一张分层的网格（同层 cell 相同），随后 BP 学出修正。把 §3.3 的计数规则乘起来可得：8×8 里共有 448 + 896 = 1,344 条 rank-one 边，乘以 32 得 43,008 个参数——这是 56,628 总参数里的最大一块，也是“共享 block 为什么还能维持 57K”的另一面。

**3. Eq 3：同位置 attention 对照**

$$
m_j(t)=W_j^O\sum_i \mathrm{softmax}_i\big[q_j(t)^\top k_i(t)\big]\,v_i(t)
$$

- $q_j,k_i,v_i$ 由各 cell 在位置 t 的状态线性投影得到；softmax 在 cell 维上做，不带位置项。
- 这是一条对照通道：让接收方按内容在所有 cell 之间分配权重；成本 n²T 每 pass（n 为 cell 数）。
- cross-attention 版本读每个发送方所有 s≤t 的位置，每个发送方一个因果 softmax，成本 n²T²；8×8 上 2,845 MFLOP，是通道版的 8.6 倍（Table 5）。

> 人话：给接收方一个按内容选发送方的机会，看它是否比固定的线性通道更强。排序任务上没有：86.4 对 87.1（Table 5），cross-attention 84.6。

**4. 一个分析者的换算：为什么是 1.63 倍 FLOPs**

Table 6 的 MFLOP/例是 330.4（gated grid / shared block）对 203.2（LT-12），比值为 1.626。这个比值不等于参数比 24%：NNT 每 pass 有 64 个 width-16 的 block，LT-12 每 pass 有 12 个 width-40 的 block；12 个 pass 后，NNT 做 768 次 block 前向、LT-12 做 144 次。宽度小（16 对 40）省回一部分乘加，但 block 次数多 5.3 倍，净下来仍是 1.63 倍。这说明“参数只有四分之一”与“算力更省”是两件事；论文没有把二者混写，但摘要只提参数，读的时候要记住 330 对 203 这一行。

---

## 4️⃣ 实验部分怎么读

### 实验设置

任务与数据：主任务三个，全部是合成序列：sorting（每项优先级 + 4-bit 值，输出最低 4 项的值，16 位）、binary addition（两个 N 位数、最低位在前，输出 N+1 位的和）、list reversal（N 项 4-bit，倒序输出）。训练长度 4–16，测试 20–50，每个长度 832 个 episode，指标是 bit accuracy。主测试长度 sorting 取 N=50（沿用 Regan 等 2026 的协议），addition 与 reversal 取 N=20；这两个任务与 N=20 是 3 个 pilot 种子按“loop 在 55–95% 之间、从 20 起最长连续区间”的规则选的（Appendix C）。其余任务：parity（训练 1–40、测到 1,000）、copy、associative recall、few-shot regression、39×39 mazes、Sudoku-Extreme、ImageNet-100；语言模型用 OpenWebText、上下文 512（Appendix E/F）。

基线与预算：主表 Table 1 里：共享 block NNT 56,628 参数；separate-block NNT 252,180；LT-12（12 个 block、d=40、9–12 passes）231,885；最强 loop LS-18（同 LT-12，但 14–18 passes、测试 18）231,885；两个多 stream loop HL-4 265,503、HL-26 314,643；六个其他架构约 240K。所有模型共享同一数据、训练 recipe 与测试长度。这里有个重要的不对称：共享 NNT 每例 330.4 MFLOP，是 LT-12 的 1.63 倍；训练峰值显存 2,079 对 674 MB；但每一步快 8 倍（54.9 对 437.7 ms，batch 64，RTX 6000 Ada）；推理 batch 1 快 9.4 倍、batch 256 慢 1.38 倍且显存 16 倍（Table 6）。

统计协议：主对比用 10 个从未用于选型的种子 220–229（shared vs LT-12、LS-18、separate-block）；消融/其它 loop 用 200–209；六个其他架构各 20 个种子（80–89、300–309），用 Welch 检验。主对比按种子配对、双侧 t 检验，Holm 校正到 5%。分类任务用数据集的 dev 集选 checkpoint（每例选 dev loss 最低、最大训练 pass 数的 checkpoint），测试只用固定 832 个 episode/长度。六个其他架构若在 N=16 的 bit accuracy 中位数低于 95%，额外做学习率搜索；实际只有 CMM 在 addition 上搜到能拟合的设置（Appendix C）。

未报告：代码与权重链接、总训练 FLOPs、部分三 seed 消融的置信区间（Figure 11 的若干对比）、训练时长；模型宽度/层数与学习率有给，但 embedding 尺寸、优化器细节在部分任务上没给。

### 核心结果

Table 1 主表（主测试长度，best-dev checkpoint，种子见 §4.2）：

| 模型 | 参数 | Sorting N=50 | Addition N=20 | Reversal N=20 |
|---|---|---|---|---|
| **NNT 8×8，shared block** | **56,628** | **93.3** | **93.4** | **89.7** |
| NNT 8×8，separate blocks | 252,180 | 89.9 | 87.5 | 89.3 |
| LT-12（12 blocks, d=40） | 231,885 | 80.3 | 72.7 | 85.7 |
| LS-18（最强 loop, 18 passes） | 231,885 | 79.7 | 72.5 | 85.0 |
| NNT，no channel | 207,124 | 84.2 | 83.7 | 90.4 |
| NNT，one block per layer | 235K | 83.5 | 53.6 | 79.7 |
| NNT，learned gates | 252,180 | 85.1 | 86.3 | 91.3 |
| Transformer | 241K | 63.7 | 49.9 | 53.4 |
| RMT | 238K | 64.9 | 50.2 | 83.4 |
| LSTM | 242K | 75.0 | 91.0 | 87.1 |
| CTM | 243K | 53.1 | 49.7 | 91.8 |
| CMM（外部记忆） | 239K | 67.3 | 63.5 | 90.2 |
| DNC（外部记忆） | 241K | 62.0 | 94.8 | 99.5 |

读法一：共享 block 的 NNT 在三个主任务上都比最强的 loop 好，但不是每项都过统计门槛。 新种子上的配对差（shared 减 comparator，Holm 校正）——对 LT-12：sorting <span class="mark-number">+13.0</span>（95% CI [+10.5, +15.5]，p=2.9×10⁻⁶），addition +20.6（[+8.5, +32.8]，p=0.0079），reversal +3.9（[−0.8, +8.7]，p=0.095，10 个种子里 8 个领先）；对 LS-18：+13.5 / +20.9 / +4.7（分别 p=1.2×10⁻⁵ / 0.003 / 0.013，三任务都过 Holm）。所以“三个任务都赢最强 loop”成立；“对 LT-12 三个都赢”不成立，reversal 是 8/10 领先但差值的区间含 0（Appendix C.4）。这也解释了摘要为什么只点名 sorting、addition。

![Figure 2：长度泛化曲线](/img/neural-network-of-transformers/img_25a01da460aa985ca244da0ce8f7b44e037f7af84b9752127f2728e79bd30a66.png)

*图注：sorting / addition / reversal 三个任务上的 test bit accuracy 对 test length N（4–50）。灰带是训练长度 4–16，竖线是主测试长度（sorting 50、addition/reversal 20）。紫线是 shared-block NNT，橙/棕是 LT-12 与最强 loop，灰线是各个对照；所有模型在训练长度内接近满分，差距在 N>16 后拉开；addition 在 N=50 时 NNT 仍有明显高于机会线的余量，LT-12 趋近 50%。*

读法二：在训练长度内大家都能拟合，差距是外推。 N=16 时（最长训练长度）NNT 与 shared NNT 的 bit accuracy 是 99.3 / 100.0 / 100.0（Appendix G.2），loop 也在 99% 上下；所以 Table 1 的差异不是“谁没训动”。这正是 Figure 2 的灰带内曲线几乎重合、灰带外才分开的含义。如果把失败归因于训练不充分，应该在 N=16 就看到差距；没有。训练范围以内的另外四个任务（few-shot regression、39×39 maze、Sudoku-Extreme、ImageNet-100）上 NNT 与 loop 同样没有可分辨差别：maze 98.9% 对 98.6%（Welch p=0.38），Sudoku 72.4% 对 71.7%（p=0.94），ImageNet-100 同参数 2×2 版 89.1% 对 89.3%（差值 −0.23，95% CI [−0.81, +0.34]，§5.2 与 Appendix E.3）。所以<span class="mark-strong">这篇的卖点只在“超过训练长度”之后，不在拟合能力</span>。

读法三：算力与多状态的替代解释都被单独试过。 LT-12 加到 18 passes（LS-18）在 232K 参数、310 MFLOP 下只到 79.7 / 72.5 / 85.0；LT-12 加宽到 d=48 或 d=88 更差（Table 5、Table 10）；多 stream HL-4（4 条 stream、265K、312 MFLOP）76.2 / 57.0 / 82.3，HL-26（26 条、315K、321 MFLOP）68.0 / 63.3 / 76.9——这是 10 个种子的均值 ± 半宽（Table 11）。把 NNT 的逐 pass 归一化只加到 loop 上，LT-12 的 sorting 掉 9.0 点（[−12.1, −6.0]）、LS-18 掉 12.7 点（[−15.4, −10.1]），说明收益不是那一行归一化带来的。这一组对照是全文最值钱的部分（见学术评价）。

读法四：对六个其他架构，排序领先但加法/反序不一定。 Table 8：sorting 上 NNT 93.3 对六个模型 53.1–75.0，领先 18.3–40.2 点（Welch，同任务 Holm）；但只有 DNC 在 N=16 的中位数 ≥95%，其他模型的对比同时混进了“训练长度内没拟合”——论文自己写明这一点。addition 上 NNT 93.4 对 LSTM 91.0（+2.4，CI 含 0）、DNC 94.8（−1.5，CI 含 0）没有差别，对 CMM/Transformer/CTM/RMT 领先 29.9–43.7 点；reversal 上只对 Transformer 领先（+36.2），DNC 99.5 反而比 NNT 高 9.8（p=0.0026）。

读法五：bit accuracy 不等于整条序列做对。 Table 9：N=50/20 时整条输出全对的比率，shared NNT 是 53.1 / 61.7 / 2.5（sorting / addition / reversal），separate-block 46.1 / 45.5 / 0.1，<span class="mark-entity">DNC</span> 在 reversal 是 96.1。反转任务上每位的正确率 89.7%，但整条 20 项全对只有 2.5%——一位错就整条错，说明错误分布得很散。论文还报告 sorting 上 NNT 有 84.4% 的输出项全位正确，LT-12 是 59.9%（Appendix C.1）。这两个数放在一起看：它擅长的是“多数位对”，不是“整题做对”；后者 DNC 明显更强。

读法六：状态量测的极端案例是 parity。 8×2 的时间步 NNT（每步读一个 token、8 个 pass、每个 cell 跨 token 步携带一个记忆位置）训练 1–40 位后，在 1,000 位上 10/10 个种子都 ≥99%，平均 100.0（最差种子 100.0）；时间步 loop 9/10（平均 98.0，最差 80.5）；learned-gate grid 2/10（59.9，最差 46.9）（Table 12a）。两组实验合起来 13 个种子里 12 个解出（§5.2）。但这是把 8 个 cell 的 8 个记忆位置连成 8 个 pass 的“逐 token 状态机”，与主线 batch 网格不是同一用法；论文把它当作“能携带长状态”的存在性证明，不是 scaling 结果。同一批“训练长度之外”的其它任务没有显示出 NNT 的优势：copy 的 MSE 0.46（NNT）与 0.53（loop）都比全零输出更差，associative recall 上 DNC 68.4 对 NNT 9.2，40-shot regression 上 NNT 27.2 对 loop 22.2 的差 +5.0 带 95% CI [−1.5, +11.5]，仍含 0（Table 2）。

![Figure 10：记忆与状态追踪](/img/neural-network-of-transformers/img_cfc0a749cb7adcab39059566030cfd4de5e608151b28863a30bf41d6db246179.png)

*图注：(a) parity 的准确率对测试长度（40–1,000）；紫 NNT 近 100%，橙 loop 略低，灰 learned-gate grid 约 60%。(b) whole-input recall 的 test loss（对数轴）：neither、open gates、norm、both (NNT) 四组的种子点；both 最低。(c) 32 层 reversal 在 N=16 的 bit accuracy：只有 both 过 95% 虚线。(d) 分块 recall 的 dev loss 随训练步：NNT 降到 10⁻² 量级，learned-gate grid 停在 1–2 附近。*

读法七：语言模型要加 cross-layer skips 才有优势。 Table 13（OpenWebText、上下文 512、3 seeds）——42M 规模：NNT+skips 3.4261，12 层 Transformer+skips 3.4465，21 层+skips 3.4620；NNT 无 skips 3.4776 对 12 层无 skips 3.4718（没有差别）；NNT+skips 去掉通道 3.5225（+0.096）。94M 规模（GPT-2 small 参数量）：NNT+skips 3.1563，12 层+skips 3.1788（−0.0225，Holm p=0.009），21 层+skips 3.1528（+0.0035，p=0.33，打平），GPT-2 small 3.2007；NNT 无 skips 3.2092 对 12 层无 skips 3.2007（打平）；去通道 3.2202（+0.064，p=0.0059）。交互项（NNT 从 skips 得到的增益减 Transformer 的增益）42M 为 0.026 nats（95% CI [0.014, 0.038]），94M 为 0.031（[0.018, 0.044]）。训练 FLOPs/token 在 2.2%（94M）与 1.5%（42M）以内。

![Figure 4：语言模型等训练算力对比](/img/neural-network-of-transformers/img_96c3b14bc916994aa1e8b0a8a0d3b919c67090e63693e70033f537f3dfbc4f90.png)

*图注：OpenWebText、context 512，横轴为 no skips / cross-layer skips 两个设置，纵轴是 validation loss（nats/token）。(a) 42M、1B tokens：紫 NNT 从约 3.478 降到 3.426，灰 12 层 Transformer 从约 3.472 降到 3.446；无 skips 时两者几乎重合，有 skips 时 NNT 更低。(b) 94M、2.5B tokens：NNT 3.209 → 3.156，12 层 3.201 → 3.179；每个点是 3 个种子。*

读法八：规模上去，优势不均匀。 Appendix D：0.89M、3.3M、13M 三档（NNT 8×8 加宽到 d=32/64/128，loop 用等参数 8/12/13 个 block）。3.3M 时 NNT（separate blocks）在三个任务上都领先等参数 loop；13M 时第一轮比较对 loop 的学习率敏感（把同一个 13M loop 的学习率从 2.5×10⁻⁴ 换到 1.25×10⁻⁴，它自己的 sorting 高 2.4 点、reversal 低 7.6 点），第二轮用扩展网格重选后 NNT 只在 sorting 上 +7.4（10/10 种子，Holm p=0.033），addition −1.8（CI 含 0）、reversal 0.0（CI 含 0）。0.89M 时原始网格下只在 addition 领先；把 NNT 的学习率上调一档后变成 sorting +11.1、reversal +2.4 领先，addition 不显著。两种架构在 3.3M 与 13M 的 addition 上都趋近机会线。所以“共享 block 的 NNT 在小参数下更好”不能直接推到“更大模型仍更好”。

### 消融与公平性

Figure 5 的 3×4 矩阵（以 separate-block NNT 的 89.8 / 92.7 / 89.8 为基线，前十个种子 200–209，数值是百分比点差）：

| 改动（相对 separate-block NNT） | Sorting N=50 | Addition N=20 | Reversal N=20 | Parity L=1,000 |
|---|---|---|---|---|
| share one block | +1.6 | +3.8 | +2.8 | −36.0 |
| one block per layer（宽 36） | −6.3 | −39.1 | −10.1 | tied |
| remove the channel | −5.6 | −9.0 | +0.6 | −45.3 |

*粗轮廓格 = Holm 校正后通过；tied 指两者都 100.0。95% 区间见 Table 14。*

**逐项看：**

1. **共享一个 block（252K→57K，同 FLOPs）**：sorting / addition / reversal 三项都没有可分辨的损失，conf. interval 排除掉 3.8 / 3.7 / 0.7 点以上的损失（§5.4）；这是主模型存在的依据。但 parity 上共享掉 36.0 点（3/10 种子解出对 10/10），所以“共享无代价”只在算术类任务成立，到了状态追踪类任务就反了——论文把这一点归为“task-dependent architectural requirements”，没有进一步解释。共享的 57K 模型在 new seeds（220–229）上 93.3 / 93.4 / 89.7，与 separate 的 89.9 / 87.5 / 89.3 比是 +3.4 / +5.9 / +0.3，区间都含 0，所以“共享不差”成立，“共享更好”也只是方向性（Appendix C.4）。
2. **每层一个 block（one block per layer，宽 36、235K）**：参数补回到与 separate 相同，但 addition 53.6、reversal 79.7 大幅落下，只有 parity 保持 100.0。它说明“每层共享”不能替代“所有层共享”；在 addition/reversal 上，按层分化的 block 反而不如一个共享 block + 64 个状态。宽度与共享方式在这里纠缠在一起，作者也承认“width and sharing effects cannot be separated”。
3. **去掉通道（remove the channel）**：sorting −5.6、addition −9.0、parity −45.3（10 个种子只剩 1 个解出 parity），reversal +0.6（不小）。所以通道对排序/加法/奇偶校验是承重的，对 reversal 不是。关键缺口：这条消融做在 separate-block NNT 上；论文在 §5.4 明确写「We have not tested this ablation in the shared-block NNT」。共享 block 时通道还承担分化的职责（否则同层 cell 相同），理论上更该测。Appendix Table 5 里有两个“shared block + no channel”的行（d=16，11,572 参数，79.9；d=128，206,788 参数，11,517 MFLOP，81.8），参数与主模型差很大，且种子块是 90–99，只能当线索，不能当 clean ablation。
4. **注意力通道的控制**：同位置 attention（Eq 3）86.4、cross-attention 84.6，都不如线性通道的 87.1（这里的 87.1 来自 gated grid、252K、seed block 2，Table 5；不同行是不同种子块，比较是描述性的）。同位置 attention 的 304 MFLOP 与 330 同量级；cross-attention 2,845 MFLOP、8.6 倍，结果更差。这支持“静态线性通道在低成本的这一段足够好”，但不支持“attention 一定更差”。
5. **学习率/训练 token 的对齐**：LM 的 FLOPs/token 差 ≤2.2%，但 NNT 参数量 94.2M 对 12 层 85.0M（+10.8%）、42M 对 35.4M（+18.4%）；因此“等算力”成立，“等参数”不成立。吞吐上 NNT+skips 在 42M 是 116K tok/s，对 12 层+skips 的 554K（4.8 倍）；94M 是 58K 对 769K（13.3 倍）。按墙钟算，NNT 在同样时间内见到的 token 少 5–13 倍，这是最大的成本不对称。
6. **其他架构对比的公平性**：六个模型约 240K 参数（是 shared NNT 的 4.2 倍），在同一 recipe 下训练；只有 DNC 在 N=16 达到 95% 中位数，其余模型的低分同时包含“训练长度内没拟合”。论文在 §5.1 和对 Table 8 的说明里都写了这一点，读者应把“NNT 在 sorting 上比六个模型好”理解为“对这些未拟合模型好”，或只看 DNC/ LSTM 的加法与 reversal。
7. **选择与检验的边界**：约 70 个 loop 配置（67 个跑 sorting、28 个跑 addition/reversal，25 个三任务全跑）是搜索后挑最好的（Appendix C.2）；no-channel 对 LS-18、one-block-per-layer 对 LT-12 的几组比较是看过结果之后选的，未做多重比较校正（Appendix G.2 明说）。新种子 220–229 是为“共享 NNT 作为主模型”后的确认而留的，不是从最初的 10 个种子里挑出来的；这是很强的设计，但 10 个种子对 13-point 的效应尚可，对 3–5 点的效应区间就很宽。

> [!ed-warning] 主模型最关键的一格没填
> 通道是共享 block 下唯一能让同层 cell 分化的机制，但 remove-channel 只做在 separate-block NNT 上；论文在 §5.4 自己写了没在 shared-block 上测。这一格不补，“通道让状态有用”在共享版上就还只是机制推理。

### 训练细节

- 排序/加法/反转：3,000 epochs × 13 batches of 64，AdamW（lr 1×10⁻³、wd 1×10⁻⁴），dropout 0.1，梯度裁剪 50；每个 cell/block 4 个注意力头（宽度为 8 的倍数；否则 2 个），FFN 4× 宽，RoPE base 10,000；训练 pass 9–12 均匀采样、测试 12；checkpoint 按 dev loss。每长度 832 个测试 episode（Appendix A）。
- 模型配置（Table 3）：主 NNT 8×8、d=16、共享一个 block、全 cell 同步、12 pass；时间步 parity 8×2、d=16、8 pass/token，记忆初值可学、每 token 步把最后一位置的归一化状态投影给下一步；maze 2 cell、宽 592、共享 2 block 的塔、4 pass；Sudoku 2 cell、宽 512、5–8/8 pass；LM 21 层 × 2 cell、宽 432（94M）/288（42M）、1 pass。
- LM（Appendix F）：OpenWebText、GPT-2 BPE、context 512、batch 256 序列；AdamW β=(0.9,0.95)、wd 0.1、clip 1、warmup 2%、cosine 到峰值 10%；bf16 混合精度、fp32 主权重、输入输出嵌入绑定；42M 训 1B tokens、94M 训 2.5B；学习率按 dev loss 从 {6e-4,1e-3,2e-3}（94M 加 3e-4）选，规则是“若 4e-3 比 2e-3 好 0.02 nats 以上才用 4e-3”；各模型的 lr 与 tokens/s 见 Table 13。
- 机器：sorting 计时用一块 RTX 6000 Ada（float32）；LM 的 42M 用 H100、94M 用 GB200。
- 种子（Table 15）：主对比 200–209 与 220–229；六个模型 80–89、300–309；scaling 400–409、160–169、500–509；三条 seed pilot 100–102。
- 未报告：代码/权重下载地址、总训练 FLOPs、CPU/GPU 数量与时长、部分 3-seed 实验的 CI。

---

## 5️⃣ 学术评价

**优点：**

1. **把“预注册”做进了架构论文**：先用 10 个种子 200–209 做探索，选定共享 block 为主模型，再用 10 个从未用过的 220–229 做确认；新种子上的结果反而更好（93.3/93.4/89.7 对初选的 91.5/96.5/92.6 并不一致，但方向相同）。不确定性用按种子的配对 t 与 Holm 校正报告，还给了 95% 区间；多数架构论文只报均值。
2. **替代解释被逐一做成对照**：约 70 个 loop 配置的搜索、等 FLOPs 的 LS-18、多 stream 的 HL-4/HL-26、把 NNT 的逐 pass 归一化加到 loop 上、同位 attention / cross-attention 的通道对照、逐级加宽到 13M——这一串把“你只是参数更多 / 算力更多 / 状态更多 / 归一化更好”四个反驳逐个关掉。即使不完全干净（HL 是自己重写的，搜索有选择偏差），这张对照表本身是全文最值钱的部分。
3. **成本和收益在同一张表里**：Table 5/6 把参数、MFLOP/例、ms/step、训练内存、推理 batch=1/256 的延迟与内存全部列出：共享 NNT 参数 1/4 但 FLOPs 1.63 倍、训练显存 3 倍、step 快 8 倍、batch 256 推理慢 1.38 倍。作者没有只报“参数少”这一个好看的数字，这一点比结果本身更有信息量。
4. **负结果与限度写在正文里**：parity 上共享 block 掉 36 点、reversal 整条序列只有 2.5% 全对、LM 无 skips 时没有差别、94M 与 21 层打平、吞吐低 5–13 倍、13M 时 addition 优势消失——这些不像是审稿意见补的，而是论文论证链的一部分。

**局限：**

1. **主模型 57K、三个合成任务，外部有效性有限**：所有长度泛化主结果都在 sorting、binary addition、reversal 上，训练分布是 4–16 的离散长度；到了 13M，addition 与 reversal 上 NNT 已不低于 loop。拿“排序/加法”这种可以按位置局部比较的合成任务上的结果，推到自然语言或真实长程推理，只走到第一步。
2. **主模型的通道消融缺位**：通道是共享 block 下唯一能让同层 cell 分化的机制，但 §5.4 的 remove-channel 做在 separate-block NNT 上，作者明确写没在 shared-block 上测。Table 5 里 shared-block + no channel 两组（d=16、d=128）同时改了宽度和参数量，不能作干净的归因。所以“共享 NNT 的增益来自通道”这句话在本文里是机制推理，不是直接证据。
3. **“通信子空间”的实现名不副实，生物类比没有检验**：通道的标量副本会传完整状态，只有秩 r 的修正项是低维的（§3.3 自己写了“不是严格的低维瓶颈”）；论文开头引用的树突/皮层通信是设计动机，不是被验证的机制。拿它当作“类脑结构”去引用会过度解读。
4. **语言模型的优势有条件、且被深度与参数混淆**：只在有 cross-layer skips 时存在；对同 skip 的 21 层 Transformer，94M 打平，42M 才领先；参数量还多 10–18%；墙钟吞吐低 5–13 倍。按等 FLOPs 它是赢 12 层、平 21 层；按等墙钟它还没开始比。没有一个下游任务评测，只有 OpenWebText 的 loss。
5. **统计证据的粒度不齐**：主结果 10 个种子、部分消融 3 个种子（如 40-shot regression 的 variant 对比）；有的 CI 很宽（例如 addition 的 +20.6 带 [8.5, 32.8]），不同行来自不同 seed block（Table 5 的 5/10/10），跨行的描述性比较容易被读成配对比较。Appendix C.4 把主对比的配对区间给全了，这是好习惯；但读者引用具体数字时要区分“同一 seed block 的配对”与“不同行的描述”。
6. **没有理论也没有学习机制分析**：为什么 64 个状态 + 静态线性通道能外推、为什么 parity 需要按层不同的 block、为什么归一化与门控在 parity 上相抵——论文给了实验事实，没有给可检验的机制解释或定理。作为架构论文这不算硬伤，但它把“为什么有效”留成了开放问题。

**分析者的待验证疑问：**

- 共享 block 的 NNT 去掉通道（在等参数下保留 rank-1 映射数）会掉多少？如果没有通道也接近 93%，那“通道让状态有用”就只是 separate-block 的現象。
- 64 个 cell 里有多少个在 50 项排序时真正被用到？若随机冻结或置零大部分 cell 状态，准确率如何？这能把“状态多”与“状态有分工”分开。
- 13M 时的优势为什么在 addition/reversal 上消失？是优化难度、宽度导致的注意力稀释，还是任务本身在 13M 下已到贝叶斯上限？需要 per-seed 的学习曲线，而不是只报最终点。
- LM 的 5–13 倍吞吐差距若用分组 GEMM 或把 64 个 cell 当 batch 的 kernel 优化，能收窄到多少？如果优化后只慢 2 倍，“等算力”的结论在墙钟维度是否还站得住？
- 在 64 个 cell 的状态上能否观察到类似通信子空间的低秩结构（PCA 谱、VU 的奇异值）？作者只把“通信子空间”当设计动机，这个可观测问题还没做。

---

## 6️⃣ 局限与可扩展方向

1. **假设**：共享 block 的 NNT 仍依赖通道来避免同层 cell 塌缩。改变变量：训练 shared-block NNT 的 no-channel 版本（同宽 d=16、同 12 pass、同 8×8，但把 1,344 条 rank-1 边全去掉并补足等参数的其他结构），比较 sorting/addition 的 N=50 bit accuracy 与“同层 cell 状态两两距离”。看指标：bit accuracy、状态距离、整条序列正确率。若 no-channel 掉回 80 附近，则通道是共享版的必要组件；若仍 90+，则“通道”的机制解释要改写。
2. **假设**：13M 上 addition/reversal 优势消失是学习率/优化造成的，不是结构上限。改变变量：在 13M 做 4 个学习率 × 3 个种子的网格（NNT 与 loop 各自独立），报告每个 lr 的均值和 CI；再测 3.3M、13M 的 per-seed 学习曲线。看指标：同 lr 下 NNT−loop 的差值、达到 95% 的 step 数。若最高 lr 下 NNT 在 addition 仍不领先，则“小模型专属”成立；若某个 lr 下领先，则原文的 13M 结论只是调参没对齐。
3. **假设**：LM 的优势来自 NNT 用 21 层而不是 12 层，与 cell 通信无关。改变变量：在同一 21 层、同 skip、同参数（把 12 层 Transformer 加宽到 94M）下对比 NNT vs 21 层 Transformer，并加 21 层无 skip 的对照（原文缺这一格）；按等墙钟（tokens/s 归一）再比一次。看指标：validation loss、到达给定 loss 的墙钟时间。若 21 层无 skip 追上或超越 NNT，则 cross-layer skips 是主因，NNT 只是“更会利用 skip”。
4. **假设**：rank-1 修正是通道里真正有用的部分，标量副本不重要。改变变量：固定 $a_{ji}$ 为 1（不学），只学 V/U；或反之只学 $a_{ji}$、r=0；把 r 扫 0/1/2/4/8。看指标：sorting/addition/parity 的 N=50 准确率与参数量。若 r=0 已经接近 r=1，说明低价副本承担主要作用，关于“low-rank correction”的叙述是次要的。
5. **假设**：parity 的 1,000 token 是已测上限，不是机制上限。改变变量：把测试长度推到 10,000、100,000，训练长度仍 1–40；记录每个种子的准确率衰减点与记忆位置数。看指标：≥99% 的最高长度、失效模式（错误位置分布）。若在 5,000 之前就掉，则“可无限携带状态”的说法要收紧。
6. **假设**：在合成任务上的收益能迁移到需要跨位置检索的真实任务。改变变量：在 copy/associative recall 上加大输入长度并允许 readout 用长记忆窗口（论文的 chunked recall 只在同窗内接近满分；Table 2 的 copy 还不如全零），或换到代码/Markdown 的跨段引用任务。看指标：整条序列正确率、recall 准确率。若 NNT 在真实检索任务上仍不如 DNC 或不如 loop，则它的定位是算术/比较类外推，而不是通用记忆。
7. **假设**：状态多本身就是收益来源，而不是“多个状态学到了不同分工”。改变变量：训练后在推理时把 64 个 cell 里的 k 个置零/替换为均值，扫 k=0–56；并做 cell 间状态的相关矩阵。看指标：bit accuracy 随 k 的曲线。若 k=32 仍近满分，则有效状态数远小于 64，“64 个状态”的叙述要打折。
8. **假设**：NNT 的计算访存可以工程化到与 LT-12 同墙钟。改变变量：把 64 个 cell 沿 batch 维重排、用 grouped GEMM；把 cross-layer skip 的求和改成前缀和；测 batch 1/64/256。看指标：训练与推理 tokens/s、峰值显存、同墙钟下的 validation loss。若同墙钟下 NNT 追平，则“参数省 4 倍”可以变成“成本省 4 倍”；若追不上，则这篇的“高效”只是参数效率而非部署效率。

---

## 7️⃣ 最后总结

NNT 是对 looped Transformer 的一次状态扩容：block 还是那一个，但被 64 个各有状态的 cell 共享，cell 之间用固定线性的标量副本 + rank-1 修正交换信息。它在 5 万参数的 sorting/addition/reversal 上做出了明确的长外推（<span class="mark-number">93.3/93.4/89.7 对 80.3/72.7/85.7</span>），并用新种子、Holm 校正、70 个 loop 的搜索、多 stream 与 attention 通道对照，把“只是参数更多/算力更多/状态更多”的替代解释逐一挡掉——这是我愿意相信这个架构的主要原因。它的边界同样清楚：主模型的通道消融没做、规模到 13M 时 addition/reversal 的优势就消失了、LM 只在加 cross-layer skips 后赢 12 层、对 21 层打平且吞吐低 5–13 倍、reversal 的整条序列只有 2.5% 全对。下一步最该补的是 shared-block 的 no-channel 对照与 21 层无 skip 的 LM 对照；在这两个格子填上之前，<span class="mark-strong">它可以是一个有说服力的候选架构，还不是新的默认架构</span>。

---

## 8️⃣ 三句速记

1. **一个 block，64 个状态**：8×8 NNT 共享一个 Transformer block，用 56,628 参数（LT-12 的 24%）在 sorting/addition/reversal 上拿到 93.3/93.4/89.7，对 LT-12 是 +13.0/+20.6/+3.9 个点（reversal 不显著）。
2. **通道是参数大头，也是分化来源**：1,344 条 rank-1 边约 43K 参数，占 56.6K 中的 76%；去掉通道 sorting −5.6、addition −9.0、parity −45.3，但主模型（shared block）没有做这个消融。
3. **条件成立才算赢**：LS-18 与 HL-26 都追不上；LM 只在加 cross-layer skips 后成立，94M 与 21 层打平（3.1563 对 3.1528），13M 时 addition/reversal 优势消失，训练吞吐低 5–13 倍。
