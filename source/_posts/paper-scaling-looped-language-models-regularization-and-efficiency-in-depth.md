---
title: "Paper精读｜Scaling Looped Language Models: Regularization and Efficiency in Depth"
date: '2026-12-10T13:46:00+08:00'
updated: '2026-12-10T13:46:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 模型架构
  - MoE
  - 高效推理
categories: [03_模型架构与推理效率, Paper]
banner_img: /img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_5ee166e424c1596cb55cf4885e277612127df65fad784571e5067e5599b18bfc.png
excerpt: "在 700B 的 MoE 底座上把 self-decoder 的 22 层块整体跑两遍、两遍只绑定路由专家、注意力与路由各留一份，参数只涨 0.74%，验证损失却低于加 38% 参数的 depth upcycling；更反直觉的是它在重复数据上训练损失更高、验证损失低 11%。这篇论文把「深度」当成"
math: true
---

# Paper精读｜Scaling Looped Language Models: Regularization and Efficiency in Depth

> [!abstract] 一句话结论
> 在 700B 的 MoE 底座上把 self-decoder 的 22 层块整体跑两遍、两遍只绑定路由专家、注意力与路由各留一份，参数只涨 <span class="mark-number">0.74%</span>，验证损失却低于加 <span class="mark-number">38%</span> 参数的 depth upcycling；更反直觉的是它在重复数据上训练损失更高、验证损失低 <span class="mark-number">11%</span>。<span class="mark-strong">这篇论文把「深度」当成正则化手段来用，而不是当容量手段来用</span>。

> [!cite]- 论文信息（点开折叠）
> - 论文标题：Scaling Looped Language Models: Regularization and Efficiency in Depth
> - arXiv：[https://arxiv.org/abs/2612.13385](https://arxiv.org/abs/2612.13385)（v1，2026-12-08，cs.CL）
> - 作者：Boyi Zeng, Jianyu Wei, Bo Yang, Zekang Li, Shijie Cao, Zhouhan Lin, Fuli Luo（通讯：Fuli Luo；Zeng 的工作在小米实习期间完成）
> - 机构：小米 LLM-Core / 上海交通大学 LUMIA Lab
> - 日期：2026-12-08
> - 阅读范围：正文 §1–§7、附录 A–E 全部读过；Figure 1–9、Table E.1–E.3 逐项核对。附录 D（无重复 SFT）只跑了 vanilla 与 model loop，这一点直接限制了「正则化」结论的归因，见 5️⃣。随机种子、重复训练次数、方差与置信区间、KV cache 显存占用均未报告。

---

## 1️⃣ 论文想解决什么问题

把一层或一组层用自己的输出再喂一遍，是加算力不加参数的老办法，从 Universal Transformer、ALBERT 一路到 2025 年那批 recurrent-depth 工作都在做。问题在于两件事一直没答案：**在这个规模上该选哪种循环**，以及**它到底还能不能换来下游收益**。已有的受控比较停在几十 B 参数，而且大多从随机初始化开始训。700B 的预训练 MoE 是另一个物种——它已经有一整块训练好的层可以复制，两遍之间可以共享也可以不共享，选择空间比小模型大得多。

先把要解决的问题钉在一个具体场景上。论文的 SFT 数据只有 158 个来源、平均每条轨迹 84K token，高质量轨迹稀缺，配方只能让每个源被训 <span class="mark-number">1 到 8</span> 遍。取一条被训 8 遍的 coding 轨迹：模型在第 3 遍之后基本把它的 token 序列记住了，训练损失继续掉，但这条轨迹所代表的「读失败测试、定位、改、再跑」的能力并不会因为多背几遍而变强。于是训练后半段的梯度几乎全花在记忆上。

这就是论文的动机所在：**数据不能变多，那就在每个 token 上多花算力**。表 1 里三种循环和 upcycling 都是每个 token 执行 69 层（47 层底座 + 22 层块跑第二遍），只有 vanilla 是 47 层。选择「循环」而不是「加宽」或「加数据」，是因为前者的边际参数成本几乎为零——但这个选择也埋下了第 4️⃣ 节要算的那笔账：同等 token 预算下，循环模型比 vanilla 多花 <span class="mark-number">47%</span> 的算力。

---

## 2️⃣ 核心洞察

![Figure 2：MiMiMo 的架构（左）与五种「重复什么、共享什么」的执行顺序（右）](/img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_af2235cebebf83bf937754786db57714e05bbe6dc08f03bed8e1d32fa07637c9.png)

*图注：左 (a) 是 MiMiMo 的层堆叠，箭头把第 23 层的输出送回第 2 层做第二遍，两遍共享路由专家；右 (b) 是 vanilla、layer loop、model loop、expert-tied loop、depth upcycling 五种模型按执行顺序展开的层序列，橙色 = 同一套权重（绑），紫色 = 独立副本。*

1. **在已经预训练好的模型里，「块序」压过「逐层序」。** layer loop 把每一层就地跑两遍（1,1,2,2,…），model loop 把整块跑两遍（1…22,1…22）；两者层执行次数、权重集合、算力完全相同，只差顺序，结果 layer loop 的验证损失改善只有 model loop 的一半（<span class="mark-number">0.027</span> 对 <span class="mark-number">0.053</span>），DeepSWE 通过率 22.7% 对 38.9%。差别在于第二遍看到的输入分布：逐层重复时，同一层紧接着处理自己刚产出的隐藏态，第二次应用几乎是恒等映射的扰动；块序重复时，第二遍的输入已经过整块 22 层的变换，是一次真正的迭代精化。

2. **只绑专家，是这笔交易里最划算的一档。** 在这 22 层里，专家占参数的 98%。把专家绑住、注意力/路由/归一化各留一份，等价于用一个 <span class="mark-number">0.74%</span> 的参数增量买到一个「两遍必须共用同一套专家」的硬约束，同时给第二遍留出可以分化的空间——它可以学一套不同的路由和注意力，但没法把专家也改成自己的一套。upcycling 走的是另一个极端：268B 参数复制一份，两遍彻底解耦，于是它在重复数据上越拟合越深，没有东西拉住它。

3. **这里的深度是约束，不是容量。** 这条判断的证据不在 700B 的 SFT 里，而在 12 层模型被训得足够重的两个设置里：继续预训练 162B token 时，upcycling 的训练损失一路降到比循环低 0.092，验证损失却在第三遍读数之后抬头，最终比 vanilla 高 0.020；从零训练时，同样 18 层执行但权重独立的模型拿到最低训练损失 0.729（循环是 0.851），验证损失却比 vanilla 高 0.105。同深度、同算力、更低的训练损失、更差的验证损失——这组三角关系把「解耦 = 过拟合」摆到了台面上。

三条洞察对应的实验在 4️⃣：第 1 条对应 Figure 3 与 §3 的 SFT 排序，第 2 条对应 Figure 5 的参数效率对比，第 3 条对应 Figure 6、Figure 7、Figure 8 与 Table E.2/E.3。

---

## 3️⃣ 方法解读

### 组件1：HySparse2 底座——被循环的那 22 层长什么样

**是什么。** <span class="mark-entity">HySparse2</span> 是一个 YOCO 风格的两段式解码器：前 24 层（0–23）是 self-decoder，除第 11、23 两层全局注意力外全是窗口 512 的滑动窗口注意力；后 23 层（24–46）是 cross-decoder，自己不算 key/value，第 29、35、41 三层从第 11、23 层的输入处做 KV bridging，每组 5 层稀疏层复用下方全局层的 KV（KV reuse）。总参数 708.9B，其中约 139B 是哈希 n-gram 嵌入表和小的视觉/音频编码器，每 token 激活约 24B；隐藏维 4096，第 0 层是 dense MLP，1–46 层是 MoE，每层 384 个路由专家取 top-8，外加一个所有 token 都过的共享专家；残差用四路 hyper-connection，哈希 2-gram/3-gram 嵌入在输入端以及第 11、23 层各加一次。

**为什么是这一段。** 选第 2–23 层而不是别的区间，是因为这一段夹在两个全局层之间、结构完全同质（除第 11 层外全是同一种滑动窗口层），复制它是唯一能保证「第二遍和第一遍做同一种计算」的选择。把第 23 层的输出送回第 2 层，正好让 global 层 11、23 在两遍里各出现一次，cross-decoder 只需要读第二遍——KV bridging 的输入源因此不必改架构。

**代价。** 第二遍要在 self-decoder 里重新算一遍 K/V；cross-decoder 仍然只读第二遍，所以 cross-decoder 的 KV 缓存没有翻倍，翻倍的是 self-decoder 那一段。论文没有报显存数字，这一项属于「设计上省了、但没量化」的地方。

### 组件2：三种循环的构造与 tie 集合

**是什么。** 三种循环都是「从预训练 checkpoint 出发，把第 2–23 层执行两次，每 token 69 层」：

- **layer loop**：每一层就地连续执行两遍，权重同一套（Takase & Kiyono 的 Sequence 序）。
- **model loop**：整块执行两遍，第二遍读第一遍的输出，两遍共享全部权重（Cycle 序）。
- **expert-tied loop（<span class="mark-entity">MiMiMo</span>）**：执行顺序同 model loop，但两遍只共享路由专家。每层里注意力、路由、共享专家、进出专家隐空间的投影、归一化、残差混合参数各留一份副本，两份都从预训练那一层初始化。

**tie 集合写成集合语言更清楚**（分析者整理，非原文公式）。设第 $l$ 层第 $p$ 遍的权重为 $W^{(p)}_l = (W^{\text{attn},(p)}_l, W^{\text{router},(p)}_l, W^{\text{exp}}_l)$，三种循环的约束分别是：

$$
\text{layer/model loop: } W^{(1)}_l = W^{(2)}_l \ \ \forall l;\qquad
\text{expert-tied: } W^{\text{exp},(1)}_l = W^{\text{exp},(2)}_l,\ \ W^{\text{attn},(1)}_l \ne W^{\text{attn},(2)}_l,\ \ W^{\text{router},(1)}_l \ne W^{\text{router},(2)}_l
$$

两遍的复合映射也随之不同。model loop 是同一个算子作用两次，expert-tied 是两个不同算子（不同注意力、不同路由）但共用专家库：

$$
h^{(1)}_{\text{out}} = \mathcal{B}_1(h_{\text{in}}),\qquad h^{(2)}_{\text{out}} = \mathcal{B}_2\big(h^{(1)}_{\text{out}}\big),\qquad \mathcal{B}_p = L^{(p)}_{23}\circ\cdots\circ L^{(p)}_{2}
$$

> 人话：model loop 是「同一把尺子量两遍」，expert-tied 是「换两把尺子、共用同一套刻度」。前者强制两遍是同一函数，后者允许第二遍用不同的注意力与路由去看同一批专家。

**为什么需要这一档。** 只有 model loop 时，第二遍在数学上就是第一遍的重复应用，能带来的只有迭代精化；只有 upcycling 时，第二遍是一个全新的块，失去了任何约束。expert-tied 卡在中间：约束落在占 98% 参数的专家上，正则项最强的地方正好是参数最多的地方，而让注意力与路由分化，则避免了「第二遍等于第一遍」的退化解。

**代价。** 多一份非专家参数，5.26B，0.74%；更重要的是工程上多了一套 per-pass 的归一化与投影参数，checkpoint 和并行切分都要改。

### 组件3：两个控制组——upcycling 与 18 层模型

**是什么。** depth upcycling 给第二遍一整套自己的权重，包括专家，总增量 271.0B（38.2%），其中 265.8B 是路由专家；它和三种循环一样每 token 执行 69 层，所以**算力与循环完全相同，只有共享与否不同**。第二个控制组用在从零训练的 12 层实验里：既然没有训练好的块可以复制，就改训一个 18 层模型，18 层各自独立初始化。

**为什么需要。** <span class="mark-strong">这两个控制组是全文归因的支点</span>。想判断「循环的收益来自多出来的深度还是来自绑定」，必须有一个同深度、不绑定的模型；想判断「绑定在什么条件下才有用」，必须有一个从零开始、两遍权重天然就不同的模型。没有它们，0.74% 参数换来的损失改善可以被解释成任何一种东西。

**代价与局限。** upcycling 的参数量是循环的 51.5 倍，训练成本也高得多（优化器状态、通信）；18 层模型则把「深度」和「两遍」混在了一起——它不是循环，只是同样执行 18 层，这一点在读 Figure 8 时要记住。

### 组件4：训练与评测配置

**SFT 配置。** 158 个来源覆盖软件工程、设计与内容创作、通用助手与 computer-use、研究；每条样本平均 84K token，约三分之一是监督 token（推理、工具调用、最终回复）；每个源训 1–8 遍，且只取该源约五分之一的样本。全局 batch 是 64 条 1M token 的打包序列，即每步 67M token，共 1300 步、87B token；学习率 5e-5 经 75 步 warmup 后线性降到 5e-6；矩阵参数用 <span class="mark-entity">Muon</span>，其余用 AdamW，weight decay 0.1，梯度裁剪 2.0。layer loop 在 1084 步被提前停掉，最后一个 checkpoint 落在 67B token，这一点影响它在 Figure 3 里只画到 67B。

**评测配置。** 三个 agentic benchmark：DeepSWE 113 个仓库级任务、每题 3 次 rollout、限时 4 小时、隐藏测试判分；AutomationBench 600 个业务流程任务、每题 1 次 rollout、最多 50 步；内部 benchmark 200 个 feature request、分布在 167 个仓库、每题 3 次 rollout、限时 3 小时。两个公开 benchmark 用的是作者自己的 agent harness。服务端 FP8、512K 上下文、采样用服务默认值。除了通过率，还统计每次 rollout 生成的 token 总数（含推理）与模型请求次数。

**验证集怎么切。** 每个训练源留下约 80% 从未被抽到的样本，再去掉与训练样本共享用户 query 或长工具输出的条目，得 8555 条轨迹，覆盖 157/158 个源，并按源被训次数分组（1 次 28 个源、2–3 次 72 个、4–6 次 35 个、8 次 22 个）。held-out 是 36 个训练混合之外来源的 5047 条轨迹，来自不同数据管线。

### 组件之间怎么连：一条轨迹走完一次前向

同一条 84K token 的 DeepSWE 轨迹进来，先过 embedding 与第 0–1 层；进入第 2 层时，第 1 遍开始，逐层走到第 23 层，这段的 K/V 只服务第 1 遍自己；第 23 层的输出不回 logits，而是被送回第 2 层入口；第 2 遍用另一套注意力与路由、同一套专家再走 22 层，产出的隐藏态连同第 11、23 层在**第 2 遍**收到的输入一起交给 cross-decoder 做 KV bridging；第 24–46 层按 5 层一组复用各自下方全局层的 K/V，最后出 logits。整个过程每 token 执行 69 层，参数里多出来的只有那 5.26B 的 per-pass 非专家副本。

### 代价核算

参数账：expert-tied 加 5.26B（0.74%），upcycling 加 271.0B（38.2%），相差 51.5 倍。算力账：所有循环与 upcycling 每 token 执行 69 层，是 vanilla 的 $69/47 = 1.468$ 倍；实测同卡数下一个 model loop 训练步耗时是 vanilla 的 1.7 倍，比理想的 1.468 倍多出 <span class="mark-number">15.8%</span>。这 15.8% 是真实存在的额外开销（更长的流水线、第二遍的激活与通信），论文报了数字但没有拆解来源。

> [!ed-quote] 一笔容易被含糊过去的账
> 循环模型在同等 token 预算下比 vanilla 多花 47% 的算力。论文的公平性对齐在同 token、同数据、同超参，这在「循环 vs upcycling」的对比里是完全干净的（两者算力相同），但在「循环 vs vanilla」的对比里，0.072 的验证损失差距里有多少来自绑定、有多少只是来自多算的 47%，得靠 upcycling 那一列来拆——而 upcycling 的 0.573 只比循环差 0.002。

---

## 4️⃣ 实验部分怎么读

### 实验设置

| 项目 | 配置 |
|---|---|
| 底座 | HySparse2，708.9B 总参数 / 约 24B 激活，47 层，隐藏 4096，384 专家 top-8 |
| 循环 | 第 2–23 层执行两遍，每 token 69 层 |
| 变体 | vanilla(47 层) / layer loop / model loop / expert-tied(MiMiMo) / upcycling(+38.2%) |
| 数据 | 158 源 agentic 轨迹，均长 84K token，每源 1–8 遍，共 87B token |
| 对齐 | 同 batch、同样本顺序、同超参、同 token 预算；layer loop 提前停在 67B |
| 指标 | 验证损失(8555 条)、held-out 损失(5047 条)、DeepSWE / AutomationBench / 内部 benchmark 通过率、每 rollout token 与请求数 |
| 未报告 | 随机种子、重复次数、方差/置信区间、端到端 FLOPs、KV 显存 |

### 核心结果

#### 一、三种循环的排序：块序赢逐层序，绑定专家赢全绑（Figure 3）

![Figure 3：SFT 三种循环的验证损失、held-out 损失与 DeepSWE 通过率](/img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_6f12409673ecc18140766f571fc45a4cbcb4cc69a1506e0cad0cc83e4bd655cb.png)

*图注：横轴为训练 token（27/40/54/67/87B），四条线分别是 vanilla、expert-tied loop、model loop、layer loop；layer loop 只到 67B 是因为提前停止，不是缺数据。*

87B token 后，expert-tied 的验证损失 0.571、held-out 1.699，都是全场最低；model loop 是 0.582 与 1.710；layer loop 在 67B 时是 0.587，比 model loop 同期的 0.552 差 0.035。<span class="mark-entity">DeepSWE</span> 上的差距更刺眼：layer loop 22.7%，model loop 38.9%，expert-tied 44.0%——同样的层数、同样的权重集合、同样的算力，只因为执行顺序不同，通过率差出 16 个百分点。

这条结果值得停下来看一眼，因为它和 Takase & Kiyono (2023) 的结论不一致：那篇在小模型上比较 Sequence 序（逐层重复）与 Cycle 序（块重复），认为没有哪一方稳定更好；本文在 SFT、继续预训练、从零训练三个设置里都得到 Cycle 更好。作者没有解释这个分歧，我倾向于认为差别来自规模与初始化方式——在已经训好的模型里，块序第二遍的输入分布离开第一层的输入分布更远，因此第二遍有更多可学的东西。

#### 二、参数效率：0.74% 换 38% 的效果（Figure 5）

![Figure 5：循环与 depth upcycling 的验证/held-out 损失与三个 benchmark 通过率](/img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_5ee166e424c1596cb55cf4885e277612127df65fad784571e5067e5599b18bfc.png)

*图注：(a)(b) 两条损失曲线，末点标注 0.571 对 0.573 对 0.643，以及 1.699 对 1.702 对 1.756；(c) 87B token 后三个 benchmark 的通过率柱状图。*

| 模型 | 新增参数 | 验证损失 | held-out | DeepSWE | AutomationBench | 内部 |
|---|---|---|---|---|---|---|
| vanilla | 0 | 0.643 | 1.756 | 23.0% | 35.8% | 40.5% |
| upcycling | +271.0B（38.2%） | 0.573 | 1.702 | 45.1% | 44.8% | 47.2% |
| **expert-tied loop** | **+5.26B（0.74%）** | **0.571** | **1.699** | **44.0%** | **44.3%** | **49.7%** |
| model loop | 0 | 0.582 | 1.710 | 37.2% | 40.5% | 48.2% |
| layer loop | 0 | 0.587（67B） | 1.738（67B） | 22.7%（67B） | 38.0%（67B） | 43.0%（67B） |

（数字取自 Table E.1 与 Figure 5；通过率是 87B token 的 checkpoint。）

循环与 upcycling 的损失差是 0.002 与 0.003，通过率互有胜负（DeepSWE 差 1.1 点、AutomationBench 差 0.5 点、内部高 2.5 点）。作者把这一档写成「打平」，这个措辞是对的：我按 rollout 数算了一下二项抽样误差，DeepSWE 的 339 次 rollout 在 44% 附近的标准误约 2.7 个百分点，1.1 点的差距不到半个标准误；而且同一任务的多次 rollout 彼此相关，真实误差只会更大。**这一档的诚实结论是：在 SFT 这个设置里，绑定专家拿到的与不绑定几乎一样好，代价却小 51 倍。**

#### 三、正则化：训练更差、验证更好，而且随重复次数放大（Figure 6）

![Figure 6：循环在重复数据上的正则化效应](/img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_c07997a102bf85cb8126e7d71b05ce4c6b708f1804cfb4654b2445a62b72540b.png)

*图注：(a) 87B token 后循环相对 vanilla 的损失差，按源被训次数分成 seen/unseen 两组柱；(b) 验证增益随训练 token 与重复次数的变化；(c) held-out 损失，标注 27B 与 87B 两处的差距 0.043→0.057。*

87B 后循环的训练损失比 vanilla 高 0.014，验证损失低 0.072（11.2%），held-out 低 0.057（3.25%）。这个「训练更差、验证更好」不是均匀分布的：按源被训次数拆开，被训 1 遍的源增益只有 0.023→0.030，被训 8 遍的源增益从 0.036 涨到 0.105；在 Figure 6(a) 里，被训 8 遍的源上，循环在见过样本上的损失比 vanilla 高 0.029，在未见样本上低 0.089，一正一负差 0.118。

训练损失曲线在约 46B token 处交叉：在此之前批里还有很多新样本，循环的训练损失反而更低；之后重复样本占多数，它就翻到 vanilla 上面。附录 D 的对照把这件事说得更死——那次 SFT 一个样本都不重复，model loop 的训练损失自始至终低于 vanilla（终点低 0.025），DeepSWE 18.6% 对 5.1%，held-out 低 0.041。<span class="mark-strong">「循环拟合得更差」只在数据重复时才出现</span>，这本身就是它是正则项而不是缺陷的证据。

#### 四、把训练加重：upcycling 翻车，循环没有（Table E.2 / E.3）

700B 的 SFT 只训了 87B token，重复强度有限，循环与 upcycling 的损失差只有 0.002，不足以撑起「正则化」这个说法。真正把差距拉开的是 12 层模型被训 162B token 的两个设置。

| 设置（162B token） | 训练损失 | 重复源验证损失 | 其他源验证损失 | held-out |
|---|---|---|---|---|
| 继续预训练 · vanilla | 0.796 | 1.417 | 1.476 | 2.290 |
| 继续预训练 · upcycling | **0.680** | 1.437 | 1.440 | 2.145 |
| 继续预训练 · expert-tied | 0.772 | **1.357** | 1.437 | **2.114** |
| 从零 · vanilla | 0.883 | 1.456 | 1.580 | 2.407 |
| 从零 · 18 层独立权重 | **0.729** | 1.561 | 1.559 | 2.385 |
| 从零 · expert-tied | 0.851 | 1.419 | 1.548 | 2.316 |

继续预训练里，upcycling 的训练损失一路降到比循环低 0.092，验证损失却在第三遍读数之后抬头，终点 1.437，比 vanilla 还高 0.020；循环的终点是 1.357，比 vanilla 低 0.060。从零训练里，18 层独立权重模型拿到全场最低训练损失 0.729（循环 0.851），验证损失却是 1.561，比 vanilla 高 0.105。同深度、同算力、更低的训练损失、更差的验证损失——这条三角关系是全文最硬的一处证据。

读这张表要注意一个细节：从零训练的 18 层模型在 held-out 上是 2.385，比 vanilla 的 2.407 更好。它「过拟合」的地方具体是重复源那一列，不是所有分布外数据。作者的行文里写清了「on the sources of the repeated data」，读表时不能把这句话省掉。

作者还给了一个机制层面的旁证：upcycling 两遍专家的权重距离 $\lVert W_1 - W_2\rVert_F / \lVert W_2\rVert_F$，SFT 之后只差 5.2%（此时它的验证损失只比循环高 0.002），继续预训练之后差 79%（此时它的验证损失高 0.080）。从零训练的两个副本一开始就独立初始化，距离最大，过拟合也最重。三者同向，但这是相关性而不是操纵——距离是训练的结果，不是被设定的变量。

#### 五、token 效率：更少 token，更多通过（Figure 9）

![Figure 9：循环的 rollout 更短，在被两者都解出的任务上也是如此](/img/scaling-looped-language-models-regularization-and-efficiency-in-depth/img_fbc188d541bfc35711f4175fbd4a455fcc6174b03ce2e76b1ff259e1a6585e2a.png)

*图注：(a) 每次 rollout 生成的 token 相对 vanilla 的比例；(b) 每次 rollout 的模型请求数；(c) 只统计两者都解出的任务时的 token 数。*

| 指标 | vanilla | expert-tied | 变化 |
|---|---|---|---|
| DeepSWE token / rollout | 122K | 83K | −32.0% |
| AutomationBench token / rollout | 8.8K | 7.8K | −11.4% |
| 内部 benchmark token / rollout | 77K | 49K | −36.4% |
| DeepSWE 请求数 / rollout | 185 | 123 | −33.5% |
| 内部 benchmark 请求数 / rollout | 103 | 66 | −35.9% |
| 两者都解出的任务 · DeepSWE | 104K | 70K | −32.7% |
| 两者都解出的任务 · 内部 | 54K | 34K | −37.0% |

最容易被忽略的是 (c)：只统计两边都解出的任务，token 仍然少三成。这把「省 token 是因为解得更少、提前放弃」这个替代解释堵掉了——同一批任务、同一批成功样本，循环就是写得更短。

一个反例值得记：AutomationBench 的请求数只降了 3.2%（18.5→17.9），而 token 降了 11.4%。原因是这个 benchmark 有 50 步上限，长尾被截断，请求数的节省体现不出来。这说明 token 效率的机制更接近「每一步更准」而不是「步数更少」，在步数被外部截断时省 token 的收益还在、省步数的收益就没了。

### 消融与公平性

**做得好的地方。** 同 batch、同样本顺序、同超参、同 token 预算，这是 LLM 训练研究里少见的对齐程度；三种循环与 upcycling 的算力严格相同（都是 69 层执行），使得「共享 vs 不共享」是唯一变化的因素；12 层实验里继续预训练同时训了 vanilla、三种循环和 upcycling，五个模型同数据同顺序。

**没对齐或没交代的地方。** layer loop 提前停在 67B，与其余模型的 87B 不可直接比，作者在 Figure 3 里标了 67B 终点，但表格里的通过率仍然混着两个预算；18 层对照不是循环，而是「18 层独立权重」，它同时改变了「两遍」与「共享」两件事，不能单独归因；从零训练没有跑 expert-tied 之外的 upcycling，因此在从零设置下「绑定 vs 不绑定」只有 18 层这一个代理。所有配置都只跑了一次，没有种子间方差，0.002 与 0.003 这种量级的损失差在单次运行里说明不了任何事——作者把它们写成「打平」，我认为这是对的。

**统计口径。** 论文只报通过率，没有报置信区间。按 rollout 数粗算（且忽略同任务相关），循环与 vanilla 的差距在三个 benchmark 上分别是 5.9、3.0、3.2 个标准误，站得住；循环与 model loop 的 6.8 点（DeepSWE）只有 1.8 个标准误，属于边缘；循环与 upcycling 的差距都在 1 个标准误以内。这个排序正好对应作者自己的措辞：对 vanilla 说「ahead」，对 upcycling 说「matches」。

### 训练细节

论文给了完整的 SFT 超参（batch、步数、学习率与调度、优化器分工、weight decay、裁剪），12 层实验给了两个学习率峰值（继续预训练 1.5e-3，是原预训练的 0.56 倍；从零 2.66e-3）。没给的是：专家并行/流水线并行的切分方式、第二遍的通信开销拆解、FP8 服务的量化配置细节、单任务 rollout 的采样温度与 top-p。复现 700B 这一档基本不可能（底座未公开），复现 12 层这一档需要同一族模型的预训练 checkpoint，也没有公开。

---

## 5️⃣ 学术评价

**优点：**

1. **实验设计干净到可以当模板。** 同算力的 upcycling 是全文最关键的一个控制组：它把「多出来的算力」和「绑定权重」彻底分开，使得 0.74% 参数换来 0.002 损失差这件事可以被明确解读为「绑定在 SFT 阶段几乎是免费的」，而不是「循环更好」。
2. **敢报对自己不利的数字。** 训练损失更高、layer loop 只跑到 67B、SFT 阶段 upcycling 的损失只差 0.002、从零训练时 model loop 反而赢 expert-tied 0.016——这些数字都在正文里，没有被藏进附录。
3. **把「为什么是专家」讲成了结构论证而不是调参故事。** 专家占这 22 层参数的 98%，所以绑专家既是最强的约束，又是最便宜的约束；这个理由经得起算。
4. **12 层实验补上了 700B 实验补不了的时间尺度。** 87B token 的 SFT 里正则化效应只有 0.002 的损失差，162B token 的继续预训练把它放大到 0.080，这是同一机制在不同训练量下的两个截面。

**局限：**

1. **「循环 vs vanilla」不是同算力对比，作者没有把这一点说透。** 87B token 预算下循环多花 47% 算力，0.072 的验证损失差里有多少来自这 47%、有多少来自绑定，只能从 upcycling 那一列间接推：upcycling 同算力拿到 0.573，与循环几乎相同。<span class="mark-strong">循环相对 vanilla 的损失优势主要是「多算」买来的</span>，绑定买到的是参数效率与重训练下的鲁棒性，不是 SFT 阶段的损失。这个区分在 abstract 里被「parameter-efficient / self-regularizing」两个词盖住了。
2. **正则化的机制证据是相关性。** 权重距离（5.2% → 79%）与过拟合程度同向，但距离是训练的产物；没有做「把绑定强度调成中间值、看验证损失怎么动」的实验。Bae et al. (2025) 的 per-pass LoRA 恰好提供了这个旋钮，本文没有用。
3. **expert-tied 相对 model loop 的增益可能是容量而不是绑定结构。** 它多 5.26B 非专家参数，验证损失低 0.011；没有「model loop + 把 5.26B 花在别处（加宽、加专家数）」的对照，就分不清是「per-pass 分化有用」还是「多 0.74% 参数有用」。
4. **只测 agentic 能力，没有测通用能力的保持。** 87B token 的 agentic SFT 很可能带来通用 benchmark 的退化，循环是否更抗退化、是否更不容易灾难性遗忘，一个字都没提。这恰恰是「正则化」这个说法最该验证的地方。
5. **没有种子、没有方差、没有置信区间。** 所有结论都建立在单次运行上；0.002 量级的比较在 LLM 训练里通常落在噪声内。作者的措辞很克制，但读者容易把表格当成精确测量。
6. **token 效率用的是自建 harness。** 两个公开 benchmark 都用作者自己的 agent scaffold，跨论文比较不成立；请求数在 AutomationBench 上只降 3.2%，说明这项收益对 scaffold 的步数上限敏感，换一个 harness 数值会变。

> [!ed-warning] 我认为最该补的一个实验
> 在同 FLOPs 下把 vanilla 多训 47%（128B token），再比一次验证损失与通过率。如果循环仍然赢，那「深度当正则化」是真命题；如果打平，那这篇论文的真正贡献就只是「用 0.74% 参数买到了 38% 参数的效果」——这依然有价值，但和 abstract 的叙事不是一回事。

---

## 6️⃣ 局限与可扩展方向

1. **同 FLOPs 对照缺失。** 假设：循环相对 vanilla 的优势主要来自算力而非绑定。改动：vanilla 训到 128B token（87B × 1.47）对齐算力。看验证损失、held-out 与三个通过率。若循环仍领先 0.03 以上，假设被推翻，绑定本身有独立价值。
2. **绑定强度没有中间档。** 假设：验证损失随「两遍权重距离」单调变化，存在最优点。改动：在 expert-tied 上给每遍加一层 rank-r LoRA（Bae et al. 2025 的做法），扫 r = 0, 4, 16, 64。看重复源验证损失与 8× 源上的 seen/unseen 损失差。若 r=0（完全绑定）就是最优点，说明约束越硬越好；若中间 r 更好，说明本文选的这一档只是碰巧合适。
3. **只在一个 700B checkpoint 上验证。** 假设：结论对规模稳健。改动：在 12B / 70B / 700B 三个底座上重复 expert-tied 与 upcycling 的对比。看「绑定收益 / 参数增量」随规模的变化。若收益随规模单调增，说明大模型更该绑；若在中间规模出现反转，本文的外推就要打折。
4. **通用能力未测。** 假设：循环在 agentic SFT 中更抗灾难性遗忘。改动：在 SFT 前后各跑一组通用 benchmark（MMLU、GSM8K、长文阅读理解），对比退化幅度。若循环退化更小，正则化的说法就有了第二个独立证据；若退化相同，这个机制只作用于训练分布内的重复样本。
5. **KV 与显存账没算。** 假设：第二遍自算 K/V 使 self-decoder 的 KV 显存翻倍，长上下文服务成本上升。改动：在 512K 上下文下测首 token 延迟、吞吐与显存峰值（vanilla / 循环 / upcycling 三者）。若循环的显存接近 vanilla（因为 cross-decoder 只读第二遍），那它的部署成本比想象低；若接近 upcycling，token 效率省下的钱会被显存吃回去。

---

## 7️⃣ 最后总结

这篇论文做的事情可以说得很朴素：在一个 700B 的 MoE 上，把中间 22 层跑两遍，两遍只共享专家，然后老老实实和「共享全部」「什么都不共享」「不跑第二遍」三个对手比了三个训练设置。结论有三层，可信度并不一样。**参数效率那一层最硬**——0.74% 对 38%，损失打平，通过率打平，这个结论不依赖任何机制解释。**token 效率那一层也比较硬**——在被两者都解出的任务上仍然少三成 token，替代解释被堵掉了。**正则化那一层最有意思但最不稳**：SFT 阶段只有 0.002 的损失差，真正撑起它的是 12 层模型 162B token 的两个重训练设置，而机制解释（绑定 → 权重距离 → 抗记忆）目前只有相关性。

如果只记一件事：<span class="mark-strong">共享什么比加多少更决定结果</span>；而绑定的真正回报不在训练初期，在你把同一批数据反复训到模型开始背的时候。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 700B MoE 上把 self-decoder 的 22 层块跑两遍、只绑专家，参数 +0.74%，验证损失 0.571 低于加 38% 参数的 upcycling（0.573），三个 agentic benchmark 打平。
> 2. 深度的作用更像正则项：重复数据上训练损失比 vanilla 高 0.014，验证损失低 11%；12 层模型训 162B token 时，同算力不绑定的 upcycling 验证损失反超 vanilla 0.020，循环低 0.060。
> 3. 循环的 rollout 更短：通过率高 8.5–20.9 点，每次 rollout 少生成 11–36% token；在被两者都解出的任务上仍少 33–37%，省 token 不是靠少做题。
