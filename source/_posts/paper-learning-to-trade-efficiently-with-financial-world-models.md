---
title: 'Paper精读｜Learning to Trade Efficiently with Financial World Models'
date: '2026-12-26T13:47:40+08:00'
updated: '2026-12-26T13:47:40+08:00'
tags:
- Paper精读
- 强化学习
- 世界模型
categories:
- 强化学习与后训练
- Paper
banner_img: /img/learning-to-trade-efficiently-with-financial-world-models/img_0b0a118d827694f3b603aae2e19994a84c9815506bba5fdd08f857ac0c887c58.png
banner_img_height: 30
paper_reading: true
excerpt: 论文把「先学世界、再学行动」做成算账问题：固定算力下推导预测与策略阶段的算力切分，LeJEPA-WM 在 2015–2024 十年扣成本滚动回测里以 3.8×10¹⁷ FLOPs 拿到 8.55 净 Sharpe，高于直接监督的 7.43 与收益预测基线的 6.81，后两者花了 1.2–1.4×10¹⁸ FLOPs。
math: true
---

# Paper精读｜Learning to Trade Efficiently with Financial World Models

> [!abstract] 一句话结论
> 论文把「先学世界、再学行动」做成一个可以算账的问题：在固定算力下，用局部梯度估计误差推出预测学习与策略学习的最优算力切分，证明<span class="mark-strong">哪怕策略头的梯度信噪比不高于直接监督，把大多数算力放在预测阶段、把决策留给一个轻量头，也能更省算力</span>。LeJEPA-WM 在 2015–2024 十年、扣交易成本的滚动回测里，以 <span class="mark-number">3.8×10¹⁷</span> FLOPs 拿到 <span class="mark-number">8.55</span> 净 Sharpe（liquid 股、十年均值、三个种子），高于直接监督的 7.43 与收益预测基线的 6.81——后两者花了 1.2–1.4×10¹⁸ FLOPs。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Learning to Trade Efficiently with Financial World Models
> - **arXiv**：2612.41421v1（2026-12-24）
> - **链接**：[https://arxiv.org/abs/2612.41421](https://arxiv.org/abs/2612.41421)
> - **作者**：Humzah Merchant, Bradford Levy, Randall Balestriero
> - **机构**：Brown University / University of Chicago
> - **日期**：2026-12-24
> - **阅读范围**：正文 §1–§7 + 附录 A–C 全文（含 Table 1–8、Figure 1–15）

---

## 1️⃣ 论文想解决什么问题

这一节要回答：在下游目标已知、监督信号充足、交易又被假设不影响市场的环境里，为什么还要先学一个世界模型。答案不在「能不能直接学」，而在「固定算力下哪条路径更省」。

在量化金融里，世界模型的常见卖点全都不成立：目标是 Sharpe，事先就知道；标签是已实现的收益，随手就有；而且买卖被假设不改变市场，$p(Y\mid X,w)=p(Y\mid X)$，所以不需要预测自己动作的后果（§1、§3）。剩下的问题很硬：市场处在极低的信噪比里，大部分收益变化本身就是噪声（Fama 1970；Welch & Goyal 2008）。直接监督要在同一份噪声上同时学两件事——预测结构与决策规则；有限算力被摊在「把梯度估准」与「多走几步」之间。

本文的出发点是：<span class="mark-entity">LeJEPA-WM</span> 把政策拆成两段——先学市场如何演化，再在一个冻结的预测上学习怎么下单。为了让这笔账具体，可以把设置放到一个交易日的尺度：以 2019 年 3 月某只满足流动性门槛的 NYSE 普通股（比如 Table 8 里 World Model 贡献最大的 <span class="mark-entity">JELD</span>）为例，每天 26 个 15 分钟窗口；前 3 个窗口只读作上下文，最后 1 个不下单，剩下 22 个是决策窗口。在第 4 个窗口，模型要输出一个带方向的仓位 $w_i$，10 秒后成交、15 分钟后平仓，按 EFQ 倍的 quoted spread 付成本（§4–§5）。直接监督要直接对这一天 22 个窗口的净 Sharpe 反传；可每个窗口的利润几乎都是噪声，这就是 §3 里 SNR 定义要处理的对象。

已有的两条修补走的是另外的方向。决策导向学习（decision-focused learning）把预测模型直接接到下游损失上（Donti et al. 2019；Elmachtoub & Grigas 2020），或在模型设定正确时论证分开估计与优化的统计优势（Elmachtoub et al. 2025）；world model 线（Dreamer、MuZero、DINO-WM、V-JEPA 2）则用学到的动力学做规划或想象（Hafner et al. 2020；Schrittwieser et al. 2020；Zhou et al. 2025；Assran et al. 2025）。两者都没有回答本文的计算问题：即使目标已知、不需要规划，把算力按阶段分，能不能比端到端直接优化更省？

| 路线 | 核心改动 | 与本文的差别 |
|---|---|---|
| 决策导向学习（Donti 2019；Elmachtoub & Grigas 2020） | 把决策损失的梯度接进预测模型 | 本文不改 loss，改的是「两段学习怎么分算力」 |
| Dreamer / MuZero | 学动力学 → 在潜空间里规划或想象 | 本文不做规划、不预测动作后果（动作不改变市场） |
| DINO-WM / V-JEPA 2 | 在冻结预训练表征上学动力学，强调跨任务复用 | 本文在下游目标已知、监督充足的条件下仍分离两阶段，且世界模型只产出预测表示 |
| 收益预测基线（Frozen Return） | 同架构、同冻结 encoder，把预测目标换成未来收益 | 本文的对照臂：预测目标从收益换成下一窗口的嵌入 |
| 直接监督（Supervised） | 同 encoder、同 transformer、同 Sharpe 目标，端到端训练 | 本文的对照臂：全部算力都花在任务损失上 |

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **把「先预测后决策」算成一笔梯度估计的账，不需要假设策略头更聪明。** 设两段学习各自的每步梯度信噪比 $S_f, S_h$、每次评估的 FLOP 成本 $c_f, c_h$，最优切分 $\alpha^*$ 由 Eq 4 给出；当 $S_h=S_s$（策略头并不比直接监督更干净）时，Eq 5 变成 $\big(\sqrt{c_f S_s/(c_s S_f)}+\sqrt{c_h/c_s}\big)^2$。只要预测监督的信息量大（$S_f\gg S_s$）且策略头便宜（$c_h\ll c_s$），这个比值就能小于 1。作者的一句话很关键：<span class="mark-strong">分解改变的是把算力花在哪里，并不把监督本身变干净</span>。§3 末尾自己承认这只是局部估计误差的准则，不是 Sharpe 的界。
> 2. **预测「未来表征」比预测「未来收益」更能转化为策略。** 世界模型从不碰收益标签，学的是冻结 LeJEPA encoder 的下一窗口嵌入（MSE，只在 64 个白化主成分上算）；它的预测支持的头拿到十年净 Sharpe 8.55，高于同架构专门预测收益的 Frozen Return 6.81。Table 2 再把两者拼接，升到 9.61（liquid，十年均值）：两种预测目标抓到的信息并不重合。
> 3. **「三阶段、逐段冻结」的价值，靠拿掉中段来证明。** 拿掉 dynamics model、把 encoder 的嵌入直接喂给同样的策略头，最好的历史汇总变体在约 $4.2\times10^{17}$ FLOPs 下只有 3.22 净 Sharpe（Table 3），远低于 8.55；而 encoder 单独的最新嵌入只有 0.56。作者还发现，把 encoder 与预测目标联合训练，会把价格变化的信息丢掉、留下 spread 与 volatility 这类好预测的特征（§4、§6）。<span class="mark-strong">收益来自「按时序预测下一窗口的表征」这一步，不是把编码器堆大</span>。

![Figure 1：LeJEPA-WM 的三阶段架构](/img/learning-to-trade-efficiently-with-financial-world-models/img_0b0a118d827694f3b603aae2e19994a84c9815506bba5fdd08f857ac0c887c58.png)

*图注：LeJEPA-WM for Finance。左上 Stage 1：同一 15 分钟窗口做两次随机时间扭曲，共享编码器 $E$ 输出 $z_a,z_b$，损失为 $\lVert z_a-z_b\rVert^2+\lambda\,\mathrm{SIGReg}(z)$。右上 Stage 2：$E$ 冻结，日内与过去两个交易日的窗口嵌入序列喂给 causal Transformer（下三角为因果 mask），预测下一窗口 $\hat z_{k+1}$，MSE 只算在 64 个白化主成分上。下方 Stage 3：policy head 把预测嵌入变成买/持/卖的矩阵，按 15 分钟净利润的 $-\mu/\sigma$ 反传；红色虚线注明只更新 policy head；One Step = One Batch of Whole Days。*

| 主张 | 证据 | 支持到哪一步（未验证什么） |
|---|---|---|
| 固定算力下，分离两段可更省算力 | Eq 4–6 的局部推导 + Table 1 理论行 | 只针对局部梯度估计误差；不保证策略误差、收敛时间或样本外 Sharpe（§3 末自述） |
| 预测下一窗口表征，比直接学动作更省算力 | 8.55 vs 7.43 / 6.81；3.8e17 vs 1.4e18 / 1.2e18 FLOPs（Table 2/3） | 十年滚动回测、liquid 股、三次种子；基线在其最大预算仍陡峭上升（§6） |
| 收益来自预测「表征」而非「收益」 | Table 2 拼接两者 → 9.61；Table 3 无 dynamics → 3.22 | 消融臂的数据量与 copies 不匹配；只测了两种预测目标 |
| 十年回测的相对优势 | Figure 2、4、5；Table 4 | 作者承认高绝对 Sharpe 可能来自 technological look-ahead bias，无法与市场更有效区分 |

> [!ed-quote] 我认为全文最经得起推敲的判断
> 「分解改变的是在哪儿花算力，不一定把监督的噪声变小。」这句话划定了论文的贡献边界：世界模型不是更干净的标签来源，而是一个把大模型的算力预算挪去学信息量更高的任务、把噪声大的任务损失限制在小模型上的安排。它由 Eq 5 与 Table 1 两处可核对的东西支撑，而不是 abstract 里的口气。

---

## 3️⃣ 方法解读

这一节按组件拆；每个组件回答是什么、为什么需要、怎么做、代价。最后把 JELD 那个交易日从头走一遍。

### 组件 1：Stage 1 —— 冻结的市场表征编码器

**是什么。** 一个 ViT 风格的编码器 $E$，用 <span class="mark-entity">LeJEPA</span>（Balestriero & LeCun 2025）在每只股票 15 分钟窗口的 quotes+trades 视图上做自监督预训练（数据为 1 Hz 的 top-of-book 与 candlestick）。一个窗口切成 token，平均每个 token 至少聚合 2 秒；唯一的增强是随机时间扭曲（time warping）；每个 view 独立归一化，防止模型利用绝对价格水平走捷径。

**为什么需要。** 后面要学的「市场如何演化」需要有一个稳定的状态空间，而交易头只需要在这个表示上做小决定。反事实（§4、§6）：作者试过把 $E$ 与预测目标联合训练，结果是编码器偏向 spread 与 volatility 这类持续、好预测的特征，牺牲了价格变化的信息；所以他们把 $E$ 冻结。冻结还顺带把 $E$ 约 $10^{17}$ FLOPs 的训练成本变成所有方法共享、不计入后续比较的公共开销。

**怎么做。** 取同一窗口的两次随机时间扭曲 $z_a,z_b$，共享编码器输出两个表示；Figure 1 给出的目标是 $\lVert z_a-z_b\rVert^2+\lambda\,\mathrm{SIGReg}(z)$（LeJEPA 的正则项，防表示塌缩）。训练结束后冻结，对所有窗口只做一次前向就得到 $z_k$。

**代价。** 表示固定后不能针对交易目标微调；视图级归一化把 quoted spread、trailing volatility 这类绝对水平抹掉了，所以策略头必须显式接回这些输入 $a_i$。编码器的维度、层数、token 数与学习率，正文和附录都没有报告。

### 组件 2：Stage 2 —— 世界模型（causal Transformer）

**是什么。** 一个 <span class="mark-entity">causal Transformer</span>，在每只股票的嵌入序列上学「下一窗口的嵌入」：输入是今天已走的窗口加前面两个交易日的 $z$ 序列，输出对下一窗口的预测 $\hat z_{k+1}$；损失是 MSE，但只在前 64 个白化（whitened）主成分上算（§4）。

**为什么需要。** 编码器只给每个窗口一个静态表示，不会把「接下来会发生什么」推出来；直接监督要在同一个网络里同时学时序与决策。反事实最干净：Table 3 把同一策略头直接接到编码器的嵌入上，最新一个嵌入只有 0.56，汇总历史最好的变体在 4.2e17 FLOPs 下只有 3.22，而世界模型 3.8e17 FLOPs 下是 8.55——<span class="mark-strong">把预测器学出来这一步是收益来源，编码器本身不够</span>。

**怎么做。** 序列按交易日切分（每天 26 个 15 分钟窗口）：昨天的整日窗口与今天的已走窗口组成上下文；因果注意力用下三角 mask 阻止看未来；在每个位置 $k$ 用 $\hat z_{k+1}$ 拟合真值 $z_{k+1}$ 的 MSE，目标取该嵌入的前 64 个白化主成分——相当于对目标做了一层降噪投影。预测器不 action-conditioned：交易被假设只付成本、不改变市场（$p(Y\mid X,w)=p(Y\mid X)$）。训练数据是 10 份 time-shifted copies：每份把每天的 15 分钟窗口整体随机平移 1–899 秒，按天抽一次、跨股票共享（§4）。

**代价。** MSE 目标不保证保留下游决策需要的全部信息（§3 原文：「Latent prediction with MSE does not guarantee such sufficiency」）；预测目标被压到 64 维，这是设计选择，论文没有报告嵌入原始维度与 64 维的敏感性。预测器的规模、层数和训练时长也没有报告。

### 组件 3：策略头与交易目标（Stage 3）

**是什么。** 两层隐藏层的 MLP；输入是预测表示 $\hat z_i$ 与额外输入 $a_i$（该股票的 quoted spread、trailing volatility、一天中的时间、当前成本水平），输出三个标量 $(u_i,v_i,s_i)$，经式 7 变成仓位 $w_i$。$\tilde\sigma_i$ 是 trailing volatility 相对其中位数的比值，$\sigma_\beta$ 是 $\beta^\top\hat z$ 的标准差，$\kappa$ 是固定尺度。$\beta$ 用「收益对 $\hat z$ 的 ridge 回归」初始化，MLP 的最后一层初始化为 0——所以训练一开始的策略就是「收益预测除以波动」，然后 $\beta$ 与 MLP 联合训练。

**为什么需要。** 用 ridge 初始化让策略头从样本内有效的收益预测出发，而不是随机；$u_i$ 调制线性预测的强度，$v_i$ 加一个零均值扰动，$s_i$ 通过 $e^{s_i}$ 控制下注大小；$a_i$ 补回归一化洗掉的量。若没有这几件，头就必须同时猜尺度、方向与置信度，训练初期很容易在成本 ramp 之前就崩。

**怎么做。** 一个 step 抽 128 个完整交易日，一个 batch 的窗口数 $T\approx128\times22=2,816$。损失是负批量 Sharpe（Eq 16）：$\mathcal L=-\hat\mu/\hat\sigma$，其中净利润按 Eq 15 计算；成本在训练早期从 0 线性升到全额：policy head 前 10%、supervised 前 50%（两者覆盖约 25,000 个交易日）。每个 step 读 10 份 time-shifted copies（与预测器训练时同一批）。

**代价。** 批量 Sharpe 不可分离，梯度是「每窗口共享一个权重」的加权和（Eq 17）：该窗口已经高于 batch 平均时权重变小，高于均值 $\hat\sigma/\hat\mu$ 个标准差以上会变负。所以 batch 大小既改变每步 SNR，又改变被优化的目标本身；小 batch 还会系统性高估 Sharpe（Figure 6）。策略头上限也由冻结预测封顶，无法回头改表征。

### 组件 4：两个基线（公平性设计）

**Frozen Return。** 同 encoder、同 causal Transformer，但预测目标换成未来收益：learning-to-rank 的 softplus loss，对同一 day-window 里的所有股票对做排序（同 Merchant et al. 2026 的 supervised baseline 设置）；之后同样冻结，接同形式的 policy head。它保留两段式流程、只换「预测什么」，用来分离 latent prediction 与 return prediction 的差别。

**Supervised (Sharpe)。** 同 encoder、同 Transformer，从随机初始化直接按 Sharpe 目标端到端训练；Transformer 的输出直接填进式 7 的 $\hat z_i$ 位置（没有回归目标，线性分数随机初始化）。一个 step 用 16 个交易日，读 38 份 time-shifted copies、各一次。

**公平性的边界。** 三者共享 encoder、transformer 架构与交易目标，区别只在 predictor 被什么目标训练、以及预算怎么花。但训练日程并不逐项匹配：policy head 的 step 是 128 天、supervised 是 16 天；copies 是 10 对 38；成本 ramp 是 10% 对 50%；超参在 2014 上各自选定后固定（§5）。同一架构与同一目标是真的，「同预算下的单变量」不是完全干净的。

### 组件之间怎么连（走一遍 JELD 的那个交易日）

1. **窗口进编码器。** 2019 年 3 月某天交易时段被切成 26 个 15 分钟窗口。每个窗口的 1 Hz quotes/trades 先切成 token（平均每 token ≥ 2 秒），过冻结的 LeJEPA 编码器 $E$ → 一个嵌入 $z_k$。前 3 个窗口只作上下文。
2. **序列进世界模型。** 昨天的整日窗口加今天已走的窗口合成一条 $z$ 序列，送进 causal Transformer；在第 4 个窗口时，模型给出对第 5 个窗口的预测 $\hat z_{5}$（更一般地，对每个决策窗口 i 给 $\hat z_i$）。
3. **决策。** 第 4 个窗口开始 10 秒后按 $w_i$ 入场，15 分钟后平仓。$w_i$ 由 policy head 用 $\hat z_i$ 与 $a_i$ 算出的 $(u_i,v_i,s_i)$ 经式 7 得到；第 25 个窗口之后的最后一个窗口不下单。一天 22 次决策，252 个交易日组成 5,544 个窗口——batch 里 128 天 × 22 = 2,816 个窗口。
4. **反传。** 把这一 batch 的窗口净利润 $P_{d,t}$ 代入 Eq 16 得到 $-\hat\mu/\hat\sigma$，梯度只更新 policy head 的 $\beta$ 与 MLP；编码器与 Transformer 冻结。
5. **三条路的差别。** Frozen Return 在步骤 2 把「下一窗口嵌入」换成「下一窗口收益的排序」；Supervised 跳过步骤 2 的预测预训练，从随机初始化起，直接用步骤 4 的目标把 Transformer 与头一起训（16 天/step、38 copies）。

---

## 关键公式与推导

这篇的「定理」是一组闭式分配公式，证明在 Appendix A.1–A.2，正文只给结论。下面的推导把几步补出来，因为 Eq 5 的含义（为什么 $S_h\le S_s$ 仍可能有优势）全在代数里。

**1. 梯度估计的信噪比（Eq 1–2）**

$$G=\nabla_\vartheta\mathcal L(\vartheta;B,\xi),\qquad g=\mathbb E_{B,\xi}[G],\qquad \Sigma=\mathrm{Cov}_{B,\xi}(G),\qquad \mathrm{SNR}=\frac{\lVert g\rVert^2}{\mathrm{tr}(\Sigma)}$$

$\vartheta$ 是可训练参数，$B$ 是采样的 batch，$\xi$ 是其它随机性；$g$ 是条件在训练数据与 checkpoint 上的整批梯度均值。用整批梯度（而不是逐样本平均）是因为 Sharpe 这样的目标不可分离——它的梯度不是单笔梯度的平均（Appendix B 把这一点写开）。

> 人话：分母是噪声的总功率，分子是信号的总功率；用一个数说清这批梯度有多准。

$$V\equiv\frac{\mathbb E\lVert\hat g_N-g\rVert^2}{\lVert g\rVert^2}=\frac{1}{N\,\mathrm{SNR}}$$

$N$ 是独立梯度评估次数，$\hat g_N=N^{-1}\sum_jG_j$ 的协方差是 $\Sigma/N$，取迹再除以 $\lVert g\rVert^2$ 得 $1/(N\,\mathrm{SNR})$（Appendix A.1：只要求批次独立，不要求 batch 内的交易独立）。

> 人话：评估 N 次，相对误差 = 1/(N × 信噪比)。一次评估花 c FLOPs、总预算 C 只能买 N=C/c 次，误差就是 c/(C·SNR)——噪声大的任务或昂贵的模型，这个误差就贵。

**2. 两阶段的误差与最优切分（Eq 3–4）**

$$V_{\mathrm{hier}}(\alpha)=V_f+V_h=\frac{1}{C}\left(\frac{c_f}{\alpha S_f}+\frac{c_h}{(1-\alpha)S_h}\right)$$

$V_f$、$V_h$ 是按 Eq 2 写出的两段误差：$\alpha$ 的算力给预测阶段、剩下 $(1-\alpha)$ 给策略头；$c_f,c_h$ 是一次梯度评估的 FLOP 成本，$S_f,S_h$ 是两段各自的梯度 SNR。直接监督的误差是 $V_s=c_s/(CS_s)$（$c_s,S_s$ 对应 $\theta,\phi$ 一起训）。

> 人话：两段的误差相加，算力从同一个 C 里分；问题只是 $\alpha$ 给多少。

记 $A=c_f/S_f$、$D=c_h/S_h$。求导 $-\frac{A}{\alpha^2}+\frac{D}{(1-\alpha)^2}=0$ 得 $\sqrt A/\alpha=\sqrt D/(1-\alpha)$，于是

$$\alpha^*=\frac{1}{1+\sqrt{\frac{c_h}{c_f}\frac{S_f}{S_h}}},\qquad V_{\mathrm{hier}}(\alpha^*)=\frac{(\sqrt A+\sqrt D)^2}{C}$$

Appendix A.1 还验了二阶导数 $2A/\alpha^3+2D/(1-\alpha)^3>0$，所以它是唯一内部极小点。

> 人话：一个阶段越便宜（c 小）或信噪比越高（S 大），该阶段分到的算力份额就越大；最优点两段误差的残值和是 $(\sqrt A+\sqrt D)^2$。

**3. 什么时候比直接监督省（Eq 5–6）**

$$\frac{V_{\mathrm{hier}}(\alpha^*)}{V_s}=\left(\sqrt{\frac{c_f}{c_s}\frac{S_s}{S_f}}+\sqrt{\frac{c_h}{c_s}\frac{S_s}{S_h}}\right)^2$$

这是同一估计误差下两段路线所需算力的比值（也是达到同样误差的算力预算之比），小于 1 就更省。

> 人话：左边第一根号是「预测阶段每步更贵/更干净」的代价，第二根号是「策略头那一段」的代价；两根号之和小于 1，两段路线才占便宜。

当 $S_h=S_s$，右边变成 $\big(\sqrt{\frac{c_f}{c_s}\frac{S_s}{S_f}}+\sqrt{\frac{c_h}{c_s}}\big)^2$。用一组分析者构造的数看一眼（不是论文数据）：取 $S_f=100S_s$、$c_f=2c_s$、$S_h=S_s$、$c_h=0.01c_s$，比值 $=(0.1414+0.1)^2\approx0.058$，即达到同样误差只要 5.8% 的算力；把 $S_h$ 降到 $0.5S_s$，比值仍只有 0.08。第二组数字对应作者那句「即使 $S_h<S_s$，优势仍可能存在」（这组数是我为说明公式填的，不是 Table 1）。

> 人话：预测监督比决策监督干净 100 倍、策略头比整网便宜 100 倍时，就算策略头自己比直接监督噪声大一倍，总账仍然划算。

最优点的评估次数比为

$$\frac{N_h^*}{N_f^*}=\frac{1-\alpha^*}{\alpha^*}\frac{c_f}{c_h}=\sqrt{\frac{c_f}{c_h}\frac{S_f}{S_h}}$$

推导：$(1-\alpha^*)/\alpha^*=\sqrt{D/A}$，乘 $c_f/c_h$ 即得。这个式子解释了 Table 1 的「47 次 head 评估对 1 次 predictor 评估」：预算不是对半分，而是把大头 FLOPs 给预测阶段、同时做大量便宜的头 step。

> 人话：信噪比差 100 倍、头便宜约 900 倍时，就会看到「算力主要在预测、但头跑了更多步」这种表面矛盾的分配。

**4. 这个准则的边界**

- **固定统计量是简化。** 真实串行训练里 $S_h$ 依赖 $\hat\theta(\alpha C)$，$S_f$ 也随 $\alpha$ 变；Appendix A.2 给出带 $A'(\alpha),D'(\alpha)$ 的一阶条件（Eq 12），并说明它不保证凸、最优不能靠一对 checkpoint 得到；作者明确「We do not estimate these allocation-dependent functions here」。
- **固定 setup 成本 $F$。** 若把生成冻结预测等固定成本记在预测阶段，$V_{\mathrm{hier}}=\frac{A}{\alpha C-F}+\frac{D}{(1-\alpha)C}$，最小预测份额是 $F/C+(1-F/C)\alpha^*$，最小误差乘 $C/(C-F)$，Eq 6 不变（Appendix A.1）。
- **SNR 估计（Appendix A.3）。** 用 $K\ge2$ 个诊断 batch，$\hat V=\frac{1}{K-1}\sum_k\lVert G^{(k)}-\bar G\rVert^2$，$\hat S=\lVert\bar G\rVert^2-\hat V/K$，报告 $\hat S/\hat V$；它不是无偏估计，$\hat S\le0$ 也不代表总体 SNR 为负。
- **最重的一句在 §3 末尾。** 这只是一个局部的梯度估计准则，「not a bound on policy error, convergence time, or out-of-sample Sharpe」；而且「Repeated epochs provide additional gradient evaluations of the empirical objective, not additional independent market observations」——多跑几遍能把一个很吵的经验梯度估准，却不会凭空多出对市场的信息。所以它只能解释优化开销，不能替代统计学习的泛化论证。

**5. 交易目标怎么落到逐笔（Eq 15–17）**

$$\pi_i=w_i r_i-c\,(h_i^{\mathrm{in}}+h_i^{\mathrm{out}})\lvert w_i\rvert,\qquad P_{d,t}=\sum_{i\in(d,t)}\pi_i$$

$r_i$ 是第 $i$ 个决策的 hedged 收益（用市场 ETF 对冲），$h_i^{\mathrm{in}},h_i^{\mathrm{out}}$ 是进出时的半价差，$c$ 是成本系数。

> 人话：赚的是仓位乘对冲后的收益，付的是进出两边价差，按 |仓位| 收。

$$\mathcal L=-\frac{\hat\mu}{\hat\sigma},\qquad \hat\mu=\frac{1}{T}\sum_{(d,t)\in\mathcal B}P_{d,t},\qquad \hat\sigma^2=\frac{1}{T-1}\sum_{(d,t)\in\mathcal B}\bigl(P_{d,t}-\hat\mu\bigr)^2$$

> 人话：最大化 Sharpe 近似于最大化均值/标准差；T ≈ batch 的天数 × 22 个窗口，128 天时约 2,816。

$$\ell_i=-\omega_{d(i),t(i)}\,\pi_i,\qquad \omega_{d,t}=\frac{1}{T\hat\sigma}\left(1-\frac{T}{T-1}\frac{\hat\mu}{\hat\sigma}\cdot\frac{P_{d,t}-\hat\mu}{\hat\sigma}\right)$$

> 人话：L 虽然不能按笔相加，但可以写成「每笔利润乘一个按窗口共享的权重」；该窗口高于均值时权重变小、高于均值 $\hat\sigma/\hat\mu$ 个标准差后变负——这就是直接优化 Sharpe 时梯度噪声与 batch 大小会和目标本身纠缠的原因。

**6. 策略头的仓位公式（Eq 7）**

$$(u_i,v_i,s_i)=\mathrm{MLP}_\theta(\hat z_i,a_i),\qquad w_i=\kappa\,e^{s_i}\,\frac{(1+u_i)\,\beta^\top\hat z_i+\sigma_\beta\,v_i}{\tilde\sigma_i}$$

> 人话：$e^{s_i}$ 决定下多大注，$(1+u_i)$ 决定放大还是砍掉线性信号，$v_i$ 给一个零均值扰动，最后除以该股票相对历史的波动——所以仓位天然是按波动归一的。

---

## 4️⃣ 实验部分怎么读

### 实验设置

**数据与样本。** 用 <span class="mark-entity">Market-1T</span>（Merchant et al. 2026），含 1 Hz 的 top-of-book 与 candlestick。主宇宙是 NYSE / NYSE American / Nasdaq 的普通股，价格 5 美元以上；liquid 股定义为：过去 20 个交易日日均成交额 ≥ 1,000 万美元、至少 20% 的一分钟 bar 有成交、前收盘市值 ≥ 10 亿美元。每个模型在 full sample 上训练一次，liquid 结果只是把同一批仓位在 liquid 股的日子上评分；正文报 liquid，每图的全样本版在 Appendix C。

**切分与调参。** 测试年 2015–2024，每年用之前五个日历年训练。2014 是 validation fold：训练长度、学习率、batch size 在 2014 上用 3 个 seed 选定，此后固定；2014 也画在逐年图里，但不是独立测试年。

**交易与成本协议。** 每笔交易 15 分钟平仓，用市场 ETF 对冲；成本等于 <span class="mark-entity">EFQ</span> 乘该股当天 quoted spread 在进、出两侧的价差。EFQ 来自 WRDS Intraday Indicators（毫秒 TAQ 数据）：有效价差除以时间加权报价价差，衡量当天该股成交者实际支付的价差比例。每笔交易在窗口开始后第 10 秒入场（挡「挂单反弹」这类平凡策略）；EFQ 只用于计费，从不作模型输入。

**指标。** Net Sharpe：在每个 15 分钟窗口把跨股票净利润求和，取该年窗口利润的均值除标准差，再乘 √(252·22) 年化。% traded：测试年决策中有仓位的比例——仓位小于「最小仓位」置零后再算，阈值是该模型自己训练年份仓位规模的 RMS，2014 上定好后对所有模型/年份/样本一致。另有组合层面的 daily-return Sharpe 与六因子 alpha/beta（Table 4、6）。

**种子与随机性。** 3 个 seed；World Model 与 Frozen Return 的每个 seed 还有 3 个 policy head（C.1 取平均）。训练随机性以外的方差、置信区间没有报告。

### 核心结果

**Q1：十年均值（liquid 股），世界模型是否更省算力？**

| 指标（2015–2024 均值） | Supervised | Frozen Return | LeJEPA-WM | 差值（vs Sup） | 位置 |
|---|---|---|---|---|---|
| 训练算力（FLOPs） | 1.4e18 | 1.2e18 | 3.8e17 | −73% | Table 3 |
| 净 Sharpe | 7.43 | 6.81 | **8.55** | **+1.12** | Table 2 / 3 |
| % traded | 0.211 | 0.285 | **0.353** | +0.142 | Table 3 |
| 全样本净 Sharpe | 9.43 | 8.71 | **11.86** | +2.43 | Table 3 |
| 全样本 % traded | 0.190 | 0.270 | **0.336** | +0.146 | Table 3 |

表里的 % traded 是 0.35 这样的分数，即约 35% 的决策窗口持有仓位。

![Figure 2：净 Sharpe 与交易参与度随训练算力](/img/learning-to-trade-efficiently-with-financial-world-models/img_0ce9bf5c8fffecfcd7eb8a2618de379785918e00a3f7d7fa02aaff57091602c3.png)

*图注：liquid 股，横轴为训练 FLOPs（×10¹⁷，对数刻度），左图为 net Sharpe、右图为 % traded。World Model（红）在约 3.8×10¹⁷ FLOPs 处达到约 8.5；Frozen Return（绿）1.2×10¹⁸ 处约 6.8；Supervised（蓝）1.4×10¹⁸ 处约 7.4 且带误差带。*

**读法一：差值与算力在同一张表里。** 世界模型用 <span class="mark-number">3.8e17</span> FLOPs 拿到 <span class="mark-number">8.55</span>；Supervised 要到 1.4e18（3.7 倍）才是 7.43，Frozen Return 1.2e18 是 6.81。Figure 2 把这件事画成净 Sharpe 对训练 FLOPs 的曲线：World Model 的点在最左、最高；而 Supervised 的曲线在最大预算处仍在上扬（§6 也承认它没收敛）。

**读法二：多交易份额带来容量，但不是唯一指标。** World Model 的 % traded 是 0.353，比 Supervised 的 0.211 相对高约 67%；作者说交易更频繁代表容量与信号更多。Figure 5 里 2015 年初的 1 美元到 2024 年底：World Model 约 4.1×、Supervised 约 3.2×、Frozen Return 约 2.9×；同图四个指数是 QQQ 约 5.4×、VTI 约 3.5×、SPY 约 3.3×、IWM 约 2.3×（按图读数近似）。图注特意说明目标不是跑赢标普，而是不依赖市场的收益。

![Figure 4：逐年净 Sharpe 与交易参与度](/img/learning-to-trade-efficiently-with-financial-world-models/img_29ffc2161f0dc1f00c30690a2331e909f04a60d58dac97accdaa9dc2301ec93a.png)

*图注：2014–2024 的 net Sharpe（左，线性）与 % traded（右，含零的对数式轴）。三模型从 2014–2018 年约 10–16 掉到 2021 年后的个位数，2024 年 World Model 约 2.4、Frozen Return 约 2.0、Supervised 已经转负；2014 是 validation fold。*

**读法三：高 Sharpe 与逐年衰减。** 2014–2018 三个模型的净 Sharpe 约 10–16，2021 年掉到约 3–4，2024 年只剩 World Model 约 2.4、Frozen Return 约 2.0、Supervised 约 −1（Figure 4 读数，目测近似）。作者给两种解释：2014 选定的超参随市场演化变得不合适（Lo 2004）；以及 technological look-ahead bias——把 2020 年后的 ViT 用到 2015 年数据上，本身就有相对当时参与者的技术优势。2021 年的陡降紧跟 ViT 论文（Dosovitskiy et al. 2021），但不能把两种解释拆开；作者的说法是「世界模型在共同的事后评估协议下仍保留相对优势」。

![Figure 5：2015 年初投入 1 美元的增长](/img/learning-to-trade-efficiently-with-financial-world-models/img_0a6ec8a32632c17fa46e2d005a5e44fc1622cec3db79162e0d06d222da0894aa.png)

*图注：三条方法曲线（扣成本）与四条指数：World Model 约 4.1×、Supervised 约 3.2×、Frozen Return 约 2.9×；QQQ 约 5.4×、VTI 约 3.5×、SPY 约 3.3×、IWM 约 2.3×。图的纵轴是「当年最大毛敞口」定资本后的收益，水平取决于这个资本选择，Sharpe 不受其缩放影响。*

**读法四：组合视角的排序不一致。** Table 4 把每个方法的所有模型（3 个 seed；World Model 与 Frozen Return 每个 seed 再 3 个 head）拼成一个组合（同年最高毛敞口定资本、十年拼接）：World Model 年化 14.25%、波动 2.40%、daily Sharpe 5.93、六因子 alpha 12.59%/年（t=9.4）；Frozen Return 10.49% / 1.53% / 6.84 / 8.83（t=12.3）；Supervised 11.43% / 4.50% / 2.54 / 9.71（t=6.1）。按 per-year 15 分钟 Sharpe，World Model 的 8.55 最高；按十年 pooled 的 daily-return Sharpe，Frozen Return 的 6.84 反而超过 World Model 的 5.93。三个组合的市场 beta 都在零的一个标准误内，六因子 $R^2\le 1.2\%$；World Model 最差单日 −0.42%、最差单月 −0.46%，Supervised 最差单日 −7.86%、最差单月 −7.23%——收益分布的尾部差近 20 倍。

**读法五：SNR 曲线是 Eq 5 的实测输入。** Figure 3 画了每个 fold 的梯度信噪比：Start 阶段（各阶段开始时）预测学习（World Model 与 Frozen Return）在 $10^2$–$10^3$ 量级，直接监督在 1–20，两个 policy head 在 0.2–15；End 阶段（训练结束）World Model 仍有约 0.3–0.5，Frozen Return 波动大（0.15–4），直接监督约 0.1，两个 head 与监督同量级。这正对应 §3 的分配逻辑：<span class="mark-strong">预测的信噪比远高于监督，而策略头并不高于直接监督</span>。但 SNR 不随年份下降（Figure 3），交易表现却下降（Figure 4），作者用这一点反对「衰减只是梯度变吵」。

![Figure 3：预测学习与策略头的梯度信噪比](/img/learning-to-trade-efficiently-with-financial-world-models/img_532f18438d0addeff33259c8edd619148ae30a689472cb9bc90d7b795002727a.png)

*图注：左 Start、右 End 两个阶段，横轴为 test year、纵轴为对数刻度的 signal-to-noise；五条曲线为 World Model（红）、Frozen Return（绿）、Supervised（蓝）与两个策略头（虚线）。Start 时预测学习远高于监督，End 时优势收窄但仍存在；跨 fold 没有明显时间趋势。*

### 消融与公平性

**Table 2（把两种表征拼起来）**：单独 World Model 8.55、单独 Frozen Return 6.81，拼接后 9.61（liquid；全样本 11.86 / 8.71 → 12.66）；% traded 也升到 0.44。支持「两种预测目标抓到的信息不重合」，但它不是严格的机制归因：拼接后的 head 输入维度变了，论文没有报告单独与拼接两臂的 head 参数量/维度是否匹配，也没做随机维度对照。

**Table 3（拿掉 dynamics model）**：同一 policy head 直接读 encoder 的嵌入。最新嵌入单独：0.56（10 copies，1.1e17 FLOPs）/ 1.08（38 copies，4.2e17）；加上各种历史汇总后最好的是「所有更早嵌入的均值」（38 copies）3.22；「前两天同一时刻（及其后 15 分钟）的嵌入」反而是 −0.44（10 copies）/ 1.06（38 copies）——并非任意历史汇总都帮忙。主模型在同一张表是 8.55（3.8e17）。这组消融的 FLOPs 有列出来，但各臂的 copies 数（10 对 38）与训练数据量不同，且 head 训练日程与主模型不完全一致。

**Figure 7（batch 大小）**：固定总训练天数、只改每步包含的交易日数（4、16、64、256）。两个 policy head 都在 64 天/步左右到峰值（约 8.5 / 6.8），再大回落；Supervised 在最小的 4 天/步最好（约 7.7），到 256 天/步掉到 2.9，% traded 也同步崩溃。作者把它读作 §3 的「小 batch 梯度吵、大 batch 更新步数不够」——但固定的是总训练天数，两者本来就打包在同一实验里，这个曲线支持「存在内部最优」，不单独分离两种效应。

**Figure 6（小 batch 会高估 Sharpe）**：以训练年的全部窗口为总体，重复抽 mini-batch。一个交易日的 batch 会把总体 Sharpe 高估约 1.4 倍（无成本时）/1.7–1.9 倍（含成本时）；训练后偏差基本消失，但离散度随 batch 增大仍下降。读任何「小 batch 报出高 Sharpe」都要先过这一道。

**Figure 8（不重训的衰减）**：训练好的模型在随后年份直接用，Sharpe 会随年份衰减；Supervised 保持正 Sharpe 的时间更长（作者说可能因为它策略更挑剔）。这说明世界模型的优势在「每年重训」的标准协议下成立，部署成「训一次用多年」时排序可能变。

**公平性小结**：三条路共享 encoder、Transformer 架构与交易目标，这是很强的控制。没有对齐的是：训练预算（世界模型 3.8e17，基线 1.2–1.4e18）、copies（10 对 38）、batch（128 天 对 16 天）、成本 ramp（10% 对 50%）与 2014 上的超参选择；且 Table 2/3 的数字多数不带误差区间。基线在最大预算尚未收敛（§6；Frozen Return 的 end-of-stage SNR 在 11 个 fold 里 5 个 ≥1），所以「世界模型更省算力」只在有限算力、未收敛基线下成立，作者也这么写。

### 训练细节

- 训练长度、学习率与 batch 大小在 2014 上用 3 个 seed 选定后固定；具体数值未报告。policy head 每步 128 个完整交易日，Supervised 每步 16 天；分别读 10 与 38 份 time-shifted copies。
- 成本 ramp 线性从 0 到全额：policy head 前 10%、Supervised 前 50%；两者独立交叉验证，覆盖约 25,000 个训练日（因为 head 每步是 supervised 的 8 倍）。
- time-shifted copies：每份把每天 15 分钟窗口整体平移 1–899 秒，按天抽一次、跨股票共享。
- 种子：3 个 seed；World Model 与 Frozen Return 每 seed 3 个 policy head（C.1）。
- FLOPs 口径：不计共享 encoder 的训练（约 1e17 FLOPs），包含每条路线自己的训练、冻结 encoder 在 copies 上的前向、以及世界模型对训练年的预测计算。
- 未报告：参数量、层数/宽度、嵌入维度（只知 64 个白化主成分）、token 数、优化器、学习率数值、GPU 型号与时长、数据集构造细节（引用 Merchant et al. 2026）。

---

## 5️⃣ 学术评价

**优点：**

1. **把 world model 的动机换成可核对的算力账，并真的对上了表。** Eq 4–6 的代数很短，但 Table 1 把理论（$\alpha^*=0.95$、比值 0.29、47 次 head 评估/次 predictor 评估）与实证（0.98、0.27、20）并排放在同一张表，四条路径（World Model / Frozen Return × 理论/实证）共用同一格。论文声称的「理论分配与所用分配一致」因此是可检查的，这是我最看重的一处。
2. **三臂对照是架构级的单变量。** Supervised / Frozen Return / World Model 共享 encoder、Transformer、交易目标，差别只在 predictor 被什么目标训练、哪一段被冻结；Table 3 再补上「无 dynamics」的 remove 对照（3.22 vs 8.55），Table 2 的 concat（9.61）说明两种预测目标不重合。这比常见的「我们的世界模型更好」多出两层证据。
3. **成本与回测协议细到可以复核。** EFQ 由 WRDS 日内指标估计（有效价差/报价价差）、进出两次计费、入场放第 10 秒、最小仓位阈值用训练年 RMS、年化 √(252·22)；组合分析给了六因子 alpha 与 Newey–West t、最差日/月、集中度。表格把全样本版也放出来，且每张图都有两种样本口径。
4. **把负结果和替代解释摊在桌面上。** 2021 年后 Sharpe 普遍下滑，作者自己提出 technological look-ahead bias 并承认不能与「市场更有效」区分；Table 3 里「同时间历史」变体给出负 Sharpe；§6 承认有限算力结论、设计空间与联合训练会毁掉价格变化信息。这些不是跑完实验顺手补的脚注，而是论文立论的一部分。

**局限：**

1. **「胜出」只在有限算力下成立，基线还没收敛。** §6 自认 Supervised 在最大预算处仍陡峭上升，Frozen Return 的 end-of-stage SNR 在 11 个 fold 里 5 个 ≥1（Table 1 题注）；World Model 自己也只有 3.8e17 的预算。按曲线外推，基线的渐近值未知——「省算力」也可能只是「先到平台」。这是全文最重要的一条边界。
2. **理论是局部的梯度噪声账，不是策略误差的界。** §3 末尾自己写了 not a bound on policy error, convergence time, or out-of-sample Sharpe；多 epoch 重复的是经验目标而不是独立市场观测——把梯度估得更准不等于对市场知道更多。把 SNR 当成「学得更好」的充分统计量是一个跳跃；作者在 §7 也承认观察的信息价值不等于它的经济价值，这一「泛化机制」没有被他们的准则建立。
3. **关键数值大量缺失，复现困难。** 参数量、层数/宽度、嵌入维度、token 数、学习率、优化器、GPU 型号与时长都没报；Table 1 所需的每步 FLOPs $c_f,c_s$ 也没有单列。对一篇主打算力分配的论文，重算 α* = 0.95 只能从比值反推，读者不能从公开数据复核「理论行」。代码与数据构造也没有给出可下载链接（数据引 Merchant et al. 2026）。
4. **对照是多处不同步的复合对照。** 同 encoder、同架构，但 batch（128 天对 16 天）、copies（10 对 38）、成本 ramp（10% 对 50%）、2014 上的超参选择都不同；作者说在 2014 各自调好并固定，但 2014 与 2015–24 的分布偏移他们自己也在讨论。「同目标、同数据」是真的，「同预算下的单变量」不完全是。
5. **十年回测的绝对值太高，信任只能来自协议。** 2014–18 净 Sharpe 10–16、2015 年 1 美元变 4 美元，对成本、入场时点与 look-ahead bias 极敏感；作者诚实提出两种解释，但没拆开。另一个没有讨论的是：金融回测只有一个十年区间，不是独立重复实验；3 seeds 只覆盖训练随机性，不覆盖时间段的抽样不确定性。
6. **两种 Sharpe 口径排序翻转。** 按 per-year 15 分钟 Sharpe：8.55（WM）> 7.43（Sup）> 6.81（FR）；按十年 pooled daily-return Sharpe（Table 4）：6.84（FR）> 5.93（WM）> 2.54（Sup）。论文把前者作主结果、后者作组合分析，但没有解释「15 分钟最高的模型为何在日度口径被 FR 反超」，也没报告后者的置信区间。
7. **容量与市场冲击不在模型里。** 交易被假设不影响价格，成本只有 quoted spread 的一部分（EFQ 是支付价差占比），不含冲击/延迟/借券费。35% 的决策窗口持仓，规模放大后的容量曲线缺位。
8. **只在一个数据集、一个市场、一个十年窗里验证。** 没有第二个市场、资产类别或分布外测试；外推只能靠作者那句「results suggest… may extend beyond」。

**分析者的待验证疑问：**

- 2014 固定超参是否对 2015–24 每一fold仍然合适？若每年重选，三条线的差距是否缩小？
- Table 2 的 9.61 是否只是「head 输入维度翻倍」？没有报告两臂 head 的参数量/维度是否匹配。
- Frozen Return 的 5/11 folds OOS SNR≥1 意味着它没训完；若给它更多算力，会不会反超？这直接决定「asymptotic unknown」往哪边落。
- 8.55 与 7.43 之间差 1.12、与 6.81 差 1.74，3 seeds 上的标准差与置信区间没报；Figure 2/4 的阴影带没有说明定义，差值的显著性只能目测。
- Figure 4 的衰减在 2021 年加速，作者拿「ViT 2020 年发布」作对照；这是可检验的假设还是事后叙事？没有代际回归/对照实验。

> [!ed-quote] 我的判断
> 这篇最硬的是 Table 1 的「理论分配 ↔ 实际分配」对表与 Table 3 的 remove 对照；最虚的是 2021 年后的解释与「世界模型在所有口径最强」的印象（Table 4 的 daily Sharpe 其实是 Frozen Return 6.84 对 World Model 5.93）。读的时候把这两半分开看，就不会被它 8.55 的数字带着跑。

> [!ed-warning] 读数字前先看这一点
> 8.55、7.43、6.81 都是 per-year 15 分钟窗口口径、3 个 seed 的十年均值，且基线都还没收敛；换到十年 pooled 的 daily-return 口径，Frozen Return 的 6.84 会超过 World Model 的 5.93。标语化的「世界模型最强」会在这一行失效。

---

## 6️⃣ 局限与可扩展方向

1. **假设：优势只在有限算力成立（基线未收敛）。** 改变变量：把三类模型的训练预算继续加到 3e18、1e19 FLOPs，并要求每折的终点 SNR < 1 才计入。看指标：同 test year 的净 Sharpe 差与 Figure 2 曲线斜率。若 Supervised 在更大预算追平或反超、两条曲线不再有分离，则「世界模型省算力」只是「先到平台」。
2. **假设：latent prediction 比 return prediction 更能保留下游信息。** 改变变量：在同 encoder/Transformer 下加入混合目标（MSE latent + ranking loss）与多种投影（白化/不白化，PCA 64/128）。看指标：同算力下净 Sharpe、% traded、Table 2 的 concat 增益是否还在。若混合目标或更高维都不改善、return 目标逼近 WM，则优势不是「表征预测」的专利。
3. **假设：dynamics model 是收益来源，而非 encoder 或更多数据。** 改变变量：保持 encoder 与数据不变，只把「下一窗口嵌入预测」换成「打乱时间顺序的嵌入预测」或「同窗口 masked prediction」，匹配 FLOPs 与 copies。看指标：净 Sharpe。若打乱顺序也到 8.5 左右，受益就是「多了一层 transformer」，不是「预测未来」。
4. **假设：十年回测的高 Sharpe 含有 technological look-ahead bias。** 改变变量：构造「只用 2015 年前可得模型族」的伪历史实验（如按年限制模型族），对比 2016–20 与 2021–24 子样本；或做 1920s 数据类比反思。看指标：逐年 Sharpe 的斜率、2021 后的相对优势。若剔除 ViT 后 2021 后 Sharpe 不降，则 look-ahead 解释不成立；若下降，市场效率/技术扩散解释更强。
5. **假设：EFQ 成本模型足够稳健。** 改变变量：在 EFQ 之外加冲击成本（如 square-root law 的 κ√(q/ADV)）、1–2 秒延迟、borrow fee，资金规模 ×10 / ×100。看指标：净 Sharpe、% traded、容量曲线。若加冲击后净 Sharpe 趋零或 % traded 崩塌，策略只在纸面容量里有效。
6. **假设：2014 固定的超参不偏袒世界模型。** 改变变量：per-year 重选超参，或给三方法同样的搜参预算与种子数；报 3 seeds CI。看指标：差值及其 95% CI 是否含 0。若重调后基线追平或 CI 含 0，则结论不稳。
7. **假设：单市场单数据集可外推。** 改变变量：在另一市场/资产类别（如 E-mini 期货、加密、A 股）重复三臂设计。看指标：同协议下 Sharpe 差与 compute ratio。若第二个数据集给出负差，则结论只在 US equities 2015–24 成立。

---

## 7️⃣ 最后总结

这篇的价值不在又训了一个金融预测模型，而在把「先学世界、再学行动」从一种框架主张变成一笔可核对的算力账：Eq 4–6 的局部梯度信噪比准则、同 encoder/同 Transformer/同交易目标的三臂对照、十年扣成本带 EFQ 的回测。它最有说服力的是 Table 1 的「理论分配 ↔ 实证分配」对表（0.95/0.98、0.29/0.27）与 Table 3 拿掉 dynamics model 后从 8.55 掉到 3.22 的 remove 对照；最脆弱的是「胜出」只在有限算力、未收敛基线、单一市场与单一十年窗口里成立，而且绝对 Sharpe 高到必须有 look-ahead bias 的解释，两种 Sharpe 口径的排序还会翻转。下一步最值得做的，是把基线的算力加到收敛后再看这个排序还在不在。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **局部信噪比给出分配公式**：$V_{\mathrm{hier}}(\alpha^*)/V_s=(\sqrt{c_fS_s/(c_sS_f)}+\sqrt{c_hS_s/(c_sS_h)})^2$；即使策略头 SNR 不高于直接监督，只要预测监督更干净、头更便宜，两段仍更省算力。Table 1 的理论 0.29、实证 0.27。
> 2. **LeJEPA-WM 是三段式**：冻结 LeJEPA 编码 15 分钟窗口 → causal Transformer 预测下一窗口嵌入（64 个白化主成分的 MSE）→ 两层 MLP 头优化净 Sharpe；拿掉 dynamics（3.22）或换成预测收益（6.81）都低于 8.55。
> 3. **读数字的边界**：2015–24、liquid 股、3 seeds；3.8e17 FLOPs 对 1.4e18；但基线未收敛、绝对 Sharpe 从十几降到 2 左右、daily-return Sharpe 口径下 Frozen Return 的 6.84 反超 World Model 的 5.93。
