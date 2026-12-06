---
title: 'Paper精读｜Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning'
date: '2026-12-06T13:58:08+08:00'
updated: '2026-12-06T13:58:08+08:00'
tags:
- Paper精读
- 表示学习
- 缩放律
categories:
- 模型架构与推理效率
- Paper
excerpt: 第一个把视频 JEPA 的编码器本身从 5.49M 放大到 1,011.1M、并在约 170,000 小时视频上拟合出缩放律的工作：收敛主律的 held-out 预测误差 1.31%，而一旦把观察点换到"新鲜数据"，最优数据量只需按模型规模的近平方根增长（指数 0.489），算力最优分配因此比 Chinchilla 更偏向模型规模。
paper_reading: true
banner_img: /img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_1b14c1d5b9d75afc457a8a9a9079b3c2bf431c88a57f36570a0c54df937db693.png
banner_img_height: 30
math: true
---

# Paper精读｜Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning

> [!abstract] 一句话结论
> 第一个把视频 JEPA 的编码器本身从 5.49M 放大到 1,011.1M、并在约 170,000 小时视频上拟合出缩放律的工作：收敛主律的 held-out 预测误差 <span class="mark-number">1.31%</span>，<span class="mark-strong">而一旦把观察点换到"新鲜数据"，最优数据量只需按模型规模的近平方根增长</span>（指数 <span class="mark-number">0.489</span>），算力最优分配因此比 Chinchilla 更偏向模型规模。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning
> - **arXiv**：[https://arxiv.org/abs/2612.06223](https://arxiv.org/abs/2612.06223)（v1，2026-12-03）
> - **作者**：Andy Zeyi Liu, Haoran Sun, Yagiz Devre, Lukas Kuhn, Michael Li, Lucas Maes, Lucas Baker, Randall Balestriero, John Sous
> - **机构**：Yale University / German Cancer Research Center & German Cancer Consortium / Mila & Université de Montréal / Jump Trading / Brown University & Advanced Machine Intelligence (AMI Labs)
> - **日期**：2026-12-03
> - **阅读范围**：正文 §1–§8 + 附录 A–G 全文（References 未逐条读，只按正文引用核对谱系）

---

## 1️⃣ 论文想解决什么问题

JEPA（Joint-Embedding Predictive Architecture，联合嵌入预测架构）在表示空间里做预测：编码器把输入压成向量，训练目标是让不同视角的嵌入互相可预测，而不是重建像素或预测下一个 token。这条路线在视频理解与机器人操作上已经跑出成绩（V-JEPA、V-JEPA 2、V-JEPA 2.1、LeJEPA、LeVJEPA），但缺一件东西——没人测过它的预训练损失随模型规模、数据量、算力怎么走。已有的规模研究多在监督或语言监督目标上做（Zhai 等的 ViT 规模研究、Cherti 等的 CLIP），RoboJEPA 只放大冻结编码器之上的动作条件预测器（22M–8B），不算编码器本身的缩放律。

这件事在视频上比在语言上难，难处不在模型而在记账。语言预训练可以说"在一个 token 语料上过一遍"，因为语料就是一个大池子；视频不行，单一数据集覆盖面太窄，必须混合多个数据集，而混合方式是**固定采样权重**：本文的四个数据集按 70/15/10/5 抽 clip。小的数据集因此在训练很早的时候就被反复翻过很多遍。

拿 <span class="mark-entity">SSv2</span> 做例子，它是这批数据里最小的一个：156,432 条短视频、共 168 小时，只占 5% 的采样权重；而 BVD-V-55M 有 163,959 小时、占 70%。当训练推进到"BVD 刚走完第一遍"这个节点（约 $1.39\times10^{8}$ 次 clip 抽样）时，SSv2 已经被翻了 <span class="mark-number">44.5 遍</span>。这条轨迹上不存在任何一个 checkpoint 是"全新鲜数据"的：等 BVD 走完第一遍，PE Video 走了 8.3 遍、K710 走了 11.0 遍，约 27% 的抽样已经是重复访问。

所以旧工具直接失效。Chinchilla 律假设数据新鲜，$D$ 就是只见过一次的 token 数；Muennighoff 等的有效数据修正处理的是"单一语料被重复多遍"，把重复度绑在"第几遍"上。本文的混合里每个源的重复率不同，没有一个统一的"第几遍"可以绑。作者要回答的就是：在这种各源重复率不一的混合数据上，损失怎么随 $N$、$D$、$C$ 缩放；以及给定算力，该怎么在模型和数据之间分。

还有第二个问题，跟缩放律同样重要：JEPA 的损失定义在一个学出来的潜空间里，它下降是否意味着下游能力上升？在语言模型里，预训练损失能预测一堆任务的平均误差（Gadre 等），但对单个任务的预测一直很难（Lourie 等）。JEPA 连这个经验都没有。

---

## 2️⃣ 核心洞察

> [!important] 五条核心洞察
> 1. **把"一遍"从语料层下沉到数据源层**：每个源单独记 $e_s=T_s/M_s$，重复部分指数折价，"遍数"才成为可算的量。
> 2. **模型侧做同构折扣**：数据有限时，超过参考容量 $K(S_{\rm seen})$ 的参数收益递减，用同一套"全额 + 超出打折"模板处理。
> 3. **两条律服务两种实践**：主律面向"数据有限必须训到收敛"，名义一遍律面向"新鲜数据充足"，同批 run 上两者在收敛点只差 1.1%。
> 4. **$\alpha<\beta$ 是本轮最有信息量的不等式**：损失对数据比对参数更敏感，于是算力最优解偏向模型。
> 5. **潜空间损失可以当规模信号**：三类下游上与 test loss 的相关在 0.87–0.99 之间。

第一条洞察的落点在记账。作者没有去定义整个混合的"一遍"，而是对每个源 $s$ 单独记进度 $e_s=T_s/M_s$（$T_s$ 是从该源抽过的 clip 数，$M_s$ 是段数），超过一遍的部分按指数衰减折算成有效数据。这一转向让"BVD 第一遍结束"成了有物理意义的边界：它覆盖 96% 的视频小时、70% 的抽样，越过它以后新增抽样基本都在重复。对应 Eq. (6) 与 §3.4 的转折点。

第二条说的是模型吃不饱。数据有限时，多出来的参数仍在降低损失，但收益小于加性幂律的预测。作者定义参考容量 $K(S_{\rm seen})$——用已见到的不同段数反解"这个数据量配多大模型才划算"，超过 $K$ 的参数按指数衰减计入有效容量。$D_{\rm eff}$ 与 $N_{\rm eff}$ 的构造完全对称（原文 Table 3 就是为这个对称性画的），这不是巧合，而是同一个"全额计入 + 超出部分打折"的记账模板用在两个轴上。对应 Eq. (7) 与消融 Table 14。

第三条讲清楚两条律的分工。主律面向现在：数据有限、必须训到收敛、必须重复。名义一遍律面向将来：如果高质量视频变得又多又便宜，那么训一遍、把算力挪给更大的模型更划算。两条律在同一批 run 上拟合，在收敛点上预测差 ≤1.1%，但外推到 fresh data 时数据指数差得很远（$\beta=0.326$ 对 0.514）——这个差异正是"有没有重复数据"造成的，不是拟合噪声。对应 Eq. (9) 与 Eq. (13)。

第四条是 $\alpha<\beta$。拟合出 $\alpha\simeq0.264$（模型指数）、$\beta\simeq0.326$（数据指数），损失对数据比对参数更敏感。于是算力最优解把新增预算更多给模型：$T_\star\propto N_\star^{\alpha/\beta}\simeq N_\star^{0.489}$。<span class="mark-entity">Chinchilla</span> 是 $\alpha=0.339>\beta=0.285$，方向相反，得 $T_\star\propto N_\star^{1.19}$。同一条幂律形式，指数一翻转，工程决策就从"数据要跟着模型同步膨胀"变成"模型可以猛推、数据跟一半就够"。

第五条关于下游。<span class="mark-entity">LeVJEPA</span> 在图像识别、视频理解、机器人操作三类任务上，test loss 与下游表现的 Pearson 相关是 -0.898、-0.985、-0.871。作者的说法是这让缩放律可以直接估下游算力需求，不必先做昂贵的下游评测。我的读法是：JEPA 的损失本身就是"从局部视图预测全局表示"的误差，而下游用的是冻结编码器加注意力探针，读取方式与训练目标同构，所以相关性比语言模型里"交叉熵对具体任务准确率"更紧——这是解释，不是论文的结论。

![Figure 1: LeVJEPA compute-optimal scaling on fresh data](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_1b14c1d5b9d75afc457a8a9a9079b3c2bf431c88a57f36570a0c54df937db693.png)

*图注：左栏是方法直觉——同一段 16 帧视频的全景视图与局部视图过共享编码器，训练目标是让局部嵌入去匹配全局嵌入，损失落在 256 维嵌入空间而不是像素空间；右栏是全文的招牌对比：在 fresh data 上，LeVJEPA 的可约损失随算力以 $C^{-0.176}$ 下降（Chinchilla 为 $C^{-0.154}$），而最优数据量只需按模型规模的 $N_\star^{0.49}$ 增长（Chinchilla 为 $N_\star^{1.19}$）。*

---

## 3️⃣ 方法解读

先看整张图。LeVJEPA 的预训练可以拆成五件事：造七个视图、丢 95% 的 token、共享编码器抽 [CLS]、投影到 256 维比距离、用 SIGReg 管住分布。下面按这个顺序逐个拆，每个都回答"补哪个洞、拿掉会怎样、代价是什么"。

![Figure 2: LeVJEPA pretraining architecture](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_685b84774204284f851b9e3085d8e8efa924de81af1631cd708886849891c18b.png)

*图注：每个 16 帧 clip 造 1 个全局视图（$224\times224$）与 6 个局部视图（$96\times96$）；每个视图有 95% 的 patch 被丢（虚线框），保留的 token 过共享 ViT，[CLS] 输出经共享投影器压到 256 维。$\ell_{\rm pred}$ 罚"局部嵌入到全局嵌入"的距离，$\ell_{\rm SIGReg}$ 把嵌入分布拉向各向同性高斯（右侧小框：随机投影后匹配高斯）。*

### 组件1：七个视图与 95% 的 token 丢弃

**是什么。** 每个训练样本是一段 2 秒（8 fps 下 16 帧）的 clip。从这 16 帧里构造 1 个全局视图 $x_0$（$224\times224$，覆盖画面 80–100% 面积）和 $V=6$ 个局部视图 $x_{1:V}$（$96\times96$，覆盖 2–40% 面积），七者共用同一时间窗口，差别只在空间裁剪、分辨率与光度增强。全局视图不做光度增强，局部视图以 0.8 概率做颜色抖动、0.2 概率转灰度（DINO 的配方，去掉 hue）。

**为什么需要。** 视频的 token 数是要命的地方：一个 16 帧 clip 按 $16\times16$ patch 切，全局视图就有 $16\times14^2=3136$ 个 patch，六个局部视图各 $16\times6^2=576$ 个，合计 $P=6592$ 个 patch。整段序列进 transformer，注意力成本按平方涨，单卡根本喂不动。

**怎么做。** 在 patch 投影之后、进入 transformer 之前，对每个视图随机丢弃 95% 的 patch token：全局留 157 个、每个局部留 29 个，各自再加一个可学习的 [CLS]，得到序列长度 $n_g=158$、$n_l=30$。于是线性层看到的总序列长度 $s_1=n_g+6n_l=338$，注意力的平方项对应 $s_2=n_g^2+6n_l^2=30364$（原文 Eq. (20)）。这两项直接决定了后面 FLOP 记账里的 $F(N)$。

**代价。** 进 transformer 的只有 5% 的 patch，模型永远看不到稠密的像素细节，只能从稀疏采样里推断整体——这既是"预测表示"的归纳偏置，也是能力的上限：需要精细定位或稠密重建的任务，这套编码器天生吃亏。另外 drop ratio 是超参，95% 是 LeVJEPA 沿用的值，本文没有重新扫。

### 组件2：block-causal 注意力与 [CLS] 的分工

**是什么。** 编码器是 ViT，每个 patch 线性投影成 token，[CLS] 前置。注意力用块因果掩码：patch token 只能看自己这一帧以及更早帧的所有保留 token，看不到更晚的帧；[CLS] 能看全部保留 token，但 patch token 不看 [CLS]。

**为什么需要。** 因果性是为了推理：新来一帧时，前面帧的表示不用重算，整段视频可以按帧扩展、每帧成本恒定。这个设计在 LeVJEPA 里是为流式/长视频推理铺的路。

**怎么做。** 掩码把信息流限制成"帧内 + 过去帧"。因为 patch 不看 [CLS]，未来帧的信息无法通过 [CLS] 回流到早帧，因果性才真正成立。

> [!ed-quote] 这里最容易读错的地方
> 这套掩码**不是**用来做"用过去预测未来"的。训练目标只用到 [CLS] 的输出，而 [CLS] 聚合了全部 16 帧——它看到的是整段 clip。所以预测发生在同一 clip 的空间视图之间（局部→全局），不是时间上（过去→未来）。

**代价。** 因果掩码限制了帧间的信息流，虽然对 [CLS] 无碍（它能看全部），但每个 patch token 的表示只能借助过去帧，需要双向时序信息的任务会受限。

### 组件3：预测损失——在 256 维嵌入里对齐，而不是重建

**是什么。** 编码器输出 [CLS] 后接一个投影器 $g_\phi$，把每个视图映射到 256 维：$z_v=g_\phi\!\left(E_\theta(x_v)_{\texttt{[CLS]}}\right)\in\mathbb{R}^{256}$。预测损失是每个局部嵌入到全局嵌入的均方距离，按维度平均、按视图平均：

$$
\ell_{\rm pred}=\frac{1}{V}\sum_{v=1}^{V}\mathbb{E}\left[\frac{1}{256}\lVert z_0-z_v\rVert_2^2\right]
$$

> 人话：让六个"只看一角"的嵌入都去靠近"看全景"的那个嵌入，误差按 256 个维度平均，所以损失的量级与嵌入维度无关。

**为什么需要。** 这就是 JEPA 与 MAE 一类方法的根本差别：目标不是把被遮住的像素拼回来，而是让表示空间里的对应关系成立。好处是模型不必把算力花在不可预测的高频纹理上；代价是损失没有绝对标尺，只能靠防塌缩机制保证嵌入不塌成一个点。

**怎么做。** 没有负样本、没有动量教师、没有额外的 predictor 网络（LeJEPA 把这些启发式都去掉了），防塌缩完全交给下一节的 SIGReg。

**代价。** 单一"局部→全局"的对齐目标意味着训练信号全部来自空间裁剪的不变性，时间维度不被直接奖励；[CLS] 聚合 16 帧只是让表示带上时间信息，并不要求模型预测运动。

### 组件4：SIGReg 与它的分布式实现——正则项同时决定了损失地板

**是什么。** SIGReg（Sketched Isotropic Gaussian Regularization，素描各向同性高斯正则）要求嵌入的分布在随机一维投影上服从标准高斯。做法是把嵌入投到 $M=1024$ 个随机单位方向 $a_m$ 上，比较每个投影的经验特征函数 $\widehat\psi_{v,m}(\omega)$ 与标准高斯的 $e^{-\omega^2/2}$，用高斯窗加权积分：

$$
\ell_{\mathrm{SIGReg}}=\frac{Rb}{(V+1)M}\sum_{v=0}^{V}\sum_{m=1}^{M}\int_{\mathbb{R}}\left|\widehat{\psi}_{v,m}(\omega)-e^{-\omega^{2}/2}\right|^{2}e^{-\omega^{2}/2}\,\mathrm{d}\omega
$$

> 人话：把高维嵌入压到一条随机直线上看它的分布，逼这条一维分布长得像标准正态；一维正态对每个方向都成立，等价于高维分布是各向同性的球状高斯，任何维度都不会塌掉。

**为什么需要。** 只有 $\ell_{\rm pred}$ 时，模型有一个平凡的作弊解：把所有输入映射到同一个常数向量，预测误差归零。SIGReg 用"分布必须是球状高斯"堵死这条路，而且不像 VICReg 那样逐维做方差-协方差惩罚。

**怎么做（分布式那一处是真改动）。** 原文的 LeJEPA 在所有 GPU 上用同一组随机方向（同 seed），本文改成每个 worker 独立采方向，再跨 worker 平均经验特征函数（Eq. (3) 里的 $1/(Rb)\sum_r\sum_j$）。他们给了个两行推导说明为什么这样更好：固定视图与频率，令 $\delta_\omega(a)=\psi_a(\omega)-e^{-\omega^2/2}$，则

$$
J_{\rm ind}(\omega)=\left|\mu_\omega\right|^2+\frac{\sigma_\omega^2}{R},\qquad J_{\rm shared}(\omega)=\left|\mu_\omega\right|^2+\sigma_\omega^2
$$

> 人话：两种做法的总体目标一样（都要求 $\mu_\omega=0$，即分布正确），但独立方向把每个方向上的惩罚按 worker 数稀释了 $R$ 倍，等价于用 $R$ 倍多的方向做蒙特卡洛平均，方差更小。

**代价。** 单方向上的约束变弱，需要更多 step 或更多方向才能压住塌缩；换来的是更平滑的损失曲线（Figure 11）。这个改动的收益不小：ViT-B 冻结编码器上四层注意力探针，ImageNet-1K top-1 从 71.92 升到 74.41、SSv2 从 52.44 升到 58.78（Table 10）。另一处代价写在附录 E.2：即便嵌入严格是标准高斯，有限 batch 的经验特征函数仍有涨落，SIGReg 的期望恒为正 $\approx1.05246$，乘 $\lambda=0.06$ 得 <span class="mark-number">0.0631</span>——这就是后面损失地板的物理来源之一。

### 组件5：数据管线与"一遍"的定义

**是什么。** 所有视频重采样到 8 fps、短边缩到 384 像素，切成 64 帧（8 秒）的段，最后一段不足 64 帧也保留。每次抽样先按固定权重选数据源，再从该源按打乱顺序取一个段（不放回，走完一轮重洗），在段内随机取一个 16 帧起点。存储用带索引的 H.264 video-Lance 格式，只为随机 clip 访问服务，不解整段视频。

**为什么需要。** 存储与吞吐是硬约束。Table 6 是 K710 上的对比：JPEG frame-Lance 占 1.57 TiB、5,197 clips/s；原始 MP4 video-Lance 占 1.36 TiB、3,373 clips/s；索引化 H.264 只占 0.295 TiB（约为 JPEG 的 20%）、仍有 4,061 clips/s。整批数据落盘后 33.7 TiB（预训练四个数据集），微调数据另占 5.65 TiB。

**怎么做。** 段是记账单位：$M_s$ 是源 $s$ 的段数，$T_s$ 是从它抽过的 clip 数，$e_s=T_s/M_s$ 就是"这个源走了几遍"。回到 SSv2：它只有 156,432 段，在 5% 权重下走到 BVD 第一遍结束时已经被抽了 44.5 遍。这个数就是后面 $D_{\rm eff}$ 要打折的对象。

> [!ed-warning] 记账单位在这里被定义，也被藏起来了
> 段数 $M_s$ 是 $D_{\rm eff}$ 的分母，但论文只给了每源的视频条数与小时数，没给段数。按视频条数当段数、或按小时折段数，都复现不出正文那三组遍数——读者因此无法独立复算 $D_{\rm eff}$，而它正是全文的核心机制。

### 组件6：Muon–AdamW 混合优化器与尺度对齐

**是什么。** 二维参数张量（注意力的 QKV、输出投影、MLP）用 <span class="mark-entity">Muon</span> 更新，其余（bias、norm、[CLS]、投影器里的非矩阵参数）用 AdamW。Muon 用 Nesterov 动量 0.95、5 次 Newton–Schulz 迭代做正交化；每个正交化后的更新乘 $0.2\sqrt{\max(d_{\rm out},d_{\rm in})}$。

**为什么需要。** Muon 的更新是正交化过的矩阵，其元素尺度与 AdamW 的元素级归一化更新不在一个量纲上。不乘这个因子，就不能直接复用为 AdamW 调好的学习率 $4\times10^{-4}$，六档模型每个都要重扫一遍 lr，规模实验的成本会失控。乘上因子后两者尺度匹配，$\sqrt{\max(d_{\rm out},d_{\rm in})}$ 正好是矩阵行/列维度的几何平均尺度。

**怎么做。** 两种优化器共享同一条 warmup-stable-decay 调度；峰值 lr $4\times10^{-4}$，warmup 9,330 步，cooldown 从 272,147 步开始、再用 27,215 步线性降到 0，总计 299,362 步。权重衰减 0.04（只对 ≥2 维张量）、梯度裁剪 1.0。EMA 衰减 0.99，所有评测都用 EMA 编码器。

**代价。** 每步多 5 次 Newton–Schulz 迭代，单步开销上升；换来的是 ViT-B 50 epoch 训练损失 0.321，对纯 AdamW 的 0.488（Figure 10），两条曲线用同一调度、同一 batch 3,072、同一 lr。这个差距大到不像调参噪声，是本文敢跨六档模型固定超参的前提。

### 组件7：把"缩放"写成七个参数

**是什么。** 主律的形式是

$$
\ell(N,D)=E+AN_{\mathrm{eff}}^{-\alpha}+BD_{\mathrm{eff}}^{-\beta}
$$

其中 $E$ 是不可约损失地板，$A,B$ 是系数，$\alpha,\beta$ 是模型/数据指数，$N_{\rm eff}$、$D_{\rm eff}$ 是下一节定义的有效规模。训练算力另有模型：$C=F(N)\,T$，$F(N)\simeq\kappa N^{q}=2.30\times10^{11}(N/10^{8})^{0.942}$ FLOPs/clip，$T=1024k$ 是累计 clip 抽样数。

**为什么需要。** 直接把 $N$、$D$ 代进 Chinchilla 形式会系统性高估大模型的收益，因为重复数据的信息量低于新鲜数据、数据受限时超过某个容量点的参数用不上。$q<1$ 也是必须的：patch 投影作用在全部 6592 个 patch 上，而 transformer 只作用在 5% 上，所以小模型里子线性项占比高——$N$ 线性项占 ViT-T 成本的 69%、ViT-G 的 98%。

**怎么做。** $q$ 不参与拟合，由 FLOP 计数最小二乘固定为 0.942（六个点，最大相对误差 4.15%）；其余七个参数 $(E,\log\bar A,\alpha,\log\bar B,\beta,\log\tau_D,\log\tau_N)$ 用 log-Huber 损失联合拟合，每个 run 等权，$\delta=10^{-3}$。

**代价。** 七个参数里有两个（$\tau_D,\tau_N$）只通过一条指数曲线约束，识别性天生弱——后面会看到 $\tau_N$ 在两条律里差了 46 倍。

### 组件之间怎么连：一个 clip 的完整路径

取 BVD 里的某个 8 秒段，随机起点取 16 帧：切 1 个 $224^2$ 全局视图加 6 个 $96^2$ 局部视图 → 每个视图切 $16\times16$ patch（全局 3136、局部 576）→ 线性投影成 token → 随机丢 95%，保留 157 / 29 个，加 [CLS] → 七条序列分别过共享 ViT（block-causal 掩码）→ 取各自 [CLS] → 共享 256 维投影器 → 得到 $z_0,z_{1:V}$ → $\ell_{\rm pred}$ 把六个局部拉向全局，$\ell_{\rm SIGReg}$ 把这些嵌入的分布拉向球状高斯 → 总损失 $\ell=\ell_{\rm pred}+\lambda\ell_{\rm SIGReg}$ 反传，更新 $E_\theta$ 与 $g_\phi$ → 每步更新 EMA → 每 5,000 步在 40 个固定 batch（各 1,024 clip，来自每源 2,048 个 held-out 段）上算 test loss。这一次抽样同时把该源的 $T_s$ 加一，从而推进 $e_s$、改变 $D_{\rm eff}$——记账与计算在同一个循环里完成。

---

## 4️⃣ 实验部分怎么读

### 实验设置

六档 ViT 编码器：ViT-T 5.49M（$d=192,\ \ell=12$）、ViT-S 21.6M、ViT-B 85.6M、ViT-L 303.1M、ViT-H 630.7M、ViT-G 1,011.1M（$d=1408,\ \ell=40$），对应每 clip 矩阵 FLOPs 从 15.5 GFLOPs 到 2,096.0 GFLOPs（Table 2）。预训练混合约 170,017 小时：BVD-V-55M（70%）、PE Video（15%）、K710（10%）、SSv2（5%）。

两条 ladder 共 18 个 run。模型 ladder：六档全量语料各一跑。数据 ladder：ViT-B 在 1/128–1/2 七个分数上、ViT-H 在 1/64–1/4 五个分数上，取每个源的同一比例。合计 18 个拟合 run、356 个 checkpoint。held-out 是四个 ViT-L 分数 run（1/16、1/8、1/4、1/2），完全不参与拟合。

训练用单节点 8×AMD MI355X、bf16；global batch 1,024 clip；收敛定义为连续三次 test loss 的相对改善 ≤0.25%。test loss 用 EMA 编码器、固定 SIGReg 方向、40 个固定 batch（每源 2,048 个 held-out 段）。下游方面，ImageNet-1K / ImageNet-V2 / SSv2 / K710 用冻结编码器上的注意力探针（3 个自注意力块加 1 个交叉注意力池化块，20 epoch），ImageNet-1K 另做 50 epoch 端到端微调；机器人侧在冻结编码器上训 12 块 DiT 策略（条件流匹配，32 步动作块，执行前 16 步），在 LIBERO 四个 suite 各 500 episode（共 2,000）与 LIBERO-Plus 10,030 个扰动用例上评。

### 核心结果

![Figure 4: Scaling laws for LeVJEPA](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_675c6ac63edad0179d6163d3316a77b185e6e7bf16326e1c9e38859fead60a10.png)

*图注：三个面板分别是算力、数据、模型三个切面。(a) 六条实线是六档全量 run 的 test loss 随累计算力的下降，虚线是主律预测的算力最优前沿——它在中段开始变缓，因为重复数据的边际价值在掉。(b) ViT-B 与 ViT-H 的数据子集 run 落在 $\propto D^{-0.326}$ 上。(c) 扣掉地板与数据项之后，模型项呈 $\propto N_{\rm eff}^{-0.264}$，ViT-G 比拟合曲线高 3.56%（因其容量已略微超过参考容量）。*

| **项目** | **数值（条件）** | **原文位置** |
|---|---|---|
| 主律七参数 | $E=0.110$，$A=7.969$，$\alpha=0.264$，$B=25.483$，$\beta=0.326$，$\tau_D=6.374$，$\tau_N=64.03$ | Eq. (9) |
| held-out ViT-L MAPE | 1.31%（139 个 checkpoint，最大 4.19%，收敛点 1.16%） | §3.3、Fig. 5 |
| leave-one-run-out MAPE | 1.75%（18 次；最坏单 run 4.07%，ViT-H 1/64） | §3.3 |
| 数据受限渐近 | $\ell_\infty(D)-E\simeq23.1\,D^{-0.326}$ | §3.3（复算 23.13） |
| 算力最优斜率 | $\gamma_{\rm loc}$ 0.150（0.2 EFLOPs）→0.128（300 EFLOPs），平均 -0.143 | Fig. 4(a)、Fig. 12 |
| 分配斜率（固定语料） | $\mathrm{d}\log T_{\rm opt}/\mathrm{d}\log N_{\rm opt}$：0.845 → 0.615（转折于 $T_{\rm opt}\simeq1.39\times10^8$） | Fig. 6(c) |
| 名义一遍律 | $E=0.134$，$\alpha=0.251$，$\beta=0.514$，$\tau_D=31.7$，$\tau_N=2957$；held-out MAPE 1.72%，LOO 3.09% | Eq. (13)、Table 4 |
| fresh-data 指数 | $\gamma=0.176$，$a=0.699$，$b=0.342$，$\rho=0.489$ | Eq. (16) |

主律的 held-out MAPE 是 <span class="mark-number">1.31%</span>、LOO 1.75%；两阶段的名义一遍律是 1.72%、3.09%。<span class="mark-strong">作者在这里的态度值得点出来：他们说在收敛点上两条律的预测差 ≤1.1%，比任何一条律预测未见 run 的误差都小，所以当前尺度不足以区分二者</span>——这句话本身就是一个结论，想分辨"重复数据该折多少价"，得等更大的数据或更长的训练。

![Figure 6: Compute-optimal allocation on the full corpus](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_04465d4394585c6561309558d057a1e86bca1fc11c65561c643be16d3308b0b5.png)

*图注：(a) 预测损失 $\Phi(N,C)$ 的等值线，蓝线是算力最优模型规模 $N_{\rm opt}(C)$，它穿过每条等值线上"最省算力"的点。(b) 固定预算切出的 IsoFLOP 曲线，星号是极小值、灰点是实测 checkpoint——实测点确实落在各自曲线底部附近，这是模型与数据一致的可视证据。(c) 最优 clip 抽数对最优模型规模：在 $T_{\rm opt}\simeq1.39\times10^8$（BVD 第一遍结束）处斜率从 0.845 掉到 0.615。*

### 消融与公平性

![Figure 9: Compute-optimal allocation on fresh data](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_60925340bbaaee6d9deda6fb52267bd1aae3c9abe524eede0c6289b2d49bcf2a.png)

*图注：四个面板把三条律的 fresh-data 极限按参考算力 $C_0$ 归一化，每条曲线只由单个指数决定：(a) 可约损失按 $\gamma$，(b) 最优模型按 $a$，(c) 最优数据按 $b$，(d) 数据对模型按 $\rho$。LeVJEPA 的 (a)(b) 最陡、(c)(d) 最平——同一张图同时说明它"算力效率略好、数据效率明显更好"。*

把两项修正拆开看（Table 14，同一批拟合 run、同一批 held-out ViT-L）：

| **变体** | **拟合 RMSE** | **held-out ViT-L MAPE** | **leave-one-run-out MAPE** |
|---|---|---|---|
| 基线（$D_{\rm eff}=T$，$N_{\rm eff}=N$） | 0.03425 | 4.40% | 9.05% |
| + 有效数据 $D_{\rm eff}$ | 0.00961 | 1.44% | 3.51% |
| **+ 有效数据与有效容量（完整模型）** | **0.00578** | **1.33%** | **1.75%** |

> 人话：真正救场的是"重复数据打折"这一项——held-out 误差从 4.40% 砍到 1.44%，leave-one-run-out 从 9.05% 砍到 3.51%；容量修正只再降到 1.33%/1.75%。

这个拆解的支持力度要分两层看。它能支持"在重复数据的混合上，按源折价是必要的"（这是同一批 run 上换参数化的对照，相关性很强）。它不能单独支持"$\tau_N$ 与 $K$ 的函数形式就是对的"——容量项的改善（1.44%→1.33%，LOO 3.51%→1.75%）虽真实，但 LOO 的改善主要来自"去掉一个 run 后参数不再被它拽偏"，与机制无关。

其他超参不是消融，是选型（Appendix B，全部在 ViT-B、10 或 50 epoch 的短程上做）：Muon 混合 0.321 对 AdamW 0.488 的总损失（50 epoch、batch 3,072、lr $4\times10^{-4}$）；16 帧对 8 帧，ImageNet-1K 46.5 对 45.2、SSv2 17.6 对 12.7（10 epoch、batch 1,024，代价是 18.42 对 10.06 GPU-hours）；SIGReg 权重 $\lambda=0.06$ 最好（ImageNet-1K 59.31 对 0.02 的 52.23、0.10 的 58.84）；batch 1,024 最好（46.4 对 2,048 的 34.1）。最后这条要小心：batch 变小时更新次数变多（10,500 对 5,250），"batch 大小"与"更新步数"两个变量同时变了，不能读成"小 batch 更好"。

### 下游：test loss 到底能不能当信号

![Figure 7: Downstream performance improves with decreasing test loss](/img/scaling-laws-for-end-to-end-levjepa-pretraining-compute-and-data-efficient-representation-learning/img_cdc8fbfa6b40bc9ba3b32110f6d700a6a1fd544b85ee6485f656996ba096d577.png)

*图注：三栏分别是 ImageNet-1K、SSv2、LIBERO 的表现对 test loss。前两栏每条彩色线是同一档编码器在不同训练节点（BVD 的 0.25/0.5/1/1.5/2 遍）冷启动后的结果，第三栏只有五档编码器的最终 checkpoint。相关系数 -0.898 / -0.985 / -0.871 是把该面板所有点混在一起算的。*

| **下游指标** | **ViT-S** | **ViT-B** | **ViT-L** | **ViT-H** | **ViT-G** |
|---|---|---|---|---|---|
| ImageNet-1K top-1（探针） | 69.35 | 74.41 | 75.87 | 76.03 | 76.24 |
| ImageNet-1K top-1（端到端微调） | 78.73 | 81.79 | **83.12** | 82.29 | 82.05 |
| SSv2 top-1 | 47.50 | 58.78 | 61.63 | 62.50 | 62.48 |
| K710 top-1 | 60.35 | 65.31 | 68.58 | 68.99 | 68.93 |
| LIBERO 成功率 | 69.60 | 84.75 | 81.55 | **88.40** | 86.20 |
| LIBERO-Plus 成功率 | 41.92 | 54.25 | 52.29 | 56.26 | 56.34 |
| LIBERO 成功率（加机器人自监督微调） | 75.30 | 83.50 | 84.60 | **91.20** | 88.15 |
| LIBERO-Plus（加机器人微调） | 44.01 | 57.53 | 56.87 | **61.78** | 60.81 |

三个观察。第一，图像与视频三项在 ViT-L 之后基本持平（ImageNet 76.03/76.24、SSv2 62.50/62.48、K710 68.99/68.93），作者用"数据受限"解释：按拟合的主律，全量训练结束时模型项在 ViT-L 附近跌破数据项（0.092 → 0.046 → 0.034），再加大模型只能压低两项里较小的那一项。这个解释与 Figure 4(c) 里 ViT-G 高出拟合曲线 3.56% 是同一件事的两面。

第二，机器人两项不单调：LIBERO 上 ViT-B 84.75 高于 ViT-L 81.55（差 3.2 个点），ViT-G 86.20 低于 ViT-H 88.40；LIBERO-Plus 上 ViT-B 54.25 也高于 ViT-L 52.29。作者只写了"generally improves"，没有解释这两处倒挂。我的判断是这里混了策略容量的方差：策略宽度跟着编码器走（Table 17：43.0M → 553.7M），所以"编码器更强"与"策略更大"在这个比较里不可分。干净的对照是加微调那一栏：同一档编码器、同一个策略初始化（seed 7）、同一批 batch/噪声/流时间，只差编码器有没有再做 10 万步机器人自监督——ViT-H 从 88.40 升到 91.20、LIBERO-Plus 从 56.26 升到 61.78，这个增量是可归因的。

> [!ed-warning] 相关系数的口径
> 这三个 $r$ 是把多档编码器、多个训练节点混在一起算的，训练时长与尺度同时在动；LIBERO 那栏只有 5 个点且非单调。真正干净的证据是 Figure 8（下游对编码器规模），不是 $r$ 本身。

### 训练细节与成本

六档全量预训练合计 1,673.6 GPU·h（ViT-T 167.8 → ViT-G 516.3），机器人编码器微调 532.4 GPU·h；整个研究约 30,500 GPU·h 的 MI355X（探索 5,000、超参与配方 8,000、数据管线 400、正式训练 9,500、下游评测 7,600）。warmup 9,330 步、cooldown 起于 272,147 步（两遍 BVD 之后）、共 299,362 步。机器人微调 100,000 步、lr 从 0 线性升到 $5\times10^{-5}$ 再用 cosine 降到 0。

一个可核对的一致性：272,147 步乘 1,024 clip 等于 $2.787\times10^{8}$ 次抽样，正好是 $2\times1.39\times10^{8}$——说明"$T=1.39\times10^{8}$ 是第一个 BVD pass 结束"与"cooldown 在两遍之后"这两句自洽（分析者核算）。

---

## 5️⃣ 学术评价

**优点：**

1. **记账方式的贡献大于指数本身。** 把"一遍"下沉到数据源层并让模型侧同构，这套模板可以直接搬到任何固定权重混合的预训练上。Table 14 的拆解说明它不只是修辞：held-out 误差 4.40%→1.44% 主要来自这一项。
2. **外推检验做得实。** 四个 held-out ViT-L 完全不参与拟合（MAPE 1.31%），再加 18 次 leave-one-run-out（1.75%），最坏单 run 的 4.07% 也报出来。作者还检查了 Huber 阈值（$\gamma$ 在 0.1507–0.1514 之间）与停止判据（延长到 27 万步后 MAPE 升到 1.53%）。
3. **参考容量有机制来源。** $K$ 不是拍出来的折扣，而是从固定算力下的边际平衡反解，这也让 $q$ 必须显式出现在公式里；$\rho=\alpha/\beta$ 不含 $q$，使"接近平方根"的结论对 FLOP 记账不敏感（$q=1$ 时 $\gamma$ 从 0.176 变 0.169，$\rho$ 不变）。
4. **两条律的比较诚实。** 明说当前尺度无法区分联合拟合与两阶段拟合，没有为了叙事硬选一条。
5. **跨三个域验证下游。** 图像、视频、机器人三项都测，且把不单调的地方照实列出（Table 16 里 LIBERO 的 L 小于 B 就在表里）。

**局限：**

1. **Table 1 的记账无法复算。** $D_{\rm eff}$ 的单位是 8 秒段数 $M_s$，但 Table 1 只给"Entries"（视频条数）与小时数，没有给 $M_s$。把 Entries 当段数代入 $T=1.39\times10^{8}$，SSv2 得 44.4 遍（对上正文的 44.5），但 PE Video 得 21.4（正文 8.3）、K710 得 21.9（正文 11.0）、BVD 已 2.2 遍（正文说这是第一遍结束）；改用小时数折算段数，又变成 BVD 1.3、PE 10.2、K710 20.6、SSv2 91.9。三种口径没有一种能同时对上正文那组遍数（分析者复算）。这不影响拟合（拟合用的是实际 run 的 $T$ 与代码里的 $M_s$），但它让读者无法独立复算 $D_{\rm eff}$ 与 $S_{\rm seen}$——而这两个量正是全文的核心机制。
2. **$\tau_N$ 基本没被数据约束住。** 主律 64.03、名义一遍律 2957，<span class="mark-number">相差 46 倍</span>；$\tau_D$ 也差 5 倍（6.37 对 31.7）。"超过参考容量后收益怎么衰减"这条曲线几乎由拟合初值与区间决定。Table 14 里容量项只把 held-out 误差从 1.44% 压到 1.33%，正说明它的证据强度有限。
3. **下游的规模趋势与探针/策略宽度混淆。** probe 宽度随编码器走（Table 15：7.34M → 94.66M），策略宽度也随编码器走（Table 17：43.0M → 553.7M），所以 Figure 8 的"越大越好"里混着"探针/策略也更大"。作者用加微调那一栏做了干净的配对，但没有做固定宽度探针的对照——这是这个结论最需要补的一格。
4. **跨论文的指数对比口径不完全对齐。** Table 5 里 Chimera 与 Chinchilla 的 $a,b,\gamma$ 是用 $q=1$ 算的（复算：Chinchilla 0.1548/0.4567/0.5433，Chimera 0.1796/0.5442/0.4558，与表内一致），而 LeVJEPA 行用 $q=0.942$。若统一用 $q=1$，LeVJEPA 的 $\gamma$ 是 0.169 而非 0.176，相对 Chinchilla 的 0.155 优势缩小但方向不变。
5. **"数据高效"的物理解释依赖数据单位。** 一个 clip 等于 16 帧乘 7 视图、共 6,592 个 patch，与一个文本 token 的信息量不可比。作者自己限定"只比较函数形式"，但标题里的 data-efficient 会被读成跨模态结论。指数在常数单位缩放下不变是好事，可损失函数不同（潜空间 MSE 对交叉熵）、地板口径不同，跨域的 $\beta$ 比较仍只能算定性。
6. **单语料、单架构族、单种子。** 18 个 run 每个配置只跑一次，没有种子方差；下游探针与策略各一个 seed（策略固定 seed 7 是为了配对，不是为了估计方差）。所以 1.31% 的 MAPE 里含多少是优化噪声、多少是律的形式误差，无法分离。
7. **外推到 1B 以上没有验证。** $q=0.942$ 是六档模型上的拟合，作者自己说更大模型上 $q$ 会趋近 1；$\gamma_{\rm loc}$ 在 300 EFLOPs 已降到 0.128，再往上是否继续下降、还是进入新机制，这套数据回答不了。

---

## 6️⃣ 局限与可扩展方向

1. **$\tau_N$ 的可识别性** → 固定 $S_{\rm seen}$、把 $N/K$ 从 1 扫到 10（同数据、不同宽度）→ 看 $N_{\rm eff}$ 的饱和是否真按指数形状走 → 若不同语料拟合出的 $\tau_N$ 差很多，说明这个修正应写成显式函数，而不是指数折扣。
2. **数据单位的敏感性** → 用 patch-token 计数重做一遍拟合（$D$ 换成 6,592 乘 clip 数）→ 看 $\beta$ 与 $\rho$ 是否不动 → 理论上常数缩放不改变指数；若变了，说明拟合过程里有单位相关的隐式正则，那 data-efficient 就要重新表述。
3. **下游混淆** → 固定探针/策略宽度（例如全部用 768 宽）重测 Figure 8 → 看规模趋势是否保留 → 若消失，说明原先的"越大越好"里有相当一部分来自读出端容量；若保留，这条结论才真正立住。
4. **超出 1B 的外推** → 在更大语料上训 2B 级编码器 → 看 $q$ 是否趋近 1、$\gamma_{\rm loc}$ 是否继续下降 → 若 $\gamma$ 回升，说明 1B 附近已经换了机制，主律的适用范围要写死。
5. **跨 JEPA 变体** → 用同一套 $D_{\rm eff}/N_{\rm eff}$ 参数化拟合 I-JEPA（图像）与 V-JEPA 2.1（视频、不同数据混合）→ 看 $\alpha,\beta$ 是否稳定 → 若稳定，说明这是 JEPA 族的共性而不是 LeVJEPA 的实现细节；若只有 $\beta$ 稳定，说明"数据高效"来自目标函数而非架构。

---

## 7️⃣ 最后总结

这篇论文的价值不在那几个指数，而在它把"混合数据训到收敛"这件工程上很脏的事写成了可算的记账：每个源单独记遍数、重复部分指数折价、模型侧用同一模板处理过剩容量。这套记账在最朴素的对照里把 held-out 误差从 4.40% 压到 1.33%，说明它不是装饰。第二条实用结论是方向性的：$\alpha<\beta$ 使算力最优分配偏向模型，$T_\star\propto N_\star^{0.489}$ 与 Chinchilla 的 1.19 几乎相反——如果这条在更大尺度上成立，视频预训练的瓶颈就从"数据不够"变成"模型不够大"。

我信的部分是<span class="mark-strong">按源折价的数据记账与四个 held-out run 的 1.31%</span>，以及 $\rho$ 与 $q$ 无关这一点；我保留的是 $\tau_N$ 的识别性，和下游规模趋势里混着的读出端容量。最该先补的实验不是更大的模型，而是固定读出端宽度的下游复测——它决定 Figure 8 讲的是编码器的故事还是读出端的故事。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **两条律、一套记账**：主律 $0.110+7.969N_{\rm eff}^{-0.264}+25.483D_{\rm eff}^{-0.326}$（收敛，held-out MAPE 1.31%）与名义一遍律 $0.134+6.480N_{\rm eff}^{-0.251}+526.5D_{\rm eff}^{-0.514}$；两边的 $D_{\rm eff}$、$N_{\rm eff}$ 都用"全额 + 超出部分指数折价"的同一模板。
> 2. **$\alpha<\beta$ 翻转了算力分配**：数据指数 0.326 大于模型指数 0.264，于是 $T_\star\propto N_\star^{0.489}$（近平方根），十倍增算力买 5.0 倍模型、只需 2.2 倍数据；Chinchilla 是 $\rho=1.19$，方向相反。
> 3. **潜空间损失可以当规模信号**：ImageNet-1K / SSv2 / LIBERO 上与 test loss 的相关为 -0.898 / -0.985 / -0.871，但这三个数混入了训练时长，机器人那栏还混入了策略宽度——真正干净的是加微调的配对实验（ViT-H 的 LIBERO 88.40→91.20）。
