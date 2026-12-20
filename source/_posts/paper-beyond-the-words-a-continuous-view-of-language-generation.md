---
title: "Paper精读｜Beyond the Words: A Continuous View of Language Generation"
date: '2026-12-20T14:27:26+08:00'
updated: '2026-12-20T14:31:17+08:00'
paper_reading: true
tags:
  - Paper精读
  - 连续扩散
  - Flow Matching
  - 扩散语言模型
  - 生成模型
categories: [模型架构与推理效率, Paper]
banner_img: /img/beyond-the-words-a-continuous-view-of-language-generation/img_1ed5d84a90804d34d985c8646303ebb89e575840e4a7216e5f766a64edbbd6b9.png
excerpt: "交互式博客把连续扩散/流语言模型的八个设计选择逐项拆开：表示几何、分类式去噪的 2/V 梯度因子、token cliff 只在 14% 的步窗口内跃升、逐位置时间决定生成顺序、flow map 学有限跳与评测被重复刷分；机制证据多来自 1-4 token 玩具，规模仍缺同数据受控对照。"
math: true
---

# Paper精读｜Beyond the Words: A Continuous View of Language Generation

> [!abstract] 一句话结论
> 这篇交互式博客不提出新模型，而是把"图像扩散的配方搬到语言"拆成<span class="mark-strong">八个设计选择逐项审计</span>：语言没有天然的连续几何，表示决定几何与解码，去噪器应当按分类而不是回归来学，噪声日程、逐 token 时间、自条件、flow map 蒸馏、梯度引导与评测各有语言特有的失效模式。两个可手算的数字支撑全文：V=50,000 时 squared error 的 logit 梯度只有 cross-entropy 的 <span class="mark-number">1/25,000</span>；线性日程下 token cliff 的 5%→95% 跃升集中在 <span class="mark-number">14%</span> 的采样步内。作者也把边界说清：八条设计选择多数只在玩具规模上被逐个研究，除 RePlaid 外没有同数据、同初始化、同目标的受控规模对照。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Beyond the Words: A Continuous View of Language Generation
> - **arXiv**：无（alphaXiv 博客条目 `2612.beyond-the-words`）
> - **链接**：[https://www.alphaxiv.org/abs/2612.beyond-the-words](https://www.alphaxiv.org/abs/2612.beyond-the-words)
> - **原文**：[https://continuous-lm.github.io/blog/](https://continuous-lm.github.io/blog/)
> - **作者**：Sophia Tang, Chanhyuk Lee, Floor Eijkelboom, Jinwoo Kim
> - **机构**：University of Pennsylvania / KAIST / University of Amsterdam
> - **日期**：2026-12-18
> - **阅读范围**：全文 Part I–III（含 §1–§8 与 Open problems）、11 个交互式图表与 2 张表格、脚注与 References；本文为交互式博客（配套综述 *A Survey on Continuous Diffusion and Flow Language Models*），无附录

---

---

## 1️⃣ 论文想解决什么问题


自回归 LLM 的训练能吃满并行，生成却是一个 token 一个 token 地串行，瓶颈落在显存带宽 [4]。这种串行性常被当成语言的本性；作者引认知科学与信息论的工作提出另一种读法：人的思维可以是并行、连续、高维的 [5]，语言之所以离散而串行，是因为它要在有噪、低带宽的物理信道上传送思想，离散码本帮助抗错 [6,7,8]。数字硬件在浮点层之下早就自己做纠错，神经网络没有理由把计算限制在离散 token 上。连续扩散与流模型因此成为一个认真选项：整句 $L$ 个位置的连续表示可以同时加噪和去噪，采样走一个 ODE，还能蒸馏成一两步。

图像扩散的整套默认做法却是在"像素已经是连续坐标"的前提下长出来的：像素有自然的欧氏几何，有 power-law 频谱对应的粗到细尺度，所有位置共享同一噪声水平，类别标签与生成过程解耦，评价有 FID。语言这一侧几乎条条相反：token 是 categorical，没有 canonical geometry；单个 token 没有 coarse/fine 之分；位置之间的依赖高度不对称；奖励常常只在整句层面成立；也没有公认的 FID 替代 [79,80]。博客要回答的三个问题就是：哪些图像直觉能自然迁移？哪些在语言的分类结构前失效？为语言专门设计连续模型时，会出现什么新原则？

把图像配方原样搬过来，失败集中在几个接缝上，每一处都能用一个很小的例子看见：

* **表示接缝**：若把 token 的嵌入表与 denoiser 一起用平方误差训练，模型可以靠把所有嵌入缩到一点把 loss 压到 0。Figure 1 的静帧里，6 个 token 训练 <span class="mark-number">37 步</span>后塌成一个点（标签 `all six tokens`），平方误差 <span class="mark-number">0.00</span>、交叉熵 1.79——损失被"骗"到 0，分类问题一点没解决。
* **目标接缝**：即使换成 softmax 后验，平方误差对 logits 的梯度仍带一个 softmax Jacobian 因子；uniform 初始化时它正好是 cross-entropy 的 $2/V$，V=50,000 时<span class="mark-number">小 25,000 倍</span>（§2）。
* **日程接缝**：one-hot 表示的 argmax 恢复概率在 $a=\sqrt{2\ln V}$ 附近有一次陡峭相变；线性噪声日程把 5%→95% 的决策挤进 14% 的步（Figure 4）。
* **顺序接缝**：共享时间是图像默认；文本里闭括号要等开括号、答案要等推理，位置依赖不对称。三次调用下，把韵脚词先定下来的押韵句 100% 有效，最后定只有 83%（Figure 5）。
* **步数接缝**：瞬时去噪器是条件期望；一步 Euler 直接迈向它，得到多条可能序列的平均，而不是某条序列（Figure 7 左：四角 0%）。
* **引导接缝**：文本奖励常依赖整句而非单个词；离散模型上梯度 undefined/intractable，只能枚举 token 编辑或重加权 logits。两词玩具里逐词独立重加权把正向率留在 50%，联合引导在 β=2 时到 88%（Figure 9）。
* **评测接缝**：gPPL 奖励可预测性；重复最可能的句子可以把 gPPL 从 1.17 压到 1.12、unigram entropy 从 1.70 降到 1.56，分数更好、文本更差（Figure 10）。

贯穿全文的例子是一句押韵对句：给定 "I made a mitten"，模型要生成第二行 "so I was smitten."（4 个 token：so / I / was / smitten）。它小到可以画出每个位置的噪声时间，又具备语言的关键结构——韵脚 smitten 由句尾的韵决定，同时反过来约束句子的其余部分。后面会在 §4 看三次网络调用下把 smitten 先定还是后定的差别，在 §6 看把三次调用压成一次时 Euler 与 flow map 的差别，在 §8 看为什么用 gPPL 评价这句诗会把"重复一句最可能的话"评为更好。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **连续生成的第一性问题是表示几何，不是网络容量**：语言只给你 categorical symbol，没有先验的连续几何；一旦选定 one-hot、binary code、embedding 或 encoder 输出，你就同时选定了维度、token 距离、噪声如何破坏信息、以及解码时多大的向量误差会翻成另一个 token。图像配方里"坐标系已经给定"的默认在这里不成立：联合学习的 embedding 会以塌缩或放大换 loss，冻结的 AR 嵌入又不是各向同性高斯想要的形状，one-hot 的 token cliff 阈值随 $V$ 对数增长。对应 §1–§3 与 Figure 1/4。
> 2. **去噪器应当按分类来学**：当干净目标是词表向量，最优去噪器就是后验概率加权的嵌入期望；softmax 后验加 cross-entropy 让一个离散的分类问题产生连续向量场，这是连续 LM 相对图像扩散最结构性的不同。uniform 初始化时 squared error 的 logit 梯度只有 cross-entropy 的 $2/V$（V=50,000 时 25,000 倍差距），所以"回归还是分类"不是偏好问题。对应 §2 与 Figure 2/3。
> 3. **时间是可设计的坐标：逐位置时间决定顺序，flow map 决定步数**：共享噪声水平在图像里是合理默认，在文本里却抹掉了位置依赖不对称这一事实；给每个位置自己的 $\tau^\ell$，就把生成顺序写进 $[0,1]^L$ 的一条路径。少步生成又不能靠把 Euler 步迈大（条件期望会变成多序列的平均），只能学有限区间的跳转 $X_{s,t}$。这两个自由度一起决定并行语言模型的延迟-质量边界。对应 §4/§6 与 Figure 5/7/8。

> [!ed-quote] 最硬与最软的地方
> 这篇博客最硬的两处是两个可以手算的算术：$2/V$ 的梯度因子与 $\sqrt{2\ln V}$ 的阈值；最软的是规模叙事——除了 RePlaid，作者找不到一个同数据、同初始化、同目标的受控对照。

---

## 3️⃣ 方法解读


这一节按博客 Part II 的八个设计选择逐一拆开。每个组件回答四件事：它是什么；为什么需要（拿掉会怎样）；怎么做（公式或交互实验的设置）；代价（新增什么假设或成本）。

### 组件1：连续表示——把 token 放在哪个空间

是什么：连续 LM 的第一步是把离散 token 映成连续向量 $x_1^\ell$（$\ell=1,\dots,L$），整句写作 $x_1\in\mathbb{R}^{L\times d}$（embedding）或 $\mathbb{R}^{L\times V}$（one-hot）；生成从这个空间里的一条路径走回 $x_1$，再映射回 token。博客用一张表把候选空间列全：one-hot（维度 $V$，所有 token 等距）、binary code（$\lceil\log_2 V\rceil$，距离由码本分配决定）、embedding（$d\ll V$，学得或预训练）、球面点（$d$，角距离）、encoder 输出（$d$，学得或预训练）。

为什么需要：图像像素本身就是连续坐标，"选表示"不成其为问题；语言没有 canonical continuous geometry，表示的选择定义了整个生成问题的几何：维度、token 之间的距离、噪声如何破坏信息、怎么解码（[§1](https://continuous-lm.github.io/blog/#representation)）。拿掉这一层、默认用 one-hot，代价是状态要 $L\times V$ 个坐标、网络层要 $V$ 宽——博客在 Open problems 里算了这笔账：one-hot flow 在 1.7B 参数时就需要显存高效的 loss [70]。换成 embedding 又引入自己的训练病理（下段）。

怎么做：插值 $x_t=(1-t)x_0+t x_1$、$x_0\sim\mathcal{N}(0,\sigma^2 I)$；denoiser $D_t(x)=\mathbb{E}[x_1\mid x_t=x]$；概率流 ODE $\dot x_t=(D_t(x_t)-x_t)/(1-t)$（详见「关键公式与推导」）。五种表示的取舍：

* one-hot 与 simplex / (超)球面编码 [16–24]：简单对称，但序列要 $L\times V$ 坐标，$V$ 常在几万量级。
* binary code [25,26]：每 token 不到 20 个坐标，但 token 距离被任意分配绑定。
* embedding 表 $E\in\mathbb{R}^{d\times V}$ [13,14,27]：维度低、几何可学；若 $E$ 与 denoiser 联合学，模型可以"作弊"——塌缩或放大嵌入来降 loss（Figure 1），需要正则或球面归一化 [13,14,28–30]；冻结预训练 $E$ 避免塌缩 [27]，但 AR 训练出来的嵌入范数与两两距离参差，不适配各向同性高斯噪声。
* 学到的 encoder-decoder latent [31–34]：连续潜空间，但"重建好"的空间不一定"好生成" [37]，小的向量误差会翻成另一个 token [38]。

代价：这一段的核心代价写在 Figure 1 里：6 个 token、二维嵌入表，squared error 训练 37 步后六个 token 塌成一个点，平方误差 0.00，交叉熵 1.79——损失被"骗"到 0，分类问题没解决；换成 cross-entropy，嵌入会一直往外长，除非固定范数。这也解释了后续方法为什么加球面归一化或正则：防止去噪器绕开任务，而不是审美偏好。我认为这是全篇最有说服力的一张图，因为它把"表示只是超参数"的错觉变成了两个数字的反例。

![Figure 1: Training an embedding table under a denoising loss](/img/beyond-the-words-a-continuous-view-of-language-generation/img_1ed5d84a90804d34d985c8646303ebb89e575840e4a7216e5f766a64edbbd6b9.png)

*图注：Figure 1 —— 6 个 token 的二维嵌入表，Squared error + Free norm 训练到 step 37：六个 token 已塌缩成一点（`all six tokens`），平方误差 0.00、交叉熵 1.79；右侧同时显示两条损失与解码准确率参考曲线。*

### 组件2：回归还是分类——去噪器该输出什么

是什么：训练目标的选择。图像扩散里网络可以回归干净图（$x$-prediction）、噪声或速度；三者在固定 $(x,t)$ 下由仿射变换联系，最优预测数学等价：$b_t(x)=(D_t(x)-x)/(1-t)$。语言里这个等价仍成立，但"怎么参数化"出现不对称：当 token 是词表向量，denoiser 可以自然地参数化成"每位置对 $V$ 个干净 token 的后验分类"，再取期望嵌入。

为什么需要：博客给了两个实际好处与一个数字。第一，per-example 的 velocity 与 noise 目标在 ambient coordinates 上有 dense Gaussian 分量；当状态维度远大于网络隐宽（one-hot 就是），直接回归很难预测 [17]。第二，用 softmax 头预测后验就能用 cross-entropy 代替 squared error。两者的最优解都是真实后验 [39,40]，但对 logits 的梯度不同：

$$\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{CE}}=\boldsymbol p-\boldsymbol y,\qquad \nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{SE}}=2\big(\operatorname{diag}(\boldsymbol p)-\boldsymbol p\boldsymbol p^{\top}\big)(\boldsymbol p-\boldsymbol y).$$

多出来的因子是 softmax Jacobian，会削弱"正确 token 当前概率很低"时的学习信号 [41]。uniform 初始化 $p_k=1/V$ 时恰好有 $\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{SE}}=\frac{2}{V}\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{CE}}$；V=50,000 时就是 25,000 倍。反事实：把分类换回平方误差回归，正确 token 的梯度在初始时刻被乘掉四个数量级——这正是 Figure 1 里平方误差宁可塌缩也不分类的原因。

怎么做：理想去噪器是条件期望的加权和：

$$D_t(\boldsymbol x)^\ell=\sum_{k=1}^{V}\mathbb{P}\big(\boldsymbol x_1^\ell=\boldsymbol e_k\mid \boldsymbol x_t=\boldsymbol x\big)\,\boldsymbol e_k .$$

模型输出每位置 $V$ 维后验，取期望嵌入；训练用 cross-entropy（对角去噪），长跳蒸馏也用同一 CE（见组件 6）。对 learned encoder-decoder 表示，干净目标不一定是单个词表向量，denoiser 通常回归、CE 挪到 decoder；此时"预测干净表示"仍可能比预测 noise/velocity 好，尤其当 denoiser 与 decoder 共享参数 [34]。

代价：分类参数化要求表示"允许 categorical prediction"（词表向量或等价物）；latent encoder-decoder 不满足时用不上。softmax 每位置 $O(V)$ 的输出与 loss 在大词表下是显存/算力负担（对应 Open problems 的 memory-efficient losses）。三种预测的重参数化等价只在给定 $D_t$ 的数学意义上成立，<span class="mark-strong">有限网络加有限数据的训练动力学并不等价</span>——博客没有把它写成"等价"，正是用这个不等价来讲梯度。

### 组件3：没有"粗"或"细"的 token——噪声日程与 token cliff

是什么：图像里不同噪声水平揭示不同尺度：细纹理先在较低噪声消失、全局布局后消失，这与自然图像的 power-law 频谱有关 [42]。语言单个 categorical token 没有 canonical coarse-to-fine 几何；信息如何随高斯噪声消失，取决于你选的表示。

为什么需要：这决定了训练时间与采样步该花在哪。默认做法是在插值时间 $t$ 上均匀分配训练例子与采样步；如果信息只在很窄的噪声区间被决定，均匀分配就把绝大多数算力与步数花在无信息的时刻。

怎么做：以 one-hot 为例。$\boldsymbol x_t=(1-t)\boldsymbol x_0+t\boldsymbol e_k$，$\boldsymbol x_0\sim\mathcal{N}(0,\sigma^2 I)$。真实 token $k$ 能从 $\boldsymbol x_t$ 用 argmax 恢复的概率

$$\mathbb{P}\big(\operatorname*{arg\,max}_j x_t^j=k\big)=\int\varphi(z)\,\Phi(z+a)^{V-1}\,\mathrm{d}z,\qquad a=\frac{t}{(1-t)\sigma},$$

其中 $\varphi,\Phi$ 是标准正态的 pdf 与 cdf。信号坐标与 $V-1$ 个噪声坐标的最大值竞争，后者集中在 $\sqrt{2\ln V}$ 附近；当 $a$ 越过这个阈值，恢复概率陡升 [17,43]；$V$ 大时，这个转变相对它的位置越来越窄。我按 $\sigma=1$ 算了一下（分析者算例）：V=50,000 时 $\sqrt{2\ln V}=4.65$，5%→95% 对应 $a$ 从 2.53 到 5.94、$t$ 从 0.72 到 0.86——约 14 个百分点的 $t$ 区间，和交互图"线性日程下 5%→95% 占 14% 的步"对上了。

![Figure 4: token cliff under a linear noise schedule](/img/beyond-the-words-a-continuous-view-of-language-generation/img_5d1ba593efe42df0b258e2b32e8df3a03d02c8737e5efb562bded5f4d7d958b5.png)

*图注：Figure 4 —— V=50,000、10 个采样步、线性噪声日程。上图解码准确率在阴影区内从 5% 跳到 95%，只占 14% 的采样进度；下图线性日程的 $t$ 在这段窗口穿过关键信噪比。*

代价：一是日程要专门设计：手工调 [17,18] 或从训练 loss 在线自适应 [14,29,30]，而非在插值时间上均匀分配。二是 cliff 并非 one-hot 独有：在被归一化与 cross-entropy 鼓励分开的 learned embeddings 上也观察到类似行为 [44]——学表示本身未必能消除信息悬崖。三是解析结论依赖各向同性高斯噪声与 one-hot 的简化，embedding 下没有闭式。四是窄窗口意味着采样步数或日程错配会直接导致质量塌方，few-step 与 schedule 设计必须一起看。

### 组件4：给每个 token 自己的时间——异步去噪与生成顺序

是什么：把共享的标量时间 $t$ 换成每个位置一个时间变量 $\tau^\ell$：

$$\boldsymbol x^\ell_{\boldsymbol\tau}=(1-\tau^\ell)\,\boldsymbol x_0^\ell+\tau^\ell\,\boldsymbol x_1^\ell,\qquad \boldsymbol\tau\in[0,1]^L,$$

$\tau^\ell=1$ 表示该位置已干净 [47,48]。采样沿着 vector-valued schedule $\boldsymbol\tau(t)$ 把 $L$ 个坐标从 0 推到 1，等于在 $[0,1]^L$ 里选一条路径：对角线是所有位置同步；逐位置推进是 left-to-right；块状（blockwise）在两者之间。

为什么需要：图像模型共享一个噪声水平通常是好默认；图像里真正的异步多发生在表示层（语义 latent 与像素纹理用不同速度 [45,46]）。文本相反，token 级异步作用大得多：一个位置的预测难度或信息量极大依赖哪些其它位置已经定下来——闭括号在开括号定了以后好猜，最终答案在相关推理出现后好猜。拿掉逐位置时间（退回共享 $t$）的代价不是"不够灵活"这种形容词，而是可测的：Figure 5 的 3 次调用里，shared 96% vs rhyme-first 100% vs rhyme-last 83%。

怎么做：数学上，若 denoiser 精确、对应的概率流积分也精确，任何固定的 admissible 路径都恢复同一个目标联合分布；对有限网络，顺序才变得要紧——难学的去噪子问题被留到最后会更难，先解容易的 token 会简化剩余预测（masked diffusion 里已有共识 [49,50]）。现有方法分两族：固定日程（left-to-right、block-by-block [20,47,52–54]）与状态自适应（按 confidence/entropy 调每位置时间 [51,55,56]，或把 confident tokens 提前 commit 成干净上下文、其余继续 denoise/renoise [57–59]）。蒸馏的含义是：few-step 学生会把异步日程的生成顺序内化进 hidden computation [51,55]。

![Figure 5: generation order on a rhyming couplet](/img/beyond-the-words-a-continuous-view-of-language-generation/img_a4b0061080a6f75870b5fa97ac3ef3a8f029df0d1b4ce07bd80107bd19152055.png)

*图注：Figure 5 —— 押韵对句 "I made a mitten" → "so I was smitten."，3 次网络调用。当前选中 Rhyme first：韵脚词先定型，第 3 次调用后整句 valid；右侧为 3000 个起始噪声上的有效句比例（Shared time 96% / Rhyme first 100% / Rhyme last 83%）。*

代价：blockwise 已扩到 multi-billion [53,54]，但 dynamic / arbitrary-order 连续日程目前多在较小 benchmark [51,55–59]；多数 adaptive 方法仍依赖手工启发式（confidence/entropy）；学出一个比手工更好的顺序仍是 open question。逐位置时间还把"$L$ 维路径怎么走"这个选择问题带进来：训练时 $\boldsymbol\tau$ 的采样分布与推理路径的匹配是新的设计面，博客没有展开稳定性分析（这是我的疑问，不是作者结论）。

### 组件5：回收与循环——self-conditioning

是什么：把上一次（或同一次）的去噪估计 $\hat{\boldsymbol x}_1$ 作为额外输入 $\boldsymbol z$ 喂回网络。图像里叫 recycling；在连续 LM 里它已是标准做法，叫 self-conditioning [14,25,27]，并带来大而可靠的收益 [64]。

为什么需要：图像扩散里 recycle 预测或隐状态仍是活跃方向（参数效率、缓解 exposure bias、减少对固定噪声日程的依赖）[60–63]。文本里它有两个互补解释。固定点视角：$\boldsymbol z$ 在训练时只由 $\boldsymbol x_t$ 算出，不增加关于 $\boldsymbol x_1$ 的新信息，所以 Bayes 最优目标仍是理想去噪器 $D_t^\star(\boldsymbol x_t)$；把 $D_t^\star$ 喂回去，理想情况下应返回它自己，因此 $D_t^\star(\boldsymbol x_t)$ 是映射 $\boldsymbol z\mapsto D_t^\theta(\boldsymbol x_t,\boldsymbol z)$ 想要的不动点；有限网络一次前向近似不好，把估计喂回去就是一次迭代。训练-推理失配（exposure bias）视角：训练时 $\boldsymbol x_t$ 总是单个干净 token 的噪声版；推理时 $\boldsymbol x_t$ 由模型自己的预测构成、混着多个候选 token；self-conditioning 让模型在训练中见到这些 mixed states，与此一致，直接在 token 混合上训练也能找回相当一部分收益而不需第二次前向 [44]。

怎么做：训练时

$$\hat{\boldsymbol x}_1=D_t^\theta(\boldsymbol x_t,\boldsymbol z),\qquad \boldsymbol z=\begin{cases}\operatorname{sg}\!\big(D_t^\theta(\boldsymbol x_t,\varnothing)\big)&\text{以概率 }\tfrac12,\\ \varnothing&\text{否则};\end{cases}$$

$\operatorname{sg}$ 表示第二遍 loss 不回传第一遍预测。采样时 $\boldsymbol z$ 直接取上一扩散步的去噪预测，不增加网络评估数。固定点迭代 $\boldsymbol z^{(i+1)}=D_t^\theta(\boldsymbol x_t,\boldsymbol z^{(i)})$：标准采样每步只做一次更新（warm start，用上一步当更好初始化）；也有工作只在一个固定 $t$ 上循环（cold start，Figure 6）[65]。它还能当引导信号：$D_t^{g}(\boldsymbol x_t,\boldsymbol z)=D_t^\theta(\boldsymbol x_t,\varnothing)+\omega\,[D_t^\theta(\boldsymbol x_t,\boldsymbol z)-D_t^\theta(\boldsymbol x_t,\varnothing)]$，弱预测是无 $\boldsymbol z$，强预测是有 $\boldsymbol z$ [34,71,72]。

代价：训练要多一次前向（虽 stop-gradient），cold-start 采样要在每个 $t$ 反复前向；循环次数是新的超参。博客承认为什么 self-conditioning 在文本上的收益远大于其它模态仍是开放问题。一个实用缓解：把 cold-start 循环压进单次前向，可以得到一个不带 self-conditioning 但接近其质量的模型，这对 one/few-step 特别有用 [65]，也是后面 flow map 蒸馏的前置。

### 组件6：把流压成少步生成器——flow maps

是什么：学习 flow map $X_{s,t}(\boldsymbol x_s)$，它把 time $s$ 的状态直接送到同一条 ODE 上 time $t$ 的位置（有限区间跳转），而不是多次小 Euler 步。少步语言模型只有在 steps 降到个位数时才有实际延迟收益。

为什么需要：naive 地把 Euler 步迈大不行。瞬时 denoiser $D_s(\boldsymbol x_s)$ 按定义对许多可能序列做平均，朝它走一大步会产生一个不连贯的均值（Figure 7 左：一步 Euler 后四角 0%，样本都落在中心混合）；但连续流追踪确定性 ODE，所以可以学"沿 ODE 跨区间的直接跳转" [15,66]。反事实：拿掉 flow map 只加步长，样本塌到平均点；若流不是确定性的（比如直接在离散状态上做同样的事），这个 jump 就没有定义。

怎么做：flow map 有三种等价的蒸馏条件 [15]：Eulerian（在 $s,\boldsymbol x_s$ 上强制一个 PDE）[67]、Lagrangian（匹配对 $t$ 的时间导数）[66]、semigroup（有限跳的组合 $X_{u,t}\circ X_{s,u}=X_{s,t}$）[68]。图像上这些目标用平方误差回归速度或状态，Eulerian 目前经验最好 [67,69]。文本上更常用 semigroup [17,53]，以保留 §2 的分类优势：用 two-time denoiser $\delta_{s,t}$（$\delta_{s,s}=D_s$）[16,17,18] 表达

$$X_{s,t}(\boldsymbol x)=\frac{1-t}{1-s}\boldsymbol x+\frac{t-s}{1-s}\delta_{s,t}(\boldsymbol x),\qquad \delta_{s,t}(\boldsymbol x)=\int_s^t w_{s,t}(u)\,D_u\big(X_{s,u}(\boldsymbol x)\big)\,\mathrm{d}u,$$

权重 $w_{s,t}(u)>0$ 且积分为 1，所以 $\delta_{s,t}$ 是沿轨迹对瞬时 denoiser 的加权平均，对 one-hot 保持在概率 simplex $\Delta^{V-1}$ 上，词表嵌入亦然 [53]。在 semigroup 条件下每个长跳由两次短跳的凸混合监督：

$$\bar\delta_{s,t}=\gamma\,\delta_{s,u}(\boldsymbol x_s)+(1-\gamma)\,\delta_{u,t}\big(X_{s,u}(\boldsymbol x_s)\big),\qquad \gamma=\frac{(1-t)(u-s)}{(1-u)(t-s)}\in[0,1],$$

同样留在 simplex 上，因此对角去噪（$s=t$）与长跳蒸馏（$s<u<t$）都能直接用 cross-entropy 训练 [17]。实践上还要先去掉跨步 feedback——把 §5 的 cold-start 循环压进单次前向 [65]——才能蒸出强的 self-conditioned flow。

数字：Figure 7 的两词语言（240 个分层噪声样本，1 次调用）：Euler 一步四角各 0%，flow map 一步 60% New York / 40% Los Angeles、非法组合 0%。在标准 benchmark 上，随着 step budget 变小，基于 flow map 的 few-step 语言模型优于包括 discrete diffusion 在内的对手 [17,18,58]，已扩到 multi-billion 参数 [53,54,70]。但 Figure 8 给了一个诚实的反面：同一个噪声，图像 shortcut model 的一步样本与多步 ODE 在布局和主体上很接近、只在细节上差；文本 <span class="mark-entity">FMLM</span> 的一步与 1,024 步仍有不可忽略的差异（图中蓝字标出）[17]。

![Figure 7: one-step generation, Euler vs flow map](/img/beyond-the-words-a-continuous-view-of-language-generation/img_a775c1d647f6afa19b05875b548ec615eb5145e85c9eaad75c822049cb02cc17.png)

*图注：Figure 7 —— 两词语言、同样一次网络调用。左：Euler 一步把所有样本送到中心混合点，四角各 0%；右：flow map 一步得到 60% New York / 40% Los Angeles，非法组合 0%（240 个分层噪声样本）。*

代价：蒸馏链长（先 self-conditioning、再 compression、再 long-jump distillation），每一段都有自己的质量损失；one-step 文本仍明显偏离多步输出；"少步学生究竟该从老师那里学什么"（flow map 学 ODE 路径 vs distribution matching 学输出分布）被作者列为待比较的 open question [110]。

### 组件7：用梯度控制生成——guidance

是什么：在采样更新里注入条件信号，分两类：classifier-free guidance（弱/强预测外推）与 classifier guidance（在 update 里加分类器或奖励对 $\boldsymbol x$ 的梯度）[74,75]。

为什么需要：图像扩散靠 guidance 才能上高分辨率并精确匹配类别或文本 prompt。连续 LM 可以直接用同一套：生成在连续空间里，对 $\boldsymbol x$ 的梯度有定义。离散语言模型上这些技巧不能直接上——梯度往往 undefined 或 intractable，于是有大量工程化替代：给有限 token 编辑打分、重加权 categorical logits、采样候选后选择或强化 [76,77,78]。更重要的是奖励结构：语言奖励通常依赖整句上下文而非单个 token，连续模型的引导对全序列联合作用、保留这些全局依赖；离散的 factorized 生成很难做到。Figure 9 的两词玩具说明这一点：情感只在词对层面成立（not bad、very good 为正；not good、very bad 为负），单独看每个词都不预测奖励。

怎么做：CFG 为

$$f^{\mathrm g}(\boldsymbol x,t)=f^{\mathrm w}(\boldsymbol x,t)+\omega\,\big[f^{\mathrm s}(\boldsymbol x,t)-f^{\mathrm w}(\boldsymbol x,t)\big],$$

弱预测可以丢条件 [71]，也可以来自更弱模型 [72]；文本里弱模型可以是"去掉 self-conditioning 的自身预测" [34] 或"在中间隐状态上训练的小头" [73]。classifier guidance 为

$$f^{\mathrm g}(\boldsymbol x,t)=f^{\mathrm w}(\boldsymbol x,t)+\omega\,\nabla_{\boldsymbol x}\log p(y\mid \boldsymbol x)$$

[74]。两者都把生成拉向条件：以无条件 base score 为例，干净数据密度被倾斜为 $p_\omega(\boldsymbol x\mid c)\propto p(\boldsymbol x)\,p(c\mid \boldsymbol x)^\omega$ [75]。数字：两词玩具在 β=2、$t=0.50$ 时，联合引导把正向短语比例从 50% 提到 88%（四角 6/44/44/6），逐词独立重加权仍是 50%（Figure 9）。

![Figure 9: guidance on a global reward](/img/beyond-the-words-a-continuous-view-of-language-generation/img_04def96b97278bbcacd3f906c8f38c66c3b4dc006e04dd273497f91b717dbe00.png)

*图注：Figure 9 —— 两词语言上的全局奖励引导（β=2，$t=0.50$）。情感只在词对层面成立；四角份额 6% / 44% / 44% / 6%。联合引导把正向比例升到 88%，逐词分别重加权仍停在 50%。*

代价：需要连续表示与可微的奖励或分类器；$\omega$（或 β）拉大会有 off-distribution 与模式坍缩风险——博客只展示正向比例随 β 上升，未给多样性代价（这是分析者的补充疑问）。reward 要可微或近似可微；文本里"弱模型"的选择（无 self-conditioning vs 小头）本身是新设计选择。

### 组件8：什么算好文本——评测

是什么：图像有 FID [79]（生成图与真图在特征空间的距离）；文本没有公认的 FID。最常用的是 generative perplexity（<span class="mark-entity">gPPL</span>），用参考自回归模型（通常 GPT-2 Large）给生成序列打分 [80,81]，再配样本平均 unigram entropy，因为重复一个词能得到假低的 gPPL。

为什么需要：gPPL 低不等于好，它可以是多样性低——token 级或句子/子序列级。博客给了一个精确的分解：per-token KL 散度拆成两项，

$$\frac{1}{L}\operatorname{KL}\big(q\,\|\,p_{\mathrm{ref}}\big)=\log\mathrm{gPPL}(q)-\frac{1}{L}H(q),$$

其中 $H(q)$ 是采样器自身分布的熵，unigram entropy 只是 stand-in；perplexity 与 entropy 正是这两项。于是"把最可能的句子重复一遍"同时压低 gPPL 与 unigram entropy：Figure 10 的 scorecard 里，参考样本 1.17 / 1.70，重复最可能句 1.12 / 1.56——两个分数都"更好"，文本更差。

怎么做（社区的三层补救）：① 比较 frontier 曲线而不是单点：一条 generative frontier 把某方法在采样超参（温度、步数、注入噪声）上的 gPPL-entropy 点连成曲线，按曲线对比或在匹配 entropy 下比 [43,82]；② 序列级特征距离：MAUVE [85]、gradient-moment distance [86]、energy distance [87]、SOL [84]，用整句特征比较生成与真实文本，实验显示其中若干会惩罚 parameter-free samplers [83]；③ 下游任务：生成程序并执行（TinyGSM [88,89]）、Sudoku 这类有全局一致解的谜题。但 frontier 也有盲区：无训练参数的 sampler 偏好高频 token、周期性重复/模板/拷贝，可以拿到 SOTA gPPL 且熵接近数据、文本不连贯 [83]；反复生成同一条连贯序列也能得类似好分数 [84]。

代价：文本质量没有单一指标；现有指标要么可被 gaming，要么只覆盖一个层面；能检出 coherence 与 diversity 失败、跨采样设置与人工判断一致、并反映下游任务的"标准指标集"仍是 open direction。这直接限制了 few-step 与蒸馏结论的强度：用 gPPL 说"学生接近老师"，可能只是学生学到了重复参考模型喜欢的东西。

**Figure 10 的 scorecard（原文 Table）**

| Sampler | Example outputs | gPPL | Mean unigram entropy (nats) |
|---|---|---|---|
| Sample from the reference | The dog chased the cat. The cat climbed onto a roof. The dog barked from the yard. | 1.17 | 1.70 |
| Repeat the most likely sentence | The dog chased the cat. The dog chased the cat. The dog chased the cat. | 1.12 | 1.56 |

### 组件之间怎么连

拿押韵对句 "so I was smitten." 走一遍端到端（$L=4$ 个 token，嵌入维度 $d$，词表 $V$）：

1. **分词与表示**：4 个 token 查嵌入表 $E\in\mathbb{R}^{d\times V}$ 得到 $x_1\in\mathbb{R}^{4\times d}$（若用 one-hot 则是 $\mathbb{R}^{4\times V}$）。训练时采 $t$（或每位置 $\tau^\ell$）与 $\boldsymbol x_0\sim\mathcal{N}(0,\sigma^2 I)$，构造 $\boldsymbol x_t$。
2. **去噪器**：网络输出每位置 $V$ 维 logits，softmax 得后验 $P\in\Delta^{V-1}$，取期望嵌入得 $D_t(\boldsymbol x_t)\in\mathbb{R}^{4\times d}$。开 self-conditioning 时，第二输入 $\boldsymbol z\in\mathbb{R}^{4\times d}$ 来自上一扩散步（warm）或同 $t$ 的上一次迭代（cold）；训练时有一半概率用 $\operatorname{sg}$ 的第一遍估计。
3. **训练损失**：对角 $s=t$ 的位置用 cross-entropy（后验对真 token）；长跳用 semigroup 混合 $\bar\delta$ 的 CE；$\boldsymbol\tau$ 的采样分布决定"哪个位置先干净"。这正是三次调用里 rhyme-first 与 rhyme-last 差别的来源。
4. **采样路径**：从 $\boldsymbol x_0$ 出发，按 $\boldsymbol\tau(t)$ 从 $t=0$ 走到 1；每步算速度 $b_t$ 或用 flow map $X_{s,t}$ 直接跳；guidance 在这一步改速度场 $f^{\mathrm g}$ 或加奖励梯度。若是 few-step 学生，跳过中间步，直接 $X_{0,1}$。
5. **解码与评价**：$t=1$ 得到连续向量，映回 token（最近嵌入或后验 argmax）；评价用 gPPL+entropy frontier，押韵玩具用"是否 valid line"（3000 个噪声上的比例）。

端到端张量形状：$\boldsymbol x_t$ 为 $L\times d$，logits 与后验为 $L\times V$，$\boldsymbol z$ 与 $\delta_{s,t}$ 为 $L\times d$；每步一次网络调用（cold-start 会变多次）。

### 关键公式与推导

**（1）概率流 ODE 与 velocity（Part I，原式 $\dot{\boldsymbol x}_t=(D_t(\boldsymbol x_t)-\boldsymbol x_t)/(1-t)$）**

$$\dot{\boldsymbol x}_t=\frac{D_t(\boldsymbol x_t)-\boldsymbol x_t}{1-t},\qquad b_t(\boldsymbol x)=\frac{D_t(\boldsymbol x)-\boldsymbol x}{1-t}.$$

$D_t(\boldsymbol x)=\mathbb{E}[\boldsymbol x_1\mid \boldsymbol x_t=\boldsymbol x]$ 是无条件去噪器；$\boldsymbol x_t=(1-t)\boldsymbol x_0+t\boldsymbol x_1$。推导（分析者）：已知 $\boldsymbol x_1$ 时，直线路径对 $t$ 的导数是 $\boldsymbol x_1-\boldsymbol x_0=(\boldsymbol x_1-\boldsymbol x_t)/(1-t)$；把未知的 $\boldsymbol x_1$ 换成条件期望 $D_t$，就得到最优速度 $b_t$。分母 $1-t$ 在 $t\to1$ 时放大，因为剩余噪声幅度 $(1-t)$ 在变小、要跨同样的距离需要更大的速度。

> 人话：网络不直接猜终点，而是猜"现在往干净数据走，速度该多大"；把条件期望当终点代进直线速度，就是这条 ODE。

**（2）分类式去噪器（§2，原式 $D_t(\boldsymbol x)^\ell=\sum_k\mathbb{P}(\cdot)\boldsymbol e_k$）**

$$D_t(\boldsymbol x)^\ell=\sum_{k=1}^{V}\mathbb{P}\big(\boldsymbol x_1^\ell=\boldsymbol e_k\mid \boldsymbol x_t=\boldsymbol x\big)\,\boldsymbol e_k .$$

符号：$\ell$ 是位置；$\boldsymbol e_k$ 是第 $k$ 个词表向量；$V$ 是词表大小。推导：位置 $\ell$ 的干净向量只可能取 $\{\boldsymbol e_1,\dots,\boldsymbol e_V\}$ 之一，条件期望按后验加权即得。网络要学的因此是每位置一个 $V$ 类分类问题，但输出向量场仍是连续的。

> 人话：先分类（每个词多大可能），再把这些词向量按概率加权平均——结果落在词向量凸包里的一点，而不是某个具体词。

**（3）CE 与 SE 的 logit 梯度（§2）**

$$\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{CE}}=\boldsymbol p-\boldsymbol y,\qquad \nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{SE}}=2\big(\operatorname{diag}(\boldsymbol p)-\boldsymbol p\boldsymbol p^{\top}\big)(\boldsymbol p-\boldsymbol y).$$

推导（分析者）：$\boldsymbol p=\mathrm{softmax}(\boldsymbol z)$，$\mathcal{L}_{\mathrm{SE}}=\lVert\boldsymbol p-\boldsymbol y\rVert_2^2$，链式法则乘 softmax Jacobian $\partial\boldsymbol p/\partial\boldsymbol z=\operatorname{diag}(\boldsymbol p)-\boldsymbol p\boldsymbol p^{\top}$。uniform 初始化时 $\boldsymbol p=\frac{1}{V}\mathbf 1$，Jacobian 化为 $\frac{1}{V}I-\frac{1}{V^2}\mathbf 1\mathbf 1^\top$；因 $\mathbf 1^\top(\boldsymbol p-\boldsymbol y)=0$，得 $\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{SE}}=\frac{2}{V}\nabla_{\boldsymbol z}\mathcal{L}_{\mathrm{CE}}$。V=50,000 时就是 1/25,000。

> 人话：两种损失的最优点相同，但 squared error 的梯度先经过 softmax 的斜率再传；初始时每个 token 概率都是 $1/V$，这个斜率把梯度压成 1/25,000，正确 token 几乎收不到信号。

**（4）token cliff 概率（§3）**

$$\mathbb{P}\big(\operatorname*{arg\,max}_j x_t^j=k\big)=\int\varphi(z)\,\Phi(z+a)^{V-1}\,\mathrm{d}z,\qquad a=\frac{t}{(1-t)\sigma}.$$

推导（分析者）：$\boldsymbol x_0\sim\mathcal{N}(0,\sigma^2 I)$ 时，信号坐标 $x_t^k=t+(1-t)x_0^k\sim\mathcal{N}(t,(1-t)^2\sigma^2)$，其余 $V-1$ 个坐标 $x_t^j=(1-t)x_0^j\sim\mathcal{N}(0,(1-t)^2\sigma^2)$。同时除以 $(1-t)\sigma$ 后，信号均值是 $a$、所有坐标方差为 1；给定噪声最大值 $z$（标准正态），信号超过它的概率是 $\Phi(z+a)$，全部 $V-1$ 个都被超过的概率是 $\Phi(z+a)^{V-1}$，再对 $z$ 的密度 $\varphi(z)$ 积分。$V-1$ 个标准正态的最大值集中在 $\sqrt{2\ln V}$ 附近；$V$ 越大，阈值相对越大、过渡相对越窄。

> 人话：$t$ 要让信号坐标的均值超过约 $\sqrt{2\ln V}$ 个标准差（V=5 万时 4.65），否则 5 万个噪声坐标里总有一个把它盖住；跨过门槛后，几乎在一小段 $t$ 里从猜不中变成全猜中——这就是 cliff，也是"在 $t$ 上均匀分配采样步很浪费"的原因。

**（5）多时间插值（§4）**

$$\boldsymbol x^\ell_{\boldsymbol\tau}=(1-\tau^\ell)\boldsymbol x_0^\ell+\tau^\ell\boldsymbol x_1^\ell,\qquad \boldsymbol\tau\in[0,1]^L .$$

推导：把共享的 $t$ 换成每位置独立的 $\tau^\ell$，每个位置仍走一条从噪声到干净的直线，但速度不同。采样就是选一条从 $\mathbf 0$ 到 $\mathbf 1$ 的路径 $\boldsymbol\tau(t)$：共享时间是走对角线（所有位置同步）；逐位置推进是沿坐标轴走；块状是斜着走。精确 denoiser 加精确积分下，不同 fixed admissible 路径得到同一目标联合分布；有限网络下路径决定哪些子问题难学。

> 人话：给每个词一个自己的"现在干净到什么程度"的钟，生成顺序就变成了路径形状——先定韵脚就是把那口钟先拨到 1。

**（6）self-conditioning 与不动点（§5）**

$$\hat{\boldsymbol x}_1=D_t^\theta(\boldsymbol x_t,\boldsymbol z),\quad \boldsymbol z=\begin{cases}\operatorname{sg}\!\big(D_t^\theta(\boldsymbol x_t,\varnothing)\big)&\text{以概率 }\tfrac12,\\ \varnothing&\text{否则};\end{cases}\qquad \boldsymbol z^{(i+1)}=D_t^\theta\big(\boldsymbol x_t,\boldsymbol z^{(i)}\big).$$

推导：训练时 $\boldsymbol z$ 有两半概率取空或取第一遍的 stop-gradient 估计（第二遍 loss 不回传第一遍）；理想去噪器 $D_t^\star$ 在 $\boldsymbol z=D_t^\star$ 处是映射 $\boldsymbol z\mapsto D_t^\theta(\boldsymbol x_t,\boldsymbol z)$ 的不动点，采样时从上一时刻的预测出发（warm start）或同 $t$ 反复迭代（cold start）。

> 人话：训练时一半概率让网络先"自己猜一遍"再带着草稿猜；采样时拿上一时刻或上一次的草稿当 $\boldsymbol z$，相当于同一个去噪器在原地迭代逼近不动点。

**（7）flow map 与 semigroup 混合（§6）**

$$X_{s,t}(\boldsymbol x)=\frac{1-t}{1-s}\boldsymbol x+\frac{t-s}{1-s}\delta_{s,t}(\boldsymbol x),\qquad \delta_{s,t}(\boldsymbol x)=\int_s^t w_{s,t}(u)\,D_u\big(X_{s,u}(\boldsymbol x)\big)\,\mathrm{d}u ;$$

$$\bar\delta_{s,t}=\gamma\,\delta_{s,u}(\boldsymbol x_s)+(1-\gamma)\,\delta_{u,t}\big(X_{s,u}(\boldsymbol x_s)\big),\qquad \gamma=\frac{(1-t)(u-s)}{(1-u)(t-s)} .$$

推导（分析者）：把 semigroup 条件 $X_{u,t}\circ X_{s,u}=X_{s,t}$ 代入 $X$ 的线性插值参数化，记 $X_{s,u}=\frac{1-u}{1-s}\boldsymbol x+\frac{u-s}{1-s}\delta_{s,u}$，则

$$X_{u,t}(X_{s,u})=\frac{1-t}{1-s}\boldsymbol x+\frac{(1-t)(u-s)}{(1-u)(1-s)}\delta_{s,u}+\frac{t-u}{1-u}\delta_{u,t}.$$

与 $X_{s,t}=\frac{1-t}{1-s}\boldsymbol x+\frac{t-s}{1-s}\delta_{s,t}$ 对比 $\delta_{s,t}$ 的系数，得 $\delta_{s,t}=\gamma\delta_{s,u}+(1-\gamma)\delta_{u,t}$，其中 $\gamma=\frac{(1-t)(u-s)}{(1-u)(t-s)}$，非负且与 $1-\gamma$ 之和为 1。$w_{s,t}(u)$ 正且积分为 1，所以 $\delta_{s,t}$ 是沿轨迹对瞬时 denoiser 的加权平均，对 one-hot 保持在 simplex $\Delta^{V-1}$ 上 [53]。

> 人话：长跳的目标是"沿路各时刻去噪器估计的加权平均"；训练长跳时不直接监督它，而是让两次短跳的凸组合当目标——组合还在同一 simplex 上，所以 long jump 也能用 cross-entropy 学。

**（8）gPPL 的 KL 分解（§8）**

$$\mathrm{gPPL}(q)=\exp\Big(\mathbb{E}_{w\sim q}\Big[-\frac{1}{L}\sum_{\ell=1}^{L}\log p_{\mathrm{ref}}\big(w^\ell\mid w^{<\ell}\big)\Big]\Big),\qquad \frac{1}{L}\operatorname{KL}\big(q\,\|\,p_{\mathrm{ref}}\big)=\log\mathrm{gPPL}(q)-\frac{1}{L}H(q).$$

符号：$q$ 是采样器分布，$w$ 是它生成的序列，$p_{\mathrm{ref}}$ 是参考 AR 模型，$H(q)$ 是 $q$ 的熵（用 unigram entropy 作 stand-in）。推导：按定义 $\frac1L\operatorname{KL}(q\|p_{\mathrm{ref}})=\frac1L\mathbb{E}_q\log\frac{q}{p_{\mathrm{ref}}}=\frac1L\mathbb{E}_q[\log q]-\frac1L\mathbb{E}_q[\log p_{\mathrm{ref}}]=-\frac1L H(q)+\log\mathrm{gPPL}(q)$。因此 gPPL 降、熵也降时 KL 不一定降——重复一个高概率句子就能让两个分数同时"变好"。

> 人话：gPPL 只测"参考模型觉不觉得你像它"，不测"你是不是在重复"；把它和熵分开看，才知道 KL 有没有真的变小。

---

## 4️⃣ 实验部分怎么读


这一篇没有训练新模型。它的"实验"是 11 个自包含的交互式玩具，加上从文献摘来的数字与作者手工汇总的规模表。下面把每类证据的设置、能支持到哪里、以及哪里没对齐分开看。

### 实验设置

* **交互式玩具实验（Figure 1–11 与 2 张表）**：每个都是自包含 HTML，可用 URL 参数固定状态（如 `?loss=se|ce&norm=free|fixed&steps=n&static=1`、`?v=50000&n=10&schedule=linear`、`?clocks=rhyme&n=3&seed=1&call=3`）。固定种子或分层抽样；截图对应的参数都写在图注里。
* **文献结果**：Plaid 的 64× 训练算力、RePlaid 的 20×、flow-map 随步预算缩小优于 discrete diffusion 等，来自本文引用的原论文，不是这篇博客重跑。
* **规模汇总（Figure 11，含表视图）**：作者手工汇总的 12 个模型的参数与词元数；"about" 是据训练设置或算力的估计，"under" 是上界；adapted 模型的词元数是 continued-training tokens，不含预训练。

### 核心结果

| 要检验的问题 | 设置（参数） | 观察 | 原文位置 |
|---|---|---|---|
| 联合学 embedding 会塌缩吗 | 6 token、二维表、squared error、free norm、step 37 | 六个 token 一点；SE 0.00 / CE 1.79 | Figure 1 |
| CE 与 SE 的 logit 梯度差多少 | uniform 初始化、V=50,000 | $\nabla_{\mathrm{SE}}=\frac{2}{V}\nabla_{\mathrm{CE}}$，即 1/25,000 | §2、Figure 3 |
| token cliff 占多宽 | V=50,000、10 步、linear | 5%→95% 在 14% 步内 | Figure 4 |
| 生成顺序影响有效率吗 | 押韵对句、3 次调用、3000 个噪声 | shared 96%、rhyme-first 100%、rhyme-last 83% | Figure 5 |
| 一步 Euler vs flow map | 两词语言、1 次调用、240 样本 | Euler 四角 0%；flow map 60/40、非法 0% | Figure 7 |
| 联合 vs 逐词引导 | 两词情感、β=2、$t=0.50$ | 88% vs 50% | Figure 9 |
| gPPL 能被重复骗吗 | 参考样本 vs 重复最可能句 | 1.17/1.70 → 1.12/1.56 | Figure 10 |

**规模汇总（Figure 11 表视图；tokens 为训练词元，adapted 不含预训练）**

| 模型 | 参数 | 词元 | 初始化 |
|---|---|---|---|
| Plaid | 1.3B | 314B | from scratch |
| RePlaid | 1.7B | about 524B | from scratch |
| Scaling CFM | 1.7B | 2.1T | from scratch |
| Cola DLM | 1.8B | about 185B | from scratch |
| PLM | 1.3B, 3B | 300B | from scratch |
| FLUNG | 8B | about 1T | from scratch |
| SSD-2 | 13B | 38B | OPT |
| TESS 2 | 7B | 45B | Mistral-7B |
| Sigma | 3B, 8B | 300B | Nemotron-Labs-Diffusion |
| Lafa | 0.5B, 7B, 8B | under 30B | Qwen2.5/3 |
| DSL-LLaDA | 8B | about 66M | LLaDA |
| LLaCO | 8B | about 1.7B | Nemotron-Labs-Diffusion-8B |

从零训练的六个模型落在 1.3–8B 参数、185B–2.1T 词元；adapted 模型最高到 13B，6 个里有 5 个 continued tokens ≤45B（这就解释了它们的词元数为什么看起来那么小）。正文另给两条算力倍数：<span class="mark-entity">Plaid</span> 要约 <span class="mark-number">64×</span> AR 基线的训练算力才能匹配 likelihood，<span class="mark-entity">RePlaid</span> 把差距缩到约 20× 且与 discrete diffusion 同 scaling 率 [64]；作者同时写清：RePlaid 计算范围之外没有保持数据、初始化、目标不变的受控对比。

### 消融与公平性

* **每个交互图只动一个轴**：表示（F1）、目标（F3 的梯度比较）、日程（F4）、顺序（F5）、步数（F7）、引导（F9）、指标（F10）。这是它们能支持"机制归因"而不是"相关性"的原因——但只在这些玩具世界成立。
* **玩具统计没有误差条**：F5 的 96/100/83% 是 3000 个起始噪声上的比例（页面代码里 `SAMPLES=3000`）；F7 是 240 个分层样本；F1 是 37 步收敛。作者没有报告多 seed 方差，也没有在小 Transformer 上重做这些对照（未测）。
* **文献数字不同源**：Plaid/RePlaid 的算力倍数是各自论文里与自家 AR 基线的受控对照；flow-map 优于 discrete diffusion 的结论跨不同 benchmark 与预算；Sigma-8B 与 Lafa 的 token 数不在同一预训练预算下。把这些数字放在一张表里读时要记住它们不是一次实验。
* **gPPL 的批评是存在性反例**：Figure 10 是构造的 scorecard（同一句最可能的话重复三遍），不是对某个模型的评测；它能证明"gPPL+unigram entropy 可被重复骗"，不能证明"所有连续 LM 的 gPPL 都虚高"。

### 训练细节

无新模型训练，作者也未给统一的训练超参、数据或算力（因为没有统一模型）。交互页面的可复现参数就是 URL 查询串与种子（例如 clocks 的 `seed=1`、embedding 的 `steps=2000` 跑满到 step 37）；开问题一节明确承认多数设计选择目前只在较小规模、逐个地被研究。

---

## 5️⃣ 学术评价


**优点：**

1. **结构把"设计空间"变成八个可检验的接缝**：每个设计选择都落到机制、公式、一个可调参数的玩具和一组数字，而不是文献流水账。最硬的是两处可手算的算术：$2/V$ 的梯度因子与 $\sqrt{2\ln V}$ 的阈值；它们对"为什么必须用分类式去噪、为什么日程要改"给出了能反驳的解释。
2. **玩具实验挑得准**：Figure 5 的 100/96/83 与 Figure 7 的 0%→60/40 各自只改一个变量（顺序、跳转目标），是机制归因级的对照；Figure 9 把"全局奖励"的失败具体化为 50% vs 88%。这比一句"异步顺序更好"有信息量得多。
3. **对评测的批评是建设性的**：KL 恒等式加 scorecard（<span class="mark-number">1.12 vs 1.17</span>）证明单点 gPPL 有洞，然后给三层补救（frontier、序列级距离、下游任务），也自己指出 frontier 的盲区（parameter-free sampler 拿 SOTA gPPL）。
4. **作者把不确定的地方明说**：self-conditioning 文本增益为何更大、顺序能否学、少步学生学什么、后训练与推理，都列为 open；也承认多数设计只在小规模逐个研究、RePlaid 之外缺受控规模对照。这些不是客套，因为每条都能在正文找到具体的缺证据点。
5. **不喊"连续优于离散"的口号**：在 flow map 少步预算、梯度引导全局奖励、continuous latent 这些地方解释了离散方法的工程化难处，同时把 one-step 文本与 1,024 步的差异（Figure 8）摆出来。

**局限：**

1. **规模外推缺位**：全部机制结论来自 1 token、2 词、4 token 的玩具；正文没有报告在小规模 Transformer 上重复这些对照的结果（作者自己也说多数设计选择是 small scale）。这些图能证明"机制存在"，不能证明"在真实模型里值得这样做"。
2. **没有统一基准**：八个设计选择的收益无法相加，博客结尾说现在需要的是"unified recipe"；读者因此无法从文中得出"连续 LM 离 AR 还差多远"的判断，只能拿到分散的文献数字。
3. **规模对比受控性有限**：RePlaid 的 20× 只在自家对照成立，Plaid 的 64× 来自早年架构；不同模型的 data/init/objective 不一致，Figure 11 的 token 数是 about 估计且 adapted 不含预训练。
4. **评测章节没有提出新指标**："标准 metrics 集"仍是 open direction，后面 few-step 的优越性只能用现有（可被 gaming 的）指标说明。
5. **交互图数字不是论文表格**：静态截图依赖参数（本文都注明了），没有误差条或多 seed；Figure 5 的 100% 是 3000 个噪声上的观察，不是对所有文本的定理。
6. **作者承认的 open 问题本身就是局限**：post-training（RL 需要 likelihood ratio，连续生成器难算）、reasoning（是否迁移到开放式数学/代码未知）、variable length 与 prompting 尚缺大规模方案。

> [!ed-warning] 证据强度的真正边界
> 这篇博客的机制证据全部来自 1 token、2 词、4 token 的玩具和交互页面的静帧，规模一栏又是作者手汇的异源数字；除 RePlaid 的 20× 之外，没有同数据、同初始化、同目标的受控对照。它说明了机制存在，还不能说明在 1B 级模型上照这套配方训练值得。

### 与相邻工作的位置

| 相邻工作 | 本文如何定位 / 关系 |
|---|---|
| Tang et al., *A Survey on Continuous Diffusion and Flow Language Models* (2026) | 配套综述，系统文献覆盖；本篇是它的"图像扩散直觉"主题化交互讲解，不重复综述的枚举 |
| Lee et al., FMLM / Async Flow Map LMs [17,51] | Figure 8 的文本 flow map 样本来自 FMLM；§4 的异步顺序蒸馏含义就以异步 flow map 工作为例 |
| Plaid / RePlaid [30,64] | 规模与算力差距的主证据：64× → 20×；RePlaid 是"超出其算力范围后缺受控对比"的边界 |
| LangFlow / ELF / Lafa / Sigma-8B [29,34,53,54] | 表示与规模路线的坐标：LangFlow 连续对离散、ELF 嵌入流、Lafa/Sigma adapted 规模 |
| SSD-LM / TESS [20,21] | simplex 与自条件的早期代表（§1 表示、§5 self-conditioning） |
| Discrete diffusion | 对照类：梯度引导、连续 reward、joint sequence guidance 在离散端通常要工程化；flow map 在少步预算下的比较对象 [17,18,58] |

---

## 6️⃣ 局限与可扩展方向


* **"八条设计选择可以叠加成统一配方"**：全文的隐含假设。改哪个变量——在同一 1–3B 模型、同一训练预算下逐项开关（表示 one-hot/embedding；目标 CE/SE；日程 linear/adapted；顺序 shared/learned；self-conditioning 开/关；flow map 跳数；guidance）；看什么指标——gPPL-entropy frontier、下游任务、延迟-质量曲线；什么结果推翻它——组合收益远低于单轴之和，或某些轴（如异步顺序）在大规模下被其它轴吞掉。
* **"学出来的顺序优于手工启发式"**：改哪个变量——learned scheduler vs confidence/entropy heuristic vs left-to-right/blockwise 固定，在相同调用次数下比；看什么指标——同样质量所需的网络调用数与延迟；什么结果推翻——learned 不超过调好的 heuristic（作者已指出现有 adaptive 多是手工启发式）。
* **"少步学生该学路径还是分布"**：改哪个变量——flow map（路径监督）vs distribution matching，同 teacher、同采样预算、同评测；看什么指标——coherence+diversity（frontier、MAUVE/SOL）与下游表现；什么结果推翻——distribution matching 在同预算下追上或超过 flow map，说明"路径"不是必要监督。
* **"表示与块大小存在交互"**：来自 Open problems 的 Lafa 观点。改哪个变量——表示（embedding/one-hot/latent）× block size（full / blockwise / token-by-token）在同一训练预算下网格；看什么指标——质量、延迟、draft-check 的收益；什么结果推翻——最优 block size 不随表示变，或表示定了之后 block 没有额外收益。
* **"评测可以被统一"**：改哪个变量——候选指标（frontier、MAUVE、SOL、下游 TinyGSM/Sudoku）在相同采样器集合（含 parameter-free/重复/模板基线）上对比人工评分；看什么指标——对失败模式的检出率与人类排序一致性；什么结果推翻——没有指标集能同时惩罚重复/模板并预测下游表现（那就只能用任务评测或人工评估替代）。
* **"后训练能迁移"**：改哪个变量——likelihood-free 的 flow-map reward gradient vs 学 likelihood vs 随机采样器，同 base、同 reward；看什么指标——instruction following / reasoning 得分、算力、样本效率；什么结果推翻——连续生成器的后训练成本或质量长期不匹配 AR，则"continuous LM 可替代 AR"在应用层不成立。

---

## 7️⃣ 最后总结


这篇博客的贡献不是给出一个新模型，而是一张"把图像扩散搬到语言"的接缝地图：表示、目标、日程、顺序、循环、蒸馏、引导、评测，每一处都给出一个可以观察的差别和一组数字。我认为它最值钱的是把两件常被当作工程细节的事变成了可算的命题——softmax 后验下 squared error 的梯度被 $2/V$ 压掉，one-hot 的 argmax 恢复在 $\sqrt{2\ln V}$ 处有 cliff；<span class="mark-strong">这两个算术支撑了"语言要按分类与可分性的几何来设计"这一立场</span>。它最薄的地方是规模：除了 RePlaid 的 20× 对照，读者得到的是散落在不同数据、初始化与目标下的 token 数，和一组 1/2/4 token 的玩具，所以"这套配方能训练出与 AR 同质量的大模型"仍是未证的主张。读它最好的方式，是把它当成一份可执行的实验清单——§6 的每个方向都能直接改一个变量去测——而不是当作连续 LM 已经成熟的证据。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 语言没有天然连续几何：表示（one-hot/binary/embedding/encoder）决定维度、距离、噪声破坏与解码误差；嵌入联合训练会塌缩（step 37、SE 0.00），one-hot 有 $\sqrt{2\ln V}$ 的 token cliff（5%→95% 占 14% 步）。
> 2. 去噪器按分类学：$D_t$ 是后验加权嵌入，CE 的 logit 梯度在 uniform 下是 SE 的 $V/2$ 倍（V=50,000 → 25,000×），所以语言要 softmax 后验而不是平方误差回归。
> 3. 时间可设计：逐位置 $\tau^\ell$ 把生成顺序写成路径（押韵句 3 次调用：rhyme-first 100% vs shared 96% vs rhyme-last 83%），flow map 学有限跳（一步 Euler 四角 0% vs flow map 60/40）；评测（gPPL 可被重复刷到 1.12）与后训练/规模仍是缺口。
