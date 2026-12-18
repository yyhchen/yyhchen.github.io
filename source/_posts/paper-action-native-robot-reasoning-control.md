---
title: "Paper精读｜π1: Action-Native Pre-Training for Long-Horizon Reasoning and Dexterous Control"
date: '2026-12-18T14:45:00+08:00'
updated: '2026-12-18T14:51:32+08:00'
paper_reading: true
tags:
  - Paper精读
  - 具身智能
  - 机器人
  - VLA
categories: [多模态与具身智能, Paper]
banner_img: /img/action-native-robot-reasoning-control/img_82ee16f4259ec03f471f090d2a8ab1cbaa2b8097b6b61aa9d8b900fc1b49a5a2.png
excerpt: "Physical Intelligence 的 π1 不从现成 VLM 改造，而是用纯语言模型 Qwen3-8B 加从零训练的视觉编码器，把动作与未来视频放进同一轮预训练，推理按 1–2 秒与 250 毫秒两档分层；8 个未见环境 300+ 任务上，50% 任务地平线从 π0.7 的 39 秒推到 6 分 53 秒（10.6 倍），吞吐 30.6 次成功/小时。"
math: true
---

# Paper精读｜π1: Action-Native Pre-Training for Long-Horizon Reasoning and Dexterous Control

> [!abstract] 一句话结论
> Physical Intelligence 的 <span class="mark-entity">π1</span> 不从现成 VLM 改造，而是拿纯语言模型 Qwen3-8B 加一个从零训练的视觉编码器，把动作与未来视频放进同一轮预训练（action-native），推理时按 1–2 秒与 250 毫秒两档节奏分层地想；在 8 个训练未见环境、300+ 个任务上，它把 50% 任务进度对应的物理任务地平线从 π0.7 的 <span class="mark-number">39 秒</span> 推到 <span class="mark-number">6 分 53 秒</span>（约 10.6 倍），吞吐 <span class="mark-number">30.6 次成功/小时</span>，同时以 8B 参数在 56 个 VLM benchmark 上排第五。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：π1: Action-Native Pre-Training for Long-Horizon Reasoning and Dexterous Control
> - **alphaXiv**：[https://www.alphaxiv.org/abs/2612.action-native-robot-reasoning-control](https://www.alphaxiv.org/abs/2612.action-native-robot-reasoning-control)（Physical Intelligence 技术报告，无 arXiv 编号）
> - **原文**：[https://pi.website/pi1](https://pi.website/pi1)
> - **作者**：Physical Intelligence（贡献者按字母序，两百余人，未标单一通讯作者）
> - **机构**：Physical Intelligence
> - **日期**：2026-12-17
> - **阅读范围**：正文 §1–§6、Table 1–2、Fig. 1–17 的图注与正文引用、参考文献部分条目；PDF 共 33 页、无附录；Fig. 3/4/7/11/13/17 做了图像验收

---

## 1️⃣ 论文想解决什么问题

这一节要说清：为什么“会做单个技能”和“能完成 20 分钟、100 步的任务”之间隔着的不是规模，而是长 prompt 的解析、跨步骤的状态记忆、以及动作层的推理与恢复。

机器人做单个技能已经不稀奇：折衬衫、削蔬菜、划火柴，甚至开挖机都做出来了。要成为通用的机器人基础模型，它得把这些技能串成长任务——收拾一整间公寓、做一顿没见过的饭、按技术规格组装电子件。这类任务提出的要求不同：读很长很细的 prompt（“把红色与蓝色胶带卷并排平放在右后方的浅盒里，把泡沫袋平铺在上面，再把盒盖折下来封好”）、在几十上百步里记得抽屉是否还开着、剪刀是否已被拿走、失手时重新想“怎么做”。

主流 VLA 走两条路：在现成 VLM 上加机器人数据微调，或在机器人、网页视频、其他数据上共训。论文要问的是：<span class="mark-strong">这种事后适配是否足以把常识与灵巧紧密耦合</span>。它担心的不是某个模块的性能，而是起点——VLM 的视觉编码器为图像-文本对比与 caption 训练，学到的特征偏向“图里是什么”，接触、深度、夹爪状态这些控制真正要的量不在它的目标里；语言侧的常识与物理动作之间只隔着一层很薄的适配。

第二处失效在推理的粒度。已有带推理的机器人模型（Embodied CoT、π0.7 一类）通常只输出子任务级命令，把物理动作留给低层策略；常识于是只决定“做什么”，不决定“怎么做”：它说不出“把扁平的量角器滑到桌沿再抓”，也说不出“用另一只手压住文件夹再合上”。而长时程任务的失败大多发生在“怎么做”里——Fig. 9 的画面很具体：物体滑脱后重新抓、两个子任务互相挡路时调换顺序。

贯穿全文的例子是 Fig. 4 的 tidy the bench：“put the teal screwdriver and the mini hacksaw in the gray tray, then close the open top-left drawer”。锯子拿起来之后，模型得先确认它已经 grasped and lifted clear of the bench，把记忆从 on bench 改成 held above the bench，核对灰盘还在可及范围、夹爪空着，才决定 put hacksaw in tray；放进盘子的那几秒又得靠 motion-level 推理决定右手爪怎么合。π0.7 式栈在这一步只有一个子任务命令和一个吃示教动作的低层策略——锯子滑掉以后，它没有地方重新核对“抓住了吗”。

现有修补各自只补一段：给 VLA 接一个 VLM planner，只到“做什么”；用视频扩散 backbone 当 world model（语言经冻结文本编码器进入、动作与未来帧一起去噪），推理代价高；用大 VLM 出关键点或 value map，还要外部 planner 转成动作；<span class="mark-entity">EgoLAP</span> 把 motion-level 推理用在自中心人类视频上，没进机器人策略的推理链；π0.7 用质量/速度/错误元数据做条件，推理仍只到子任务。

π1 要回答的三个问题：（1）动作原生的联合预训练，比拿现成 VLM 微调多给多少？（→ §3 组件1–2、§4 消融）（2）视频预测与优势条件各占什么位置，拿掉会怎样？（→ §3 组件4–5、§4 消融）（3）推理该细到哪一层、以什么频率跑，才能把长时程任务的地平线拉长？（→ §3 组件6、§4 核心结果）

---

## 2️⃣ 核心洞察

![Figure 3: Overview of the π1 model architecture](/img/action-native-robot-reasoning-control/img_82ee16f4259ec03f471f090d2a8ab1cbaa2b8097b6b61aa9d8b900fc1b49a5a2.png)

*图注：Figure 3 —— 架构总览：VLM 主干读入任务 prompt、多视角观测历史、metadata 与 advantage 条件，task-level 与 motion-level 推理以文本产出，生成专家用 flow matching 出连续动作块；训练时同一专家还要预测离散动作 token 与未来视频潜变量，价值专家现场算 advantage，视频只在训练时生成。*

> [!important] 三条核心洞察
> 1. **动作是第三类模态，不是 VLM 上的一个头**：π1 的起点是一个纯语言模型（Qwen3-8B）加一个从零训练的 ViT-g/16，同一轮预训练里同时学视觉-语言、动作块与未来视频，动作从第一天就参与表示学习。最贵的对照是 “Qwen3-VL base”：换成同尺寸、已训好的 Qwen3-VL 初始化，其余（视频共训、RL、多层推理）全部保留，短任务进度从 <span class="mark-number">83%</span> 掉到 <span class="mark-number">73%</span>，吞吐 49.9→36.4。这条对照测的是“从语言-only 起做过联合预训练”与“拿现成 VLM 接着训”的差别。
> 2. **视频预测只在训练时花算力**：生成专家在同一个序列里用 flow matching 同时去噪动作块与未来视频潜变量；注意力掩码让含噪视频 token 能看动作、动作看不到视频 token，动作预测便不依赖未来视频，推理时视频分支整个不跑。训练时它给的是接触、物体动力学、任务进度的密集监督——去掉这项损失（“no video co-training”）短任务进度 83%→76%、吞吐 49.9→44.0。
> 3. **推理要落到动作层，并按频率分道**：task-level 每 1–2 秒做“看场景—核对上个子任务—改 plan/memory—选下一个子任务”，motion-level 每 250 毫秒做“描述接触关系—说清未来几秒的目标状态变化—说手怎么动”。把推理链删掉（“no reasoning”）长任务进度从 79% 掉到 59%、吞吐从 6.5 掉到 3.4；把优势条件拿掉（q=0）则短任务 83%→79%。

> [!ed-quote] 最硬的证据不在 6 分 53 秒里
> 我认为全文最硬的证据是 Fig. 17 里那条把 Qwen3-VL base 换回自家 action-native 预训练的对照——它把“联合预训练到底值多少”这个一直在口头的问题，变成短任务进度 73%→83%、吞吐 36.4→49.9 的具体差额。最虚的是 “no advantage”：它只在推理时把 q 设成 0，并没有重训一个不带价值专家的模型，支持不了“RL 预训练有用”。

---

## 3️⃣ 方法解读

这一节把 π1 拆成三块骨架（VLM 主干、生成专家、价值专家）、一个从零训的视觉编码器、两段记忆、一套三层推理调度；每个组件走“是什么 / 为什么需要 / 怎么做 / 代价”四层，最后给出端到端的数据流和公式。

### 组件1：三件套骨架——VLM 主干 + 生成专家 + 价值专家

**是什么。** π1 的骨架是三套权重共享一个上下文：VLM 主干（Qwen3-8B 语言模型加从零训的 ViT-g/16，配 mRoPE）；生成专家（单独权重，用 flow matching 出连续动作块，训练时还出未来视频潜变量）；价值专家（单独权重，学分布式 V 与 Q）。两个专家都能 attend 主干的 KV cache，形态类似 Mixture-of-Transformers。

**为什么需要。** 三种输出空间彼此冲突：语言与视觉要通用语义，动作要连续高频的输出，价值要预测回报分布而不是动作。共享主干的表示与 KV cache 能省掉重复的理解计算，输出面分开则让各自的损失不互相拉扯。要是让所有输出共用一个 softmax 词表，连续动作块就得先离散成 token；π1 保留 joint/end-effector 空间里的连续 chunk，与 π0.5 的动作专家一致。

**怎么做。** 输入是交错序列：语言（prompt、metadata、推理历史）、机器人状态 s、图像/视频 token I；输出 l′（推理文本）、a′（T×d 动作块）、I′（未来视频，仅训练）。真值来自三处：机器人数据、自中心人类视频、互联网数据。推理时只走动作与文字两条路。

**代价。** 报告说的 8B 只指 VLM 主干（Fig. 3 标 action-native multimodal VLM (8B)），两个专家的参数量、预训练算力、数据规模都未报告。“action-native 要从头训视觉、做多目标预训练”的成本比拿现成 VLM 微调高，这笔账是它索赔的理由，报告却没记账。

### 组件2：从零训练的视觉编码器

**是什么。** ViT-g/16，NaViT 式 packing 处理可变分辨率；从零训，不继承任何现成 VLM 的视觉塔。

**为什么需要。** 主流 ViT 用图像-文本对比加 caption 训练，特征偏向辨识“图里是什么”，对深度、表面法向、夹爪状态、可抓点不敏感。论文在原有目标之外加了三项：动作监督（L1 动作预测损失加动作对比目标）、物体 grounding（把边界框与关键点作为 caption 的预测目标）、dense prediction（深度、表面法向、分割掩码的任务头）。

**怎么做。** 在同一个 ViT 上同时优化上述目标（含图像-文本对比与 captioning）。证据在 probe（Fig. 16）：7 个通用视觉 probe 中赢 Qwen3-VL 5 个、与 SigLIP2 相当；6 个机器人专属 probe 整体最强，动作预测的 L1 误差 <span class="mark-number">0.109</span>，对比 SigLIPv2 的 0.117、Qwen3-VL 的 0.121。

**代价。** ViT-g 的参数量与训练成本未报告；probe 是冻结编码器训一个线性头，只看特征可分性，论文没有给“去掉 grounding 或 dense 目标”的消融，三项新增目标各自的贡献算不出来。

### 组件3：两段记忆——1 Hz 滑窗视觉 + 模型自己写的文本状态册

**是什么。** 视觉记忆是一段滑动窗口：每一步看当前多视角观测加之前 5 个 1 Hz 的观测（共 6 帧），用滑窗注意力；prompt、metadata、advantage 条件始终可见。文本记忆沿用 MEM 的多模态设计，论文加了两块——plan（开着与已完成的子任务）与 textual object memory（任务相关物体及其状态摘要）。

**为什么需要。** 20 分钟、100 步的任务对当前观测是非马尔可夫的：只看这一帧，不知道抽屉是否还开着、锯子刚才有没有掉。视觉滑窗给最近几秒的连续性；更长的跨度只能靠文本状态册，把 20 分钟、1 Hz 的视频全留在上下文里既贵又没用。文本记忆还让“核对上一步”成为可能：task-level 推理会引用视觉证据判断子任务是否完成。

**怎么做。** rolling cache：新观测入队、最旧一帧出队，每步的计算量与历史长度无关。文本侧条件于上一次推理输出的 memory 与 plan，训练它预测更新后的版本并丢掉不再相关的信息。Fig. 4 里能看到写出来的样子：`<memory>screwdriver: in gray tray; mini hacksaw: on bench; drawer: still open</memory>`。

**代价。** 视觉记忆只覆盖 6 秒，超出就看文本；文本是模型自己写的，写错或漏记时没有外部校验。1 Hz 也意味着 1 秒内的滑脱、碰撞只在当前帧或下一帧可见。这两点报告没有量化。

### 组件4：生成专家——一个序列里同时去噪动作块与未来视频

**是什么。** 生成专家用 conditional flow matching 同时生成动作块 a（T×d 连续）与未来视频潜变量 $v_{\text{future}}$（冻结 video VAE 编码）。

**为什么需要。** 只给动作监督时，接触、物体动力学、任务进度没有直接监督：动作标签告诉你“该出什么数”，不告诉你“碰上了会怎样”。未来视频预测就是那层密集监督。反事实是 “no video co-training”：去掉视频损失（仍保留 VAE latent 作为输入），短任务进度 83%→76%、吞吐 49.9→44.0。

**怎么做。** 一次前向里两个 target 都做 flow matching，配上三个设计：非对称注意力掩码，含噪视频 token 可以看动作 embedding、动作不能看视频 token，动作预测不依赖未来视频，推理时不必生成视频；解耦噪声调度，动作块用 π0 的 β 分布 schedule、视频用重噪声偏斜的 schedule，让专家从观测与动作预测场景动力学而不是精修快干净的帧；共享时间投影（每层零初始化 offset 加到每个 RMSNorm，避免逐层投影的参数开销）加 mRoPE（共享时间原点、可学习的 per-view embedding，丢相机视角或改动作块长度时不改变其它 token 的位置），另加 video self-flow 辅助损失。训练配方沿用 <span class="mark-entity">Knowledge Insulation</span>：专家 attend 主干 KV cache，梯度不回流主干。

**代价。** 训练要算 VAE latent 与一条视频分支的前向，成本上升（未量化）；推理时 video 分支不跑，但掩码与 noise schedule 是两个新超参，消融只去掉了整条视频损失，没有拆开“掩码 / 调度 / self-flow”各自的贡献。

### 组件5：价值专家与优势分位数

**是什么。** 一个分布式价值函数专家，同时学 $V^{\pi_{\text{ref}}}$ 与 $Q^{\pi_{\text{ref}}}$（distributional TD loss）；给策略的条件不是二值 advantage，而是连续分位数 $q\in[0,1]$。

**为什么需要。** π∗0.6 用的是二值 advantage：动作要么“好”要么“差”，中间地带被抹平。分位数把“这个动作在参考策略的动作分布里排第几百分位”写成一个条件：q→1 接近最优，q=0 就是标准行为克隆。Q 函数是为了算这个分位数才需要（V 只给基线）。把价值网络挂在同一个主干上一起训，比先训策略再训价值省掉一次主干前向，价值函数也天然继承同样的上下文与数据混合。

**怎么做。** 价值专家与策略同时训练、现场算 advantage；输入里带 metadata（quality / speed / advantage，见 Fig. 3 输入栏）。训练目标与 π∗0.6 同属 RECAP 这一线（奖励/优势条件下的离线 RL），差别在连续分位、同主干、同训练轮次。

**代价。** 报告没说奖励从哪来（任务成功？步骤进度？），也没给分位回归的细节。消融 “no advantage” 是推理时把 q 设成 0，不是重训一个没有价值专家的模型，所以它只能支持“分位数条件在推理时有用”，支持不了“把 RL 放进预训练有用”。

### 组件6：多层推理与实时推理

**是什么。** 三层：memory（组件3）、task-level reasoning（1–2 秒一次）、motion-level reasoning（约 250 毫秒一次，沿用 EgoLAP 的“状态—目标—动作”格式）。再加一个 reasoning-effort token，让模型在 fast / slow 两档之间自己选。

**为什么需要。** 机器人对延迟的要求很硬：从观测到动作多几十毫秒，灵巧操作的性能就掉。但需要想的时间点是 bursty 的：大部分时间在延续手上的动作，少数时刻（失手、意外）才需要多想。两层推理的时间尺度本来就不同：下一个子任务选错要几秒后才看得出来，手怎么摆是几百毫秒的事。每步都跑同一套慢推理不可行。

**怎么做。** task-level 的顺序：描述场景（相关物体在哪、什么状态、每个夹爪夹着什么）→ 检查最近子任务与当前 plan 步是否完成（引用视觉证据）→ 与观测冲突就改 memory/plan → 检查下一个子任务的前提（目标可及、夹爪空着）→ 用一个短语言命令承诺。motion-level 的顺序：描述被操作物体的状态与空间/接触关系 → 把未来几秒的目标写成“希望的状态变化” → 描述每只手、底座、躯干的运动。动作专家条件于最新的 motion-level 推理，以更高频率出更细的动作。实时靠三件事：effort token、分层频率、speculative decoding（DFlash draft head）异步服务三层。

**代价。** 推理 token 与延迟是新增开销；报告只给了 VLM 答题的 median 77 ms，没给端到端动作延迟。effort token 的训练目标与数据未描述，1–2 s 与 250 ms 这两个频率也没有敏感性分析。

![Figure 4: Multi-level reasoning in π1](/img/action-native-robot-reasoning-control/img_df7e5deca3457f8710f34840817b5867a3c51dd50243ecd2abbc8995383010b6.png)

*图注：Figure 4 —— π1 的推理结构：task-level 每 1–2 秒更新 plan/memory 并产出 subtask，motion-level 每约 250 毫秒产出动作级 thinking 与动作块；effort token 让模型在 fast/slow 之间自适应。*

### 组件之间怎么连

拿 Fig. 4 的 tidy the bench 走一遍。t=0 的观测进入 6 帧滑窗；task-level 每 1–2 秒读一次滑窗加 prompt 加 memory，写出 `<plan>put screwdriver in gray tray / close top-left drawer</plan>`、`<memory>screwdriver: in gray tray; mini hacksaw: on bench; drawer: still open</memory>`、`<subtask>put hacksaw in tray</subtask>`——中间模型选了 effort token，选 fast 就跳过这次更新。与此同时 motion-level 每 250 毫秒读最新观测与当前 subtask，写出一段 `<think` 式推理：Move the right hand left and down, close it on the frame, then carry the saw to the gray tray (600, 840)。生成专家条件于这段话，用 flow matching 出下一个动作块 a_{t:t+H}。价值专家只在训练时工作：给训练样本算 advantage 分位数 q，写进输入；视频分支同样只在训练时工作。

### 关键公式与推导

报告只有一条编号公式（Eq. 1），但“任务地平线”“优势分位数”“联合 flow matching”三处都能写成式子——写出来才知道每个数字站在什么假设上。

**（1）模型定义（原文 Eq. 1）**

$$
(l', a', I') = \pi\big((l, s, I)_{1:N}\big)
$$

其中 l 是语言序列（prompt、metadata、advantage 条件、推理历史），s 是机器人状态，I 是图像/视频 token 序列，N 是交错序列长度；输出 l′ 是中间推理文本，a′ ∈ R^{T×d} 是长度 T、维度 d 的动作块，I′ 是未来视频（训练时用 VAE latent 表示）。

> 人话：把 prompt、状态、历史图像按时间交错排成一条序列，模型同时续写三样东西——下一步的推理文字、一段动作、以及只在训练时用的未来画面。

**（2）任务地平线的定义（分析者按 §4 写成）**

$$
p_\pi(d)=\mathbb{E}\big[\text{progress}\mid \text{expert teleop time}=d\big],\qquad H(\pi)=\min\{d: p_\pi(d)=0.5\}
$$

原文的定义是“estimated probability of making meaningful task progress is 50%”，而 meaningful progress 是“completing more than 50% of the steps”；Fig. 7 左上把每个 episode 的点拟合成随 duration 下降的曲线，曲线穿过 50% 处的横坐标就是 H。原文用所有 episode 拟合，散点只是分桶后用来示意的。

> 人话：地平线不是“最长做成的任务有多长”，而是“给定任务时长，有 50% 把握能完成超过一半步骤”的那个时长——一个 50% 分位点，不是最大值。

**（3）优势分位数条件（分析者按 §3.4 写成）**

$$
A^{\pi_{\mathrm{ref}}}(s,a)=Q^{\pi_{\mathrm{ref}}}(s,a)-V^{\pi_{\mathrm{ref}}}(s),\qquad q(s,a)=F_{\mathrm{ref}}\!\left(A^{\pi_{\mathrm{ref}}}(s,a)\right)\in[0,1]
$$

V 与 Q 是以参考策略为基准的值函数与动作值函数（同一个 value expert 用 distributional TD 学出），F 是 advantage 在参考策略动作分布下的累积分布。

> 人话：q 不是“这步比平均好多少”，而是“这步在所有可能动作里排第几百分位”——把连续优势压进 0–1，就能用一个条件同时表示“照做”和“往最优那边推”。

**（4）联合 flow matching 训练（分析者按 §3.3 写成）**

$$
\mathcal{L}_{\text{act}}=\mathbb{E}_{t\sim p_\beta}\big\lVert v_\theta(a_t,t)-(a-a_0)\big\rVert^2,\qquad \mathcal{L}_{\text{vid}}=\mathbb{E}_{t\sim p_{\text{vid}}}\big\lVert v_\theta(v_t,t)-(v-v_0)\big\rVert^2
$$

两条损失共用一条插值 $x_t=(1-t)x_0+t x_1$ 与同一个速度场参数化，只是时间采样不同：动作走 β 分布，视频走重噪声偏斜的分布。

> 人话：同一条序列里有两笔账，动作和视频都从噪声沿直线推到数据；两笔账各用一套时间采样，所以视频不会去修快干净的帧，而是从观测与动作推动力学。

（5）数字核对：6 分 53 秒 = 413 秒，413 / 39 = 10.59，对得上原文的 10.6 倍；30.6 / 4.6 = 6.65，对得上“6.7 倍 GPT-6.2 Astra”。

---

## 4️⃣ 实验部分怎么读

这一节先还原评测协议与预算，再摆四组核心数字——地平线与吞吐、六个长任务、未见构型、VLM——最后看消融能支持到哪一步。

### 实验设置

- **模型**：π1（VLM 主干 8B）。基线：π0.5、π0.6（只在跨代曲线里出现）、π0.7（8 个月前的上一代）、π1-dev1 与 dev2（同一配方的早期原型）、GPT-6.2 Astra、Fable 5.2（API 模型直接控机器人）。
- **任务与环境**：300+ 个程序生成的 prompt，8 个训练未见、按真实部署布置了杂物的环境（厨房、浴室、打包站、办公桌、教室、咖啡馆、餐桌、工作台）；物体为评测新购。任务时长用人类遥操作专家耗时定义（成功 episode 的几何平均），且不允许重复——折 100 件衬衫也只算折一件。
- **指标**：task progress（按步骤条件判分）、50% 任务地平线、throughput（成功次数 / 小时）、按物品计数（grocery）、pull-time error（espresso，上限 12 秒）。主评测 10,000+ episode、600+ 小时，每个模型在全部 300+ 任务上各测。
- **重复与方差**：Fig. 11 每格给了 n（π1 的 n 为 10–18）；构型实验模拟端每方法/机器人/任务 100 次、真机 10 次。主曲线图上有误差条，正文未说明口径。<span class="mark-strong">训练数据量、混合比、算力、随机种子未报告</span>。

### 核心结果

**任务地平线与吞吐（Fig. 7、Fig. 14）**

| **模型** | **50% 任务地平线** | **原文位置** |
|---|---|---|
| π0.5 | 8 秒 | §5.1 |
| π0.7 | 39 秒 | §5.1 |
| π1-dev1 | 1 分 11 秒 | §5.1 |
| π1-dev2 | 2 分 10 秒 | §5.1 |
| **π1** | **6 分 53 秒** | §5.1 |

吞吐上，π1 是 <span class="mark-number">30.6 次 / 小时</span>，为 π0.7 的 3.1 倍、GPT-6.2 Astra 的 6.7 倍；Fig. 14 右给的是 30.6 / 4.6 / 2.3 三个绝对值。Fig. 7 右上把每个模型的 50% 地平线对模型日期画在对数纵轴上，拟合出一条跨代上升的直线；左下是平均进度（π1 约八成），右下是吞吐。图中每个点带误差条，但正文没有定义它。

![Figure 7: Task horizon, task progress and throughput across model generations](/img/action-native-robot-reasoning-control/img_520edacb5f288f68dddb825bcfd87efbc96630403f788012d2278a43fdd1df67.png)

*图注：Figure 7 —— 四个面板：左上 task progress 对 task duration（拟合曲线与 50% 交点）；右上 50% 地平线对模型日期（对数纵轴）；左下平均 task progress 对日期；右下 successes/hour 对日期。*

Fig. 8 把 8 个环境 × 4 个时长段平均进度摊开：<30 秒的例子在 78%–95%，1–3 分钟降到 40%–71%，3 分钟以上的长任务出现 24%（化妆包，3.6 分钟）与 47%（清空沥水架上的碗碟，22 分钟）。Fig. 9 是推理轨迹：task-level 记得视野外的物体、滑脱后重抓、两个步骤互挡时调换顺序；motion-level 会把扁平量角器滑到桌沿再抓、用一手压住文件夹另一手合上。

**六项长任务（Fig. 11）**

| **任务（约时长）** | **GPT-6.2 Astra** | **π0.7** | **π1** | **π1 的 n** |
|---|---|---|---|---|
| 把杂货归位（~20 分钟） | 12% | 44% | **76%** | 11 |
| 做一道烤蔬菜（~22 分钟） | 0% | 21% | **77%** | 10 |
| 叠衣服并归位（~26 分钟） | 20% | 39% | **61%** | 18 |
| 装一个硬件包（~6 分钟） | 4% | 55% | **92%** | 10 |
| 做一根线束（~23 分钟） | 12% | 22% | **52%** | 10 |
| 调浓缩咖啡（~9 分钟，报误差秒） | 12.0 s | 11.4 s | **2.1 s** | 10 |

这六项里三项是“换环境/换物体/换 prompt 的泛化”（杂货、做菜、叠衣），三项是“专精到唯一困难任务”（espresso、kitting、线束）。Fig. 10 给出样例 trial 的墙钟时长：线束 14 分钟、kitting 8 分钟、烤盘晚餐 27 分钟、叠衣 16 分钟。条件上，GPT-6.2 Astra 在所有任务被给了 4 倍常规 timeout（杂货 40 分钟），作者说它仍无法取得有意义的进展；espresso 的评测 pull time 在微调数据分布内，误差到 12 秒截断。

![Figure 11: Performance on challenging long-horizon tasks](/img/action-native-robot-reasoning-control/img_89af9cab3dc4b181fdafcb437fe5ae65621e93395292ccfbb6a8b37a60e18de7.png)

*图注：Figure 11 —— 六个长任务上 GPT-6.2 Astra、π0.7、π1 的 task progress（espresso 面板为 pull-time error，越低越好），每根柱下方给出 n。*

**未见构型的零样本迁移（Fig. 13）**

| **设置** | **结果** | **条件** |
|---|---|---|
| 模拟：训练见过的 ARX | 各方法都有效 | 8 个未见构型、3 个任务 |
| 模拟：未见构型 | π1（带 thinking）相对掉 25%；π0.7 掉 >90% | 每方法/机器人/任务 100 次 |
| 真机：Dexmate Vega-1P 与 Fanuc CRX-30iA | 平均任务进度 >90% | 每方法/机器人/任务 10 次 |

作者同时写明：这些迁移只在简单操作任务上验证过，长时程灵巧任务的 consistent zero-shot transfer 仍是 open challenge。

**作为 VLM 的能力（Fig. 14、Table 1–2）**

| **模型** | **56 benchmark 平均** | **38 public** | **18 in-house** |
|---|---|---|---|
| Gemini 4 Carbon | 84.6 | 82.1 | 90.0 |
| GPT-6.2 Astra | 83.5 | 81.1 | 88.6 |
| Fable 5.2 | 79.0 | 76.3 | 84.8 |
| GPT-6 Astra | 77.5 | 75.6 | 81.5 |
| **π1（8B）** | **76.0** | **71.2** | **86.1** |
| Qwen3.6-27B | 64.0 | 59.2 | 74.2 |
| Qwen3.5-9B | 58.3 | 53.0 | 69.4 |

π1 在 56 个 benchmark 上排第五、in-house 第三、public 第五；比同源 Qwen3.5-9B 高 17.7 分、比 27B 的 Qwen3.6-27B 高 12.0 分。类别上 task planning 第二（落后 Gemini 4 Carbon 0.7 分），spatial understanding 与 pointing/grounding 第三。Table 2 的 10 个 benchmark 上它全部进前五、4 个第一（RoboSpatial 83.6、MindCube-Tiny 93.0、VSI-Bench 75.8、VABench-Point 75.9），10 个里赢过所有 <10B 模型 9 个；落后 Gemini 4 Carbon 的集中在 PartAfford（90.5 vs 91.4）、PIO（78.5 vs 86.7）、RefSpatial（76.2 vs 92.9）这类靠开放语言定位的 grounding 题。延迟上 π1 的 median 是 77 ms，对比 API 模型的 1.2–4.1 s。

**消融（Fig. 17）**

![Figure 17: Ablations of key design decisions](/img/action-native-robot-reasoning-control/img_be07dacaf97694129b8894ace0a28568fb8b7b500ea423775b6c1ec242cc7ba5.png)

*图注：Figure 17 —— 五个配置在短任务上的 progress 与 throughput，以及其中 no reasoning 与 π1 在长任务上的对照。*

| **配置** | **短任务进度** | **短任务吞吐** | **长任务进度** | **长任务吞吐** |
|---|---|---|---|---|
| Qwen3-VL base | 73% | 36.4 | 59% | — |
| no reasoning | 78% | 41.7 | 71% | 3.4 |
| no video co-training | 76% | 44.0 | — | — |
| no advantage（q=0） | 79% | 44.8 | — | — |
| **π1** | **83%** | **49.9** | **79%** | **6.5** |

### 消融与公平性

- **对齐的部分**：所有消融都“match the number of robot training data samples seen during training”；先在一组短任务子步骤上评，再把影响最大的（no reasoning）放第二轮长任务评。
- **no reasoning 拿掉的不只是“训练”**：定义是去掉推理链、直接从 instruction 映射到 subtask 再出 action（近似 π0.5），于是 test-time compute 也一起被拿掉。它能支持“推理链有用”，不能拆出“预训练学会推理”与“推理时多算”各占多少。
- **no advantage 只改推理条件**：把 q 设成 0 模拟行为克隆，没有重训一个无价值网络的模型；因此这一栏不能算 RL 预训练的消融。
- **<span class="mark-entity">Qwen3-VL base</span> 换了不止一处**：同尺寸、其余组件全保留，但 Qwen3-VL 自己就是预训练好的 VLM，数据与目标与 π1 完全不同的视觉塔。<span class="mark-strong">它测的是整套配方对换一个现成 VLM 的差，不能只归因到“语言-only 起步”</span>。
- **基线预算偏厚**：GPT-6.2 Astra 拿到 4 倍 timeout（杂货 40 分钟），仍几乎零分；但它们本质是通用 API 模型直接控机器人，不是同类机器人策略。真正同类的参照只有 π0.7 与 π0.5。
- **Table 2 的横向数字**：其他实验室的结果取自其原论文，评测划分与指标可能不同（论文自己在图注里注明），不能当作同一把尺子的排名。
- **缺失的对照**：主结果没有置信区间、没有多种子；没有人类成功率基线；没有按任务长度的失败分解；长任务消融只做了 no-reasoning 一项。

> [!ed-warning] 被高估的两个“消融”
> “no advantage” 只是推理时把 q 设成 0；摘要里 “integrates reinforcement learning directly into pre-training” 的分量因此缺一块直接证据。同样，“no reasoning” 把推理链删掉时，test-time compute 也被一起拿走。

### 训练细节

- **视觉**：ViT-g/16 从零训，NaViT packing，目标含图像-文本对比、captioning、动作 L1 加动作对比、物体 grounding、dense prediction（深度/法向/分割）。
- **语言初始化**：Qwen3-8B（纯语言，无多模态版本）。
- **生成专家**：flow matching，动作块（β schedule，取自 π0）加视频 VAE latent（重噪声偏斜 schedule）；非对称注意力掩码；Knowledge Insulation；共享时间投影加零初始化 per-layer offset；mRoPE；video self-flow 辅助损失。
- **价值专家**：distributional V 与 Q，distributional TD 损失，与策略同步训练。
- **数据与条件**：互联网数据、自中心人类视频、机器人数据；metadata（quality / speed / mistake）与 advantage 条件；自中心视频上的 motion-level 推理轨迹（EgoLAP 式）共训。
- **推理**：task-level 1–2 s、motion-level 约 250 ms、视觉记忆 1 Hz × 6 帧；effort token 切 fast/slow；speculative decoding（DFlash）与异步服务。
- **未报告**：数据量、混合比例、总 token、算力、优化器/学习率/批大小、两个专家的参数量、随机种子、价值函数的奖励定义、metadata 的计算方式。

---

## 5️⃣ 学术评价

**优点：**

1. **“action-native” 的对照真的做了**：同尺寸 Qwen3-VL base、其余组件全部保留，短任务 <span class="mark-number">73%→83%</span>、吞吐 36.4→49.9；这是全文最贵也最直接的一条证据，比任何“我们提出了新范式”的说法都硬。
2. <span class="mark-strong">训练期的视频监督与推理期的零成本被一条掩码绑在一起</span>（视频看动作、动作不看视频），所以 “no video co-training” 是干净的：去掉的是训练损失，不是推理能力。
3. **评测规模在机器人报告里少见**：10,000+ episode、600+ 小时、300+ 任务、8 个未见环境，还按任务时长四分位做了污染检查（49% / 21% / 3% / 0/75），把“短任务里一半见过”这种话混着说清楚。
4. **一个 8B 模型同时是能用的 VLM**：56 个 benchmark 第五、in-house 第三，没有出现“练了动作就把语言/空间能力练坏”的情况；77 ms 的中位延迟也在可部署范围。
5. **地平线是可复算的**：50% 进度分位这个定义加上跨代（π0.5 8 秒 → π0.7 39 秒 → π1 6 分 53 秒）的对比，把“长时程”从形容词变成了一个可以被别人重新测的量。

**局限：**

1. **训练规模是黑箱**：数据量、混合比、token/GPU 时、优化器、两个专家参数量都没给。10.6 倍里数据与配方各占几成，读者算不出来；这也是报告最影响可复现性的一处。
2. **“RL 进预训练”缺直接证据**：唯一的 advantage 消融是推理时 q=0，不是重训；价值函数的奖励定义也没写。
3. **主结果没有误差口径**：6 分 53 秒是一个点估计，图上误差条未定义，300 任务、8 环境的抽样方差未知，也没有多种子。
4. **espresso 的 12 秒截断把失败和“误差大”混在一起**：GPT-6.2 Astra 的 <span class="mark-number">12.0 秒</span> 正好等于截断值，说明它已经顶格（按失败计），而不是“误差恰好 12 秒”；评测的 pull time 还在微调分布内。
5. **基线比较的对手不完全可比**：GPT-6.2 Astra、Fable 5.2 是通用 API 模型直接控机器人，拿到 4 倍 timeout 仍近零分，只能说明“通用 VLM 不是机器人策略”，说明不了 π1 在同一条赛道上赢了多少——同赛道只有 π0.7。
6. **跨构型迁移只验了简单任务**：放东西进容器、插铅笔、叠四块积木；作者自己承认长时程灵巧任务的零样本迁移是开放的。
7. **没有失败模式解剖**：50% 进度阈值把“前 80% 做得好、最后一步失败”与“全程一半”记成同一档；100 步任务尤其吃亏。也没有按长度分层的成功率或错误分类。
8. **复现性**：权重、数据、代码均不公开；77 ms 是 VLM 答题延迟，不是端到端动作延迟。

**和最近几条路线的差别：**

| **路线** | **起点** | **动作怎么出** | **推理到哪层** | **与 π1 的差别** |
|---|---|---|---|---|
| π0.5（Black et al., 2025） | 现成 VLM | flow matching 动作专家 | 无显式推理 | 缺视频共训、优势条件与多层推理 |
| π0.7（2026） | 现成 VLM | 质量/速度/错误条件 | subtask 级 | π1 把 advantage 变连续分位，并推理到动作层 |
| EgoLAP（Zha et al., 2026） | 自中心人类视频 | 语言-动作推理 | motion 级 | 只在人类数据上，没进机器人策略 |
| FAR-1 | 从零 62B any-to-any | 离散动作 token | 无 | 未作为机器人策略验证 |
| π∗0.6 / RECAP | 现成 VLM | 二值 advantage 条件 | 无 | π1 连续分位加同主干价值专家 |

---

## 6️⃣ 局限与可扩展方向

- **数据与算力账本**：假设“10.6 倍主要来自更多数据”对“主要来自配方” → 变量：固定数据与算力，一个给 π0.7 式基线、一个给 action-native 从头 → 指标：地平线与吞吐的差额 → 若差额缩到 2 倍以内，配方的叙事要缩水。
- **价值预训练的真消融**：假设价值专家改善了表示 → 变量：重训一版只有 BC、没有 value expert 的 π1 → 指标：长任务进度与吞吐 → 若它追平 π1，q=0 那条就只是推理期技巧。
- **推理的作用机制**：假设 motion-level 给的是“怎么做”而不是“多算” → 变量：只给 task-level、只给 motion-level、把频率从 250 ms 拉到 1 s → 指标：灵巧子任务的失败率与动作延迟 → 若只给 task-level 就追平，推理到动作层的主张不成立。
- **失败分布**：假设长任务失败集中在末段 → 变量：把 100 步任务截成 50/80/100 步逐段记录 → 指标：分长度成功率 → 若 50 步时成功率已低，瓶颈在上下文而非长度。
- **espresso 上限**：假设 2.1 秒是幸存者均值 → 变量：去掉 12 秒截断、记录每次 pull 的误差分布 → 指标：误差分布与失败率 → 若 π1 也有大量超时，2.1 秒不可信。
- **跨构型长任务**：假设跨构型失败来自低层映射而非推理 → 变量：给新手臂 10 与 100 条微调轨迹 → 指标：长任务成功率 → 若几十条就恢复，应该补的是构型对齐数据。

---

## 7️⃣ 最后总结

这篇报告的分量不在“6 分 53 秒”这个头衔，而在它把“动作原生”的账摊开：从纯语言模型加从零训的视觉起，把动作与视频一起塞进预训练；再用一个只在训练时跑的视频分支、一个共享主干的 value expert、一组按 1–2 秒 / 250 毫秒分频的推理，把 39 秒推到 6 分 53 秒。<span class="mark-strong">证据链里最硬的是“换成 Qwen3-VL 同尺寸初始化”这条对照（73%→83%）</span>，最虚的是 “no advantage”（只改推理条件）与 “no reasoning”（混了 test-time compute）。我读完后最想知道的不是 π1 能不能更长，而是 10.6 倍里数据与算力占几成、以及 12 秒截断下 espresso 的误差分布长什么样。这些数字出来之前，6 分 53 秒应当读作 Physical Intelligence 配方与数据栈的一次成功演示，不是“长时程机器人控制已经被解决”。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. π1 从 Qwen3-8B 与从零 ViT 做起，把动作和未来视频并入预训练（action-native）；8 个未见环境、300+ 任务上，50% 地平线从 π0.7 的 39 秒到 6 分 53 秒（10.6 倍），吞吐 30.6 次/小时。
> 2. 三条机制线索：视觉编码器自带动作与几何监督（action L1 误差 0.109 vs 0.117 / 0.121）、视频预测只在训练时用（不对称注意力掩码）、推理分 task-level 1–2 秒与 motion-level 250 毫秒两层并条件于优势分位数 q。
> 3. 消融的硬账是 Qwen3-VL base（短任务 73→83%）与 no-reasoning（长任务 59→71→79%）；虚账是 no advantage（只改 q=0），而训练数据、算力、奖励定义全未披露。
