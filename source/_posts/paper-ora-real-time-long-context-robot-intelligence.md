---
title: "Paper精读｜Ora: Real-Time, Long-Context Robot Intelligence"
date: '2027-01-02T13:50:00+08:00'
updated: '2027-01-02T13:50:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 具身智能
  - 机器人基础模型
  - 长上下文
  - 强化学习
categories: [多模态与具身智能, Paper]
banner_img: /img/ora-real-time-long-context-robot-intelligence/img_df103af707657f405611dfe92035e5e756b92d8e578b67cd088ced2c3178ddb0.png
banner_img_height: 30
excerpt: "把 30 Hz 的双臂动作压成 5 个离散 FSQ token、直接塞进 Qwen3.5-9B 的词表，让\"想\"和\"做\"共用一条 token 流：混合注意力加 KV 驱逐撑起 1M token 的 5–10 分钟上下文，不改架构、不加动作专家，就把 LLM 的训练、RL 与服务栈整套搬到机器人上。同一个 9B checkpoint，第三方真实机器人基准上最快，模拟里靠 200 次 on-policy RL 把 ABC 成功率从 45.3% 拉到 72.6%。"
math: true
---


# Paper精读｜Ora: Real-Time, Long-Context Robot Intelligence

> [!abstract] 一句话结论
> 把 30 Hz 的双臂动作压成 <span class="mark-number">5 个</span>离散 FSQ token、直接塞进 Qwen3.5-9B 的词表，让“想”和“做”共用一条 token 流：混合注意力加 KV 驱逐撑起 <span class="mark-number">1M token</span> 的 5–10 分钟上下文，<span class="mark-strong">不改架构、不加动作专家，就把 LLM 的训练、RL 与服务栈整套搬到机器人上</span>。同一个 9B checkpoint，第三方真实机器人基准上最快，模拟里靠 200 次 on-policy RL 把 ABC 成功率从 45.3% 拉到 72.6%。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Ora: Real-Time, Long-Context Robot Intelligence
> - **arXiv**：[https://arxiv.org/abs/2612.49210](https://arxiv.org/abs/2612.49210)
> - **作者**：Haoru Xue, Tonghe Zhang, Douglas Chen, Wenli Xiao, Chaoyi Pan, Ziqi Pang, Toru Lin, Sumedh Sontakke, Max Fu, Ken Goldberg, Pieter Abbeel, Rocky Duan, Peter Chen, Max Simchowitz, Shankar Sastry, Guanya Shi
> - **机构**：UC Berkeley / Carnegie Mellon University / Amazon FAR
> - **日期**：2026-12-30（arXiv v1；正文首页署 December 15, 2026）
> - **阅读范围**：正文 §1–§10 + 附录 A–F。Appendix E 的 Table 8–11 只读到表题与正文摘要，逐格超参未抄；RoboColosseum 的具体分数原文未给；Table 14/15 的逐任务区间未逐格展开

---

## 1️⃣ 论文想解决什么问题

这节要回答：机器人基础模型已经在跑，为什么还要另起一套架构。

眼下主流的 VLA（vision-language-action）与 WAM（world-action model）是这么搭的：拿一个预训练 VLM 当底座，再给它接一个连续动作专家——diffusion 或 flow-matching 头——或者把语义规划和电机执行拆成 System 2 / System 1 两级。这个搭法在两个具体的地方漏：

1. **动作头不是从网页规模数据里预训练出来的**：论文引用的一批 2026 年工作显示，专门化的机器人基础模型在泛化上持续落后于它们所基于的 VLM 和世界模型；语义与视觉的通用性，在换成一个专用动作架构的那一步就丢掉了。
2. **每一步是独立调用**：VLA 学的是 $\pi_\theta(A_t\mid o_t,\ell)$：给定当前观测和一句固定指令出一个动作 chunk，窗口之外的一切——两分钟前用户改过的目标、一分钟前在哪个抽屉里看到的东西——都得由外部系统重新塞进上下文。

另一条路线是把 VLM 当 agent：给一个代码或工具调用的 harness，让模型通过 text 接口控制机器人（Code as Policies、CaP-X、OpenRUA 这一系）。它们泛化好，但一次 deliberation 要几秒到几分钟，一到需要高频接触的操作就撑不住。

论文用一个贯穿全文的例子把两种失效摆在同一张图上：任务 “spell AGI”——把三个积木排成 A-G-I。看 Figure 2 的那条 token 流：7.6 s 时 Ora 发现第一次夹 A 夹得太浅、拎了个空，于是决定重新抓；21.5 s 时回头对齐 G 与 A 的相对位置；54.2 s 时确认三个字母真的排齐了才结束。只带当前帧的 Markovian 策略做不到这三件事——它既不知道 A 曾经歪过，也不知道自己上一步试过什么；而 Tier 2 里工具调用最强的七个前沿模型做同一道题要 21.5 分钟，Ora 是 19.3 秒。差的不只是分数，是时间尺度。

![Figure 2: spell AGI 一局的 token 流](/img/ora-real-time-long-context-robot-intelligence/img_df103af707657f405611dfe92035e5e756b92d8e578b67cd088ced2c3178ddb0.png)

*图注（原文 Figure 2）：一个 spell AGI episode 按行读下来就是一条 token 流——绿色是 thinking，白色是 response，蓝色小方块是观测，橙色是动作 token；Ora 自己决定什么时候从动作切到推理（例如 7.6 s 处发现没夹住 A），再切回去。*

作者由此提出一个带点挑衅的判断：前沿 VLM 在吃参数、算力、数据的 scaling law，而专门设计的机器人架构至今没拿出同样的曲线。要和它们竞争，最省力的路径是<span class="mark-strong">保持和 VLM 一样的架构</span>，把演示直接吸收进一个前沿 VLM，而不是在它外面再焊一个机器人模块。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **动作进词表，架构不动。** 每个 5 步双腕 chunk 被一个冻结的 FSQ 自编码器压成 5 个离散 token，加进 Qwen3.5-9B 的原词表；动作和文字从此是同一个 softmax 上的两串普通 token。于是 Megatron、Miles、SGLang 这套 LLM 训练与服务基础设施不用改一行，交叉熵和 GRPO 可以直接对动作 token 求梯度。
> 2. **“想”还是“做”，是第一个 token 的决策。** 每一步 assistant turn 的首 token 在同一张 softmax 上决定三选一：出一个动作 chunk、开一段 ` thinking` 推理、或者发 `<|robot_task_done|>` 收尾。没有调度器、没有分类器、没有第二个模型。
> 3. **训练时的注意力掩码就是推理时的 KV 缓存。** 常驻（persistent）的指令、推理及其触发观测永远留在 full attention 里，常规步的观测-动作对在下一步就被驱逐、只留在 GDN 的线性状态里；训练时直接加这个掩码，所以推理期的驱逐不是近似，而是同一个函数。

三条各自对应后文的机制：1 → 组件4 的动作接口与 §7.3 的 RL；2 → 组件2；3 → 组件3。它们拼在一起得到的不是“又一个 VLA”，而是一类被作者命名为 ROMA（Realtime Omni Action Model）的建模范式：<span class="mark-entity">Ora</span> 是它的第一个实例。

![Figure 1: Ora 总览](/img/ora-real-time-long-context-robot-intelligence/img_f7aa285bfce39f4cbe20b3dd6be56749cd337f7b7916119bc392f90edfc285cd.png)

*图注（原文 Figure 1）：中间是唯一的一条交错 token 流——prompt、观测、推理、动作依次追加；四个角分别是四类能力：上下文学习（跟着视频示范做、长时记忆、从失败重试）、边想边做、可驾驭交互（人改口、VLM 改口）、真实双臂灵巧操作。*

这四条能力背后是同一个设计：<span class="mark-strong">因为整个 episode 就是一段对话</span>，所以“上下文里有个视频示范”和“上下文里两分钟前见过一个土豆”用的是同一套机制，不需要为记忆或示范再加任何模块。

---

## 3️⃣ 方法解读

Ora 只在一个 stock VLM 上做了三处加法：词表里加 4,096 个动作 token（外加两个控制 token）、一个冻结的 12.6M 参数解码器把 5 个动作 token 还原成 5 行动作、一个让过去控制步“只剩摘要”的注意力掩码。其余全部继承 Qwen3.5-9B。

### 组件1：ROMA——把整段 episode 写成一条 token 流

是什么。不再是 (观测, 动作) 的独立配对，而是一段多轮对话：第 $k$ 个控制步发生在帧 $t_k = t_0 + 5k$（帧率 30 Hz，决策 6 Hz），贡献一个 user turn 和一个 assistant turn，

$$x_k=\big(I_k^1,\dots,I_k^C,\ s_k,\ u_k\big),\qquad y_k\in\big\{(\alpha_{k,1},\dots,\alpha_{k,5})\ \text{action tokens},\ r_k\ \text{reasoning / response text}\big\}$$

其中 $I_k^c$ 是 $C$ 路相机的图，$s_k$ 是本体感受状态，$u_k$ 可选的用户输入（指令、更正、图、视频）。整条流是一个自回归分布

$$p_\theta(y_k\mid h_k)=\prod_{j}p_\theta\big(y_{k,j}\mid h_k, y_{k,<j}\big),\qquad h_k=(x_0,y_0,\dots,x_{k-1},y_{k-1},x_k)$$

为什么需要。回到 spell AGI：一个 Markovian 策略每步只看当前帧，既不知道 7.6 s 那次夹浅了，也不知道 21.5 s 之前自己对 G 的摆放判断，只能靠外部系统把这些写回 prompt。把 episode 写成一条流之后，历史天然在上下文里，模型自己决定什么时候回头看。这也让“在一个 episode 内持续适应”成为可能——会捏笔帽、会拧开瓶盖这类需要凭上一秒手感修正的任务，靠的就是这条流。

怎么做。训练用对 assistant token 的 next-token 交叉熵（§7.1）：reasoning 文本、动作 token、end-of-turn 等权；user turn、图像、状态只作 context 不计 loss。数据里被标为犹豫或错误的动作（比如遥操作者在改正前的停顿）留在上下文但不算损失，模型于是学会“看过自己的错、但不学它”。另外约 10% 的动作 turn 会被替换成 `<|action_mask|>` 占位符（连续 2–6 步一段），遮住的跨度之后必须靠观测和任务状态重新推，防止模型学会抄上一个 chunk 的捷径——这是 Bansal 等人在 observation history 上指出的老问题。

代价。流长线性增长：部署分辨率下每步大约 509 个图像 token（600×450 顶视加两个 320×240 腕部），按 6 Hz 算，1M token 只够 5.5 分钟。所以它必须配一个能让上下文“不漏又不涨”的机制，就是组件3。

### 组件2：第一个 token 决定“想”还是“做”

是什么。第 $k$ 步的首个 assistant token $y_{k,1}$ 从与其它 token 相同的 softmax 里抽，只是词表被限制在三类条目：4,096 个动作 token 的集合 $\mathcal{A}$、开一段推理的 ` thinking`、以及 `<|robot_task_done|>`。这一步的模式就读在这一个 token 上：

$$p_\theta(\textsf{act}\mid h_k)=\sum_{v\in\mathcal{A}}p_\theta(y_{k,1}=v\mid h_k),\qquad p_\theta(\textsf{think}\mid h_k)=p_\theta(y_{k,1}=\texttt{ thinking}\mid h_k)$$

为什么需要。两级机器人系统里“什么时候该规划”是由外部触发器决定的：固定频率、或某个规则。这里“什么时候想”本身是一个 token，和别的 token 一样用交叉熵训练——训练数据里需要推理的位置（每个 episode 的第一步、子任务边界、用户干预之后）目标就是 ` thinking`，其余位置是示范 chunk 的第一个码。于是它由结果学出来，也能被 RL 直接塑形：§7.3 里每个采样 token 共享同一份 advantage，“要不要想”和“想出什么”一起更新。

怎么做。若首 token 是动作 token，它同时也是该 chunk 五个码里的第一个，再自回归解 4 个；若是 ` thinking`，就写一段 reasoning turn（可带一段给用户看的回复），这一步不产动作，下一步观测重新 prefill。推理不阻塞执行，靠的是两件事：推理 turn 很短，且单独训练了一个 DFlash2 投机起草器，在 H200 上 775 token/s、每次验证平均接受 5.89 个 token（§8.2）。

代价。决策权给了模型，它会按奖励走捷径。论文自己报了：纯 terminal reward 下 `<|robot_task_done|>` 的显式终止率从 62.4% 掉到 3.8%——因为没有时间奖励，早停有风险而撑到超时更安全。这是后果，不是意外。

### 组件3：混合注意力 + KV 驱逐——训练掩码等于推理缓存

是什么。主干是 Qwen3.5-9B：32 层、8 个 block，每块 3 层 <span class="mark-entity">Gated DeltaNet</span>（GDN，一种线性注意力）加 1 层 full attention。GDN 每个 head 维护一个固定大小的矩阵状态 $S_t$，按门控 delta 规则更新

$$S_t=\alpha_t S_{t-1}\big(I-\beta_t k_t k_t^{\top}\big)+\beta_t v_t k_t^{\top},\qquad o_t=S_t q_t$$

为什么需要。只有 8 层保留 KV cache：8 层 × 4 个 KV head × 256 维 × 2（K 和 V）× 2 字节 = 每 token <span class="mark-number">32 KiB</span>。若真把 1M token 的 KV 全留下，是 30.5 GiB（分析者按论文数字算的）——单卡放不下，每步还要读一遍。驱逐之后，常驻的只是 persistent 的少数 token。

怎么做。每个 turn 标成 persistent 或 transient。persistent 包括 system prompt、用户指令与干预、reasoning turn 及其触发它的那次观测；transient 是常规步的观测加动作。训练时在 full-attention 层加一个掩码（Eq 5.8）：

$$M(q,\kappa)=\big[\kappa\leq q\big]\wedge\Big(\big[\mathrm{step}(\kappa)=\mathrm{step}(q)\big]\vee\big[\kappa\ \text{persistent}\big]\Big)$$

GDN 层不加掩码——它本来就把整个历史压进固定大小的状态。推理时，transient 步的 KV 在下一次 user turn 到来时丢掉，GDN 状态照常往前带。位置编码（interleaved MRoPE）在驱逐下重索引：每个新的控制步从 persistent 前缀的末尾开始编号，于是 1M token 的 episode 仍落在模型原生 262k 的位置范围内，而且训练与推理用同一套编号（StreamingVLM 只在推理时重索引，Ora 两边一致）。

代价。被驱逐的细节只剩 GDN 状态里的有损摘要。论文里那个“一分钟后想起土豆在哪个抽屉”的例子成立，是因为那次观察被保留成了 persistent；如果一次关键观察没有被任何 reasoning turn 提及，它面对的就是模糊记忆。另外驱逐依赖“哪些 turn 是 persistent”这一判定，训练和推理必须严格同一套，否则分布漂移——论文用同一个掩码解决了这一点。

> [!ed-quote] 这套路线最值钱的一句话
> 长上下文在这里不是“把窗口调大”，而是把上下文重新定价：只有被判定为值得的 token 才继续付全注意力的钱，其余压进一个固定大小的状态。训练的掩码和推理的缓存是同一个函数，所以这个定价在训练时就执行了，不是部署时打的补丁。

![Figure 9: 训练掩码与推理缓存是同一个对象](/img/ora-real-time-long-context-robot-intelligence/img_74a79c7c6dcf8ca472bfd0902201e60260bc2cfc5390e3e68f07fd69f0d0849a.png)

*图注（原文 Figure 9）：(a) 训练时对整段 episode 一次算完的 full-attention 掩码——persistent 列（下划线）永远可见，旧的 transient 块被斜线划掉；(b) 推理到第 k 步时 KV cache 里留下的 key，正好是 (a) 第 k 行的那些列。GDN 层从不加掩码。*

### 组件4：动作接口——5 个 token、60 个 bit 装 100 个数

是什么。每步的 chunk 是 5 行 × 20 维 = 100 个连续数。一行 20 维是两只臂各自的：平移偏移 3 维、6D 旋转偏移 6 维、夹爪绝对开合 1 维，

$$a=\big[\,\underbrace{\Delta p^{\mathrm{L}}}_{3},\ \underbrace{\rho(\Delta R^{\mathrm{L}})}_{6},\ \underbrace{g^{\mathrm{L}}}_{1},\ \underbrace{\Delta p^{\mathrm{R}}}_{3},\ \underbrace{\rho(\Delta R^{\mathrm{R}})}_{6},\ \underbrace{g^{\mathrm{R}}}_{1}\,\big]$$

一个冻结的 FSQ（finite scalar quantization）自编码器把每个 chunk 编成 5 个 token、码表 4,096；部署时只需要它的解码器。

为什么需要。5 个 token、每个 12 bit，一共 <span class="mark-number">60 bit</span> 要给 100 个数用，平均每个数 0.6 bit（分析者算的）。所以设计问题不是“怎么编得最准”，而是“精度放哪”。作者的答案：放在小动作上。因为每个 chunk 都重新锚定在当下实测位姿上，

$$\Delta p_{\tau}=p^{\star}_{\tau}-p_t,\qquad \Delta R_{\tau}=R^{\star}_{\tau}R_t^{\top}$$

静止手臂上的毫米级系统偏差会每秒被重新施加 6 次、积分成漂移，而一次大位移的误差下一步视觉就纠了。

怎么做。先把每个动作维做成保零的对称归一化——静止值 $o_j$（平移取 0、旋转取单位阵）映到 0，

$$y_j=\mathrm{clip}\big((x_j-o_j)/s_j,\ -c,\ c\big),\qquad s_j=\max\big(\lvert q_{01,j}-o_j\rvert,\ \lvert q_{99,j}-o_j\rvert\big),\qquad c=4$$

再对它做 $\mu$-law 压扩（借自语音编码），

$$F_{\mu}(y)=\operatorname{sign}(y)\,c\,\frac{\ln\!\big(1+\mu\lvert y\rvert/c\big)}{\ln(1+\mu)},\qquad \mu=30$$

编码器是 4 层 512 宽的 transformer：5 行编码后连上 5 个可学的 latent query，做全（非因果）自注意力，每个 query 的输出经线性投影到 4 个标量、逐个量化到 8 级，四个 3-bit 数字打包成一个 0–4095 的码（Eq A.3/A.4）。解码器对称：5 个 frame query 各出一个动作行，一次前向解完整个 chunk。编解码器各 12.6M 参数。

代价。压扩把精度让给小动作，大动作就得还债：Table 5 里 Ora 的 codec 在 top 10% 大位移上的误差 13.7 mm，比 MSE 版的 9.5 mm 差；夹爪通道因为没被压扩、在损失里相对失权，MAE 从 0.025 翻到 0.047。作者把这条列为当前 codec 已知的主要弱点，修法是每通道加 loss 权重，留作 future work。另一个代价是分辨率上限：只有一个 4,096 码的词表，两臂共用一套 latent——单 token 错一位会让静止臂动多少，决定了策略采样时一次“手滑”的后果。

> [!ed-warning] 60 bit 的账是预支的
> 精度挪给小动作，大动作和夹爪就得还：top 10% 大位移误差 13.7 mm、夹爪 MAE 0.047。“大误差下一步视觉就纠回来了”这个前提，在快速接触任务上没有被单独验证——而论文承认仍为 0% 的三个任务，正好属于接触最紧的那一类。

![Figure 8: 整段 episode 住在一条交错的 token 流里](/img/ora-real-time-long-context-robot-intelligence/img_41f97f1c3e23a3f0f0f1cae2b58a3f907e7345742b845b2b61ac73747bd4f6f3.png)

*图注（原文 Figure 8）：(a) 马尔可夫式 VLA/WAM 每步独立调用、上下文清空；(b) Ora 用一条最长 1M token（约 5–10 分钟）的流装下整段 episode，常规步的 KV 被驱逐（斜线）但信息留在 GDN 状态里；(c) 单步：prefill 当前观测，解码推理文本或 5 个动作 token，再由冻结的 FSQ 解码器变成 30 Hz 的 5 行动作。*

### 组件5：数据流水线与 Agentic DAgger

是什么。把遥操作变成带推理的训练文档。预处理四步：关节数据经正运动学转成末端位姿、以 chunk 起点的实测位姿为基准取相对量、标定相机、掩掉 idle 与离群帧（留在上下文但不计损失）。标注靠三类信号：子任务边界（每个失败段单独标出、其动作不计损失）、每只臂的运动方向/速度/夹爪状态文本、物体轨迹（框和点）。一个标注 agent 据此写出计划与逐步 reasoning，失败段之后加一段反思与纠正。整份数据 13.5k 小时、808k 文档，其中 96% 是真实双臂遥操作。

为什么需要。光有动作学不到“为什么”；光有模型自造的 reasoning 又不知道哪句推理是真的对。这条流水线把推理锚在可核对的信号上（子任务边界、物体框、接触），并且造出用户改口这一分布：399k 条 steering turn、241k 条视觉问答。视频示范也是同一条路子造出来的——把一条 rollout 自己的顶视视频换掉开场的指令，就得到“照这个视频做”的文档，一共 54,009 份。

怎么做：<span class="mark-entity">Agentic DAgger</span>。在模拟里让 Ora 自己跑；一个 VLM supervisor 看 privileged 状态（物体位姿、接触）和最近的 turn，只在每个文本 turn、卡住约 50 个控制步、抓取脱手这三类事件上被叫醒。它先让 policy 自己恢复；只有卡住或跑偏时才回退到失败点、注入一句 steering，<span class="mark-strong">之后每一个恢复动作仍由 Ora 自己采样</span>——这就是“on-policy”的来源。回灌前把 steering 改成两种形态：留作用户干预，或改写成 Ora 自己的反思（hindsight relabeling）。最后一共 5,176 条 rollout、6,667 条修正（2,068 保留为 steering、675 改现有 reasoning、3,924 追加 self-reflection）。

代价。supervisor 用 privileged state，只在模拟里成立；这些 rollout 只覆盖 9 个 ABC 任务（拼写、相对放置、下棋）；真实世界里那些“说不清”的失败，这条流水线接不住——论文自己把人类遥操作留给了语言修不好的精细失败。

### 组件之间怎么连：一个 “spell AGI” 控制步的端到端路径

（分析者按 §5.5 与 Figure 9 串起来）

1. user turn 装进三路图像（按名字给，如 `base_0_rgb`、`left_wrist`，训练时还会被打乱顺序、改名、以 2% 概率丢一路）、20 维状态（256 档、三位数字文本，约 83 token）、以及可选的用户文字。
2. 这些 token 与历史一起 prefill：8 层 full attention 留下 KV，GDN 层把状态往前推一步。
3. 首 token 三选一。选动作 → 在动作词表内再自回归解 4 个 token，冻结的 FSQ 解码器一次前向解出 5 行动作；选思考 → DFlash2 起草 reasoning 文本，写完 `</think>` 后跟一句回复。
4. 5 行动作是相对观测时刻实测位姿的偏移，覆盖帧 $[t{+}5,\ t{+}10)$。解码这段的 166.7 ms 里，机器人还在执行上一个 chunk，所以没有停顿，也不需要 overlapping chunk、时间集成或 inpainting。
5. 下一步到来时，上一个 transient 步的 KV 被丢掉，GDN 状态保留，persistent 的 reasoning turn 与它的触发观测留在 full attention 里。

### 关键公式总览：三处“为什么这样写”

（这一小节把前面散落的式子收拢成可推导的三条；符号与编号按原文。）

**一、为什么掩码和缓存能是同一个函数**：训练时的 Eq 5.8 只在前向里决定“query $q$ 能看哪些 key $\kappa$”；推理时把同一条件作用在缓存上，等价于“只保留被允许的 key 的 KV”。二者相等的前提是位置编号也必须一致，所以才要 MRoPE 重索引（每个控制步从 persistent 前缀末尾重新编号）。若只做推理期驱逐而训练时用普通因果掩码，模型会看到它在训练里从没见过的注意力格局；反过来若训练用掩码、推理不驱逐，上下文就会按 episode 长度增长。这是这套设计里唯一一处“必须两边同时改”的地方。

**二、为什么 $\mu$-law 能把精度挪到小动作上**：对 Eq 5.7 求导得

$$F_{\mu}^{\prime}(y)=\frac{\mu}{\ln(1+\mu)}\cdot\frac{1}{1+\mu\lvert y\rvert/c}$$

在原点 $F_\mu'(0)=\mu/\ln(1+\mu)\approx 8.7$，在截断处 $\mu/\big((1+\mu)\ln(1+\mu)\big)\approx 0.28$，相差 $(1+\mu)=31$ 倍。压扩空间里一个固定的重构误差 $\epsilon$，落到归一化空间的原点附近变成 $\epsilon/8.7$，落到极值附近变成 $\epsilon/0.28$——同一个网络、同一份比特预算，精度被重新分配了。拐点 $\mu\lvert y\rvert/c=1$ 在 $\lvert y\rvert\approx 0.13$，按平移尺度 $s\approx 10$ cm 算约 1.3 cm。

**三、为什么 4,096 个码要按 8×8×8×8 拆**：FSQ 不学码表，而是把每个 latent 投影到 4 个标量、每个标量取 8 级（半整数刻度使 8 级关于 0 对称），再按混合基数打包：

$$k=512\,n_{1}+64\,n_{2}+8\,n_{3}+n_{4}\in\{0,\dots,4095\},\qquad \tilde z_i=\tfrac{L-1}{2}\tanh(z_i)$$

这样就没有 VQ 的码本坍缩、承诺损失和码本更新，梯度靠 straight-through 估计器穿过 rounding。代价是每级的间距是硬的：把码表从 4,096 加到 8,192（8,8,8,16）能降平均重构误差，但 16 级那条轴的相邻码在动作空间里更远，单 token 出错会把静止臂挪 2.0 mm 而不是 0.67 mm（Table 5），所以作者要的是退化得温柔的那个。

---

## 4️⃣ 实验部分怎么读

### 实验设置

模型：一个通用（generalist）checkpoint，200 次 Dr. GRPO 更新后不再做任何任务微调；BF16 与原生 FP8（w8a8）两种服务；只用 RGB、不用 depth；评测用 131k 常驻上下文，文本温度 0.0（top-k 10）、动作温度 0.05（top-k 25）。

真实世界：两个独立第三方零样本基准，硬件都是双臂 YAM 机器人。<span class="mark-entity">RoboCurve</span> RoboDojo-RC Tier 1（6 个真实任务 × 20 次 = 120 次尝试，0–1 milestone 打分）；XDOF Ember-0（16 个任务 × 30 次尝试，每试最多 30 分钟）。RoboColosseum（Open Bimanual YAM track）只给了“不微调的最好开源 RFM”这句结论，没有数字。Ora 是原生端到端，对照的 VLM 与 coding agent 走各自标准的工具调用 / 代码 harness。

模拟：<span class="mark-entity">ABC</span> 的 29 个任务（灵巧与动力学 10、接地 2、符号与长程 11、计数与记忆 6）、20 个固定种子、共 580 次尝试；75 个桌面推理任务、20 种子、1,500 个 episode；9 个 VLM 基准、15,923 个样例、22 个 split、thinking 关。Tier 2 参考是七个前沿模型，零样本工具调用，给 RGB-D、IK 控制器、暂停的模拟器，不给 privileged state，属于另一套协议。

指标：二元任务成功率（“达成并在 episode 结束前保持”）；Tier 2 另报终止方式诊断；VLM 用宏平均准确率。没报告的：真实世界基准的方差（第三方单次评测，每任务 20/30 次）；ABC 上 Ora 的 RL 训练集就包含这 29 个任务，属于 in-distribution——作者对此明说。

### 核心结果

真实世界（Figure 7，零样本文第三方评测）：

| 基准 | Ora（原生端到端） | 最强对照 | 备注 |
|---|---|---|---|
| RoboCurve RoboDojo-RC Tier 1 | 53.5%，平均 32 s | Astra Codex 97.3%，5.6 min | 19 个系统里最快；开源机器人模型最高 |
| XDOF Ember-0 | 44.7%，3.07 min，0.13 s 预测延迟 | Astra 6.3 77.2%，16.9 min | 严格完成率 10.8% vs 52.7% |
| RoboColosseum（Open Bimanual YAM） | 不微调最好开源 RFM | — | 原文未给分数 |

RoboCurve 的 53.5% 是六个任务平均：Stack Bowls 96.3、Store In Safe 93.8、Sort Objects 54.2、Pack and Pour Fruit 27.0、Cap Pen 25.8、Stand Up Bottles 24.3——任务之间差得很大，平均掩盖了两个 20% 档的任务。Ember-0 上 Ora 的放弃率是 0.0%（其余 11 个前沿模型 17.8–76.7%），且第一分钟就完成 41.6% 的子任务；但慢模型靠多次重试把“整题做完”做出来了，10.8% 对 52.7% 这个差距作者自己写进了 limitation。

ABC 模拟（Table 1；29 任务 × 20 种子 = 580）：

| 系统 | 灵巧 | 接地 | 符号 | 计数/记忆 | 全部 | 成功者耗时 | 输入 token |
|---|---|---|---|---|---|---|---|
| Ora，pre-RL | 41.0 | 70.0 | 48.2 | 39.2 | 45.3 | – | – |
| **Ora，post-RL，BF16** | **56.5** | **87.5** | **78.6** | **83.3** | **72.6** | – | – |
| Ora，post-RL，FP8 | 52.0 | 90.0 | 73.6 | 81.7 | 69.0 | 0.43 min | 0.24M |
| GPT-6.2 Astra（Tier 2 参考） | 9.5 | 75.0 | 20.0 | 59.0 | 28.3 | 11.9 min | 4.28M |

200 次 on-policy Dr. GRPO 把同一个 9B checkpoint 从 <span class="mark-number">45.3%</span> 抬到 <span class="mark-number">72.6%</span>（421/580，ever-success 74.1%），原生 FP8 服务保到 69.0%（400/580）——量化掉了 3.6 个百分点。Tier 2 的七个零样本工具调用模型，最高 GPT-6.2 Astra 28.3%；29 个任务里有 8 个在所有七个模型上都是 0 次成功（Table 14 标 †），而 Ora 在那 8 个里解出 5 个（LEGO 分拣 80%、螺栓螺母分拣 75%、扫纸屑 35%、多抽屉搜寻 35%、挂杯子 20%），剩下三个（传送带抓取、托盘平衡、下棋摆盘）仍是 0%。速度上 Ora 的成功者平均 25.7 秒（中位 19.6 秒），比 Astra 的 11.9 分钟快 27.8 倍；跨全部 580 次尝试，中位数 0.42 分钟。

75 个桌面推理任务（Table 2，1,500 episodes）：成功率从 10.5%（157/1,500）到 36.2%（543/1,500），解出的任务从 29/75 到 49/75。涨幅最大的是 RoboDojo 谜题 +41.7 pp（到 48.3%）、分类排序 +33.5 pp；四个多轮棋盘游戏两边都是 0.0%。

多模态保持（Table 3，9 个基准）：原版 Qwen3.5-9B 70.3%，pre-RL 64.2%，post-RL 65.5%（比 pre-RL 还涨 1.3 pp，9 个里 6 个改善）。相对原版退化落在 OCRBench（−9.6 pp）和 RoboSpatial（−19.4 pp），MMMU 反而 +4.7 pp。

![Figure 7: 两个真实世界基准上的速度-能力前沿](/img/ora-real-time-long-context-robot-intelligence/img_11093b7226a93833536d244d669025fcc46260b6c12455c14beba0a3380a1377.png)

*图注（原文 Figure 7）：横轴是每次尝试的平均时间（(a) 为对数，(b) 为线性），纵轴是能力。Ora 在前沿最左端：RoboCurve 上 32 s 拿到 53.5%，Ember-0 上 3.1 min 拿到 44.7%；图中金色圆点是 Ora，绿色为机器人模型，蓝色为前沿 LLM，棕色为编程 agent。*

### 消融与公平性

论文真正做完整的是 <span class="mark-strong">codec 的对照实验</span>（Table 5）：同一批 40M chunk 上改一件事，看小动作误差、静止臂偏差（bias）、单 token 影响、跨臂泄漏、夹爪 MAE、闭环漂移六个指标。几个关键格：

| codec | 小动​作误差 (<1 cm) | 大动作 (>8 cm) | 静止臂 bias | 单 token | 闭环漂移 |
|---|---|---|---|---|---|
| 0.4M, MSE, $\mu=0$（第一次部署） | 3.21 mm | 11.5 mm | 1.58 mm | 2.59 mm | 4.65 mm/s |
| 40M, MSE, $\mu=0$ | 1.78 mm | 9.5 mm | 0.31 mm | 1.32 mm | 1.54 mm/s |
| 40M, L1, $\mu=30$（Ora） | 1.31 mm | 13.7 mm | 0.12 mm | 0.67 mm | 1.04 mm/s |
| $V=8192$ | 1.11 mm | 11.4 mm | 0.14 mm | 2.04 mm | 1.27 mm/s |

这张表支持的是机制归因而不是单一相关：换数据（0.4M → 40M）让每个指标都变好；单换损失（MSE → L1）把静止臂偏差砍掉约 3 倍（1.58 → 0.50 mm）；单加压扩（$\mu$ 0 → 30）把小动作误差从 1.78 压到 1.31 mm 并让跨臂泄漏从 2.9 降到 1.1 mm，代价是大动作从 9.5 升到 13.7 mm。论文还附了一个失败案例：第一次部署的 codec 静止臂每秒漂 4.7 mm，把 round-trip 的 chunk 直接重放就复现了。

RL 前后的行为诊断（§7.3，580 个匹配场景）：规划 turn 每 100 个动作 chunk 从 2.89 增到 4.40（+53%），新赢下的 149 个 episode 上增 78%；第 90 百分位的 turn 长度从 65 词缩到 55 词；连续重复同一个计划的次数从 298 降到 18（16.6×）；达到目标后文本 turn 少 84%；在两边都解出的 251 个 episode 里，97.6% 是 RL 后先达标，中位用时 25.1 → 18.6 秒；“先达成又丢掉”的回归从 17.3% 降到 5.4%。这些都是同一份 checkpoint 的配对比较，是“RL 改了什么”的直接证据。

没做的对照有三处要紧：没有“不做驱逐 / 换全注意力”的消融，也没有和连续动作头（flow matching）在同预算下的对比；没有对 5-token 接口做 backbone 级消融（只在 codec 层比了 $V=8192$）；没有多随机种子的真实世界方差。公平性上，ABC 的 Tier 2 数字被反复标注为 not apples-to-apples（Ora 的 29 个任务在训练分布内、Tier 2 是零样本另套 harness），这点作者说得比读者会问的还清楚；真实世界基准里 Ora 走原生动作而对手走工具调用，比“时间”公平，比“智能”不公平——两条曲线量的本来就不是同一件事。

### 训练细节

Mid-training（§7.2、Table 4）：从 Qwen3.5-9B 初始化，4,098 个新 token 的 embedding 与输出行从 $\mathcal{N}(0,0.02^2)$ 抽；全部参数都训练，包括视觉编码器。每条序列 1,499,136 token，episode 不截断（放不下就跳过），机器人 episode 先占最多 1.43M，再用 VLM 共训文档填满；打包利用率 99.8%。AdamW，$\beta=(0.9,0.95)$，$\epsilon=10^{-8}$，weight decay 0.01（bias/范数/embedding/GDN 门控不加），梯度裁剪 1.0，线性 warmup 1,000 步后恒定 $2\times10^{-5}$；保留 Qwen 的单层多 token 预测头（辅助损失权重 0.1）；bf16 计算加 fp32 主权重。每步 4 条序列约 6M token，256 张 H200（CP64、HSDP8），跑了 100k 步，约 0.6T token 的序列容量。

RL（§7.3、§8.1）：Dr. GRPO，每个选中任务一组 16 个共享同一场景与策略版本的 episode，advantage 是 reward 减组均值、不除标准差；每个采样 token（首 token 决策、推理、动作、结束 token）都拿同一份 advantage，协议强制的 token 与观测 token 不算。PPO 裁剪 $1\pm0.2$，无 KL 惩罚、无参考模型，只用一个硬门槛——估计的 KL 超过 0.01 就拒绝这次更新；rollout 的策略最多旧一个版本。学习率 $2\times10^{-6}$、无 weight decay，200 次更新、104 个任务、240 张 H200（160 学习 + 80 推理），每次更新 15–20 分钟。奖励是任务自己的验证器分数归一化到 [0,1]，文本没有奖励（不评格式、不评接地、不评对错）。

数据（§6）：13.5k 小时机器人数据、808k 训练文档；约 96% 真实双臂遥操作（近两千个任务），模拟 3%、合成 1%；另有 100k 视频问答文档不带动作。codec 单独在 40M 真实 chunk 上用 L1 训（batch 8,192、250k 步）后冻结；DFlash2 起草器单独用软目标蒸馏训（lr $5\times10^{-5}$ 余弦、60k 步、每步草 15 个 token、16k 草稿词表）。

---

## 5️⃣ 学术评价

**优点：**

1. **主张和证据对得上**：论文的核心主张是“动作进词表后，LLM 的训练栈可以原样使用”，最直接的证据是 §7.3：Dr. GRPO 在 Miles + SGLang 上原样跑，200 次更新把同一个 checkpoint 从 45.3% 抬到 72.6%；对 diffusion / flow 系策略来说同一件事要依赖把去噪链当决策过程或往采样器里注噪的变通，而这里每个动作 token 的概率是精确的。
2. **训练/推理那条等式是硬工程设计**：用同一个掩码同时规定训练注意力与推理缓存，外加 MRoPE 重索引把 1M token 压回 262k 原生范围——这两件事都不难说、但都对不齐就会分布漂移。Figure 9 把它画成了“同一张矩阵的两面”，这是我见过的对“驱逐”最干净的表达。
3. **codec 那一节是整篇里写得最诚实的**：作者从一次真实故障（第一次部署的 codec 导致闲置手臂漂走，重放复现 4.7 mm/s）讲起，每个设计选择都在 Table 5 上标出增益和代价——包括压扩让夹爪 MAE 翻倍的代价。
4. **第三方真实基准 + 明确的 not apples-to-apples 声明**：两个独立的零样本真实机器人基准，Ora 在时间上是 19 个系统里最快的；同时作者把 Tier 2 参考数字的不可比性写在正文而不是脚注。

**局限：**

1. **关键架构选择没有消融**：没有“去掉驱逐”或“换成全注意力”的对照，也没有和连续动作头在同预算下的比较。于是“30 Hz 实时 + 1M 上下文”来自这套设计的哪一部分，只能从整体成绩反推。
2. **速度前沿的代价是完成率**：Ember-0 上严格整题完成 10.8% 对 52.7%（Astra 6.3），作者承认；在时间不受限的场景，这套系统目前不如慢而会重试的前沿模型。
3. **terminal reward 的副作用会污染真实部署**：显式 `<|robot_task_done|>` 终止从 62.4% 掉到 3.8%，说明模型学会了“不动撑到超时”比“冒险早停”更安全——在模拟里这是高招，在真机上意味着机器人不交还控制权。
4. **VLM 能力的回退不均衡**：OCRBench −9.6 pp、RoboSpatial −19.4 pp，虽然相对 pre-RL 涨了 1.3 pp；对一个宣称“保住 VLM 通用性”的工作，这是需要解释的地方。
5. **评测依赖 harness 定义**：RoboCurve / Ember-0 上 Ora 原生端到端、对手走工具调用；论文诚实地把这种对比定位为时间上的比较，但读者若把它读成“能力上超越前沿模型”，会读出论文本人没说的结论。

**待验证（分析者的疑问）：**

1. 1M 上下文到底被用到多少？评测只给 131k 常驻上下文，1M 这个数字来自训练序列长度与驱逐机制的上界，论文没有给“用/不用长上下文”的对照。
2. Agentic DAgger 只覆盖 9 个 ABC 任务，而 29 个任务里三个最难（传送带、托盘平衡、下棋摆盘）仍是 0%——这套流水线能不能扩到这些任务，没有证据。
3. GDN 状态能保留多少分钟前的视觉细节？召回例子成立是因为那次观察被留成了 persistent；真正只存在于 GDN 状态里的记忆有多可靠，论文没测。
4. 5 token / 60 bit 的接口在更高自由度（多指手、人形）上是否成立？作者把“token 预算与执行器维度解耦”当作可扩展性的论据，但没做实验。

---

## 6️⃣ 局限与可扩展方向

- 假设：5 token 的 20 维接口够用（当前 2 臂 × 6 DoF + 夹爪）。改变：自由度（多指手 20+ DoF）→ 看：小动作误差、闭环漂移、任务成功率 → 推翻条件：精度按自由度线性摊薄后漂移失控，或需要 token 数随 DoF 线性增长，“token 预算与执行器维度解耦”就不成立。
- 假设：被驱逐的细节可以只留在 GDN 状态里。改变：persistent 比例（把更多观测标成 persistent，或反过来）→ 看：长程召回任务的成功率与每 episode 的 KV 占用 → 推翻条件：召回率随 persistent 比例敏感下降，说明 GDN 状态不能替代精确记忆，驱逐的收益是拿记忆换的。
- 假设：terminal reward 足够。改变：加一个时间项或早停奖励 → 看：`<|robot_task_done|>` 终止率、严格完成率、平均耗时 → 推翻条件：加了时间项后严格完成率不降而终止率回升，说明当前 0% 早停是奖励缺项造成的可修问题，不是能力边界。
- 假设：VLM supervisor 的 privileged state 只在模拟里可得。改变：真实场景下改用纯相机输入的 VLM supervisor → 看：纠错成功率、Agentic DAgger 的可用样本率 → 推翻条件：没有 privileged state 后纠错质量崩塌，说明这条数据飞轮只在模拟里转得动。

---

## 7️⃣ 最后总结

Ora 的价值不在于它又刷新了哪个榜，而在于它<span class="mark-strong">证明了机器人策略可以不再是一个“机器人专用的架构”</span>：把动作变成词表里的 5 个 token，一个 9B 的 VLM 就能同时当推理器和控制器，还能吃下 LLM 那套 RL 与服务基础设施。它最硬的两块证据是同一份 checkpoint 上的 +27.3 pp（ABC，on-policy Dr. GRPO）与第三方真实机器人基准上 19 个系统里最快的 32 秒；最虚的一块是“长上下文到底用上了多少”，因为评测只给 131k、也没有驱逐的对照。要判断这套路线能走多远，最该先补的实验是把驱逐关掉、把上下文缩到 32k，看长程召回和 ABC 的长任务掉多少——那才是 1M token 这个数字真正的价格标签。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **动作进词表，架构不动**：5 个 FSQ token 编码 5 步双腕动作，与推理共用一条 token 流和一张 softmax，LLM 的 CE、GRPO、SGLang 全部原样可用。
> 2. **训练掩码 = 推理 KV 缓存**：只有 8 层 full attention（每 token 32 KiB），persistent 的指令与推理永久保留，常规步驱逐进 GDN 状态，靠 MRoPE 重索引撑住 1M token、5–10 分钟的 episode。
> 3. **结果与边界**：ABC 45.3% → 72.6%（BF16，200 次 Dr. GRPO），真实基准上 32 秒拿 53.5% 是最快；但严格整题完成率低于慢模型（10.8% vs 52.7%），三个高动态任务和四个棋盘游戏仍是 0%。
