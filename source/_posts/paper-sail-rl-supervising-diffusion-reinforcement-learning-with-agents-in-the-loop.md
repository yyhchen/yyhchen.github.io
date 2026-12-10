---
title: "Paper精读｜SAIL-RL: Supervising Diffusion Reinforcement Learning with Agents in the Loop"
date: '2026-12-10T10:24:40+08:00'
updated: '2026-12-10T10:24:40+08:00'
paper_reading: true
tags:
  - Paper精读
  - 扩散模型
  - 强化学习
  - Agent
categories: [智能体与Harness, Paper]
banner_img: /img/sail-rl-supervising-diffusion-reinforcement-learning-with-agents-in-the-loop/img_ae0150cc0425f54b8841e6ceaf36a6773983aed8fd5782cb71932d99d367c315.png
excerpt: "SAIL-RL 把扩散模型 RL 后训练的监督分布变成可更新对象：训练期 agent 每 10 个 update 看同 prompt 的生成图与逐题分数，改写 Prompt Skill 与 Rubric Skill 再生成下一批 prompt–rubric 对；FLUX.2 DiffusionNFT 上 CVTG 词准确率 41.73→59.53，八项均值 50.76→55.12，改的是练什么题、怎么判分，不是 RL 损失。"
math: true
---

# Paper精读｜SAIL-RL: Supervising Diffusion Reinforcement Learning with Agents in the Loop

> [!abstract] 一句话结论
> SAIL-RL 把扩散模型 RL 后训练里的“监督分布”本身变成可更新对象：一个训练期 agent 每 10 个 update 看一组同 prompt 的生成图和逐题分数，改写 <span class="mark-entity">Prompt Skill</span> 与 <span class="mark-entity">Rubric Skill</span>，再用新 skill 生成下一批 prompt–rubric 对；在 FLUX.2 的 DiffusionNFT 配置上，CVTG 词准确率从固定监督的 <span class="mark-number">41.73</span> 提到 <span class="mark-number">59.53</span>，八项平均从 <span class="mark-number">50.76</span> 提到 <span class="mark-number">55.12</span>。它的价值不在改 RL 损失，而在证明了“练什么题、怎么判分”可以跟模型一起演化。

> [!cite]- 论文信息（点开折叠）
> - 论文标题：SAIL-RL: Supervising Diffusion Reinforcement Learning with Agents in the Loop
> - arXiv：[https://arxiv.org/abs/2612.11205](https://arxiv.org/abs/2612.11205)（v1，2026-12-07，cs.CV）
> - 作者：Junyi Wu, Yuchao Gu, Junyu Chen, Wenhang Ge, Song Han, Han Cai（通讯：Han Cai）
> - 机构：NVIDIA
> - 项目页：[https://nvlabs.github.io/AnyFlow/sail-rl/](https://nvlabs.github.io/AnyFlow/sail-rl/)
> - 日期：2026-12-07
> - 阅读范围：正文 §1–§6、附录 A–F 全部读过；Table 1–3、S1–S2 与 Figure 1–5 逐项核对；附录 F 的 26 个定性样例抽读，未逐张做像素级比较。verifier 校准、agent token 成本、随机种子、重复训练次数均未报告。

---

## 1️⃣ 论文想解决什么问题

扩散模型做 RL 后训练，通常先准备一批训练 prompt，再为每个 prompt 配一组评分问题（rubric），训练时用多模态 verifier 给每张生成图逐题打分，分数聚合成 reward，最后用 Flow-GRPO 或 DiffusionNFT 更新生成器。问题在于，这套 prompt 和 rubric 往往在训练前就手工写好，之后固定不动。

固定监督会在两个地方失效。第一，prompt 分布可能跟模型当前能力错位：模型已经学会的任务还在反复练，真正不会的约束却没有题去暴露。第二，rubric 可能看不出好坏图的差别：一个“文字是否清晰”的通用问题，对正确时间和错误时间的登机牌都给高分，模型就收不到“时间写错了”的信号。

论文用一个具体例子把第二个失效说透。Figure 2 里，左图是 `CENTRAL 09:15`，右图是 `CENTRAL 09:13`。问“文字是否清晰”，两张图分别得 0.96 和 0.95，差 0.01；问“CENTRAL 是否 09:15 发车”，左图 0.94、右图 0.18，差 0.76。同一个 verifier、同一组图，只换问题，区分度就从几乎为零变成可用的奖励信号。

已有工作分别补过几块：更好的 reward model、更稳的 RL 算法、课程学习/弱项定向的数据生成、prompt rewriter、以及从偏好或 prompt 自动生成 rubric 的方法。它们没有同时做一件事——让 prompt 和 rubric 在训练中一起变，并且用同一组 rollout 的图像和逐题分数来判断该改哪一边。

这就引出论文的核心矛盾：只改 prompt，模型会被要求练新约束，但旧 rubric 不检查这些约束，奖励仍然看不见错误；只改 rubric，评分变细了，但训练题还是老样子，模型没有机会在新约束上得到反馈。两者必须成对演化，否则监督信号会在“题”和“分”之间断开。

> [!ed-quote] 这篇论文真正想说的
> 监督的瓶颈不在“奖励模型够不够强”，而在“奖励问的问题是不是当前模型真正会错的地方”；换一个更强的 verifier 也救不了问错的问题。

---

## 2️⃣ 核心洞察

> [!important] 四条核心洞察
> 1. **监督不是一个固定数据集，而是一个随训练变化的分布。** 论文把第 $t$ 次 review 时的训练对分布写成 $D_t(p,Q)=D_t^{\mathrm{prompt}}(p)D_t^{\mathrm{rubric}}(Q\mid p)$：Prompt Skill 控制前半项，Rubric Skill 控制后半项。这个分解是概念框架，不是可直接优化的目标，但它把“改题”和“改判分”放进了同一个坐标系。
> 2. **诊断要用同 prompt 的组内对比，而不是单张图的绝对分。** 每个 prompt 生成 14 张图，agent 看的是这一组里低分图的共同失败、以及逐题分数与图像可见错误是否对得上。单张图只能告诉你“这张不好”，组内对比才能告诉你“模型是不会，还是 rubric 没看见”。
> 3. **Prompt Skill 和 Rubric Skill 必须互相追着走。** Prompt Skill 增加“把时间绑到目的地、再加站台和场景”的约束，Rubric Skill 就要补“这个目的地是否在指定时间发车”的问题；否则新约束只是 prompt 里的文字，不会进入 reward。
> 4. **只改文本 skill，不动 verifier 和 RL 优化器。** agent 不训练、不参与推理，训练时只改可读写的 authoring 指令；这样增益可以归因到监督分布，而不是“换了一个更强的奖励模型”。

![Figure 4：SAIL-RL 的双循环总览](/img/sail-rl-supervising-diffusion-reinforcement-learning-with-agents-in-the-loop/img_f34c8d54491b9ec227810051d881c6f63cbbcac018566d5a027e15639ab493ad.png)

*图注：上层是常规扩散 RL 内循环——prompt 与 rubric 进入分组随机去噪，verifier 产出逐题分数矩阵，聚合成 $R_i$ 与组内优势 $A_i$，再用 Flow-GRPO 更新 $\theta$；下层是 SAIL-RL 外循环——同一批 rollout 的图像和逐题分数进入 Rollout Reflection，改写 Prompt/Rubric Skills，再由 skill 写出下一批 prompt–rubric 对。两个循环共享生成器和 verifier，只有文本 skill 在变。*

这里最值得学的是<span class="mark-strong">“证据的粒度”</span>。很多 agent 自改进工作让模型看一个总分或一段自然语言反馈，然后改 prompt；<span class="mark-entity">SAIL-RL</span> 让 agent 看的是逐题 Yes 概率和同 prompt 的 14 张图。前者回答“哪条要求没满足”，后者回答“这是偶发还是系统性失败”。没有这两层，agent 只能凭总分猜，容易把“模型不会”误判成“题目太难”，或者把“rubric 没问”误判成“模型已经会了”。

---

## 3️⃣ 方法解读

这一节按一条训练样本的生命周期拆：先定义样本和奖励，再看 agent 如何选证据、如何反思、如何把反思写成 skill、如何用 skill 生成下一批题，最后看它如何防止多轮改写把方向带偏。

### 组件1：训练对、逐题分数与几何平均奖励

**是什么。** 一个训练对写成 $c=(p,Q^{\mathrm{sem}},Q^{\mathrm{qual}},\rho)$。$p$ 是 prompt，$Q^{\mathrm{sem}}$ 是语义问题（物体、属性、空间关系、精确文字），$Q^{\mathrm{qual}}$ 是质量问题（边界、笔画、渲染完整性），$\rho$ 记录这个对来自哪个任务族、哪次 review、哪版 skill。$\rho$ 不进入奖励，只用于后续追溯。

**为什么需要。** 如果只给一个整体的图像质量分，agent 无法知道该改 prompt 还是改 rubric；分开语义和质量，才能定位“内容错了”还是“内容对但渲染糊了”。provenance 则是多轮改写的审计线：没有它，后面看到一条坏样本，不知道是哪版 skill 写出来的。

**怎么做。** verifier 对每个原子 yes/no 问题 $q$ 输出归一化的 Yes 概率：

$$
a(x_i,q)=\frac{P_V(\mathrm{Yes}\mid x_i,q)}{P_V(\mathrm{Yes}\mid x_i,q)+P_V(\mathrm{No}\mid x_i,q)}
$$

再分别对语义和质量两通道取平均：

$$
\bar a^k(x_i,c)=\frac{1}{|Q^k|}\sum_{q\in Q^k}a(x_i,q),\quad k\in\{\mathrm{sem},\mathrm{qual}\}
$$

最后用几何平均合成 reward：

$$
R(x_i,c)=\sqrt{\bar a^{\mathrm{sem}}(x_i,c)\,\bar a^{\mathrm{qual}}(x_i,c)}
$$

> 人话：语义和质量各算一个平均分，再用几何平均合成；哪一路很低，总分都会被拉下来，质量分再高也不能替语义分兜底。

**代价。** 几何平均假设两个通道同等重要，且通道内部等权；如果某类任务的质量问题数量远多于语义问题，通道平均能抵消题数差异，但也抹掉了单题重要性。论文没有学习通道权重，也没有报告不同聚合方式的消融。

### 组件2：组内优势与“缺题”问题

**是什么。** 对同一个 prompt 采样 $G$ 张图，得到 $R_i$，用组内标准化算优势：

$$
A_i=\frac{R_i-\mu_R}{\sigma_R+\epsilon},\quad \mu_R=\frac{1}{G}\sum_{j=1}^{G}R_j
$$

**为什么需要。** Flow-GRPO 是组相对优化：它只关心同一组里谁比谁好，不关心绝对分。这个设计对 reward 的尺度不敏感，但也意味着——如果 rubric 漏掉某个要求，组内所有图在这个要求上都得同样的分，标准化不会凭空造出差异。

**怎么做。** 每个 prompt 的 14 张图共享同一套问题；verifier 逐题打分；按上式算优势；Flow-GRPO 用裁剪的 policy-ratio 目标更新去噪策略，DiffusionNFT 则用前向过程的 flow-matching 目标接收正负信号。SAIL-RL 只改进入这两套更新器的训练对，不改它们的损失。

**代价。** 组内标准化会放大微小差异；如果 verifier 对某题的打分噪声很大，优势里会混入噪声。论文没有给 verifier 的校准误差，也没有做多随机种子的方差分析。

### 组件3：Rollout Reflection——先看组，再看族

**是什么。** 每 10 个 update（冷却期除外），agent 从最近十个 update 的 rollout 里选证据组。每组至少有 4 张有效图；按组内 reward 标准差从大到小排序，标准差相同再看新旧；每组只给 agent 看四张最低分的图，连同 prompt、逐题分数和 revision provenance。一次 review 最多 <span class="mark-number">32 组</span>。

**为什么需要。** 只给最高分/最低分单图，agent 容易把偶发失败当系统性问题；只给统计量，又看不到具体错在哪。四张低分图加逐题分数，刚好能回答三个问题：这组图共同缺什么、哪些错误已经被现有问题抓到、哪些可见错误没有被问题覆盖。

**怎么做。** 先做组级视觉诊断：记录可见失败、失败模式、图像与分数的矛盾、可能的 rubric 缺口，以及对后续训练的含义。再做族级 review：把视觉发现、近期 reward/曝光统计、当前 revision、preset skill 摘要和 Review Memory 合在一起，提出最多 3 个 ADD/EDIT/DELETE 操作；每个操作必须写明目标、内容、支持它的组 ID 和理由。证据不足时可以明确“不改”。

**代价。** 证据选择偏向高方差组，可能忽略“所有组都稳定通过”的能力——这些能力也许该被组合进更难的题，而不是继续练。论文没有报告被跳过组的影响，也没有给“32 组、每组 4 图”的选择做消融。

### 组件4：Skill 的表示——preset、Golden Wiki 与 Review Memory

**是什么。** 每个任务族有一份 preset Prompt Skill 和 Rubric Skill。Prompt Skill 定义这一族要练什么、场景怎么变、约束怎么表述；Rubric Skill 分语义和质量两部分，规定如何把 prompt 里的可见义务拆成原子问题、如何给质量问题挂语义父节点。另有 Golden Wiki 提供跨族的写作原则，reference statistics 提供难度和题量预算，Review Memory 保存上一轮教训。

**为什么需要。** 如果每轮都让 agent 从零写，风格会漂移，题目会越写越像清单；如果只让 agent 看最新一轮，它又会反复发现同一个问题。preset 提供稳定底座，Golden Wiki 提供跨族原则，Review Memory 只传“教训”不传整段轨迹，三者分工不同。

**怎么做。** 在线 revision 只改 preset 的某一节（prompt / semantic / quality），并记录支持它的组 ID 和理由；下一轮 authoring 时把 preset、reference stats、Golden Wiki、review brief 和适用 revision 一起给 agent。review 可以保留一个没有足够证据的 suggestion，放进 rejected-suggestions 记录，等后面 rollout 再验证。

**代价。** skill 是自然语言，版本之间没有可执行的语义约束；两次 revision 可能互相矛盾，系统只能靠 review 时回看证据来发现。论文用 provenance 追到 revision，但没有自动检测“新旧 revision 冲突”的机制。

### 组件5：Skill-Guided Authoring——先写题，再写判分

**是什么。** agent 先用 Prompt Skill 写一个自然、密集、单图的 prompt，固定实体、属性、文字和关系；再用 Rubric Skill 从这个已定稿的 prompt 推导语义问题，最后给每个语义要求挂质量问题。顺序不能反：先有可见义务，才有可验证的问题。

**为什么需要。** 如果先写问题再写 prompt，问题容易变成“先射箭再画靶”：问题问的是 agent 想考的，不一定是 prompt 真正要求的。先定稿 prompt 能保证每个问题都能在图上找到对应义务，也能让 prompt 的变化和 rubric 的变化保持同步。

**怎么做。** 每个任务族一次生成 5 个候选，39 族共 <span class="mark-number">195 个候选</span>；目标供给是每个 review 周期 <span class="mark-number">160 条</span>训练记录，对应 10 个 update × 16 个 prompt。候选先过 Rubric Critic：检查每个问题是否单条可见、语义要求是否由 prompt 支持、质量问题是否挂在正确的语义父节点、问题极性是否“Yes = 成功”。critic 可以 keep / revise / reject，优先局部改写而不是整条重写。接受的记录进入有界 reservoir，冷却期或供给不足时用 base-source 对补位。

**代价。** 195 个候选里只取 160 条，意味着每轮有大量生成被丢弃；论文没有报告 critic 的接受率、拒绝原因分布，也没有报告候选生成和 critic 的 token 成本。5 个候选/族是否足够覆盖难度，也没有做敏感性分析。

![Figure 3：Prompt 难度递进](/img/sail-rl-supervising-diffusion-reinforcement-learning-with-agents-in-the-loop/img_ae0150cc0425f54b8841e6ceaf36a6773983aed8fd5782cb71932d99d367c315.png)

*图注：同一块车站屏从单行 `CENTRAL 09:15`，到绑定两条出发时间，再到加入站台号与完整车站场景。Prompt Skill 每次只加一层约束，同时保留前面已经学会的要求；这张图说明“加难度”不是换一道完全不同的题，而是在同一能力上叠约束。*

### 组件6：维护——每 200 步清一次“活跃 revision”

**是什么。** 每 200 个 update，系统归档当前周期的 family 表现、活跃 revision 数量和上一轮 Review Memory，然后清空活跃 revision 和 authored-pair reservoir，开一本新的 family ledger；接下来 10 个 update 用 base-source 对做冷却，再恢复 agent authoring。

**为什么需要。** agent 会基于上一轮诊断继续改；如果上一轮诊断是错的，后面的题和 rubric 会沿着错误方向累积。清理活跃 revision 是把“这一周期的临时判断”与“长期 preset/Golden Wiki”分开，避免错误被无限继承。

**怎么做。** 归档摘要保留经验，但不再作为活跃约束；冷却期让训练回到固定 base 分布，给 agent 一个重新评估当前模型的窗口。论文用 Figure 5 做维护消融：同一 FLUX.2 + DiffusionNFT 设置下，去掉维护的灰色曲线在后半程先掉 LongText，再掉构图和 HPSv2.1；保留维护的绿色曲线维持更高。

**代价。** 200 和 10 这两个数没有做敏感性分析；冷却期用 base 对，既清掉了 revision，也换了数据分布，两个因素混在一起，无法单独归因。维护消融只在一个模型、一个优化器上做了一次，没有重复种子。

### 组件7：端到端数据流与训练预算

**是什么。** 每个配置训练 1,000 个 update；每个 update 16 个 prompt × 14 张图 = 224 张图，合计约 <span class="mark-number">22.4 万张</span> rollout；图像 512×512，CFG 4；两个节点各 8 张 H100，每节点 7 张跑策略、1 张跑冻结 verifier。

**为什么需要。** 这个预算决定了 agent review 的频率和证据量：每 10 个 update 一次，意味着约 100 个 review 点（冷却期跳过），每次最多 32 组 × 4 图，agent 实际看到的图只占 22.4 万张的很小一部分。SAIL-RL 不是“看完所有数据再改”，而是“抽样看最可疑的组”。

**怎么做。** 默认 author 是 Codex + GPT-5.6-Sol；agent 只训练期使用，不参与推理。verifier 固定为 Qwen3-VL-30B-A3B-Instruct；RL 优化器固定为 Flow-GRPO 或 DiffusionNFT。agent 的 review 频率、维护周期、冷却长度都在附录 Table S1 里固定。

**代价。** 22.4 万张图 × 多轮 agent 视觉审查 + 195 候选/轮的 authoring，训练成本显然不低；论文没有给 agent token 数、API 费用、wall-clock 或 GPU-hour 对比。这个缺口直接影响“值不值得用”的判断。

### 贯穿例子：同一块登机牌，从“能看”到“看得对”

把 Figure 2 的登机牌放进整个流程，能看清每一步在做什么。初始 Prompt Skill 只要求“生成一块显示出发信息的屏”，Rubric Skill 只问“文字是否清晰”；此时 09:15 和 09:13 都得高分，模型学不到时间错误。Rollout Reflection 看到同 prompt 的 14 张图里，低分图共同出现“时间不对但字很清楚”，逐题分数却几乎一样，于是判断：不是模型不会写字，是 rubric 没问时间。Rubric Skill 增加“CENTRAL 是否 09:15 发车”的原子问题；下一轮 authoring 的 Prompt Skill 又把“时间必须绑定到具体目的地”写进题面，并进一步加站台和场景约束。新题进入 RL 后，写错时间的图在这一题上得低分，组内优势把“写对时间”的方向放大。这个例子在论文里只用了 Figure 2 和 Figure 3 两处图，但它把“题—分—图”三者的闭环说清楚了。

---

## 4️⃣ 实验部分怎么读

### 实验设置

两个生成器：FLUX.2 Klein Base 4B 与 Z-Image Base。两个 RL 优化器：DiffusionNFT 与 Flow-GRPO。每个模型–优化器组合都比一个 AlphaGRPO 风格的固定监督基线：同样的 verifier、同样的 reward 计算、同样的 RL 更新，只是训练对固定不动。训练 1,000 步，16 prompts × 14 images = 224 张/步；512×512，CFG 4；两个节点 × 8 张 H100，7 张策略 + 1 张 verifier。评测用 GenEval、GenEval2 AM/GM、CVTG WA、LongText-EN、OneIG-EN、HPSv3、WISE 八项；FLUX.2 每图 20 NFE，Z-Image 16 NFE；平均值是八项原始分数的等权平均。

### 核心结果

![Figure 1：FLUX.2 + Flow-GRPO 的训练曲线](/img/sail-rl-supervising-diffusion-reinforcement-learning-with-agents-in-the-loop/img_dd56d08d51301ff58ba384dc02f6d8d48460dca5d43fbd6033053216d08ada71.png)

*图注：四个子图分别是 GenEval、GenEval2 AM、LongText-EN、HPSv2.1 随训练步数的变化；绿色实线是 SAIL-RL，灰色虚线是 AlphaGRPO。SAIL-RL 在中后期保持更高，LongText 波动更大，末点差距更明显。曲线没有误差带，正文也未报告种子数。*

| 模型 / 优化器 | 监督 | 八项平均 | CVTG WA | GenEval2 GM | HPSv3 |
|---|---|---:|---:|---:|---:|
| FLUX.2 + DiffusionNFT | AlphaGRPO 固定 | 50.76 | 41.73 | 36.10 | 10.19 |
| FLUX.2 + DiffusionNFT | **SAIL-RL** | **55.12** | **59.53** | **39.92** | **11.03** |
| FLUX.2 + Flow-GRPO | AlphaGRPO 固定 | 49.72 | 49.77 | 27.92 | 10.82 |
| FLUX.2 + Flow-GRPO | **SAIL-RL** | **51.31** | **55.81** | **29.04** | **10.93** |
| Z-Image + DiffusionNFT | AlphaGRPO 固定 | 57.77 | 66.33 | 42.54 | 10.44 |
| Z-Image + DiffusionNFT | **SAIL-RL** | **59.71** | **70.93** | **44.12** | 10.10 |
| Z-Image + Flow-GRPO | AlphaGRPO 固定 | 56.60 | 64.81 | 39.87 | 9.88 |
| Z-Image + Flow-GRPO | **SAIL-RL** | **58.30** | **68.36** | **41.68** | **10.04** |

四组平均的提升分别是 <span class="mark-number">+4.36、+1.59、+1.94、+1.70</span>；方向一致，幅度随模型和优化器变化。CVTG 的提升最大，从 <span class="mark-number">+3.55 到 +17.80</span>；GenEval2 GM 四组都涨，<span class="mark-number">+1.12 到 +3.82</span>；HPSv3 有一组倒退——Z-Image + DiffusionNFT 从 10.44 掉到 10.10，说明偏好分和 rubric 分并不总是同向。

FLUX.2 + DiffusionNFT 这一组最值得看：固定监督的 RL 把 CVTG 从基座的 48.43 压到 41.73，等于把文字渲染练坏了；SAIL-RL 把它拉到 59.53。<span class="mark-strong">固定 prompt/rubric 不只是“没提升”，它可能把模型推到一个更差的局部</span>——这是论文最有说服力的一条负面证据，也说明“有 RL 就会更好”不成立。

### 消融与公平性

**Prompt / Rubric 分开改。** Table 2 在 FLUX.2 和 Z-Image 上都做 Flow-GRPO。FLUX.2 上，固定监督平均 63.92，只改 Prompt 64.80，只改 Rubric 64.78，两者都改 66.28；Z-Image 上是 67.76、68.52、68.67、69.88。两个单 skill 版本都高于固定监督，合起来又比更强的单 skill 高 1.48（FLUX.2）和 1.21（Z-Image）。这说明“题”和“分”不是同一个杠杆，合起来才有额外增益。

**Agent 换人。** Table 3 用 Claude Code Opus 5.5、Codex GPT-5.6-Sol、Codex GPT-6.1-Sol 三个 author。FLUX.2 上平均 66.15 / 66.28 / 66.12，Z-Image 上 69.80 / 69.88 / 69.94；同一生成器内三个 agent 的差距最多 0.16，而相对固定监督的最小增益是 2.04。这个对照支持“增益不是某个 agent 的偶然发挥”，但也只覆盖了三个前沿闭源 agent。

**维护消融。** Figure 5 只做 FLUX.2 + DiffusionNFT 一组：去掉维护，灰色曲线后半程先掉 LongText，再掉 GenEval/GenEval2/HPSv2.1；保留维护，绿色曲线维持更高。作者把它解释为 authoring error 的累积。这个解释合理，但实验只改变“维护开/关”一个总开关，冷却期同时换了数据分布，无法把“清 revision”和“换 base 数据”分开。

**公平性缺口。** 两组对比的 RL 预算对齐（同样 1,000 步、同样 224 图/步、同样 verifier/优化器），但 authoring 预算没有对齐：SAIL-RL 每 10 步调用一次 agent，最多看 32 组 × 4 图，每轮生成 195 个候选；固定基线没有这些调用。论文没有给 agent token、API 费用、wall-clock 或 GPU-hour。也就是说，我们能看到“SAIL-RL 比固定监督好”，但还不能从这篇实验里区分“共同进化机制好”与“多花了大量 authoring 算力”。

### 训练细节与附录

附录 Table S1 固定了 1,000 updates、16 prompts/update、14 images/prompt、512×512、CFG 4、39 个 preset families、每 10 步 review、每 200 步维护、10 步冷却、<span class="mark-entity">Qwen3-VL-30B-A3B-Instruct</span> verifier、默认 <span class="mark-entity">Codex GPT-5.6-Sol</span>。Appendix C 说明了证据选择：每组至少 4 张有效图，按组内 reward 标准差排序，取每组最低分的 4 张，最多 32 组。Appendix D 说明了 authoring：39 族 × 5 候选 = 195，目标 160 条/周期，Rubric Critic 检查单题可见性、prompt 支持、父节点和极性。Appendix F 给了 26 个定性样例，覆盖构图、文字和开放请求；这些样例是挑选出来的，不是随机抽样，也没有给出这 26 个 prompt 上的胜率。

---

## 5️⃣ 学术评价

**优点：**

1. **问题切得准，而且用一个小例子把失效机制说透。** “文字清晰”对 09:15/09:13 都给高分，换成“是否 09:15 发车”立刻分开；这不是抽象地说“rubric 很重要”，而是把 reward 看不见错误的机制落到了两个分数上。Figure 2 是全文最有力的图。
2. **控制变量做得干净。** 四组主实验都固定 verifier、reward 计算和 RL 更新，只换训练对来源；Prompt-only / Rubric-only / both 的消融又把“题”和“分”拆开；三个 author 的对照把“某个 agent 的偶然性”压到 0.16 以内。这个实验矩阵比很多“agent 自改进”论文更扎实。
3. **敢报负面结果。** 固定监督在 FLUX.2 + DiffusionNFT 上把 CVTG 从 48.43 练到 41.73；SAIL-RL 在 Z-Image + DiffusionNFT 上 HPSv3 掉 0.34；FLUX.2 + Flow-GRPO 的 LongText 只涨 0.07。这些数字没有被藏起来，读者能看出方法不是全面赢。
4. **维护机制有明确的工程动机。** 多轮 authoring 会把错误诊断写进后续题面，SAIL-RL 用 200 步归档 + 10 步冷却把“临时 revision”与“长期 preset”分开；Figure 5 至少给了一个方向性的证据。

**局限：**

> [!ed-warning] 读这篇时最该盯住的缺口
> 固定基线没有 authoring 预算，SAIL-RL 的增益里有很大一块可能只是“多花了 agent 算力”；在作者补上同等算力对照前，不能把 <span class="mark-number">+4.36</span> 全部记在“共同进化”账上。

1. **Authoring 算力没有对齐，因果归因不够硬。** <span class="mark-strong">这是我最在意的一条</span>。SAIL-RL 每 10 步让 Codex 看最多 128 张图、生成 195 个候选，约 100 个 review 点；固定基线没有这些调用。论文没有 token/费用/GPU-hour，也没有“固定基线 + 同等 authoring 预算但只写一次”的对照。没有这个对照，<span class="mark-number">+4.36</span> 的平均提升里有多少来自“共同进化”，有多少来自“多花了 authoring 算力”，无法分开。站在作者角度，做一个完全同等算力的固定基线确实不容易，因为“固定”本身就意味着不随训练更新；但至少可以加一个“每 10 步随机换一批新题、不做反思”的强基线，或者把 agent 调用次数固定成预算再比较。
2. **没有种子/方差。** 表格和曲线都没有误差条，正文也没有说每组跑了几个种子。四组方向一致能缓解“偶然”的担心，但不能替代方差；尤其 Table 3 的 agent 差距只有 0.16，单次运行的噪声很可能就在这个量级。
3. **Reward hacking 没有被正面审计。** agent 同时写题和写判分，Rubric Critic 只检查“问题是否可见、是否由 prompt 支持、极性是否对”，没有检查“问题是不是变简单了”或“评分是不是更容易区分但离真实质量更远”。如果 agent 学会写更容易拿高分的题，reward 会上升，benchmark 未必同步。论文用外部 benchmark 做最终评测，能挡住一部分，但没有做“训练 reward 与人工质量判断”的相关性审计。
4. **泛化只到 benchmark，没有 held-out family。** 39 个任务族覆盖了 GenEval/CVTG/LongText 等能力维度，评测集与训练族在能力上高度重叠；论文没有报告“留出若干族不训练、只在评测时出现”的实验。因此“适应模型弱点”与“适配评测分布”在这套设置里无法完全分开。
5. **八项平均是原始尺度等权，量纲不一致。** GenEval 在 70–90 区间，HPSv3 在 10 附近；直接把八项原始分数平均，高尺度指标的绝对波动会主导平均值。论文给了逐项分数，读者可以自己看，但标题数字“平均 +4.36”容易被误读成八项都同等提升。
6. **维护策略是手工设定的，且消融不完整。** 200 步、10 步冷却是固定的，没有敏感性分析；冷却期同时清 revision 和换 base 数据，Figure 5 不能单独证明“清 revision”是原因。只在 FLUX.2 + DiffusionNFT 上做一次，外推性有限。
7. **Agent 依赖前沿闭源模型，缺 scores-only / image-blind 对照。** 三个 agent 都是强模型，没有弱 agent、开源 agent 或“只给分数不给图”的消融。论文的核心主张是“图像 + 逐题分数”提供诊断证据，但没有证明图像是必需的；如果只给分数统计也能涨，方法就可以更便宜。

作者承认的局限主要是固定监督会过时、需要维护；由本文证据直接暴露的是 HPSv3 倒退、LongText 几乎不涨、单次运行无方差；我自己的待验证疑问是算力对齐、reward hacking 和 held-out family。三类要分开看，不能把“作者没提”当成“论文没做”，也不能把“单次结果”当成“统计上可靠”。

---

## 6️⃣ 局限与可扩展方向

- **算力对齐的固定基线。** 假设增益主要来自共同进化，而不是更多 authoring 算力；改变“固定基线也每 10 步用同等 token 生成新题，但不做反思”这一项；看八项平均和 CVTG；如果新基线追平 SAIL-RL，说明增益主要来自“更多新题”，而不是“反思后改 skill”。
- **随机 skill 变异对照。** 假设反思有方向性；把 agent 的反思输出替换成同样长度的随机 skill 编辑，保持调用次数和候选项数不变；看平均和训练稳定性；如果随机变异也涨，说明“改文本”本身就能带来多样性，反思的贡献被高估。
- **Held-out family。** 假设方法能迁移到没见过的任务族；留出 5–8 个族不参与 authoring，只在评测时用；看这些族的分数；如果 held-out 族不涨，说明当前增益有一部分是评测族适配。
- **Reward hacking 审计。** 假设 agent 没有把题变简单；对训练 reward 与人工/强模型的质量判断做相关性分析，或者固定一组“难题”只换 rubric；看训练 reward 上升时人工分是否同步；如果不同步，说明 rubric 被写松了。
- **Scores-only / image-blind agent。** 假设图像证据是必要的；给 agent 只提供逐题分数和 prompt，不提供图；看平均和 CVTG；如果差距很小，说明贵的视觉审查可以省掉。
- **维护策略的析因实验。** 假设“清 revision”而不是“换 base 数据”起作用；把维护拆成“只清 revision 不冷却”“只冷却不清 revision”“两者都做”三组；看后半程 LongText/HPSv2.1；如果只有冷却组不跌，维护的解释要改写。
- **更大模型与更多模态。** 假设方法随模型规模保持；在更大扩散模型、视频生成或 3D 生成上重复；看平均与训练成本；如果增益随规模缩小，说明它更像小模型的补丁。

---

## 7️⃣ 最后总结

SAIL-RL 把一个经常被当成“数据准备”的环节提到了训练循环里：prompt 和 rubric 不是一次性写死的配置，而是会随模型能力变化的监督分布。它最硬的证据是 FLUX.2 + DiffusionNFT 上的 CVTG——固定监督把 48.43 练到 41.73，SAIL-RL 拉到 59.53；再加上 Prompt-only/Rubric-only 的消融，说明“题”和“分”确实得一起改。

但它还不是一个已经证明“共同进化优于更多算力”的实验。authoring 预算没有对齐、没有种子/方差、没有 held-out family，reward hacking 也没有正面审计。把这些补上之前，我会把它看成一个有说服力的机制原型和一套可复用的 harness 设计，而不是“扩散 RL 后训练的新标准答案”。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 固定 prompt/rubric 会随模型变强而失效；SAIL-RL 每 10 个 update 用同 prompt 的 rollout 图和逐题分数改写 Prompt/Rubric Skills，再生成下一批训练对。
> 2. 在固定 verifier 和 RL 更新下，四组模型–优化器对比的八项平均提升 +1.59 到 +4.36；FLUX.2 + DiffusionNFT 的 CVTG 从 41.73 到 59.53，GenEval2 GM 从 36.10 到 39.92。
> 3. 最大缺口是因果归因：authoring 算力未对齐、无种子/方差、无 held-out family；它证明了机制可行，还没有证明“共同进化”本身比“更多算力”更划算。
