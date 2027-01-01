---
title: "Paper精读｜Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information"
date: '2027-01-01T14:08:00+08:00'
updated: '2027-01-01T14:08:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 强化学习
  - 特权信息
  - 教师-学生
  - 自蒸馏
categories: [强化学习与后训练, Paper]
banner_img: /img/pedagogical-rl-teaching-models-to-teach-themselves/img_6cd7a956204d73094c74e567bc0f8fbafc442fd5713e487a3b5eecf950ced9af.png
banner_img_height: 30
excerpt: "把特权信息从「打分」挪到「采样」：让同一模型的教师副本拿着答案/参考解/金文档，学会写出既正确、又学生自己跟得上的示范，学生再照做。判据是 Pedagogical Reward（正确性 × 可达性，合取且对单步跳跃与泄漏做平滑最大值惩罚）与 Pedagogical Thinking（先私下想、再写给学生看）——3B–14B 在五个任务上全线超过 GRPO 与 OPSD：hard math 平均 pass@4 57.8 vs 40.7，BrowseComp-Plus recall 25.2% vs 8.3%，分子生成 pass@1 11.05% vs 4.00%。"
math: true
---

# Paper精读｜Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information

> [!abstract] 一句话结论
> 把特权信息从「打分」挪到「采样」：让同一模型的教师副本拿着答案/参考解/金文档，学会写出<span class="mark-strong">既正确、又学生自己跟得上的示范</span>，学生再照做。判据是 **Pedagogical Reward**（正确性 × 可达性，合取且对单步跳跃与泄漏做平滑最大值惩罚）与 **Pedagogical Thinking**（先私下想、再写给学生看）——3B–14B 在五个任务上全线超过 GRPO 与 OPSD：hard math 平均 pass@4 <span class="mark-number">57.8</span> vs 40.7，BrowseComp-Plus recall <span class="mark-number">25.2%</span> vs 8.3%，分子生成 pass@1 <span class="mark-number">11.05%</span> vs 4.00%。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information
> - **arXiv**：[https://arxiv.org/abs/2612.47284](https://arxiv.org/abs/2612.47284)
> - **作者**：Souradip Chakraborty\*, Noah Ziems\*, Furong Huang, Meng Jiang, Amrit Singh Bedi, Omar Khattab（\* 共同一作）
> - **机构**：MIT / Laude Institute / University of Notre Dame / University of Maryland / University of Central Florida
> - **日期**：2026-12-29
> - **阅读范围**：正文 §1–§6 + 附录 A–F（Table 1–6、Figure 1–13；Figure 10 只依据正文与图注）

---

## 1️⃣ 论文想解决什么问题

先看论文 Figure 2 那个问题：「飞机 9 点从 SFO 起飞、5 点落在波士顿，飞多久？」答案是 5 小时。学生自己做得出每一小步——钟面上 9 点到 5 点是 8 小时，波士顿比 SFO 早 3 小时，8 减 3 得 5——可它自己凑不出这条链：要么直接说「5 小时」（对，但跳过了所有步），要么说「8 小时」（漏了时区）。拿得到答案的教师写得出一条正确解，写出来的往往是「答案是 5 小时」这种只有知道结果才说得出口的话，学生抄不到技巧，只学会依赖。

常规 on-policy 后训练的目标是 $\max_\theta \mathbb{E}_{\tau\sim\pi_\theta(\cdot\mid x)}[R(x,c,\tau)]$：特权信息 $c$（数学题的最终答案、代码的参考解、深度研究的金文档、回归任务的参考分）只在算奖励那一刻出现。模型在难题上 $n$ 次采样全败时，二值奖励整组为零，梯度没有方向。<span class="mark-entity">OPSD</span> 把 $c$ 给了教师，但教师只能对<span class="mark-strong">学生已经采出来的前缀</span>逐 token 打分，而这些前缀对学生分布以外的教师是分布外输入：Appendix E 的 Figure 9 里，拿得到答案的 Qwen3-4B-Thinking-2507 从零解题 100%，去接学生 100 个 token 的前缀掉到 68%，接 8K token 掉到 52%，总跌幅 <span class="mark-number">48 个点</span>。论文还补了一刀：再完美的教师也只能监督学生没走的那条路的第一个 token——要评第 10 个 token，学生得先自己采出前 9 个。

绕开这个洞的做法一直是人工策展：做一批 mid-training 数据，先把模型喂到 RL 能起作用的水平（OctoThinker、mid-training 与 RL 交互那两条线）。作者要问的是：同一个模型能不能自己干？条件是把 $c$ 用在采样端而不只是评估端，而且采到的轨迹得同时满足两条——正确（$R(x,c,\tau)$ 高）与可达（每一步只用 $x$ 和前面的步骤，也像是模型自己会写的）。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **角色的反转：教师负责找轨迹，学生负责判可达。** OPSD 用 $c$ 评估学生的轨迹；PRL 把活拆开——教师 $\pi_T(\cdot\mid x,c)$ 用 $c$ 去找一条学生可能碰出来的解，学生的 next-token 概率 $\pi_S(\cdot\mid x)$ 反过来定义可达性 $G(\tau,x)$。原来抽不到正样本的那个 RL 问题，变成「教自写教师写示范」的简单 RL 问题。对应 §2.1 的 Algorithm 1 与 Figure 2。
> 2. **可达性不是「整条轨迹的似然」，是「没有一步是跳跃」。** 用 $\pi_S(\tau\mid x)$ 乘起来会罚「把难步拆成几步」：一个 1/100 的选择换成十个 1/2 的选择，轨迹概率反而小 10 倍，而每步都容易 50 倍；改用平均 surprisal，又能靠加几句容易的话稀释。Figure 3 里那个教师 199 个 token 的平均 surprisal 只有 0.96 nats，引用参考分 3.3/10 的那一步却是 8–15 nats。作者只用两个单步量：对 argmax 的偏离（$G_{\text{jump}}$）与知道 $c$ 后这一步抬高多少（$G_{\text{leak}}$），都取平滑最大值。对应 §2.2 式 (1)(2)。
> 3. **合取与 spike-aware 是机制，不是修辞。** 迷宫控制实验（Appendix A）：学生随机游走、自带路径走通约 1/7 亿；教师看得到终点、也能跳过锁门。把 $R\cdot G$ 换成 $R+wG$（六种权重全试），或把平滑最大值换成平均，学生成功率都从 <span class="mark-number">96.2%</span> 掉到 <span class="mark-number">0%</span>；$R+wG$ 下教师 99.8% 都成功，只是每次靠捷径。对应 Table 4 与 Figure 8。

![Figure 2: PRL 示意](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_6cd7a956204d73094c74e567bc0f8fbafc442fd5713e487a3b5eecf950ced9af.png)

*图注（原文 Figure 2）：飞行时间例子里三条教师 rollout 的正确性与可达性——(1) 直接说 5 小时（0.1）、(2) 算出 8 小时忘了时区（0.4）、(3) 显式处理 8 − 3 = 5 小时（0.9）；乘出来的教学奖励就是它要抬上来的量。*

> [!ed-quote] 换的不是目标，是特权信息住在哪一侧
> 这篇论文没改 GRPO 的更新式，也没训练更大的教师。它只是把 $c$ 从 reward 那一侧搬到 sampling 那一侧——OPSD 的失败点（教师读不懂学生的前缀）与 PRL 的成功（教师用 $c$ 先到终点、再倒着写）之间，只隔着这一个位置。

---

## 3️⃣ 方法解读

### 组件1：自教师与两阶段交替（Algorithm 1）

是什么。教师 $\pi_T$ 是学生 $\pi_S$ 的同模型副本，输入多一个 $c$。两阶段循环：Step 1 教师 RL——给定 $(x,c)$ 采 $n$ 条轨迹，用 $r_i=R(x,c,\tau_i)\cdot G(\tau_i,x)$ 做组内中心化策略梯度更新教师；Step 2 学生同化——收集 $R\ge\delta$ 的教师轨迹，让学生只看 $x$ 去模仿，之后可选地再做一段基于 $R$ 的 on-policy RL。下一阶段用更新后的学生重算 $G$。

为什么需要。不训教师、直接把它拿了 $c$ 的轨迹拿来 SFT，学生照样学会作弊：分子生成 pass@1 与基座相同（2.27%）、leak 66.22%；4B 回归 NMSE 0.774、leak 65.2%（Table 1 的 SFT on untrained teacher 行）。教师 RL 要把「知道答案」翻译成「学生跟得上」。

怎么做。输入是任务集上的 $(x,c)$、验证器 $R$、当前学生的可达性打分器 $G$；超参是阶段数 $P$、每阶段教师步数 $K$、每 prompt 的 rollout 数 $n$。输出是同化后的学生 $\pi_S$。教师更新用组内相对优势 $\big(r_i-\operatorname{mean}_j r_j\big)\log\pi_T(h_i,\tau_i\mid x,c)$（含教师私有思考 $h$，见组件3）。日程逐任务不同（Table 5）：回归/硬数学/代码是「每个教师 checkpoint 都抽一批示范重训学生」；分子是「2 个阶段，第二阶段用更新后的学生重新给示范打分」；BrowseComp-Plus 是「教师 150 步 → 学生 SFT → 学生 RL 500 步」。

代价。同一模型要算两份 likelihood；教师 rollout 更长（含 $h$）；每个任务得单独定 $G$ 的形式与 (β, λ)。$P>1$ 只在分子任务用过，没有与 $P=1$ 的对照。

### 组件2：Pedagogical Reward——$G_{\text{jump}}$ 与 $G_{\text{leak}}$

是什么。<span class="mark-entity">Pedagogical Reward</span> 用一个分数 $G(\tau,x)\in[0,1]$ 测一条示范有多可达，只看学生的 next-token 概率，不引入另一个奖励模型。两个探针：

$G_{\text{jump}}$ 在每个位置比较教师选的 token 与学生 argmax token 的 log 概率差，再用 <span class="mark-strong">平滑最大值</span>（log-mean-exp）汇总——它能被最坏的单步拖累，也允许靠减少任一跳跃来拿分。

$G_{\text{leak}}$ 对每个 token 比较「学生看到 $c$ 时」与「没看到 $c$ 时」的 log 概率差，10-token 滑窗内取平均后再取最坏窗口，clip 到 $[0,10]$，$\gamma=0.3$。$c$ 若让某个词突然很顺畅就用得上它：那个「Smith 还是 Jones」的例子——两个作者对学生并列最可能，$G_{\text{jump}}$ 看不出问题，只有看了 $c$ 才知道该说 Smith。实验里窗口排除最终答案本身。

为什么需要。三组反例把「直接用似然」「用平均」「只用一个探针」都堵死了：直接 $\pi_S(\tau\mid x)$ 会罚「拆分」（1/100 对十个 1/2）；平均 surprisal 靠多加几步可预测的废话就能稀释（Appendix E 的 Figure 10：β=1 时加 1000 个可预测 token 让罚分从 5.4 掉到 1.1，β=5 时仍接近最大跳跃）；单一探针都有盲区——$G_{\text{jump}}$ 看不出 tie 型泄漏，$G_{\text{leak}}$ 看不出「私密地想到换元、学生自己想不出」这种跳跃。于是逐任务在二者里选，或取加权几何平均（Table 5）。

怎么做。式 (1)(2) 见下。二元 $R$ 下期望教学奖励等于教师成功率乘成功轨迹的平均可达性。合成方式按任务：4B/14B 回归用 $R_{\text{acc}}\cdot G_{\text{leak}}$；硬数学、代码、Llama-3B 用 $R_{\text{acc}}\cdot G_{\text{jump}}(\beta,\lambda)$；分子用 $R_{\text{acc}}\cdot(G_{\text{jump}}^{1}\cdot G_{\text{leak}}^{5})^{1/6}$；BrowseComp-Plus 用 $R_{\text{recall}}\cdot G_{\text{jump}}(0.25,1)$ 再减「没检索就下结论」的罚项。$G_{\text{jump}}$ 的定义是

$$
d^{\text{jump}}_t=\log\pi_S(a^{\max}_t\mid x,\tau_{<t})-\log\pi_S(\tau_t\mid x,\tau_{<t}),\qquad
G_{\text{jump}}(\tau,x)=\exp\Big[-\frac{\lambda}{\beta}\log\Big(\frac{1}{T}\sum_{t=1}^{T} e^{\beta d^{\text{jump}}_t}\Big)\Big]
$$

> 人话：每一步都问「要不是教师带路，学生自己最想说的会是这句吗？」——不是就记一笔差距；整条轨迹只看最糟的那几步（平滑版），于是把一步拆成几步就能摊薄这个差距。

$G_{\text{leak}}$ 的定义是

$$
d^{\text{leak}}_t=\log\pi_S(\tau_t\mid x,c,\tau_{<t})-\log\pi_S(\tau_t\mid x,\tau_{<t}),\qquad
G_{\text{leak}}(\tau,x;c)=\exp\Big[-\gamma\,\operatorname{clip}_{[0,10]}\Big(\max_w\frac{1}{k}\sum_{t\in w}d^{\text{leak}}_t\Big)\Big]
$$

> 人话：同一个学生、同样前缀，偷偷把答案给它再算一遍概率；哪 10 个连续词因为看了答案才顺口，就罚哪。

这里 β 控制「最大值有多硬」：β→0 时 $\frac1\beta\log\frac1T\sum e^{\beta d}$ 收敛到均值，β→∞ 时收敛到最大值，$\lambda$ 是整体权重。论文取 β 从 0.25（BC+）到 1.5（硬数学）；分子任务还额外把 4-gram 已出现过的 token 从 $d_t$ 里剔除，免得重复内容累积。

代价。$G_{\text{leak}}$ 相当于对同一段文字跑两遍学生前向（带 $c$ 与不带 $c$）；两个探针都只看 token 级证据，抓不到语义泄漏——Appendix F.2 里，带 Pedagogical Thinking 的教师查询词仍然写了「bone formation」（题面没有、只有金文档有）；论文自己标注了这句「though its query still introduces bone formation」。β、λ、k、γ 都是逐任务调的，没有敏感性分析。

![Figure 3: 泄漏的 surprisal 尖峰](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_bd4e0044dc9d7b87f55fe1c0db070fddf0246ce0d330063b87966b16907c8612.png)

*图注（原文 Figure 3）：教师受特权信息驱动的推理里，引用参考分 3.3/10 的 token 处 surprisal 冲到 8–15 nats，199 个 token 的平均只有 0.96 nats——平均 gap 看不见的那一步，正是 $G_{\text{leak}}$ 要抓的。*

### 组件3：Pedagogical Thinking——私密思考与示范分离

是什么。教师先在原生 think 块里私下想 $h$，再写一个 `<student_thinking>` 给学生的示范 $\tau$，最后给答案：$\pi_T(h,\tau\mid x,c)=\pi_T(h\mid x,c)\,\pi_T(\tau\mid x,c,h)$（式 3）。

为什么需要。若对教师整段推理都打分，「倒着想」找中间结论的那段也会迫使学生模仿——学生没有答案，学不来那段搜索。分开后，教师可以靠 $c$ 先走学生走不到的步，只把「怎么从题面走到这里」写给学生。反例很直接：分子生成去掉 <span class="mark-entity">Pedagogical Thinking</span>，pass@1 从 11.05% 掉到 3.82%、leak 从 0% 升到 30.00%；4B 回归 NMSE 1.045 vs 0.556、leak 20.5% vs 4.0%。14B 回归上学生本来就不常引用参考分（3.5%），改进也就小得多（0.590→0.554）——作者把这写成「当学生本来就不泄漏，余量也小」。

怎么做。打分只看 $\tau$，但梯度覆盖 $(h,\tau)$。学生的 SFT 目标是 ` thinking{student_thinking}</think>{answer}`，看不到 $h$；Appendix D 的教师 prompt 明确要求「Never mention the teacher, the hint, or that the answer was given」。对没有思考通道的 instruct 模型（Llama-3.2-3B、Qwen3-4B-Instruct），论文不用这一块，只用 $G_{\text{jump}}$（Table 5）。

代价。只对带思考通道的模型可用；$h$ 会拉长 rollout；论文没比较 $h$ 的长度/预算对结果的影响。BrowseComp-Plus 里还给教师加了「检索前作答」罚项，所以 4.2% vs 56.0% 的 early-answer 差距不能全记在 Pedagogical Thinking 头上（作者自己注明了）。

### 组件4：学生同化与 surprisal-gated imitation

是什么。学生的损失是按 token 加权交叉熵：

$$
\mathcal{L}_{\text{assim}}(\theta_S)=\mathbb{E}_{\tau\sim\tilde\pi_T}\Big[\frac{\sum_{t=1}^{T} w_t\,\ell_t(\theta_S)}{\sum_{t=1}^{T} w_t}\Big],\quad
w_t=\sigma\big(\kappa(\log\pi_S(\tau_t\mid x,\tau_{<t})-b)\big),\quad
\ell_t=-\log\pi_S(\tau_t\mid x,\tau_{<t})
$$

> 人话：学生觉得自己「这句我也会说」的 token 多学，觉得「这步我从来想不到」的 token 少学；$w_t\equiv1$ 就退回普通 SFT。

为什么需要。就算教师训好了，也会偶尔漏一步「太惊讶」的 token；等权 SFT 没法制裁。用学生自己的 log-likelihood 做门：越熟的 token 权重越高，而学生越练越好、门也越开（权重在更新前算好、更新时不反传，下一轮重算）。

代价。多了 $\kappa,b$ 两个逐任务超参（未列数值）；作者在 Appendix C.2 明说他们不假设教师采样的就是 $q^\star_S$，也不假设这个门控后的目标还保有 $q^\star_S$ 的梯度解释。

它的由来是 Appendix C.3 那个恒等式：记 $Z_\theta$ 为学生一次成功的概率，

$$
\nabla_\theta \log Z_\theta=\frac{1}{Z_\theta}\sum_\tau R(x,c,\tau)\,\pi_\theta(\tau\mid x)\,\nabla_\theta\log\pi_\theta(\tau\mid x)=\mathbb{E}_{\tau\sim q^\star_S}[\nabla_\theta\log\pi_\theta(\tau\mid x)],\quad q^\star_S(\tau\mid x,c)\propto\pi_S(\tau\mid x)R(x,c,\tau)
$$

> 人话：若学生能按自己的概率加权去采「对的说法」，模仿这些样本就是对 log 成功率做梯度上升；难在采到（$Z_\theta=0.01$ 时，8 次采样全败的概率 $0.99^8\approx92\%$）。

### 组件之间怎么连

端到端一遍：任务 $(x,c)$ → 教师采 $n$ 条 $(h_i,\tau_i)$ → 用当前学生算 $G(\tau_i,x)$（$G_{\text{jump}}$、$G_{\text{leak}}$ 或其几何平均）→ 乘上 $R$ 得 $r_i$ → 组内优势更新 $\pi_T$ → 收集 $R\ge\delta$ 的 $(x,\tau)$ → 打 surprisal 权重做学生 SFT → 可选学生 RL（用 $R$）→ 下一阶段用新 $\pi_S$ 重新给教师示范打分。学生最后只带走 `<student_thinking>` 里的思路，永远看不到 $h$、$c$ 或教师的存在。

---

## 4️⃣ 实验部分怎么读

### 实验设置

五个任务，特权信息 $c$ 各不相同；统一做法是教师与学生同模型、同初始化，学生永远看不到 $c$。

| 任务 | 特权信息 $c$ | 训练 / 评测 | 指标 |
|---|---|---|---|
| Reasoning-intensive regression（Math-Error Regression） | gold score（0–10） | ProcessBench 1,700 条 → 训练 300、留出 500；Qwen3-4B/4B-Thinking/14B-Thinking、Qwen3-4B-Instruct | NMSE↓ / CCC↑；贪婪解码，12,288–16,384 token 预算 |
| Hard mathematical reasoning | 最终答案 | MATH 上该模型几乎不会做的题；Qwen3-4B-Thinking-2507 评测 AIME 2025 / BeyondAIME / HMMT Feb&Nov 2025；Llama-3.2-3B-Instruct 评测 AIME 2020–2024 | pass@4（16K 预算） |
| Hard code generation | 参考解 | 200 道 APPS 题（Qwen3-4B-Instruct-2507 8 次全败）；评测 APPS-Eval Hard + LiveCodeBench Hard | pass@8 |
| Molecule generation | 参考产物 | ether0 反应预测；500 训练 / 200 验证 / 500 测试，按分子骨架不重叠；Qwen3-14B-Thinking | pass@1 / pass@8（每题 8 采样，RDKit 规范化含立体化学全同才算对） |
| BrowseComp-Plus | gold documents | 630 训练 / 150 留出题；Qwen3-4B（thinking），检索器 Qwen3-Embedding-8B，30 turn / 32,768 token | 金文档 recall；early answer% |

基线：base、GRPO、OPSD、SFT on untrained privileged teacher（把 $c$ 直接给教师的轨迹拿来蒸馏）、π-Distill（回归、分子）、RLT（分子，作者自己适配）；<span class="mark-entity">BrowseComp-Plus</span> 另有一条「+ RL (control)」直接对学生做 RL。leak 的定义是输出文本命中若干大小写不敏感模式（"reference score"、"the hint"、"was provided"…）的比例——启发式文本匹配，不是对「是否偷偷用了 $c$」的潜变量检测，后面算局限会回来用它。

### 核心结果

**Table 1 · 回归（2 seeds，500 题）与分子生成**

| 方法 | 4B-Thinking NMSE | CCC | Leak | 14B-Thinking NMSE | CCC | Leak | 分子 Pass@1 | Pass@8 | Leak |
|---|---|---|---|---|---|---|---|---|---|
| Base model | 1.583 | 0.477 | – | 1.688 | 0.383 | – | 2.27 | 7.60 | – |
| GRPO | 1.108 | 0.578 | – | 0.600 | 0.640 | – | 3.00 | 8.80 | – |
| OPSD | 1.131 | 0.573 | – | 0.930 | 0.524 | – | 4.00 | 11.00 | 13.85 |
| π-Distill | 1.343 | 0.420 | 12.0 | 1.099 | 0.460 | 8.0 | 2.20 | 3.60 | 45.80 |
| SFT (untrained teacher) | 0.774 | 0.622 | 65.2 | 0.966 | 0.513 | 25.2 | 2.27 | 10.00 | 66.22 |
| PRL w/o Pedagogical Thinking | 1.045 | 0.473 | 20.5 | 0.590 | 0.670 | 3.5 | 3.82 | 11.60 | 30.00 |
| **PRL** | **0.556** | **0.683** | **4.0** | **0.554** | **0.674** | **3.0** | **11.05** | **19.20** | **0.00** |

**Table 2a · 硬数学（Qwen3-4B-Thinking-2507，pass@4，16K）**

| 方法 | AIME 2025 | BeyondAIME | HMMT Feb'25 | HMMT Nov'25 | Mean | Leak↓ |
|---|---|---|---|---|---|---|
| Base model | 50.0 | 20.0 | 33.3 | 33.3 | 34.2 | – |
| GRPO | 53.3 | 21.0 | 40.0 | 43.3 | 39.4 | – |
| OPSD | 56.7 | 26.0 | 33.3 | 46.7 | 40.7 | 11.0 |
| SFT | 60.0 | 29.0 | 36.7 | 50.0 | 43.9 | 60.0 |
| **PRL** | **70.0** | **48.0** | **50.0** | **63.3** | **57.8** | **3.0** |

**Table 2b · BrowseComp-Plus（Qwen3-4B，thinking）**

| 方法 | SFT 后 recall | 最终 recall | 相对 base | Early |
|---|---|---|---|---|
| Base model | – | 0.015 | 1.0× | 5.4 |
| + RL (control) | – | 0.083 | 5.5× | 7.1 |
| OPSD | – | 0.000 | 0.0× | – |
| PRL w/o Pedagogical Thinking | 0.063 | 0.208 | 13.9× | 56.0 |
| **PRL w/ Pedagogical Thinking** | **0.055** | **0.252** | **16.8×** | **4.2** |

![Figure 4: Pedagogical Thinking 让学生先找证据](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_b60e624c2ded592f8478133b6d3e5dada5d26a822515bb9851f2964f5daa1443.png)

*图注（原文 Figure 4）：同一个查书题，无 Pedagogical Thinking 的学生 (a) 先编出一个书名再去找它；有 Pedagogical Thinking 的学生 (b) 先把线索合起来改成搜索词——这正是 BrowseComp-Plus 里 56% 对 4.2% early-answer 差距的样子。*

**Table 3 · Instruct 模型上的外推**

| 模型 / 基准 | Base | GRPO | OPSD | SFT | PRL |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct, AIME 2020–2024 | 13.3 | 16.0 | 13.1 | 13.2 | **22.5** |
| Qwen3-4B-Instruct, Regression CCC | 0.20 | 0.33 | 0.36 | 0.33 | **0.42** |
| Qwen3-4B-Instruct, APPS-Eval Hard pass@8 | 8 | 13 | 10 | 10 | **28** |
| Qwen3-4B-Instruct, LCB Hard pass@8 | 16 | 17 | 16 | 17 | **22** |

rollout 曲线（Figure 1）。横轴把教师 RL、学生示范生成、学生 RL 的 rollout 全算进去：分子任务 PRL 用 4,680 条 rollout 到 8% 验证 pass@1（RLT 约 4,800 条到 5%），7,280 条到 13.5%；14B 回归 PRL 与 GRPO 首次超过 0.70 CCC 分别是 900 与 2,400 条；BrowseComp-Plus 的 PRL 在 18K 条 rollout 内越过 20% recall，GRPO 到 32K 还不到 10%。作者自己提醒：这些曲线是在部分训练题上测的，Table 2b 才是新题的泛化。

![Figure 1: PRL 与各基线的 rollout 效率曲线](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_5c24c0cd3e3e01a5e589cd4ebeb2295fa6ed9582c6356dea68464aec711418c0.png)

*图注（原文 Figure 1）：thinking 模型下 PRL 的三条验证曲线——(a) 分子生成 pass@1（Qwen3-14B）、(b) 回归 CCC（Qwen3-14B）、(c) 深度研究金文档 recall（Qwen3-4B）。x 轴计入教师 RL、学生示范与后续 RL 的全部 rollout。*

这组数字里最锐利的一刀在 Table 2a：SFT on untrained teacher 平均 43.9、比 GRPO 高 4.5 分，但 60% 的输出在引用它从没见过的信息；PRL 把 leak 压到 <span class="mark-number">3.0%</span> 的同时把 mean 推到 <span class="mark-number">57.8</span>，BeyondAIME 从 20 到 48。分子任务里 SFT 的 pass@1 与基座一样（2.27%），说明<span class="mark-strong">照抄教师在没有可达性约束时连有效信号都算不上</span>。

### 消融与公平性

迷宫控制实验（Appendix A，Table 4 / Figure 8）—— 本文最硬的一块。学生随机游走，走通迷宫约 1/7 亿；教师能看到终点。改动只有一个：把 $R\cdot G$ 换成 $R+wG$（w 取六档、也试了 tuned 学习率），或者保留乘积但把 $G$ 的平滑最大值换成平均，或者只留 $R$。1500 步教师更新后取 8 runs 平均：

| 教师奖励 | 学生成功率（固定 lr） | 教师无捷径成功 | 教师走捷径 | 超时 |
|---|---|---|---|---|
| 乘积 + spike-aware | **96.2** | 96.7 | 1.2 | 1.7 |
| 加权和 w=1 | 0.0 | 0.0 | 99.8 | 0.0 |
| 加权和 w=1.5 | 0.0 | 0.0 | 0.0 | 99.9 |
| 乘积 + 平均 gap | 0.0 | 0.0 | 95.3 | 4.7 |
| 只留 R | 0.0 | 0.0 | 99.6 | 0.0 |

这组数字要这么读：加权和下的教师 99.8% 都能成功、但每次都走捷径；「学生成功率」与「教师成功率」被清楚地分开了。换平均 gap 的教师同样走捷径。论文还发现平均 gap 的失败取决于教师是否泛化：允许「手里有没有 1 号钥匙都不影响学到的行为」时，平均 gap 的学生成功率从 0% 回到 96.9%——所以不是平均一定不行，而是它给了「绕路」一个能在分布外复用的解。

![Figure 8: 迷宫实验的学生成功率](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_6653a26b072c652e41af0c55588b2d3547919feca9d6cf72ac36588e22b2c593.png)

*图注（原文 Figure 8）：(a) 乘积 + spike-aware 下学生 700 次教师更新内到 96%；(b) 加权和下教师 100 次更新就到 96% 成功——但全是走捷径，学生学不到；(c) 乘积 + 平均 gap 同样走捷径。*

Pedagogical Thinking 的对照。Table 1 的 `PRL w/o Pedagogical Thinking` 行与 PRL 行只差一件事：有没有每一阶段的私密思考 $h$。分子 pass@1 3.82 → 11.05、leak 30.00 → 0.00；4B 回归 NMSE 1.045 → 0.556、leak 20.5 → 4.0；14B 回归 0.590 → 0.554、leak 3.5 → 3.0。这是本文里对「thinking 块是承重墙」的直接证据，也解释了 instruct 模型（无思考块）只用 $G_{\text{jump}}$。

![Figure 5: 教师训练中可达性的变化](/img/pedagogical-rl-teaching-models-to-teach-themselves/img_9f3dc6f8d3078e107a4013db6cc733b8ba5e73df70f3efab788bfc9e08b1fe2f.png)

*图注（原文 Figure 5）：教师训练中 $G_{\text{jump}}$ 相对初始值的倍数——有 Pedagogical Thinking 时 BrowseComp-Plus 约 35 步到 1.5×、分子生成稳步到 6.9×；没有它，两条曲线都停在起点附近。*

另一个奖励变体。在 Llama-3.2-3B-Instruct 的 MATH 上，作者试过 $R(x,c,\tau)-\lambda\bar s_S(\tau\mid x)$ 再普通 SFT，44.7%；PRL 48.6%。学生更新也不同，他们把这一对比留给 Appendix A 的迷宫去隔离（结论就是上表）。

公平性。所有基线共用同一基座与同一评测；Table 1 的回归给了 2 seeds，Figure 5 注明 BrowseComp-Plus 是 1 seed，其余任务没写重复次数。预算上作者用「所有 rollout 计数」（教师 RL + 示范 + 学生 RL）对齐（Figure 1），并明确写下「相同 rollout 数不一定等于相同 token 数或同样墙钟时间」。正文没报 GRPO 的采样/学习率设置——Table 1/2 的 GRPO 数字因此没法确认调过参；分子任务上 OPSD 与 π-Distill 的超参倒是列了（lr 2e-5 / 1e-5、temp 1.1 / 0.75、top-20 divergence loss、α 从 0 退火到 0.5）。还有一处：Table 1 回归评测里不同 run 的 token 预算是 12,288–16,384 之间的不同值，跨行比较要留意。

> [!ed-warning] 漏检的那部分不是文本能测的
> leak 率是对输出文本做正则匹配。Figure 12 里带 Pedagogical Thinking 的教师仍在查询词里写进了「bone formation」（题面没有、只有金文档有），F.3 的化学例里两位教师的推理都有化学错误。「不提 reference score」与「不靠它」不是一回事——所以 0% leak 应读作「输出里不再出现那几个词」。

### 训练细节

算力：一台 8×H100（80GB）节点，bf16，vLLM 采样；教师 RL 占 1 张训练卡（BrowseComp-Plus 3 张），2–3 张做生成；学生 SFT 1–2 张。

* 回归（14B）：教师奖励 $R_{\text{acc}}\cdot G_{\text{leak}}$；每 prompt 6 条 × 2 prompt/step；lr $2\times10^{-4}$、温度 0.9、top-p 0.95、12,288 token 上限、LoRA $r=16,\alpha=32$。教师 RL 走 10 步和 25 步后各抽 300 条示范（共 900 条 rollout = 300 RL + 600 示范）；学生 LoRA $r=64,\alpha=128$ 加在所有 attention/MLP 投影上，AdamW 常数 lr $2\times10^{-5}$、3 epoch。
* 分子：教师奖励 $R_{\text{acc}}\cdot(G_{\text{jump}}^{1}\cdot G_{\text{leak}}^{5})^{1/6}$，β=1；4 条 × 8 prompt/step；约 110 步后接约 60 步（lr $5\times10^{-5}$）；8,192 token 上限；LoRA $r=16,\alpha=32$、dropout 0.05；学生用约 1,000 条过滤后的轨迹（覆盖 489/500 题）LoRA $r=64$、lr $2\times10^{-5}$、batch 8、3 epoch（单卡约 1 小时）。
* BrowseComp-Plus：教师 150 步（3 卡约 36 小时），保留 recall≥0.1 且检索前不表态的 999 条轨迹；学生 SFT 200 步（batch 6、24,576 token 序列、2 卡，surprisal 加权）；随后学生 RL 与 GRPO 基线各 500 步（2 卡）。
* 教师 prompt（Table 6）：按任务填 task / answer / format；回归与代码要在 prompt 里加一句「参考分只用于私下核对、绝不能出现在 `<student_thinking>` 里」。
* **未报告**：除上述之外的种子数、奖励超参的敏感性、各任务总 wall-clock、GRPO 的采样设置。

---

## 5️⃣ 学术评价

**优点：**

1. **角色反转是个回不去的视角**：它把「特权信息怎么用」从 reward 端挪到 sampling 端，而且真能把 OPSD 的死结（学生前缀不在教师分布里）变成可测的数字：BC+ 上 OPSD 0.000 recall、PRL 0.252（Table 2b），Figure 9 还给出了病根诊断（教师接上前缀从 100% 掉到 52%）。
2. **奖励设计有受控实验背书**：迷宫实验把合取与 spike-awareness 各自单独拿掉，学生成功率从 96.2% 到 0%（Table 4）——这是我愿意称「因果」的那类证据，比主表的分数更能说明机制。
3. **Pedagogical Thinking 抓到了一个真问题**：教师可以「知道答案后倒推出一条学生会走的路」：Figure 11 的 3.1/10 例子里，左侧教师在示范里明说 "The reference score is 3.1"、右侧教师私下查了分数，却用题面的量（y=10, x=5 → y/x=2 → 15−2=13）告诉学生怎么核出错在哪。把 $h$ 不计分、$\tau$ 计分这个设计，比「用 c 但别露馅」之类的 prompt 约束干净。
4. **报告诚实**：基线 SFT 的 leak 65.2% / 66.22% 照实写；BC+ 的 4.2% vs 56.0% early-answer 差距承认「教师也有惩罚，不能全归功于 Pedagogical Thinking」；rollout 曲线的预算口径限制也写明。

**局限：**

1. **逐任务手工调奖励**：β、λ 跨任务从 0.25 到 1.5，$G$ 的组合（纯 $G_{\text{leak}}$ / 纯 $G_{\text{jump}}$ / 1:5 几何平均）与训练日程（per-checkpoint 抽示范 / 2 阶段 / 模仿后 RL）都是逐任务选的（Table 5），论文除了 PT 与迷宫之外没有给这些选择的敏感性与消融。复现不是「照 Algorithm 1 跑」，而是「对着 Table 5 按任务抄一遍」。
2. **预算未真正对齐**：图 1 的 x 轴用 rollout 数，作者自己说它不反映 token 与时间；各任务总算力预算（PRL 的教师 RL + SFT + RL 步数）没有与 GRPO 的 500 步晒在同一张表里。GRPO 的超参主文也没报，读者无法判断它是否被公平调过。
3. **leak 只是文本正则，语义泄漏照旧**：「PRL 达到 0% leak」应读作「输出里不再出现那几个词」；Figure 12 的查询词与 F.3 的化学错误都说明知识和依赖还在。
4. **可达性是局部条件**：$G_{\text{jump}}$ 只检查「在教师给定的前缀下，这一步离学生 argmax 多远」，不保证学生自己能生成这个前缀；把高概率 token 串起来仍可能是学生走不到的路。论文没有报告「学生能否独立走通示范」的独立评测。
5. **适用面限于「有可验证 $R$、且有 $c$」的任务**：五个任务全是可程序判分或 LLM judge 的场景；§1 提到开放题的 rubric 也算 $c$，但论文没在这类任务上做实验。

---

## 6️⃣ 局限与可扩展方向

1. **教师必须与学生同模型吗**：假设：学生可达性是瓶颈，更大的教师并不带来更多增益。把教师换成 27B/32B、其余不动，看 pass@8 与 $G_{\text{jump}}$ 的轨迹。若增益随教师规模单调上升，瓶颈在知识端而不是可达性端，「同模型自教」的叙事就要改写。
2. **多阶段（$P>1$）值不值**：现在只有分子任务跑了 2 阶段。假设：更新后的学生在算 $G$ 上更宽容，第二阶段能继续放分。在硬数学上做 $P=1,2,4$ 对照，看 pass@4 与平均 $G_{\text{jump}}$。若 $P=2$ 的增益不足 1 分，阶段迭代就不是机制，可以直接砍。
3. **语义 leak 怎么量**：把正则换成反事实探针（只给 $x$，看学生是否在无 $c$ 时复现只有 $c$ 才给得出的中间结论）。若文本 leak 为 0 的模型在探针下仍明显高于随机，当前「leak=0」只是表面。
4. **教师迁移**：「怎么教」是否跨任务通用？在任务 A 训教师、任务 B 做 SFT。若教师技能能迁移，PRL 的成本可以从按任务摊成一次；若不迁移，每上新任务都得重训教师。
5. **按 token 重跑预算曲线**：用 GPU-hours 对齐重新画 pass@k，验证「far fewer rollouts」在算力上还成立。

---

## 7️⃣ 最后总结

PRL 的份量不在提出新的 policy 优化目标，而在把特权信息从「验证」挪到「采样」——教师带着答案去找一条学生自己碰不上的路，再让学生的 next-token 概率给这条路打分。它最硬的证据是那个迷宫控制实验（合取 + spike-aware 把学生成功率从 0% 抬到 <span class="mark-number">96.2%</span>，其它变体全是 0%），最强的现实数字是 14B 回归的 CCC <span class="mark-number">0.683</span>（GRPO 0.640）与 BC+ 的 <span class="mark-number">25.2%</span>（GRPO 8.3%）。薄弱处同样清楚：每个任务都要手工挑奖励形式与日程，预算用 rollout 而不用 token 计，leak 只在文本层面测量。要给这条线找下一步，我最想看两件事：教师是否必须与学生同模型，以及语义版的 leak 到底还剩多少。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 特权信息别只拿来打分——让教师拿着它采样「既正确、学生又跟得上」的轨迹，学生再照做；OPSD 的教师接不了学生前缀（8K token 时从 100% 掉到 52%），PRL 让教师从终点倒着写。
> 2. 可达性要「合取 + 看最坏一步」：$R\cdot G$ 里 $G$ 用平滑最大值的 $G_{\text{jump}}$ 与滑窗的 $G_{\text{leak}}$；迷宫消融里只有这种组合 96.2%，换加权和或平均都是 0%。
> 3. 五任务全面过基线（hard math 57.8 vs 40.7、BC+ 25.2 vs 8.3、分子 11.05 vs 4.00），Pedagogical Thinking 是 thinking 模型上真正承重的那块（分子去掉它 pass@1 3.82、leak 30%）。
