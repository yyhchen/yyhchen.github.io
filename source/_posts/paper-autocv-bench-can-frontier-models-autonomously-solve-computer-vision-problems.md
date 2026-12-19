---
title: "Paper精读｜AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?"
date: '2026-12-19T13:55:00+08:00'
updated: '2026-12-19T13:55:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - Benchmark
  - 计算机视觉
  - Agent
categories: [评测与验证, Paper]
banner_img: /img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_db33d7dc02087b7cb67bd3bdb5b5620bc0a81b3596114b9e497378aef181241a.png
excerpt: "把评测对象从「模型自己答对没有」换成「模型能不能在固定算力预算内造出一个可部署的视觉系统」：46 道来自 77 个公开数据集、覆盖 6 个领域的应用级 CV 题，四款前沿模型在独立 agent 与「专家规划 + 固定实现者」两种设置下平均追平人类专家参考（人类 67.4，模型 68.5–72.8，纯 coding agent 50.7），且排名随设置反转（Fable 独立 72.1 第一，Neon 专家 72.8 第一）；把实现外包，平均分 68.9→69.5 而每次运行成本降 59%。前沿模型不是替代专用视觉模型，而是自动造出更好的专用视觉模型。"
math: true
---

# Paper精读｜AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?

> [!abstract] 一句话结论
> 把评测对象从「模型自己答对没有」换成「模型能不能在固定算力预算内造出一个可部署的视觉系统」：<span class="mark-number">46 道</span>来自 <span class="mark-number">77 个</span>公开数据集、覆盖 6 个领域的应用级 CV 题，四款前沿模型在独立 agent 与「专家规划 + 固定实现者」两种设置下平均追平人类专家参考（人类 67.4，模型 68.5–72.8，纯 coding agent 50.7），且排名随设置反转（Fable 独立 72.1 第一，Neon 专家 72.8 第一）；把实现外包，平均分 68.9→69.5 而每次运行成本降 <span class="mark-number">59%</span>。<span class="mark-strong">前沿模型不是替代专用视觉模型，而是自动造出更好的专用视觉模型</span>。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?
> - **arXiv**：[https://arxiv.org/abs/2612.29408](https://arxiv.org/abs/2612.29408)（v1，2026-12-17）
> - **项目页**：https://mbzuai-oryx.github.io/autocv-bench
> - **代码**：https://github.com/mbzuai-oryx/autocv-bench
> - **作者**：Hanoona Rasheed, Mohammed Irfan Kurpath, Mohamed Atef Abouelhadid 等 15 人
> - **机构**：MBZUAI / University of Central Florida / University of California, Merced / Apertix
> - **日期**：2026-12-17
> - **阅读范围**：全文 §1–§7 + Table 1–2 + Figure 1–5（17 页，无附录）；arXiv HTML 版缺 Figure 1 位图且图号前移一位，本笔记按 PDF 编号
> - **前作**：Hard Vision, Easy Vision（同作者，arXiv 2609.35718）

---

## 1️⃣ 论文想解决什么问题

这一节回答：把前沿多模态模型当「视觉预测器」用，它卡在哪一步，为什么现有 benchmark 量不出来。

前沿模型当 predictor，失败在「直接输出」这一步。论文先引同作者的前作 <span class="mark-entity">Hard Vision, Easy Vision</span>（arXiv 2609.35718）：语义理解强，但在需要度量精度的任务（密集预测、专业成像、精准定位）上不可靠，按查询计费规模化后单查询成本最高到 <span class="mark-number">13×</span>（Figure 1a）。拿一张数百个细胞的显微图说事：模型自己数大概率错，但它看得出检测器在细胞粘连处把两个细胞并成了一个——同一眼，当 predictor 用是错题，当 engineer 用就是改检测器的线索。

现有修补不够，有两层原因。visual programming、thinking-with-images 这类测试时方法只在推理时调裁剪、缩放、冻结工具，不会训练、改写、交付一个能独立运行的 pipeline；MLE-bench、MLAgentBench、RE-Bench、MLGym 这类自主 ML benchmark 只看一个端到端分数。论文给的反例很具体：agent 可能选对了检测器家族，却 resize 到小目标消失；也可能把预算全花在调训练代码上。最接近的解耦评测 Si 等人 [88] 用固定实现者把 research ideation 和 GPU 执行分开，但对象是 LLM 训练代码库，不是异构 CV 题；MLE-bench 含图像任务，但基本是标准监督 RGB 划分，没有面向实际视觉瓶颈的分类学。

所以它要答两个问题：前沿模型能不能在给定任务说明、数据与固定预算下，自己设计、训练、调试、交付一个可部署的视觉系统？成绩里有多少来自 CV 专业判断、多少来自写代码实现？<span class="mark-strong">只报一个总分，第二个问题就答不出来</span>——这就是 46 道题每道都带建模方式标签、挑战标签与两套设置的原因（§3–§4）。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **评测单位从「一次预测」换成「一次交付的 pipeline」**：模型拿 task spec、train/val 与固定预算，交出一个独立运行的专用视觉系统（微调检测器、自定义表征头、多阶段 pipeline，Figure 1c），开发成本摊到以后每一次推理。对应 §3 题集与 §4 两套设置。
> 2. **把「科学判断」与「工程实现」拆开，排名会翻转**：独立 agent 用 OpenHands 全包；CV Expert 只做规划与解读，实现交给固定实现者。四模型平均 68.9→69.5、成本 −59%，但 Fable 72.1→70.2、Neon 71.2→72.8。对应 §5.2 与 Figure 5(a)。
> 3. **选对方法家族不难，用对才难；模型自己的眼睛仍有用**：75% 的低分 run 已选对 specialist 家族；85% 的题带 shift，只有约 13% 的 run 做显式适配。拉开差距的是问题改写、任务适配表征、空间分解、保住关键视觉信息四个决策；模型同时用视觉当 oracle 查数据、审预测、看 mask 再改代码（Figure 5b/c）。对应 §6.3–§6.4。

> [!ed-quote] 立场
> 把模型当工程师，不只是换了个用法：评测对象从「答得对不对」变成了「能不能交付一个能独立跑的资产」。这句话决定了后面所有设计——固定预算、隐藏测试集、两套角色。

三条各有实证：第一条对应 46 题 × 4 模型 × 2 设置的分（Table 1）；第二条对应 <span class="mark-number">70.2 vs 72.8</span> 的排名反转与 Figure 5(a) 的能力分解；第三条对应 Figure 4 的挑战排序与 Figure 5(b)(c) 的行为统计。贯穿全文的显微细胞计数例子，会在 §3 的「问题改写」与 §4 的结果里再出现。

![Figure 1: 从直接视觉推理到自主计算机视觉工程](/img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_db33d7dc02087b7cb67bd3bdb5b5620bc0a81b3596114b9e497378aef181241a.png)

*图注：Figure 1（PDF 第 1 页）。(a) 模型当 predictor：查询图 → 预测，语义理解好但密集精确任务差，单查询成本最高 13×；(b) 模型当 engineer：固定预算下 Independent CV Agent 或 CV Expert 规划、实现、执行、解读，底部是 visual oracle 三步骤；(c) 交付可部署专用系统。*

---

## 3️⃣ 方法解读

这一节拆五件事：题目集怎么分类、建模方式怎么分、题怎么造、两套设置怎么评、预算与分数怎么算。

### 组件1：题目集与四维覆盖（§3.1）

**是什么。** <span class="mark-entity">AutoCV-Bench</span> 是 46 道应用级 CV 题，取自 <span class="mark-number">77 个</span>公开数据集；每题带任务说明、train/val 划分、主指标、人类专家参考解和固定算力预算。19 题合并两个以上数据集，40 题有标注训练数据，6 题考零样本泛化。

**为什么需要。** 只报总分看不出失败出在哪，所以每题沿四个维度打标（Figure 2 的四个面板）：

* 8 个主 CV 任务类：细粒度分类、检索与重识别、OCR 与视觉推理、检测与定位、计数与占用、密集分割与修复、变化检测、视频跟踪与时序。72% 的题跨 ≥2 类（平均 2.1）；细粒度分类当主任务只占 11%，当子能力出现在 59% 的题里。
* 6 个应用领域：工业与物流 24%、生态与农业 17%、商业与日常 17%、医疗 15%、地球观测 13%、城市移动 13%。
* 视觉输入：74% 超出 RGB 静图——静图 26%、视频 17%、多图/参考引导 15%、医学与专用传感器 17%、航拍 13%、多时相卫星 11%。
* 实际挑战：感知 96%、监督 96%、分布偏移 85%（30% 叠加多种 shift），78% 的题同时跨三类。

**怎么做。** 逐题标注八个任务类（可多标）、六个应用领域、输入类型（可按视觉模态多标）与三类挑战（12 个细项，可多标）；上面的百分比就是这些标注的统计。

**代价。** 多标签百分比不能相加，也不是难度分布；46 题往下切到细格（某类只有 3–7 题）时统计噪音很大——论文自己在 Figure 4 用中位数而不是均值来对抗小样本。

![Figure 2: AutoCV-Bench 的四维覆盖](/img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_76d329c3e97993471f418b2c800f9adabed23c21713c9d363369ac62c54749ab.png)

*图注：Figure 2（PDF 第 3 页）。(a) 6 个应用领域；(b) 8 个主任务类；(c) 6 类视觉输入；(d) 感知/监督/分布偏移三层挑战的 12 个细项。百分比按 46 题多标签统计。*

### 组件2：建模方式五分类（§3.2）

**是什么。** 按「需要什么建模动作」分 3 族 5 类：单模型适配（SMA，33%）拆成 SMA-Std（验证集能代表测试）与 SMA-Shift（验证集不反映测试期分布偏移）；自定义模型/表征设计（CMD，26%）；多模型 pipeline（MMP，41%）拆成 MMP-Free（只拼冻结专家）与 MMP-Train（一级或多级要训练，上游一改下游输入跟着变）。Table 1 的题数分布是 <span class="mark-number">7 / 8 / 12 / 7 / 12</span>。

**为什么需要。** 它是全文归因的主轴：Figure 3 的五组均值就是按这五类算的。不拆的话，「模型不会选模型」和「模型不会训多级 pipeline」会混成一句「模型还不够强」。

**怎么做。** 判据来自失败模式：SMA 看「选一个预训练模型再适配」是否够用；CMD 看标准形式是否漏掉要建模的关系（空间、时间、视角）或要保留的结构；MMP 看最终输出是否依赖串起来的子任务、错误会不会跨级传播。

**代价。** 标签是出题人主观归类（作者标注 + 三位审稿人复核），没有报告标注者一致性；SMA-Shift 的定义本身就是「验证集不反映测试」，把带 shift 的题预设归到了这一组，「SMA-Shift 最难」的结论因此带一点循环。

### 组件3：题目构造流水线（85 → 46）（§3.3）

**是什么。** 从 <span class="mark-number">85</span> 个真实应用出发，四阶段筛到 46：(i) 应用识别与形式化；(ii) 初步实验与改写；(iii) 人类参考解开发；(iv) 独立复核。

**为什么需要。** 要让「标准套路一把过」的题进不来。

**怎么做。** 先用 coding agent 做初步实验：标准做法就能解的题删掉，或者改写成更难的监督、分布、算力约束。然后十位 AI/CV 硕士或博士研究者每题用 <span class="mark-number">1–3 天</span> 做参考解——查现有方法与预训练模型、试不同策略、按实验结果迭代，每人留一份含尝试、中间结果、失败模式、决策与 GPU 时间的 trace。三位审稿人检查 trace，剔除或退回「几乎不用探索」的题，再精修题面、指标、划分与参考解。

**代价。** 人类参考是「十位研究生的 1–3 天」而不是领域专家；没报告参考解之间的差异与复现次数。参考解同样用公开数据与公开预训练模型，所以不是「人类从零做」的基线。

### 组件4：两套评测设置（§4）

**是什么。** Independent CV Agent：一个只由被测模型驱动的 <span class="mark-entity">OpenHands</span> agent（无辅助 LLM），从数据查看到交付全包。CV Expert：被测模型只做 planner（拿任务说明、初始样例图、验证报告），实现固定交给 Claude Code + <span class="mark-entity">Claude Sonnet 5.5</span>（high effort），只许文件操作与 Bash，网页搜索、MCP、memory、subagent 全关，并且只照 planner 的指令做、不主动提方法。另有 coding-agent-only 基线：只跑同一个实现者。

**为什么需要。** 一套设置里「会写代码」会盖住「懂 CV」：Fable 独立第一可能只是写码强。固定实现者后，四个 planner 共用同一套执行能力，CV 判断力才被单独拎出来；coding-agent-only 基线的 <span class="mark-number">50.7</span> 分又是「没有 planner 会怎样」的直接对照。

**怎么做。** 四款被测模型：GPT-6 Astra、Claude Fable 5.2、Gemini 4 Neon、Muse Wonder Full；前三 high reasoning effort，Muse xhigh 以对齐 effort 与成本。每题在隔离沙盒里，只能看 task spec 与 train/val，测试标签隐藏；允许用未在目标数据集上训过的公开预训练模型。

**代价。** 固定实现者只有一位（Claude Sonnet 5.5）：「它对四个 planner 是否同样趁手」没有对照。若某个 planner 的指令风格与它更合拍，CV Expert 的排名变化就无法归因于 CV 判断力；论文也没做换实现者的鲁棒性检验。

### 组件5：预算与统一分数（§4）

**是什么。** 三档预算：R1（1 GPU × 4 h）、R2（2 GPU × 8 h）、R3（4 GPU × 8 h），按算力需求分；之后 30 分钟交付窗口，再离线测测试集（原文说「under the same budget as the human reference」）。每题用领域标准主指标，共 <span class="mark-number">40 个指标、13 个族</span>；跨题聚合用 0–100 的统一分 $s_{100}$。开发成本按所有调用的 token 用量折算成美元。

**为什么需要。** 不同题的主指标不可比（AP、IoU、HOTA、F1 等），没有统一分就问不了组均值；预算让「造系统」接近真实部署，也把无限试错的成本关掉。

**代价。** $s_{100}$ 的映射函数正文没给（「映射到同一尺度」一句话），等权聚合没有理由可查，别人无法复算总分；预算里「与人类参考相同」只写在离线测试那一句，人类开发是 1–3 天、模型开发 4–8 小时，两把尺子没对齐。

### 关键公式与口径

原文只在正文给了文字定义，这里把三个口径写成式子，方便核对。

**统一分与均分。** 对第 $i$ 道题，主指标 $m_i$ 经映射 $g_i$ 变成 0–100 的越高越好分：

$$s_{100}^{(i)} = g_i(m_i) \in [0,100],\qquad \bar{s}_{100} = \frac{1}{46}\sum_{i=1}^{46} s_{100}^{(i)}$$

> 人话：46 个不可比的指标各自压到 0–100，再等权平均；每题映射成什么样，正文没披露。

**相对人类参考的组均值。** Figure 3 的百分比是组内统一分均值除以人类参考的统一分均值：

$$\text{rel}_g = 100 \times \frac{\operatorname{mean}_{i \in g} s_{100}^{(i), \text{model}}}{\operatorname{mean}_{i \in g} s_{100}^{(i), \text{human}}}$$

> 人话：人类参考在同一组题上设成 100%，模型组均值有没有超过参考一眼可见；121.3% 到 85.7% 这组数字就是这么读的。

**成本降幅。** Table 2 的 Δ 是每次运行成本相对独立设置的百分比变化：

$$\Delta = \frac{C_{\text{Expert}} - C_{\text{Agent}}}{C_{\text{Agent}}}$$

> 人话：四模型平均每 run 从 16.19 美元降到 6.59 美元，Δ = −59%；这是按美元算的，和摘要里说的「token cost」是同一个 token 用量的折算。

### 组件之间怎么连

一道题从进来到出分：task spec + train/val（+ 初始样例图）→ agent 在沙盒里探索、选型、训练、调试、交付 → 30 分钟内交 artifact → 离线测试集同预算推理 → 主指标 → $s_{100}$。同题在两套设置下各跑一次：独立设置里「规划、实现、执行、解读」都是同一模型；CV Expert 里只有规划与解读是它，实现与执行走固定实现者。拿到 46 题 × 4 模型 × 2 设置的分后，论文按三个切面拆：建模方式（Figure 3）、实际挑战（Figure 4）、能力与行为（Figure 5）。

---

## 4️⃣ 实验部分怎么读

### 实验设置

46 题 × 4 模型 × 2 设置，另有人类参考（每题一位）与 coding-agent-only 基线。模型、推理强度、R1–R3 预算与 30 分钟交付窗口见上。**种子、重复次数、方差均未报告**（每题每设置看起来只跑一次），下文所有数字都是未说明次数的观测值。

### 核心结果

| 设置 | 模型 | 平均 $s_{100}$ | 相对人类 | 每 run 成本（美元） | 超时率 |
|---|---|---:|---:|---:|---:|
| — | 人类参考 | 67.4 | 100% | — | — |
| — | coding agent 基线 | 50.7 | 75.2% | — | — |
| Independent CV Agent | GPT-6 Astra | 68.5 | 101.6% | 22.61 | 2% |
| Independent CV Agent | Claude Fable 5.2 | **72.1** | 107.0% | 22.78 | 0% |
| Independent CV Agent | Gemini 4 Neon | 71.2 | 105.6% | 11.22 | 48% |
| Independent CV Agent | Muse Wonder Full | 64.0 | 95.0% | 8.16 | 2% |
| Independent（四模型平均） | — | 68.9 | 102.2% | 16.19 | 13% |
| CV Expert | GPT-6 Astra | 68.5 | 101.6% | 7.65 | 0% |
| CV Expert | Claude Fable 5.2 | 70.2 | 104.2% | 6.33 | 0% |
| CV Expert | Gemini 4 Neon | **72.8** | 108.0% | 8.57 | 11% |
| CV Expert | Muse Wonder Full | 66.5 | 98.7% | 3.81 | 0% |
| CV Expert（四模型平均） | — | 69.5 | 103.1% | 6.59 | 3% |

「相对人类」一列是分析者按 67.4 换算；其余数字来自 Table 1、Table 2；超时率对应 Table 2 的 Timeout 列。

四款模型两套设置的均值在 64.0–72.8 之间（人类参考 67.4 的 95.0%–108.0%），看着「刚好追平」；逐题看是两头拉开的：按 Table 1 原生指标逐题比（分析者统计），46 题里 <span class="mark-number">42 题</span>的最优模型高于人类参考，<span class="mark-number">3 题</span>低于，1 题打平。几个例子：

* Queue length estimation（SMA-Std，Acc.）：人类 87.0，coding agent 10.4，独立设置 Astra 91.5 / Fable 94.6 / Neon 96.1 / Muse 87.9，专家设置 Neon 92.4。同一道题上「会不会写这个系统」差出 80 多个点。
* Parking occupancy detection（SMA-Shift，AP）：人类 81.1，coding 9.18，独立最好 <span class="mark-number">36.7</span>（Fable），专家最好 32.5（Neon）。人与模型落差最大的一题，也是隐藏 shift 的典型。
* 6D object pose estimation（MMP-Free，AR）：人类 27.6，coding 1.00，独立最好 81.6（Fable），专家最好 82.2（Neon）——同一题上模型把人类参考甩开 54 个点，「人类参考」在个别题上并不是上限。

> [!ed-warning] 平均分的陷阱
> 46 题里 42 题模型过人类参考、3 题落后、1 题打平——「平均追平」不是「逐题追平」。真正拖后腿的是 parking occupancy（81.1 vs 36.7）这类带 shift 的题；均值同时被这类大额落后与 6D pose 这类 54 个点的大额领先拉扯。

### 按建模方式看难度

Figure 3 把五种建模方式各自算成「占人类参考的百分比」（CV Expert）：MMP-Free <span class="mark-number">121.3%</span>、CMD 108.8%、SMA-Std 104.9%、MMP-Train 98.7%、SMA-Shift <span class="mark-number">85.7%</span>。<span class="mark-strong">Training-free 拼装与自定义表征是强项；一旦要训练多级 pipeline 或面对隐藏 shift，就掉到人类参考以下</span>。SMA-Shift 里没有模型达到人类参考，Neon 最接近（91.9%，其余三款 79.5–86.3%）。

![Figure 3: 按建模方式分组的性能（占人类参考的百分比）](/img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_e373d203743c4ec304705fb69cdc1ea5b46ee8c50c45a0580eaa9e69f608288d.png)

*图注：Figure 3（PDF 第 8 页）。五组从左到右按「易到难」排；柱为四个模型在两种设置下的得分（% of human reference），橙色虚线为 100% 人类参考。*

### 按实际挑战看瓶颈

Figure 4 把 11 类挑战按中位得分排开：well-handled 一侧是开放集与未见、严格 training-free、新类别、标签稀缺、未见个体；持续瓶颈一侧是噪声标签、域偏移、类别不平衡、细粒度相似、小目标低对比、时序建模。两个机制解释：85% 的题在分布偏移下评测，但只有约 <span class="mark-number">13%</span> 的 run 做了显式的 domain/test-time adaptation，多数默认走监督 fine-tune；挑战叠加时性能单调下滑，论文举的例子是一道题同时叠加 9 个挑战时掉得最狠。CV Expert 设置里，Neon 在 6 类挑战上全部提升，是唯一在噪声标签下超过人类参考的模型；Fable 在 6 类上全部回落。

![Figure 4: 按实际挑战的中位性能](/img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_d7f7a8e8c3dfb8ed2d699ab0fb2c822a299c611399c574bfcb39c6537b22784e.png)

*图注：Figure 4（PDF 第 9 页）。左为 well-handled 五类，右为 challenging 六类；圆圈是 Independent、箭头端是 CV Expert，虚线为 100% 人类参考。*

### 方法论决策与模型策略

75% 的低分 run 已经选对 specialist 家族，所以「知不知道用什么」不是主要瓶颈；论文把差距归到四个决策：问题改写（如用模板对比做缺陷检测）、任务适配的视觉表征（局部 vs 全局、像素 vs 框级、时序 vs 单帧）、空间分解（切块/裁剪 vs 保留背景）、保住关键视觉信息（原生分辨率、物理尺度、成像不变量，避免过度下采样与不合适的增广）。四款模型的画像也不同：

* Neon（Kaggle Grandmaster）：先查数据；78% 的 run 新增了模型家族；用跨家族 ensemble、分组交叉验证、TTA；CV Expert 最高。
* Astra（Single-Model Minimalist）：一条式子反复打磨，规划轮数最多，但 53% 的 run 不离开初始家族，少用 ensemble/CV——CMD 受益，SMA-Shift 的鲁棒性吃亏。
* Fable（Fast Pragmatist）：YOLO、ConvNeXt 这类成熟架构，第 1 轮就上基线，66% 的 run 不离开初始家族，轮数最少、最早完成——独立设置最强，专家设置里因为早停而少拿迭代收益。
* Muse（Budget-Conscious Standardizer）：最低成本、常规 backbone；SMA-Std、CMD 上还行，MMP-Train 与 SMA-Shift 掉队。

### 代理能力与视觉 oracle

Figure 5(a) 把能力拆成 CV Scientist（problem diagnosis、experimental rigor）与 Systems Engineer（coding & debugging、pacing/engagement）。CV Expert 下 Neon 的 diagnosis 95、rigor 94，Fable 只有 65/66，Astra 82/91，Muse 76/72；独立设置下的 coding & debugging 是 Neon 51、Astra 83、Fable 85、Muse 88，pacing 是 Neon 67、Astra 96、Fable 99、Muse 95（CV Expert 的 engagement 为 Neon 90、Muse 88、Astra 86、Fable 83）。排名为什么翻转就有了答案：独立设置下 Neon 被 coding 与 pacing 拖住，专家设置把这两项交给固定实现者，Neon 的诊断与严谨就变成第一。

Figure 5(b)(c) 是另一个观察：模型在开发中用「自己的眼睛」当 <span class="mark-entity">visual oracle</span>。独立设置里，Neon <span class="mark-number">85%</span> 的 run 在搭第一个基线前先看数据；Fable 86% 的 run 做 visual oracle audit（把预测、误差叠图、mask 叠到图上）；Astra 与 Fable 分别有 83%、81% 的 run 把视觉发现转成代码动作。用途分四类：数据与域探索、预测诊断、输入与变换精化、标注分析；Neon 以探索为主（55%），Fable 以预测诊断为主（53%）、标注分析最多（15%）。

![Figure 5: 能力分解与视觉检查行为](/img/autocv-bench-can-frontier-models-autonomously-solve-computer-vision-problems/img_9290485334fc8f18b0edae024c5abfb0a2328a2cbaac31a31629496a2dc39fe4.png)

*图注：Figure 5（PDF 第 10 页）。(a) CV Scientist 与 Systems Engineer 两组能力分；(b) 独立设置下三种视觉行为的 run 占比；(c) 视觉 oracle 四类用途的 episode 分布。*

### 消融与公平性

本文没有传统意义上的模块消融，但有四种「受控对照」可用：

1. **coding-agent-only 基线 vs CV Expert**：同一位实现者，前者自己决定，后者加一个 planner；16–22 分的差距把 CV 专业性（规划）从实现能力里分离出来。
2. **Independent vs CV Expert**：同一个模型两种角色——排名反转是「规划能力与执行能力不是一回事」的直接证据。
3. **按建模方式分组的组均值**：SMA-Shift 与 MMP-Train 的洼地是「哪类题最难」的对照。
4. **预算对齐**：同题同预算、同测试协议、同评测脚本；但人类参考的开发时长（1–3 天）与模型（4–8 h）未对齐，正文也没说明这种差异被怎么抵消。

没有对齐或没有报告的地方：四模型的 token 单价没列（成本按美元，不是 token 数）；每个设置只跑一次，没有方差；不同模型的 reasoning effort 档位不同（Muse 用 xhigh）；固定实现者一位、未做换实现者的鲁棒性检验。

### 训练细节

这篇论文不训练模型。人类参考是十位研究生每人 1–3 天的探索（未报告 GPU 时间统计）；四个被测模型通过既有模型/API 访问；评测成本按 token 用量折算为美元。每题的 R1/R2/R3 预算分配没有给出逐题列表。

---

## 5️⃣ 学术评价

**优点：**

1. **评测范式换得对**：把「一次问答」换成「一次交付」，并用独立/专家两套设置把「懂 CV」与「会写代码」拆开。它举的两个反例（resize 到小目标消失、预算全花在 debug）说明为什么单一端到端分数不够。
2. **归因落到可复算的组均值**：Figure 3 的 121.3% 到 85.7% 把「哪里最难」定位到 SMA-Shift 与 MMP-Train，并在正文解释了机制（验证集不反映测试期 shift；上游一改、下游输入就变）。
3. **「视觉 oracle」不是口号**：Figure 5(b)(c) 给出 4 个模型 × 3 种行为 × 4 种用途的百分比分布，附了 trace 的定性例子；和「模型直接输出密集预测不准」并不矛盾——它用的是看与审计，不是端到端预测。
4. **人类参考与三审复核的过程披露**：85 → 46 的四阶段、十位研究者、三审，以及「初筛就用 coding agent 把标准可解题清掉」的设计，解释了题的难度来源。

**局限：**

1. **平均分掩盖逐题分布**：46 题里 42 题模型最优值高于人类参考，3 题低于，1 题打平；「平均追平」被少数大幅领先与三题大幅落后同时抵消，不能读成「逐题达到人类参考」。
2. **$s_{100}$ 的映射不可复算**：正文只说「映射到同一尺度」，没给函数或逐题权重；跨指标等权平均（AP 与 count MAE 等权）没有给出理由。
3. **预算口径含混**：人类参考开发 1–3 天，模型开发 4–8 小时；「offline test evaluation under the same budget as the human reference」只澄清了测试侧，开发侧的公平性没有了结。四模型同题同预算，但 reasoning effort 档位不同（Muse xhigh）。
4. **没有重复与方差**：每模型每设置看起来只跑一次，种子、重复、方差全未报告；0.5 分这样的平均差（68.9 → 69.5）不足以谈显著性。
5. **固定实现者只有一位**：CV Expert 的结论依赖 Claude Sonnet 5.5 这个实现者，换实现者的对照缺失；排名反转有多少来自「CV 判断力」、多少来自「与这个实现者的契合度」，本文分不开。
6. **公开数据集的污染风险未讨论**：77 个数据集全是公开的，正文没有讨论它们进入预训练语料可能带来的记忆或污染；「允许未在目标数据集上训过的公开模型」只是口头约定，无法核验。
7. **人类参考不是专家参考**：十位研究生、1–3 天、无复现性报告；6D pose 上人类参考 27.6 远低于模型 82.2，说明参考线本身有高有低。

> [!ed-warning] 最薄弱的一环
> 固定实现者只有一位：CV Expert 的排名反转建立在「Claude Sonnet 5.5 对四个 planner 一样趁手」这个没被检验的假设上。这个假设一破，两套设置之间的名次差就分不清是 CV 判断力还是与实现者的契合度。

---

## 6️⃣ 局限与可扩展方向

1. **换实现者 / 换 harness 的对照**。假设：CV Expert 的排名反转对实现者身份不敏感。做法：同一批 planner，换第二、第三个实现者与不同 agent 壳重跑。看排名是否稳定、planner 份额是否稳定；若反转消失，「CV 专业判断」的结论要打折。
2. **重复采样与方差**。假设：0.5 分的平均差由单次噪声造成。做法：同题同设置跑 3–5 次，分层报题级方差与名次分布。看「Neon 专家第一」是否每次都成立；若名次在半数以上 run 里互换，榜单的模型排序应改写成区间。
3. **$s_{100}$ 的敏感性分析**。假设：等权映射把个别题的极端值放大。做法：公开 $g_i$、逐题权重与 leave-one-out 均值。看排名是否稳定；若换权后名次大幅改变，应把均值换成中位数或分位区间。
4. **按 shift 类型拆题**。假设：SMA-Shift 的 85.7% 不是个别题造成。做法：给出每题 shift 类型（跨相机、季节、传感器、站点）与逐题得分。看低分是否集中在特定 shift 类型；若分散在各题，「验证集不反映测试」的机制解释仍成立，若集中在 2–3 题就要改写结论。
5. **污染审计**。假设：公开数据集的样本能被模型记住。做法：对每题做近重复检索或 canary 检测。看是否能在不看答案的情况下识别模型「背过」的题；若检出比例高，该题的零样本与训练结果需要另注。

---

## 7️⃣ 最后总结

这篇论文最硬的不是「模型追平人类参考」这句话，而是「把评测单位从一次预测换成一次交付」，并顺手把「会写代码」与「懂 CV」拆开：四模型平均只涨 0.5 分，但排名从 Fable 首翻到 Neon 首，成本降 59%。最该盯的数字不是 68.9→69.5，而是 85% 的题带 shift 却只有 13% 的 run 做适配——「知道要用什么模型」早就不是瓶颈，问题表述、表征粒度、空间分解、视觉保真度才是。最该追问的是方法：平均分掩盖逐题分布（42 题过人类参考，3 题不过），$s_{100}$ 的映射与预算口径未披露，固定实现者只试了一位，重复次数没有报告——榜单的排序需要更高的统计分辨率。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **评测单位变化**：46 道应用级 CV 题（77 个公开数据集，6 域、8 任务类、4 个覆盖维度），模型在固定预算内交付可部署视觉系统；人类参考 67.4、coding agent 50.7、frontier 68.5–72.8。
> 2. **拆开推理与实现会翻排名**：独立设置 Fable 72.1 第一，CV Expert 设置 Neon 72.8 第一；四模型平均 68.9→69.5、成本 −59%；16–22 分的 planner 加价对比 coding-agent 基线，说明「懂 CV」能独立贡献。
> 3. **选型已不是瓶颈**：75% 的低分 run 已选对 specialist；85% 的题带 shift 但仅约 13% 的 run 做显式适配；问题改写、表征、空间分解、视觉保真度四决策决定成败，模型用视觉 oracle 查数据、审预测、看 mask 来改进 pipeline。
