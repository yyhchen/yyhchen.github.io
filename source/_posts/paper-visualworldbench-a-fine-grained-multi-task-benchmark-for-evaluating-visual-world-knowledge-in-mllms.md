---
title: "Paper精读｜VisualWorldBench: A Fine-Grained Multi-Task Benchmark for Evaluating Visual World Knowledge in MLLMs"
date: '2026-11-29T15:02:40+08:00'
updated: '2026-11-29T15:08:24+08:00'
paper_reading: true
tags:
  - Paper精读
  - Benchmark
  - Multimodal
categories: [评测与验证, Paper]
banner_img: /img/paper-visualworldbench-a-fine-grained-multi-task-benchmark-for-evaluating-visual-world-knowledge-in-mllms/img_d19fb63de5a588e65cac1b38364ded8a3c5eb2db86409f6ff112285782212064.png
excerpt: "用四任务拆解 MLLM 的细粒度视觉世界知识：近邻干扰项控制概念难度，Grid 控制视觉竞争，Open-QA 控制候选开放度。"
math: true
---

## 1️⃣ 论文想解决什么问题

这一节要回答的不是“现有 MLLM 不懂图像”，而是一个更窄、更难的问题：<span class="mark-strong">模型是在做精确识别，还是在靠粗线索和排除法蒙对？</span>

沿用论文的鸟类设定，可以设想这样一只鸟：它显然是雀形目，但究竟是 <span class="mark-entity">American Robin</span>、Turdus 的近缘种，还是另一个同属物种？传统基准问“这是哪种鸟”，模型答“鸟”就可能拿到一部分分数；四选一的粗粒度选择题里，排除掉三个明显不对的选项也足以猜中。把候选换成 20 个同科、同属或近缘类，再要求模型从九宫格里指出目标格、给出目标个体的框、或在没有候选时写出物种名，粗线索就撑不住了。这只鸟就是本文的贯穿例子：它在 MCQ 里考“能不能在近邻里选对”，在 Grid-Sel 里考“能不能把概念与眼前实例对上”，在 Grid-Loc 里考“能不能把概念落到空间位置”，在 Open-QA 里考“能不能自己把名字说出来”。

作者把旧基准的缺口归为两条：<span class="mark-strong">类别覆盖太窄</span>与<span class="mark-strong">任务构型不够严格</span>。CUB-200、Stanford Dogs、FGVC-Aircraft 各守一个域；iNat2021、BIOSCAN-5M 把规模做大，但仍是生物域的传统闭集分类。InfoSeek、WorldVQA 把覆盖面铺开，却主要在问答事实或百科知识，没有系统检查“视觉上区分得开吗、定位得准吗”。所以现有分数能说明模型见过很多实体，不能说明它真的掌握了细粒度的概念边界。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. <span class="mark-strong">把干扰项按分类学距离构造，才能把“排除法得分”压下去。</span>VisualWorldBench 的 MCQ 有约 60% 的干扰项来自同父节点的 sibling 或近邻，Grid 任务里超过 99% 的干扰格是目标的 sibling；这些候选共享外观与语义先验，单靠“哪个明显不对”活不下来。
> 2. <span class="mark-strong">细粒度视觉知识不是单一能力，四类任务的 dissociation 才是诊断结果。</span>同一个模型可以在闭集识别上体面、在开放命名上吃力、在精确定位上崩掉；把四类任务平均成一个总分，又会重新藏住这些差异。
> 3. <span class="mark-strong">目标标签留出后，选择与定位仍能明显提升，说明训练不只是在背类别名。</span>Qwen3-VL-2B 在未见过的目标标签上，Grid-Sel 3×3 从 10.9% 提到 30.3%，Grid-Loc 3×3 从 20.2% 提到 41.2%；MCQ 只从 28.0% 提到 35.1%，说明不同任务对“类别是否被直接监督”的依赖并不一样。

![Figure 1：VisualWorldBench 总览](/img/paper-visualworldbench-a-fine-grained-multi-task-benchmark-for-evaluating-visual-world-knowledge-in-mllms/img_d19fb63de5a588e65cac1b38364ded8a3c5eb2db86409f6ff112285782212064.png)

*图注：八个视觉域共享一套 21,291 叶类分类学；32,541 道评测题覆盖 15,479 个真实类别，并把同一知识拆成四种任务格式。*

<span class="mark-entity">VisualWorldBench</span> 的 <span class="mark-number">32,541</span> 道题对应后文的三层证据：§3 的构造回答“为什么干扰项必须近”，Table 2 与 Figure 4 回答“为什么不能只看 MCQ”，Appendix J 回答“为什么这些能力不完全等于标签记忆”。

> [!ed-quote] 一个反直觉的读法
> 这张基准最值得看的不是最高分，而是同一模型在“给选项”和“不给选项”之间的断裂；候选空间本身就是一种能力脚手架。

---

## 3️⃣ 方法解读

### 组件一：一套共享的分类学，而不是四套互不相干的数据集

是什么。 <span class="mark-entity">分类学（taxonomy）</span>是一棵带层级的类别树：动物、植物、真菌、人工物、交通、食物、场景、其他共八个域，底下有 <span class="mark-number">21,291</span> 个叶节点，最大深度 14 层。树来自 Bamboo category tree，再用公开来源补齐；类名做规范化、去重、父子重复合并与人工审计，没有可识别图像证据的类别不进真值标签。

为什么需要。 若四个任务各自从原始数据集随机抽题，MCQ 与 Grid 的难度差异可能来自图像域、图像质量或标签分布，而不是任务格式。共享分类学把“候选离目标有多近”变成可控变量：sibling 是同一父节点下的类别，near 是树距离为 2 的类别，random 来自更远的分支。于是 MCQ 的近邻比例、Grid 的 sibling 比例都能被明确控制。

怎么做。 对候选类 $y$ 与干扰类 $y'$，用分类树路径距离 $d(y,y')$ 决定它属于哪档：

$$
\operatorname{type}(y,y') =
\begin{cases}
\text{sibling}, & d(y,y')=1,\\
\text{near}, & d(y,y')=2,\\
\text{random}, & d(y,y')>2.
\end{cases}
$$

> 人话：离目标越近的类别越难排除；论文不是随便找 20 个干扰项，而是刻意把大多数干扰项放在目标的概念邻里。

代价。 分类树的质量直接决定“近邻”是否真有视觉混淆性。树的叶节点并不总是视觉上可区分，作者因此剔除非视觉、过宽、无图像证据的节点；但树与真实视觉相似度仍是两套不同的度量，本文没有证明二者完全一致。

![Figure 2：分类学接地的构建与四任务设计](/img/paper-visualworldbench-a-fine-grained-multi-task-benchmark-for-evaluating-visual-world-knowledge-in-mllms/img_3fe346b10f23d556f3e1198f1f3870643d66a9cf2d6ebdc07f908abea10caed7.png)

*图注：左半是分类树、多格式任务生成和“三模型初筛→人工核验→发布平衡”的两阶段质控；右半是 MCQ、Grid-Sel、Grid-Loc、Open-QA 的输入、输出与样本量。*

### 组件二：四种任务把“知道名字”拆成四个可观察动作

MCQ：闭集识别。 给一张图和 <span class="mark-number">20</span> 个类别名，输出一个编号。20 个选项把随机基线压到 <span class="mark-number">5%</span>，其中约 60% 的干扰项是 sibling 或 near。它测的是“在近邻集合里能否排除错误概念”，但仍允许模型借助选项先缩小搜索空间。

Grid-Sel：对比选择。 把目标图与近邻类图像拼成 $2\times2$ 或 $3\times3$ 网格，给出目标类别名，让模型指出目标格。$2\times2$ 的随机基线是 25%，$3\times3$ 是 11.1%；超过 99% 的干扰格来自 sibling。相比 MCQ，它把“候选类别”从文本选项换成了同时可见的视觉竞争。

Grid-Loc：精确定位。 沿用 Grid-Sel 的同一张拼图，但要求输出目标个体的框，坐标归一到 $[0,1000]^2$。真值框不是整个目标格，而是把原图中的目标框经过裁剪/填充变换后映射到整张拼图。评分看交并比：

$$
\operatorname{IoU}(B_{\text{pred}},B_{\text{gt}})
= \frac{\lvert B_{\text{pred}}\cap B_{\text{gt}}\rvert}
       {\lvert B_{\text{pred}}\cup B_{\text{gt}}\rvert},
\qquad
\operatorname{pass}=\mathbf{1}[\operatorname{IoU}\ge 0.5].
$$

> 人话：框不仅要选中目标格，还要贴合目标个体本身；IoU 0.5 以下的框一律算失败，格式解析失败也记零分并留在分母里。

Open-QA：开放命名。 不给候选，模型先写一句视觉证据，再在 `Answer:` 行给出细粒度类别名。先用规范名与别名做精确匹配，只有非精确匹配才交给 Gemini 2.5 Pro 判断是否同义；judge 明确拒绝只答上位类或近似 sibling。

四类任务共享同一分类学，却改变候选空间、输出空间与视觉竞争强度。贯穿的那只鸟在 MCQ 里只需从 20 个名字中选一个，在 Grid 里要在多个实例中把它挑出来，在定位里要给出它的空间范围，在开放命名里则要自己恢复类别名——任何一环掉队，都说明“认识”并不完整。

![Figure 3：四任务示例](/img/paper-visualworldbench-a-fine-grained-multi-task-benchmark-for-evaluating-visual-world-knowledge-in-mllms/img_b983d789986bd8fb501dd6291b656b99c4f4b2269808fd1da98d1a3f823139f5.png)

*图注：同一分类学下的 MCQ、Grid-Sel、Grid-Loc 与 Open-QA 示例；候选均优先取目标的近邻类别，避免靠粗粒度线索过关。*

### 组件三：模型初筛只负责“找人来看”，不负责删题

是什么。 作者用 Gemini 3 Pro、GPT-5、GPT-4o 三个闭源模型做初筛：至少两个答错，就把样本标出来送人工。人工按标签正确性、视觉可辨识性、歧义、泄漏四类标准决定保留或删除；模型行为本身不构成删除依据。

为什么需要。 大基准最怕脏标签和“模型刚好不会”被误当成难度。若按前沿模型是否正确自动筛题，会系统性剔掉真正难但有效的样本；若完全不筛，又会混进标签错、图像糊、目标不可辨的题。这里的折中是让模型当 triage（分诊），把不确定性交给有标准的人工作最终裁决。

怎么做。 除了 flagged 样本，作者还从每个任务未flagged 的池子里随机抽 200 条人工复核，共 <span class="mark-number">800</span> 条；发现 27 条问题，问题率 <span class="mark-number">3.4%</span>，其中 Grid-Sel 与 Grid-Loc 各 4.0%。Grid 任务还会逐格核对类别，目标占图面积不足 1%、拼图损坏或目标与干扰格无法区分时删除。Open-QA 还要过五维视觉质检与图像质量过滤。

代价。 人工核验没有给出标注者人数、一致性或逐题裁决记录，复现者只能照规则重做，无法完全重建原始流程。质控模型与评测模型有版本差异（例如 GPT-5 做 QC、GPT-5.2/5.4 做评测），降低了直接循环依赖，但仍不是完全独立的人工标注。

### 组件四：VisualWorldBench-50K 把诊断结果转成训练数据

训练资源覆盖 50K+ 类别，约 7.7M 条记录：6.9M 条 MCQ、0.4M 条边界框 grounding、0.4M 条开放问答；另有约 0.6M 条“带推理的 MCQ”，它是 MCQ 的子集，不是额外的一池。90% 左右的监督仍是闭集 MCQ，少量 grounding 与 QA 用来补空间对齐和类别生成。

训练用 LoRA，在 LLaMA-Factory 里跑 3 个 epoch，AdamW，学习率 $10^{-4}$，有效全局 batch 1024。Cars-196 测试图与 iNaturalist 2021 验证图在训练池中整体剔除，避免与公开评测直接撞图；类别重叠则被明确保留，因为基准与训练集本来就要覆盖同一个细粒度识别空间。

---

## 4️⃣ 实验部分怎么读

### 实验设置

闭源组包括 Gemini 3.1 Pro、GPT-5.4、GPT-5.2、Doubao-Seed 2.0 Pro、Mimo-V2-Omni；开源组覆盖 Kimi、Qwen、InternVL、Gemma 四族、2B 到 31B；SFT 组是 Qwen3-VL-2B/4B/8B 与 InternVL3.5-8B。全部零样本、greedy decoding、temperature 0，图像按各模型原生分辨率输入。SFT 只报告一个代表性收敛 checkpoint，未报告多随机种子均值或方差。

总分是四类任务的平均，先分别把 Grid-Sel 与 Grid-Loc 的两种网格尺寸取平均，再和 MCQ、Open-QA 一起算术平均：

$$
\operatorname{Avg}
= \frac{\operatorname{MCQ}+\operatorname{SelAvg}
+\operatorname{LocAvg}+\operatorname{Open}}{4}.
$$

> 人话：Grid 的 2×2 与 3×3 不是六个独立大项，而是先各折成一个任务分；这样四类能力在总分里权重相同。

### 核心结果

| 模型 | MCQ | Sel 3×3 | Loc 3×3 | Open-QA | Avg | 读法 |
|---|---:|---:|---:|---:|---:|---|
| Gemini 3.1 Pro | 86.0 | 87.3 | 83.3 | 60.6 | 80.4 | 最强闭源仍开放命名掉 25.4 点 |
| Qwen3.5-27B | 59.1 | 63.9 | 56.2 | 28.7 | 53.0 | 开源较大模型仍不饱和 |
| Qwen3-VL-8B | 52.0 | 45.3 | 32.5 | 29.1 | 40.8 | 基线 8B |
| InternVL3.5-8B | 35.5 | 31.6 | 7.4 | 10.3 | 24.0 | MCQ 与 Loc 3×3 差 28.1 点 |
| Qwen3-VL-2B† | 70.7 | 31.3 | 50.8 | 18.5 | 45.2 | Avg +25.0，超过未微调 8B |
| Qwen3-VL-4B† | 76.8 | 61.3 | 60.5 | 26.5 | 58.5 | Avg +24.8 |
| Qwen3-VL-8B† | 80.0 | 70.5 | 64.3 | 33.9 | 62.7 | Avg +21.9 |
| InternVL3.5-8B† | 69.3 | 59.4 | 37.9 | 14.1 | 48.3 | Avg +24.3 |

*数据来源：Table 2；† 表示在 VisualWorldBench-50K 上微调。所有数字均为百分比，Grid 为该尺寸下的单任务结果，Avg 为四任务平均。*

这张表最该看的不是“谁第一”，而是同一行的断裂：InternVL3.5-8B 的 MCQ 35.5% 听起来还能做，Loc 3×3 却只有 7.4%；Qwen3-VL-2B 微调后 Avg 45.2%，反而越过未微调的 Qwen3-VL-8B（40.8%）。定向监督确实填上了基准暴露的洞，但 Open-QA 的提升明显小于 MCQ 与定位，说明“会选”比“会命名”更容易被这批数据修好。

![Figure 4：域、分类深度与目标标签留出的能力剖面](/img/paper-visualworldbench-a-fine-grained-multi-task-benchmark-for-evaluating-visual-world-knowledge-in-mllms/img_b0c8f2319c1ef58e5d9b034fe8c0522543d61672f0d4357ab6b48f060bdbbb03.png)

*图注：(a) 不同域的差异；(b) 分类越深，Grid-Sel 越难；(c) 去掉留出类别的目标标签后，选择与定位仍比闭集识别获得更大的增益。*

### 泛化与留出实验

Table 3 的迁移结果很一致：Qwen3-VL-2B† 在五个公开细粒度 MCQ 上平均 +14.5 点，在 iNat21 两个 split 上平均 +16.2 点，在 WorldVQA 上 +5.2 点；8B 版本对应为 +9.8、+12.3、+7.9 点；InternVL3.5-8B† 为 +14.0、+7.2、+4.7 点。四个 SFT 模型在七个公开评测面上全部提升，没有“只会在自家基准上涨”。

Appendix J 把 40% 的基准类别作为目标标签留出，并删除 SFT 数据里所有以这些类别为真值的记录：

| 条件 | MCQ | Sel 3×3 | Loc 3×3 |
|---|---:|---:|---:|
| Instruct baseline | 28.0 | 10.9 | 20.2 |
| Holdout model | 35.1 | 30.3 | 41.2 |
| Full model | 70.6 | 31.3 | 51.6 |
| Holdout − Baseline | +7.1 | +19.4 | +21.0 |

*数据来源：Table 15；仅统计真值类别落入留出集合的 5,729 条 MCQ、1,653 条 Grid-Sel 与 1,377 条 Grid-Loc。*

Grid-Sel 的 holdout 模型 30.3% 已接近 full model 的 31.3%，Grid-Loc 也从 20.2% 提到 41.2%；MCQ 却只有 +7.1 点，full model 则到 70.6%。这支持“选择与定位更可迁移”的读法，但不能推出严格的“记忆/泛化二分”：留出类别仍可能作为干扰项出现在训练数据里，也没有证明它们不在预训练数据里；full 与 holdout 的训练量还相差 25.1%，二者的差距不只来自类别监督。

> [!ed-warning] 留出实验的边界
> 目标标签被移除，不等于类别从训练数据里彻底消失：它们仍可能作为干扰项出现，也没有排除预训练泄漏。因此 Table 15 支持“任务间迁移不同”，不能直接升级为“严格泛化证明”。

### 消融与公平性

论文没有传统的“逐组件开关”消融，主要用任务差异、域/深度分层和留出实验做机制证据。最接近反事实的是 target-label holdout：拿掉某类别的目标标签后，看哪些任务还能进步。它能支持“不同任务对类别监督的依赖不同”，但不能单独证明是某个网络模块造成了迁移。

有三处比较条件需要特别留意。第一，公开 MCQ 是四选一，VisualWorldBench 的 MCQ 是二十选一，两者绝对分数不能直接横比，只能看同一模型微调前后的增量。第二，SFT 算力随模型规模变化（2B 用 8×H200、4B/8B 用 16×H200），且只报一个 checkpoint；没有多 seed 方差，不能把 1–2 点差异当成稳定结论。第三，Open-QA judge 只在 Doubao-Seed 2.0 Pro 的 200 个判断上做了人工验证：一致率 94.0%、precision 98.0%、recall 90.7%、Cohen’s $\kappa=0.880$，但换模型或换类别分布后的可靠性未知。

---

## 5️⃣ 学术评价

**优点：**

1. 干扰项构造有明确的因果控制变量。 分类树距离把“蒙对”变成可量化的设计问题，60% 近邻 MCQ 与 >99% sibling Grid 让难度不再只由原始数据分布决定。
2. 四任务拆分确实抓到了单一指标藏住的断裂。 InternVL3.5-8B 的 MCQ–Loc 3×3 差距 28.1 点、Gemini 3.1 Pro 的 MCQ–Open 差距 25.4 点，跨模型族重复出现，不是单个模型的偶发现象。
3. 质控没有把前沿模型当自动删除器。 三模型只触发人工复核，未flagged 样本另做 800 条随机审计，3.4% 的问题率也被公开；这比“按模型正确率筛难题”诚实。
4. 留出实验把“训练是否只是背标签”往前推了一步。 它没有只报自家基准上涨，而是检查目标标签被移除后的跨任务增益，并明确列出无法排除预训练泄漏与干扰项暴露。

**局限：**

1. 受控网格与自然场景之间仍有距离。 2×2/3×3 拼图把目标与干扰同时摆在干净背景里；真实多物体场景有遮挡、尺度变化、上下文歧义，Grid-Loc 的低分可能混入对拼图格式与坐标约定的不适应。
2. 发布集并不域平衡。 Other 域在 MCQ 里只有 2 条，Scene 也只有 368 条；作者自己提醒不要过度解读稀疏域。八域覆盖在名义上很广，在样本分布上并不均匀。
3. Open-QA 的最终裁判仍有模型依赖。 200 条 Doubao 验证足以说明 judge 不是随机乱判，却不足以证明跨域、跨模型都稳定；类别别名不完整时，假拒绝仍可能压低开放命名分数。
4. 训练结论的统计强度有限。 四组 SFT 只报一个收敛 checkpoint，没有种子/方差；不同规模的 GPU-hours 也不同，无法把全部增益归因于数据本身，而不是训练预算或 checkpoint 选择。

---

## 6️⃣ 局限与可扩展方向

1. 从拼图走向自然多物体场景。 保持分类学近邻干扰，把多目标、遮挡、复杂背景加回来；指标同时看目标定位与细粒度命名。若自然场景下四任务 dissociation 消失，说明当前部分差距来自受控格式而非知识本身。
2. 做层级感知评分。 当前 judge 对“答属不答种”一律判错；可以另报严格准确率与层级距离加权分，把“完全不懂”和“知道大概但不够细”分开。若两种分数排名一致，严格 judge 的争议影响就有限。
3. 把视觉 grounding 与外部知识检索拆开。 给模型同一套外部分类学/知识库，比较有无检索时的四任务表现；若 Open-QA 大幅提升而 Loc 不变，说明命名瓶颈更偏知识访问，定位瓶颈更偏视觉空间对齐。
4. 扩大架构与训练预算的交叉验证。 在更多 MoE、不同视觉 encoder、不同 SFT 预算上重复四任务与留出实验；若小模型靠定向数据超过大模型的趋势只在 Qwen 上出现，就不能当成普遍规律。
5. 公开更细的裁决与污染审计。 除了规则，还应发布标注者一致性、逐题裁决、来源许可与时间切分；若同一来源在训练与测试中仅做了图像去重而类别/模板泄漏仍在，后续版本需要更强的时间或来源隔离。

---

## 7️⃣ 最后总结

这篇论文的价值不在于又造了一个“更大的图像分类榜”，而在于把细粒度视觉知识拆成了一个有对照的诊断台：近邻干扰项控制概念难度，Grid 任务控制视觉竞争，Open-QA 控制候选开放度，三者共同揭穿了“闭集识别好就等于视觉世界知识扎实”的错觉。50K 训练资源与跨公开基准的迁移结果说明这些断层有可修的空间，但留出实验也提醒我们：选择与定位的增益不能直接等同于通用记忆能力的提升。

我最看重的是它的<span class="mark-strong">任务解耦</span>，最保留的是它的<span class="mark-strong">受控格式与统计强度</span>。下一步最该验证的，是把同一套分类学近邻设计搬到自然多物体场景，并在更多架构、更多随机种子上重跑；如果四任务 dissociation 仍在，VisualWorldBench 就不只是一个榜单，而会成为 MLLM 视觉知识诊断的常规坐标。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 21,291 叶类、32,541 题、四种任务：近邻干扰项把“排除法蒙对”压下去。
> 2. 最强闭源 Avg 80.4%，InternVL3.5-8B 的 MCQ 35.5% 对 Loc 3×3 7.4%：细粒度知识不是单一分数。
> 3. 50K 定向训练带来 21–25 点增益并迁移到公开基准；留出类别的选择/定位增益大于 MCQ，但不等于严格证明泛化。
