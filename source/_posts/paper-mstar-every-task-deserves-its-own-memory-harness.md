---
title: "Paper精读｜M★: Every Task Deserves Its Own Memory Harness"
date: '2026-12-12T13:47:09+08:00'
updated: '2026-12-12T13:47:09+08:00'
paper_reading: true
tags:
  - Paper精读
  - Agent
  - Memory
categories: [01_智能体与Harness, Paper]
banner_img: /img/mstar-every-task-deserves-its-own-memory-harness/img_70de5b0a198cfabd8cc380585b5a2b93a3e41e8403e5f84713528bfcdfccaea3.png
excerpt: "M★ 把 agent 的 memory harness 写成一段可执行的 Python 程序——Schema 管存什么、Logic 管怎么读写、Instruction 管怎么提示——再让编码 agent 反复读失败轨迹改这份代码，给每个任务单独搜一套。七个配置里赢下六个，LoCoMo token F1 0.459（最强基线 Mem0 为 0.373，100 题测试集，配对检验 p=0.001。"
math: true
---

# Paper精读｜M★: Every Task Deserves Its Own Memory Harness

> [!abstract] 一句话结论
> M★ 把 agent 的 <span class="mark-entity">memory harness</span> 写成一段可执行的 Python 程序——Schema 管存什么、Logic 管怎么读写、Instruction 管怎么提示——再让编码 agent 反复读失败轨迹改这份代码，给每个任务单独搜一套。七个配置里赢下六个，LoCoMo token F1 <span class="mark-number">0.459</span>（最强基线 Mem0 为 0.373，100 题测试集，配对检验 $p=0.001$），PRBench-Finance <span class="mark-number">0.586</span> 对 GEPA 的 0.449；代价是一次 20 轮演化花 12–90 美元、ALFWorld 要跑满 <span class="mark-number">100 小时</span>，而且 ALFWorld-Seen 上它输给 GEPA+Vector Search 的 0.820。

> [!cite]- 论文信息（点开折叠）
> - 论文标题：M★: Every Task Deserves Its Own Memory Harness
> - arXiv：[https://arxiv.org/abs/2604.11811](https://arxiv.org/abs/2604.11811)（v3，2026-10-30，cs.PL；NeurIPS 2026）
> - 作者：Wenbo Pan, Shujie Liu, Xiangyang Zhou, Xianlong Wang, Shiwei Zhang, Bingjing Xu, Wanlu Shi, Xiaohua Jia（通讯：Xianlong Wang）
> - 机构：City University of Hong Kong / Microsoft
> - 代码：[https://github.com/wbopan/mstar](https://github.com/wbopan/mstar)；在线 demo：mstar.wenbo.io
> - 日期：2026-10-30
> - 阅读范围：正文 §1–§9 全读，附录 A–L 全读；Table 1–20、Figure 1–5 逐项核对，五张图逐张目检。缺口：Algorithm 1 在 HTML 里是图片、没有文本层，其步骤按 §3.2–§3.3 的正文复原；附录 G 的几段 prompt 代码块被 LaTeXML 折叠成图，逐字内容未读到。

---

## 1️⃣ 论文想解决什么问题

这一节要回答一件事：为什么被人手工设计得很好的记忆系统，换个任务就不好用了，以及失效具体发生在哪一行。

ALFWorld 里有一条指令叫 `Put a clean mug in cabinet`。给它配最常见的记忆——把专家轨迹切成块、灌进向量库、按余弦相似度取前五条——它很可能把「plate → sink → clean → cabinet」和「apple → microwave → heat → fridge」一起端到眼前，然后去做 `rinse the mug` 这个动作。失败的责任不在检索器算力不够：向量相似度回答的是「这段文字整体像不像这个问题」，它说不出「哪些轨迹主角是 mug」「哪一步把状态变成了 clean」「rinse 和 wash 是不是同一个状态」。要回答这三件事，需要字段、需要状态词表、需要精确匹配加权——也就是需要一套结构，而向量库本身不提供结构。

对话任务要的是另一套结构：得从多轮会话里抽出人、事件、偏好，并且能跨会话把「Jon 跳舞减压」和「Gina 跳舞减压」合成一句回答。专业推理又是第三套：PRBench 的法律题要先定位适用法条、再对事实做要件比对，程序里存的是 issue / rule / factual predicate / counterargument 这类字段。三种任务对「存什么、怎么组织、什么时候取」的假设互不相同，而任何一套写在纸上的通用设计，在写死的那一刻就把这些假设固定了。加更多 chunk、换更强的 embedding、把 prompt 写得更细，改的都是同一套假设内部的参数。

论文把这件事形式化成搜索问题。给定任务 $\mathcal{T}=(\mathcal{D}_{\text{e}},\mathcal{D}_{\text{v}},\mathcal{D}_{\text{t}})$：$\mathcal{D}_{\text{e}}$ 是历史 episode，$\mathcal{D}_{\text{v}}$ 是带标准答案的验证集，$\mathcal{D}_{\text{t}}$ 只在最后汇报时用。agent 配一个知识库 $\mathcal{K}$，从 episode 里抽知识条目写进去；测试时对问题 $q_j$ 取回上下文 $c_j=\mathcal{K}.\texttt{read}(q_j)$，再作答：

$$
\hat{y}_j=\mathcal{A}\big(q_j,\;c_j\big),\qquad c_j=\mathcal{K}.\texttt{read}(q_j).
$$

> 人话：答案只由两件事决定——问题本身，和记忆把什么端了上来。所以记忆取错，后面的推理再强也只能在错的前提上正确。

把「记忆程序」记作 $P$，$\mathcal{J}(P)$ 是装备 $P$ 之后在验证集上的分数，目标就是

$$
P^{*}=\arg\max_{P}\mathcal{J}(P).
$$

> 人话：这是一个黑箱、不可导、带噪声的目标函数；没有梯度可算，只能一个个试，而每试一次都要把 episode 重新灌进记忆库再跑一遍验证——这就是后面所有工程设计的由来。

回到那只 mug。论文要搜的就是这样一段代码：它在 `write()` 里把「mug、sink、clean、cabinet」拆成字段，在 `read()` 里给「目标物体命中」加分而不是只算整体相似度，最终让 agent 顺着「去水槽 → 洗杯子 → 去柜子 → 放进去」这条链走完。这条链在论文里出现三次：Figure 1 左下角的具身面板、附录 F.1 的最佳程序、Figure 3 第 16 轮的 checklist 改动。我后面每讲一个组件，都会回到它。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **把 harness 当程序，而不是当设计。** 以往的做法是在纸上决定「用向量库还是图数据库」，再去调 prompt 适配它；M★ 让这三个部件同时成为可变对象，一次变异可以同时改 schema 字段、检索打分和给 agent 的指令。消融里把代码冻住、只让指令演化，LoCoMo 分数掉到 0.256——正好等于什么都不演化的 Vector Search 种子，说明 prompt 层面的腾挪在这套任务上换不来分。
> 2. **把最优解的位置挪到每个任务上。** 与它最接近的 <span class="mark-entity">MemEvolve</span> 追求「一套能跨任务通用的记忆系统」，M★ 反过来说通用本身就是次优：四个领域的最优程序在结构上几乎不像同一族代码——LoCoMo 需要 SQLite + ChromaDB 双存储、425 行；ALFWorld-Unseen 只要一个 SQLite 动作缓存、276 行；PRBench-Legal 长到 1184 行、22 个 schema 字段。
> 3. **搜索必须在种群上做，不能在单链上做。** 每评估一次都要重灌数据，预算极小；而 schema 一旦定下来，后续变异很少推翻它。所以早期选错方向就会一路错到底。−Diversity 消融把种群换成「只变异当前最优」，LoCoMo 从 0.459 掉到 0.318；把 softmax 采样换成永远选最高分，掉到 0.381。两条都说明：多样性不是修辞，是分数。

![Figure 1：四个领域各自长出一棵记忆程序树](/img/mstar-every-task-deserves-its-own-memory-harness/img_70de5b0a198cfabd8cc380585b5a2b93a3e41e8403e5f84713528bfcdfccaea3.png)

*图注：中心是通用种子程序，四条分支是按领域演化出来的结构。左上法律分支长出 statute retrieval、precedent analysis、jurisdiction filter 这类节点；右上对话分支长出 coreference resolution、speaker tracking、source dedup；左下具身分支长出 action cache、state-change tracking、completion criteria；右下医疗分支长出 checklist template、red-flags、escalation。四角虚线框是各自的任务示意——法律问围栏侵占、对话问两人怎么减压、具身要放干净杯子、医疗问血脂是否正常。这张图是全文论点的海报版：同一颗种子，四个方向，几乎不重叠。*

值得单独拎出来说的是「为什么结构分化不是作者刻意设计的」。Figure 4 把 157 个演化出来的程序做代码嵌入再 t-SNE 降到二维，会看到几个明显的簇：LLM-centric（读时让 LLM 过滤排序原始文本）、vector-only、SQL+vector、SQL-only、以及 hybrid retrieval。不同 benchmark 的程序会落在同一个簇里——说明演化先试通用套路，再按任务改细节;最后选出来的最优程序则各落一处。<span class="mark-strong">分化不是目标，是适应度函数逼出来的副产品</span>；作者没有给任何「请写得不一样」的奖励。

> [!ed-quote] 这篇论文真正的赌注
> 它赌的是「记忆的好坏主要取决于数据结构与检索逻辑，而不是取决于模型读得多聪明」。所以它把模型冻住（任务 agent 与编码 agent 全程不训练），只让记忆那段代码变。赢的时候这个赌注成立；输的那一栏（ALFWorld-Seen）也恰好说明：结构对了，模型和环境的随机性仍然能吃掉胜负。

---

## 3️⃣ 方法解读

这一节按「一份记忆程序从被写出来到被选中」的顺序拆：先看程序长什么样，再看它能调用什么，再看它怎么被改、怎么被选、怎么被评估，最后把一个 episode 完整走一遍。

### 组件1：Memory Program——一段代码同时定义存什么、怎么取、怎么提示

**是什么。** 一个 memory program 就是一个 Python 模块，对外只有固定接口：`write(item)` 和 `read(query) -> str`。模块内部必须提供三样东西。Schema 用 dataclass 声明知识条目和查询的字段（`class KnowledgeItem` / `class Query`）；Logic 实现写入和读取的实际操作，可以开 SQL 表、可以查 ChromaDB、可以调一次 LLM；Instruction 是一组常量字符串（`INSTRUCTION_KNOWLEDGE_ITEM`、`INSTRUCTION_QUERY`、`INSTRUCTION_RESPONSE`），在 agent 执行对应动作时被插进系统提示。

**为什么需要分成这三块。** 因为记忆的错误可以发生在三个不同位置，而且症状很像。第一类错在 Schema：字段缺了，比如 ALFWorld 里没存 `required_state`，那么「洗过」和「没洗过」在库里长得一模一样。第二类错在 Logic：字段都在，但打分时只算整体 token 重叠，目标物体命中不加权，正确轨迹会被更长的错误轨迹挤下去。第三类错在 Instruction：库里有对的东西，但 agent 不知道该在什么时候查、查完怎么读。三块分开声明，变异才能定位到「这次该改哪一块」；如果全写在一个函数里，编码 agent 每次改动都像在拆炸弹。

**怎么做。** 写入时，agent 先按 `INSTRUCTION_KNOWLEDGE_ITEM` 把原始文本抽成 `KnowledgeItem` 实例，再调 `write()`；读取时，agent 把问题包成 `Query` 实例调 `read()`，拿回一段字符串拼进回答提示。这个接口是冻结的——演化只能改 dataclass 的字段、`write()/read()` 的函数体、以及那几个常量字符串，不能改调用协议。附录 E 给了三个种子，正好覆盖三条设计轴：Vector Search（ChromaDB、500 字符切块、top-5 余弦、读时不用 LLM）、LLM Summarizer（原文全存，读时拼到 30000 字符上限交给 LLM 总结）、Experience Learner（每条抽一条 lesson + 一条 fact，读时全量返回、完全不看 query）。

**代价。** 三个组件必须同时可用：Schema 改了，`write()` 里旧的解析就会崩；Instruction 改了，agent 的抽取粒度跟着变，之前灌进去的知识形态对不上。所以每次变异都可能让已有知识库作废——这也是为什么每次评估都要重灌 episode，成本下不来。另外 dataclass 只描述形状，不描述语义约束；「clean 有六种写法」这种事只能靠 `write()` 里的规范化函数，Schema 本身拦不住。

### 组件2：Toolkit——白名单是必要的自我限制

**是什么。** 程序能用的外部能力是一张白名单：list、heap、关系数据库（SQLite）、向量库（ChromaDB）、以及 LLM 端点。没有文件读写、没有网络、没有 `exec`、没有栈帧自省。LLM 调用另有预算：每次 `read()` 或 `write()` 调用最多一次。

**为什么需要。** 这段代码是 LLM 写出来又要被真跑的，一旦放开 I/O，最省力的作弊路径就是把测试集读进来或者把标准答案写死。白名单是把「可执行代码搜索」和「安全」这两件事强行切开的最小代价。作者在附录 J.7 做了静态审计：七次演化共产生 157 个程序，没有任何一个出现白名单外的 import、访问评测内部状态、栈帧内省、动态执行或文件网络 I/O。

**怎么做。** 生成后的程序要先过一组运行时检查才会被评估：单次输出不超过 3000 字符、运行不超过 60 秒、`write()/read()` 冒烟测试能跑通、语法与 import 合法。任何一项失败就带着错误信息退回给编码 agent 修，最多三次，仍失败就丢弃这个候选。

**代价。** 白名单直接压住了表达力上限。比如「用一个小型分类器给轨迹打分」或者「把记忆落到本地 parquet 再 mmap」这类设计，在这套空间里根本写不出来。60 秒与 3000 字符的硬限制也会惩罚那些「读时把整库摘要一遍」的激进设计——LLM Summarizer 这条种子路线在演化里一直不占优，多少与此有关。

### 组件3：反思式代码演化——让编码 agent 读失败轨迹，而不是读分数

**是什么。** 一轮变异分三段：先从验证环里采反馈，再让编码 agent 出一份补丁，最后过约束检查与自动修复。

**为什么需要。** 如果只把一个标量分数丢给 LLM 说「想办法提高」，它能做的只有瞎猜。这套流程的关键是把「证据」和「判断」分开喂：证据是失败样本的执行轨迹（`write()` 和 `read()` 的输入输出、工具调用日志），判断是上一轮的 change log 与该轮分数。有了轨迹，agent 才能区分「读错了」和「写错了」——这是两种完全不同的修法。

**怎么做。** 验证集被切成两半：静态集在所有迭代里固定不变，它的分数就是 $\mathcal{J}(P)$，用于选程序；旋转集每轮重新抽 5 条，只作为反思材料，不计分。失败样本从旋转集里按 Efraimidis–Spirakis 加权采样抽两条，权重 $w_i=1-\text{score}_i$，分数越低越可能被抽中，但低分样本之间仍然保有随机性，避免每次只盯着同一条烂样本。编码 agent 拿到的输入包括：当前程序、分数、失败样本轨迹、带「← REGRESSION」标记的谱系日志、成功样本、以及种群内其他程序的片段；输出是 V4A 格式的补丁加一份新的 change log。

**代价。** 这里有一个隐含的信用分配问题：旋转集每轮只抽 5 条，而一次补丁可能同时改 schema、打分和指令，失败到底该归给哪一处，agent 只能靠轨迹猜。论文没有做「只改一处」的受控变异，也没有报告补丁被接受/回退的比例，所以「反思真的定位到了根因」这一点，只能从最终分数间接推断。

![Figure 2：M★ 的完整循环，从种子程序到任务专属记忆](/img/mstar-every-task-deserves-its-own-memory-harness/img_8d46205fdce7882d6fc177603ad2ca218021b49d62cc16930d56401b16ccddc4.png)

*图注：0 号面板是种子程序的三个部件（Instructions / Schema / Logic 三段代码）；1 号是程序池，右侧是各候选的分数条；2 号是评估——Agent 分别用写指令调 `write()`、用读指令调 `read()`，在旋转集与静态集上得分；3 号是 Reflect & Mutate，编码 agent 看到 diff、诊断、change log、当前程序、成功/失败样本与谱系日志，产出子程序；4 号是质量检查四道闸（输出上限、冒烟测试、编译、自动修复最多 3 次）；5 号是最终的任务专属记忆与测试集评估。注意 2 号里旋转集与静态集是分开画的，这是整套方法里最容易被忽略的一处设计。*

### 组件4：种群搜索——为什么不能只沿当前最优往下走

**是什么。** 维护一个程序池，初始是三个种子。每轮按分数做 softmax 采样选一个父代，对它做一次反思式变异，子代回池。

**为什么需要。** 单链搜索的问题不是「容易过拟合验证集」，而是「回不去」。schema 决定了 `write()` 的字段集合，一旦某个早期变异把字段砍到 3 个，后续变异很难再把它们加回来——因为补丁是在当前代码上做的局部改。种群保留了多条血统，等于把「早期决策」变成可回溯的：一条血统把 schema 做窄了，另一条可能做宽了，后面的变异可以分别从两边取样。

**怎么做。** 父代选择概率为

$$
\Pr(P_i)=\frac{\exp\!\big(\mathcal{J}(P_i)/\tau\big)}{\sum_{j}\exp\!\big(\mathcal{J}(P_j)/\tau\big)},\qquad \tau=0.15 .
$$

> 人话：分数高的程序更可能被选中，但分数低的也不是零概率；$\tau$ 决定这种偏袒有多强，$\tau$ 越小越接近「永远选第一名」。

**代价。** 种群意味着并行评估，内存与调用次数都随池子大小涨；论文用 64 个 worker 的线程池和代表性子集把成本压下来，代价是每轮的评估只覆盖验证集的一个抽样（静态集 32–60 条）。池子多大、保留几代，论文没有给敏感性分析。

### 组件5：四个式子怎么串起来

论文一共六个编号式子，前四个构成搜索，后两个是评测口径。串起来看，它们其实是一条链：目标 → 搜索 → 预算 → 打分。

第一环是 Eq.1 与 Eq.2：答案由记忆决定，于是「改进记忆」等价于「在程序空间里最大化验证分」。这一步确立了问题的形状——离散、黑箱、评估昂贵。

第二环是 Eq.3 的父代采样。把 $\tau=0.15$ 代进去算，两个程序差 0.1 分，选中概率比是 $e^{0.1/0.15}\approx 1.95$；差 0.2 分是 $e^{0.2/0.15}\approx 3.79$。也就是说在 LoCoMo 这种 0.3–0.5 的分数区间里，相邻候选的差距通常只值不到两倍概率——偏袒存在，但不至于让搜索退化成贪心。这正是「Max parent selection」消融掉 0.078 分的原因。

第三环是 Eq.4，评估预算怎么花。要把 episode 抽成一个大小为 $M$ 的子集，使得它对这些验证样本的覆盖最大：

$$
\max_{S\subseteq E,\ |S|=M}\ \sum_{v\in V}\ \max_{e\in S}\ \operatorname{sim}(v,e).
$$

> 人话：每个验证样本都要有一个「离它最近的被选中 episode」，把这些最近距离加起来最大，就等于用 $M$ 个点尽量铺满整个验证分布；这是设施选址问题的标准写法。

这个目标是单调子模的，贪心加点的近似比是 $1-1/e\approx 0.632$，所以按相似度贪心选就够用，代价是每轮都要算一遍相似度矩阵（论文用 BGE-M3 的嵌入）。静态子集则用另一套办法：对所有验证样本做 $k$-means，取每个簇离质心最近的那条，得到 32–60 条固定题；旋转子集每轮换个随机种子重新聚类，取新质心最近的那 5 条——聚类边界变了，选出来的样本自然不同，于是既保持确定性又可复现。

第四环是评测。LoCoMo 用 token F1：

$$
F_1=\frac{2\cdot|\text{out}\cap\text{exp}|}{|\text{out}|+|\text{exp}|},
$$

> 人话：输出和标准答案的 token 多重集交并比；去冠词、去标点、全小写，所以换个说法就掉分——这也是为什么论文另配了一个 LLM 判官列。

HealthBench 与 PRBench 用 rubric 加权：

$$
\text{score}=\text{clip}\!\left(\frac{\sum_{i:\,\text{met}_i}p_i}{\sum_{i:\,p_i>0}p_i},\ 0,\ 1\right),
$$

> 人话：分子是「被判为满足的条目的分值之和」，负分条目一旦被判为满足会从分子里扣钱；分母只加正分条目，所以满分是把所有该做的都做到、且所有不该做的都没做。

### 组件6：端到端数据流——把那只 mug 走一遍

**灌库。** 4652 条 ALFWorld 专家轨迹进流水线。任务 agent 按 `INSTRUCTION_KNOWLEDGE_ITEM` 把每条轨迹抽成 8 个字段：`task_summary`、`task_type`、`target_object`、`target_location`、`required_state`、`action_hint`、`failure_mode`、`keywords`。`write()` 先把状态词归一化——`rinse`/`wash` → `clean`，`chill`/`cold` → `cool`，一共 6 个规范状态；再用 SHA1 去重；最后落进一张 SQLite 表。若 LLM 抽取太稀疏，还有一条 fallback 解析器直接从原文抠任务元数据。

**取用。** 指令 `Put a clean mug in cabinet` 进来，`read()` 做五件事：算 token 重叠；目标物体精确命中加 6 分；位置命中加 5 分；状态命中加 5 分；同分时用新近度打破平局。取前 6 条，交给一次 LLM 调用压成一段分步指引，agent 据此执行 `go to sink → clean mug → go to cabinet → put mug in cabinet`。

**演化。** 这个程序不是一次写成的。Figure 3 记了它的三段：第 5 轮把「无检索全量返回」换成结构化任务记录（0.50 → 0.60）；第 13 轮提高关键字段权重、顺手把读时的 LLM 调用换成确定性的 `format_top4`（0.60 → 0.67）；第 16 轮加不匹配惩罚和任务 checklist（0.67 → 0.70）。第 13 轮那个改动特别值钱：<span class="mark-strong">它把「让 LLM 综合」换成「按分数排前四」，分数反而涨了</span>——说明在这个任务上，确定的排序比模糊的总结更可靠。

**选优。** 20 轮结束，从池子里挑静态验证分最高的程序，冻结，进测试集。整套流程里模型参数一个都没动，动的只有那段 Python。

![Figure 3：ALFWorld 上 20 轮演化的验证分轨迹与三次关键改动](/img/mstar-every-task-deserves-its-own-memory-harness/img_2c811f2c9a5986dfc0443901817b83e25e43f140f8dbaddbb2cbd095203a871d.png)

*图注：主图横轴是迭代轮次，纵轴是验证分，灰点是每个子代的分数，红阶梯是「到此为止最好」，灰叉是编译失败，虚线是 Vanilla RAG 的 0.50。背景前 10 轮浅蓝、后 10 轮浅橙，对应两种不同性质的改动阶段。三个编号面板是第 5、13、16 轮的代码差分：①把观察存成结构化任务记录 ②提高关键字段权重并去掉读时 LLM 调用 ③加入物体/动作不匹配惩罚并生成执行 checklist。*

---

## 4️⃣ 实验部分怎么读

### 实验设置

四个 benchmark、七个配置：LoCoMo（长期对话）、ALFWorld 的 Unseen 与 Seen 两个环境、HealthBench 的 Data Tasks 与 Emergency 两类、PRBench 的 Legal 与 Finance 两域。每个配置跑 20 轮演化，按静态验证集选程序，再在留出测试集上评一次。任务 agent 与 toolkit 模型统一用 GPT-5.4-mini，编码 agent 用 GPT-5.3-Codex（reasoning 设 medium）。

数据划分在附录 Table 5：LoCoMo 272 个 session 作 episode，1440 条 QA 作验证，100 条作测试；ALFWorld 4652 条轨迹，验证 145/150 个 episode，测试各 50 个；HealthBench 两类各 257/260 条训练、120/122 验证、100 测试；PRBench 法律 100/100/50、金融 120/130/50。HealthBench 与 PRBench 没有官方训练集，作者按类别先筛，再用 54%（HB）与 40%（PRB）的剩余数据构造 episode，并剔除 PRBench 的 hard 子集以避免污染适应度信号。

十个基线分四派：无记忆；检索式（Vector Search、G-Memory、Mem0）；自演化式（Trajectory Retrieval、ReasoningBank、Dynamic Cheatsheet）；prompt 优化式（GEPA、GEPA+Vector Search）；以及同样演化代码的 MemEvolve。所有演化类基线共用同一个任务 agent、编码模型、数据划分和轮数。这一点做得比多数对比实验干净，但也埋了个坑：MemEvolve 在 ALFWorld 上因为「没有新系统通过它自己的校验器」，只跑了 1–2 轮就停了，等于用 20 轮打 1 轮。

未报告的部分：演化随机种子对程序结构的逐轮影响、每个配置的失败候选比例、以及 PRBench 是否严格采用官方 rubric 权重（论文说「为一致性，两个 PRBench 划分都套用 HealthBench 的 rubric 协议」）。

### 核心结果

| 方法（预算） | LoCoMo F1 | LoCoMo L-J | ALF-Unseen | ALF-Seen | HB-Data | HB-Emerg | PR-Legal | PR-Fin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No Memory | 0.036 | 0.030 | 0.738 | 0.640 | 0.242 | 0.429 | 0.431 | 0.269 |
| Mem0 | 0.373 | 0.540 | 0.738 | 0.640 | 0.216 | 0.413 | 0.450 | 0.321 |
| ReasoningBank | 0.194 | 0.380 | 0.738 | 0.580 | 0.315 | 0.470 | 0.508 | 0.330 |
| Dynamic Cheatsheet | 0.124 | 0.190 | 0.619 | 0.480 | 0.286 | 0.487 | 0.474 | 0.327 |
| GEPA | 0.132 | 0.190 | 0.857 | 0.720 | 0.304 | 0.466 | 0.568 | 0.449 |
| GEPA + Vector Search | 0.300 | 0.390 | 0.810 | 0.820 | 0.327 | 0.484 | 0.554 | 0.411 |
| MemEvolve（20 轮，ALF 仅 1–2 轮） | 0.204 | – | 0.760 | 0.620 | 0.267 | 0.456 | 0.484 | 0.317 |
| **M★（20 轮）** | **0.459** | **0.610** | **0.881** | 0.700 | **0.390** | **0.493** | **0.660** | **0.586** |

八列里赢七列，七个配置里赢六个。最有说服力的一格是 LoCoMo：<span class="mark-number">0.459</span> 对 Mem0 的 <span class="mark-number">0.373</span>，绝对差 0.086、相对 +23.1%，配对 bootstrap 的 95% 区间是 $[+0.044,+0.130]$，$p=0.001$，测试集 100 题。最强的一格是 PRBench-Finance：0.586 对 GEPA 的 0.449，相对 +30.5%，$p<0.0001$。最弱的一格是 HealthBench-Emergency：0.493 对 Dynamic Cheatsheet 的 0.487，只多 0.006，$p=0.41$——统计上就是打平。

ALFWorld-Unseen 那格要小心读。0.881 对 GEPA 的 0.857，绝对差 0.024，而测试集只有 50 个 episode，一格就是 0.02；论文的显著性检验在这里选的对手是 No Memory（+0.143，$p=0.002$），不是几乎打平的 GEPA。<span class="mark-strong">在最接近的那一列上，赢的量级是一局之差</span>，把它算进「七列全胜」在算术上没错，在信息量上偏乐观。

ALFWorld-Seen 是全文唯一的败绩：0.700 对 GEPA+Vector Search 的 0.820，差 0.12，置信区间 $[0.580,0.820]$ 与基线重叠，论文按「区间包含」处理，没有宣称统计上落后。同一 benchmark 的两个划分，一个赢 0.02、一个输 0.12，这本身就是个信号：<span class="mark-entity">ALFWorld</span> 里「任务」的粒度到底是一个环境还是一个划分，论文没有讨论。

![Figure 5：跨任务迁移——专属程序在自己任务上最好，搬走就掉](/img/mstar-every-task-deserves-its-own-memory-harness/img_b565329e8143bfb8d4d3ccb62c7a2310658abdb5bc8dd9e6ea4cd6ba63dfbba7.png)

*图注：三个子图分别是 LoCoMo、ALFWorld、PRBench 作目标，柱子的颜色代表程序是在哪个任务上演化出来的，灰色虚线是通用 Vector Search 种子的水平。绿柱（native）在三个目标上都最高；LoCoMo 目标上，从 ALFWorld 与 Legal 搬来的程序分别只有 0.02 和 0.09，远低于通用种子的 0.26。唯一的例外是 PRBench 目标上从 ALFWorld 搬来的 0.58，高于通用种子的 0.47，但仍低于 native 的 0.66。*

### 结构分化与迁移

Table 9 给出七个最优程序的体检报告：LoCoMo 425 行、SQLite + ChromaDB、读时无 LLM、7 个字段；ALFWorld-Unseen 276 行、纯 SQLite、读时有 1 次 LLM、8 个字段；ALFWorld-Seen 441 行、纯 SQLite、读时无 LLM；HB-Emergency 393 行、7 字段；HB-Data 769 行、双存储、12 字段；PR-Legal 1184 行、双存储、22 字段；PR-Finance 509 行、双存储、10 字段。同一份种子，长出来的东西从 276 行到 1184 行不等，用不用向量库也不一致。

Figure 5 是这套论点真正的检验：把每个任务的最优程序搬到另外两个任务上。六个迁移里五个低于通用种子。两个跨域迁移掉得最狠——ALFWorld 的动作缓存搬到 LoCoMo 只剩 0.02，法律程序搬到 LoCoMo 只剩 0.09，因为它们的 schema 里根本没有「谁说了什么」这类槽位，读回来的东西对对话问答毫无用处。

那个例外值得记一笔：ALFWorld 的动作缓存搬到 PRBench 上拿到 0.58，比通用种子的 0.47 还高。两者其实有共同结构——都是「先查一条结构化记录，再按规则套用」，所以动作缓存那套「目标物体 + 目标位置 + 所需状态 + 失败模式」的槽位，挪到法律要件上还能用上一部分。<span class="mark-strong">这说明「每个任务都要专属 harness」更准确的说法是「结构相似的任务可以共享一部分结构」</span>，而论文的叙事把这条线索放掉了。

Figure 4 的嵌入地形图补了另一半证据：157 个程序在二维空间里分成 LLM-centric、semantic search、hybrid retrieval、relational index、structured RAG 五片区域，不同 benchmark 的程序会先落进同一片，再各自往任务专属的方向长。作者明确说了这张图只能用来分组、不能用来追踪演化路径，这个自我限制是诚实的。

![Figure 4：157 个演化程序的代码嵌入地形](/img/mstar-every-task-deserves-its-own-memory-harness/img_aaaffe45b4d1012ce1297ffb299d69e00dda60a411e3c0cce1cfb52f674968bc.png)

*图注：(a) 是种群搜索在 LoCoMo 上的子集，(b) 是线性搜索（即去掉种群的消融），(c) 是全部配置的全部程序。点的颜色代表 benchmark，形状代表演化出来的存储架构——圆是 vector+LLM、三角是纯向量、方是 SQL+vector、菱形是纯 SQL、十字是 LLM-centric，灰色菱形是种子，星形是该配置的最优解。(a)(b) 里虚线箭头连着父子血统，能直接看出种群搜索同时维持多条线，线性搜索只有一条。*

### 消融与公平性

Table 2 只在 LoCoMo 上做，四个变体各改一个因素：

| 变体 | F1 | 相对全系统 |
|---|---:|---:|
| M★ 完整 | 0.459 | — |
| − Instruction（只演化代码） | 0.353 | −0.106 |
| − Code（只演化指令，代码冻在 Vector Search 种子） | 0.256 | −0.203 |
| Max parent selection（永远选最高分） | 0.381 | −0.078 |
| − Diversity（单链变异） | 0.318 | −0.141 |

−Code 那一行是整套消融里最干净的一条证据：分数 <span class="mark-number">0.256</span>，和 Table 1 里 Vector Search 的 0.256 一模一样。把指令演化到极致、代码不动，在 LoCoMo 上等于什么都没做。这一条直接支持「增益来自代码结构而不是 prompt」。

公平性上有几处必须自己打补丁。第一，消融只做一个 benchmark、一次运行、无方差，所以「结构和策略必须联合演化」这个结论的证据面只有一个任务。第二，论文用 J.2 的单次生成对照来分离「搜索的贡献」和「编码模型本身就会写」：让 Codex 从任务描述一次写出 LoCoMo 记忆程序，五次平均 0.227±0.061、最好的 0.297，都低于 20 轮演化的 0.459——这个对照做得对，也是我认为全文第二重要的证据。第三，J.3 显示在七个配置里的五个上，M★ 用 <span class="mark-entity">GEPA</span> 预算的 16–31% 就达到了 GEPA 的最终验证分；ALFWorld-Seen 上它从头到尾没达到过，这与该配置最终落后是一致的。

还有两项审计值得记。J.7 扫了 157 个程序的字符串字面量：PRBench-Legal 的最优程序里有 89 处直接来自数据集的字符串，每 100 行 8.2 处；ALFWorld-Seen 23 处、PR-Finance 25 处、HB-Data 14 处，而 LoCoMo 与 ALFWorld-Unseen 是 0 处。作者的解释是法律术语本身就是任务词汇，但这也意味着 PR-Legal 的 0.660 里，有多少来自「学会了法律检索」、多少来自「把数据集词汇背进去了」，论文没有拆开。J.8 做了划分重叠检查：episode 池、验证集、测试集两两之间的内容词 Jaccard 最大 0.37、中位 0.06–0.12，且没有任何 rubric 条目逐字出现在 episode 里——这一项做得比多数同类工作细。

### 训练细节

没有训练，只有搜索。20 轮、种群从 3 个种子起步、softmax 温度 0.15、静态验证子集 32–60 条（$k$-means 质心）、旋转子集每轮 5 条、train-to-validation 比 2、子集嵌入用 BGE-M3、编译修复最多 3 次、64 线程并行评估、LLM 调用重试 3 次。

成本见附录 Table 6。LoCoMo 一次演化 5.1 小时、25.43 美元；ALFWorld 两次分别是 13.92 与 11.94 美元，但墙钟时间 100–101 小时——瓶颈在 TextWorld 环境交互而不是 API；HealthBench 两类 44.64 与 47.20 美元；PRBench 法律 90.19、金融 84.81 美元。rubric 类 benchmark 上判官调用占总调用量的 60–80%，是成本主项；编码 agent 只发 24–48 次调用，却因为单价高（输出 14 美元/百万 token）占了总成本的 7–24%。

这笔钱是一次性的：程序冻结后，每 query 的推理成本等于对应基线另加 0–2 次 LLM 调用。LoCoMo 的最优程序读时完全不用 LLM，所以它的推理成本和 Vector Search 持平。

---

## 5️⃣ 学术评价

**优点：**

1. **把「记忆」从设计题变成搜索题，并且证明增益来自搜索。** J.2 的单次生成对照（0.227 均值、0.297 最优）与 20 轮演化（0.459）之间隔着 0.16 的分差，这是排除「编码模型本来就会写」这一替代解释的关键一步。多数自演化论文不做这个对照。
2. **代码作为搜索对象比文本作为搜索对象更可审计。** 157 个程序过了白名单与字面量审计，最优程序全文发布，读者可以逐行读 425 行的 LoCoMo 程序看它到底怎么取数。这一点比「学出来的记忆模块」强太多——δ-mem 那种 8×8 状态矩阵，你没法读。
3. **跨任务迁移实验是真正的证伪设计。** 如果「任务专属」是伪命题，那么把任何程序搬到任何任务上应该都差不多；实测六个迁移里五个低于通用种子，两个跨域迁移掉到 0.02 与 0.09，这个方向性证据很难用超参解释掉。
4. **成本与统计披露得相对完整。** 每个配置的 dollar 与小时数、总共 15 次多种子运行、14 次超过最强基线、bootstrap 区间与配对检验、独立裁判复判（换成 DeepSeek-V4-Flash 后 0.403 对 0.321 等四组仍领先），这些在自演化类论文里属于披露得好的。

**局限：**

1. **ALFWorld-Seen 的败绩暴露了「任务」粒度的问题。** 同一环境两个划分，一个赢 0.02、一个输 0.12，而两个最优程序连「读时要不要调 LLM」都不同（Unseen 要，Seen 不要）。于是「每个任务一份 harness」里的「任务」到底是环境、划分还是评测集，作者没有界定；按划分算，这套方法近乎同义反复——为 A 优化的程序在 A 上更好。
2. **迁移实验的对照组太弱。** Figure 5 的「通用」是 Vector Search 种子，不是「用 MemEvolve 认真演化出来的通用 harness」。要证伪「通用次优」，对手应该是后者。
3. **显著性检验在关键列上换了对手。** ALFWorld-Unseen 上 M★ 0.881 与 GEPA 0.857 只差一个 episode，但 Table 15 的配对检验选的是 No Memory（$p=0.002$）。同一张表里 ALFWorld-Seen 又诚实地标了 $p=0.17$，说明作者知道该怎么做，只是这一列的选择偏向了自己。
4. **头条数字是五个种子里最好的那个。** Table 3 显示 LoCoMo 五种子均值 0.421±0.042（CV 10.0%），Table 1 报的 0.459 是 seed 0；PR-Finance 均值 0.561，头条 0.586。按均值报，LoCoMo 相对 Mem0 的优势从 +23% 缩到 +13%。论文没有隐瞒（Table 13 给了逐种子分数），但摘要与主表用的都是乐观值。
5. **消融只覆盖一个 benchmark、单次运行。** 「Schema + Logic + Instruction 必须联合演化」这个核心主张的证据只有 LoCoMo 一张表，没有方差，也没有在其他六个配置上复做。
6. **PRBench 用了自定义评分协议并剔除了 hard 子集。** 这让 PR-Legal 的 0.660 无法与 PRBench 官方榜单对照，也让「法律推理提升」这句话的适用范围变窄。

**待验证的疑问（我的推测，论文未回答）：**

一是 PR-Legal 的 89 处数据集字面量是否构成部分记忆化。可查的办法是：把这些字面量从最优程序中删掉（或在另一个法律数据集上测同一个程序），看 0.660 还剩多少。二是「读时 LLM 调用」在两个 ALFWorld 划分上一有一无，究竟是结构差异还是搜索噪声——五次种子在 ALFWorld 上没做，无法判断。三是如果把预算从 20 轮加到 60 轮，ALFWorld-Seen 会不会追上 GEPA+VS 的 0.820；如果是，那这一列的败绩是搜索预算问题而不是方法问题。

---

## 6️⃣ 局限与可扩展方向

- **假设「验证集能代表测试集」。** 可变的是验证集规模与抽样方式：把静态子集从 32–60 条加到全量、或换成主动选择的困难样本，看测试分与验证分的相关性（Spearman）是否上升。如果相关性本来就高，说明这套方法对验证集设计不敏感；如果低，那 0.459 这类数字就有很大的选择偏差。
- **假设「一套 harness 只服务一个任务」。** 可变的是程序复用方式：把 PR-Legal 与 PR-Finance 的最优程序做一次结构合并（共同槽位保留、域特定槽位分支），看合并版在两个域上是掉分还是接近各自 native。ALFWorld→PRBench 那个 0.58 的例外说明这件事有戏。
- **假设「结构比模型重要」。** 可变的是任务模型：论文自己做了 GPT-5-mini 与 DeepSeek-V3.2 两档，LoCoMo 上从 0.459 掉到 0.430 与 0.318，而 DeepSeek 下基线是 0.264。差距在缩小。如果再往更小的模型走（7B 级），结构化记忆的收益可能被模型读不懂结构化输出这一点吃掉。
- **假设「一次演化、永久可用」。** 可变的是数据漂移：把测试集换成六个月后同一域的对话/病例，看最优程序的分数衰减曲线。记忆程序里写死的字段和词表，最容易在分布漂移时变成负债。
- **成本门外还有一档没试。** 20 轮的上限是作者的预算选择；J.3 显示多数配置在第 1–2 轮就超过了 GEPA 的最终验证分，说明 20 轮对简单任务是浪费、对 ALFWorld-Seen 又可能不够。自适应停止（验证分连续 $k$ 轮不涨就停）是个直接可做的改进。

---

## 7️⃣ 最后总结

这篇论文做的事可以一句话讲完：把 agent 的记忆系统当成一段可搜索的代码，用编码 agent 加种群搜索，给每个任务搜一份。它的价值不在某个新模块，而在把「记忆该怎么设计」这个一直靠人拍脑袋的问题，变成了一个有适应度、有预算、有可读产物的搜索问题——搜出来的东西是 276 到 1184 行不等的 Python，你能读、能改、能审。

证据的强度不均匀。LoCoMo（+0.086，$p=0.001$）、PRBench-Finance（+30.5%）、跨任务迁移（5/6 劣于通用种子）、单次生成对照（0.297 vs 0.459）这四条我认为站得住；ALFWorld-Unseen 的「赢」只是一局之差、HealthBench-Emergency 是平局、ALFWorld-Seen 是明确的输，这三处不该被「七列全胜」的说法盖过去。

它真正的对手不是 Mem0 或 GEPA，而是「训练一个会重构记忆的策略」这条路线——<span class="mark-entity">MemHarness</span> 在 ALFWorld 上把重构能力练进了策略里。一个冻住模型改记忆，一个改模型不改记忆，两条路迟早要在同一个 ALFWorld 协议上对一次。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **记忆 harness = 一段可执行 Python**：Schema（存什么）、Logic（怎么读写）、Instruction（怎么提示）三件套一起进化，模型全程冻住。
> 2. **每个任务一份，靠种群搜索找**：softmax 按验证分选父代（$\tau=0.15$），编码 agent 读失败轨迹出补丁，20 轮后取验证分最高者；LoCoMo 0.459 对 Mem0 0.373，PRBench-Finance 0.586 对 GEPA 0.449。
> 3. **证据边界要自己划**：ALFWorld-Seen 输 0.12、HealthBench-Emergency 只差 0.006，头条数字是五种子里的最好值（均值 0.421），而「通用次优」只对 Vector Search 种子成立，没对演化出来的通用 harness 成立。
