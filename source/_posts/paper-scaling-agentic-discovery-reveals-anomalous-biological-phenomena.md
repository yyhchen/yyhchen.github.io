---
title: "Paper精读｜Scaling agentic discovery reveals anomalous biological phenomena"
date: '2026-12-18T14:02:15+08:00'
updated: '2026-12-18T14:16:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - Agent
  - AI for Science
  - 生物信息
categories: [智能体与Harness, Paper]
banner_img: /img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_f6d41065751cc2a5468121b345b3566bb8299a6ceeba05c961376a86c7549bbd.png
excerpt: "Anthropic 让成团队的 Claude agent 在约 53 万个基因组的 6,000 亿碱基、12.8 万个蛋白簇与 227 万个蛋白结构中做无预设特征的开放探索，产出约 230 万条 lead、270 条 conjecture，并湿实验验证了 4 条；无人工输入的 24 小时受控实验里，top-rated lead 的每 token 产出跨 6 个模型约 50 倍，100 个 agent 一天约等于单个 agent 两个月。"
math: true
---

# Paper精读｜Scaling agentic discovery reveals anomalous biological phenomena

> [!abstract] 一句话结论
> Anthropic 让成团队的 Claude agent 在约 53 万个基因组的 <span class="mark-number">6,000 亿碱基</span>、12.8 万个蛋白簇与 227 万个蛋白结构中做无预设特征的开放探索，产出约 <span class="mark-number">230 万条</span> lead、<span class="mark-number">270 条</span> conjecture，并湿实验验证了 <span class="mark-number">4 条</span>；无人工输入的 24 小时受控实验里，top-rated lead 的每 token 产出跨 6 个模型约 <span class="mark-number">50 倍</span>，<span class="mark-strong">100 个 agent 一天约等于单个 agent 两个月</span>。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Scaling agentic discovery reveals anomalous biological phenomena
> - **alphaXiv**：[https://www.alphaxiv.org/abs/2612.scaling-agentic-discovery-reveals-anomalous-biological-phenomena](https://www.alphaxiv.org/abs/2612.scaling-agentic-discovery-reveals-anomalous-biological-phenomena)（Anthropic 报告，无 arXiv 编号）
> - **原文 PDF**：[https://www.anthropic.com/document/scaling-agentic-discovery-reveals-anomalous-biological-phenomena](https://www.anthropic.com/document/scaling-agentic-discovery-reveals-anomalous-biological-phenomena)
> - **作者**：Peter H. Yoon\*, Jonah Kallenbach\*, Tianyi Peng\*, Raul S. Molina\*, Chew Chai, Anqi Chen, Alex Lorenz, Januka S. Athukoralage, Peter Yin, Jacob A. Blum, Benjamin R. Doughty, Ethan B. Richman, Eli L. Moss, Morgan L. Maeder, Jonathan Hsu, Katherine Grue, Ammar Rizvi, Eric Kauderer-Abrams†, Matthew G. Durrant†, Nicholas T. Perry†（\* 同等贡献，† 通讯）
> - **机构**：Anthropic, San Francisco, CA, USA
> - **日期**：2026-12-17
> - **阅读范围**：正文（Introduction / Results / Discussion）+ Materials and Methods + 主图 1–5 的图体与图注 + Supplementary Figures 1–10 图注 + Supplementary Note 1（VIA-align）；未逐图读取 Supplementary Figures 的图体

---

## 1️⃣ 论文想解决什么问题

公共生物数据（genomes、transcriptomes、proteomes、predicted structures）的增长速度已经超过了能解读它们的专家判断。常规生物信息学 pipeline 确实能规模搜索，但它们只检测事先选定的特征，输出又大到专家无法逐条看完：<span class="mark-strong">缺的不是搜索，而是对"哪些现象值得追"的判断</span>。

数学与软件领域的 agent 进展快，是因为结果可验证、反馈立刻；生物学大多数问题只能用实验回答，慢且贵，通常只测得起少数假设，因此"选择测哪个"本身就是研究能力的核心。论文的起点是一个前作观察：作者曾让 <span class="mark-entity">Claude</span> agent 通过 partner proteins 找新的 reverse transcriptase 系统，其中一个 agent 越过原始请求，报告了一个与不寻常非编码 repeat array 共定位的 RT 系统。这让他们问：把大量数据给一大群 agent，并给它们充分自由，会发生什么？

贯穿全文的例子是**大肠杆菌的 `ebg` 操纵子**：它编码双组分 β-半乳糖苷酶（EbgA + EbgC），与降解乳糖的 LacZ 相关，却不能支持乳糖生长，天然底物 50 多年没有确定。它是"数据早已公开、却没人力去逐条推理"的典型——EbgA 的活性位点带负电、旁边有一个氨基酸转运蛋白、附近还有一个与胶原代谢相关的基因，这些线索分散在注释与文献里，需要有人拼成一个假设。后面会看到 agent 怎样从同一套数据里提出 Gal-Hyl，以及 TLC 怎样把它证实。

---

## 2️⃣ 核心洞察

![Figure 1: Agentic research campaigns from diverse data sources](/img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_f6d41065751cc2a5468121b345b3566bb8299a6ceeba05c961376a86c7549bbd.png)

*图注：Figure 1 —— (a) agent 研究 + 人类审阅的漏斗：search → record ≈2.3M leads → rank ≈331k → review ≈2,000 → select 270 conjectures → test 4 validated；(b) genome gazing（原始 DNA）；(c) FLSHclust（已加工数据）；(d) VIA-align 结构比对（agent 自建资源）。*

> [!important] 三条核心洞察
> 1. **开放式扫描（open-ended scanning）比 pipeline 更宽**：agent 不是执行一个特征检测器，而是读原始序列、写自己的程序、把零散观察记成 lead。三套 campaign 分别从 raw sequence、已发表分析和 agent 自建资源出发，<span class="mark-strong">raw 的 genome gazing 贡献了 230 万条 lead 的绝大多数</span>。
> 2. **规模沿两条轴展开：模型能力决定平均质量，团队规模决定速度**：Model 4 换 Model 7 后每十亿 token 的 top-rated 产出升约 10 倍；受控比较的 6 个模型之间跨约 <span class="mark-number">50 倍</span>；100 agents 24 小时的产出，单个 agent 要约两个月才追得上。
> 3. **筛选的最终裁判是湿实验，而验证速度落后于产出速度**：270 条 conjecture 只验了 4 条，其中 3 条来自比当前前沿弱得多的旧模型。作者据此判断：假设继续加速时，限制科学进展的会是验证的产能。

> [!ed-quote] 全文最硬的一句
> 论文没有把"agent 提出的假设更多"当作结论；它把结论放在"假设是否被实验证实"上——四条例子里，FRIDGE 在第一次实验就验证了机制，这一点比 230 万条 lead 的规模数字更值钱。

---

## 3️⃣ 方法解读

### 组件1：三套数据 campaign——把不同加工层级的生物数据摆到 agent 面前

**是什么。**

论文用三个 campaign 让 agent 在三种数据上自由探索。① genome gazing：从 533,564 个原核/真核/病毒 genome 与 contig 中抽 15.4 million 个至多 64 kb 的窗口（601 billion distinct bases），给模型看序列与其 ORF，<span class="mark-strong">不给工具、不给物种名</span>，要求它报告"anything that seems novel, unusual, interesting or previously undescribed"并给兴趣打分。② FLSHclust 复看：127,994 个 repeat-associated 蛋白簇，agent 读了约 100,000 个簇、在目标基因两侧至多 10 kb 内找未描述系统，并用 AlphaFold2 为 3,196 个未知功能家族预测结构。③ VIA-align 结构比对：2.27 million 个结构 all-by-all，2.6 trillion 对先经一个小神经网络筛出 19.5 billion 对（不到 1%），再按 DALI score 对齐，agent 扫 top 5 billion 对。

**为什么需要。**

三种起点分别是"原始序列 / 已有人工加工 / agent 自建资源"。只用公开分析会继承前人的筛选视角，只用序列则看不到结构层面的远缘同源。<span class="mark-entity">Model 7</span> 在这三条线上的表现，被拿来区分"agent 只是数据库检索器"和"agent 能在不同加工层级上工作"。

**怎么做。**

genome gazing 的流程是「窗口 → 模型读 DNA → 记录观察 → 带工具 agent 复核」。模型先对 280 million 条观察里的 top 1.5% 复核（每条约 4 小时，比对序列/结构/文献库），得到 4.2 million 条报告，3.8 million 条未被反驳或搁置的计为 lead；按措辞合并成 1.23 million 组；600 个抽样合并里模型判定 62% 正确，于是估计 <span class="mark-number">2.1 million 条 unique leads</span>。FLSHclust 与 VIA-align 分别得约 7,600 与 73,000 条 lead。

**代价。**

"无工具读 DNA"的能力门槛直接落在模型本体上（Fig. 2f 的 exon benchmark 就是在量这件事）；算力成本没有折算成金额，2.1 million 又依赖 62% 的合并正确率（600 个抽样）——两点都限制了"规模"叙述的精度。

### 组件2：lead 台账、五级 rubric 与 conjecture 收束

**是什么。**

每条观察写成一条 lead，由 agent 标注 impact 与 evidence，投到内部论坛；再经人类筛选为 conjecture。五点 rubric 从 1（minor detail）到 5（broad impact across biology）；<span class="mark-strong">4–5 分定义为 top-rated</span>。

**为什么需要。**

没有统一标尺，"更强的模型找得更多/更好"就无从量化。rubric 把"价值"压成可比较的序数，后面所有 scaling 曲线的纵轴都建立在它上面。

**怎么做。**

每条 lead 由 Model 7（medium reasoning effort）评 2–3 次，盲于记录它的模型，用约 50 条科学家评估过的示例 lead 做锚；规则是"取该观察能支持的最宽主张，假定为真，分别给 significance to biology 与 usefulness as a tool 打分，取较高者"。随后 17 位科学家审约 690 条高分 lead，缩窄主张以匹配证据，再按 impact、odds、novelty、quality 联合排序，人工选出 270 条。

**代价。**

主评分者是 Model 7，它本身就是被评估的最强模型之一。论文做了换 grader 重评的检查（Supplementary Fig. 7h–i），但主文数字仍全来自 Model 7 的评分。

### 组件3：VIA-align——agent 自己写出的结构搜索工具

**是什么。**

一个由 Claude agent 写成的蛋白结构比对/搜索程序，目标是在 AlphaFold Database 的规模上做 DALI 式比较。

**为什么需要。**

TM-align 这类整链叠合工具在长链里会丢掉嵌入的结构域；DALI 能按结构域切开比较，却慢到无法做 227 万结构的 all-by-all；Foldseek 把结构编成字母串以规模化，但找到的远缘对更少（Supplementary Fig. 3b–c）。规模、灵敏度两头都缺，所以需要第三条路。

**怎么做。**

三步。① 小神经网络把每个残基描述为氨基酸 + 局部骨架，序列顺序相近的链进入候选对；② 每对单独对齐，不比较氨基酸，两条链各切成紧凑片段，用最佳匹配片段打分，让共享结构域按自己的尺寸被判分；③ 从其它结构给的起点精修：若 A 与 B、B 与 C 对齐，经 B 的路径会给 A–C 提出对齐，这些路径也用来在搜索中补候选对。只给两条链时只用第 2 步；作为搜索时还利用集合内其它结构，因此 rank 与 alignment 依赖被搜的集合。

**代价。**

Pairwise 模式下找到的 shared domain 与 DaliLite 相近、compute 少几百倍；但在 248 对开发期没见过的 hard pairs 上只领先 2.3 分（95% 区间 −4.4 到 10.4）。搜索模式的分数在已知蛋白家族上拟合过，held-out 上未必同样领先。

### 组件4：无人工输入的受控规模实验

**是什么。**

6 个模型（Opus 5、Mythos 5.1、Opus 5.5、Mythos 5.2、Model 4、Model 7）× 3 套数据 × team size 1/10/30/100 × 24 小时；每个 cell 跑 10 个单 agent 与 3 队 10/30/100 agents。

**为什么需要。**

真实 campaign 有人类专家参与，model、data、agent 数都不同，无法分清收益来源。受控实验拿掉人类、固定时间与数据，只留"模型能力"和"团队规模"两条轴。

**怎么做。**

agent 离线工作，可用标准生物信息学程序、结构预测与 490 万篇 PMC 文章；每队有 coordinator，共享消息、lead 与代码；团队自行演化出 tool builder、peer reviewer、red team、auditor 等角色。所有 lead 由 Model 7 统一评分：改写为中性表述、跨 run 去重，双盲评分者检查所有 4 分以上及部分抽样，再按同一 rubric 评分。统计上按 run 平均后对 dataset 求和，并用 54–124 小时的长跑外推小团队追平 100 agents 的时间（三种增长率，给区间）。

**代价。**

仍依赖 Model 7 作为唯一评分者；"能力"用 <span class="mark-entity">AECI</span> 综合指数横轴，六个模型跨越的区间不宽（Fig. 4g），指数拟合更像相关而不是因果。

### 组件5：rederivation 测试——把数据给模型，看它能否独立重现结论

**是什么。**

对 270 条 conjecture 各造一个测试，只给底层 loci（通常含预测结构、测序读段或表达数据），删去物种名、accession 和除 Pfam hit 之外的功能注释；7 个模型（含 Opus 4.6）离线、最高 reasoning effort、20 次尝试/测试、每次至多 15 小时与 1 million output tokens，限定用 Pfam、Swiss-Prot 及 HMMER/BLAST+/Foldseek。每份报告由 Claude Mythos 5 按 5–10 条 claim 的 rubric 打分，算 claims recovered 的份额。

**为什么需要。**

它回答"这些 conjecture 是否只可能由人类给出"以及"模型是不是记住了答案"。对照包括：不给数据只给 prompt（结果只说出 1 条 conjecture 的主 claim）、减证级别、recall 测试，以及 12 个已知系统的 look-alike 特异性对照。

**怎么做。**

主结果按"attempt 中说出 central claim"与"≥90% claim 的 conjecture 占比"两个口径报告。20 次尝试取平均，使 claim 数不同的 conjecture 可比。

**代价。**

AI judge 仍是 Claude 模型；特异性对照只有 12 条；Ebg 与 FRIDGE 在 Model 7 训练 cutoff 之前出现过，作者用 recall 测试称模型没有召回这些结论。

### 组件6：四条 conjecture 的湿实验验证

**是什么。**

取四条"早期、来自三个 campaign"的例子做实验。① `ebg` 操纵子水解 galactosyl-hydroxylysine：纯化 EbgA（有/无 EbgC）与 Gal-Hyl 孵育，TLC 分离，与 galactose、hydroxylysine 标准品共迁移；催化突变 E512Q 作对照。② <span class="mark-entity">FRIDGE</span>（five-ribonucleotide-instructed dual-guide endonucleases）：repeat 内两个可变 5-base 片段作为 guide，叠合 2 nt 指定 8 bp 靶点；26 个 ortholog 在 cell-free 体系中表达（2 个无法 assay，24 个计分），4 个切双链、非靶 DNA 不切，RuvC 突变失活。③ 珊瑚限制酶同源物：50 种石珊瑚中找到保留催化残基、缺 motif-reading 残基与 partner methylase 的 Eco29kI 同源物，12 个蛋白测试，3 个降解噬菌体 DNA，催化突变体不降解。④ 动物 intein：Polinton 转座的 DNA 聚合酶中，至少 10 个动物门、每基因组可超 100 个；5 个插入 SNAP–GFP 报告后全部剪接，Asn→Ala 突变体不剪接。

**为什么需要。**

作者的原话是假设的价值取决于 novelty、impact 与"它有多大概率是真的"，前两项计算系统可以给，第三项只能靠因果实验。他们还说 agents 的预测精确到"第一次实验就验证了 FRIDGE 的机制"。

**代价。**

验证仍停在 cell-free/体外层级：珊瑚核酸酶未纯化、未定量；4/270 的验证比例不能估计 conjecture 的整体可信率（作者原话：需要更大规模测试才能知道 conjecture 多常成立）。

### 组件之间怎么连

一个样本（一段基因组窗口）从进入到成为 conjecture 的路径：抽窗 → 模型无工具读 DNA、提出观察（lead）→ 带工具 agent 在序列/结构/文献库比对，给出 known / new variant / new family / categorically new 的 novelty 分类 → 进入 lead 台账并评分 → 汇总到 forum，由 agent 与科学家筛选 → 进入 conjecture 后写数据包、做实验或等外部验证。三条 campaign 的 lead 汇入同一台账；VIA-align 既是第三条 campaign 的工具，也被用来给 coral nuclease 与 Eco29kI 做结构对齐。

### 三个把数字串起来的算式

报告里没有定理，但有三处数字是估计量——写出式子，才知道它们各自靠什么假设站着。

**（1）unique leads 的合并折扣。** 措辞合并把 3.8 million 条经过复核的 lead 压成 1.23 million 组；从 600 个抽样合并里模型判定 62% 是正确的。把组数除以这个准确率，就把「组」还原成独立 lead 的条数：

$$
\hat{N}_{\text{unique}} = \frac{1.23 \times 10^{6}}{0.62} \approx 1.98 \times 10^{6}
$$

> 人话：合并这一步会错合，0.62 就是「每 1 个正确合并背后还夹着 0.61 个错合」的折扣；按文中这两个数算出来是 1.98 million，原文写 2.1 million，差约 6%，应是取整与抽样波动。

**（2）每十亿 token 的 top-rated 产出。** 设第 $c$ 个模型在统计窗口内的 top-rated lead 是 $T_c$、带日期记录的 output tokens 是 $A_c$。论文把 30-agent 队的产出换成每十亿 token 的口径，再对 AECI 能力指数做指数拟合：

$$
y_c = \frac{T_c}{A_c / 10^{9}}, \qquad y_c \approx a\, e^{b \cdot \mathrm{AECI}_c}
$$

> 人话：分母把「产了多少」换成「每个 token 有多值钱」；在能力指数上取对数近似是一条直线，六个模型的这条直线跨了约 50 倍。

**（3）rederivation 的 claim 回收率。** 第 $j$ 条 conjecture 的 rubric 有 $K_j$ 条 claim，某模型第 $i$ 次 attempt 说出了其中 $k_{ij}$ 条：

$$
r_{ij} = \frac{k_{ij}}{K_j}, \qquad R_j = \frac{1}{20}\sum_{i=1}^{20} r_{ij}
$$

> 人话：先按每条 conjecture 自己的 claim 清单算回收份额，再对 20 次 attempt 取平均——claim 数量不同的 conjecture 才能放进同一张热图比较。

---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型**：campaign 主要用两个内部 Claude 模型，Model 4（第 1–7 周）与 Model 7（第 8 周起，11 周时结束）；genome gazing 还用了 Mythos 5.2 早期版本与两个其他内部模型。受控实验比较 Opus 5、Mythos 5.1、Opus 5.5、Mythos 5.2、Model 4、Model 7 六个模型。
- **数据**：15.4 million 个至多 64 kb 窗口（601 billion bases，533,564 个 genomes/contigs）；FLSHclust 127,994 个蛋白簇；VIA-align 227 万个结构（2.6 trillion 对）。受控实验三套数据：199,214 个原核 genome + 病毒/真核；FLSHclust；VIA-align/前代程序的 structural matches。
- **指标**：五点 rubric 的跨模型评分（4–5 为 top-rated）；每十亿 token 的 top-rated 产出；rederivation 的 claim 回收份额；四条湿实验的生化读出（TLC、凝胶、splicing 报告）；三个 benchmark 的 exon junction、system named、search sensitivity。
- **重复与预算**：受控实验每 model×dataset 有 10 个单 agent + 3 队 10/30/100 agents、24 h；rederivation 每 model 每 test 20 attempts、至多 15 h / 1M output tokens；N 值见结果表。**token 成本、金额、算力总量未报告。**

### 核心结果

**漏斗（Fig. 1a，正文 p2-3）**

| **阶段** | **数量** | **保留率** |
|---|---|---|
| unique leads | ~2.3 million | — |
| promising leads | ~331,000 | 14.4% |
| 发到 forum | ~60,000 | 18.1% of promising |
| 人参与 | ~2,000 | 3.3% |
| conjectures | 270 | 13.5% |
| 实验验证 | 4 | 1.5% |

**模型能力与团队规模（Fig. 2、Fig. 4）**

| **观察** | **数值** | **条件** | **原文位置** |
|---|---|---|---|
| Model 4→Model 7：top-rated leads / billion tokens | 约 10× | 全模型合计、周产量，只含有日期 token 的 session | Fig. 2e |
| 6 个模型间 top-rated leads / billion tokens | 约 50× | 30-agent teams，按 AECI 指数拟合 | Fig. 4g |
| 评分 ≥3 的概率 | 2× | Model 7 期 vs Model 4 期 | Fig. 2d |
| 100 agents 24 h ≈ 单 agent | 约 2 个月 | Model 7，54–124 h 外推 | Fig. 4h |
| 30 / 10 agents 24 h ≈ 单 agent | 6 天 / 2 周 | 同上 | Fig. 4h |
| 75% 的 270 条 conjecture 首现 | Model 7 期（4 周）vs Model 4 期（7 周） | 按首次记录日期 | Fig. 2i |

![Figure 2: Discovery accelerated as a more capable model came into use](/img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_561043c1a4457d4bc3c28f4f00d802b41ce65ded9a8fe1fe88a34e96673a9a54.png)

*图注：Figure 2 —— (a–b) lead 记录流程与五点 rubric；(c) 累计 lead 数；(d) 两模型期的评分分布；(e) 每十亿 token 的 top-rated leads；(f–g) exon junction 与 genetic system classification 两个读 DNA benchmark；(h) 结构搜索工具 benchmark；(i) 按首次记录周累计的 conjecture（黄色已验证、深红待测）。*

![Figure 4: Top-rated leads and rederivation scale with model capability](/img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_6c86c246af54dcc838c2df6af86fb3ff49d88a12bd6ec475242533d8582e9183.png)

*图注：Figure 4 —— (a) 无人工输入的 24 小时受控 campaign；(b–c) 30-agent 队的全部与 top-rated lead；(d–f) 按三套数据的分项；(g) 每十亿 token 的 top-rated lead 与 AECI 能力指数（指数拟合）；(h) 小团队追平 100 agents 所需时间；(i–k) rederivation 流程与各 conjecture 的 claim 回收率。*

**rederivation（Fig. 4j–k）**

| **模型** | **说出 central claim 的 attempt 比例** | **≥90% claim 的 conjecture 占比** |
|---|---|---|
| **Model 7** | **99.7%** | **89%** |
| Model 4 | 97% | 79% |
| Mythos 5.2 | 91% | 53% |
| Model 7（不给数据） | 仅 1 条 conjecture | — |

**四条湿实验验证**

| **例子** | **计算线索** | **实验** | **结果** | **出处** |
|---|---|---|---|---|
| E. coli ebg 底物 | 负电活性位点 + 邻近氨基酸转运蛋白 + 邻近胶原代谢基因 → 提出 Gal-Hyl | 纯化 EbgA±EbgC + Gal-Hyl，TLC | EbgA+EbgC 释放 galactose 与 hydroxylysine 明显快于 LacZ；EbgA 单独、E512Q 与 LacZ 相近 | Fig. 3a-b |
| FRIDGE | RuvC 与 TasR/IS110 同源；两个 5-base 可变段 → 叠合 2 nt 的 8 bp 靶点 | 26 个 ortholog cell-free（24 个计分） | 4 个双链切割、靶点特异，RuvC 突变失活 | Fig. 3c-e |
| 珊瑚限制酶同源物 | PF09517 注释，50 种珊瑚；保留催化残基、缺 motif-reading 与 methylase | 12 个蛋白，噬菌体 DNA | 3 个（W04/W08/W09）降解 DNA，催化突变不降解 | Fig. 3f-h |
| 动物 intein | 1,254 个动物基因组找 intein domain，追到 Polinton 聚合酶 | 5 个 intein 的 SNAP–GFP 报告 | 5/5 剪接，Asn→Ala 突变体不剪接 | Fig. 3i-k |

![Figure 3: Experimental support for agentic conjectures](/img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_064ef475bcc6fa09ee92c78820ecaaa94ef4f76fbfd51330e488786633bb4629.png)

*图注：Figure 3 —— (a–b) ebg 位点与 Gal-Hyl 的 TLC 验证；(c–e) FRIDGE 的基因座、guide 配对与 24 个 ortholog 的切割筛选；(f–h) 珊瑚限制酶同源物与噬菌体 DNA 降解；(i–k) 古菌与动物聚合酶中的 intein 及 SNAP–GFP 剪接报告。*

**benchmark 一小段。** 在 236 个 32 kb 窗口、35 个 post-cutoff 真核基因组上，5 个模型读 DNA 与 AUGUSTUS、Evo 2 finder、Helixer、miniprot 比 exon junction，两个模型都找到几乎全部 junction（Fig. 2f）。genetic system classification 用 101 个 loci（76 篇 bioRxiv）与 6 个 specialist tools 的 pooled 系统比；tool-building 用 3×10 agents/模型造结构搜索程序，Model 7 的 pipeline 更敏感且<span class="mark-number">快 2–6 倍</span>（Fig. 2h）。

**六个待验证的 conjecture（Fig. 5）。** 论文说还有数百条可供社区追，这里的六条是代表：候选**第 23 个氨基酸 homocysteate**（GAA 密码子，165.010 Da vs Glu 129.043 Da；>100 个 GAA 位置带该质量；若无误将是 2002 年以来首个新的遗传编码氨基酸，也是首个在 sense codon 上全局替代标准氨基酸的例子）；**由 guide RNA 拼出的 mRNA**（10D 线粒体 cox1 无基因，≥2,400 个 guide genes、>500 codons，3′→5′ stepwise）；**短于一个密码子的外显子**（1 nt 与 2 nt 外显子交替，三个纤毛虫约 700 个基因）；**鲨鱼新嗅觉受体家族**（GPR139-like，猫鲨图中 3,704 个完整基因，鼻组织表达高于其它四家族 24–42 倍）；**Wolbachia 候选 base editor**（带 repeat gene 的物种 80% 有 C→T，没有的 8%；repeat–碱基对应码 58–70% vs 控制 31%，TAL 参照 72%）；**霉菌中的病毒样环状 DNA 群 ring swarms**（235/1,101 Mucorales 株；19 个 giant virus 核心基因有 15 个但无 capsid）。

![Figure 5: Six conjectures that await experimental tests](/img/scaling-agentic-discovery-reveals-anomalous-biological-phenomena/img_85ba609bdb83c95018929e2fd330a32997082afa44de76bbf40a164fb731abce.png)

*图注：Figure 5 —— (a) 土壤 Solirubrobacterales 的 long tRNA / 合成酶 / 候选 Hca 与 GAA 位点质谱；(b) 10D 线粒体 cox1 的 guide-built mRNA；(c) 纤毛虫 1–2 nt 外显子阵列；(d) 鲨鱼 GPR139-like 受体家族与其鼻腔表达；(e) Wolbachia repeat 蛋白与 C→T 的关联及推断的识别码；(f) 霉菌 ring swarms 的环与基因大小分布。*

### 消融与公平性

- **时期比较（Model 4 vs Model 7）不是干净对照**：作者自己写明两段 "also differed in data, prompts, and number of agents"。10× 这个数字只在 token 归一化后有说服力，而该统计只覆盖有日期 token 的 session（57% 的 top-rated leads，不含 genome gazing）。
- **受控实验把变量压到模型与团队规模**：同一数据、同一 24 h、相同 team size、全部最高 reasoning effort、统一由 Model 7 评分；团队规模实验有 10 个单 agent 与 3 队/规模/数据的重复。这是全文最接近消融的设计，但它回答的是"scaling"而不是"哪个模块贡献"。
- **评分公平性**：主评分是 Model 7；作者另做了换评分者重评（Supplementary Fig. 7h–i）与 1,201 条重评，报告 Model 7 对 Mythos 5.2 的优势在不同 grader 下方向一致。可是"top-rated"这个因变量本身由模型家族内部的 rubric 定义。
- **反事实对照**：rederivation 的"不给数据"是全文唯一直接的"拿掉数据会怎样"对照（只说出 1 条 conjecture 的主 claim）；没有组件消融。
- **基线**：没有与人类专家或传统 pipeline 在同一 lead 任务上 head-to-head，只在 exon、system classification、tool building 三个自建 benchmark 上比较（AUGUSTUS、Helixer、miniprot、Evo 2 finder、specialist tools pooled）。

### 训练细节

本报告没有训练新模型；模型是内部 Claude 版本（Model 4 / Model 7 / Mythos 5.2 / Opus 5.5 等）。只能从文中确认推理设置：genome gazing 用 extra-high reasoning effort；rubric 评分用 medium；受控 campaign 与 rederivation 用最高 effort。agent 在 sandbox 里写代码，可用标准生信程序、结构预测、公共数据库和 4.9 million PMC 文章；genome gazing 的读 DNA 阶段没有工具。复现所需公开物料：conjectures 网站（conjectures.claude.com）、VIA-align（github.com/anthropics/via-align，Apache 2.0）、mgdb connector（conjectures.claude.com/methods/mgdb）；模型本身不可得，token/成本未给。

---

## 5️⃣ 学术评价

**优点：**

1. **四条 conjecture 的验证是闭环，不是 benchmark 分数**：ebg 的 50 年悬案、FRIDGE 第一次实验即验证、珊瑚限制酶、动物 intein 都给了可复核的生化学读出（TLC、凝胶、剪接报告），"agent 能提出可验证的新机制"从主张变成了样本。
2. **scaling 的受控实验给出两个可被推翻的定量关系**：6 个模型 × 4 档 team size × 24 h、同一数据；50× 与 100 agents≈2 个月都能被后续工作复测。
3. **漏斗数字完整，不确定性写在 Method 里**：2.3M/331k/60k/2k/270/4、62% merge 准确率、57% token 覆盖、时期混杂，以及"conjecture 多常成立未知"。
4. **输出对社区开放**：270 条 conjecture 带数据包，VIA-align 开源，mgdb 公开，另有数百条可追踪。

**局限：**

1. **评分者同源**：所有 top-rated 主结果由 Model 7 评出，而 Model 7 正是被褒奖的模型；grader-bias 检查只覆盖部分样本与其它 Claude 模型。<span class="mark-strong">top-rated 这个因变量本身是模型家族内部定义的</span>。
2. **时期比较混杂 data、prompts、agent 数**，token 归一化是事后补的；"10×"只能当方向性证据。
3. **270 条 conjecture 的真实率未知**：只测了 4 条、其中 3 条来自旧模型；"更强模型带来更多真发现"的外推缺大样本验证率。
4. **成本与可复现性缺口**：没有 token/金额/算力总量，没有人类专家或传统 pipeline 的同任务对照，模型不公开；"50×"是 per-token 效率，不是每美元效率。
5. **实验强度不均**：珊瑚核酸酶未纯化、未定量；intein 的 Solen 泳道亮度做过线性调整；metaproteome 分析排除了 "dozens discordant" 与 one contrary test。这些在方法里透明，但四条验证的稳健性不同。
6. **利益冲突**：所有作者为 Anthropic 雇员，FRIDGE 与 Ebg 有临时专利申请。

---

## 6️⃣ 局限与可扩展方向

- **验证率**：假设 → 把 270 条 conjecture 做系统抽样（而非 4 条精选）送湿实验 → 指标是按 rubric evidence 强度分层的真实率 → 若低证据层真实率接近随机，说明 rubric 没有分辨力；若 4/4 的成功率无法外推，规模叙事要打折扣。
- **评分独立性**：假设 → 用非 Claude 家族 grader 或人类盲审重评 top-rated 集合 → 指标是排序的 Spearman 相关与 50× 斜率的保留度 → 若斜率消失，scaling 结论变成 rubric 的产物。
- **成本**：假设 → 记录每次 campaign 的 token、GPU 小时与电费 → 指标是每条 top-rated lead 的美元成本与每次实验验证的美元成本 → 若低于人类专家的边际成本，才谈得上 scale。
- **团队规模上限**：假设 → team size 扩到 300/1,000、跑 1 周而非 24 h → 指标是 top-rated lead 的边际产出与重复率 → 若边际产出饱和，Fig. 4h 的外推不成立。
- **从 cell-free 到 in vivo**：假设 → 把 FRIDGE 或 coral nuclease 放进活细胞 → 指标是细胞内切割效率与存活 → 若体外活性不转化为体内表型，验证的"新机制"层级要降级。

---

## 7️⃣ 最后总结

这篇报告的价值不在"agent 又发了论文"，而在它把一条完整的发现流水线——原始数据 → 自由探索 → lead 台账 → 人工收束 → 湿实验——在同一篇报告里跑了一遍，给出四个实验验证和两个可复算的 scaling 关系（50×、100 agents≈2 个月）。它的证据边界同样清楚：270 条 conjecture 只验了 4 条且 3 条来自旧模型，所有 top-rated 由同一个模型家族评分，时期比较混杂数据/prompt/agent 数，成本完全不透明。最值得记住的是 ebg 这个例子：50 年的底物问题不是被更强的工具算出来的，而是被一个把基因组邻域里的电荷、转运蛋白和胶原代谢拼在一起的假设推出来的。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 三套 campaign（genome gazing / FLSHclust / VIA-align）把 6,000 亿碱基与 227 万结构变成约 230 万条 lead、270 条 conjecture、4 条湿实验验证。
> 2. 无人工输入的 24 小时受控实验里，top-rated lead 的每 token 产出随模型能力跨 6 个模型约 50 倍，100 agents 一天≈单 agent 两个月。
> 3. 最大的不确定性是验证率与评分者独立性：4/270、Model 7 自评、时期混杂与不透明成本，把 scaling 叙事停在方向性证据上。
