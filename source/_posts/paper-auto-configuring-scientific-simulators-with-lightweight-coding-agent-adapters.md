---
title: 'Paper精读｜Auto-Configuring Scientific Simulators with Lightweight Coding-Agent Adapters'
date: '2026-12-06T14:22:18+08:00'
updated: '2026-12-06T14:22:18+08:00'
tags:
- Paper精读
- Agent
- Harness
categories:
- 智能体与Harness
- Paper
excerpt: 把科学模拟器的配置工程当成一次接口适配而不是造一个新 agent：模型和 Claude Code 的循环一行不改，只在 context / tools / termination 三个接口上外挂检索（R）、可调用校验（X）、终止门（S）、程序性记忆（M）四件东西。GEOS 难题集上 TreeSim 从 0.720 抬到 0.789，跨运行标准差压到原来的 1/16 以下，靠的是把"空 deck / 不可解析 deck"这类归零失败堵住，而不是把均值整体推高；代价是 TreeSim 只量结构相似度，0.8 分的 deck 不保证能跑。
paper_reading: true
banner_img: /img/auto-configuring-scientific-simulators-with-lightweight-coding-agent-adapters/img_33910d0d258cb853b55b40487a4354f639bc91b31bbc3ffdbc6cbe4ac7761a83.png
banner_img_height: 30
math: true
---
# Paper精读｜Auto-Configuring Scientific Simulators with Lightweight Coding-Agent Adapters

> [!abstract] 一句话结论
> 把科学模拟器的配置工程当成一次**接口适配**而不是造一个新 agent：模型和 Claude Code 的循环一行不改，只在 context / tools / termination 三个接口上外挂检索（R）、可调用校验（X）、终止门（S）、程序性记忆（M）四件东西。GEOS 难题集上 TreeSim 从 <span class="mark-number">0.720</span> 抬到 <span class="mark-number">0.789</span>，跨运行标准差压到原来的 <span class="mark-number">1/16</span> 以下，靠的是把"空 deck / 不可解析 deck"这类归零失败堵住，而不是把均值整体推高；代价是 TreeSim 只量结构相似度，<span class="mark-strong">0.8 分的 deck 不保证能跑</span>。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Auto-Configuring Scientific Simulators with Lightweight Coding-Agent Adapters
> - **arXiv**：[https://arxiv.org/abs/2606.09774](https://arxiv.org/abs/2606.09774)（v2，2026-06-25；初版 2026-06-08）
> - **作者**：Matthew Ho, Brian Liu, Jixuan Chen, Audrey Wang, Lianhui Qin
> - **机构**：University of California, San Diego
> - **日期**：2026-06-08
> - **阅读范围**：正文 §1–§8 + 附录 A–N（附录 K 的完整 deck 只抽读结构，附录 M 的 cheatsheet 只读节选）；References 按正文引用核对谱系，未逐条读

---

## 1️⃣ 论文想解决什么问题

一个做 CO₂ 封存的研究者手里有一句话的需求——"模拟 CO₂ 注入下部咸水层、经可渗透井筒向上部层泄漏"——但 <span class="mark-entity">GEOS</span> 要的是一份 XML deck：mesh、geometry、execution schedule、physics modules、material models、computational regions、numerical methods、field specifications、functions、outputs 十个 canonical section 全要对上，跨文件还要靠 `<Included>` 串起来。论文把这道翻译题当成一个独立的、值得单独攻的瓶颈，理由有三条：它重要（省下的时间直接变成科学迭代次数）、它有界（不要求 agent 发明新物理，只要求它按规范操作已有工具）、它可验证（产物能被解析、能对参考 deck 打分、最终能跑）。

把这道题具体化，用 <span class="mark-entity">buckleyLeverettProblem</span> 贯穿：一维 CO₂/盐水两相驱替，需要两个文件——`buckleyLeverett_base.xml` 声明物理、材料、边界条件（172 行），`buckleyLeverett_benchmark.xml` 引用前者再补 mesh、geometry、事件时间表（61 行），从头到尾约 <span class="mark-number">40 个参数值</span>。这在 GEOS 任务里已经是最简单的一端（论文自己称其为 easy end of the bench），仍然消耗了两位地球科学博士各一小时：两位专家都只写完了第一个文件，第二个文件一个字没动。

难在四处，作者拆得很干净。第一处是词表：GEOS 里有 `DruckerPrager`、`ExtendedDruckerPrager`、`DruckerPragerHardening`、`ViscoDruckerPrager` 这种近义组件名，选错一个整个本构行为就变了。第二处是文档漂移：官方文档和示例可能停留在旧接口版本。第三处是跨 section 约束：一个 block 里声明的 `name` 必须在另一个 section 被引用，改一处要顺着引用链改。第四处是 brief 欠定：任务说明通常不写求解器容差、渗透率这类"专家会按惯例填"的值。Figure 1 把规模摆出来了——GEOS 文档 646+ 页、169K 词，XSD schema 8k 行、263 种元素、732 个属性。

![Figure 1：GEOS 配置工作的四段流程与人机成本](/img/auto-configuring-scientific-simulators-with-lightweight-coding-agent-adapters/img_33910d0d258cb853b55b40487a4354f639bc91b31bbc3ffdbc6cbe4ac7761a83.png)

*图注：从左到右是 Gather Spec → Consult Docs → Write Config → Run & Refine。第二格标出文档体量（646+ 页、169K 词），第三格标出 schema 体量（8k 行、263 元素、732 属性），第一格标出每个任务约 40 个参数值。这张图的作用是让"配置"这件事的工程量可见——它不是几行参数，而是一份需要跨文件对齐的程序。*

现有解法是给每个模拟器写一个专用 agent：Foam-Agent、MetaOpenFOAM、ChemCrow、Coscientist 这一路，各自重写 planning、tool calling、retry、termination。作者反对的正是这个默认动作，理由不是"太贵"，而是<span class="mark-strong">会丢掉 harness 已经校准好的工具使用与自我纠错行为</span>：现代 coding agent 的工具使用与自我纠错行为是在特定 harness 里被训练和校准出来的，另起一套 loop 等于把这些行为丢掉重学。反过来，一个 coding agent 已经会翻仓库、读文件、改代码、跑命令、看报错、再改——它缺的只有一件：目标模拟器的**可执行契约**（词表、结构规则、校验手段、什么算完成）。于是论文把问题重述成：怎样在不碰 loop 的前提下，把这套契约喂进去。

这个重述带来一个可检验的预测：如果缺的真是契约而不是能力，那么在同一个 harness 上，把契约补上就该有效；把模型直接扔给模型自己写（无 harness）就该崩。附录 H 给了这个对照——minimax-m2.7 一次性直出 XML 的 TreeSim 是 <span class="mark-number">0.333</span>，同一个模型套上 Claude Code 的裸 harness 是 <span class="mark-number">0.821</span>，harness 本身贡献 +0.488。契约缺失的部分，才是 <span class="mark-entity">SIGA</span> 要补的那一段。

---

## 2️⃣ 核心洞察

> [!important] 四条核心洞察
> 1. **缺的是接口契约，不是推理能力**——所以修的地方是接口，不是 prompt 或权重。
> 2. **只改三个位置**（context / tools / termination），模型与 loop 冻结，适配器才能小到可移植、可自进化。
> 3. **增益集中在尾部**：val 已近天花板，难题集上抬均值靠的是消灭归零运行的失败，不是普遍变好。
> 4. **主导组件随接口的绑定约束换人**：完整性是瓶颈时是 S，取值正确性是瓶颈时是 M 和 R。

第一条洞察的落点是把"agent 不行"这个笼统判断拆成可定位的失败。作者没有说模型不够聪明，而是指出 coding agent 在模拟器上的失败有明确形状：选错近义 token（词表问题）、写完一个文件就收工（完成度问题）、写了但 schema 不合法（校验问题）、同一个惯例每道题重新发现一遍（记忆问题）。四类失败对应四个组件，这是一一映射，不是"多加几个模块总没坏处"。

第二条是关于**改哪里**的取舍。把 harness 写成三元组 $H_0 = (c_0, \mathcal{T}_0, \mathrm{stop}_0)$，SIGA 只动这三格：初始上下文拼一段记忆、工具集并上检索与校验、终止谓词换成一个会拒绝的钩子。这个选择带来两个后果，作者都明说了：portability（换模拟器只需重写面向模拟器的那层契约，不动 agent 代码）和 optimization surface（一个小适配器才是可搜索的对象；一整套 loop 里可被过度规定的自由度太多）。

第三条最容易被标题盖过去。验证集上八个格子的分数挤在 <span class="mark-number">0.857–0.921</span>，最好的格 X+M 只比裸 harness 高 0.011，在 run 间波动之内；难题集上裸 harness 是 0.720 且标准差 0.081，而几个带适配器的格是 0.768–0.789、标准差 0.002–0.012。**均值涨了 7 个点，方差掉了一个数量级**——这两件事其实是同一件事：某几次运行交出了空文件或解析不了的 deck，拿 0 分，一次 0 分就足以把一个格的标准差抬起来、把均值拉下去。适配器的第一功能是让这种运行不发生。

第四条是全文最有迁移价值的部分，也是我认为这篇论文真正的贡献所在。GEOS 与 OpenFOAM 的失败模式是"结构性不完整"，所以强制终止前校验（S）是主导项：GEOS 上它把 σ 从 0.081 压到 0.002，OpenFOAM 上 S 的主效应是 <span class="mark-number">+0.168</span>，其余三项都在 ±0.007 内。到 LAMMPS 情况反了：两个 backbone 的结构分都在 <span class="mark-number">0.976</span> 以上，agent 从不漏命令，错的是值——单位约定、ensemble 参数、命令顺序。这时候 S 几乎不起作用，M（+2.13）和 R（+1.55）扛起全部增益。同一条配方，换个接口，主角换人。作者由此给出一条可操作的判断规则：先看接口的绑定约束是"缺块"还是"错值"，再决定装门还是装知识。

还有一条我认为应该单列、作者放在附录里的经验：**新工具不会因为被挂上就被调用**。早期版本把 cheatsheet 内容做成一个 `memory_lookup` MCP 工具，embedding top-$k$ 检索，工具验证可用，但在所有启用它的测试集运行里 agent 调用次数是 <span class="mark-number">0</span>。同样的内容改走 `--append-system-prompt` 常驻注入，才开始有增益。这条负结果比很多正结果更有用：它说明"记忆"这个模块的成败取决于**通道**（常驻 vs 按需），而不是内容。

---

## 3️⃣ 方法解读

![Figure 2：SIGA 的四个组件与三个接口](/img/auto-configuring-scientific-simulators-with-lightweight-coding-agent-adapters/img_7f60b849274e095fc99550f63be32d20352bf0dabe6f45231ebc40ddaa26b82e.png)

*图注：左侧 Inputs（spec、GEOS docs、XSD schema、examples、mesh files）进入中间冻结的 base coding agent（Plan → Gather Context → Draft Config，带 valid? 判定与回修回路）；下方灰区是四个适配模块（M mem、X validate xml tool、R semantic retrieval、S stop-hook gate），用彩色虚线各自挂到工作流的一处；右下 Self-evolution 由 Meta agent 读输出轨迹改 adapter 内容；右上 Outputs 是 valid deck 与模拟产物。*

### 组件 R：语义检索

* **是什么**：三个 MCP 检索工具——`search_navigator` 查 GEOS 文档页、`search_schema` 查 XSD 条目、`search_technical` 查示例 XML 与技术片段。
* **为什么需要**：裸 harness 已经有 find/grep，但那是关键词检索；当 agent 根本不知道 GEOS 管这个东西叫什么时，它连搜什么词都写不出来。R 补的是"不知道词表时如何进入"这条路径。
* **怎么做**：作为 MCP server 挂进工具集，agent 自己决定何时调用。实测每题 12–13 次检索调用。
* **代价**：在近天花板的 val 上主效应是 <span class="mark-number">−0.037</span>，是四项里唯一明显为负的。作者的读法是它让 agent 跑得更快但分更低——检索回来的片段给了似是而非的模板。这个负效应在弱模型上会翻正（附录 C：deepseek-v3.2 上 +0.175，minimax-m2.7 上 +0.115），所以 R 的收益取决于底座已经有多熟这套词表。

### 组件 S：终止门（stop hook）

* **是什么**：替换默认终止谓词。每次 agent 想结束时，钩子扫 `/workspace/inputs/` 下的 XML，能解析就送去 xmllint 对 GEOS 的 canonical `.xsd` 校验，通过则放行，不通过则返回结构化的修复反馈并计入重试计数。
* **为什么需要**：这是全篇最关键的组件，因为它对付的失败模式最致命——agent 写完一个文件就认为任务完成，交出一个空目录或缺文件的目录，评分直接归零。裸 harness 的终止谓词只看"模型说完了"，不知道这个 workspace 是否构成一个完整答案。
* **怎么做**：钩子是强制的（enabled 就必须过），有每题重试上限防止死循环。在 OpenFOAM 上同一思路换成"必需文件是否齐全 + 字典结构启发式检查"。
* **代价**：它只抬下限，不抬上限——静态校验不知道物理对不对。作者在建议里说得很直白：要抬天花板得靠 validator 输出驱动的闭环重试，静态钩子做不到。

### 组件 X：可调用校验器

* **是什么**：把同一套 xmllint schema 检查再包成一个 MCP 工具 `mcp__xmllint__validate_geos_xml`，让 agent 在起草过程中主动调用。
* **为什么需要**：S 只在终点拦，X 让 agent 在中途就能自查，避免沿着一条不合法的路子写到最后再推倒重来。论文把这对照说成"自精炼的两张脸"：外部强制（S）与 agent 自主（X）。
* **怎么做**：可选调用，实测约每题 3 次。
* **代价**：与 S 同源。当 S 也开着时，X 的主效应里混进了钩子那次校验的贡献——作者在附录 F 承认这个混淆，没做分离。

### 组件 M：程序性记忆

* **是什么**：一段 <span class="mark-number">775 token</span> 的 cheatsheet，经 `--append-system-prompt` 常驻系统提示。内容是物理族→求解器映射（如 hydrofracture → `Hydrofracture` + `SurfaceGenerator`/`ParallelPlatesPermeability`）、常见本构类名、典型属性和几条反面模式。
* **为什么需要**：有些知识每道题都要用一次，不该每题重新发现。M 让高频词表一直在视野里，省掉探索式翻文件。
* **怎么做**：离线从 18 条训练轨迹蒸馏，蒸馏用的模型与推理模型不同（避免把自己答案抄回自己）。
* **代价**：固定注入占上下文预算；而且它只覆盖"该有什么块"，不覆盖"这个值该填多少"，所以对 bad_attribute_value 一类错误无效。更要紧的是它会把 missing_block 换成 extra_block 与 hallucinated_extras——val 上 missing_block 从 6 降到 3 的同时，extra_block 从 9 升到 11、hallucinated_extras 从 4 升到 7。作者的建议是 cheatsheet 必须配显式负约束（"GT 里恰好有 k 个 Constitutive 子节点，不多"）。

### 组件 SE：适配器自进化

* **是什么**：把适配器的文本内容参数化成一个 $\theta$（系统 primer、cheatsheet、agent 自写的辅助 skills），由一个离线 proposer 读历史候选的内容、轨迹和奖励，提出改写，在验证选择集上择优保留。
* **为什么需要**：手写 cheatsheet 是人的先验；如果轨迹里已经暴露了系统性错误，让系统自己改文本比人逐条修更省。
* **怎么做**：外层搜索只动 $\theta$，$H_0$ 与 $\pi$ 冻结。评测时用 `--disallowedTools Skill` 关掉技能调用，保证 SE 与因子格子的工具形状一致。另设 SE-prose，只取改写的 primer 与 cheatsheet 塞进标准 S+X+M 格，用来分离"文本变好"与"整包变好"。
* **代价**：这条线在本论文里**没有被证明有效**。val 上 SE 0.919±0.020 对手写 S+X+M 0.911±0.018，难题集 0.789±0.012 对 0.783±0.022，差 0.006–0.008，都在 run 间波动内；而只改散文的 SE-prose 在 val 上是 <span class="mark-number">−0.013</span>、难题集 0.775，比手写格还低。SE 在难题集上还多花了工具调用（97.4 对 90.5）。诚实的读法是：自进化的机制跑通了，收益没跑出来。

### 组件之间怎么连

把一个样本走一遍。任务 brief 进容器，系统提示 = 原 harness 的 `AGENTS.md` 加上 M 的 775 token cheatsheet。agent 先 Plan，然后 Gather：它可能直接 grep `/geos_lib/inputFiles/`，也可能调 R 的三个检索工具去查它叫不出名字的东西。写 deck 的过程中它可以随时调 X 做 schema 自查（平均 3 次）。写完想收工，S 触发：扫 inputs 目录、解析、对 xsd 校验；如果不合法或文件不全，S 返回结构化错误（哪一行、哪个元素、缺什么），agent 回到 Gather/Draft 继续改，直到通过或撞上重试上限。产物交给 TreeSim 打分，同时 events.jsonl 记录每一步工具调用，供瓶颈分析和（可选的）自进化 proposer 读取。

数据流里有一个不该被忽略的设计后果：四个组件挂的是三个**不同**的控制点，所以它们不是"叠加权重"，而是各自作用于失败发生的时刻。R 作用于"不知道词"，X 作用于"写的过程中"，S 作用于"想结束的那一刻"，M 作用于"每次都看得见的背景"。这也是为什么因子实验里它们的效果不是可加的——它们修的是不同的病。

---

## 4️⃣ 关键公式与推导

第一式是适配器的**形式定义**，也是全文最凝练的一句：SIGA 对 harness 的修改被限制在三个位置上。

$$c_0 \mapsto c_0 \oplus m, \qquad \mathcal{T}_0 \mapsto \mathcal{T}_0 \cup \mathcal{T}_{\mathrm{R}} \cup \mathcal{T}_{\mathrm{X}}, \qquad \mathrm{stop}_0 \mapsto \mathrm{stop}_{\mathrm{S}}$$

$c_0$ 是初始系统上下文，$m$ 是记忆块，$\oplus$ 表示拼接；$\mathcal{T}_0$ 是原工具集，$\mathcal{T}_{\mathrm{R}}$、$\mathcal{T}_{\mathrm{X}}$ 分别是检索与校验的工具集；$\mathrm{stop}_0$ 是默认终止谓词，$\mathrm{stop}_{\mathrm{S}}$ 是带校验的门。改完得到 $H_A$，rollout 从 $\tau \sim p_\pi(H_0, x)$ 变成 $\tau \sim p_\pi(H_A, x)$——**模型分布 $p_\pi$ 没动，只有 harness 变了**。

> 人话：这行式子是在划边界。凡是不能写成"往上下文里加一段、往工具箱里加一件、把终止条件换掉"的改动，就不算 SIGA，作者也不做。边界划得这么死，是为了让"换一个新模拟器要重写什么"有唯一答案：只重写面向该模拟器的契约内容。

第二式是自进化的目标：

$$\theta^{\star} = \arg\max_{\theta} \; \mathbb{E}_{x \sim \mathcal{X}_{\mathrm{sel}}}\big[\, r(\tau, x) \,\big], \qquad \tau \sim p_{\pi}\big(H_{A_{\theta}}, x\big)$$

$\theta$ 收集适配器的全部文本内容（primer、cheatsheet $m$、辅助 skills），$\mathcal{X}_{\mathrm{sel}}$ 是留出的验证选择集，$r$ 是 TreeSim 一类质量分。搜索在**离线**进行，proposer 读文件系统里的历史候选与奖励，提出新文本，只在 $\mathcal{X}_{\mathrm{sel}}$ 上变好才保留。

> 人话：这不是训练模型，是给"提示词和记忆文件"做一次带验证集的爬山。被优化的对象是几个 Markdown 文件，所以每次候选都能直接 diff 出来看改了什么——这也是它为什么可审计。

第三式是评分函数，决定了全文所有数字的含义：

$$s = \alpha\, a + (1-\alpha)\,\bar{s}_{\mathrm{child}} - \beta\,\frac{n_{\mathrm{extra}}}{n_{\mathrm{gt}} + n_{\mathrm{extra}}}, \qquad \alpha = 0.3,\ \beta = 0.1$$

对每个节点，$a$ 是自身属性的 Jaccard 式相似度（键的交集比并集，值按大小写不敏感字符串或 $10^{-6}$ 相对容差比较），$\bar{s}_{\mathrm{child}}$ 是子节点得分的均值（未匹配的 GT 子节点记 0），$n_{\mathrm{extra}}$ 是多出来的生成子节点数，$n_{\mathrm{gt}}$ 是 GT 子节点数；叶节点直接取 $s = a$；根节点得分就是 deck 分。同 tag 的子节点按 tag+属性相似度做贪心二部匹配，兄弟顺序不影响分数。

> 人话：一个节点的分 = 30% 看自己属性对不对 + 70% 看孩子平均分好坏 − 一点点罚多写的块。$\alpha$ 取 0.3 意味着**结构权重是属性权重的两倍多**，$\beta$ 取 0.1 意味着多写一个块只按比例小罚。两个常数的组合决定了这份指标是"结构优先、内容次之"的——这一点在第 6 节评价时会变成一条硬约束。

第四式是 OpenFOAM 的替代指标：

$$\mathrm{Score} = 0.7 \cdot \mathrm{mean\_similarity} + 0.3 \cdot \mathrm{coverage}$$

缺一个必需文件该项记 0，存在的文件与 GT 做归一化文本相似度，case 分是两者的加权。coverage 是"必需文件覆盖率"。

> 人话：OpenFOAM 没有 XSD，没法做 schema 校验，于是退化成一个"文件齐不齐 + 文本像不像"的加权分。这解释了为什么 OpenFOAM 的结果里 coverage 这一列比分数列更能说明问题。

---

## 5️⃣ 实验部分怎么读

### 实验设置

46 道 GEOS 题从官方 advanced example 与 tutorial deck 挖出来。10 道留作 held-out-eval（附录 A.1 列了全部十题名），18 道做记忆蒸馏，17 道做验证与格选择（原池 46，划分时丢 1 题）。三条隔离规则：val 不参与蒸馏、held-out 从不参与蒸馏/自进化/选格；蒸馏产物还要过一道文件名正则卫生门（这道门是补的——早先的 cheatsheet 泄漏了 13/17 个 val 任务的文件名）。

主实验底座是 `deepseek-v4-flash` 跑在 Claude Code 里，三 seed，1500 秒超时，failures-as-zero（解析失败、超时、缺 XML、空输出一律 0 分）。选格用 Resolution-IV $2^{4-1}$ 分数因子设计，生成元 $D = ABC$，八格保证主效应不与二因子交互混淆，另补三格：S+X+M（主效应最优角）、SE-prose、SE。指标是 <span class="mark-entity">TreeSim</span>，见上一节的第三式。

### 核心结果

| 格子 | val | held-out-eval | Δval | Δheld |
|---|---|---|---|---|
| Vanilla | 0.910±0.024 | 0.720±0.081 | – | – |
| R+M | 0.885±0.014 | – | −0.025 | – |
| S+M | 0.919±0.004 | – | +0.009 | – |
| R+S | 0.857±0.045 | – | −0.053 | – |
| **X+M** | **0.921±0.007** | 0.768±0.005 | +0.011 | +0.048 |
| R+X | 0.893±0.033 | – | −0.017 | – |
| S+X | 0.917±0.004 | 0.781±0.002 | +0.007 | +0.061 |
| R+S+X+M | 0.885±0.008 | – | −0.025 | – |
| S+X+M | 0.911±0.018 | 0.783±0.022 | +0.001 | +0.063 |
| SE-prose | 0.897±0.032 | 0.775±0.024 | −0.013 | +0.055 |
| **SE** | 0.919±0.020 | **0.789±0.012** | +0.009 | **+0.069** |

这张表读的时候有两件事必须先看清。第一，**难题集只有五格有数**（X+M、S+X、S+X+M、SE-prose、SE），其余六格是"–"。所以"哪个组件在难题集上起作用"这件事，无法从完整因子上读出来，只能从这五格里推。第二，Δ 的基数很小：十题上 +0.069 就是总分多 0.69。

我按题拆了一下（附录表 6），这 <span class="mark-number">0.69</span> 全部来自两题：`AdvancedExampleThermoPoroElasticWellbore` 从 0.355 到 0.761（+0.406）、`ExampleProppantTest` 从 0.541 到 0.825（+0.284）。0.406 + 0.284 = 0.690，除以 10 正好等于 0.069。<span class="mark-strong">头条增益 100% 是两次"救活"</span>，剩下七题在格间是噪声级差异。还有一题所有格子都是 0.013（`TutorialHydraulicFractureWithAdvancedXML`），论文没有解释它为什么全格通杀地失败——这题不影响 Δ，但把绝对水平压住了。

> [!ed-quote] 这 +0.069 到底是什么
> 它不是"每个题都好了一点"，而是两次原本可能交空文件的多物理任务被拦住了。十题里两题的增量恰好加总成头条数字，另外七题在格间是噪声——把这条读清楚，后面所有"哪个格子更好"的排名才有意义。

> [!ed-warning] 难题集一列只有五格有数
> X+M、S+X、S+X+M、SE-prose、SE 之外，其余六个格子在 held-out-eval 上是"–"。所以"哪个组件在难题集上最有效"这个判断，实际只有五个观测点支撑，完整因子在难题集上缺失。

![Table 1：GEOS 上的格子级 TreeSim 与因子结构](/img/auto-configuring-scientific-simulators-with-lightweight-coding-agent-adapters/img_8f588e67b7e703bf52370c576eb4b890f43a686cb5f62e49ea4b028b86df5c11.png)

*图注：左块是四个组件的开关（R 检索 / S 精炼环 / X 校验器 / M 记忆），右块是 val 与 held-out-eval 的均值±样本标准差及相对 Vanilla 的差值。前八行是 Resolution-IV 分数因子，后三行是补充格。注意 held-out 一列只有五个格子有数。*

### 消融与公平性

主效应（val，Resolution-IV 读数）：R <span class="mark-number">−0.037</span>、X +0.011、M +0.008、S −0.008。除了 R 的负效应，其余三项都在 ±0.011 内——**在 val 上，四个组件谁都没能把均值推上去**。这跟摘要给的印象不一样，但跟"val 已近天花板"是一致的：裸 harness 已经 0.910，剩下 0.09 里大部分是属性取值错误，四个组件都不管这类错。

失败类别计数给了机制层面更可信的证据（表 5，val $n=51$）：missing_block 从 Vanilla 6 降到 X+M 3、S+X 2；bad_attribute_value 是 12 / 11 / 15，几乎不动；extra_block 从 9 升到 11，hallucinated_extras 从 4 升到 7；TreeSim ≥0.999 的完美题从 7/51 变成 6/51，**没有增加**。这组数字把适配器的作用范围钉死了：它把"整块缺失"换成"内容不准"，把"归零"换成"及格"，但没有制造出更多满分。

公平性上有三处不对齐，作者大部分承认了。其一，X 与 S 同源 xmllint，S 开着时 X 的主效应混入了钩子的贡献。其二，OpenFOAM 的两个原生基线（Foam-Agent 2.0、MetaOpenFOAM）是在 lint-only 模式下跑的——它们本来的设计是 plan-write-execute-review 全环，因为 execute 模式在这个环境里拿不到可用输出，作者自己说这是"constrained baselines rather than full head-to-heads"。其三，OpenFOAM 上 SIGA 的 token 成本比原生 agent 高一个数量级（<span class="mark-number">23.20 美元 / 270 次任务运行</span> 对 0.30 与 0.17 美元），且 OpenRouter 路由没有 prompt cache，成本差里有一部分是基础设施差。

### 人类基线

同一道 buckleyLeverettProblem，两位地球科学博士（熟悉领域、不熟悉 GEOS）各给一小时：专家 1 文件级 0.812、deck 级 0.540、48.2 分钟；专家 2 文件级 0.781、deck 级 0.527、46.7 分钟。两人都在一小时里只写完 `base.xml`，第二个文件没动手。专家 1 后来无时限续做，约 3 小时交出两个文件，deck 级 <span class="mark-number">0.931</span>。同题上裸 Claude Code 约 7 分钟拿到文件级 0.889 / deck 级 0.751，SIGA X+M 约 5 分钟拿到 ≥0.90。

论文由此说"约 1/36 的墙钟时间达到专家 deck 质量"。这个 36× 是把 3 小时除以 5 分钟得来的，分子是一个人的一次无时限会话，分母是一个下界估计（≥0.90，不是一个精确测量值）。作为存在性校准可以，作为效率结论则样本太薄——$n=2$、单任务、单人续做。

浏览器历史那部分倒是给出了一个有意思的质性对比：两位专家都在读 Sphinx 散文（专家 2 一小时 73 次访问、54 次落在 GEOS 文档），agent 不读散文，它在 `/geos_lib/inputFiles/` 里 grep 具体 XML。同一个任务，人类走"读说明书"，agent 走"抄同行的作业"。

### 自主性研究（RQ4）

把 brief 按四档参数分级（T1 软件默认值、T2 标准数值、T3 领域可推、T4 问题定义），Medium 删掉 T1+T2（−21% 字符、89 个值），Hard 再删 T3（−50% 字符、184 个值），T4 永远保留。8 题 × 2 配置 × 2 档 × 2 交互模式 = 64 次运行，交互模式下给 agent 一个 `consult_supervisor` 工具，背后是一个拿完整原始 brief 的 deepseek-v4-flash。

结果：64 次交互运行里，agent 只调用了两次 (<span class="mark-number">3.1%</span>)。中性措辞重跑仍是 1/32，排除"提示词让它别问"的解释。它不问的原因是它在别处找到了答案——每个格子里它读了 142 到 404 个 GEOS 示例 XML，从同族 deck 里抄值。Mandel/Hard 的定点诊断把这件事量化了：26 个被删掉的数值里，15 个能用字面 token 在别的可读示例里 grep 到（0.001 Pa·s 粘度出现在 210 个示例、1e-12 m² 渗透率出现在 51 个、参考孔隙度 0.375 出现在 8 个）。

这条结果的价值不在"agent 不爱问人"，而在一个方法学结论：**磁盘上的示例库是比人类更便宜的检索替代品**。所以在有可读示例的环境里测"求助行为"，测到的是替代品，不是求助倾向。要测出真求助，任务里缺失的信息必须无法从任何可访问示例里恢复。

### 跨模拟器迁移

OpenFOAM（30 题，单次运行，文件文本+覆盖率指标）：SIGA 最好格 R+S 是 <span class="mark-number">0.870</span>，九个 SIGA 格全部 30/30 文件齐全、零归零；Foam-Agent 2.0 是 0.516（19/30 全coverage、8 题归零），MetaOpenFOAM 0.379（10/30、12 题归零）。两家的归零都是"漏了必需文件"，不是文本不像。因子读数 S +0.168，R +0.005、X +0.007、M −0.007。

![Table 3：OpenFOAM 迁移实验（30 题）](/img/auto-configuring-scientific-simulators-with-lightweight-coding-agent-adapters/img_162a013f872a3ea11254471dbdd570f9177bccac48f3e07eef9d277a06c8ea72.png)

*图注：九个 SIGA 格（前八行是分数因子，第五行 S+X+M 是补充格）与两个 OpenFOAM 原生 agent。最值得看的是 Full cov 与 Zero 两列——所有 SIGA 格 30/30 全coverage、0 归零；两个原生 agent 分别 19/30 与 10/30，归零 8 与 12。最后两列是墙钟秒数与按 token 重算的成本，SIGA 比原生贵一个数量级。*

LAMMPS（9 题，单次运行，LLM 判分 0–10，两个 backbone）：DeepSeek 从 <span class="mark-number">4.56</span> 到 <span class="mark-number">7.78</span>（+3.22），Claude Sonnet 4.6 从 6.33 到 6.89（+0.56）。结构分两边的每个格都 ≥0.976，也就是说 agent 从不漏命令，差异全在值上。因子读数在 DeepSeek 上是 M +2.13、R +1.55、S +0.91、X +0.83；在 Claude 上全部 ≤0.52。最难的题是 `crack_2d`（2D 裂纹扩展的 notch 坐标），两个 backbone、所有配置都没解决——那是几何推理，不是知识查表。

### 工程与可复现细节

离不开的三条：其一，2026-04-21 之前 `hooks.json` 的 schema 是错的、`run_experiment.py` 也没传 `--plugin-dir`，早期"hook 开着"的运行其实没加载钩子——S 的效果那段时间等于零，后文所有数都是修好之后重跑的。其二，spec 有 v1 与 v2 两版，跨版本的对比被污染过，全部数字统一到 v2。其三，瓶颈分析是一条三级管线（LLM-free 提取器 → deepseek-v4-flash 逐题分类 → deepseek-v4-pro 综述），约 650 次 flash 调用加 4 次 pro 调用，5–7 美元。

效率上适配器基本不加墙钟：Val 上 Vanilla 81.5 tools/task、359 秒，SE 68.9 tools/task、321 秒（−15.5% 工具调用），难题集 SE 变成 97.4 tools/task（+7.6%）。cheatsheet 格子的自由 Read 调用少了大约一半（被常驻内容短路），xmllint 格子每题多用约 3 次校验，RAG 格子每题 12–13 次检索。

---

## 6️⃣ 学术评价

**优点：**

1. **设计空间被显式写出来，而不是堆组件。** $b \in \{0,1\}^{\{R,S,X,M\}}$ 这个表述让"某个适配器"变成一个可枚举的点，于是可以做因子实验、可以问"哪个组件在什么接口上是绑定约束"。这比多数 harness 论文"我们又加了三个模块"要诚实得多，也让迁移研究的结论有地方落。
2. **把可靠性当一等指标。** 报告 σ、报告 failures-as-zero、报告 per-task 分解——这三件事让"增益来自救活两次运行"这个事实无法被藏起来。作者自己也写了："where the bare model already has a usable template, the adapter is operating in run-to-run noise."
3. **迁移研究给出了可操作的判断规则**，而不是"我们的方法通用"。S 主导（GEOS、OpenFOAM，瓶颈是完整）对 M/R 主导（LAMMPS，瓶颈是取值），这条 rule of thumb 是本文最可能被别人复用的东西。
4. **负结果与工程事故都写出来了**：`memory_lookup` 零调用、cheatsheet 泄漏 13/17 个 val 文件名、hook 三周没真正加载。这些披露在同类论文里少见，也直接决定别人复现时会不会踩同一个坑。

**局限：**

1. **TreeSim 是结构相似度，不是可运行性。** 论文自己在局限里写了 "a 0.8 deck is not guaranteed to run"，但整篇的叙事仍然围绕 TreeSim。$\alpha=0.3$ 让结构占七成权重，于是"把块摆对、值填错"能拿到 0.8 左右，"块少一半、值全对"拿不到 0.5。对于"配置模拟器"这个任务，最终判据应该是能不能跑起来、跑出来的物理量对不对；这篇论文没有做执行验证（LAMMPS 明确是"写脚本但不执行"）。
2. **难题集只测了 5/11 个格子，且增益集中在 2 题。** "+0.069"是一个十题均值，其中两题贡献全部；一题（`TutorialHydraulicFractureWithAdvancedXML`）全格 0.013 且未被诊断。在这样的样本上谈"哪个组件在难题集上最好"（S+X 0.781 vs SE 0.789，差 0.008）是没有分辨力的。
3. **摘要把两个格子的数字拼在一句里。** "improves TreeSim from 0.720 to 0.789 and reduces across-run standard deviation by about 16×"——16× 是 X+M 的 σ（0.081/0.005≈16.2），0.789 是 SE 的均值（σ=0.012，≈6.8×）。两处不是同一格。正文 §6.1 把这件事写清楚了，摘要在拼接时丢了限定。
4. **自进化没有被证明。** SE 对手写 S+X+M 的差是 0.006–0.008，两个 split 都在 run 间波动内；只改散文的 SE-prose 反而更差（val −0.013）。摘要里"supports adapter self-evolution"的措辞比证据强。要把这条做实，至少需要多 seed、以及一个"S+X+M 也用同样多 token 的散文"的对照。
5. **LAMMPS 的判分器是被测 backbone 之一。** 判分用 Claude Sonnet 4.6，而 Claude Sonnet 4.6 本身是被评测的两个 backbone 之一。论文没有讨论自我偏好（self-preference）风险；Claude 那一列的 +0.56 因此要打折看，DeepSeek 那一列（+3.22，判分者与被测者不同族）相对更可信。
6. **OpenFOAM 的原生基线不公平，作者知道但对比仍被用作卖点。** lint-only 模式不是 Foam-Agent / MetaOpenFOAM 的设计模式；它们的 0.516 / 0.379 主要反映"缺文件"，而缺文件恰恰是这套 harness 最擅长堵的东西。同时 SIGA 贵一个数量级——"用 10 倍成本换 30/30 覆盖"是一个合理的工程结论，但它不是"更好"，是"更贵也更完整"。
7. **人类基线的外推太远。** $n=2$、单任务、单人三小时续做，分子分母都不是同一种测量。论文自己定位成 existence-of-effect，这个定位是对的；但"36×"这个数字在摘要与结论里出现的语气比它的证据强度要硬。

---

## 7️⃣ 局限与可扩展方向

1. **把执行验证接进来。** 假设：TreeSim 与"deck 能跑通"之间存在系统性偏差。改的变量：评分配置加一层"实际运行 GEOS/OpenFOAM 到收敛"。看的指标：可运行率、运行失败的类型分布、TreeSim 与可运行性的 Spearman 相关。什么会推翻它：如果 TreeSim ≥0.85 的 deck 有 90% 以上能跑，那结构指标就够用，这篇的结论不用改。
2. **属性级 oracle 是明确的空白。** bad_attribute_value 在 12/11/15 之间不动，所有四个组件都不管它。可做的方向是给每个 solver 建"允许属性 + 物理量纲范围"表，做成 X 的第二层检查。指标：bad_attribute_value 计数、TreeSim 属性分项（$a$ 而不是 $s$）。若属性分项不涨而总分涨，说明涨的还是结构。
3. **闭环重试 vs 静态钩子。** 作者自己说静态钩子只抬下限。可测：S 从"拒绝并返回错误"升级成"拒绝并把错误作为下一步的显式任务"，比较归零率与满分率。若满分率不动，说明上限确实卡在知识与推理，不在工作流。
4. **自进化需要一个更硬的对照。** 同一 token 预算下：SE 对"人工写 + 等量随机扰动"对"S+X+M 不动"。指标：$\mathcal{X}_{\mathrm{sel}}$ 上的均值、跨 seed 方差、以及内容 diff 的语义变化量。若 SE 赢不了随机扰动，那这条线应该退回成"人工维护 cheatsheet"。
5. **真人类求助研究。** 现在的 supervisor 是 LLM 模拟，答案是"照 brief 复述"。换成真人、并且把磁盘示例库按物理族整族屏蔽（作者的 follow-up c），才可能测出真正的求助倾向。指标：咨询率、咨询后质量增量、以及"问错问题"的比例。
6. **多 harness 验证。** 论文只测了 Claude Code 与 OpenHands，作者点名没测 OpenCode、Pi、Hermes Agent。这条直接关系到"适配器是否随 harness 演进"这个核心卖点：如果换 harness 后 S 的实现要重写一半，那 portability 就被高估了。

---

## 8️⃣ 最后总结

这篇论文真正做的事，是把"AI 用科学软件"这个问题从"模型够不够聪明"改写成"接口契约有没有交给它"，然后用一个刻意做小的适配器证明这个改写有实据。它的数字里最硬的一条不是 0.789，而是标准差从 0.081 掉到 0.002–0.012：这说明失败的主体不是"答得不好"，而是"没答完就交了"，而这一类失败是可以靠工程手段堵死的。

它的边界也很清楚。结构相似度不等于能跑，属性取值正确性四个组件一个都没解决，自进化这条线只有机制没有收益，人类基线的样本薄到只能当锚点。真正能带走的是一条判断规则——先看接口的绑定约束是缺块还是错值，缺块装门、错值装知识——以及一条负结果：记忆要靠常驻通道，挂成工具就等于没挂。

> [!summary]- 三句速记（点开展开）
> 1. SIGA 不改模型不改 loop，只在 context / tools / termination 三个接口外挂检索、校验、终止门、常驻记忆；GEOS 难题集 TreeSim 0.720 → 0.789，σ 从 0.081 压到 0.002–0.012，增益全部来自堵住"空 deck / 不可解析 deck"的归零运行（两题贡献了 100% 的 +0.069）。
> 2. 主导组件由接口的绑定约束决定：完整性是瓶颈时终止门 S 最强（GEOS σ 16×、OpenFOAM +0.168），取值正确性是瓶颈时记忆 M 与检索 R 最强（LAMMPS DeepSeek 4.56 → 7.78，M +2.13）。
> 3. 两个必须打折的地方：TreeSim 是结构分，0.8 的 deck 不保证能跑，bad_attribute_value 四个组件都没动；自进化 SE 对手写 S+X+M 只高 0.006–0.008，在 run 间波动内，而摘要里"σ 降 16×"取自 X+M、与 0.789 的 SE 不同格。
