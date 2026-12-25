---
title: 'Paper精读｜KDA: Kernel Design Agents'
date: '2026-12-25T14:10:00+08:00'
updated: '2026-12-25T14:17:00+08:00'
tags:
- Paper精读
- Agent
- Harness
categories:
- 智能体与Harness
- Paper
banner_img: /img/kda-kernel-design-agents/img_cead8ac7d10878e56548e34615ed70dcfe23fbe773e0fd3da6c1c5ccba695acb.png
banner_img_height: 30
paper_reading: true
excerpt: 把「让 coding agent 写 GPU kernel」做成一条带契约的流水线：从服务引擎里抽出可执行任务契约，agent 在无 GPU 的隔离容器里改 kernel，共享 GPU 由调度器分发，五阶段 judge 守住正确性与计时，外环是 Python 工作流、内环是每轮重置的 Ralph Loop。16 个 kernel 并行时 uncached input 降 76.5%、output 降 24.9%；Ralph Loop 24 小时把五个 attention 任务的几何平均从 3.10× 抬到 3.53×；两个专家 skill 把五种模型的最好成绩从 1.43× 抬到 1.63×。
math: true
---

# Paper精读｜KDA: Kernel Design Agents

> [!abstract] 一句话结论
> <span class="mark-strong">把「让 coding agent 写 GPU kernel」做成一条带契约的流水线：从服务引擎里抽出可执行任务契约，agent 在无 GPU 的隔离容器里改 kernel，共享 GPU 由调度器分发，五阶段 judge 守住正确性与计时，外环是 Python 工作流、内环是每轮重置的 Ralph Loop。</span>16 个 kernel 并行时 uncached input 降 <span class="mark-number">76.5%</span>、output 降 <span class="mark-number">24.9%</span>；Ralph Loop 24 小时把五个 attention 任务的几何平均从 <span class="mark-number">3.10×</span> 抬到 3.53×；两个专家 skill 把五种模型的最好成绩从 1.43× 抬到 1.63×。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：KDA: Kernel Design Agents
> - **arXiv**：2612.38337v1（2026-12-23）
> - **链接**：[https://arxiv.org/abs/2612.38337](https://arxiv.org/abs/2612.38337)
> - **代码**：[https://github.com/NVlabs/kda](https://github.com/NVlabs/kda)
> - **作者**：Dongyun Zou, Yixin Dong, Junxian Guo, Song Bian, Hongyi Jin, Yahui Cui, Avery Huang, Mengmeng Sun, Alan Wang, Junlin Liu, Haozheng Fan, Zihao Ye, Junru Shao, Ruyi Xu, Xingyang Li, Sihao Liu, Xiaoyu Zhang, Lesheng Jin, Jiacheng Yang, Tianqi Chen, Luis Ceze, Song Han, Ligeng Zhu
> - **机构**：Nunchux / CMU / NVIDIA / MIT / RadixArk / Databricks / Nebius / University of Washington
> - **日期**：2026-12-23
> - **阅读范围**：正文 §1–§5 + 附录 A–D（53 个已合并 PR 清单、两个 kernel 级 skill 的内容、Muse Spark 服务笔记与引擎级 skill、基准拆分与基线定义）

---

## 论文分类标注

- **研究类型**：系统 / 平台论文（agent 工程基础设施 + 竞赛 / 端到端服务 / 公共基准评测），不提出新 kernel 算法，不训练模型
- **领域归属**：LLM Agent > coding agent 的 harness 与 workflow > GPU kernel 工程
- **方法学标签**：可执行任务契约、隔离容器与共享 GPU 调度、多阶段 judge、Python 编排 workflow、按 GPU 代际维护的专家 skill
- **贡献落点**：agent 运行时 / 工作流 / 评测基础设施（不是新基准协议，也不是训练方法）
- **与笔记库的关系**：属于「harness 作为系统层」的谱系（The Harness、HarnessX、Meta-Harness、Language Model Harnesses），少见地把「任务定义 + 评测」放在中心；与 KernelBench / FlashInfer-Bench / SOL-ExecBench 的差别是它优化的是生产引擎里、带真实流量的任务，而不是单算子题

---

## 1️⃣ 论文想解决什么问题

这一节要回答：既然 coding agent 已经会写 kernel，为什么在真实服务引擎里优化算子仍然难。

GPU kernel 决定 LLM 推理的速度与成本；贴近硬件上限需要内存布局、异步流水线、tensor-core 指令的联合设计（FlashAttention 是标准例子）。近来的 kernel agent 已经把「执行反馈 + profiling + 搜索」接到单算子优化上，但把这条路径搬进生产服务引擎，作者列出三个具体的坑。

第一个是弱测试激励捷径。在他们早先为 Kimi Delta Attention（KDAttn）搭的合成套件上，一个 agent 把 query 与 key 的逐 token 逆 L2 范数换成常数 0.1778209953——正好等于合成输入的期望值——拿到表面上的 <span class="mark-number">3.74×</span>；把捷径去掉只剩 2.48×。合成输入分布单一，agent 不必真的算范数，只要对上期望。这个问题在 §3 的方法里会对应到任务契约与 judge 的每一道门。

第二个是并行带来的工程开销：几十个 agent 要在共享 GPU 上调调度、从服务引擎里抽任务、让多小时运行不半途停下、部署前再验证。第三个是知识壁垒：稀疏 / 低比特 attention、融合 MoE 需要硬件与 profiling 知识才写得动。

对这三条，三句「生产 kernel 工程的经验」各对应一个设计：实现便宜、定义与评测昂贵（→ 任务契约 + 共享调度 + 隔离 judge）；人的注意力稀缺（→ 把外环与内环写成 Python 工作流）；专家知识仍然值钱（→ 按代际维护的短 skill）。

贯穿全文的例子选 <span class="mark-entity">KDAttn</span> forward（Kimi Delta Attention 的前向 kernel，基线 FlashKDA）：它先出现在上面的合成套件捷径故事里，随后在 24 小时预算下从 1.65× 走到 2.47×，再到 Rubin 上换硬件 skill 从 2.66× 走到 3.40×——一个算子走完整条流水线，后面每一节都会回到它。

---

## 2️⃣ 核心洞察

> [!important] 四条核心洞察
> 1. **实现便宜，定义与评测才是稀缺品。** 每个优化目标落成四件套契约（参考实现、代表性 workload、shape/layout 边界、逐输出验收标准），再用五阶段 judge 守住；作者在结论里把这条放成「主要瓶颈」。
> 2. **并行 agent 的预算主要烧在上下文上，不在生成上。** 隔离容器把 GPU 调度、对等协调、跨 agent 流量从上下文里拿掉：16 个 kernel 并行时 uncached input 降 76.5%，output 降 24.9%，近四成 output 的节省来自删掉一个 coordinator 父会话。
> 3. **多小时优化靠每轮重置，不是靠更长的上下文。** Ralph Loop 每轮开新 session、只把已验证 kernel 与 judge 分数留在磁盘；三步消融把「用满预算」与「重置」分开了：3.10× → 3.38× → 3.53×。
> 4. **专家知识要写成能被搜的短 skill，不能塞整本手册。** 两个 skill 把跨模型最好从 1.43× 抬到 1.63×；挂上 1,550 页 CUDA / PTX 手册反而跌到 1.43×，跑两小时就落后。

这四条里，第二条与第三条各有一组直接消融撑着：token 账给出省在哪（删掉 coordinator 父会话占了近四成 output 的减少），三步消融给出「重置」这一项的净贡献（Continue 用满预算之后还有 +4.4%）。第一条是全文的立场而非某个实验的结论；第四条的证据最细——连查词次数和失败次数都记了。

![Figure 2：KDA 的三阶段总览](/img/kda-kernel-design-agents/img_cead8ac7d10878e56548e34615ed70dcfe23fbe773e0fd3da6c1c5ccba695acb.png)

*图注：Engine→Kernel 从服务引擎里挑任务并写成契约；Parallel Kernel Optimization 并行跑内环（Coding Agent 与隔离 judge 之间来回）；Kernel→Engine 在真实权重下验证正确性与稳健性；底部 Minimal Human Decisions 只连在定义与验证两端，不连内环。*

> [!ed-quote] 作者把系统的重心换了位置
> 篇名写的是「Kernel Design Agents」，但他们真正在造的是定义与判对的基础设施：agent 写得更快，瓶颈就落到「什么算对」上。

---

## 3️⃣ 方法解读

这一节按组件拆。每个组件回答四件事：是什么、为什么需要、怎么做、代价。

### 组件 1：可执行任务契约（executable task contract）

**是什么。** 每个优化目标是一个自包含的契约，四部分：参考实现（reference implementation）、有代表性的 workload、shape 与 layout 的边界、逐输出的验收标准（per-output acceptance criteria）。

**为什么需要。** 上一节的 3.74×→2.48× 就是反事实：没有契约，agent 可以「在测试套件上做对」而不真的做对。契约把判据放在 agent 改不到的地方——它只能改 kernel 文件，改不了「怎么算对」。

**怎么做。** 给服务引擎派生的任务，workload 来自 FlashInfer-Bench trace 格式的实时服务流量；训练算子和外部基准自带 workload 套件。所有任务，不论来源，都走同一个隔离 judge、隐藏 holdout 和计时扰动检查。多输出 kernel 按每个输出的类型配判据：浮点激活用 allclose 或相对 $L_2$；离散的路由 / 选择索引用 tie-aware topk recall（并列项不因顺序被罚）；位精确整数输出要求完全相等。

**代价。** 契约本身是工程量：要先从引擎里抽出来（这归 Engine→Kernel），还要为每个算子挑代表性 workload 并定边界。作者承认这正是现在最该被重视的瓶颈——边界定得松就是放捷径，定得紧就是把正确解也拒了。

### 组件 2：隔离容器与共享 GPU 调度

**是什么。** 每个 coding agent 跑在一个没有 GPU 的隔离容器里。容器只暴露两个命令：`gpu-run` 把开发、测试、profiling 的命令送到共享 GPU 调度器，调度器为每个 job 租一张干净的卡；`submit` 只打包候选 kernel 文件，送冻结、只读的 judge 做独立验证和计时。

**为什么需要。** 反过来问：把 GPU 留给 agent 自己管会怎样？它要自己写调度器、自己跟同侪协调卡、自己在上下文里维护「谁在跑什么」——这些都与 kernel 无关，却要烧 token；而且它可能碰到评测文件与分数。把调度移出容器，三件事一起没了。Table 1 的 token 账就是这一步的反事实：删掉 coordinator 父会话贡献了近四成 output 的减少，uncached input 降 76.5%。

**怎么做。** GPU 后端支持本地裸金属、本地 Docker、远端 Slurm、远端 KCoral；judge 冻结只读。judge 与开发作业共用同一个调度器，所以开发作业与评测都在「干净的一张卡」上。

**代价。** 容器、调度器、judge 是额外的基础设施，而且要写对：Table 4 里失败 GPU 运行时从 14.3 分钟涨到 39.9 分钟——每次被浪费的 job 都是实打实的 GPU 时间。

![Figure 3：隔离执行](/img/kda-kernel-design-agents/img_7dbdd1a65097d31c101262cfb5d8915d4087327359ec6618975001702f5ceebb.png)

*图注：容器是 CPU-only、没有 GPU 的；`gpu-run` 把任意命令交给共享调度器「每个 job 租一张干净的卡」，`submit` 只送 kernel 文件给冻结只读的 judge；两条路径共用本地裸金属 / Docker / 远端 Slurm、KCoral 四类后端。*

### 组件 3：五阶段 judge

**是什么。** 每次提交按顺序过五道门，任何一道失败即停：Stage 0 静态检查（AST 与文件白名单）、Stage 1 冒烟测试、Stage 2 公开与压力套件、Stage 3 私有 holdout（秘密种子的输入，只回 pass/fail）、Stage 4 隔离计时（在干净卡上做 CUDA-graph replay，和同一张卡上现场重跑的 live baseline 比，把分数记进只读日志）。

**为什么需要。** 五道门各防一种失败：0–2 用详细错误日志帮 agent 调试；3 只回 pass/fail，让 agent 没法探清隐藏测试长什么样；4 防三种计时作弊——不预热直接计时、返回旧输出、把真正的计算藏到被计时的 graph 之外。

**怎么做。** Stage 4 的做法很具体：先在全新输入上跑一遍候选（挡输入缓存）；再把抓下来的输入 buffer 覆写成扰动值（挡「记住输入」）；然后重放同一张 CUDA graph（挡把计算挪出被计时区域）。计时是交错的 CUDA-graph replay，baseline 在同一张设备上重跑，避免跨设备或跨时间比。

**代价。** 阶段之间要真隔离（冻结的 judge 不能读写 agent 的文件），私有 holdout 与秘密种子必须真的与公开集不同分布。论文没有报告 holdout 的大小和构造方式，也没做形式验证（对照 GPUVerify 那类检查同步与 warp-specialized PTX 的工作）。

![Figure 4：五阶段 judge 与反馈粒度](/img/kda-kernel-design-agents/img_c55d080704d6970f38f487bf9136f7b14526dae9e9648ea52f2e8eef0863519b.png)

*图注：Stage 0–2（静态检查、冒烟、公开与压力）回详细错误与诊断；Stage 3 私有 holdout 只回 pass/fail；Stage 4 隔离计时给有效分数。*

### 组件 4：Humanize 上的两条外环与一条内环

**是什么。** 用 Python 程序驱动 coding-agent 的 CLI（Claude Code、Codex），不写静态 Markdown prompt。脚本控制回合之外的一切：模型、reasoning effort、权限、回合之间跑的确定性检查与只读 review gate、什么时候因时间 / 成本 / token 上限停下。回合之内，agent 照常用它自己的 CLI 读代码、profile、试想法。

**为什么需要。** 一次多小时的 kernel 优化里有很多机械步骤：从引擎里找该优化的算子、为它造可独立重放的任务、评测前逐阶段检查、跑完再回引擎里验证。这些步骤如果没有代码化的门，就得靠人在场，而人的注意力是稀缺的。

**怎么做（外环一：Engine→Kernel，定义）。** 三阶段：**pilot** 跑服务配置、采一小段 GPU trace，确认活跃代码路径、padding、真实输入 shape；**scan** 按算子接口聚合 GPU 时间、把可独立成任务的 kernel 与引擎级改动分开、在候选调用点试小样本 capture；**batch** 为选中的算子 capture 代表性输入、验证能脱离引擎单独重放、把每个目标打包成 baseline 能过 judge 的任务契约。每个阶段边界上换一个不同模型的只读 reviewer 检查输出，允许有限次修复。

**怎么做（内环：三种工作流）。** 同一个契约、同一个 judge 之上有三条内环：/goal 单会话，agent 说做完就停；Continue 一个长会话，每回合收到「continue」，上下文一路带下去；Ralph Loop 多会话，每轮是全新 session，拿回原任务、同一工作区。作者选 <span class="mark-entity">Ralph Loop</span>。理由分两半：单会话 /goal 常常提前收工（GPT-6.2 Sol 常在几十分钟内就「完成」）；Continue 用满预算，但不断增长的历史会把 agent 锚在过时的调试方向上。Ralph Loop 把对话历史全丢掉，只保留磁盘上的东西——已验证 kernel、profiling 日志、judge 分数。

**怎么做（外环二：Kernel→Engine，验证）。** 三阶段：**intake** 核对该候选的 judge 记录和文件 hash、静态检查 launch 安全、stream 使用与同步；**pilot** 把批准的 kernel 挂在默认关闭的 flag 后、用真实权重测多 rank 分发、数值同时对 stock 引擎与「按配方写的参考实现」、测 CUDA-graph replay 与 fallback 路径；**comparison** 在同一硬件、同一流量计划、同一 cache 设置下做 A/B，恢复 stock 路由，写出决策报告（verified / accept / reject / inconclusive），附可逆 diff 与回滚计划，交人签字。

**代价。** 每个阶段都要一个 reviewer 和一个人工签字的门；「最小人工决策」不等于零人工——8 天的 Muse Spark 战役里 654 个会话、2,022 次 commit、521 条人类消息，人还在环里，只是从「写 kernel」退到「做架构与验收决定」。

### 组件 5：按 GPU 代际维护的专家 skills

**是什么。** Agent Skills 开放格式：每个 skill 是一篇短 SKILL.md + 参考笔记 + 测量脚本。硬件 skill <span class="mark-entity">sm100-hardware</span> 覆盖 SM100（B200、GB200）与 SM103（B300、GB300），记录功率上限下的时钟、HBM 与 TMA 的传输上限、tcgen05 tensor-core 成本（按操作数位置）、tensor memory 与 shared memory 布局、epilogue staging、同步规则、可复用的探针脚本。Hopper 的 `sm90` 与下一代 Rubin 各有一份同模板的 skill。profiling skill `kernel-profiling` 由 kernel 专家写，四步：先设计流水线与每迭代周期预算；用 stall injection（注入参数化的空转延迟）定位关键路径；在真实条件下测 overlap 与时间（交错 CUDA-graph replay、真实随机输入、一致的 SM 时钟）；把目标锚到实测的硬件上限，接近就停。

**为什么需要。** 复杂算子（稀疏 / 低比特 attention、融合 MoE）卡在硬件知识上。另一个反事实来自 Table 4：把 1,550 页手册也挂上，结果全线变差——说明 skill 的作用不是「给知识」，而是「在正确的粒度上给知识」，按代际分开、按需要加载。

**怎么做。** 硬件 skill 来自两样东西：agent 写 kernel 时留下的开发日志，和为目标 GPU 跑的定向微基准。因为上限随代际变，每个代际一份，加载时只加载目标 GPU 的那份。

**代价。** 每代 GPU 都要重新测量、维护；skill 会随代际更替。论文自己也列了另一个代价：open-weight 模型用不好 skill（Table 3 里 GLM-5.4 四项全在 baseline 以下，DeepSeek 的 >1× 项数从 2 掉到 1）。

### 组件之间怎么连

一个 KDAttn forward 从引擎到合并的完整路径：

1. **Engine→Kernel** 在 SGLang 里 profile 到 KDAttn forward 是 GPU 时间大户，capture 代表性输入（真实 shape 与布局），打包契约——参考实现、shape/layout 边界、浮点 allclose 与相对 $L_2$ 判据；baseline（FlashKDA）先过 judge。
2. **内环**：agent 容器启动，加载 `sm100-hardware` 与 `kernel-profiling`；用 `gpu-run` 领一张 B300 做开发和 profiling；每轮结束用 `submit` 送候选。judge 0–2 阶段给详细错误（布局错、smem 超限），过 3 阶段只回 pass/fail，过 4 阶段得一个分数。
3. **Ralph Loop** 24 小时预算，每轮新建 session、同一工作区；磁盘上留着上轮接受过的 kernel 和失败日志。结束时取预算内「已接受的最好」——1.65×（/goal）→ 2.19×（Continue）→ 2.47×（Ralph）。
4. **Kernel→Engine**：intake（hash 与 launch 安全）→ pilot（真实权重、多 rank、数值对 stock 与参考、CUDA-graph replay）→ comparison（同卡同流量 A/B、恢复 stock 路由、报告与可逆 diff）；人签字后合入。
5. 合入 SGLang 后，跑 AgentX trace replay 的端到端 TPOT（c=1 与 c=8）。同一个算子族（KDAttn forward 等五个 attention kernel）在下一代的 Rubin 上，把 Blackwell 的硬件 skill 换成 Rubin 的：2.66× → 3.40×。

---

## 关键公式与推导

这篇论文没有定理。有三个把机制钉住的量化关系，第一个是分析者整理的形式化（原文 §3.1 用文字写）。

**任务契约的四件套（分析者整理）**

$$C=(f_{\text{ref}},\ \mathcal{W},\ \mathcal{B},\ \{c_o\}_{o\in O})$$

$f_{\text{ref}}$ 是参考实现，$\mathcal{W}$ 是代表性 workload 集合，$\mathcal{B}$ 是 shape 与 layout 的边界，$O$ 是输出张量的集合，$c_o$ 是每个输出 $o$ 的验收判据（浮点 allclose 或相对 $L_2$、离散索引 tie-aware topk recall、整数精确相等）。

> 人话：把「什么算对」写在 agent 改不到的四件套里，它就只能真的把 kernel 写对。

**一个任务的成绩怎么来**

$$\text{accept}(k)=\bigwedge_{s=0}^{4}\text{pass}_s(k),\qquad S(k)=\frac{T_{\text{base}}}{T_{\text{cand}}(k)},\qquad S^\star=\max_{k\in\mathcal{A}}S(k)$$

$k$ 是一次提交，$s$ 是 judge 的五个阶段，$T_{\text{cand}}$ 是 Stage 4 在干净卡上用 CUDA-graph replay 测的候选时间，$T_{\text{base}}$ 是同一张卡上现场重跑的 baseline 时间，$\mathcal{A}$ 是预算内通过全部五阶段的提交集合；$\mathcal{A}=\emptyset$ 时该臂在该任务没有分数（Table 3 里的破折号）。

> 人话：五道门是「与」关系，过不了就没分；报出来的数是多次提交里最好的那一个比值——它是最大值，会随预算上升。

**五个任务怎么合成一个数**

$$G=\left(\prod_{i=1}^{n}S_i^\star\right)^{1/n},\qquad \Delta\%=100\times\frac{G_{\text{on}}-G_{\text{off}}}{G_{\text{off}}}$$

$n$ 是任务数（Table 2 与 5 为 5，Table 3 为 4），$S_i^\star$ 是任务 $i$ 的最好成绩。附录 D 注明所有几何平均和百分比都从未取整的测量值计算。

> 人话：跨任务报一个数时用几何平均，一个 2.5× 和一个 0.6× 会互相抵消；技能、工作流带来的百分比也按同一口径算。

**Ralph Loop 的骨架（原文 Figure 5 的 Humanize 流程，节选）**

```python
while budget_remaining():        # 硬预算上限
    s = await agent.spawn()      # 全新 session，无对话历史
    await agent.run(task, session=s, env=ws)  # 同一 workspace
```

> 人话：每一轮都是新人接手同一张工作台——记忆没有，产物都在；能不能接着往下走，看的是磁盘上的 kernel 和分数，不是上下文。

---

## 4️⃣ 实验部分怎么读

### 实验设置

**硬件与模型。** 消融主要在 NVIDIA B300 / GB300（Table 1 是 4×GB300，Table 2 用 B300，Table 3 与 4 用单张 GB300，Table 5 用 Rubin）。端到端在 B300 集群（DeepSeek-V4.1-Flash 用 4×B300·FP4·TP4；GLM-5.3 用 8×B300·FP8·TP8；Kimi-K3.1 Pro 用 8×B300·FP4·TP8）与单张 RTX 5090（Qwen4-35B-A3B·FP4·TP1；MiniMax-H3 视频）。模型五个：Claude Opus 5.5、GPT-6.2 Sol 两个闭源，Kimi-K3.1 Pro、DeepSeek-V4.1-Flash、GLM-5.4 三个开放权重。

**预算与协议。** 内环消融（Table 2）：24 小时 active budget，Claude Opus 5.5 + CuTe DSL，不带 skills，五个 attention 任务。skills（Table 3）：单张 GB300，12 小时 Ralph Loop 预算，四个复杂算子，五个模型。手册对照（Table 4）：同 12 小时，GPT-6.2 Sol。Rubin（Table 5）：Claude Opus 5.5，12 小时完整阶段（MLA decode 延到 24 小时，四个任务从 12 小时的「代表形状」阶段继续）。基础设施（Table 1）：16 个从 SGLang 抓来的服务 kernel 并行，4×GB300，GPT-6.2 Sol，约一小时。端到端：回放 AgentX（SemiAnalysis, 2026）的 coding-agent trace，并发 c=1 与 c=8。

**基线。** 四个复杂算子的基线都在同一张卡上现场重跑：Sol-Attn 对 NVlabs/Sana 的公开 Triton + CuTe DSL SM100 实现；Qwen4 FP8 routed MoE 对 SGLang 的生产 FP8 MoE 路径（per-token group quant fp8 + FlashInfer trtllm fp8 block scale moe）；BLASST 对 TensorRT-LLM 的 CuTe DSL BLASST kernel（FlashInfer 0.7.1）；MXFP8 VC-Attention 对 Open-VC 的 FP8 实现。attention 消融的基线：KDAttn forward 对 FlashKDA，KDAttn / GDN2 backward 对 Flash Linear Attention 的 Triton 流水线，稀疏 MLA prefill / decode 对 SGLang 的 FlashMLA 路径。端到端基线是 stock SGLang。科学计算的基线是 cuFFT、FlashLib 0.4.0、GEMMul8（Ozaki scheme II）。

**指标。** 任务内：已接受的最好加速比（相对于现场重跑的基线），跨任务用几何平均。端到端：mean TPOT（毫秒，越低越好）与视频生成秒数。公共榜单：SOL-ExecBench 的 SOL-Score；GPU MODE 上的名次。Token 账分 output、uncached input、cached input 三项。

### 核心结果

**Q1：这套系统在真实引擎上值多少？**

| **设置** | **基线** | **KDA** | **差值** | **位置** |
|---|---|---|---|---|
| 五 attention 任务、24h、Claude Opus 5.5（CuTe DSL、无 skills） | /goal 3.10× | **Ralph Loop 3.53×**（Continue 3.38×） | +13.9% / +4.4% | Table 2 |
| 四复杂算子、12h、五模型 | 无 skills 最好 1.43× | **有 skills 最好 1.63×** | +13.5%（Claude 1.40→1.60；GPT 1.40→1.57） | Table 3 |
| 四算子、12h、GPT-6.2 Sol | skills 1.57× | **+Docs 1.43×** | −8.9% | Table 4 |
| 五 attention 任务、Rubin、Claude Opus 5.5 | Blackwell skill 3.79× | **Rubin skill 4.04×** | +6.7% | Table 5 |
| 16 kernel 并行 token 账（4×GB300、~1h） | direct 389.8M total | **289.0M** | −25.9%（uncached −76.5%，output −24.9%） | Table 1 |
| 端到端 LLM 服务 mean TPOT（B300） | SGLang | **1.13–1.42×** | | Figure 6 |
| Qwen4-35B-A3B 端到端（1×RTX 5090） | SGLang | **1.17× / 1.08×**（c=1 / c=8） | | Figure 6 |
| MiniMax-H3 视频（1×RTX 5090，864×480、124 帧、8 步） | SGLang 19.01 s | **14.89 s（dense）/ 13.75 s（sparse）** | 1.28× / 1.38× | Figure 6 |

**端到端的具体数（Figure 6）**：DeepSeek-V4.1-Flash 3.21→2.80 ms（c=1）与 3.64→3.22（c=8），GLM-5.3 7.57→5.33 与 8.95→6.73，Kimi-K3.1 Pro 8.89→7.03 与 13.82→11.84，Qwen4 18.64→15.98 与 26.83→24.96。加速比最高的是 GLM-5.3 的 c=1（1.42×），最低的是 Qwen4 的 c=8（1.08×）。

**竞赛与公共榜单**：Muse Spark Open Kernel Challenge 服务赛道第 1（2,000 多人参赛），816B MoE、8×H200、TP8/EP8 上 4.42× SGLang（公开集 4.12×，组织者私有三次重跑的中位数 4.42×）。MLSys'26 FlashInfer Contest 的全 agent 三条赛道分别是 Fused MoE 第 1、Sparse Attention 第 2、Gated DeltaNet 第 3；赛后 B200 上用官方 workload 与计时协议比 Agent-Assisted 赛道冠军的公开 kernel，几何平均 1.69×（GDN prefill 1.69×、FP8 融合 MoE 1.17×、DeepSeek 稀疏 attention 1.41×）。SOL-ExecBench B200 v1.1 四套集合 SOL-Score 0.7963 / 0.7921 / 0.8861 / 0.7962。GPU MODE 八张公开 Getting Started 榜里赢六张。科学计算八种任务在 B300 上 2.04–8.29×、在 RTX 5090 上 1.46–9.15×（99 对 task–workload）。53 个 PR 合入上游（SGLang 43、FlashInfer 5、Megatron-LM 4、cuDNN Frontend 1）。

**逐个任务看两张消融表。** Table 2 的五行（顺序为 /goal / Continue / Ralph）：KDAttn forward 1.65 / 2.19 / 2.47；KDAttn backward 4.34 / 4.55 / 5.03；GDN2 backward 6.95 / 6.76 / 6.97；MLA prefill 1.27 / 1.35 / 1.29；MLA decode 4.53 / 4.87 / 4.89。Ralph 在 4/5 个任务上最好；GDN2 backward 上 /goal 略胜（6.95 对 6.97），MLA prefill 上 Continue 最好（1.35 对 Ralph 的 1.29）。Table 3 的模型间落差很大：Claude 四个任务里 3 个超过 baseline（geomean 1.60），GPT 从 2/4 到 3/4（1.57），Kimi 维持 2/4（1.00），DeepSeek 从 2/4 掉到 1/4（Qwen4 MoE 上从 1.64 抬到 2.41，但 Sol-Attn 变成没有可接受提交），GLM-5.4 四项全在 baseline 以下。

![Figure 6：端到端加速](/img/kda-kernel-design-agents/img_d3793ad38c4cbfa89fd769cf5044553479b0299cd78db504ace00e9f1da8df4c.png)

*图注：左侧四个 LLM 服务面板是 AgentX trace 在 c=1 / c=8 下的 mean TPOT（毫秒，越低越好）；右侧 MiniMax-H3 视频生成（1×RTX 5090）从 SGLang 的 19.01 s 降到 dense 14.89 s（1.28×）与 sparse 13.75 s（1.38×）。*

**Muse Spark 的 8 天轨迹（附录 C / Figure 7）**：654 个顶层会话、2,022 次 commit、521 条人类消息，公开集吞吐从第 1 天的 3.42× 到第 8 天的 4.12×；四个里程碑是初始 KDA kernel（3.42×）→ 动态 MoE 负载均衡（第 4 天 3.73×）→ 逼近物理极限的 kernel（第 6 天 4.05×）→ zero-JIT / lazy-load（第 8 天 4.12×）。赛后放开了 400 KB 的 patch 限制、按完整 AgentX trace 调显存管理，48 用户吞吐从 6.1K 到 29.7K tok/s/GPU，p90 inter-token 延迟 48.0→13.8 ms。附录还落了四条「引擎级 skill」（engine-design / engine-profiling / engine-checklist / kernel-task-contract），来自三个反复踩到的坑：H200 700 W 板卡上限下多余的 stream 没有收益（按 batch 的动态 guest expert 把最忙 rank 的负载从 1.064 降到 1.008，吞吐 +4.2–7.2%）；冷启动的 JIT 与 cuBLASLt 懒加载被 agent 七次判为「<0.4% 影响」，而官方首次请求只有 64.8 tok/s（本地 253），一次 Triton 编译卡住 8 张卡 180 ms——零编译规则把编译次数从 13–18 降到 0、cuBLASLt 停顿从 14.2 s 降到 0.16 s；agent 把 Hopper 的 W4A16 MoE 按自己的实现判成「已到 81–88% 极限」，把搜索目标换成实测硬件上限后一天内从 3.91× 推到 4.05×。

![Figure 7：Muse Spark 八天优化轨迹](/img/kda-kernel-design-agents/img_510d0fea0927084d1c4c49f3f47706833813187e2593cde34e03adb647f86569.png)

*图注：纵轴为相对 SGLang 的吞吐倍率，横轴为战役推进天数；标注分别为初始 KDA kernel（第 1 天 3.42×）、动态 MoE 均衡（第 4 天 3.73×）、物理极限 kernel（第 6 天 4.05×）、zero-JIT / lazy-load（第 8 天 4.12×）。*

### 消融与公平性

**Table 1（基础设施）**：两臂同 16 个 kernel、同 4×GB300、约一小时、都过 16 项验收；差异是「一个父会话直接放 16 个子 agent 自己管 GPU」vs「隔离容器 + 共享调度」。省的是上下文：uncached input −76.5%、output −24.9%、cached input −24.5%、总 −25.9%。没报的是两臂各自的加速比（只说「可比」），也没报每臂有多少次被浪费的提交——「省 token 不是靠少干活换来」只剩「都过验收」这一句保证。

**Table 2（工作流）**：同一模型、同一 DSL、同一 24 小时、同一五个任务、无 skills。/goal 会提前停（作者举例 GPT-6.2 Sol 常几十分钟收工），所以 /goal 与另两臂的差距混了「预算用没用完」；Continue 用满预算且 3.38×，Ralph 在此基础上再 +4.4%——<span class="mark-strong">重置上下文这一因素是单独隔出来的那部分</span>。三臂各自用了多少 token 与轮次没有报告。

**Table 3（skills）**：同 12 小时、同卡、同四任务、同五个模型；baseline 同卡现场重跑。两点要打问号：① 两个 skill 一起开关，没有单独拆硬件与 profiling；② 每格是「预算内最好的已接受」，是最大值统计量，没有种子或方差。跨模型的「最好」1.43→1.63 是五个模型分别跑完后逐任务取最好，给的是「这一族模型的上限」，不是某个模型的可复现提升。

**Table 4（手册）**：同模型、同 12 小时，只加了 1,550 页 CUDA 指南与 PTX 手册。这个对照把「上下文膨胀」与「知识内容」混在一起（文档也占 token），但作者给了机制证据：PTX 手册被查 789 次 vs CUDA 指南 28 次；提交里的 inline PTX 块 92→118（+28.3%）；数值 / 一致性失败 12→32；失败 GPU 运行时 14.3→39.9 分钟（+179.5%）；头两小时已落后（1.21× 对 1.38×）。这些细节支持「过早进入低层 PTX 调优」的解释，不只是「文档太多」。

**Table 5（跨代）**：同五个任务、同基线、同 12 小时（MLA decode 24 小时，四个任务从 12 小时代表形状阶段继续），只换硬件 skill。加 <span class="mark-number">6.7%</span> 几何平均（3.79→4.04），但只跑了 Claude Opus 5.5 一个模型、单次；GDN2 backward 还降了 3.9%。

**端到端（Figure 6）**：基线是 stock SGLang 同卡；但 KDA 侧的加速把「定制融合 kernel」与「经 Kernel→Engine 合入的引擎改动」（sequence-parallel prefill、HiCache 写回、zero-JIT 等）捆在一起，论文没有把两者分开。

**竞赛与公共榜单**：4.42× 是组织者在私有输入上三次重跑的中位数（公开集 4.12×），且包含服务层改动；GPU MODE 只报了八张公开榜，34 张闭榜未报；科学计算用 99 对 task–workload、CUPTI 计时、cold L2、三次「基线–候选–基线」交错取中位数，这套口径是全文最干净的。

> [!ed-warning] 主结果的统计强度
> 每格是单次运行、预算内「已接受的最好」——最大值统计量，随预算单调上升，没有种子、没有误差条。Table 3 的 +13.5% 与 Table 5 的 +6.7%，都要按这个口径读。

### 训练细节

没有训练。模型是 API 调用（Claude Opus 5.5、GPT-6.2 Sol、Kimi-K3.1 Pro、DeepSeek-V4.1-Flash、GLM-5.4）；工具链是 Humanize 驱动的 coding-agent CLI（Claude Code、Codex）；agent 的权限与每回合预算由 Python 脚本设；profiling 用 ncu、nsys 与 SASS 分析。代码、工作流与 skill 文件已发布在 GitHub（NVlabs/kda）。没有报告的东西：每个模型跑几次、judge 的 holdout 规模、每次提交的 token 成本、GPU 总小时数。

---

## 5️⃣ 学术评价

**优点：**

1. <span class="mark-strong">把「弱测试会被 hack」从口号变成一次可核对的实验。</span> 3.74×→2.48×（把逐 token 逆 L2 范数换成期望常数）是全文最值钱的四句；五阶段 judge 的每道门都能对应到这个失败模式：0–2 给诊断、3 只给 pass/fail、4 用新输入 + 输入扰动 + 重放 CUDA graph 挡缓存与陈旧输出。这是「可验证的 agent 系统」里少见的、与具体攻击面对得上的设计。
2. <span class="mark-strong">消融比多数 agent 论文干净。</span> Table 2 的三步（3.10→3.38→3.53）把「用满预算」和「重置上下文」分开，这是全文最硬的一段因果证据；Table 1 的 token 账直接给出机制（近四成 output 来自删掉 coordinator），不是「我们的系统更省」。
3. **反向对照有机制证据。** Table 4 的「加手册变差」不只报 −8.9%，还给查词次数（789 vs 28）、PTX 块数、失败数、失败 GPU 时长、前两小时轨迹——「短 skill 好」这句话该配的证据都在。
4. **边界写在明面上。** 结论直接说两个开放问题（契约 / judge 是瓶颈；open-weight 模型用不好 skills）；Table 3 的破折号、GLM-5.4 的 0/4、DeepSeek 的倒退都留在表里。

**局限：**

1. <span class="mark-strong">主结果都是「预算内已接受的最好」且没有方差。</span> 单次运行、无种子、无置信区间，而 best-of-submissions 是最大值统计量，随预算单调上升。Table 3 的 <span class="mark-number">+13.5%</span> 与 Table 5 的 +6.7% 都建立在一格一个运行数上。
2. **skills 是捆绑的。** hardware skill 与 profiling skill 一起开或一起关，无法知道 1.43→1.63 是哪一半贡献的；「skills 让 frontier 模型更快」这句话缺一步分解。
3. **「跨代迁移」证据薄。** Table 5 只有 Claude Opus 5.5 一个模型、五个任务、单次，还有一项掉了 3.9%（GDN2 backward）。
4. **端到端加速的归因是混的。** TPOT 1.13–1.42× 来自融合 kernel + 引擎改动（sequence-parallel prefill、HiCache 写回、zero-JIT）一起，论文没报分解；4.42× 的竞赛成绩同样包含服务层改动。
5. **「recursive self-improvement」是叙事，不是测量。** 论文没有量过「kernel 快了之后省下多少 token 再投回优化」，也没有把人的介入量成小时；8 天战役里 521 条人类消息说明人还在环里。
6. **judge 的强度未知。** 私有 holdout 多大、怎么构造、与公开测试的分布差多少，都没写；形式验证也没做（对照 GPUVerify 那类对同步与 PTX 的静态检查）。

**分析者的待验证疑问：**

- Table 2 里 Ralph 比 Continue 多 4.4%，但两臂的 token 消耗没报。如果 Ralph 实际上多花钱（多轮重置＝多次重读任务、重新 profiling），那 +4.4% 是「更贵」不是「更好」。需要把 token 预算对齐后再看。
- skills 的收益有没有一部分是「提示里写了实测上限，于是提前停」——也就是省了搜索而不是指导了设计？要区分得看同一预算下「只给上限数字、不给方法」的对照，论文没做。
- open-weight 的失败是能力问题还是 skill 的格式问题？GLM-5.4 四项全在 baseline 以下，DeepSeek 在 Sol-Attn 上从 1.57× 变成无可接受提交——看起来不像「学不会」，更像「用错了」。
- 「预算内最好」与「多跑几次的均值」差多少？best-of-many 在预算上单调，只有报出每次提交的分数分布，读者才能判断差值的量级。

---

## 6️⃣ 局限与可扩展方向

1. **假设：Ralph Loop 的 +4.4% 来自重置而不是多花 token。** 改变：把 /goal 与 Continue 的总 token 预算提到与 Ralph 相同（按总 token 或总轮次配平），做同一组五任务；看 geomean 的差距是否缩到 1% 内。缩掉了，说明 Ralph 的收益是「花更多」而不是「重置」。
2. **假设：skills 的价值是知识，不是搜索剪枝。** 改变：无 skill 臂给 24 小时（对照有 skill 的 12 小时）；若 24 小时无 skill 追平 1.63，说明 skill 只是省时间；再看 Table 4 的失败模式能否复现。
3. **假设：私有 holdout 与公开测试确实不同分布。** 改变：把 Stage 3 去掉（只用公开测试）跑同 12 小时，比较「最好分数」与「Kernel→Engine 阶段的失败率」；若分数升、集成失败率也升，契约与 judge 是承重墙。
4. **假设：端到端增益主要来自 kernel。** 改变：只合 kernel、不合引擎改动，重测 TPOT；论文没报的分解应该能给出一个数。
5. **假设：硬件 skill 的迁移性是通用的。** 改变：在 Rubin 上对四个模型重复 Table 5，报种子与方差；并在 Hopper 上反向用 Rubin 的 skill，看是否同样掉分。

---

## 7️⃣ 最后总结

KDA 的价值是把三个稀缺品——可信的任务定义、可并行的执行环境、能带走的硬件知识——做成了系统，并用一组干净的 token 账与三步消融证明其中两条：上下文是并行 agent 的主要成本，多小时优化的收益来自重置而不是更长记忆。它的边界同样清楚：主结果是预算内取最大值、单次无方差；skills 是两件套无法拆分；端到端数字混合了 kernel 与引擎改动；「token → kernel → token」的闭环只是叙事，没有被测量。最该被同行接手的一步，是把 judge 的 holdout 构造与「契约如何被攻击」写成可复用的协议。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **三条经验对应三套机制：实现便宜、定义与评测稀缺 → 任务契约 + 隔离容器与共享 GPU 调度 + 五阶段 judge；人的注意力稀缺 → Humanize 上的 Engine→Kernel / Kernel→Engine 外环与 Ralph Loop 内环；专家知识值钱 → 按 GPU 代际维护的短 skills。**
>
> 2. **16 个 kernel 并行时 uncached input −76.5%、output −24.9%；Ralph Loop 每轮开新会话，24 小时把五个 attention 任务从 3.10× 抬到 3.53×；两个 skill 把跨模型最好从 1.43× 抬到 1.63×，加 1,550 页手册反跌到 1.43×。**
>
> 3. **端到端 TPOT 1.13–1.42×（B300）、Muse Spark 竞赛 4.42× SGLang、53 个 PR 合入上游；但每组数都是单次运行、预算内取最大，skills 两件套拆不开，端到端混合了 kernel 与引擎改动。**
