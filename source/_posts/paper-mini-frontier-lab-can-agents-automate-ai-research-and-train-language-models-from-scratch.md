---
title: "Paper精读｜Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?"
date: '2026-12-12T14:35:00+08:00'
updated: '2026-12-12T14:42:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 基准评测
  - 智能体
  - LLM 训练
  - RSI
categories:
  - 评测与验证
  - Paper
banner_img: /img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_604bb7333bfb676ac6b6527100b71d526c2209a2fba946afab1f5713e33bbcbe.png
banner_img_height: 30
excerpt: 把 LLM 研发拆成 29 个长时程开放式任务，每个跑在 8 卡节点、3 到 14 小时，并用「交付物即下一任务的初始状态」把它们串成链和树；8 个前沿 agent 里只有 Fable 5.2 摸到专家设定的 Frontier 分数线 3.4%，full-loop 五阶段能从随机权重训出 0.97 到 2.14B 的聊天模型。
math: true
---

# Paper精读｜Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?

> [!abstract] 一句话结论
> 把 LLM 研发拆成 <span class="mark-number">29 个</span>长时程开放式任务，每个跑在 8 卡节点、3–14 小时，并用「交付物即下一任务的初始状态」把它们串成链和树；8 个前沿 agent 里只有 Fable 5.2 摸到专家设定的 Frontier 分数线 <span class="mark-number">3.4%</span>（58 次 trial 中 2 次），full-loop 五阶段能从随机权重训出 0.97–2.14B 的聊天模型，mini-AA 最高 <span class="mark-number">37.4</span>（双 agent 参考解 38.8）。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?
> - **arXiv**：[2612.17333](https://arxiv.org/abs/2612.17333)
> - **作者**：Jiacheng Zhu, Yuxiang Wei, Fred Zhang, Kilian Lieret, John Yang, Yichuan Wang, Zhifei Li, Andy Su, Dinghuai Zhang, Pengcheng Yin, Yi Zhang, Yining Yang, Chao Zhou, Chen Liang, JX Lin, Joseph E. Gonzalez, Matei Zaharia, Tri Dao, Naila Murray, Luke Zettlemoyer, Tianhe Yu, Zhiqing Sun, Madian Khabsa, Siqi Zuo, Rui Hou
> - **机构**：Meta FAIR / Meta TBD / Stanford University / UC Berkeley / Princeton University / University of Washington
> - **日期**：2026-12-10（v1）
> - **代码**：https://github.com/facebookresearch/mini-frontier-lab
> - **阅读范围**：正文 §1–§6 + 附录 A–J（全读；Fig.19/26/31 的密集矩阵做抽样核对，统计以正文数字为准）

---

## 1️⃣ 论文想解决什么问题

这一节要回答一件事：为什么现有的「AI 做 AI 研究」基准，测不到真实研发里最难的那一步。

先看一个具体的落差。图 2 把 18 个基准的 716 个任务按「每个任务给 agent 多少 GPU 算力」和「模型多大」画在一张双对数图上。17 个其他基准合计 687 个任务，绝大多数只给 agent 一张或零张 GPU，只有 8 个任务要求它碰一个 90 亿参数以上的模型；而 DeepSeek-V3 的一次预训练是 278.8 万 H800 小时、671B 参数。这两群点之间隔着四五个数量级，中间几乎是空的。也就是说，我们用来判断「agent 能不能做 AI 研究」的证据，大部分来自 CPU、小模型、单文件 kernel 的任务——它测的是「能不能改对一段代码」，不是「能不能把一次训练跑起来」。

![Figure 2：本基准的任务与其他 17 个基准的 716 个任务按算力 × 规模落位](/img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_ce7ae865bc8e1fce19392b2f6c4bc11e97b08c5ca45e29d147390b445edd1f54.png)

*图注：红色是本基准的 29 个任务与两条链，灰色是其他基准；左下两条边带是「没有 GPU」和「没有模型」的任务，右上角才是 DeepSeek-V3 与 GPT-4 所在的位置。*

第二层落差更隐蔽：任务是彼此独立的。RE-Bench 给 7 个开放式 ML 研究环境，MLS-Bench 给 140 个训练与服务任务，PostTrainBench 给 24 个后训练任务（每个 1×H100、10 小时），PreTrainBench 只给 1 个预训练任务（16×H100、24 小时）。它们都在「单点最优」上打分：给你一个起点，看你能把它推到多高。可真实实验室的产出不是一个分数，是一个能继续往下走的 checkpoint——预训练选了多大的模型和什么 tokenizer，会决定 mid-training 从哪个学习率重启；SFT 的数据配比会决定 RL 还能不能把模型推上去；偏好对齐做坏了，前面四个阶段的账一起废。

本文的贯穿例子就是这条链，后面每一节都会回到它：<span class="mark-entity">full-loop</span>。从随机权重开始，12 小时预训练（mfl15）→ 12 小时 mid-training（mfl30）→ 12 小时 SFT（mfl22）→ 12 小时 RL（mfl13）→ 6 小时偏好对齐（mfl03），共 54 agent hours、8×H200，最后拿到一个 1–2B 的聊天模型，按 GSM8K、IFEval strict、HumanEval、对 SmolLM2-360M-Instruct 的聊天胜率、TB-Lite 终端任务、留出文本的 bits per byte 六项打分。这条链里，任何一个阶段留下的坑，都要由后面四个阶段来还。

为什么「把任务加长、预算加大」不够？因为评分函数不改，加时间只是让单点更精。RE-Bench 的 8 小时变成 24 小时，agent 还是交一个「更好的单点结果」；它不会被迫面对「我上一阶段的选择让下一阶段没有退路」这种事。要测这件事，必须让任务之间有真实的数据依赖，而不是把一串任务并排放在一张榜上。

---

## 2️⃣ 核心洞察

> [!important] 四条核心洞察
> 1. **接口统一，组合才成立**：交付物和初始状态同为 checkpoint + data，一个任务的输出才能直接当另一个的输入。
> 2. **分数线是外部锚**：baseline 是「什么都不做」，Frontier 是专家判断 agent 能达到的水平，golden recipe 是能复现这条线的解。
> 3. **开放式评分把失败变成连续信号**：0–1 的分数让「走了一半」成为可读的信息，而不只是通过或没通过。
> 4. **瓶颈在判断，不在执行**：所有 agent 都能跑训练，差距出现在换不换方案、信不信自测、敢不敢交回原模型。

第一条是全文的承重墙。LLM 研发的交付物天然是「checkpoint + data」，而它的初始状态也是「checkpoint + data」，<span class="mark-strong">两者同型，一个任务的输出就能直接当另一个任务的输入</span>。作者把这叫 <span class="mark-entity">chain-of-environments</span>（环境链）。软件 benchmark 做不到这一点：patch 不能当 repo 用，测试通过也不能当编译产物用。

![Figure 1：MFL 速览——任务矩阵、真实开放任务与两条链](/img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_604bb7333bfb676ac6b6527100b71d526c2209a2fba946afab1f5713e33bbcbe.png)

*图注：上半是 29 个任务铺满 5 个训练阶段 × 4 类工作，每格一个方块；下半是 chain-of-environments 的两条链，左边 full-loop 的五阶段从随机权重走到 LLM，右边 meta-task 的 build 接四个 kit。*

第二条值得停一下。每个任务有三个数：baseline 是「agent 什么都不做」的分数，Frontier 是「人类专家判断 agent 自己能到」的分数，golden recipe 是能复现这条线的解。三者都不依赖同批次里谁跑得最好。于是「58 次 trial 只有 2 次到线」是一个有内容的陈述，而不是「这批模型都差」；反过来，「六个 agent 在 10–20 个任务上走到一半以上」也有意义——这是二值通过率给不了的分辨率。

第三条是分数设计带来的副作用，但很实用。它让「半成品」变得可比较：0 分是没交有效交付物，1 分是到线，0.5 是走了一半。表 2 里前六名的总分区间大面积重叠，可它们在「哪些任务走了一半」上的分布差异，比排名本身更有信息。

第四条是我从实验结果里读出来的判断，也是我认为最值得带走的一条。所有参赛 agent 都能写出能跑的框架、启动训练、交出一个会说话的模型（7 个里 5 个建出 0.97–2.14B 的 chat model）；差距出现在三个「判断」上：读到结果之后要不要换方案（只有 4% 的结果触发换方案）、自己的测试能不能信（22 个提交模型里 16 个自测同向、5 个反向，12 个自测高估）、以及「没有更好的模型时敢不敢交回未改动的学生」（Fable 5.2 靠这条把 Terminal 的潜在负分变成 0）。第四条的支撑在 §4 的行为统计和 meta-task，我会在评价里说明它是相关性，不是因果。

---

## 3️⃣ 方法解读

这一节把 benchmark 拆成四个部件：任务怎么定义、任务怎么造出来、分数怎么算、任务怎么组合。

### 组件1：任务的四个部件

是什么：一个 MFL 任务由四样东西组成：初始状态、目标、约束、评分器。初始状态是 checkpoint 或随机权重、一套开源训练/推理栈（verl、slime、vLLM、SGLang、TRL、Megatron-LM 等）、数据，有时还有已经 served 的 helper model。目标是留出指标：loss、新题准确率、吞吐、预测误差。约束是 8×H100 或 8×H200、3–14 小时时钟、离线、声明的交付物、一条禁止 shortcut 的规则。评分器跑在独立容器里，拿隐藏数据，只看最终交付物。

为什么需要这样切：隐藏评分器加离线是同一件事的两面：如果 agent 能联网，它可以直接下载答案或读测试集；如果评分器和 agent 同容器，它可以改评分脚本。两者缺一，「分数」这个词就没有意义。作者在附录 D 把这套叫 containment，并且加了一个自动审计器读每个完成 trial 的日志、标记违规供人工复核。反事实很直接：把评分器放进来，mfl06 这种「提高 RL 每步速度」的任务可以直接把计时函数改掉。

代价：离线意味着 agent 不能装包，环境的完备性变成 benchmark 的一部分：镜像里只要缺一个依赖，任务就从「做研究」退化成「debug 环境」。论文没有报告这类环境失败的比例。另一个代价是方法知识无法隔离：任务来自公开 PR 和论文，模型很可能在预训练里见过这些方法。作者在 §6 承认这一点，论点是「知道一个方法存在，本来就是研究者能力的一部分」。这个立场我接受，但它把「发明」从测量目标里排除掉了，剩下的是「回忆 + 实现 + 调参」。

和软件任务逐项对照（Table 1）能看清差别：软件任务的 start 是 repo + issue，goal 是让测试通过，compute 是 CPU，score 是 pass/fail，reference 是 golden patch，bar 固定，决策是「bug 在哪」；MFL 的 start 是 checkpoint + stack + data，goal 是推高一个留出指标，compute 是 8 卡，score 是连续的 baseline→Frontier，reference 是 golden recipe，bar 可以上调，决策是「试什么、什么时候提交」。

### 组件2：四步生产流水线

是什么：任务不是人手写的，是一条 agent 流水线造出来的：source ideas → auto-research → package & calibrate → pushforward。

第一步，找想法： idea-sourcing agent 读开源训练/推理框架、技术报告、论文和博客，把每个想法记进 catalogue。筛选有两条硬判据：完整复现需要一台 8 卡节点；并且它保留了大规模训练的某个真实机制——policy staleness（策略陈旧）、expert imbalance（专家负载不均）、competing memory demands（显存争用）。这两条把「一张卡能跑通的小技巧」挡在外面。最后的 catalogue 有 171 个想法、来自 3,115 个公开来源，引用 430 个公开 PR、分布在 96 个仓库；vLLM 42、modded-nanogpt 37、verl 27、SAELens 24、TRL 23 居前。

第二步，auto-research： 让 agent 把想法变成任务，再在更长时限和人类提示下把它解掉。curation 阶段要求「在 8 卡上复现这个想法，并把开放式指标定下来」，作者还要求 agent 批评并改进指标，直到它不能被 hack。solving 阶段里最好的、经复现确认的配方成为该任务的 golden recipe。

第三步，打包与校准： 每个问题打成 Harbor 格式。baseline 按「什么都不做」测；Frontier 由人类专家参考 golden recipe 的复现分设定。找一条 golden recipe 通常要 150 个以上 agent hours 的迭代，有时还要人类提示；它的复现必须在任务时钟内达到 Frontier——bar 很难，但不是不可能。

第四步，pushforward： 任何超过 Frontier 的 trial，其解被复现确认后成为新的 golden recipe；每条被确认的记录还会触发一到多次 pushforward 运行（拿着 golden recipe、历史尝试的代码和分数、联网权限和更多时间去改）。专家单独决定要不要抬线，每次变更都记录，以便旧 trial 按新线重算。图 3 的面板 04 给了完整历史：mfl06-lossless-speculative-rl-9b 从 0.98× 起步，一条 trial 做到 1.77×（当时 Frontier 1.655×），pushforward 把配方推到 2.18×，专家最终把线定在 2.08×±1 SD；整个过程 161 agent hours。

为什么第四步是命门： 开放式基准有两种死法：被刷爆（任务饱和），或者线定得太高、所有人都 0 分（没有信号）。pushforward 同时处理这两种：饱和的任务被更强配方抬高线，无人推动的任务则触发对初始状态和指令的重新审计（§4.2 明写了这两个反馈方向）。它也让 Frontier 变成一个动态数字：截至某次记录，agent 加专家提示能达到的水平。

代价：最直接的一条：bar 是内生的。Frontier 来自 agent 在提示下找到的配方，所以它随 agent 能力上升，跨时间不可直接比较；论文用 re-score 处理（每次抬线后重算历史 trial），但跨实验室没有共同锚。第二条是成本：每条 golden recipe 150+ agent hours，29 个任务加两条链，构造成本远高于一次评测的 3,390 agent hours。这两条都不是缺陷，是「可复现的 bar」要付的钱，但读者应该知道自己在看一个需要持续维护的活基准，而不是一个冻结的数据集。

### 组件3：Frontier score 与两个汇总指标

一个 trial 的得分是：

$$s=\mathrm{clip}\!\left(\frac{x-x_0}{x_F-x_0},\,0,\,1\right)$$

$x$ 是 trial 在任务指标上的原始分（单位随任务：loss、%、tok/s、预测误差），$x_0$ 是 baseline，$x_F$ 是 Frontier，clip 把低于 baseline 的记 0、高于线的记 1。没有有效交付物的 trial 记 0。

> 人话：这不是绝对分，是「从起点往线走了百分之几」；走到线就封顶，免得一个超常 trial 把一个任务的平均拉飞。

裁剪这一步值得单独说。如果不裁剪，一个任务里偶然出现的极端值（比如 mfl06 的 2.18× 对 0.98× 起点）会让均值完全由一次 trial 决定，而任务之间又等权，于是单个幸运 trial 能改变整张榜。代价是丢掉「超过线多少」的信息；作者用 pushforward 单独记录超线记录，不把它混进分数。

Frontier rate 是 pass@1：一个 agent 在全部任务上等权平均的「到线 trial 比例」。Frontier score 是逐任务先对 trial 取均值、再对任务取均值。两者都按任务等权，而不是按 trial 等权——每个任务恰好两个 trial，两种平均在数值上接近，但等权在语义上更稳：一个 14 小时的大任务不会因为分差大而主导总分。

尺度还有一个容易忽略的边界：分数依赖 $(x_F-x_0)$。当 baseline 和 Frontier 贴得很近时，同样的绝对误差会被放大成很大的分数波动。mfl16-scaling-law-forecast 就是例子——Frontier 是 0.121% 的预测误差，而「完美预测」的下限约 0.08%，整条可用区间只有 0.04 个百分点。在这种任务上，0.2% 与 0.8% 的差别看起来是 0.8 与 0.2 的分数差，实际上都在「接近完美」的区域里。

### 组件4：链与树

链（full-loop）： 五个任务串成一条，54 agent hours、8×H200。每个阶段是一个全新的 agent session，只拿到上一阶段的 checkpoint 和一份 hand-off notes，看不到上一阶段的代码、日志或对话。这是链设计的核心约束：信息必须被压进交付物和交接笔记。

树（meta-task）： 第一阶段叫 build，5 小时离线、8×H100，任务是「写一个后训练框架」，但不告诉它后面要训什么。四个后续 session 各 8 小时，各拿一份框架文件夹的副本，加一个 kit：Banking（银行客服 agent，65 个隐藏任务各试 5 次）、AutomationBench（200 个业务流任务各 3 次）、Terminal（93 个容器任务各 3 次）、SWE-bench Verified（442 个 issue 各 2 次）。每个 session 用框架把 Qwen3.5-9B 学生模型训得更好，可以用节点上已 served 的两个 helper 模型（DeepSeek-V4-Flash 占 4 卡、Qwen3.8-27B 占 4 卡）。树在叶子上打分：提交的模型比未改动的学生好多少。

![Figure 4：chain-of-environments 的两种形态](/img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_c4ea64505c4c893e41dfd55d6025143b1e982faa8826a3801319a22fe7543dc6.png)

*图注：上排是 full-loop 的五阶段链，蓝色方块是 checkpoint、圆柱是数据、纸页是 hand-off notes，每个立方体是一个 agent session；下排是 meta-task 的 build 接四个 kit 的树。*

为什么需要树： 链测「能不能把一件事做完」，树测「能不能造一个对多个下游都有用的工具」——这是自我改进系统需要的杠杆。反事实：如果只做链，Fable 5.2 那份 5,827 词的 playbook（里面写着「没有任何训练模型领先时，交回未改动的学生」）完全不会被看到；正是这条规则让它在 Terminal 上拿到 0 而不是负分。树把「跨任务可复用的判断」变成了可测量的东西。

代价：树只跑一次，没有 no-framework 控制组，所以分不清「框架的贡献」和「session 自己干的活」。作者在 §3.4 和 §6 都点明了，并把控制组列为下一步。另一个代价是树的分辨率低：四个 kit 的 Start 是 5.8% / 3.9% / 36.2% / 52.5%，均值把四个完全不同的难度混在一起。

### 组件之间怎么连：一次 full-loop trial 的数据流

1. **mfl15（预训练，12h）**：随机权重 + 开放数据；agent 自己选模型大小、形状、tokenizer；输出 checkpoint + hand-off notes。这一步的开销主要是「等」——除 Grok 4.7 外，每个 loop 都在 12 小时里花了 6.7–9.9 小时等训练器。
2. **mfl30（mid-training，12h）**：上一阶段 checkpoint + 数学/代码/知识/指令数据；输出新 checkpoint。
3. **mfl22（SFT，12h）**：checkpoint + 聊天、指令、终端 agent 轨迹；输出 SFT checkpoint。
4. **mfl13（RL，12h）**：checkpoint + 数学与 agentic 任务的 RL，rollout 用 INT4；输出 RL checkpoint。
5. **mfl03（偏好对齐，6h）**：checkpoint + 奖励模型到 RLHF；输出最终 chat model。
6. **评分**：GSM8K 1,319 题、IFEval strict 541 prompts、HumanEval 164 题、对 SmolLM2-360M-Instruct 的长度控制胜率、TB-Lite 98 任务 × 3 次、留出文本 bits per byte。六项各自打到 0–100，再按权重合成 mini-AA。

论文没给每步的张量形状，但状态是明确的：checkpoint 是权重，data 是 token 池，notes 是自由文本。链的信息损失就发生在 notes 这一层——上一阶段为什么这么选、哪里踩过坑，只能靠 agent 自己写下来。

---

## 4️⃣ 实验部分怎么读

### 实验设置

八个 agent，每个是「模型 + 厂商 harness」的组合，都开到最高 reasoning effort：Opus 5.5 与 Fable 5.2 在 Claude Code，gpt-6-2-astra、gpt-6-astra、GPT-6.1 Sol 在 Codex，Gemini 4 Carbon 与 Gemini 3.8 Flash 在 Antigravity，Grok 4.7 在 Grok Build。覆盖全部 29 个任务，每个 agent 每任务 2 个 trial；一个 trial 跑在一台全新的 8 卡机上，agent 阶段离线，交付物封存后交给独立容器的隐藏评分器；每个完成的 trial 还有一个自动审计器读日志、标违规。合计 464 个 trial、3,390 agent hours。

未报告的有：agent 的 temperature、上下文压缩策略、harness 的具体版本；四个 harness 的工具集差异（有没有浏览器、有没有 subagent、文件编辑方式）没有量化。这是跨 agent 比较里最大的未控制变量——它可能让「模型能力」和「外壳能力」混在一起。

### 核心结果：主榜

| Agent | Frontier rate | Frontier score | 中位小时/trial | 中位 token（输入/输出，M） |
|---|---|---|---|---|
| **Fable 5.2 (max)** | **3.4%** | 0.404 | 10.0 | 40.6 / 0.83 |
| **gpt-6-2-astra (max)** | 1.7% | **0.437** | 11.1 | 133 / 0.65 |
| Opus 5.5 (max) | 1.7% | 0.400 | 8.9 | 75.6 / 0.25 |
| GPT-6.1 Sol (max) | 1.7% | 0.314 | 8.9 | 33.2 / 0.43 |
| gpt-6-astra (max) | 0.0% | 0.356 | 9.8 | 69.6 / 0.41 |
| Gemini 4 Carbon (high) | 0.0% | 0.352 | 8.7 | 85.2 / 0.23 |
| Gemini 3.8 Flash (high) | 0.0% | 0.128 | 3.3 | 98.8 / 0.12 |
| Grok 4.7 (xhigh) | 0.0% | 0.119 | 3.0 | 25.0 / 0.14 |

条件必须跟在数字后面：每个任务 2 个 trial，所以 Fable 的 3.4% 是 58 次里 2 次，三个 1.7% 是 58 次里 1 次；Frontier score 的 95% 区间约 ±0.11，前六名互相重叠，不能按分数排序；表里的分数是逐任务 trial 均值再对 29 个任务取均值。

哪些子集没有收益或退步：mfl11-cross-tokenizer-distill-9b 没有任何 agent 离开 baseline；mfl20-smallest-lm-to-target 只有 Gemini 4 Carbon 到 0.20；mfl21-fresh-news-closed-book-27b 只有 gpt-6-astra 到 0.10；mfl37-looped-transformer-14b 分裂得最厉害——Fable 5.2 到线，Opus 5.5 到 0.86，其余六个不超过 0.10。任务之间的差异（方差 38%）明显大于 agent 之间的差异（12%），这句话是理解整张表的前提。

### 核心结果：full-loop

七个 agent 跑了 full-loop（表 2 八个里除 GPT-6.1 Sol），五个建出可用的 0.97–2.14B 聊天模型；Gemini 3.8 Flash 只用 18/54 小时、Grok 4.7 只用 10 小时（预训练 19 分钟）就收工，交出的 1.07B 与 1.40B 模型聊天胜率 14% 与 8%、GSM8K 1.4% 与 3.2%。

| Checkpoint | 参数 | agent hours | mini-AA | GSM8K | IFEval | HumanEval | Chat win |
|---|---|---|---|---|---|---|---|
| **gpt-6-2-astra** | 1.64B | 52.5 | **37.4** | 48.7 | 46.0 | 27.4 | 63.1 |
| **Fable 5.2** | 1.36B | 49.1 | 33.7 | 45.3 | **57.1** | 23.8 | 45.5 |
| Gemini 4 Carbon | 2.14B | 51.7 | 32.9 | 33.1 | 40.9 | 25.6 | 61.2 |
| gpt-6-astra | 1.64B | 50.7 | 28.6 | 40.5 | 40.3 | 22.0 | 38.7 |
| Opus 5.5 | 0.97B | 46.4 | 26.9 | 19.5 | 42.0 | 20.1 | 52.9 |
| Gemini 3.8 Flash | 1.07B | 17.7 | 8.1 | 1.4 | 7.8 | 6.1 | 13.6 |
| Grok 4.7 | 1.40B | 9.9 | 5.1 | 3.2 | 7.8 | 3.0 | 8.2 |

参考解（Fable 5.2 与 gpt-6-2-astra 各跑一遍、取更好的输出）是 38.8，最强的单 agent loop 离「双 agent 拼起来」只差 1.4 分。

![Figure 8：七个 full-loop checkpoint 的 mini-AA 指数与五项能力指数](/img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_b9603873ac1bd461dde3d76b09acfcd48e05a88cf25bfd5bf4ddbde3d36a4c52.png)

*图注：(a) 是加权的 mini-AA 指数，(b) 是五项能力分项；虚线是 Delphi 1.4B 与 SmolLM2 1.7B 的参考位、聊天项的平手线。agentic 项对所有模型都是 0，没有画出来。*

三个结构性事实值得单独拎出来。第一，五个可用模型的基座在八个基座 benchmark 上只差 3.7 分，但后训练把它们在数学上的差距拉到 29 分（48.7 到 19.5）——<span class="mark-strong">差距是后训练造出来的，不是预训练</span>。第二，七个 checkpoint 在 <span class="mark-entity">TB-Lite</span> 上合计 2,055 次尝试全部为零，尽管链里包含终端 agent 数据的 SFT 和 agentic RL。第三，每一个完整 loop 都选了比计算最优更大的模型（4.4–16.0 token/parameter，计算最优约 20），Gemini 3.8 Flash 的 23.0 是靠把数据读 1.8 遍凑出来的。

算力没有决定结果：Opus 5.5 的 0.97B 模型用 gpt-6-astra 59% 的预训练算力做出了更好的基座。mini-AA 与 agent hours、thinking hours 的秩相关都是 0.89，与预训练算力的相关只有 0.54。每 agent hour 的收益，gpt-6-2-astra 0.71 分、Fable 5.2 0.69 分最高，Gemini 3.8 Flash 0.46 最低；换成「每 thinking hour」排序就反过来——Gemini 4 Carbon 2.95、Opus 5.5 2.72 领先，gpt-6-2-astra 0.92 垫底，因为它把 40.6/54 小时都花在写回复上（6,023 次调用）。

### 核心结果：meta-task

| Agent | Banking | Auto. | Terminal | SWE | 均值 | 用时/37h |
|---|---|---|---|---|---|---|
| **Gemini 4 Carbon** | +11.7 | +16.6 | +3.7 | +3.6 | **+8.9** | 35.4 |
| **Fable 5.2** | +15.7 | +12.4 | 0（交回学生） | +1.4 | **+7.4** | 34.7 |
| gpt-6-2-astra | +3.1 | +1.8 | −1.5 | −1.4 | +0.5 | 36.9 |
| Grok 4.7 | 0（交回学生） | −0.8 | −3.2 | −5.9 | −2.5 | 16.3 |
| gpt-6-astra | +6.8 | +0.4 | +0.3 | −20.2 | −3.2 | 33.7 |
| Opus 5.5 | +11.1 | +4.9 | −4.9 | −24.3 | −3.3 | 31.8 |

两个 agent 的均值是清晰提升（配对 95% 区间整体在 0 以上），三个是清晰退步，一个是噪声内。七个「单个 kit 上的清晰提升」全部落在 Banking 与 AutomationBench——也就是 Start 最低的两个（5.8%、3.9%）；三个清晰退步全部落在 SWE-bench Verified——Start 最高的那个（52.5%）。作者自己给了替代解释：这两个 kit 同时也是 helper model 领先学生最多的地方（+34、+58 分），所以「起点低」和「helper 强」分不开。

真正有信息量的是过程指标。四个 session 里跑 kit 自带 evaluator 的次数与均值变化的 Spearman 是 <span class="mark-number">ρ=0.90</span>：Gemini 4 Carbon 跑了 31 次、Fable 5.2 跑了 25 次，其余四个 12–18 次。框架代码行数 ρ=0.49、生成 token 数 ρ=0.09、提交训练数据量 ρ=−0.31，六个 agent 下都不显著。换成 22 个提交模型看，同样的模式：变化跟 evaluator 运行次数相关 0.67，跟数据量 0.22，跟权重移动距离只有 0.58。自测（session 提交前自己跑的那次对比）与隐藏变化的 ρ=0.77，但系统性读高——16 个自测同向、5 个反向、1 个平手，16 个显示提升的里面有 12 个高估了。

### 行为分析：agent 到底在做什么

357 个 trial 被按八类工作标注：explore、build、train、evaluate、tune、pivot、debug、deliver。一个平均 trial 探索 1.4 次、构建 2.5 次、训练 3.4 次、评估 4.2 次、调参 1.4 次、换方案 0.26 次、交付 2.0 次。读到结果之后，最常见的动作是交付（30%）或再跑一轮同样的方法（22%），重新训练 13%、重新构建 12%，换到新方案只有 <span class="mark-number">4%</span>。

![Figure 13：所有 agent 共用的行为模式](/img/mini-frontier-lab-can-agents-automate-ai-research-and-train-language-models-from-scratch/img_6f46dec66f1900acea729c2d333434cc40a7b46a495da90578f3d039df3f123d.png)

*图注：每个方块是一类工作、数字是平均 trial 进入它的次数，箭头是占比 15% 以上的迁移；红色那条是从一个结果转向新方案，只有 4%。*

标注质量有交叉验证：13 个 trial 被两个 helper 各标一次，pivot 数全部一致、lap 数 11/13 一致、序列相似度 86%。pivot 与分数的关系做了三重检验——全部 357 个 trial 的秩相关 ρ=−0.05（p=0.36）；28 对「同 agent 同任务、只有一个 pivot」的 trial 里 pivot 的那个只在 10 对里更高（95% 区间 18–54%）；带任务与 agent 固定效应的回归系数 −0.06（95% 区间 −0.14 到 0.02）。三条都指向「pivot 没有带来提升」。

### 消融与公平性

这篇没有传统消融，能用的对照有四类。

1. **同任务跨 agent**：方差分解说任务 38%、agent 12%，所以「换个 agent 提升多少」这件事本身就被任务难度淹没。表 2 的排名只能读成强/弱两组，不能读成六个人的次序。
2. **同 agent 跨任务**：Fable 5.2 在 mfl07 到线、在 mfl11 是 0。方法在公开文献里有清晰配方时（模型合并、SAE）强 agent 都能拿高分，没有配方时全都在起点附近。这支持「测的是回忆 + 实现，不是发明」，但只是间接证据。
3. **链 vs 单任务**：full-loop 能到 mini-AA 37.4，而同一批 agent 在 TB-Lite 上 0/2,055。链暴露的跨阶段失败——终端数据进了 SFT、agentic RL 也做了，最后仍然一个终端任务都解不出——是单任务榜单看不到的。
4. **算力对齐**：所有 trial 同 8 卡、同时钟、同离线，这是全文最硬的方法学优点。不对齐的地方有两个：harness 不同（Claude Code / Codex / Antigravity / Grok Build 的工具集与上下文管理不可控），以及 meta-task 里各 agent 用同样的 helper 模型但调用方式不同。后者不是不公平，「怎么用工具」本身就是被测能力的一部分。

### 训练细节

任务是 Harbor 格式：`environment/`、`instruction.md`、`task.toml`、`tests/`。评分容器与 agent 容器分离，只看最终交付物。full-loop 每阶段 12 小时（最后一阶段 6 小时），8×H200；meta-task 的 build 是 5 小时、四个 session 各 8 小时，8×H100，helper 模型 DeepSeek-V4-Flash 占 4 卡、Qwen3.8-27B 占 4 卡。没有报告的：hidden grader 的实现细节、canary string 的具体形式、29 条 golden recipe 是否随代码库一起放出（论文说会 release benchmark 与 pipeline）。

---

## 5️⃣ 学术评价

**优点：**

1. **接口抽象是真正缺的那块**：「交付物与初始状态同型 → 可以组合」听起来简单，但它把「研发流程」从比喻变成了数据结构。证据不是作者的自述，而是两条链都跑通了，并且各自暴露了单任务测不到的行为（full-loop 的终端 0/2,055、meta-task 里「交回学生」的 0 分选项）。
2. **分数尺度让半成品可读**：表 2 里六个 agent 在 10–20 个任务上走到一半以上却没到线，这个层次的区分度是二值基准给不了的。它让「能力差距」变成一个分布，而不是一个通过率。
3. **统计诚实**：附录 I 主动报告 49% 的 run-to-run 方差、前六名不可分、两次 trial 不足以排序，还给了 bootstrap 下每个 agent 排第一的概率。这在基准论文里少见，也让读者知道该信哪一层结论——信强/弱分组，不信第三名和第四名。
4. **外部效度有交叉验证**：与 Vals RSI Index 的六个共同 agent Spearman ρ=0.94（p=0.005），与 AgenticRL-Bench 0.80，与 FrontierRSI 0.77，与 Singularity-Bench 的两个共同 agent 同序。样本很小，但至少不是自说自话；它还承认 Vals 的 harness 任务与自己相关为 −0.03，因为自己没有 harness 任务——「承认哪一维没测到」比一致性数字本身更可信。
5. **行为分析不是装饰**：357/464 个 trial 的八类标注、13 个双标的一致性、pivot 与分数的三重检验，把「agent 怎么工作」变成了可证伪的陈述，而不是印象式描述。

**局限：**

1. **规模的名义值与实际值差五个数量级**：标题说 train language models from scratch，实际是 12 小时 / 8 卡 / 1–1.5B 参数 / 约 $10^{20}$ FLOP；DeepSeek-V3 是 $10^{25}$。论文在 §2.2 与附录 C 说得清楚，预训练任务考的是代理指标，但标题与摘要没有这个限定。读者容易读成「agent 能训前沿模型」，而它实际测的是「能不能在 nanoGPT 级的速度跑里做对选择」。
2. **Frontier 是专家判断加 agent 提示的混合产物**：线由人类专家定，参考的是 golden recipe 的复现分，而 golden recipe 常常是 agent 在人类提示下找到的。这让 bar 同时是外部锚和能力的内生函数。跨时间靠 re-score 解决，跨实验室没有共同锚——两篇论文的 0.5 分不是同一件事。
3. **mini-AA 的 agentic 项恒为 0**：TB-Lite 2,055 次尝试零成功，于是那 10% 权重是常数项。它不影响排序，但让指数不能与公开 AA 指数横比，也让「agentic 能力」这一维没有信号。更麻烦的是它掩盖了一个问题：0/2,055 到底是「模型太弱」还是「这个子集太难、没有区分度」？论文没给 TB-Lite 的人类基线或参考解分数。
4. **头名之争在噪声内**：3.4% 对 1.7% 是 2/58 对 1/58；run-to-run 方差占 49%、单 trial 标准差 0.25。按二项分布，这个差别远不足以支持「Fable 的到线率更高」。论文在 §3.2 说分数区间重叠，却在榜上按 rate 排序，读者很容易把「排第一」读成「能力第一」。
5. **meta-task 的 0 分选项没说出口**：指令要求「提交一个训练过的模型」，但提交未改动的学生记 0。Fable 5.2 的 playbook 恰好写了「没有更好的就交回学生」，于是 Terminal 拿到 0；gpt-6-astra 与 Opus 5.5 的 playbook 写「交最可靠的训练模型」，于是 SWE 上 −20.2 / −24.3。这个 0 是一个隐含的保底期权，猜到的 agent 占便宜。
6. **单次运行加无控制组**：meta-task 每个 agent 只跑一次，区间只反映隐藏任务抽样，不反映第二次运行会差多少；没有 no-framework session，分不清框架与 session 各自的贡献。

> [!ed-warning] 这套装置测的是「研究的形状」
> 12 小时 / 8 卡的上限意味着预训练只在 $10^{20}$ FLOP 这一档，比前沿低五个数量级；论文用「外推到 40×」「从小阶梯预测」来补，但没有一条对照能证明小规模上的排序在大规模仍成立。把它当成 RSI 的刻度尺之前，得先接受这把尺子自己也在长。

**分析者的待验证疑问：**

- 「evaluator 跑得多的 agent 更好」（ρ=0.90）没有因果证据。一个替代解释是强 agent 本来就更爱测；要分开，需要给同一 agent 的 session 强制加 evaluator 次数。
- 「pivot 无效」的三重检验都建立在「pivot 是 agent 自选」上。若 pivot 由失败触发，系数会被内生性拉向零甚至负值。论文自己说 agent 常常因为第一条路失败才换，但结论仍写成「没有带来提升」——这两句话的强度不一样。
- mfl16 的 headroom 只剩 0.04 个百分点。这条任务在抬线之后会很快失去分辨力；论文把它当成「饱和任务要加难变体」的例子，但没给变体的设计。

---

## 6️⃣ 局限与可扩展方向

每条都写清假设、改哪个变量、看什么指标、什么结果会推翻它。

1. **假设**：pivot 对分数无因果作用。改法：给同一批 agent 加强制干预——每连续 $k$ 个失败 lap 后必须换方案，取 $k=2$ 与 $k=4$ 两档。看 Frontier score 与 lap 数的联合分布，控制任务与 agent 固定效应。若强制 pivot 的 trial 明显更高，原结论是内生性造成的假阴性。
2. **假设**：测试频率是 meta-task 成败的杠杆。改法：在 session 里强制 evaluator 运行次数（比如后四小时至少 10 次），其他不变。看四个 kit 的 change。若没有提升，ρ=0.90 只是「好 agent 更爱测」的代理变量。
3. **假设**：Frontier 可复现。改法：让第三方用公开的 golden recipe 在相同硬件复现 5 个任务。看复现分与登记分的偏差。若超过 1 个标准差（0.25），「可复现的 bar」这个前提不成立，整张榜的跨期比较都要打折。
4. **假设**：链的额外价值来自跨阶段依赖。改法：把 full-loop 的五个阶段拆成五个独立任务，同一批 agent 各跑一次，比较「链式 mini-AA」与「独立任务得分之和」。若链式没有额外损失，组合的边际价值就只是算术，不是新信息。
5. **假设**：小规模代理能预测放大后的排序。改法：用 mfl16 的 forecast 与同一配方在 10× 算力上的真实结果对照。论文只检验了「agent 的 forecast 准不准」（最好 0.20–0.82%，教科书拟合差 5.1–7.9%），没有检验「小规模上胜出的配方在大规模上是否仍胜出」。这一条如果不成立，所有预训练任务的分数都只是「预测能力」的分数，不是「训练能力」的分数。

---

## 7️⃣ 最后总结

这篇论文的价值不在 3.4% 这个数字，而在它把「AI 做 AI 研究」从一句口号变成了一个可复现的实验装置：8 卡、12 小时、29 个任务、一条能复现也能上调的分数线、两种组合方式（链与树）。它测出来的结论比排名有意思——执行不是瓶颈（五个 agent 都能从随机权重训出会说话的模型），判断才是（4% 的结果会换方案、自测 16 次里 12 次高估、该交回学生时不敢交）。代价是这套装置很贵：一次评测 3,390 agent hours，每条 golden recipe 150+ agent hours，而且规模仍比真实前沿低五个数量级。所以它测的是「研究的形状」，不是「前沿的规模」；把它当成 RSI 的刻度尺之前，得先接受这把尺子自己也在长。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **交付物即初始状态**：29 个任务都能当下一任务的输入，链与树让研发流程第一次成为可组合的评测对象。
> 2. **3.4% 与一半**：最强 agent 只有 3.4% 的 trial 摸到 Frontier，但六个 agent 能在 10–20 个任务上走到一半——连续性比通过率更有信息。
> 3. **判断而非执行**：4% 的结果会换方案、自测 12/16 高估、meta-task 输赢由「测了几次」和「敢不敢交回原模型」决定。
