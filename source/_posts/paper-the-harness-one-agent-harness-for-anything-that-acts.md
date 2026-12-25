---
title: 'Paper精读｜The Harness: One Agent Harness for Anything that Acts'
date: '2026-12-25T13:50:00+08:00'
updated: '2026-12-25T13:50:00+08:00'
tags:
- Paper精读
- Agent
- 具身智能
categories:
- 智能体与Harness
- Paper
banner_img: /img/the-harness-one-agent-harness-for-anything-that-acts/img_cf3301f8531dc3b303669b92bd12aef9ccacc67216c486e6e05ca83756e553c4.png
banner_img_height: 30
paper_reading: true
excerpt: 把从像素行动重拆为三层控制栈：语言模型写程序、程序调有界技能、模型写的守卫每步反应、固定 shield 只拒绝；Fast 在 RoboDojo 42 任务上 39.59 对 33.95、OSWorld 361 任务 59.4% 对 46.4%，编译技能程序的 Max 在 34 个非 Open 任务上到 72.12 Score / 64.58% SR，但不是在线 agent 也不是消融对照。
math: true
---

# Paper精读｜The Harness: One Agent Harness for Anything that Acts

> [!abstract] 一句话结论
> <span class="mark-strong">把"从像素行动"重新拆成三层控制栈：语言模型只写程序，程序组合有界技能，守卫每步反应，底下是一块只拒绝的固定 shield；决策按代码 → 学习策略 → 语言模型的代价顺序分配。</span>Fast 在 RoboDojo 42 个任务上到 <span class="mark-number">39.59 Score</span>（Simate-beta 单独 33.95），在 OSWorld 361 个任务上 <span class="mark-number">59.4%</span> 成功（GUI-Owl-1.5-32B 单独 46.4%）；编译技能程序的 Max 在 34 个非 Open 任务上到 <span class="mark-number">72.12 Score / 64.58% SR</span>、运行时零 LLM 调用，但它不是消融对照，也不是在线 agent 的成绩。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：The Harness: One Agent Harness for Anything that Acts
> - **arXiv**：2612.39739v1（2026-12-23）
> - **链接**：[https://arxiv.org/abs/2612.39739](https://arxiv.org/abs/2612.39739)
> - **代码**：[https://github.com/EvolvingLMMs-Lab/the-harness](https://github.com/EvolvingLMMs-Lab/the-harness)
> - **作者**：Sihan Xu, Zilin Wang, Hui Shen, Zhengjie Xu, Weiyang Jin, Yuwei Niu, Ye Li, Jiechen Zhang, Yinpei Dai, Yunhao Luo, Wenhao Chai, Xuweiyi Chen, Ziwei Liu, Stella X. Yu
> - **机构**：University of Michigan / Nanyang Technological University / EPFL / Princeton University / University of Virginia / LMMs-Lab
> - **日期**：2026-12-23
> - **阅读范围**：正文 §1–§6 + 附录 A–Q（实验协议、部署设置、低层 API、消融配置、逐任务表、Minecraft 细节、成本口径）

---

## 论文分类标注

- **研究类型**：Agent 系统与平台论文（harness 架构 + 仿真/桌面/游戏评测），不引入新训练算法
- **领域归属**：LLM Agent > 具身与 computer-use agent > 分层控制与工具运行时
- **方法学标签**：程序化策略、有界执行、反应层守卫、固定安全 shield、配置化平台、冻结经验库
- **贡献落点**：agent runtime / 编排 / 工具与技能接口（不是评测协议，也不是训练方法）
- **与笔记库的关系**：与 EnvHarness、HarnessX、LongHorizon-Harness、Harness-of-Harness 同属"harness 作为系统层"的谱系；本文把 harness 的契约具体到控制频率与拒绝语义

---

## 1️⃣ 论文想解决什么问题

这一节要回答：为什么"从像素行动"的两条路会在同一个地方互补地摔倒。

第一条路是训一个端到端动作模型：机器人上的 VLA（vision-language-action model，视觉—语言—动作模型）、桌面上把截图映射到点击和击键的 GUI 动作模型。它们快、便宜、在训练分布里很准，但技能边界就是训练数据的边界。第二条路是把前沿基础模型放进循环、每个动作都问它一次。它见得多，但每一步纠正都要等一次模型调用。

论文用 RoboDojo 的两组数字把这种互补失败摆出来：一个让前沿模型直接选末端目标的系统（RoboProbe，GPT-6-Astra）在开放式任务上领先所有训练出来的策略，但在 precision 任务上只有 <span class="mark-number">12.7</span>、long-horizon 上只有 21.5，同期最强训练策略分别是 43.0 和 57.8；它在实体机器人上的评测还因为反复发出不安全动作被叫停。电脑那一侧反过来：训练过的 GUI 模型一秒内出动作，却只在自己训过的应用和任务里有效；前沿模型每点一次都付一次调用、几秒延迟和一份账单。

作者对这个分工有一个明确解释：<span class="mark-strong">这不是模型能力问题，是控制架构问题</span>。控制论早有分层：决策层决定做什么，序列层执行技能，反应层以高频闭环校正。让基础模型选每一个动作，等于把三层压进决策层，每次纠正都要等模型回话；训练出来的动作模型没有决策层，技能在训练数据尽头就停了；古典分层系统够稳却不通用，因为每层的程序都是工程师写的。新的条件是：前沿模型已经是能用的 coding agent，站在最上面的 agent 可以**写**下面几层要跑的程序与守卫，并在代码够不着的地方调用一个学习到的策略。

贯穿全文的例子是 <span class="mark-entity">RoboDojo</span> 的 `arrange_largest_number`：看四块数字牌（8、0、1、5），把它们排到垫子上组成最大的数 8510。训练出来的策略读不出牌面数字，前沿模型读得出却不太会摆——这条任务天然要求分工：模型读数字、写一段定位程序，剩下的摆放整个交给 VLA。这个例子在方法部分会走完整流程，在实验部分能对上分数。

![Figure 2：四种控制分工的对比](/img/the-harness-one-agent-harness-for-anything-that-acts/img_cf3301f8531dc3b303669b92bd12aef9ccacc67216c486e6e05ca83756e553c4.png)

*图注：四种"谁来决定"。(a) 策略单独跑：LLM never；(b) LLM 直接行动：每次动作都调用，学不到技能；(c) 固定技能词汇表：(d) The Harness 只在事件上问模型，同时保留学习技能、能组合新行为、能不经 LLM 反应（图下半是每条方案在一个 episode 里谁在决策的分段条）。*

> [!ed-quote] 作者的判断
> 训练出来的动作模型没有决策层，前沿模型则把三层都压成了决策层；两者的失败互为镜像。

---

## 2️⃣ 核心洞察

> [!important] 四条核心洞察
> 1. **分层的依据是决策频率，不是模块划分。** guard 判定 0.006 ms、跟随控制器 1.8 ms/帧、控制周期 40 ms，而一次模型决策的中位数是 34.2 s。
> 2. **决策按代价排序：代码 → 学习策略 → 语言模型。** 事件先给当前程序的 handler，handler 解决不了才升级给模型。
> 3. **同一个模型，换 harness 就是换策略。** 策略写成 $\pi=(M,H)$：$M$ 权重永不更新，$H$ 决定什么时候问它、允许它做什么、它的决定怎么变成命令。
> 4. **学习必须在评测前冻结。** 经验库有内容哈希，配置加载后库变了，运行时直接拒绝开局；评测过程中绝不自适应。

三条核心洞察的份量在这一节里先交代：第一层靠 0.006 ms / 1.8 ms / 40 ms / 34.2 s 这组数字站住——把"要不要停"留给模型，等于让一个 40 ms 的闭环等 34 秒，三层存在的意义是让每个问题由能以那个速度回答的层来回答。后面三条各自对应方法里的一段机制。

![Figure 1：The Harness 的总体结构](/img/the-harness-one-agent-harness-for-anything-that-acts/img_fd1126f5a2b66035002467e0264eeb4c7b750c2f7f6c571de8e043de64e1f3a2.png)

*图注：左侧是配置给定的部分（模型与技能、固定 shield），右侧是模型写的部分（程序、守卫与控制器），中间是三层栈；底部同一套栈实例化到机器人、电脑和游戏。*

---

## 3️⃣ 方法解读

### 组件 1：三层控制栈与有界执行

**是什么。** 把"一个 policy 走一个 episode"重定义为三层：上层在决策点写程序（回合开始、程序结束、有事件上报到顶层时）；中层是程序组合的有界执行；底层是每个控制步都跑的反应层。一次有界执行是一个五元组：

$$e = (\sigma,\ \theta,\ T,\ \Omega,\ \varphi)$$

$\sigma$ 是技能，$\theta$ 是参数，$T$ 是秒数上限，$\Omega$ 是作用域（机器人上一块工作区；电脑上一个应用、一个目录或一组域名），$\varphi$ 是提前结束的谓词。

> 人话：每次调用技能都带四道保险——多久、在哪、何时停；越过任何一条，它带着一个事件退回来，而不是无声地走下去。

**为什么需要。** 没有 $T$ 和 $\Omega$，模型写错一个循环就能把回合耗光、或在任务目录之外乱动；没有 $\varphi$，技能只能跑完固定时长，看到"已经放好了"也停不下来。没有事件就没有归因：程序不知道一次执行为什么结束，就不知道该重试、换技能还是上报。

**怎么做。** 每次有界执行结束都产出一个事件（completed、predicate satisfied、timeout、scope exit、guard triggered、policy stalled、command rejected）加一条 trace。事件先给当前程序的 handler（`on(event, handler)`，不查模型），没有 handler 能解决才进入下一次决策点的历史 $h_k$：指令、最近图像、重新测量的状态报告、以前的程序与 trace、未解决的事件。

**代价。** 多了一层协议要维护；每个技能都要实现 scope/T/predicate 的语义；程序出错要通过事件系统才被看见。作者接受这个代价，换的是"每一个决定都由能以那个速度做决定的层来做"。

### 组件 2：程序、三类技能与路由

**是什么。** 程序是普通 Python，把有界执行串起来并注册 handler。技能有三个来源：解析式技能（机器人上分割、指点、标定投影、抓取规划、逆运动学、避障运动规划；电脑上 shell、文件与应用接口、accessibility tree 查询、GUI grounding）、学习技能（`run_policy` 把任意一个被服务的 VLA、world-action model 或 GUI 动作模型当作有界执行来跑；`predict_future` 问 world-action model 某候选动作的结果）、agent 自己写的技能（回合中定义，或加进技能库）。

**为什么需要。** 解析式技能覆盖"经典方法就能稳定做对"的部分，学习技能补"很难编程"的部分（比如从任意桌面乱局里抓起一个碗），agent 写的技能补"任务特有、一次性"的部分。三者都在同一个执行模型里，路由才能只按能力描述走。

**怎么做。** 每个学习策略带一份能力描述：哪类任务做得可靠、哪类部分做、哪类根本不行——描述里绝不出现 benchmark 任务名。第一个程序据此三选一：整个任务交给策略（A）、交给策略后自己收尾（C）、只用自己的技能（B）。运行时把这批分工**按指令文本**强制住，不看任务名：VLA 是在整任务、从起始位姿、用任务自己的指令上训的，所以"新鲜一跑"只允许从起始位姿开始，手臂停滞就结束；计数按压、缺数字或运算符、把数字牌排成最大数、把指定物体抬 10 cm、按类别分拣静物，这些"它读不了"的任务留给代码，选反了会被改回来。交出去的那个程序单元用掉整回合剩余的墙钟时间（最多 5400 s），其他程序单元只给 1800 s；GUI 动作模型收到一个子目标（比如填完一个对话框），步数预算用完或屏幕不再变化就停。`arrange_largest_number` 正好落在这条规则上：`locate` 读牌面属于"代码能读的"，摆放属于"交给策略的"。

**代价。** 能力描述本身有成本：每个新策略都要在开发回合上量出"可靠 / 部分 / 不行"的边界，而这份描述就是路由依据，写得含糊就会选错路。交给策略之后"后续动作被拒绝"是个硬约束，程序必须提前想清楚谁收尾。

### 组件 3：反应层——模型写的守卫与控制器

**是什么。** 每个控制步都会跑、由模型写的代码层。API 是 `when(predicate, action)`（动作可以是 stop、hold、open_gripper，或抛一个事件）、`watch(signal, low, high)`（信号出范围就抛事件）、`run_controller(fn, hz)`（模型写的反馈控制器，比如朝移动物体做视觉伺服）。

**为什么需要。** 这是整篇论文最核心的赌注：如果所有"每步校正"都要问模型，闭环周期就被模型延迟锁死。附录 D 的实测把差距摆清楚了：guard 判定 0.006 ms、跟随控制器 1.8 ms/帧、控制周期 40 ms、一次模型决策中位数 34.2 s。在 `general_pickup` 上脚本化地让张开的夹爪从物体上方 10 cm 一路降到桌面下 3 cm：有 guard（下行停止就停臂）时 9 个布局全部在接触后两拍内结束；没有 guard 时 10 个布局全部跑到技能报"手臂被卡"，中位数晚 14 拍（0.56 s），结束时关节误差 0.07–0.24 rad。

**怎么做。** 这层代码必须是观测与自身状态的纯函数：不得查模型、不得读写文件、不得联网，每拍 20 ms 内跑完，违反就停机器人并抛 `REACTIVE_FAULT`。这条限制把反应层的响应时间锁在控制周期内（40 ms），而不是模型延迟内。

**代价。** 模型写的代码在无人监督下运行，限时和 shield 只能限制它的影响范围，写坏的控制器照样能浪费一个回合；20 ms 的预算也限制了这层能算多复杂的东西。

> [!ed-warning] 这一层的证据缺口
> RoboDojo 的默认 agent 一个 guard 都没写：136 个全系统回合里 handler 没有解决过任何事件、verifier 每回合只被调用 0.1 次。所以主表的机器人增益不能用来说明反应层的贡献（作者自己把它列成 Finding 2）。

### 组件 4：固定安全 shield

**是什么。** 一块**非学习、不可改**的检查器，跑在 worker 里、在运行模型代码的进程之外，对每个命令做通过 / 拒绝判断，不管命令来自哪一层。

**为什么需要。** 前三层都是模型写的，模型会写错，策略也会发出离谱动作。shield 是唯一不由内容生成方控制的层。作者在这里做了一个我认为对的取舍：**只拒绝，不改写**。

**怎么做。** 机器人上拒绝的是"只可能是 bug"或"做了就回不去"的命令：格式错的命令、关节位置超限、末端出工作区、以及从一个被接受的命令到下一个命令的跳变超过一个控制周期内任何真实运动都做不出的量（这个 embodiment 的配置是 0.3 rad / 0.25 m）。电脑上拒绝屏幕外的输入、任务目录外的删除、改系统设置、发消息或支付、导航到允许域名之外。被拒绝的命令以原因事件结束这次执行，其余命令原样通过。

**代价。** 为什么不顺手把速度、加速度上限也管了？消融给了答案：一个同时强制速度/加速度界的 shield 把 G0.5 单独跑从 46.4 压到 17.1（七个开发任务），因为学习策略的动作分布本来就不符合这套界；只拒绝的 shield 下它跑 47.2。机器人没有力传感，接触力不在检查范围里——作者在局限里明说。

### 组件 5：配置即接口，与冻结的经验库

**是什么。** 平台把"跑什么"全部变成配置文件：模型文件绑定 program writer / 图像问答 / verifier 三个角色；服务清单把一个学习策略、world-action model、感知模型或 MCP 工具变成一个技能（XPolicyLab 50 多个机器人策略，任意一个加一份文件就成 `run_policy`）；embodiment profile 配机器人或电脑的 worker、技能和 shield；worker adapter 接 benchmark，把评测藏在 worker 里、对 agent 不可见。每次运行记录解析后的配置和内容哈希。

**为什么需要。** 换模型、换策略、换环境若都要改代码，"同一个 harness 跑任何东西"就只是口号。附录 L 的账：加一个语言模型 1 个文件 4–7 行；加一个学习策略 1 个文件 20–55 行；加 benchmark 2 个文件 360 行；加"电脑"这整类新 embodiment 14 个文件 1187 行，共享 harness 0 行。

**怎么做（学习侧）。** 开发回合里，每回合之后反思步骤最多提一个候选（≤600 字的 note、≤1200 字的 memory、一个技能、一个 guard/controller），候选只在其他开发种子上涨分才进库；库由内容哈希标识，配置加载后库变了运行时拒绝开局。论文里的实际结果极克制：三轮每轮最多验两个候选，18 个候选只留了 1 条 note。

**代价。** 这套协议把学习限制在"能被小样本验证的离散条目"上，不能改模型、做不了连续优化；好处是任何进库的东西都能被单独归因。

### 组件之间怎么连

一回合的完整路径：

1. 指令 $\ell$ 进来，上层拿 $h_1$（指令 + 最近图像 + 重新测量的状态）做第一次决策，写程序 $p_1$。
2. 程序的第一条动作一般是 `start(strategy, kind)`，从策略的能力描述里选 A/B/C；之后每个 `run_policy` / `locate` / `pick` 都变成一次有界执行 $e$，带着 $\sigma,\theta,T,\Omega,\varphi$ 下到中层。
3. 中层每 40 ms 一拍：反应层评估当前活跃的 guard、算控制器输出，把命令交给 shield。接受就执行，拒绝就结束这次执行，带原因事件返回。
4. 执行结束（不论哪种原因）产生事件 + trace；事件先给本程序 handler，解决了就继续，没解决就回到上层、成为 $h_k$ 的一部分，触发下一次 $p_k$。
5. 回合结束 `finish()`，双臂回到起始位姿；下一回合从新 kernel、新工作区开始。

把 `arrange_largest_number` 放进去：$h_1$ 里是指令和相机图，第一次 LLM 调用写 `obs = get_observation(); loc = locate(obs, "blue number 8; blue number 0; ...")`（读牌面，走解析式技能），第二次调用写 `start("C", "arrange the number tiles in order on the pad to form the largest number")`（交给 <span class="mark-entity">Simate-β</span>，策略跑到回合结束）；两次调用、0.002 美元，时间线上是 LLM 7 s → code 12 s → LLM 21 s → Simate-β 21 s（Figure 3）。

![Figure 3：两步模型调用解一个 RoboDojo 回合](/img/the-harness-one-agent-harness-for-anything-that-acts/img_abf9ebf1c607e469ebc7bf1d590febdf48ce5ffde42493b14e09b1920e402077.png)

*图注：`arrange_largest_number` 上两次模型调用就够。第一次读四个数字（圈是 `locate` 找到的牌），第二次用 strategy C 把任务交给 Simate-β；下方 "Who decides" 条把模型时间、代码时间、策略时间分开（仿真在模型调用期间暂停）。*

数据形状也具体：机器人 25 Hz 控制周期、14 维关节向量、3 路 RGB（头部 + 左右腕）、每回合最多 30 次模型调用、单回合 5400 s；电脑是截图（评测时不给 accessibility tree）、最多 30 次调用、单次模型调用 120 s 超时。

---

## 关键公式与推导

这篇论文没有定理，但有三个把结构钉住的式子，值得逐一看清。

**策略的分解**（§3.1）：

$$\pi = (M,\ H)$$

$M$ 是预训练基础模型，权重从不更新；$H$ 是 harness，决定什么时候问 $M$、允许它做什么、它的决定怎么变成命令。论文原话：两个用同一个模型的 harness 策略之间的一切差异，包括动作接口、技能、反应行为、记忆，都属于 $H$。

> 人话：发动机不换，换的是变速箱和方向盘；论文说所有能改的东西都在变速箱这一侧。

**一次执行的五元组**（§3.1）：

$$e = (\sigma,\ \theta,\ T,\ \Omega,\ \varphi)$$

$\sigma$ 技能，$\theta$ 参数，$T$ 最大秒数，$\Omega$ 作用域，$\varphi$ 提前终止谓词。执行结束时一定带一个事件（completed / predicate satisfied / timeout / scope exit / guard triggered / policy stalled / command rejected）和一条 trace。

> 人话：把"技能"拆成可审计的五个字段——谁、带什么参数、多久、在哪、何时停；缺了字段，一次执行既结束不了也说不清为什么结束。

**决策点的转移**（§3.2）：

$$p_k = M(h_k),\qquad h_k = (\ell,\ \text{recent images},\ \text{re-measured state},\ \{p_j,\ \text{trace}_j\}_{j<k},\ U_k)$$

$k$ 是决策点序号，$\ell$ 是指令，$U_k$ 是还没被 handler 解决的事件集合。模型每次返回一个程序 $p_k$，不是单个动作。

> 人话：模型只在"程序写完了"或"有事件没人管"时被叫到；它给的是下一步怎么做的一段代码，不是一个动作。

事件升级规则写在 §3.2 的正文里：若存在能解决 $e$ 的 handler，就在当前层解决；否则 $e$ 进入 $U_k$，随下一次决策上报给 $M$。这条规则保证事件不会无声消失，也不会每件小事都惊动模型。

---

## 4️⃣ 实验部分怎么读

### 实验设置

**Benchmarks。** <span class="mark-entity">RoboDojo</span>：42 个仿真双臂任务，五个能力维度——Generalization 12、Precision 8、Long-Horizon 8、Memory 6、Open 8；每任务 50 回合，报 Score（过程奖励均值缩放到 100）与 SR（成功率），按维度不加权平均。<span class="mark-entity">OSWorld</span>-Verified：361 个桌面任务（20 个开发 + 341 个 held-out），按域分层，排除服务器够不到的网站；OSWorld 2.1 加长桌面任务、部分给分。Minecraft：Java 1.16.1（Easy），未见过的种子，空背包。

**协议。** 每个配置评测前冻结、记内容哈希。agent 只拿 benchmark 官方 client 给的东西：RoboDojo 上是指令、相机图像、关节位置、末端位姿和上一个夹爪命令（无深度、无任务名、无步数上限、无任务文件、无成功检查器、无种子、无 sim 状态）；OSWorld 上是指令 + 截图（无 accessibility tree）。每回合从新 kernel / 工作区开始，电脑从新 VM 或容器开始。对比配置跑同一批 layout；经验库在 pack 0 的 layout 上长、在 pack 1 上评。**每个配置只跑一次。**

**预算。** Fast：DeepSeek V4.1 Flash（medium effort）跑所有模型角色 + Simate-beta 公开 checkpoint；GUI 策略 GUI-Owl-1.5-32B；每回合 30 次模型调用；单回合 5400 s，单个程序单元 1800 s（交给策略的那个单元除外）。Max：<span class="mark-entity">HarnessTree</span>（ARX-X5）打包编译好的 Python 技能程序 + 外部 SAM 3 HTTP 服务 + 14 维关节控制，无 VLA checkpoint，运行时零 LLM 调用；只在 34 个非 Open 任务上、seed 3、单次评。

**基线。** 主基线是它包住的那个学习策略在同协议下单独跑（RoboDojo 上 Simate-beta 的 2026-10-14 leaderboard；OSWorld 上 GUI-Owl-1.5-32B）；第二个基线是语言模型直接行动（RoboDojo 上 RoboProbe 直控；OSWorld 上自己的 prompt agent）。

### 核心结果

**Q1：harness 有没有超过它包住的策略，代价是多少？**

| **设置** | **基线（单独跑）** | **The Harness** | **差值** | **位置** |
|---|---|---|---|---|
| RoboDojo Fast（42 任务 5 维）Score / SR | 33.95 / 27.96 | **39.59 / 33.54** | +5.64 | Table 4 / 15 |
| RoboDojo Max（34 个非 Open，seed 3）Score / SR | – | **72.12 / 64.58%** | 对 Fast 同 34 任务的 45.35 / 37.95 | Table 5 |
| OSWorld Fast 成功率（361 任务） | 46.40%（GUI-Owl） | **59.36%** | +12.96 pp | Table 4 |
| OSWorld 2.1 Fast Score（95.2 次调用、0.05 美元） | 1.2（策略）/ 3.42（LM） | **9.6** | +8.4 | Table 4 |
| Minecraft（Java 1.16.1 Easy） | – | **46:02 通关、0 死、0 指令** | – | Table 6 |

Fast 的开销是每回合 3.3 次模型调用、0.006 美元。按维度拆：Generalization 35.09→36.69，Precision 34.35→37.02，Long-Horizon 57.84→59.81，Memory 33.33→**47.89**，Open 9.12→**16.54**——增益几乎全部来自 Memory 和 Open 两维，前三维各只涨 1.6–2.7。逐任务看：12 个任务更高、30 个持平、<span class="mark-strong">0 个更低</span>（Table 17），平均每任务 +4.8；涨得最多的是策略"读不了"的任务：`press_by_number` 0.67→88，`solve_equation` 0→46，`arrange_largest_number` 11.40→25.30，`general_pickup` 49.33→58。

Max 按维度：Generalization 67.57 / 62.33%，Precision 72.22 / **69.25%**（超过人类遥操的 68.06 / 64.00%），Long-Horizon 74.12 / 52.75%，Memory 74.55 / 74.00%；4 维均值 72.12 / 64.58%（按任务不加权 71.44 / 63.8%）。Generalization 的 Standard vs Random 拆分是 75.25 / 70.00% 对 59.90 / 54.67%——同一个 Max，把场景随机化就掉 <span class="mark-number">15.35 分</span>。

**Minecraft。** 从 49 条笔记、12 个技能（中途长出第 13 个）、20 节点反射行为树出发，Claude Fable 5.2（medium）在未见种子上 46 分 02 秒通关，0 死、0 游戏指令，共 128 次模型调用、14.40 美元。模型回复中位 2.25 s（均值 3.58、最大 23.75），模型写的程序在 94.0% 的游戏时间里都在跑，模型自己在回复的时间占 15.1%（有重叠）；行为树按中位 47 ms 的周期跑了 58,829 拍（目标 50 ms，只有 113 拍迟到），触发 33 次（占游戏时间 2.3%、64.6 s）：18 次 eat、7 次 e_fball、4 次 melee、3 次 shot、1 次 end；条件到动作的中位延迟 <span class="mark-number">0.001 s</span>。受控危险试验（Table 7，每种 10 次）：空树 0/50 存活；手写树 23/50；长出来的树 39/50（摔落 10/10、敌对生物 9/10、龙息 10/10、溺水 10/10；岩浆对三者都是 0/10）。

![Figure 7：Minecraft 完整通关与反射躲避](/img/the-harness-one-agent-harness-for-anything-that-acts/img_7e605864333f0af57a84b1d287d86f8f3a9684860b1b6cc2d4f096a07d8e6dd1.png)

*图注：(a) 六帧通关序列：2:37 铁工具、11:00 进下界、24:30 烈焰棒、43:48 末地传送门、45:20 末影龙战、46:15 击杀；(b) 44:56 龙战里 `e_fball` 在 0.001 s 内察觉火球与龙息并闪避，随后把控制权交回运行中的程序。*

![Figure 6：RoboDojo 总览对比](/img/the-harness-one-agent-harness-for-anything-that-acts/img_eb56085b514b8a27b4944a91503de813a2b3cb7e0b4e21a59ef5bdfbbbc58f3f.png)

*图注：Fast（39.59，每回合 0.006 美元）比 Simate-β 高 5.64，与 Anthropic 自报的 Claude Opus 5.5（39.4）持平；Max（72.12，34 个非 Open 任务、64.58% SR、0 次运行时 LLM 调用）超过 Fable 5.2 的 64.9，接近人类遥操的 80.42。Max 为 seed 3、4 维非 Open 平均，Open 任务待补。*

### 消融与公平性

**接口梯子（Table 8，Fast 的消融；8 个 RoboDojo 对比任务，不是 Max）。**

| **配置** | **有学习策略** | **RoboDojo（8 任务）** | **OSWorld（361）** | **OSWorld 2.1** |
|---|---|---|---|---|
| L1 策略单独跑 | ✓ | 41.6 | 46.4 | 1.2 |
| R0 LM 直接行动 | ✗ | 2.99 | 34.0 | 3.4 |
| R1 固定技能词汇表，每调用一步 | ✓ | 28.2 | – | – |
| R2 程序，无学习技能 | ✗ | 10.7 | 56.6 | 12.3 |
| R4 全系统（Fast） | ✓ | 46.0 | 59.4 | 11.7 |

这张表最值钱的一行是 R1=28.2：一个包含学习策略的固定技能词汇表，比策略单独跑（41.6）还低，因为每个动作都要付一次模型调用；把同样的技能放进程序里（R4=46.0）才反超。机器人上学习策略承担了对比子集的大头（L1 41.6）：没有它的 R2 只有 10.7（每回合 20.3 次调用），在 make_toast、pour、packing 上拿 0。电脑上反过来，没有 GUI 模型的 R2 已经 56.6，R4 只高 2.8 个点；R2 对 R4 是 43 个任务更好、33 个更差，落在运行之间的波动里（GUI 模型单独在同样的 20 个开发任务上三次分别解了 10、11、13 个）。

作者自己挑明两件事：<span class="mark-strong">RoboDojo 的默认 agent 一个 guard 都没写</span>——136 个全系统回合里 handler 没有解决过任何事件、verifier 每回合只被调用 0.1 次——所以机器人的主表增益**不能**用来说明"模型写的反应层有用"（Finding 2）。Max 也明确不是消融对照："两层之间的差异不是任何一层或任何技能的因果估计"。

**模型与策略的单组件替换（Table 9，Fast，8 个机器人任务；换模型的对比用 layout 0–7，DeepSeek 行是全协议均值）。**

- 语言模型：DeepSeek V4.1 Flash 46.0 / 0.006 美元 / 3.3 次；Grok 4.7（low effort）43.0 / 0.110 美元 / 4.4 次；Qwen3.5-397B-A17B 28.9 / 0.077 美元 / 6.5 次。换更贵的思考模型没有更好，但贵 13–18 倍。
- 学习策略：Simate-beta 41.6→46.0（+4.4）；GalaxeaVLA G0.5 25.0→32.3（+7.3）；GUI-Owl-1.5-32B 46.4→59.4（+13.0）；UI-TARS-1.5-7B 28.6→56.5（+27.9）。OSWorld 上 harness 只在 5 个回合（换 UI-TARS 后 3 个）/361 个回合里调用 GUI 模型——增益来自程序，不是来自策略。

**经验库（Table 10）。** 一个剥掉经验的弱 harness（prompt 从 31k 字符缩到 10k）在 20 个未见 layout 上是 25.4；加一个冻结库（18 个候选里留下的 1 条 note）到 40.8，恢复到与全 agent（75.8）差距的 31%。这条 note 让 make_toast 从 16.2 到 52.5（全 agent 57.5），每回合模型调用从 24.1 降到 13.4；在 press_by_number 上恢复 0%——那题靠的是作者从自己早先运行里写下的一条规则（确认按钮跟着每张牌的按压走，而不是只在最后按），失败的 trace 里看不出来，三轮 6 个候选一个都没加上。从全 agent 出发养库则无效：37.4 对 37.6（35 个配对 layout）。

**反应层与安全（§4.7、附录 D/K）。** guard 判定 0.006 ms、控制器 1.8 ms/帧；上文的接触急停实验；属性测试生成 50,049 条命令，非法命令前送 0 条、合法命令被改 0 条；4/4 故障注入场景都停住了机器人；桌面运行里 shield 拦下 61/13,939（OSWorld）和 202/23,100（OSWorld 2.1）个输入步。

**公平性上几处硬伤，作者自己写着：** 每个配置只跑一次；Fast 的 RoboDojo 基线是 leaderboard 数字（维护者硬件、三 pack 平均）；Max 单种子；对比 Claude Opus 5.5（39.4）和 Fable 5.2（64.9）是 Anthropic 自报的"max effort"数字，不同协议；0.006 美元不含学习策略与感知服务的 GPU 时间（附录 P）。

### 训练细节

没有训练：$M$ 冻结，学习策略用公开发布的 checkpoint（Simate-beta 是 RoboDojo 演示上训的，作者在局限里点名"跟训练无关方法比较时要注意"）。经验库的生成有具体数字：反思模型温度 0.3、每次最多一个候选、note ≤600 字符、memory ≤1200 字符、代码必须能解析且只定义一个带 docstring 的 public 函数、每轮最多验 2 个候选、在 6 个配对 layout 上多加 2 个成功才保留。成本口径是 provider 报的输入 / 缓存输入 / 输出 token × 当时公布的价格，不含自有机器的 GPU 时间。代码与工作流已放 GitHub。

---

## 5️⃣ 学术评价

**优点：**

1. <span class="mark-strong">把"分层"写成了可执行契约。</span> $\pi=(M,H)$、$e=(\sigma,\theta,T,\Omega,\varphi)$、事件枚举、升级规则、shield 的拒绝语义，五件东西都不依赖具体 embodiment（Table 3 把机器人 / 电脑的观测、命令、技能、scope、shield 规则逐项对齐）；加"电脑"这整类 embodiment 用 14 个文件、1187 行、共享 harness 0 行——generality 有一个可数的证据。
2. <span class="mark-strong">Fast 的数字是受控的。</span> 同协议、同 layout、策略单独跑当基线：33.95→39.59，12 个任务更好、30 个持平、0 个更差，3.3 次调用、0.006 美元；OSWorld 46.4%→59.4%。过程里没有任何一步用到 benchmark 任务名（路由按指令文本强制）。
3. <span class="mark-strong">作者把不能声称的东西写清楚了。</span> Max 不是消融对照、带 Agent Track 残余、8 个 Open 任务没做、单种子；RoboDojo 的 136 个回合里 0 个 guard，反应层的贡献没被主表证明；OSWorld 的 R2–R4 差异在运行间波动里。这种自我暴露让剩下能立住的结论更可信。
4. <span class="mark-strong">反事实做得具体。</span> R1 的 28.2 说明"固定词汇表每步问模型"比策略单独跑还差；R2 的 10.7 说明"只有程序没有学习技能"在机器人上几乎归零；shield 的 46.4→17.1 说明"强制速度/加速度界"会打坏策略的分布，所以只拒绝。

**局限：**

1. <span class="mark-strong">摘要最响的数字来自一个不是"在线 agent"的配置。</span> 72.12 / 64.58% 的 Max 是编译好的 Python 技能程序，由评测方的 Detail Description 选一个冻结程序来执行，无 VLA、零运行时 LLM 调用，单 seed、34/42 任务；论文自己说它有"instruction-selected complete task programs, private early-stop, and calibration priors"的结构性 Agent Track 残余。它测的是"每任务编好程序 + SAM 3 + 关节控制能做到多高"，不是"一个编码 agent 在线能做多好"。能代表本方法的在线数字是 39.59。
2. <span class="mark-strong">主机制在机器人主表里没被检验。</span> 反应层是整篇论文的概念核心，但 <span class="mark-entity">RoboDojo</span> 的 Fast agent 一个 guard 都没写（136 个回合 handler 解决 0 事件）；反应层的证据只有脚本化接触实验与 Minecraft 危险试验。Table 8 的 R4 事实上等于 R3。
3. <span class="mark-strong">统计强度薄。</span> 每个配置一次运行，没有种子方差或置信区间；OSWorld 上 R2 与 R4 差 2.8 个点，作者自己说落在三次重复运行的波动（20 个任务里 10/11/13）里；RoboDojo 基线与部分对比来自 leaderboard（不同硬件、不同平均方式）；Fable / Opus 的数字是厂商自报。Table 4 的 OSWorld 2.1 是 9.6、Table 8 的 R4 却写 11.7，原文没有解释这处差别。
4. <span class="mark-strong">机器人上的增益窄。</span> 39.59 对 33.95 里，Memory +14.56、Open +7.42 贡献了大头，Generalization / Precision / Long-Horizon 只 +1.6~2.7；30 个任务持平。策略本身训在 RoboDojo 演示上，子集里"学习策略承担大部分"（L1 41.6 对 R4 46.0），所以这 +5.64 更像"在策略基础上补了一点读数字、算数、按键"，不是通用性机制。
5. <span class="mark-strong">成本口径不含 GPU。</span> 0.006 美元/回合是模型 token 账单；学习策略（Simate-beta 14 GB 显存的服务）和 SAM 3 的推理都算在自有机器的成本之外。

**分析者的待验证疑问：**

- Max 的 Standard vs Random 掉 15.35 分说明编译程序对场景随机化敏感；一个在线编码 agent 若在 random split 上被要求解题，还能不能到 72 这一档？这决定 72.12 是"技能程序上限"还是"这条路线"的上限。
- 若在 RoboDojo 上强制 agent 写 guard（接触、滑落、卡臂三类），R4 会不会高出 46.0 一截？现有数据回答不了。
- 语言模型换强没有带来更高分（Grok low effort 43.0 低于 DeepSeek 46.0）；换成 high effort 会怎样，未报告。

---

## 6️⃣ 局限与可扩展方向

1. **假设：模型写的反应层在真机任务里也有贡献。** 改变：在 RoboDojo 上强制为 contact / slip / stall 写 guard，对比同配置不写 guard；看 SR、每回合调用数、平均回合时长。若 SR 不升反降或只在脚本化实验里有效，那这层只在控制频率上是真收益，在任务成功率上不是。
2. **假设：Max 的 72.12 代表这条路线可达的上限。** 改变：在 random split（Table 18 的测法）上评 Max，并去掉评测方 Detail Description 的程序选择、改成在线选程序；看 Score 掉多少。若掉到接近 Fast，72.12 就是"每任务编译程序"的上限，不是 agent 的上限。
3. **假设：harness 的增益不是测试时算力堆出来的。** 改变：把 LM 直接行动的预算拉到与 harness 同美元（约 3.3 次调用等价）或同 token；看两条臂的差距。若同预算下差距消失，架构论证被削弱。
4. **假设：多跑几次的方差不会吃掉结论。** 改变：Fast 三个种子重跑 RoboDojo 42 任务与 OSWorld 361 任务，报 mean±std；若 +5.64 或 +13 pp 落在方差内，主结论不成立。
5. **假设：学习策略的依赖是必要的。** 改变：把 Simate-beta 换成更弱的策略或去掉（已是 R2），再加一档"程序 + 弱策略"；看它能否在 make_toast / pour 上从 0 抬起来。若抬不起来，说明"学习技能"这档才是承重墙。

---

## 7️⃣ 最后总结

这篇论文的贡献不在某个数字，而在一个可执行的架构主张：把"从像素行动"拆成上层写程序、中层跑有界技能（含学习策略）、底层模型写的高频守卫、最底下固定的拒绝式 shield，并让决策按代码 → 策略 → 模型的代价顺序走。最有说服力的证据是两个环境上的受控对比：RoboDojo 39.59 对 33.95（12 赢 30 平 0 输），OSWorld 59.4% 对 46.4%，而且电脑上的增益明显来自程序而不是 GUI 策略。最弱的两处要一并记住：摘要里最响的 72.12 是一个编译程序的上限、不是在线 agent；而概念核心的反应层，在机器人主表里根本没有被触发过。对做 agent 系统的人，这篇的价值是那套契约（五个字段的有界执行、事件升级、只拒绝的 shield）和它诚实的边界，不是 72 这个数。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **决策按代价排序——代码 → 学习策略 → 语言模型；事件只有 handler 解决不了才升级给模型。**
>
> 2. **Fast：RoboDojo 39.59 对 Simate-beta 33.95（3.3 次调用、0.006 美元/回合，12 赢 30 平 0 输）；OSWorld 59.4% 对 46.4%，而 GUI 策略在 361 个回合里只被叫了 5 次——电脑上的活是程序干的。**
>
> 3. **72.12 / 64.58% 的 Max 是"编译好的技能程序 + SAM 3 + 关节控制"的上限，单种子、34 个非 Open 任务、带 Agent Track 残余；消融证明的是程序层与学习技能，不是反应层（RoboDojo 默认 agent 0 个 guard）。**
