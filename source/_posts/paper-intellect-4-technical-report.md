---
title: 'Paper精读｜INTELLECT-4: Technical Report'
date: '2026-12-23T13:52:00+08:00'
updated: '2026-12-23T14:01:30+08:00'
paper_reading: true
tags:
- Paper精读
- 后训练
- 强化学习
- 技术报告
categories:
- 模型架构与推理效率
- Paper
banner_img: /img/intellect-4-technical-report/img_671e5f6a68aae1b39955b73c1fa3a24ced427de51fb7c060a3018009393f50be.png
banner_img_height: 30
excerpt: 从 DeepSeek-V4-Flash-Base 后训练的 284B-A13B MoE 智能体模型：136B token SFT 加 0.6T token、1,130 步异步 RL，在 64 步 staleness 下把 trainer–sampler mismatch KL 压在 0.007 以下；14 个 agentic benchmark 胜过同底座 13 个，同一份权重换 harness 就能差出 8.6 个点（Prime Agent 71.6% 对 Pi 63.0%）。
math: true
---

# Paper精读｜INTELLECT-4: Technical Report

> [!abstract] 一句话结论
> 从 DeepSeek-V4-Flash-Base 后训练的 284B-A13B MoE 智能体模型：136B token SFT 加 0.6T token、1,130 步异步 RL，在 <span class="mark-number">64 步</span> staleness 下把 trainer–sampler mismatch KL 压在 <span class="mark-number">0.007</span> 以下；14 个 agentic benchmark 胜过同底座 13 个，<span class="mark-strong">同一份权重换 harness 就能差出 8.6 个点</span>（Prime Agent <span class="mark-number">71.6%</span> 对 Pi 63.0%）。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：INTELLECT-4: Technical Report
> - **arXiv**：[https://arxiv.org/abs/2612.35428](https://arxiv.org/abs/2612.35428)
> - **作者**：Prime Intellect Team（Konstantin Dunas, Mika Senghaas, Daniel Auras, Xuan-Phi Nguyen, Fares Obeid, Garrett Goon, Florian Brand, Seth Karten, Sebastian Müller, Elie Bakouch, Mario Sieg, Alex Zhang 等 35 人）
> - **机构**：Prime Intellect
> - **日期**：2026-12-21
> - **阅读范围**：正文 §1–§6 + 附录 A–N（53 页 PDF 全文，含 renderer 细节、context parallel、micro-batch 均衡、FP8 随机舍入、score centering 推导、评测协议）

---

## 1️⃣ 论文想解决什么问题

这一节先交代一个绕不开的困境：强模型越来越依赖后训练，而后训练的系统、环境和数据几乎全部留在闭源实验室里，外界看得到 checkpoint，看不出这些分数是怎么长出来的。作者把「怎么长出来的」拆成一整栈：训练与评估框架 prime-rl、管理环境与 rollout 的 verifiers、隔离执行的 Prime Sandboxes、造数据与校准的 Data Factory，并以 284B-A13B MoE 的 INTELLECT-4 为样本，把这四层连同一份完整的后训练配方公开。

![Figure 2：INTELLECT-4 的完整后训练栈总览](/img/intellect-4-technical-report/img_671e5f6a68aae1b39955b73c1fa3a24ced427de51fb7c060a3018009393f50be.png)

*图注：01 base（DeepSeek-V4-Flash-Base，284B-A13B MoE、1M 上下文）→ 02 SFT → 03 异步 RL（>5M rollouts） → 04 INTELLECT-4 → 05 Evaluation；顶部 Data Factory 分别喂入 SFT trajectories 与 RL tasks，左下 BUILT WITH 列出 prime-rl、verifiers environments、nano-rlm / Prime Agent、Prime Sandboxes。*

拿一个贯穿全文的具体 episode 说：一个 SWE agent 接到「修复某仓库的 torch 版本检测 bug」的任务，在隔离 microVM 里读代码、跑测试、改文件；一趟 rollout 可能跑几十分钟到 48 小时，上下文从 2 万涨到 25 万 token，中途触发一次 context compaction，期间权重可能已经更新好几版。旧做法在这个例子上有三处具体失效：

1. **同步 RL 等不起**：一趟慢 rollout 要几小时，trainer 的 192 张 GPU 只能空转；异步以后同一个 episode 的 token 却来自多个旧策略，容易 off-policy。
2. **每轮都重算前缀**：若 harness 每轮把整段对话重新发一次，decode 端没有上一轮的 KV，prefill 只能把上一轮那 7 万多个 token 重新算；实测 vLLM 默认配置在超过约 500 并发会话后 prefill 打满、队列长达数分钟。
3. **harness 是外挂**：模型不会主动使用持久 Python 状态、programmatic tool calling、子代理和压缩；工具返回里还可出现伪造的 `<|return|>` 一类字符串，从结构上诱发注入。

这三点分别对应后文的推理栈、异步 RL 与 mismatch 校正、renderer / RLM harness 三块设计。

> [!ed-quote] 这套系统真正在赌的一件事
> 把 48 小时的 rollout 和分钟级的 optimizer step 放进同一个回路，靠的不是更快的同步，而是允许它不同步、再把不同步的偏差算清楚。全文几乎所有工程数字——64 步、0.007、3.37 倍、43 秒——都服务于这一句话。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **有界 staleness 加显式校正**：丢弃派发超过 64 步的 rollout，再用 router replay 与 exact score centering 把采样支撑被截断后的偏置算清楚。
> 2. **模型与 harness 一起训**：训练时跑在 nano-rlm 里，持久 kernel、programmatic tool calling、子代理、compaction 都是策略行为，不是外挂壳。
> 3. **renderer 在 token 层做结构隔离**：17 个结构 / 通道 / 字段标签、只追加不重写，既挡注入又保证每轮 prompt 是上一轮的精确前缀。

### 洞察一：异步必须配一套把偏差算清楚的校正

作者没有把同步修回去。他们给每条 rollout 打上派发时的 policy version，超过 64 步就直接丢弃；剩下的用 R3 回放 MoE 的 expert 路由（单这一项把 mismatch KL 降 60%），再用 exact score centering 处理「采样支撑被 top-p / top-k 截断后，重要性采样不等于零均值」的问题。三件东西合起来，才把 64 步 staleness 下的 mismatch KL 稳在 0.007 以下、阈值 0.01 以内。反事实很直接：把 64 换成无上限，或拿掉 centering（作者说其消融会发散），这套异步系统就不成立。

### 洞察二：协同训练带来的是 token 效率

INTELLECT-4 从 SFT 到 RL 都在 nano-rlm 这个 RLM harness 里跑：模型只看到两个原生工具 `ipython` 与 `wait`，其他工具是 Python 函数；每写一段代码，变量、导入、已加载的数据都留在持久 kernel 里，跨轮、跨 compaction 存活。作者用同一份权重、只换 harness 的 Harness Tax 量了这件事：Prime Agent 通过率 71.6%、平均美元成本 \$0.067，Pi 是 63.0% / \$0.054，Claude Code 是 66.7% / \$0.192。分数上差 8.6 个点，成本只差 \$0.013，这是「协同训练省 token」的间接证据；拆不出是持久 kernel、子代理还是 compaction 的哪一份贡献。

### 洞察三：结构在 token 层，前缀才复用得起来

用 Jinja 模板渲染再分词，有两个后果：模板拼出来的字符串里，工具输出带的字面特殊 token 会被当成控制 token；而且整段重渲染常破坏前缀一致。作者在 64 条 Qwen3.5-35B-A3B 的 SWE rollout 上对比过：完整重渲染断了 32 次、产出 77 条样本，每条都要在 trainer 里重算前缀；换成只用 renderer 产出结构 token，0 次断裂、正好 64 条样本。renderer 的 17 个特殊 token 占 DeepSeek-V4 的保留槽位，从零训练。

---

## 3️⃣ 方法解读

这一节从系统到数据再把配方拆一遍。每个组件先回答它补的是哪个洞，再看它怎么做、付了什么代价。训练侧的核心数字只有三个：192 张训练 GPU、264 张推理 GPU、超过 20,000 条并发 rollout（456 张 B200）。

### 组件1：异步 RL 循环（prime-rl）

先看它是什么。<span class="mark-entity">prime-rl</span> 把一次 RL 运行拆成四个角色：推理集群（vLLM）、trainer（FSDP2）、成池的环境 worker（每条 rollout 一个 Prime Sandbox microVM）和只传引用与摘要的 orchestrator。

为什么要有它。一条 256k 上下文、跑 48 小时的 agent rollout 和 192 个 rank 的 optimizer step 在时间尺度上差三个数量级；同步 RL 会让所有 GPU 等最慢的 episode。环境放到隔离 microVM 之后，orchestrator 又不可能把几万个 256k token 的样本体都端在手里。于是每个 worker 把 token、logprob、mask、expert 路由留在本地 rollout store，只把 score 和引用回传（图 5 的步骤 4–6），trainer 各 rank 按引用自己来拉。

它怎么运行。图 5 的 7 步是完整回路：① orchestrator 按自适应并发上限派任务；② harness 逐轮流式调推理集群，会话固定路由到同一个 prefill / decode 对；③ 工具调用进隔离 sandbox；④ episode 结束，worker 打分并留下 token 级样本，只回传 score 与引用；⑤ orchestrator 组 batch 引用；⑥ trainer 各 rank 按需拉样本；⑦ optimizer step 后 trainer 通过 NCCL 把新权重广播给推理集群（约 43 秒），引擎暂停时保留 in-flight 请求的 KV，更新完接着跑。

![Figure 5：INTELLECT-4 RL 栈总览](/img/intellect-4-technical-report/img_7f9b506f6a6db0355b91df330a30185df64fa84553eb877c0d45e87da2ef27ab.png)

*图注：编号 1–7 依次是 orchestrator 派任务、模型调用走 sticky router 并在 prefill 侧读回上轮 KV、工具调用进隔离 sandbox、worker 打分只回 score 与引用、orchestrator 组 batch 引用、trainer 拉样本、权重经 NCCL 广播。蓝框为 GPU 组件、白灰框为 CPU 组件。*

它的代价。异步带来两层 off-policy：weight staleness 与 trainer–sampler 数值不一致。作者用 64 步硬上限、R3、exact score centering 一起兜底；代价是推理与训练必须共享同一套 token 级采样支撑（top-p 0.99、top-k 不超过 512），vLLM 内部要捕获采样支撑（约占输出吞吐的 2%，但截断采样让投机接受率抬高 12%，净赚 6%），还要把路由与 KV 一起缓存。

### 组件2：推理栈——把 99% 的 prompt token 从重算里省掉

先看它是什么。一套面向多轮 agent 会话的分离式 P/D 部署：13 个 prefill 节点加 20 个 decode 节点，共 264 张 B200；外层是会话粘性路由器。

为什么要有它。一个会话有几百轮，每轮 prompt 只比上一轮多几十到几百个 token。分离式 P/D 的单向 KV 传输默认只让 decode 复用 prefill，反过来 prefill 看不到 decode 刚生成的 KV，于是每轮要把上一轮 7 万 token 重算一遍。把 KV 双向传回来，prefill 只算新追加的 token，作者报出约 99% 的 prompt token 跨轮复用，并发会话从 vLLM 默认的 400 拉到 1,300。

它怎么运行。会话粘性路由用请求头 `X-ACP-Agent-Session-ID` 把同一会话固定到同一个 prefill / decode 对；decode 保留已结束轮次的 KV（480 秒租约），prefill 通过 NIXL 读回；R3 的路由表按 KV slot 索引，随 KV 一起读回（对 decode 吞吐的影响约 1%）；采样支撑与路由一样存在 KV slot 旁边的表里。外围优化包括 MXFP8 权重与 FP8 KV、DSpark 投机解码（3 个 draft token、平均接受长度 2.38、吞吐 +19%）、把 prompt hash 挪到独立进程、共享内存同步、chunked prefix lookup。

它的代价。推理跑 MXFP8 加 FP8 KV，训练侧必须做 MXFP8 QAT（前向 MXFP8、反向 BF16）才贴得上数值；13 个 prefill 节点要承担跨轮 KV 读回；自适应并发控制器要同时看 decode 吞吐与排队占比（目标 10%、15% 降上限、超过 50% 取消超额 rollout），阈值见附录 C.2。管线各段都上了一条原则：不靠等最慢的那一段。

### 组件3：训练器——284B MoE 的显存、负载与精度

先看它是什么。24 节点、192 张 B200 的 trainer：FSDP2 加 8 路 context parallel 与 8 路 expert parallel，两者都关在单节点 NVLink 域内；MoE 层跑自研 Mega MoE 持久 kernel 与 LLEP（least-loaded expert parallelism）。

为什么要有它。三个约束卡着它：256k 的 packed 序列一张卡放不下；expert 负载逐 step 漂移（一个 DeepSeek-V4-Flash SFT 运行里最忙的 GPU 负载是平均的 1.3–1.6 倍，最偏的层到 1.9 倍）；训练精度必须对齐推理的 MXFP8。还有一条常被忽略：所有 rank 都要等最慢的 micro-batch，按 token 数分派不够，因为稀疏注意力的成本不随序列长度线性增长。

它怎么运行。context parallel 用两段式：短程靠 halo exchange（窗 128、CSA 块 4、HCA 块 128，理论 H=127，实现换 255 行），长程把压缩条目按 owner 规则聚合后 all-gather；CSA indexer 的负载用 (r, 7−r) 配对，把重的 rank 的一部分 query 行借给轻的 rank。micro-batch 按估算 FLOPs 用 Karmarkar–Karp 变体在 24 个 rank 间均衡，每个 rank 自己在后台算出同一份计划。LLEP 在 kernel 内把热点 expert 的 token 借给最闲的 GPU：上限 1.05 倍平均负载、按至少 1,024 路由为一道，作者的实测在 H200 BF16 上平均 1.20 倍、最偏层 1.64 倍，B300 MXFP8 上平均 1.22 倍，通信缓冲缩小 2.9–3.4 倍。精度上，SFT 对 FP32 master 权重做 MXFP8 QAT，并开随机舍入（SR）——因为多数权重从 FP8 网格出发，RTN 会把早期的微小更新一整格舍回起点。

它的代价。CP 与 indexer 均衡每层多两次小 all-to-all 和配对迁移；SR 在 RL 阶段关掉（SFT 已把权重挪离网格，RL 更需要压低 mismatch 方差）。全 43 层激活检查点下峰值显存约 152 GiB/GPU，吞吐中位数 944k tokens/s（全局）、4.9k tokens/s/GPU，等于 B200 稠密 BF16 峰值（含注意力 FLOPs）的 22.5%。

### 组件4：Renderer 与 RLM harness（nano-rlm / Prime Agent）

先看它是什么。renderer 把 Chat Completions 消息编成带结构标签的 token 序列（图 11、Listing 1）；nano-rlm 是训练用的 RLM harness：engine（模型循环与重试）、每个 agent 一个持久 IPython kernel、kernel 外的 central supervisor。

为什么要有它。模板渲染有两个硬伤：字符串渲染后再分词，工具输出里的字面特殊 token 会变成控制 token（可被注入）；完整重渲染常破坏前缀一致性——上面那组 64 条 rollout 的数据（断 32 次 / 77 条样本 vs 0 次 / 64 条）就是这两条的直接代价。nano-rlm 的存在则是因为长任务里「模型写了代码、下一轮状态就丢」会让长程工作从根上失效。

它怎么运行。renderer 只允许自己发出结构 token；agent 自己的轮次不加开标签（避免截断推理），以 `<|return|>` 收尾；`<|name|>` 把每条 item 绑定到具体工具或用户；只追加、不重写。harness 只暴露两个原生工具：`ipython`（跑代码）与 `wait`（等到有事件），其他工具靠模型写 Python 调用；MCP 工具先由 supervisor 建索引、模型按需 `rlm.tools.search` 与 `get` 加载，凭据不进 kernel；子代理最多 4 个并发槽、按深度 FCFS 调度；上下文快满时模型只有一次机会写 handoff summary，失败以 `format_violation` 让 rollout 得 −1，失败 token 仍留在训练里；整条 rollout 的 token 预算是 10,000,000 个新 token。

它的代价。训练期用 nano-rlm、评测用带交互功能的 Prime Agent，两者共享内核但不等同；sub-agent 深度上限、工具 schema 等默认值正文未给（附录 G 只给 4 槽、64 watches、1,024 jobs 等）。17 个结构 token 从零训练，要求所有服务端按同一 schema 渲染，跨供应商需要统一 API 的 sender / recipient / event 字段。

### 组件5：verifiers 与 Prime Sandboxes

先看它是什么。一个 verifiers 环境等于 taskset（任务、工具、评分）加 harness（任意 agent 程序）；环境 worker 在 sandbox 外，用 interception server 观察整条 rollout（图 8）。

为什么要有它。harness 内部不可控，所以只能卡所有 harness 共享的那一个接口——模型 API：sandbox 里的 relay 把模型调用经隧道送到 worker 的 interception server，由它渲染成 token、发给推理路由，回复再送回 harness。harness 永远看不到 token id，但 trace 记录了每一轮的精确 token、logprob 与 routing；trace 在 sandbox 外构建，agent 改不了自己的成绩单。

它怎么运行。每个 context branch 一条训练样本（branch 只在 compaction 或子代理处分裂）；支持 per-turn hook（stop hook 提前停、intercept hook 改消息、tool gate 拦工具调用）；agentic judge 读 solver 的 trace 复核；样本体按引用存在 worker 池，orchestrator 只处理摘要；rollout 与 trainer checkpoint 一起快照（中位 30 秒、p95 136 秒）；每个 sandbox 是 Cloud Hypervisor 上的 Linux microVM，训练峰值 60,000 并发、共服务 8,000 万个 sandbox、完成 2 亿次生命周期操作，95% 的启动走快照恢复。

它的代价。隔离带来启动与存储开销（7,000 次 creates/分钟、快照读写），也要求任务方提供镜像缓存、egress 策略和私有网络（约 16 万个私有网络、每个中位 3 个 sandbox）；per-turn hook 与 judge 增加每条 rollout 的前后处理时间。

### 组件6：Data Factory

先看它是什么。同一套栈上跑的数据生成：任务提案 → 实现 → 独立执行 → 评审 → 修订的闭环，外加难度校准与 QC。

为什么要有它。agentic RL 的有效信号来自「任务够真、难度匹配、verifier 可靠」。作者举了一个例子：把雪坑 SnowMicroPen 的力曲线换算成雪面以上高度，模型常把探针还在空气中时的零点当成雪面——这类领域性错误要在任务设计时就写明失败模式。难度也同理：全 0 或全 1 的组在 group-relative 优势下没有学习信号，所以要按参考策略的多次 rollout 校准难度带。

它怎么运行。<span class="mark-entity">Data Factory</span> 每个批次从 8 个 brief 开始，gate 最多放行 6 个；builder 在看不到 benchmark 的 sandbox 里写任务族（数据生成器、grader、参考解、对照解）；reviewer 用退化提交对抗测试 verifier，最多 4 轮；最后用 frontier model 的最高努力跑 4 次 pilot，4 次全过的任务不发布。SWE 任务按 8 次参考尝试分为 easy（约 45%，8/8）、medium（约 28%，4–7/8）、hard（约 27%，0–3/8）；RL 训练中，模型能解出 0/8 任务中约 40% 的题。

它的代价。任务生成本身吃大量 agent 轮次与独立 review；校准是相对参考策略的，策略变强后原来难的任务会饱和或变易，需要持续重校。SFT 轨迹部分来自其他开放权重模型，RL 任务与轨迹未随论文发布。

### 组件之间怎么连

拿开头的 bug 修复 episode 走一遍：orchestrator 把任务派给一个 env worker（图 5-①）→ worker 在 Prime Sandbox 里启动 nano-rlm，harness 的 `bash` 与 `edit` 经 relay 与隧道到 interception server（图 8-①）→ renderer 把上一轮的 token 序列追加成新 prompt（图 8-②），session id 让请求粘在同一个 prefill / decode 对（图 8-③）→ vLLM 复用上一轮 99% 的 KV，只算新 token，返回 token 与 logprob（图 8-④）→ 若模型发出 `bash` 调用，interception server 先跑 tool gate，工具才在 microVM 里执行（图 5-③）→ 若上下文超阈值，模型写 handoff summary，新一轮从摘要开始，kernel、子代理与后台作业都还在（图 12）→ episode 结束，worker 打分，agentic judge 可能介入，只回传 score 与引用（图 5-④）→ orchestrator 组 batch，trainer 按引用拉 token / logprob / mask / expert 路由（图 5-⑤⑥）→ optimizer step 后 trainer 逐层把权重经 NCCL 广播进推理引擎，引擎暂停、保留会话 KV、43 秒内完成更新继续（图 5-⑦、§2.1.4）。

### 关键公式与推导

**公式一：IcePop + exact score centering 的逐 token 损失（§3.4.1）**

记采样时 vLLM 用 top-p = 0.99、top-k ≤ 512 得到支撑 $S_t$，并记录每个 token 的采样概率 $q(v \mid c_t)$；训练侧把 logits 在同一支撑 $S_t$ 上重新归一化：

$$
p_\theta(v \mid c_t) = \frac{\exp z_\theta(v \mid c_t)}{\sum_{u \in S_t} \exp z_\theta(u \mid c_t)}, \quad v \in S_t
$$

重要性比 $\rho_t(v) = p_\theta(v \mid c_t) / q(v \mid c_t)$，IcePop 接受带 $[\alpha,\beta] = [0.2, 5.0]$；逐 token 损失为（原文 §3.4.1 式，附录 M 给出期望推导）：

$$
\ell_t(\theta) = -\hat{A}_t \Big( \mathbb{1}[\alpha \le \rho_t(y_t) \le \beta]\, \rho_t(y_t) - \sum_{v \in S_t} \mathrm{sg}\big[p_\theta(v \mid c_t)\, \mathbb{1}[\alpha \le \rho_t(v) \le \beta]\big] \log p_\theta(v \mid c_t) \Big)
$$

其中 $\mathrm{sg}[\cdot]$ 表示梯度在此截断，$\hat{A}_t$ 是 token 级优势（组内 $r_i - \bar r_g$，不做标准差归一化），$y_t$ 是采样出的 token。

> 人话：第一项是“采样到的那一个词、按重要性比加权”；第二项是在记录下来的支撑上求一个精确的基线——把 pθ 自己在带内的平均权重减掉。如果没有第二项，截断支撑外的 q 概率为零、采样分布与训练分布不等，梯度会带系统性偏置，长跑就会漂。

为什么减掉这一项能把偏置消掉：在带内，$E_q[\rho_t(v)\nabla_\theta \log p_\theta(v)] = \sum_{v \in S_t} p_\theta(v)\mathbb{1}[\cdot]\nabla \log p_\theta(v)$，这正是第二项的梯度；两者相减，期望为零。且因为 $q$ 在 $S_t$ 外概率为零，这个求和是精确的，不需要假设未观测的尾部。作者的关键补充是：校正对每个位置 $t$ 都生效，即使采样出的 $y_t$ 本身落在带外被 mask 掉。

另一个配套项是 prompt-mean 聚合（原文 §3.4.1）：

$$
L(\theta) = \frac{1}{|B|}\sum_{g \in B} \frac{1}{T_g} \sum_{t \in g} \ell_t(\theta)
$$

$T_g$ 是组 $g$ 的可训练 token 总数。若不用 $1/T_g$，长多轮轨迹（几十万 token）会把梯度尺度整体放大，一句话的题就被淹没。

**公式二：长度惩罚（§3.4.2）**

$$
r_i = s_i - \min(1, \lambda_e c_i), \quad c_i = n_i^{\text{out}} + 0.5\, n_i^{\text{in}}
$$

$s_i$ 是任务奖励，$n_i^{\text{out}}$ 是输出 token 数，$n_i^{\text{in}}$ 是每次模型调用新增输入（工具返回等）token 数；缓存命中的前缀不计费，新增输入按输出的一半计。$\lambda_e$ 按努力档取 $4.7\times10^{-6}$（low）、$2.8\times10^{-6}$（high）、$0.5\times10^{-6}$（max），拟合自 SFT checkpoint 的 solve-rate–cost 前沿：若 $\lambda_e$ 等于该档前沿的局部斜率，沿前沿移动一阶上奖励不变。

> 人话：超时或多花的 token 按一个事先拟合的斜率扣分，用户看到的是“多写要扣钱、省字不代表更好”，模型则学会在成本–正确率平面上往约定方向走。

两个改动让惩罚不至于扭曲学习信号：solved-all / solved-none 的组不扣（否则前者学“更短地已经会做的题”，后者学“更早放弃失败题”），违规 rollout 不扣（固定给 −1，且在任意长度都恰好 −1）。

**公式三：理论推理成本（§4.1）**

$$
c_{\text{ep}}(m, b) = \big(0.25\, N_{\text{in}}(m,b) + N_{\text{out}}(m,b)\big)\times P_{\text{active}}(m) \times \alpha(m)
$$

$N_{\text{in}}$ 不含缓存输入、$N_{\text{out}}$ 含推理 token；0.25 反映 1:4 的输入/输出价格假设（作者说明这是为了避开 API 供应商加价）；$P_{\text{active}}$ 是激活参数量；$\alpha=0.65$（稀疏注意力模型）或 $1.00$（全注意力），来自 100K 上下文下 B200 的显存流量估计；图 1 的横轴是各面板完整 token 计数套件的几何平均。

> 人话：这笔“每回合理论成本”不是账单，是用激活参数与注意力类型估的算力代理；它把 13B 激活与稀疏注意力带来的便宜直接写进了横轴，所以读图时要记住这个假设是作者设的。

**公式四：随机舍入为什么从 on-grid 起点更值（附录 K.1）**

权重 $W_i$ 到其 FP8 格点的舍入误差记为 $\varepsilon$，二阶展开 $L(Q(W)) - L(W) \approx g^\top \varepsilon + \tfrac12 \varepsilon^\top H \varepsilon$。SR 的 $\varepsilon$ 零均值、方差 $\sigma_i^2 = p_i(1-p_i)b_i^2$（$b_i$ 为格宽、$p_i$ 为格内位置），取期望后只剩 Hessian 对角线项。若权重起点就在格上，RTN 在前半个格内把所有权重都舍回起点，其误差是“整个训练更新被反向”，二阶优势在 $O(|\Delta|)$ 项上；这时 SR 反而把更新保住了。

> 人话：权重从 FP8 网格上出发时，RTN 在早期会把几乎所有微小更新抹掉，SR 按“离格点多远”的概率往两边跳，长期看更新是有偏的相反——没偏。


---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型与基线**：INTELLECT-4（284B 总参、13B 激活、1M 上下文、低 / 高 / 最大三档努力）；五个开放权重基线 GLM-5.3 Flash（18B/320B）、<span class="mark-entity">DeepSeek-V4-Flash-0731</span>（13B/284B，与本文同底座）、Inkling 2 Small（17B/594B）、Inkling 2 Mini（3.4B/26.4B）、Beam 1.0（23.4B/501B）。
- **harness**：本文模型跑 Prime Agent；GLM-5.3 Flash 跑 Claude Code，DS-V4-Flash-0731 跑 DeepSeek Harness，两个 Inkling 与 Beam 跑 Pi；所有模型用最高推理档与推荐采样参数（§4.1）。Table 6 每格取「公开报告分数」与「本文复测」中的较高者；SWE-sweep 与 ProgramBench 由作者重跑。
- 指标：各 benchmark 原始指标（多为 %）；另算三个无加权平均（Overall 14 项；Coding 5 项：DeepSWE 1.1、SWE-sweep、ProgramBench、Terminal-Bench 2.1、GameDevBench；Knowledge Work 7 项：AutomationBench v1.0.6、PI-AutomationBench、EnterpriseOps-Gym、APEX-Agents 1.1、GDP.pdf 1.0、PI-OfficeQA v2、HLE-Diamond）。RuneScapeBench 的 30 分钟 log-skill 分先除 5.26 再归一化。
- **重复与方差**：Table 6 是单次报告值，未报告多种子方差或置信区间；RL 训练曲线（图 13）用 113 题、每题 8 次尝试的在线评测，未报误差条。
- **硬件与时长**：456 张 B200（192 trainer 加 264 inference），RL 1,130 步约 9.5 天；SFT 硬件只写 Blackwell GPUs（Table 5），未报卡数。

### 核心结果

主结果（Table 6，单位 %，越高越好；差值 = INTELLECT-4 − DeepSeek-V4-Flash-0731）：

| **指标** | **同底座 DS-V4-Flash-0731** | **INTELLECT-4** | **差值** | **六模型最优** | **原文位置** |
|---|---|---|---|---|---|
| DeepSWE 1.1 | 54.4 | **58.0** | +3.6 | 72.1（Inkling 2 Small） | Table 6 |
| SWE-sweep | 0.47 | **2.35** | +1.88 | 2.35（本文） | Table 6 |
| ProgramBench（近似解） | 6.5 | **16.5** | +10.0 | 16.5（本文） | Table 6 |
| Terminal-Bench 2.1 | 82.7 | **81.0** | −1.7 | 84.3（GLM-5.3 Flash） | Table 6 |
| AutomationBench v1.0.6 | 65.3 | **74.5** | +9.2 | 74.5（本文） | Table 6 |
| PI-AutomationBench | 86.9 | **89.5** | +2.6 | 89.5（本文） | Table 6 |
| EnterpriseOps-Gym | 42.7 | **45.0** | +2.3 | 46.8（Inkling 2 Small） | Table 6 |
| APEX-Agents 1.1 | 55.3 | **64.3** | +9.0 | 64.3（本文） | Table 6 |
| GDP.pdf 1.0 | 11.0 | **16.3** | +5.3 | 25.2（Inkling 2 Small） | Table 6 |
| PI-OfficeQA v2 | 70.8 | **76.3** | +5.5 | 76.3（本文，与 Inkling 2 Small 并列） | Table 6 |
| HLE-Diamond（纯文本） | 63.9 | **68.3** | +4.4 | 68.3（本文） | Table 6 |
| RuneScapeBench（30m log-skill） | 4.20 | **5.19** | +0.99 | 5.26（Beam 1.0） | Table 6 |
| FutureSim（Brier Skill） | 0.074 | **0.117** | +0.043 | 0.126（Inkling 2 Small） | Table 6 |
| GameDevBench | 44.7 | **58.1** | +13.4 | 60.4（GLM-5.3 Flash） | Table 6 |

读这张表的条件要先摆正：六列分别跑在各自的 harness 里（Prime Agent / Claude Code / DeepSeek Harness / Pi），比的是「模型 + 官方 harness」的组合，不是裸模型能力；作者自己在 §4.5 把 harness 当自变量。INTELLECT-4 相对同底座 DS-V4-Flash-0731 的 <span class="mark-number">13/14</span> 胜率是这个对照里最有力的部分——同底座、同来源，只换后训练栈。<span class="mark-strong">「七个单项第一」里六个是单独第一</span>（SWE-sweep、ProgramBench、AutomationBench、PI-AutomationBench、APEX-Agents、HLE-Diamond），PI-OfficeQA v2 与 Inkling 2 Small 并列。负方向和没超过的地方也要说白：Terminal-Bench 2.1 比同底座低 1.7 个点，GDP.pdf 的 16.3 远低于 Inkling 2 Small 的 25.2，EnterpriseOps-Gym 的 45.0 也低于 46.8，GameDevBench 的 58.1 低于 GLM 的 60.4——所谓领先并不覆盖全部任务类型。

**成本–分数视图（图 1）**

三面板上，INTELLECT-4 的 Overall 均分 54.3%（Inkling 2S 54.0%、DS-V4 48.0%）、Knowledge Work 62.0%（最高）、Coding 43.2%（Inkling 2S 45.8%、GLM 45.0% 更高但更贵）。横轴是理论每回合成本、纵轴是无加权均分（RuneScapeBench 先归一化），且只取有完整 token 计数的套件（Overall 10 个、Coding 4 个、Knowledge Work 4 个）；这不是实际账单。

![Figure 1：mean benchmark score 对 theoretical per-episode inference cost 的三面板帕累托图](/img/intellect-4-technical-report/img_8d296144338f7d6e107947cd4ec725537d1207ff3dbc9ec629c15a5a96138e02.png)

*图注：Overall / Coding / Knowledge Work 三面板；橙色菱形为 INTELLECT-4，灰点为五个基线，虚线为帕累托前沿。横轴按 §4.1 的理论成本公式估出，数据来自 Table 6 与附录 N.2。*

**RL 训练过程（图 13）**

在 DeepSWE 113 题、每题 8 次尝试的在线评测上，max 努力的 pass@1 从 38.0% 升到最后五个 checkpoint 均值 56.6%，high 从 29.9% 到 51.2%，low 从 19.6% 到 43.6%（§3.4.3）。前 600 步里 pass@1 涨了 10.3 个点而单次尝试 token 少了 17%，600 步后两者同涨；到训练结束，low 的得分已超过 step 0 的 max 且少用 33% token。图 13 右面板显示单次尝试 token 在 600–900 步有一处峰值再回落，正文没有解释这个峰的来源。

![Figure 13：DeepSWE pass@1 与单次尝试 token 数的在线评测曲线](/img/intellect-4-technical-report/img_dad67e21e48368189e5f39d57b66fd294393ed34a3ff2afa471d02ddfb082377.png)

*图注：横轴为 RL 训练步数（0–1,080），左轴 pass@1，右轴 mean tokens per attempt；三条线对应 Max / High / Low 三档努力。评测在训练进行中跑 113 题 × 8 次尝试。*

**Harness Tax（图 14，同一份权重换 harness）**

Prime Agent 71.6% / \$0.067；Claude Code 66.7% / \$0.192；Pi 63.0% / \$0.054。成本按 \$0.15 未缓存输入、\$0.015 缓存输入、\$0.60 输出每百万 token 计。Prime Agent 比 Pi 高 8.6 个点、成本只多 \$0.013；Claude Code 成本约 2.9 倍却低 4.9 个点。这一测只覆盖 Terminal-Bench 的一个子集，题量未报告，harness 同时换掉了提示、工具编排与 compaction 策略。

![Figure 14：Harness Tax——同一份 INTELLECT-4 权重在 Prime Agent / Pi / Claude Code 下的通过率与缓存成本](/img/intellect-4-technical-report/img_999bf143eae30f96fb59eead1a212b1e28c3c88e8950296c547ff35ace4800b7.png)

*图注：横轴 mean cached episode cost（美元），纵轴 pass rate；三点分别为 Pi、Prime Agent、Claude Code，越靠左上越好。*

**推理栈消融（Table 1）**

同硬件（1 prefill + 2 decode 节点，24 张 B200），基线 vLLM P/D 在 400 会话时 462 tok/s/GPU、p90 10.9 秒；依次叠加双向 KV 传输、路由写入 KV cache、host-path 优化后，1,300 会话下到 1,561 tok/s/GPU（3.37 倍）、p90 9.4 秒。逐项增量是 2.15 倍（+ 双向 KV）→ 2.90 倍（+ 路由入缓存）→ 3.37 倍（+ host-path）；加双向 KV 时 p90 先从 10.9 恶化到 21.9 秒，因为同时把会话从 400 拉到 1,300，后两项才把它压回 13.7 与 9.4 秒。

> [!ed-warning] 主表和成本图的可比性
> Table 6 的六个列分别落在三套外部 harness 上，作者又用 Harness Tax 证明了同权重换 harness 能差 8.6 个点——这和多数行间差距是同一量级。同底座对照能让 13/14 的胜负站住，但「七个第一」与 Figure 1 的成本排序只能按「模型 + harness」的复合体读。

### 消融与公平性

- **推理栈消融只做了顺序叠加**：没拆每项的交互；基线 vLLM 跑在它自己「可持续的最高负载」（400 会话），本文配置跑生产负载（1,300 会话），3.37 倍里既有单个优化，也有「能在更高并发下不崩」的容量效应。
- **Harness Tax 是控制权重的唯一干净因果对照**：§4.5 只换 harness 整体，但只换 harness 整体，未把工具集、提示、compaction 分开；成本依赖一套外部计价。
- **exact score centering 有定性消融**：「无 centering 的 IcePop 会发散」，正文没有 KL 曲线或步数；随机舍入有 Qwen 代理与 DeepSeek-V4-Flash 的完整对照（附录 K.2），含 on-grid / off-grid 起点，这一组最扎实。
- **SFT / RL 数据配比**：没有消融；SFT 只有总分布，RL 的 21,400 任务只有任务数与类别，没有「去掉某类任务」的对照。
- **未做或未报**：多种子方差、置信区间、benchmark 污染检测（正文只说对知识工作文档做了 decontamination）、失败案例分类与 judge 一致率。

### 训练细节

- **SFT**：Table 5 给出，3,600 步；序列长 512k packed；全局批 72 条 packed 序列（约 37.7M token）；Muon（动量 0.95）用于权重矩阵，AdamW（β1=0.9、β2=0.95）用于 embedding、LM head 与一维参数；峰值学习率 $2\times 10^{-5}$，100 步线性 warmup 后余弦衰减；权重衰减 0.01，梯度范数裁剪 1.0；前向 MXFP8、反向 BF16；FSDP 加节点内 8 路 CP / EP；硬件 Blackwell GPUs（卡数未报）。
- **RL**：1,130 步、约 9.5 天、456 张 B200；超过 5M rollouts、0.6T tokens；batch 2,048–4,096 条 rollout（多数时间 4,096），以 16 或 32 的组打包到 256k/条；Muon 学习率 $2\times 10^{-6}$；全部 43 层激活检查点、无 CPU offload，峰值约 152 GiB/GPU；GRPO 优势（不做标准差归一化）、过滤 solved-all / solved-none 组（部分环境还过滤通过率超过 85% 的组）、prompt-mean 聚合；IcePop 带 [0.2, 5.0]；R3 回放；off-policy 上限 64 步；权重逐层流式广播（每桶最多 512 MB），整次约 43 秒。
- **稳定性证据**：超过 1,000 步、staleness 最高 64 步下，mismatch KL 中位数保持在 0.007 以下（作者自设阈值 0.01）；R3 单项贡献降 60%。
- **未报告**：冷启动与墙钟总成本、SFT 卡数与时长、评测随机种子、错误率与失败分布。

---

## 5️⃣ 学术评价

**优点：**

1. **同底座对照是全文最硬的证据**：INTELLECT-4 与 DeepSeek-V4-Flash-0731 从同一个 base 出发，14 项里胜 13 项（Terminal-Bench 例外），把「后训练栈带来增益」从搬模型之间的比较里剥离出来了一大半。
2. **系统细节写到了可复现的粒度**：262k 上下文的 halo H=127、indexer 配对均衡、Karmarkar–Karp 微批平衡、逐层权重广播 43 秒、prompt hash 从 51 ms 降到 0.36 ms——这些数字与 §2 的吞吐主张一一对得上。
3. **exact score centering 的推导自洽**：附录 M 从期望式推到逐 token 损失，且因为 $q$ 在记录支撑外为零、不需要假设未观测尾部，比「重要性权重硬截断」的常见做法干净。
4. **随机舍入做了 on-grid / off-grid 的反事实**（附录 K.2）：同一 Qwen 代理从两种起点各训一遍，直接给出「SR 从网格起点更快」的证据，不止于讲故事。

**局限：**

1. **主表的可比性被 harness 污染**：六列各跑在不同 harness，作者自己证明同权重换 harness 能差 8.6 个点，与多数行间差距同量级；同底座对照只解决了其中一部分。
2. **Figure 1 的「成本」是理论代理**：$P_{\text{active}}$ 与 $\alpha$（0.65 / 1.00）是作者设定的架构参数，100K 上下文下的显存流量没有逐模型实测；换成实测吞吐或真实账单，前沿形状可能变。
3. **关键训练主张缺定量消融**：centering 的「不加会发散」只有一句定性陈述；SFT 数据配比、RL 任务配比、长度惩罚的 $\lambda$ 都没有对照，无法判断哪一类数据或损失贡献了 DeepSWE 的 18.6 个点。
4. **单次报告，无方差**：Table 6 与 RL 曲线都没有种子或误差条；在 0.47 对 2.35 这种小基数上，单次结果的噪声未知。
5. **复现边界**：权重、prime-rl、verifiers、Prime Agent 开源，但 SFT 轨迹（部分来自其他开放权重模型）与 21,400 条 RL 任务没有随论文发布；难度校准依赖参考策略，外部复现对不上同一难度分布。

---

## 6️⃣ 局限与可扩展方向

- **假设**：模型与 harness 的协同收益来自「策略学到了 RLM 的交互模式」。变量：固定同一 checkpoint，把 Prime Agent 里的持久 kernel、programmatic tool calling、子代理三项逐一替换成普通 harness 的对应功能。指标：同 token 预算下的 pass rate 与工具调用轮数。判据：若拆开后收益主要落在某一项，协同叙事要收窄到那一项；若三项单独都不大、只在组合下成立，协同才是主线。
- **假设**：Figure 1 的成本代理与真实部署排序一致。变量：把 $\alpha$ 换成实测的 per-model prefill / decode 吞吐与显存带宽。指标：同批模型在同 GPU、同并发下的每回合美元成本。判据：若某个 $\alpha=1.0$ 的模型实测更便宜，前沿重排。
- **假设**：exact score centering 是长跑稳定的必要条件。变量：开 / 关 centering（其余不变），或把 staleness 上限从 64 放到 128。指标：mismatch KL 曲线、DeepSWE 曲线、运行崩溃率。判据：若关掉 centering 仍能跑过 1,000 步且 KL 不漂，它只是优化而非必要条件。
- **假设**：判分器可靠。变量：同一批 rollout 交叉使用 deterministic tests 与多模型 judge。指标：一致率、judge 错判率、假阳性 / 假阴性。判据：若 judge 与测试集一致率低，RL 奖励的大部分噪声来自裁判。
- **直接可做的验证**：用已开源的 Prime Agent 与 INTELLECT-4 权重复现 Harness Tax 的三个点；在 Terminal-Bench 全量与 GDP.pdf 上复测，看 2–13 个点的差异是否稳定。

---

## 7️⃣ 最后总结

INTELLECT-4 更像一份「把 agentic 后训练做成系统工程」的完整施工图，而不是某个新算法：它证明异步 RL 在 64 步 staleness 下可以稳定（mismatch KL 0.007 以下），证明 token 级 renderer 与 RLM harness 的协同能把同一份权重的通过率抬高 8.6 个点，也把 284B MoE 的推理栈压到 vLLM 默认的 3.37 倍吞吐。证据链里最硬的是同底座对照与随机舍入反事实，最虚的是主表的跨 harness 比较与成本代理。只看一个数字的话，看它与同底座 DeepSeek-V4-Flash-0731 的 13/14 胜负；<span class="mark-strong">其他数字先问「在哪个 harness、按什么价」</span>。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. 284B-A13B MoE 从 DeepSeek-V4-Flash-Base 后训练，SFT 136B token 加 RL 0.6T token、1,130 步、9.5 天，64 步 staleness 下 mismatch KL 低于 0.007。
> 2. 异步 prime-rl 把推理（264 张 B200）、训练（192 张 B200）、沙箱（峰值 6 万 microVM）解耦；vLLM 侧双向 KV、路由入缓存、host-path 优化让同硬件输出吞吐到默认的 3.37 倍。
> 3. 同一份权重换 harness：Prime Agent 71.6% / \$0.067 高于 Claude Code 66.7% / \$0.192 与 Pi 63.0% / \$0.054，说明 harness 协同训练带来的是 token 效率。
