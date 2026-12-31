---
title: "Paper精读｜Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation"
date: '2026-12-31T13:45:00+08:00'
updated: '2026-12-31T13:45:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 强化学习
  - 特权蒸馏
  - 机器人操作
categories: [强化学习与后训练, Paper]
banner_img: /img/robota-pd-privileged-distillation-for-robot-use-agents/img_5caed5db65bb99c0906b5a1976e050ccee3f4b66b80d4c08347eac611732697d.png
banner_img_height: 30
excerpt: "Robota-PD 把特权信息从 token 级模仿改成只在奖励与优势层起作用的在线 RL：冻结教师与学生同起点各滚 8 条，只在结果不一致时补信号；Fast 在 LIBERO four-suite 上把低推理档成功率从 13.3% 提到 46.3%、每轮思考 token 压到 0.37k，Lite 用 4k+ 等效 H100 小时到 three-suite 72.7%（官方 PEAR 13k+ 才 73.6%）。"
math: true
---


# Paper精读｜Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation

> [!abstract] 一句话结论
> Robota-PD 把<span class="mark-strong">特权信息从 token 级模仿改成只在奖励与优势层起作用的在线 RL 机制</span>：冻结教师要么用更高推理档（xhigh）要么用模拟器真值，与学生从同一状态各滚 8 条轨迹，只在两者结果不一致时补信号。Robota-PD-Fast 在 LIBERO four-suite 上把低推理档成功率从 <span class="mark-number">13.3%</span> 提到 <span class="mark-number">46.3%</span>，同时把每轮思考 token 从 0.92k 压到 0.37k（2.5 倍）；Robota-PD-Lite 从 RGB 起训，用 4k+ 等效 H100 小时达到 three-suite 的 <span class="mark-number">72.7%</span>，官方 PEAR 用 13k+ 才到 73.6%。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation
> - **arXiv**：[https://arxiv.org/abs/2612.46308](https://arxiv.org/abs/2612.46308)
> - **作者**：Peiran Wu\*, Yunze Liu\*, Jing Wang, Haonan Ge, Yuchao Gu, Jin Cao, Yunong Liu, Zhuoyang Zhang, Wenkun He, Yecheng Wu, Dantong Niu, Zhen Dong, Yuke Zhu, Linxi “Jim” Fan, Song Han, Han Cai†（\* 共同一作，† 通讯）
> - **机构**：NVIDIA
> - **日期**：2026-12-29
> - **项目页**：https://robota-ai.github.io/robota-pd/
> - **阅读范围**：正文 §1–§6 + 附录 A（Table 5/6 训练配置）；Figure 1–7 逐张核对

---

## 1️⃣ 论文想解决什么问题

Robot-use agent（RUA，机器人使用智能体）把 VLM 放进控制回路：读两路图像和机器人状态、用思维链（chain of thought, CoT）推理、输出末端位姿或工具调用。这种形态有两个成本，而且互相牵制。

第一个在推理端。经过 RL 训练的 RUA 每轮都写很长的 CoT，延迟高；把推理档位调低，成功率又塌。直接把“少想一点”当作推理时超参来用不够——同一 checkpoint 在 xhigh 档解得掉的任务，切到 low 档会失败。

第二个在训练端。多轮任务只有 0 或 1 的结果奖励，学起来要上万 GPU 小时；结果奖励又完全不告诉模型“3D 感知对不对”，于是直接预测位姿的策略会把模拟器的几何拟合进权重。Table 3 里，PEAR LIBERO-only 的 3D 定位误差是 <span class="mark-number">3.30 cm</span>，比它出发的 base 模型（3.11 cm）还大：任务成功率上去了，几何感知退步了。

旧路线有两条。一条是离线蒸馏：收集前沿模型（论文点名 GPT-6 Astra、Claude Opus）的成功轨迹做 SFT，被外部教师封顶、轨迹采集贵、模仿学习又很少练习从自己的错误里恢复。另一条是在线 RL（PEAR）：不要人类示范、不要外部教师，靠自己滚，但贵，而且长 CoT 慢。<span class="mark-entity">Robota-PD</span> 的主张就落在“既在线、又不引外部教师、还能把两种成本一起降下来”。

贯穿全文的具体例子是 <span class="mark-entity">LIBERO-Spatial</span> 的一条指令：“pick up the black bowl next to the cookie box and place it on the plate”（夹起饼干盒旁边的黑碗放到盘子上）。这条任务上，PEAR 在 xhigh 档写了 <span class="mark-number">17.3k</span> 个思考 token（第 1 轮就 8,383 个）才成功；切到 low 档后，它写到 13.4k 个 token 仍在第 11 轮失败。后面方法里的轨迹奖励与 Boost、实验里的 case study，都落在这条任务上。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **教师的价值可以是“对照结果”而不是“示范动作”。** 学生和教师从同一初始状态出发，教师多一个学生拿不到的特权（想得更久，或看得见模拟器真值）。教师成功而学生失败，说明任务从当前状态可解，就用教师滚出来的物体运动给学生的失败轨迹发密集的轨迹奖励；学生成功而教师全失败，说明学生找到了教师没有的行为，就放大这次成功对应的优势。全程不比对 token、不比对 logit，学生的每一条梯度都来自自己的 rollout。对应 §2.1 与 Figure 2。
> 2. **组归一化会把“超越教师”的成功压平，需要单独补偿。** GRPO 用组内标准化算优势；组内成功数 $m$ 超过 $G/2$ 之后，成功样本的优势会随其占比升高而下降（式 3 给出 $\hat{A}=\sqrt{(G-m)/m}$），全组都成功时 $\sigma_S=0$，整组被动态采样丢掉。学生越接近教师，“它自己找到、教师做不到的那类成功”越珍贵，标准 GRPO 恰恰在这种时候把它的优势压到 1 以下甚至过滤掉。Boost（式 4）就是针对这一点的补丁。
> 3. **感知可以改写成“模型只负责指认、几何负责算”。** Robota-PD-Lite 不训练隐式的 3D 回归头，而是让 VLM 以工具调用的形式说出自己的三维估计（像素坐标、高度），由不含任何视觉模型的确定性几何引擎做三角化、求交、拟合最小外接框，再把每一步估计与模拟器真值对比，直接给出感知奖励。3D 定位从“奖励不告诉你的黑盒能力”变成可逐项打分的可检查技能：基线模型零样本从 <span class="mark-number">1.9%</span> 升到 <span class="mark-number">10.8%</span>（Table 1）。

![Figure 1：Robota-PD 的两个用法](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_5caed5db65bb99c0906b5a1976e050ccee3f4b66b80d4c08347eac611732697d.png)

*图注：Figure 1 是全文的入口。上半张讲机制：同一初始状态分流出冻结教师（想更久或看得更多）与可训学生，结果不一致时才补信号；下半张把两种用法摊开——Fast 从 PEAR 出发压推理（13.3→46.3%，0.92k→0.37k token），Lite 从 base 出发省训练（4k+ 的 72.7% 对 13k+ 的 73.6%，真实图像 3D 误差 3.30→2.85 cm）。*

三条洞察对应三处机制、三组实验：第一条落在 §2.1 的双分支对照与 §2.2/§2.3 的两种特权；第二条落在 §2.1 式 (3)–(4) 的推导，由 Table 1 里 Stage 2 的 72.7% 对比 Stage 1 的 46.3% 间接支撑；第三条落在 §2.3 的六工具 harness 与 §4.4 的 BOP 真实图像实验。

---

## 3️⃣ 方法解读

### 组件1：冻结教师双分支特权蒸馏（Frozen-Teacher Dual-Branch Privileged Distillation）

是什么。一对同模型家族的模型：教师 $\pi_T$ 冻结，学生 $\pi_\theta$ 可训。每个任务实例 $\xi$ 从同一初始状态出发，学生滚 $G=8$ 条轨迹，教师滚 $G_T=8$ 条；教师轨迹被 loss mask 掉、也不进入组的均值与标准差，只作为在线参照给学生的轨迹打分。

为什么需要。如果教师只通过一个 0/1 的成功标量影响学生，它退化成一个“成功率更高的普通 rollout”，无法告诉学生“差多少”。直接做 token 级模仿（on-policy distillation）又要求学生与教师在同一词表下对齐，并把学生锁进教师的表达形式。这里的取舍是：只在结果不一致的边界样本上，用与语言解耦的物体运动当奖励，让学生保留自己的解法。

怎么做。优化器沿用 DAPO 动态采样（丢掉组内方差为 0 的组）与 GRPO 组归一化优势。式 (1) 是 token 平均的策略梯度：

$$\mathcal{L}(\theta)=-\frac{1}{\sum_{i\in\mathcal{B}}|\mathcal{M}_i|}\sum_{i\in\mathcal{B}}\sum_{t\in\mathcal{M}_i}\hat{A}_i\log\pi_\theta(y_{i,t}\mid c_{i,t}),\qquad \hat{A}_i=\frac{R_i-\mu_S}{\sigma_S+\varepsilon}.$$

其中 $\mathcal{B}$ 是 batch 里的有效组，$\mathcal{M}_i$ 是第 $i$ 条轨迹的补全 token 集合。这一式没有重要性裁剪、没有 KL 惩罚，每个训练步只做一次梯度更新；异步 rollout 最多滞后 4 个版本，作者用 sampler top-32 log-prob 上的 score centering 纠正 off-policy 偏差（附录 A）。

代价。每步多滚 8 条教师轨迹（xhigh 档下 token 数更高），论文没有单独报告教师 rollout 的成本。教师与学生的结果只有成功/失败两个值，信号只落在（教师成功、学生失败）与（教师全败、学生成功）两个象限，两边都成功或都失败时额外信息为零。

> [!ed-quote] 全文押的一句话
> 把教师从“示范动作”降级成“对照结果”，押注的是结果层面的对比就足以提供梯度——这个押注在 LIBERO 上成立，在教师也解不了的任务上不成立（那部分只能等 Boost 之后学生自己找）。

![Figure 2：双分支训练流程](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_f15441703c475f66fb482fddbab0867d1b1ad03c534f10c6d6971634fb95a5b9.png)

*图注：Figure 2（以 Robota-PD-Lite 为例）。a：Stage 1 教师与学生分别 RL，Stage 2 冻结教师、两条分支从同一初始状态各滚 8 条（教师无梯度）；b：每条学生 rollout 拿任务、感知（对真值）、轨迹（只在教师成功学生失败时）三份奖励，$\lambda_{\text{perc}}+\lambda_{\text{traj}}<1$ 保证任何成功排在失败前；c：只对学生的 token 做策略梯度，超越教师的那次成功走 Boost，部署只留学生加 RGB。*

### 组件2：轨迹奖励（Trajectory reward）

是什么。把教师滚出来的物体运动当参照、把学生的物体运动与之对齐的密集奖励，只在教师成功（$R_T^{\max}=1$）、学生失败（$s_i=0$）时激活。

为什么需要。二值结果太稀，学生失败时不知道哪一步错了。轨迹奖励把密集信号放在“可恢复的失败”上：只奖励移动了哪些物体、移得离教师多近，不要求机械臂轨迹相似。

怎么做。式 (2)：

$$S_{\text{traj}}(\tau_i,\tau_T)=\left[\frac{1}{|\mathcal{O}_{\text{act}}|}\sum_{o\in\mathcal{O}_{\text{act}}}\big((1-w_r)s_{\text{obj}}(o)+w_r s_{\text{reach}}(o)\big)\right]\cdot\max\left(0,1-\eta_{\text{rej}} r_{\text{rej}}^S\right).$$

- $\mathcal{O}_{\text{act}}$ 是“active objects”：教师移动超过阈值 $\delta_T=0.02\text{ m}$ 的物体集合；
- $s_{\text{obj}}(o)\in[0,1]$ 由目标进展与动态时间规整（DTW）下的 3D 路径相似度组合，只有学生真的移动了该物体（至少 $\delta_S=0.015\text{ m}$）才计入；
- $s_{\text{reach}}(o)$ 是夹爪靠近物体的程度（$w_r=0.20$），给训练早期还移不动东西的学生一点信号；两项都随距离按长度尺度 $\sigma=0.15\text{ m}$ 指数衰减；
- 最后一项按无效调用占比 $r_{\text{rej}}^S$ 折扣（$\eta_{\text{rej}}=0.15$），使 $S_{\text{traj}}\in[0,1]$；
- 教师有多条成功轨迹时取对齐最好的那条：$S_{\text{traj}}(\tau_i,\{\tau_T^{(k)}\})=\max_{k:\ R_{\text{task}}(\tau_T^{(k)})=1} S_{\text{traj}}(\tau_i,\tau_T^{(k)})$。

它按 $\lambda_{\text{traj}}=0.30$ 进入回报，且只在 $R_T^{\max}=1$ 且 $s_i=0$ 时出现。拿黑碗那条任务说：教师 xhigh 把碗从桌面提到盘子上方，被位移超过 0.02 m 的碗就是 $\mathcal{O}_{\text{act}}$；学生 low 档失败时，只要夹爪靠近了碗，$s_{\text{reach}}$ 就先给一点分，碗被移动过之后 $s_{\text{obj}}$ 再接上。

代价。要求仿真器提供物体位姿与位移，还要人工定 $\delta_T,\delta_S,\sigma,w_r,\eta_{\text{rej}}$（附录给了值，没做敏感性分析）。它只对“教师能解而学生不能”的状态有效，教师也解不了的任务拿不到任何信号。论文没有单独的消融。

### 组件3：超越教师 Boost 与组归一化压缩

为什么需要。先看作者自己推的一个事实（式 3 的推导见下节）。理想化的组里有 $m$ 个成功、平均回报 $\bar{R}_+$，$G-m$ 个失败、平均回报 $\bar{R}_-=\bar{R}_+-\Delta$，组均值 $\mu_S=\bar{R}_-+(m/G)\Delta$，组标准差 $\sigma_S=(\Delta/G)\sqrt{m(G-m)}$，于是成功样本的优势

$$\hat{A}_i=\frac{\bar{R}_+-\mu_S}{\sigma_S}=\sqrt{\frac{G-m}{m}}.$$

我在工具里复核过：$G=8$ 时 $m=1,2,4,6$ 分别得 2.65、1.73、1.00、0.58——组里一半以上样本成功时，成功这件事的优势已经掉到 1 以下；$m=G$ 时 $\sigma_S=0$，整组被过滤。作者把这叫 group-normalization compression。它的后果是：<span class="mark-strong">学生越强，它自己发现的、教师做不到的成功越得不到梯度</span>。

怎么做。式 (4) 直接替换优势：

$$\tilde{A}_i=\begin{cases}(1+\beta)\max(\hat{A}_i,a_{\text{floor}}), & s_i=1,\ R_T^{\max}=0,\ \text{教师组完整}\\[2pt] \hat{A}_i, & \text{否则}\end{cases}$$

$\beta=0.35$，$a_{\text{floor}}=0.25$。于是“教师全败而学生成功”的成功至少有 $(1.35)\times 0.25=0.3375$ 的优势，严格高于组内任一失败（失败者优势为负）。教师组完整指 $G_T$ 条教师轨迹都在超时前结束，避免把“教师没跑完”误判成“教师失败”。改的只是优势、不改回报本身，所以学生可以持续越过冻结教师，教师不会成为天花板。

代价。$\beta$ 与 $a_{\text{floor}}$ 没有扫描；一个被 boost 的成功可能盖过组里另一个本来优势更高的成功（它把“超越教师”这一类的权重大过其他成功），这是有意的取舍但没有讨论。教师轨迹超时会直接关掉这条信号。

### 组件4：CoT 奖励（Robota-PD-Fast 专用）

是什么。对每轮 thinking token 数 $L_j$ 的两段式奖励：超长罚、成功且简洁奖。

为什么需要。只罚长度会让模型用“截短思维链”换奖励，连任务成败一起赔进去；只奖成功又会在失败样本上留下“更长但更差”的偏好。要把“成功优先”用硬约束锁住，再在成功内部奖励简洁。

怎么做。Fast 的回报是式 (5)：$R_i=R_{\text{task}}(\tau_i)+\lambda_{\text{traj}}\mathbb{I}[R_T^{\max}=1,s_i=0]S_{\text{traj}}+R_{\text{cot}}(\tau_i)$。三个阈值 $L_{\text{floor}}=256<L_0=1024<L_{\text{cap}}=3072$ 个 thinking token/轮。归一化越界 $e_j=\operatorname{clip}\big((L_j-L_0)/(L_{\text{cap}}-L_0),0,1\big)$，式 (6) 的惩罚是

$$R_{\text{pen}}(\tau_i)=\begin{cases}-\lambda_{\text{pen}}, & \text{耗尽 response 预算}\\[2pt] -\lambda_{\text{pen}}\big(w_m\bar{e}+(1-w_m)\max_j e_j\big), & \text{否则}\end{cases}$$

$\bar{e}$ 是所有轮的均值、$w_m=0.50$：均值项压“整条轨迹都啰嗦”，最大值项压“某一轮卡住”。式 (7) 的成功门控奖是

$$R_{\text{bonus}}(\tau_i)=\lambda_{\text{bonus}}\,\mathbb{I}[\text{valid success}(\tau_i)]\operatorname{clip}\!\left(\frac{L_0-\bar{L}}{L_0-L_{\text{floor}}},0,1\right),$$

$\lambda_{\text{bonus}}=0.08$，$\bar{L}$ 是各轮均值；valid success 排除预算耗尽与解析错误。关键约束是 $\lambda_{\text{pen}}+\lambda_{\text{traj}}<1$：成功最差拿 $1-0.20=0.80$，失败最好拿 0.30，任何成功都排在任何失败前面，学生没法拿任务成功换简短。回到黑碗那条任务：PEAR low 档第 1 轮就写到 8,383 个 token，$e_j$ 被截到 1 吃满惩罚；训练后的学生第 6 轮只写 <span class="mark-number">36</span> 个 token，$\bar{L}$ 落在 $L_{\text{floor}}$ 之下，bonus 拿满。

代价。阈值的绝对刻度依赖 tokenizer（256 个 thinking token 约两句话），换词表要重调；bonus 只给 valid success，早期成功不稳定时奖励很稀。

![Figure 3：Robota-PD-Fast 的训练与案例](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_d8cfb57e2ae695ca1229bbde2884e22673544ac1956b838625f9cd58d8fe4bad.png)

*图注：Figure 3。a：教师 xhigh、学生 low 从同一 PEAR checkpoint 出发，回报由任务 + 轨迹 + CoT 三部分组成，右侧折线是每轮 thinking token 从约 764 降到约 340；b：黑碗任务的三种结局——PEAR xhigh 17.3k token 成功（第 10 轮）、PEAR low 13.4k 失败（第 11 轮）、Robota-PD-Fast low 2.1k token 成功（第 9 轮，比 xhigh 少 8.2 倍）。*

### 组件5：显式感知 harness 与感知奖励（Robota-PD-Lite 专用）

是什么。一个只有确定性几何、不含任何视觉模型的工具层。模型每轮看到两张已标定的 RGB 视图（cam_high、cam_right_wrist）、本体状态、语言指令和压缩过的交互历史，输出一个 JSON：工具调用来自 {locate, measure, look, reach, note, finish}，再加笛卡尔运动增量，由 IK 执行。

为什么需要。让模型直接回归 3D 位姿，学到的常常是“模拟器的几何习惯”而不是可迁移的几何——Table 3 里 PEAR 的 3D 误差不降反升（3.11→3.30 cm）就是证据。harness 把感知拆成模型擅长的指认（2D 坐标、轮廓）和它不擅长的数值推理（三角化、平面求交），后者交给精确的几何引擎；每一步的估计还能和真值对照，于是可以单独给它感知奖励。

怎么做。三个关键调用：

- **locate**：模型给归一化 2D 坐标 $u$，用内外参反投影成视线。多视角时做最小二乘三角化，最小化点到各条视线的距离 $\min_X\sum_v\lVert(I-d_vd_v^\top)(X-c_v)\rVert^2$，正规方程为 $AX=b$，其中 $A=\sum_v(I-d_vd_v^\top)$，算出的就是 $X^*=A^{-1}b$；单视角与高度 $h$ 的平面求交。返回 $xyz$、重投影误差与敏感度。
- **measure**：把轮廓点投到平面 $z=h$，拟合最小面积有向框，返回长宽与抓取 yaw。
- look 把重投影点叠回图像，reach 检查 IK 是否可达。

动作执行是位姿增量不超过 0.40 m、90°，沿笛卡尔直线走、再解 IK 成关节，返回 reached / contact / unreachable。教师特权只发生在教师侧：把 locate 的 $u$ 与 measure 的 $h$ 换成投影后的模拟器真值坐标，然后跑同一套几何——结果与真值相差 2 mm 以内就接受，否则把小数位加到三位重算，再不行退回教师自己的输入（附录 A）。

感知奖励。式 (8) 在任务奖励加轨迹奖励之上加 $\lambda_{\text{perc}}S_{\text{perc}}$（$\lambda_{\text{perc}}=0.30$）。$S_{\text{perc}}$ 取每个任务物体最后一次 locate/measure 调用，与真值比三项：识别（面积归一化的 2D 像素误差）、深度（3D 点或高度误差）、位姿（平面协方差的 Bures 距离）。每个误差 $e$ 用 log-linear 锚点映射到 $[0,1]$：$s(e)=1$ 若 $e\le e_{\min}$，否则 $\operatorname{clip}\big(\ln(e_{\max}/e)/\ln(e_{\max}/e_{\min}),0,1\big)$，再对三轴与物体取平均。$\lambda_{\text{perc}}+\lambda_{\text{traj}}<1$ 再次保证成功优先。

两阶段训练。Stage 1 教师和学生分别训：教师用特权 harness 训 158 步、约 0.6k 等效 H100 小时，只用任务奖励；学生从冷启动在无特权 harness 里训 162 步、约 2k 小时，用任务加感知奖励，不用轨迹奖励。Stage 2 从 step-162 学生出发，冻结 step-158 教师，打开轨迹奖励与 Boost，再训 219 步，累计约 4.7k 小时。四 suite 扩展沿用 step-219 学生，加入 LIBERO-Long 并配四 suite 教师，再训 134 步（全 40 任务）加 64 步（教师能解的 34 个任务），累计 6k+。

代价。几何建立在“已标定相机 + 桌面平面 $z=h$ + 静止物体”上；物体堆叠、非平面放置、标定漂移都会让引擎失效。look/note 这类调用没有单独奖励。Stage 1 教师与学生的算力要算进总成本。

![Figure 4：显式感知 harness](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_9bee98f5977b999307b2f0d8f199d99bf7246489f99f0556fb87e51ac0a22890.png)

*图注：Figure 4。a：三种能力（locate 识别、locate 测深、measure 测位姿）各自对应 VLM 写什么、harness 算什么、返回什么、教师替换什么、奖励怎么记；b：LIBERO 场景里两路相机的基线与 56.2° 视线角，三角化出 $X^*=A^{-1}b$，measure 给出 0.101×0.099 m 的足迹与 73.6° 轴角；c：同一套几何程序两种角色，教师注入真值、学生用自己预测的 $u,h$，动作执行到 reached/contact/unreachable 后进入下一轮。*

### 端到端数据流

一次训练 step 的模样：采样 16 个任务组 → 每组在同一初始状态下各滚 8 条学生、8 条教师轨迹 → 模型读两路 RGB 与本体状态 → 输出 JSON（工具调用加位姿增量）→ harness 做几何并回填重投影/误差 → 仿真器执行并返回下一帧 → 片段结束得到 0/1 任务奖励 → 若教师成功且学生失败用该轨迹算 $S_{\text{traj}}$，若学生成功而教师全败记 Boost，Lite 另算 $S_{\text{perc}}$ → 组内标准化 → 必要时 Boost → token 平均策略梯度更新 $\theta$ → 部署只留学生加 RGB。

### 关键公式复核

这一节把散在组件里的式子串成一条能自己复核的推导链，编号都是原文编号。

式 (3) 的两步推导。组内 $m$ 个成功、$G-m$ 个失败，两类各取均值 $\bar{R}_+$ 与 $\bar{R}_-=\bar{R}_+-\Delta$。组均值按样本数加权：

$$\mu_S=\frac{m\bar{R}_++(G-m)(\bar{R}_+-\Delta)}{G}=\bar{R}_+-\frac{G-m}{G}\Delta .$$

忽略类内散布后，成功点距 $\mu_S$ 为 $(G-m)\Delta/G$、失败点距 $\mu_S$ 为 $m\Delta/G$，于是

$$\sigma_S=\sqrt{\frac{m}{G}\Big(\frac{G-m}{G}\Delta\Big)^2+\frac{G-m}{G}\Big(\frac{m}{G}\Delta\Big)^2}=\frac{\Delta}{G}\sqrt{m(G-m)} .$$

一除，$\Delta$ 正好消掉：$\hat{A}_+=(G-m)/\sqrt{m(G-m)}=\sqrt{(G-m)/m}$，$\hat{A}_-=-\sqrt{m/(G-m)}$。

> 人话：组内标准化把“成功比失败好多少”这个绝对差值约掉，只留下“组里成功的人有多少”这个比例——成功的人越多，成功这件事反而越不值钱。

式 (4) 的保序性。在归一化之前，任一成功回报至少是 $1-\lambda_{\text{pen}}=0.80$，任一失败回报至多是 $\lambda_{\text{traj}}=0.30$（Lite 里是 $\lambda_{\text{perc}}+\lambda_{\text{traj}}=0.60$），所以组内标准化之前成功就严格排在失败前面；标准化是组内的正比例仿射变换，不改变次序。Boost 把“超越教师”的成功优势抬到至少 $(1+\beta)a_{\text{floor}}=0.3375>0$，失败的优势一律为负，于是抬完之后仍然排在失败前面。作者说“任何成功都压过任何失败”，靠的正是这两个不等式，而不是经验调参。

> 人话：先把“成功”的分数底线下压到 0.8、把“失败”的上限封在 0.3，再谈长短奖励，任务成败就不会被长度奖励换走。

式 (6)–(7) 为什么不会诱导“少想就交卷”。$L_{\text{floor}}=256$ 以下 bonus 取满、$L_0=1024$ 以上开始罚、$L_{\text{cap}}=3072$ 罚满；均值与峰值各占一半，所以“整体啰嗦”和“单轮卡住”都会被罚。而 bonus 只在 valid success 上发，失败轨迹不会因为短而拿奖。

> 人话：长度只在成功样本内部算钱，失败样本再短也没有奖励可拿。

harness 的三角化。每路视图给一条射线：相机中心 $c_v$、单位方向 $d_v$。点到直线的平方距离是 $\lVert(I-d_vd_v^\top)(X-c_v)\rVert^2$，对 $X$ 求导置零得正规方程

$$\Big(\sum_v(I-d_vd_v^\top)\Big)X=\sum_v(I-d_vd_v^\top)c_v ,$$

即 $AX=b$、$X^*=A^{-1}b$，$A$ 是 $3\times3$ 对称阵。单视角时解 $c+td$ 与 $z=h$ 的交点：$t=(h-c_z)/d_z$。

> 人话：两条视线不会正好交于一点，那就找一个“离两条线都最近”的点；只有一路相机就直接和桌面求交点。

超参速查（附录 Table 5/6）。

| 符号 | 值 | 作用 |
|---|---|---|
| $G,\ G_T$ | 8, 8 | 学生与教师每组的 rollout 数 |
| $\lambda_{\text{traj}}$ | 0.30 | 轨迹奖励权重（仅教师成功学生失败时） |
| $\beta,\ a_{\text{floor}}$ | 0.35, 0.25 | Boost 系数与优势下限 |
| $L_{\text{floor}},L_0,L_{\text{cap}}$ | 256 / 1024 / 3072 | thinking token 死区下限、免罚上限、罚满上限 |
| $\lambda_{\text{pen}},w_m$ | 0.20, 0.50 | 长度惩罚权重、均值项占比 |
| $\lambda_{\text{bonus}}$ | 0.08 | valid success 的简洁奖 |
| $\lambda_{\text{perc}}$ | 0.30 | 感知奖励权重 |
| $\delta_T,\delta_S,\sigma,w_r,\eta_{\text{rej}}$ | 0.02 m, 0.015 m, 0.15 m, 0.20, 0.15 | 轨迹奖励的位移阈值、长度尺度、接近权重、拒绝折扣 |

---

## 4️⃣ 实验部分怎么读

### 实验设置

训练。veRL 全异步，训练器与 rollout 池分离；基础模型 Qwen3.8-27B；LIBERO three-suite（Spatial/Object/Goal，30 个任务）训练，四 suite 加 LIBERO-Long（40 个任务）。Fast 从 PEAR LIBERO-only 的 step-225 起（未在 RoboDojo 上训练过），40 步、约 0.2k 等效 H100 小时、64 张 H100。Lite 两阶段见上。

评测。LIBERO three-suite 每 suite 10 任务 × 50 试 = 1,500 集，每试一次 rollout；four-suite 40 任务 × 50 = 2,000 集；RoboDojo 328 集（双机械臂、两个没见过的任务 General Pickup 与 Align Blocks）；LIBERO-Plus 10,029 集（7 个扰动维度）、LIBERO-Pro 7,999 集（4 类）；BOP YCB-Video 500 对已标定双目 RGB-D（12 个桌面场景、21 个物体，视线夹角 15°–65°，基线至少 0.12 m，Parsed-Only）；9 个通用基准。

基线。base Qwen3.8-27B（black-box 与 harness 两种协议）；作者自己复现的 black-box PEAR LIBERO-only（同约 4.7k 预算）；PEAR LIBERO-only†（step 148，13k+，同三 suite 训练）；PEAR LIBERO-only 最终权重（step 225，20k+，四 suite 训练，两种协议都测）。指标是成功率（%）、每轮平均 thinking token、等效 H100 GPU 小时；BOP 用 $S_{\text{perc}}^{\text{BOP}}=\frac13(s_{\text{rec}}+s_{\text{dep}}+s_{\text{3d}})$、MaskBoth、DepMAE、3DMAE、Reproj。

未报告：训练随机种子、评测重复与置信区间、教师 rollout 的单独成本、等效 GPU 小时的换算系数、教师组完整性过滤掉多少组。

### 核心结果

Robota-PD-Fast（Figure 5）。LIBERO four-suite 2,000 集上，low 档从 13.3% → <span class="mark-number">46.3%</span>（论文写 +33.1 点；我算 46.3−13.3=33.0，差 0.1 是四舍五入），每轮 thinking token 从 0.92k → 0.37k（2.49 倍）。四个 suite 全涨：Spatial 13.6→58.0、Object 22.8→72.4、Goal 15.8→40.0、Long 0.8→14.8；论文特别标注 Fast 没训过 LIBERO-Long，只是起点 checkpoint 训过。零样本 <span class="mark-entity">RoboDojo</span> 328 集：17.7% → 29.3%，General Pickup 28.2→38.7、Align Blocks 7.3→20.0；token 1.12k → 0.42k（2.67 倍），Align Blocks 1.38k→0.48k。

![Figure 5：Fast 与 PEAR 在 low 档的对比](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_47a15c115f7988e0708bde87f7daa9ec48a779e7c744ebd8e8e3ba9a8a799de9.png)

*图注：Figure 5。上排成功率、下排每轮 thinking token；左 LIBERO four-suite（2,000 集）、中 RoboDojo（328 集）、右汇总。灰色是 PEAR (low)，绿色是 Robota-PD-Fast：汇总从 13.3% 到 46.3%（+33.1 点）、17.7% 到 29.3%（+11.6 点）；token 从 0.92k 到 0.37k、1.12k 到 0.42k。*

Robota-PD-Lite（Table 1 / Figure 6）。base 不加 harness 是 1.9%，加 harness 零样本 <span class="mark-number">10.8%</span>（Object 1.8→11.8、Goal 2.8→14.4）。Stage 1 教师（harness + GT）0.6k 到 72.0%；Stage 1 学生（harness，2k）到 46.3%；Stage 2 累计 4k+ 到 <span class="mark-number">72.7%</span>。同为 4k+ 预算的复现 PEAR 是 33.9%；官方 PEAR†（13k+）是 73.6%，最终 PEAR（20k+）81.4%；把 PEAR 的最终权重接上 harness 只得到 21.3%——一个训成输出位姿的策略不会用 harness，<span class="mark-strong">harness 得在 RL 里学</span>。

![Figure 6：three-suite 训练曲线与算力对照](/img/robota-pd-privileged-distillation-for-robot-use-agents/img_1fc33edcb36081f11c15414fc7d492390d89a76abe70fea3fd2bc284eeae1828.png)

*图注：Figure 6。a：横轴累计等效 H100 小时（0–5k），纵轴训练成功率；三段依次是 Stage 1 教师（约 0.6k，平台 72.0%）、Stage 1 学生（约 2k，平台约 35%）、Stage 2 蒸馏（约 2.7k 起，升到 70.6%），灰线是复现 PEAR 的 35.1%；b：1,500 集全量评测的成功率—算力散点，Robota-PD-Lite 72.7% @4k+，复现 PEAR 33.9% @4k+，PEAR† 73.6% @13k+，PEAR 81.4% @20k+。*

四 suite 与扰动（Table 2 / Figure 7）。三 suite 模型不训 Long，零样本 Long 33.4%、总 62.9%（PEAR† 64.9%）；加 Long 续训到 6k+ 后 77.0/91.0/69.0/48.0、总 71.3%，PEAR 最终 74.4%（20k+），只在 Goal 上领先（69.0 vs 61.4）。扰动评测：LIBERO-Plus 61.3% vs 62.2%，LIBERO-Pro 61.7% vs 62.1%；相对各自 LIBERO 基线只掉 10.0/9.6 点，PEAR 掉 12.2/12.3 点。但分项里 Plus 7 维有 6 维低于 PEAR，最大是 Noise 46.0 vs 60.0（−14.0）；唯一大胜是 Initial State 61.7 vs 37.9（+23.8），这与 harness 每步从当前手臂位置用 IK 规划有关。Pro 的 Task 62.0 vs 57.4 领先，Semantic 70.8 vs 73.3、Object 55.7 vs 60.2 落后。

真实图像 3D 感知（Table 3）。500 对 <span class="mark-entity">BOP YCB-Video</span> 双目图像、零样本、Parsed-Only：base 综合 0.7880 / MaskBoth 83.8% / DepMAE 1.72 / 3DMAE 3.11 / Reproj 7.94；PEAR LIBERO-only 0.7756 / 85.8% / 1.89 / 3.30 / 7.84；Robota-PD-Lite 0.7938 / 86.1% / 1.58 / 2.85 / 6.96。相对 PEAR：深度误差 −16.4%、3D 误差 −13.6%、重投影 −11.2%；相对 base：−8.1%、−8.4%、−12.3%。中位深度误差几乎一样（0.97 vs 0.95 cm），均值改善来自尾部。

通用能力（Table 4）。文本推理平均 87.2（base）/ 87.3（Qwen3.8-27B-PEAR）/ 89.0（Robota-PD-Lite）；AIME 2026 100.0、LiveCodeBench v6 91.4、IFBench 75.7、MMMU 82.7 都高于 base；最大下降是 ERQA 68.5→67.0（PEAR 66.5）。多模态平均 77.2 / 76.8 / 77.0。base 与 PEAR 的分数取自 PEAR 论文，不是作者重测。

| 指标 | 基线（预算） | 本文方法（预算） | 差值 | 原文位置 |
|---|---|---|---|---|
| LIBERO four-suite 成功率（low 档） | PEAR 13.3% | Robota-PD-Fast 46.3% | +33.1 点（复算 33.0） | Fig 5 / §4.1 |
| LIBERO four-suite 每轮 token | PEAR 0.92k | 0.37k | −2.5 倍 | Fig 5 / §4.1 |
| RoboDojo 零样本成功率 | PEAR 17.7% | 29.3% | +11.6 点 | Fig 5 / §4.1 |
| LIBERO three-suite 成功率 | PEAR† 73.6%（13k+） | 72.7%（4k+） | −0.9 点，算力 2.7 倍少 | Table 1 |
| LIBERO four-suite 成功率 | PEAR 74.4%（20k+） | 71.3%（6k+） | −3.1 点 | Table 2 |
| BOP 3DMAE | PEAR 3.30 cm | 2.85 cm | −13.6% | Table 3 |

### 消融与公平性

没有组件消融：Trajectory reward、Boost、CoT reward、Perceptual reward 四个新件没有一个被单独拿掉做过对照。最接近的是 Stage 1 student（无轨迹奖励、无教师）46.3% 对 Stage 2（有）72.7%，但两者同时差 219 步训练，不是单变量对照。

预算对齐：官方 PEAR† 13k+ 与 PEAR 最终 20k+ 是外部参照；作者复现 PEAR 用同约 4.7k 预算得 33.9%，是同预算对照。但复现用的代码、超参、是否收敛都没披露。

> [!ed-warning] 归因缺口
> Stage 1 学生靠 harness 加感知奖励、只用 2k 就超过复现 PEAR 的 4k+ 33.9%。“省 2.7 倍算力”的大头可能来自 harness 与感知奖励，而不是特权蒸馏本身；论文没有“同 harness 继续训、但关掉教师与轨迹奖励”的对照。

样本量：1,500/2,000/328 集，没有置信区间。我按独立伯努利估的 1σ：1,500 集上约 1.15 点，2,000 集上约 1.0 点，328 集上约 2.5 点。72.7 vs 73.6 的 0.9 点差落在噪声内，“on par”站得住；71.3 vs 74.4 的 3.1 点约 2.2σ，不该被轻描淡写。训练次数：未报告多种子；Table 1/2 每个数只有一次训练 run 的一次评测。

### 训练细节

Fast：64 张 H100（2 个 trainer 节点 + 6 个 rollout 节点），48 张用于 rollout（12 个 TP=4 vLLM 副本：6 学生 6 教师），LMCache 每副本 700 GB host tier、32 sessions/副本、冻结 MTP 3 个 draft token；16 张用于训练，FSDP8×SP8、32,768 tokens/GPU、FlashAttention-3（文本）与 2（视觉）、梯度检查点；AdamW 学习率 $10^{-6}$、每步一次更新、16 个过滤后组、温度 1.0、最大序列 262,144（4,096 prompt + 258,048 response）。

Lite：Stage 1 教师 32 张 H200，Stage 1 学生与 Stage 2 各 16 张 GB200；harness 每轮 4,000 token 预算、96,136 token 上下文截断、每 episode 最多 300 次回答；最大序列 164,096（40,960 prompt + 123,136 response）。

异步：最多滞后 4 个版本；top-32 score centering、无 truncated importance sampling；LMCache 卸载 prefix KV；GB200 用 GPU prefix cache 加 TensorRT-LLM attention；双分支里教师副本不接权重更新；双方都用冻结的 MTP 层做 speculative decoding。未报告随机种子、各超参敏感性、教师组完整性过滤掉的比例、失败案例分布。

---

## 5️⃣ 学术评价

读完的总体判断：<span class="mark-strong">机制层面有一个可复核的推导，证据层面缺一组关键对照</span>。下面把这两方面分开写：好在哪里、空在哪里，以及每一项判断对应到哪张表或哪个实验。

**优点：**

1. **把特权信息的注入点从梯度移到结果对照，机制干净**：式 (2) 只依赖物体位移与 DTW 路径相似，不要求学生与教师 token 对齐；Table 1 里同 4k 预算的复现 PEAR 33.9% 对 Robota-PD-Lite 72.7%，是同预算、同起点的对照。
2. **式 (3) 的组归一化压缩推导可复核**：结论 $\hat A=\sqrt{(G-m)/m}$ 与 $\Delta$ 无关，解释了“越训越没梯度”的机制，式 (4) 是对这一机制的直接补丁，不是叠技巧。
3. **harness 解决了一个具体的失败**：PEAR 的 3D 误差 3.30 cm 比 base 3.11 cm 还大，说明 black-box 位姿预测在拟合模拟器几何；同一训练范式换到 harness 后 3D 降到 2.85 cm，零样本真实图像上也成立。
4. **约束是显式的**：$\lambda_{\text{pen}}+\lambda_{\text{traj}}<1$ 与 $\lambda_{\text{perc}}+\lambda_{\text{traj}}<1$ 把“成功优先”变成算术事实，避免了 reward shaping 里常见的拿成功率换缩短。

**局限：**

1. **缺组件消融**：四个新件没有一个单独拿掉过，机制归因只到“整包有效”。
2. **缺无教师对照**：Fast 没有“同一 checkpoint 继续 low-effort RL、只用任务奖励”的对照；Lite 没有“同 harness 续训但不加教师/轨迹奖励”的对照。没有这两个对照，13.3→46.3 与 2.7 倍省算就不能全记在特权蒸馏头上。
3. **统计不完整**：单次 run，无种子、无置信区间；1–3 点的差距在噪声边缘。
4. **鲁棒性并未全面占优**：LIBERO-Plus 7 维里 6 维低于 PEAR，Noise 低 14.0 点；“掉得少”部分因为起点低（71.3 vs 74.4），不是绝对更鲁棒。
5. **场景单一**：仅 Qwen3.8-27B、仅 LIBERO 与 RoboDojo 仿真；真实机器人只做了离线 BOP 3D 评测，没有闭环实机。
6. **算力口径不透明**：等效 H100 小时怎么折算 H200/GB200、教师 rollout 是否计入、教师组完整性过滤掉多少组，都没报告。

---

## 6️⃣ 局限与可扩展方向

1. **假设**：省算的大头来自特权蒸馏。改变：从 Stage 1 student（2k）继续训 219 步，但关掉教师与轨迹奖励。指标：1,500 集 three-suite 成功率与总 GPU 小时。推翻条件：若也能到 72% 左右，“省 2.7 倍”的归因不成立。
2. **假设**：CoT 奖励与轨迹奖励各自贡献一半。改变：分别关闭 $R_{\text{cot}}$ 与 $S_{\text{traj}}$（保留 Boost）。指标：low-effort 成功率与每轮 thinking token。推翻条件：若关掉 CoT 后 token 仍降到 0.37k，说明长度是 RL 自己压下去的。
3. **假设**：同源教师是必要条件。改变：把教师换成更强的跨家族模型。指标：成功率、token 数、训练算力。推翻条件：若跨家族教师的增益不增甚至更差，“同源加同起点”才是关键。
4. **假设**：harness 的平面假设限制外推。改变：在堆叠物体、非平面放置、相机标定漂移的场景测。指标：成功率与 3D 误差。推翻条件：若成功率掉到黑盒水平以下，说明这套几何先验不是免费午餐。
5. **假设**：感知奖励能把 3D 能力迁到真机。改变：做真机闭环评测或少量真机微调。指标：真实抓取成功率。推翻条件：若离线 3D 误差改善而真机成功率不升，说明离线指标与闭环能力脱节。

---

## 7️⃣ 最后总结

最硬的一块是用“同起点、不同特权”的对照把特权信息从监督信号降级成奖励信号，让纯 RL 也能用一个冻结的同源教师；Fast 用推理档差、Lite 用模拟器真值，是同一机制的两个实例。最值得盯的证据是 Table 1 与 Figure 6 里同 4.7k 预算下 33.9% 对 72.7% 的对照，以及式 (3) 那段可复核的组归一化压缩分析；最虚的是没有任何组件消融——四个新件里谁是主力，作者没有给出单独证据。真实图像上的 3D 改善（3.30→2.85 cm）只来自离线 BOP 评测，闭环真机仍是空白。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. Robota-PD 让冻结教师只通过“结果对照”影响学生：教师成功、学生失败给轨迹奖励，学生成功、教师全败给 Boost，学生不模仿一个 token。
> 2. 组归一化会把超越教师的成功优势压到 $\sqrt{(G-m)/m}$，Boost 用 $(1+\beta)\max(\hat A,a_{\text{floor}})$ 把它托回 0.34 以上。
> 3. 同 4.7k 等效 H100 小时预算，Robota-PD-Lite 72.7% 对复现 PEAR 33.9%；但缺组件消融，省算归因还没拆开。
