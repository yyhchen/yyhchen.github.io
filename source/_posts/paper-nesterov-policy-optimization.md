---
title: "Paper精读｜Nesterov Policy Optimization"
date: '2026-12-29T13:45:00+08:00'
updated: '2026-12-29T13:45:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 强化学习
  - Off-policy RL
  - 策略优化
categories: [强化学习与后训练, Paper]
banner_img: /img/nesterov-policy-optimization/img_21c33d2d0f84c7fc6dfc5c7265cc1e22261ed4ebb5ea1fc104cd0bafdfa8ecbd.png
banner_img_height: 30
excerpt: "NPO 用无重要性比率的 PMD 残差方差回归与 Nesterov 移动锚，在 35B 异步 FP4 训练里把 Countdown Pass@1 推到 83.98%、三环境 Agentic 平均 85.81%，通用文本困惑度偏移几乎贴着 0。"
math: true
---

# Paper精读｜Nesterov Policy Optimization

> [!abstract] 一句话结论
> NPO 把 off-policy RL 的更新目标从"用重要性比率重加权"换成"对 <span class="mark-entity">Policy Mirror Descent</span> 最优性条件的残差做方差回归"：在行为策略 $\mu$ 下最小化 $\log(\pi_\theta/\pi_{\phi_k})-A_\mu$ 的方差，得到一个不含比率、带解析锚正则的损失，锚 $\phi_k$ 则由慢平均与前瞻两层拼成。Qwen3.6-35B-A3B 的异步 FP4 训练里，Countdown Pass@1 到 <span class="mark-number">83.98%</span>（最强基线 68.16%），三环境 Agentic 平均 <span class="mark-number">85.81%</span>（最强基线 63.15%），峰值处通用文本困惑度偏移落在 <span class="mark-number">±0.05</span> 内。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Nesterov Policy Optimization
> - **arXiv**：[https://arxiv.org/abs/2612.41057](https://arxiv.org/abs/2612.41057)
> - **作者**：Yuzhong Zhao\*, Lingjie Jiang\*, Yilin Jia, Xun Wu, Daixuan Cheng, Tengchao Lv, Zhiliang Peng, Shaohan Huang, Li Dong, Lei Cui, Furu Wei（\* 共同一作）
> - **机构**：Microsoft Research
> - **日期**：2026-12-24
> - **代码**：https://github.com/callsys/NPO
> - **阅读范围**：正文 §1–§5 + 附录 A–D；Table 1–7、Figure 1–5 逐项核对

---

## 1️⃣ 论文想解决什么问题

RLVR 的教科书假设是 on-policy：采样用的策略就是正在训练的策略，重要性比率 $\pi_\theta/\mu$ 恒等于 1，clip 只是防止一步走太远。真实流水线不是这样：rollout 在另一个推理引擎里批量生成，权重每 32 个 optimizer step 才同步一次，一条轨迹可以跨越多个版本；这篇论文更进一步，把所有 rollout 都按 W4A16（group size 128）量化再反量化生成，训练端用未量化的权重。于是每个 token 的行为分布 $\mu(\cdot\mid s)$ 既不等于 $\pi_\theta(\cdot\mid s)$，也不在整个 batch 里保持一致——这是一个"同一个样本，采样时和训练时是两个模型"的局面。

重要性比率是第一道裂缝。一条几十 token 的回答，每个 token 的 log 比率哪怕只偏 0.05 nats，乘起来也是 $e^{1.5}\approx 4.5$；偏 0.2 nats 就是 $e^{6}\approx 400$。这些偏差还在一条轨迹内高度相关（同一份 stale 权重、同一份量化误差），clip 把大比率截成常数，留下的是有偏梯度而不是小方差梯度。论文用一组对照把这点摊开：GRPO† 和 GSPO† 不重算 log-prob，直接用采样器记录的值当训练值，Countdown 上 GRPO 的 Pass@1 从 65.28% 掉到 36.91%，AIME 上从 35.69% 掉到 6.39%。比率一旦不可信，整个更新方向就不可信。

第二道裂缝在长时程。就算每一步都稳，3,200 步的更新也会把策略推离基座模型越来越远。Figure 1 右侧的 Countdown 轨迹里，SC 爬到约 60% 之后一路漂到 PPL 8.52 并归零，GRPO 在 65% 附近崩，TIS-SC 早期就崩；只有 NPO 停在 83% 附近、PPL 几乎贴着 6.5 的竖线。反方向的办法——把锚死死钉在 $\pi_0$ 上——能保住通用能力，但 KL 项会一直把策略往回拉，任务分数上不去（Figure 1 左侧示意图）。两个方向各有各的失效，论文要找的是第三条线。

它的答案要同时改两件事：更新目标不能依赖 $\pi_\theta/\mu$ 的比值，同时要有一条有记忆又不拖后腿的参照线。具体做法是把 Policy Mirror Descent 的最优性条件取对数，变成一个关于"残差"的回归问题（§3.2），再把参照线做成 $\beta$ 记忆、$\alpha$ 前瞻的 Nesterov 移动锚（§3.1/§3.3）。

拿后文反复用的 Countdown 例子说：用 11、5、13、21、2 凑 137，正确的一条是 $(13-2)+(21\times(11-5))$。假设这 8 条 rollout 来自三个版本前的量化策略 $\mu$，"21×"那一带的 token 在 $\mu$ 下概率不高、在 $\pi_\theta$ 下因为最近几步学过头已经高出一截，逐 token 的 log 比率在这里就会累积成几倍到几十倍；同一批里还有 7 条错的，它们把"21×"的位置换成别的运算。NPO 要在这批数据上做的事很具体：把成功轨迹上这些 token 的 $\log\pi_\theta$ 按优势抬高，同时让整条轨迹的 log 比率别离开锚太远；那个锚不是 $\pi_0$，它是最近约 100 步的参数平均再向当前权重前瞻 90% 的位置，所以三版本前那次更新刚学到的"先乘后加"既没被平均掉，也不会被当成要抹掉的东西。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **要回归的是 PMD 最优性条件的残差，不是奖励本身。** 状态级 PMD 的最优解有闭式 $\pi_\theta(a\mid s)\propto\pi_{\phi_k}(a\mid s)\exp A_\mu(s,a)$，取对数后 $\log(\pi_\theta/\pi_{\phi_k})-A_\mu$ 对所有动作等于同一个常数 $-\log Z_k(s)$。在 $\mu$ 下，"对所有动作相同"等价于方差为零，于是拟合最优更新不必知道那个算不出来的 $Z_k$，只要把残差方差压到零。展开方差得到"奖励对齐项 + 锚正则项 + 与 $\theta$ 无关项"，整个过程一次重要性比率都不出现；$\theta=\phi_k$ 时整套梯度退化成 Score Centering。对应 §3.2 Eq (3)–(6)。
> 2. **记忆长度和拉回强度可以分开调。** $\beta$ 决定慢平均记住多久（约 $(1-\beta)^{-1}$ 步），$\alpha$ 决定锚离当前权重多近：Eq (7) 给出 $\theta_k-\phi_k=(1-\alpha)(\theta_k-m_k)$。普通滑动平均想离得近只能缩短记忆，Nesterov 前瞻让锚"贴得近、记得久"同时成立；把 $m$ 消掉后，$\phi$ 的递推就是一个 EMA 加一项与最近一步参数差成正比的速度项（Eq (8)）。对应 §3.1/§3.3。
> 3. **这个方差正则在 logit 空间是二次型，因此它天然惩罚"温度锐化"。** 配分函数在方差里抵消，$\tfrac12\operatorname{Var}_\mu(\log(\pi_\theta/\pi_{\phi_k}))=\tfrac12\operatorname{Var}_\mu(z_\theta-z_{\phi_k})$；把 logits 整体放大 $\gamma$ 倍（等价于把输出温度调低），惩罚按 $(\gamma-1)^2\operatorname{Var}_\mu(z_{\phi_k})$ 增长，形成把 logit 尺度拉回锚的恢复力。SC、GRPO、TIS-SC 这类线性策略梯度没有这一项，所以它们的困惑度上涨里有一大块用全局温度一缩放就消失（Figure 3 的斜线部分，SC 在 Countdown 上是 0.80/1.98）。这解释了 NPO 的 sharpening gap 为什么能长期贴在 0.00–0.01。

![Figure 1：任务能力与通用能力的二维图景](/img/nesterov-policy-optimization/img_21c33d2d0f84c7fc6dfc5c7265cc1e22261ed4ebb5ea1fc104cd0bafdfa8ecbd.png)

*图注：Figure 1。左：示意图。纵轴方向是任务能力、横轴方向是通用能力（9 域 PPL 等高线 6.5→8.5+）；无锚方法（GRPO/SC/TIS-SC）向右下漂出高奖励区，冻结在 $\pi_0$ 的锚点只能沿垂线上行，NPO 的路径沿"Nesterov 锚"推进到右上角的高奖励椭圆。右：Countdown 的真实训练轨迹，横轴 9 域 PPL（6.5–8.5）、纵轴 Pass@1（0–80+）；NPO 收在约 $(6.5, 83)$，GSPO 收在约 32%、BPO 约 12%，GRPO/SC/TIS-SC 归零。*

---

## 3️⃣ 方法解读

### 组件1：Nesterov 移动锚（$m_k$ 与 $\phi_k$）

是什么。训练时除了学习器参数 $\theta_k$，再维护两个同形状的对象：慢平均 $m_k$ 和真正的锚 $\phi_k$，初始化都等于 $\theta_0$。每次更新完 $\theta_{k+1}$，先把 $m$ 往新参数方向推，再把 $\phi$ 放在 $m$ 与 $\theta$ 之间。

为什么需要。锚是给每次更新一条"别走太远"的参照线，但参照线本身是权衡。没有锚，KL 项恒为零，Eq (1) 退化成无约束的奖励最大化，本文的 SC 基线就是这个情形（Countdown 跑满 3,200 步后 Pass@1 0.05%、PPL 8.52）。锚固定在 $\pi_0$，能力保住了，但每次更新都被拉回初始模型。作者要的是一个记得久、拉得轻的锚：记得久才不会把早期学到的东西平均掉，拉得轻才不会用旧参数压死当前的学习。

怎么做。锚的两步更新是

$$
m_{k+1}=\beta m_k+(1-\beta)\theta_{k+1},\qquad \phi_{k+1}=\alpha\theta_{k+1}+(1-\alpha)m_{k+1},
$$

（原文 Eq (2)）。更新 $\theta$ 时 $\phi_k$ 全程冻结，既不反传也不随步变化，等于是这一步的固定参照系。把 $m_k$ 从 $\phi$ 的定义里消掉，可以得到 $\phi$ 自己的递推（原文 Eq (8)）

$$
\phi_{k+1}=\beta\phi_k+(1-\beta)\theta_{k+1}+\alpha\beta(\theta_{k+1}-\theta_k),
$$

多出来的最后一项和最近一步参数差成正比，就是"前瞻"。用 $\beta=0.99$ 代入，$m$ 里第 $j$ 步参数的权重是 $(1-\beta)\beta^j$，平均步龄 $\beta/(1-\beta)\approx 99$；$\beta=0.999$ 约 1,000 步，$\beta=0.96$ 只剩 24 步。$\alpha$ 不改这个记忆长度，只决定 $\phi$ 离 $\theta$ 多远：由 $\theta_k-\phi_k=(1-\alpha)(\theta_k-m_k)$（原文 Eq (7)），$\alpha=0.9$ 时锚只吸收了 $m$ 的 10%。

代价。两份额外参数副本，且论文明确说 $m$ 要存 FP32（"to avoid BF16 cancellation when $\alpha$ is close to 1"）——按 35B 参数、4 字节估算，一份 FP32 副本就是约 140 GB，这在 16×80 GB 的卡池里不是零头；$\phi$ 的精度原文没写，若同样要防抵消，估计也是 FP32。更要紧的是：平均发生在权重空间，Polyak 平均的凸性论证对 35B 非凸网络不成立，"平均权重对应什么策略"没有理论保证，论文只给直觉（"长时滤波器"）。

### 组件2：残差方差回归目标

是什么。Eq (1) 的状态级最优解有一个算不出的配分函数 $Z_k(s)$；NPO 不去比这个解，而是最小化残差 $r(a)=\log(\pi_\theta/\pi_{\phi_k})(a\mid s)-A_\mu(s,a)$ 在 $\mu$ 下的方差。方差为零恰好等价于"$\pi_\theta$ 在 $\mu$ 的支持上正比于最优更新"。

为什么需要。直接解 Eq (1) 要对每个状态枚举词表算 $A_\mu$ 和 $Z_k$，rollout 只给出被采样 token 的优势，这是 RL 里"全词表期望不可得"的老问题。重要性采样是标准解法，但正如上一节，它在这个 setting 里方差爆掉。方差判据绕开 $Z$：只要残差在 $\mu$ 的支撑上恒定，无论那个常数是多少，都对应最优解。$\mu$ 在这里从"要除的分母"变成了"量误差的尺子"。

怎么做。设 $X=\log(\pi_\theta/\pi_{\phi_k})$、$Y=A_\mu$，用 $\operatorname{Var}(X-Y)=\operatorname{Var}X-2\operatorname{Cov}(X,Y)+\operatorname{Var}Y$ 展开并乘以 $\tfrac12$，得到三项：$-\operatorname{Cov}_\mu(A_\mu,\log(\pi_\theta/\pi_{\phi_k}))$、$\tfrac12\operatorname{Var}_\mu(\log(\pi_\theta/\pi_{\phi_k}))$、$\tfrac12\operatorname{Var}_\mu(A_\mu)$。第三项不含 $\theta$，可以扔；第一项在高优势 token 上推高 log 比值；第二项非负，且只在 $\pi_\theta\propto\pi_{\phi_k}$（在 $\mu$ 的支撑上）时为零，是一项锚正则。<span class="mark-strong">这一展开是全文的支点</span>（原文 Eq (3)）。

代价。这个目标只在 $\mu$ 的支撑上有定义，实现里 $\mu$ 被截成 top-128 加一个 tail 桶（见组件4）。论文的"唯一最小值"要求 $\mu$ 满支撑；当 $\mu$ 在某个状态很尖时，方差项只约束那几个高概率 token，锚正则对长尾的约束是空的。另外第二项是 log 比值的方差（单位 nats²），不是 KL；两者的强弱关系随 $\mu$ 的分散程度变化，论文没有把"解析信任域"这个说法和 KL 的信任域对齐。

### 组件3：$\mu$ 中心化 log-ratio 与梯度结构

是什么。定义

$$
h_\theta(s,a):=\log\frac{\pi_\theta(a\mid s)}{\pi_{\phi_k}(a\mid s)}-\mathbb{E}_{v\sim\mu(\cdot\mid s)}\left[\log\frac{\pi_\theta(v\mid s)}{\pi_{\phi_k}(v\mid s)}\right],
$$

（原文 Eq (4)），即在 $\mu$ 下中心化后的 log 比值，$\mathbb{E}_{a\sim\mu}[h_\theta(s,a)]=0$。有了它，Eq (3) 的两个可依赖 $\theta$ 的项变成 $\operatorname{Cov}=\mathbb{E}_\mu[A_\mu h_\theta]$、$\operatorname{Var}=\mathbb{E}_\mu[h_\theta^2]$。

为什么需要。中心化让两项都能从 rollout 估：第一项用被采样 token 的 $\hat A_i h_i$ 即可；第二项不需要奖励，也不需要第二个样本，直接在 $\mu$ 的显式分布（采样器记录的 top-K 概率）上算期望。另外 $\mathbb{E}_\mu[h]=0$ 使任何只依赖状态的 baseline $V_\mu(s)$ 在期望里消掉，所以可以放心用组中心化奖励 $\hat A_i=r_i-\frac1G\sum_j r_j$ 代替 $A_\mu$。这两点是它能落到工程实现的关键。

怎么做。每条 prompt 采 $G=8$ 条 rollout，把 $N=\sum_i|y_i|$ 个 token 的损失平均，得到原文 Eq (5)：

$$
\mathcal L_{\mathrm{NPO}}(\theta;\phi_k)=\mathbb E_{x,\{y_i\}\sim\mu}\left[\frac1N\sum_{i,t}\left(-\hat A_i\,h_\theta(s_{i,t},a_{i,t})+\frac12\mathbb E_{v\sim\mu(\cdot\mid s_{i,t})}\left[h_\theta(s_{i,t},v)^2\right]\right)\right].
$$

求导后（原文 Eq (6)，两条 KL 都条件在 $s$ 上）得到一个"锚修正优势 × $\mu$ 中心化 score"的形式：

$$
\nabla_\theta\mathcal L_{\mathrm{NPO}}=\mathbb E_{a\sim\mu}\Big[-\Big(A_\mu-\log\frac{\pi_\theta}{\pi_{\phi_k}}-D_{\mathrm{KL}}(\mu\Vert\pi_\theta)+D_{\mathrm{KL}}(\mu\Vert\pi_{\phi_k})\Big)\Big(\nabla_\theta\log\pi_\theta(a\mid s)-\mathbb E_{v\sim\mu}[\nabla_\theta\log\pi_\theta(v\mid s)]\Big)\Big].
$$

$\theta=\phi_k$ 时，log 比值与两条 KL 全为零，括号里只剩 $A_\mu$，梯度正是 Score Centering（原文 Eq (27)）。这给出一个干净的定位：<span class="mark-strong">SC 是 NPO 在锚点处的一阶切片</span>，NPO 额外加的是"偏离锚多少就扣多少"的修正。与 BPO 的区别也在这里：BPO 同样从 PMD 出发，但它用的是序列级 KL、参照是最新一版策略（每步重置），NPO 用的是 token 级方差正则、参照是有长记忆的 Nesterov 锚。

代价。每个 token 除了 $\pi_\theta$ 的 logits，还要 $\pi_{\phi_k}$ 在 top-128 位置上的 log-prob；每步要多做一次锚模型前向（或等价的缓存），65B 级模型上没有免费的午餐。$h$ 还要求保存 rollout 时每个 token 的 top-128 概率（128 个数 × 4,096 token × 128 条轨迹），长序列下这部分记录本身就很可观。

### 组件4：top-K+tail 的行为分布与 FP32 锚

是什么。不存完整 $|V|$ 维的 $\mu$；采样器只记 top-128 token id 及其 log-prob，其余词压成一个 tail 桶 $\mu_{\mathrm{tail}}=1-\sum_{v\in H}\mu(v)$。中心化期望与方差项都在这个 129 类划分上算，tail 的 log 质量用 logsumexp 在 FP64 里对 $\pi_\theta$ 和 $\pi_{\phi_k}$ 分别算；被采样 token 的 log 比值则用精确的词表归一化概率。

为什么需要。词表十几万，每条轨迹几千 token，存完整分布不现实；而方差项恰恰需要 $\mu$ 的整个分布。top-128 覆盖了采样时绝大部分概率质量，tail 桶保留"还剩多少质量"这个信息。

怎么做。每个状态分两步：① 对 129 个类算 $h_\theta$ 与 $h_\theta^2$ 的期望；② 对真实采到的 token 用精确 log-prob 算 $h_\theta(s,a)$ 进第一项。训练端同时物化 $\pi_\theta$（带梯度）与 $\pi_{\phi_k}$（冻结、无梯度）的 logits。

代价。tail 里的所有词被当成一个等价类，它们在 log 比值上的差别被抹掉；只有当 tail 质量很小且 tail 内差异不大时近似才合理，而论文既没报 tail 质量分布，也没扫 $K$（32/128/512/全词表）。另外"第一项用精确概率、第二项用 129 类近似"两套口径混用，严格说优化的是近似目标，不是推导里的那个目标。

### 与近邻方法的关系

| 方法 | 更新里的权重 | 参照策略 | 正则项及其估计方式 |
|---|---|---|---|
| SC | 无比率，$\mu$ 中心化 score | 无 | 无 |
| TIS-SC | SC + 截断重要性比率 | 无 | 无 |
| BPO | PMD 回归（序列级） | 最新策略，每步重置 | 序列级 KL，采样估计 |
| EMA-PG | GRPO + EMA 锚 | 参数 EMA | token 级 top-$k$ KL，采样估计 |
| NPO | PMD 残差方差回归，无比率 | $\beta$ 记忆 + $\alpha$ 前瞻的 Nesterov 锚 | token 级 log 比值方差，解析计算 |

### 公式链：从 PMD 到可训练的方差损失

第 1 步：写出要解的子问题。 作者先不动任何近似，把"拿奖励"和"别离开锚"写成一个 KL 正则的期望最大化：

$$
\theta_{k+1}=\arg\max_\theta\ \mathbb{E}_{s\sim\mu}\Big[\mathbb{E}_{a\sim\pi_\theta(\cdot\mid s)}[A_\mu(s,a)]-\operatorname{KL}\big(\pi_\theta(\cdot\mid s)\,\Vert\,\pi_{\phi_k}(\cdot\mid s)\big)\Big]
$$

（原文 Eq (1)）。

> 人话：这一步要在奖励和"别离锚太远"之间权衡，KL 的系数被隐含地固定为 1。

第 2 步：状态级闭式解。 外层对 $s\sim\mu$ 的期望与 $\theta$ 无关，问题按状态解耦；对每个状态这是概率单纯形上的严格凹问题（$-\operatorname{KL}$ 严格凹、奖励项线性）。拉格朗日条件给出

$$
\pi_{\theta_{k+1}}(a\mid s)=\frac{\pi_{\phi_k}(a\mid s)\exp A_\mu(s,a)}{Z_k(s)},\qquad Z_k(s)=\sum_{v\in\mathcal V}\pi_{\phi_k}(v\mid s)\exp A_\mu(s,v)
$$

（原文 Eq (11)，推导见附录 Eq (9)–(10)）。

> 人话：最优更新就是把锚策略按 $e^{A_\mu}$ 重新加权；难算的只有分母——它要把整个词表加起来。

第 3 步：取对数，消掉那个分母。 对上式取对数并移项：

$$
\log\frac{\pi_{\theta_{k+1}}(a\mid s)}{\pi_{\phi_k}(a\mid s)}-A_\mu(s,a)=-\log Z_k(s)
$$

（原文 Eq (12)）。

> 人话：最优解处左边对所有动作都是同一个常数——$Z_k$ 与动作 $a$ 无关，所以拟合"对的解"根本不需要知道它，只要让左边别随 $a$ 变。

第 4 步：把"不随 $a$ 变"翻译成方差。 固定状态，残差 $r(a)=\log(\pi_\theta/\pi_{\phi_k})-A_\mu$；在 $\mu$ 下"常数"等价于"方差为零"。展开：

$$
\frac12\operatorname{Var}_{a\sim\mu(\cdot\mid s)}\!\left(\log\frac{\pi_\theta(a\mid s)}{\pi_{\phi_k}(a\mid s)}-A_\mu(s,a)\right)
=-\operatorname{Cov}_\mu\!\left(A_\mu,\log\frac{\pi_\theta}{\pi_{\phi_k}}\right)
+\frac12\operatorname{Var}_\mu\!\left(\log\frac{\pi_\theta}{\pi_{\phi_k}}\right)
+\frac12\operatorname{Var}_\mu(A_\mu)
$$

（原文 Eq (3)，由 $\operatorname{Var}(X-Y)=\operatorname{Var}X-2\operatorname{Cov}(X,Y)+\operatorname{Var}Y$ 直接得到）。

> 人话：第一项教模型"优势高的 token 概率往上走"，第二项是随目标附赠的锚正则——只在 $\pi_\theta$ 于 $\mu$ 的支撑上正比于 $\pi_{\phi_k}$ 时为零，第三项与 $\theta$ 无关。

第 5 步：中心化后只剩两个可估量。 定义 $h_\theta$ 如上（Eq (4)），则

$$
\operatorname{Cov}_\mu\!\left(A_\mu,\log\frac{\pi_\theta}{\pi_{\phi_k}}\right)=\mathbb E_\mu[A_\mu h_\theta],\qquad \operatorname{Var}_\mu\!\left(\log\frac{\pi_\theta}{\pi_{\phi_k}}\right)=\mathbb E_\mu[h_\theta^2]
$$

（原文 Eq (17)–(18)，用了 $\mathbb E_\mu[h_\theta]=0$ 与 $\mathbb E_\mu[A_\mu]=0$）。

> 人话：$h$ 是在 $\mu$ 下中心化的 log 比值；有了它，第一项就是"优势乘 $h$"的期望，第二项就是 $h$ 的均方。

第 6 步：平均到 rollout 上。 用组中心化奖励 $\hat A_i$ 替换 $A_\mu$，逐 token 平均得 Eq (5)（见组件3）。附录 Eq (21) 说明这个替换带来一个 $\frac{G-1}{G}$ 的缩放：$G=8$ 时奖励项的期望系数是 $7/8$，方差项没有对应的缩放。

> 人话：按定理应该用 $7/8$ 乘奖励项、$1$ 乘正则项，论文的实现在 $G=8$ 时让正则相对略强了一点，属于一致性的小瑕疵而非方向错误。（这句是我对 Appendix A.1 式 (21) 的换算。）

第 7 步：梯度长什么样。 把 Eq (23)、(25) 代进 Eq (24) 就是上面的 Eq (6)：优势变成"锚修正优势"，score 变成 $\mu$ 中心化 score；当 $\theta=\phi_k$ 时退回 SC。

> 人话：这仍是策略梯度，只是它衡量的是"相对锚多了多少优势"，而不是"绝对优势乘重要性比率"。

第 8 步：锚的递推。 把 Eq (2) 中的 $m$ 消掉就是 Eq (8)：$\phi_{k+1}=\beta\phi_k+(1-\beta)\theta_{k+1}+\alpha\beta(\theta_{k+1}-\theta_k)$。

> 人话：锚是一个 EMA 加一项与最近一步参数差成正比的速度项，$\beta$ 给记忆、$\alpha\beta$ 给前瞻。

> [!ed-quote] 我对这个推导的评价
> 读完 §3.2 的感受很具体：这篇论文的新意不在"再发明一个比率变体"，而在换掉回归对象——从"用重要性比率把 off-policy 样本修正成 on-policy"换成"在行为分布下回归最优性条件的残差"。换完之后，Score Centering 成了它在锚点处的一阶切片，KL 型锚正则成了方差展开里的第二项，两个原本各行其是的现有方法变成同一个式子的两个角。

### 组件之间怎么连

一次参数更新的数据流是：① 16 条 prompt、每条 $G=8$ 条 rollout（128 条轨迹，最长 4,096 token），由每 32 步同步一次、经过 FP4 量化的 $\mu$ 生成；② 按组算 $\hat A_i$，同时读入采样器记录的每 token top-128 log-prob；③ 对同一个 batch 前向 $\pi_\theta$（带梯度）和 $\pi_{\phi_k}$（冻结、无梯度），在 top-128+tail 的 129 个类上算 $h_\theta$ 与 $h_\theta^2$，在真实 token 上用精确 log-prob 算 $h_\theta(s,a)$；④ 按 Eq (5) 对 $N$ 个 token 取平均，一次 optimizer step；⑤ 在 FP32 里更新 $m$ 与 $\phi$（每步 optimizer step 之后都更新）；⑥ 每 32 步把 $\theta$ 同步给 rollout 引擎，评测则始终用未量化权重。

这里的形状值得记一下：129 个类 = top-128 token 加一个 tail 桶；第一项是标量、第二项是 129 维向量的加权平方和；anchor 更新与序列长度无关，是纯参数运算。

---

## 4️⃣ 实验部分怎么读

### 实验设置

- **模型**：<span class="mark-entity">Qwen3.6-35B-A3B</span>（35B 总参数、3B 激活的 MoE），Countdown / Math / Agentic 三个任务各训一次；消融与附录的 2B Agentic 用 Qwen3.5-2B。
- **数据与评测**：Countdown 用 5 个操作数，256 道 held-out（消融 128 道）；Math 用 DAPO-Math-17k 训练，AIME 2024/2025/2026 各 30 题；Agentic 在 ALFWorld / Sokoban / WebShop 上联合训练，每环境 64 题评测。Agentic 与 Math 都开 thinking mode。
- **预算**：Countdown 与 Agentic 3,200 updates，Math 与消融 1,600；每次 update 16 条 prompt × $G=8$ = 128 条轨迹、一个 optimizer step；35B 用 16 张 A100 80GB 训练 + 16 张 rollout，2B 用 4+4；AdamW、BF16 混合精度、lr $2\times10^{-6}$（35B）/ $5\times10^{-6}$（2B）；回答上限 4,096 token（35B）/ 2,048（消融）。
- **异步协议**：vLLM 生成；每 32 个 optimizer step 同步一次权重（即一个版本），warm-up 6 个 cycle，staleness 上限 16 个 cycle；rollout 权重按 W4A16、group 128 量化再反量化，评测用未量化权重。实测平均 lag（版本数）：Countdown 2.73、Math 1.64、Agentic 5.85、消融 1.24（Table 5）。
- **评测**：单次训练；step 0 起每 160 步评一次（Countdown/Agentic 共 21 次、Math/消融 11 次）；每题 8 个样本、温度 1.0；报告同一评测集上的峰值。$\Delta$PPL 是 9 域共 701 篇文档（消融 360 篇）上相对各自 step 0 的困惑度差。
- **基线**：GRPO、GSPO（重要性比率裁剪两类）、SC、TIS-SC（score centering 两类）、BPO（PMD 回归）；GRPO†/GSPO† 用采样器 log-prob 不重算。所有方法共享更新步数、batch、同步节奏与 GPU 数。此外，随机种子数未报告；基线各自的超参未报告。

### 核心结果

| 方法 | Countdown Pass@1（Best@8） | AIME 24–26 均值 | Agentic 均值 | $\Delta$PPL（Countdown / AIME / Agentic） |
|---|---|---|---|---|
| 基座 $\pi_0$ | 2.76（12.47） | 1.81 | 14.90 | 0 / 0 / 0 |
| GRPO | 65.28（81.63） | 35.69 | 49.54 | +0.25 / +0.66 / +63.21 |
| GRPO† | 36.91（43.15） | 6.39 | — | +0.79 / +0.20 / — |
| GSPO | 68.16（87.09） | 37.78 | 38.28 | −0.02 / −0.04 / −0.02 |
| GSPO† | — | 9.17 | — | — / −0.02 / — |
| SC | 60.50（68.41） | 43.47 | 15.17 | +0.48 / +1.00 / +0.43 |
| TIS-SC | 52.29（73.02） | 48.33 | 48.76 | +0.12 / +0.65 / +0.10 |
| BPO | 35.45（64.39） | 17.50 | 63.15 | +0.31 / +0.45 / +0.68 |
| **NPO** | **83.98（91.73）** | **51.67** | **85.81** | **−0.04 / −0.05 / +0.04** |

*表一：各方法在峰值步的分数与当步的 $\Delta$PPL（Table 1–3 合并；每方法一行是同一评测集上 21 次/11 次评测里的峰值）。*

先看差距的幅度。Countdown 上 NPO 83.98% 对最强基线 GSPO 68.16%，差 <span class="mark-number">15.82</span> 个百分点（Best@8 91.73 vs 87.09）；Agentic 上 85.81% 对 BPO 63.15%，差 <span class="mark-number">22.66</span> 个百分点，其中 Sokoban 一项 88.67% 对 40.62%；AIME 平均 51.67% 对 TIS-SC 48.33%，差 3.34 个百分点。前两个差距在 256×8 与 64×3×8 的样本量下远超噪声（按独立伯努利粗算，Countdown 的差约 13.8σ），AIME 的差只在约 1.3σ 以内——这个区别在评价里还要再碰一次。

再看崩不崩。Table 6 的末步数字比峰值更能说明问题：3,200 步后 NPO 仍保 82.42%（Countdown）与 85.81%（Agentic），GSPO 掉到 32.52% 与 0%，BPO 12.94% 与 48.96%，GRPO/SC/TIS-SC 归零或接近零；Math 上 NPO 51.67%，第二名的 TIS-SC 31.25%，其余个位数。末步的 $\Delta$PPL 也分化：GRPO 在 Agentic 是 +287.84（对应末步困惑度约 294，途中一度冲到 464），GSPO +12.07，BPO +1.56，NPO +0.04。

训练动态（Figure 2）。三列分别是 Countdown、AIME、Agentic，三行分别是任务分数、通用文本 PPL、actor 梯度范数（对数轴）。NPO 的特点是三条线都平：分数单调爬升到末步，PPL 从 6.5 起只挪了几分，梯度范数中位数约 0.14–0.16。基线的形状则是"先冲后崩"：TIS-SC 在 Countdown 约 500 步就归零，GRPO/SC 在约 1,600 步之后崩，BPO 全程在 10%–35% 之间震荡且梯度范数跨几个数量级；Agentic 上 GSPO/GRPO 的 PPL 直接冲出图框上限，SC 很早就贴到成功率接近零。Figure 2 也解释了"为什么末步差这么多"——不是峰值差，是峰值之后的斜率。

![Figure 2：三种任务的训练动态](/img/nesterov-policy-optimization/img_50eb18407f8a8c126a99ddf45de2c2552093e70c1afb8d7ed9e156fb0cddff19.png)

*图注：Figure 2。三列：Countdown（0–3,200 步）、AIME（0–1,600 步）、Agentic（0–3,200 步）；三行：任务分数、通用文本 PPL、actor 梯度范数（$10^{-2}$–$10^2$ 对数轴）。NPO 的分数、PPL、梯度范数三条线始终稳定，基线在到达峰值后出现分数崩塌或 PPL 冲出上界（GRPO/GSPO 在 Agentic 上的 PPL 尖峰被纵轴截断）。*

遗忘的结构（Figure 3）。作者把困惑度上涨拆成两块：每个 checkpoint 在 9 域语料上拟合一个全局温度 $\tau^\ast$，$\Delta$PPL$^\ast$（校准后还剩的上涨）算"真遗忘"，$\Delta$PPL$-\Delta$PPL$^\ast$（温度一缩放就消失的那部分）算"锐化 gap"。NPO 的 $\Delta$PPL$^\ast$ 在 [−0.01, +0.10] 内、锐化 gap 0.00–0.01；SC 的校准后遗忘是 +1.20（Countdown）/ +1.21（AIME），锐化 gap 左右分别是 0.80 与 1.05；GRPO/GSPO 在 Agentic 上的校准后遗忘是 +82.20 与 +7.14。BPO 这一项值得单独说：它也有锐化 gap（0.07–0.31），虽然它同属 PMD 家族——作者的解释是它的 KL 是序列级采样估计、参照每步重置，而 NPO 的方差项每 token 解析计算、锚有长记忆。这一段是全文里我认为最有信息量的分析：它把"PPL 涨了"拆成了"能力真的退了"和"输出变尖了"，并给出一个 logit 空间二次型的机制解释（见洞察 3）。

![Figure 3：真遗忘与输出锐化的分解](/img/nesterov-policy-optimization/img_58b1ff5ca9fe6c882dda08b471b643a9a3bd06e6bfff6ec2db8315e2a9239371.png)

*图注：Figure 3。实心是温度校准后的 $\Delta$PPL$^\ast$（真遗忘），斜线是温度缩放能抹掉的锐化 gap，柱顶数字是两者之和；从左到右 SC、BPO、GRPO、GSPO、TIS-SC、NPO。(a) Countdown 六根柱合计 1.98 / 0.75 / 0.70 / 0.36 / 0.36 / 0.07；(b) AIME 24–26 为 2.23 / 0.94 / 0.98 / 0.34 / 0.70 / −0.01。*

附录的 2B Agentic（Table 7）。另一个规模的旁证：Qwen3.5-2B、640 步、平均 lag 4.61，NPO 平均 19.34%，比 BPO（15.04%）高 4.30 点、比 GSPO（14.65%）高 4.69 点，$\Delta$PPL −0.03 对 BPO 的 +1.79；GRPO、SC、TIS-SC 崩到 1% 以下。数字不大，但方向一致。

### 消融与公平性

| 变体（2B, Countdown） | Pass@1 | Best@8 | $\Delta$PPL |
|---|---|---|---|
| 基座 $\pi_0$ | 0.29 | 1.48 | 0.00 |
| $\beta=0.96,\ \alpha=0.90$ | 53.71 | 63.23 | +2.57 |
| $\beta=0.999,\ \alpha=0.90$ | 62.70 | 76.68 | +1.16 |
| $\beta=0.99,\ \alpha=0.50$ | 52.83 | 77.34 | +0.94 |
| $\beta=0.99,\ \alpha=0.99$ | 23.93 | 47.26 | +1.91 |
| **NPO（β=0.99, α=0.90）** | **64.55** | **77.51** | **+1.78** |

*表三：Table 4 的消融（Qwen3.5-2B、1,600 步、128 道评测题）。注意基座行是 0.29，而 Table 1 的基座是 2.76——两个设置不能互比。*

![Figure 4：消融的学习曲线与通用困惑度](/img/nesterov-policy-optimization/img_5b76f9ac5f73396e7d43a7c1f492d86d4ed8ac8e0640cc142fd1aef4182526ea.png)

*图注：Figure 4。左：验证集 Pass@1 随 policy updates 的变化（0–1,600 步，纵轴 0–60%）；右：通用文本 PPL（纵轴截到 15.5，方便区分不发散的几条线）。默认 NPO（红）与 β=0.999（蓝）贴在一起，β=0.96（黄）的 PPL 涨到 14.7，α=0.50（绿）PPL 最低但分数爬得慢，α=0.99（紫）的 PPL 约 800 步后冲出上界、分数在左图崩塌。*

每个旋钮改了什么。缩短记忆（$\beta=0.96$，平均只记 24 步）同时伤两边：Pass@1 掉到 53.71%、$\Delta$PPL 升到 +2.57、末步 PPL 14.72。延长记忆（$\beta=0.999$，约 1,000 步）把 $\Delta$PPL 压到 +1.16，代价是准确率 62.70%（比默认低 1.85 点）。收紧拉回（$\alpha=0.50$）把 $\Delta$PPL 压到 +0.94，但学得慢（52.83%）。把 $\alpha$ 推到 0.99（锚几乎贴到当前权重、正则几乎消失），Pass@1 峰值只有 23.93% 随后崩到 1.76%、PPL 发散——这是<span class="mark-strong">"锚正则必须存在"最直接的一条对照</span>。默认 (0.99, 0.90) 是四个变体里 Pass@1 最高的，但 $\Delta$PPL 不是最低（$\alpha=0.5$ 的 +0.94、$\beta=0.999$ 的 +1.16 都比它好），所以"best balance"是作者的判断；从帕累托看它在与 $\beta=0.999$ 的交换线上，并不占优。

公平性检查。同一实验内所有方法共享更新步数、batch、同步节奏与 GPU 数，这一点做得干净；NPO 的超参三个任务不调、直接固定 (0.99, 0.90)，也提高了可信度。问题在别处：① 单次训练、没有种子与置信区间，主表所有数字都是同一评测集上 21 次评测挑的峰值，挑峰与报告用同一个评测集，方向性乐观偏差；② 基线各自的超参没报告，无法知道它们是否被公平地调过；③ NPO 的 lag 并不比基线小（Countdown 2.73 vs GRPO 2.46），排除了"它拿到更新鲜数据"的替代解释，这是本文自己数据里一个有力的控制；④ 消融在 2B/Countdown 上做，默认点的 $\Delta$PPL +1.78 与 35B 主实验的 ±0.05 完全不是一个量级，说明"几乎不遗忘"这个卖点有很强的规模与任务依赖；⑤ 没有报 NPO 相对基线的吞吐、峰值显存与单步耗时，same GPU allocation 只说明跑得起来，不说明同成本；⑥ Sokoban 的训练与评测种子不重叠但可能生成相同关卡（原文自己指出）。

> [!ed-warning] 峰值表该怎么读
> 主表所有数字来自单次训练，是同一评测集上 21 次（或 11 次）评测里挑出来的峰值，挑峰与报告还共用一套题。我不把这些数当可重复的效应量，只当"在这个 setting 里方向一致"的证据；更稳的是 Table 6 的末步表与 Figure 2 的轨迹形状，而不是峰值排序。

### 训练细节

上面"实验设置"已覆盖主要项。补几条对复现重要的：NPO 的锚在每个 optimizer step 之后更新，不是每个同步周期；top-128+tail 的 tail log 质量在 FP64 里算；$m$ 存 FP32，用 Eq (2) 直接物化 $\phi$ 而不是用消元后的 Eq (8)，理由是 $\alpha$ 接近 1 时 BF16 会吃掉差值；评测用未量化权重，与 rollout 用的量化权重不同；$\Delta$PPL 的聚合是"文档内平均 token NLL → 域内平均文档 → 九域取指数"，与 $\Delta$PPL$^\ast$ 用的"全语料 token 池化"不同，正文自己也提醒二者不可直接比。未报告：随机种子、基线超参、训练总时长/算力、NPO 每步额外开销。

---

## 5️⃣ 学术评价

**优点：**

1. 推导的经济性。一个方差恒等式（Eq (3)）同时给出奖励项与正则项，且 $\theta=\phi_k$ 时精确复现 <span class="mark-entity">Score Centering</span>（Eq (27)）。证明只用了 $\operatorname{Var}(X-Y)$ 展开与最优解的对数形式，读者可以自己逐步验证——这种"一步到位、没有多余假设"的推导在我读过的 off-policy 修正里少见。
2. 双时间尺度给出了可证伪的旋钮。若 $\alpha$ 只是装饰，$\alpha=0.99$ 应当与默认差不多；实测它在 2B Countdown 上峰值 23.93% 后崩到 1.76%、PPL 发散。这条对照比主表更能说明"锚正则在起作用"。
3. 在最难的 setting 上赢面大，且不是靠更小的 lag。Agentic 上平均 lag 5.85 个版本、多轮环境混合，NPO 85.81% 对 BPO 63.15%、其余归零；NPO 自己的 lag（2.73/1.64/5.85）与基线同量级，Countdown 上还比 GRPO 大（2.73 vs 2.46）。这条排除了"lag 更小所以更稳"的替代解释。
4. "遗忘"的分解与机制解释。把 $\Delta$PPL 拆成温度校准后的真遗忘与锐化 gap，并用 logit 空间的二次型解释 PMD 类目标为什么抗锐化：NPO 的 gap 0.00–0.01，SC 的 gap 加遗忘能到 1.98 / 2.23。这个诊断方法本身可以拿去审视其他 RL 后训练工作。
5. 超参不按任务调：三个任务统一 $(\beta,\alpha)=(0.99,0.90)$、top-128+tail；省掉了"每任务挑参"带来的可信度折扣。

**作者承认的局限：**

1. 每个配置只训一次（"We report one training run per configuration"）。
2. 峰值在同一评测集上选并报告（"We select and report the peak on the same evaluation set"）。
3. Sokoban 训练与评测种子不重叠但可能生成相同关卡。
4. $\Delta$PPL 与 $\Delta$PPL$^\ast$ 用了不同的 NLL 聚合方式，不可直接比较；基座自身 $\tau^\ast=1.06$、sharpening gap 0.04。

**由本文证据直接暴露的问题：**

1. AIME 的排序不稳。NPO 51.67 对 TIS-SC 48.33 差 3.34 个百分点；按 90 题 × 8 样本的二值均值粗算，单个方法的 SE 约 1.9 个百分点、差值的 SE 约 2.6 个百分点，约 1.3σ（分析者估算，独立伯努利假设下，实际按题聚类的方差更大）。"三年均值最高"是事实，但当作"领先 TIS-SC"用证据不足；Countdown 的 15.82 个百分点才在噪声之外。
2. <span class="mark-strong">核心叙事缺一条实验行：冻结锚</span>。Table 4 扫的是 $\beta=0.999$（仍以 $\alpha=0.9$ 前瞻）与 $\alpha$（$\beta$ 固定），没有 $\beta\to1,\ \alpha\to0$ 的 frozen-$\pi_0$ 臂；最接近的移动锚工作 EMA-PG 也只出现在 related work，没有进基线。结论"冻结锚会封顶"目前靠 Figure 1 左侧示意图与文献，不靠本文测量。
3. 锚的成本没有核算。算 Eq (4) 的 $h$ 需要 $\pi_{\phi_k}$ 在 top-128 位置上的 log-prob，等于每步多一次锚前向；$m$ 还要 FP32。论文只报"同 GPU 数"，没报吞吐、峰值显存、每步耗时。"这些增益是不是用更多算力换的"在文中无法回答。
4. 方差项只在 $\mu$ 的 129 类近似上定义：tail 里所有词被压成一个等价类，第一项用精确词表概率、第二项用 129 类近似；没有 tail 质量统计，没有 $K$ 的敏感性。若 $K$ 小到 tail 质量不可忽略，正则约束的就不是完整分布。
5. 理论止于一阶结构。Eq (6) 是给定 $\mu$、$\phi_k$ 时对 $\theta$ 的梯度，Eq (7)(8) 是两个恒等式；没有收敛率，也没有"参数平均为何等同于策略平均"的论证。Polyak 平均的凸性前提在 35B 网络上不成立，"Nesterov"是命名类比而非加速定理。
6. 一般能力只有 PPL，没有下游 benchmark；"保留通用能力"只在 9 域英文文本上成立。消融的 2B 设置里默认 $\Delta$PPL 是 +1.78，与 35B 的 ±0.05 差两个量级，外推性没被检验。

**分析者的待验证疑问：**

1. 参数空间的平均与策略空间的平均差多远？$m$ 是权重平均，$\phi$ 是权重插值；这在凸优化里有 Polyak 的保证，在 LLM 上没有任何保证。可以记录 $\operatorname{KL}(\pi_{\phi_k}\Vert\pi_{\theta_k})$ 的轨迹看它是否真的"近似平均策略"。
2. Nesterov 速度项是否必要？Eq (8) 比纯 EMA 多 $\alpha\beta(\theta_{k+1}-\theta_k)$。论文比较的是固定 $\beta$ 下不同 $\alpha$，缺少"用更短的 EMA 匹配同样的 $\theta-\phi$ 距离"的对照；若那条曲线一样好，前瞻项就是可省的。
3. 记忆长度与训练时长的匹配。$\beta=0.99$ 的约 100 步记忆在 3,200 步训练里占 3%，如果训练拉到 10,000 步，这个比例会变小，漂移是否会回来？
4. "只靠正则"能解释多少？SC + 一个 $\operatorname{KL}(\pi_\theta\Vert\pi_{\text{EMA}})$ 的基线（不用 PMD 推导、直接用 EMA 锚的 KL）没做；若它同样有效，NPO 的独特性更多在"无比率 + 解析方差"而非"锚"。
5. 更大的 staleness 下还成不成立？实测平均 lag 最多 5.85，staleness 上限写到 16；把同步周期从 32 步拉到 64/128，NPO 的崩塌阈值在哪？

---

## 6️⃣ 局限与可扩展方向

1. **补上冻结锚与 EMA-PG 两个对照**：假设是"移动锚的优势来自长记忆与近距离的组合"，改变变量是加两条基线（$\beta\to1,\ \alpha\to0$ 的 frozen-$\pi_0$；以及文献里的 EMA-PG 复现），指标仍是同一评测集上的 Pass@1 与 $\Delta$PPL。若 frozen 臂与 NPO 的差距小于 5 个百分点，"冻结封顶"就被推翻；若 EMA-PG 打平 NPO，"Nesterov 速度项"就被证伪。
2. **staleness 压力测试**：假设"NPO 的稳定性对 lag 有一定余量"，把同步周期 32→64/128、staleness 上限 16→32，把平均 lag 推到 10–20，看崩塌阈值。若 NPO 在 lag 8 也开始崩，"适用于真实异步"的范围要收窄到中等 staleness。
3. **同墙钟成本对照**：假设"增益不是纯粹拿算力换的"，报告每 update 秒数、峰值显存、锚前向的额外 FLOPs，并与 BPO（同样要一个参照策略）和 SC 比。若 NPO 每步贵 1.5 倍而给 SC 多 50% 步数能追平，结论要改成"用算力买稳定性"。
4. **$K$ 与 tail 的敏感性**：假设"top-128+tail 足够近似 $\mu$"，扫 $K=32$、$128$、$512$ 与全词表，记录 tail 质量、最终 Pass@1 与 sharpening gap。若小 $K$ 下 sharpening gap 回升，说明方差项的有效性取决于行为分布的覆盖度。
5. **训练时长 × 记忆长度**：假设"$\beta$ 应与训练 horizon 成比例"，把训练拉到 10,000+ 步并扫 $\beta\in\{0.99,0.995,0.999\}$。若固定 0.99 在后期漂移回升，则需要随 horizon 缩放的 $\beta$ 规则。
6. **锚住在权重空间还是策略空间**：假设"权重平均近似策略平均"，把 $m$ 换成每隔若干步用离线蒸馏得到的策略插值，或至少记录 $\operatorname{KL}(\pi_{\phi_k}\Vert\pi_{\theta_k})$ 与 $\operatorname{KL}(\pi_{m_k}\Vert\pi_{\theta_k})$ 的轨迹。若两者不平行，"平均权重≈平均策略"的直觉就是错的，锚的设计需要换到策略空间。

---

## 7️⃣ 最后总结

这篇论文真正值钱的是 §3.2 那一步：把 PMD 的最优性条件取对数，发现最优解处"log 比值减优势"与动作无关，于是可以把它变成"方差为零"的回归判据，得到不带重要性比率、还附带一个解析锚正则的损失；<span class="mark-entity">NPO</span> 的梯度在 $\theta=\phi_k$ 处正好退回 SC，这个等价关系把论文的定位钉死。第二个贡献是把锚做成 $\beta$ 记忆、$\alpha$ 前瞻的双时间尺度对象，$\theta_k-\phi_k=(1-\alpha)(\theta_k-m_k)$ 这一行把"记多久"和"拉多紧"解耦，是它区别于冻结锚与单步锚的地方。证据上，Countdown 的 +15.82 点与 Agentic 的 +22.66 点远超噪声且不是靠更小的 lag，但 AIME 上对 TIS-SC 的 3.34 点只有约 1.3σ、单次训练与同集挑峰让主表都带乐观偏差，真正缺的是冻结锚与 EMA-PG 两个对照——在它们出现之前，我会把这篇读成"一个非常漂亮的推导加一个在困难 setting 里确实有效的方案"，而不是"移动锚已被证明优于冻结锚"。另外，把 $\Delta$PPL 拆成温度校准后的真遗忘与该锐化 gap 的做法，我觉得比 NPO 本身更有迁移价值：任何 RL 后训练的"遗忘"数字都该先过这一道。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. NPO 把 off-policy 更新写成"对 PMD 最优性条件的残差做方差回归"：目标里没有 $\pi_\theta/\mu$，$\theta=\phi_k$ 时梯度就是 SC，锚由 $\beta$ 记忆、$\alpha$ 前瞻的移动平均给出。
> 2. 在 Qwen3.6-35B-A3B 的异步 FP4 设置下，Countdown 83.98%（+15.82 对 GSPO）、Agentic 85.81%（+22.66 对 BPO）、AIME 51.67%（+3.34 对 TIS-SC，约 1.3σ），末步仍保 82.42 / 85.81，峰值 $\Delta$PPL 收在 ±0.05。
> 3. 缺三个对照才能让主张闭合：冻结锚（$\beta\to1,\alpha\to0$）、EMA-PG、以及锚的显存/吞吐成本；消融里 $\alpha=0.99$ 崩塌是"正则必须存在"的最强证据。
