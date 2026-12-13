---
title: "Paper精读｜Code as Pixels: Language Model Programs for Better Image Diffusion"
date: '2026-12-13 13:56:00+08:00'
updated: '2026-12-13 14:05:00+08:00'
paper_reading: true
tags:
  - Paper精读
  - 图像生成
  - 扩散模型
  - 代码生成
categories:
  - 多模态与具身智能
  - Paper
banner_img: /img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_08c9042184b4fa8b4f6460cee27ed7a07ef6a997838c5befbf01c19e212d51d4.png
excerpt: 把精确控制搬出纠缠的隐空间、搬进像素空间的 Python 代码，再让冻结的 flow-matching 模型只在代码改动过的掩码内重新加噪去噪，训练-free 地把四个开源文生图模型的七基准平均分从 55.6–69.9 抬到 74.9–79.9，并把它们直接变成单轮编辑器与十轮不漂移的多轮编辑器。
math: true
---

# Paper精读｜Code as Pixels: Language Model Programs for Better Image Diffusion

> [!abstract] 一句话结论
> 把精确控制搬出纠缠的隐空间、搬进像素空间的 Python 代码，再让冻结的 flow-matching 模型只在代码改动过的掩码内重新加噪去噪，<span class="mark-strong">训练-free 地把四个开源文生图模型的七基准平均分从 55.6–69.9 抬到 74.9–79.9</span>，并把它们直接变成单轮编辑器与十轮不漂移的多轮编辑器。

> [!cite]- 论文信息（点开折叠）
> - **论文标题**：Code as Pixels: Language Model Programs for Better Image Diffusion
> - **arXiv**：[https://arxiv.org/abs/2612.17346](https://arxiv.org/abs/2612.17346)（v1，cs.CV，2026-12-10 提交）
> - **作者**：Hongyang Du, Yunfei Xie, Cheng Wan, Xiaoyan Cong, Shihang Gui, Shitian Zhao, Vitor Guizilini, Chen Wei, Junjie Ye, Yue Wang
> - **机构**：USC Physical Superintelligence Lab / Brown University / Rice University / Cornell University / Toyota Research Institute
> - **日期**：2026-12-11（标 Preprint）
> - **代码与数据**：[github.com/Hongyang-Du/code_as_pixels](https://github.com/Hongyang-Du/code_as_pixels)、[huggingface.co/datasets/Hongyang-Du/code-as-pixels](https://huggingface.co/datasets/Hongyang-Du/code-as-pixels)
> - **阅读范围**：正文 §1–§7 与 Impact Statement 全读；附录 A（定性）、B（实现与评测协议）、C（文生图逐基准表）、D（单轮编辑逐类表）、E（多轮结果）、F（测试时扩展）、G（编辑消融）全部读到。参考文献只用于定位前作，未逐条核对原文。

---

## 1️⃣ 论文想解决什么问题

扩散与 flow-matching 模型的输出是连续像素，而"五把小号""把 PROJECT 改成 PROMPT""红球在黄柠檬右边"这类要求是离散的符号约束。文本编码器可以把 five 编码成一个方向，却没有任何机制保证解码回来刚好五个实例——<span class="mark-strong">这不是调得不够好，而是接口缺了一层</span>。

作者在 §1 把既有做法拆成三条，每条各断在一个具体位置。第一条是隐空间编辑，包括 SDEdit、FlowEdit、RF-Inversion、ODE Inversion，以及 FLUX.1 Kontext、Step1X-Edit、LongCat-Image-Edit 这类在成对数据上微调过的编辑器：整张图被编码进一个纠缠的 latent，你想动左边第五个球，改动同时落在背景与光照上，单轮表现为改漏改多，多轮表现为误差累积。

第二条是纯代码渲染，比如 Pixel as Code、GenClaw 让语言模型写 SVG/HTML/Python 直接出图：坐标、字数、字形全可控，但渲染器没有自然图像先验，画出来的球是标准圆而不是有皮革纹理的球。第三条是提示词级 agent（T2I-Copilot、EditThinker、EditAgent）：有自然先验也能自我纠错，但每次重试都重采样全部像素，改一个数字就把整张海报重画一遍。

全篇用一个例子贯穿：给 <span class="mark-entity">FLUX.1-dev</span> 的提示是 "Five sparkling trumpets."。基线在这里的错很有代表性——把小号认成香槟杯（形状相近的语义邻居）、在多物体提示下漏实例、把左右摆反，附录 A 的 matched-seed 对比里三种错都出现了。注意错误的性质：不是画得不好看，而是数错、认错、摆错，再多采样步数也修不回来。

> [!ed-quote] 我的判断
> 这篇论文真正的主张不是"又一个更强的图像模型"，而是"开源模型与闭源模型之间的一部分差距根本不在生成能力，而在只能文本下指令这一个接口限制上"。所有实验设计都在为这一句话服务。

---

## 2️⃣ 核心洞察

> [!important] 三条核心洞察
> 1. **控制量与生成量分开**：可判定的约束交给 Python，不可判定的质感交给冻结模型。
> 2. **中间步的一步干净估计是可编辑画布**：flow matching 的线性路径允许无损暂停与恢复。
> 3. **多轮不漂移是结构性后果**：未编辑像素原样复制，漂移没有发生的通道。

第一条的分界线落在哪里，最好的证据是消融：只有代码时 GEdit-Bench v1 的 Human 分 <span class="mark-number">3.31</span>、Text 分 7.71；加上局部去噪后 Human 跳到 <span class="mark-number">6.37</span>，Text 只从 7.71 到 7.82。<span class="mark-strong">去噪补的是质感，几乎不动字形</span>，说明这条分界切在了正确的位置上。

第二条是全篇的数学地基。若只能编辑最终输出，代码改完再没有模型来合成光照；若只能编辑输入，又没有中间表示可用。作者注意到可以在任意噪声级反解出干净图估计与它隐含的噪声（式 1），于是能在第 k 步暂停、解码、改像素、重编码、恢复去噪，而且重加噪能精确回到暂停状态，不留跳变。

第三条解释了实验里最刺眼的对比：LME-Bench 十轮到 SR@10，单轮 MiniMax-H3-Image 串行是 <span class="mark-number">0%</span>、Qwen-Image-Edit 2%、Kontext 3%；微调式多轮 MT-Forcing 83%、MT-OPSD 55%；而四个从没做过编辑训练的冻结 backbone 拿到 <span class="mark-number">90–98%</span>。代价同样直接——错误一旦写进像素就被锁住，后面没有全局重绘来纠正。

![Figure 2: 三种语言模型接口对比](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_08c9042184b4fa8b4f6460cee27ed7a07ef6a997838c5befbf01c19e212d51d4.png)

*图注：Figure 2 原文对照。(a) 纯代码渲染符号精确但没有自然图像先验；(b) 提示词 agent 外观自然却只能文本控制、每次重试重采样全部像素；(c) CaP 在像素上做 Python 编辑、只让冻结 flow 在掩码内去噪，同时拿到精确编辑、自然外观与未编辑区一致。*

---

## 3️⃣ 方法解读

三个组件不是并列模块，而是一条闭环：代码改像素、差分出掩码、掩码内渲染、视觉反馈决定下一轮改代码还是改超参。

### 组件1：像素空间代码编辑与差分掩码

一个视觉语言编程 agent 读入图 $I_{\text{in}}$ 与一句指令，写一小段 Python（PIL/NumPy/OpenCV），执行得到改过的草稿 $I_{\text{edit}}$。它补的洞很具体：离散约束只能在符号层判定，文本里写 exactly four 只是往条件向量里加一个方向，而 Python 里 `len(balls) == 4` 是可以断言、可以循环修正的事实。

定位改动时不调用任何分割模型：逐像素 RGB 绝对差，阈值 2/255 以上算改动，形态学膨胀（生成任务 8 像素、编辑任务 16 像素）后 max-pool 到 8× 降采样网格，得到二值 latent 掩码 $m \in \{0,1\}^{H/8 \times W/8}$。膨胀是给接缝留缓冲——代码改动的边界往往落在物体轮廓上，不留余量时冻结模型没有上下文可对齐光照。

> [!ed-warning] 这里最脆的一环
> 掩码来自代码造成的像素差。一旦 agent 的脚本做了全局变换（整体调色、整体缩放），掩码会覆盖全图，局部性消失、漂移重新出现，而论文只报成功率、不报掩码面积分布。

### 组件2：统一掩码流渲染

代码给的是结构正确的平图，要变成照片必须有一次生成过程；<span class="mark-strong">这次生成必须被限制在掩码内</span>，否则就成了全图重绘。表 2 的 "Full-image, no mask" 行就是这条反事实：去掉掩码后 Q_O 从 <span class="mark-number">6.89</span> 掉到 6.58，掉的主要是 Text（7.82 → 6.44），因为全图去噪把渲染好的字形重新揉掉了。

暂停点的反解是整套方法的前提。在中间步 k，用当前 latent 与速度反解一步干净估计与隐含噪声：

$$\hat{x}_0^{(k)} = x^{(k)} - \sigma_k\, v_\theta, \qquad \hat{\epsilon}^{(k)} = x^{(k)} + (1-\sigma_k)\, v_\theta$$

> 人话：把现在这团带噪的东西沿模型给的方向推到底就是干净图，推回去就是它对应的那份噪声；两者按 (1−σ) 与 σ 加权能精确还原当前状态，所以暂停与恢复不会留下接缝。

第二步是统一编辑速度。SDEdit 只跟目标速度，允许大改但细节会漂；FlowEdit 用共享噪声减去源路速度，保细节但抗拒形变。用 λ 把两者连成一条连续插值：

$$v_\lambda = v_{\text{tar}} - \lambda\big(v_{\text{src}} - (\epsilon - x_0^{\text{src}})\big)$$

> 人话：括号里那一项是模型在源图这条路上自己犯的错，λ 决定把这个错抵消掉多少；λ=0 完全不抵消（SDEdit），λ=1 全抵消（FlowEdit），中间值就是既要改形状又要保细节的折中。

第三步是初始化混合与每步复位。掩码内用 β 混合加噪源图与加噪草稿，掩码外直接取源 latent：

$$x_{\sigma_k} = m \odot \big((1-\beta)\, x^{\text{src}}_{\sigma_k} + \beta\, x^{\text{edit}}_{\sigma_k}\big) + (1-m) \odot x^{\text{src}}_{\sigma_k}$$

> 人话：β 大就更贴代码草稿（准但可能硬），β 小就把整体风格变化交给 v_λ；掩码外一律用源图，所以背景与未编辑文字不可能变。

此后从 σ_k 积分到 0，每一步都把掩码外拉回源 latent 的对应噪声级 $x_\sigma \leftarrow m \odot x_\sigma + (1-m) \odot x^{\text{src}}_\sigma$。末尾解码后用羽化掩码与 $I_{\text{in}}$ 做像素级合成，未编辑像素与输入逐位相同，没有 VAE 重建误差。

代价是能力上限被渲染器锁死：同一条流水线同一个 agent，FLUX.1-dev 作渲染器只有 <span class="mark-number">1030.4</span> Elo，<span class="mark-entity">MiniMax-H3-Image</span> 能给到 1109.6，差 79 Elo 全来自渲染器。步蒸馏的 MiniMax-H3-Image 还有个特例——它的无引导源速度未针对对比式相减校准，作者直接固定 λ=0 并把原图与草稿一起喂进它原生的多模态条件，这说明 λ 的普适性有边界。

![Figure 4: λ 从 0 到 1 的连续谱](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_81c1db7ff44145d6c1ea36c9f5cafef019f0eec1a57cedeeba34b7542ef75b23.png)

*图注：Figure 4 原文。横轴是 λ，左端 SDEdit（λ=0，大结构可变、细节会漂），右端 FlowEdit（λ=1，细节锁死、抗拒形变）；四组示例从左到右为换背景 0.02、换天气 0.27、线稿上色 0.54、换季节 1.00，backbone 各不相同。*

### 组件3：闭环视觉精修与任务统一

每轮去噪后，agent 把输出与输入、与指令三方对照，在三轮内选四种动作之一：提前停、调超参、重写代码、在渲染结果上再做一次后处理编辑。之所以需要这一层，是因为前两个组件的失败模式耦合在一起——编辑太弱和掩码太小看起来一样，结构漂移和掩码太大也看起来一样，只有看图才能区分。

每图独立设置的控制量有六个：源与目标提示、噪声起点 σ_k、速度权重 λ、初始化权重 β、guidance、空间范围（掩码去噪或全图）与渲染模式（flow 去噪或直接输出代码）。三个任务共用这一个循环，只在输入与权重上分叉：文生图在第 k 步暂停并令 $(x_0^{src}, \epsilon) = (\hat{x}_0^{(k)}, \hat{\epsilon}^{(k)})$、λ=0 恢复；单轮编辑以源图为输入、λ 由 agent 按编辑类型选；多轮编辑每轮跑一次单轮、上一轮输出即下一轮输入。

![Figure 3: 一条像素—代码闭环](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_c61e5bed66769f1dc782b10bbc69cdf55add853c2c102f1ffa52347bf8a540ea.png)

*图注：Figure 3 原文。纵向是噪声级 σ 轴；上半支是文生图，在第 k 步暂停、解码 x̂0 给 agent 做 Python 编辑，再在掩码内重加噪恢复去噪；下半支是图像编辑，从源图出发跑同一个掩码闭环、速度用 v_λ。*

### 组件之间怎么连

拿 "Five sparkling trumpets." 走一遍（FLUX.1-dev，50 步）：先跑到第 15 步拿到 latent，用式 1 反解出干净估计与噪声、解码成一张带雾感的预览，此时已能看出模型画了三支小号、其中一支被认成香槟杯；agent 读预览后写脚本复制最完整的一支、摆到正确位置、涂掉香槟杯区域；逐像素差分后膨胀 8 像素、pool 到 latent 网格得到掩码；用同一份噪声把草稿重编码到第 15 步，按式 3 在掩码内混合；从第 15 步积分到 0，每步复位掩码外，只在掩码内合成金属高光与投影；解码羽化合成后 agent 看结果，数量、位置、质感都对就提前停，若看起来像贴图则进第二轮（第 25 步再插一次）或调高 σ_k。

多轮编辑的流程差别只有一处：积分起点不是生成轨迹而是源图的加噪路径，且每轮结束后未编辑像素逐位不变——这就是十轮不漂移的全部机制。

---

## 4️⃣ 实验部分怎么读

### 实验设置

渲染器侧四个冻结模型，推理设置按各自官方默认值：FLUX.1-dev 50 步、guidance 3.5；Qwen-Image 50 步、4.0；LongCat-Image 50 步、4.5；MiniMax-H3-Image 6 步、约 2048²、guidance 1.0。agent 侧是 GPT-6.2 Sol 的 medium 推理档，工具只有 PIL/NumPy/OpenCV。

评测覆盖 14 个公开基准：7 个文生图（GenEval、GenEval 2、DPG-Bench、GenAI-Bench、CVTG-2K、OneIG-Bench、WISE）、4 个单轮编辑（GEditBench v2、RISEBench++、ImgEdit-Bench、GEdit-Bench v1）、3 个多轮（LME-Bench 十轮、MSE-Bench 五轮、EdiVal-Bench 三轮）。judge 用 Qwen2.5-VL-72B-Instruct、PVC-Judge、ImgEdit-Judge，多轮用 GPT-4o 做逐轮转移判定。种子与方差均未报告。

### 核心结果

文生图这一组最能说明控制发生在哪一层：涨得最多的是计数与组合，几乎不动的是密集提示质量。

| 指标 | 基线（同 backbone） | CaP | 差值 | 原文位置 |
|---|---|---|---|---|
| Qwen-Image 七基准平均 | 69.90 | **79.88** | +9.98 | Table B |
| LongCat-Image 平均 | 67.47 | **78.31** | +10.84 | Table B |
| FLUX.1-dev 平均 | 55.59 | **74.86** | +19.27 | Table B |
| MiniMax-H3-Image 平均 | 63.58 | **77.21** | +13.63 | Table B |
| GenEval 2（Qwen） | 41.18 | **77.98** | +36.80 | Table B |
| WISE（MiniMax） | 46.00 | **77.00** | +31.00 | Table B |
| DPG-Bench（Qwen） | 88.99 | 88.86 | −0.13 | Table B |

条件要说清：全部是单次推理加最多两轮代码编辑、与基线匹配随机种子，不含测试时扩展；对照是同 backbone 的原样输出。参照点两个：Nano-Banana-Pro 平均 76.44，GPT-Image-2 平均 81.29，所以"超过 Qwen-Image 与 Nano-Banana-Pro"准确，但仍落后 GPT-Image-2 1.41 分。

DPG-Bench 的 −0.13 是全表唯一负项，机制上说得通：它考密集提示的属性覆盖，本来不缺离散约束，而中途解码预览再重编码多了一次 VAE 往返，反而损失细节。正文把它写成 stays intact，措辞比数字温和。

单轮编辑的四个基准方向并不一致，必须分开看。

| 指标 | 最强基线（类型） | CaP | 差值 | 原文位置 |
|---|---|---|---|---|
| GEditBench v2 Elo↑ | Nano-Banana-3 1133.6（闭源） | **1134.1**（MiniMax + TTS） | +0.5 | Table 1 |
| GEditBench v2 Elo↑ | MiniMax-H3 独立 1041.4 | 1109.6（单次） | +68.2 | Table 1 |
| RISEBench++ Acc%↑ | 13.60（开源最好）/ 40.60（Nano-Banana-3） | **42.00** 单次 / 42.50 TTS | +28.4 / +1.4 | Table 1 |
| ImgEdit Macro↑ | 3.980（LongCat-Image-Edit） | 3.972 | −0.008 | Table 1 |
| ImgEdit Micro↑ | 4.042（LongCat-Image-Edit） | 4.007 | −0.035 | Table 1 |
| GEdit-Bench v1 Q_O↑ | 7.077（GPT-Image-2） | 7.011（TTS） | −0.066 | Table 1 |

第一，<span class="mark-entity">RISEBench++</span> 是干净的胜场：这个基准测因果、物理、化学、反事实的状态转移，四个开源基线全在 <span class="mark-number">13.6%</span> 以下，CaP 一次跑到 42.0%，三倍于最强开源基线，也超过 Nano-Banana-3 的 40.6%。第二，GEditBench v2 的头名只有 0.5 Elo，1200 个 case 的 Bradley–Terry 竞技场里这基本等同于平手。第三，ImgEdit 与 GEdit-Bench v1 没赢：ImgEdit 的 Macro 与 Micro 都是微调过的 <span class="mark-entity">LongCat-Image-Edit</span> 更高，GEdit-Bench v1 的 Q_O 是 GPT-Image-2 更高。

作者用 matches or outperforms 概括这三项，措辞是准确的；但正文 §4.4 挑 Nano-Banana-3（6.853）作对比，读起来像整体第一，而同一张表里 GPT-Image-2 的 7.077 更高。GEdit-Bench v1 的 Text 子项才是干净胜场：CaP(Qwen) 7.815 对 Nano-Banana-3 的 7.811，四个 backbone 全落在 7.79–7.82，但 code-only 行已有 7.707，去噪只加 0.11——字是代码写的，去噪只是让字边缘不那么多像截图。

推理型编辑的定性证据在下面这张图：同一个"油比水密"的提示，微调编辑器画出的是油仍在上层、杯子变暗；CaP 的 Round-1 草稿直接把黄色油层算到杯底，冻结模型再补玻璃折射。倒计时那行更直白，源图 00:21、要求二十秒后，独立模型把数字抄成 00:20 只改一位，Python 算出来是 00:01。

![Figure 6: 推理型编辑的四类状态转移](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_3d8c52f544793ed4c1cb07bdc3021cfa5e6d87d6d2f2545ef7db921b9c56d0b4.png)

*图注：Figure 6 原文。四行分别是 Temporal（搅拌机一分钟）、Physics（油比水密）、Chemistry（牛奶加醋）、Arithmetic（倒计时二十秒后）；四栏为 Source、同家族微调编辑器、Round-1 代码草稿加掩码、CaP 最终输出。红色栏在每一行都把状态转移算错，绿色栏显示状态转移已被代码算出，蓝色栏是冻结去噪补完质感的结果。*

### 多轮编辑：结构性不漂移的量化

| 基准（轮数） | 最强对照 | CaP | 原文位置 |
|---|---|---|---|
| LME-Bench SR@10 | GPT-Image-2 99.0 / Nano-Banana-2 92.0 / MT-Forcing 83.0 | **98.0（Qwen）/ 96.0（MiniMax）** | Table G |
| LME-Bench SR@10，单轮串行 | MiniMax-H3 独立 0.0 | 96.0 | Table G |
| MSE-Bench SR@5 | GPT-Image-2 97.0 / MT-Forcing 90.0 | **96.0（MiniMax）**，起点 34.0 | Table G |
| EdiVal SR@3 | Nano-Banana-3 42.13 | 40.03（FLUX） | Table H |

曲线的形状比终点更有信息量：单轮基线在 Turn 3 还有 86%，Turn 5 掉到 <span class="mark-number">23%</span>，Turn 8 只剩 5%，退化是指数型而非线性下滑；<span class="mark-strong">CaP 四条线基本是平的</span>。CaP 没有全赢的地方也在这里——EdiVal SR@3 仍落后 Nano-Banana-3 2.1 个百分点，但 DINOv3 一致性上包揽前三（Obj 89.99–90.64 对 87.59，Bg 95.93–96.56 对 94.68），输的是指令完成度而不是主体与背景保持。

![Figure 8: 三条多轮基准上的成功率曲线](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_8b115870b7a5d5abd57ee8e4faad30e7b77e806ef20a614f644cc6ca9331bec5.png)

*图注：Figure 8 原文。三个子图横轴为编辑轮次（LME 1–10、MSE 1–5、EdiVal 1–3），纵轴为累计成功率；四条实线是 CaP 在四个冻结 backbone 上，灰橙虚线是单轮串行、微调多轮与闭源基线。单轮基线前几轮还能跟上，第 5 轮后断崖下跌，CaP 基本持平到第十轮。*

### 消融与公平性

掩码与超参自适应这一张表设计得比较干净，每行只动一个因素。

| 变体 | Q_SC | Q_PQ | Q_O | Human | Text |
|---|---|---|---|---|---|
| 只有代码 | 6.38 | 6.68 | 6.06 | 3.31 | 7.71 |
| 固定 FlowEdit（λ=1, σ=0.85） | 7.03 | 6.67 | 6.67 | 5.52 | 7.68 |
| 掩码 SDEdit（λ=0, σ=0.78） | 7.03 | 6.79 | 6.75 | 5.90 | 6.94 |
| 全图无掩码（σ=0.89） | 6.32 | **7.11** | 6.58 | 6.30 | 6.44 |
| 自适应（掩码 + σ_k + λ） | **7.22** | 6.91 | **6.89** | **6.37** | **7.82** |

读法：Human 分随 σ 单调上升（5.81 → 5.90 → 6.23），因为 σ 越大越有自由度重画质感；Text 分随 σ 单调下降（7.71 → 6.98 → 6.94 → 6.82），因为自由度也在揉掉字形。自适应那行的价值不在每项最高，而在把 σ 按编辑类型分开用：改质感用大 σ，改文字用小 σ。全图无掩码的 Q_PQ 最高（7.11）但 Q_O 最低之一（6.58），画质分与一致性分在互相拉扯。

这张表能支持"掩码加自适应有用"（Q_O 6.06 → 6.89），但不能支持"每个子机制都必要"：β 从未出现在消融里，guidance 区间、膨胀半径、差分阈值也都没有。可归因的只有掩码、λ、σ_k 三项。

多轮精修的收益与能力成反比：LongCat +0.715、FLUX +0.445、Qwen +0.295、MiniMax +0.100，同时首轮停止率成正比——MiniMax 有 49.7% 首轮就停（均 1.80 轮），FLUX 只有 37.0%（均 2.11 轮）。作者报告的 agent 家族消融更值得记住：固定渲染器与三轮循环，把 GPT-6.2 Sol 换成 Claude Fable 5.2，整体 Elo 只差 2.8（1119.9 对 1117.1），但内部位置完全互换，Claude 指令跟随高 61.0 Elo、GPT 视觉一致性高 58.8 Elo。

![Figure 9: 纯代码与代码加扩散的差别](/img/code-as-pixels-language-model-programs-for-better-image-diffusion/img_2e64bacc58af98b80cd4830543a3fea0b049c26297ac557863b34a911cfd588a.png)

*图注：Figure 9 原文。"Replace the person in the image with Spider-Man" 的三栏对比：Source、纯代码输出、CaP。纯代码那栏完成了语义替换但人物像是色块拼贴，CaP 那栏的战衣纹理、投影与人体比例由冻结去噪补回，右侧儿童与背景两栏保持一致。*

公平性上最该被追问的是预算：CaP 每个样本要跑一到三轮前沿 VLM agent 调用，外加判图与去噪，测试时扩展版本还要 3 条轨迹、两个跨家族验证器与两轮 reflexion；对照的闭源模型是单次 API 调用。论文从头到尾没有 token 数、美元成本或端到端延迟，只在 §6 写了一句多轮查询会增加延迟。

> [!ed-warning] 测试时扩展的第三阶段
> Round-2 按内部 verifier 分数排序 1200 个 case、挑最低分的 147 个再跑一遍 reflexion。它声称零对手零 judge 泄漏，但按测试分数分配算力本身就是对测试分布的拟合，那 11.9 Elo 不能当作纯能力提升来引用。

### 训练细节

没有训练，四个 backbone 全程冻结。可复现真正卡住的三处是：agent 的系统提示词与工具白名单（只说用 PIL/NumPy/OpenCV，没给 prompt）、掩码三常数（2/255、8 或 16 像素、8× pool，附录 B.1 有）、每图超参的搜索范围与停止规则（只说 agent 自己选）。代码与数据已放出，本笔记未实测仓库可用性。

---

## 5️⃣ 学术评价

**优点：**

1. **接口层面的洞察是真的**：消融那一对数字（Human 3.31 → 6.37、Text 7.71 → 7.82）直接证明去噪补质感、代码管结构，这个切分不是拼模块，而是找对了分界。
2. **中间步可逆反解让暂停—编辑—恢复在数学上无损**：式 1 的恒等式不是工程 trick，而是 flow matching 线性路径的结构性质；正因为它成立，文生图的中途编辑才不需要训一个"可编辑解码器"。
3. **多轮不漂移是结构性的**：十轮 96–98% 对单轮串行 0–7%，差距不来自训练，而来自"根本不给漂移留通道"。用架构约束替代数据约束，比再训一个多轮模型更值得学。
4. **消融敢放负结果**：全图无掩码的 Q_PQ 反而最高（7.11）、换更强 agent 只差 2.8 Elo，这两条都在削弱自己的卖点，作者没有藏。

**局限：**

1. **成本完全不透明**：training-free 读起来像零成本，实际是每样本一到三轮前沿 VLM 调用，测试时扩展再乘三条轨迹。没有 token、美元、延迟数字，就判不出"超过 <span class="mark-entity">Nano-Banana-3</span>"是不是多花十几倍算力换 0.5 Elo。
2. **头名建立在 0.5 Elo 上**：而 Table I 的 1139.3 是在 19 模型竞技场测的，与 Table 1 的 20 模型竞技场口径不同，两个"第一"不能混引。
3. **测试时扩展第三阶段把测试集当验证集**：见上一条语气块，+11.9 Elo 不能当纯能力增益。
4. **掩码失守的边界没有量化**：全局误编辑发生率、掩码面积分布都没报，而这恰是这套方法最脆的地方。
5. **judge 与被评对象同家族**：GEdit-Bench v1 与 GEditBench v2 的 IF/VQ 都用 Qwen2.5-VL-72B，而 Qwen-Image 是四个 backbone 之一，正向收益里混着这层未受控变量。

---

## 6️⃣ 局限与可扩展方向

1. **把成本写进主表**：假设"CaP 的有效性依赖远高于基线的推理预算"，在同一张表加一列每 case 的 agent token 数、端到端秒数与美元成本就能检验。若单位成本收益低于闭源单次调用，结论要改写成"在给定预算下更强"；若高于，工程价值立刻清晰。
2. **用掩码面积预测漂移**：假设"漂移只在掩码覆盖超过某阈值时出现"，做法是在 LME-Bench 每一轮记录掩码占全图比例，画"掩码面积对下一轮 SR"的散点。若相关性成立，就给 agent 加硬约束（超阈值强制拆成多次小编辑）；若不成立，说明不漂移的来源另有其因，当前的机制解释需要修正。
3. **把测试时轨迹蒸馏回 agent**：作者自己在 §5 提了这条路，把 verifier 认可的轨迹做 SFT 或 RL 蒸馏。现在三轮加 3 条轨迹加两轮 reflexion 换 11.9 Elo，若能蒸馏成一次前向、且单次版本落在 1127–1134 区间、平均轮数降到 1.0，方法才真正可用。
4. **把"代码能力不是瓶颈"推到更弱的 agent**：表 K 只比较了两个前沿模型，两者都远超"能写几十行 OpenCV"的门槛。真正的边界是一个中等能力开源 VLM 会掉多少：掉得不多就能本地部署，断崖式下跌则说明这套方法做的是前沿 API 的能力租赁，而不是可自持的算法。

---

## 7️⃣ 最后总结

这篇论文的贡献不在模型而在接口。它用四个冻结 backbone 证明：开源文生图模型与闭源系统的一部分差距不在生成能力，而在"只能用文本下指令"这一个限制上——把计数、字形、坐标、状态转移搬进 Python，七基准平均分立刻涨 10–19 分，且不需要一次梯度更新。

方法上最硬的一环是式 1 的可逆反解与式 4 的每步复位：前者让生成中途插编辑在数学上无损，后者让十轮不漂移成为结构性质。两条都不是调参调出来的，而是把问题重新表述之后自然掉出来的。

需要打折的是叙事：GEditBench v2 的头名只有 0.5 Elo，而"超过闭源"是在完全没对齐推理预算的前提下说的。这不是说结论错，而是说它现在的形式还不能回答值不值。

---

## 8️⃣ 三句速记

> [!summary]- 点开展开
> 1. **控制归像素、质感归隐空间**：Python 代码保证五支就是五支，冻结 flow 只在掩码内补光照与纹理，七基准平均涨 9.98 到 19.27 分。
> 2. **式 1 的可逆反解是地基**：$(1-\sigma)\hat{x}_0 + \sigma\hat{\epsilon} = x$ 让暂停、改像素、恢复去噪不留接缝，一套循环覆盖文生图、单轮与多轮编辑。
> 3. **不漂移是结构性的**：掩码外像素逐位复制，LME-Bench 十轮从单轮串行的 0–7% 提到 96–98%，代价是成本不透明与 0.5 Elo 的头名边际。
