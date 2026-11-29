# 椒盐噪声图像恢复与稀疏信号重构的优化方法

## 摘　要

针对信号重构与图像恢复问题，本文围绕椒盐噪声图像恢复、保边势函数选择与稀疏信号重构三个递进问题，建立了两阶段图像恢复模型与L1 正则化稀疏重构模型，以PSNR、SNR、SSIM等指标评价恢复质量、建立评价体系，保证各问结论的可比性与可靠性。

**针对问题一**，本文采用先检测、后恢复的**两阶段优化模型**：以自适应中值滤波(AMF)识别疑似噪声像素，仅以候选位置灰度为变量建立**数据保真—保边势凸优化模型**（CP-DFER）。针对数据项绝对值函数的不可微性，采用光滑逼近与光滑参数逐步减小的延拓策略，以**谱投影梯度法**求解，并以Frank–Wolfe间隙给出目标差上界。30%、50%噪声下噪声检测F1值分别达0.99838、0.99906，CP-DFER平均PSNR分别达**35.8229 dB、32.4146 dB**，较检测型AMF分别提高3.771 dB、4.026 dB，平均总耗时分别仅**2.27 s、3.13 s**。

**针对问题二**，本文将5个常见保边势函数在**统一灰度差尺度**下写入同一候选像素模型，并在相同噪声样本、候选掩膜、初值与停止精度下配对比较。结果表明：Charbonnier与Fair恢复质量最接近，Fair 在 50% 噪声下平均 PSNR 高 0.0167 dB，并节省约 14%～17% 的优化时间；Log-cosh 质量相近但耗时最长；Huber 计算最快，耗时约为 Charbonnier 的 37%～39%，但平均 PSNR 低 0.3040 dB 与 0.1785 dB。综合恢复质量与计算效率，本文**以** Charbonnier **势函数为基准**，Fair 势函数可作为计算资源受限时的替代。

**针对问题三**，本文建立**L1正则化最小二乘（LASSO）重构模型**，对 L1 项作平方根光滑化，采用修正PRP+**共轭梯度法**求解，并与GPSR-BB在统一的相对对偶间隙（≤10⁻⁶）下配对比较。30组随机试验中两种算法均收敛，Top-160命中率与符号正确率均为1，重构相对误差均约为 0.237。GPSR-BB 平均耗时 0.0413 s、矩阵乘加 2.73×10⁸ 次，均低于修正 PRP⁺ 的 0.8036 s 与 1.50×10⁹ 次，表明在随机矩阵下 GPSR-BB 计算代价更低，而修正 PRP⁺ 无需变量分裂即可获得同精度解。

关键词： CP-DFER 谱投影梯度法 保边势函数 修正PRP共轭梯度法

## 一、问题重述

### 1.1 问题背景

信号重构旨在根据受污染或不完整的观测信息恢复原始信号，是图像处理与压缩感知中的重要研究内容。本题围绕非光滑优化在信号重构中的应用展开：一方面研究高密度椒盐噪声下的图像恢复及保边正则化，另一方面研究稀疏信号的重构模型与数值求解。

### 1.2 问题重述

围绕上述目标，本文需完成以下三个子问题：

**问题一：**针对噪声等级分别为$`r = 30\%`$和$`r = 50\%`$的椒盐噪声图像，首先利用自适应中值滤波器检测疑似噪声像素，在固定其余像素的基础上对非光滑数据项进行连续光滑化，建立含保边正则项的盒约束图像恢复模型；随后参考文献<sup>\[1\]</sup>的投影梯度思想及配套代码设计数值求解方法，并从恢复质量、检测效果、计算效率与收敛精度四个方面评价模型。

**问题二：**在问题一的两阶段恢复框架下，保持图像预处理、噪声样本、候选掩膜、初始化方式和数值求解准则一致，仅改变保边势函数$`\varphi_{\alpha}`$及其参数配置。分别建立五类势函数对应的恢复模型，并按统一规则独立标定参数，从恢复质量、边缘保持、计算效率和数值精度等方面比较其性能，分析函数形状与参数选择对恢复结果的影响。

**问题三：**针对长度为$`n = 2^{12}`$、含160个随机非零分量且非零值为$`\pm 1`$的稀疏信号，建立$`\mathcal{l}_{1}`$正则化最小二乘模型，并对非光滑正则项进行连续光滑化；在题目给出的PRP⁺ 方向基础上设计修正共轭梯度算法，在相同信号样本、观测数据、模型参数和停止精度下与GPSR-BB比较重构效果与计算代价。

## 二、问题分析

### 2.1 问题一的分析

问题一要求在噪声位置未知的条件下，恢复受到 30% 和 50% 椒盐噪声污染的灰度图像，并从恢复质量与求解效率两方面评价算法。椒盐噪声只取灰度区间的两个端点值，具有较强的可检测性。但在高噪声率下，若直接对整幅图像进行中值替换，正常像素也会被反复修改，容易造成边缘模糊和纹理损失。因此，本文采用“先检测、后恢复”的两阶段思路：先用自适应中值滤波识别疑似噪声位置，再仅以这些位置的灰度值为变量建立保边优化模型，其余像素作为可靠观测保持不变。

题目给出的数据保真项含绝对值函数，在零点处不可微。为使用投影梯度类算法求解，本文以光滑函数逼近绝对值，并采用逐步减小光滑参数的延拓策略。求解时结合谱步长和非单调线搜索，使每次迭代均满足灰度区间约束。最后，以 PSNR、SNR、SSIM 和 MAE 评价恢复质量，以迭代次数、运行时间和目标差上界评价求解效果。

### 2.2 问题二的分析

问题二考察保边势函数的不同选择对椒盐噪声恢复效果的影响。问题一已建立“自适应中值检测—候选像素优化”的两阶段恢复框架<sup>\[2\]</sup>。为使比较结果仅反映势函数的差异，本问固定图像预处理方式、噪声样本、候选掩膜、AMF 初值、四邻域结构及迭代框架，只替换正则项中的保边势函数，并按同一规则校准和冻结各模型参数。

不同势函数在零点附近的曲率及大灰度差处的增长速度并不相同。前者决定平坦区域中小幅波动受到的惩罚强度，后者影响边缘附近较大灰度跳变的保留程度。若直接比较未经尺度统一的函数，正则项的整体倍数会与数据项权重相互混淆。因此，本文先将五类势函数写入同一候选像素模型，再从恢复质量、边缘保持、计算时间和数值精度四个方面进行配对比较。

### 2.3 问题三的分析

第三问要求采用修正 PRP 共轭梯度法重构长度为 $`2^{12}`$、含 160 个随机 $`\pm 1`$ 非零元的稀疏信号，并与 GPSR 算法比较。由于观测维数小于信号维数，仅由观测方程不能唯一确定原信号，因此需要利用信号的稀疏性建立重构模型。

本文采用 $`\mathcal{l}_{1}`$ 正则化最小二乘模型。针对 $`\mathcal{l}_{1}`$ 范数在零点不可微的问题，先作平方根光滑化，再用带方向保护和强 Wolfe 线搜索的 PRP⁺ 方法逐阶段求解。两种算法均以原非光滑模型的相对对偶间隙作为停止标准，从而在相同数据、相同模型和相同精度下比较重构效果与计算代价。

## 三、模型假设

假设一：图像仅受到对称定值椒盐脉冲噪声污染，不同时考虑模糊、压缩失真及其他噪声。椒噪声与盐噪声的出现概率相同，即$`p = q = r/2`$。

假设二：图像局部灰度具有空间相关性，可利用有效四邻域关系近似描述局部平滑性和边缘变化。边界像素仅使用图像范围内存在的邻点，不作图像外部延拓。

假设三：第一阶段自适应中值滤波得到的疑似噪声集合$`\Omega`$在第二阶段保持不变，$`\Omega^{c}`$中的像素视为可靠观测并保持原值。不假设检测结果完全准确，第二阶段不反向修正检测集合。

假设四：稀疏信号重构中，观测矩阵在各组试验内准确已知，观测误差服从正文设定的零均值随机噪声模型，不考虑额外的系统性偏差。

## 四、符号说明

| 符号 | 含义 | 单位/值 |
|:--:|:--:|:--:|
| $`r`$ | 椒盐噪声率 | $`\left\{ 0.3、0.5 \right\}`$ |
| $`p`$ | Power 势指数 | $`1.1、1.3、1.8`$ |
| $`m`$ | 观测维数 | $`1024`$ |
| $`n`$ | 信号维数 | $`2^{12} = 4096`$ |
| $`\gamma`$ | 数据保真项与保边正则项相对权重 | 640（校准值） |
| $`\delta`$ | 保边势函数尺度参数 | $`\frac{16}{255}`$ |
| $`\tau`$ | 势函数尺度参数 | $`\frac{16}{255}、\frac{64}{255}`$ |
| $`\lambda`$ | 缩放后的数据项权重 | $`\left\{ 0、\frac{1}{1280}、\frac{1}{160}、0.1 \right\}`$ |
| $`\mu`$ | 光滑（平滑）参数 | *—* |
| $`z`$ | 候选像素待恢复灰度向量（优化变量） | $`\lbrack 0,1\rbrack^{m}`$ |
| $`b`$ | 观测向量 | $`R^{1024}`$ |
| $`X = (x_{ij})`$ | 归一化原始灰度图像 | $`\lbrack 0,1\rbrack^{M \times N}`$ |
| $`Y = (y_{ij})`$ | 受椒盐噪声污染的图像 | $`\lbrack 0,1\rbrack^{M \times N}`$ |

## 五、问题一的模型建立与求解

![图 1](Figures/figure-01.png)

**图5-1 问题一的总体算法流程图**

### 5.1 模型建立

#### 5.1.1 图像预处理与噪声模拟

题目所给测试图像包括灰度图、彩色图和调色板图。为统一量纲，彩色图按固定亮度权重转为灰度图，随后量化为 8 位灰度并归一化至 $`\lbrack 0,1\rbrack`$。设处理后的原始图像为：

$`\begin{array}{r}
X = \left( x_{ij} \right) \in \lbrack 0,1\rbrack^{M \times N}\#(5 - 1)
\end{array}`$

所有图像均保留原始空间尺寸，不进行裁剪或插值，以免改变边缘结构。题目给出的17 个文件中有 15 个为 $`512 \times 512`$，另有 2 个 基准人像 文件为 $`256 \times 256`$。对于含无信息附加平面的 TIFF 文件，读取时剔除恒为 255 的平面。调色板图先按内嵌色表还原，再转换为灰度图。

记受噪图像为 $`Y = \left( y_{ij} \right)`$，对称椒盐噪声模型为：

$`\begin{array}{r}
y_{ij} = \left\{ \begin{matrix}
0, & \text{以概率}\text{ }r/2, \\
1, & \text{以概率}\text{ }r/2, \\
x_{ij}, & \text{以概率}\text{ }1 - r,
\end{matrix} \right.\ \quad\quad r \in \left\{ 0.3,0.5 \right\}\#(5 - 2)
\end{array}`$

为保证各方法在完全相同的噪声位置上比较，每次试验从全部 $`MN`$ 个位置中无放回抽取 $`\lfloor rMN\rfloor`$ 个像素，其中一半置为 0，其余置为 1。当总数为奇数时，两类噪声的数量至多相差 1。若原像素本身恰为端点值，赋值后图像数值可能不变。因此，为准确评价算法对受损像素的识别能力，程序同时记录噪声事件位置和实际发生改变的位置。

#### 5.1.2 自适应中值噪声检测

固定窗口中值滤波难以同时兼顾高噪声率和细节保持。本文采用文献<sup>\[2\]</sup>的自适应中值思想，并利用定值椒盐噪声只可能取 0 或 1 的先验信息，仅对端点像素进行判别。

以 $`y_{ij} \in \{ 0,1\}`$ 为中心，从 $`3 \times 3`$ 窗口开始，记窗口内的最小值、中值和最大值分别为 $`z_{\min},z_{med},z_{\max}`$。若 $`z_{\min} < z_{med} < z_{\max}`$，则进入中心像素判别；否则将窗口边长增加 2。进入判别后，若 $`z_{\min} < y_{ij} < z_{\max}`$，保留原值，否则用 $`z_{med}`$ 替换。达到最大窗口仍不能完成判别时，采用当前窗口中值。替换值与原值不同时，将该位置记为疑似噪声，并把替换值作为后续优化的初值。

结合噪声密度，30% 和 50% 噪声的最大窗口分别取 $`7 \times 7`$ 和 $`9 \times 9`$。记检测得到的候选集合为：

$`\begin{array}{r}
\widehat{\Omega} = \left\{ (i,j):y_{ij} \in \left\{ 0,1 \right\},\ (i,j)\text{被判定为噪声} \right\}\#(5 - 3)
\end{array}`$

自适应中值滤波在本文中仅确定候选位置并给出初值，并不直接作为最终恢复结果。未进入 $`\widehat{\Omega}`$ 的像素在优化过程中保持原值，从而减少对正常区域的误改。

#### 5.1.3 光滑保边恢复模型

设候选像素数为 $`m = \left| \widehat{\Omega} \right|`$，按固定顺序将其未知灰度展开为：

$`\begin{array}{r}
z = \left( z_{1},z_{2},\ldots,z_{m} \right)^{T} \in \lbrack 0,1\rbrack^{m}\#(5 - 4)
\end{array}`$

若候选位置依次为 $`p_{1},p_{2},\ldots,p_{m}`$，则恢复图像在任一位置 $`p`$ 的像素值可写为：

$`\begin{array}{r}
v_{p}(z) = \left\{ \begin{matrix}
z_{l}, & p = p_{l} \in \widehat{\Omega} \\
y_{p}, & p \notin \widehat{\Omega}
\end{matrix} \right.\ \#(5 - 5)
\end{array}`$

设 $`E_{4}`$ 为图像的无向四邻域边集，只保留至少与一个候选像素相连的边，得：

$`\begin{array}{r}
E_{\widehat{\Omega}} = \left\{ \left\{ p,q \right\} \in E_{4}:p \in \widehat{\Omega}\ \text{或}\ q \in \widehat{\Omega} \right\}\#(5 - 6)
\end{array}`$

每条无向边只计算一次。该写法与题目中 $`\frac{\beta}{2}\left( S_{1} + S_{2} \right)`$ 的计数方式等价，同时可避免候选像素之间的邻接边被重复计算。

数据项中的绝对值函数以式：

$`\begin{array}{r}
\rho_{\mu}(t) = \sqrt{t^{2} + \mu^{2}} - \mu,\quad\quad\mu > 0\#(5 - 7)
\end{array}`$

进行光滑逼近。由于 $`|t| - \mu \leq \rho_{\mu}(t) \leq |t|`$，当 $`\mu \rightarrow 0`$ 时，$`\rho_{\mu}(t)`$ 一致趋于 $`|t|`$。对相邻像素的灰度差，选取 Charbonnier 型保边势函数：

$`\begin{array}{r}
\phi_{\delta}(t) = \sqrt{t^{2} + \delta^{2}} - \delta,\quad\quad\delta > 0\#(5 - 8)
\end{array}`$

当 $`|t| \ll \delta`$ 时，$`\phi_{\delta}(t) \approx t^{2}/(2\delta)`$，可以抑制平坦区域的小幅波动；当 $`|t| \gg \delta`$ 时，$`\phi_{\delta}(t) \approx |t| - \delta`$，对较大的真实跳变不再施加二次惩罚，相较于普通平方差更有利于保留边缘。

综合数据一致性、局部平滑性和灰度范围，记 $`A = \{ 1,2,\ldots,M\} \times \{ 1,2,\ldots,N\}`$ 为全体像素的索引集，$`U = \left( u_{ij} \right)`$ 为待恢复图像，建立候选像素数据保真—保边恢复模型(CP-DFER)，目标函数为：

$`\begin{array}{r}
\underset{z \in \lbrack 0,1\rbrack^{m}}{Min}F_{\mu,\delta}(z) = \sum_{l = 1}^{m}\rho_{\mu}\left( z_{l} - y_{p_{l}} \right) + \gamma\sum_{\{ p,q\} \in E_{\widehat{\Omega}}}^{}\phi_{\delta}\left( v_{p}(z) - v_{q}(z) \right)\#(5 - 9)
\end{array}`$

相应的约束条件为：

``` math
\begin{array}{r}
\left\{ \begin{matrix}
u_{ij} = y_{ij}, & (i,j) \in A\backslash\widehat{\Omega}, \\
0 \leq u_{ij} \leq 1, & (i,j) \in \widehat{\Omega}.
\end{matrix} \right.\ \#(5 - 10)
\end{array}
```

其中，目标函数中第一项限制候选像素相对观测值的偏离，第二项根据四邻域关系恢复局部结构，$`\gamma`$ 控制二者的相对权重。为检验数据项的实际作用，另将去掉第一项的模型记为候选像素保边恢复模型(CP-EPR)。

#### 5.1.4 模型性质分析

令 $`B`$ 为候选变量对应的边—点关联矩阵，$`c`$ 为可靠邻点贡献的常向量，则全部邻边灰度差可写为 $`Bz - c`$。CP-DFER的梯度为：

$`\begin{array}{r}
\nabla F_{\mu,\delta}(z) = \frac{z - y_{\widehat{\Omega}}}{\sqrt{\left( z - y_{\widehat{\Omega}} \right)^{2} + \mu^{2}}} + \gamma B^{T}\frac{Bz - c}{\sqrt{(Bz - c)^{2} + \delta^{2}}}\#(5 - 11)
\end{array}`$

式中的平方、开方和除法均按分量进行。其 Hessian 矩阵为：

$`\begin{array}{r}
\nabla^{2}F_{\mu,\delta}(z) = D_{\mu}(z) + \gamma B^{T}D_{\delta}(z)B\#(5 - 12)
\end{array}`$

其中 $`D_{\mu}(z) > 0`$，$`D_{\delta}(z) > 0`$。因此 $`\nabla^{2}F_{\mu,\delta}(z) > 0`$，CP-DFER模型在非空紧集 $`\lbrack 0,1\rbrack^{m}`$ 上存在唯一的全局最优解。对于CP-EPR模型，只要每个候选连通分量均与至少一个可靠像素相邻，其 Hessian 同样正定。正式试验逐例检查后，所有候选分量均满足该条件。

### 5.2 模型求解

#### 5.2.1 谱投影方向与非单调线搜索

借鉴 GPSR 的投影梯度思想<sup>\[1\]</sup>。考虑到式（5-9）所示的目标函数并非二次函数，因此本文采用谱投影梯度法<sup>\[10\]</sup>。记当前点为 $`z^{k}`$，梯度为 $`g^{k} = \nabla F\left( z^{k} \right)`$。给定谱步长 $`a_{k} > 0`$，先计算：

$`\begin{array}{r}
{\bar{z}}^{k} = P_{\lbrack 0,1\rbrack^{m}}\left( z^{k} - a_{k}g^{k} \right),\quad\quad d^{k} = {\bar{z}}^{k} - z^{k}\#(5 - 13)
\end{array}`$

其中投影算子按分量截断至 $`\lbrack 0,1\rbrack`$。由投影的变分不等式可得 $`\left( g^{k} \right)^{T}d^{k} \leq - \parallel d^{k} \parallel_{2}^{2}/a_{k}`$，故 $`d^{k} \neq 0`$ 时为可行下降方向。

令 $`s^{k - 1} = z^{k} - z^{k - 1}`$，$`q^{k - 1} = g^{k} - g^{k - 1}`$，交替使用两种 Barzilai–Borwein 步长

$`\begin{array}{r}
a_{k}^{(1)} = \frac{\left( s^{k - 1} \right)^{T}s^{k - 1}}{\left( s^{k - 1} \right)^{T}q^{k - 1}},\quad\quad a_{k}^{(2)} = \frac{\left( s^{k - 1} \right)^{T}q^{k - 1}}{\left( q^{k - 1} \right)^{T}q^{k - 1}}\#(5 - 14)
\end{array}`$

并将其截断到 $`\left\lbrack 10^{- 6},10^{6} \right\rbrack`$。谱步长利用相邻两次迭代的信息估计局部曲率，比固定步长更适合候选像素较多的情形。

为避免谱步长过大，采用记忆长度为 10 的非单调 Armijo 线搜索。令 $`F_{k}^{\max}`$ 为最近 10 次函数值的最大值，从 $`\lambda_{k} = 1`$ 开始按 $`\lambda_{k} \leftarrow 0.5\lambda_{k}`$ 回溯，直至：

$`\begin{array}{r}
F\left( z^{k} + \lambda_{k}d^{k} \right) \leq F_{k}^{\max} + 10^{- 4}\lambda_{k}\left( g^{k} \right)^{T}d^{k}\#(5 - 15)
\end{array}`$

随后更新 $`z^{k + 1} = z^{k} + \lambda_{k}d^{k}`$。非单调准则允许目标函数在有限步内小幅波动，有助于减少狭长曲率区域中的频繁回溯。

#### 5.2.2 光滑延拓与停止准则

若一开始便把 $`\mu`$ 取得很小，数据项在零点附近的曲率会迅速增大，求解过程容易出现步长过小。参考光滑延拓思想 <sup>\[4\]</sup>，本文采用$`10^{- 2} \rightarrow 2 \times 10^{- 3} \rightarrow 4 \times 10^{- 4} \rightarrow 8 \times 10^{- 5}`$的参数序列，每一阶段以上一阶段结果为初值。更换 $`\mu`$ 后，同时清空谱步长与非单调函数值历史，避免混用不同目标函数的曲率信息。

为衡量当前数值解与模型全局最优解之间的差距，本文以 Frank–Wolfe 间隙构造优化目标差上界。该指标越小，说明当前解的目标函数值越接近模型最优值。

``` math
\begin{array}{r}
G_{FW}(z) = \sum_{g_{i} > 0}^{}g_{i}z_{i} + \sum_{g_{i} < 0}^{}\left( - g_{i} \right)\left( 1 - z_{i} \right)\#(5 - 16)
\end{array}
```

当 $`F`$ 为凸函数时，有 $`0 \leq F(z) - F^{\star} \leq G_{FW}(z)`$，故该间隙既可作为停止指标，也可作为当前目标值与全局最优值之差的上界。各阶段在单位候选像素间隙不超过 $`max\{ 2 \times 10^{- 6},0.05\mu\}`$ 时结束。

本次校准得到的 $`\gamma`$ 较大。为改善数值尺度，程序实际最小化 $`{\widetilde{F}}_{\mu,\delta} = F_{\mu,\delta}/\gamma`$。目标函数乘以正常数不会改变极小点，只会改变间隙与证书的计量单位。

#### 5.2.3 求解步骤与参数确定

CP-DFER 模型的具体求解步骤如图5-1所示。

<table>
<colgroup>
<col style="width: 38%" />
<col style="width: 61%" />
</colgroup>
<thead>
<tr>
<th style="text-align: center;"><strong>（a）算法流程图</strong><img src="Figures/figure-02.png" alt="图 2" /></th>
<th><table style="width:58%;">
<colgroup>
<col style="width: 2%" />
<col style="width: 5%" />
<col style="width: 4%" />
<col style="width: 44%" />
</colgroup>
<thead>
<tr>
<th colspan="4" style="text-align: left;"><strong>Algorithm 1:</strong>光滑延拓的谱投影梯度法</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="4" style="text-align: left;"><strong>Input:</strong>受噪图像<span class="math inline"><em>Y</em></span>，候选像素集<span class="math inline"><em>Ω̂</em></span>，初值 <span class="math inline"><em>z</em>⁰</span>，边集 <span class="math inline"><em>E</em><em>Ω̂</em></span>,参数<span class="math inline"><em>γ</em>, <em>δ</em></span></td>
</tr>
<tr>
<td colspan="4" style="text-align: left;"><strong>Output:</strong>恢复图像<span class="math inline"><em>X̂</em></span>、评价指标及单位候选像素目标差上界</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">设置光滑参数序列<span class="math inline"><em>M</em></span>＝{10⁻², 2×10⁻³, 4×10⁻⁴, 8×10⁻⁵}；</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">初始化候选像素变量<span class="math inline"><em>z</em> ← <em>z</em>⁰</span>；</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">for <span class="math inline"><em>M</em> </span>中的每个光滑参数<span class="math inline"> <em>μ</em> </span>do</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td colspan="3" style="text-align: left;"><blockquote>
<p>以上一阶段的结果初始化 <span class="math inline"><em>z</em></span>；</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td colspan="3" style="text-align: left;"><blockquote>
<p>清空 BB 步长历史和非单调函数值历史，令<span class="math inline"><em>k</em> ← 0</span>；</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td colspan="3" style="text-align: left;"><blockquote>
<p>while <span class="math inline"><em>G</em><em>F</em><em>W</em>(<em>z</em><em>ᵏ</em>)/<em>m</em>＞<em>m</em><em>a</em><em>x</em>{2 × 10⁻⁶, 0.05<em>μ</em>}</span> do</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>计算目标函数<span class="math inline"><em>F</em><sub><em>μ</em></sub>, <em>δ</em>(<em>z</em><em>ᵏ</em>)</span>和梯度<span class="math inline"><em>g</em><em>ᵏ</em></span>；</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>若曲率信息有效，则交替计算 BB1和BB2谱步长<span class="math inline"><em>a</em><em>ₖ</em>;</span></p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>否则，根据当前梯度尺度设置保守步长<span class="math inline"><em>a</em><em>ₖ</em>;</span></p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>将<span class="math inline"><em>a</em><em>ₖ</em> </span>截断至区间<span class="math inline">[10⁻⁶, 10⁶]</span>;</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>计算 <span class="math inline"><em>z̄</em><em>ᵏ</em>＝<em>P</em>[0, 1]<em>ᵐ</em>(<em>z</em><em>ᵏ</em>－<em>a</em><em>ₖ</em><em>g</em><em>ᵏ</em>), <em>d</em><em>ᵏ</em>＝<em>z̄</em><em>ᵏ</em>－<em>z</em><em>ᵏ</em>;</span></p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>计算最近10次目标函数值的最大值<span class="math inline"><em>F</em><em>ₖ</em><em>m</em><em>a</em><em>x</em>,</span>令<span class="math inline"><em>λ</em><em>ₖ</em> ← 1;</span></p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>while 非单调<span class="math inline"> <em>A</em><em>r</em><em>m</em><em>i</em><em>j</em><em>o</em></span>条件不成立 do</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"><span class="math inline"><em>λ</em><em>ₖ</em> ← 0.5<em>λ</em><em>ₖ</em>;</span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>end</p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: left;"><blockquote>
<p>更新<span class="math inline"><em>z</em><em>ᵏ</em><sup>+1</sup> ← <em>z</em><em>ᵏ</em> + <em>λ</em><em>ₖ</em><em>d</em><em>ᵏ</em>,</span>并计算<span class="math inline"><em>G</em><em>F</em><em>W</em>(<em>z</em><em>ᵏ</em><sup>+1</sup>);</span></p>
</blockquote></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td colspan="3" style="text-align: left;"><blockquote>
<p>end <span class="math inline">   <em>k</em> ← <em>k</em>＋1;</span></p>
</blockquote></td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">end</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">将最终候选像素<span class="math inline"> <em>z</em> </span>写回<span class="math inline"><em>Ω̂</em></span>，并计算式（5-18）的目标差上界；</td>
</tr>
<tr>
<td colspan="4" style="text-align: left;">return 恢复图像 <span class="math inline"><em>X̂</em></span>、评价指标及目标差上界</td>
</tr>
</tbody>
</table>
<p><strong>（b）程序算法伪代码图</strong></p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**图5-1 第一问模型求解与算法设计图**

为避免用正式测试图像反复调参，选取 House、Lake、Mandril-gray 和 Woman-darkhair 四个互不重复的 $`512 \times 512`$ 图片作为校准集；另取 Cameraman、Jetplane、基准人像-gray-512、Livingroom、Peppers-gray、Pirate、Walkbridge 和 Woman-blonde 八个场景作为测试集。

校准时，对每个图像和每种噪声率独立生成 3 组噪声，并在：

$`\gamma \in \{ 2,10,40,160,640\},\quad\quad\delta \in \frac{1}{255}\{ 4,8,16,32,64,128\}`$

上进行网格搜索。仅在全部样本均收敛的组合中，依次按照平均 PSNR、平均 SSIM 和运行时间选取参数，结果见表 5-1。

**表 5-1　问题一的参数设置**

| 噪声率 |  AMF 最大窗口  | $`\gamma`$ | $`\delta`$ | 校准集 PSNR/dB | 校准集 SSIM |
|:------:|:--------------:|:----------:|:----------:|:--------------:|:-----------:|
|  30%   | $`7 \times 7`$ |    640     |   16/255   |    40.4575     |   0.97915   |
|  50%   | $`9 \times 9`$ |    640     |   16/255   |    36.4396     |   0.95371   |

两种噪声率均在所试网格上界 $`\gamma = 640`$ 处取得最高平均 PSNR，但相对于 $`\gamma = 160`$ 仅提高 0.00046 dB 和 0.00053 dB。因此，本文将$`\gamma = 640`$视为本次有限网格下的最优值。

### 5.3 结果分析与模型检验

#### 5.3.1 评价指标与试验设置

设恢复图像为 $`\widehat{X}`$，采用均方误差和平均绝对误差衡量像素误差：

$`\begin{array}{r}
MSE = \frac{1}{MN} \parallel X - \widehat{X} \parallel_{F}^{2},\quad\quad MAE = \frac{1}{MN}\sum_{i,j}^{}\left| x_{ij} - {\widehat{x}}_{ij} \right|\#(5 - 17)
\end{array}`$

相应的峰值信噪比和信噪比为：

$`\begin{array}{r}
PSNR = 10\log_{10}\frac{1}{MSE},\quad\quad SNR = 10\log_{10}\frac{\parallel X \parallel_{F}^{2}}{\parallel X - \widehat{X} \parallel_{F}^{2}}\#(5 - 18)
\end{array}`$

为评价亮度、对比度和局部结构的保持程度，本文计算了SSIM。在噪声检测阶段记录了 Precision、Recall、$`F_{1}`$ 值和假阳性率，其中，Precision 表示被判为噪声的像素中实际受噪像素的比例，Recall 表示实际受噪像素中被正确识别的比例，$`F_{1}`$ 值综合衡量二者，假阳性率表示实际正常像素被误判为噪声的比例。优化阶段记录迭代次数、运行时间和目标差上界，优化阶段以达到停止条件所需的迭代次数和优化耗时衡量计算开销。

正式测试由 8 张图像、2 种噪声率和每组 20 次独立噪声组成，共 320 个图像的噪声案例。各方法在同一案例中共享噪声位置，因此采用配对比较。置信区间先对图像场景重采样，再在场景内对 20 次噪声重复重采样，避免把同一图像上的重复试验误当作彼此独立的场景。

#### 5.3.2 噪声检测结果

表 5-2 给出了冻结测试集上的检测结果。两种噪声率下的平均召回率均超过 99.99%，说明绝大多数实际脉冲位置均被识别，并且平均精确率分别为 99.68% 和 99.82%，假阳性率均低于 0.2%。由此可见，候选集既覆盖了几乎全部受损像素，同时很少把正常像素误判为噪声，为后续局部优化提供了可靠的变量范围。

**表 5-2　自适应中值噪声检测结果**

| 噪声率 | Precision | Recall  | $`F_{1}`$ | 假阳性率 |
|:------:|:---------:|:-------:|:---------:|:--------:|
|  30%   |  0.99683  | 0.99996 |  0.99838  | 0.00137  |
|  50%   |  0.99816  | 0.99997 |  0.99906  | 0.00185  |

检测型 AMF 只对端点候选像素作自适应中值替换，而全图 AMF 对整幅图像执行标准流程。前者在 30% 和 50% 噪声下的平均 PSNR 分别高出 0.595 dB 和 0.125 dB，说明利用端点特征限制处理范围，能够减少对正常区域的误改。

#### 5.3.3 图像恢复结果

表 5-3 汇总了各方法在冻结测试集上的平均结果。

**表 5-3　不同方法在测试集上的恢复结果**

| 噪声率 | 方法 | PSNR/dB | SNR/dB | SSIM | MAE |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 30% | 含噪图像 | 10.5356 | 5.0802 | 0.07581 | 0.14998 |
| 30% | $`3 \times 3`$ 中值滤波 | 23.1636 | 17.7083 | 0.70498 | 0.02449 |
| 30% | 全图 AMF | 31.4567 | 26.0014 | 0.92535 | 0.00909 |
| 30% | 检测型 AMF | 32.0519 | 26.5965 | 0.94142 | 0.00770 |
| **30%** | **CP-DFER** | **35.8229** | **30.3676** | **0.96624** | **0.00560** |
| 30% | CP-EPR | 35.8226 | 30.3673 | 0.96624 | 0.00560 |
| 50% | 含噪图像 | 8.3171 | 2.8617 | 0.03797 | 0.24997 |
| 50% | $`3 \times 3`$ 中值滤波 | 15.0856 | 9.6302 | 0.25370 | 0.07039 |
| 50% | 全图 AMF | 28.2640 | 22.8086 | 0.86842 | 0.01555 |
| 50% | 检测型 AMF | 28.3888 | 22.9334 | 0.87472 | 0.01505 |
| **50%** | **CP-DFER** | **32.4146** | **26.9592** | **0.93106** | **0.01046** |
| 50% | CP-EPR | 32.4144 | 26.9591 | 0.93106 | 0.01046 |

由表 5-3 可见，两种噪声率下，CP-DFER的平均 PSNR 分别仅高出 $`0.00030`$dB 和 $`0.00015`$dB，且配对置信区间均包含 $`0`$，说明在当前高精度噪声检测条件下，两模型的恢复质量差异不明显。数据保真项的主要作用在于限制候选像素偏离原观测值、降低误检正常像素被过度修改的风险，同时使完整模型无需额外的连通性条件即可具有唯一全局最优解。

![图 5-2 Cameraman 图像恢复结果](Figures/figure-03.png)

**图 5-2　Cameraman 图像在 30% 椒盐噪声下的恢复结果**

Cameraman 图像包含较多平坦背景和轮廓清晰的摄影器材。30% 噪声下，检测型 AMF 的平均 PSNR 为 33.8655 dB，CP-DFER模型提高至 40.0331 dB，SSIM 达到 0.99141。模型能够在去除局部脉冲噪声的同时保留相机轮廓、支架和人物边缘。

#### 5.3.4 求解精度与稳健性检验

全部 640 个优化任务均达到停止条件。在 $`30\%`$和 $`50\%`$噪声下，CP-DFER模型的最大单位候选像素目标差上界分别为 $`4.123 \times 10^{- 6}`$和 $`4.073 \times 10^{- 6}`$。说明当前解的目标函数值接近模型最优值。

为核对梯度推导与程序实现，另取四个 $`64 \times 64`$图像块，采用 L-BFGS-B 高精度求解器独立复算。两种求解器的最大目标函数差为 $`2.02 \times 10^{- 10}`$，解向量均方根差不超过 $`1.60 \times 10^{- 7}`$，数值梯度和 Hessian 的有限差分检验均在设定误差范围内通过。

为考察模型对输入格式和分辨率变化的适应性，对全部 17 个图像文件在两种噪声率下各重复 5 次。CP-DFER模型的平均 PSNR 分别为 $`36.3529\text{~}dB`$和 $`32.8693\text{~}dB`$。

5.4 本问结论

在 $`r = 30\%`$和 $`r = 50\%`$的椒盐噪声下，自适应中值滤波检测的 $`F_{1}`$值分别为 $`0.99838`$和 $`0.99906`$。CP-DFER的平均 PSNR 分别为 $`35.8229\text{~}dB`$和 $`32.4146\text{~}dB`$，平均 SNR 分别为 $`30.3676\text{~}dB`$和 $`26.9592\text{~}dB`$。相较于检测型 AMF，平均 PSNR 分别提高 $`3.771\text{~}dB`$和 $`4.026\text{~}dB`$。

两种噪声率下，CP-DFER的平均迭代次数分别为 $`42.59`$次和 $`46.72`$次，平均优化时间分别为 $`1.879\text{~}s`$和 $`2.434\text{~}s`$，计入噪声检测后的平均总时间分别为 $`2.27\text{~}s`$和 $`3.13\text{~}s`$。

因此，本文构建的两阶段光滑保边优化模型能够在两种噪声率下完成图像恢复，在 PSNR、SNR 和 SSIM 指标上均优于检测型 AMF，并具有较好的求解效率。

本问采用的候选像素表示、无向边计数方式、光滑延拓框架和评价流程均可直接用于问题二。后续只需更换保边势函数并重新进行公平的参数校准，即可比较不同势函数对平坦区域、边缘和纹理的影响。

## 六、问题二模型的建立与求解

![图 4](Figures/figure-04.png)

**图 6-1　问题二的总体算法流程图**

### 6.1 模型建立

#### 6.1.1 候选像素上的统一恢复模型

沿用问题一，设自适应中值滤波得到的候选集合为 $`\widehat{\Omega}`$，其元素个数为 $`m`$；候选位置的待恢复灰度组成向量：

``` math
\begin{array}{r}
z = \left( z_{1},z_{2},\ldots,z_{m} \right)^{T} \in \lbrack 0,1\rbrack^{m}\#(6 - 1)
\end{array}
```

候选集合外的像素保持观测值不变，恢复图像中位置 $`p`$ 的像素值记为 $`v_{p}(z)`$。设 $`E_{\widehat{\Omega}}`$ 为至少有一个端点属于 $`\widehat{\Omega}`$ 的无向四邻域边集，则第 $`k`$ 类势函数对应的正则项为：

``` math
\begin{array}{r}
R_{k}(z) = \sum_{\{ p,q\} \in E_{\widehat{\Omega}}}^{}\phi_{k}\left( v_{p}(z) - v_{q}(z) \right)\#(6 - 2)
\end{array}
```

沿用问题一的目标函数，将缩放后的数据项权重记为 $`\lambda`$。五类模型的目标函数可统一表示为：

``` math
\begin{array}{r}
\min_{z \in \lbrack 0,1\rbrack^{m}}J_{k,\lambda,\mu}(z) = R_{k}(z) + \lambda D_{\mu}(z)\#(6 - 3)
\end{array}
```

其中：

``` math
\begin{array}{r}
D_{\mu}(z) = \sum_{l = 1}^{m}\rho_{\mu}\left( z_{l} - y_{p_{l}} \right),\quad\quad\rho_{\mu}(t) = \sqrt{t^{2} + \mu^{2}} - \mu\#(6 - 4)
\end{array}
```

正则项 $`R_{k}`$ 利用候选像素与邻域像素之间的灰度关系恢复局部结构，$`D_{\mu}`$ 则限制候选像素偏离观测值过大。

6.1.2 五种势函数及尺度统一

为避免函数整体尺度差异影响参数比较，令各势函数满足 $`\phi_{k}(0) = 0`$，并使大灰度差处的斜率尽量归一到 1。记影响函数 $`\psi_{k}(t) = \phi_{k}'(t)`$，五种势函数的统一表达如表 6-1 所示。

**表 6-1　五种保边势函数的统一形式**

| 势函数 | $`\phi_{k}(t)`$ | $`\psi_{k}(t)`$ | 待定参数 |
|:--:|:--:|:--:|:--:|
| Charbonnier | $`\sqrt{t^{2} + \tau^{2}} - \tau`$ | $`t/\sqrt{t^{2} + \tau^{2}}`$ | $`\tau`$ |
| Power | $`|t|^{p}/\left( p\tau_{0}^{p - 1} \right)`$ | $`sgn(t)\left( |t|/\tau_{0} \right)^{p - 1}`$ | $`p`$ |
| Log-cosh | $`\tau logcosh(t/\tau)`$ | $`\tanh(t/\tau)`$ | $`\tau`$ |
| Fair | $`|t| - \tau\log\left( 1 + |t|/\tau \right)`$ | $`t/\left( \tau + |t| \right)`$ | $`\tau`$ |
| Huber | $`\frac{t^{2}}{(2\tau)}`$，$`|t| \leq \tau`$；$`|t| - \frac{\tau}{2}\ \ `$，$`|t| > \tau`$ | $`\frac{t}{\tau}`$，$`|t| \leq \tau`$；$`sgn(t)`$，$`|t| > \tau`$ | $`\tau`$ |

Charbonnier 函数即问题一所用势函数。题设中的 $`\sqrt{t^{2} + \alpha}`$ 可由 $`\alpha = \tau^{2}`$ 对应到表 6-1 的形式，减去常数 $`\tau`$ 不改变极小点。Log-cosh、Fair 与 Huber 均按大灰度差处近似线性增长的形式书写。Fair 函数与题设给出的等价函数只相差正比例系数，该系数可通过重新校准 $`\lambda`$ 吸收。

Power 函数同时含有形状参数与整体尺度。为避免尺度变化与 $`\lambda`$ 共同影响比较，固定 $`\tau_{0} = 16/255`$，仅搜索指数 $`p`$。当 $`p \rightarrow 1^{+}`$ 时，$`\phi_{P}(t)`$ 趋近于 $`|t|`$；当 $`1 < p < 2`$ 时，其尾部增长快于线性函数，因而对较大灰度差施加的平滑作用相对更强。

![图 5](Figures/figure-05.png)

**图 6-2　五种势函数及影响函数曲线**

6.1.3 梯度、凸性与 Power 势平滑

令 $`B`$ 为候选变量对应的边—点关联矩阵，$`c`$ 为可靠像素对边差分的固定贡献，则相邻像素的灰度差可写为 $`Bz + c`$。式（6-3）的梯度为：

``` math
\begin{array}{r}
\nabla J_{k,\lambda,\mu}(z) = B^{T}\psi_{k}(Bz + c) + \lambda\frac{z - y_{\widehat{\Omega}}}{\sqrt{\left( z - y_{\widehat{\Omega}} \right)^{2} + \mu^{2}}}\#(6 - 5)
\end{array}
```

表 6-1所列函数均为偶凸函数，$`\rho_{\mu}`$ 亦为凸函数，故式（6-3）为约束凸优化问题。当 $`\lambda > 0`$ 时，光滑数据项使模型严格凸性；当 $`\lambda = 0`$ 时，模型仍保持凸性。因此，满足一阶最优性条件的解即为全局最优解。

对于 $`1 < p < 2`$ 的 Power 势，影响函数在零点连续，但梯度不满足 Lipschitz 连续。为使谱投影梯度法能够稳定使用，求解时采用：

``` math
\begin{array}{r}
\phi_{P,\eta}(t) = \frac{\left( t^{2} + \eta^{2} \right)^{p/2} - \eta^{p}}{p\tau_{0}^{p - 1}},\quad\quad\eta > 0\#(6 - 6)
\end{array}
```

并有：

``` math
\begin{array}{r}
0 \leq \phi_{P}(t) - \phi_{P,\eta}(t) \leq \frac{\eta^{p}}{p\tau_{0}^{p - 1}}\#(6 - 7)
\end{array}
```

因而可在最终误差估计中计入Power势函数的平滑误差。

### 6.2 模型求解

6.2.1 共用迭代框架

五种模型均具有相同的界约束与稀疏四邻域结构。投影方向、交替 BB 谱步长、步长截断及记忆长度为 10 的非单调 Armijo 线搜索均沿用问题一的谱投影梯度框架，本问只将目标函数和梯度替换为式（6-3）与式（6-5）。同一案例中的五种势函数共享受噪图像、候选掩膜、AMF 初值和边集，从而保证比较基于相同输入。

具体地，迭代过程先由当前点计算投影下降方向，再利用交替 BB 步长给出初始步长，并通过非单调线搜索确定可接受的更新长度<sup>\[10\]</sup>，在每轮迭代后计算 Frank–Wolfe 间隙。当达到停止准则时，将候选变量写回原图并记录恢复指标、迭代次数与优化时间。Power 势函数仅额外使用式（6-6）的平滑版本，其余步骤与四种光滑势函数相同。

#### 6.2.2 平滑延拓、停止准则与数值精度

为兼顾计算量和数值精度，数据项采用两级延拓：

``` math
\mu:2 \times 10^{- 3}\  \rightarrow \ 8 \times 10^{- 5}
```

Power 势函数采用：

``` math
\eta:10^{- 3}\  \rightarrow \ 10^{- 5}\  \rightarrow \ 10^{- 6}
```

每次更换平滑参数后，以上一阶段解作为下一阶段初值，并重新初始化谱步长历史。设 $`g = \nabla J(z)`$，约束上的 Frank–Wolfe 间隙为：

``` math
\begin{array}{r}
G_{FW}(z) = \sum_{g_{i} > 0}^{}g_{i}z_{i} + \sum_{g_{i} < 0}^{}\left( - g_{i} \right)\left( 1 - z_{i} \right)\#(6 - 8)
\end{array}
```

当满足下列条件时停止：

``` math
\begin{array}{r}
\frac{G_{FW}(z)}{m} \leq max\left\{ 10^{- 5},0.05\mu \right\}\#(6 - 9)
\end{array}
```

对于凸目标，$`J_{\mu}(z) - J_{\mu}^{\star} \leq G_{FW}(z)`$。结合数据项和 Power 势的平滑误差，可得未平滑模型的单位候选像素目标差上界：

``` math
\begin{array}{r}
\frac{J_{k,\lambda,0}(z) - J_{k,\lambda,0}^{\star}}{m} \leq \frac{G_{FW}(z)}{m} + \lambda\mu + \frac{\left| E_{\widehat{\Omega}} \right|}{m}\frac{\eta^{p}}{p\tau_{0}^{p - 1}}\#(6 - 10)
\end{array}
```

式（6-10）最后一项仅适用于 Power 势，其他四种势函数取 0。主测试的 800 次求解均达到停止准则，最大单位候选像素 Frank–Wolfe 间隙为 $`9.9998 \times 10^{- 6}`$；计入两类平滑误差后，最大目标差上界为 $`1.0492 \times 10^{- 5}`$。势函数梯度、差分算子伴随关系、椒盐噪声计数及平滑误差界等 11 项数值检验均通过，其中有限差分梯度的最大误差为 $`9.31 \times 10^{- 11}`$。

6.2.3 参数校准

为避免利用测试结果反复调整参数，沿用问题一的数据划分：House、Lake、Mandril-gray 与 Woman-darkhair 构成校准集，Cameraman、Jetplane、基准人像-gray-512、Livingroom、Peppers-gray、Pirate、Walkbridge 与 Woman-blonde 构成主测试集。校准集在两种噪声率下各重复 2 次；主测试集各重复 10 次。

参数网格为：

``` math
\tau \in \frac{1}{255}\{ 4,16,64\},\quad\quad p \in \{ 1.1,1.3,1.8\},\quad\quad\lambda \in \left\{ 0,\frac{1}{1280},\frac{1}{160},0.1 \right\}
```

仅保留在该势函数全部校准样本上均达到式（6-9）的组合。若若干组合平均 PSNR 与最高值相差不超过 0.01 dB，则依次比较最差图像 PSNR、参数是否位于网格内部、SSIM 和计算时间。结果如表 6-2 所示。

**表 6-2　五种势函数的参数**

| 噪声率 | 势函数 | $`\lambda`$ | $`\tau`$ | $`p`$ | 校准集 PSNR/dB | 校准集 SSIM |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 30% | Charb. | $`1/1280`$ | $`16/255`$ | — | 40.4643 | 0.9792 |
| 30% | Power | $`1/1280`$ | $`\tau_{0} = 16/255`$ | 1.8 | 40.4138 | 0.9794 |
| 30% | Log-c. | 0 | $`16/255`$ | — | 40.4378 | 0.9792 |
| 30% | Fair | 0 | $`16/255`$ | — | 40.5082 | 0.9792 |
| 30% | Huber | 0 | $`64/255`$ | — | 40.2658 | 0.9794 |
| 50% | Charb. | $`1/160`$ | $`16/255`$ | — | 36.4361 | 0.9537 |
| 50% | Power | $`1/160`$ | $`\tau_{0} = 16/255`$ | 1.8 | 36.4511 | 0.9547 |
| 50% | Log-c. | $`1/160`$ | $`16/255`$ | — | 36.4110 | 0.9537 |
| 50% | Fair | $`1/160`$ | $`16/255`$ | — | 36.4848 | 0.9538 |
| 50% | Huber | $`1/1280`$ | $`64/255`$ | — | 36.3397 | 0.9548 |

### 6.3 模型验证及分析

#### 6.3.1 试验设计与评价方法

主测试包含 8 幅图像、2 个噪声率、每组 10 次独立重复和 5 种势函数，共 800 次求解。每次求解中的五种势函数均使用完全相同的椒盐位置、盐椒赋值、候选掩膜、AMF 初值和边集。

恢复质量仍同第一问以 PSNR 和 SSIM 评价，并增加边缘保持率 ECR 与梯度幅值相似性偏差 GMSD<sup>\[12\] \[13\]</sup>。ECR 越大、GMSD 越小，表示边缘结构保持越好。统计时先在每幅图像内部平均 10 次重复结果，再以 8 幅图像作为配对区组，不将同一图像上的多次噪声重复视作独立图像样本。先进行图像区组内标签置换的 Friedman 总体检验，再以 Charbonnier 为预先确定的基准进行双侧精确 Wilcoxon 配对检验，并以 Holm 方法校正多重比较；两层 Bootstrap 区间用于描述平均差值的大小和稳定性<sup>\[14\] \[15\]</sup>。

补充试验中，Charbonnier 与 Fair 在 30% 噪声下的平均 PSNR 分别为 33.8874 dB、33.8852 dB，在 50% 噪声下分别为 30.7271 dB、30.7453 dB，五种势函数的相对趋势与主测试一致。末级 $`\mu`$ 由 $`8 \times 10^{- 5}`$ 继续减小到 $`1.6 \times 10^{- 5}`$ 后，PSNR 与 SSIM 在记录精度内均未变化；Power 势将末级 $`\eta`$ 由 $`10^{- 3}`$ 减小到 $`10^{- 6}`$ 时，逐例 PSNR 最大变化为 0.000814 dB，这说明主指标对当前的平滑参数已较为稳定。

6.3.2 五种势函数的总体恢复效果

表 6-3 汇总了主测试集的平均结果。

**表 6-3　五种势函数在主测试集上的平均结果**

| 噪声率 | 势函数 | PSNR/dB |  SSIM  |  ECR   |  GMSD  | 平均迭代次数 | 平均时间/s |
|:------:|:------:|:-------:|:------:|:------:|:------:|:------------:|:----------:|
|  30%   | Charb. | 35.8176 | 0.9662 | 0.8996 | 0.0213 |    36.58     |   7.2980   |
|  30%   | Power  | 35.6346 | 0.9656 | 0.8952 | 0.0214 |    26.32     |   7.3944   |
|  30%   | Log-c. | 35.8070 | 0.9662 | 0.8995 | 0.0214 |    46.27     |  10.5469   |
|  30%   |  Fair  | 35.8170 | 0.9662 | 0.8992 | 0.0213 |    32.64     |   6.0243   |
|  30%   | Huber  | 35.5135 | 0.9652 | 0.8935 | 0.0216 |    14.61     |   2.7149   |
|  50%   | Charb. | 32.4074 | 0.9310 | 0.8105 | 0.0369 |    41.33     |  13.6510   |
|  50%   | Power  | 32.3232 | 0.9304 | 0.8063 | 0.0372 |    34.96     |  14.5605   |
|  50%   | Log-c. | 32.3918 | 0.9310 | 0.8104 | 0.0369 |    45.60     |  16.7378   |
|  50%   |  Fair  | 32.4241 | 0.9310 | 0.8101 | 0.0368 |    38.16     |  11.7014   |
|  50%   | Huber  | 32.2290 | 0.9298 | 0.8046 | 0.0377 |    16.57     |   5.3107   |

Charbonnier 与 Fair 的恢复质量最为接近。30% 噪声下二者平均 PSNR 相差 0.0006 dB；50% 噪声下 Fair 高 0.0167 dB，二者的 SSIM、ECR 与 GMSD 也处于接近水平。与仅作检测型 AMF 替换相比，Charbonnier 在 30% 和 50% 噪声下的 PSNR 分别提高 3.7728 dB 和 4.0204 dB，说明在候选像素上继续利用邻域结构能够改善恢复效果。

![图 6](Figures/figure-06.png)

**图 6-3　五种势函数相对 Charbonnier 的 PSNR 配对差值**

Log-cosh 的 PSNR 与边缘指标接近 Charbonnier，但平均迭代次数较多，在两档噪声下均耗时最长。Power 在本次 $`p \leq 1.8`$ 的网格内未显示恢复质量优势。Huber 的分段影响函数计算简单，平均时间仅为 Charbonnier 的约 37% 至 39%，但 PSNR 分别低 0.3040 dB 和 0.1785 dB，边缘指标相对较弱。

![图 6-4 典型图像的五种势函数恢复效果](Figures/figure-07.png)

**图 6-4　典型图像的五势函数恢复效果**

#### 6.3.3 势函数差异的统计检验

30% 与 50% 噪声下的置换 Friedman 检验统计量分别为 17.20 与 17.50，对应 $`p = 5.00 \times 10^{- 4}`$ 与 $`p = 4.00 \times 10^{- 4}`$；Iman–Davenport 修正的 $`p`$ 值分别为 $`1.75 \times 10^{- 4}`$ 与 $`1.33 \times 10^{- 4}`$。因此，至少有一种势函数与其余方法存在系统差异。表 6-4 的平均 PSNR 差为比较方法的PSNR值减去 Charbonnier的PSNR值。

**表 6-4　相对 Charbonnier 的图像层配对比较（单位：dB）**

| 噪声率 | 比较方法 | 平均 PSNR 差 | 95% Bootstrap 区间 | Holm 校正 $`p`$ 值 | 结论 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 30% | Power | -0.1830 | \[-0.2734, -0.0832\] | 0.0469 | 显著较低 |
| 30% | Log-cosh | -0.0106 | \[-0.0182, -0.0042\] | 0.0313 | 显著较低，但差值小 |
| 30% | Fair | -0.0006 | \[-0.0122, 0.0111\] | 1.0000 | 无显著差异 |
| 30% | Huber | -0.3040 | \[-0.4319, -0.1633\] | 0.0469 | 显著较低 |
| 50% | Power | -0.0842 | \[-0.1449, -0.0202\] | 0.1094 | 校正后不显著 |
| 50% | Log-cosh | -0.0157 | \[-0.0263, -0.0073\] | 0.0313 | 显著较低，但差值很小 |
| 50% | Fair | 0.0167 | \[0.0025, 0.0320\] | 0.1484 | 校正后不显著 |
| 50% | Huber | -0.1785 | \[-0.2613, -0.0871\] | 0.0469 | 显著较低 |

50% 噪声下 Fair 在 6 幅图像上略高，Log-cosh 在各测试图像上均略低于 Charbonnier，故检验达到显著，但平均差仅为 0.011 至 0.016 dB，结合先导试验的数值误差尺度，0.02 dB 以内的差异不能被解释为明显的恢复优势。

#### 6.3.4 数据项与候选掩膜的影响

为区分势函数、数据项和噪声检测三者的作用，设置三组对照：保持检测掩膜不变并令 $`\lambda = 0`$，考察数据项影响；以实际发生灰度改变的位置 $`\Omega_{eff}`$ 替代检测掩膜，作为理想掩膜参考；再把全部噪声事件位置 $`\Omega_{event}`$ 作为变量，检验“被抽中但赋值后未改变”的端点像素的影响。定义：

``` math
\begin{array}{r}
\begin{matrix}
\Delta_{data} & = PSNR\left( \widehat{\Omega},\lambda^{*} \right) - PSNR\left( \widehat{\Omega},0 \right) \\
\Delta_{mask} & = PSNR\left( \Omega_{eff},\lambda^{*} \right) - PSNR\left( \widehat{\Omega},\lambda^{*} \right) \\
\Delta_{event} & = PSNR\left( \Omega_{event},\lambda^{*} \right) - PSNR\left( \Omega_{eff},\lambda^{*} \right)
\end{matrix}\#(6 - 11)
\end{array}
```

**表 6-5　数据项与候选掩膜的 PSNR 影响**

| 对照因素 | 30% 噪声 | 50% 噪声 | 说明 |
|:--:|:--:|:--:|:--:|
| $`\left| \Delta_{data} \right|`$ | 不超过 0.000456 dB | 不超过 0.000456 dB | 网格标定参数下数据项影响很弱 |
| $`\Delta_{mask}`$ | 0.438 至 0.474 dB | 0.288 至 0.305 dB | 使用真实有效掩膜后均有提高 |
| $`\Delta_{event}`$ | -0.040 至 -0.028 dB | -0.067 至 -0.049 dB | 纳入数值未改变的位置后略有下降 |

在本次网格标定参数下，去掉数据项几乎不改变 PSNR，这与 30% 噪声下多个模型取 $`\lambda = 0`$ 的校准结果一致。相比之下，真实有效掩膜可带来约 0.29 至 0.47 dB 的提高，表明候选位置的少量误检仍会影响恢复质量。事件掩膜包含赋值后数值未改变的位置，将其一并作为未知量反而会略降恢复效果。

### 6.4 模型评价与本问小结

本问在相同的噪声样本、候选掩膜和停止精度下比较五种势函数，并利用独立校准集确定各模型参数。结果表明，Charbonnier 与 Fair 的恢复质量接近；Fair 在 30% 和 50% 噪声下分别节省约 17.45% 和 14.28% 的优化时间。Log-cosh 的恢复质量亦接近 Charbonnier，但耗时较长；Huber 计算最快，却分别损失约 0.3040 dB 和 0.1785 dB 的平均 PSNR；Power 在本次 $`p \leq 1.8`$ 的范围内未显示优势。

综合恢复质量、参数位置以及与问题一模型的一致性，本文仍以Charbonnier势作为主要比较基准。Fair势与其恢复效果接近，并具有约14%～17%的时间优势，可作为计算资源受限时的替代选择。

## 七、问题三模型的建立与求解

![图 8](Figures/figure-08.png)

**图 7-1　问题三的求解流程图**

### 7.1 稀疏信号重构模型的建立

#### 7.1.1 信号与观测数据构造

设原信号为 $`x^{true} \in \mathbb{R}^{n}`$。按题意取$`n = 2^{12} = 4096,\ \  \parallel x^{true} \parallel_{0} = 160。`$从 $`\{ 1,2,\ldots,n\}`$ 中无放回抽取 160 个位置组成真实支撑集 $`T`$，各位置独立、等概率取 $`+ 1`$ 或 $`- 1`$，其余位置取零，即：

``` math
\begin{array}{r}
x_{i}^{true} = \left\{ \begin{matrix}
 + 1\text{ }\text{或}\text{ } - 1, & i \in T, \\
0, & i \notin T.
\end{matrix} \right.\ \#(7 - 1)
\end{array}
```

参照文献 <sup>\[1\]</sup>的稀疏重构试验设置，取观测数 $`m = 1024`$。生成 $`n \times m`$ 标准高斯矩阵 $`G`$，作薄 QR 分解 $`G = QR`$，令 $`A = Q^{T}`$，则 $`AA^{T} = I_{m}`$ 且 $`\parallel A \parallel_{2} = 1`$。为考察含噪观测下的恢复能力，在试验中取噪声标准差 $`\sigma = 0.01`$，得：

``` math
\begin{array}{r}
A = Q^{T} \in \mathbb{R}^{1024 \times 4096},\quad\quad b = Ax^{true} + \varepsilon,\quad\varepsilon \sim N\left( 0,\sigma^{2}I_{m} \right)\#(7 - 2)
\end{array}
```

每组试验先固定并保存 $`\left( A,b,x^{true} \right)`$，两种算法读取完全相同的数据。

#### 7.1.2 稀疏重构目标函数

结合原信号的稀疏性，建立 $`\mathcal{l}_{1}`$ 正则化最小二乘模型。得到目标函数：

``` math
\begin{array}{r}
\min_{x \in \mathbb{R}^{4096}}P(x) = \frac{1}{2} \parallel Ax - b \parallel_{2}^{2} + \lambda \parallel x \parallel_{1}\#(7 - 3)
\end{array}
```

目标函数中的第一项衡量重构结果与观测数据的偏差，第二项控制解的稀疏性。为使各随机实例采用统一的参数规则，取：

``` math
\begin{array}{r}
\lambda = 0.1\lambda_{\max}\ \ \ ,\quad\lambda_{\max} = \parallel A^{T}b \parallel_{\infty}\#(7 - 4)
\end{array}
```

由 $`x = 0`$ 的一阶最优条件可知，$`\lambda_{\max}\ `$是零向量开始成为最优解的临界值。因此取 $`\lambda = 0.1\lambda_{\max}`$，可以既保留稀疏正则作用，也能避免正则化过强。

上述模型为无约束凸优化模型，决策变量 $`x \in \mathbb{R}^{4096}`$。题设中的 160 个非零元用于生成待重构信号，不作为优化约束。

7.1.3 非光滑项的光滑化

为使共轭梯度法能够用于上述目标函数，采用文献 <sup>\[4\]</sup> 的平方根光滑函数：

``` math
\begin{array}{r}
\rho_{\mu}(t) = \sqrt{t^{2} + \mu^{2}} - \mu,\quad\quad\mu > 0\#(7 - 5)
\end{array}
```

得到光滑模型：

``` math
\begin{array}{r}
\min_{x}F_{\mu}(x) = \frac{1}{2} \parallel Ax - b \parallel_{2}^{2} + \lambda\sum_{i = 1}^{n}\rho_{\mu}\left( x_{i} \right)\#(7 - 6)
\end{array}
```

记 $`r = Ax - b`$，其梯度为：

``` math
\begin{array}{r}
\nabla F_{\mu}(x) = A^{T}r + \lambda\left( \frac{x_{i}}{\sqrt{x_{i}^{2} + \mu^{2}}} \right)_{i = 1}^{n}\#(7 - 7)
\end{array}
```

固定 $`\mu > 0`$ 时，$`F_{\mu}`$ 严格凸，极小点唯一，同时有：

``` math
\begin{array}{r}
0 \leq P(x) - F_{\mu}(x) \leq n\lambda\mu\#(7 - 8)
\end{array}
```

因此，逐步减小 $`\mu`$ 可使光滑模型逼近原 LASSO。

### 7.2 修正 PRP⁺ 算法设计与求解

7.2.1 搜索方向与步长

在固定 $`\mu`$ 的第 $`k`$ 次迭代中，记 $`g_{k} = \nabla F_{\mu}\left( x_{k} \right)`$，采用题目给出的 PRP⁺ 共轭参数：

``` math
\begin{array}{r}
\beta_{k}^{PRP +} = \max\left\{ 0,\frac{g_{k}^{T}\left( g_{k} - g_{k - 1} \right)}{\parallel g_{k - 1} \parallel_{2}^{2}} \right\}\#(7 - 9)
\end{array}
```

由于 $`\parallel A \parallel_{2} = 1`$，有 $`A^{T}A \leq I`$。据此采用光滑目标曲率上界构造对角缩放：

``` math
\begin{array}{r}
M_{k} = diag\left( \frac{1}{1 + \lambda\mu^{2}/\left( x_{k,i}^{2} + \mu^{2} \right)^{3/2}} \right)_{i = 1}^{n}\#(7 - 10)
\end{array}
```

这里的 $`M_{k}`$ 是利用谱上界得到的数值缩放。此处取 $`\beta_{0} = 0`$、$`d_{0} = - M_{0}g_{0}`$，当 $`k \geq 1`$ 时，令：

``` math
\begin{array}{r}
d_{k} = - M_{k}g_{k} + \beta_{k}^{PRP⁺\ }d_{k - 1},\quad\quad x_{k + 1} = x_{k} + \alpha_{k}d_{k}\#(7 - 11)
\end{array}
```

为检查候选方向具有下降性，令 $`\cos\theta_{k} = - g_{k}^{T}d_{k}/\left( \parallel g_{k} \parallel_{2} \parallel d_{k} \parallel_{2} \right)`$，并取 $`\eta_{d} = 10^{- 4}`$、$`\eta_{\theta} = 10^{- 3}`$。若 $`g_{k}^{T}d_{k} > - \eta_{d} \parallel g_{k} \parallel_{2}^{2}`$*、*$`\cos\theta_{k} < \eta_{\theta}`$ 或出现非有限数，则清除历史方向并改取 $`d_{k} = - M_{k}g_{k}`$；每 50 次迭代主动重启一次。由于 $`M_{k}`$ 为正定对角矩阵，重启方向满足 $`g_{k}^{T}d_{k} < 0`$。步长由强 Wolfe 条件确定：

``` math
\begin{array}{r}
\left\{ \begin{matrix}
F_{\mu}\left( x_{k} + \alpha_{k}d_{k} \right) \leq F_{\mu}\left( x_{k} \right) + c_{1}\alpha_{k}g_{k}^{T}d_{k} \\
\left| \nabla F_{\mu}\left( x_{k} + \alpha_{k}d_{k} \right)^{T}d_{k} \right| \leq c_{2}\left| g_{k}^{T}d_{k} \right|
\end{matrix} \right.\ \quad c_{1} = 10^{- 4},\ c_{2} = 0.1\#(7 - 12)
\end{array}
```

实际搜索以BB 步长 $`\alpha_{k}^{BB} = \Delta x_{k - 1}^{T}\Delta x_{k - 1}/\left( \Delta x_{k - 1}^{T}\Delta g_{k - 1} \right)`$ 为初值，其中 $`\Delta x_{k - 1} = x_{k} - x_{k - 1}`$、$`\Delta g_{k - 1} = g_{k} - g_{k - 1}`$；分母非正时沿用上一可接受步长。程序先按 2 倍扩张确定搜索区间，再通过 zoom 过程求得满足上述强 Wolfe 条件的步长。线搜索前预先计算 $`Ad_{k}`$，各试探点用 $`r(\alpha) = r_{k} + \alpha Ad_{k}`$ 更新残差，避免重复调用矩阵 $`A`$。

#### 7.2.2 平滑参数延拓与收敛判定

初始取 $`x = 0`$、$`\mu_{0} = \lambda`$。当 $`\parallel \nabla F_{\mu_{j}}(x) \parallel_{2} \leq \mu_{j}`$ 且原模型尚未达标时，进入下一平滑阶段。默认取 $`\mu_{j + 1} = 0.2\mu_{j}`$，若相邻两个阶段均满足内层停止条件、对偶间隙持续下降且线搜索未发生恢复，则按：

``` math
\begin{array}{r}
p_{j} = \frac{\log G_{j} - logG_{j - 1}}{\log\mu_{j} - log\mu_{j - 1}},\quad\quad\mu_{j + 1} = clip\left\lbrack \mu_{j}\left( \frac{\varepsilon_{abs}}{G_{j}} \right)^{1/p_{j}},0.05\mu_{j},0.5\mu_{j} \right\rbrack\#(7 - 13)
\end{array}
```

预测下一阶段参数，其中 $`G_{j}`$ 为绝对对偶间隙，$`\varepsilon_{abs} = 10^{- 6}max\{ 1,P(x)\}`$。预测用于经过先导试验验证的参数选择规则。

原 LASSO 的对偶问题为：

``` math
\begin{array}{r}
\max_{u}D(u) = - \frac{1}{2} \parallel u \parallel_{2}^{2} - b^{T}u,\quad\quad \parallel A^{T}u \parallel_{\infty} \leq \lambda\#(7 - 14)
\end{array}
```

对任意迭代点，令 $`r = Ax - b`$，并取：

``` math
\begin{array}{r}
s = max\left\{ 1,\frac{\parallel A^{T}r \parallel_{\infty}}{\lambda} \right\},\quad u = \frac{r}{s},\quad\quad G_{rel}(x) = \frac{P(x) - D(u)}{max\{ 1,P(x)\}}\#(7 - 15)
\end{array}
```

此时 $`u`$ 对偶可行，且 $`P(x) - D(u)`$ 是原问题目标差的上界。本文规定 $`G_{rel}(x) \leq 10^{- 6}`$ 时输出结果，可避免两种算法因停止条件不同而产生不公平比较。

为交叉检验原 LASSO 的一阶最优性，进一步定义 KKT 近端残差：

``` math
\begin{array}{r}
R_{KKT}(x) = \left. \parallel x - \mathcal{S}_{\lambda}\text{ }\left( x - A^{T}(Ax - b) \right) \right.\parallel_{2}\#(7 - 16)
\end{array}
```

其中，$`\mathcal{S}_{\lambda}`$ 为软阈值算子。由于 $`\parallel A \parallel_{2} = 1`$，上述残差可采用单位近端步长计算，且在最优点处有 $`R_{KKT}(x) = 0`$。本文仍以相对对偶间隙作为算法的达标条件，KKT 残差仅用于交叉核验所得解是否满足一阶最优性。

#### 7.2.3 算法流程与 GPSR 对照

综上，完整算法流程如图7-2所示。

<table>
<colgroup>
<col style="width: 43%" />
<col style="width: 56%" />
</colgroup>
<thead>
<tr>
<th style="text-align: center;"><p><img src="Figures/figure-09.png" alt="图 9" /></p>
<p><strong>(a)算法流程图</strong></p></th>
<th><table style="width:59%;">
<colgroup>
<col style="width: 2%" />
<col style="width: 3%" />
<col style="width: 52%" />
</colgroup>
<thead>
<tr>
<th colspan="3">Algorithm 3：对偶间隙控制的平滑 PRP⁺ 信号重构算法</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="3"><strong>Input：</strong> 观测矩阵<span class="math inline"> <em>A</em></span>、观测向量 <span class="math inline"><em>b</em></span>，精度阈值<span class="math inline"><em>ε</em> = 10<sup>−6</sup></span></td>
</tr>
<tr>
<td colspan="3"><strong>Output：</strong> 重构信号<span class="math inline"><em>x</em>,</span>相对对偶间隙及达标状态</td>
</tr>
<tr>
<td colspan="3">初始化<span class="math inline"> <em>λ</em> = 0.1∥<em>A</em><em>ᵀ</em><em>b</em>∥∞, <em>x</em> = 0, <em>μ</em> = <em>λ</em>;</span></td>
</tr>
<tr>
<td colspan="3">for 平滑阶段<span class="math inline"> <em>j</em> = 1, …, 12</span> do</td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>构造 <span class="math inline"><em>F</em><em>μ</em>(<em>x</em>);</span>若<span class="math inline"><em>F</em><em>μ</em>(<em>x</em>)&gt; <em>F</em><em>μ</em>(0),</span>则令<span class="math inline"><em>x</em> = 0;</span></p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>清空共轭方向及 BB 步长历史；</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>for 内层迭代 <span class="math inline"><em>k</em> = 0, …, 3999</span> do</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>计算梯度<span class="math inline"><em>g</em><em>ₖ</em> = ∇<em>F</em><em>μ</em>(<em>x</em>)</span> 及对角缩放矩阵<span class="math inline"><em>M</em><em>ₖ</em>;</span></p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>首步取<span class="math inline"><em>β</em><em>ₖ</em> = 0,</span>否则取 <span class="math inline">$\beta ₖ\  = \max\left\{ 0,\ gₖ\frac{ᵀ\left( gₖ - gₖ_{- 1} \right)}{\left\| gₖ_{- 1} \right\|_{2}^{2}} \right\};$</span></p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>构造方向 <span class="math inline"><em>d</em><em>ₖ</em> =  − <em>M</em><em>ₖ</em><em>g</em><em>ₖ</em> + <em>β</em><em>ₖ</em><em>d</em><em>ₖ</em><sub>−1</sub>;</span></p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>若方向检查不通过或需周期重启，则令<span class="math inline"><em>d</em><em>ₖ</em> =  − <em>M</em><em>ₖ</em><em>g</em></span>ₖ;</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>执行强Wolfe线搜索,成功则更新<span class="math inline"> <em>x</em> ,</span>否则标记阶段恢复;</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>构造可行对偶点<span class="math inline"><em>u</em></span>，计算<span class="math inline"><em>G</em><sub><em>r</em><em>e</em><em>l</em></sub></span> 及 KKT 残差；</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>if <span class="math inline"><em>G</em><sub><em>r</em><em>e</em><em>l</em></sub></span>≤<span class="math inline"><em>ε</em></span> then return <span class="math inline"><em>x</em> , <em>G</em><sub><em>r</em><em>e</em><em>l</em></sub></span>,达标；</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>if <span class="math inline">∥∇<em>F</em><em>μ</em>(<em>x</em>)∥₂ ≤ <em>μ</em> </span>或需阶段恢复 then break；</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td></td>
<td><blockquote>
<p>保存当前梯度、方向及BB步长所需历史；</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>end</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>若耗尽内层迭代预算且仍未达标,则return <span class="math inline"><em>x</em>, <em>G</em><sub><em>r</em><em>e</em><em>l</em></sub></span>,未达标;</p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>若相邻阶段可靠，则通过对偶间隙的幂次关系预测<span class="math inline"><em>μ</em><sub><em>n</em><em>e</em><em>w</em></sub>;</span></p>
</blockquote></td>
</tr>
<tr>
<td></td>
<td colspan="2"><blockquote>
<p>可靠时令 <span class="math inline"><em>μ</em> = <em>c</em><em>l</em><em>i</em><em>p</em>(<em>μ</em><sub><em>n</em><em>e</em><em>w</em></sub>, 0.05<em>μ</em>, 0.5<em>μ</em>),</span>否则令<span class="math inline"><em>μ</em> = 0.2<em>μ</em>;</span></p>
</blockquote></td>
</tr>
<tr>
<td colspan="3">end</td>
</tr>
<tr>
<td colspan="3">return <span class="math inline"><em>x</em>,</span>G_rel,未达标;</td>
</tr>
</tbody>
</table>
<p><strong>(b)算法伪代码图</strong></p></th>
</tr>
</thead>
<tbody>
</tbody>
</table>

**图7-2 算法流程图**

为评价修正 PRP⁺ 的重构精度与计算代价，选取文献<sup>\[1\]</sup>的GPSR-BB作为对照。GPSR-BB 将变量分裂为两个非负向量，并采用投影 BB 步长求解。两种算法使用相同的 $`(A,b,\lambda)`$，均从零向量出发、不作支撑集去偏，并以相同的原问题对偶间隙作为停止标准。修正 PRP⁺ 最多进行 12 个平滑阶段，每阶段至多迭代 4000 次；GPSR-BB 的最大迭代次数为 30000。

### 7.3 模型验证及结果分析

#### 7.3.1 评价指标

以相对误差衡量信号幅值的恢复效果，以 Top-160 命中率衡量主要非零位置的恢复情况。记 $`{\widehat{T}}_{160}`$为重构信号中绝对值最大的160个分量所对应的位置集合，则：

``` math
\begin{array}{r}
\begin{aligned}
RelErr & = \frac{\left. \parallel\widehat{x} - x^{true} \right.\parallel_{2}}{\left. \parallel x^{true} \right.\parallel_{2}} \\
{Hit}_{160} & = \frac{\left. \mid T \cap {\widehat{T}}_{160} \right.\mid}{160}\ \ \ \ \ \ \ \ \ \ \ {\widehat{T}}_{160} = {Top}_{160}\text{ }\left( \mid \widehat{x} \mid \right)
\end{aligned}\#(7 - 17)
\end{array}
```

为便于直观比较，将相对误差换算为信噪比：

``` math
\begin{array}{r}
SNR = - 20\log_{10}(RelErr)\#(7 - 18)
\end{array}
```

#### 7.3.2 平滑参数与单个实例检验

由图7-3可知，5 个先导实例中，阶段末对偶间隙与 $`\mu`$ 在双对数坐标下近似呈线性关系，相邻阶段幂次均值为 1.0069，范围为 $`\lbrack 0.9765,1.0406\rbrack`$。这说明在本组试验中，对偶间隙大体随 $`\mu`$ 同阶下降，前述预测公式可用于选择下一平滑参数，最终停止仍由原问题的相对对偶间隙判定。

![图 10](Figures/figure-10.png)

**图 7-3　先导实例中相对对偶间隙与平滑参数** $`\mathbf{\mu}`$ **的关系**

由图7-4可知，以种子 2000 为例修正 PRP⁺ 得到的 Top-160 位置及其符号均与原信号一致，相对对偶间隙为 $`9.11 \times 10^{- 7}`$。重构幅值普遍略小于 1，主要由 $`\mathcal{l}_{1}`$ 正则项的收缩作用造成。

![图 11](Figures/figure-11.png)

**图 7-4　种子 2000 实例的原信号与修正 PRP⁺ 重构结果**

#### 7.3.3 与GPSR的配对比较

30 组试验中，两种算法均达到 $`G_{rel} \leq 10^{- 6}`$。表 7-1 给出统一精度下的计算代价中位数。

**表 7-1　两种算法达到统一精度时的计算代价中位数**

|   方法    | 达标数 | $`G_{rel}`$ | 迭代数 | 阶段数 | 时间/s | 矩阵乘加次数 |
|:---------:|:------:|:-----------:|:------:|:------:|:------:|:------------:|
| 修正 PRP⁺ | 30/30  | 9.3231×10⁻⁷ | 171.0  |  8.0   | 0.8036 |  1.5016×10⁹  |
|  GPSR-BB  | 30/30  | 6.0649×10⁻⁷ |  32.0  |   \-   | 0.0413 |  2.7263×10⁸  |

GPSR-BB不需要外层平滑阶段，在本题的稠密随机矩阵上具有更低的时间和矩阵运算量。修正 PRP⁺ 的特点在于无需把变量拆分成两个非负向量，并能借助统一的对偶间隙核验最终精度。

表 7-2 给出两种算法的重构效果中位数。

**表 7-2　两种算法的重构效果中位数**

|   方法    |  RelErr  | SNR/dB  | Top-160 命中率 | 符号正确率 |
|:---------:|:--------:|:-------:|:--------------:|:----------:|
| 修正 PRP⁺ | 0.237134 | 12.5002 |     1.000      |   1.000    |
|  GPSR-BB  | 0.237133 | 12.5003 |     1.000      |   1.000    |

两种算法的误差在表中精度下几乎相同，说明二者均已求得原 LASSO 最优解附近的结果。Top-160 命中率和符号正确率均为 1，表明主要非零位置恢复正确；相对误差仍约为 0.237，则反映了正则化造成的幅值收缩。

![图 12](Figures/figure-12.png)

**图 7-5　30 组配对试验中两种算法的运行时间、矩阵乘加次数和终止对偶间隙**

#### 7.3.4 结果检验

30组试验中，有21组触发恢复机制，但经调整后均达到相对对偶间隙阈值。说明算法在小平滑参数阶段存在一定数值敏感性，但能够保证最终收敛。两种算法均构造出满足约束的对偶可行点，且相对对偶间隙均达到 $`G_{rel} \leq 10^{- 6}`$的停止标准。修正 PRP⁺ 与 GPSR-BB 最终解的 KKT 残差中位数分别为$`4.2178 \times 10^{- 6}`$和$`1.8090 \times 10^{- 7}`$，最大值分别为$`1.0290 \times 10^{- 5}`$和$`3.5053 \times 10^{- 7}`$，与对偶间隙给出的收敛结论一致，表明两种算法所得解均已接近原 LASSO 的一阶最优点。

两种算法的重构指标在表中精度下几乎相同，进一步说明统一停止标准下所得结果具有一致性。修正 PRP⁺ 在30个随机实例中均成功达标，表明其在本题参数设置下具有较稳定的数值表现。

上述检验不能替代更广范围的敏感性分析。本文只考察了 $`n = 4096`$、$`m = 1024`$、$`\sigma = 0.01`$ 和 $`\lambda = 0.1\lambda_{\max}`$ 的行正交稠密矩阵，因此运行时间和恢复误差结论仅适用于本题试验设置，不推广到其他观测率、噪声水平或结构化矩阵。

7.4 本问结论

本文针对长度为 4096、含 160 个随机 $`\pm 1`$ 非零信号分析并建立了无约束 LASSO 模型，接着采用平方根函数处理非光滑项。在题目给出的 PRP⁺ 方向基础上，引入曲率上界缩放、方向重启、强 Wolfe 线搜索和逐步减小平滑参数的求解过程，再以原模型对偶间隙统一修正 PRP⁺ 与 GPSR-BB 的停止精度，最终得出优质解。

30 组配对试验中，两种算法均达到 $`10^{- 6}`$ 的相对对偶间隙，并获得几乎相同的重构结果：Top-160 位置及其符号全部恢复正确，相对误差约为 0.237。GPSR-BB 在当前稠密矩阵上的计算代价更低，修正 PRP⁺ 则提供了不作变量分裂的求解方案。

## 八、模型评价与推广

### 8.1 模型优点

本文建模路径完整、三问递进自洽。全文以非光滑优化—光滑化—一阶求解为主线贯穿三问：问题一建立两阶段候选像素恢复模型，问题二在此框架下仅替换保边势函数，问题三将光滑化与延拓技术迁移到稀疏重构。模型间层层递进、互不孤立，代码与评价体系高度复用。

### 8.2 模型局限

检测误差无法由优化层完全补偿。恢复质量对 AMF 候选掩膜敏感，真实掩膜实验显示可带来约 0.29–0.47 dB 的改善；本文未将检测与恢复联合优化，检测误差只能隔离分析、不能根除。

### 8.3 模型推广

两阶段候选像素恢复框架可推广至其他定值脉冲噪声场景，如医学影像的斑点剔除、遥感影像的坏点修复，置信度加权与真实掩膜诊断可直接迁移到检测器不可靠的实际场景。

同时修正PRP⁺ 与对偶证书的融合可作为稀疏重构的通用模块，进一步嵌入深度学习 FISTA型加速、Bregman分裂或谱共轭梯度框架，从而服务于大规模压缩感知与信号反卷积问题。

## 参考文献

1.  Gradient projection for sparse reconstruction: application to compressed sensing and other inverse problems\[J\]. IEEE Journal of Selected Topics in Signal Processing, 2008, 1(4): 586-597.

2.  Salt-and-pepper noise removal by median-type noise detectors and detail-preserving regularization\[J\]. IEEE Transactions on Image Processing, 2005, 14(10): 1479-1485.

3.  Minimization of a detail-preserving regularization functional for impulse noise removal\[J\]. Journal of Mathematical Imaging and Vision, 2007, 29(1): 79-91. [DOI](https://doi.org/10.1007/s10851-007-0027-4)

4.  Smoothing strategy along with conjugate gradient algorithm for signal reconstruction\[J\]. Journal of Scientific Computing, 2021, 87(21): 1-18.

5.  Wolfe线搜索下一个新的共轭梯度法及其在信号处理中的应用\[J\]. 应用数学, 2025, 38(1): 104-113.

6.  一类带有重启步的混合截断谱共轭梯度法及其在图像恢复中的应用\[J\]. 系统科学与数学, 2025, 45(10): 3371-3384.

7.  一种新的求解含有l1范数优化问题的共轭梯度法\[J\]. 应用数学学报, 2024, 47(4): 643-655.

8.  A three-term conjugate gradient method with sufficient descent property for unconstrained optimization\[J\]. SIAM Journal on Optimization, 2011, 21(1): 212-230.

9.  Smoothing nonlinear conjugate gradient method for image restoration using nonsmooth nonconvex minimization\[J\]. SIAM Journal on Imaging Sciences, 2010, 3(4): 765-790.

10. Nonmonotone spectral projected gradient methods on convex sets\[J\]. SIAM Journal on Optimization, 2000, 10(4): 1196-1211.

11. Revisiting Frank-Wolfe: projection-free sparse convex optimization\[C\]//Proceedings of the 30th International Conference on Machine Learning (ICML). Atlanta, GA: PMLR, 2013: 427-435.

12. Image quality assessment: from error visibility to structural similarity\[J\]. IEEE Transactions on Image Processing, 2004, 13(4): 600-612.

13. Gradient magnitude similarity deviation: a highly efficient perceptual image quality index\[J\]. IEEE Transactions on Image Processing, 2014, 23(2): 684-695.

14. Statistical comparisons of classifiers over multiple data sets\[J\]. Journal of Machine Learning Research, 2006, 7: 1-30.

15. An introduction to the bootstrap\[M\]. New York: Chapman & Hall, 1993.

## 求解代码

各问的运行入口和输入说明见 [README](README.md)，求解代码位于 [Code](Code/)。
