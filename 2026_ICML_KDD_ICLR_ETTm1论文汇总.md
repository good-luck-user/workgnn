# 2026 年 ICML、KDD、ICLR 中使用 ETTm1/ETT 数据集的时间序列论文汇总

> 检索日期：2026-07-13  
> 收录口径：论文须属于 ICML 2026、KDD 2026 或 ICLR 2026，且已能确认录用/出版；实验部分须明确使用 ETTm1，或明确使用包含 ETTm1 的 ETT 系列基准。主会与 workshop 严格区分。  
> 说明：2026 年论文及索引仍在更新，本文是截至检索日、基于会议官网、OpenReview、ICLR proceedings 和 ACM proceedings 的可核验结果，不宣称绝对穷尽。

## 一、汇总结论

| 会议 | 确认符合条件 | 备注 |
|---|---:|---|
| ICLR 2026 | 6 篇 | 均能在论文原文中确认 ETTm1/ETT 实验，并能确认 ICLR 2026 主会发表状态 |
| ICML 2026 | 1 篇 | 会议官方资源中可确认主会收录，论文表格明确报告 ETTm1 |
| KDD 2026 | 1 篇 | 已进入 ACM KDD 2026 proceedings，论文明确报告 ETTm1 |

## 二、ICLR 2026

### 1. OLMA: One Loss for More Accurate Time Series Forecasting

- 方向：时间序列预测损失函数、频域学习。
- 核心思路：从预测误差下界和频率偏置出发，在变量维与时间维引入频域监督，作为可插拔损失改善不同预测模型。
- ETTm1 证据：论文的数据集与长序列预测实验包含 ETTh1、ETTh2、ETTm1、ETTm2；结果表明确报告 ETTm1 的 MSE/MAE。
- 收录状态：ICLR 2026 主会论文。
- 链接：[OpenReview PDF](https://openreview.net/pdf?id=Q2AsBcFhWT)

### 2. SRT: Super-Resolution for Time Series via Disentangled Rectified Flow

- 方向：时间序列超分辨率、生成式建模、Rectified Flow。
- 核心思路：面向规则采样和聚合采样后的低分辨率时间序列，利用解耦的 rectified flow 恢复细粒度序列。
- ETTm1 证据：论文明确列出九个公开数据集，包括 ETTm1、ETTm2、ETTh1、ETTh2，并说明 ETTm1/ETTm2 的降采样尺度和预处理方式。
- 收录状态：论文终稿标注“Published as a conference paper at ICLR 2026”。
- 链接：[ICLR 2026 论文 PDF](https://openreview.net/pdf/089ae30d05b907cd1fd830d0ca751e1e13e5a7fc.pdf)

### 3. PhaseFormer（相位感知的时间序列预测方法）

- 方向：长期时间序列预测、相位建模、tokenization。
- 核心思路：通过相位相关的 tokenization 与路由机制建模周期结构，并分析不同数据集上的相位表示。
- ETTm1 证据：完整实验覆盖 ETTh1、ETTh2、ETTm1、ETTm2、Weather、Traffic、Electricity，并在附录中给出 ETTm1 的预测结果和相位 token 可视化。
- 收录状态：论文终稿标注“Published as a conference paper at ICLR 2026”。
- 链接：[ICLR 2026 论文 PDF](https://openreview.net/pdf/7291cb6de3adadbc7192f81d3fc941250fe68db2.pdf)

### 4. Adapt Data to Model: Adaptive Transformation Optimization for Domain-shared Time Series Foundation Models

- 方向：时间序列基础模型、跨域适配、数据变换优化。
- 核心思路：不只调整模型参数，而是针对共享基础模型自适应优化输入数据的变换流程，以改善跨域迁移与预测。
- ETTm1 证据：论文数据集部分明确使用由 ETTh1、ETTh2、ETTm1、ETTm2 组成的 ETT 基准，并沿用标准预测数据划分协议。
- 收录状态：ICLR 2026 主会发表论文。
- 链接：[论文检索页](https://www.researchgate.net/publication/401469501_Adapt_Data_to_Model_Adaptive_Transformation_Optimization_for_Domain-shared_Time_Series_Foundation_Models)

### 5. PMDformer: Patch-Mean Decoupling Information Transformer for Long-term Forecasting

- 方向：长期时间序列预测、patch 表示、均值/波动解耦。
- 核心思路：将 patch 的均值信息与局部变化信息解耦建模，降低混合表示带来的干扰。
- ETTm1 证据：论文实验数据集明确包括 ECL、Traffic、Weather、Solar、ETTh1、ETTh2、ETTm1、ETTm2，并报告 ETTm1 的主结果和消融结果。
- 收录状态：论文标注为 ICLR 2026 conference paper。
- 链接：[论文检索页](https://www.researchgate.net/publication/408106920_PMDformer_Patch-Mean_Decoupling_Information_Transformer_for_Long-term_Forecasting)

### 6. Aurora: Towards Universal Generative Multimodal Time Series Forecasting

- 方向：多模态时间序列基础模型、生成式概率预测、零样本预测。
- 核心思路：联合时间序列、文本和内生图像信息，以模态引导注意力和原型引导流匹配进行概率预测。
- ETTm1 证据：论文的 unimodal forecasting 基准明确包含 ETTm1、ETTm2、ETTh1、ETTh2，并同时使用 Weather、Electricity、Traffic、Exchange 等数据集。
- 收录状态：ICLR 2026 主会论文；可由 ICLR 2026 论文介绍及公开终稿交叉核验。
- 链接：[arXiv](https://arxiv.org/abs/2509.22295) ｜ [代码](https://github.com/decisionintelligence/Aurora)

## 三、ICML 2026

### 1. Beyond Extrapolation: Knowledge Utilization Paradigm with Bidirectional Inspiration for Time Series Forecasting

- 简称/方法：KUP-BI。
- 方向：检索增强时间序列预测、历史知识利用。
- 核心思路：不只由历史输入向未来外推，还从训练集中检索相似历史片段及其后续演化，以比率式 continuation 建模和门控残差融合辅助预测。
- ETTm1 证据：长期多变量预测实验覆盖 ETTh1、ETTh2、ETTm1、ETTm2、ILI、Exchange；表 1、表 2 及消融表均明确给出 ETTm1 的 MSE/MAE，并在 DLinear、PatchTST、TimesNet、xPatch 等骨干上评估。
- 收录状态：ICML 2026 官方下载/论文资源列表中包含该论文，OpenReview 提供公开论文。
- 链接：[OpenReview PDF](https://openreview.net/pdf?id=XAyI76nJRt) ｜ [ICML 2026 官方资源列表](https://icml.cc/Downloads/2026)

## 四、KDD 2026

### 1. One Step Closer to Ground Truth: A Multi-Scale Residual-Aware Representation Learning Pipeline for Predicting Time Series Data

- 作者：Amrijit Biswas 等。
- 方向：长期时间序列预测、多尺度残差建模、两阶段预测。
- 核心思路：先由基础预测器建模主要序列，再对预测残差进行多尺度表示学习和校正，以缩小预测与真实值之间的差距。
- ETTm1 证据：论文完整长期预测实验包含 ETTh1、ETTh2、ETTm1、ETTm2、Electricity、Traffic、Weather、Exchange；主结果、不同基础模型对比、消融实验及多随机种子实验均报告 ETTm1。
- 收录状态：已标注为“32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '26)”论文；KDD 2026 ACM proceedings 已公开，其中 Volume 1/Volume 2 对应两个录用周期。
- 链接：[论文公开页](https://www.researchgate.net/publication/406873862_One_Step_Closer_to_Ground_Truth_A_Multi-Scale_Residual-Aware_Representation_Learning_Pipeline_for_Predicting_Time_Series_Data) ｜ [KDD 2026 Volume 1 proceedings](https://doi.org/10.1145/3770854) ｜ [KDD 2026 官网](https://kdd2026.kdd.org/)

## 五、检索中发现但未计入主会汇总的论文

### TabPFN-TSRA: Retrieval-Augmented TabPFN for Time-Series Forecasting

- 论文确实在 11 个预测基准上使用 ETTm1，并给出 ETTm1 的 MAE/MSE。
- 但可核验的录用页面显示它属于 **ICML 2026 2nd Workshop on Foundation Models for Structured Data**，不是 ICML 2026 主会论文，因此不计入上面的 ICML 主会数量。
- 链接：[Workshop 录用列表](https://icml-structured-fm-workshop.github.io/accepted-papers/) ｜ [OpenReview PDF](https://openreview.net/pdf?id=pGK4RbJTC9)

### FreqLens: Interpretable Frequency Attribution for Time Series Forecasting

- 搜索结果能够看到 ETTm1 实验，但公开 PDF 的会议日期和地点与 KDD 2026 官网公布的“2026-08-09 至 08-13，韩国济州”不一致。
- 在未能从 KDD 2026 官方 proceedings 核实其条目之前，不将其视为已确认的 KDD 2026 论文。

### 仅标注“Under review as a conference paper at ICLR 2026”的稿件

- 检索到若干包含 ETTm1 的匿名投稿版本，但旧版 PDF 仍显示 under review。
- 除非能从 ICLR 官方论文页、OpenReview 最终状态或终稿的“Published as...”标记确认录用，否则不纳入本文主表，避免把投稿误写成录用论文。

## 六、对复现实验和相关工作调研的参考价值

- 若关注传统长期预测协议和 ETTm1 的 MSE/MAE 横向对比，优先阅读 **OLMA、PhaseFormer、PMDformer、KUP-BI**。
- 若关注生成式预测或基础模型，优先阅读 **Aurora、Adapt Data to Model**。
- 若关注非标准时间序列任务，可阅读 **SRT**；它使用 ETTm1，但任务是时间序列超分辨率，而非标准的 96/192/336/720 长期预测。
- 若关注检索增强预测，可对照 **KUP-BI** 与 workshop 论文 **TabPFN-TSRA**，但引用时应准确区分主会和 workshop。
- KDD 论文的实验数值明显采用了不同于常见 LTSF 表格的处理/汇报方式，横向引用数值前应先核对其归一化、目标变量选择和数据预处理，不能只按表面 MSE 直接比较。

## 七、主要核验来源

- [ICLR 2026 官方论文列表](https://iclr.cc/virtual/current/papers.html)
- [ICLR 2026 review process 官方回顾](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the-iclr-2026-review-process/)
- [ICML 2026 官网](https://icml.cc/Conferences/2026/)
- [ICML 2026 官方下载/论文资源](https://icml.cc/Downloads/2026)
- [KDD 2026 Research Track CFP 与时间表](https://kdd2026.kdd.org/research-track-call-for-papers/)
- [KDD 2026 ACM proceedings Volume 1](https://doi.org/10.1145/3770854)

