# SPG-Filter: Spectral Prototype-Guided Patch Graph Filtering for Multivariate Time Series Forecasting

本仓库基于 TimeFilter 代码框架进行改进，核心目标不是简单拼接模块，而是解决 patch-based graph forecasting 中的一个明确问题：

> 现有 patch graph forecasting 方法通常直接在 noisy patch tokens 上学习图结构，容易产生 patch-level 伪相关边，并在图传播中放大这些错误依赖。

为此，我们提出 **SPG-Filter**，即 **Spectral Prototype-Guided Patch Graph Filtering**。模型同时从节点和边两侧减少 spurious dependencies：

- **PatchFilter**：在图学习前净化 patch token 节点表示。
- **Prototype PCM / PPCM**：用可学习频域原型约束 patch token 之间的边关系。
- **GraphFilter**：在更可靠的 patch compatibility graph 上进行消息传播。

当前代码中模型入口仍保留为 `TimeFilter`，以兼容原始工程结构；本文档中的 **SPG-Filter / PPCM-GNN** 指的是本仓库在 TimeFilter 基础上加入 PatchFilter 与 Prototype PCM 后的改进方法。

## 方法概览

SPG-Filter 的整体流程可以概括为：

```text
Raw multivariate time series
  -> Patch embedding
  -> PatchFilter node denoising
  -> Prototype PCM patch compatibility prior
  -> Prior-guided adaptive GraphFilter
  -> Forecasting head
```

### 1. Spectral-Temporal Patch Filtering

PatchFilter 在 patch token 进入图学习前进行节点去噪。它包含两个分支：

- **Frequency filter**：在频域中学习稀疏复数滤波器，抑制高频噪声和无效扰动。
- **Temporal filter**：在 patch 维度进行 circular convolution，建模局部 patch 间时序依赖。

可以在论文中表述为：

> We introduce a patch-level spectral-temporal filter to purify node representations before adaptive graph construction.

### 2. Prototype-based Patch Compatibility Clustering

Prototype PCM 是本仓库最重要的新增创新。它不是只做 pairwise PCM，而是引入 `K` 个可学习频域 prototype，让每个 patch token 获得 soft cluster assignment：

```text
q_i = softmax(-d(z_i, p_k) / tau)
P_ij = q_i q_j^T
```

其中 `z_i` 是 patch token 的频域表示，`p_k` 是第 `k` 个可学习频域原型，`P_ij` 表示 patch token `i` 和 `j` 的 prototype-induced compatibility。

这一点的包装重点是：这里做的是 **patch-token spectral clustering**，不是 channel-level clustering。它直接服务于后续 GNN 图传播。

可以在论文中表述为：

> Unlike channel-level clustering methods, PPCM clusters patch tokens in the spectral space and derives a prototype-induced compatibility graph.

### 3. Prior-Guided Adaptive Graph Filtering

SPG-Filter 并不是直接用 prototype graph 替换 learned adaptive graph，而是用 prototype-induced compatibility prior 去调制 TimeFilter 原有的 adaptive graph。

这样既保留了数据驱动图学习能力，又通过频域原型先验减少伪边传播。

可以在论文中表述为：

> The learned adaptive graph is regularized by prototype-induced compatibility, enabling robust message passing under noisy multivariate dependencies.

## 一句话贡献总结

> We propose SPG-Filter, a spectral prototype-guided patch graph forecasting framework that denoises patch tokens with spectral-temporal filtering and regularizes graph propagation with prototype-induced patch compatibility.

## 主要创新点

1. **Spectral-Temporal Patch Filtering for Node Denoising**

   在 patch token 进入图学习前，同时利用频域选择性滤波和 patch 间局部时序卷积进行节点去噪，提高后续图构建的可靠性。

2. **Prototype-based Patch Compatibility Clustering**

   引入可学习频域 prototype，对 patch tokens 进行 soft clustering，并由 cluster assignment 构造 prototype-induced compatibility graph。

3. **Prior-Guided Adaptive Graph Filtering**

   用 prototype compatibility prior 调制 learned adaptive graph，使图传播在 noisy multivariate dependencies 下更加稳健。

## 与已有工作的区别

- **Compared with TimeFilter**：TimeFilter 学习 patch graph，但缺少 prototype-level relation prior；SPG-Filter 加入频域原型聚类，显式约束 patch graph。
- **Compared with DUET**：DUET 更偏 channel/temporal clustering；SPG-Filter 做的是 patch-token spectral clustering，直接服务于 GNN 图传播。
- **Compared with FilterNet / FreTS**：这些方法更偏频域滤波预测；SPG-Filter 不只是做频域预测，而是利用频域 prototype 生成图结构先验。

## 代码结构

```text
workgnn/
├── models/TimeFilter.py              # 主模型入口，包含 PatchFilter / FrequencyFilter
├── layers/TimeFilter_layers.py       # GraphFilter、PCMGraphMask、Prototype PCM
├── scripts/                          # 训练脚本与参数搜索脚本
├── data/                             # 数据集目录
├── checkpoints/                      # 模型保存目录
├── results/                          # 预测结果输出目录
└── result_long_term_forecast.txt     # 实验指标汇总
```

## 环境配置

建议使用 Python 3.10，并安装依赖：

```bash
pip install -r requirements.txt
```

## 数据准备

将数据集放到 `./data` 目录下，结构如下：

```text
data/
├── electricity.csv
├── ETTh1.csv
├── ETTh2.csv
├── ETTm1.csv
├── ETTm2.csv
├── traffic.csv
├── weather.csv
├── solar_AL.txt
├── PEMS03.npz
├── PEMS04.npz
├── PEMS07.npz
└── PEMS08.npz
```

## 训练方式

进入仓库目录后运行脚本：

```bash
cd workgnn
bash ./scripts/ETTm1_test.sh
```

也可以运行其他数据集脚本，例如：

```bash
bash ./scripts/ETTh1test.sh
bash ./scripts/ETTm2_test.sh
bash ./scripts/Weather_test.sh
```

训练完成后：

- 模型权重保存在 `./checkpoints`。
- 预测结果保存在 `./results`。
- 指标汇总写入 `./result_long_term_forecast.txt`。

## 关键参数

虽然方法名建议写作 **SPG-Filter**，但当前命令行中模型名仍使用：

```bash
--model TimeFilter
```

核心开关如下：

| Argument | Description |
| :-- | :-- |
| `--use_patch_filters` | 是否启用 PatchFilter |
| `--use_frequency_filter` | 是否启用频域滤波分支 |
| `--use_temporal_filter` | 是否启用 patch temporal filter |
| `--num_freq_heads` | frequency filter head 数量 |
| `--filter_scale` | patch filter 参数初始化尺度 |
| `--sparsity_threshold` | 频域 soft-shrinkage 阈值 |
| `--use_pcm_graph` | 是否启用 PCM / PPCM graph mask |
| `--pcm_strength` | compatibility prior 对 adaptive graph 的调制强度 |
| `--pcm_patch_graph` | 控制 `same_patch` 或 `all_patches` 的 patch-token 边 |
| `--pcm_num_prototypes` | 可学习频域 prototype 数量；设为 `0` 表示关闭 Prototype PCM |
| `--pcm_prototype_tau` | prototype soft assignment temperature |
| `--pcm_prototype_mix` | prototype PCM 与 pairwise PCM 的混合比例；`1.0` 表示 prototype-only |

一个 PPCM 配置示例：

```bash
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id ETTm1_96_96 \
  --model TimeFilter \
  --data ETTm1 \
  --root_path ./data \
  --data_path ETTm1.csv \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --patch_len 8 \
  --d_model 256 \
  --d_ff 256 \
  --e_layers 2 \
  --n_heads 4 \
  --use_patch_filters 1 \
  --use_frequency_filter 0 \
  --use_temporal_filter 1 \
  --use_pcm_graph 1 \
  --pcm_strength 0.5 \
  --pcm_hard 0 \
  --pcm_patch_graph same_patch \
  --pcm_num_prototypes 8 \
  --pcm_prototype_tau 0.7 \
  --pcm_prototype_mix 1.0
```

## 消融实验建议

最关键的消融表可以按下面方式设计：

| Variant | PatchFilter | Pairwise PCM | Prototype PCM |
| :-- | :-- | :-- | :-- |
| Base TimeFilter | no | no | no |
| + PatchFilter | yes | no | no |
| + PCM | optional | yes | no |
| + PPCM | optional | no | yes |
| Full Model | yes | mix | yes |

最终主张建议写成：

> PatchFilter improves node quality, PPCM improves edge reliability, and their combination yields the best forecasting performance.

## 推荐方法名与论文标题

推荐方法名：

- **SPG-Filter**: Spectral Prototype-Guided Patch Graph Filtering
- **PPCM-GNN**: Prototype Patch Compatibility Graph Network
- **ProtoGFilter**: Prototype-Guided Graph Filtering for Time Series Forecasting

最推荐使用：

```text
SPG-Filter: Spectral Prototype-Guided Patch Graph Filtering for Multivariate Time Series Forecasting
```

如果更强调 clustering，也可以使用：

```text
PPCM-GNN: Prototype Patch Compatibility Graph Learning for Multivariate Time Series Forecasting
```

## Acknowledgement

本仓库基于 TimeFilter 工程代码进行改进，同时参考了 PatchTST、DUET、TimeSeriesCCM、Time-Series-Library、iTransformer、FilterNet 和 FreTS 等相关工作。
