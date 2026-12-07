---
title: Layer 3～7：共享压缩 KV 的稀疏注意力与 MoE
status: published
updated: 2026-12-07
---

# Layer 3～7：共享压缩 KV 的稀疏注意力与 MoE

## 1. Layer 3～7 总览

Layer 3～7 中的每一层从上一层接收：

$$
X_{\mathrm{in}}:[B,S,4,5120]\quad\text{(BF16)},
\qquad
p_{\mathrm{next}}:[B,S,4]\quad\text{(FP32)}.
$$

其中 $X_{\mathrm{in}}$ 是四路残差，$p_{\mathrm{next}}$ 是上一层 MoE 侧 mHC 生成的下一次汇聚系数。

每层向下一层输出：

$$
X_{\mathrm{out}}:[B,S,4,5120]\quad\text{(BF16)},
\qquad
\mathrm{ffn\_pre}:[B,S,4]\quad\text{(FP32)}.
$$

其中 $X_{\mathrm{out}}$ 是本层更新后的四路残差，`ffn_pre` 是本层 MoE 侧 mHC 生成的汇聚系数，作为下一层的 `pre_next`。Layer 3 的输入来自 Layer 2，Layer 7 的输出交给 Layer 8。

单层完整数据流为：

$$
\boxed{
(X_{\mathrm{in}},p_{\mathrm{next}})
\rightarrow \mathrm{Layer}\ l\ \mathrm{Block}
\rightarrow (X_{\mathrm{out}},\mathrm{ffn\_pre})
}
\qquad l=3,\ldots,7.
$$

![图 1：Layer 3～7 通用单层总览，图中 l 为 3～7 的层编号](assets/24_layer3_7_overview.png)

Layer 3～7 依次执行 Attention 和 MoE，两侧均通过 mHC 完成四路残差的汇聚与融合。相比 Layer 2，橙色 Sparse Attention 框内不再执行 Compressor 和 Indexer，而是复用 Layer 2 的 Global KV 与检索索引；Q、Local KV 和注意力计算仍由本层完成。各步骤的作用及其与前文的关系如下；各层使用独立参数。

| 步骤 | Layer 3～7 的行为 | 与前文的关系 |
|---|---|---|
| 1. mHC 混合系数生成 | 根据输入四路残差，生成 Attention 侧混合系数 | 与 Layer 2 相同 |
| 2. mHC 汇聚 | 使用 `pre_next`，将输入四路残差汇聚为单路特征 | 与 Layer 2 相同 |
| 3. RMSNorm | 对单路特征归一化，得到 Attention 输入 | 与 Layer 2 相同 |
| 4. Sparse Attention | 使用本层生成的 Q、Local KV，以及 Layer 2 提供的 Global KV 和检索索引，计算注意力并输出单路特征 | 本文重点展开 |
| 5. mHC 残差融合 | 使用 Attention 侧混合系数，将 Attention 输出与四路残差融合，得到更新后的四路残差 | 与 Layer 2 相同 |
| 6. mHC 混合系数生成 | 根据更新后的四路残差，生成 MoE 侧混合系数 | 与 Layer 2 相同 |
| 7. mHC 汇聚 | 使用 `attn_pre`，将更新后的四路残差汇聚为单路特征 | 与 Layer 2 相同 |
| 8. RMSNorm | 对单路特征归一化，得到 MoE 输入 | 与 Layer 2 相同 |
| 9. MoE FFN | 接收归一化后的输入，经专家路由与前馈计算，输出单路特征 | 与 Layer 2 相同 |
| 10. mHC 残差融合 | 使用 MoE 侧混合系数，将 MoE 输出与四路残差融合，得到本层输出四路残差 | 与 Layer 2 相同 |

## 2. 压缩稀疏 Attention 的复用路径

Layer 3～7 沿用 Layer 2 的压缩稀疏 Attention。本层独立生成 Q 与 Local KV，Global KV 和检索索引直接复用 Layer 2 的结果，再完成合并、注意力计算与输出投影。

![图 2：Layer 3～7 相对 Layer 2 的 Attention 路径，灰显不执行的压缩与检索分支](assets/23_layer3_7_attention_reuse.png)

图中沿用 [Layer 2 Attention 总图](04-layer2.md#压缩稀疏-attention) 的构图。灰色模块及灰色虚线仅作对照，不在本层执行；橙色 KV / 索引组织模块读取 Layer 2 的共享结果，保留本层合并和逻辑 Gather。

灰色 $Q_r$ 只表示送往 Indexer 的支路不再执行，本层 Q 的生成仍经过这一中间结果。

下文按数据流展开：

- **2.1 Q 与 Local KV 生成**：说明本层独立生成与 Local Cache 更新，算法沿用 Layer 2。
- **2.2 Local 与 Global KV 及索引合并**：说明共享输入的来源、本层合并与逻辑 Gather。
- **2.3 稀疏注意力计算与输出**：沿用 Layer 2 的计算过程，各层独立计算。
- **2.4 Attention 资源分析**：统计每层的参数、计算量、驻留空间与拼接访存。

### 2.1 Q 与 Local KV 生成

![图 3：复用 Layer 2 第 2.1 节的 Q 与 Local KV 生成示意](assets/19_layer2_q_local_kv.png)

Q 与 Local KV 的生成算法、张量 shape 和 RoPE 配置均与 [Layer 2 第 2.1 节](04-layer2.md#q-与-local-kv-生成的差异) 相同，各层使用独立参数并更新各自的 Local KV Cache。

### 2.2 Local 与 Global KV 及索引合并

![图 4：Layer 3～7 的 KV 与索引合并，灰色为 Layer 2 已完成的路径，橙色为共享输入](assets/25_layer2_shared_kv_indices.png)

相比 [Layer 2 第 2.4 节](04-layer2.md#local-与-global-kv-及索引合并)，本层不再执行 Global KV 更新，Indexer 也不再运行，而是直接读取 Layer 2 共享的 $KV_G$、$I_G$。图中灰色路径已由 Layer 2 完成，橙色为共享输入，绿色为本层仍执行的算子。

$KV_G$ 是 Layer 2 完成 RoPE、量化模拟和缓存更新后的完整有效 Global 历史；$I_G$ 是 Layer 2 的 Indexer 为本次 Query 生成的检索索引：

$$
KV_G:[B,S_G,512]\quad\text{(BF16)},
\qquad I_G:[B,S,k]\quad\text{(INT32)},
\qquad k=\min(512,S_G).
$$

其中 $S_G$ 为有效压缩历史长度。共享的是 Local / Global 合并前的结果；$I_G$ 已按位置排序并包含 Local 数据源长度偏移，无效槽为 $-1$，本层无需再次添加偏移。[官方共享实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/5254448103b6254fc646dacbca1cbbf20e9216c1/inference/model.py#L723-L779)

本层的 $KV_L$ 和 Local 索引仍由本层提供，再与共享结果完成合并和逻辑 Gather。合并顺序、索引读取算法及 $C_{\mathrm{win}}$、Mask 的输出 shape 均与 [Layer 2 第 2.4.2～2.4.3 节](04-layer2.md#数据源与访问索引合并)相同，不再重复推导。

### 2.3 稀疏注意力计算与输出

![图 5：复用 Layer 2 第 2.5 节的注意力计算示意；图中 128-token SWA mask 仅对应 Local 分支，Global 有效性由共享索引保证](assets/20_layer0_swa_mask_sink_softmax.png)

本步骤的计算算法、张量 shape 和候选长度上限均与 [Layer 2 第 2.5 节](04-layer2.md#稀疏注意力计算与输出)相同。各层使用本层的 Q 和合并后的候选 KV 独立计算注意力，并使用各自的输出投影参数生成输出。

### 2.4 Attention 资源分析

本节按 Layer 3～7 每层统计，从 $X:[B,S,5120]$ 到 $O:[B,S,5120]$ 的完整 Attention，包括 2.1—2.3，不含入口 mHC、5120 维 RMSNorm 和 MoE。统计口径沿用 [Layer 2 第 2.6 节](04-layer2.md#attention-资源分析)。

#### 2.4.1 参数量与权重驻留

| 部分 | 逻辑参数量 | 权重及 scale 字节数 |
|---|---:|---:|
| Q / Local KV 生成 | 51,119,872 | 51,171,584 |
| KV 与索引合并及 Gather | 0 | 0 |
| Attention Sink 与输出投影 | 75,497,536 | 109,093,120 |
| **每层合计** | **126,617,408** | **160,264,704** |

每层权重驻留约为 **152.840 MiB**。相比 Layer 2，省去 Compressor 和 Indexer 的 10,715,776 个参数、26,679,552 Byte 权重及 scale；其余权重仍由各层独立持有。

#### 2.4.2 前向计算量

加、减、乘各计一次；除法、exp、比较、rsqrt、量化和索引操作不并入主项。记 $\overline L$ 为每个 Query 实际参与 Attention 的平均有效 KV 数，最多为 640。每层计算量为：

$$
\boxed{C_{\mathrm{Attention}}=BS(253182466+131200\overline L).}
$$

当 $\overline L=640$ 时，每层每 token 为 **337,150,466** 次加 / 减 / 乘。共享索引省去了重新检索，但每层仍独立计算 Q 与候选 KV 的点积、Sink Softmax、加权汇聚及输出投影。

相对 Layer 2，在相同有效候选数、且已有压缩历史 $S_G>0$ 时，每层省去 Compressor、Indexer 和新增 Global KV RoPE 的计算：

$$
\boxed{\Delta C=21300224BS+136962BS_{\mathrm{comp}}+8223BS S_G.}
$$

其中 $S_{\mathrm{comp}}$ 为 Layer 2 本次新增压缩 KV 数，$S_G$ 为累计有效压缩历史长度。若 $S_G=0$，Layer 2 本身也跳过 Indexer，节省量为 $10484736BS$。此外，本层不再执行压缩组内 Softmax、Indexer 的 ReLU、Top-K 和排序。

以上为数学前向计数，不等同于内核实际指令数，未计入在线 Softmax 分块重标定等执行开销。

#### 2.4.3 Required Global Memory 理论下界

按最大 batch $B_{\max}$ 和最大原始 token 历史容量 $S_{\max}$ 预分配，每层独占的持久状态为：

| 对象 | Shape / dtype | 字节数 |
|---|---|---:|
| Local KV Cache | $[B_{\max},128,512]$ BF16 | $131072B_{\max}$ |
| RoPE 表 | $[S_{\max},32]$ Complex64 | $256S_{\max}$ |

BF16 输入 $X$ 和输出 $O$ 分别保留，边界空间合计为 $20480BS$ Byte。内部张量按理想融合处理，本层权重、独占状态与 Attention 输入输出的驻留下界为：

$$
\boxed{
M_{\mathrm{Attention,owned,min}}
=160264704+131072B_{\max}+256S_{\max}+20480BS
\quad\mathrm{Byte}.
}
$$

该式只统计本层新增驻留，执行时还需读取 Layer 2 已持有的共享输入：

| 共享输入 | 字节数 | 计数归属 |
|---|---:|---|
| Global KV Cache | $1024B_{\max}\lfloor S_{\max}/2\rfloor$ | Layer 2 的预分配缓存，只计一次 |
| 本次 Query 的 Global 索引 $I_G$ | $4BSk$ | Layer 2 发布的共享结果，$k=\min(512,S_G)$ |

若统计本层执行所依赖的全部上述数据，需将共享输入加到独占下界上；统计多层时，共享输入只计一份。Index Key Cache 和 Compressor 状态仍归 Layer 2，本层不直接访问。共享结果的引用和有效切片不再复制一份缓存。[官方缓存与共享实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/5254448103b6254fc646dacbca1cbbf20e9216c1/inference/model.py#L655-L779)

这里使用单路 Attention 的输入输出边界，不计整层四路残差；实际物化的临时张量另计。

#### 2.4.4 临时空间与拼接访存

本层不再生成 Indexer 全历史评分，但仍按 [Layer 2 第 2.6.4 节](04-layer2.md#临时空间与拼接访存)的方式拼接完整 KV 数据源和访问索引。记 $S_L$ 为 Local 数据源长度，$k_L\le128$ 为每个 Query 的 Local 候选槽数，两次拼接新增的输出空间为：

| 临时量 | 字节数 |
|---|---:|
| 拼接后的 KV 数据源 | $1024B(S_L+S_G)$ |
| 拼接后的访问索引 | $4BS(k_L+k)$ |

完整读取输入、写出结果各一次，对应逻辑读写量为：

$$
T_{\mathrm{Concat}}
=2048B(S_L+S_G)+8BS(k_L+k)
\quad\mathrm{Byte}.
$$

共享 Global KV 不会为五层各复制一份持久缓存，但参考实现会在五层分别执行拼接，读写量按五次累计。各层临时量的生命周期不同，不能将五份输出体积直接相加作为峰值显存。

$C_{\mathrm{win}}$ 由 Attention 内核按索引分块读取，不单独物化完整张量；上表也不代表全部临时空间峰值，投影、注意力内核与量化工作区需按实际执行另计。

## 3. 继承的 mHC、RMSNorm 与 MoE

这些模块沿用 Layer 2 的结构，Global KV 与索引共享不改变它们的执行过程，各层参数独立。

| 模块 | Layer 3～7 相对 Layer 2 | 已有推导 |
|---|---|---|
| Attention 侧 mHC 系数生成 | 相同结构，参数独立 | [Layer 0 第 2 节](02-layer0.md#mhc) |
| 第一次 `hc_pre` | 同样使用上一层 MoE 传来的动态 `pre_next` | [Layer 1 第 3 节](03-layer1.md#layer-1-第一次-hc_pre-的真正变化) |
| 两个入口 RMSNorm | 相同结构，参数独立 | [Layer 0 第 3 节](02-layer0.md#两个入口-rmsnorm) |
| Attention `hc_post` | 相同，将本层 Attention 输出融入四路残差 | [Layer 0 第 2 节](02-layer0.md#mhc) |
| MoE FFN | 相同结构，参数独立 | [Layer 0 第 5 节](02-layer0.md#moe-前馈计算) |
| MoE 侧 mHC 与输出 | 相同，本层 `attn_pre` 用于 MoE 汇聚，`ffn_pre` 传给下一层 | [Layer 0 第 2 节](02-layer0.md#mhc)、[Layer 1 第 3 节](03-layer1.md#layer-1-第一次-hc_pre-的真正变化) |

## 4. Layer 3～7 整层汇总

本章将第 2.4 节的完整 Attention 与 mHC、两个入口 RMSNorm、MoE 合并，统一核算整层参数、计算量和空间。以下默认按每层统计，五层合计另列；共享资源只计一份。

### 4.1 参数量与权重驻留

按单卡完整参数与参考实现的存储类型统计，逻辑参数不包含量化 scale，权重字节数包含 scale：

| 部分 | 逻辑参数量 | 权重及 scale 字节数 |
|---|---:|---:|
| Attention、MoE 两套 mHC | 983,094 | 3,932,376 |
| 两个入口 RMSNorm | 10,240 | 20,480 |
| 完整稀疏 Attention | 126,617,408 | 160,264,704 |
| MoE FFN | 13,626,901,248 | 7,258,804,992 |
| **每层合计** | **13,754,511,990** | **7,423,022,552** |
| **五层合计** | **68,772,559,950** | **37,115,112,760** |

每层权重驻留约为 **6.913 GiB**，各层参数独立，MoE 按完整专家池统计。相对 Layer 2 省去的 Compressor、Indexer 参数与权重见[第 2.4.1 节](#参数量与权重驻留)。

### 4.2 整层计算量

沿用第 2.4 节的数学加、减、乘计数口径：

| 部分 | 加 / 减 / 乘次数 |
|---|---:|
| 两套 mHC | $2489802BS$ |
| 两个入口 RMSNorm | $40962BS$ |
| 完整稀疏 Attention | $C_{\mathrm{Attention}}$，见[第 2.4.2 节](#前向计算量) |
| MoE FFN | $499425676BS$ |

每层合计为：

$$
\boxed{C_{\mathrm{layer}}=BS(755138906+131200\overline L).}
$$

其中 $\overline L$ 为每个 Query 实际参与 Attention 的平均有效 KV 数，最多为 640。同一次前向中五层使用相同的候选索引，五层计算量为上式乘 5；每层仍独立完成注意力和输出投影。

除法、exp、比较、rsqrt、量化和索引等操作不并入主项，该统计不等同于 GPU 内核实际指令数。

### 4.3 持久状态与整层边界空间

每层独占 Local KV Cache 和 RoPE 表，shape 与容量口径见[第 2.4.3 节](#required-global-memory-理论下界)。独占持久状态合计为：

$$
M_{\mathrm{persistent,owned}}
=131072B_{\max}+256S_{\max}.
$$

输入、输出各包含四路 BF16 残差与四个 FP32 汇聚系数，完整层边界空间为：

$$
M_{\mathrm{boundary}}
=2BS(4\times5120\times2+4\times4)
=81952BS.
$$

按完整边界输入输出分别保留、层内中间张量理想融合的口径，每层权重、独占状态与边界空间的下界为：

$$
\boxed{
\begin{aligned}
M_{\mathrm{layer,owned,min}}
={}&7423022552+81952BS\\
&+131072B_{\max}+256S_{\max}
\quad\mathrm{Byte}.
\end{aligned}
}
$$

该式不含 Layer 2 持有的共享 Global KV 与本次 Query 的检索索引，其体积和归属见第 2.4.3 节。执行依赖仍需保留这些共享输入，多层统计只计一份。Index Key Cache 和 Compressor 状态归 Layer 2，本层不直接读取。

Attention 的 $X$、$O$ 属于层内中间量，不再叠加第 2.4 节的单路 Attention 边界空间。五层的权重和独占持久状态可相加，层间输出与下一层输入则是同一组数据，不能将五份双向边界空间直接相加作为同时驻留量。

参考实现物化的拼接输出及其他工作区另计，临时空间与拼接读写量见[第 2.4.4 节](#临时空间与拼接访存)，不能将上述下界当作实际峰值显存。

### 4.4 一百万 token 历史的 Decode 示例

沿用 Layer 2 的容量设置，设本次处理后历史刚好达到一百万 token：

$$
B=B_{\max}=1,\qquad S=1,\qquad
S_{\max}=1000000,\qquad p_0=999999.
$$

Layer 2 发布的 Global 历史与索引、本层 Local 候选满足：

$$
S_G=500000,\qquad S_L=k_L=128,\qquad
k=512,\qquad\overline L=640.
$$

| 本层资源项 | 字节数 |
|---|---:|
| 整层权重及 scale | 7,423,022,552 |
| Local KV Cache | 131,072 |
| RoPE 表 | 256,000,000 |
| 整层边界输入输出 | 81,952 |
| **独占空间与边界合计** | **7,679,235,576，约 7.152 GiB** |

此外还需读取源层共享的 512,000,000 Byte Global KV Cache 和 2,048 Byte Global 索引；它们不计入本层独占合计，也不随五层重复分配。Layer 2 的 Index Key Cache、Compressor 状态计入源层，本层不直接读取。

代入整层计算量公式，本次每层加、减、乘主项为：

$$
C_{\mathrm{layer}}=839106906,
\qquad C_{\mathrm{five\ layers}}=4195534530.
$$

参考实现每层的两次拼接另分配 512,133,632 Byte，逻辑读写量为 1,024,267,264 Byte；五层累计读写 5,121,336,320 Byte。临时量按生命周期统计，不将五份拼接输出直接相加作为峰值。

一百万 token 是本例的容量设置；官方 `generate.py` 的交互模式将容量设为 65536。

### 4.5 输出与跨层状态

每层向下一层输出四路残差 $X_{\mathrm{out}}:[B,S,4,5120]$（BF16），并将 MoE 侧的 `ffn_pre:[B,S,4]`（FP32）作为下一层的 `pre_next`。Layer 3 的输入来自 Layer 2，Layer 7 的输出交给 Layer 8。

各层 Local KV Cache 用于各自后续 Decode，RoPE 表也由各层独立持有。Layer 3～7 读取 Layer 2 发布的 Global KV 和本次 Query 的检索索引，不将它们复制为各层持久缓存，也不作为上述残差与系数输出重复计数。

Global KV Cache 跨 Decode 步保存历史，检索索引则由源层按本次 Query 重新发布。共享运行时保存引用，后续源层发布新结果时更新引用，不改变已有缓存的模块归属。[官方共享实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/5254448103b6254fc646dacbca1cbbf20e9216c1/inference/model.py#L723-L779)
