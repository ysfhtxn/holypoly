# 本次 head-free 平台 QC 训练诊断

对象：`head-free-platform-qc-tcn-unfreeze1-20261119-224749`，测试使用第 4 轮
checkpoint 的已有预测。以下“误差”均为相对于构建标称弱训练目标的偏差，
不代表单条 read 真实长度误差，也不证明跨批次泛化。

结论：数据衔接与坐标没有发现明显工程错误；状态训练/长度解码的决策口径存在
明确不一致。60/80 nt 混淆同时伴随普通序列速度参照的组间差异，以及少量
低波动平台仍被回归为接近零的案例。仅统一清零规则不足以解决全部问题。

## 1. 范围和数据完整性

- 检查最终长度 manifest 35,000 条、配套序列 manifest 34,875 条、已有测试预测
  3,500 条及 builder 审计表、训练轮次摘要；未读取上游完整池或候选 JSONL。
- train / validation / test 为 28,000 / 3,500 / 3,500；七组各 5,000 条，
  每组测试 500 条。read ID 全局唯一，未发现同一 read 跨 split。
- 最终 manifest SHA256 与序列 manifest 的来源 SHA256 一致；逐 read split、
  POD5 路径匹配；有序列记录的 head 内片段均不与长度输入重叠。
- 已有测试预测恰好覆盖 test split。标签、方向及 chunk 坐标与 manifest 一致，
  全部 `prediction_status=ok`；未发现非有限原始回归值。
- 区间越界、超过 12,000 点上限、候选与 chunk 不一致、raw-edge 定义不一致、
  正例平台未被输入包含：均为 0 条。
- 缺少 head 序列的 125 条均来自 0 nt 组，符合该制作方法的既定规则。
- 全部为正向 polyA 构建（0 nt 的 poly_type 为 none）；本次无法评价反向 polyT。

上述只是元数据/数据链路一致性，不能独立证明 head 边界的生物学正确性。

## 2. 已确认的状态监督与解码不一致

生产实现的状态 loss 使用：

```text
shared_logits = (location_status_logits + length_status_logits) / 2
status_loss = CE(shared_logits, weak_status_target)
```

但 `decoded_length_nt` 依据 `length_status_logits` 单独的 argmax 清零，
`shared_status` 则依据平均 logits。只约束平均值并不保证每个分支独立可靠。

检查了实际 `PolyAuxiliaryLoss` 与 `PolyLengthHead.decode_lengths` 的 CPU synthetic
案例：向两个分支分别加入相反的 logits 偏移，平均 logits、总 loss 均不变，
单分支解码长度却可由 20 nt 变为 0。该测试通过。这验证了设计上的不一致；
不表示已经还原本次训练的全部内部 logits 或训练轨迹。

本次实际预测中：

- length-head 状态与 shared 状态有 **243/3500** 条不同。
- 正长度组中，length head 将 **372/3000（12.4%）**判为 zero_nt；
  shared 状态将 **144/3000（4.8%）**判为 zero_nt。
- 20 nt 组 length head 清零 **181/500** 条，其中 **173 条原始回归本来在 ±10 nt 内**。
  图例 `read01`：原始回归 17.20 nt，最终长度 0，shared 为 poly_present，尾部仍有
  低波动平台形态。它不是“原始回归就预测为零”的案例。

| 计算口径 | 全测试平均绝对偏差 | 相对弱目标 ±10 nt 比例 | 20 nt 组平均绝对偏差 | 20 nt 组 ±10 nt |
|---|---:|---:|---:|---:|
| 原始回归（原箱线图） | 13.60 nt | 57.17% | 3.66 nt | 95.2% |
| 已保存的 length-head 清零后输出 | 14.99 nt | 52.34% | 9.98 nt | 60.6% |
| 按已保存 shared 状态清零的描述性对照 | 13.75 nt | 57.09% | 4.02 nt | 93.4% |

最后一行是对已有输出的 counterfactual 计算，不是新模型、重新推理结果，
也没有替换原始产物。它说明统一决策口径可减少当前的额外清零损失，
但没有使原始回归本身更准确。0 nt 组的 shared 误判为 poly_present 为 32/500，
length-head 对应 17/500，也存在负例与正例的取舍，不能只挑正例改善来报告。

生产证据位置：`src/holypoly/training/losses.py` 中的平均状态 logits，
`src/holypoly/models/poly_heads.py` 的 `decode_lengths`，以及
`src/holypoly/training/evaluate.py` 的 raw/decoded/shared 字段导出。
当前 Git commit 与本次评估记录的 commit 相同，相关生产代码未修改。

## 3. 60/80 nt 混淆：时长相近，速度参照不同

以下取验证集各 500 条的中位数。正例审计记录的采样率均为 5,000 Hz。

| 已有证据 | 60 nt 构建 | 80 nt 构建 |
|---|---:|---:|
| 完整 head 外输入点数 | 1064 | 994 |
| 输入时长 | 212.8 ms | 198.8 ms |
| 外部 move 窗口速度参照 | 14.25 samples/nt | 10.50 samples/nt |
| 参考 head 内片段速度参照 | 18.25 samples/nt | 12.125 samples/nt |
| 每 read 输入点数 / head 速度，再取中位数 | 58.82 nt proxy | 81.70 nt proxy |
| QC 平台占完整输入比例 | 94.80% | 96.13% |

60 nt 组的输入甚至略长于 80 nt 组。普通序列参照显示其 samples/nt 更大，
这使“较长时间 = 较长 nt”的简单关系失效。两种速度参照数值并不相同，
也都不等于经过校准的 Poly 实际速度。

该方向在 train / validation / test 中一致。验证集按五个 POD5 文件分别检查时，
60 nt 外部速度中位数为 13.95–14.40，80 nt 为 10.50–10.80 samples/nt；
因此不是只由单个 POD5 文件产生的现象。仍不能排除构建相关序列组成、
速度估计方式、筛选偏差等因素。

随机取一条 80 nt 和一条 60 nt，80 组值更大（同值计半）的描述性比例为：

- 验证集原始输入点数：0.410；按外部速度归一的输入代理：0.782。
- 测试集原始输入点数：0.422；模型原始长度：0.460。

这些数值是组间排序描述，不是分类准确率。模型测试组内预测与输入点数的
Pearson 相关为 60 nt：0.681，80 nt：0.712，符合对时长较敏感的表现，
但相关性不能证明模型只依赖时长。当前完整 head 外输入没有显式逐 read
普通序列速度参照，模型可能尚未充分补偿速度差异。

## 4. 信号抽查：两类剩余问题

共 60 条，5 个 POD5，解码 1,010,126 个原始采样点，全部成功，无 NaN/Inf、
信号长度或采样率不匹配。原 POD5 的大小及 mtime 在读取前后均一致。
采样理由保存在 `metadata/signal_selection.tsv`：

- 验证集 60/80 各 10 条：按输入时长分位选取，包含极端时长。
- 测试集 60/80 各 10 条：各 5 条固定种子随机样本，加剩余样本中 5 条最大原始误差。
- 测试集 20 nt：10 条原始回归合理但被清零的样本，10 条原始回归合理且保留的样本。

错误案例为刻意抽样，不能以这些图的异常比例推算总体。未据此调阈值或更改标签。

**A. 原始回归也会漏掉平台形态。**

`read31`（80 nt 构建）输入 207.8 ms，已有 QC 平台覆盖 93.4%，仍显示低波动尾部，
但原始回归约为 1.41e-10 nt，两个状态口径均为 zero_nt。与之对照，`read37` 输入
212.6 ms、覆盖 99.2%，原始回归为 80.34 nt。此类问题不由最终清零单独造成。
全测试正长度组已有 **94/3000** 条原始回归 <5 nt，其中 60 nt 31 条、80 nt 23 条。
平台形态不证明其分子身份或真实 nt 长度，本检查也不把这些 read 重新标成真阳性。

**B. 平台 QC 通过不保证整段均被平台证据覆盖。**

`read21`（60 nt 构建）输入 628 ms、原始预测 156.99 nt，但选中平台只占输入
17.3%；`read23` 输入 371.8 ms、原始预测 150.94 nt，平台覆盖 33.6%。
图中平台后仍可能存在同电平信号及中间跳变，无法只凭该 QC 小区间确定完整 Poly 末端。
验证集 `read42`、`read51` 也有类似覆盖不足，说明并非仅测试错误筛选造成。

覆盖低于一半的描述性计数：

| split | 60 nt | 80 nt |
|---|---:|---:|
| train | 54/4000 | 38/4000 |
| validation | 11/500 | 6/500 |
| test | 7/500 | 3/500 |

多数输入仍有很高的 QC 平台覆盖，因此少量覆盖不足不能解释全部 60/80 混淆。
“低于一半”仅用于本次审计计数，没有成为新筛选阈值。本次保留用户指定的
head 外整段输入，没有自动裁剪为平台。

30,000 条正例中 28,883 条仅有单侧或 raw-edge 未知边界状态；35,000 条的
`poly_is_complete` 均未知。通过 QC 不能解释为已确认完整 Poly 或逐 read 真值。

## 5. 建议处理顺序

1. 优先统一状态监督与最终长度解码的口径，同时保留 raw 回归、状态和 decoded
   三类字段；先在验证集检查 0 nt 与短正例的取舍，再固定规则评价。
   本次只检查，没有修改生产实现。
2. 对 60/80 nt 做显式逐 read 速度参照的独立对照。保持原 split、标称弱标签和
   head 外整段定义，比较加入外部速度参照前后的验证结果；速度值不能由 nominal
   长度反推。优先复核现有估计的稳定性及其与 Poly 速度的差异。
3. 将覆盖不足、异常长输入、原始回归近零但有平台证据的 read 形成审阅队列。
   获得独立证据前保留“待判断”，不强行纠正标签，也不自动丢弃。
4. 模型比较需要共同且独立的测试集。本次没有创建新测试集，也没有重跑旧模型；
   已查看的测试错误案例不能再用来拟合阈值后宣称独立测试性能。
5. 第 4 轮验证平均绝对偏差为 13.03 nt，第 5 轮为 14.79 nt。继续使用既定最佳
   checkpoint；本结果不支持仅增加 epoch 就能解决上述问题。

## 6. 浏览、复现和验证

- [全部 60 条信号图入口](signals/index.html)，也可阅读 [60 页 PDF](signals/signal_review.pdf)。
- [状态/长度对照图](plots/status_length_comparison.png)。
- [验证集 60/80 证据分布](plots/validation_60_80_evidence.png)。
- `metadata/summary.json`：输入路径、SHA256、资源范围、完整性计数与分组统计。
- `metadata/read_audit.tsv`：全部 manifest 对齐审计行；`status_length_metrics.tsv`：三种口径。
- `metadata/evidence_details.json`：覆盖、组内相关性及逐文件速度摘要。
- `signals/measurements.tsv`：原始信号测量；`profiles.json`：用于显示的 min/max 包络，
  不保存 POD5 或完整原始信号数组。信号图明确标示显示分箱，统计使用未降采样信号。
- `logs/` 保留执行、测试与环境记录，包括最初 Bonito 环境缺少 matplotlib 的日志。
  最终采用 Bonito 环境读 POD5、父环境绘图，未新增依赖。

诊断脚本的 5 项轻量 synthetic 检查、3 项独立环境 CPU synthetic 检查通过；
局部 Ruff 静态/格式检查通过。实际 60 条 POD5 读取与 60 张图生成成功。
没有运行全项目回归或真实模型 forward/backward。

只新增本地诊断代码、文档和产物，并在 diagnostics 索引增加入口。
未修改生产算法、loss、模型、训练配置、manifest、checkpoint 或 Bonito 子模块。
读取了外部现有元数据和定点 POD5；没有外部写入，没有 BAM 扫描、模型权重加载、
GPU 使用或新训练。按用户明确要求，结果与中间文件写在被 Git 忽略的 diagnostics 内。
