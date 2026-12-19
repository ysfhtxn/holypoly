# 门控和长度诊断口径

## 输入和队列

本诊断使用既有前向 poly(A) 构建的验证集，长度标签来源为 `construct_nominal_weak_supervision`。0 nt 是弱负标签。构建标称不提供单条 read 的真实长度，V5-A 的平台区间也只是诊断证据。所有比较使用未经状态清零的原始回归。旧 Epoch 15 训练步数和学习率调度不同，仅作历史参照。

先校验 `validation_join.tsv` 与既有 `analysis.json` 的 SHA256、V5-A 质量与审计来源、有效 ID、顺序、坐标、标称与局部计时，锁定两组共同的有效验证队列。模型检查包括同源归档、初始化摘要、训练配置、模型版本与 stride、checkpoint 轮次、严格加载全部参数和退出偏置为零。原始样本坐标从 0 开始，左闭右开。每帧从 `chunk_start_sample + t × stride` 开始，最后一帧的展示范围截到实际终点。只对有效帧积分，保留最后一帧的完整贡献。

## 定向图册

默认阈值 h = 10 nt，可通过 `--threshold-nt` 指定。各类候选用原训练预测独立标记，同一读段可能进入多个候选集合。图册按下表顺序去重。每次轮流从各标称组的固定种子洗牌序列中取样，直至达到配额或相应集合用尽。

| 集合 | 选取规则 | 页数上限 |
|---|---|---:|
| zero_conflict | 标称 0，A3 共享状态为 zero_nt 且原始长度 > h | 30 |
| zero_improved | 标称 0，C2 > h 且 C3 ≤ h | 30 |
| positive_drop | 标称正长度，C2 > h 且 C3 ≤ h | 60 |
| positive_control | 标称正长度，C2 与 C3 都 > h，且各自距标称 ≤ h | 60 |
| long_under | 标称为 80、100、150 nt，C3 低于标称超过 h | 30 |

先为每个 positive_drop 匹配尚未使用、同标称、同 POD5 来源且局部速度对数距离最近的 positive_control。没有匹配时保留空配对，剩余对照名额从未使用的候选中补充。`paired_id` 和页码在 `pages.tsv`。小样本只回放图册内的选定读段，用于核对计算和观察个例。完整模式回放整个有效验证集，仍只为上述选定读段绘图。按异常筛选的各类读段不能用于推断总体比例。

## 五项分析

1. 每条读段保存 float32 的有效 gate 和 rate，用 int64 offsets 分隔。先按读段统计均值、gate 标准差及分段帧比例，再在每个标称组内按读段等权汇总。默认 `--edge 0.01`。gate 低端 ≤ 0.01、高端 ≥ 0.99，其余为中间区域。rate 归一化为 `(rate / alpha - 1) / beta`，统计 ≤ −0.99 和 ≥ 0.99 的占比。
2. 令 `k = stride / clamp(s_local)`，速度单位为 samples/nt。用各 checkpoint 的 alpha 计算 `D = k × alpha × T`、`G = k × alpha × sum(gate − 1)`、`R = k × sum(gate × (rate − alpha))`。交互项分配给 R。三项相加须重建本次预测，容差为绝对 0.001 nt 加相对 1e−5。独立 GPU 回放与训练时存档的逐条差异另行记录，容差 0.01 nt，要求共享状态、原始长度是否 ≤ h、是否在标称 ±h 内及偏差方向的超限类别完全一致。保留 `saved_nt`、`predicted_nt`、`prediction_delta_nt` 和 `replay_error_nt`。
3. 比较同一 read 的校准电流、候选平台证据、逐帧 gate、rate 和累积 nt。报告 C3 减 C2 的逐条变化。没有匹配平台证据时不绘制阴影。
4. 状态按 location 和 length 两个分支 logits 的算术平均取最大类，融合概率取平均 logits 的 softmax。表格按标称、共享状态及原始长度是否 ≤ h 交叉统计，failure 独立计数。E15 复用其逐帧输出和共享状态，不补造其缺失的分支 logits、概率和分支一致性。未出现的交叉格计数为零。
5. 在相同标称长度内按 tier、计时可靠性、跨 head 平台、内部中断、多平台、move 异常、右端未知和边界不确定分组。缺失标记为 unknown，保留各组分母。`under_threshold` 指相对标称低估 > h，`low_length` 指原始预测 ≤ h。按特征分组是描述性分析，不能据此决定因果关系。
