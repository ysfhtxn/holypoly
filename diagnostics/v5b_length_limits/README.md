# V5-B 长度上限与外推诊断

[2026-12-23 阶段性发现与图表](findings_20261223/README.md) 汇总了 150 nt 候选的长度分解、
P0 和 P1 的配对干预、固定 Rate 的理论上限，以及 0 nt 组的回归与状态差异。

独立入口沿用完成的 `v5b_length_followup` 和上游 `v5b_length_mechanism`。
P0、P1、P4 使用冻结的 `lr3e-4_e6_2048`。P2、P3 从 Bonito v5 原始权重开始，
重新初始化辅助头。保留历史数据、训练入口、模型和测试集。

## 运行

在仓库根目录执行。先配置目标机的 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`
和 `HOLYPOLY_POD5_ROOT`。默认使用 `configs/default.yaml`，也可以指定
`--config configs/local.yaml`。环境变量优先。Git 只同步代码，目标机需要已有
完整诊断归档、C 组初始训练和续训摘要、V5-A 审计、原始配套 manifest、Bonito
以及可读的 POD5。仅使用可信的归档和权重。

```bash
export GPU_ID=1
diag=diagnostics/v5b_length_limits/run.sh
source_run=followup-20261222T142441Z
name="limits-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" all --source "$source_run" --name "$name" --dry-run &&
bash "$diag" all --source "$source_run" --name "$name-smoke" --smoke-steps 2 --run &&
bash "$diag" all --source "$source_run" --name "$name" --run
```

- 默认只读预检。检查已归档的验证结果、哈希、干预样本选择和训练输入路径。
  不打开原始信号、训练 manifest、权重或 GPU。实际运行会另外校验输入文件内容。
- 短流程在每个干预组取 1 条，四组各训练 2 步，验证 14 条长度和 7 条参考序列。
  仍核对全套训练元数据和原模型摘要。仅请求用到的信号，检查数据读取、训练、
  最终 checkpoint 和指标写出。短流程保存独立输出，不进入后续正式训练。
- P0、P1 遇到短批时，先记录原批次的 `short_diagnostic` 回放偏差，再循环复用
  同批输入，在内存中补齐归档的 16 条批大小。所有干预及其对照均使用相同批大小。
  补位项不进入结果或统计。只有 `probe` 行用于验收，长度绝对差须在 0.01 nt 以内，
  每个有效帧的 Gate 和 Rate 绝对差均须在 0.001 以内。若仍有超限，程序在干预和
  训练前停止。查看 `baseline/batch_0000.tsv`，其中记录每条 read 的最大偏差、
  出现位置（从 0 开始）和超限帧数。
- `all` 无外部输入时只执行 P0 至 P3，完成记录中保留 `pending=["p4"]`。
  `probes` 只执行 P0、P1，`train` 只执行 P2、P3。也可传单项 `p0` 至 `p4`。
  单独执行 P2 或 P3 各自训练一份基线，合并执行可共享基线。
- 外部输出在 `$HOLYPOLY_WORK_ROOT/results/v5b_length_limits/<name>/`。
  每次实际运行需使用新名字。查看 `plan.json`、`complete.json` 的阶段和
  `smoke` 标记，失败时查看 `failure.json`。当前不支持中断续训。

### 计算预算

P0、P1 共用 192 条验证 read，约 12 MiB 解压信号和 644 MiB 模型文件。
P2、P3 读取约 180 MiB 元数据和模型文件，按所选 ID 合并请求原始信号，
最多 55,990 条训练和 6,996 条验证 read，约 3.5 GiB float32 信号。
磁盘实际读取量受 POD5 分块和缓存影响。四个训练组各保存一个约 344 MiB 的
最终 checkpoint，保留外部信号缓存。建议准备 16 GiB 主机内存和 12 GiB
外部磁盘空间，包含短流程和库缓存。单张 RTX 3080 历史 C 训练每 3,500 步
约 50 至 52 分钟。预计完整流程约 15 至 24 小时，短流程约 5 至 20 分钟。
实际以本机读盘、GPU 型号和训练进度为准。

## 各项对照和读表方式

### P0 饱和来源

基于原来 6 个分组的相同 read、48 帧供体和插入位置，额外插入 48、96、192 帧。
保持 s_local 不变。查看 `p0/summary.tsv`。

| level | 操作 | 解释 |
|---|---|---|
| integral | 直接复制已输出 Gate 和 Rate 帧对 | 纯积分对照，旧帧不受影响 |
| tcn | 复制相同位置的 encoder 特征，仅重算长度头 | 检查 TCN 的局部影响 |
| signal | 复制对应归一化信号，重算 encoder 和长度头 | 测量完整网络响应 |

`response` 是软 Gate 总和增量除以插入帧数。`prefix_change` 和
`suffix_change` 分别量化原始前后段的变化。`far_prefix` 和 `far_suffix`
去掉切口两边各 30 帧的 TCN 感受野半径。`distance.tsv` 按原帧到右端的距离
分箱，每条 read 在箱内取平均后再按 read 平均。前段距右端增加，后段保持不变。
该对照可定位响应出现在哪层，左右上下文仍可能混杂。训练上限的影响结合 P3 判断。

### P1 插入位置与延长方式

在最长匹配区间的左侧、中间和右侧分别插入同一个供体。比较顺序重复、反向重复、
线性拉伸。拉伸只用 96、192 帧，48 帧的拉伸与原片段相同。每条 read 有 24 项
干预。查看 `p1/summary.tsv` 和 `p1/reads.tsv`。P0、P1 仅在内存中修改副本，
不为合成信号赋予真实长度，不据此评价准确率。

### P2 Rate 消融与 P3 长度外推

| 模型 | 训练标称长度 | Rate |
|---|---|---|
| original | 0 至 150 nt 全七组 | 学习 α 和逐帧修正，β 为 0.25 |
| fixed | 全七组 | β 为 0，固定 α 为原始初值 0.83 |
| global | 全七组 | β 为 0，仅学习全局乘数 α |
| holdout100 | 0、20、40、60、80、100 nt | 与 original 相同 |

统一使用 C 采样、种子和初始参数，保留最后一层 Transformer 与 Poly heads 可训练，
CRF 参数冻结。沿用长度 Huber、共享状态 CE 和原生参考头 CTC-CRF，权重为
1、1、0.1。前 5 轮每轮 3,500 步，头学习率 1e-3，第 6 轮仅 2,048 步，
头学习率 3e-4，encoder 学习率始终为 1e-5。每组固定终点验证一次。
不使用验证结果选择轮次或调整参数。新基线可能因硬件和训练实现细节与历史模型有差异。

P3 在采样前对长度和参考序列两个训练池按原 split 和 read ID 过滤，采样后复核，
始终保留 150 nt 验证组。为匹配步数，较短的训练池有额外重复抽取。每组的
`training/<arm>/schedule.json` 保存计数、顺序摘要，`final.pt` 保存权重、
优化器和实际进度。P3 对训练长度构成的影响只能在该固定预算下解释。

- `p2/comparison.tsv` 和 `p3/comparison.tsv` 给出整体、标称长度、文件、质量层和
  速度分组。比较未取整回归值，保留原共享状态。failure 计入容差分母并计未命中，
  绝对差只对非失败 read 计算，配对差只比较两组均未失败的 read。0 nt 单独计数。
  `gained` 和 `lost` 为相对新基线的 ±10 nt 命中增减条数。
  这些指标与构建标称弱标签比较，不代表独立逐 read 真值准确率。
- `p3/slopes.tsv` 对 100、150 nt 组在候选 120–600 帧范围比较 220、350 帧
  两侧斜率。另在 160 至 450 帧每 10 帧一个候选点拟合连续折线，两侧各至少
  30 条，取残差平方均值最小的点。结合斜率和 `training/<arm>/gate_curve.tsv`
  判断有无平台。即使没有明显平台也可能拟合出折点。

### P4 独立长构建验证

准备真实独立的 >150 nt 正向 poly(A) 构建。使用匹配模型的 v4 head-poly manifest，
单独提供 `split=validation` 的样本。要求 `s_local` 有效，head 边界到 raw 末端
完整放入 12,000 sample 输入。保持 v4 的构建标称弱标签。指定真实的
`LONG_MANIFEST` 和 `LONG_POD5_ROOT`，按输入规模预估磁盘和时间后执行。

```bash
p4_name="external-$(date -u +%Y%m%dT%H%M%SZ)"
bash "$diag" p4 --source "$source_run" --name "$p4_name" \
  --external-manifest "$LONG_MANIFEST" --external-pod5-root "$LONG_POD5_ROOT" --dry-run &&
bash "$diag" p4 --source "$source_run" --name "$p4_name" \
  --external-manifest "$LONG_MANIFEST" --external-pod5-root "$LONG_POD5_ROOT" --run
```

实际执行先核对原 V5-A 审计表全部 ID，拒绝重叠、重复和不兼容的外部记录。
若有独立验证的逐 read 长度，可给两条命令都加 `--verified-labels "$LONG_LABELS"`。
此 TSV 必须一对一覆盖外部 manifest，列为 `read_id`、`verified_length_nt`、
`label_source`、`evidence_source`。来源声明使用
`independently_verified_read_length`，证据字段写实际独立测量来源。
提供后长度差使用独立标签，另按实际是否超过 150 nt 分层。状态对照仍用原标称状态。
脚本校验声明和关联关系，证据可靠性需要实验支持。仅有 basecaller 长度、人工延长
信号或未知来源时不可作为独立标签。检查 `p4/inputs.json` 和 `p4/comparison.tsv`。

