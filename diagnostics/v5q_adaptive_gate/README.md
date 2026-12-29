# V5-Q 逐 read 自适应 Gate 补偿

在 CPU 上复用完整的 V5-P `all --nearest` 归档和其对应的 V5-O 归档。入口读取
D10 的逐帧 Gate 和最近两窗 T1 Rate，核对 read 顺序、有效帧、原积分、
V5-P 统一补偿和 Rate 联合结果。P5 额外使用 V5-P 继承的 D4 困难组审计。
沿用标称构建弱标签、原始 sample 坐标 [start,end)、早期判零与 failure。
不加载原始信号、训练 manifest 或权重，不训练模型，不访问 test。

## 执行全套

在仓库根目录运行。需要 `src/bonito/.venv`，并通过环境变量
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT` 或 `configs/local.yaml` 配好路径。
运行机需要保留原有工作目录中的 V5-P、V5-O 结果表、回执和帧归档。

```bash
diag=diagnostics/v5q_adaptive_gate/run.sh
src=v5p-20261229T111813Z
name="v5q-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认只读预检。输出在工作目录 `results/v5q_adaptive_gate/<name>/`，
执行时须使用新名字。先检查 `complete.json`，出错时查看 `failure.json`。
小样本从每个文件和标称长度组合取一条，加入一条困难 read 后保留原批次，
本次来源共 208 条。只用于检查链路，正式版使用原验证集 6,996 条。

全套估计每次含校验读取约 60–100 MiB 结果，正式版输出约 60–100 MiB，
预留 300 MiB 磁盘和 2 GiB 主机内存。CPU 正式版预计约 15–60 秒，
小样本约 5–20 秒，随机器和共享存储负载变化。

## 单项执行

沿用上面的变量。已执行 `all` 后无需重复跑单项，各项都可以直接以 V5-P 为源。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

## 结果判读

| 阶段 | 目的 | 首读表 |
|---|---|---|
| P0 | 对固定、全局和最近两窗 Rate 求逐 read 的可达 k 区间与统一 k 上限 | `p0_summary.tsv`、`p0_reads.tsv` |
| P1 | 固定 Rate 下，补偿需求与时长、速度、Gate 覆盖和奇偶差的关系 | `p1_summary.tsv`、`p1_bins.tsv` |
| P2 | 比较 D10 原始、统一 k、完全补偿和按奇偶差与覆盖率选 k | `p2_overview.tsv` |
| P3 | 对照仅用时长与速度，以及同时加入 Gate 特征的方案 | `p3_overview.tsv`、`fraction_by_length.tsv` |
| P4 | 固定 P3 的联合补偿，比较最近两窗 Rate 的负向修正干预 | `p4_overview.tsv`、`p4_by_frequent_flips.tsv` |
| P5 | 将 D10 可达性与 D4 四种速度下的上限、边界风险交叉统计 | `p5_by_limit.tsv`、`p5_by_boundary.tsv`、`p5_focus.tsv` |

同一 read 从帧 0 开始配对。完整帧对 (e,o) 的奇数帧改为
`o + k × max(e-o, 0)`，保留偶数帧和落单末帧。最近两窗 Rate 的增量按实际
逐帧 Rate 积分。P0 求解连续 k ∈ [0,1] 对应的标称 ±10 nt 闭区间。
`peak_uniform` 是全组共用一个 k 的最高理论命中数，`reachable` 允许每条
read 独立选择 k。两者使用原始回归，`early_reachable` 另计判零后可达条数。
P1 按标称长度分别计算秩相关。k 下界和中点只对可达样本有定义，缺口对
有效样本统计。P0、P1 属于事后诊断，相关结果不会进入选参。

### 校准和对照

- 轮流留出整个 POD5 文件。只在其余文件中取非失败、标称 1–100 nt 的
  正长度 read，沿用 V5-P 的原始回归口径。按校准折的均值与标准差标准化，
  默认取欧氏距离最近的 128 条，可通过 `--neighbors` 调整。数量不足时取全部，
  距离相同时使用归档顺序。候选 k 从 0 到 1，每 0.125 一档。
  优先选 ±10 nt 命中最多的 k，再按标称 MAE 最低、k 最小依次打破平局。
- `phase` 使用完整帧对的平均有符号差和 Gate 覆盖率。`timing` 使用
  有效帧数与速度分母的对数。`joint` 同时使用这四个特征。
  `local_calibration.tsv` 记录每条 read 的邻居数、最远距离及是否有特征
  超出校准折范围。检查 `fit_max_nt` 和 `outside_range`。
- P4 计算每条 read 在相同 Gate 下最近两窗 Rate 相对固定 Rate 的净改变量。
  `joint_nearest` 全部保留，`half_negative` 将负向量减半，
  `no_negative` 取消负向量，`protect_flips` 只对相邻帧开关变化比例至少
  50% 的 read 取消负向量。正向量始终保留。分层表提供跌出容差的方向。
- P2–P4 的 `overview` 汇总早期判零后的主要分组。查看 `reference` 确认
  对照对象。完整 `summary` 同时报告原始回归、判零后结果、0 nt、失败数和
  质量分层。P5 的 D4 速度上限均取 β=0.10，D4 训练见过 150 nt，
  仅用于历史审计。风险标记缺失单列，时长不足不能证明真实截断。
- 文件留出只适用于新增校准。150 nt 标称值仅用于评估、分组与事后分析。
  本验证集已多轮使用，结果无法代表独立 test 或单条 read 的真实准确率。
