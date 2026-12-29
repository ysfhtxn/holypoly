# V5-K · 相同时长下区分 100 nt 和 150 nt

检验候选时长相近时，D4 的 Gate、速度与冻结特征是否还能区分两种标称长度。
用 D10 检查训练长度上限的影响。沿用既有构建标称弱标签和原始信号
0-based 左闭右开坐标。只使用验证归档，无训练、无 test，不改动数据或模型。

## 运行

在仓库根目录使用现有的 `src/bonito/.venv`。在目标机器设置
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT` 或配置 `configs/local.yaml`。
环境变量优先，可指定 `--config`。机器需能访问正式 V5-J 的结果以及沿回执
引用的 V5-I 至 V5-D、V5-B 历史归档。Git 同步仅包含代码。

```bash
export GPU_ID=0
diag=diagnostics/v5k_duration_pairs/run.sh
src=v5j-20261229T065155Z
name="v5k-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" p3 --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 默认只预检，检查历史表、回执、路径和输出安全性。只有 `--run` 写入。
  输出目录为 `<work_root>/<results_dir>/v5k_duration_pairs/<name>/`，
  每次用新名称。成功时有 `complete.json` 和表格摘要校验值，
  执行中报错可查 `failure.json`。
- 单项入口为 `p0` 至 `p5`，都从同一份 V5-J 归档独立计算。
  `cpu` 合并 P0、P1、P2、P4、P5。只分析现有表格，覆盖 6,996 条验证记录。
  `gpu` 等价于 `p3`。小样本只缩减 P3，故推荐单独对 P3 运行 smoke。
- 这份归档的 P3 小样本每文件 2 对，共 24 条，正式 234 条。分别 2 和 15 个
  前向批次。每轮只加载约 343 MiB 的 D4 权重，校验约 3,405 MiB 外部信号缓存，
  按需读取配对片段。两轮合计预计约 8–10 GiB 逻辑读取。表格约 20 MiB，
  含运行缓存建议预留 1 GiB 外部空间和单卡 12 GiB 显存。参考 V5-J
  的 RTX 3090 耗时，预检、小样本和正式运行合计估算 1–3 分钟。
  磁盘吞吐和首次加载可能影响耗时。

## 输出与解释

每项输出 `pN_reads.tsv` 和 `pN_summary.tsv`，其余重点文件如下。配对表
一行代表一对及一种指标或读出。差值统一为 150 nt 组减去 100 nt 组。
`same_frame` 包括同帧数所有配对，`same_samples` 是其中原始采样点数也相同的子集。
子组可重叠。缺失证据为 NA，分母见 `used`。

| 阶段 | 方法及重点输出 |
|---|---|
| P0 | 1,998 条候选先按 POD5 文件、采样率和有效帧数分组。按采样点差的绝对值从小到大贪心配对，同差值用原训练种子打破平局。每条最多用一次，不按预测、速度或质量筛选。保留未匹配原因。见 `p0_pairs.tsv`、`p0_by_file.tsv`。 |
| P1 | 比较 D4 与 D10 的 Gate 覆盖、Gate 总量、统一为训练中位速度后的预测、Gate 全开时的预测及原始回归。查看 `larger`、`smaller`、`tied` 和 `mean_delta`。 |
| P2 | 比较原始与实际速度分母、其他速度来源、速度波动、move 异常、平台稳定性及中断。较长的稳定电流 move 空档只作为停滞线索。缺少 move 证据单独保留。见 `p2_by_speed.tsv`。 |
| P3 | 按文件留出，用冻结 D4 的 T1、T8、T12、T18 和联合层判断每对中哪个成员标称更长。对照帧数、实际采样点数及速度。见 `p3_by_file.tsv`、`p3_folds.tsv`。 |
| P4 | 从原归档逐 read 比较训练上限 150 nt 的 D4 和上限 100 nt 的 D10，分别统计原回归和历史 T1 判零后输出。重点看 `p4_by_length.tsv` 中 100 和 150 nt，状态见 `p4_status.tsv`。得失以同读出 D4 为基准。 |
| P5 | 对 D4 和 D10 做逐 read 有符号偏差分解。看 `p5_by_length.tsv`、`p5_pair_summary.tsv`。同帧配对的时长和取整项之差相加为 −50 nt，其余三项解释模型恢复了多少标称差距。 |

### 如何判断 P3

- 对每对取冻结向量之差，消去相同帧数的共同项。对特征与对数速度的差值，
  用校准文件拟合并去除残余采样点差的线性影响。原采样点数保留作对照。
  同帧最多相差 5 个采样点。完全等长子集可以检验这项残余差异。
- 采用折内均方范数归一化和无截距线性岭回归，岭系数 1。联合层等权。
  留出整个文件，同一对的两条 read 不跨折。失败对保留但不参与拟合和计分。
  方向正确记 1，反向记 0，平局记 0.5。帧数对照的 `pair_score` 应为 0.5。
- 在固定配对上做 199 次组内随机交换并重新求解各折。`permutation_p`
  是单侧经验值，`max_stat_p` 以同一子组内各方法的最大置换分数校正。
  这些值用于探索配对方向，受可交换性和配对选择的限制。smoke 只验证流程。

### 如何读取 P5

以原始候选采样点数除以训练速度中位数作为时长基准。`duration_bias_nt`
是该值减去标称长度，`frame_rounding_nt` 衡量向上取整到 stride 6 的影响。
从 Gate 全开、训练中位速度、α 为 1 出发，依次代入实际速度分母、Gate 和 α，
对六种代入顺序的边际贡献取平均。各项为 nt，允许正负抵消。

```text
bias_nt = duration_bias_nt + frame_rounding_nt
        + speed_nt + gate_nt + alpha_nt + residual_nt
combined_bias_nt = bias_nt + status_delta_nt
```

`residual_nt` 要求绝对值不超过 0.01 nt。分解解释计算过程，无法确证
真实生物学原因。全量统计中的 `long_20_100` 沿用 V5-J 的至少 304 帧定义。
0 nt 和 failure 分开记录。配对样本只代表时长重叠区域，D10 的 150 nt
评价是对既有训练上限的外推对照。所有结果仅反映与构建标称长度的一致性，
不能认定为逐 read 真实准确率、独立批次泛化或 150 nt 以上的外推证据。
