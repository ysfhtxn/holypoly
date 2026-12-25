# Gate 有效时长与右边界诊断

输入为完成 P0–P5 的 `v5b_boundary_audit` 正式归档。
检查长候选的有效时长曲线、Gate 相对右边界的位置、Transformer 分层替换、
预训练权重对照、左侧上下文和配对电流。沿用验证集和构建标称弱标签。
不训练，不读取测试集或原始 POD5，不改变既有训练、数据制作和解码流程。

## 运行

先同步整个目录。在仓库根目录运行。由环境变量 `HOLYPOLY_WORK_ROOT` 和
`HOLYPOLY_DATA_ROOT` 或 `configs/local.yaml` 提供路径。外部工作目录需保留
上游归档、缓存、微调 checkpoint 和训练前的 Bonito 模型。P3 优先用
`--bonito-model`，其次用 `HOLYPOLY_BONITO_MODEL`，否则按归档原目录结构定位
工作目录下的初始化模型。执行时会校验配置和权重的 SHA256。

```bash
export GPU_ID=0
diag=diagnostics/v5b_gate_plateau/run.sh
src=boundary-20261225T182943Z
name="plateau-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 默认只预检，核对归档摘要、顺序、帧数、窗口和文件存在性。实际运行才加载
  信号和权重。使用现有的 Bonito 独立环境。每次执行都需要新名称。
- `all` 共享一份缓存，`cpu` 运行 P0、P5，`gpu` 运行 P1–P4。
  可替换为 `p0` 到 `p5` 中的单项。P0 仅使用归档表格，P5 需已有信号缓存。
  P4 的 `--step-samples` 要能整除 384 且对齐卷积帧，默认 48。
- 输出位于 `<work_root>/<results_dir>/v5b_gate_plateau/<name>/`。
  `plan.json` 保留环境和来源。`complete.json` 标记所选阶段成功，包含输出校验值。
  报错查看终端和 `failure.json`。
- 本次完整预检确认 6,996 条验证记录、1,214 条正标称长候选、192 条原面板、
  142 对配对样本。为保持原始批次和最后一个不满批次的顺序，回放共 2,772 条。
  小样本使用 8 对、一批 16 条标称 150 nt 面板和相应完整批次，回放 240 条。
  小样本结果只验证链路。
- 一次 `all` 使用单卡。外部缓存 3,405 MiB，两个模型合计约 644 MiB，
  计入校验和重复读取，按约 8 GiB 逻辑读取量估算。预计输出数十 MiB，另有运行
  缓存。建议预留 1 GiB 外部空间、4 GiB 主机内存、8 GiB 显存。按上轮 RTX 3090
  回放吞吐估算，小样本约 1–2 分钟，完整约 7–12 分钟，取决于负载与磁盘。

## 如何读结果

每项均有 `pN_reads.tsv` 和 `pN_summary.tsv`。时长为毫秒，长度为 nt。
原始信号坐标使用 0-based 左闭右开。涉及偏移的比较保持 `s_local`、右边界和
候选区信号不变，在 encoder 完成后先裁回原区间，再送入原 Poly heads。
保留零长度和失败状态。

### P0 和 P1

- P0 覆盖全部标称长度，按候选时长及 `s_local` 分层给出均值、中位数和条数。
  `effective_ms` 等于 Gate 总和乘以每帧时长，积分中末尾不满一帧仍计完整帧。
  `fixed_speed_nt` 固定速度分母为训练集中位数。该模型在 Gate 和 Rate 生成后
  才使用速度分母，所以此对照只改变长度换算。速度分层是观察性比较。
- P1 分析标称长度大于 0、候选时长超过 300 ms 的记录。`first_to_end_ms`
  是首个 Gate 达到历史阈值的帧起点到候选右端的距离，`mass05_to_end_ms`
  是累计 Gate 达到总量 5% 的帧起点到右端的距离。结合 `open_runs`、`open_n`
  和 `no_open` 判断零散开放的影响。`p1_profile.tsv` 从候选右端向前每 25 ms
  统计一个完整区间，按 read 等权，保留支持数。`p1_bins.tsv` 也记录不足一格的区间。
  候选右端为算法坐标，真实 Poly 终点仍待独立验证。

### P2 到 P4

干预沿用上轮 192 条面板，按标称长度及原时长分层输出 `pN_duration.tsv`。
标称 60、80、100 nt 各 32 条，150 nt 有 96 条。主对照使用真实左侧 384 点
前缀，在 5 kHz 下为 76.8 ms。先验证原始回放和上轮该前缀的裁回结果。

- P2 按每层实际步长对齐。保留前缀及候选外位置，替换候选区后重跑该层之后的网络。
  `state` 把候选区的整层输出换回原始特征。`update` 保留扰动输入，只把该层的
  输出减输入换成未扰动时的差值，包含归一化的影响。`recovery_nt` 等于替换前
  与原预测的绝对差减去替换后与原预测的绝对差，正值表示恢复。`recovery_ms`
  同理。先看 `update`，再对照 `state`。末端整层替换可直接恢复预测，
  属于对齐检查。各层效应不可相加，替换生成的特征也可能偏离真实输入分布。
- P3 使用原始 Bonito 权重和微调模型，检查两者的 encoder 仅最后一层权重不同。
  两套模型复用同样的已训练 Poly heads。`p3_native_summary.tsv` 比较长候选原始
  输入，其中 `native_*` 为微调模型，`nt`、`gate`、`effective_ms` 为预训练 encoder。
  `p3_summary.tsv` 对每个 encoder 分别比较添加前缀前后。预训练 encoder 与已训练
  heads 的组合用于消融，不能单独确定预训练和 head 各自的贡献。
- P4 默认按 9.6 ms 步长扫描至 76.8 ms，同时加入等长标准化零前缀。
  `delta_nt` 相对原始输入，`delta_vs_zero_nt` 相对等长零前缀。
  `p4_crossings.tsv` 给出绝对变化首次超过 10 nt 的采样位置。没有越过时保留 NA。
  扫描结果无法确定两个采样点之间的精确阈值。

### P5

沿用原配对编号，按归档标准化参数还原候选电流，剔除前缀与填充。
比较电流均值、整体和中间 60% 的四分位距、相邻点差分、5 ms 块内波动、
块均值变化、首尾电流差及自相关。`p5_pairs.tsv` 保留两侧测量值，
`mean_diff` 为标称 150 减 100，`supported` 逐特征计数。配对差异只提示
后续可验证的特征，不能当作逐条真实长度或独立分类性能。
