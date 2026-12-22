# V5-B 长度回放与逐 read 分解

对 `v5b_stability` 的 P0 检查点 `lr3e-4_e6_2048` 做一次冻结回放，复用同一组
Gate、Rate 和状态输出完成六项分析。该快照来自 C5 续训，第 6 轮已更新
2048 步，累计 19548 步，检查点中已完成的轮数仍为 5。仅处理原先的正向
poly(A) validation，不训练、不重做数据集、不评估 test。

## 启动

从仓库根目录运行。准备原有的 `src/bonito/.venv` 和父项目 `.venv`，
后者用于绘制 PDF。按本机实际挂载设置 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT` 和 `HOLYPOLY_POD5_ROOT`。使用下方的
`configs/default.yaml` 配合环境变量可绕开另一台机器上未填的本地路径。
也可将配置参数换成本机已填好的 `configs/local.yaml`。环境变量优先。

```bash
export GPU_ID=1
diag=diagnostics/v5b_length_mechanism/run.sh
source_run=stability-20261222T032754Z
name="mechanism-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" --config configs/default.yaml --source "$source_run" --name "${name}-smoke" --smoke --dry-run &&
bash "$diag" --config configs/default.yaml --source "$source_run" --name "${name}-smoke" --smoke --run
```

先确认出现 `Verified 210 reads 210 pages` 和 `Completed`，查看抽样图册和报告。
在同一 shell 中运行完整验证集。

```bash
bash "$diag" --config configs/default.yaml --source "$source_run" --name "${name}-full" --full --dry-run &&
bash "$diag" --config configs/default.yaml --source "$source_run" --name "${name}-full" --full --run
```

脚本自动在发布 `complete.json` 前核验输出。后续可单独核验，不重新加载模型。

```bash
bash "$diag" --config configs/default.yaml --name "${name}-full" --verify
out="$HOLYPOLY_WORK_ROOT/results/v5b_length_mechanism/${name}-full"
cat "$out/08_summary/REPORT.md"
```

每次使用新的 `--name`。失败时保留已生成的文件，检查 `failure.json` 和
`00_replay/replay.tsv`（如已生成）。同名目录会被拒绝。只有通过校验并生成
`complete.json` 的运行可用于解读。未指定规模或动作时默认小样本预检。

## 数据和资源

- 复用 `diagnostics/v5b_gate_diagnostic` 的路径解析、输入契约、有效帧提取和
  积分校验。默认读取仓库原有的
  `diagnostics/epoch15_speed_correction/outputs/01_validation` 下的
  `provenance.json`、`validation.tsv` 和 `analysis_check.json`。可通过
  `--archive` 指向同一档案。E15 只提供来源、验证顺序和训练集计时中位数。
- 外部 work root 需要原有的 `results/v5b_stability/<source>`、C5 的
  `results/training_evaluation/<C5 run>/run_summary.json`、
  `results/training_evaluation/v5a_epoch15_validation`、
  `metadata/polyA2p5per-v5-a-70000` 以及上述记录引用的长度 manifest、
  Bonito 配置、权重和 `window_audit.tsv`。保留相对目录结构即可迁移根路径。
- 预检只读配置、已有验证表和摘要，检查文件存在性、部分摘要、输入关联、
  顺序及输出路径。正式执行时再核验权重、manifest、质量表和窗口表的 SHA256，
  流式筛选目标 ID，按文件从 POD5 读取选中的信号。无需再扫描 BAM。
- 单次运行约需 644 MiB 模型文件、177 MiB 主要元数据，校验和解析可能重复读盘。
  小样本和全部验证的解压 float32 信号分别约 11 MiB 和 376 MiB，
  POD5 实际 I/O 取决于分块和缓存。单 GPU，按 RTX 3090 估算分别预留
  10–20 和 30–70 分钟、1 和 3 GiB 外部磁盘空间，含 210 页图册。
  时间和空间为预算，尚未在目标机器实测。
- `--seed 20260923 --per-group 10` 按归档回归相对标称值的偏差抽样。
  正长度每组各取低估超过 10 nt、高估超过 10 nt、±10 nt 内各 10 条。
  0 nt 取高估与容差内各 15 条。优先从同一 POD5 文件选取计时最接近的
  对照，配对记录于 `paired_id`，不重复使用对照。小样本只用于检查流程与读图。
  全量统计覆盖 6996 条验证 read，图册仍使用相同的 210 条。

## 计算定义

令 `N` 为有效帧数，`g` 为逐帧 Gate，`r = α × (1 + β × tanh(z))`，
`c = stride / clamp(s_local)`。α 从快照恢复，本模型 β 为 0.25，
stride 为 6，计时单位为 samples/nt，裁剪范围为 [4, 60]，无出口偏置。

```text
D = c × α × N
G = c × α × Σ(g - 1)
R = c × Σ[g × (r - α)]
predicted_nt = D + G + R = c × Σ(g × r)
```

先固定基准 Rate 计算 Gate 的调整，再将交互项归到 R。D 是整段候选信号
在 Gate 全开且 Rate 固定为 α 时的长度。原始回归和共享状态分开保存。
`length_p07_nt` 只在共享状态判为 zero_nt 且概率 ≥0.7 时置零，failure 记 NA。
与归档的长度差须 ≤0.01 nt，状态、分组以及 0.7 判定须一致。另将有效帧
积分与重建结果按绝对容差 0.001 nt、相对容差 1e-5 核对。

## 结果定位

所有输出位于外部 `results/v5b_length_mechanism/<name>/`。
先读 `08_summary/REPORT.md`，从 `07_read_atlas/pages.tsv` 找页码，再结合
`07_read_atlas/read_atlas.pdf` 和 `08_summary/read_decomposition.tsv`
核对具体 read。图册显示电流、候选平台、Gate、相对 Rate、逐帧 nt、
累积 nt 与中断事件。帧与状态 logits 保存在 `00_replay/frames.npz`，
用 `read_id[i]` 及 `offsets[i]:offsets[i+1]` 取回相应的 Gate 和 Rate。

| 目录 | 优先查看的内容 |
| --- | --- |
| 01_gate_coverage | 平台内外 Gate、覆盖比例、平台内全开能增加的 nt、平台外已贡献的 nt。无匹配平台时相关量记 NA。 |
| 02_duration | 原始与 Gate 加权毫秒数、模型等效采样点、D/G/R、固定当前计时的理论上限及固定 Gate 的上限。上限低于标称减 10 nt 时标记。 |
| 03_rate | 恢复 α 后移除局部 Rate 的对照、平台内三等分、Rate 饱和比例及长度组内秩相关。rate_ae_gain_nt 为正表示使用 Rate 后更接近标称。 |
| 04_speed | 固定帧输出，仅替换分母。比较原始、起点前最近两窗、起点前全部合格窗中位数、全 read 已调用区间、训练中位数及按 log SD 收缩的计时。 |
| 05_interruption | events.tsv 分列平台空隙、内部不稳、Gate 低谷与 move 异常。对达到 V5-A 时长阈值的前三类取时间并集，用左右邻域均值分别替换 Gate、Rate 或两者。 |
| 06_boundary | windows.tsv 按左右端和 2/5/10 ms 窗口列出 Gate 水平与变化、Rate、长度贡献、累积曲线斜率和候选平台重叠。结合跨 head、边界不明和末端活跃判读。 |

- 坐标均为原始样本、0-based、左闭右开。按每帧实际覆盖的采样点分摊该帧
  的全部 nt，末帧不足一个 stride 时也守恒。`effective_samples` 等于
  stride × Σg，`gate_duration_ms` 用实际覆盖宽度换算。无 padding 贡献。
- 计时前窗少于两个则回退原值并标记 `head_fallback`。全 read 计时用首末
  探针的 move 端点差除以已调用碱基数。`s_ratio_*` 是模型分母除以替换分母，
  `delta_*_nt` 是替换后长度减原长度。`s_required` 仅在标称正长度时反推，
  受标称弱标签直接影响，不能用作独立的速度证据。
- 默认 `--gate-cut 0.5 --edge 0.01 --windows-ms 2 5 10 --primary-ms 5`。
  Gate 阈值仅用于覆盖、低谷和边缘活跃诊断。连续积分始终使用原始软 Gate。
  内部不稳区间按 V5-A 滑窗中心及 hop 定位，持续时间与原审计核对。
  move 异常单独显示。每种邻域宽度各有一行事件，汇总只使用该宽度下的
  union 行，避免重复计算。信号以外的缺失长度无法从末端活跃推断。
- 六个目录各有 `by_length_band.tsv`。替换实验查看 `comparison.tsv`，
  `within_10_pct` 使用组内所有 read 作分母，`valid`、`failure` 和
  `unavailable` 分列。评价依赖平台的替换时用同一批有效 ID 比较
  `paired_raw_within_10_pct` 与 `paired_within_10_pct`。
  `paired_ae_change_nt` 为负表示平均绝对差下降。
  `08_summary/strata.tsv` 和 `overlap.tsv` 提供分层与风险交叉计数。
- 长 Poly 汇总沿用标称 80、100、150 nt 分组。构建标称长度只作弱监督对照。
  这些结果描述固定模型下的数值敏感性，无法验证单 read 真实长度、截断或
  非目标碱基中断。不同替换方案的效果可能重叠。
