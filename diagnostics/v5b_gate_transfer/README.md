# 验证 Gate 对持续时间、自然中断和边界的响应

使用完整 `v5b_gate_context` 的归档，在同一份冻结的 `original` 上回放。
只处理验证集，保留以前的诊断、数据集和训练入口。无需训练。

## 执行

在有归档的机器上，从仓库根目录执行。先配置 `configs/local.yaml`，
或导出有效的 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。
环境变量优先。需保留 context、physics、Block 1、TCN、Gate dependence、
length limits、followup、mechanism 各级归档。只使用可信的本地检查点。

```bash
export GPU_ID=0
diag=diagnostics/v5b_gate_transfer/run.sh
src=context-20261225T120954Z
name="transfer-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认只预检，检查历史收据、诊断表、验证批次和缓存文件信息，不写入输出。
`--smoke` 使用首个完整的 16 条标称 150 nt 面板批次。
正式回放使用 6,996 条验证 read，面板 192 条，保持原始批次顺序。
单张 RTX 3090 估计 smoke 1–4 分钟、正式 15–30 分钟，受硬盘和 GPU 负载影响。
每次执行校验最多约 3.33 GiB 的信号缓存，再按需提取片段，加载约 343 MiB
的 original 权重。旧归档检查还要求 holdout100 权重存在。
建议可用显存 8 GiB，主存 4 GiB，外部工作目录预留 1 GiB。
无需访问原始 POD5、BAM 或训练 manifest。

也可以只跑一组。已经执行 `all` 时无需重复运行下面的命令。

```bash
bash "$diag" panel --source "$src" --name "$name-panel" --run
bash "$diag" validation --source "$src" --name "$name-validation" --run
```

`panel` 包含 P0、P2、P3、P5。P1 和 P4 合为 `validation`，共用完整验证回放。
单项可用 `p0` 至 `p5` 替换组名，同时更换 `--name`。输出位于
`<work_root>/<results_dir>/v5b_gate_transfer/<name>/`。成功以 `complete.json`
为准。执行失败检查 `failure.json`，再次执行需使用新目录名。

## 分析方法和读表

每项有 `pN_summary.tsv` 和 `pN_reads.tsv`。所有坐标均为原始 sample 的
0-based 左闭右开区间。采样率 5 kHz，归档步幅 6 samples，保留末帧实际宽度。
模型的回归值和共享状态分别记录，0 nt 与 failure 分开。干预固定原 s_local。
标称长度仅为构建级弱参考，合成片段无真实长度标签。这批数据不能验证
大于 150 nt 的独立泛化性能。

| 项目 | 对照及重点列 |
| --- | --- |
| P0 | 在同一 read 的固定位置插入 8 或 32 帧参考 head 背景，配对等长平台重复。保留其后 48 帧，再延长 0、96、192 帧。查看 `p0_paired.tsv` 的 `block_gate_contrast_change`，表示背景减重复的 Gate 差相对未延长时的变化。负值表示延长后背景受到更强抑制。 |
| P1 | 仅取信号定义的 `unstable`、`platform_gap`，沿用归档的 2 ms 门槛。用两侧各至多 5 ms 的 Gate 均值与事件比较，避开相邻事件。查看 `p1_events.tsv` 的 `gate_drop` 及 `post_minus_pre`。汇总先在 read 内平均，`fill_ae_gain_nt` 为替换可配对事件的 Gate 后，相对标称长度的绝对偏差减少量。仅能说明关联。 |
| P2 | 从归档 head 边界将候选起点移动 ±5、10、20、40、80 ms，负值取真实上游，正值裁去开头，右端固定。看 `abs_delta_nt`、`gt10`、`status_changed`。变化包含步幅相位差，逐 read 记录 `phase_samples`。 |
| P3 | 在面板标称 150 nt 组内按平台时长折算长度降序取 10 条。打开 `p3_review.html` 同轴查看电流、Gate、历史 Dorado move 异常区间和本次原生 Bonito CRF 候选区间解码。数值见 `p3_frames.tsv`。 |
| P4 | 全验证集按读段比较原始积分与固定 Rate 后 Gate 全开。正的 `ae_gain_nt` 表示原 Gate 更接近标称长度，`gained10`、`lost10` 为进入和离开 ±10 nt 范围的条数。另有仅打开匹配平台内 Gate 的对照。缺失平台保留为空。 |
| P5 | 比较 12,000、14,400、16,800 samples。`padding` 仅增加右侧补零，`zero_crop` 加标准化零值前缀，`history_crop` 加等长真实上游。两种 crop 在进入两个辅助头前切回原有效帧。另看 `history_full` 将上游也计入积分时的变化。 |

P3 使用反标准化的缓存电流，Bonito 长间隔沿用原 move 时长阈值，
仅在相邻发射之间计算。原 Dorado 异常还包含信号稳定性筛选。
两者重叠可提示停滞风险，右边界未知另行展示。Bonito 和 Gate 共享 encoder，
序列仅供观察，不能作为独立证据或逐 read 真值。
P1、P4 的旧归档仅提供信号区间、风险标记和元数据。Gate、Rate 全部来自
本次 original 回放，核验归档长度、状态、Gate 总量及面板逐帧输出。
`within10`、`gt10` 和 `status_changed` 为所在分组的比例。
缺少对照或证据的 read 记录原因，不把缺失值当成零。
