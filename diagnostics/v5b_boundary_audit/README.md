# v5b 配对比较和起点敏感性诊断

这组诊断复用已完成的 `v5b_speed_validation` 归档，从收据中定位此前的
长度实验、验证信号缓存和冻结的 `original` 权重。仅读取验证集结果。
不训练，不改数据集入口、模型、解码或现有归档。所有长度偏差均以构建标称长度
这一弱标签为参照。这里没有独立的逐 read 真实长度或人工确认的信号边界。

## 运行

在运行机器上配置 `configs/local.yaml`，或导出 `HOLYPOLY_WORK_ROOT` 与
`HOLYPOLY_DATA_ROOT`。环境变量优先。需保留上游归档的目录结构和
`complete.json`。入口使用 `src/bonito/.venv`。

```bash
export GPU_ID=0
diag=diagnostics/v5b_boundary_audit/run.sh
src=calibration-20261225T180539Z
name="boundary-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认仅预检。预检核验收据、表格、面板顺序和可用窗口，查看缓存和权重的文件大小。
执行时才校验信号和权重内容。`all` 先完成 CPU 汇总，再在同一进程中共享
P1–P3 的缓存和模型。每次启动用新名称，已有目录不会被覆盖。

- 仅做 P0、P4、P5 可以把 `all` 换成 `cpu`，无需指定 GPU。P1、P2、P3 可用
  `gpu` 一起执行。也支持单项 `p0` 到 `p5`。单项和分组同样需要独立的输出名称。
- 输出在 `<work_root>/<results_dir>/v5b_boundary_audit/<name>/`。
  `plan.json` 记录来源、配置和环境，终端打印 `Completed` 且生成 `complete.json`
  表示所选阶段完成。异常查看终端和 `failure.json`。
- 该来源的预检读取约 22 MiB 归档表格，另有散列校验开销。小样本选择前 8 对和
  1 个原始 150 nt 批次。回放保留完整原始批次，分别为 240 和 2,036 条 read，
  两次运行分别在其中 16 和 192 条 read 上增加 10 种干预。小样本仅验证流程。
- 每次 GPU 运行涉及最多 3,405 MiB 信号缓存和 343 MiB 权重，考虑校验与提取，
  建议按约 7–8 GiB 逻辑读取量预留。直接读已有缓存，无需原始 POD5、BAM 或训练
  manifest。建议单卡留 6–8 GiB 空闲显存，主机留 4 GiB 可用内存，外部工作目录留
  1 GiB。预计汇总表及逐条结果合计数十 MiB，另有运行缓存。参考上一轮 RTX 3090
  回放吞吐，小样本约 1–3 分钟，完整约 5–12 分钟，磁盘和 GPU 负载会影响耗时。

## 各阶段和读表顺序

| 阶段 | 主要结果 | 如何解读 |
| --- | --- | --- |
| P0 | `p0_summary.tsv`、`p0_pairs.tsv` | 在时长和局部速度接近的标称 100 与 150 nt 候选间，比较电流、平台、move、边界、Gate、Rate 与 Max 校准收益。`mean_diff` 为 150 减 100，`supported` 是该特征两侧都可用的对数。 |
| P1 | `p1_summary.tsv`、`p1_pair_summary.tsv`、`p1_profile.tsv` | 在同一条 read 的匹配平台内，用其余区域 Gate 减去 move 异常区 Gate。`gate_drop` 为正表示异常区 Gate 较低。`within_read_n` 为两种区域都存在的条数。配对汇总另列，位置图按候选区间等分 10 段。 |
| P2 | `p2_summary.tsv` | 比较卷积、各 Transformer 层和上采样输出中同一信号段的余弦距离和相对 L2。按 `condition` 和 `depth` 看偏移影响出现的位置。距离越小表示该层表示越稳定。 |
| P3 | `p3_summary.tsv`、`p3_interactions.tsv` | 固定历史长度，逐段替换前缀。比较裁回原区间后 Gate 和长度相对全零前缀的变化。`gate_effect_nt` 与 `rate_residual_nt` 的和还原该长度差。 |
| P4 | `p4_summary.tsv` | 对每条 read 在多种起点下的原模型输出求中位数、MAD 和极差。比较 MAD 大于 5 nt 和其余样本的标称偏差、越过 ±10 nt 的比例与状态变化。 |
| P5 | `p5_summary.tsv`、`p5_stability.tsv` | 比较原始速度和固定 Max 下的单起点及 3、5、7 起点中位数。`ae_gain_same_speed_nt` 为正表示相对同速度规则的单起点，平均绝对偏差减小。稳定性表比较中心移动时的长度变化。 |

所有阶段均保留 `pN_reads.tsv`。P0/P1 选择时长超过上轮校准下端点（当前 300 ms）
的候选。按时长差和 `s_local` 差各自除以允许上限后计算欧氏距离，从最近的组合
开始逐对匹配，同距按归档顺序，不重复使用同一条 read。默认上限为 20 ms 和
1 sample/nt，可用 `--match-ms` 和 `--match-speed` 修改。当前有 198 条 100 nt、
944 条 150 nt，匹配 142 对。未匹配记录仍进入 P1 的整体分层和位置汇总。缺少 move
证据时异常区域指标为 NA。move 异常只能提示停顿风险。P1 根据实际帧宽分摊长度，
保留末尾不满一帧的完整积分贡献。原始坐标使用 0-based 左闭右开区间。

P2–P5 面板共 192 条，标称 60、80、100 nt 各 32 条，150 nt 有 96 条。
P2 将左边界前移或后移 96、192、384 个采样点，在 5 kHz 下对应 19.2、38.4、
76.8 ms。按实际层步长对齐重叠区域的完整帧。P3 使用 384 点标准化零前缀、
仅近端 96 点真实、仅远端 96 点真实、两端真实、全部真实五种条件。
`cropped_status_changed` 比较裁回后的状态和零前缀裁回后的状态，
`full_status_changed` 比较同一干预裁回前后的状态。交互项为两端同时保留的值
减去两个单端值，再加零前缀值。

P4/P5 复用归档的原起点及 ±5、10、20、40、80 ms 左边界偏移。局部速度与离散度固定，
Max 按偏移后时长重新计算权重，再取长度中位数。P5 保留原状态，0 nt 和 failure
分别计数。三起点稳定性比较使用两个有重叠的窗口，重叠本身可能降低变化量。
应同时看标称偏差、状态和分层样本数。MAD 仅用于风险分层。面板缺少标称 0 nt 和
超过 150 nt 的样本，无法验证这两组，也无法据此推断独立测试表现。
