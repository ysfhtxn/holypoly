# 正向 polyA2p5per 的 V5-A 数据集

V5-A 为现有 V4 每条 read 追加独立的信号和计时审计。保留全部样本、顺序、构建标称弱标签、
原始候选、split 和配套的 reference-head 序列。没有重新抽样、裁切、校正速度或调整 loss。
质量分层只用于分析，V5-B 抽样尚未启用。

| 需要的结果 | 制作入口 |
| --- | --- |
| 原始数据制作 V4 | [`holypoly.datasets.build`](prepare_dataset.md)，旧参数和默认值不变 |
| 已有 V4 增加质量表 | `holypoly.datasets.build_v5_a`，输出到另一个全新目录 |
| 仅复核一段候选清单 | [`holypoly.datasets.audit_platform_quality`](platform_quality_v2.md) |

## 使用已有 V4

在仓库根目录使用 Bonito 独立环境。清单、数据集和输出路径相对外部 `work_root`，
BAM 相对 `data_root`。POD5 可通过 `HOLYPOLY_POD5_ROOT` 指向单独的原始输入根。
示例假设小型 V4 已放在 `metadata/polyA-v4-smoke`，只有正向 polyA 和正向 0 nt。
从原始数据开始时，先按原方法加 `--poly-types polyA --with-timing-reference`
制作 V4。已有 V4 直接复用，重新抽样可能改变 read 和 split。

```bash
PYTHONPATH=src src/bonito/.venv/bin/python -B -m holypoly.datasets.build_v5_a \
  --config configs/local.yaml \
  --source-dataset metadata/polyA-v4-smoke \
  --output-dir metadata/polyA-v5-a-smoke \
  --max-reads 100 --max-records 10000 --workers 2
```

默认只读预检，校验清单、配对关系和输入路径，报告计划读取量、输出量、时间和 CPU 用量。
预检不打开 BAM 或 POD5，不建目录。确认后在同一命令末尾加 `--run`。
`--max-reads` 是整套数据的处理上限，默认 100。执行时若 V4 超过上限则停止，
绝不输出截断的 V5-A。要先试跑可使用一套已配对的小型 V4。

`--max-records` 限制按顺序扫描的 BAM 记录数，默认 10,000。前缀没有命中的 read
仍会复核信号并记录计时复核缺失。计划处理完整数据集时，先预检，按实际读段数设置
`--max-reads`。只有确认全量扫描后才用 `--max-records 0`。
程序只按清单 ID 读取完整 POD5 电流，分文件分批处理，单次最多提交
`2 × workers` 条信号。每条 read 在 CPU 上复核，无需模型或 GPU。

如果旧实验只有两份独立 TSV，可以用下列方式指定同源清单和当时的普通窗口计时表。
变量应指向已存在的文件。若所有行已有同一份 BAM 路径，可省略 `--dorado-bam`。

```bash
PYTHONPATH=src src/bonito/.venv/bin/python -B -m holypoly.datasets.build_v5_a \
  --config configs/local.yaml \
  --source-manifest "$V4_LENGTH" --source-sequence-manifest "$V4_SEQUENCE" \
  --s-local-manifest "$V4_TIMING" --dorado-bam "$DORADO_BAM" \
  --output-dir metadata/polyA-v5-a-review --max-reads 100 --max-records 10000
```

- 目录输入支持已完成的常规 V4 或保留完整 raw-edge 的 head-free QC 目录。必须是
  `construct-nominal-head-poly-v4`、`length_only`、12,000 点输入宽度，保留
  `[head_boundary_sample, raw_signal_length)`。混合方向、截短、跨 split 重复 ID 或
  不配对的序列表都会导致整套预检失败，不会过滤掉部分行再继续。清单中原始数据文件
  路径应使用 V4 制作器输出的绝对路径，避免复制后相对路径改变含义。
- 序列表可以只包含原来通过 head 窗口筛选的 read，逐条核对 ID、split、信号来源、
  序列窗口与长度清单 SHA256。保留 V4 已有的选择偏差，不能用此表估计筛选前的覆盖率。
- 外部普通计时表优先使用 `--s-local-manifest`，其次查配置里此长度清单的
  `joint_training.s_local_manifests` 和来源目录下的 `timing/timing_reference.tsv`。
  需要同目录的 `summary.json`。核对来源 SHA256、表哈希、窗口配置、ID、原始长度与 split。
  有内嵌 `s_local` 时核对两者是否一致。没有任何计时来源时，按 V4 的普通窗口方法
  从 BAM 提取审计值，仅写入质量表。

## 产物和验收

| 文件 | 内容 |
| --- | --- |
| `v5_a_dataset.json` | 独立工作流 `head-poly-v5-a`，完成状态、输入和产物哈希、版本、参数与各组计数 |
| `length/manifest.tsv` | 原始 V4 长度和状态清单，逐字节复制，保留原 schema |
| `sequence/sequence_manifest.tsv` | 原始同源序列表，逐字节复制，长度表哈希不变 |
| `timing/timing_reference.tsv` 和 `timing/summary.json` | 有外部计时表时按原样复制 |
| `quality.tsv` | 每个 read 一行，无标称、状态标签、split 或模型预测 |
| `read_audit.tsv` | 保存质量表后再按 `read_id` 一对一关联构建、split、来源和 0 nt 冲突 |

只使用 `status=complete` 的目录。检查两份清单各自的 `source_artifacts` 和
`artifacts` 哈希一致，`counts.all.reads` 等于原长度清单行数。质量表按 POD5 分组，
关联预测时始终使用 `read_id`。摘要按 split、标称长度、POD5 及其与标称长度的组合计数，
未出现的项目计数为 0。按组计算电平支持比例时用 `level_supported / reads`，
另看 `failure`、`uncalibrated`、`timing_failure` 和 `zero_conflict`。
这些计数描述信号与构建分组的一致性，不能当作逐 read 真实准确率。

### 信号、计时和审计分层

- `status` 和 `failure_reason` 只表示信号复核是否完成。空白表示未知或不适用。
  数组为 JSON，坐标为 0-based 原始 sample 半开区间。完整候选在 `start_sample` 和
  `end_sample`，平台证据不会生成训练边界。
- 使用[已有 v2 检测与电平复核](platform_quality_v2.md)，保留原始形态、跨 head、
  连续性恢复、重搜、所有分量电平和匹配区间。`--calibration` 默认读取
  `configs/platform_quality_polyA2p5per_v2.json`。采集或采样率不匹配时保留形态，
  电平支持和长平台判据留空。不同采集应独立校准并验证。
- 平台时长和覆盖率按 `matching_spans` 并集计算，只有唯一匹配时填单一边界。
  `platform_continuity` 为并集长度除以首尾跨度。`platform_stability` 为匹配分量内
  满足稳定性与电平容差的窗口比例。另存各段稳健 MAD、段间缺口与内部不稳定窗口时长。
- `s_local` 保留原始 samples/base。重算的窗口值、数量、中位数、自然对数总体标准差、
  四分位距及离群比例单列。原计时明确缺失时保持空白。复核不一致记录
  `source_timing_disagreement`，不替换原值。检查 `timing_failure_reason` 和
  `move_failure_reason` 区分两种缺失。
- 长平台和 move 沿用历史唯一完整落在候选内的 v1 形态区间。平台样本数除以
  原始 `s_local` 达到文件 6 的第 90 百分位约 184.35 时标长平台。异常 move
  要求平台内两个不同真实锚点之间电流稳定、间隔至少 20 ms 且至少为计时的 8 倍。
  `move_anomaly_fraction` 为触发区间总时长占该形态区间的比例。锚点不足时留空。
- `--rules-json` 默认读取 `configs/dataset_v5_a.json`。以下阈值是可调整的审计建议，
  尚未验证训练收益。窗口计时与中位数之比超出 [1/1.5, 1.5] 或对数标准差大于 0.15
  时标为波动。任一端背景间隔超过 20 ms 提示风险，超过 40 ms 标为严重。
  分量间隙或内部不稳定窗口连续达到 2 ms 时标记中断。距右端不超过 5 ms 时右界未知。
- `quality_tier` 和 `tier_reasons` 在关联标称之前生成。Tier 1 要求原平台稳定、
  双侧有过渡证据、计时稳定且无风险。恢复、边界不明、轻度背景、中断或缺平台支持等
  通常为 Tier 2。长平台、多平台、跨界、异常 move、严重背景、计时问题、未校准、
  低信息或复核失败为 Tier 3。多个标记可共存。
- 0 nt 对照有匹配平台时单列为 `hard_negative`，保留 `zero_nt` 原标签。其余区分
  短暂或弱背景、无电平支持、需复核与未知。V4 未提供独立完整性证据，
  不把无平台直接视为已证实的高可信负例。

### 训练兼容性

已有训练入口可验证 V5-A 目录。原实验显式使用普通计时表时，同样传递复制后的表。
下例仅做训练预检。若原实验未使用外部计时表，省去 `S_LOCAL_MANIFEST`。

```bash
GPU_ID="$GPU_ID" S_LOCAL_MANIFEST=metadata/polyA-v5-a-smoke/timing/timing_reference.tsv \
bash scripts/run_joint_training.sh --dataset-dir metadata/polyA-v5-a-smoke --dry-run
```

训练仍读取原清单。质量表参加目录完整性检查，不参与抽样、模型输入或损失计算。
门控积分仍要求有效计时，不会为缺失 read 填 0 或删除样本。
