# 正向 raw-edge 数据质量复核

`holypoly.datasets.audit_platform_quality` 读取已有清单中的正向候选并写独立质量表。它保留原始候选、弱标签和 split，不按标称、basecall 长度、普通计时或模型输出选平台。正长度和 0 nt 对照走同一流程。反向、非 head 外整段或截短输入记录失败原因。本次电平校准仅验证了单次 polyA2p5per 采集。

## 使用

使用 Bonito 独立环境。从仓库根运行，设置 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT` 或用 `--config` 指定本地配置。`--manifest` 支持 TSV 和 .csv 文件，至少含 read_id、pod5_path、orientation、chunk_start_sample、chunk_end_sample、raw_signal_length、head_excluded。起止为原始样本左闭右开，必须从已给出的 head 末端到完整信号末端。若包含 head_boundary_sample，必须与起点一致。POD5 路径相对指定根或为该根内绝对路径。只处理 `--max-reads` 指定的前缀，不补抽，重复 ID 报错。建议使用 QC 筛选前的候选清单，避免按既有规则预选后再估算覆盖率。

```bash
PYTHONPATH=src:src/bonito src/bonito/.venv/bin/python -m holypoly.datasets.audit_platform_quality \
  --manifest "$MANIFEST" --pod5-root "$POD5_ROOT" \
  --calibration configs/platform_quality_polyA2p5per_v2.json \
  --max-reads 100 --workers 2 \
  --output-dir "$HOLYPOLY_WORK_ROOT/results/$NEW_AUDIT_NAME"
```

输出目录必须全新。命令写出 `quality.tsv` 和 `summary.json`。通用 Python 接口为 `holypoly.datasets.platform_quality_v2.assess_platform_quality`，输入完整一维 pA 信号、采样率、原始候选起止点、acquisition_id 及显式 ContinuityConfig。该接口也可直接用于已有的逐读段诊断流程。

## 如何读表

- `status` 仅指复核是否运行成功，失败保留 `failure_reason`。`grade / accepted / reason / endpoint` 仍是 v1 严格等级及其原始解释。表中 `start_sample / end_sample` 是输入候选。合并时请按 read_id 关联并给同名字段加前缀，避免覆盖模型输出。
- `original_spans` 为原支持和跨 head 区间在候选内的并集。`recovered_spans` 是连续性延伸或重搜的结果。各段坐标为原始采样点。固定种子电平，在 5 ms 窗、1 ms 步长上找连续至少 4 ms 的同水平电流，连接上限 8 ms。缺口内有 2 ms 稳定异电平即停止。无种子时在起点后 10 ms 内搜索有上游过渡、连续至少 16 ms 的电流。
- `duration_supported` 标记存在至少 8 ms 的连续分量。`level_spans` 与 `median_levels_pa` 一一对应。至少一个分量中位数通过电平带时 `level_supported` 为真，所有通过分量列入 `matching_spans`。不强选唯一平台，不推断完整性。
- `evidence_reason` 区分保留原区间 retained、延伸 extended、无种子重搜 rediscovered、缺支持 no_support、过短 too_short、电平不符 level_mismatch、低信息 uninformative、未校准 uncalibrated。`rediscovered` 布尔值记录重搜是否命中，即使电平复核未通过也保留。
- 文件 6 中 281 条唯一平台，校准中心 56.869 pA，稳健尺度 4.299 pA，取三倍尺度。配置里的 acquisition_sha256 为 POD5 acquisition ID 的 UTF-8 SHA256。运行时核对采集与采样率，任一不匹配时 `level_calibrated=false`，`level_supported` 为空，仍可查看形态证据。新采集应使用单独校准集重新计算中心和尺度并独立验证。
- 有证据不能证明包含真实 Poly，缺乏证据也不能改成 0 nt。建议分别保留原严格等级与电平证据，结合冲突和缺失原因复核。工具不改写训练 manifest 或正式准入规则。
