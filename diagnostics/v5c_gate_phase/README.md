# V5-C 逐帧 Gate 和上采样相位诊断

一个 read 的 Gate 总和接近 `floor(T/2)` 时，仍有多种逐帧排列能得到同一总和。
本轮在同一批验证 read 上比较四个冻结终点。C0、C2 训练标称长度上限为
150 nt，C3、C5 上限为 100 nt。C0、C3 保留逐帧 Rate 修正，C2、C5 仅学习全局 α。
全程不更新权重，沿用原状态和长度定义，不评估测试集。

## 运行

在仓库根目录执行。用 `configs/local.yaml` 或环境变量 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT` 指向可访问的工作目录和数据目录。运行机需要原有
`v5c_trajectory` 的完整 2,048 步 **train** 目录、上游归档和已有的
`v5b_length_limits` 信号缓存。请仅加载可信本地权重。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_phase/run.sh
src=trajectory-20261226T071506Z-train
name="phase-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 预检在内存核对结果表、批次、签名和文件属性，包含 P5 时还会打印公式对比。
  权重与缓存内容的哈希、原预测和帧掩码在正式回放时核对。
- `--smoke` 使用相同终点，只取 0、150 nt 各一个原始验证批次，共 32 条。
  正式运行保留上轮 192 条，并按训练种子从 0、20、40 nt 三组各选两个完整批次，
  共 288 条。只按批次、长度和前缀支持选样。P5 始终读取归档中 6,996 条验证记录。
- 单项可用 `p0` 至 `p5` 替换 `all`，每次使用新输出名。例如只做 CPU 分析可执行
  `bash "$diag" p5 --source "$src" --name "$name-cpu" --run`。一起运行会共用原始前向。
- 每次 GPU 回放涉及约 3,405 MiB 缓存和 1,373 MiB 权重，校验及解包会重复读取。
  小样本加正式回放建议按 12–20 GiB 逻辑读取估算，外部目录预留 1 GiB，
  单卡预留约 10 GiB 显存。参考上一轮 RTX 3090 耗时估计，小样本约 3–8 分钟，
  正式约 20–40 分钟，磁盘缓存与负载会影响实际耗时。
- 输出位于 `<work_root>/<results_dir>/v5c_gate_phase/<name>/`。完成后检查
  `complete.json`，异常时保留 `failure.json`。逐 read 表和 HTML 含真实 read ID，
  请保留在工作目录。

## 读表

每项都有 `pN_reads.tsv` 和 `pN_summary.tsv`。P0–P4 按模型、标称长度和干预分组，
各条 read 等权，布尔列均值是 0–1 比例。0 nt 与 failure 单独计数或汇总。
所有预测差都用于分析模型内部机制，包含各状态的回归输出。构建标称长度是弱标签。

| 项目 | 要看的结果 |
|---|---|
| P0 | 查看 `p0_by_match.tsv` 中 `half_match=True` 的 `all_0101`、`all_1010`、`odd_minus_even` 和两个相位的 nt 贡献。模板要求每帧误差不超过 0.01。另见 `p0_by_parity.tsv`。 |
| P1 | 用浏览器离线打开 `p1_gate.html`，在同一条 read 上比较四组。交替模式有较高的相邻差和翻转率、较低的隔帧差。恒定 0.5 的 `near_half` 高，连续开放的 `near_open` 和 `longest_fraction` 高。逐帧 Gate、Rate、nt 贡献和原始区间见 `p1_frames.tsv`。 |
| P2 | 查看 LinearUpsample 两个输出位置的范数、余弦、成对距离和相邻同相位距离。在完整帧对内交换或取平均后重算两个 Poly head。观察 `new_gap`、`strong_reversal` 和 `abs_delta_nt`。 |
| P3 | 在候选前添加 6、12、18、24 个真实或标准化零值样本，固定右端和速度，encoder 后裁回原候选。若 6、18 相比 12、24 更常翻转，且两种前缀一致，支持相位依赖。前缀也会改变上下文，需结合 P2。 |
| P4 | 按 input、block1 至 block4 对比 `centroid_l2`、`logit_gap` 和 `abs_gate_gap`。各层共用末层 Gate 权重作诊断读出，只有 block4 是实际输出。中间读出不能单独证明因果。 |
| P5 | 先看各模型的 `half_matches`、`floor_abs_nt`、`floor_p95_nt` 和 `floor_r2`，再用 `p5_by_length.tsv` 和 `p5_by_parity.tsv` 检查长度和尾帧影响。 |

帧号从候选起点 0 开始。每个完整上采样帧对含一个偶数帧和一个奇数帧。
奇数总帧数的末帧参与长度积分和模板比较，成对统计将它排除。逐帧坐标是按
stride 划分的原始样本区间 `[start,end)`，不表示网络感受野或已验证的 Poly 边界。
`gap` 方向均为奇数减偶数。`strong_reversal` 要求差值符号翻转且前后绝对值都至少 0.5。

P5 令 `s = clip(s_local, 4, 60)`，`u = 6 / s`，`T` 为有效帧数。
原预测由 `u × α × sum(Gate) + rate_correction_nt` 复核。
`raw_duration` 为候选原始样本数除以 s，`open` 为 `u × α × T`，
`half` 为 `u × α × T/2`，`floor` 为 `u × α × floor(T/2)`。
半数匹配要求 `abs(sum(Gate) - floor(T/2)) <= 0.001`。
各公式使用原始参数，不在验证集拟合。R² 以模型回归输出为参照，可为负值，
输出方差为零时记 NA。所有差值衡量公式与模型预测的一致性，不能当作真实长度误差。
