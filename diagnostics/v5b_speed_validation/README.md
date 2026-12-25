# Max 与 Union 速度校准的内部验证

从完成的 `v5b_speed_limits` 读取速度和预测表，并由其收据定位
`v5b_gate_transfer` 的风险标记、异常平台与前缀对照。六项均在 CPU 上执行。
无需模型权重、原始信号、训练 manifest 或 GPU。保持模型、解码、既有训练和
数据集入口不变。所有指标相对构建标称长度这一弱参考。没有使用独立测试集。

## 运行

先在运行机器的 `configs/local.yaml` 或环境变量中配置有效的
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`，环境变量优先。
从仓库根目录运行，使用已有 Bonito 独立 Python 环境。

```bash
diag=diagnostics/v5b_speed_validation/run.sh
src=speed-20261225T174132Z
name="calibration-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认仅预检，不创建目录。每次全套执行读取约 5.3 MiB 表格，含散列校验
约 11 MiB 逻辑读取。正式运行预计数秒至 1 分钟，工作目录建议预留
50 MiB。输出在 `<work_root>/<results_dir>/v5b_speed_validation/<name>/`。
成功检查 `complete.json`。发生错误时查看终端或 `failure.json`，重跑使用新名称。

单项运行可把 `all` 改成 `p0` 到 `p5` 之一，例如只做交叉验证和配对抽样。

```bash
bash "$diag" p3 --source "$src" --name "$name-p3" --seed 20261226 --bootstrap 2000 --run
```

小样本在每个标称长度与速度稳定性分层中按原顺序取前 8 条，最多抽样 50 次。
P5 小样本从面板每个长度取前 4 条并保留 10 条异常平台，重复 read 合并。
小样本只验证运行链路。原始归档仍通过完整性核验。

## 方法和读表

校准只改变长度积分的分母。以 s 表示局部 samples/nt，m 为训练集中位数。
使用 `s^(1−w) × m^w` 并沿用原模型截断范围。候选时长权重 d 从 300 ms 到
500 ms 线性升至 1，区间外取相应端点。若局部速度对数标准差为 σ，
离散度权重为 `q = 1 − 1/(1+(σ/0.15)^2)`。Max 取 `max(d,q)`，
Union 取 `1−(1−d)(1−q)`。默认参数来自上轮计划。计算权重不读取标称长度，
不改变原 Gate、Rate 或状态。0 nt 为合法负标签，failure 单列。

| 项目 | 观察方法 |
| --- | --- |
| P0 | `p0_reads.tsv` 给出权重与逐 read 回归值。`p0_summary.tsv` 比较原模型、时长、离散度、Max、Union。 |
| P1 | `p1_summary.tsv` 交叉比较时长下端 250、300、350 ms 和上端 450、500、550 ms，固定离散度尺度。可用 `--offset-ms` 改变两侧间距。 |
| P2 | `p2_summary.tsv` 固定时长区间，比较 0.100 至 0.200 的 5 个离散度尺度。可用 `--sd-step` 调整间距。 |
| P3 | `p3_folds.tsv` 记录每折的阈值和表现。`p3_summary.tsv` 中 max 和 union 使用固定参数，oof_max 和 oof_union 汇总各折留出预测。`p3_bootstrap.tsv` 给出固定参数的配对差与 95% 区间。 |
| P4 | `p4_summary.tsv` 检查 0 和 100 nt 的时长、速度、质量、状态、move 和边界分组。缺失证据标为 unknown。`p4_reads.tsv` 的 ae_increase_nt 为正表示偏差变大。 |
| P5 | `p5_extremes.tsv` 与 `p5_extreme_summary.tsv` 检查上一轮 10 条长平台。`p5_summary.tsv` 与 `p5_reads.tsv` 比较 192 条面板的 10 个起点偏移与 12 个窗口及上下文条件。 |

P3 按标称长度和速度稳定性分层，用固定种子打乱并分成五折。分别为 Max 和
Union 在其余四折里从 45 套参数中选择 ±10 nt 范围内条数最多的一套。
并列时依次选择平均绝对偏差较低者和网格顺序靠前者。每条 read 只在留出时
评分一次。配对 Bootstrap 在每个分层内按 read 有放回抽样，对照方案共享索引。
默认随机种子 20261226，抽样使用种子加一。报告固定 Max 和 Union 各自相对
原模型、Union 相对 Max 的百分位区间。区间未纳入参数筛选、历史探索和同批次
样本相关性的影响。交叉验证只检验校准规则在这批验证 read 内的稳定性。

`within10` 是相对标称长度落在 ±10 nt 内的比例，`gain_pp` 是百分点变化。
`ae_gain_nt` 为参考方案的平均绝对偏差减去新方案的平均绝对偏差。
这两个变化量为正都表示改善。优先并列查看 all、20–100、100、150 和 0 组。

P5 固定每条 read 的原始局部速度与离散度，按扰动后有效样本数重算时长权重。
与同一方案未扰动时的长度比较，`abs_delta_nt` 越小越稳定。
`abs_locked_delta_nt` 沿用原始权重，`abs_shift_gain_nt` 为原模型绝对变化减去
校准后绝对变化。P5 汇总的 gt10、status_changed 和 worsened_gt5 均为条数。
这些对照复用归档预测，无法评估边界偏移导致速度估计本身变化的影响。
异常平台是从现有面板挑出的高风险案例，无法验证真实大于 150 nt 的性能。
