# 第 15 轮 polyA2p5per 完整候选位置诊断

[结论与分组结果](REPORT.md) · [主实验预案](PROTOCOL.md) · [机制对照预案](CONTROLS.md) · [训练消融设计](ABLATION.md) · [前一轮边界实验](../head_boundary_quality/REPORT.md)

本目录包含诊断脚本、合成测试和报告。所有逐读段数据、汇总、图和运行记录在外部工作目录，通过 [outputs](outputs/) 访问。原始文件、正式模型、训练代码和输入清单保持原样。源清单、参数和权重来源见[第 15 轮归档](../../outputs/01_validation/provenance.json)，抽样、去重和盲评记录见[上轮输入](../sequential_validation/outputs/holdout.json)。

| 内容 | 入口 |
|---|---|
| 全部位移与逐层诊断 | [脚本](position_probe.py) · [运行记录](outputs/run.json) · [完整队列及失败原因](outputs/cohort.tsv) · [逐条结果](outputs/paired.tsv) · [逐层特征差](outputs/layers.tsv) |
| 方差、长度和 gate/rate 统计 | [脚本](dispersion.py) · [统计记录](outputs/analysis/analysis.json) · [各组方差](outputs/analysis/variance.tsv) · [分量](outputs/analysis/components.tsv) · [文件分层](outputs/analysis/by_file.tsv) · [逐条变幅](outputs/analysis/per_read.tsv) |
| 固定布局的探索性复核 | [脚本](fixed_spread.py) · [非左位置筛出的读段在原布局的方差集中度](outputs/analysis/fixed_spread.tsv) |
| 冻结预测相对标称 | [各布局和半强度后处理](outputs/analysis/agreement.tsv) · [位置响应](outputs/analysis/effects.tsv) · [层间统计](outputs/analysis/layers.tsv) |
| attention 约束与逐层替换 | [干预](padding_probe.py) · [汇总](control_summary.py) · [运行记录](outputs/controls/run.json) · [对照表](outputs/controls/summary.tsv) · [复现差异](outputs/controls/summary.json) |
| 图与测试 | [绘图](plot_position.py) · [离散程度 PDF](outputs/figures/dispersion.pdf) · [机制 PDF](outputs/figures/mechanism.pdf) · [合成测试](test_position.py) |

## 从仓库根目录复现

使用现有工作盘、上层脚本和未改动的归档。配置 `HOLYPOLY_DATA_ROOT`、`HOLYPOLY_WORK_ROOT` 和单张物理设备编号 `CUDA_VISIBLE_DEVICES`。父环境只用于绘图。每次新建输出路径，不覆盖已有运行。预计读取约 2–4 GB，包含模型和来源校验。两次按 ID 读取 2,096 与 306 条信号，后者属于前者。使用 4 个 CPU 线程和单卡 GPU，PyTorch 分配上限 2.8 GiB，预计 10–20 分钟，结果小于 150 MB。没有完整数据扫描或训练。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
S="$P/encoder_position"
SRC="$P/sequential_validation/outputs"
PY=src/bonito/.venv/bin/python
test -d "$HOLYPOLY_WORK_ROOT"
test -d "$HOLYPOLY_DATA_ROOT"
test -n "$CUDA_VISIBLE_DEVICES"
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/$D/scripts:$PWD/$P/scripts:$PWD/$P/p0_studies:$PWD/$P/sequential_validation:$PWD/$S"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$HOLYPOLY_WORK_ROOT/cache" MPLBACKEND=Agg
export TMPDIR="$XDG_CACHE_HOME" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
OUT="$HOLYPOLY_WORK_ROOT/results/training_evaluation/epoch15-polyA2p5per-position-$(date -u +%Y%m%dT%H%M%SZ)"
"$PY" -B -m pytest -q -p no:cacheprovider "$S/test_position.py"
"$PY" -B "$S/position_probe.py" "$SRC" "$OUT"
"$PY" -B "$S/dispersion.py" "$SRC" "$OUT"
"$PY" -B "$S/padding_probe.py" "$SRC" "$OUT/controls"
"$PY" -B "$S/control_summary.py" "$SRC" "$OUT"
"$PY" -B "$S/fixed_spread.py" "$OUT"
.venv/bin/python -B "$S/plot_position.py" "$OUT"
```

## 读表

- 物理坐标为原信号采样点，0 起点，左闭右开。`offset_sample` 是副本在 12,000 点输入内的偏移，原始候选坐标在 `cohort.tsv`。完整候选指已经去除参考 head 的 raw-edge 区间，未裁短候选。0 nt 单列。模型回归未按状态清零，`shared_status` 编码 0、1、2 对应 poly_present、zero_nt、failure。
- `left/q1/center/q3/right` 分别放在可平移步数的 0、1/4、1/2、3/4、全部处，向下取整。`one/forty` 平移 1、至多 40 个卷积步。`head_only` 仅平移有效 encoder 特征和掩码，`conv_fixed` 将左端有效卷积特征放入居中上下文。
- `abs_dg/abs_dr` 先对齐同一物理帧取绝对差，再按读段平均。后缀 0、1、2 分别是有效帧按顺序等分的前、中、后三段。层号 0 为卷积，1–18 为 Transformer，19 为上采样。`inner` 去掉两端各 3 个卷积 token 或 6 个上采样帧。没有内部帧时该项缺失。
- `share` 是随机位置方差占比，`left_relative_change` 是五位置均值相对左对齐的方差降幅。`half_posthoc` 只在冻结结果上改变分母，未训练。表中 `mae`、`bias` 和 `within10` 均以构建标称弱标签为参照。
