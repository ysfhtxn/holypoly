# 固定特征与平台质量复核的复现说明

[结果报告](REPORT.md) · [预设方案](PROTOCOL.md) · [图表](tables/summary.pdf) · [仅运行平台评价](../../../../docs/platform_quality_v2.md)

仅复用上一轮正向 polyA2p5per 的文件 7、9、11 既有读段。无新训练、BAM 扫描、标签或模型更新。训练与序列 manifest、模型配置、原训练 loss 和 checkpoint 来源见[第 15 轮归档](../../outputs/01_validation/provenance.json)。历史输入与抽样见[样本记录](../sequential_validation/outputs/holdout.json)、[冻结前向](../sequential_validation/outputs/02.json)和[配对参数](../sequential_validation/lock.json)。质量参照见[配置](../../../../configs/platform_quality_polyA2p5per_v2.json)。

| 任务 | 代码 | 记录 |
|---|---|---|
| 复用同一张量干预长度 head | [head_mask.py](head_mask.py) | [初次单卡](outputs/head.json) · [原设备复跑](outputs/same_device/head.json) |
| 对齐物理帧、积分分解和重抽样 | [head_summary.py](head_summary.py) | [配对汇总校验](tables/head_summary.json) |
| 仅用信号和采集元数据重放质量判定 | [quality_replay.py](quality_replay.py) | [执行记录](outputs/quality/run.json) · [信号质量](outputs/quality/quality.tsv) |
| 合并既有预测与标称分组 | [quality_summary.py](quality_summary.py) | [十项核对](tables/quality_summary.json) · [分组结果](tables/quality.tsv) |
| 生成本批复核清单 | [review_cases.py](review_cases.py) | [复核清单](outputs/quality/review_cases.tsv) · [校验记录](outputs/quality/review.json) |
| 画图和合成测试 | [figure.py](figure.py) · [test_boundary.py](test_boundary.py) | [汇总图](tables/summary.png) |

本轮运行使用项目 6db654c、Bonito b98e618 和上表脚本哈希，Python 3.11.14、PyTorch 2.9.1+cu128、CUDA 12.8、RTX 3080。模型归档种子 20260923，分层重抽种子 20261216。两次推理分开执行，每次仅可见一张 GPU。首次使用设备 1，复跑使用归档对应的设备 0。上次预测和本次逐帧重建存在微小数值差异，详见[报告](REPORT.md)。原始电流均只读。运行记录与逐条数据位于本机外部工作目录，通过 [outputs](outputs/) 访问。

## 从仓库根复现

保留上层诊断代码、归档和原外部数据链接。设置现有的 `HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`，分别设置 `FIRST_GPU` 和 `ARCHIVE_GPU` 为单张物理 GPU 编号，两次可以相同。命令把脚本和匿名汇总也放到新的外部工作目录，避免覆盖已有表格。预计读取约 3.5 GB，包含模型及来源校验、两次各 242 条信号和一次 2,100 条信号，预计输出小于 30 MB，不含运行库缓存。使用 4 个 CPU 工作进程，单卡 PyTorch 显存分配上限 2.8 GiB，预计 5–12 分钟。仅做清单质量评价时可使用[独立 CPU 命令](../../../../docs/platform_quality_v2.md)，无需模型。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
S="$P/head_boundary_quality"
SRC="$P/sequential_validation/outputs"
PY=src/bonito/.venv/bin/python
test -d "$HOLYPOLY_DATA_ROOT"
test -d "$HOLYPOLY_WORK_ROOT"
test -n "$FIRST_GPU"
test -n "$ARCHIVE_GPU"
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/$D/scripts:$PWD/$P/scripts:$PWD/$P/p0_studies:$PWD/$P/sequential_validation"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
BASE="$HOLYPOLY_WORK_ROOT/results/training_evaluation"
"$PY" -B -c 'from collect import check_output; import sys; from pathlib import Path; check_output(Path(sys.argv[1]) / "replay")' "$BASE"
R=$(mktemp -d "$BASE/epoch15-polyA2p5per-replay-XXXXXXXX")
OUT="$R/outputs"
export XDG_CACHE_HOME="$R/cache" MPLBACKEND=Agg
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TMPDIR="$XDG_CACHE_HOME/tmp"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
mkdir -p "$R/tables" "$TMPDIR"
cp "$S"/*.py "$S/PROTOCOL.md" "$R/"
CUDA_VISIBLE_DEVICES="$FIRST_GPU" "$PY" -B "$R/head_mask.py" "$SRC" "$OUT"
CUDA_VISIBLE_DEVICES="$ARCHIVE_GPU" "$PY" -B "$R/head_mask.py" "$SRC" "$OUT/same_device"
"$PY" -B "$R/head_summary.py" "$SRC" "$OUT/same_device"
"$PY" -B "$R/quality_replay.py" "$SRC" "$OUT"
"$PY" -B "$R/quality_summary.py" "$SRC" "$OUT"
"$PY" -B "$R/review_cases.py" "$SRC" "$OUT"
.venv/bin/python -B "$R/figure.py"
printf '%s\n' "$R"
```

`head_summary.py` 使用原归档容差。设备或库版本不同时，原始预测核对可能中止。请保留运行记录和差值，单独检查复现条件。诊断脚本检查固定读段数、输入哈希及旧实现一致性，仅适用于该批数据。新样本请使用质量评价模块。

## 读表

- `shift` 以帧为单位。40 和 80 分别为 48 和 96 ms。`end` 和 `front` 各屏蔽一端。长组和其余组由旧平台计时阈值划分。`long150_high` 为干预前高于标称超过 10 nt 的 150 nt 长平台。
- [mass.tsv](tables/mass.tsv) 的 `removed` 存储被移除积分的正值。净变化等于 `head_change + reencode_change - removed`。区间分层重抽以读段为单位。[locality.tsv](tables/locality.tsv) 中的 `outside` 包含距新边界最近 30 帧以外的全部保留帧，`next20` 是其中最近的 20 帧。
- [windows.tsv](tables/windows.tsv) 的 w0、w80、w160 分别对应约 36、132、228 ms。字段后缀 end、front 为各自相对未干预的配对变化，contrast 为后者作对照的末端减前端差值。extra 为整模型与仅改长度 head 的对照差之差。
- [quality.tsv](tables/quality.tsv) 的 `n` 包含原计时失败者，差值指标只使用 `valid`。同一读段可以出现在多个子组。标称构建长度只在后验分层中使用。
