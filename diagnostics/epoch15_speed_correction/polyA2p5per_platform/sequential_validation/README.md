# polyA2p5per 同次采集独立文件验证

[结果](REPORT.md) · [图表](tables/summary.png) · [预设方案](PROTOCOL.md) · [锁定参数](lock.json) · [上轮诊断](../p0_studies/REPORT.md)

1. [文件隔离与抽样](holdout.py)和[覆盖率汇总](summaries.py)。[汇总](tables/01_coverage.tsv)、[配对变化](tables/01_paired.tsv)。原样调用旧抽样器的选择过程，替换测量任务，延用历史文件 6 的电平参照。核对上轮校准、规则代码和来源指纹。
2. [干预及对齐](endpoint.py)、[冻结前向](run_frozen.py)、[配对统计](position_stats.py)。[全部符合条件的窗口](tables/02_effects.tsv)、[所有距离均可评估的配对窗口](tables/02_distance.tsv)。end 和 front 各去掉等量后端和前端信号。replace 把去掉的后段替换成切点前等长片段的时间反转，extend 在原末端附加最后等长片段的时间反转。reference 取原信号上与前三者对应的窗口。at_edge 取与延长实验对应的原末端窗口。nt 仅为共同窗口的积分。rate 为该窗逐帧简单平均。首尾人工拼接段不计分。
3. [速度及耦合分析](coupling.py)。模型重放在位置实验写完 02.json 后才修改分母输入，并保存逐帧差异的最大值。全部原始回归的速度消融使用无 padding 的帧，保留未按状态清零的口径。

## 复现

保留同一目录上层的历史脚本、归档及外部输出链接。在仓库根运行。只读新文件各前 60,000 条 BAM 记录、两次各 2,100 条选定信号及训练来源校验所需文件。预留约 2.5 GB 读取及 70 MB 输出预算，4 个 CPU 进程、单张 GPU，PyTorch 显存上限 2.8 GiB，约 5–15 分钟。真实逐条数据、时间戳与环境记录保存在[外部工作盘](outputs/)，本地为 Git 忽略的诊断代码和汇总。保留以前版本，示例创建新目录。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
S="$P/sequential_validation"
PY=src/bonito/.venv/bin/python
export HOLYPOLY_WORK_ROOT="${HOLYPOLY_WORK_ROOT:-$(awk '$1=="work_root:" {print $2;exit}' configs/local.yaml)}"
export HOLYPOLY_DATA_ROOT="${HOLYPOLY_DATA_ROOT:-$(awk '$1=="data_root:" {print $2;exit}' configs/local.yaml)}"
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/$D/scripts:$PWD/$P/scripts:$PWD/$P/p0_studies:$PWD/$S"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
RUN=$(mktemp -d "$S/replay-XXXXXXXX")
OUT="$HOLYPOLY_WORK_ROOT/results/training_evaluation/epoch15-polyA2p5per-$(basename "$RUN")"
TABLE="$RUN/tables"
export XDG_CACHE_HOME="$PWD/$RUN/cache" MPLBACKEND=Agg
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TMPDIR="$XDG_CACHE_HOME/tmp"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
mkdir -p "$TMPDIR"
: "${CUDA_VISIBLE_DEVICES:?请选择一张物理 GPU}"
"$PY" -B -m pytest -q -p no:cacheprovider "$S/test_sequence.py"
"$PY" -B "$S/holdout.py" "$OUT"
ln -s "$OUT" "$RUN/outputs"
"$PY" -B "$S/summaries.py" "$OUT" "$TABLE"
"$PY" -B "$S/run_frozen.py" "$OUT" "$TABLE/01.json"
"$PY" -B "$S/position_stats.py" "$OUT" "$TABLE"
"$PY" -B "$S/coupling.py" "$OUT" "$TABLE"
"$PY" -B "$S/sensitivity.py" "$OUT" "$TABLE"
.venv/bin/python -B "$S/figure.py" "$TABLE"
```
