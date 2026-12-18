# polyA2p5per · 三项 P0 专项研究

[报告](REPORT.md) · [图](tables/p0.png) · [PDF](tables/p0.pdf) · [上轮诊断](../README.md)

| 内容 | 文件 |
|---|---|
| 设计 | [预设规则](PROTOCOL.md) · [参数](design.json) · [探索性电平复核](LEVELS.md) |
| 电流、计时与模型贡献 | [无标签算法](morphology.py) · [逐条提取](measure.py) · [统计](analysis_p0.py) |
| 延伸验证 | [电平](levels_p0.py) · [合成压力测试](stress.py) · [合成单元测试](test_p0.py) · [绘图](plot_p0.py) |
| 外部工作盘 | [无标称逐条结果](outputs/features.tsv) · [分段](outputs/thirds.tsv) · [运行记录](outputs/run.json) |
| 来源 | [原推理环境和 checkpoint 哈希](../outputs/forward.json) · [原抽样](../outputs/collection.json) · [模型及训练来源](../../outputs/01_validation/provenance.json) |
| 汇总记录 | [主分析](tables/aggregate.json) · [电平](tables/levels.json) · [压力测试](tables/stress.json) |

仅作独立诊断。目录按原约定在 Git 忽略的 diagnostics 下，本地保存脚本、说明与匿名汇总，`outputs` 链接外部工作盘。逐条特征按 read_id 关联[原证据](../outputs/evidence.tsv)和[预测状态及失败原因](../outputs/predictions.tsv)。`features.tsv` 的 `nt` 指唯一平台内部积分，`thirds.tsv` 的 `nt` 指各段贡献。缺测记为 NA。无锚点时无法确定是否发生停滞，`main_gaps=0` 需结合 `coverage` 和 `anchors` 阅读。坐标为原始采样点，从零开始，左闭右开。时间分段按采集顺序。没有改写 head、训练标签、状态、loss、权重或旧输出。

表中 `original` 表示原支持的并集，`grow3/8/16` 是连接上限，`veto` 表示 8 ms 加稳定异电平检查，`researched` 表示无种子时的重搜命中。合并前后都只取候选内部分。模拟表的 `guard_*` 为只保留并集及两侧 10 ms，`only_*` 为只保留并集，缺证据则回退到完整预测。`main_25` 等为对风险段减权 25%，`uniform_*` 是同条平台等时长的均匀折扣。分组 `seed` 始终指原有支持者，`missing` 为原无支持者，`rescued` 为其中重搜命中者。`sd` 为预测减标称的总体标准差。

## 复现

仓库根目录运行。先准备[原诊断](../README.md)的完整外部输出。下列命令新建独立目录，不覆盖归档。四份 BAM 各限前 60,000 条，合计约 327 MB。POD5 按选定的 2,800 个 ID 读取两次，每次约 167 MB 解码后电流，另有读取索引和归档帧开销。外部新增逐条文件约 3 MB，主分析、补充及绘图合计约 1–3 分钟，CPU，未调用 GPU 和模型前向。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
S="$P/p0_studies"
PY=src/bonito/.venv/bin/python
export HOLYPOLY_WORK_ROOT="${HOLYPOLY_WORK_ROOT:-$(awk '$1=="work_root:" {print $2;exit}' configs/local.yaml)}"
export HOLYPOLY_DATA_ROOT="${HOLYPOLY_DATA_ROOT:-$(awk '$1=="data_root:" {print $2;exit}' configs/local.yaml)}"
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/$D/scripts:$PWD/$P/scripts:$PWD/$S"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
RUN=$(mktemp -d "$S/replay-XXXXXXXX")
OUT="$HOLYPOLY_WORK_ROOT/results/training_evaluation/epoch15-polyA2p5per-p0-$(basename "$RUN")"
TABLE="$RUN/tables"
export XDG_CACHE_HOME="$PWD/$RUN/cache" MPLBACKEND=Agg
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p "$TMPDIR"
"$PY" -B -m pytest -q -p no:cacheprovider "$S/test_p0.py" "$P/tests"
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/unit/datasets/test_platform_quality.py
"$PY" -B "$S/measure.py" "$P/outputs" "$OUT"
ln -s "$OUT" "$RUN/outputs"
"$PY" -B "$S/analysis_p0.py" "$P/outputs" "$OUT" "$TABLE"
"$PY" -B "$S/levels_p0.py" "$P/outputs" "$OUT" "$TABLE"
"$PY" -B "$S/stress.py" "$TABLE"
.venv/bin/python -B "$S/plot_p0.py" "$TABLE"
```

只需复核已有帧的汇总时，可将 OUT 指向已有的外部结果，使用新 TABLE 目录，执行 `analysis_p0.py`、`stress.py`、`plot_p0.py`。绘图同时依赖电平汇总，跳过 `levels_p0.py` 时需将原 `tables/levels.tsv` 链接到新 TABLE 中。
