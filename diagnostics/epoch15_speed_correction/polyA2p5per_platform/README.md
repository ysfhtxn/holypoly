# polyA2p5per 平台质量与积分研究

[数据集制作改进方案（V5-A / V5-B）](DATASET_V5_PLAN.md)

[四组配对训练消融结果](paired_ablation/REPORT.md) · [训练和复现](paired_ablation/README.md) · [独立文件评估](paired_ablation/outputs/final/tables/)

[完整候选平移、padding 与逐层诊断](encoder_position/REPORT.md) · [训练消融设计](encoder_position/ABLATION.md) · [复现](encoder_position/README.md)

[固定特征与平台质量复核](head_boundary_quality/REPORT.md) · [质量评价入口](../../../docs/platform_quality_v2.md)

[独立文件、末端位置与分母验证](sequential_validation/REPORT.md) · [代码与复现](sequential_validation/README.md)

[后续三项 P0 研究](p0_studies/REPORT.md) · [P0 图表与复现](p0_studies/README.md)

[结果报告](REPORT.md) · [预设方案](PROTOCOL.md) · [补充分析](SENSITIVITY.md) · [汇总图](tables/summary.png) · [电流与积分图](tables/examples.png)

| 内容 | 入口 |
|---|---|
| 纯信号质量评价 | [模块](../../../src/holypoly/datasets/platform_quality.py) · [阈值](../../../configs/platform_quality_v1.json) · [合成测试](../../../tests/unit/datasets/test_platform_quality.py) |
| 样本与计算 | [实验参数](settings.json) · [脚本](scripts/) · [诊断测试](tests/) |
| 读段质量与保留率 | [分组结果](tables/metrics.tsv) · [按长度等权](tables/standardized.tsv) · [按文件](tables/files.tsv) · [按序列 Q](tables/quality.tsv) |
| 专项诊断 | [边界](tables/boundaries.tsv) · [积分拆分](tables/contributions.tsv) · [裁切模拟](tables/counterfactuals.tsv) · [平台并集外残余](tables/residual.tsv) |
| 逐条结果 | [外部工作盘链接](outputs/) · [无标签评分](outputs/evidence.tsv) · [冻结推理](outputs/predictions.tsv) · [逐条审计](outputs/integrals.tsv) |

`outputs` 是指向本机外部工作目录的符号链接。逐条数据、标称弱标签、帧级输出与运行元数据保存在该目录下。没有复制原始测序文件、训练清单或权重。本研究的脚本及汇总留在 Git 忽略的 diagnostics 目录。生产流程未启用新模块。

## 使用质量模块

```python
from holypoly.datasets.platform_quality import assess_platform

quality = assess_platform(signal_pa, sample_rate_hz, head_boundary_sample, len(signal_pa))
```

输入是完整一维电流、采样率及正向 v4 的候选起止点，raw sample 坐标从 0 开始、左闭右开。当前支持正向 poly(A) 与同方向 0 nt 对照。算法不要求标称信息。上游 head 边界仍来自 Dorado 与参考比对。平台质量和区域是否真实含 Poly、是否完整是不同问题。

- `accepted` 表示通过预设稳定性和位置条件。`stable_two_sided` 有两侧过渡支持。`stable_edge_unknown` 右端靠近 raw edge，不能据此判断完整性。
- `review` 为唯一完整落在候选内的支持平台，但存在不稳定、跨界竞争平台、起点过晚或右端证据不足。理由见 `reason`。
- `multiple` 为多平台。`cross_head` 只有跨 head 支持且候选内没有完整支持平台。`weak` 有弱形态，`absent` 未检出，`uninformative` 为低信息信号。以上都不会被自动判成 0 nt。
- `tables` 中 `primary` 为预设严格等级，`cross5` 为探索性近界组，`extended5` 为上述两者并集。`legacy` 只对照原形态加时长比条件，没有叠加序列配额。`long` 为独立文件校准的长平台标志。文件 6 不计入报告评估组。

[远端电流形态](tables/context.tsv) · [长平台风险分层](tables/timing_sensitivity.tsv)

## 复现

在仓库根目录运行。外部根目录可从环境或本地配置解析。子进程仅用 Bonito 独立环境，绘图用父环境。运行前选择一张可用物理 GPU，显存上限 2.8 GiB。按当前设置，最多查四个文件各 60,000 条 BAM 记录，读 2,800 条信号及三条展示案例，预计 1–2 GB 读取、输出低于 100 MB。4 个 CPU 进程及单 GPU，约 8–15 分钟。指令使用全新目录，保留本次结果。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
PY=src/bonito/.venv/bin/python
export HOLYPOLY_WORK_ROOT="${HOLYPOLY_WORK_ROOT:-$(awk '$1=="work_root:" {print $2;exit}' configs/local.yaml)}"
export HOLYPOLY_DATA_ROOT="${HOLYPOLY_DATA_ROOT:-$(awk '$1=="data_root:" {print $2;exit}' configs/local.yaml)}"
export PYTHONPATH="$PWD/src:$PWD/src/bonito:$PWD/$D/scripts" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
: "${CUDA_VISIBLE_DEVICES:?请选择一张物理GPU}"
RUN=$(mktemp -d "$P/replay-XXXXXXXX")
OUT="$HOLYPOLY_WORK_ROOT/results/training_evaluation/epoch15-polyA2p5per-$(basename "$RUN")"
TABLE="$RUN/tables"
export XDG_CACHE_HOME="$PWD/$RUN/cache" MPLBACKEND=Agg
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" TMPDIR="$XDG_CACHE_HOME/tmp"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TMPDIR"
"$PY" -B "$P/scripts/collect.py" "$OUT"
"$PY" -B "$P/scripts/forward.py" "$OUT"
"$PY" -B "$P/scripts/integrate.py" "$OUT"
"$PY" -B "$P/scripts/stats.py" "$OUT" "$TABLE"
"$PY" -B "$P/scripts/residual.py" "$OUT" "$TABLE"
"$PY" -B "$P/scripts/context.py" "$OUT" "$TABLE"
"$PY" -B "$P/scripts/risk.py" "$OUT" "$TABLE"
.venv/bin/python -B "$P/scripts/render.py" "$TABLE"
"$PY" -B "$P/scripts/examples.py" "$OUT" | .venv/bin/python -B "$P/scripts/render_cases.py" "$TABLE"
```
