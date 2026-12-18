# 第 15 轮速度校正

**[当前研究 | 仅 polyA2p5per 的平台质量、边界与积分审计](polyA2p5per_platform/REPORT.md)** · [代码与复现](polyA2p5per_platform/README.md)

以下为历史存档。当前研究仅采用 polyA2p5per。

**[追加研究报告](FOLLOWUP.md)** · [方案](FOLLOWUP_PROTOCOL.md) · [复筛图](outputs/05_transfer_qc/transfer.png) · [60 nt 积分](outputs/06_sixty_audit/cases.png) · [短训消融](outputs/07_training_ablation/training.png)

[查看两次采集的验证报告](REPORT.md) · [打开对比图](outputs/04_comparison/comparison.png) · [下载 PDF 图](outputs/04_comparison/comparison.pdf) · [查看固定方案](PROTOCOL.md)

| 目录 | 内容 |
| --- | --- |
| [outputs/01_validation](outputs/01_validation/REPORT.md) | 上一轮 6,996 条 validation 诊断的完整快照，包括 9 种分母的探索性比较、积分拆分、原脚本和复现记录 |
| [outputs/02_same_run_test](outputs/02_same_run_test/metrics.tsv) | 第 15 轮同次采集 test，使用历史导出的原始回归值和同源计时表 |
| [outputs/03_other_run](outputs/03_other_run/metrics.tsv) | poly0per 的独立采集 test，含计时、直接前向、模型身份和 ID 排重核对 |
| [outputs/04_comparison](outputs/04_comparison/audit.json) | 两组对比图与本次统计运行记录 |
| [outputs/05_transfer_qc](outputs/05_transfer_qc/standardized.tsv) | 两批独立校准、同流程新抽样、旧组复审及按长度等权的跨来源比较 |
| [outputs/06_sixty_audit](outputs/06_sixty_audit/summary.tsv) | 340 条 60 nt 读段的逐帧积分、边界与高估分类 |
| [outputs/07_training_ablation](outputs/07_training_ablation/contrasts.tsv) | 两种顺序、三种训练分母与三种推理分母交叉比较 |
| [scripts](scripts/) | 固定校正公式、计时提取、冻结前向、配对统计、绘图 |
| [tests](tests/) | 不依赖真实测序数据的合成测试 |

迁移前后按 SHA-256、文件大小与纳秒级修改时间校验了全部 32 个文件，清单见 [migration.json](outputs/migration.json)。快照中的历史命令与来源路径按运行时原文保存，原外部诊断目录已迁移。上次诊断的阅读入口现为 [01_validation/REPORT.md](outputs/01_validation/REPORT.md)。如需重跑前一阶段，按原报告将 SRC 设为此快照，DEST 使用外部 work root 下的全新运行目录。

## 复现本次验证

在仓库根目录运行。使用已配置的 HOLYPOLY_WORK_ROOT 和 HOLYPOLY_DATA_ROOT，未设置时从 configs/local.yaml 读取。CUDA_VISIBLE_DEVICES 指定一张空闲物理卡。以下命令复用历史归档，测试输出写入新建目录，避免覆盖本次记录。外部数据需保留在原位置，原始信号文件、BAM、模型和训练清单均不复制。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
export HOLYPOLY_WORK_ROOT="${HOLYPOLY_WORK_ROOT:-$(awk '$1=="work_root:" {print $2;exit}' configs/local.yaml)}"
export HOLYPOLY_DATA_ROOT="${HOLYPOLY_DATA_ROOT:-$(awk '$1=="data_root:" {print $2;exit}' configs/local.yaml)}"
export PYTHONPATH="$PWD/src:$PWD/src/bonito" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
: "${CUDA_VISIBLE_DEVICES:?请选择一张空闲物理 GPU}"
REPLAY="$PWD/$D/replay-$(date -u +%Y%m%d-%H%M%S)"
OUT="$REPLAY/outputs"
mkdir "$REPLAY" "$OUT"
mkdir "$OUT"/{01_validation,02_same_run_test,03_other_run,04_comparison,cache}
cp "$D/PROTOCOL.md" "$REPLAY/PROTOCOL.md"
cp "$D/outputs/01_validation"/{analysis_check.json,provenance.json,reads.tsv} "$OUT/01_validation/"
export XDG_CACHE_HOME="$OUT/cache" MPLBACKEND=Agg MPLCONFIGDIR="$OUT/cache/mpl"
export TMPDIR="$OUT/cache/tmp" CUDA_CACHE_PATH="$OUT/cache/cuda"
export TORCH_HOME="$OUT/cache/torch" TRITON_CACHE_DIR="$OUT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$OUT/cache/inductor" NUMBA_CACHE_DIR="$OUT/cache/numba"
mkdir "$TMPDIR"
PY=src/bonito/.venv/bin/python
MANIFEST="$HOLYPOLY_WORK_ROOT/metadata/poly0per-head-poly-v4-polyA-6000pergroup/manifest.tsv"
RUN=head-free-qc-gated-polyA2p5per-final10000-20261214-125944-s-local-valid
TEST="$HOLYPOLY_WORK_ROOT/results/training_evaluation/$RUN/resume-20261215-113206-2010561/test-best-validation"
"$PY" -B -m pytest -q -p no:cacheprovider "$D/tests"
"$PY" -B "$D/scripts/get_timing.py" "$MANIFEST" "$OUT/03_other_run" --max-records 300000
"$PY" -B "$D/scripts/other_run.py" "$MANIFEST" "$OUT/01_validation" "$OUT/03_other_run"
"$PY" -B "$D/scripts/compare.py" "$OUT" "$TEST"
.venv/bin/python -B "$D/scripts/plot.py" "$OUT"
```

原始运行使用了物理 GPU 1，模型固定映射为 cuda:0。不同机器可选择其他空闲设备。分析所需计时参考和清单的原路径由既有 provenance 解析。复现时应先确认计算预算，约读 30 万条 BAM 记录、700 条 POD5 信号、模型及工作盘元数据，单卡前向约 2 分钟。不要将此目录内的逐 read 结果或实验记录提交到 Git。

## 复现追加研究

先设好前一节中的 D、PY、PYTHONPATH、原始与外部工作根目录、单卡 CUDA_VISIBLE_DEVICES 以及缓存环境变量。保留 01–03 归档。以下仅为复现，已完成的结果无需再次运行。预计读 A 和 B 的 BAM 各前 30 万条，针对 B 旧流程另查相同前缀一次，有限 UUID 的 POD5、清单和模型合计约 2–4 GB，CPU 四进程及单 GPU，RTX 3080 约 12–20 分钟。新输出使用权限受限的独立目录。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
PY=src/bonito/.venv/bin/python
: "${CUDA_VISIBLE_DEVICES:?请指定一张空闲物理卡}"
: "${HOLYPOLY_WORK_ROOT:?请设置外部工作根目录}"
: "${HOLYPOLY_DATA_ROOT:?请设置原始数据根目录}"
export PYTHONPATH="$PWD/src:$PWD/src/bonito" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
REPLAY=$(mktemp -d "$PWD/$D/followup-XXXXXXXX")
OUT="$REPLAY/outputs"
mkdir "$OUT"
mkdir "$OUT"/{05_transfer_qc,06_sixty_audit,07_training_ablation,cache}
cp "$D/FOLLOWUP_PROTOCOL.md" "$REPLAY/"
for name in 01_validation 02_same_run_test 03_other_run
do
    ln -s "$PWD/$D/outputs/$name" "$OUT/$name"
done
export XDG_CACHE_HOME="$OUT/cache" MPLBACKEND=Agg MPLCONFIGDIR="$OUT/cache/mpl"
export TMPDIR="$OUT/cache/tmp" CUDA_CACHE_PATH="$OUT/cache/cuda"
export TORCH_HOME="$OUT/cache/torch" TRITON_CACHE_DIR="$OUT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$OUT/cache/inductor" NUMBA_CACHE_DIR="$OUT/cache/numba"
mkdir "$TMPDIR"
META="$HOLYPOLY_WORK_ROOT/metadata/polyA2p5per-final10000-20261214-125944"
ALT="$HOLYPOLY_WORK_ROOT/metadata/poly0per-head-poly-v4-polyA-6000pergroup"
Q="$OUT/05_transfer_qc"
T="$OUT/07_training_ablation"
"$PY" -B "$D/scripts/transfer.py" "$Q" "$META" "$ALT" | tee "$Q/collection.log"
"$PY" -B "$D/scripts/centres.py" "$Q" "$ALT/manifest.tsv" | tee "$Q/centres.log"
"$PY" -B "$D/scripts/replay.py" "$Q" | tee "$Q/forward.log"
"$PY" -B "$D/scripts/analysis.py" "$Q" | tee "$Q/analysis.log"
.venv/bin/python -B "$D/scripts/followup_plot.py" "$OUT"
"$PY" -B "$D/scripts/ablate.py" "$T" "$ALT/manifest.tsv" | tee "$T/run.log"
"$PY" -B "$D/scripts/learning.py" "$T"
.venv/bin/python -B "$D/scripts/learning_plot.py" "$T"
```

`05_transfer_qc/as_run/` 留存当次计算的代码快照和已被替代的计数文件，仅作校验。复现使用 `scripts/` 下的最终版本。初次起点复核中止日志为 `07_training_ablation/training.log`，完整训练用 `run.log`。每个队列的明细和归档均由 Git 忽略。不得将外部数据或路径记录提交到版本库。
