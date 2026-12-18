# polyA2p5per 四组配对训练

[结果与判断](REPORT.md) · [原方案](../encoder_position/ABLATION.md) · [固定参数](design.json) · [训练来源](../../outputs/01_validation/provenance.json) · [历史复核集](../sequential_validation/outputs/holdout.json)

只使用正向 polyA2p5per 的原始候选、原构建标称弱标签和原始状态。每个种子从同一第 15 轮 checkpoint 分别出发，各自重置 AdamW。每臂固定两轮，各 448 步，无早停和择优。诊断代码在 Git 忽略的目录中。逐读段结果、抽样表、权重和元数据均在外部工作盘，本地仅有 `outputs` 符号链接。

| 训练 | 输入布局 | 训练和主评估速度分母 | 同一终点的另一种推理 |
|---|---|---|---|
| A | 左对齐 | 原始 | A_half |
| B | 随机位置 | 原始 | B_half |
| C | 左对齐 | 半强度 | C_raw |
| D | 随机位置 | 半强度 | D_raw |

`zero` 和 `zero_half` 是第 15 轮零步对照，与独立的 0 nt 标称组分开。主比较一律对原始左对齐布局推理，另重放 6 种移动。不使用状态将回归清零。

## 文件与结果

| 步骤 | 代码 | 输出 |
|---|---|---|
| 锁定原始 split 与标称分层抽样 | [paired_data.py](paired_data.py) | [锁定信息](outputs/lock.json) · [选择表](outputs/selection.tsv) |
| 训练等价性与速度变换检查 | [intervention.py](intervention.py) · [pilot.py](pilot.py) | [数值与计时](outputs/pilot.json) |
| 锁定文件 13 | [reserve.py](reserve.py) | [样本流向](outputs/reserve/holdout.json) · [无标称特征](outputs/reserve/evidence.tsv) · [标签](outputs/reserve/labels.tsv) |
| 配对训练 | [train_paired.py](train_paired.py) | [20 个训练终点](outputs/runs/) · [逐轮统计](outputs/runs/epochs.tsv) · [环境和哈希](outputs/runs/completed.json) |
| 固定终点评估 | [evaluate.py](evaluate.py) | [文件 13](outputs/final/complete.json) · [历史文件](outputs/review/complete.json) |
| 配对统计 | [paired_stats.py](paired_stats.py) | [独立文件](outputs/final/tables/) · [机制复核](outputs/review/tables/) |
| 旧实验批大小对照 | [batch_check.py](batch_check.py) | [重放记录](outputs/batch_check/checks.json) |
| 配对与风险核对 | [audit.py](audit.py) | [验证集](outputs/summary/validation.tsv) · [风险判据](outputs/summary/guardrails.tsv) · [哈希](outputs/summary/checks.json) |
| 补充的布局响应比较 | [position_checks.py](position_checks.py) | [独立文件](outputs/position_checks/final.tsv) · [历史复核](outputs/position_checks/review.tsv) |
| 图表与测试 | [figures.py](figures.py) · [test_pairing.py](test_pairing.py) | [分组收益](outputs/summary/final_breakdown.pdf) · [独立文件对比](outputs/summary/final_comparison.pdf) · [离散度](outputs/summary/final_spread.pdf) · [历史复核](outputs/summary/review_comparison.pdf) |

## 复现

在仓库根目录启动。须指定本机已配置的数据根目录、工作盘和一张物理 GPU。外部缓存和旧诊断输入须已就绪。仅进行有界实验，先读取既有两份清单核对 SHA、split、训练中心和来源。训练按 ID 读取 2,492 条信号，试运行也使用这一集合。只在 13 号 BAM 读取前 60,000 条记录，抽样 700 条。统一评估读取 698 和 2,096 条有计时的候选，批大小核对再次按 ID 读取后者。按单张 RTX 3080 和 4 个 CPU 线程，预算约 1–2 小时、若干 GB 读入、2 GB 外部输出、PyTorch 显存上限 4 GiB，另需约 10–16 GiB 主机内存用于缓存。换环境时先复核试运行计时、设备和可用空间。此处复现将新建一套结果。

```bash
set -euo pipefail
umask 077
D=diagnostics/epoch15_speed_correction
P="$D/polyA2p5per_platform"
S="$P/paired_ablation"
SRC="$P/sequential_validation/outputs"
PY=src/bonito/.venv/bin/python
test -d "$HOLYPOLY_WORK_ROOT"
test -d "$HOLYPOLY_DATA_ROOT"
test -n "$CUDA_VISIBLE_DEVICES"
export PYTHONPATH="$PWD/$S:$PWD/src:$PWD/src/bonito:$PWD/$D/scripts:$PWD/$P/scripts:$PWD/$P/p0_studies:$PWD/$P/sequential_validation:$PWD/$P/head_boundary_quality:$PWD/$P/encoder_position"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export XDG_CACHE_HOME="$HOLYPOLY_WORK_ROOT/cache" MPLBACKEND=Agg
test -d "$XDG_CACHE_HOME"
export TMPDIR="$XDG_CACHE_HOME" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export TORCH_HOME="$XDG_CACHE_HOME/torch" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
OUT="$HOLYPOLY_WORK_ROOT/results/training_evaluation/epoch15-polyA2p5per-paired-$(date -u +%Y%m%dT%H%M%SZ)"
"$PY" -B -m pytest -q -p no:cacheprovider "$S/test_pairing.py"
"$PY" -B "$S/pilot.py" "$OUT"
"$PY" -B "$S/reserve.py" "$SRC" "$OUT"
"$PY" -B "$S/train_paired.py" "$OUT"
"$PY" -B "$S/evaluate.py" "$OUT" "$SRC"
"$PY" -B "$S/paired_stats.py" "$OUT" "$SRC"
"$PY" -B "$S/batch_check.py" "$OUT" "$SRC"
"$PY" -B "$S/audit.py" "$OUT"
"$PY" -B "$S/position_checks.py" "$OUT" "$SRC"
.venv/bin/python -B "$S/figures.py" "$OUT"
```

## 口径

- `endpoint.pt` 包含全部可训练参数的终值、优化器、轮次、随机种子和来源指纹。冻结参数由原 checkpoint 补齐。每次加载均核对可训练参数名、权重、种子、组别和配置。每个种子的 B 组保存偏移明细，D 组与之逐轮核对摘要。
- 每个训练样本两次出现，B、D 组用一次原布局和一次平移，步长 12 samples。只平移整段标准化原始候选，原始坐标仍为 0 起点左闭右开区间。保留所有有效帧和不完整末帧。分母为 `clamp(s,4,60)` 或 `clamp(sqrt(s×11.9375),4,60)`，s 为原始 samples/base。序列分支不移动。
- `predictions.tsv` 每个终点每条候选一行，`status` 和 `failure_reason` 记录能否计算。计时失败者保留空预测。`mean_q` 为序列质量，`shared_status` 的 0、1、2 对应 poly_present、zero_nt、failure。五个位置为 left、q1、center、q3、right，按可用平移步数的四分位向下取整。one 和 forty 为 1 和至多 40 步的小幅平移。
- `metrics.tsv` 的 `positive` 为全部正长度逐读段统计，`macro` 先逐标称组再等权平均，`no150` 为不含 150 nt 的正长度。`long` 限正长度且符合已固定的长平台判据。SD 是相对标称残差的总体标准差，单标称组内等于预测标准差。每个统计量先按独立训练终点计算，再平均五个种子。没有将五次预测平均成集成模型。
- `contrasts.tsv` 给出同种子与同读段的差值及 2,000 次配对重抽 95% 分位区间。按文件和标称分层抽读段，独立重抽整组配对种子。比例以 0–1 存储，差值乘 100 为百分点。零步模型固定，重复布局不增加独立样本数。
- `mechanism.tsv` 的 g0–g2、r0–r2 为每条候选有效帧前、中、后三等段的 gate、rate 均值。ma_g 和 ma_r 按同一物理帧对齐后先取绝对变化再等权平均。gate_abs_nt 和 rate_abs_nt 将乘积变化对称拆分后各自取绝对值，二者可能抵消。`position_rms` 是逐读段五位置预测方差的平均值再开方。
- `strata.tsv` 列出分文件和平均 Q 分层。文件 13 同次采集，文件 7、9、11 参与过规则研究。各项统计仅衡量构建标称一致性和位置敏感性，不能证明逐读段真实长度或跨采集表现。

## 最终检查

本次执行了 161 项测试，覆盖新增配对训练、平移、分母变换、配对重抽、计时失败、重放数值、既有平台诊断、TCN、积分、梯度隔离、loss 和参考序列联合训练。全部通过。PyTorch 提示 flex_attention 使用未融合实现。核心 65 个源文件通过 mypy，本目录 12 个 Python 文件通过 Ruff。旧基线使用每批 4 条，本次统一评估每批 8 条。批大小附加检查始终保留两张独立的预测表，具体数值差异见报告。

合成测试使用独立临时目录。完整回归包含一项单 GPU 原生 CTC-CRF 测试，按前述环境选卡。沿用上文变量，额外执行以下命令。

```bash
.venv/bin/ruff check --no-cache "$S"
.venv/bin/ruff format --check --no-cache "$S"
(
    export TMPDIR="$(mktemp -d "$XDG_CACHE_HOME/paired-test-XXXXXXXX")"
    unset HOLYPOLY_WORK_ROOT HOLYPOLY_DATA_ROOT
    "$PY" -B -m pytest -q -p no:cacheprovider \
        "$S/test_pairing.py" "$P/encoder_position/test_position.py" \
        "$P/head_boundary_quality/test_boundary.py" "$P/sequential_validation/test_sequence.py" \
        "$P/p0_studies/test_p0.py" "$P/tests" \
        tests/isolated/models/test_gated_rate_integral.py tests/isolated/models/test_tcn_heads.py \
        tests/isolated/training/test_losses.py tests/isolated/training/test_status_gradient_isolation.py \
        tests/isolated/training/test_reference_joint.py
)
.venv/bin/mypy --cache-dir /dev/null src/holypoly
```
