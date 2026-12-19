# V5-B 门控诊断

固定比较同一批 validation 读段的 A、C 各轮和旧 Epoch 15。只运行 Poly 推理，保留原始回归与独立状态。原训练、数据制作、标签、位置监督和 loss 配置均保持不变。

## 换机器或挂载点

`configs/local.yaml` 不随 Git 分发。示例中的 `/path/to/...` 需要换成本机实际目录。
如果工作目录在另一台机器上通过不同路径挂载，先同步此诊断目录的脚本，再设置三个环境变量。
环境变量优先于 YAML。在已有这三个变量时，可以通过 `--config configs/default.yaml` 跳过本机配置文件。

| 变量 | 新机器上要指向的目录 |
|---|---|
| `HOLYPOLY_WORK_ROOT` | 已有的工作目录，包含 `results/training_evaluation/`、`models/`、`metadata/` |
| `HOLYPOLY_DATA_ROOT` | 本机只读原始数据根目录，与工作目录分开 |
| `HOLYPOLY_POD5_ROOT` | 同一批 POD5 的根目录，挂载点和训练时相同且仍可访问时可省略 |

保留工作目录和 POD5 目录内部的相对层级。程序只在内存中替换原始路径前缀，
不需要编辑 `provenance.json`、`run_summary.json` 或 manifest。预检输出当前使用的三个根目录。
仅有代码仓库无法回放。还需要已有的 V5-A 质量归档、A/C 验证预测、训练摘要、
检查点、Bonito v5 配置与权重、长度 manifest 和原始 POD5。

```bash
printenv HOLYPOLY_WORK_ROOT HOLYPOLY_DATA_ROOT HOLYPOLY_POD5_ROOT
bash diagnostics/v5b_gate_diagnostic/run.sh --config configs/default.yaml --full --dry-run
```

## 运行

从仓库根目录执行。默认使用 `configs/local.yaml`，路径支持 `--config` 和项目环境变量。用 `--prefix` 和 `--seed` 选择配对的训练输出，默认对应 `v5b-pilot-s20260923-A` 和 `v5b-pilot-s20260923-C`。需要配套的 [V5-A 验证质量表](../v5a_epoch15_validation/README.md)、[旧 Epoch 15 归档](../epoch15_speed_correction/outputs/01_validation/REPORT.md) 及其原始输入。仅载入可信的本地 checkpoint。两个 Python 环境沿用项目配置。

先运行只读预检。预检只读验证预测、质量归档与运行元数据，核对顺序、来源和历史逐帧积分，检查模型路径。此阶段无 GPU、POD5 内容读取和输出写入。

```bash
diag=diagnostics/v5b_gate_diagnostic
bash "$diag/run.sh" --full --dry-run
nvidia-smi
```

选择一张物理 GPU。下面用 0 作示例。先做小样本回放，再按需独立启动完整回放。两种规模都需要显式指定 `--run`。省略 `--name` 会按模式、种子和 UTC 时间生成新目录，已有目录不会被覆盖。

```bash
GPU_ID=0 bash "$diag/run.sh" --smoke --run
```

```bash
name="full-20260923-$(date -u +%Y%m%dT%H%M%SZ)"
GPU_ID=0 bash "$diag/run.sh" --full --name "$name" --run
```

| 范围 | 新推理 | 读段数 | 信号 float32 等效 | 模型文件 | 预计单卡用时 |
|---|---|---:|---:|---:|---:|
| 小样本 | A3、C2、C3 | 210 | 11.3 MiB | 约 1.4 GB | 3–8 分钟 |
| 完整验证 | A1–A3、C1–C3 | 6,996 | 376.3 MiB | 约 2.5 GB | 40–70 分钟 |

预计时间按 RTX 3080 估计，显卡共享、磁盘和系统负载可能延长耗时。完整运行建议给外部工作目录预留 1–2 GiB。运行时另读有效长度 manifest 的元数据并校验哈希，按选中的 validation ID 解析行、读取 POD5。每次运行每条读段只取一次信号，CPU 内存中复用右侧补齐的输入。只把图册用的窗口通过匿名管道交给绘图进程，不另存原始信号数组。既有的 4 条计时失败记录不参与模型回放。两种规模都不读取 test 信号或预测。

## 查看及复核

结果位于 `$HOLYPOLY_WORK_ROOT/results/v5b_gate_diagnostic/<name>/`，使用配置文件时以终端打印的路径为准。运行成功后有 `complete.json`。中断或失败的目录须保留作排错，重跑使用新名称。

| 位置 | 用途 |
|---|---|
| `plan.json`、`complete.json` | 配置、输入来源、抽样、GPU、软件、版本、模型、输出校验值和最大复现误差 |
| `01_frames/` | 每个模型的变长逐帧 NPZ 和逐 read 的 `reads.tsv` |
| `02_saturation/by_length.tsv` | 分标称长度的 gate、rate 及饱和比例 |
| `03_decomposition/by_length.tsv` | 长度贡献、带符号偏差及超限比例 |
| `04_read_comparison/` | `paired.tsv`、`changes.tsv`、`pages.tsv` 和同坐标的 `reads.pdf` |
| `05_status_conflict/` | 按状态和长度区间的计数、两个状态分支的交叉表 |
| `06_quality_association/by_flag.tsv` | 同标称长度内质量层级、计时和六个风险标记的分组统计 |
| `07_report/` | `REPORT.md` 与 `summary.pdf` |

完成后在同一终端按输出目录名复核。校验只读外部结果，不访问 GPU、权重、manifest 或 POD5。

```bash
PYTHONPATH=src src/bonito/.venv/bin/python -B "$diag/verify.py" --name "$name"
```

合成测试与代码检查可单独运行。

```bash
PYTHONPATH=src src/bonito/.venv/bin/python -B -m pytest -q -p no:cacheprovider "$diag"
.venv/bin/ruff check "$diag"
.venv/bin/ruff format --check "$diag"
```

诊断指标、定向抽样和结果限制见 [PROTOCOL.md](PROTOCOL.md)。
