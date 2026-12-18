# V5-A 与第 15 轮验证集

先看[中文报告](REPORT.md)和[五页图册](outputs/charts/validation.pdf)。[分析方案](PROTOCOL.md)记录主比较和区间估计方法。报告末尾另列计时稳定的 Tier 3 子组，属于事后观察。

本目录只放脚本、说明和本机的 `outputs` 链接。链接指向外部工作目录下的
`results/training_evaluation/v5a_epoch15_validation`。目录受 Git 忽略。逐条数据只留在外部工作目录，请勿把链接展开复制回仓库。

| 入口 | 内容 |
|---|---|
| [cohort.py](cohort.py) | 校验输入来源、哈希、坐标和顺序，重放逐帧积分 |
| [analysis.py](analysis.py) | 分层、风险、连续指标、0 nt 对照、多因素模型及敏感性分析 |
| [plot.py](plot.py) | 仅使用带校验值的汇总表生成 5 组 PNG、SVG、PDF 和合订版 |
| [check.py](check.py) | 只读复核产物及分母，复算等权差与计时子组 |
| [test_analysis.py](test_analysis.py) | 合成数据和统计计算测试 |
| [分析记录](outputs/analysis.json) | 上游版本、模型归档信息、配置、时间、种子、软件版本与文件校验值 |
| [汇总表](outputs/tables/) | 11 张 TSV，缺失记为 NA，比例以 0 到 1 存储 |
| [图表目录](outputs/charts/) | 正式导出及 [校验记录](outputs/charts/figures.json) |

首轮预览在外部 `figures/` 保留。预览 PDF 的字体类型有兼容性提示，报告引用的 `charts/` 已改用嵌入式 TrueType 字体。PDF 的中文字体只有常规字重。SVG 保留可编辑文字，显示依赖本机字体。

## 输入与范围

- 通过环境变量 `HOLYPOLY_DATA_ROOT`、`HOLYPOLY_WORK_ROOT` 或已有 `configs/local.yaml` 解析路径。使用工作目录下的 `metadata/polyA2p5per-v5-a-70000` 和上游计时有效子集的摘要。
- 验证集来自 [epoch 15 归档](../epoch15_speed_correction/outputs/01_validation/REPORT.md)。读取原始回归、共享状态与逐帧输出。读取两份 V5-A 审计 TSV 时顺序核验全表哈希，在内存中只保留验证行。未用测试预测。
- 保持原候选、原 split、原计时和 `construct_nominal_weak_supervision`。没有改变训练输入。原始样本坐标从 0 开始，左闭右开。未解码原始信号。
- `validation_join.tsv` 含逐条 ID，仅供本地审计。`groups.tsv` 中 arm 的 1、0、−1 分别表示触发、未触发和未知。tier3 的 0 为 Tier 1+2。分文件表和省略一个文件的模型按同一套文件标识升序编号，编号从 1 开始。
- 单次复算约读取 93 MB 元数据及预测归档，输出约 10 MB，使用 CPU，无需 GPU。不同机器运行时间可能不同，当前环境分析和绘图各约十秒。复算前按项目规则确认数据访问范围。

## 本次结果的只读复核

从项目根目录执行。分析与检查使用 Bonito 隔离环境中的 pandas，绘图使用父环境的 Matplotlib。不会加载 Bonito 模型。

```bash
diag=diagnostics/v5a_epoch15_validation
OPENBLAS_NUM_THREADS=1 src/bonito/.venv/bin/python -B "$diag/check.py" \
  --output-name v5a_epoch15_validation
OPENBLAS_NUM_THREADS=1 src/bonito/.venv/bin/python -B -m pytest \
  -p no:cacheprovider -q "$diag/test_analysis.py"
.venv/bin/ruff format --check "$diag"/*.py
.venv/bin/ruff check "$diag"/*.py
```

## 在全新外部目录复算

```bash
diag=diagnostics/v5a_epoch15_validation
name="v5a_epoch15_replay_$(date -u +%Y%m%dT%H%M%SZ)"
OPENBLAS_NUM_THREADS=1 src/bonito/.venv/bin/python -B "$diag/analysis.py" \
  --output-name "$name"
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$diag/plot.py" --output-name "$name"
OPENBLAS_NUM_THREADS=1 src/bonito/.venv/bin/python -B "$diag/check.py" \
  --output-name "$name"
```

输出名必须以 `v5a_epoch15_` 开头。脚本拒绝覆盖已有结果。复算不改变本次报告链接。
