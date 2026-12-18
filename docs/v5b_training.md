# V5-B 三组训练对照

独立入口为 `scripts/run_v5b_training.sh`。在训练时给长度和序列两路传入不同的抽样索引，
保留原始 manifest、split、候选区间和标签。V4、[V5-A](dataset_v5_a.md) 和
[常规联合训练](reference_joint_training.md) 的命令不变。

## 1. 本地准备与预检

需要已完成的正向 V5-A 目录和同一来源的验证归档 `provenance.json`。
归档提供已排除计时缺失项的长度、序列清单路径和 SHA256，以及原始 Bonito 配置与权重来源。
两张有效清单位于同一目录。该目录的 `summary.json` 记录上游两张清单和计时表哈希、
各 split 条数及缺失计时数。V5-A 目录需要保留原配套计时表和审计表。
归档只用于确定配套输入，训练不载入已训练过的 Poly checkpoint 或历史预测。

在项目根目录执行。下例使用本机已有的验证归档，`diagnostics/` 受 Git 忽略。
其他机器需要提供自己的配套归档。默认使用 `configs/local.yaml`，可传 `--config`。
模型与清单由归档定位，需位于配置的外部工作目录内。
若没有配置 `HOLYPOLY_POD5_ROOT` 或 `paths.pod5_root`，V5-B 使用命令行指定的
归档中经哈希核验的 `run_summary.json` 所记录的独立 POD5 根目录。
已配置的路径无效时直接报错。

```bash
dataset=metadata/polyA2p5per-v5-a-70000
archive=diagnostics/epoch15_speed_correction/outputs/01_validation/provenance.json

bash scripts/run_v5b_training.sh \
  --dataset-dir "$dataset" --provenance "$archive" \
  --run-id v5b-pilot --dry-run
```

默认只读。预检会读全部配套元数据，检查 POD5 路径存在性、清单哈希、关联、split、
标称、坐标、原始计时、缺失原因和所有计划轮次的两路抽样。不会读取 POD5/BAM 内容、
模型权重、历史预测或使用 GPU，不新建输出目录。7 万条队列预计读取约 0.6 GB
元数据，CPU 分钟级。按项目数据访问规则确认范围后运行。

输出最后一行是 JSON。关注 `runs`、`validation`、`steps_per_arm`、`study_budget`、
`excluded` 及 `preflight`。其中 `preflight` 展示每组第一轮的详细配额。
`logical_float32_gib` 为两路训练和验证整条信号折算量，含首次序列验证。
实际压缩读取量和缓存开销会有差异。

## 2. 先做短程检查，再做完整对照

在同一终端沿用上面的两个变量，显式设置 `GPU_ID` 为一张可用物理 GPU 的编号。
默认不会选择 GPU。下面两条命令分别启动短程检查和正式对照，按需分开执行。

```bash
GPU_ID="${GPU_ID:?请先选择单张物理 GPU}" bash scripts/run_v5b_training.sh \
  --dataset-dir "$dataset" --provenance "$archive" \
  --run-id v5b-pilot --smoke-steps 8 --run
```

短程检查各组只跑一轮，最多 8 步。两路验证每个标称长度各取第一条可用记录。
短程输出带 `-smoke` 后缀，跳过配对统计区间，仅用于检查数据与训练链路。
即使只跑少量步数也会保存 checkpoint。正式训练仍从头初始化。

```bash
GPU_ID="${GPU_ID:?请先选择单张物理 GPU}" bash scripts/run_v5b_training.sh \
  --dataset-dir "$dataset" --provenance "$archive" \
  --run-id v5b-pilot --epochs 3 --batch-size 16 \
  --seed 20260923 --variable-weight 0.5 --run
```

默认按 A、B、C 顺序在同一张 GPU 上独立训练。以历史 RTX 3080 计时估计，
该队列三组各 3 轮约 10–14 GPU 小时，长度分支原信号约 30 GiB（float32 等效），
另有参考序列分支。checkpoint 建议至少预留 5 GiB，另留日志、逐条预测与缓存空间。
总规模以预检输出为准。正式实验换种子可再用 20260924、20260925。相同名称和种子
不会覆盖旧结果。单独调试可用 `--arm A`、`--arm B` 或 `--arm C`，单组没有配对报告。
此入口仅支持新实验，不接受历史权重初始化或中途续训。

## 3. 实验定义

| 组别 | 长度和序列两个训练流的规则 |
|---|---|
| A | 按原比例抽取。正式长度训练每条可用读段恰好一次 |
| B | 包括 0 nt 在内，只用 Tier 1+2，池内打乱、用尽再重抽 |
| C | 保留稳定计时的所有层级，正长度波动计时相对权重默认 0.5，0 nt 与 A 逐条相同 |

- 先固定各标称的配额和每个 batch 的标称顺序，再分别抽取读段。相同种子下所有组的
  标称顺序一致。同一批不允许重复 ID。抽样池为空或容量不足会明确报错。
- 长度与状态按可用训练长度清单的原始标称分布。序列路每步使用一条已有的真实
  reference head，按可用序列清单的训练标称分布用最大余数法分配步数。
  两路 ID 可不同，均只使用 train。未通过序列筛选的读段不会被补造序列。
- C 在每一路、每个正标称组内独立分配。设抽样次数为 K，稳定、波动池大小为 S、V，
  波动次数为 `round(K × w × V / (S + w × V))`，余下为稳定次数，`0 < w ≤ 1`。
  权重只改变抽样频率。0 nt 不降采样，计时缺失在三组共同排除并记录原因。
- 参考队列按汇总计数推算，正式每轮 55,990 条长度样本，3,500 步，最后一批 6 条。
  A、B、C 各自约覆盖 55,990、14,479、51,244 条不同长度读段。
  B 的 80 nt 仅 510 条可用，每轮重复 15 或 16 次，需检查过拟合。
- 三组共享初始参数校验值，独立优化器，原始 Bonito v5、TCN 门控积分、
  12,000 点输入、未校正的原始 `s_local`。仅解冻最后一层 Transformer 和 Poly heads。
  head 与 encoder 学习率为 0.001 和 0.00001，梯度裁剪 2。长度 Huber（10 nt）、
  状态 CE 和原生 CTC-CRF 系数为 1、1、0.1，不监督 location。无自动早停或降学习率。
- 正式验证保持两个原 validation split 的全部有效读段，含 Tier 3 和困难负样本。
  按固定最后一轮比较。两路都不运行 test。普通联合训练仍按原逻辑选轮和评估。

## 4. 查看结果

输出均位于外部 `work_root`。每个训练目录的名称为 `<run-id>-s<seed>-<arm>`，
短程运行在组别前加 `-smoke`。

| 位置 | 内容 |
|---|---|
| `models/<名称>/` | 每轮 checkpoint 和最新副本，含联合配置与抽样策略 |
| `logs/<名称>/train.jsonl` | 训练和验证损失、步数、序列编辑率、等权正长度指标 |
| `results/training_evaluation/<名称>/sampling_*.json` | 两路抽样次数、覆盖、重复分布、来源、索引与 ID 顺序 SHA256 |
| 同目录 `validation_*.tsv` | 每条验证记录的原始回归值、共享状态、标称弱标签及审计信息 |
| 同目录 `metrics_*.json` | 按长度、Tier、计时和 0 nt 分组，含 ±1/5/10 比例、偏差及状态错分 |
| 同目录 `run_summary.json` 和 `best_checkpoint.json` | 复现参数，V5-B 固定最后一轮 |
| `results/training_evaluation/<run-id>-s<seed>-comparison/comparison.json` | 三组最后一轮汇总，以及 B−A 和 C−A 的同读段配对比较 |

主要看 `arms` 下各组的 `equal_positive` 和 `paired_equal_positive`。
后者按标称长度分层、配对抽样 2,000 次，各正长度等权。平均绝对差减小和 ±10 nt 比例
增大表示更接近构建标称。比例按 0 到 1 保存，乘 100 得到百分点变化。
另看 80、100、150 nt，0 nt 的严格超限计数、状态错分以及序列编辑率。
区间描述同一验证队列内读段重抽样的波动。构建标称为弱标签，结果不能当作单条读段
真实精度或跨批次泛化证据。
