# V5-B 状态分类与池化对照

在包含 `diagnostics/v5b_status_diagnostic` 的 holypoly 仓库根目录使用，开发基线
为 `f3f3469`。依赖现有 Bonito 子模块及其 `src/bonito/.venv`，仅使用一张显卡。
通过 `GPU_ID` 指定物理显卡，进程内为 `cuda:0`。输入为可信的本地训练归档。

## 短对照完成后的三个实验

下列 `p0`、`p1`、`p2` 用于追加分析。原先的 `all` 和分阶段入口仍可使用。
沿用上一轮路径配置，在仓库根目录执行。每次新实验取新名称。

```bash
export GPU_ID=1
diag=diagnostics/v5b_status_recovery
source_run=status-20261221T051414Z
name="status-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag/run.sh" p0 --source "$source_run" --name "${name}-p0" --dry-run
bash "$diag/run.sh" p1 --name "${name}-p1" --dry-run
bash "$diag/run.sh" p2 --name "${name}-p2" --dry-run
```

预检通过后，同一终端执行需要的实验。两组训练各自串行运行 Sum 和 Mean。

```bash
bash "$diag/run.sh" p0 --source "$source_run" --name "${name}-p0" --run
bash "$diag/run.sh" p1 --name "${name}-p1" --run
bash "$diag/run.sh" p2 --name "${name}-p2" --run
```

- P0 在 CPU 上复核已有短对照的起点和两组终点。预检也会读取约 16 MiB
  结果表并打印三路状态指标。正式执行将 `branches.tsv`、`calibration.tsv`
  写至新目录。AUROC、Brier 和十等宽概率区间的 ECE 使用三分类 softmax
  的判零概率。最后一箱包含 1，空箱省略。保留 failure，不拟合阈值或改写预测。
- P1 依据 C5 归档中的来源记录，恢复原 C 第 3 轮权重、AdamW 和随机状态。
  需要保留对应 C3 的模型、训练摘要和 `validation_0003.tsv`。两组分别跑
  第 4 轮前 256 步，结束于 10,756 步。C3 是否已经退化要看起点激活记录。
- P2 两组都从原 C5 重跑完整第 6 轮，结束于 21,000 步。每组 55,990 次长度
  抽样和 3,500 次序列抽样，保留最后 6 条的长度批次。每组在第 256、1,024、
  2,048、3,072 步保存 `step_*.pt`，第 3,500 步保存 `epoch_0006.pt`。
  所有快照仅供诊断，均值组需恢复对应的池化上下文。
- P1、P2 沿用同样的三项 loss、学习率和训练范围，均验证 6,996 条长度和
  224 条参考 head。每 64 步及终点的 `trajectory.tsv` 使用固定 224 条长度
  子集。两组的 `report/` 均包含三路状态指标和校准表。仅评价构建标称弱标签
  一致性，不访问 test 信号，不自动跑第 7、8 轮。

按单张 RTX 3090 估计，P1 约 0.6 GiB 等效 float32 信号、30–90 分钟，
P2 至多约 3.6 GiB 等效信号、2–5 小时。另需读取两路清单和模型权重，
两项合计建议预留 12 GiB 外部磁盘空间。共享盘耗时可能更长。实际信号量
在正式运行的 `plan.json` 中记录。结果位于工作目录的
`results/v5b_status_recovery/<name>-p0`、`<name>-p1`、`<name>-p2`。
若分阶段执行，使用 `prepare --experiment p1` 和 `finish --experiment p1`
等同名命令，P2 同理。中间权重不支持自动断点续跑。

## 换机器

设置 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`、`HOLYPOLY_POD5_ROOT`。
也可使用已经正确配置的 `configs/local.yaml`，此时去掉命令的 `--config configs/default.yaml`。
工作目录、原始数据、POD5 的挂载点可以变化，各目录内部相对布局须保留。
按训练归档的旧根目录映射至本机，保持原文件和哈希不变。POD5 路径发生变化时
在本次运行的外部缓存目录临时生成序列清单用于校验。

工作目录应包含下列已有输入。

- `models/bonito-v5/` 和 `models/v5b-extend-20261219T150416Z-{C,D3}/`。
  需要 C 第 5 轮、D3 第 4 和第 5 轮归档权重。
- `results/training_evaluation/` 下同名实验的摘要和验证预测，以及
  `v5a_epoch15_validation/` 的分析与验证质量表。
- `metadata/polyA2p5per-v5-a-70000/` 中的 V5-A 摘要和两张审计表，
  以及归档对应的长度、序列清单和同目录 `summary.json`。
- 仓库里的 `diagnostics/epoch15_speed_correction/outputs/01_validation/`
  需有 `provenance.json` 和 `validation.tsv`，可通过 `--archive` 指定同一份存档。

## 命令

在新终端或 tmux 窗口中先设置环境变量。每次新实验使用新名称。

```bash
export GPU_ID=1
diag=diagnostics/v5b_status_recovery
name="status-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
nvidia-smi -i "$GPU_ID"
bash "$diag/run.sh" all --config configs/default.yaml --name "$name" --dry-run
bash "$diag/run.sh" all --config configs/default.yaml --name "$name" --run
```

预检只读验证归档及路径元数据。正式运行会核对两路清单、训练和验证顺序、
原始模型来源，按 ID 读取最多 11,348 条信号，其中 6,996 条为长度验证读段。
约 608 MiB 等效 float32 信号、1.3 GiB 模型和配套元数据。预计单张 RTX 3080
至少 30–90 分钟，共享机械盘有可能超过数小时。外部工作目录建议预留 3 GiB。
不读 test 信号。中间缓存为标准化信号，保存在工作目录的 `cache/<name>/`。

## 阶段及结果

- `prepare` 生成新的外部输出和缓存，按文件限定读取 ID，并与标准读取器抽查。
- `probe` 执行 P0–P2。逐模型记录与训练时原始回归差异、分组和共享状态变化。
  大于 0.01 nt 的记录仍标为超差，进入对应目录的 `exceptions.tsv`。
  `strict_pass` 与阶段是否执行成功分开记录。检查 GELU、末层偏置、状态概率，
  用同一组特征和权重比较求和与按有效帧数取均值。保留原回归值做阈值模拟。
- `train` 执行 P3 并生成 P4 报告。两组分别恢复 C5 的 17,500 步、AdamW 和 RNG，
  对齐第 6 轮前 256 步。仅长度分支的状态分类器更改池化，原信号积分、标签、
  最后一层 Transformer 和两个 Poly heads 的训练范围、三项损失及学习率保持一致。
  每 64 步对同一组 224 条读段做一次中间检查，末尾跑全部长度验证和 224 条参考
  head 验证。两个 `partial.pt` 只代表部分轮次，均值组需在 `pooling(head,"mean")`
  上下文中使用，不能直接作为常规续训入口。若 C5 回放出现分组或状态变化，先复核该差异。
- `all` 一次运行上述全部阶段。若 `prepare.json` 已成功生成但还没有开始模型回放，
  可以使用同一名称及参数运行 `finish`。若 `probe.json` 已成功生成且未开始训练，
  可以使用 `train`。若仅缺少最终报告且已完成两组训练，可用 `report`。
  不覆盖现有结果。中断的阶段已写入部分模型文件时，建议改用新名称重新运行。
- 结果在 `$HOLYPOLY_WORK_ROOT/results/v5b_status_recovery/<name>/`。
  查看 `complete.json`、`report/REPORT.md`、`report/summary.tsv` 和
  `report/thresholds.tsv`。本次 P4 仅给出是否延长的建议，不自动启动第 8 轮。
  报告的保守建议逐项比较复现、偏置、共享状态、长短读段和参考序列结果。
  只描述单种子短对照与标称弱标签的一致程度，不进行正式阈值选择。

## 合成检查

```bash
PYTHONPATH=.:src:src/bonito:diagnostics/v5b_gate_diagnostic:diagnostics/v5b_status_diagnostic:diagnostics/v5b_network_diagnostic \
src/bonito/.venv/bin/python -B -m pytest -p no:cacheprovider -q \
  diagnostics/v5b_status_recovery diagnostics/v5b_status_diagnostic
```
