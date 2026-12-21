# V5-B 状态分类与池化对照

在包含 `diagnostics/v5b_status_diagnostic` 的 holypoly 仓库根目录使用，开发基线
为 `f3f3469`。依赖现有 Bonito 子模块及其 `src/bonito/.venv`，仅使用一张显卡。
通过 `GPU_ID` 指定物理显卡，进程内为 `cuda:0`。输入为可信的本地训练归档。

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
