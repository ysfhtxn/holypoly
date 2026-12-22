# V5-B 学习率、早期池化与判零对照

在仓库根目录用 Bash 启动。提供上次完整的
`results/v5b_status_ablation/<source>`，脚本从中找到配套的
`v5b_status_recovery` 归档。P0、P1 还需要原 C pilot 和 C5 的摘要、C5 权重、
V5-A 清单与审计、Bonito 模型、验证归档以及选定信号的缓存和 POD5 挂载。
P1 读取 P4 的 Sum、Mean 两份 `epoch_0001.pt`。仅加载可信归档。
P2 单独运行只读已有验证预测与元数据。

## 串行运行

沿用已完成实验的 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`、
`HOLYPOLY_POD5_ROOT`，环境变量优先。若使用本机配置，改用
`--config configs/local.yaml`。原目录下的相对布局须保留。

```bash
export GPU_ID=1
diag=diagnostics/v5b_stability/run.sh
source_run=ablation-20261221T145328Z
name="stability-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" all --source "$source_run" --name "$name" --config configs/default.yaml --dry-run &&
bash "$diag" all --source "$source_run" --name "$name" --config configs/default.yaml --run
```

预检核对归档元数据、验证顺序、路径和 P2 的历史候选。正式执行再校验训练清单、
抽样序列、缓存和权重。缓存未同步时在两条命令中都加 `--signals pod5`，
会按选定的 train 和 validation ID 读取信号并写入新缓存。
如需短流程检查，在两条命令中都加 `--steps 256`，P0 仅训练第 6 轮前 256 步，
P1 仅训练第 2 轮前 256 步，仍进行完整验证。短流程与正式实验使用不同的名称。

按上一轮耗时估算，完整运行单卡 RTX 3090 约 8–14 小时。复用约 3.05 GiB
信号缓存，补读第 2、3 轮额外 ID。还需读取模型、权重、清单和归档。
6 个训练轮次共 21,000 步，每轮 55,990 次长度抽样、3,500 次序列抽样。
24 个快照约 8.1 GiB，另有表格、临时缓存。建议主机内存至少 16 GiB，
外部工作目录预留 16 GiB，重建缓存时预留 20 GiB。只用单张显卡，跳过 test。

## 分开运行

也可在同一终端沿用上述变量，以新名称分别启动。每个阶段可将 `--run` 换成
`--dry-run`。有新训练结果时，通过 `--include` 显式提供已完成的运行名。
省略该参数仅评估历史五个候选。

```bash
bash "$diag" p0 --source "$source_run" --name "$name-p0" --config configs/default.yaml --run
bash "$diag" p1 --source "$source_run" --name "$name-p1" --config configs/default.yaml --run
bash "$diag" p2 --source "$source_run" --name "$name-p2" --config configs/default.yaml --include "$name-p0" "$name-p1" --run
```

## 读结果

输出在 `$HOLYPOLY_WORK_ROOT/results/v5b_stability/<name>/`。
成功时产生顶层 `complete.json`，失败时检查 `failure.json`，重新运行使用新名称。
诊断权重保留池化和学习率设置，供本实验复核。

- P0 在恢复 C5 的 AdamW 和随机状态后，仅将 Poly heads 学习率降为
  3e-4 或 1e-4，保持 encoder 1e-5。Sum + Shared 的 1e-3 结果来自上一轮
  P1。第 256、512、1024、1536、2048、2560、3072、3500 步完整验证。
  `p0/comparison.tsv` 包含已有基线的五个可比时间点。
- P1 从 P4 的两份第一轮末检查点继续第 2、3 轮。仅 Length 状态分类器
  的输入池化不同，保持共享状态 CE、原长度积分和参考 head 训练。
  每轮第 2048、3500 步完整验证。`p1/comparison.tsv` 包含第一轮参考值。
- 两个训练阶段在相同抽样顺序下配对。每 64 步的 `trajectory.tsv` 使用固定
  224 条长度子集，`gradients.tsv` 记录训练时 GELU 全零样本数与梯度。
  完整验证使用 6,996 条长度读段和另选的 224 条参考 head。
- P2 复核 C5、Sum 256、Mean 2048、Sum 3500、Mean 3500 和本轮新增的所有
  完整验证结果。比较原始回归、判零即置零、判零且概率达到指定阈值时置零。
  `--thresholds 0.7 0.8 0.9` 为默认值。保留 failure，单列误置零和容差内
  正长度损失。`p2/summary.tsv` 全体按读段等权，正长度按标称组等权。
  `p2/strata.tsv` 按标称长度、质量层、速度可靠性和文件分别统计。
  全部指标仅衡量构建标称弱标签一致性，不自动选择阈值或替换权重。

## 合成测试

```bash
PYTHONPATH=.:src:src/bonito:diagnostics/v5b_gate_diagnostic:diagnostics/v5b_status_diagnostic:diagnostics/v5b_network_diagnostic:diagnostics/v5b_status_recovery:diagnostics/v5b_status_ablation \
src/bonito/.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  diagnostics/v5b_stability diagnostics/v5b_status_ablation diagnostics/v5b_status_recovery \
  diagnostics/v5b_status_diagnostic diagnostics/v5b_network_diagnostic
```
