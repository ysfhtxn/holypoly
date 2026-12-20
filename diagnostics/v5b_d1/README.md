# V5-B D1 冻结 Encoder 对照

D0 使用现有 C3。D1 从原 C2 的 epoch 2、global step 7,000 恢复模型、AdamW 和随机状态，随后冻结 Bonito、移除 Encoder 参数组中的参数及其优化器状态，保留两个 Poly head 的 AdamW 历史。仅运行原 C 组第三轮，不影响旧训练入口。

- 训练前核对门控回放记录的 C2 权重摘要、两份 manifest、V5-A 审计信息、两路抽样和验证顺序。运行使用原机器的归档路径和本地配置。
- 长度和状态继续使用原构建标称弱标签。每步照常计算参考 head 的 CTC-CRF 损失并记录 0.1 权重。Bonito 完全冻结，所以此项只用于监测。裁剪上限仍为 2，参与裁剪的梯度只来自可训练的 Poly heads。
- 只读 train 和 validation 信号。验证后逐项确认 Bonito 参数及缓冲区未变、Poly 参数确有变化。完整训练在 global step 10,500 保存新 checkpoint。没有 test 评估。

## 启动

以下为复现实验的命令。已有运行时请直接查看进度，避免重复启动。未指定 `--run` 时只核对元数据和 C2 文件哈希。正式运行每次使用新名称。示例使用物理卡 0。

```bash
diag=diagnostics/v5b_d1
bash "$diag/run.sh" --dry-run
GPU_ID=0 bash "$diag/run.sh" --smoke --run
GPU_ID=0 bash "$diag/run.sh" --run
```

小样本取 C3 前 3 步和验证集中两路各标称长度第一条，单独输出并标记 `smoke=true`，不保存权重。正式训练从 C2 重新恢复。按本次配置，完整一轮包含 55,990 次长度抽样、3,500 次序列抽样、6,996 条长度验证和 6,967 条序列验证，约 3.85 GiB 等效 float32 信号。另需读取配套元数据与模型文件。单张 RTX 3080 预计 55–80 分钟，建议工作目录预留 1 GiB 以上。

## 查看运行

终端预检会打印结果和日志的实际路径。以下相对路径均位于配置的外部工作目录，`<run-id>` 指本次运行名。

| 位置 | 内容 |
|---|---|
| `logs/<run-id>/progress.log` | 训练和验证进度，支持 `tail -f` |
| `logs/<run-id>/train.jsonl` | 验证结束后写入本轮两路损失和评估 |
| `results/training_evaluation/<run-id>/` | 计划、采样摘要、逐读段预测、指标和最终状态 |
| `models/<run-id>/` | 正式运行的 `heads.epoch_0003.pt` 和 `heads.pt` |

以 `run_summary.json` 中 `status=complete`、`smoke=false`、`frozen_verified=true` 为完整运行成功标志。运行异常时检查日志与 `failure.json`。

评估时将 `validation_0003.tsv` 按 read ID 对齐原 C2 和 C3。关注正标称读段从 >10 nt 跌至 ≤10 nt 的数量、标称 0 nt 仍 >10 nt 的数量，以及 `metrics_0003.json` 的等权正长度 ±10 nt 比例和平均绝对差。另查 80、100、150 nt 和序列编辑率。只在验证集比较构建标称一致性，不能据此判定逐读段真实准确率。

## 合成测试

```bash
PYTHONPATH=src:src/bonito src/bonito/.venv/bin/python -B -m pytest \
    -q -p no:cacheprovider diagnostics/v5b_d1
```
