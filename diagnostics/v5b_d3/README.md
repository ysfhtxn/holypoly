# V5-B D3 降低 Encoder 学习率

D3 与 [D1](../v5b_d1/README.md) 共用 C2 恢复和 C3 抽样校验代码。D3 继续训练最后一层 Transformer 和两个 Poly heads。与原 C3 相比，只将 Encoder 学习率从 `1e-5` 降至 `1e-6`。Poly heads 学习率为 `1e-3`，损失权重为 1、1、0.1，梯度裁剪上限为 2，长度批量为 16。序列损失继续向最后一层 Transformer 反向传播。

从仓库根目录复跑时，先确认没有正在运行的同组实验。使用原 C 组的工作目录和配套清单。默认预检会校验两路清单、抽样与模型文件哈希，不读取 POD5 信号。

```bash
bash diagnostics/v5b_d3/run.sh --dry-run
GPU_ID=0 bash diagnostics/v5b_d3/run.sh --smoke --run
GPU_ID=0 bash diagnostics/v5b_d3/run.sh --run
```

短跑从 C2 取第三轮前 3 步，按每个标称长度验证两路各一条。正式训练重新从 C2 第 7,000 步恢复随机状态和 AdamW 状态，执行完整 3,500 步，结束于第 10,500 步。运行检查优化器实际学习率、步数、Poly heads 及最后一层 Transformer 的更新情况。冻结的参数和缓冲区须保持不变。只访问 train 和 validation 信号。

正式一轮读取约 3.85 GiB 等效 float32 信号及配套清单、模型，RTX 3080 预计 65–85 分钟。外部工作目录建议预留至少 1 GiB。默认输出名称为 `v5b-d3-<UTC>`，可用 `--run-id` 指定新名称，已有目录不会覆盖。

- `logs/<run-id>/progress.log` 记录进度，`train.jsonl` 在验证后写入训练与验证结果。
- `results/training_evaluation/<run-id>/plan.json` 记录实际学习率和运行配置。`run_summary.json` 中 `status=complete`、`smoke=false`、`frozen_verified=true` 且 `encoder_tensors_updated>0` 表示完整一轮通过检查。这里的冻结检查覆盖 Bonito 中最后一层 Transformer 以外的参数及所有缓冲区。
- `models/<run-id>/heads.epoch_0003.pt` 与 `heads.pt` 仅正式运行保存。

在同一验证集按 read ID 对齐 C2、C3、D1 和 D3。分别观察标称正样本从 >10 nt 降至 ≤10 nt 的数量、标称 0 nt 预测 >10 nt 的数量、等权正长度 ±10 nt 一致率、平均绝对差和参考 head 编辑率。构建标称是弱标签，这些指标不能证明逐条读段准确率或泛化能力。
