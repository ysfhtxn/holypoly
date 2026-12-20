# V5-B 共享状态和长度回归诊断

从项目根目录运行。默认读取续训 `v5b-extend-20261219T150416Z` 的 C 第 5 轮、
D3 第 4 和第 5 轮。用 `--prefix` 切换相同布局的配对续训。依赖
[门控诊断](../v5b_gate_diagnostic/README.md) 的代码、验证归档和本机路径配置。

```bash
diag=diagnostics/v5b_status_diagnostic
bash "$diag/run.sh" --full --dry-run
GPU_ID=0 bash "$diag/run.sh" --smoke --run
GPU_ID=0 bash "$diag/run.sh" --full --run
```

预检只读已有验证表和元数据。小样本按每个标称长度中间位置取一个原验证批次，
共 112 条，信号约 6 MiB，预计 2–8 分钟。完整回放 6,996 条，信号约 376 MiB，
单张 RTX 3080 预计 20–45 分钟。两者各读取约 1.3 GiB 模型和 55 MiB 长度清单。
输出预计几十 MiB，建议预留 0.5 GiB。磁盘高负载时耗时可能更长。
模型只做验证推理，脚本不会训练或读取测试信号。

每次写入工作目录下新的 `results/v5b_status_diagnostic/<name>/`，默认用模式和 UTC 时间命名。
以 `complete.json` 为成功标志。每个模型的 TSV 记录两路状态 logits、平均 logits
经 softmax 得到的共享状态概率和原始回归值。先验证预测复现，再用训练归档原值比较。

- `thresholds.tsv` 按读段汇总，`by_length.tsv` 按标称长度拆分。
- `raw` 保留原始值，`argmax` 将共享状态判零的读段置零。`p>=t` 额外要求
  `prob_zero_nt >= t`。可用 `--thresholds 0.8 0.9 0.95` 指定比较点。
- `zero_gained` 为从超过 10 nt 回到容差内的标称零读段数。`positive_lost`
  为从标称 ±10 nt 内跌出容差的正读段数。`failure` 单列，计入一致率分母，
  平均绝对差只统计可用输出。

使用构建标称弱标签，仅供比较。脚本不选择正式阈值或修改预测逻辑。
正式选阈值应另用校准数据。
