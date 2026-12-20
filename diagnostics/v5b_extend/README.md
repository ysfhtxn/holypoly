# 从 C3 和 D3 续训到第 5 轮

在仓库根目录执行。默认先跑 C，再跑 D3。两组分别从各自第 3 轮的 `heads.epoch_0003.pt` 恢复 AdamW、模型和随机状态。C 的 Encoder 学习率为 `1e-5`，D3 为 `1e-6`。两组的 Poly heads 学习率均为 `1e-3`。第 4、5 轮共用原 C 组规则生成的两路抽样顺序，分别结束于第 14,000 和第 17,500 步。

```bash
bash diagnostics/v5b_extend/run.sh --dry-run
GPU_ID=0 bash diagnostics/v5b_extend/run.sh --run
```

预检检查 checkpoint 哈希、配置、优化器步数及目标目录，不加载清单和信号。正式运行再检查两份清单、V5-A 审计表和历史顺序。只读取 train 与 validation 信号。需沿用原机器的工作目录配置和存档层级，脚本依赖同一仓库的 `diagnostics/v5b_d1/train.py`。

## 后台运行

需要断开终端时，用下面的命令代替前台训练命令。只启动一次。打印的名称也是两个新目录的公共前缀。

```bash
name="v5b-extend-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
tmux -L "$name" new-session -d -s "$name" -e GPU_ID=0 \
  bash diagnostics/v5b_extend/run.sh --prefix "$name" --run \
  \; set-option -t "$name" remain-on-exit failed
```

同一终端执行 `tmux -L "$name" capture-pane -pt "$name" -S -50` 查看输出路径或预检错误。按打印的路径用 `tail -f` 查看当前组的 `progress.log`。第二组的日志在第一组完成后创建。

两组预计共用单张 RTX 3080 约 4–5 小时，读取约 15.4 GiB 等效 float32 信号及配套元数据和模型文件。保留两组每轮权重和最新副本，约 2 GiB，建议外部工作目录至少留 3 GiB。可用 `--arm C` 或 `--arm D3` 单独运行，各自从第 3 轮开始。每次用新前缀，不覆盖既有目录。

## 输出

在外部工作目录的 `results/training_evaluation/<前缀>-C/` 和 `<前缀>-D3/` 下分别查看 `sampling_0004.json`、`metrics_0004.json`、`validation_0004.tsv` 及第 5 轮对应文件。每组正常完成后 `run_summary.json` 记录 `status=complete`、`completed_epoch=5`、`global_step=17500`。模型和日志分别在工作目录的 `models/`、`logs/` 同名目录中。

对齐同一批验证读段，比较正标称长度 ±10 nt 一致率、平均绝对差、从 C2 的 >10 nt 跌至 ≤10 nt 的数量、0 nt 预测 >10 nt 的数量及正样本状态误判。标称构建为弱标签。
