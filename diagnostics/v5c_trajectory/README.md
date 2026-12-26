# V5-C 四组 2,048 步训练与终点诊断

本目录承接 `v5c_mechanism` 中完成的六组 512 步训练。原实验只保存了预测和
采样信息。本轮从相同的 Bonito v5 权重、Poly heads 初值和随机种子重新训练，
核对两路采样前 512 步的顺序，并在 128、256、512 步记录与上轮的预测漂移。
训练结果可能因硬件、软件或数值差异而分叉。

| 训练标称长度上限 | 原 Rate，β=0.25 | 仅学习全局 α，β=0 |
|---|---|---|
| 150 nt | C0 | C2 |
| 100 nt | C3 | C5 |

保留联合 Huber 长度、共享状态 CE 和参考 head CTC-CRF，权重 1、1、0.1。
C3、C5 在长度和序列训练流都排除 150 nt。四组各训练 2,048 步，
不根据验证表现选择训练长度。保留旧实验入口和输出。

## 执行

在仓库根目录使用已配置的 `configs/local.yaml` 或环境变量
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。原始 POD5 挂载点发生变化时设置
`HOLYPOLY_POD5_ROOT`。只加载可信的本地归档。运行机需能访问上轮 V5-C、
V5-B 上游结果、`v5b_length_limits` 信号缓存、V5-A 审计、配套 manifest、
原始模型和原 POD5 路径。运行时检查路径与哈希，信号来自已有缓存。

在同一 Bash 或 Zsh 窗口执行以下命令。预检和小样本成功后会自动开始正式训练。
单独运行预检时只执行第一条 bash 命令。输出位于
`<work_root>/<results_dir>/v5c_trajectory/<name>/`，每次需要新名字。

```bash
export GPU_ID=0
diag=diagnostics/v5c_trajectory/run.sh
src=v5c-c-20261226T040826Z
name="trajectory-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" train --source "$src" --name "$name-train" --dry-run &&
bash "$diag" train --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" probe --source "$name-smoke" --name "$name-smoke-probe" --smoke --run &&
bash "$diag" train --source "$src" --name "$name-train" --run &&
bash "$diag" probe --source "$name-train" --name "$name-probe" --run
```

- `train` 同时完成 P0、P1。每组保留 `cN/final.pt`，包括模型、优化器、随机状态、
  实际步数及采样摘要。这里的 2,048 步处于第一轮内，已完成整轮数为 0。
  当前入口不支持中断续训。
- `probe` 读取上一步完整训练目录，运行 P2、P3、P4。也可以只把最后一行的
  `probe` 替换为 `p2`、`p3` 或 `p4`，换新输出名。P4 可在 CPU 上单独执行。
  两步训练与两步回放都要加 `--smoke`。检查每个输出目录的 `complete.json`。
- 预检只查阅结果表、配置与文件属性。实际每次训练或 GPU 回放都会核对约
  3,405 MiB 的历史缓存，训练另有 489 MiB 输入。四个终点权重合计约
  1.35 GiB。计入校验及重复读取，整套流程估计逻辑读取 35–45 GiB。
  建议预留 6 GiB 外部空间、16 GiB 主机内存和 10 GiB 空闲显存。
  按之前单张 RTX 3090 的记录估算，两个小样本阶段合计约 3–12 分钟，
  正式训练和验证约 3–6 小时，终点回放约 3–12 分钟，取决于负载与磁盘。

## 读表

| 优先级 | 输出与含义 |
|---|---|
| P0 | `p0_summary.tsv` 和 `p0_paired.tsv`。正式终点验证全部 6,996 条，关注 150 nt 组 C3−C0、C5−C2 与 C5−C3 的差异。 |
| P1 | `p1_summary.tsv` 追踪固定 192 条面板的 17 个时间点。前 512 步每 64 步观察一次。看平均 Gate、有效时长、α、Gate 加权平均 Rate、局部 Rate 修正和状态。`all_open` 为 read 平均 Gate ≥0.999 的比例。前期复现差异见 `p1_replay.tsv`。 |
| P2 | `p2_summary.tsv` 对 C2 和 C5 在平台内部重复插入 48 帧供体，观察 150、200、250、300、400、500 nt 等效时长。优先看 `cohort=common` 的 118 条配对 read。`marginal_response` 是预测长度变化除以相邻档位的实际等效增量。未支持的条件保留原因。 |
| P3 | `p3_summary.tsv` 比较四组同一批次的真实前缀、标准化零值、打乱、高斯和其他 read 前缀。前缀长 384 个样本，encoder 后裁回候选。关注 `abs_delta_nt`、`shift_gt10`、`delta_effective_ms` 和 `status_changed`。 |
| P4 | `p4_summary.tsv` 分开列出标称 0、20、40、60 nt 的 3,998 条 read。看假阳性、正样本判零、failure、回归 ±10 nt 及同时满足状态和长度的比例。 |

绝对差只纳入非 failure，容差命中率把 failure 计作未命中。标称长度是构建级
弱标签。延长档位只表示合成时长，不能用于确认真实长 Poly 泛化。小样本仅用于
验证运行链路。全程不评估测试集。
