# V5-B TCN 逐层诊断

复用已完成的 `v5b_gate_dependence` 面板和对应 `v5b_length_limits` 的两份权重。
`original` 见过全部标称长度，`holdout100` 训练到 100 nt，未见 150 nt。
P0、P1、P3 共用冻结的 encoder 输出。P2 另从 Bonito 初始化做短训练。
上次建议列到 P4，本入口将 P5 定义为汇总与一致性检查。

## 运行

在上次运行的机器上从仓库根目录执行。配置优先使用环境变量，再用
`configs/local.yaml`，该文件不存在时使用 `configs/default.yaml`。
只使用可信的本地实验归档，包含上次两组训练的 `final.pt` 和信号缓存。

```bash
export GPU_ID=0
diag=diagnostics/v5b_tcn_probe/run.sh
name="tcn-$(date -u +%Y%m%dT%H%M%SZ)"
args=(--source gate-20261224T095639Z --name "$name" --steps 128)
echo "$name"
bash "$diag" "${args[@]}" --dry-run &&
bash "$diag" "${args[@]}" --run
```

- 上述配置用 192 条验证 read，60、80、100、150 nt 组分别 32、32、32、96 条。
  P2 每组训练 128 步，合计 256 步。按上次单张 RTX 3090 运行时间估算，
  共约 5–10 分钟，受存储和 GPU 负载影响。若只需前 64 步，改为 `--steps 64`。
- 省略 `--steps` 或设为 0 时跳过 P2，约 1–3 分钟。仅 `--run` 会实际运行。
  预检检查少量结果表、训练元数据和路径。运行时校验归档文件哈希，
  涉及约 3.33 GiB 缓存及 687 MiB 权重，磁盘实际读取量还受缓存命中率影响。
- P2 另需同机 V5-A 审计、配套 manifest、C 训练摘要、原始模型和 POD5。
  128 步配置最多请求 4,544 条 read，去重前估计约 250 MiB float32 信号，
  建议外部工作目录预留 1 GiB。大于 128 的步数只供另外安排的长观察。
- 输出目录为 `<work_root>/results/v5b_tcn_probe/<name>/`。每次运行用新名称。
  查看 `complete.json` 或 `failure.json`。P5 自动打印结果，可以单独复核，
  不需要 GPU 或重新加载模型。

```bash
bash "$diag" --name "$name" --verify
```

## 读结果

- **P0** 查看 `p0_summary.tsv` 和 `p0_reads.tsv`。`model` 指接收方。
  分别换入对方的输入投影或第 1–4 个残差块，膨胀率依次为 1、2、4、8。
  `native` 是原模型，`all_tcn` 一次替换投影及全部残差块。
  `gate_delta` 是相对接收方的有效帧平均 Gate 变化，`delta_nt` 是回归长度变化。
  输出层保持接收方权重，隐藏特征变化会同时影响 Gate 和 Rate。单层效应不能直接相加。
- **P1** 查看 `p1_summary.tsv` 和 `p1_reads.tsv`。将原模型最终 Gate 线性层
  应用于各层隐藏状态。`third=-1` 为全部有效帧，0、1、2 分别是前、中、后段。
  `input` 的 `logit_increment` 是含偏置的初始 logit，之后各层为相邻读出差。
  `p1_channels.tsv` 分解末层各通道对平均 logit 的贡献，合计后加一次 bias。
  中间层读出只作诊断，信号三段没有真实 Poly 边界含义。
- **P2** 查看 `p2_summary.tsv`。按两组已完成实验的第 1 轮 C 采样顺序截取前缀，
  分别从相同初始参数训练，保留长度、状态和参考头序列损失。每组内部共用一个
  优化器，在 0、32、64、128 步评估。若另行选择 256、512 或 1024 步，会继续
  取点。保留每次验证的 `reads.tsv` 和训练段摘要，不写新权重。早期回归值
  用于观察趋势，状态失败和判零另列。仅使用构建标称弱标签，不评价真实逐 read 准确率。
- **P3** 查看 `p3_summary.tsv` 和 `p3_reads.tsv`。用验证 read 的 Huber 长度损失，
  将 Gate 和局部 Rate 两条路径的梯度分别传回每层共享隐藏状态。每条 read
  的梯度范数和余弦在时间及通道维度计算，余弦为负表示方向相反。
  任何一路梯度为零时余弦未定义，表中另列两路均非零的比例 `both_nonzero`。
  关闭 dropout，不更新权重。该值不能代表实际训练中的联合损失参数梯度。
- **P5** 自动检查逐层对照覆盖、原模型复现、logit 增量和、梯度方向和 P2 初值。
  `p5_summary.txt` 集中列出 150 nt 组。单独 `--verify` 还检查小型结果文件的哈希。

## P4 独立长构建

准备独立的 >150 nt 正向 poly(A) v4 验证 manifest 及 POD5 后再执行。
沿用[原 P4 入口](../v5b_length_limits/README.md#p4-独立长构建验证)，
模型为冻结的历史 `lr3e-4_e6_2048`。输入规模和用时单独估计，
结果在 `results/v5b_length_limits/<name>/p4/`，与本轮短流程分开记录。
有独立逐 read 测量 TSV 时可在数组内加 `--verified-labels "$LONG_LABELS"`。

```bash
export GPU_ID=0
diag=diagnostics/v5b_tcn_probe/run.sh
external=(p4 --source followup-20261222T142441Z
          --name "long-$(date -u +%Y%m%dT%H%M%SZ)"
          --external-manifest "${LONG_MANIFEST:?请先设置长样本 manifest}"
          --external-pod5-root "${LONG_POD5_ROOT:?请先设置独立 POD5 根目录}")
bash "$diag" "${external[@]}" --dry-run &&
bash "$diag" "${external[@]}" --run
```
