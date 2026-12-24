# V5-B Gate 对训练长度的依赖

本目录独立于原训练和数据制作入口。使用已完成的 `v5b_length_limits` 归档。
两个主模型都来自该次训练。代号 0 为 `original`，训练到 150 nt，代号 1
为 `holdout100`，训练到 100 nt，留出了 150 nt。两者各训练 19,548 步。
本目录的 P0 至 P4 编号对应这次新问题。

## 短流程

在有原实验结果的机器上，从仓库根目录执行。使用 `configs/local.yaml`，
该文件缺失时用 `configs/default.yaml`。环境变量 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT`、`HOLYPOLY_POD5_ROOT` 可覆盖配置。只加载自己可信的归档。
Git 仅同步诊断代码。旧实验的 `cache/selected_*.npz`、`training/*/final.pt`
和结果表需保留在外部工作目录。

```bash
export GPU_ID=0
diag=diagnostics/v5b_gate_dependence/run.sh
name="gate-$(date -u +%Y%m%dT%H%M%SZ)"
args=(--source limits-20261222T161026Z --name "$name" --blocks 2 --p2-steps 32)
echo "$name"
bash "$diag" "${args[@]}" --dry-run &&
bash "$diag" "${args[@]}" --run
```

- 上述配置用 192 条验证 read 和 5 × 32 步短训练。参考此前单张 RTX 3090
  的速度，预计总计 8–20 分钟。实际耗时取决于磁盘、GPU 负载和软件环境。
  `--p2-steps 0` 或省略该参数只回放，预计 1–5 分钟。每次执行用新名字。
- 预检核对归档摘要、训练范围、验证集顺序、缓存和权重文件是否存在。
  不指定 `--run` 时只预检。执行时进一步验证缓存和模型文件哈希。
  回放涉及约 3.33 GiB 缓存文件及约 687 MiB 权重文件，实际读盘量可能更大。
  保留原始 16 条一批，按归档种子抽取完整批次。`--blocks 1` 为 96 条，
  默认 2 为 192 条，60、80、100、150 nt 分别有 32、32、32、96 条。
- 启用短训练会额外核对 C 组历史摘要、V5-A 审计、长度和序列 manifest、
  原始 Bonito v5 权重和 POD5 路径。按 32 步配置，长度和参考序列两路加上验证
  最多请求 2,912 条 read，按 ID 去重后一次缓存。预计新增信号约 160 MiB，
  原始模型需多次加载。建议在外部工作目录预留 1 GiB。没有测试集回放。
- 输出目录为 `<work_root>/results/v5b_gate_dependence/<name>/`。
  终端直接显示分组结果。查看 `plan.json`、`complete.json` 中的阶段和待办项。
  如失败，查看 `failure.json`。短训练开始前已写好 P0、P1、P3 和 P2 归档比较。

## 解读

各表以构建标称长度弱标签分组。所有模型使用相同的逐 read `s_local`。
P0、P1、P3 共享两次批量前向，排除 padding。回放长度和 Gate 总和与各自归档
对比，偏差上限分别为 0.01 nt 和 0.01，长度分组需一致。人工交换仅检验
已训练模型的响应。混合组件可能遇到训练中未见的输入，结果不能证明生物学因果关系。

| 项目 | 优先看的结果 | 读法 |
|---|---|---|
| P0 逐帧对齐 | `p0_thirds.tsv` 和 `p0_frames.tsv` | `third` 为有效输入的前、中、后段 0、1、2。`closed` 是 Gate 从 ≥0.5 变到 <0.5 的帧比例，`opened` 相反，先逐 read 计算再平均。逐帧表保留原信号 0-based 左闭右开 sample 坐标。三段不代表已知 Poly 边界。 |
| P1 交换组件 | `p1_summary.tsv` 和 `p1_reads.tsv` | `gate_ijk` 三位分别选 encoder、TCN（含输入投影）、Gate 输出投影。值为有效帧的平均 Gate。看 `encoder_delta`、`tcn_delta`、`projection_delta` 哪一项对下降贡献最大。 |
| P2 长度留出 | `p2_archive.tsv` 和可选的 `p2_early.tsv` | 归档表覆盖原 6,996 条验证 read。完整留出仅 150 nt。短训练表将每个 `held_out=True` 行与同长度 `baseline` 对比，查看 `mean_gate_sum`、`bias_nt`、`within_10_pct` 和 `failures`。 |
| P3 分离 Gate 和 Rate | `p3_summary.tsv` 和 `p3_reads.tsv` | `nt_ijk` 分别选 Gate、局部 Rate 除以 α、全局 α。看 `gate_delta_nt`、`local_rate_delta_nt`、`alpha_delta_nt` 对长度变化各贡献多少 nt。 |
| P4 独立验证 | 另行生成 `p4/comparison.tsv` | 等待真实独立的 >150 nt 数据。短流程始终标为待办。 |

P1、P3 都保留 8 种组合。三项贡献按全部 6 种交换顺序取平均（Shapley 分解），
相加等于 `111` 减 `000`。负值表示换成训练上限 100 nt 模型的组件后数值降低。

P2 可选的五组均从相同的 Bonito 和辅助头初值开始，保持 C 采样、相同更新步数、
优化器及原三项联合损失。除全长度基线外，分别在长度、序列两个训练池中去掉
60、80、100 或 150 nt 一组。前 3 个属于插值，最后一个属于外推。
`without_100` 仍见过 150 nt，与上述 `holdout100` 含义不同。抽样会重新分配
剩余组的次数。32 步只观察学习初期，无法判断收敛后表现。短训练不保存模型，
每组保留抽样摘要、训练摘要与验证结果。所有相对标称长度的偏差及容差命中率
均不能作为独立逐 read 准确率。

## P4 独立长样本入口

已有真实长样本时再用[原 P4 入口](../v5b_length_limits/README.md#p4-独立长构建验证)。
它回放冻结的历史 `lr3e-4_e6_2048`，输入为独立的 v4 正向 poly(A) 验证 manifest
及其 POD5 根目录。按样本规模单独预算时间。若有逐 read 独立测长 TSV，
在参数数组中加入 `--verified-labels "$LONG_LABELS"`。

```bash
export GPU_ID=0
p4=diagnostics/v5b_length_limits/run.sh
config=configs/default.yaml
if [ -f configs/local.yaml ]; then config=configs/local.yaml; fi
args=(p4 --config "$config" --source followup-20261222T142441Z
      --name "long-$(date -u +%Y%m%dT%H%M%SZ)"
      --external-manifest "${LONG_MANIFEST:?请先设置独立长样本 manifest}"
      --external-pod5-root "${LONG_POD5_ROOT:?请先设置独立长样本 POD5 目录}")
bash "$p4" "${args[@]}" --dry-run &&
bash "$p4" "${args[@]}" --run
```
