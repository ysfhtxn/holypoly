# V5-B Block 1 干预与 Gate 平台对齐

从仓库根目录执行。使用 `configs/local.yaml` 或环境变量配置工作目录与只读数据根目录。
没有本地配置时采用 `configs/default.yaml`。新目录依赖上一轮的 TCN、Gate、
训练和候选平台归档。仅使用可信模型。执行前先预检，重复实验要换新名字。

## P0 至 P3 共用一次回放

```bash
export GPU_ID=0
diag=diagnostics/v5b_block1/run.sh
src=tcn-20261225T050130Z
name="block1-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" quick --source "$src" --name "$name" --dry-run &&
bash "$diag" quick --source "$src" --name "$name" --run
```

`quick` 可替换为单项 `p0`、`p1`、`p2`、`p3`。P3 单独运行只用 CPU。
共用 192 条验证 read，保持每批 16 条。P0–P2 校验约 3.33 GiB 信号缓存和
687 MiB 权重。P3 只读约 22 MiB 现有帧表及分解表。预计单张 RTX 3090
共 2–5 分钟，建议预留 100 MiB 输出空间。运行时间受存储和 GPU 负载影响。

输出在 `<work_root>/results/v5b_block1/<name>/`。每项有逐 read 表和汇总表。
运行完成后查 `complete.json`，异常查 `failure.json`。模型保持冻结，原数据与权重不变。
`model` 是接受替换的模型，供体是另一模型。以 `native` 为对照，保留接收方 encoder、
输入投影和输出层。验证原模型及单换 Block 1、4 的结果与上一轮一致。

| 项目 | 文件与解释 |
|---|---|
| P0 | `p0_summary.tsv` 区分单换 conv1、conv2、双卷积、双 LayerNorm、完整 Block 1 和只保留恒等跳连。完整 Block 1 相当于替换学习到的残差分支。 |
| P1 | `p1_summary.tsv` 比较不换、单换 1、单换 4、同时换 1 和 4。`p1_interaction.tsv` 中的交互项为联合值减两个单换值再加原值。 |
| P2 | `p2_summary.tsv` 的 `scale_s` 用输入加 s 倍接收方残差，s 为 0 到 1.5，步长 0.25。`blend_s` 线性混合两组残差，供体比例为 0 到 1，步长 0.25。 |
| P3 | `p3_summary.tsv` 比较原生模型在候选平台内外 Gate 的均值、开启率和高低饱和比例。沿用原归档阈值 0.5、0.99、0.01。按 raw sample 左闭右开坐标分配帧，末帧取实际宽度，每条 read 等权。无候选平台或无外部区域时显式标记缺失及原因。 |

`effective_rate` 按 Gate 权重对局部 Rate 求平均。全帧 Gate 为零时该值缺失，
另列 `zero_gate_count`。比较未取整的回归值。`abs_diff_nt` 和 `within10_pct`
使用构建标称弱标签。信号平台是候选区域，不能据此认定真实边界或逐 read 准确率。
干预结果用于解释两组权重，不能直接当成上线方案。

## P4 训练过程

```bash
export GPU_ID=0
diag=diagnostics/v5b_block1/run.sh
src=tcn-20261225T050130Z
name="trace-$(date -u +%Y%m%dT%H%M%SZ)"
args=(p4 --source "$src" --name "$name" --steps 512)
echo "$name"
bash "$diag" "${args[@]}" --dry-run &&
bash "$diag" "${args[@]}" --run
```

两组均从原初始权重开始，按与归档一致的首轮 C 采样顺序各训练一次。
上次 128 步只保存观测结果，因此从第 0 步重跑。保留同一优化器连续观测
0、32、64、128、256、512 步。只想看到 256 步可用 `--steps 256`。
两种预算任选一种。请保留 V5-A 审计、manifest、原 Bonito 权重及 POD5。
512 步最多请求 17,600 条 read，估计解压信号约 1 GiB，预留 2 GiB，
按上轮 128 步耗时估计约 20–35 分钟。256 步最多 8,896 条，约 10–20 分钟。
查看 `p4_summary.tsv` 的 Gate、预测均值、Rate 修正、判零数和失败数。
只观察早期趋势，不根据验证集调参，不写新训练权重。

## P5 独立长样本验证

真实独立的 >150 nt 正向 poly(A) 样本准备好后再运行。
脚本转到[历史独立验证入口](../v5b_length_limits/README.md#p4-独立长构建验证)，
使用冻结的 `lr3e-4_e6_2048` 和配套 v4 validation manifest，外部输出在
`<work_root>/results/v5b_length_limits/<name>/p4/`。按独立数据规模另估预算。
有独立逐 read 测长 TSV 时，在数组中追加 `--verified-labels "$LONG_LABELS"`。

```bash
export GPU_ID=0
diag=diagnostics/v5b_block1/run.sh
args=(p5 --source followup-20261222T142441Z
      --name "external-$(date -u +%Y%m%dT%H%M%SZ)"
      --external-manifest "${LONG_MANIFEST:?请先设置长样本 manifest}"
      --external-pod5-root "${LONG_POD5_ROOT:?请先设置独立 POD5 根目录}")
bash "$diag" "${args[@]}" --dry-run &&
bash "$diag" "${args[@]}" --run
```
