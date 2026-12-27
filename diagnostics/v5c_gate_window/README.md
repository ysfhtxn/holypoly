# V5-C 第二阶段 · Gate、末端距离与训练时长

第一阶段的 C2/C5 轨迹在冻结整个编码器时也会发生响应变化。本次用归档和
四个 2,048 步终点分开检查前段信号、末层 Transformer、TCN Block 1 和两套
Poly head。各项均为只读分析或冻结推理，不训练，不变更 loss 和标签，不评估测试集。

## 运行

从仓库根目录运行。预先配置 `configs/local.yaml` 或 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT`。运行机器需要两份完整的第一阶段结果。
GPU 项目另需原 `v5c_gate_closure` 完成记录、`v5b_length_limits` 信号缓存以及
第一阶段四个可信 `final.pt`。Git 同步仅传输代码。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_window/run.sh
probe=prefix-20261226T134602Z-probe
trace=prefix-20261226T173325Z-trace
name="window-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --probe "$probe" --trace "$trace" --name "$name" --dry-run &&
bash "$diag" all --probe "$probe" --trace "$trace" --name "$name-smoke" --smoke --run &&
bash "$diag" all --probe "$probe" --trace "$trace" --name "$name" --run
```

- 默认仅预检。显式传入 `--run` 才读取实际缓存、权重并生成结果。
  小样本使用原有标称 150 nt 的一个完整批次，共 16 条，同样要求正式源归档。
- `all` 一次完成六项。单项用 `p0` 到 `p5`，组合可用 `cpu`（P0、P4）或
  `gpu`（P1、P2、P3、P5）。拆分时各自换新输出名。两份输入参数保持不变。
- 输出目录为 `<work_root>/<results_dir>/v5c_gate_window/<name>/`，
  以 `complete.json` 确认成功，异常时查 `failure.json`。逐 read 表只保留在外部工作目录。
- 按当前归档，CPU 分析读取约 52 MiB。GPU 回放每次核验约 3,405 MiB 缓存和
  1,309 MiB 终点权重，包含重复读取预计每次约 6–10 GiB。小样本和正式合计预留
  1 GiB 外部输出空间、16 GiB 主机内存。建议单张 24 GiB RTX 3090 或相当设备。
  以第一阶段的实测速度估算，小样本约 2–6 分钟，正式约 5–20 分钟，取决于负载及磁盘。
  上游 flex_attention 可能提示使用非融合实现，实际以数值校验及完成标志为准。

## 读表顺序

每项均有 `pN_reads.tsv`、`pN_summary.tsv`、`pN_by_length.tsv`。在相同条件或距离箱内
每条 read 等权，布尔均值为比例。0 nt 和 failure 分开记录，响应基于原始回归输出。
验证集标称长度是构建级弱标签。合成延长只用于机制分析，不能代替独立长样本验证。

| 项目 | 测量和限制 |
|---|---|
| P0 末端距离 | 第一阶段 160 条、C0/C2/C3/C5 的 4 份与 8 份延长。按原坐标配对保留帧，在延长后计算到候选末端的距离，最后一帧计 1。每箱 20 帧，`end_bin_hi=360` 表示 341–360 帧。先看 `side=prefix, phase=both` 的 `changed_gate`、`gate_drop` 和 `n`，然后区分奇偶和后段。不同箱支持的 read 会变化。 |
| P1 注意力 | 四个终点在相同 64 条验证 read 上的 0、4、8 份条件。末层 RoPE 后按真实注意力窗口计算各头前段查询对前段、新增段、后段、padding 的质量。四项和为 1。用原始输出投影前的值检查加权 V 重建，逐 read 最大绝对误差须小于 0.002。`reach_last_token` 是窗口可触及末 token 的查询占比，实际窗口见 `architecture.tsv`。上游层可传递间接信息。 |
| P2 Transformer | 分别换回延长前的末层注意力输出、FFN 输出、两者、首条残差路径输入和全部三者。保持原始 DeepNorm、上采样和下游计算。只换注意力时重新计算后续 FFN。`relative_change` 为干预导致末层前段输出的相对 L2 变化。 |
| P3 TCN | 对长度 head 的 Block 1 逐个替换 norm1、conv1、GELU、norm2、conv2、残差增量和全块状态的前段激活。`relative_change` 为同一位置延长前后的相对 L2 变化。推理时 dropout 关闭，conv2 与 update 是一致性对照。各层干预串联，不能将恢复量直接相加。 |
| P4 训练轨迹 | 复用 64 条、4 组、17 个时点的两档原始记录。全局 α、β=0、无出口偏置，`gate_frames = predicted_nt / (α × nt_per_unit)`。比较有效帧数、奇偶帧开度、`gate_gain_per_added_frame` 与 α。另见 `p4_first24.tsv`，按原前 24 帧中心距新末端的距离汇总 Gate 下降。中间时点没有保存逐帧权重，积分宽度无法确定连续空间窗口的边界。 |
| P5 交叉组合 | 4 个编码器来源与 4 套 Poly heads 组成 16 个组合，读数取决于接收方的 α、两套 head 及共享状态。同源组合须复现第一阶段终点。`p5_effects_summary.tsv` 分解 4→8 响应差。对 A→B，在 A 基础上仅换编码器或仅换 heads，剩余差为交互项。两个冻结编码器来自同一初始化，可作重复对照。 |

P1–P3、P5 共享相同原始输入，插入点在 12 个原始样本的网格上。一个 Transformer token
对应两帧，每帧 6 个样本。原信号采用 0-based 左闭右开坐标。Attention 核心计算保留原生的
局部窗口，不额外去除 padding 键。P2、P3 只替换插入点之前的计算，`change_nt` 与
`recovered_prefix_nt` 分别是相对未干预延长输入的总长度与前段贡献变化。

`copies=8` 时 `marginal_response` 表示增加 4 份到 8 份的预测增量除以新增的等效时长，
`copies=4` 则从原始输入开始。P2、P3 的 `delta_marginal_response` 计算干预后减干预前。
P5 的 `change_marginal_response` 计算交叉组合减同一套 heads 配原编码器的响应。
观察响应时同时看原始输入的长度偏移、判零与失败。所有混合模型只用于诊断。
