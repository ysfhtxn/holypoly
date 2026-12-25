# V5-B Gate 与信号持续时间诊断

这一轮在同一批 192 条验证 read 上比较两条训练轨迹。原始组 `original`
使用到标称 150 nt 的构建，`holdout100` 在长度、序列两个训练流中都排除
150 nt。两组使用相同的验证批次，包含 60、80、100 nt 各 32 条和 150 nt
共 96 条。所有比较只用于诊断，不使用测试集。训练和旧诊断入口保持原样。

## 执行

在有上一轮完整归档的机器上，从仓库根目录运行。先配置 `configs/local.yaml`
或导出 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`，若 POD5 挂载点有变，
同时配置 `HOLYPOLY_POD5_ROOT`。环境变量优先。仅使用可信的本地归档及模型。
Git 只同步代码，运行时需要原环境 `src/bonito/.venv` 及以下外部文件。

- Block 1 快速诊断、512 步训练跟踪、TCN、Gate、长度上限、followup 和
  mechanism 的完整归档，包括 `complete.json`、逐 read 表、帧表、两套
  `final.pt` 和长度上限的 `cache/selected_*.npz`。
- P3 需要配套的 reference-head 序列 manifest。训练还需要 V5-A 审计、
  两份配套 manifest、原始 Bonito 权重和 C 组训练摘要。
- 训练复用上一轮跟踪的 `cache/selected_*.npz`，按文件名、摘要、read ID
  和原始长度校验。原 POD5 路径仍需存在以通过 manifest 校验，脚本不打开
  POD5 读取信号。缓存缺失会明确报错。

建议先完整预检，再分别运行快速回放、两步训练检查和四组短训练。以下命令
适用于 Bash 和 Zsh。请在同一 shell 内顺序执行。任何一步报错都会停止后续步骤。

```bash
export GPU_ID=0
diag=diagnostics/v5b_gate_physics/run.sh
name="physics-$(date -u +%Y%m%dT%H%M%SZ)"
args=(--source block1-20261225T070946Z --trace trace-20261225T072031Z)
echo "$name"

bash "$diag" all "${args[@]}" --name "$name-check" --dry-run &&
bash "$diag" quick "${args[@]}" --name "$name-quick" --run &&
bash "$diag" train "${args[@]}" --name "$name-smoke" --smoke-steps 2 --run &&
bash "$diag" train "${args[@]}" --name "$name-train" --run
```

默认只做只读预检，校验小型诊断表和文件路径，报告输入规模。实际运行加
`--run`。输出根目录为配置的 `<work_root>/<results_dir>/v5b_gate_physics/`。
每次启动都要用新名字。快速回放已完成时，后续可单独执行 `train`。
若希望全部放在一个目录，也可用 `all --run` 替代 `quick` 和正式的
`train` 两次调用。无需重复运行。

| 入口 | 覆盖范围 | 预计耗时 |
| --- | --- | --- |
| `quick` | P1–P4 和 P5 冻结对照 | 2–5 分钟 |
| `train --smoke-steps 2` | 四组各两步，验证输入、更新和评估流程 | 1–4 分钟 |
| `train` | P0 两组与 P5 固定 Rate 两组，各 512 步 | 约 50–70 分钟 |
| `p0` 或 `p5-train` | 单独跑一对训练 | 各约 25–35 分钟 |
| `p1`、`p2`、`p3`、`p4`、`p5-frozen` | 单项回放，后两项只用 CPU | 约数秒至数分钟 |
| `p5` | 冻结对照和两组固定 Rate 训练 | 约 25–35 分钟 |

按上一轮单张 RTX 3090 两组共约 29.5 分钟估计。单卡串行，建议预留 8 GiB
可用显存和 1 GiB 外部输出空间。快速回放会核对约 3.33 GiB 信号缓存、
687 MiB checkpoint、47 MiB 序列清单及配套诊断表。每次训练含两步检查
都会验证 14,902 条缓存信号约 800 MiB，以及约 489 MiB 的输入文件。
哈希校验、逐组载入模型及重复运行会增加实际 I/O。全程不保存新权重。
`complete.json` 记录结果摘要，`failure.json` 记录执行异常。预检不创建目录。
若 C 组数据集的相对位置改变，传入 `--dataset-dir`，其基准为 work root。

## 如何解读

### P0 回放训练轨迹

`p0_summary.tsv` 每个模型分别记录 0、32、64、128 步和 256 到 512 步之间
每 32 步的观测。旧跟踪未保存中途权重，因此必须从第 0 步重新开始。
同一组使用连续优化器，按归档的 C 采样顺序训练。每个观测点的逐 read 表在
`p0/<model>/step_XXXX/reads.tsv`。先看 `paired_steps.tsv` 的 `p0_replay`
行，核对与上次跟踪相同步数的预测、Gate 及状态漂移。差异会保留，
跨机器的训练轨迹可能分叉。

在 150 nt 组看 `gate_delta` 和 `dropped`，分别是相对上个观测点的平均 Gate
变化和下降的 read 数。再看 `mean_prediction_nt`、`rate_correction_nt`、
`zero_calls` 与 `failures`。均值按未取整回归输出计算，判零和失败另计。
`rate_correction_nt` 是相对当前全局 alpha 的局部调制贡献。

### P1 模块组合

`p1_summary.tsv` 和 `p1_reads.tsv` 中，每个模型都作为接收方。
`gate_abc` 和 `nt_abc` 按顺序表示 TCN 输入投影、Block 1 Conv1 和 Conv2，
0 保留自身，1 换成另一模型的参数。输入投影整体包含其 LayerNorm。
Block 1 内的两个 LayerNorm 及后续模块保留接收方参数。

`conv_pair_nt_0` 是原投影下的双卷积交互量，计算为
`nt_011 - nt_010 - nt_001 + nt_000`。更换投影后得到 `conv_pair_nt_1`。
两者之差为 `three_way_nt`。Gate 字段同理。三个 Shapley 贡献
`projection_nt`、`conv1_nt`、`conv2_nt` 相加等于 `nt_111 - nt_000`。

### P2 与 P3 区分时长和内容

两组冻结模型使用同一批次、同一插入点和原来的 `s_local`。沿用原始信号
0-based 左闭右开坐标，在最长候选平台的内部重复一段 48 帧信号。
P2 分别增加 48、96、192 帧，每帧对应本次模型的 6 个 raw samples。
`p2_summary.tsv` 中 `response` 是 Gate 总量的增量除以插入帧数。
`block_nt` 衡量插入片段的直接贡献，`retained_delta_nt` 衡量原片段的
贡献变化。两者之和为 `delta_nt`。新增帧数没有对应的真实 nt 标签。

P3 从同一条验证 read 的参考 head 精确匹配区取中间 96 帧。该区间必须
位于候选区之前，参考片段不含连续 5 个 A 或 T。边界沿用 Dorado moves
的暂定定位。比较单独背景、插入背景和等长重复 Poly 候选片段。
`p3_background_minus_repeat_summary.tsv` 的 `block_gate` 越负，说明在
相同位置和时长下，背景的平均 Gate 越低。看 `p3_summary.tsv` 的
`head_only` 行可检查背景单独输入时的反应。合成拼接可能引入接缝效应。
原始标称长度只用于分组。缺少合格背景、候选区太短等情况在
`selection.tsv` 和逐 read 表列明，汇总同时保留总数与支持数。

### P4 平台内部电流稳定性

`p4_summary.tsv` 按归档标定将缓存信号还原到 pA。在候选平台内取
5 ms 窗口，步长 1 ms。按实际 sample 宽度映射 Gate，窗口不跨越平台间隙。
`rho_mad` 与 `rho_drift` 分别是每条 read 内 Gate 与缩放 MAD、前后半窗
中位电流差绝对值的 Spearman 相关，再对有定义的 read 等权平均。
`*_n` 给出有效分母。负值表示波动或漂移较大时 Gate 往往较低。
恒定序列的相关性留空。窗口存在重叠，此处仅描述关联。

### P5 物理约束对照

`p5_frozen_summary.tsv` 对模型 Gate 或候选平台掩码，分别搭配学习到的
Rate 或固定 Rate=1。平台掩码按每帧的实际重叠样本数除以 stride 计算，
故 `platform + unit` 恰为平台总样本数除以限幅后的 `s_local`。
无匹配平台时不输出该项预测。原模型按完整有效帧积分，包括尾部的部分帧。

`p5_train_summary.tsv` 是从同一初始化开始、随后固定 alpha=1 和 beta=0
的两组短训练。沿用原始 length、status、basecalling 损失及权重，
不添加 Gate 损失。与 P0 一起运行时，`paired_steps.tsv` 中
`p5_unit_minus_native` 在每个观测点给出配对差异。单独启动 P5 时只在
上轮已有观测点与旧轨迹对比。重点看当 Rate 无法补偿时 Gate 是否仍下降，
以及短构建的偏差和判零是否随之变化。

所有 `abs_diff_nt`、`bias_nt` 和 `within10_pct` 都以构建标称弱标签为
参照。绝对差和偏差在状态非失败的 read 上计算，训练的 10 nt 容差比例
以全部 read 为分母。这里没有逐 read 独立测长真值，没有评估超过 150 nt
的独立构建。两步检查只能确认链路可运行。
