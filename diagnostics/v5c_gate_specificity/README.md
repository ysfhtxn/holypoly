# V5-C 第三阶段 · Gate 对 Poly 信号和背景的响应

以第二阶段完整的 `v5c_gate_window` 结果为入口。沿用相同的 validation read、
候选坐标、`s_local` 和两组 2,048 步权重。P0–P2 共用一次信号载入，
P3–P5 只读已有表格。全程不训练、不改变生产模型及标签、不评估 test。

## 推荐命令

在运行机器的仓库根目录执行。需要本机 `configs/local.yaml` 或对应的
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`，以及既有外部归档。
Git 同步只传代码。脚本通过上游完成记录查找第一阶段轨迹、Gate 相位和关闭诊断、
`v5b_gate_transfer` 参考头坐标、`v5b_length_limits` 缓存和长度分解表。
仅使用可信的本地 checkpoint。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_specificity/run.sh
src=window-20261227T034048Z
name="specificity-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 默认只预检。以上三行依次执行预检、16 条标称 150 nt 验证 read 的小样本、
  正式诊断。任何一步失败均停止。小样本只验证流程，仍需正式的第二阶段来源。
- 默认 P0–P2 回放 C2 tuned 和 C5 tuned。若需两组冻结编码器训练对照，对三行
  命令都加 `--include-frozen`。P3–P5 使用已归档的 C2、C5 tuned。
- 单项用 `p0` 到 `p5` 替换 `all`。分组用 `gpu`（P0–P2）或 `cpu`（P3–P5）。
  每次实际运行使用新名称。单独运行例如下面两行，已跑过 `all` 时无需重复。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --run
bash "$diag" gpu --source "$src" --name "$name-gpu" --run
```

- 外部输出位于 `<work_root>/<results_dir>/v5c_gate_specificity/<name>/`。查看
  `complete.json` 或 `failure.json`。不要提交逐 read 输出、模型及缓存。
- 默认一次 GPU 回放涉及约 3,405 MiB 信号缓存和 687 MiB 权重，计入校验和重复读取
  估计每次 5–9 GiB。CPU 部分读取约 70 MiB 历史表。按上轮 RTX 3090 时间估算，
  小样本约 1–4 分钟，正式约 3–12 分钟。建议使用一张 24 GiB GPU，预留
  16 GiB 主机内存和 1 GiB 外部空间。四组回放的前向次数约为默认两倍。
  未编译 flex_attention 可能提示使用非融合实现。

## 测量设计

逐 read 明细见 `pN_reads.tsv`，优先看 `pN_summary.tsv`，P4 按标称长度分组，
其余另有 `pN_by_length.tsv`。布尔均值表示比例，缺测写 NA。
原始信号坐标为 0-based 左闭右开区间。一个 Gate 帧为 6 样本，成对对齐为 12 样本。
P0–P2 使用 64 条配对 read，同一 read 的背景供体为上游已核对、在候选区之前且
不重叠的 96 帧参考 head 片段。候选区已经到达 read 末端，右侧背景通过拼接得到。
参考头片段和电流平台均使用暂定边界，不具备逐 read 真值保证。

| 项目 | 如何读表 |
|---|---|
| P0 Padding | `native` 保持原宽度，`compact` 缩至本批最长有效信号并向上对齐 12 样本，`wider` 增加 2,304 个零填充样本。`masked_head` 写入真实供体但仍被原始掩码清零，须重现原预测。`encoder_head` 让编码器看到右侧供体，再将两套 heads 的有效范围裁回原候选。比较 `abs_delta_nt` 和 `shift_gt10`。 |
| P1 前后背景 | 将同一份 576 样本放左、放右或两侧各半，候选逐样本不变。总变化由背景直接贡献 `background_nt` 与原部分变化 `retained_delta_nt` 构成。边界混合帧按实际样本重叠比例分配。`candidate_only_delta_nt` 是去掉额外背景帧后重新计算 heads 的变化。 |
| P2 固定总时长 | 在最长暂定平台中取 96 帧中心窗口，从左、右分别用参考头替换 0%、25%、50%、75%、100%。百分比只针对该窗口。两种方向共用相同的 0% 和 100% 端点。看 `loss_nt`、被换区 `region_change_nt`、其余区 `other_change_nt` 和 `region_gate`，同时检查状态。 |
| P3 平台对齐 | 使用 288 条已有逐帧记录。按每帧内外实际覆盖样本分配 Gate 和长度贡献。先看 `supported`、`comparable`、`outside_samples`，再看 `gate_contrast`。平台外的样本不能自动认定为真实背景。无平台的 read 保留原因。 |
| P4 极端高估 | 对 6,996 条历史验证记录配对 C2、C5 和 QC，分别记录 0 nt 与 failure。`p4_extremes.tsv` 取非零构建、非失败的 C5 正偏差全体验证排名和逐帧面板内部排名的前 K 名并集，默认 `--top 10`。检查候选时长、速度、平台覆盖和边界风险。`p4_extreme_frames.tsv` 仅覆盖有逐帧记录的案例，归档电流均值仅见于奇数帧。 |
| P5 α 与相位 | 对 288 条原始信号及其中 64 条延长记录，用原 α 和固定 α=1 分别计算原 Gate、仅奇帧、仅偶帧、按奇帧或偶帧平均开度外推、全开。奇偶从帧 0 起算。`copies=8` 的边际响应比较同一 read 的 4→8 份，原始标称偏差只在 `copies=0` 计算。状态继承原模型，尺度替换只改离线积分。 |

P5 利用全局 α 且无出口偏置的积分恒等式。延长后奇帧总和等于原奇帧总和减去
原奇帧数量乘以归档的平均下降量，再加新增奇帧数量乘以其平均 Gate。
偶帧总和由全部 Gate 总和减去奇帧总和得到。原预测与分解结果必须一致。
构建标称长度仅作弱标签，合成干预用于检查计算机制，不能确认真实长 Poly 准确率。
