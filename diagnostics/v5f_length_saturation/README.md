# V5-F · 长度饱和与位置效应

使用 V5-E 归档的固定 validation 样本，冻结 V5-D 的 D4、D10、D6。
沿用原始样本坐标、构建标称弱标签和未经过早期判零的回归输出。
不训练，不评估 test，不覆盖已有目录。

## 运行

在仓库根目录执行。运行机需要 `src/bonito/.venv`，本机
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`（或 `configs/local.yaml`）。
Git 同步代码即可。外部工作盘需保留完整 V5-E 结果、对应的 V5-D 模型及结果表、
V5-B length_limits 标准化信号缓存。仅加载可信来源的 checkpoint。

```bash
export GPU_ID=0
diag=diagnostics/v5f_length_saturation/run.sh
src=v5e-20261229T031955Z
name="v5f-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认只预检。预检读取历史结果和文件属性。实际回放核验信号及权重摘要、
原批次预测和状态，并以 V5-E 中部插入结果和组件交换结果校验对应实验。
每次执行用新名字。单项入口用 `p0` 至 `p5` 替换 `all`，例如

```bash
bash "$diag" p2 --source "$src" --name "$name-p2" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --run
```

P0、P1 只回放 96 条标称 150 nt 的 D4 样本。P2、P3 使用全部 192 条小面板。
`--smoke` 将 GPU 部分缩至一批 16 条。P4、P5 独立运行只读 V5-E 结果表，
无需 GPU，始终使用完整归档。六项一起运行会复用模型与信号。
以 V5-E 的 RTX 3090 实测为参考，预计 smoke 约 2–5 分钟，正式约 5–12 分钟。
两次分别校验约 2,803 和 3,405 MiB 的缓存以及每次 1,030 MiB 模型文件。
计入解包和重复读取估计合计约 10–18 GiB 逻辑读取。建议预留单卡 12 GiB 显存、
1 GiB 外部磁盘空间。时间和显存尚未实测。

## 读表

结果在 `<work_root>/<results_dir>/v5f_length_saturation/<name>/`。
查看 `complete.json` 确认成功，出错时查看 `failure.json`。
每项都生成 `pN_reads.tsv` 与 `pN_summary.tsv`。汇总按 read 等权，
布尔均值表示比例。含 read ID 的表只保留在工作目录。

| 项目 | 对照和读法 |
|---|---|
| P0 插入位置 | 在 D4 的同一条 read 内分别向前、中、后位置插入同一个 48 帧供体的 4 或 8 份拷贝，插入点与供体保持 12 samples 相位对齐，两端各留至少 24 帧。查看首尾 24 帧贡献变化、原前后段变化及 `p0_paired.tsv` 中的 `late_minus_early_nt`。原前后段长短随位置变化，优先比较等宽窗口。 |
| P1 逐层特征 | 对 D4 两档中部插入，按原样本坐标跳过插入片段，对比卷积、每层 Transformer 与上采样后的特征。查看 `relative_l2` 及 `cosine_distance` 在接缝和远端的变化。按各层实际网格舍弃不完整末帧。不同层的特征差异只能定位变化出现的位置，不能单独证明某层导致 Gate 抑制。 |
| P2 TCN 交换 | D4 和 D10 双向交换输入投影、每个残差块及全部 TCN。保留接收模型的 encoder、Gate 输出投影、α 和速度。对照原始输入和中部 8 份延长。看 `p2_response_summary.tsv` 的 `change_in_response_nt`，正值表示换入该组件后，延长带来的预测增量更大。各单层效应可能交互，不相加。 |
| P3 相位 | D4、D10、D6 分别在上采样后交换或平均完整帧对。另在标准化输入前补 6 或 12 个零样本，编码后裁回原候选，再计算两个 head。比较 `strong_reversal`、`gate_mae`、`abs_delta_nt` 和判零状态。补零也会改变边缘上下文。 |
| P4 困难组 | 固定原 72 条计时敏感、127 条六种计时均受限及其余 800 条，比较持续时间、速度、边界及平台证据，另按时长、质量和文件分层。查看 `p4_methods.tsv` 中的命中、收益和损失条数。分组来自同一批计时结果，不能当作独立真值或直接判断截断。 |
| P5 时长对照 | 对三个模型各 6,996 条归档，比较原回归、有效帧时长、Gate 全开、隔帧及训练中位速度公式。再用 D4 按有效帧数相同、速度比不超过 1.02 做贪心一对一配对，每种标称长度对内不重复使用 read。查看 `p5_pair_summary.tsv` 里高标称组减低标称组的预测差和全开差。 |

P5 使用 `u = 6 / clip(s_local, 4, 60)`，有效帧数记为 T。时长、全开、隔帧、
训练中位速度四项分别为 `T × u`、`T × u × α`、`floor(T/2) × u × α`
和 `6 × T / s_train_median`。失败和判零分列，失败不计为命中。
所有容差和偏差相对构建标称弱标签，合成插入不能替代真实长 Poly 验证。

