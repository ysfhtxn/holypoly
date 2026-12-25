# 训练长度上限、背景和 Gate 响应诊断

输入为完成全部阶段的 `v5b_gate_plateau` 正式结果。沿用其归档及验证 read，
不训练，不改变模型文件、数据集、解码和旧诊断。所有标称长度为构建级弱标签。
真实逐 read 长度和信号边界未获独立验证。

## 命令

从仓库根目录启动，使用已有 `src/bonito/.venv`。在运行机上设置
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT` 或配置 `configs/local.yaml`。
P3 需要训练前的 Bonito 模型，优先级依次为 `--bonito-model`、
`HOLYPOLY_BONITO_MODEL` 和归档记录的工作目录相对路径。

```bash
diag=diagnostics/v5b_gate_cap/run.sh
src=plateau-20261225T191457Z
name="cap-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
```

单独查看训练长度上限的影响只需要 CPU，可直接读取既有验证表格。

```bash
bash "$diag" p5 --source "$src" --name "$name-p5" --dry-run &&
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

全套命令先完成 P5 再回放 P0–P4。已经单跑 P5 时也可以把 `all` 换成 `gpu`。
每项支持独立的 `p0` 至 `p5` 命令，须使用不同名称。

```bash
export GPU_ID=0
bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

预检不写文件，不打开信号或模型。执行时输出到
`<work_root>/<results_dir>/v5b_gate_cap/<name>/`，不覆盖已有目录。
`plan.json` 保存来源、参数及环境，`complete.json` 表示所选阶段成功。
失败检查终端或 `failure.json`。小样本只用于验证流程。

P5 仅需数 MiB 归档表格和散列校验，通常数秒。GPU 阶段使用缓存中的 192 条
验证 read，小样本为原面板一个完整的 16 条标称 150 nt 批次。
归档缓存共 3,405 MiB，权重共 644 MiB。考虑校验与重复读取，每次 GPU 执行
按约 8 GiB 逻辑读取量估算。建议预留 1 GiB 工作空间、4 GiB 可用主机内存、
8 GiB 空闲显存。按历史 RTX 3090 回放估算，小样本约 1–3 分钟，完整约
4–10 分钟。速度受存储、GPU 负载和环境影响。无需原始 POD5 或训练 manifest。

## 读表

各阶段均输出 `pN_reads.tsv` 与 `pN_summary.tsv`。P0–P3 另有
`pN_duration.tsv` 按原候选时长分层。所有干预保留原共享状态及干预后状态，
0 nt 和 failure 分开记录。原始坐标为 0-based 左闭右开 raw sample。
框架按原批次核对基线，P0–P3 使用之前的真实左前缀回放作共同对照。
P0–P3 的候选信号、局部速度及 head 有效帧掩码不变，encoder 执行完再裁回候选区。

### 优先读 P5

- 核对 original、holdout100 的初始参数摘要、两项采样流各轮长度上限、
  训练步数、验证顺序和逐条坐标。两模型分别训练至标称 150、100 nt。
  验证表共 6,996 条配对，150 nt 对 holdout100 为训练时留出的长度。
- `p5_summary.tsv` 按标称长度与候选时长比较。`p5_speed.tsv` 再按
  `s_local` 分层。`original_ms` 与 `holdout_ms` 均为 Gate 总和乘以每帧时长。
  `delta_ms` 为 holdout100 减 original。`p5_tail.tsv` 的 `above_ms` 为严格
  大于该时长的累积子集。优先比较标称 150 nt 中超过 450、500、600 ms 的组。
- `mean_ratio` 为两组均值之比，`original_slope` 和 `holdout_slope`
  为各自有效时长对候选时长的带截距线性拟合斜率。小于三条或时长无变异时为 NA。
  判断平台需同时看时长分层、斜率、样本量和状态。两个训练上限会改变训练分布，
  仅此对照不足以证明长度上限与平台严格成比例。

### P0–P4

| 阶段 | 干预与解释 |
| --- | --- |
| P0 | 总背景固定 384 点（76.8 ms），按 0、96、192、288、384 点改变左侧占比，其余放到右侧。分别测试零背景和同一段真实前缀。候选位于 read 末端，右侧为移放的左侧信号，不能视为天然后缀。 |
| P1 | 同样的 384 点前缀比较原前缀、标准化零值、随机打乱、匹配均值及标准差的高斯噪声、批内另一条 read 的前缀。默认种子 20261226，可用 `--seed` 改变。`delta_vs_real_nt` 相对于真实前缀。 |
| P2 | 替换 10–12、13–14、14、14–16、15–16、10–16 层的净更新。在扰动输入上使用原区间对应的段末特征减段前特征，再重跑后续网络。单层 14 必须复现上轮结果。`recovery_nt` 为相对原预测的绝对变化减少量，正值表示恢复。各段作用不可相加。 |
| P3 | 仅在内存中插值第 18 层参数。`tuned_fraction` 从 0 至 1，步长 0.25。两端分别复核预训练及微调 encoder 的原输入和前缀预测，保持已训练 heads 不变。联合查看 `native_abs_error_nt`、`native_within10`、`abs_delta_nt` 和 `status_changed`，面板无法评估独立泛化。 |
| P4 | 在最长匹配平台内部选 48 帧信号重复插入，按每条 read 原始 `s_local` 换算至 150、200、250、300、400、500 nt 等效时长，并对齐卷积步长。`response` 为预测增量除以等效增量。优先查看 `cohort=common` 的相同 118 条 read。`supported` 按档位统计，`p4_support.tsv` 保留无供体、原时长已达目标或窗口空间不足的原因。 |

P4 的等效时长是合成压力测试条件。插入会引入周期性和接缝，响应不能作为真实
长 Poly 长度准确率。各组原标称长度仅标识信号来源，不用作合成样本真值。
